"""ngspice verification of proposed designs with the unchanged cs230 generator stages and validator.

Needs the generator and validator packages (data/generator/.venv) and numpy; no torch. Per design:
  DC   pipeline.process_sample   netlist, ngspice .op, collector, validator 2.3.0 (OP label); one DC run per
                                 seven-input design, reused by every compensation variant
  AC   pipeline.process_variant  AC job with C0/C1/R0 and the DC-reuse check, validator 2.3.0 (crossings,
                                 trusted gain/UGBW/PM/power); the same record is also validated under policy
                                 2.4.0 for its near-multiple-crossing status (the AC label only)
Topology, PDK corner, temperature, supply, VCM, load, sweep and policies are those of the training data.

AC acceptability label rev1 (the AC classifier's label; cs230 experiments/2026-11-29-model-datasets,
build_model_datasets.py `reasons_for` + apply_review.py): reject when any of these applies
  multiple_crossing             2.3.0 status ambiguous_multiple_crossings
  near_multiple_crossing        2.4.0 status near_multiple_crossing or near_multiple_crossing_unresolved (0.5 dB)
  suspect_phase_response        2.3.0 status phase_margin_out_of_bounds or suspect_phase_response
  pm_below_0deg                 trusted PM < 0 deg
  gm_below_12db                 gain margin < 12 dB (-|A| at the first -180 deg phase crossing; none = above)
  gain_peaking_before_crossing  |A| rises > 1e-6 dB above an earlier minimum before the first 0 dB crossing,
                                checked only when nothing else applies (the rule derived from the manual dataset review)
Outside the label set (None): AC patterns absent from the training data (no crossing, one upward or boundary
crossing, an uncalibrated phase sign) and AC runs without a usable sweep.

Acceptance = the first-failure checklist (`first_failure`), against the ORIGINAL specifications:
  inconclusive -> op_failure -> multiple_crossings -> other_measurement_failure -> ac_unacceptable
  -> specification_failure -> pass
Each design is labelled by the first check it fails. A single crossing, a positive PM or a 12 dB gain margin is
not a stability certificate; the limits are provisional screens at TT, 25 C, 1.8 V on a sampled sweep.
Port of circuit_design_workflow's spice.py, ac_label.py and verification.py.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .common import DC_FEATURES, FEATURES, OUTPUTS, Specs, identity, snap_value

COMP = FEATURES[7:]
LABEL_VERSION = "ac_acceptable_rev1"
GM_MIN_DB, PM_MIN_DEG, RISE_FLOOR_DB = 12.0, 0.0, 1e-6
NEAR_SETTING = {"enabled": True, "margin_db": 0.5}           # the cs230 generator setting for policy 2.4.0
PASS = "single_crossing_phase_margin_available"
MULTIPLE = "ambiguous_multiple_crossings"
SUSPECT = ("phase_margin_out_of_bounds", "suspect_phase_response")
NEAR = ("near_multiple_crossing", "near_multiple_crossing_unresolved")
LABELLED = frozenset({PASS, MULTIPLE, *SUSPECT})             # the 2.3.0 statuses of the training variants
CROSSING_EVALUATED = frozenset({MULTIPLE, "no_unity_crossing", "non_downward_unity_crossing",
                                "unity_crossing_at_boundary", "phase_sign_not_calibrated", *SUSPECT, PASS})
OUTCOMES = ("inconclusive", "op_failure", "multiple_crossings", "other_measurement_failure", "ac_unacceptable",
            "specification_failure", "pass")


# ----------------------------------------------------------------------------- AC label rev1
def gain_margin(f, g):
    """(GM dB, phase-crossover Hz) at the first -180 deg crossing of the phase unwrapped from the lowest
    frequency; frequency and |A| interpolated linearly in log f. (None, None) if the sweep never reaches it."""
    f = np.asarray(f, float)
    g = np.asarray(g, complex)
    db, ph = 20 * np.log10(np.abs(g)), np.degrees(np.unwrap(np.angle(g)))
    below = np.flatnonzero(ph <= -180.0)
    if not below.size:
        return None, None
    j = int(below[0])
    if j == 0:
        return float(-db[0]), float(f[0])
    t = (-180.0 - ph[j - 1]) / (ph[j] - ph[j - 1])
    lf = np.log10(f)
    return float(-(db[j - 1] + t * (db[j] - db[j - 1]))), float(10 ** (lf[j - 1] + t * (lf[j] - lf[j - 1])))


def gain_rise_before_first_crossing(g) -> float:
    """Largest rise of |A| (dB) above an earlier minimum, at a sample before the first 0 dB crossing."""
    db = 20 * np.log10(np.abs(np.asarray(g, complex)))
    rise = db - np.minimum.accumulate(db)
    below = np.flatnonzero(db < 0)
    first_below = int(below[0]) if below.size else len(db)
    return float(rise[:first_below].max()) if first_below else 0.0


def reject_reasons(status_v2_3, status_v2_4, pm_deg, gm_db, rise_db):
    """Every reason that applies, in a fixed order; None outside the label set."""
    if status_v2_3 not in LABELLED:
        return None
    if status_v2_4 in NEAR and status_v2_3 != PASS:
        raise ValueError("policy 2.4.0 near status on a variant that failed an earlier 2.3.0 check")
    out = []
    if status_v2_3 == MULTIPLE:
        out.append("multiple_crossing")
    if status_v2_4 in NEAR:
        out.append("near_multiple_crossing")
    if status_v2_3 in SUSPECT:
        out.append("suspect_phase_response")
    if pm_deg is not None and pm_deg < PM_MIN_DEG:
        out.append("pm_below_0deg")
    if gm_db is not None and gm_db < GM_MIN_DB:
        out.append("gm_below_12db")
    if not out and rise_db is not None and rise_db > RISE_FLOOR_DB:
        out.append("gain_peaking_before_crossing")
    return tuple(out)


def policy_2_4_validator(policy_path):
    """The validator under measurement policy 2.4.0 with the generator's near-crossing setting, as cs230 built it
    (experiments/2026-11-28-near-multiple-crossing-margin/revalidate_dataset.py)."""
    from result_validator import ResultValidator, load_config
    policy = load_config(policy_path)
    rule = (policy.get("ac") or {}).get("near_multiple_crossing")
    if policy.get("measurement_policy_version") != "2.4.0" or not isinstance(rule, dict):
        raise ValueError(f"{policy_path}: the AC label needs measurement policy 2.4.0")
    policy["ac"]["near_multiple_crossing"] = {**rule, **NEAR_SETTING}
    return ResultValidator(policy)


def trusted_pm(validated: dict):
    if validated.get("stability_status") != PASS:
        return None
    pm = (validated.get("metrics") or {}).get("phase_margin_deg") or {}
    return float(pm["value"]) if pm.get("trusted") and pm.get("value") is not None else None


def ac_label(record: dict, validated_v2_3: dict, validator_v2_4) -> dict:
    """The AC label of one generator variant record and its policy 2.3.0 outcome."""
    status = validated_v2_3.get("stability_status") or ""
    if status not in LABELLED:
        return {"acceptable": None, "reasons": [], "gain_margin_db": None, "gain_rise_db": None,
                "status_v2_3": status, "status_v2_4": "", "version": LABEL_VERSION}
    ac = record["ac"]
    if ac.get("feedback_sign_calibrated") is not True:
        raise ValueError("the AC label needs a feedback-sign-calibrated trace")
    status_v2_4 = validator_v2_4.validate(record)["stability_status"]
    g = np.asarray(ac["gain_real"], float) + 1j * np.asarray(ac["gain_imag"], float)
    gm, f180 = gain_margin(ac["frequency_hz"], g)
    rise = gain_rise_before_first_crossing(g)
    reasons = reject_reasons(status, status_v2_4, trusted_pm(validated_v2_3), gm, rise)
    return {"acceptable": not reasons, "reasons": list(reasons), "gain_margin_db": gm, "phase_crossover_hz": f180,
            "gain_rise_db": rise, "status_v2_3": status, "status_v2_4": status_v2_4, "version": LABEL_VERSION}


# ----------------------------------------------------------------------------- results and acceptance
@dataclass
class Result:
    """One simulated design. None means unknown, never a negative label."""
    op_valid: bool | None
    single_crossing: bool | None = None     # True: exactly one downward crossing inside the sweep
    measurement_valid: bool | None = None   # all four metrics trusted (policy 2.3.0)
    metrics: dict | None = None             # gain_db, ugbw_hz, phase_margin_deg, power_w when trusted
    crossing_count: int | None = None
    reason: str = ""
    stability_status: str = ""
    failed_devices: tuple = ()
    alpha: float | None = None              # R0 * gm23 from this design's DC solution
    ac_acceptable: bool | None = None
    ac_reasons: tuple = ()
    gain_margin_db: float | None = None
    raw_ref: str = ""


def first_failure(r: Result, specs: Specs) -> str:
    """The acceptance checklist: the first check a design fails, or 'pass'."""
    if r.op_valid is None:
        return "inconclusive"
    if not r.op_valid:
        return "op_failure"
    if r.single_crossing is False:
        return "multiple_crossings"
    if r.single_crossing is None:
        return "other_measurement_failure" if r.crossing_count is not None and r.measurement_valid is False \
            else "inconclusive"
    if r.measurement_valid is None:
        return "inconclusive"
    if not r.measurement_valid or r.metrics is None:
        return "other_measurement_failure"
    if r.ac_acceptable is None:
        return "inconclusive"                # a missing AC label fails closed
    if not r.ac_acceptable:
        return "ac_unacceptable"
    return "pass" if specs.meets(r.metrics) else "specification_failure"


def map_dc(validated: dict, raw_ref: str) -> Result | None:
    """Result for a design that does not reach AC, or None if it is OP-valid."""
    op = validated["op_valid_v2"]
    if op is True:
        return None
    if op is None:
        reason = (validated.get("dc_convergence") or {}).get("reason") or (validated.get("op") or {}).get("status")
        return Result(None, reason=f"dc_unknown: {reason or 'op_unverified'}", raw_ref=raw_ref)
    failed = tuple(validated["op"].get("failed_transistors") or ())
    return Result(False, reason="op_invalid: " + ",".join(failed), failed_devices=failed, raw_ref=raw_ref)


def map_ac(validated: dict, label: dict | None, raw_ref: str, alpha: float | None) -> Result:
    """Result for an OP-valid design's compensation variant."""
    status = validated.get("stability_status") or ""
    common = dict(raw_ref=raw_ref, stability_status=status, alpha=alpha)
    if label is not None and label["acceptable"] is not None:
        common.update(ac_acceptable=label["acceptable"], ac_reasons=tuple(label["reasons"]),
                      gain_margin_db=label["gain_margin_db"])
    if status not in CROSSING_EVALUATED:
        return Result(True, reason=f"ac_inconclusive: {status}", **common)
    crossings = validated.get("unity_crossings") or []
    n = len(crossings)
    if n > 1:
        return Result(True, False, False, None, n, reason=f"multiple_crossings: {n}", **common)
    single = n == 1 and crossings[0].get("direction") == "down" and not crossings[0].get("at_boundary")
    if not single:
        return Result(True, None, False, None, n, reason=f"measurement: {status}", **common)
    if validated.get("measurement_valid") is True:
        m = validated["metrics"]
        return Result(True, True, True, {k: float(m[k]["value"]) for k in OUTPUTS}, 1,
                      reason="ac: " + ",".join(common.get("ac_reasons", ())) if common.get("ac_acceptable") is False
                      else "", **common)
    untrusted = [k for k in OUTPUTS if not (validated.get("metrics", {}).get(k) or {}).get("trusted")]
    return Result(True, True, False, None, 1, reason=f"measurement: {status}; untrusted {','.join(untrusted)}",
                  **common)


# ----------------------------------------------------------------------------- the simulator
class NgspiceVerifier:
    """Simulates canonical designs (on the generator grids) with the cs230 generator; caches by identity."""

    def __init__(self, generator_config, ac_label_policy, workdir, *, grids: dict, workers: int = 8):
        from analoggym_generator.config_loader import load_config as load_generator_config
        from analoggym_generator.preflight import run_preflight
        from result_validator import ResultValidator

        self.cfg = load_generator_config(generator_config, {"outputs.keep_raw": "all"})
        if not self.cfg.get("compensation", {}).get("enabled"):
            raise RuntimeError("the generator configuration must have the compensation stage enabled")
        self.grids, self.workers = dict(grids), max(1, int(workers))
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(prefix="invdes_preflight_") as tmp:
            pre = run_preflight(self.cfg, workdir=tmp)
        if not pre["passed"]:
            raise RuntimeError("generator preflight failed:\n  - " + "\n  - ".join(pre["errors"]))
        self.run_context = {"run_id": self.workdir.name, "ngspice_version": pre["ngspice_version"],
                            "analoggym_commit": pre["analoggym_commit"], "ac_sign_calibrated": pre["ac_sign_calibrated"],
                            "testbench_sha256": pre["source_hashes"].get("testbench")}
        self.validator = ResultValidator.from_yaml(self.cfg["_meta"]["paths"]["validator_policy"])
        self.validator_v2_4 = policy_2_4_validator(ac_label_policy)
        h = pre["source_hashes"]
        self.sim_config = {"ngspice_version": pre["ngspice_version"], "analoggym_commit": pre["analoggym_commit"],
                           "validator_policy_version": pre.get("validator_policy_version"),
                           "conditions": self.cfg["circuit_conditions"], "ac": self.cfg["simulation"]["ac"],
                           "hashes": {k: h.get(k) for k in ("circuit_netlist", "testbench", "pdk_model_lib",
                                                            "validator_policy", "templates")},
                           "ac_label": {"version": LABEL_VERSION, "gm_min_db": GM_MIN_DB, "pm_min_deg": PM_MIN_DEG,
                                        "rise_floor_db": RISE_FLOOR_DB, "near_multiple_crossing": NEAR_SETTING,
                                        "policy_2_4_sha256": hashlib.sha256(Path(ac_label_policy).read_bytes()).hexdigest()}}
        self.sim_config_id = hashlib.sha256(json.dumps(self.sim_config, sort_keys=True).encode()).hexdigest()
        self._dc, self._variants, self._lock, self._counter = {}, {}, threading.Lock(), 0
        self.stats = {"dc_runs": 0, "ac_runs": 0, "ngspice_seconds": 0.0, "wall_seconds": 0.0}

    def _snapped(self, values) -> bool:
        return all(abs(v - snap_value(v, self.grids.get(k))) <= 1e-12 * max(1.0, abs(v)) for k, v in zip(FEATURES, values))

    def simulate_many(self, designs) -> list[Result]:
        designs = [tuple(float(v) for v in d) for d in designs]
        for d in designs:
            if not self._snapped(d):
                raise ValueError(f"design {identity(d)[:12]} is not on the generator grids")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            new_dc = list({identity(d[:7]): d for d in designs if identity(d[:7]) not in self._dc}.values())
            for d, entry in zip(new_dc, pool.map(self._run_dc, new_dc)):
                self._dc[identity(d[:7])] = entry
            todo = []
            for d in designs:
                vid = identity(d)
                if vid in self._variants or any(identity(t) == vid for t in todo):
                    continue
                entry = self._dc[identity(d[:7])]
                dc_result = map_dc(entry["validated"], entry["raw_ref"])
                if dc_result is not None:
                    self._variants[vid] = dc_result
                else:
                    todo.append(d)
            for d, result in zip(todo, pool.map(self._run_ac, todo)):
                self._variants[identity(d)] = result
        self.stats["wall_seconds"] += time.perf_counter() - t0
        return [self._variants[identity(d)] for d in designs]

    def _run_dc(self, design) -> dict:
        from analoggym_generator.netlist_builder import circuit_context
        from analoggym_generator.pipeline import process_sample
        from analoggym_generator.result_collector import read_dc_solution

        with self._lock:
            self._counter += 1
            index = self._counter
        sample_id = f"d{index:06d}_{identity(design[:7])[:10]}"
        dd = {"sample_id": sample_id, "sample_index": index, "split": "inverse_design",
              "inputs": dict(zip(DC_FEATURES, design[:7])), "design_origin": "code/inverse_design"}
        normalized, validated = process_sample(dd, self.cfg, self.workdir, self.run_context, self.validator)
        sim = normalized["simulation"]["dc"]
        dc_values = gm23 = None
        if validated["op_valid_v2"] is True:
            art = normalized["provenance"]["artifacts"]
            bias = self.cfg["sampling"]["variables"]["Ibias_uA"]["spice_parameter"]
            dc_values = read_dc_solution(self.workdir / art["sample_dir"] / art["dc_workdir"], circuit_context(self.cfg),
                                         bias)
            gm23 = normalized["operating_point"]["devices"].get(
                self.cfg["compensation"]["resistor"]["R0"]["gm_device"], {}).get("gm_s")
        with self._lock:
            self.stats["dc_runs"] += int(sim.get("n_attempts") or 0)
            self.stats["ngspice_seconds"] += float(sim.get("runtime_s") or 0.0)
        raw_ref = str(self.workdir / self.cfg["outputs"]["per_sample_runs"] / sample_id)
        return {"sample_id": sample_id, "design": dd, "normalized": normalized, "validated": validated,
                "dc_values": dc_values, "gm23": gm23, "variants": 0, "lock": threading.Lock(), "raw_ref": raw_ref}

    def _run_ac(self, design) -> Result:
        from analoggym_generator.pipeline import process_variant

        entry = self._dc[identity(design[:7])]
        with entry["lock"]:
            comp_id = f"comp_{entry['variants']:03d}"
            entry["variants"] += 1
        comp = dict(zip(COMP, design[7:]))
        alpha = comp["R0_ohm"] * entry["gm23"] if entry["gm23"] else None
        variant = {"inputs": comp, "kind": "inverse_design_candidate", "design_id": entry["sample_id"],
                   "compensation_id": comp_id, "split": "inverse_design",
                   "sampling_metadata": {"gm_device": "xm23", "gm23_S": entry["gm23"], "alpha": alpha}}
        record, validated = process_variant(entry["design"], variant, entry["normalized"], entry["dc_values"],
                                            self.cfg, self.workdir, self.validator)
        label = ac_label(record, validated, self.validator_v2_4)
        raw_ref = f"{entry['raw_ref']}/comp/{comp_id}"
        result = map_ac(validated, label, raw_ref, alpha)
        ac = record["simulation"]["ac"]
        (Path(raw_ref) / "inverse_design_result.json").write_text(json.dumps(
            {"validated_status": validated.get("stability_status"), "ac_label": label, "result": asdict(result)},
            indent=1, default=str), encoding="utf-8")
        with self._lock:
            self.stats["ac_runs"] += int(ac.get("n_attempts") or 0)
            self.stats["ngspice_seconds"] += float(ac.get("runtime_s") or 0.0)
        return result


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
