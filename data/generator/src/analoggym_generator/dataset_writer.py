"""Write audited records and the classifier / strict four-output regressor exports.

Streams are written to `<file>.partial` and renamed only when the run finishes, so a
crashed run never leaves files that look complete. The writer applies no physical
rules: eligibility comes from the validator output.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path

from .compensation import COMP_INPUTS
from .config_loader import INPUT_NAMES
from .result_collector import DATA_ORIGIN

TARGETS = ["gain_db", "ugbw_hz", "phase_margin_deg", "power_w"]
COMP_OUTPUT_DEFAULTS = {"compensation_variants_jsonl": "compensation/variants.jsonl",
                        "compensation_normalized_jsonl": "compensation/normalized.jsonl",
                        "compensation_validated_jsonl": "compensation/validated.jsonl"}


def _quantiles(xs: list[float]) -> dict | None:
    if not xs:
        return None
    xs = sorted(xs)

    def q(f: float) -> float:
        return xs[min(len(xs) - 1, int(round(f * (len(xs) - 1))))]

    return {"n": len(xs), "min": xs[0], "p10": q(0.1), "p25": q(0.25), "median": q(0.5),
            "p75": q(0.75), "p90": q(0.9), "max": xs[-1]}


def annotations(validated: dict) -> dict:
    """Row annotations from the validator. They never change eligibility or targets.
    gain_peaking (2026-11-28): |A| somewhere in the sweep > DC gain + threshold (0.5 dB default).
    secondary_crossing_margin_db (2026-11-28, policy 2.4.0): distance of the nearest secondary turning point of |A|
    from 0 dB (None: no such turning point, or the rule is not in the policy). On a regressor row it exceeds the
    near-multiple-crossing margin, because rows inside the margin are excluded by the validator."""
    gp = validated.get("gain_peaking")
    return {"gain_peaking": None if gp is None else gp["peaking"],
            "max_gain_above_dc_db": None if gp is None else gp["max_gain_above_dc_db"],
            "secondary_crossing_margin_db": (validated.get("ac_validation") or {}).get("secondary_crossing_margin_db")}


def _peaking_summary(entries: list[tuple[dict | None, bool]]) -> dict:
    """Gain-peaking counts over (validator gain_peaking, regression_eligible) pairs."""
    annotated = [(gp, eligible) for gp, eligible in entries if gp is not None]
    return {"threshold_db": sorted({gp["threshold_db"] for gp, _ in annotated}) or None,
            "annotated": len(annotated),
            "peaking": sum(gp["peaking"] for gp, _ in annotated),
            "peaking_regressor_rows": sum(gp["peaking"] and eligible for gp, eligible in annotated),
            "max_gain_above_dc_db": max((gp["max_gain_above_dc_db"] for gp, _ in annotated), default=None)}


NEAR_STATUSES = ("near_multiple_crossing", "near_multiple_crossing_unresolved")


def _near_summary(entries: list[tuple[dict | None, str]]) -> dict:
    """Near-multiple-crossing counts over (validator near_multiple_crossing_check, stability_status) pairs.
    `excluded_by_rule` counts records whose status is the new rule's, i.e. that pass every earlier check."""
    checked = [(c, s) for c, s in entries if c is not None]
    evaluated = [c for c, _ in checked if c["evaluated"]]
    margins = [c["secondary_crossing_margin_db"] for c in evaluated if c["secondary_crossing_margin_db"] is not None]
    return {"margin_db": sorted({c["margin_db"] for c, _ in checked}) or None,
            "checked": len(checked), "evaluated_single_crossing": len(evaluated),
            "near": sum(bool(c["near_multiple_crossing"]) for c in evaluated),
            "unresolved": sum(bool(c["unresolved"]) for c in evaluated),
            "excluded_by_rule": {s: sum(st == s for _, st in entries) for s in NEAR_STATUSES},
            "with_secondary_turning_point": len(margins),
            "secondary_margin_db": _quantiles(margins)}


def _near_check(validated: dict) -> dict | None:
    return (validated.get("ac_validation") or {}).get("near_multiple_crossing_check")


def dumps(obj) -> str:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(dumps(row) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


class DatasetWriter:
    def __init__(self, run_dir: Path, cfg: dict, run_id: str, designs: list[dict]):
        self.run_dir, self.cfg, self.run_id = Path(run_dir), cfg, run_id
        out = cfg["outputs"]
        self.paths = {k: self.run_dir / out[k] for k in
                      ("normalized_samples_jsonl", "validated_samples_jsonl", "classifier_jsonl", "regressor_jsonl")}
        self.comp_mode = bool(cfg.get("compensation", {}).get("enabled"))
        if self.comp_mode:
            self.paths.update({k: self.run_dir / out.get(k, v) for k, v in COMP_OUTPUT_DEFAULTS.items()})
        self.handles = {}
        for key, path in self.paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handles[key] = path.with_name(path.name + ".partial").open("w", encoding="utf-8", newline="\n")
        self.designs = {d["sample_id"]: d for d in designs}
        if len(self.designs) != len(designs):
            raise ValueError("duplicate sample_id in design samples")
        self.seen: set[str] = set()
        self.c = Counter()
        self.reasons = Counter()
        self.stability = Counter()
        self.device_failures = Counter()
        self.per_split = {s: Counter() for s in ("train", "val", "test")}
        self.runtime_s = 0.0
        self.op_valid_designs: set[str] = set()
        self.regressor_designs: set[str] = set()
        self.variant_seen: set[tuple[str, str]] = set()
        self.cv = Counter()                 # compensation-variant counters
        self.variant_rows: list[dict] = []  # compact per-variant results for the summary
        self.design_peaking: list[tuple[dict | None, bool]] = []   # design-level AC (seven-input mode)
        self.design_near: list[tuple[dict | None, str]] = []       # design-level AC (seven-input mode)

    def _row_base(self, sid: str, validated: dict) -> dict:
        return {"sample_id": sid, "split": self.designs[sid]["split"],
                "inputs": {k: self.designs[sid]["inputs"][k] for k in INPUT_NAMES},
                "policy_version": validated["policy_version"],
                "op_policy_version": validated.get("op_policy_version"),
                "measurement_policy_version": validated.get("measurement_policy_version"),
                "source": DATA_ORIGIN, "run_id": self.run_id, "dataset_mode": self.cfg["project"]["dataset_mode"]}

    def write_record(self, normalized: dict, validated: dict) -> None:
        sid = normalized["sample_id"]
        prov = normalized.get("provenance", {})
        if sid not in self.designs or sid in self.seen:
            raise ValueError(f"{sid}: unknown or repeated sample_id")
        if prov.get("data_origin") != DATA_ORIGIN or prov.get("run_id") != self.run_id:
            raise ValueError(f"{sid}: record is not from this run's ngspice simulations")
        if validated["sample_id"] != sid or normalized.get("split") != self.designs[sid]["split"]:
            raise ValueError(f"{sid}: sample/split mismatch between stages")
        if normalized["inputs"] != self.designs[sid]["inputs"]:
            raise ValueError(f"{sid}: inputs changed after sampling")
        self.seen.add(sid)
        self.handles["normalized_samples_jsonl"].write(dumps(normalized) + "\n")
        self.handles["validated_samples_jsonl"].write(dumps(validated) + "\n")
        split = self.designs[sid]["split"]
        self.per_split[split]["designs"] += 1
        if validated["classifier_eligible"]:
            row = {**self._row_base(sid, validated), "op_label": int(bool(validated["op_valid_v2"]))}
            self.handles["classifier_jsonl"].write(dumps(row) + "\n")
            self.c["classifier_rows"] += 1
            self.c[f"classifier_label_{row['op_label']}"] += 1
            self.per_split[split]["classifier"] += 1
        if validated["op_valid_v2"] is True:
            self.op_valid_designs.add(sid)
        if validated["regression_eligible"] and not self.comp_mode:
            targets = {k: validated["training_targets"][k] for k in TARGETS}
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in targets.values()):
                raise ValueError(f"{sid}: regression row with non-finite targets")
            self.handles["regressor_jsonl"].write(dumps({**self._row_base(sid, validated), "targets": targets,
                                                         "annotations": annotations(validated)}) + "\n")
            self.c["regressor_rows"] += 1
            self.per_split[split]["regressor"] += 1
        self._count(normalized, validated)

    def write_variants_planned(self, variants: list[dict]) -> None:
        for v in variants:
            self.handles["compensation_variants_jsonl"].write(dumps(v) + "\n")
        self.cv["variants_planned"] += len(variants)

    def write_variant(self, normalized: dict, validated: dict) -> None:
        """One compensation variant: audit records, and a ten-input regressor row if eligible."""
        did, cid = normalized["design_id"], normalized["compensation_id"]
        prov = normalized.get("provenance", {})
        if did not in self.op_valid_designs:
            raise ValueError(f"{did}/{cid}: compensation variant of a design that is not OP-valid in this run")
        if (did, cid) in self.variant_seen:
            raise ValueError(f"{did}/{cid}: repeated compensation variant")
        if prov.get("data_origin") != DATA_ORIGIN or prov.get("run_id") != self.run_id:
            raise ValueError(f"{did}/{cid}: record is not from this run's ngspice simulations")
        split = self.designs[did]["split"]
        if normalized.get("split") != split:
            raise ValueError(f"{did}/{cid}: variant split differs from its design's split")
        if {k: normalized["inputs"][k] for k in INPUT_NAMES} != self.designs[did]["inputs"]:
            raise ValueError(f"{did}/{cid}: transistor inputs differ from the sampled design")
        self.variant_seen.add((did, cid))
        self.handles["compensation_normalized_jsonl"].write(dumps(normalized) + "\n")
        self.handles["compensation_validated_jsonl"].write(dumps(validated) + "\n")
        cv = self.cv
        ac = normalized["simulation"]["ac"]
        cv["variants_simulated"] += 1
        cv["ac_completed"] += int(bool(ac["completed"]))
        cv["dc_reuse_failed"] += int(str(ac.get("status_reason") or "").startswith("dc_reuse"))
        cv["measurement_valid"] += int(validated["measurement_valid"])
        cv[f"stability:{validated['stability_status']}"] += 1
        m = validated["metrics"]
        self.variant_rows.append({
            "design_id": did, "compensation_id": cid, "kind": normalized["sampling_metadata"]["kind"],
            "alpha": normalized["sampling_metadata"]["alpha"], **{k: normalized["inputs"][k] for k in COMP_INPUTS},
            "pm_deg": m["phase_margin_deg"]["value"] if m["phase_margin_deg"]["trusted"] else None,
            "ugbw_hz": m["ugbw_hz"]["value"] if m["ugbw_hz"]["trusted"] else None,
            "regression_eligible": validated["regression_eligible"],
            "gain_peaking": validated.get("gain_peaking"),
            "near_multiple_crossing": _near_check(validated), "stability_status": validated["stability_status"],
            "phase_quality_reason": (validated.get("phase_quality") or {}).get("reason"),
            "dc_reuse_max_abs_diff_v": normalized.get("dc_reuse", {}).get("max_abs_diff_v")})
        if validated["regression_eligible"]:
            outputs = {k: validated["training_targets"][k] for k in TARGETS}
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in outputs.values()):
                raise ValueError(f"{did}/{cid}: regression row with non-finite outputs")
            row = {"sample_id": normalized["sample_id"], "design_id": did, "compensation_id": cid, "split": split,
                   "inputs": {k: normalized["inputs"][k] for k in INPUT_NAMES + COMP_INPUTS},
                   "sampling_metadata": normalized["sampling_metadata"],
                   "validation": {"dc_converged": validated["dc_convergence"]["status"] == "converged",
                                  "op_valid": validated["op_valid_v2"],
                                  "measurement_valid": validated["measurement_valid"],
                                  "regressor_eligible": True},
                   "outputs": outputs, "annotations": annotations(validated),
                   "policy_version": validated["policy_version"],
                   "op_policy_version": validated.get("op_policy_version"),
                   "measurement_policy_version": validated.get("measurement_policy_version"), "source": DATA_ORIGIN,
                   "run_id": self.run_id, "dataset_mode": self.cfg["project"]["dataset_mode"]}
            self.handles["regressor_jsonl"].write(dumps(row) + "\n")
            self.c["regressor_rows"] += 1
            self.per_split[split]["regressor"] += 1
            self.regressor_designs.add(did)
        self.runtime_s += float(ac.get("runtime_s") or 0)

    def _compensation_summary(self) -> dict:
        rows, cv = self.variant_rows, self.cv
        pms = [r["pm_deg"] for r in rows if r["pm_deg"] is not None]
        by_design: dict[str, list[dict]] = {}
        for r in rows:
            by_design.setdefault(r["design_id"], []).append(r)
        best = [max((r["pm_deg"] for r in rs if r["pm_deg"] is not None), default=None) for rs in by_design.values()]
        reuse = [r["dc_reuse_max_abs_diff_v"] for r in rows if r["dc_reuse_max_abs_diff_v"] is not None]
        return {
            "designs_with_variants": len(by_design),
            "variants_planned": cv["variants_planned"],
            "variants_simulated": cv["variants_simulated"],
            "ac_completed": cv["ac_completed"],
            "dc_reuse_failed": cv["dc_reuse_failed"],
            "dc_reuse_max_abs_diff_v": max(reuse) if reuse else None,
            "measurement_valid": cv["measurement_valid"],
            "regressor_rows": self.c["regressor_rows"],
            "stability_status_counts": {k.split(":", 1)[1]: v for k, v in sorted(cv.items()) if k.startswith("stability:")},
            "phase_margin_deg_trusted": _quantiles(pms),
            "phase_quality_suspect": sum(r["phase_quality_reason"] is not None for r in rows),
            "gain_peaking": _peaking_summary([(r["gain_peaking"], r["regression_eligible"]) for r in rows]),
            "near_multiple_crossing": _near_summary([(r["near_multiple_crossing"], r["stability_status"]) for r in rows]),
            "variants_pm_gt_0": sum(p > 0 for p in pms),
            "variants_pm_ge_45": sum(p >= 45 for p in pms),
            "designs_with_any_pm_gt_0": sum(b is not None and b > 0 for b in best),
            "designs_with_any_pm_ge_45": sum(b is not None and b >= 45 for b in best),
            "best_pm_per_design_deg": _quantiles([b for b in best if b is not None]),
        }

    def _count(self, normalized: dict, v: dict) -> None:
        c = self.c
        c["total_designs"] += 1
        dc = v["dc_convergence"]["status"]
        c[f"dc_{dc}"] += 1
        if dc != "converged":
            self.reasons[f"dc:{normalized['simulation']['dc'].get('status_reason') or v['dc_convergence']['reason']}"] += 1
        op = v["op_valid_v2"]
        c["op_valid" if op is True else "op_invalid" if op is False else "op_unknown"] += 1
        if op is not None and not v["classifier_eligible"]:
            c["classifier_input_invalid"] += 1
        if op is None and dc == "converged":
            for r in v["op"].get("reasons", []):
                self.reasons[f"op_unknown:{r}"] += 1
        for dev in v["op"].get("failed_transistors", []):
            self.device_failures[dev] += 1
        self.stability[v["stability_status"]] += 1
        if not self.comp_mode:                  # in compensation mode AC is measured per variant
            self.design_peaking.append((v.get("gain_peaking"), v["regression_eligible"]))
            self.design_near.append((_near_check(v), v["stability_status"]))
        if op is True and not self.comp_mode:
            c["measurement_valid_among_op_valid" if v["measurement_valid"] else "measurement_invalid_among_op_valid"] += 1
            for name, m in v["metrics"].items():
                if not m["trusted"]:
                    self.reasons[f"metric:{name}:{m['reason']}"] += 1
        if v["stability_status"] == "ambiguous_multiple_crossings":
            c["multiple_unity_crossings"] += 1
        sim = normalized["simulation"]
        self.runtime_s += float(sim["dc"].get("runtime_s") or 0) + float(sim["ac"].get("runtime_s") or 0)

    def finalize(self, extra: dict | None = None) -> dict:
        for key, fh in self.handles.items():
            fh.close()
            os.replace(self.paths[key].with_name(self.paths[key].name + ".partial"), self.paths[key])
        c = self.c
        missing = sorted(set(self.designs) - self.seen)
        summary = {
            "dataset_name": self.cfg["project"]["name"],
            "run_id": self.run_id,
            "dataset_mode": self.cfg["project"]["dataset_mode"],
            "is_template": False,
            "newly_sampled_designs": len(self.designs),
            "total_designs": c["total_designs"],
            "designs_not_simulated": missing,
            "dc_converged": c["dc_converged"],
            "dc_failed_or_unknown": c["dc_not_converged"] + c["dc_unknown"],
            "dc_not_converged": c["dc_not_converged"],
            "dc_unknown": c["dc_unknown"],
            "op_valid": c["op_valid"],
            "op_invalid": c["op_invalid"],
            "op_unknown": c["op_unknown"],
            "measurement_valid_among_op_valid": c["measurement_valid_among_op_valid"],
            "measurement_invalid_among_op_valid": c["measurement_invalid_among_op_valid"],
            "multiple_unity_crossings": c["multiple_unity_crossings"],
            "classifier_rows": c["classifier_rows"],
            "classifier_label_counts": {"0": c["classifier_label_0"], "1": c["classifier_label_1"]},
            "regressor_rows": c["regressor_rows"],
            "regression_inputs": INPUT_NAMES + (COMP_INPUTS if self.comp_mode else []),
            "per_split_counts": {s: {k: cnt[k] for k in ("designs", "classifier", "regressor")}
                                 for s, cnt in self.per_split.items()},
            "stability_status_counts": dict(sorted(self.stability.items())),
            "failed_transistor_counts": dict(sorted(self.device_failures.items(), key=lambda kv: -kv[1])),
            "failure_reason_counts": dict(sorted(self.reasons.items(), key=lambda kv: -kv[1])),
            "simulation_cpu_time_s": round(self.runtime_s, 3),
            **(extra or {}),
        }
        # Row-count invariants.
        checks = {
            "classifier rows == known OP labels": summary["classifier_rows"] == summary["op_valid"] + summary["op_invalid"] - c["classifier_input_invalid"],
            "DC statuses add up": summary["dc_converged"] + summary["dc_failed_or_unknown"] == summary["total_designs"],
            "OP labels add up": summary["op_valid"] + summary["op_invalid"] + summary["op_unknown"] == summary["total_designs"],
        }
        if self.comp_mode:
            summary["compensation"] = self._compensation_summary()
            checks.update({
                "regressor rows == eligible variants <= variants simulated":
                    summary["regressor_rows"] == sum(r["regression_eligible"] for r in self.variant_rows)
                    <= self.cv["variants_simulated"],
                "every planned variant was simulated": self.cv["variants_planned"] == self.cv["variants_simulated"],
                "regressor designs are OP-valid": self.regressor_designs <= self.op_valid_designs,
            })
        else:
            summary["gain_peaking"] = _peaking_summary(self.design_peaking)
            summary["near_multiple_crossing"] = _near_summary(self.design_near)
            checks["regressor rows <= trusted measurements <= OP valid"] = (
                summary["regressor_rows"] <= summary["measurement_valid_among_op_valid"] <= summary["op_valid"])
        summary["invariants"] = checks
        if not all(checks.values()):
            raise RuntimeError(f"row-count invariants failed: {checks}")
        write_json_atomic(self.run_dir / self.cfg["outputs"]["summary_json"], summary)
        return summary
