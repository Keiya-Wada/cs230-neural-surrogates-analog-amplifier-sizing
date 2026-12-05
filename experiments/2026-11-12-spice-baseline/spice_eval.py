"""Single-design SPICE evaluator for the SPICE-only optimization baseline (task #1).

Thin wrapper around the analoggym-generator pipeline (data/generator): one call simulates ONE
ten-input design (W1..L3, Ibias, C0, C1, R0) with exactly the generator's netlists, ngspice
runner, collector and validator (OP policy 2.2.0, measurement policy 2.3.0). No simulation
logic is duplicated here.

Cost accounting: every evaluate() call is one charged "SPICE evaluation" whatever its outcome.
It runs one DC job; only OP-valid designs also run one AC job. Both job counts are recorded.

Run inside the IIC-OSIC-TOOLS container with PYTHONPATH covering data/generator/src and
data/generator/validator (see README.md).
"""
from __future__ import annotations

import json
import math
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from analoggym_generator.config_loader import load_config
from analoggym_generator.netlist_builder import circuit_context
from analoggym_generator.pipeline import process_sample, process_variant, prune_data_files
from analoggym_generator.preflight import run_preflight
from analoggym_generator.result_collector import read_dc_solution
from result_validator import ResultValidator

DESIGN_VARS = ["W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA"]
COMP_VARS = ["C0_pF", "C1_pF", "R0_ohm"]
ALL_VARS = DESIGN_VARS + COMP_VARS
METRICS = ["gain_db", "ugbw_hz", "phase_margin_deg", "power_w"]


def _snap(x: float, grid: float) -> float:
    return float(round(round(x / grid) * grid, 9))


class SpiceEvaluator:
    def __init__(self, config_path: str | Path, out_dir: str | Path, overrides: dict | None = None):
        self.cfg = load_config(str(config_path), overrides)
        with tempfile.TemporaryDirectory(prefix="spice_eval_preflight_") as tmp:
            pre = run_preflight(self.cfg, workdir=tmp)
        if not pre["passed"]:
            raise RuntimeError("generator preflight failed: " + "; ".join(pre["errors"]))
        self.preflight = {k: pre.get(k) for k in ("ngspice_version", "analoggym_commit", "ac_sign_calibrated", "warnings")}
        self.run_context = {"run_id": f"spice_baseline_{Path(out_dir).name}", "ngspice_version": pre["ngspice_version"],
                            "analoggym_commit": pre["analoggym_commit"], "ac_sign_calibrated": pre["ac_sign_calibrated"],
                            "testbench_sha256": pre["source_hashes"].get("testbench")}
        self.validator = ResultValidator.from_yaml(self.cfg["_meta"]["paths"]["validator_policy"])
        self.ctx = circuit_context(self.cfg)
        self.bias_param = self.cfg["sampling"]["variables"]["Ibias_uA"]["spice_parameter"]
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "evaluations.jsonl"
        self._lock = threading.Lock()
        self.n_evaluations = 0
        self.n_dc_jobs = 0
        self.n_ac_jobs = 0

    # ------------------------------------------------------------------
    def snap(self, x: dict) -> dict:
        """Round to the generator's grids (5 nm geometry, 1 nA bias, 1 fF caps, 1 ohm)."""
        s = self.cfg["sampling"]
        out = {k: _snap(float(x[k]), float(s["geometry_grid_um"])) for k in DESIGN_VARS[:6]}
        out["Ibias_uA"] = _snap(float(x["Ibias_uA"]), float(s["current_grid_uA"]))
        out["C0_pF"] = _snap(float(x["C0_pF"]), 0.001)
        out["C1_pF"] = _snap(float(x["C1_pF"]), 0.001)
        out["R0_ohm"] = _snap(float(x["R0_ohm"]), 1.0)
        return out

    def evaluate(self, x: dict, eval_id: str, meta: dict | None = None) -> dict:
        """Simulate one design; always returns a record (failures are recorded, never raised)."""
        x = self.snap(x)
        t0 = time.perf_counter()
        design = {"sample_id": eval_id, "sample_index": 0, "inputs": {k: x[k] for k in DESIGN_VARS},
                  "split": "train", "sampling_seed": 0, "sampling_method": "optimizer_proposal",
                  "design_origin": "new_generator_sample"}
        rec = {"eval_id": eval_id, "inputs": x, "meta": meta or {}, "dc_converged": False, "op_valid": None,
               "ac_run": False, "measurement_valid": False, "regression_eligible": False,
               "metrics": {m: None for m in METRICS}, "stability_status": None, "error": None}
        n_ac = 0
        try:
            normalized, validated = process_sample(design, self.cfg, self.out_dir, self.run_context, self.validator)
            rec["dc_converged"] = validated["dc_convergence"]["status"] == "converged"
            rec["op_valid"] = validated["op_valid_v2"]
            rec["op_failed_transistors"] = validated["op"].get("failed_transistors")
            if validated["op_valid_v2"] is True:
                art = normalized["provenance"]["artifacts"]
                dc_values = read_dc_solution(self.out_dir / art["sample_dir"] / art["dc_workdir"], self.ctx, self.bias_param)
                gm = normalized["operating_point"]["devices"]["xm23"].get("gm_s")
                variant = {"inputs": {k: x[k] for k in COMP_VARS}, "kind": "optimizer_proposal",
                           "sampling_metadata": {"gm_device": "xm23", "gm23_S": gm,
                                                 "alpha": (x["R0_ohm"] * gm) if gm else None},
                           "design_id": eval_id, "compensation_id": "comp_000", "split": "train"}
                vrec, vval = process_variant(design, variant, normalized, dc_values, self.cfg, self.out_dir, self.validator)
                n_ac = 1
                rec["ac_run"] = True
                rec["measurement_valid"] = vval["measurement_valid"]
                rec["regression_eligible"] = vval["regression_eligible"]
                rec["stability_status"] = vval["stability_status"]
                rec["metrics"] = {m: (vval["metrics"][m]["value"] if vval["metrics"][m]["trusted"] else None)
                                  for m in METRICS}
                rec["untrusted_reasons"] = {m: vval["metrics"][m].get("reason")
                                            for m in METRICS if not vval["metrics"][m]["trusted"]}
                if self.cfg["outputs"].get("keep_raw") == "failed" and vval["regression_eligible"]:
                    prune_data_files(self.out_dir / art["sample_dir"], skip=None)
        except Exception as exc:  # noqa: BLE001 - a failed evaluation is still a charged evaluation
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["wall_s"] = round(time.perf_counter() - t0, 3)
        with self._lock:
            self.n_evaluations += 1
            self.n_dc_jobs += 1
            self.n_ac_jobs += n_ac
            rec["charged_index"] = self.n_evaluations
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, allow_nan=False, default=str) + "\n")
        return rec

    def evaluate_batch(self, xs: list[dict], ids: list[str], metas: list[dict] | None = None,
                       workers: int = 8) -> list[dict]:
        metas = metas or [None] * len(xs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda a: self.evaluate(*a), zip(xs, ids, metas)))


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)
