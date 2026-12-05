"""Cross-check: does ngspice 47 (IIC-OSIC-TOOLS image) reproduce the committed ngspice 44.2 run?

Re-simulates a fixed random subset of run 20261027T174038Z_cfd2124fc2 (config nmcnr_v1_1000.yaml,
whose conditions equal nmcnr_v2_5000.yaml except seeds) and compares OP labels and the four
regression outputs with the recorded values. Read-only on the committed data.

Usage (inside the container, from data/generator):
  python3 ../../experiments/2026-11-12-spice-baseline/crosscheck_ngspice.py OUT_DIR [N_REG] [N_CLS]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spice_eval import ALL_VARS, DESIGN_VARS, SpiceEvaluator  # noqa: E402

RUN = HERE.parents[1] / "data/generated/20261027T174038Z_cfd2124fc2/ml"
CONFIG = HERE.parents[1] / "data/generator/config/nmcnr_v1_1000.yaml"


def main() -> None:
    out = Path(sys.argv[1])
    n_reg = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    n_cls = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    rng = random.Random(20261112)
    reg = [json.loads(l) for l in (RUN / "regressor.jsonl").open()]
    cls = [json.loads(l) for l in (RUN / "classifier.jsonl").open()]
    reg_pick = rng.sample(reg, n_reg)
    invalid = [r for r in cls if r["op_label"] == 0]
    valid = [r for r in cls if r["op_label"] == 1]
    cls_pick = rng.sample(invalid, n_cls // 2) + rng.sample(valid, n_cls - n_cls // 2)

    ev = SpiceEvaluator(CONFIG, out)
    print("preflight:", ev.preflight, flush=True)
    xs, ids, metas = [], [], []
    for r in reg_pick:
        xs.append(r["inputs"]); ids.append(f"reg_{r['sample_id']}"); metas.append({"recorded": r["outputs"], "kind": "reg"})
    for r in cls_pick:
        # classifier rows have no compensation inputs; use the AnalogGym reference network
        x = {**{k: r["inputs"][k] for k in DESIGN_VARS}, "C0_pF": 5.0, "C1_pF": 3.0, "R0_ohm": 10000.0}
        xs.append(x); ids.append(f"cls_{r['sample_id']}"); metas.append({"recorded_op_label": r["op_label"], "kind": "cls"})
    recs = ev.evaluate_batch(xs, ids, metas, workers=8)

    rows, label_agree, worst = [], 0, {"gain_db": 0.0, "ugbw_rel": 0.0, "pm_deg": 0.0, "power_rel": 0.0}
    for rec in recs:
        m = rec["meta"]
        if m["kind"] == "cls":
            ok = (rec["op_valid"] is True) == bool(m["recorded_op_label"])
            label_agree += ok
            rows.append({"id": rec["eval_id"], "recorded_op": m["recorded_op_label"], "new_op": rec["op_valid"], "agree": ok})
            continue
        r, n = m["recorded"], rec["metrics"]
        if not rec["regression_eligible"]:
            rows.append({"id": rec["eval_id"], "new_regression_eligible": False, "op_valid": rec["op_valid"],
                         "error": rec["error"], "untrusted": rec.get("untrusted_reasons")})
            continue
        d = {"gain_db": abs(n["gain_db"] - r["gain_db"]),
             "ugbw_rel": abs(n["ugbw_hz"] / r["ugbw_hz"] - 1),
             "pm_deg": abs(n["phase_margin_deg"] - r["phase_margin_deg"]),
             "power_rel": abs(n["power_w"] / r["power_w"] - 1)}
        for k in worst:
            worst[k] = max(worst[k], d[k])
        rows.append({"id": rec["eval_id"], **{f"abs_diff_{k}": v for k, v in d.items()}})
    n_reg_ok = sum(1 for r in rows if "abs_diff_gain_db" in r)
    summary = {"ngspice_new": ev.preflight["ngspice_version"], "reference_run": "20261027T174038Z_cfd2124fc2 (ngspice 44.2)",
               "regression_rows_checked": n_reg, "regression_rows_reproduced_eligible": n_reg_ok,
               "max_abs_diff": worst, "op_label_checked": len(cls_pick), "op_label_agree": label_agree,
               "rows": rows}
    (out / "crosscheck_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
