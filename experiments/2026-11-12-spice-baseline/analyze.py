"""Summarize a baseline run directory into committed CSVs and a plot (no simulation).

Usage: python3 analyze.py runs/full_01
Writes next to this script: results_per_run.csv, results_summary.csv, success_by_target.png,
best_designs.csv (first passing design per successful run).
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
run_dir = Path(sys.argv[1])
proto = json.loads((run_dir / "protocol.frozen.json").read_text())
order = [t["id"] for t in proto["targets"]["list"]]
archive = {t["id"]: t["archive_rows_passing"] for t in proto["targets"]["list"]}
runs = [json.loads(l) for l in (run_dir / "runs.jsonl").open()]
evals = {}
for f in run_dir.glob("cl*/evaluations.jsonl"):
    for l in f.open():
        e = json.loads(l)
        evals[e["eval_id"]] = e

fields = ["target", "optimizer", "seed", "success", "evals_to_first_success", "charged_evaluations",
          "dc_jobs", "ac_jobs", "op_valid", "regression_eligible", "best_violation", "wall_s", "best_eval_id"]
with (HERE / "results_per_run.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in sorted(runs, key=lambda r: (order.index(r["target"]), r["optimizer"], r["seed"])):
        w.writerow({**r, "best_violation": round(r["best_violation"], 4)})

summary = []
for t in order:
    for opt in ("random", "cem"):
        rs = [r for r in runs if r["target"] == t and r["optimizer"] == opt]
        if not rs:
            continue
        ok = [r["evals_to_first_success"] for r in rs if r["success"]]
        summary.append({"target": t, "archive_rows_passing": archive[t], "optimizer": opt,
                        "seeds": len(rs), "successes": len(ok),
                        "evals_to_first_success": ";".join(str(x) for x in ok) or "-",
                        "median_evals_to_success_if_solved": st.median(ok) if ok else "-",
                        "charged_evaluations_total": sum(r["charged_evaluations"] for r in rs),
                        "op_valid_fraction": round(sum(r["op_valid"] for r in rs) / sum(r["charged_evaluations"] for r in rs), 3),
                        "best_violation_unsolved": ";".join(f"{r['best_violation']:.3f}" for r in rs if not r["success"]) or "-"})
with (HERE / "results_summary.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)

with (HERE / "best_designs.csv").open("w", newline="") as fh:
    w = None
    for r in sorted(runs, key=lambda r: (order.index(r["target"]), r["optimizer"], r["seed"])):
        if not r["success"]:
            continue
        e = evals[r["best_eval_id"]]
        m = e["metrics"]
        row = {"target": r["target"], "optimizer": r["optimizer"], "seed": r["seed"], "eval_id": e["eval_id"],
               **e["inputs"], "gain_db": round(m["gain_db"], 3), "ugbw_mhz": round(m["ugbw_hz"] / 1e6, 4),
               "pm_deg": round(m["phase_margin_deg"], 3), "power_uw": round(m["power_w"] * 1e6, 3),
               "stability_status": e["stability_status"]}
        if w is None:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
        w.writerow(row)

# plot: successes out of 3 seeds per target, random vs CEM
fig, ax = plt.subplots(figsize=(9, 3.6))
x = range(len(order))
for k, (opt, color) in enumerate((("random", "#8c8c8c"), ("cem", "#1b7f79"))):
    vals = [next((s["successes"] for s in summary if s["target"] == t and s["optimizer"] == opt), 0) for t in order]
    ax.bar([i + (k - 0.5) * 0.38 for i in x], vals, width=0.38, color=color, label=opt.upper() if opt == "cem" else "Random")
ax.set_xticks(list(x))
ax.set_xticklabels([f"{t}\n(archive {archive[t] if archive[t] is not None else 'n/a'})" for t in order], fontsize=7.5)
ax.set_yticks([0, 1, 2, 3])
ax.set_ylabel("seeds solved (of 3)")
ax.set_title("SPICE-only search, 128-evaluation budget per run (ngspice, nominal TT)", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "success_by_target.png", dpi=160)
print(json.dumps(summary, indent=1))
