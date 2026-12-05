#!/usr/bin/env python3
"""Figures from results/*.csv (no hand-entered numbers)."""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
out = res / "figures"; out.mkdir(exist_ok=True)
fs = list(csv.DictReader(open(res / "fewshot_summary.csv")))
reg = list(csv.DictReader(open(res / "reg_predictions.csv")))
T = [("gain_dB", "Gain MAE (dB)"), ("log_ugbw", r"UGBW MAE ($\log_{10}$ Hz)"),
     ("pm_deg", r"PM MAE ($^\circ$)"), ("log_power", r"Power MAE ($\log_{10}\,\mu$W)")]
STYLE = {"pooled_M3": ("MLP, pooled over 15 other topologies", "C0", "o"),
         "local_ridge": ("Ridge, new topology only", "C1", "s"),
         "pooled_M1": ("Ridge, conditions only (pooled)", "C7", "^")}

fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
for ax, (t, label) in zip(axes, T):
    for m, (name, col, mk) in STYLE.items():
        pts = sorted((int(r["k"]), float(r[t])) for r in fs if r["model"] == m and r[t] not in ("", "nan"))
        pts = [(k, v) for k, v in pts if v == v and k >= (4 if m == "local_ridge" else 0)]
        x = [max(k, 0.5) for k, _ in pts]   # k=0 plotted at 0.5 on the log axis
        ax.plot(x, [v for _, v in pts], marker=mk, color=col, label=name, lw=1.4, ms=4)
    # M0 zero-shot on the same test subset as the curves (sizings 49-64 of each held-out topology)
    per = {}
    for r in reg:
        if r["model"] == "M0" and r["split"] == "unseen_topology" and int(r["sizing_id"]) >= 49 and r[f"true_{t}"] not in ("", "nan"):
            per.setdefault(r["circuit"], []).append(abs(float(r[f"true_{t}"]) - float(r[f"pred_{t}"])))
    m0 = sum(sum(v) / len(v) for v in per.values()) / len(per)
    ax.axhline(m0, color="k", ls=":", lw=1, label="Train median, zero-shot")
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    ax.set_xlabel("Sizings of new topology in training"); ax.set_ylabel(label, fontsize=8)
    ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
axes[0].legend(fontsize=6.5, loc="upper right")
fig.tight_layout()
fig.savefig(out / "fewshot_curve.pdf"); fig.savefig(out / "fewshot_curve.png", dpi=160)
print("wrote", out / "fewshot_curve.pdf")
