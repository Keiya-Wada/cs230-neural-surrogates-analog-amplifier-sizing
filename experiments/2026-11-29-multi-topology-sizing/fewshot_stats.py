#!/usr/bin/env python3
"""POST HOC (PROTOCOL.md P1): paired per-topology stats for pooled_M3 vs local_ridge and pooled_M1 at k in {4, 8, 16}.

Reads results/fewshot_predictions.csv and writes results/fewshot_paired.json. Same paired test as summarize.py
(mean difference, 10,000-resample bootstrap CI over topologies, Wilcoxon signed-rank). Uncorrected for the
24 comparisons made here.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

TARGETS = ("gain_dB", "log_ugbw", "pm_deg", "log_power")
B = 10_000


def per_topology(rows, model, k, target):
    acc = defaultdict(list)
    for r in rows:
        if r["model"] == model and int(r["k"]) == k:
            t, p = float(r[f"true_{target}"]), float(r[f"pred_{target}"])
            if np.isfinite(t):
                acc[r["topology"]].append(abs(t - p))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def main():
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    rows = list(csv.DictReader(open(res / "fewshot_predictions.csv")))
    rng = np.random.default_rng(0)
    out = []
    for k in (4, 8, 16):
        for ref in ("local_ridge", "pooled_M1"):
            for t in TARGETS:
                a, b = per_topology(rows, "pooled_M3", k, t), per_topology(rows, ref, k, t)
                keys = sorted(set(a) & set(b))
                d = np.array([a[x] - b[x] for x in keys])
                boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                out.append(dict(k=k, ref=ref, target=t, n=len(keys), mean_diff=float(d.mean()),
                                ci95=[float(lo), float(hi)], p=float(wilcoxon(d).pvalue), wins=int((d < 0).sum())))
    (res / "fewshot_paired.json").write_text(json.dumps(out, indent=1))
    for r in out:
        print(r["k"], r["ref"], r["target"], f"{r['mean_diff']:+.3f}", f"p={r['p']:.4f}", f"wins={r['wins']}/{r['n']}")


if __name__ == "__main__":
    main()
