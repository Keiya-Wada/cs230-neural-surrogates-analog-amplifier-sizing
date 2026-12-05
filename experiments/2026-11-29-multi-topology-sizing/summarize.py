#!/usr/bin/env python3
"""Tables and paired statistics from evaluate.py output (PROTOCOL.md §4)."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

TARGETS = ("gain_dB", "log_ugbw", "pm_deg", "log_power")
UNITS = dict(gain_dB="dB", log_ugbw="log10 Hz", pm_deg="deg", log_power="log10 uW")
MODELS = ("M0", "M1", "M2", "M3", "M4")
B = 10_000


def per_topology_mae(rows, target):
    acc = defaultdict(list)
    for r in rows:
        t, p = float(r[f"true_{target}"]), float(r[f"pred_{target}"])
        if math.isfinite(t):
            acc[r["circuit"]].append(abs(t - p))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def per_topology_logloss(rows):
    acc = defaultdict(list)
    for r in rows:
        y, p = int(r["true_functional"]), min(max(float(r["p_functional"]), 1e-6), 1 - 1e-6)
        acc[r["circuit"]].append(-(y * math.log(p) + (1 - y) * math.log(1 - p)))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def per_topology_acc(rows):
    acc = defaultdict(list)
    for r in rows:
        acc[r["circuit"]].append(int(float(r["p_functional"]) >= 0.5) == int(r["true_functional"]))
    return {c: float(np.mean(v)) for c, v in acc.items()}


def paired(a, b, rng):
    """a, b: per-topology dicts. Returns mean(a-b), 95% bootstrap CI, Wilcoxon p, n topologies."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return dict(mean_diff=float(d.mean()), ci95=[float(lo), float(hi)], wilcoxon_p=p, n=len(keys),
                wins=int((d < 0).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=Path, required=True)
    c = ap.parse_args(); rng = np.random.default_rng(0)
    reg = list(csv.DictReader(open(c.res / "reg_predictions.csv")))
    cls_path = c.res / "cls_predictions.csv"
    cls = list(csv.DictReader(open(cls_path))) if cls_path.exists() else []
    out, table = {}, []
    for split in ("unseen_topology", "seen_topology"):
        for target in TARGETS:
            per = {m: per_topology_mae([r for r in reg if r["split"] == split and r["model"] == m], target) for m in MODELS}
            per = {m: v for m, v in per.items() if v}
            for m, v in per.items():
                vals = np.array(list(v.values()))
                boots = vals[rng.integers(0, len(vals), (B, len(vals)))].mean(1)
                row = dict(split=split, target=target, unit=UNITS[target], model=m, topologies=len(vals),
                           macro_mae=vals.mean(), ci95_lo=np.percentile(boots, 2.5), ci95_hi=np.percentile(boots, 97.5),
                           median_topology=np.median(vals), worst_topology=vals.max())
                if split == "unseen_topology" and m in ("M2", "M3", "M4"):
                    s0, s1 = paired(v, per["M0"], rng), paired(v, per["M1"], rng)
                    row.update(vs_M0_diff=s0["mean_diff"], vs_M0_ci=s0["ci95"], vs_M0_p=s0["wilcoxon_p"], vs_M0_wins=s0["wins"],
                               vs_M1_diff=s1["mean_diff"], vs_M1_ci=s1["ci95"], vs_M1_p=s1["wilcoxon_p"], vs_M1_wins=s1["wins"])
                    # PROTOCOL §4: lower macro MAE than M0 and M1, paired CI excludes 0, Wilcoxon p < 0.05 (both).
                    row["meets_success_criterion"] = all(s["mean_diff"] < 0 and s["ci95"][1] < 0 and s["wilcoxon_p"] < 0.05
                                                         for s in (s0, s1))
                table.append(row)
            if split == "unseen_topology":
                out.setdefault("per_topology", {})[target] = per
    if cls:
        for split in ("unseen_topology", "seen_topology"):
            for m in MODELS:
                sub = [r for r in cls if r["split"] == split and r["model"] == m]
                if not sub: continue
                ll, acc = per_topology_logloss(sub), per_topology_acc(sub)
                table.append(dict(split=split, target="functional", unit="log loss", model=m, topologies=len(ll),
                                  macro_mae=np.mean(list(ll.values())), median_topology=np.median(list(ll.values())),
                                  worst_topology=max(ll.values()), accuracy=np.mean(list(acc.values()))))
    fields = sorted({k for r in table for k in r}, key=lambda k: list(table[0]).index(k) if k in table[0] else 99)
    with (c.res / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(table)
    (c.res / "per_topology.json").write_text(json.dumps(out, indent=1))
    for r in table:
        extra = f"  vs M0 {r['vs_M0_diff']:+.3f} p={r['vs_M0_p']:.3g} | vs M1 {r['vs_M1_diff']:+.3f} p={r['vs_M1_p']:.3g} | pass={r['meets_success_criterion']}" if "vs_M0_diff" in r else ""
        print(f"{r['split']:16s} {r['target']:11s} {r['model']} {r['macro_mae']:.3f}{extra}")


if __name__ == "__main__":
    main()
