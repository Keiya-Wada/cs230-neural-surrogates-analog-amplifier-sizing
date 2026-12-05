#!/usr/bin/env python3
"""Statistics and LaTeX for the Ckt-Bench-101 check (PROTOCOL.md §3). No hand-typed numbers."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
TARGETS = ("gain", "pm", "log_bw")
TNAME = dict(gain="Gain", pm="PM", log_bw=r"$\log_{10}$ BW")
MODELS = ("M0", "M1", "M2", "M3", "M4")
NAMES = dict(M0="Train median", M1="Ridge: pooled values", M2="Ridge: topology counts",
             M3="MLP: counts + per-type values", M4="GNN: device graph")
B = 10_000
rng = np.random.default_rng(0)
pred = list(csv.DictReader(open(res / "predictions.csv")))
data = json.load(open(res / "data_summary.json"))


def per_topology(split, model, t):
    acc = defaultdict(list)
    for r in pred:
        if r["split"] == split and r["model"] == model:
            y = float(r[f"true_{t}"])
            if np.isfinite(y): acc[r["topology"]].append(abs(y - float(r[f"pred_{t}"])))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def boot(v):
    b = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


summary = []
for split in ("unseen_topology", "seen_topology"):
    for t in TARGETS:
        per = {m: per_topology(split, m, t) for m in MODELS}
        for m in MODELS:
            v = np.array(list(per[m].values())); lo, hi = boot(v)
            row = dict(split=split, target=t, model=m, topologies=len(v), macro_mae=v.mean(), ci95_lo=lo, ci95_hi=hi)
            if split == "unseen_topology" and m in ("M2", "M3", "M4"):
                ok = True
                for base in ("M0", "M1"):
                    keys = sorted(set(per[m]) & set(per[base]))
                    d = np.array([per[m][k] - per[base][k] for k in keys]); dlo, dhi = boot(d)
                    p = float(wilcoxon(d).pvalue)
                    row.update({f"vs_{base}_diff": d.mean(), f"vs_{base}_lo": dlo, f"vs_{base}_hi": dhi, f"vs_{base}_p": p,
                                f"vs_{base}_wins": int((d < 0).sum())})
                    ok &= d.mean() < 0 and dhi < 0 and p < 0.05
                row["meets_success_criterion"] = ok
            summary.append(row)
fields = list(dict.fromkeys(k for r in summary for k in r))
with (res / "summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
for r in summary:
    ex = (f"  vs M0 {r['vs_M0_diff']:+.4f} p={r['vs_M0_p']:.2g} | vs M1 {r['vs_M1_diff']:+.4f} p={r['vs_M1_p']:.2g} | pass={r['meets_success_criterion']}"
          if "vs_M0_diff" in r else "")
    print(f"{r['split']:16s} {r['target']:7s} {r['model']} {r['macro_mae']:.4f}{ex}")

# learning curve: mean over folds and draws, per (model, n_topo, target)
curve = list(csv.DictReader(open(res / "curve.csv"))) if (res / "curve.csv").exists() else []
cs = []
if curve:
    groups = defaultdict(list); full = {}
    for r in curve:
        n = int(r["n_topo"]); key = n if n <= 960 else "all"
        groups[(r["model"], key, r["target"])].append(float(r["macro_mae"]))
    for (m, n, t), v in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][2], 10**9 if kv[0][1] == "all" else kv[0][1])):
        cs.append(dict(model=m, n_topo=n, target=t, runs=len(v), mean=float(np.mean(v)), sd=float(np.std(v))))
    with (res / "curve_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cs[0])); w.writeheader(); w.writerows(cs)
    for r in cs: print(f"curve {r['model']} N={r['n_topo']!s:>4} {r['target']:7s} {r['mean']:.4f} ± {r['sd']:.4f} ({r['runs']})")

# LaTeX
def get(split, t, m): return next(r for r in summary if r["split"] == split and r["target"] == t and r["model"] == m)


out = [r"\begin{table}[t]", r"\centering\small",
       rf"\caption{{Ckt-Bench-101 (behavioral op-amps, third-party Spectre labels in the benchmark's units). Held-out-topology "
       rf"mean absolute error, averaged over {data['topologies']:,} topologies (5-fold grouped split); brackets: 95\% bootstrap "
       rf"interval over topologies. {data['bw_missing']} circuits at the bandwidth floor are excluded from BW only.}}".replace(",", "{,}"),
       r"\label{tab:ocb-unseen}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "c" * len(TARGETS) + "c}", r"\toprule",
       "Model & " + " & ".join(TNAME[t] for t in TARGETS) + r" & Seen-topology gain \\", r"\midrule"]
best = {t: min(MODELS, key=lambda m: get("unseen_topology", t, m)["macro_mae"]) for t in TARGETS}
for m in MODELS:
    cells = []
    for t in TARGETS:
        r = get("unseen_topology", t, m); v = f"{r['macro_mae']:.3f}"
        cells.append((rf"\textbf{{{v}}}" if best[t] == m else v) + rf" \scriptsize[{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]")
    out.append(f"{m} {NAMES[m]} & " + " & ".join(cells) + f" & {get('seen_topology', 'gain', m)['macro_mae']:.3f}" + r" \\")
out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
npass = sum(bool(r.get("meets_success_criterion")) for r in summary)
mac = [f"% generated by summarize.py from {res}; do not edit",
       rf"\newcommand{{\ocbCircuits}}{{{data['circuits']:,}}}".replace(",", "{,}"),
       rf"\newcommand{{\ocbTopologies}}{{{data['topologies']:,}}}".replace(",", "{,}"),
       rf"\newcommand{{\ocbBwMissing}}{{{data['bw_missing']}}}",
       rf"\newcommand{{\ocbNumPass}}{{{npass}}}",
       rf"\newcommand{{\ocbNumTested}}{{{sum('meets_success_criterion' in r for r in summary)}}}"]
R = dict(M0="Mzero", M1="Mone", M2="Mtwo", M3="Mthree", M4="Mfour"); TT = dict(gain="Gain", pm="Pm", log_bw="Bw")
for m in MODELS:
    for t in TARGETS:
        mac.append(rf"\newcommand{{\ocbU{R[m]}{TT[t]}}}{{{get('unseen_topology', t, m)['macro_mae']:.3f}}}")
        mac.append(rf"\newcommand{{\ocbS{R[m]}{TT[t]}}}{{{get('seen_topology', t, m)['macro_mae']:.3f}}}")
for r in cs:
    n = "All" if r["n_topo"] == "all" else {15: "Fifteen", 60: "Sixty", 240: "TwoForty", 960: "NineSixty"}[r["n_topo"]]
    mac.append(rf"\newcommand{{\ocbC{R[r['model']]}{TT[r['target']]}{n}}}{{{r['mean']:.3f}}}")
(res / "tables.tex").write_text("\n".join(out) + "\n"); (res / "numbers.tex").write_text("\n".join(mac) + "\n")

# figure: learning curve
if cs:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    alln = max(int(r["n_topo"]) for r in curve)
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.7))
    sty = dict(M0=("M0 median", "#9c9c9c", "x"), M1=("M1 ridge (no topology)", "#5a5a5a", "^"), M3=("M3 MLP + sizing", "#257de0", "o"), M4=("M4 GNN", "#f47230", "s"))
    for ax, t in zip(axes, TARGETS):
        for m, (lab, col, mk) in sty.items():
            pts = [(alln if r["n_topo"] == "all" else r["n_topo"], r["mean"], r["sd"]) for r in cs if r["model"] == m and r["target"] == t]
            pts.sort(); x, y, e = zip(*pts)
            ax.errorbar(x, y, yerr=e, label=lab, color=col, marker=mk, ms=4, lw=1.3, capsize=2)
        ax.axvline(15, color="0.6", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("Training topologies"); ax.set_ylabel(f"Held-out MAE ({t})", fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6.5)
    fig.tight_layout(); (res / "figures").mkdir(exist_ok=True)
    fig.savefig(res / "figures/ocb_learning_curve.pdf"); fig.savefig(res / "figures/ocb_learning_curve.png", dpi=160)
print("wrote tables.tex, numbers.tex" + (", curve figure" if cs else ""))
