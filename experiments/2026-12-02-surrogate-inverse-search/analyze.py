"""Analyze a run directory as fixed in PROTOCOL.md (no simulation).

Usage (repo root): <venv>/bin/python -I experiments/2026-12-02-surrogate-inverse-search/analyze.py RUN_DIR [RUN_DIR ...]
  (runs/full_01 runs/bo_01; every runs.jsonl below each directory is read)
Writes into results/: results_per_run.csv, results_summary.csv, stats.json, reproduction.json,
figures/search_cost.{pdf,png}, tables.tex, numbers.tex.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "2026-11-12-spice-baseline"
OUT = HERE / "results"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
TARGETS = ["L0_relaxed10", "L1", "L2", "L3", "L4_balanced", "fast", "high_gain"]
TLAB = {"L0_relaxed10": "L0", "L1": "L1", "L2": "L2", "L3": "L3", "L4_balanced": "L4 Balanced",
        "fast": "Fast", "high_gain": "High gain"}
ARMS = ["random", "cem", "bo", "inverse_scratch", "inverse_pretrained"]
ALAB = {"random": "Random search", "cem": "CEM", "bo": "Bayesian optimization", "inverse_scratch": "Surrogate inverse, no pretraining",
        "inverse_pretrained": "Surrogate inverse, pretrained"}
COL = {"random": "#9c9c9c", "cem": "#5a5a5a", "bo": "#00b894", "inverse_scratch": "#257de0", "inverse_pretrained": "#f47230"}
CENSOR = 129
SHORT = {"random": "Random", "cem": "CEM", "bo": "BO", "inverse_scratch": "Inverse (scratch)",
         "inverse_pretrained": "Inverse (pretrained)"}

runs = [json.loads(l) for d in sys.argv[1:] for f in sorted(Path(d).rglob("runs.jsonl")) for l in f.open()]
R = {(r["target"], r["optimizer"], r["seed"]): r for r in runs}
seeds = sorted({r["seed"] for r in runs})


def cost(r):
    return r["evals_to_first_success"] if r["success"] else CENSOR


# ---- per run
fields = ["target", "optimizer", "seed", "success", "evals_to_first_success", "charged_evaluations", "ac_jobs",
          "op_valid", "regression_eligible", "best_violation", "wall_s", "spice_s", "surrogate_s", "best_eval_id"]
with (OUT / "results_per_run.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader()
    for t in TARGETS:
        for a in ARMS:
            for s in seeds:
                if (t, a, s) in R:
                    r = R[(t, a, s)]; w.writerow({**r, "best_violation": round(r["best_violation"], 4)})

# ---- summary
summ = []
for t in TARGETS + ["ALL"]:
    for a in ARMS:
        rs = [R[k] for k in R if k[1] == a and (t == "ALL" or k[0] == t)]
        if not rs:
            continue
        c = np.array([cost(r) for r in rs])
        summ.append({"target": t, "arm": a, "runs": len(rs), "solved": sum(r["success"] for r in rs),
                     "median_cost": float(np.median(c)), "mean_cost_censored129": round(float(c.mean()), 2),
                     "charged_total": sum(r["charged_evaluations"] for r in rs),
                     "op_valid_frac": round(sum(r["op_valid"] for r in rs) / sum(r["charged_evaluations"] for r in rs), 3),
                     "spice_s_total": round(sum(r["spice_s"] for r in rs), 1),
                     "surrogate_s_total": round(sum(r["surrogate_s"] for r in rs), 1)})
with (OUT / "results_summary.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
S = {(x["target"], x["arm"]): x for x in summ}


# ---- tests (PROTOCOL: Fisher exact on solved; stratified permutation on censored cost)
def compare(a, b, n_perm=10000):
    ca = {t: np.array([cost(R[(t, a, s)]) for s in seeds]) for t in TARGETS}
    cb = {t: np.array([cost(R[(t, b, s)]) for s in seeds]) for t in TARGETS}
    obs = np.mean(np.concatenate([ca[t] for t in TARGETS])) - np.mean(np.concatenate([cb[t] for t in TARGETS]))
    rng = np.random.default_rng(0)
    null = np.empty(n_perm)
    for i in range(n_perm):
        d = []
        for t in TARGETS:
            pool = np.concatenate([ca[t], cb[t]]); rng.shuffle(pool)
            d.append(pool[:len(ca[t])].sum() - pool[len(ca[t]):].sum())
        null[i] = np.sum(d) / (len(seeds) * len(TARGETS))
    p_perm = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
    sa, sb = S[("ALL", a)]["solved"], S[("ALL", b)]["solved"]
    n = len(seeds) * len(TARGETS)
    _, p_f = fisher_exact([[sa, n - sa], [sb, n - sb]])
    per_t = {t: {"mean_cost_a": float(ca[t].mean()), "mean_cost_b": float(cb[t].mean()),
                 "solved_a": int((ca[t] < CENSOR).sum()), "solved_b": int((cb[t] < CENSOR).sum())} for t in TARGETS}
    return {"a": a, "b": b, "solved_a": sa, "solved_b": sb, "n_runs_each": n, "fisher_p": float(p_f),
            "mean_cost_a": float(np.mean(np.concatenate(list(ca.values())))),
            "mean_cost_b": float(np.mean(np.concatenate(list(cb.values())))),
            "mean_cost_diff": float(obs), "perm_p": float(p_perm), "per_target": per_t}


stats = {"primary": compare("inverse_pretrained", "cem"),
         "secondary": [compare("inverse_pretrained", "inverse_scratch"), compare("inverse_scratch", "cem")],
         "amendment_A1": [compare("inverse_pretrained", "bo"), compare("inverse_scratch", "bo")],
         "censor_value": CENSOR, "seeds": seeds}
(OUT / "stats.json").write_text(json.dumps(stats, indent=1))

# ---- reproduction check vs committed baseline (seeds 0-2, random/cem)
committed = {(r["target"], r["optimizer"], int(r["seed"])): r for r in csv.DictReader((BASE / "results_per_run.csv").open())}
rep = []
for (t, a, s), c in committed.items():
    if (t, a, s) in R:
        m = R[(t, a, s)]
        cf = int(c["evals_to_first_success"]) if c["evals_to_first_success"] else None
        rep.append({"target": t, "optimizer": a, "seed": s, "committed": cf, "now": m["evals_to_first_success"],
                    "match": cf == m["evals_to_first_success"] and (c["success"] == "True") == m["success"]})
(OUT / "reproduction.json").write_text(json.dumps({"n": len(rep), "n_match": sum(x["match"] for x in rep),
                                                    "rows": rep}, indent=1))

# ---- figure: cumulative fraction solved vs charged evaluations
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig = plt.figure(figsize=(7.2, 2.7))
gs = fig.add_gridspec(2, 5, width_ratios=[2.2, 1, 1, 1, 1], wspace=.35, hspace=.55)
ax0 = fig.add_subplot(gs[:, 0])
grid = np.arange(0, 129)
for a in ARMS:
    c = np.array([cost(R[(t, a, s)]) for t in TARGETS for s in seeds])
    ax0.step(grid, [(c <= g).mean() for g in grid], where="post", color=COL[a], lw=2, label=ALAB[a])
ax0.set_xlabel("Charged SPICE evaluations"); ax0.set_ylabel("Fraction of runs solved\n(7 targets x %d seeds)" % len(seeds))
ax0.set_xlim(0, 128); ax0.set_ylim(0, 1); ax0.set_xticks([0, 16, 32, 64, 96, 128]); ax0.grid(color="#e4e4e4", lw=.6)
for i, t in enumerate(TARGETS):
    ax = fig.add_subplot(gs[i // 4, 1 + i % 4]) if i < 4 else fig.add_subplot(gs[1, 1 + (i - 4)])
    for a in ARMS:
        c = np.array([cost(R[(t, a, s)]) for s in seeds])
        ax.step(grid, [(c <= g).mean() for g in grid], where="post", color=COL[a], lw=1.3)
    ax.set_title(TLAB[t], fontsize=7.5); ax.set_xlim(0, 128); ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 64, 128]); ax.set_yticks([0, 1]); ax.tick_params(labelsize=6.5); ax.grid(color="#e4e4e4", lw=.5)
axl = fig.add_subplot(gs[1, 4]); axl.axis("off")
h, l = ax0.get_legend_handles_labels()
axl.legend(h, l, frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(-.15, .5))
fig.savefig(OUT / "figures/search_cost.pdf", bbox_inches="tight"); fig.savefig(OUT / "figures/search_cost.png", dpi=200, bbox_inches="tight")

# ---- LaTeX table + macros
def cell(t, a):
    x = S[(t, a)]
    med = "--" if x["solved"] * 2 <= x["runs"] and x["median_cost"] == CENSOR else f"{x['median_cost']:g}"
    return f"{x['solved']}/{x['runs']} ({med})"


lines = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Runs solved out of %d seeds, with the median number of charged SPICE evaluations to the first passing design in parentheses (unsolved runs count as $>128$; -- means the median run was unsolved). Budget 128 evaluations in batches of 16.}" % len(seeds),
         r"\label{tab:search}", r"\begin{tabular}{l" + "c" * len(ARMS) + "}", r"\toprule",
         "Target & " + " & ".join(SHORT[a] for a in ARMS) + r"\\", r"\midrule"]
for t in TARGETS + ["ALL"]:
    lines.append(("All 7 targets" if t == "ALL" else TLAB[t]) + " & " + " & ".join(cell(t, a) for a in ARMS) + r"\\")
    if t == TARGETS[-1]:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tables.tex").write_text("\n".join(lines) + "\n")

P, SEC = stats["primary"], stats["secondary"]
mac = {"srSeeds": len(seeds), "srRuns": len(seeds) * len(TARGETS)}
for a, k in [("random", "Rand"), ("cem", "Cem"), ("bo", "Bo"), ("inverse_scratch", "Scr"), ("inverse_pretrained", "Pre")]:
    mac[f"sr{k}Solved"] = S[("ALL", a)]["solved"]
    mac[f"sr{k}Median"] = f"{S[('ALL', a)]['median_cost']:g}"
    mac[f"sr{k}Mean"] = f"{S[('ALL', a)]['mean_cost_censored129']:.1f}"
mac.update({"srPrimFisherP": f"{P['fisher_p']:.2g}", "srPrimPermP": f"{P['perm_p']:.2g}",
            "srPreScrFisherP": f"{SEC[0]['fisher_p']:.2g}", "srPreScrPermP": f"{SEC[0]['perm_p']:.2g}",
            "srScrCemFisherP": f"{SEC[1]['fisher_p']:.2g}", "srScrCemPermP": f"{SEC[1]['perm_p']:.2g}"})
A1 = stats["amendment_A1"]
mac.update({"srPreBoFisherP": f"{A1[0]['fisher_p']:.2g}", "srPreBoPermP": f"{A1[0]['perm_p']:.2g}",
            "srScrBoFisherP": f"{A1[1]['fisher_p']:.2g}", "srScrBoPermP": f"{A1[1]['perm_p']:.2g}"})
rp = json.loads((OUT / "reproduction.json").read_text())
mac.update({"srRepN": rp["n"], "srRepMatch": rp["n_match"]})
(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(json.dumps({k: (v if not isinstance(v, dict) else None) for k, v in P.items() if k != "per_target"}, indent=1))
print("reproduction", rp["n_match"], "/", rp["n"])
for x in summ:
    if x["target"] == "ALL":
        print(x)
