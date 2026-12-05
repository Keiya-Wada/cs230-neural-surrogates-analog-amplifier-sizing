#!/usr/bin/env python3
"""LaTeX tables for the report from results/summary.csv and data_summary.json. No numbers are hand-typed."""
import csv, json, sys
from pathlib import Path

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
rows = list(csv.DictReader(open(res / "summary.csv")))
data = json.load(open(res / "data_summary.json"))
MODELS = [m for m in ("M0", "M1", "M2", "M3", "M4") if any(r["model"] == m for r in rows)]
NAMES = dict(M0="Train median", M1="Ridge: conditions", M2="Ridge: + topology counts",
             M3="MLP: + counts + sizing", M4="GNN: netlist graph + sizing")
TGT = [("gain_dB", "Gain (dB)", 1), ("log_ugbw", r"UGBW ($\log_{10}$ Hz)", 3),
       ("pm_deg", r"PM ($^\circ$)", 1), ("log_power", r"Power ($\log_{10}\,\mu$W)", 3)]


def get(split, target, model):
    return next(r for r in rows if r["split"] == split and r["target"] == target and r["model"] == model)


def fmt(x, d): return f"{float(x):.{d}f}"


out = []
# Table 1: unseen topology, macro MAE with bootstrap CI; bold the best mean per column.
out += [r"\begin{table}[t]", r"\centering\small",
        r"\caption{Held-out-topology error (nested leave-one-topology-out, 16 folds). Mean absolute error per topology, "
        r"averaged over topologies; brackets give 95\% bootstrap intervals over topologies. "
        rf"{data['functional']} functional points of {data['rows']} simulated.}}",
        r"\label{tab:mt-unseen}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "c" * len(TGT) + "}", r"\toprule",
        "Model & " + " & ".join(t[1] for t in TGT) + r" \\", r"\midrule"]
best = {t: min(MODELS, key=lambda m: float(get("unseen_topology", t, m)["macro_mae"])) for t, _, _ in TGT}
for m in MODELS:
    cells = []
    for t, _, d in TGT:
        r = get("unseen_topology", t, m)
        v = fmt(r["macro_mae"], d)
        v = rf"\textbf{{{v}}}" if best[t] == m else v
        cells.append(rf"{v} \scriptsize[{fmt(r['ci95_lo'], d)}, {fmt(r['ci95_hi'], d)}]")
    out.append(f"{m} {NAMES[m]} & " + " & ".join(cells) + r" \\")
out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]

# Table 2: paired tests for topology-input models.
out += [r"\begin{table}[t]", r"\centering\small",
        r"\caption{Paired per-topology comparison against the train-median (M0) and conditions-only ridge (M1) baselines "
        r"on held-out topologies. $\Delta$: mean MAE difference (negative is better); $p$: Wilcoxon signed-rank over 16 "
        r"topologies; W: topologies where the model is better. Pre-registered success requires $\Delta<0$, a 95\% "
        r"bootstrap interval excluding 0, and $p<0.05$ against both baselines.}",
        r"\label{tab:mt-paired}", r"\begin{tabular}{ll" + "rrr" * 2 + "c}", r"\toprule",
        r"Target & Model & \multicolumn{3}{c}{vs M0} & \multicolumn{3}{c}{vs M1} & Pass \\",
        r" & & $\Delta$ & $p$ & W & $\Delta$ & $p$ & W & \\", r"\midrule"]
for t, name, d in TGT:
    for m in [m for m in MODELS if m in ("M2", "M3", "M4")]:
        r = get("unseen_topology", t, m)
        out.append(f"{name} & {m} & {float(r['vs_M0_diff']):+.{d}f} & {float(r['vs_M0_p']):.2f} & {r['vs_M0_wins']} & "
                   f"{float(r['vs_M1_diff']):+.{d}f} & {float(r['vs_M1_p']):.2f} & {r['vs_M1_wins']} & "
                   f"{'yes' if r['meets_success_criterion'] == 'True' else 'no'}" + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# Table 3: seen topology (new sizings) for context.
out += [r"\begin{table}[t]", r"\centering\small",
        r"\caption{Context: new sizings of topologies seen in training (sizings 49--64 held out for every topology). "
        r"Same metric as Table~\ref{tab:mt-unseen}.}", r"\label{tab:mt-seen}",
        r"\begin{tabular}{l" + "c" * len(TGT) + "}", r"\toprule",
        "Model & " + " & ".join(t[1] for t in TGT) + r" \\", r"\midrule"]
for m in MODELS:
    out.append(f"{m} & " + " & ".join(fmt(get("seen_topology", t, m)["macro_mae"], d) for t, _, d in TGT) + r" \\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

(res / "tables.tex").write_text("\n".join(out) + "\n")
print(f"wrote {res/'tables.tex'} for models {MODELS}")

# Table 4 (POST HOC, PROTOCOL P1): few-shot paired comparison, from fewshot_paired.json.
fp = res / "fewshot_paired.json"
if fp.exists():
    P = json.load(open(fp))
    LR = [x for x in P if x["ref"] == "local_ridge"]
    fs = {(r["model"], int(r["k"])): r for r in csv.DictReader(open(res / "fewshot_summary.csv"))}
    t4 = [r"\begin{table}[t]", r"\centering\small",
          r"\caption{\textbf{Post hoc} few-shot check (not pre-registered). $k$ random sizings of the held-out topology "
          r"(all three loads) are added to training; the test set is that topology's sizings 49--64 for every $k$. "
          r"Cells: macro MAE of the pooled MLP (M3 architecture and the fold's selected hyperparameters), then the mean "
          r"paired difference against a ridge fit only on the $k$ new sizings, with Wilcoxon $p$ over 16 topologies. "
          rf"$p$ values are uncorrected. Of the {len(LR)} tests shown, {sum(x['p'] < 0.05 / len(LR) for x in LR)} fall below the "
          rf"Bonferroni threshold {0.05 / len(LR):.4f}.}}",
          r"\label{tab:mt-fewshot}", r"\begin{tabular}{r" + "c" * len(TGT) + "}", r"\toprule",
          "$k$ & " + " & ".join(t[1] for t in TGT) + r" \\", r"\midrule"]
    for k in (0, 1, 2):
        t4.append(f"{k} & " + " & ".join(fmt(fs[("pooled_M3", k)][t], d) for t, _, d in TGT) + r" \\")
    for k in (4, 8, 16):
        cells = []
        for t, _, d in TGT:
            r = next(x for x in P if x["k"] == k and x["ref"] == "local_ridge" and x["target"] == t)
            cells.append(rf"{fmt(fs[('pooled_M3', k)][t], d)} \scriptsize(${r['mean_diff']:+.{d}f}$, $p$={r['p']:.3f})")
        t4.append(f"{k} & " + " & ".join(cells) + r" \\")
    t4 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (res / "fewshot_table.tex").write_text("\n".join(t4) + "\n")

# Macros for numbers quoted in prose, so the text never hand-types a result.
ROMAN = dict(M0="Mzero", M1="Mone", M2="Mtwo", M3="Mthree", M4="Mfour")
TN = dict(gain_dB="Gain", log_ugbw="Ugbw", pm_deg="Pm", log_power="Power")
mac = [f"% generated by make_tables.py from {res}; do not edit",
       rf"\newcommand{{\mtRows}}{{{data['rows']:,}}}".replace(",", "{,}"),
       rf"\newcommand{{\mtFunctional}}{{{data['functional']:,}}}".replace(",", "{,}"),
       rf"\newcommand{{\mtReportable}}{{{sum(v['ugbw_pm_reportable'] for v in data['per_topology'].values()):,}}}".replace(",", "{,}")]
for split, s in (("unseen_topology", "U"), ("seen_topology", "S")):
    for m in MODELS:
        for t, _, d in TGT:
            mac.append(rf"\newcommand{{\mt{s}{ROMAN[m]}{TN[t]}}}{{{fmt(get(split, t, m)['macro_mae'], d)}}}")
        cl = [r for r in rows if r["split"] == split and r["target"] == "functional" and r["model"] == m]
        if cl:
            mac.append(rf"\newcommand{{\mt{s}{ROMAN[m]}LogLoss}}{{{fmt(cl[0]['macro_mae'], 3)}}}")
for m in [m for m in MODELS if m in ("M2", "M3", "M4")]:
    for t, _, d in TGT:
        r = get("unseen_topology", t, m)
        for b in ("M0", "M1"):
            mac.append(rf"\newcommand{{\mtP{ROMAN[m]}{TN[t]}vs{ROMAN[b]}}}{{{float(r[f'vs_{b}_p']):.2f}}}")
npass = sum(r.get("meets_success_criterion") == "True" for r in rows if r["split"] == "unseen_topology")
ntest = sum(r.get("meets_success_criterion") in ("True", "False") for r in rows if r["split"] == "unseen_topology")
mac += [rf"\newcommand{{\mtNumPass}}{{{npass}}}", rf"\newcommand{{\mtNumTested}}{{{ntest}}}",
        rf"\newcommand{{\mtModelsDone}}{{{', '.join(MODELS)}}}"]
(res / "numbers.tex").write_text("\n".join(mac) + "\n")
print("wrote fewshot_table.tex and numbers.tex")
