# Multi-topology sizing study (2026-11-29)

**Question:** Given an amplifier's topology and its device sizing, can a model predict gain, UGBW, PM and power for a topology it never saw in training?

The protocol is in [PROTOCOL.md](PROTOCOL.md). It was pre-registered before any data existed, and its deviations D1–D5 and the post hoc check P1 are listed in §6. Schematics of the amplifiers are in topology-schematics.

## Status (2026-11-30 UTC)
- **Simulation and audit:** done. See `run-40/`, `run-80/` and `audited.csv`.
- **M0–M3:** done, results in `results/summary_M0-M3.txt`. None of the 8 topology-input model–target pairs meets the pre-registered success criterion.
- **Post hoc few-shot check (P1):** done. See `results/fewshot_*` and `results/figures/fewshot_curve.pdf`.
- **M4 (graph network):** done (2026-11-30 12:00 UTC), results in `results/summary.txt`. None of the 12 topology-input model–target pairs (M2–M4) meets the pre-registered success criterion. Report tables were regenerated with `sync_report.sh`.

## Reproduce
Requirements: Python 3.11 with numpy, scipy, scikit-learn, torch, pyyaml and matplotlib in `.venv/`. You also need AnalogGym-Opt `10093e3` in `ext/upstream` and ngspice 44.2 in `ext/ngspice`. Both are gitignored; see PROTOCOL D3.

```sh
./pipeline.sh          # sweep audit -> evaluate M0-M4 -> summarize (hours; M4 dominates)
.venv/bin/python -I fewshot.py --data audited.csv --sizings run-40/sizings.csv --upstream ext/upstream --res results
./sync_report.sh       # stats, tables, macros, figure -> $REPORT_GENERATED_DIR/multi-topology/
```

| File | Role |
|---|---|
| `sweep_sizing.py` | Samples sizings and runs ngspice. Writes `results.csv`, `sizings.csv` and `input-manifest.csv`. |
| `finalize_sizing.py` | Flags non-unique crossings and merges the 80-ppd repeats. |
| `features.py` | Netlist parsing, count features, the 22-value sizing summary, and the device/net graph. |
| `evaluate.py` | Models M0–M4, nested LOTO and seen-topology splits, and the regression and classification tasks. |
| `summarize.py` | Macro MAE, bootstrap CIs, paired Wilcoxon tests, and the success flag. |
| `fewshot.py`, `fewshot_stats.py` | The **post hoc** few-shot curve (P1) and its paired statistics. |
| `make_tables.py`, `make_figures.py` | LaTeX tables, number macros and the figure. No number is hand-typed. |

## Scope
- **Simulation only:** nominal SKY130 TT at 25 °C, with a single fixture.
- **Topologies:** 16, all from one benchmark.
- **Functional filter:** regression excludes railed sizings (D2).
- **Not claimed:** hardware validity, PVT behavior, or global optimality.
- **Interpretation:** left to the team.
