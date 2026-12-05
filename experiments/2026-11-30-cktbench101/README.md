# Many-topology check on Ckt-Bench-101 (2026-11-30)

**Question:** With thousands of distinct topologies instead of 16, do topology-aware models predict held-out topologies better than topology-blind baselines? And how does held-out error change with the number of training topologies?

This is separate from the [16-topology SKY130 study](../2026-11-29-multi-topology-sizing/README.md) and is not merged with it. The protocol is in [PROTOCOL.md](PROTOCOL.md). It was written after inspecting the data format and before any model was fit, and its deviations are listed in §6.

## Data
- **Source:** Ckt-Bench-101 from the Open Circuit Benchmark (Dong et al., CktGNN, ICLR 2023), repository `zehao-dong/CktGNN` at commit `416cd03`, MIT license.
- **Content:** 10,000 behavioral op-amp circuits in 4,541 distinct topologies, with gain, PM and bandwidth labels the authors simulated in Cadence Spectre.
- **Local copy:** the downloaded files live in `ext/`, which is gitignored. To fetch them:

```sh
SHA=416cd035f79dd8cfcb60ac0a4792b43255adf0b7; R=https://raw.githubusercontent.com/zehao-dong/CktGNN/$SHA
mkdir -p ext/ocb/OCB/CktBench101
for f in LICENSE OCB/CktBench101/ckt_bench_101.pkl OCB/CktBench101/perform101.csv; do curl -fsSL -o ext/ocb/$f $R/$f; done
```

- **Pickle safety:** the dataset ships as a pickle, which can execute arbitrary code when loaded. `safe_load.py` loads it with a restricted unpickler that allows only `igraph.Graph`, mapped to a stub, and refuses every other global. Never load it with plain `pickle.load`.

## Run
```sh
../2026-11-29-multi-topology-sizing/.venv/bin/python -I evaluate.py --out results --workers 6   # resumable: results/jobs/
../2026-11-29-multi-topology-sizing/.venv/bin/python -I summarize.py results
```

**macOS note:** run `evaluate.py` with `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES`. The first run (log: `run1-forkcrash.log`) lost all 130 M3/M4 learning-curve jobs to Objective-C fork-safety aborts in forked workers, and the pool hung. Fold results and the M0/M1 curve jobs were cached and are reused. The relaunch with the variable set started on 2026-11-30 at about 12:10 UTC. This is an infrastructure fix: no model, data or protocol change, and no curve result had been seen.

## Status (2026-11-30 12:20 UTC)
- **Done:** all fold and learning-curve jobs; `summarize.py` ran. Outputs are `results/summary.csv`, `results/curve_summary.csv` and `results/figures/ocb_learning_curve.pdf`.
- **Success criterion:** 7 of 9 topology-input model–target pairs meet the pre-registered criterion (M2 on gain; M3 and M4 on gain, PM and BW).
- **Checks:** all 4,541 topologies are tested once per model, no topology appears in more than one test fold, there are no NaN predictions, and the N=all curve point reproduces the fold result exactly.
- **Report:** `./sync_report.sh` copies tables, macros and the figure to `$REPORT_GENERATED_DIR/cktbench101/` for `report/cktbench101.tex`.

## Scope
- **Benchmark:** a single simulated benchmark of behavioral-level circuits.
- **Units:** the benchmark's own normalized units.
- **Not covered:** SKY130 transistor circuits, hardware and PVT.
- **Interpretation:** left to the team.
