# Benchmark results

One dated folder per execution, each with the request-file hash, the code commit, the run counts and its analysis. Bulky raw simulations stay in the gitignored `runs/benchmark/`.

| Folder | What it holds | State |
| --- | --- | --- |
| [`2026-12-02-exp1-exp2-v1/`](2026-12-02-exp1-exp2-v1/README.md) | Execution v1 ([PROTOCOL §10](../PROTOCOL.md#10-execution-v1-2026-12-02)): Experiment I task T1 and Experiment II with its control | T1 and Experiment II complete. T2, T3 and T5 were interrupted (low memory) and were not resumed |
| [`2026-12-03-exp1-t1-retry/`](2026-12-03-exp1-t1-retry/README.md) | The retry amendment: the system's six declined T1 jobs, rerun with up to five retries | Complete: nothing new found, so T1 is unchanged |
| [`2026-12-03-exp1-t1-margin0/`](2026-12-03-exp1-t1-margin0/README.md) | The zero-margin fallback (post hoc): the same six jobs, with zero margins once the calibrated ones give no candidate | Complete: one more solve, so T1 with the fallback is 52 of 57 (51 pre-registered) |
