# Experiment I, T1: the system's reruns with retries (2026-12-03 UTC)

**What ran:** the six T1 system jobs that v1 ended without any candidate on requests that can be met, rerun under the retry amendment ([Experiment I](../../exp1/README.md#amendment-retries-with-new-starting-points-2026-12-02)). Run 2026-12-03 UTC.
- **Plan:** the T1 block of [`plan_v1_retry.json`](../../exp1/plan_v1_retry.json) (`--only-task T1`, 3 jobs at a time), at commit `c9239b5`.
- **Jobs:** `hard-t40-05` and `hard-t40-07`, repeats 0–2, with v1's seeds, budget (300 runs) and settings.
- **Rule:** up to five retries. Each round's new seed draws a new random set of 64 stored training designs as the optimizer's starting points.
- **When:** 2026-12-03, 04:43–04:45 UTC.

## Result: no change

| Per job | v1 | Rerun |
| --- | ---: | ---: |
| Rounds (attempts) | 3 | 6 |
| Starting designs | 192 | 384 |
| Rounds with a design predicted to meet the request | 0 | 0 |
| Simulation runs | 0 | 0 |
| Solved (of 6 jobs) | 0 | 0 |

- **Determinism check, passed:** in every rerun, rounds 0–2 have v1's seeds and identical optimizer summaries.
- **Amended T1 result:** identical to v1. The six jobs' metric inputs (solved, first success, runs) equal v1's, so every T1 number in the [v1 results](../2026-12-02-exp1-exp2-v1/README.md#experiment-i-t1-first-verified-design-meeting-every-specification) stands. The system solved 51 of 57.
- **Speed:** a round took 7–18 s here, against 36–61 s in v1, where 10 jobs shared the machine.

## The objective, not the starting points, found a design for hard-t40-05

- **T3 found one.** In v1's T3 run, the system, with objective `max_ugbw`, found one design predicted to meet `hard-t40-05` at seed 127 and one at seed 228.
  - The seed-127 design failed in ngspice (AC response not acceptable).
  - The seed-228 design passed: 136.1 dB, 4.28 MHz, 76.4°, 101.7 µW and 2,091 µm², against limits of 135.3 dB, 4.12 MHz, 74.3°, 104.7 µW and 2,098 µm².
- **Same starting points.** Seeds 127 and 228 are T1's rounds 1 and 2 of repeat 0. Both tasks optimize against the same specifications, so the two searches differ only in the objective.
- **What T1's objective does.** T1's objective `feasible` adds no objective term: it only drives the specification violations and the gate and trust penalties to zero. `max_ugbw` also pushes UGBW upward ([`optimizer.py`](../../../code/inverse_design/inverse_design/optimizer.py), `_terms`).
- **Limits:** this is one request and two seeds, an observation rather than a tested rule. `hard-t40-07` has no such evidence, because its T3 job was interrupted.

## Not run

- **Experiment I, step 2:** the plan's two T3 reruns (`hard-t40-01` and `hard-t40-05`) and the remaining T2, T3 and T5 jobs. They were not run.
- **Experiment II:** its sweep now has the same retry rule, but no v1 cap triggers it, so nothing is rerun ([Experiment II](../../exp2/README.md#amendment-retries-with-new-starting-points-2026-12-02)).

## Files and counting

- [`retry_T1.json`](retry_T1.json): every rerun's stop reason, metric inputs and per-round optimizer outcome, with both checks against v1. [`summarize_retry.py`](../../exp1/summarize_retry.py) writes it from the gitignored run summaries in `runs/benchmark/exp1_v1_retry/`:

  ```sh
  .venv/Scripts/python -I benchmark/exp1/summarize_retry.py --plan benchmark/exp1/plan_v1_retry.json --v1-plan benchmark/exp1/plan_v1.json --task T1 --out benchmark/results/2026-12-03-exp1-t1-retry/retry_T1.json
  ```

- **Counting:** 0 ngspice runs. No training; the test split was not read.
