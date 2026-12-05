# Benchmark execution v1: results (2026-12-02 UTC)

**Status:**
- **Complete:** Experiment I, task T1 (the primary comparison), and Experiment II with its control.
- **Incomplete:** Experiment I tasks T2, T3 and T5. The job launcher was stopped at about 18:45 UTC because the machine ran low on memory.
  - At that point all 207 T1 jobs and 54 of the 69 T3 jobs had finished; T2 and T5 had not started.
  - The remaining 153 jobs were not resumed. Nothing from T2, T3 or T5 is reported here.
- **Amendment (2026-12-03 UTC):** the system's six declined T1 jobs were rerun with up to five retries, each with new starting points. None found a candidate, so every T1 number below stands ([reruns](../2026-12-03-exp1-t1-retry/README.md)).
- **Second amendment (2026-12-03 UTC, post hoc):** with zero margins once the calibrated ones give no candidate, the system solves one more pair, so 52 of 57 ([reruns](../2026-12-03-exp1-t1-margin0/README.md)). The pre-registered numbers below stand as published.
- **Serial accounting (2026-12-04):** the system's T1 cost counts serial verification only, 51 designs and 102 runs; the "Designs simulated" and "Simulation runs spent" cells below are as run ([note](#experiment-i-t1-first-verified-design-meeting-every-specification)).

**What ran:** the pre-registered plans of [PROTOCOL §10](../../PROTOCOL.md#10-execution-v1-2026-12-02): [Experiment I](../../exp1/README.md) and [Experiment II](../../exp2/README.md).
- **Commits:**
  - `258bd9f`: pre-registration;
  - `fc61a39`: Experiment II control;
  - `2ea8c53` and `e4b0416`: the deviation for infeasible requests, below.
- **Data:** train + val only; the test split was not read, and no model was retrained.
- **Scope:** simulator results at tt, 25 °C and 1.8 V; area is the proxy of PROTOCOL §6.4.

## Experiment I, T1: first verified design meeting every specification

**Requests:** [`hard_v1.json`](../../requests/hard_v1.json), 23 requests at lookup hardness ε of 10–40% beyond the stored data.
- **Analysed:** 19 requests × 3 repeats = 57 pairs per method.
- **Left out:** 4 requests cannot be met by any design (below).

| Method | Solved (of 57) | Within 100 runs | Runs to first success, median (range) | Designs simulated | Simulation runs spent |
| --- | ---: | ---: | --- | ---: | ---: |
| The system, sequential verification | 51 | 51 | 2 (2–2) | 407 | 814 (see note) |
| BO, dataset-initialized (main baseline) | 57 | 57 | 4 (2–24) | 115 | 230 |
| BO, cold start | 57 | 56 | 58 (35–103) | 1,871 | 3,349 |

- **Runs needed relative to the system,** over pairs that both solve (median with a bootstrap 95% CI over 17 requests, 51 pairs):
  - dataset-initialized BO: **2.0** (1.0–2.0);
  - cold-start BO: **26** (23–32).
- **By tier:**

  | Tier | System | BO, dataset-initialized | BO, cold start |
  | --- | --- | --- | --- |
  | 10% | 12 of 12 solved | 12 of 12 | 12 of 12 (median 51.5 runs) |
  | 20% | 18 of 18 | 18 of 18 | 18 of 18 (median 49) |
  | 30% | 12 of 12 | 12 of 12 | 12 of 12 (median 56) |
  | 40% | 9 of 15 | 15 of 15 | 15 of 15 (median 75) |

- **The system's six misses** are `hard-t40-05` and `hard-t40-07`, in all three repeats.
  - In three rounds the optimizer found no start it predicted feasible, so it stopped without simulating.
  - Dataset-initialized BO solved them in 2–4 and 10–24 runs.
- **The system's candidates pass SPICE:**
  - 405 of the 407 designs it simulated passed;
  - whenever it solved a request, its first candidate passed;
  - verifying all ten round-0 candidates at once (the batch policy) solves 50 of 57 pairs at a median of 18 runs.
- **Note on the system's 814 runs:** round 0 always verifies all its candidates, so the batch policy can be reported. Under the sequential policy the system spent 2 runs per solved pair (102 in all) and 0 on the six declines.
- **Serial accounting (2026-12-04):** "It should actually works in serial when we benchmark this." The benchmark's cost counts serial verification only: simulate the first-ranked candidate, stop at the first pass, otherwise simulate the next. The lower-ranked round-0 candidates were simulated as a diagnostic and are not counted.
  - **The system:** 51 designs and 102 runs, against 115 and 230 for dataset-initialized BO and 1,871 and 3,349 for cold-start BO, whose counts do not change. Median job time to the first pass, or to the stop: 67 s, against 94 s and 659 s. Of that, the time outside simulation calls (the system's optimizer, BO's model fitting and acquisition) has a median of 47 s, 64 s and 162 s; one new design's DC and AC simulations take a median of 17–19 s. These times are kept for information only: benchmarks count simulations, not time (2026-12-04).
  - **Not counted:** the two failing candidates, ranked 6th and 8th in their pairs, which a serial search never reaches.
  - **Source:** [`serial_accounting.py`](serial_accounting.py) recomputes these from the per-candidate records in the local `runs/benchmark/exp1_v1/` and writes [`serial_accounting.json`](serial_accounting.json). It reproduces the as-run totals (814 runs, median 214 s).
- **Amortized cost against cold-start BO:** the system's network was trained on 47,386 offline runs.
  - Counting unsolved pairs at the 300-run budget, as pre-registered, the system's total becomes lower after about **1,870 requests**. That convention charges the system's six declines 300 runs each.
  - Over the 51 pairs both solve (2.0 against 57.1 runs per request), the break-even is about **860 requests**.
  - Dataset-initialized BO uses the same stored data, so there is no amortization argument against it.
- **Wall-clock,** median per job on a shared 16-core machine running 10 jobs at once: the system 214 s (its optimizer, plus round-0 verification of ten candidates), dataset-initialized BO 94 s, cold-start BO 659 s.

![T1 success-rate curves](exp1_T1_success_curves.png)

**Requests that cannot be met:** `hard-t30-03`, `hard-t40-02`, `hard-t40-03` and `hard-t40-08`.
- **Why:** their area limits (1,830–1,971 µm²) are below 2,006.83 µm², the smallest area in the design box.
- **Cause:** the request builder had a power floor but no area floor.
- **The system** declined all 12 of its runs on them with 0 simulations.
- **BO's T1, T2 and T3 jobs on them** were not run: by construction they would spend the whole budget. The six that had started were stopped after 32–84 runs, none with a passing design ([deviation](../../exp1/README.md#deviation-during-the-run-2026-12-02)).

**Reading:**
1. **Against cold-start BO,** the system reaches a verified design with about 26 times fewer simulations.
2. **Against dataset-initialized BO** there is no clear winner.
   - When the system proposes a design, it needs half the runs (2 against a median of 4).
   - BO solved all 57 pairs; the system declined 6 at the 40% tier.
   - The system's gate (no simulation unless a candidate is predicted feasible) saves runs on impossible requests but also loses some feasible ones.
3. **The hard set is easier than ε suggests.** Both model-based methods found passing designs far beyond the stored data at once. ε measures distance from the stored data, which samples the box sparsely; it does not measure distance from the true feasible frontier.

## Experiment II: the UGBW–Power frontier

**Fixed before the run:** context limits gain ≥ 123.4 dB, PM ≥ 60° and area ≤ 4,417 µm²; 2,627 stored train + val variants meet them.
- **Reference front:** 18 designs, hypervolume 1.033 (log10 Hz × log10 W, reference point 0.1 MHz and 230 µW).
- **Budget:** each repeat spent 160 simulation runs.

| | System (power-cap sweep) | Control: multi-objective BO, same budget |
| --- | --- | --- |
| Designs passing in SPICE | 155 of 240 (65%) | 21 of 240 (9%) |
| Hypervolume gain over the stored front, per repeat | 14.8%, 16.4%, 17.4% | 14.3%, 12.7%, 13.3% |
| Hypervolume gain, the three repeats together | 18.0% | 16.5% |
| New designs on the front, the three repeats together | 18 | 11 |
| New front designs with an input at a bound | 8 of 18 (W1 5, W2 2, Ibias 2, C0 1, C1 1) | 11 of 11 (W1 10, C0 5, C1 2, Ibias 2, L2 1, L3 1) |

**Best verified UGBW (MHz) at power ≤ each cap:**

| Cap (µW) | 60 | 70 | 85 | 100 | 120 | 145 | 175 | 210 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stored data | 1.894 | 2.327 | 3.810 | 3.810 | 5.338 | 5.338 | 8.114 | 13.871 |
| System | 5.318 | **6.726** | **8.406** | **9.706** | **11.345** | **11.593** | 13.948 | **14.794** |
| Control | **5.882** | 6.638 | 6.751 | 7.940 | 9.177 | 10.816 | **14.295** | 14.295 |

- **Against the stored data,** the system's best design is 2.1–2.9 times faster at caps of 60–145 µW, 1.7 times at 175 µW and 1.07 times at 210 µW.
- **Per cap:** the system passed 17–23 of its 30 candidates.
- **Combined front** of all three sources: 15 system designs, 6 control designs and 1 stored design; together they raise the hypervolume by 18.5%.

![UGBW–Power](exp2_ugbw_power.png)

**Reading:**
1. **The stored front is easy to extend.** Both methods move it far, which matches the T1 observation.
2. **At the same budget,** the system's hypervolume gain is higher than the control's in every repeat, by 0.5 to 4.1 points.
   - Its designs pass SPICE seven times as often.
   - Its new front designs are less often at a bound (8 of 18, against 11 of 11).
3. **The control finds the best designs at 60 and 175 µW,** so the system does not dominate the whole frontier.

## Limits

- **Requests:** 19 analysable requests from at most 10 anchor designs; three repeats per method.
- **One BO configuration:**
  - its settings were chosen on development requests, for speed;
  - its GPs see a 150 + 50 subset of the stored data, plus 100 + 50 validity labels per table.
- **The system's T1 ranking and online loop** are the proposals of PROTOCOL §3.2; all its other settings are the design test's.
- **The control** was added; it is not part of the original protocol.
- **Hypervolume** is measured on log axes, against a reference point fixed before the run.
- **Wall-clock times** come from a shared, fully loaded machine.
- **Recorded commit:** each job records the repository commit when it finished. For feasible requests the runners' code path is the same in every recorded commit.

## Files

| File | What it holds |
| --- | --- |
| [`exp1_results.json`](exp1_results.json) | T1 metrics: per method, tier and request; curves; ratios; amortized cost; the infeasible requests |
| [`exp1_jobs.jsonl`](exp1_jobs.jsonl) | One line per T1 job (all 23 requests): summary fields and the first passing design |
| [`exp1_T1_success_curves.png`](exp1_T1_success_curves.png) | Share of pairs solved against simulation runs, overall and per tier |
| [`serial_accounting.json`](serial_accounting.json), [`serial_accounting.py`](serial_accounting.py) | T1 designs simulated, runs spent and median job time under serial verification (2026-12-04), with the as-run totals for comparison |
| [`exp2_results.json`](exp2_results.json) | Reference front, hypervolumes, per-cap and per-repeat results, inputs at a bound |
| [`exp2_passing_designs.jsonl`](exp2_passing_designs.jsonl) | All 176 SPICE-passing designs of Experiment II: inputs and metrics |
| [`exp2_ugbw_power.png`](exp2_ugbw_power.png) | The figure above |

**Reproduce** (read-only; needs the local runs in `runs/benchmark/` and the train/val tables):

```sh
.venv/Scripts/python benchmark/exp1/analyze.py --plan benchmark/exp1/plan_v1.json --out benchmark/results/2026-12-02-exp1-exp2-v1 --tasks T1
.venv/Scripts/python benchmark/exp2/analyze.py --plan benchmark/exp2/plan_v1.json --out benchmark/results/2026-12-02-exp1-exp2-v1 --methods system,mobo
```
