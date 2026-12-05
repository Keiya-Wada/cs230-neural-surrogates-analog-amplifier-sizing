# Experiment I v1: the system against Bayesian Optimization

**Status (2026-12-02 UTC):** pre-registered; this plan, the code and the request set were committed before any method ran on the hard request set.
- **Results:** T1 is complete ([results](../results/2026-12-02-exp1-exp2-v1/README.md)).
- **Not complete:** T2, T3 and T5. The launcher was stopped for low memory after all T1 jobs and 54 of 69 T3 jobs; they were not resumed.
- **Amendment (after the v1 results):** the system now retries with new starting points up to five times ([below](#amendment-retries-with-new-starting-points-2026-12-02)).
  - **T1 reruns:** the six found nothing new, so T1 is unchanged ([results](../results/2026-12-03-exp1-t1-retry/README.md)).
  - **T3 reruns:** the two were not run.
- **Second amendment (2026-12-03, post hoc):** when the calibrated margins give no candidate, the system tries again with zero margins ([below](#amendment-zero-margin-fallback-2026-12-03)). The rule was committed before its six T1 reruns ran.
  - **T1 reruns:** one of the six is now solved, so T1 with the fallback is 52 of 57, post hoc ([results](../results/2026-12-03-exp1-t1-margin0/README.md)).

**Approval:** run approved on 2026-12-02. The open items of [PROTOCOL §9](../PROTOCOL.md#9-open-decisions) are settled here as listed in [PROTOCOL §10](../PROTOCOL.md#10-execution-v1-2026-12-02).

## Requests

[`../requests/hard_v1.json`](../requests/hard_v1.json), SHA-256 `2005796cbcc3603ff3058de138e48432087472c97c395759ca34bbf9df530559`, built by [`build_hard_v1.py`](../requests/build_hard_v1.py) as [PROTOCOL §6.3](../PROTOCOL.md#63-task-difficulty-and-request-sets) specifies (train + val only).

- **23 requests, not 40.** The trade-off screen (every one of the five specifications must lower ε by at least 5 points when dropped) passed 4, 6, 5 and 8 anchors at the 10, 20, 30 and 40% tiers. §6.3 says to report a shortfall, so the rule was not relaxed. Without PM in the screen, 11 to 14 anchors per tier would have passed.
- **Diversity:** the 23 requests come from 10 anchor variants of 9 distinct sizings; four anchors appear in all four tiers.
- **Area:** every request has `max_area_um2`. 9 of the 23 have an area limit below the smallest stored acceptable area (2,165.9 µm²).
- **Power floor:** it applies to 7 requests, whose power limit is 56.0 µW.
- **Feasibility:** not guaranteed. A request no method solves is reported as unresolved.

## Methods

All methods use the design box and grids of [`design_test_v1.json`](../../code/inverse_design/configs/design_test_v1.json) and the same ngspice testbench, through one simulation server per run ([`harness/sim_server.py`](../harness/sim_server.py), which wraps the unchanged `NgspiceVerifier`). Acceptance is the design test's first-failure checklist against the request's original specifications, with the area proxy last ([`harness/core.py`](../harness/core.py)).

**The system** ([`system_runner.py`](system_runner.py)): the frozen OP → AC → regressor chain and the gradient optimizer, with the design test's settings unchanged, plus the area limit.
- **Online loop** (PROTOCOL §3.2, the proposed rule):
  - each round runs `propose` with seed 7 + request index + 10007 × repeat + 101 × round;
  - it verifies the first 10 new candidates one at a time, in rank order;
  - from round 1 on, T1 stops at the first pass;
  - three rounds in a row without new candidates end the run (v1; six since the [amendment](#amendment-retries-with-new-starting-points-2026-12-02); with the [zero-margin fallback](#amendment-zero-margin-fallback-2026-12-03), up to six more at zero margins).
- **Round 0** always verifies all its candidates, so the all-ten (batch) policy is reported as well. The sequential cost is the runs up to and including round 0's first pass.
- **Objectives:** T1 `feasible` (the proposed T1 ranking: classifier confidence, not minimum power), T2 `max_gain`, T3 `max_ugbw`, T5 `min_area`.
- **Models:** never retrained; no simulation result reaches the optimizer.

**Bayesian Optimization** ([`bo_runner.py`](bo_runner.py); BoTorch 0.18.1, GPyTorch 1.15.2):
- **Models:** exact GPs (BoTorch `SingleTaskGP` defaults: RBF kernel with dimension-scaled priors, standardized outputs) for gain, log10 UGBW, PM and log10 power on measured designs; an OP-validity GP (±1, the 7 DC inputs) and an AC-acceptability GP (±1).
- **Acquisition:** qLogEI, q = 1, with the PM, OP and AC GPs as outcome constraints.
  - T1 maximizes the smallest log-slack over gain, UGBW, power and area.
  - T2 and T3 maximize gain or log10 UGBW, with the other specifications as constraints.
  - T5 minimizes log10 area.
  - The exact area proxy enters through the inputs. In T2 and T3 an area excess is penalized at 10 per log10 unit.
- **Variants:**
  - `bo_init`, the main baseline: the GPs start from a request-specific subset of the stored train + val simulations, at no simulation cost. The subset is the 150 regression-eligible variants closest to meeting the request, 50 random ones, and for the validity models those designs' labels plus the 100 nearest rejected designs and 50 random ones per table.
  - `bo_cold`: 20 scrambled Sobol designs, then BO.
- **Run settings:**
  - Stored or already simulated designs are never proposed again.
  - Hyperparameters are refit every 10 iterations (`bo_init`) or every 5 (`bo_cold`), warm-started.
  - The acquisition uses 64 MC samples, 10 restarts from 512 raw samples, and at most 100 L-BFGS-B iterations.
- **Fast posterior:** the acquisition evaluates the fitted GPs' exact posterior with cached Cholesky factors in plain torch, to remove GPyTorch's per-call overhead. Each run checks it once against BoTorch's posterior and stops if they differ by more than 1e-6 (relative to each output's scale).

**Tuning, development sets only.** BO settings were chosen on development requests (`development-000`) and frontier requests (`frontier-000`, `frontier-001`), never on the hard set:
- **Measured:** an acquisition step took 19 to 95 s with the initial settings (qLogNEI, 128 MC samples, restarts in batches of 5, the 300/100/200/100 subset) and about 6 s with the settings above.
- **Fast posterior check:** it matched BoTorch's to 1.6e-11 and 3.9e-12.
- **Pilot outcomes** (development use only):
  - `bo_cold` solved `frontier-000` (T1) at 51 runs;
  - `bo_init` reached the T3 target of `frontier-000` and `frontier-001` within 2 to 22 runs;
  - the system solved `development-000` at 2 runs.

## Tasks, budgets and repeats

| Task | Success | Budget (runs) | Repeats per method | Methods |
| --- | --- | ---: | ---: | --- |
| T1 | first verified design meeting every specification | 300 | 3 | system, `bo_init`, `bo_cold` |
| T3 | as T1; then the largest UGBW meeting the other specifications | 100 | 1 | same |
| T2 | as T1; then the largest gain meeting the other specifications | 100 | 1 | same |
| T5 | as T1; then the smallest area meeting the other specifications | 100 | 1 | same |

Plan file: [`plan_v1.json`](plan_v1.json); 414 jobs. Counting follows [PROTOCOL §6.5](../PROTOCOL.md#65-simulation-sample-efficiency):
- every ngspice run counts, a DC and an AC run one each;
- a new compensation variant of a simulated sizing reuses its DC run;
- an exact repeat is served free from the run's own cache;
- a run may end at most one run over its budget, since a new sizing costs 2.

## Analysis (pre-registered)

**Primary, T1:**
- **Runs to first success:** per method, request and repeat; unsolved counts as more than 300.
- **Success-rate curves:** the share of request-repeat pairs solved within n runs, for n from 0 to 300, overall and per tier, with checkpoints at 100 and 300.
- **Sample-efficiency ratio** (BO runs ÷ system runs): only over pairs that both methods solve. It is reported with the number of pairs, as a median with a bootstrap 95% CI over requests (10,000 resamples).
- **Amortized cost:** the 47,386 offline runs plus each method's mean online runs per request (unsolved counted at the budget), against the number of requests served; reported with the break-even point.

**Secondary:**
- the system's all-ten policy;
- wall-clock and ngspice seconds;
- the first-failure mix of simulated designs;
- for T2, T3 and T5: success within 100 runs, runs to the target, and the best objective within 100 runs relative to the request's own target (gain in dB above it; UGBW and area as ratios).

**Limits:** simulator results at tt, 25 °C and 1.8 V; the area is a proxy; 23 requests from 10 anchors; three repeats; one BO configuration.

## Deviation during the run (2026-12-02)

**Found:** 4 of the 23 requests cannot be met by any design in the box: `hard-t30-03`, `hard-t40-02`, `hard-t40-03` and `hard-t40-08`.
- **Why:** their area limits (1,971, 1,963, 1,830 and 1,958 µm²) are below the smallest area in the design box, 2,006.83 µm² with every input at its lower bound. The area proxy grows with every input except Ibias, which it does not use.
- **Cause:** the request builder has a power floor (§6.3 step 3) but no matching area floor.
- **How it surfaced:** the system declined all three it met first, finding no candidate it predicted feasible in three rounds, so it spent 0 runs. Checking the area bound then showed they are infeasible.

**Change** (commit `2ea8c53`, made while the runs were in progress):
- BO jobs for T1, T2 and T3 on these 4 requests exit without simulating and record why (`stop`: `not_run_infeasible_by_construction`). By construction they would spend the whole budget. T5 runs, because area is its objective there.
- Six such BO jobs were already running. They were stopped after 32–84 runs, none with a passing design, and are kept as `r0.killed-infeasible-1`.
- The system's runner and every other job are unchanged.

**Analysis:** the 4 requests are left out of every success metric, for every method; [`analyze.py`](analyze.py) reports what each method did with them separately. The main comparison covers the other 19 requests, which are feasible in principle but not known to be feasible.

## Amendment: retries with new starting points (2026-12-02)

**Decided after the v1 T1 results:** when the system finds no feasible design, retry with new starting points up to five times, and rerun the system on the requests it did not solve.

**Rule:** a system run ends after six rounds in a row without a new candidate, not three: the first attempt plus up to five retries ([`system_runner.py`](system_runner.py), `MAX_EMPTY_ROUNDS`).
- **New starting points:** each round's new seed draws a new random set of 64 stored training designs as the optimizer's starts. Nothing else changes: models, settings, margins, budgets and the seed formula.
- **Determinism check:** v1 already re-seeded twice before it gave up, so a rerun's first three rounds repeat v1's and must reproduce them.

**Jobs it changes:** only system jobs that ended on `no_new_candidates`. A job that ended solved or at its budget never had three empty rounds in a row, so the rule leaves it identical.
- **T1:** `hard-t40-05` and `hard-t40-07`, repeats 0–2. All six declined at 0 runs.
- **T3:** `hard-t40-01` and `hard-t40-05`. Both were solved, but ended after 2 and 4 runs with the rest of the budget unspent.
- **Not rerun:** the 4 requests that cannot be met. No design meets their area limit, and the system checks the area exactly, so it declines again.
- **Experiment II:** not affected. Every cap returned 10 candidates in every repeat.

**Reruns:** [`plan_v1_retry.json`](plan_v1_retry.json), into `runs/benchmark/exp1_v1_retry/`. The v1 directories stay unchanged. The remaining v1 jobs (T2, T3 and T5) run under the new rule.

**Reporting:**
- **T1:** the pre-registered v1 result stays as published. The amended result replaces the six declined jobs with their reruns, and is labelled as an amendment made after the v1 results.
- **T2, T3 and T5:** reported under the new rule, with the two T3 reruns in place of their v1 jobs.

**The T1 reruns (2026-12-03 UTC, [results](../results/2026-12-03-exp1-t1-retry/README.md)):**
- **Check:** all six reproduced v1's rounds 0–2 exactly.
- **Outcome:** none of the 18 new rounds found a design predicted to meet its request. They spent 0 runs, so T1 is unchanged: the system solved 51 of 57.
- **Observation:** in v1's T3 run, the same starting points with the `max_ugbw` objective found a design for `hard-t40-05` that passed in ngspice.

## Amendment: zero-margin fallback (2026-12-03)

**Decided after the T1 reruns:** lower the margin so the system can propose designs that meet the specification, using the plan below.

**Post hoc.** The protocol keeps the hard set out of tuning ([PROTOCOL §6.3](../PROTOCOL.md#63-task-difficulty-and-request-sets), [§6.6](../PROTOCOL.md#66-experimental-fairness)). This change was made after seeing which hard requests the system declined.
- The pre-registered v1 result stays as published; the fallback's result is reported beside it, labelled post hoc.
- BO gets no matching change, so the comparison now favours the system.

**Rule** ([`system_runner.py`](system_runner.py) `--margin-fallback zero`, off by default):
- The run starts as before: the calibrated margins, until six rounds in a row bring no new candidate.
- Then the margins drop to zero, so the optimizer targets the request's own specifications. The run gets up to six more rounds, numbered on, with the same seed formula, so each round draws new starting points.
- **Unchanged:** the frozen models, the 0.9 probability targets, the trust penalty, ten candidates per round verified one at a time, and acceptance by ngspice against the original specifications.
- **Why zero:** a value in between would be read off the two declined requests. Zero is the end point. It was run before on the 30 development requests with the v0 models: 280 of 300 candidates passed in ngspice, against 290 of 300 with calibrated margins ([zero](../sources/exp2-development-v0-margins-none.md), [calibrated](../sources/exp2-development-v0-margins-calibrated.md)).
- **Checked before any run:** [`test_margin_fallback.py`](test_margin_fallback.py) drives the runner's loop with fake proposals and a fake evaluator (no models, no simulation). It checks the default path, the switch at round 6, T1's stop at the first pass, a solved job never reaching the fallback, and the budget stop.

**What the models said beforehand** ([check](../analysis/2026-12-03-bo-designs-under-the-models/README.md); inference only):
- **`hard-t40-07`:** the models accept none of BO's 6 passing designs at the calibrated margins, none at half, and 2 at zero.
- **`hard-t40-05`:** 3 at the calibrated margins and 4 at zero.
- **Distance:** BO's designs lie 0.50–0.69 from the nearest training design, beyond the trust radius of 0.40. Whether the system's search reaches such designs is what the reruns test.

**Jobs it changes:** only system jobs that ended on `no_new_candidates`; a solved job never reaches the fallback.
- **T1:** `hard-t40-05` and `hard-t40-07`, repeats 0–2 ([`plan_v1_margin0.json`](plan_v1_margin0.json), into `runs/benchmark/exp1_v1_margin0/`). Rounds 0–5 must reproduce the retry reruns' rounds.
- **Not rerun:** the 4 requests that cannot be met. Area takes no margin, so no candidate can appear.
- **T2, T3 and T5:** not affected; the option is off unless a plan sets it.

**Reporting:** every ngspice run of the fallback counts toward the system's runs, failures included. [`summarize_retry.py`](summarize_retry.py) records each round's margins and every evaluation. [`analyze.py`](analyze.py) `--substitute plan_v1_margin0.json` computes the pre-registered T1 metrics with the six jobs replaced; without the option it reproduces the v1 files byte for byte.

**The T1 reruns (2026-12-03 UTC, [results](../results/2026-12-03-exp1-t1-margin0/README.md)):**
- **Check:** all six reproduced the retry reruns' rounds 0–5 exactly.
- **Outcome:** in 32 zero-margin rounds, one start ended at a design predicted to meet its request. It was `hard-t40-05`, repeat 2, round 7, and it passed in ngspice at 2 runs; the calibrated UGBW margin would have rejected it.
- **T1 with the fallback (post hoc):** the system solves 52 of 57 (v1: 51), still at a median of 2 runs; 406 of its 408 simulated designs passed. `hard-t40-07` stays declined in all three repeats, and `hard-t40-05` in two.
- **Why the rest still decline** ([analysis](../analysis/2026-12-03-bo-designs-under-the-models/README.md#why-the-zero-margin-search-still-misses)): the search stops at the edge of the trust region with the area still over its limit. The margin was not the main obstacle.

## How to run

```sh
.venv/Scripts/python benchmark/exp1/launch.py --plan benchmark/exp1/plan_v1.json --workers 10 --dry-run
.venv/Scripts/python benchmark/exp1/launch.py --plan benchmark/exp1/plan_v1.json --workers 10
```

- **Environments:** the runners use the repository `.venv`, which needs BoTorch ([`../requirements.txt`](../requirements.txt)); the simulation server uses `data/generator/.venv`.
- **Outputs:** go to the gitignored `runs/benchmark/exp1_v1/`.
- **Resuming:** a rerun skips finished jobs and restarts interrupted ones in a new directory, keeping the old one.
- **The amendment's reruns:** the same commands with `--plan benchmark/exp1/plan_v1_retry.json`; `--only-task T1` runs the six T1 jobs alone. A plan block may list `request_ids`.
- **The zero-margin fallback:** `--plan benchmark/exp1/plan_v1_margin0.json`. A system block may set `"margin_fallback": "zero"`. Check: `.venv/Scripts/python -I benchmark/exp1/test_margin_fallback.py`.
