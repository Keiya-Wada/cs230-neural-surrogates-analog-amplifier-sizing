# Protocol: neural-surrogate inverse design vs SPICE-only search (2026-12-02)

Written 2026-12-02, **before any run of the arms below**. This is the gradient-based search planned in
[`../2026-11-12-spice-baseline/README.md`](../2026-11-12-spice-baseline/README.md): it reuses that study's
simulator wrapper, targets, design space, success rule, batch size, stop rule and charged-evaluation accounting
unchanged. It was added after the November plan and was not part of the 2026-11-29/30 pre-registered topology studies.


## Question
How many charged SPICE evaluations does a search guided by a trained neural surrogate need to reach a target,
compared with SPICE-only random search and CEM, on the same targets and budget? And how much of any gain comes
from the offline training data (pretrained surrogate) rather than from the surrogate-guided search itself?

## Fixed from the baseline (unchanged)
- Simulator: `spice_eval.SpiceEvaluator`, generator config `nmcnr_v2_5000.yaml` (SKY130 tt, 25 C, 1.8 V, VCM 0.30 V,
  CL 10 pF), validator OP 2.2.0 + measurement 2.3.0.
- Design space: 10 variables, log-scaled to u in [0,1]^10, baseline `protocol.json` bounds; generator grid snapping.
- Success rule, violation objective, penalties: baseline `optimize.py` `passes()` and `violation()`.
- Budget 128 charged evaluations per run, batches of 16, stop after the batch containing the first success. Every
  proposed design is charged (1 DC job, +1 AC job if OP-valid).

## Deviations from the baseline (decided now)
- **D1. Simulator build:** ngspice **44.2** built locally on macOS (the pinned version of the generator), instead of
  ngspice 47 in Docker. Check: the committed Balanced design `L4_balanced_cem_s0_0114` reproduces to the printed
  precision (136.99 dB, 2.248 MHz, 95.58 deg, 86.57 uW; done 2026-12-02 before this protocol). A second check is
  built into the run: random and CEM seeds 0-2 must reproduce the committed `results_per_run.csv`
  (success and evals-to-first-success) exactly; any mismatch is reported.
- **D2. Targets:** the seven 10 pF targets only (L0-L4, fast, high_gain). `relaxed_100pF` is dropped for every arm
  because the surrogate was trained only at 10 pF; its baseline result stays as committed.
- **D3. Seeds:** 10 seeds (0-9) per target and arm instead of 3. Seeds 0-2 of random/CEM use the baseline's RNG
  streams and double as the reproduction check.

## Arms
1. `random` - baseline code, unchanged.
2. `cem` - baseline code, unchanged.
3. `inverse_pretrained` (the "AI" method). Surrogate = two frozen, committed checkpoints, used as found:
   - regressor `experiments/2026-11-08-regressor-baseline-v2-5000/baseline/final.pt`
     (10-64-64-4 tanh; trained on run `20261108T132003Z_360d9d22a8`, 8,240 train rows / 2,092 designs; val MSE 0.00354;
     gain MAE 0.30 dB, UGBW median rel. error 0.84 %, PM MAE 1.12 deg, power median rel. error 0.28 %);
   - OP-validity classifier `experiments/2026-11-08-classifier-hidden-width/baseline/final.pt`
     (7-128-128-1 ReLU; trained on run `20261027T174038Z_cfd2124fc2`, 700 designs; same circuit conditions,
     the v1 and v2 configs differ only in sample count and seeds).
   Neither model saw any of the search runs' evaluations. Their test splits are not touched here.
   Per batch:
   a. **Inversion.** 512 starting points u0 ~ U[0,1]^10; parameterize u = sigmoid(z); 150 Adam steps (lr 0.05) on
      the surrogate objective below; snap-free (the evaluator snaps).
   b. **Selection.** Sort by final surrogate objective; greedily keep candidates at L-infinity distance >= 0.03 in u
      from every kept candidate and every design already evaluated in this run, until 16 are kept; if fewer than 16
      qualify, fill with U[0,1]^10 draws.
   c. **Evaluate** the 16 with SPICE (charged as in the baseline).
   d. **Fine-tune** (from batch 2 on): starting from the current weights, 200 full-batch Adam steps (lr 1e-3) on all
      of this run's evaluations so far - regressor on regression-eligible rows (standardized MSE with the checkpoint's
      own scalers), classifier on DC-converged rows (BCE on op_valid) - each with an anchor penalty
      1e-3 * sum((theta - theta_pretrained)^2).
   Surrogate objective (lower is better), from predicted gain g, UGBW b, PM p, power w and P(OP-valid) q:
   `max(0,(gmin+0.6-g)/10) + max(0, log10(1.045*bmin/b)) + max(0,(pmmin+2-p)/30) + max(0, w/(0.994*wmax)-1)
    - 0.02*sum_i min(slack_i, 1) + 5*max(0, 0.6-q)`,
   where slack_i are the same four normalized terms with the sign reversed (clipped at 0). The margins (0.6 dB, 4.5 %,
   2 deg, 0.6 %) are about twice the regressor's reported validation MAE / median relative error, and were fixed
   here, not tuned.
4. `inverse_scratch` (ablation: no offline data). Identical to arm 3 except that the networks start untrained and are
   **re-trained from scratch on this run's evaluations only** before each batch: same architectures, inputs u
   (classifier: first 7 coordinates), output scalers fitted on the run's rows, Glorot init from the run seed, 1,000
   full-batch Adam steps (lr 3e-3, weight decay 1e-4). Batch 1, and any batch with fewer than 4 regression-eligible
   rows, is 16 uniform draws. If the classifier's labels are all OP-valid, q = 1 is used; the classifier is
   only trained once both classes are present.

## Cost accounting
- **Online cost** (primary): charged SPICE evaluations, as in the baseline. Wall time is recorded split into SPICE
  time and surrogate (inversion + fine-tuning) time.
- **Offline cost** (reported, not added to the per-run count): the pretrained arm depends on the v2 dataset
  (5,000 DC jobs + the AC variants, about 65 min with 12 workers per `data/README.md`) and the v1 classifier data
  (1,000 designs), plus about 285 s regressor training. The report states break-even as: offline simulations
  divided by the per-task saving in evaluations.

## Outcomes and analysis (fixed now)
- Per (target, arm): runs solved / 10; median and each run's evals-to-first-success.
- **Primary comparison: `inverse_pretrained` vs `cem`.**
  (i) Total solved out of 70 runs, two-sided Fisher exact test.
  (ii) Cost per run = evals-to-first-success, unsolved counted as 129 (a censored lower bound). Statistic: mean
  cost difference; two-sided stratified permutation test (labels permuted within target, 10,000 permutations,
  seed 0). Also per target.
- Secondary: the same two tests for `inverse_pretrained` vs `inverse_scratch` (value of offline data) and
  `inverse_scratch` vs `cem`. No multiple-comparison correction; three comparisons are named here.
- Figure: cumulative fraction of runs solved vs charged evaluations, per arm, pooled over targets; plus a per-target
  panel.

## Not claimed
Nominal TT, DC + AC only; no transient, PVT, mismatch, layout or hardware. Targets remain the baseline's proposed
(illustrative) profiles. One surrogate checkpoint pair, untuned search settings. A positive result shows that this
surrogate helped on these targets, not that surrogate search generally beats CEM.

## Amendment A1 (2026-12-02, written before any BO run): Bayesian-optimization baseline


**When written:** after the four-arm run `runs/full_01` had started. Its L0-L2 random/CEM results and the one-seed smoke test had been seen; no inverse-arm result of `full_01` had been seen. Nothing in the four arms above is changed.

This amendment adds only a cold-start BO on the baseline targets.

**Arm 5, `bo`: cold-start constrained batch BO** (BoTorch 0.18.1, GPyTorch 1.15.2, torch 2.15.0, in this folder's own `.venv`). There is no offline data: like `inverse_scratch`, it learns only from the run's own evaluations.
- **Batch 1:** 16 scrambled Sobol points in u-space (seed = run seed).
- **Models, refit before every later batch on all of the run's evaluations so far:**
  - one `SingleTaskGP` per metric (gain dB, log10 UGBW, PM, log10 power uW), fitted on regression-eligible rows;
  - one `SingleTaskGP` on a validity indicator (1 = regression-eligible, 0 = anything else) over all rows.
  - All GPs use BoTorch defaults: Matern-5/2 ARD kernel, inferred noise, standardized outcomes, inputs already in [0,1]^10. Hyperparameters are fitted with `fit_gpytorch_mll`.
- **Acquisition:** `qLogNoisyExpectedImprovement` with
  - a composite MC objective equal to minus the baseline violation of the four metrics (the same normalized terms as `violation()`, no margins);
  - the constraint (validity GP sample) >= 0.5.
- **Optimization:** `optimize_acqf`, q = 16 (sequential greedy), 10 restarts, 512 raw samples, bounds [0,1]^10.
- **Fallback:** if fewer than 4 regression-eligible rows exist, or both validity classes are not yet present, the batch is 16 more Sobol points, continuing the same sequence.
- **Unchanged from the other arms:** budget, batch size, stop rule, success rule and charged-evaluation accounting. Seeds 0-9.

**Added comparisons:**
- `inverse_pretrained` vs `bo`: the same two tests as the primary comparison (Fisher exact on solved; stratified permutation on censored cost). This becomes the headline comparison, because BO is the standard sample-efficient baseline.
- `inverse_scratch` vs `bo`: both learn online only.

The original primary comparison (`inverse_pretrained` vs `cem`) is still reported as pre-specified.

**Run:** BO goes in its own directory, `runs/bo_01`, after `full_01` finishes, so that wall times are not shared between concurrent runs. `analyze.py` reads both directories.

**A1 change after a timing smoke test (2026-12-02, before any `bo_01` run).** One smoke run (L3, seed 0, scratch directory, not kept as a result) solved at evaluation 50. Acquisition optimization took about 100 s per batch, which is too slow for 70 runs before the deadline. The settings were reduced to 4 restarts, 256 raw samples and at most 75 optimizer iterations per candidate. The models, acquisition function, objective and constraint are unchanged. The smoke result was not used to choose these settings; only its run time was.

**A1 execution change (2026-12-02 ~21:10 PT, before any `bo_01` result).** BO runs on an AWS EC2 `c7i.16xlarge` (64 vCPU, Ubuntu 24.04, us-west-2) instead of this laptop, so it finishes before the deadline: 10 processes in parallel, one per seed, each with 4 ngspice workers.
- **Build:** ngspice 44.2 was built from the same source tarball, with AnalogGym at `0a9d139` and its SKY130 zip, and Python packages pinned to the local versions (torch 2.15.0 CPU, BoTorch 0.18.1, GPyTorch 1.15.2, numpy 2.4.6, scipy 1.17.1).
- **Reproduction check, run before BO:** random and CEM seeds 0-2 on all seven targets matched the committed `results_per_run.csv` exactly (evals-to-first-success and success in 42 of 42 runs). Log: `repro_aws.log`.
- **Consequence:** BO's simulation counts are directly comparable with the other arms. Its wall times (SPICE and surrogate seconds) come from a different machine, under different parallel load, so they are not comparable with the laptop arms, and the report must say so.

**Execution note for `full_01` (2026-12-02 ~21:15 PT).** To free the local machine, the local run was stopped after 243 of 280 completed runs. The 37 remaining High-gain runs were resumed on the AWS instance above with `search.py`'s resume (completed (target, arm, seed) rows are skipped). Every run is seeded, and the Linux build reproduces the laptop's results exactly (42 of 42 reproduction runs), so this does not change any simulation count. The partly finished run that was interrupted was rerun from its start. Wall times of those 37 runs come from the AWS machine.

**AWS threading change (2026-12-03 05:23 UTC, mid-run).** The Linux ngspice build links OpenMP and its `spinit` sets `num_threads=8`; with about 48 concurrent ngspice processes on 64 vCPUs this oversubscribed the machine (about 10 s per evaluation vs 0.35 s on the laptop, whose build has no OpenMP). `num_threads` was set to 1 while runs continued; each new ngspice call reads it. Check before the change: rerunning `bo` and `random` on L1 and L0_relaxed10, seed 0, with `num_threads=1` gave the same evals-to-first-success and, for `bo`, bit-identical best metrics to the completed `num_threads=8` rows. Simulation counts are unaffected; AWS wall times before and after 05:23 UTC are not comparable with each other either.
