# PyTorch training system for the circuit classifier and regressor

This is the final training system. It implements `circuit_training_monitoring_design.md` natively in PyTorch, Phase 1 and Phase 2, plus the dashboard refinements agreed on 2026-10-30. It provides:
- a live TensorBoard dashboard and engineering metrics;
- run metadata with fingerprints and data/split hashes;
- `.pt` checkpoints that load safely;
- safe stop/resume with compatibility checks;
- select → final → ensemble → predict.

The scikit-learn pipeline in `../circuit_training` is **frozen as the reference implementation**. New features target this package only.

## Quick start

From the repository root, with the repository `.venv`. Dependencies are in `requirements.txt`, using the CPU build of PyTorch.

```sh
C=code/circuit_torch/ctorch.py
.venv/Scripts/python $C dashboard                         # TensorBoard -> http://localhost:6006, "Custom Scalars" tab
.venv/Scripts/python $C train --task regressor            # one run, train + val only (stage "dev")
.venv/Scripts/python $C train --task classifier --set adam.epochs=100 --set alpha=0.001
.venv/Scripts/python $C status                            # table of runs and states
.venv/Scripts/python $C stop   runs/<experiment>/<task>/<run_id>   # or Ctrl+C in the training terminal
.venv/Scripts/python $C resume runs/<experiment>/<task>/<run_id>
.venv/Scripts/python $C extend runs/<experiment>/<task>/<run_id> --to-epochs 12000   # continue a completed Adam-only run
.venv/Scripts/python $C select                            # grid candidates -> selection_<task>.json (train + val)
.venv/Scripts/python $C final                             # selected settings x seeds 17, 29, 43 -> <task>_ensemble.pt
.venv/Scripts/python $C predict --ensemble runs/<experiment>/final/regressor_ensemble.pt --input designs.csv --output preds.csv
.venv/Scripts/python $C plot    runs/<experiment>/<task>/<run_id>  # two-color train/val PNG from metrics.jsonl
.venv/Scripts/python $C inspect runs/.../checkpoints/latest.pt
```

All settings live in [`configs/nmcnr_v1_1000.json`](configs/nmcnr_v1_1000.json): data paths, features, targets, model (including `dtype` and `device`), select grid, seeds and instrumentation cadence. The experiment ID is `nmcnr-v1-1000-torch`, so these runs stay separate from the frozen pipeline's.

## Model and training recipe

| | Classifier | Regressor |
|---|---|---|
| Network | `nn.Linear` MLP 7 → 128 → 128 → 1 (logit), ReLU | 10 → 64 → 64 → 4, tanh, identity output |
| Prediction term | BCE with logits | 0.5 · mean over samples of Σ over targets (standardized) of squared error |
| L2 | 0.5 · α · ΣW² / batch size, weights only (α = 0.01) | same (α = 1e-4) |
| Optimizer | Adam (lr 1e-3, betas 0.9/0.999, eps 1e-8), batch 64, 500 epochs | Adam, batch 256, 4,000 epochs, then one full-batch `torch.optim.LBFGS` call (max_iter 300, max_eval 5000, tolerance_grad 1e-8, strong-Wolfe line search, history 10) |
| Init / data | Glorot uniform from `torch.Generator(seed)`; float64; CPU | same |

**The objective matches scikit-learn's gradients exactly:** `ObjectiveParityTest` checks this on identical weights.

**scikit-learn quirk:** scikit-learn *reports* its regressor loss as 0.5 · mean over all n·k elements, but its gradient omits the 1/k. The PyTorch objective uses the per-sample sum, so its value is consistent with its gradient.

**Not bit-identical to scikit-learn:**
- PyTorch's Adam applies epsilon after bias correction.
- `torch.optim.LBFGS` is not scipy's L-BFGS-B.
- Minibatch order comes from `torch.randperm`.

The two pipelines are therefore compared on validation metrics, not weights. See Verification below.

**Randomness:**
- Initialization uses `Generator(seed)`.
- Minibatch order uses a separate `Generator(seed + 1000003)`, whose state is checkpointed.
- `torch.use_deterministic_algorithms(True)` is on.
- Evaluation runs in `eval()`/`no_grad()` and draws no random numbers.

## Outputs

```text
runs/<experiment_id>/                      (gitignored)
  selection_<task>.json                    frozen; never overwritten
  final/<task>_ensemble.pt                 member state_dicts + architecture + preprocessing (weights_only-loadable)
  final/<task>_val_metrics.json [, <task>_test_metrics.json]
  <task>/<stage>-<cfghash>-s<seed>-<UTC>-<rand>/
    config.json, status.json, metrics.jsonl, events.jsonl, tensorboard/
    checkpoints/latest.pt, best.pt, [pre_lbfgs.pt,] final.pt
    predictions_val.csv, misclassified_val.csv   (classifier)
    worst_val_predictions.csv                     (regressor)
    diagnostics.json                              (after a failure)
```

**Checkpoint contents:** a checkpoint holds `model_state_dict`, the Adam `optimizer_state_dict`, the minibatch generator state, the optimizer phase and completed epoch, the seed, the best validation value and step, the configuration and fingerprint, dataset and split hashes, the preprocessing statistics, and the Python, NumPy and PyTorch RNG states (plus CUDA's if present). Everything is a tensor or a plain value, so `torch.load(..., weights_only=True)` never executes pickled code.

**Checkpoint kinds:**
- `best.pt` is for inspection only.
- `final.pt` is the fixed-recipe model and is never overwritten.

## Dashboard (TensorBoard, Custom Scalars tab)

![Dashboard snapshot](docs/dashboard.png)

*Snapshot from 2026-10-30, showing the two seed-17 `compare` runs (orange = classifier, blue = regressor) with TensorBoard defaults (smoothing 0.6, "Ignore outliers" on). Because of that outlier setting, the end-of-run jumps in the run-state and phase charts are clipped. The live dashboard comes from `runs/` (gitignored); this image is a static record.*

| Panel | Charts |
|---|---|
| 1 Loss | Train prediction loss vs Validation prediction loss (unpenalized BCE / standardized MSE); training objective with L2 (full-batch and epoch-mean minibatch); optimizer phase at each evaluation (Adam → L-BFGS) |
| 2 Classifier (val) | FP (invalid accepted) and FN (valid rejected) with denominators n_invalid and n_valid; false-acceptance rate and valid retention; accuracy and precision; probability histogram (Histograms tab) |
| 3 Regressor (val) | standardized MSE per target and total (selection metric); MAE, p95, p99 and max absolute error for gain and PM; median and p95 relative error plus MAE for UGBW and power; design-grouped mean and worst variant |
| 4 Health | run state and optimizer phase first; gradient and parameter L2 norms (no clipping); non-finite flag; Adam throughput; time per epoch; monitoring overhead; progress |

**Reading the charts:**
- **Colors and markers:** colors identify runs. Within a run, the train and validation lines differ by marker, and the tooltip names each one. `plot` draws a two-color version.
- **Smoothing:** set TensorBoard smoothing to 0 for exact values. Smoothing is display-only; warnings and checkpoint decisions use the recorded unsmoothed values.
- **Outlier scaling:** for the state and phase charts, untick "Ignore outliers in chart scaling".

**Refresh timing:** `dashboard` starts the server with `--reload_interval 2`. The browser's auto-refresh period is set in TensorBoard's settings (gear icon). The refresh button updates immediately.

**Measurements** always include epoch 1, every `eval_every` epochs (10 for the classifier, 25 for the regressor), the last Adam epoch, and a separate measurement after L-BFGS.

**Warnings** are observations only: validation loss more than 5% above its best for 5 evaluations, no new best for 20 evaluations, or a gradient norm above 1000.

## Stop and resume

- **Safe stop:** `Ctrl+C` or `stop <run_dir>` finishes the current Adam epoch, saves `latest.pt`, writes status `stopped` and exits with code 3. A stop requested at the end of Adam takes effect before L-BFGS. A stop requested during L-BFGS waits for the call to finish.
- **Hard interrupt:** a second `Ctrl+C` is a hard interrupt. Resume falls back to the last good checkpoint, and an interrupted L-BFGS restarts from `pre_lbfgs.pt`.
- **Resume checks:** `resume` checks the training fingerprint, dataset hashes, split hash, preprocessing hash, run ID, engine version and PyTorch version, and refuses with an explanation on any difference. Changed settings, such as `--set hidden=[32,32]`, mean a new run.
- **Non-finite values:** non-finite loss, parameters or gradient set status `failed` and write `diagnostics.json`. The last good checkpoint is kept.
- **Extend a completed run** (added 2026-11-08): `extend <run_dir> --to-epochs N [--stage S]` continues a completed run to more epochs.
  - It starts from the parent's `final.pt` (weights, Adam state, minibatch-generator state, best value) and trains only epochs parent+1..N.
  - The learning rate is constant, so the result is bit-identical to a fresh run with `adam.epochs = N`. It has the same training fingerprint.
  - It writes a **new** run directory (default stage `<parent stage>-to<N>`). Its `config.json` records `extended_from`: parent run ID, path, epoch and the SHA-256 of `final.pt`.
  - The parent run and its `final.pt` are never modified.
  - The parent's `metrics.jsonl`/`events.jsonl` history is copied, so curves cover epochs 1..N. TensorBoard shows only the new epochs for the extended run; the parent run still shows the rest.
  - It refuses: runs that are not completed (use `resume`), runs that ended with L-BFGS (their final weights are not an Adam state), N not above the parent's epochs, and any data/split/preprocessing/engine/PyTorch mismatch.
  - An extended run that is stopped can be resumed as usual.
- **Learning-rate schedules** (`adam.schedule`; absent = constant). The rate is a pure function of the epoch, so stop/resume needs no extra state.
  - `{"type": "cosine", "min_lr": m}` (added 2026-11-08): cosine from `learning_rate` at epoch 1 down towards `m` at the last epoch.
  - `{"type": "constant_then_cosine", "decay_start": s, "min_lr": m}` (added 2026-11-21): constant for epochs 1..s, then the same cosine over epochs s+1..N. `decay_start = 0` is the plain cosine.
- **Decay tail on a completed constant-rate run** (added 2026-11-21): `extend <run_dir> --to-epochs N --schedule '{"type":"constant_then_cosine","decay_start":S,"min_lr":1e-5}'`.
  - It requires S ≥ the parent's epochs; it refuses any schedule that would change the rate at an epoch the parent already trained.
  - The result is bit-identical to a fresh run with that schedule (same weights, fingerprint and per-epoch losses; tested). So several decay tails can branch from one constant trunk, and only the tails cost compute.
  - `extended_from.schedule_added` records the schedule. A parent that itself has a schedule still cannot be extended.

## Classifier options (added 2026-11-27)

- **Label field:** `label_key` in the classifier task config names the 0/1 label field of `classifier.jsonl` rows. The default is `op_label`. The multiple-crossing flag uses `single_crossing`.
- **Classifier-only datasets:** a dataset may omit `regressor.jsonl`. Its rows may be variant-level: rows that carry a `design_id` must all sit in their design's split, or the loader refuses the dataset. Labels outside {0, 1} are refused too.
- **Train accuracy:** every evaluation also logs `classifier/train_accuracy` and the train error counts, next to the existing train/val BCE and validation counts. This is observational only; the final weights are unchanged.

## Verification

- `python -m unittest discover -s code/circuit_torch/tests -v`: 17 tests pass, on synthetic data with tiny models. They check:
  - objective and gradient parity with scikit-learn;
  - evaluating every epoch vs never gives identical final weights;
  - required outputs and measurements, and `weights_only` loading;
  - stop and resume, mid-Adam and just before L-BFGS, equals an uninterrupted run;
  - `extend` of a completed Adam-only run equals one longer run, also after a stop and resume, and leaves the parent untouched; non-equivalent extensions are refused;
  - the cosine and constant-then-cosine schedules follow their formulas and survive stop/resume; a decay tail branched with `extend --schedule` equals a fresh run with that schedule, and tails that would change the parent's rate are refused;
  - changed architecture or data is refused on resume;
  - injected NaN fails safely and keeps a finite `latest.pt`;
  - `final.pt` is never overwritten;
  - dev/select never load test;
  - select → final → ensemble → predict, with no overwrites;
  - classifier counts and denominators, and regressor metrics against hand calculations;
  - atomic file replaces retry through brief Windows sharing violations (`fileio.replace`, added 2026-11-21 after a `status.json` crash with every-epoch evaluation) and still raise if the lock persists.
- **Real-data comparison** (2026-10-30, train + val only, seed 17, the scikit-learn-selected settings unchanged). The PyTorch runs took 7 s for the classifier and 41 s for the regressor, with monitoring overhead around 8–10%.

| Validation, seed 17 | PyTorch (`compare` runs) | Frozen scikit-learn model |
|---|---:|---:|
| Classifier BCE | 0.100 | 0.102 |
| Classifier accuracy (invalid accepted / valid rejected) | 94.7% (2 / 6) | 96.7% (1 / 4) |
| Regressor standardized MSE | 0.0129 | 0.0108 |
| Gain MAE (dB) | 0.509 | 0.452 |
| UGBW median relative error | 2.44% | 1.61% |
| PM MAE / max abs error (°) | 2.87 / 63.0 | 2.94 / 44.2 |
| Power median relative error | 0.38% | 0.37% |

- **Adam only, without L-BFGS** (2026-10-31, `train --task regressor --set lbfgs=null`, seed 17, train + val only). The run is identical to the `compare` run through the end of Adam: val 0.01263, train 0.00055.

| Regressor validation, seed 17 | Adam only | Adam + L-BFGS |
|---|---:|---:|
| Standardized MSE | 0.01263 | 0.01293 |
| Train MSE | 0.00055 | 0.00031 |
| Gain MAE (dB) | 0.545 | 0.509 |
| UGBW median relative error | 2.49% | 2.44% |
| PM MAE / max abs error (°) | 2.95 / 60.1 | 2.87 / 63.0 |
| Power median relative error | 0.42% | 0.38% |

  L-BFGS halves the train loss and slightly raises the overall validation MSE; the per-target results are mixed. One seed cannot decide whether to keep L-BFGS. To decide properly, add `lbfgs` on/off to the `select` grid.

  **How to read this:**
  - **Classifier:** comparable to the frozen model. The accuracy gap is 3 designs out of 150.
  - **Regressor:** about 20% higher validation MSE. In this run, PyTorch's L-BFGS lowered train loss (0.00055 → 0.00031) but raised validation loss (0.0126 → 0.0129), and its best validation value came earlier, at step 2200.
  - **Settings:** these were selected for scikit-learn's optimizer. A PyTorch `select` → `final` would re-tune them for this optimizer.
  - **Evidence:** this is one seed on one validation split, not a controlled comparison.

## Limitations

- **Hardware:** CPU and float64 by default. `device: "cuda"` is supported by the code but not tested; no GPU was available.
- **Tested environment:** PyTorch 2.15.0+cpu on Python 3.13.14.
- **One run at a time:** `select` and `final` train runs sequentially.
- **Test split:** it was already examined on 2026-10-28. `final --evaluate-test` labels its result as not untouched; a clean estimate needs a new held-out dataset.
