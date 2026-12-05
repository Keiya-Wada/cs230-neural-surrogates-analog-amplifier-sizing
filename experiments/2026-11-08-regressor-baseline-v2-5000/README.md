# Regressor baseline on the 5,000-design dataset (2026-11-08)

**What this is:** the new reference point for regressor tuning. It uses the current config recipe with **L-BFGS turned off**, trained from fresh initialization on the new dataset.

**Scope:**
- Dataset run `20261108T132003Z_360d9d22a8`, config [`nmcnr_v2_5000.json`](../../code/circuit_torch/configs/nmcnr_v2_5000.json).
- Regressor rows: train 8,240 (2,092 designs) and validation 1,824 (464 designs). **Test (1,734 rows / 440 designs) was not loaded.** Each OP-valid design has its reference compensation plus 3 sampled C0/C1/R0 variants. Every variant stays in its design's split ([leakage check](#data-leakage-check)).
- Inputs (10): W1, L1, W2, L2, W3, L3, Ibias, C0, C1, R0. Outputs (4): gain (dB), log10 UGBW, PM (°), log10 power. Inputs and targets are standardized on train only.

| Setting | Value |
|---|---|
| Network | 10 → 64 → 64 → 4, tanh, identity output, float64 |
| Loss | 0.5 · mean over rows of Σ over targets of squared standardized error, + L2 0.5 · α · ΣW² / batch (α = 1e-4, weights only) |
| Optimizer | Adam lr 1e-3, betas 0.9/0.999, batch 256, 4,000 epochs. **No L-BFGS** (`--set lbfgs=null`) |
| Initialization | Fresh Glorot uniform from `torch.Generator(seed)` at the start of each run |
| Seeds | 17 (**frozen baseline**), 29, 43 |

```sh
C=code/circuit_torch/ctorch.py; CFG=code/circuit_torch/configs/nmcnr_v2_5000.json
for s in 17 29 43; do .venv/Scripts/python $C --config $CFG train --task regressor --stage baseline-nolbfgs --seed $s --set lbfgs=null; done
.venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/freeze_baseline.py
.venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/compare_regressor.py --stages baseline-nolbfgs
```

Each run took about 285 s. Runs are in `runs/nmcnr-v2-5000-torch/regressor/baseline-nolbfgs-d50a664a-s<seed>-…` (gitignored).

**Frozen baseline:** [`baseline/`](baseline/) holds the seed-17 run's config, metrics, events, worst predictions and `final.pt`. [`baseline.json`](baseline/baseline.json) records SHA-256 hashes, and `freeze_baseline.py` refuses to overwrite.

## Results (validation, end-of-recipe `final.pt`)

The overall MSE ("val MSE") is the mean squared error over all rows and the 4 standardized targets, which is the selection metric. "Relative" errors are |pred / true − 1|.

| Metric | Seed 17 (baseline) | Seed 29 | Seed 43 | Mean ± std |
|---|---:|---:|---:|---:|
| **Val MSE (standardized, total)** | **0.00354** | 0.00364 | 0.00310 | 0.00342 ± 0.00028 |
| Train MSE | 0.00060 | 0.00041 | 0.00057 | 0.00053 |
| MSE: gain / UGBW / PM / power | 0.0077 / 0.0021 / 0.0042 / 0.0001 | 0.0070 / 0.0027 / 0.0047 / 0.0001 | 0.0067 / 0.0023 / 0.0033 / 0.0001 | |
| Gain MAE (dB) | 0.298 | 0.243 | 0.245 | 0.262 |
| Gain p95 / **p99** abs error (dB) | 0.85 / **2.29** | 0.61 / **1.67** | 0.66 / **1.78** | 0.71 / **1.92** |
| Gain max abs error (dB) | 15.2 | 15.1 | 14.0 | |
| UGBW median / p95 relative error | 0.84% / 4.2% | 0.77% / 4.3% | 1.14% / 4.8% | 0.92% / 4.4% |
| UGBW max relative error | 45% | 69% | 50% | |
| PM MAE / p95 (°) | 1.12 / 3.8 | 1.01 / 3.2 | 0.95 / 3.4 | 1.03 / 3.4 |
| PM **p99** abs error (°) | **9.70** | **9.75** | **8.33** | **9.26** |
| PM max abs error (°) | 29.8 | 41.8 | 30.6 | 34.1 |
| Power median / max relative error | 0.28% / 2.2% | 0.22% / 1.2% | 0.33% / 2.3% | 0.28% / 1.9% |
| Best val MSE seen (epoch) | 0.00354 (4000) | 0.00355 (3800) | 0.00295 (3900) | |

The files:
- Per-run values (21 metrics): [`results_per_run.csv`](results_per_run.csv). Gain and PM p99 were added on 2026-11-08. The pipeline now logs `p99_abs` for both; for these three runs, logged before that change, `compare_regressor.py` recomputes it from `final.pt` on validation. The recomputation reproduces the logged p95 and MAE exactly.
- Summary: [`results_summary.csv`](results_summary.csv).
- Plotted curves: [`loss_curves.csv`](loss_curves.csv), every 25 epochs.

![Loss curves](loss_curves.png)

### Compared with the 1,000-design run (same recipe, L-BFGS off, seed 17)

| Validation, seed 17 | v1: 1,615 train rows | v2: 8,240 train rows |
|---|---:|---:|
| Val MSE (standardized) | 0.01263 | 0.00354 (3.6× lower) |
| Gain MAE (dB) | 0.545 | 0.298 |
| UGBW median relative error | 2.49% | 0.84% |
| PM MAE / max (°) | 2.95 / 60.1 | 1.12 / 29.8 |
| Power median relative error | 0.42% | 0.28% |

The two runs use different validation sets drawn from the same circuit and conditions, so this shows the trend rather than a paired comparison. The standardized MSE also uses different train statistics.

## Reading

- **More data helped every target:** val MSE is 3.6× lower, and gain, UGBW and PM errors are roughly halved or better.
- **The model is undertrained, not overfitting.** Validation MSE is still falling at epoch 4,000; the best value is at epochs 3,800–4,000. Train MSE (about 5e-4) is about 6× below validation, but validation has not turned upward. Longer training, a higher learning rate or a schedule may help before any extra regularization.
- **Gain and PM dominate the error.** Their standardized MSEs are 0.007 and 0.004, against 0.002 for UGBW and 0.0001 for power.
- **One design causes the gain outliers.** Design `001910` (W2 = 0.53 µm, L2 = 7.82 µm, a narrow and long device near the edge of the sampled range) is overpredicted by 14–15 dB (true 76.7 dB, predicted about 91 dB) on all its compensation variants, by every seed. This is a systematic miss, not noise. The [full simulation record](design_001910/README.md) shows a clean, real 76.7 dB result: xm23 is only 0.019 V from triode, with intrinsic gain about 8. That is below every training design's gain (minimum 83.5 dB), so predicting it is extrapolation.
- **PM tails remain large.** The p95 is about 3.4°, the p99 about 9.3° and the max 30–42°. The worst 1% of validation rows (about 18) carry most of the PM error. Large PM errors usually come from variants near marginal stability, where phase changes fast.

## Data-leakage check

Checked on 2026-11-08 directly on the generated tables. Every design is in exactly one split (5,000 designs: 3,500 / 750 / 750), and all regressor variants of a design share its split (2,996 designs, 0 crossing). No identical 7-input design or 10-input row appears in two splits, and no v2 design repeats a v1 design. The loader also refuses data where a regressor row's split disagrees with its design's split (`code/circuit_torch/circuit_torch/data.py`). Validation variants of a design are correlated, so the effective validation size is closer to 464 designs than 1,824 rows.

## Limitations

- Validation only; one split; 3 seeds. Not a `select`/`final` decision. The config default still has L-BFGS on.
- Single topology, SKY130 tt, 25 °C, 1.8 V, CL 10 pF, within the sampled ranges.
