# Classifier hidden-width study: 128 vs 64 vs 32 (2026-11-08)

**Question:** does a narrower classifier (two hidden layers of 64 or 32 neurons) do better than the current 128 × 128 network?

**Scope:**
- PyTorch pipeline [`code/circuit_torch`](../../code/circuit_torch/README.md), dataset run `20261027T174038Z_cfd2124fc2`.
- Train (700) + validation (150) only. **Test was not loaded.**
- Only `hidden` changed. Every other setting is the config default: ReLU, α = 0.01, Adam lr 1e-3, batch 64, 500 epochs, threshold 0.5.

## Baseline (frozen)

[`baseline/`](baseline/) holds the current result: the 2026-10-30 `compare` run (7 → 128 → 128 → 1, seed 17). It contains the records, `final.pt` and [`baseline.json`](baseline/baseline.json) with SHA-256 hashes. `freeze_baseline.py` refuses to overwrite it.

Baseline validation: BCE 0.1000, accuracy 94.7%, 2 invalid accepted out of 60, 6 valid rejected out of 90.

## Runs

There are 9 runs, one per width (128, 64, 32) and seed (17, 29, 43). They are stored under `runs/nmcnr-v1-1000-torch/classifier/width-h<N>-<cfghash>-s<seed>-…` (gitignored).

```sh
C=code/circuit_torch/ctorch.py
for h in 128 64 32; do for s in 17 29 43; do
  .venv/Scripts/python $C train --task classifier --stage width-h$h --seed $s --set "hidden=[$h,$h]"
done; done
.venv/Scripts/python experiments/2026-11-08-classifier-hidden-width/compare_widths.py
```

**Reproducibility:** the `width-h128` seed-17 rerun has the same training fingerprint as the baseline, and its final weights are bit-identical ([`reproducibility.json`](reproducibility.json)).

## Results (validation, end-of-recipe `final.pt`; mean ± std over 3 seeds)

| Hidden | Parameters | Val BCE | Accuracy | Errors / 150 (FP invalid accepted / FN valid rejected) | Best val BCE seen (epoch) |
|---|---:|---:|---:|---:|---:|
| 128 × 128 (baseline) | 17,665 | 0.106 ± 0.006 | 95.6% | 6.7 (1.7 / 5.0) | 0.090 (≈60) |
| 64 × 64 | 4,737 | 0.113 ± 0.019 | 95.3% | 7.0 (2.0 / 5.0) | 0.082 (≈90) |
| 32 × 32 | 1,345 | 0.114 ± 0.031 | 96.0% | 6.0 (1.3 / 4.7) | 0.080 (≈170) |

Per-seed values are in [`results_per_run.csv`](results_per_run.csv), and the full summary (std/min/max) is in [`results_summary.csv`](results_summary.csv). The plotted curves are in [`loss_curves.csv`](loss_curves.csv): width, seed, run_id, epoch, train_bce, val_bce, 459 rows = 9 runs × 51 evaluations (epoch 1, then every 10). Redraw the plot from it alone with `compare_widths.py --plot-only` (the defaults point at this folder). The best-epoch column is for reference only: the selection rule uses the end-of-recipe model, not `best.pt`.

![Loss curves](loss_curves_widths.png)

## Reading

- **No width is clearly better.** The mean differences are about 1 design out of 150, and they are smaller than the spread across seeds. For example, 32 × 32 ranges from 4 to 8 errors (val BCE 0.083 to 0.143). Three seeds cannot separate these widths.
- **Fewer parameters cost nothing measurable.** 32 × 32 has 13× fewer parameters than 128 × 128 and reaches the same accuracy.
- **Every width overfits under this recipe.** Train BCE falls to about 1e-3 for every width. Validation BCE bottoms out early and then drifts up: around epoch 60 for 128, 90 for 64 and 170 for 32. Narrower networks overfit more slowly, but 500 epochs is past the best point for all three.
- **Errors are mostly valid designs rejected.** For every width, FN (valid rejected) outnumbers FP (invalid accepted) by about 3 to 1.

## Limitations

- One dataset (1,000 designs) and a 150-design validation split. One error equals 0.67 percentage points of accuracy.
- Width was varied alone. Its interaction with α, the epoch count and activation is untested.
- These are not ensembles and not a `select`/`final` decision. The config default stays 128 × 128.

## Suggested next step

The evidence points at training length and regularization rather than width. A follow-up could cross width {32, 64, 128} with epochs {100, 200, 500} and/or α {0.01, 0.1}, select on validation with several seeds, and then build the `final` ensemble.
