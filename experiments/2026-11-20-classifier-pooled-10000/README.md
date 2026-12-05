# Classifier retrained on the pooled 10,000-design dataset, frozen recipe unchanged (2026-11-20)

**What this is:** the frozen 2026-11-08 classifier recipe, retrained without any hyperparameter change on v2 + v3 pooled. The [validation result](#validation-result) is below. The test split was evaluated once, on 2026-12-03 at the owner's request, at four pre-registered thresholds ([test result](#test-result-2026-12-03)).

## Data

| | Value |
|---|---|
| Pooled dataset | `data/generated/pooled_nmcnr_v2_v3_10000/` (local, gitignored), built by `data/generator/scripts/pool_runs.py` |
| Sources | v2 `20261108T132003Z_360d9d22a8` (seed 231) + v3 `20261120T152713Z_30699bbeb2` (seed 232, otherwise identical config) |
| Split | Each design keeps its source run's split (decision): train 7,000 / val 1,500 / test 1,500 |
| Labels (valid / invalid) | train 4,172 / 2,828; val 917 / 583 |
| Clean test | v3-test only (750 designs). v2-test was evaluated once on 2026-11-08 and is reported separately |
| Leakage check | 0 identical designs within or across runs; v2-test → v3-train nearest-neighbour distances match v2-test → v2-train ([`overlap_v2_v3.json`](overlap_v2_v3.json)) |

## Recipe (unchanged from 2026-11-08)

7 → 32 → 32 → 1 ReLU, float64; L2 α 0.1; Adam lr 1e-3, batch 64, 500 epochs, no L-BFGS; fresh Glorot initialization; mean of seeds 17/29/43; threshold 0.50.

- [`carry_selection.py`](carry_selection.py) copies `selected_model` verbatim from the frozen selection. It refuses to run if the features, threshold, seeds or instrumentation differ from the frozen config. [`selection_classifier.json`](selection_classifier.json) is the tracked copy.
- The member runs have the same config hash as the frozen ones (`final-6bab87fd-s{17,29,43}-…`).
- With 7,000 training designs instead of 3,500, the 500 epochs are about 2× as many Adam updates (110 batches per epoch instead of 55). This is a consequence of keeping the epoch count, not a tuning change.

```sh
.venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/carry_selection.py
.venv/Scripts/python code/circuit_torch/ctorch.py --config code/circuit_torch/configs/nmcnr_v2v3_10000.json final --task classifier
.venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/compare_val.py      # validation only
.venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/evaluate_test.py    # superseded by evaluate_test_thresholds.py; never run
```

Training took 4 minutes on the CPU (16:34–16:39 UTC). Seed 29 logged a validation-loss warning: from step 420, its loss stayed more than 5% above its best (0.0368 at epoch 370), and it ended at 0.0377. The ensemble uses the end-of-recipe weights, as before.

- Artifacts: `runs/nmcnr-v2v3-10000-torch/final/classifier_ensemble.pt` and `classifier_val_metrics.json` (gitignored).
- The ensemble's SHA-256 is in [`val_comparison.json`](val_comparison.json).

## Validation result

Both ensembles are scored on the same pooled validation split. v2-val is the 5k model's own validation set, and it was used to choose the recipe. v3-val is new to both models.

| Ensemble | Subset | n | Errors | FP invalid accepted | FN valid rejected | Accuracy | BCE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pooled 10k** | pooled val | 1,500 | **21** | 9 | 12 | **98.60%** | **0.0393** |
| | v2-val | 750 | 9 | 4 | 5 | 98.80% | 0.0407 |
| | v3-val | 750 | 12 | 5 | 7 | 98.40% | 0.0379 |
| Frozen 5k | pooled val | 1,500 | 25 | 9 | 16 | 98.33% | 0.0415 |
| | v2-val | 750 | 12 | 5 | 7 | 98.40% | 0.0444 |
| | v3-val | 750 | 13 | 4 | 9 | 98.27% | 0.0385 |

The frozen 5k row on v2-val (12 errors, BCE 0.0444) reproduces its recorded 2026-11-08 validation result exactly, which confirms that the pooled loader and prefixed IDs match v2.

**Paired comparison (same designs), exact McNemar test:**
- Pooled validation: 3 designs only the 10k model gets wrong, 7 only the 5k model gets wrong, and 18 both get wrong (p = 0.34).
- v3-val: 3 / 4 / 9 (p = 1.0).

**Per member (pooled val, errors / BCE):**
- 10k: s17 26 / 0.0423, s29 23 / 0.0377, s43 23 / 0.0403.
- 5k: s17 26 / 0.0421, s29 23 / 0.0415, s43 28 / 0.0426.

All numbers are in [`val_comparison.csv`](val_comparison.csv). Per-design probabilities for both models are in [`val_probabilities.csv`](val_probabilities.csv).

## Reading

- **Doubling the data helps only a little here.** Pooled-validation BCE falls 5% (0.0415 → 0.0393) and errors fall from 25 to 21. This is not significant (p = 0.34), and on the v3-val half, which is new to both models, the two are equal (12 vs 13). The earlier 1k → 5k step roughly halved the error rate; 5k → 10k does not repeat that.
- **The remaining errors are mostly the same designs.** 18 of the 28 designs either model misclassifies are wrong for both. This suggests designs near the operating-point boundary that the 7 inputs do not separate well, rather than a lack of data. The data does not tell us which.
- **Expected error rate:** the 10k ensemble's validation error rate is 1.4% (Wilson 95% CI 0.9–2.1%). The clean figure will come from v3-test.
- **The recipe was not re-tuned for the larger dataset.** α and the epoch count were chosen on 3,500 training designs. With twice the data, a weaker α or fewer epochs might be optimal. Seed 29's warning hints at mild late overfitting at 2× the updates. Exploring that would be a new selection on validation; it was not done here.

## Test evaluation at four thresholds (pre-registered 2026-12-03)

Each classifier was evaluated once on its test split, at thresholds 0.3, 0.5, 0.7 and 0.9, with precision reported because false positives matter most for design.

[`evaluate_test_thresholds.py`](evaluate_test_thresholds.py) replaces `evaluate_test.py`, which was never run. The model, test data and subsets are the same; it adds three things:
- **Thresholds 0.3, 0.7 and 0.9**, beside the stored 0.5. They are fixed in the script before any test row is loaded:
  - 0.5 is the gate threshold;
  - 0.9 is what inverse design requires of its candidates ([`optimizer.py`](../../code/inverse_design/inverse_design/optimizer.py) lines 170 and 350–351);
  - 0.3 and 0.7 complete the report table.
- **An "all" subset**, next to v3-test (clean) and v2-test (used once on 2026-11-08 by the 5k classifier).
- **Every test probability saved** (`test_probabilities.csv`), so the test split is never read again.

The script refuses to run if its outputs, or `evaluate_test.py`'s, already exist. Before it loads anything, it checks the ensemble's hash against [`val_comparison.json`](val_comparison.json) and the data hashes against the train/val extract manifest.

`--check-val` runs the same code on the validation split of the train/val copy, which holds no test row, and writes nothing. It reproduced the validation record: 9 false accepts and 12 false rejects at 0.5, the same BCE, and probabilities within 1e-5 of `val_probabilities.csv`.

Test status of v3-test: model B's 2026-11-27 test read the regressor rows of its OP-valid designs, which implies their OP label. No choice about this classifier has been made since it was frozen on 2026-11-20.

```sh
.venv/Scripts/python -I experiments/2026-11-20-classifier-pooled-10000/evaluate_test_thresholds.py --check-val
.venv/Scripts/python -I experiments/2026-11-20-classifier-pooled-10000/evaluate_test_thresholds.py    # once
```

## Test result (2026-12-03)

The script was committed in `bd833f6`, then run once at 18:00 UTC. Its outputs:
- [`test_metrics.json`](test_metrics.json): every subset and threshold, plus each member;
- [`test_probabilities.csv`](test_probabilities.csv): every test design;
- [`test_errors.csv`](test_errors.csv): the errors at 0.5.

The ensemble's SHA-256 was `dc32a6fa…`, equal to the validated file. Test has 887 valid and 613 invalid designs.

| Subset | Threshold | Precision | False accepts | False rejects | Accuracy | BCE |
|---|---:|---:|---:|---:|---:|---:|
| All test (1,500) | 0.3 | 98.23% | 16 | 1 | 98.87% | 0.0309 |
| | **0.5** | **99.55%** | **4** | **3** | **99.53%** | |
| | 0.7 | 100.00% | 0 | 23 | 98.47% | |
| | 0.9 | 100.00% | 0 | 65 | 95.67% | |
| v3-test, clean (750) | 0.5 | 99.55% | 2 | 1 | 99.60% | 0.0326 |
| | 0.9 | 100.00% | 0 | 34 | 95.47% | |
| v2-test, used once before (750) | 0.5 | 99.55% | 2 | 2 | 99.47% | 0.0293 |

**Reading:**
- **Test is better than validation.** At 0.5 there are 7 errors on test against 21 on validation (Wilson 95% interval of the test error rate: 0.23–0.96%), and the BCE is 0.0309 against 0.0393. The v3-test subset, never loaded before, gives 3 errors in 750 designs. So the validation numbers were not optimistic.
- **False accepts:**
  - At 0.5, 4 of 613 invalid designs pass (0.65%).
  - At 0.7 and 0.9, none of the 613 passes. The cost is 23 and 65 rejected valid designs, of 887.
- **The ensemble helps.** The three members make 16, 11 and 11 errors at 0.5; the ensemble makes 7.
- **Nothing changes as a result:** the stored threshold stays 0.5, and no choice is made on these numbers.
- **Holdout reuse:** any later OP classifier scored on these designs reuses this holdout.

## Limitations

Single topology (`Leung_NMCNR_Pin_3`), SKY130 tt, 25 °C, 1.8 V, CL 10 pF, and the sampled input ranges. "Valid" is the role-based OP policy 2.2.0, not a stability or performance guarantee. This model is not adopted as a project default and does not replace Practical V1.
