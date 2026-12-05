# AC classifier rev1: frozen ensemble (2026-11-29)

Frozen after the AC classifier tuning, which kept the rev1 recipe.

**Status:**
- Frozen 2026-11-30 04:16 UTC by [`freeze_ensemble.py`](freeze_ensemble.py).
- Frozen on validation evidence only. The test split was evaluated once afterwards, on 2026-12-03 ([test result](#test-result-2026-12-03)).
- The stored threshold is the recipe's 0.5.

## What is frozen

The three rev1 AC classifier runs of rev1 training, packed unchanged. Nothing was re-selected or retrained.

- **Recipe:** 10 → 32 → 32 → 1 ReLU, float64, L2 α 0.01, Adam lr 1e-3, batch 64, 500 epochs (the crossing flag's recipe).
- **Weights:** the end-of-recipe `checkpoints/final.pt` (epoch 500), not `best.pt`.
- **Data:** `data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/`, label `ac_acceptable` (1 = acceptable), with scalers fitted on train. Train has 24,198 variants and val 5,228. The dataset and split hashes are in [`classifier_selection.json`](classifier_selection.json).
- **Ensemble rule:** P(acceptable) = the mean of the three members' probabilities; predicted acceptable if P ≥ 0.5.
- **File:** `runs/acq-v2v3v4e5a-12800-nmc0p5-gm12-rev1-trainval-torch/final/classifier_ensemble.pt` (gitignored), 44,749 bytes, SHA-256 `d9948bf84afc19e514a6cf62424d971ddc28c91a1839d559aaa60e771d9a417d`.
  - **Tracked copy:** [`classifier_ensemble.pt`](classifier_ensemble.pt) in this folder, byte-identical (same SHA-256).
  - It is in the `ctorch final` format, so `circuit_torch.inference.Ensemble` and `ctorch predict` load it (`weights_only=True`).
  - The selection record is next to it and copied here. The member hashes are in [`freeze_manifest.json`](freeze_manifest.json).

| Seed | Run | `final.pt` SHA-256 (first 16) | Val accuracy | False accepts / false rejects |
|---|---|---|---:|---:|
| 17 | `acq-rev1-h32-a0.01-07616aee-s17-20261129T144247Z-b1c3` | `a70772e52a1afe00` | 97.76% | 76 / 41 |
| 29 | `acq-rev1-h32-a0.01-07616aee-s29-20261129T144248Z-54fe` | `b0d4a9798f23cc94` | 97.63% | 59 / 65 |
| 43 | `acq-rev1-h32-a0.01-07616aee-s43-20261129T144248Z-2c57` | `1d91491bc4cafce4` | 97.65% | 51 / 72 |

## Checks (all passed before and after writing)

- **Each seed has exactly one completed run,** at 500/500 epochs, which loaded only train and val (0 test rows).
- **The recipe matches.** It equals the config's classifier model and the threshold is 0.5.
- **The data matches.** Dataset hashes, split hash and the train-fitted preprocessing all equal what the current train/val copy gives.
- **Each member's `final.pt` reproduces its run's records:** its logged final val BCE (rtol 1e-9) and its `predictions_val.csv` probabilities.
- **The loaded ensemble equals the mean of the member probabilities** (atol 1e-12).
- **Its validation metrics equal the rev1 ensemble in the tuning experiment's `final_comparison.json`.** That file was computed independently, from the CSVs.

## Validation metrics (ensemble, threshold 0.5)

Val BCE 0.0485 and accuracy 98.03%, with 103 errors in 5,228 variants:
- **False accepts:** 49 of 2,657 rejects (1.84%) predicted acceptable.
- **False rejects:** 54 of 2,571 acceptable variants (2.10%) predicted reject.
- **Precision:** 98.09%.

The errors by label group are the rev1 columns of the tuning experiment's `final_errors_by_group.csv`: 64 of the 103 lie within 1 dB of the 12 dB gain-margin threshold. Per-variant probabilities are in [`val_probabilities.csv`](val_probabilities.csv), with GM, PM, reject reasons and label source.

## Threshold on validation (information only; the stored threshold stays 0.5)

From [`threshold_sweep_val.csv`](threshold_sweep_val.csv) (all thresholds 0.05–0.95):

| Threshold | False accepts (of 2,657) | False rejects (of 2,571) | Errors | Accuracy |
|---:|---:|---:|---:|---:|
| 0.30 | 97 | 18 | 115 | 97.80% |
| 0.40 | 68 | 36 | 104 | 98.01% |
| **0.50** | **49** | **54** | **103** | **98.03%** |
| 0.55 | 43 | 60 | 103 | 98.03% |
| 0.60 | 33 | 73 | 106 | 97.97% |
| 0.65 | 24 | 80 | 104 | 98.01% |
| 0.70 | 19 | 99 | 118 | 97.74% |
| 0.80 | 9 | 128 | 137 | 97.38% |
| 0.90 | 6 | 178 | 184 | 96.48% |

- **Between 0.40 and 0.65 the error count barely changes** (103–106); raising the threshold swaps false accepts for false rejects. At 0.65 there are 24 false accepts and 80 false rejects, against 49 and 54 at 0.5.
- **A false accept means trusting the regressor's prediction for a variant whose AC response is not acceptable.** If that costs more than discarding a good variant, a threshold of up to ≈0.65 costs almost no accuracy.
- **The threshold is a project choice.** Choosing it on validation is allowed. Changing it would mean either applying it to `raw_outputs` or writing a new file; the frozen file is not edited.

## Use

```sh
.venv/Scripts/python code/circuit_torch/ctorch.py --config code/circuit_torch/configs/acq_v2v3v4e5a_12800_nmc0p5_gm12_rev1_trainval.json predict --ensemble experiments/2026-11-29-ac-classifier-rev1-final/classifier_ensemble.pt --input <raw inputs .csv> --output <new .csv>
```

The input CSV needs the 10 feature columns stored in the file: `W1_um, L1_um, W2_um, L2_um, W3_um, L3_um, Ibias_uA, C0_pF, C1_pF, R0_ohm`, in physical units. The output adds `prob_valid` (= P(AC acceptable)) and `accepted` (P ≥ 0.5). These are surrogate estimates, not SPICE results.

## Test evaluation at four thresholds (pre-registered 2026-12-03)

Each classifier was evaluated once on its test split, at thresholds 0.3, 0.5, 0.7 and 0.9, with precision reported because false positives matter most for design.

[`evaluate_test.py`](evaluate_test.py) evaluates this frozen ensemble once on the 5,160 test variants of the full `acq_…_gm12_rev1` dataset.

**Before loading anything, it checks:**
- the ensemble and its tracked copy against [`freeze_manifest.json`](freeze_manifest.json);
- the recipe against the config;
- the two dataset files against their manifests and the selection record.

**When it runs, it first checks:**
- the full file's train/val rows equal the train/val copy, row for row;
- the test count equals the dataset manifest;
- no test design is a train/val design.

**What it reports:**
- **Thresholds:** 0.3, 0.5 (stored), 0.7 and 0.9 (what inverse design requires of its candidates), fixed in the script before any test row is loaded.
- **Per threshold:** precision, false accepts, false rejects, accuracy, a Wilson interval, and the errors within 1 dB of the 12 dB gain-margin limit; BCE once, since it does not depend on the threshold.
- **Subsets:** all variants, each source run, the v2 + v3 uniform box, and each label source.
- **Each member:** the same metrics for every seed.
- **Probabilities:** every test probability, in `test_probabilities.csv`.

It refuses to run if its outputs exist, so the test split is evaluated once. Nothing is selected on the result.

`--check-val` runs the same code on the validation split of the train/val copy and writes nothing. It reproduced:
- the frozen validation record: 49 / 54 at 0.5, the same BCE, and 64 errors near the 12 dB limit;
- every threshold row of [`threshold_sweep_val.csv`](threshold_sweep_val.csv) used here;
- [`val_probabilities.csv`](val_probabilities.csv) to within 1e-5.

**What test has been exposed to:**
- Its labels come from the fixed rules only, and the data build looked only at aggregate counts.
- Model B's test (2026-11-27) loaded the inputs and regressor targets of the gate-passing test variants, but not these labels.
- No test variant was plotted.

```sh
.venv/Scripts/python -I experiments/2026-11-29-ac-classifier-rev1-final/evaluate_test.py --check-val
.venv/Scripts/python -I experiments/2026-11-29-ac-classifier-rev1-final/evaluate_test.py    # once
```

## Test result (2026-12-03)

The script was committed in `bd833f6`, then run once at 18:00 UTC. Its outputs:
- [`test_metrics.json`](test_metrics.json): every subset and threshold, plus each member;
- [`test_probabilities.csv`](test_probabilities.csv): every test variant, with GM, PM, reject reasons and label source.

The ensemble's SHA-256 matched the freeze manifest. Test has 5,160 variants of 1,149 designs: 2,578 acceptable and 2,582 rejected.

| Subset | Threshold | Precision | False accepts | False rejects | Accuracy | BCE |
|---|---:|---:|---:|---:|---:|---:|
| All test (5,160) | 0.3 | 96.94% | 81 | 12 | 98.20% | 0.0343 |
| | **0.5** | **98.75%** | **32** | **41** | **98.59%** | |
| | 0.7 | 99.68% | 8 | 82 | 98.26% | |
| | 0.9 | 99.92% | 2 | 161 | 96.84% | |
| v2 + v3 uniform box (3,548) | 0.5 | 98.63% | 22 | 31 | 98.51% | 0.0354 |
| | 0.9 | 100.00% | 0 | 120 | 96.62% | |
| v4w / v4l / v5a (336 / 336 / 940) | 0.5 | 98.93 / 99.53 / 98.76% | 2 / 1 / 7 | 0 / 4 / 6 | 99.40 / 98.51 / 98.62% | 0.028 / 0.037 / 0.031 |

**Reading:**
- **Test is better than validation.** At 0.5 there are 73 errors (1.41%; Wilson 95% 1.13–1.78%) against 103 on validation, and the BCE is 0.0343 against 0.0485. So the validation numbers were not optimistic.
- **The errors still sit at the label boundary.** 46 of the 73 lie within 1 dB of the 12 dB gain-margin limit, against 64 of 103 on validation.
- **False accepts:**
  - At 0.5, 32 of 2,582 rejected variants pass (1.24%).
  - At 0.9, the level inverse design requires, 2 pass, at the cost of 161 rejected acceptable variants of 2,578.
  - Both false accepts at 0.9 are in v4w, the narrow-W2 run. In the uniform box there are none.
- **The rules from the manual review:** 35 test variants take their label from those rules, all of them rejects (16 for gain peaking before the crossing, 19 for a suspect phase response). The classifier accepts 2 of them at 0.5 and none at 0.7 or above.
- **The ensemble helps.** The members make 102, 88 and 93 errors at 0.5; the ensemble makes 73.
- **Nothing changes as a result:** the stored threshold stays 0.5, and no choice is made on these numbers.
- **Holdout reuse:** any later AC classifier scored on these variants reuses this holdout.

## Not done
- **The rev1 regressor is not frozen.** It was not part of this decision. In a separate decision the same day, model B was kept as the regressor (decision).
- **Limitations:** the selection used validation only, which was reused during the tuning. Test was evaluated once, after the freeze. The labels come from the simulator (no hardware validation).
