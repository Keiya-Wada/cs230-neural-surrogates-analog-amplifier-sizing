# Model B regressor: frozen, then evaluated once on test (2026-11-27)

**Status: completed.** Model B is frozen into one ensemble file. Its test split was evaluated once, after the freeze. Nothing was trained or re-selected.

**2026-11-30 04:16 UTC:** B stays the regressor. The rev1 regressor trained on 2026-11-29 is not adopted. The freeze was re-checked, not redone: the ensemble, the selection record and the three member checkpoints still match `freeze_manifest.json`. See the decision and the rev1 comparison.


## What was frozen

[`freeze_ensemble.py`](freeze_ensemble.py), train + val only, 17:08 UTC:
- **Members:** the three `ha-C12k` runs of 2026-11-25, seeds 17/29/43, unchanged.
  - Their end-of-recipe weights are used (`final.pt`, epoch 12,000).
  - The ensemble is the mean of the members' standardized outputs, the same rule as in every comparison.
- **File:** `runs/nmcnr-v2v3v4e5a-12800-trainval-torch/final/regressor_ensemble.pt` (gitignored, 235,557 bytes).
  - SHA-256 `bbf4461bb7195a866d533938e599ea3b9fb0f7052ccf8728681a28dd2564953f`.
  - **Tracked copy:** [`regressor_ensemble.pt`](regressor_ensemble.pt) in this folder, byte-identical (same SHA-256).
  - Load it with `circuit_torch.inference.Ensemble('experiments/2026-11-27-regressor-b-final/regressor_ensemble.pt')`. It loads with `torch.load(weights_only=True)`: tensors and plain values only, no pickled code.
  - It uses the same format as `ctorch final`, so `circuit_torch.inference.Ensemble` and `ctorch predict` load it.
- **Records:** the selection record is [`regressor_selection.json`](regressor_selection.json) (decision, evidence, recipe, data and split hashes). [`freeze_manifest.json`](freeze_manifest.json) holds the hashes of the file and of each member `final.pt`; it was written before any test row was loaded.
- **Checks, all passed:**
  - one completed 12,000-epoch run per seed, with train + val loaded and 0 test rows;
  - recipe, data hashes, split hash and train-fitted preprocessing all equal the current train/val pool;
  - each member's logged final validation loss is reproduced;
  - the loaded file equals the mean of the members (to within 1e-12);
  - its validation UGBW p99 in all 7 true-PM bins equals the diagnosis.
- **Selection record location:** `selection_regressor.json` was deliberately not written to the runs folder, because `ctorch final` would then train three new runs.

## Test evaluation

[`evaluate_test.py`](evaluate_test.py), once, 17:09 UTC. The full results are in [`test_metrics.json`](test_metrics.json) and [`test_vs_val.csv`](test_vs_val.csv), which include each seed and a design-level bootstrap.
- **Hash check:** the script refuses to load test unless the ensemble's SHA-256 equals the freeze manifest.
- **Provenance:** the test rows come from the full pool `pooled_nmcnr_v2_v3_v4edges_v5a_12800`. The script first checks two things:
  - the full pool's files still have the hashes recorded when the train/val copy was extracted;
  - the members' train/val copy is unchanged.
  So the training data is exactly the full pool minus these test rows.
- **Leakage:** no test design is a train/val design. The row counts per source equal the pool manifest.
- **What it measures:** the rows are OP-valid designs whose variants passed the measurement gate. So this is the regressor alone, not the classifier + regressor chain.

**Test subsets differ in what had been read before:**

| Source | Test rows / designs | Status before today |
|---|---:|---|
| v3 | 1,761 / 447 | Never loaded. **The clean estimate** on the uniform sampling box |
| v2 | 1,734 / 440 | Designs loaded once for the 2026-11-08 classifier test. One regressor row was printed on 2026-11-21 in a format check. Regressor targets never evaluated. Not untouched |
| v4w, v4l, v5a | 336 / 84, 331 / 84, 895 / 94 | Never read. Targeted runs (narrow W2, short L3, high α), not a uniform sample |

### Results, model B ensemble

Units: gain in dB, PM in degrees (absolute errors); UGBW and power as relative %. The MSE is standardized on B's own train-fitted scale.

| Subset | Split | Rows | MSE | Gain p99 / max | UGBW p50 | UGBW p99 / max | PM p99 / max | Power p99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All | **test** | 5,057 | **2.27e-4** | **0.50** / 1.18 | 0.22 | **2.90** / 32.1 | **2.19** / 33.5 | 0.16 |
| | val | 5,113 | 6.98e-4 | 0.67 / 3.66 | 0.22 | 2.98 / 68.4 | 2.37 / 49.2 | 0.15 |
| v3 (clean) | **test** | 1,761 | 3.79e-4 | 0.41 / 1.18 | 0.21 | **3.11** / 32.1 | **2.84** / 33.5 | 0.14 |
| | val | 1,793 | 6.36e-4 | 0.59 / 1.44 | 0.21 | 2.55 / 48.1 | 2.44 / 39.6 | 0.14 |
| v2 + v3 | **test** | 3,495 | 2.61e-4 | 0.44 / 1.18 | 0.21 | 2.97 / 32.1 | 2.37 / 33.5 | 0.15 |
| | val | 3,617 | 4.59e-4 | 0.60 / 1.76 | 0.21 | 2.73 / 48.1 | 2.33 / 39.6 | 0.14 |
| α ≥ 2.52 | **test** | 1,689 | 2.11e-4 | 0.49 / 1.18 | 0.22 | 4.29 / 12.3 | 3.58 / 8.2 | 0.16 |
| | val | 1,652 | 1.44e-3 | 0.66 / 3.66 | 0.24 | 5.97 / 68.4 | 2.93 / 49.2 | 0.13 |
| True PM > 90° | **test** | 413 | 2.84e-4 | 0.50 / 0.67 | 0.25 | **7.78** / 19.6 | 2.57 / 6.0 | 0.16 |
| | val | 416 | 1.66e-3 | 0.62 / 1.14 | 0.26 | 9.77 / 48.1 | 2.03 / 20.0 | 0.13 |
| True PM ≤ 90° | **test** | 4,644 | 2.21e-4 | 0.49 / 1.18 | 0.21 | 2.50 / 32.1 | 2.09 / 33.5 | 0.16 |
| | val | 4,697 | 6.13e-4 | 0.67 / 3.66 | 0.22 | 2.55 / 68.4 | 2.37 / 49.2 | 0.15 |

The other sources, on test:
- v2: UGBW p99 2.69%, PM p99 2.26°.
- v4w: UGBW p99 1.88%, gain p99 0.47 dB.
- v4l: UGBW p99 1.34%, gain p99 0.69 dB.
- v5a: UGBW p99 3.02%, PM p99 2.07°.

**Design-level bootstrap, 95% intervals** (2,000 resamples; test vs val):
- All rows: UGBW p99 2.4–3.3% vs 2.5–4.3%; PM p99 1.8–2.5° vs 2.0–2.9°; MSE 1.3–3.9e-4 vs 2.8–13.6e-4.
- v3 test: UGBW p99 2.3–3.9%; PM p99 1.8–4.4°.

**Per seed on test (all rows):**
- UGBW p99 3.27 / 3.57 / 3.84% (seeds 17/29/43); the ensemble gives 2.90%.
- PM p99 2.48 / 2.66 / 2.63°; the ensemble gives 2.19°.

## Reading

- **Test agrees with validation at the p99 level.** Subset by subset, the test p99s differ from validation in both directions.
  - Examples: on v3, UGBW p99 is 3.11% on test against 2.55% on val; at α ≥ 2.52, it is 4.29% against 5.97%.
  - Every validation p99 in the bootstrap list lies inside the test interval, or just at its edge (α ≥ 2.52 UGBW: 5.97% against an upper bound of 5.91%).
  - On all rows, test is lower than validation for gain, UGBW and PM, and about equal for power (0.16% vs 0.15%).
  - So, overall, the validation numbers behind the selection were not optimistic.
  - On test, B predicts UGBW to about 0.2% (median) and 2.9% (p99), PM to 2.2° (p99), gain to 0.5 dB (p99) and power to 0.16% (p99).
- **Test MSE is lower than val MSE, because of a few extreme val rows.** Validation holds rows such as `v4l-000738_comp_000` (UGBW 68%, PM 49°), which dominate its MSE. Test's largest errors are smaller: UGBW 32% and PM 33.5°, both in v3 rows at α < 2.52. With about 5,000 rows per split, this comes from a handful of rows, not from a better model on test. Compare the p99s rather than the MSE.
- **The UGBW tail mechanism repeats on test.**
  - Where the true PM is above 90°, UGBW p99 is 7.8% (test) vs 2.5% where it is 90° or below. Validation gave 9.8% vs 2.6%.
  - Of the worst 1% of test UGBW rows, 35% have PM above 90°, against 8% of all test rows. Validation gave 33%.
  - The tail chosen as the next target is therefore real on fresh designs, not an artifact of validation.
- **The ensemble helps.** On all test rows, the ensemble's p99 is below every single seed's for all four targets: for example, UGBW 2.90% against 3.27–3.84%. In small subsets, a single seed sometimes does better.

## Gate-excluded variants are not in training, validation or test

Are any multi-crossing data used in training or test? [`check_gate_exclusions.py`](check_gate_exclusions.py) → [`gate_exclusion_check.json`](gate_exclusion_check.json) (counts only). It checks every variant with a gate record against the exact regressor tables B was trained, validated and tested on, matched by their hashes.
- **Excluded variants:** 713 of 34,586 simulated variants were excluded by the gate.
  - 522 have multiple crossings, 187 have PM out of bounds, and 4 have a suspect phase response.
  - By split: train 495, val 115, test 103. Of these, 357, 81 and 84 respectively are multiple crossings.
- **None of them is a regressor row:** 0 of 23,703 train, 5,113 val and 5,057 test rows. Every one of those rows has a passing gate status, exactly one stored unity crossing and all four metrics trusted.
- **Consequence:** the validation and test numbers above do not cover these variants.
- **Classifier:** it uses only design-level OP labels. The designs that own an excluded variant (train 365, val 83, test 74) are in it as OP-valid designs, but no AC data of the excluded variants are.

## Limitations

- **Holdout reuse:** this is the one evaluation of B on test. **Any later model scored on these rows reuses this holdout**, including a UGBW-tail fix or the integrated classifier + regressor chain. Report it as such, or generate a new test set.
- **v2-test** is not untouched (see the table above). v3-test is the clean subset.
- **v4w, v4l and v5a** test rows come from targeted runs, so the "all" row over-represents two input edges and high α.
- **Small groups:** the PM > 90° p99 values rest on about 4 rows each.
- **Scope:** regressor only, on OP-valid, gate-passing rows. One topology, TT, 25 °C, 1.8 V. Simulator only; no hardware or stability claim. Not a replacement for Practical V1.
