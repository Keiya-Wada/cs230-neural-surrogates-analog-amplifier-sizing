# Datasets for the OP classifier, AC classifier and regressor (2026-11-29)

**Status (2026-11-29 14:25 UTC):**
- All 387 open variants were reviewed by hand. The current datasets are the **rev1** versions below, with that review applied ([details](#version-rev1-the-manual-review-applied)).
- Training configs are prepared, and the trainer's data loader accepts them.
- Nothing was simulated or trained, and nothing is committed (`data/generated/` stays local).

## Summary (current: rev1)

| Model | Dataset in `data/generated/` (train/val copy: `…_trainval`) | One row per | Train | Val | Test (counts only) | Rule |
|---|---|---|---|---|---|---|
| **OP classifier** | `pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5/ml/classifier.jsonl` (byte copy in the regressor folder) | design | 8,960 (5,424 OP-valid / 3,536 not) | 1,920 (1,172 / 748) | 1,920 (1,149 / 771) | unchanged |
| **AC classifier** | `acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1` | variant of an OP-valid design | 24,198: 12,178 accept / 12,020 reject | 5,228: 2,571 / 2,657 | 5,160: 2,578 / 2,582 | reject if PM < 0°, GM < 12 dB, (near) multiple crossing, suspect phase response, or rejected in the manual review |
| **Regressor** | `pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8_rev1` | variant | 14,916 rows (5,084 designs) | 3,159 (1,084) | 3,166 (1,075) | no (near) multiple crossing, trusted PM, GM > 8 dB; minus the manual review's rejects |

- **Overlap:** every AC accept is a regressor row. The regressor also holds AC rejects:
  - train 2,738, val 588, test 588;
  - these are variants with 8 < GM < 12 dB, plus 84 train/val marked "reject, keep in regressor" in review.
- **Training configs:**
  - `code/circuit_torch/configs/acq_v2v3v4e5a_12800_nmc0p5_gm12_rev1_trainval.json`
  - `code/circuit_torch/configs/nmcnr_v2v3v4e5a_12800_nmc0p5_gm8_rev1_trainval.json` (OP classifier and regressor)
- **SHA-256:**
  - AC `ml/classifier.jsonl`: `0d6b3e19…` (all splits), `f77750d4…` (train/val).
  - Regressor `ml/regressor.jsonl`: `1c9e1ffc…` (all splits), `60835c11…` (train/val).
- The first versions (`…_gm12`, `…_gm8`, before the review) are kept unchanged, with their own configs.

## Definitions

- **GM** (`gain_margin_db`, from `margins_…`):
  - −|A| at the first −180° phase crossing.
  - When the sweep never reaches −180°, GM is empty and counts as above any limit. This happens in 3 gate-passing variants, whose phase stays above −148° up to 1 GHz, where |A| is below −77 dB.
- **PM:** the validator's trusted phase margin (policy 2.3.0).
- **(Near) multiple crossing:** more than one 0 dB crossing, or the policy 2.4.0 near-multiple-crossing rule (a turning point within 0.5 dB of 0 dB, or one the sweep cannot rule out).

## The three datasets

**OP classifier: unchanged.**
- `pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5/ml/classifier.jsonl`, one row per design: 8,960 train, 1,920 val and 1,920 test designs.
- The regressor folder below holds a byte copy, checked against the original.

**AC classifier:** `data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12{,_trainval}`.
- **Rows:** one per variant of an OP-valid design (all 34,586). They are the `margins_…` rows, byte-identical, with three keys appended: `ac_acceptable`, `reject_reasons` and `stability_status_v2_4`.
- **Label:** `ac_acceptable` = 0 when any reason applies, otherwise 1. Every applicable reason is listed:
  - `multiple_crossing`
  - `near_multiple_crossing`
  - `pm_below_0deg`
  - `gm_below_12db`
  - `suspect_phase_response`
- **`suspect_phase_response` is an added reject reason (191 variants).**
  - These variants fail the 2.3.0 gate as "PM out of bounds" or "suspect phase response": the phase rises back above 0° after the gain has dropped (measured "PM" 211–334°). The validator treats that as typical of right-half-plane open-loop poles.
  - They have no trusted PM or GM, so they cannot be labelled acceptable.
  - The review list does not cover them. They are labelled rejects with their own reason; the 2.4.0 AC-quality dataset had left them out.

| | Train | Val | Test (rule applied; counts only) |
|---|---:|---:|---:|
| Rows (designs) | 24,198 (5,424) | 5,228 (1,172) | 5,160 (1,149) |
| Accept | 12,257 (50.7%) | 2,592 (49.6%) | 2,594 |
| Reject | 11,941 | 2,636 | 2,566 |
| … `gm_below_12db` | 11,690 | 2,576 | 2,526 |
| … `pm_below_0deg` (every one also has GM < 12 dB) | 2,499 | 598 | 532 |
| … `multiple_crossing` | 357 | 81 | 84 |
| … `near_multiple_crossing` | 223 | 48 | 33 |
| … `suspect_phase_response` | 138 | 34 | 19 |
| Rejected for a reason other than GM | 251 | 60 | 40 |

Reasons overlap, so the reason rows add up to more than the rejects. `ml/classifier.jsonl` SHA-256: all splits `ea76165f…`, train/val `35ce38e6…`.

**Regressor:** `data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8{,_trainval}`.
- **`ml/regressor.jsonl`:** the policy 2.4.0 pool's regressor rows (single crossing, no near-multiple crossing, trusted PM) with GM > 8 dB. They are byte copies in the original order.
- **`ml/classifier.jsonl` and `validated/samples.jsonl`:** byte copies of the 2.4.0 pool's files (the OP classifier's data).
- Every regressor row has PM ≥ 0°.

| | Train | Val | Test (counts only) |
|---|---:|---:|---:|
| Regressor rows (designs) | 15,024 (5,106) | 3,182 (1,090) | 3,166 (1,075) |
| Rows before the GM limit (2.4.0 pool) | 23,480 | 5,065 | 5,024 |
| Removed, GM ≤ 8 dB | 8,456 | 1,883 | 1,858 |
| Designs that lose every regressor row | 318 | 82 | 74 |

- **Against the AC classifier:** every AC-accepted variant is a regressor row. The regressor also keeps 3,929 AC rejects (all splits), all with 8 < GM < 12 dB: the extra margin the 8 dB limit allows.
- `ml/regressor.jsonl` SHA-256: all splits `3bae6eef…`, train/val `15ad479f…`.

**Training configs** (prepared, not run):
- `code/circuit_torch/configs/acq_v2v3v4e5a_12800_nmc0p5_gm12_trainval.json`
- `code/circuit_torch/configs/nmcnr_v2v3v4e5a_12800_nmc0p5_gm8_trainval.json`

They are copies of the current 2.4.0 configs, with only the experiment id and data paths changed. `circuit_torch.data.load_task` loads train/val from both: AC classifier 24,198 / 5,228 rows; OP classifier 8,960 / 1,920 designs; regressor 15,024 / 3,182 rows.

## Gain peaking among the variants the AC classifier accepts

- **Measure:** the round-1 measure, `find_candidates.bump`, with its 0.5 dB floor lowered to a 1e-6 dB numerical floor. That catches any rise of |A| above an earlier minimum before the first 0 dB crossing.
- **Result:** 100 train/val AC-accepted variants rise; the largest rise is 2.73 dB. Test has 16, 4 of them above 0.5 dB (counts only).

| Rise | > 0.5 dB | > 0.1 dB | > 0.01 dB | > 0.001 dB |
|---|---:|---:|---:|---:|
| Variants | 37 | 74 | 95 | 100 |

| Earlier peaking review of the 100 | Variants |
|---|---:|
| Rejected in review round 1 (all 37 with a rise above 0.5 dB) | 37 |
| In round 3, not yet decided | 45 |
| Rejected by the steep-drop rule (round 2), not by the reviewer | 3 |
| Rejected by the phase rule (round 2), not by the reviewer | 1 |
| Not reviewed before | 14 |

**Earlier peaking-review rejects inside the new datasets** (train/val):
- **AC classifier:** 41 are labelled accept: 37 round-1 review rejects, 3 steep-drop-rule rejects and 1 phase-rule reject. All 41 are in the review list.
- **Regressor:** 156 are regressor rows:
  - 128 round-1 review rejects;
  - 15 phase-rule rejects;
  - 13 steep-drop-rule rejects.
- **Also in the regressor:** 193 round-3 variants not yet decided, and 1 round-3 accept.
- The dataset rule does not use the peaking review. Whether review rejects should leave the AC accepts or the regressor is open (see below).

## Version rev1: the manual review applied


**Review decisions** on 387 train/val variants (no accepts):

| Group | Reject | Reject, keep in regressor |
|---|---:|---:|
| AC accept, \|A\| rises before the crossing (59) | 7 | 52 |
| … also rejected in the peaking review (41) | 32 | 9 |
| Regressor row only, 8 < GM < 12 dB, rejected in the peaking review (115) | 92 | 23 |
| Suspect phase response (172) | 172 | — |

**Applied to train/val exactly:**
- **AC classifier:** 100 AC accepts become rejects (79 train, 21 val), with reason `owner_review_reject`.
- **Regressor:** the 131 "reject" rows leave it (108 train, 23 val); the 84 "reject, keep in regressor" rows stay.
- **Suspect-phase variants:** already AC rejects; the review confirms them.

**Applied to test** (test was not looked at, counts only):
- **AC, by rule** : an AC accept whose |A| rises before the first crossing becomes a reject (`gain_peaking_before_crossing`), as the review did with all 100 in train/val. This changes 16 test variants.
- **Regressor: unchanged.** The test rows of `…_gm8` all stay (3,166).
  - Test regressor rows are not filtered by a peaking rule: some AC rejects are kept in the regressor on purpose, so it sees more examples.
  - The first rev1 build (14:20 UTC) with that rule was deleted unused and rebuilt (14:33 UTC). The AC files and the regressor's train/val copy came out byte-identical.
- **Label source:** every AC row records `label_source`: `rule`, `owner review` (387 train/val) or `rule from the owner review` (35 test).

**Checks:**
- AC rows: every margins field byte-identical, with four keys appended; the label equals "no reasons"; the only label changes from `…_gm12` are the 100 + 16 above.
- Regressor rows: an ordered subset of `…_gm8`.
- OP-classifier and validated files are identical to the 2.4.0 pool's.
- Each `_trainval` copy equals its all-splits file minus test.
- Every AC accept is a regressor row.
- The trainer's `load_task` loads both rev1 configs (train/val).
- Before applying, the script checks that every train/val AC accept with a rise, and every regressor row with a rise above 0.5 dB, was in the review.
- **Split integrity** ([`check_splits.py`](check_splits.py) → [`split_check.json`](split_check.json)). Checked on all six files (OP classifier, AC classifier and regressor, all splits and train/val copies); all pass:
  - every design id is in one split;
  - every design's split equals its source run's;
  - every variant row has its design's OP-classifier split, and only OP-valid designs have variants;
  - the train/val copies hold no test row;
  - no design (7 transistor inputs) or variant (10 inputs) appears with identical inputs in two splits under different ids.

## Checks

- Inputs verified against their manifests' SHA-256: the margins dataset and both 2.4.0 pool versions.
- AC rows: every source field byte-identical; the label equals "no reason"; no accept breaks the rule.
- Regressor rows: an ordered subset of the source lines; no row with GM ≤ 8 dB.
- The OP classifier and validated files are identical to the 2.4.0 pool's, all splits and train/val.
- Each `_trainval` copy equals its all-splits file minus test.
- History:
  - A first run stopped on a missing `split` field in `validated/samples.jsonl` (the split now comes from the design rows); its partial output was deleted.
  - The dataset was then built three times, the last two to make the review-list labels clearer. The last two builds' data files have identical hashes.

## Limitations

- GM and PM come from the stored 40-per-decade sweep, with linear interpolation in log f.
- The near-multiple-crossing margin (0.5 dB) and the GM limits are provisional screens, not PVT guarantees.
- Simulator only: one topology, TT, 25 °C, 1.8 V.
