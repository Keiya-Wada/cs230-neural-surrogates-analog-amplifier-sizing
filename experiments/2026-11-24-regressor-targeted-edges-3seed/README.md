# Regressor seeds 29 and 43 on the targeted-edge data, and the 3-seed comparison (2026-11-24)

**Status: completed.** Protocol written 2026-11-24, before seeds 29 and 43 were trained. They trained 09:54–12:09 UTC and were compared at 12:09 UTC. Validation only. Test rows are never loaded and are not on disk in the dataset the training reads. [Results](#results-validation-only-3-seeds).

**Decision (2026-11-24):** the v2 + v3 + v4 pool was adopted for the regressor, and the PM/UGBW tail became the next data target.

**Outcome: three of the four reading criteria pass; B2 fails narrowly.**
- The edge gains reproduce in every seed and sit far outside the baseline's seed spread (A1, A2).
- The rest of val is unchanged (B1).
- Old-val UGBW p99 is 5.3% worse on the 3-seed mean, against the 5% guard (B2).

This completes the seed-17 round. Seed 17 showed large gains at the two gain-tail edges, but a single seed can't separate the data effect from training noise. The proposed decision to train the regressor on v2 + v3 + v4 is pending these seeds. It says the decision would change if seeds 29/43 do not reproduce the edge gains, or if the rest of val gets worse across seeds.

There is still no random-data control. Three seeds show whether the change is reproducible, but not how much of it comes from targeting rather than 20% more data.

## Training

- Data: `pooled_nmcnr_v2_v3_v4edges_11800_trainval`, the same copy as seed 17. Train is 19,752 rows (5,007 designs) and val is 4,270 rows (1,082 designs). Test is physically removed.
- Config: [`nmcnr_v2v3v4e_11800_trainval.json`](../../code/circuit_torch/configs/nmcnr_v2v3v4e_11800_trainval.json), unchanged.
- Recipe (agreed 2026-11-23): 10 → 64 → 64 → 64 → 4 tanh, float64, L2 α 1e-4, Adam lr0 1e-3, batch 256, 12,000 epochs, schedule C (constant to epoch 9,000, then cosine to 1e-5), no L-BFGS, every epoch evaluated.
- Stage `tgt-C12k`, seeds 29 then 43, in series (one training process at a time): [`run_targeted_seeds.py`](run_targeted_seeds.py). The driver checks that the seed-17 run is completed and has exactly the same model configuration.
- Expected time: about 95 min per seed, as for seed 17.

## Comparison (fixed before training)

[`compare_3seed.py`](compare_3seed.py) evaluates six models on the same rows:

- **Targeted:** `tgt-C12k` seeds 17, 29 and 43, trained on v2 + v3 + v4.
- **Baseline:** `lrd-C-tail12000` seeds 17, 29 and 43, trained on v2 + v3 only with the same recipe (the α 1e-4 arm of the L2 α experiment).

The subsets are the seed-17 ones: `old_val` (v2 + v3 val, 917 designs), its `narrow_W2` (W2 ≤ 1.0 µm), `short_L3` (L3 ≤ 0.45 µm) and `neither_edge` parts, `old_val_tail13` (optimistic), the fresh `new_val_v4w`, `new_val_v4l` and `new_val_v4_all`, and `old_train`.

- **One common scale:** standardized MSE uses the baseline's train-fitted target scaler. All three baseline seeds fit the same scaler on the same rows, and the script asserts this. Errors are also given in report units (gain dB and PM degrees absolute, UGBW and power relative %).
- **Per family:** each seed, the 3-seed mean, std, min and max, and the 3-seed ensemble. The ensemble averages the three seeds' standardized outputs, as in the L2 α experiment.
- **Sanity checks:** the v2 + v3 rows of the new pool equal the old pool. Each baseline seed's old-val MSE reproduces its logged final val loss. The seed-17 numbers reproduce the seed-17 `comparison.csv`.

**Reading criteria.** These were set before training. They make the proposed decision's "what would change this" concrete.

| Check | Passes if |
|---|---|
| A1. Edge gains, paired by seed | For each seed (17, 29, 43), the targeted MSE is below the same-seed baseline on `old_val_narrow_W2`, `old_val_short_L3` and `new_val_v4_all` |
| A2. Edge gains beyond seed noise | On each of those three subsets, the targeted 3-seed mean is below the lowest baseline seed |
| B1. Rest of val not worse | On `old_val_neither_edge`, the targeted 3-seed mean MSE is no more than 5% above the baseline 3-seed mean |
| B2. No tail regression | On `old_val`, no target's 3-seed mean p99 error is more than 5% above the baseline's (the p99 guard of the L2 α experiment) |

If all four pass, the seeds support the proposed decision. If any fails, the results say which one and by how much.

**Tail stability (exploratory, not part of the criteria).** This asks whether the remaining PM/UGBW tail is a data gap or seed noise.

- For each target and family, take each seed's top 1% of val rows (43 of the 4,270 pooled val rows). Count how many rows are in all three seeds' top 1%, in two, or in one.
- Report the share of the ensemble's top-1% rows with α = R0·gm23 ≥ 1.59 (the upper third of the sampled α range), against all val rows.
- Reading, set in advance: if more than half of a seed's top-1% rows are in all three seeds' top 1%, the tail is systematic (most likely a coverage gap). If fewer than a quarter are, it is mostly seed noise. Anything in between is mixed.

**Dry run (2026-11-24, while seed 29 was training).** `compare_3seed.py` was tested on a scratch copy outside the repository, with the seed-17 run standing in for targeted seeds 29 and 43. All sanity checks passed. The baseline 3-seed mean old-val MSE (1.014e-3) and ensemble (8.56e-4) match the L2 α experiment. The dry run also showed the baseline family's tail-stability numbers, which only use existing runs. The criteria and the tail-stability reading above were written before the dry run and were not changed after it. The dry-run outputs are not kept.

## Results (validation only, 3 seeds)

- **Runs:** targeted `tgt-C12k` seed 17 `…s17-20261123T154928Z-963c`, seed 29 `…s29-20261124T095451Z-198c` and seed 43 `…s43-20261124T105751Z-dac5`, each 12,000/12,000 epochs. Baseline `lrd-C-tail12000-86db3fda` seeds 17/29/43.
- **Sanity checks passed:**
  - The v2 + v3 rows of the new pool equal the old pool (same IDs, inputs and targets).
  - All six runs share one model configuration, and the scalers are identical within each family.
  - Every run's logged final val loss is reproduced (rtol 1e-9).
  - Seed 17 reproduces the seed-17 `comparison.csv` (rtol 1e-5).
  - All six runs read train and val only, with 0 test rows.

**Same rows, common scale** (standardized MSE on the baseline's target scale). The 3-seed mean is shown with its [min–max] range, then the 3-seed ensemble:

| Subset | Rows / designs | Baseline mean [range] | Targeted mean [range] | Mean change | Ensemble: baseline → targeted |
|---|---:|---|---|---:|---|
| `old_val` | 3,617 / 917 | 1.01e-3 [7.3e-4, 1.31e-3] | 6.39e-4 [6.2e-4, 6.7e-4] | −37% | 8.56e-4 → 5.14e-4 (−40%) |
| `old_val_narrow_W2` | 347 / 87 | 3.77e-3 [2.5e-3, 5.8e-3] | 5.89e-4 [5.2e-4, 6.8e-4] | −84% | 3.41e-3 → 4.36e-4 (−87%) |
| `old_val_short_L3` | 162 / 41 | 1.97e-3 [1.6e-3, 2.3e-3] | 6.27e-4 [3.9e-4, 7.5e-4] | −68% | 1.42e-3 → 5.16e-4 (−64%) |
| `old_val_neither_edge` | 3,128 / 794 | 6.69e-4 [5.1e-4, 7.7e-4] | 6.42e-4 [6.0e-4, 6.8e-4] | −4% | 5.49e-4 → 5.20e-4 (−5%) |
| `old_val_tail13` (optimistic) | 52 / 13 | 2.57e-2 [1.7e-2, 3.9e-2] | 3.38e-3 [2.5e-3, 4.2e-3] | −87% | 2.37e-2 → 2.63e-3 (−89%) |
| `new_val_v4w` (fresh) | 344 / 86 | 2.00e-3 [1.6e-3, 2.4e-3] | 3.55e-4 [2.5e-4, 4.9e-4] | −82% | 1.87e-3 → 2.60e-4 (−86%) |
| `new_val_v4l` (fresh) | 309 / 79 | 1.10e-2 [7.3e-3, 1.5e-2] | 6.06e-3 [2.2e-3, 1.1e-2] | −45% | 1.02e-2 → 5.01e-3 (−51%) |
| `new_val_v4_all` (fresh) | 653 / 165 | 6.26e-3 [4.7e-3, 8.1e-3] | 3.05e-3 [1.3e-3, 5.6e-3] | −51% | 5.83e-3 → 2.51e-3 (−57%) |
| `old_train` | 16,434 / 4,172 | 5.69e-5 | 5.63e-5 | −1% | 3.54e-5 → 3.59e-5 (+1%) |

- **Paired by seed (17 / 29 / 43):**
  - `old_val`: −53% / −8% / −37%.
  - `old_val_neither_edge`: −22% / +34% / −11%.
  - `new_val_v4_all`: −62% / −31% / −72%.
- **Targeted seeds agree more.** On `old_val` the seed std is 5% of the mean, against 29% for the baseline; on `old_val_neither_edge` it is 6% against 21%.
- **Without each subset's worst design**, the 3-seed mean changes are: `old_val` −35%, narrow W2 −78%, short L3 −78%, neither edge −6%, `new_val_v4_all` −71%.

**Reading criteria** (fixed before training; [`criteria.json`](criteria.json)):

| Check | Result | Detail |
|---|---|---|
| A1. Edges, paired by seed | **pass** | All 9 seed × subset pairs are lower. The smallest gain is seed 29 on `new_val_v4_all` (5.57e-3 vs 8.09e-3, −31%). |
| A2. Edges beyond seed noise | **pass** | Targeted mean against the best baseline seed: narrow W2 5.89e-4 vs 2.49e-3; short L3 6.27e-4 vs 1.57e-3; `new_val_v4_all` 3.05e-3 vs 4.69e-3 |
| B1. Rest of val not worse | **pass** | `old_val_neither_edge` −3.9% (limit +5%) |
| B2. Old-val p99 guard | **fail (UGBW)** | Gain −45%, PM −9%, power −25%, **UGBW +5.3%** (4.65% vs 4.42%; limit +5%) |

**Per output, old val** (3-seed mean; MSE on the common scale, p99 in report units). Baseline → targeted:

| Output | MSE | p99 | p99, `neither_edge` only | p99, ensemble |
|---|---|---|---|---|
| Gain | 1.82e-3 → 4.23e-4 (−77%) | 1.29 → 0.71 dB | 0.49 → 0.41 dB | 1.23 → 0.61 dB |
| UGBW | 8.75e-4 → 8.56e-4 (−2%) | 4.42 → 4.65% (+5%) | 4.48 → 4.93% (+10%) | 3.45 → 3.76% (+9%) |
| PM | 1.35e-3 → 1.27e-3 (−6%) | 3.92 → 3.55° (−9%) | 4.12 → 3.89° | 3.22 → 2.97° |
| Power | 9.1e-6 → 5.2e-6 (−43%) | 0.40 → 0.30% | 0.35 → 0.27% | 0.24 → 0.21% |

**What the UGBW guard failure is:**
- **It is in the bulk, not at the edges.** At the edges UGBW p99 improves (narrow W2 −42%, short L3 −25%). Away from them it is 10% worse on the 3-seed mean and 14% worse on the ensemble.
- **UGBW MSE does not change** (−2% on old val, +1% on `neither_edge`). The UGBW rows a little below the extreme tail got somewhat worse.
- **It is within seed noise, but the direction is consistent.** Per-seed old-val UGBW p99 is 4.26 / 4.67 / 5.03% targeted against 4.82 / 4.18 / 4.26% baseline, so the ranges overlap. Two of three paired seeds are worse, and the mean and the ensemble both point the same way.
- The targeted data did not aim at UGBW. Why the bulk UGBW tail moved is not established.

**Seed 29's high logged val loss is one row.**
- Its logged final val (pooled val, own scale) is 1.48e-3, against 9.09e-4 (seed 17) and 7.57e-4 (seed 43).
- On the common scale, `v4l-000738_comp_000` carries 54% of seed 29's pooled-val squared error: UGBW error 82%, PM error 82°. Without that row, seed 29's pooled val is 6.56e-4, between seeds 17 (5.95e-4) and 43 (6.36e-4).
- On `old_val`, seed 29 is 6.74e-4, in line with the other two.
- Its UGBW and PM val components stop improving after about epoch 4,000 (UGBW 2.2e-3 → 2.6e-3), while gain and power keep improving. This is consistent with that one row getting worse, but per-row errors over epochs were not logged, so it is not shown directly.

**Tail stability** (exploratory, read as set in advance; [`tail_stability.csv`](tail_stability.csv)). Each seed's top 1% is 43 of the 4,270 pooled val rows:

| Family | Target | Share of a seed's top 1% that is in all 3 seeds | Rows in all 3 (designs) | Reading |
|---|---|---:|---:|---|
| Targeted | Gain | 44% | 19 (7) | mixed |
| Targeted | UGBW | 30% | 13 (12) | mixed |
| Targeted | PM | 37% | 16 (16) | mixed |
| Targeted | Power | 2% | 1 (1) | seed noise |
| Baseline | Gain / UGBW / PM / power | 51% / 37% / 42% / 7% | 22 / 16 / 18 / 3 | systematic / mixed / mixed / noise |

- **The PM/UGBW tail has a stable core plus seed-dependent rows.** 13 UGBW rows and 16 PM rows are in all three seeds' top 1%, and 10 rows are in both cores.
- **The core leans to high α.** 8 of 13 UGBW core rows and 12 of 16 PM core rows have α ≥ 1.59, against 47% of val rows. On the ensemble's top 1%, 65% (UGBW) and 70% (PM) have α ≥ 1.59.
- **Three core rows sit above the sampled α range.** The reference variant has fixed R0 = 10 kΩ, so its α varies by design. These three are reference variants with α above the sampled 0.25–4 range: `v4l-000738_comp_000` (α 10.1), `v3-000435_comp_000` (5.71) and `v3-002184_comp_000` (4.4). They include the two worst rows. Rows with α > 4 are 5.8% of val. This is an observation on a few rows, not an established cause.
- **The core rows were already bad before the new data.** The baseline ensemble's errors on them are similar (for example `v3-000435_comp_000` UGBW 45% → 47%).
- **The gain core is whole designs at the edges.** It is 7 designs, all narrow W2 or short L3, with ensemble errors of 1.3–2.3 dB (`v4w-000311`: baseline ensemble 6.0–6.4 dB, now 1.7–2.3 dB).
  - `v3-002846` (L3 0.18 µm) is still worse than the baseline: about 1.8 dB on the ensemble against 0.9–1.1 dB. That comes from seeds 17 and 29; seed 43 gets 0.8–0.9 dB.

**Training curves** ([`training_summary.csv`](training_summary.csv); [`epoch_metrics.csv.gz`](epoch_metrics.csv.gz) for seeds 29 and 43). The logged val is the pooled val on the targeted scale:

| Seed | Final val | Best logged (epoch) | Final above best | Last 500 epochs std | Train MSE | Wall time |
|---|---:|---|---:|---:|---:|---:|
| 17 | 9.09e-4 | 8.22e-4 (8,134) | 10.5% | 6e-6 | 5.8e-5 | 92.5 min |
| 29 | 1.48e-3 | 1.14e-3 (4,717) | 29.6% | 5e-6 | 5.9e-5 | 62.9 min |
| 43 | 7.57e-4 | 7.38e-4 (10,507) | 2.6% | 4e-6 | 6.1e-5 | 71.2 min |

All three endpoints are stable over the last 500 epochs. The end-of-recipe model is used, as in every earlier experiment.

## Outputs

| File | Contents |
|---|---|
| `per_model.csv` | per subset, family and member (seed 17/29/43, ensemble): rows, designs, common-scale MSE (total and per target), mean/p50/p95/p99/max error per target in report units, worst row and worst design with their share of the squared error, MSE without the worst design |
| `summary.csv` | per subset and family: mean, std, min and max over seeds and the ensemble value of each metric, then targeted-vs-baseline relative changes (mean, ensemble, paired by seed) |
| `criteria.json` | the four reading criteria with their values |
| `tail_stability.csv` | per family and target: overlap of the three seeds' top-1% val rows; the ensemble's top-1% shares by α, stratum, edge and source |
| `large_errors_val.csv` | targeted-ensemble val rows ≥ its p95 for any target: inputs, α and stratum, edge flags, true/predicted, ensemble and per-seed errors, seed spread, how many seeds have the row in their top 1%, baseline ensemble error |
| `training_summary.csv`, `epoch_metrics.csv.gz` | targeted training curves (per-epoch log for seeds 29 and 43; seed 17's is in the 2026-11-23 folder) |
| `run_log.json`, `comparison.json` | run IDs and statuses; all of the above in one file |

## Cost and failures

- **Training:** two runs, in series, 0 failures, 0 restarts. Seed 29 took 62.9 min and seed 43 took 71.2 min (seed 17 took 92.5 min on 2026-11-23). On AC power with sleep on AC set to Never. No simulator calls.
- **Comparison:** one run, 17 s. Before it, one dry run on a scratch copy with seed 17 standing in for seeds 29 and 43 (see above). Its outputs were deleted.
- The analysis of the core rows above was read from the written files, with no extra model loading.

## Limitations

- **No random-data control.** The gains at the edges are now reproducible across seeds, but how much of them comes from targeting rather than 20% more data is still not separated.
- **`old_val` is a reused holdout,** behind every earlier regressor choice. `old_val_tail13` is optimistic. The `new_val_*` designs are the only fresh check, and they over-represent the edges.
- **The B2 failure is small and within the seed spread.** Three seeds cannot settle whether the bulk UGBW tail really moved.
- **Simulator results only:** no hardware validation. Test is untouched.

## Run

```sh
.venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/run_targeted_seeds.py --check
.venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/run_targeted_seeds.py
.venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/compare_3seed.py
```
