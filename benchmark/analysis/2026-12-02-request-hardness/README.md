# How hard are the existing design requests? (2026-12-02 UTC)

**Purpose.** To measure how far the existing request sets lie beyond the stored data and to build a much harder request set for the [benchmark protocol](../../PROTOCOL.md). This is the read-only analysis that the protocol's dataset numbers come from.

**Run.** [`hardness.py`](hardness.py). The full output of its final run is in [`output.txt`](output.txt):

```sh
.venv/Scripts/python -I benchmark/analysis/2026-12-02-request-hardness/hardness.py . <circuit_design_workflow>/artifacts/experiments/exp2/20261130T162726Z-frontier-v1-cs230-20261130-area5000-ns256/report.json
```

**Not run.** No simulation, no training and no model inference. The test split was never read: both data tables are the train/val copies, and the script stops if it meets a test row.

**Corrections before the final run** (all on 2026-12-02; no number from the earlier runs is used):
1. A first distance metric compared each design with the weakest stored design instead of the closest one. It was replaced by ε (below).
2. The stored data included 358 acceptable variants with R0 < 1 kΩ, outside the effective design box. They are now left out.
3. The front computation now also handles ties in gain.

## Inputs

The script prints the SHA-256 of each input (first 12 hex digits in [`output.txt`](output.txt)).

| Input | SHA-256 |
| --- | --- |
| `data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/regressor.jsonl` (local only, [data README](../../../data/README.md)) | `b85a7cc3f172…` |
| `data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/ml/classifier.jsonl` (local only; AC rule rev1 labels) | `f77750d4d4db…` |
| [`code/inverse_design/specs/development.json`](../../../code/inverse_design/specs/development.json) | `5de41839bcbe…` |
| [`benchmark/requests/frontier.json`](../../requests/frontier.json) | `d87598c0b8d2…` |
| The system's frontier run: `circuit_design_workflow` `artifacts/experiments/exp2/20261130T162726Z-frontier-v1-cs230-20261130-area5000-ns256/report.json` (local only; summary in [sources](../../sources/exp2-frontier-v1-area5000-ns256.md)) | `4cf6e9b4a4f8…` |

**Acceptable stored variant.** A variant is acceptable when all three hold:
- it is regression-eligible;
- its AC rule rev1 label is `ac_acceptable = 1` (GM ≥ 12 dB, PM ≥ 0°, no near-multiple crossing, no suspect phase, no gain peaking; [design-test acceptance](../../../code/inverse_design/README.md#how-the-design-test-works));
- it lies inside the effective box of `code/inverse_design/configs/design_test_v1.json`.

**Area proxy.** See [PROTOCOL §6.4](../../PROTOCOL.md#64-analytical-area-estimation): capacitors included, fixed devices excluded.

**Lookup hardness ε(q) of a request q.** The smallest common relative relaxation at which a stored acceptable variant meets q:
- linear gain, UGBW, power and area are each relaxed by the factor (1 + ε);
- PM is a hard constraint at min(PM_q, 75°);
- ε ≤ 0 means a stored variant already meets q, so a lookup plus one confirming simulation solves it.

## Results

From [`output.txt`](output.txt).

**Acceptable variants inside the box:** 11,898 train and 2,493 val.

| Quantity | min | p1 | p50 | p99 | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain (dB) | 74.755 | 96.118 | 123.385 | 135.983 | 139.636 |
| UGBW (MHz) | 0.172 | 0.345 | 1.131 | 4.380 | 13.871 |
| PM (°) | 10.329 | 27.322 | 71.301 | 109.537 | 127.700 |
| Power (µW) | 55.716 | 56.753 | 114.703 | 218.072 | 222.707 |
| Area (µm²) | 2,165.9 | 2,630.5 | 4,417.2 | 7,693.0 | 8,524.8 |

**Power is a linear function of Ibias.**
- Train fit: power = 37.0704 µW/µA × Ibias + 0.1934 µW, with R² 0.999991.
- At the 1.5 µA floor this gives 55.80 µW, the box minimum.

**Capacitors dominate the area:** C0 + C1 make up a median 93.5% of each variant's area (transistors: median 285 µm²; capacitors: median 4,000 µm²).

**Lookup baseline on the existing request sets** (neither set has an area specification):

| Request set | Solved by train-only lookup | ε vs train (p10 / median / p90) |
| --- | --- | --- |
| development (30) | 30 of 30; median 1,208 matching train variants | −58.5% / −46.1% / −33.5% |
| frontier (30) | 9 of 30; median 0 | −6.2% / +1.4% / +16.7% |

- Every request in both sets is met by at least one train + val variant, because each is built from a validation design.
- **Cross-check:** for all 30 frontier requests, the train + val match count equals the file's own `simulated_designs_meeting`. The file also records 8 requests whose anchor a training design beats.

**Front of the stored data.**
- The 5-objective front (gain, UGBW, min(PM, 75°), power, area) of train + val has 267 variants.
- 35.6% of them have at least one input within 1% (of its log range) of a bound, against 19.5% of all acceptable variants.
- 15.0% sit at the Ibias floor.
- The 49 validation variants on the front have ε 0.2% / 4.9% / 17.6% against train alone.

**The system's frontier run** (development use, not a frozen benchmark):
- **Beyond the data:** all 278 SPICE-passing candidates lie inside the box, and 277 of them are not weakly dominated by any stored train + val variant.
- **How far beyond:** their ε against train + val is 14.8% at p10, 32.3% at the median and 45.5% at p90.
- **Against their own requests (medians):** UGBW ×1.06, power ×0.80 of the limit, gain +2.6 dB.
- **Inputs at a bound:** 92% have at least one. By input: Ibias (floor) 62%, W1 35%, W3 14%, C0 14%, C1 14% and W2 9%.
  - That run minimised power, so Ibias at the floor is the objective's choice. It also shows the run's power limits did not constrain those designs.

## What this means for the request set

- **The development set measures retrieval, not design:** a train-only lookup solves all 30 requests.
- **The frontier set sits at the edge of the training data** (median ε +1.4%). The system solved 30 of 30, and 278 of its 290 candidates passed ([summary](../../sources/exp2-frontier-v1-area5000-ns256.md)).
- **SPICE-verified designs exist well beyond the stored data,** up to ε of about 45%. They are the system's own output, so they show that this region is feasible but must not be used to place requests.
- **Power below 55.80 µW is impossible inside the box.** A power limit binds only when the other specifications need more than the floor current.

The request construction proposed from these findings is in [PROTOCOL §6.3](../../PROTOCOL.md#63-task-difficulty-and-request-sets).

## Limitations

- **Simulator only:** one topology at tt, 25 °C and 1.8 V.
- **Provisional area proxy:** it is not a layout area.
- **ε is a lookup measure:** it is not a feasibility proof, and a request with ε > 0 may be infeasible.
- **Bounds:** "at a bound" uses a 1% tolerance in log space, chosen here rather than taken from a protocol.
