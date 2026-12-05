# Experiment 2 - inverse design (development requests, v0-cs230-20261127)

Margins: `{"gain_db": 0.0, "ugbw_rel": 0.0, "phase_margin_deg": 0.0, "power_rel": 0.0}`; optimizer probability targets OP >= 0.9, single crossing >= 0.9; up to 10 candidates per request.

| requests | with a recommendation | solved (>= 1 SPICE-verified design) | candidates verified | SPICE acceptance | rejection rate |
|---|---|---|---|---|---|
| 30 | 30 | 30 (100.0%) | 300 | 280 (93.3%) | 6.7% |

First-failure counts: pass 280, op_failure 0, multiple_crossings 1, other_measurement_failure 0, specification_failure 19, inconclusive 0.

Conditional failure rates (chain): inconclusive 0.00%, op_failure 0.00%, multiple_crossings 0.33%, other_measurement_failure 0.00%, specification_failure 6.35%.

Cost: 300 DC + 300 AC ngspice runs, 1535 s ngspice process time; optimizer 558 s, verification 270 s, total wall 827 s.

| request | specs (gain dB, UGBW MHz, PM deg, power uW) | recommended | passed | best verified (gain, UGBW MHz, PM, power uW) |
|---|---|---|---|---|
| development-000 | 128.0, 0.784, 66.5, 116 | 10 | 10 | 134.6, 1.028, 77.3, 55.8 |
| development-001 | 117.9, 0.701, 57.5, 133 | 10 | 10 | 124.3, 0.979, 62.6, 55.7 |
| development-002 | 126.0, 0.683, 57.0, 75 | 10 | 10 | 133.1, 0.894, 58.6, 55.8 |
| development-003 | 105.6, 0.843, 75.0, 198 | 10 | 10 | 117.7, 1.810, 85.6, 55.7 |
| development-004 | 127.4, 0.932, 75.0, 125 | 10 | 8 | 135.6, 0.948, 77.7, 55.8 |
| development-005 | 126.4, 0.605, 47.0, 96 | 10 | 9 | 133.2, 0.863, 69.5, 55.8 |
| development-006 | 124.5, 0.733, 70.0, 77 | 10 | 10 | 124.6, 0.840, 72.5, 55.7 |
| development-007 | 97.6, 1.310, 61.0, 260 | 10 | 8 | 135.7, 1.326, 91.3, 55.8 |
| development-008 | 113.1, 1.310, 45.0, 95 | 10 | 10 | 130.2, 1.361, 89.0, 55.8 |
| development-009 | 124.6, 1.500, 75.0, 169 | 10 | 8 | 136.0, 1.622, 108.1, 55.8 |
| development-010 | 127.6, 0.433, 65.0, 70 | 10 | 10 | 130.8, 0.874, 87.1, 55.8 |
| development-011 | 122.8, 0.885, 50.0, 126 | 10 | 7 | 129.2, 1.130, 57.3, 55.8 |
| development-012 | 103.8, 0.331, 56.0, 117 | 10 | 10 | 130.2, 0.654, 95.0, 55.8 |
| development-013 | 116.0, 0.535, 75.0, 95 | 10 | 9 | 135.2, 0.904, 95.7, 55.8 |
| development-014 | 123.6, 1.140, 75.0, 145 | 10 | 10 | 128.7, 1.266, 80.4, 55.8 |
| development-015 | 123.6, 0.694, 55.0, 90 | 10 | 10 | 126.4, 0.731, 69.4, 55.8 |
| development-016 | 116.7, 1.610, 74.5, 144 | 10 | 7 | 136.0, 1.626, 74.8, 55.8 |
| development-017 | 124.0, 1.670, 72.0, 238 | 10 | 8 | 128.9, 2.159, 130.8, 55.7 |
| development-018 | 110.1, 1.520, 52.5, 153 | 10 | 9 | 130.3, 1.832, 76.5, 55.8 |
| development-019 | 118.6, 1.090, 75.0, 116 | 10 | 10 | 129.9, 1.095, 77.4, 55.8 |
| development-020 | 116.6, 0.744, 75.0, 171 | 10 | 10 | 133.1, 0.759, 83.4, 55.8 |
| development-021 | 119.3, 1.170, 75.0, 117 | 10 | 10 | 134.4, 1.175, 77.8, 55.8 |
| development-022 | 123.3, 0.574, 75.0, 123 | 10 | 10 | 130.1, 0.688, 75.5, 55.8 |
| development-023 | 124.8, 0.642, 65.0, 95 | 10 | 10 | 131.2, 0.746, 71.9, 55.8 |
| development-024 | 99.6, 0.476, 72.0, 144 | 10 | 10 | 126.7, 1.732, 75.5, 55.7 |
| development-025 | 119.1, 1.260, 65.0, 151 | 10 | 9 | 136.3, 1.294, 75.9, 55.8 |
| development-026 | 123.2, 0.442, 75.0, 105 | 10 | 9 | 129.0, 0.967, 95.9, 55.7 |
| development-027 | 128.2, 0.629, 57.5, 97 | 10 | 10 | 134.3, 1.470, 58.5, 55.8 |
| development-028 | 122.7, 0.562, 50.5, 85 | 10 | 10 | 124.8, 1.243, 73.8, 55.8 |
| development-029 | 122.6, 0.463, 75.0, 96 | 10 | 9 | 128.0, 0.639, 76.6, 55.8 |

## SPICE-only random-search baseline (weak baseline)

Pool of 1000 random designs from the same box (1657 ngspice runs, 1.66 runs/design; OP-valid 65.7%). Requests with at least one passing design in the pool: 30/30; median expected runs to the first pass (those requests): 43.770115277777776.
Speedup (baseline expected runs / surrogate runs actually spent, requests solved by both): median 2.188505763888889, geometric mean 2.3980365396597683 over 30 requests.
