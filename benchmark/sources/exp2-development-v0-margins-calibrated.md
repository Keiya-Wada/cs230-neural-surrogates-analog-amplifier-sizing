# Experiment 2 - inverse design (development requests, v0-cs230-20261127)

Margins: `{"gain_db": 0.46689037959067686, "ugbw_rel": 0.016558188902734694, "phase_margin_deg": 1.3792848957602513, "power_rel": 0.0011151263861439854}`; optimizer probability targets OP >= 0.9, single crossing >= 0.9; up to 10 candidates per request.

| requests | with a recommendation | solved (>= 1 SPICE-verified design) | candidates verified | SPICE acceptance | rejection rate |
|---|---|---|---|---|---|
| 30 | 30 | 30 (100.0%) | 300 | 290 (96.7%) | 3.3% |

First-failure counts: pass 290, op_failure 0, multiple_crossings 2, other_measurement_failure 0, specification_failure 8, inconclusive 0.

Conditional failure rates (chain): inconclusive 0.00%, op_failure 0.00%, multiple_crossings 0.67%, other_measurement_failure 0.00%, specification_failure 2.68%.

Cost: 300 DC + 300 AC ngspice runs, 1334 s ngspice process time; optimizer 329 s, verification 249 s, total wall 577 s.

| request | specs (gain dB, UGBW MHz, PM deg, power uW) | recommended | passed | best verified (gain, UGBW MHz, PM, power uW) |
|---|---|---|---|---|
| development-000 | 128.0, 0.784, 66.5, 116 | 10 | 10 | 130.1, 0.884, 84.9, 55.8 |
| development-001 | 117.9, 0.701, 57.5, 133 | 10 | 10 | 124.3, 0.979, 62.6, 55.7 |
| development-002 | 126.0, 0.683, 57.0, 75 | 10 | 10 | 127.2, 1.016, 71.6, 55.8 |
| development-003 | 105.6, 0.843, 75.0, 198 | 10 | 10 | 130.6, 1.142, 103.2, 55.8 |
| development-004 | 127.4, 0.932, 75.0, 125 | 10 | 10 | 129.9, 1.354, 88.8, 55.8 |
| development-005 | 126.4, 0.605, 47.0, 96 | 10 | 10 | 133.2, 0.863, 69.5, 55.8 |
| development-006 | 124.5, 0.733, 70.0, 77 | 10 | 10 | 134.4, 1.082, 107.1, 55.8 |
| development-007 | 97.6, 1.310, 61.0, 260 | 10 | 9 | 135.5, 1.357, 89.2, 55.8 |
| development-008 | 113.1, 1.310, 45.0, 95 | 10 | 10 | 129.4, 1.621, 78.0, 55.8 |
| development-009 | 124.6, 1.500, 75.0, 169 | 10 | 9 | 134.5, 1.625, 105.7, 55.8 |
| development-010 | 127.6, 0.433, 65.0, 70 | 10 | 10 | 130.4, 0.862, 87.0, 55.8 |
| development-011 | 122.8, 0.885, 50.0, 126 | 10 | 9 | 128.5, 1.092, 60.5, 55.8 |
| development-012 | 103.8, 0.331, 56.0, 117 | 10 | 10 | 132.0, 0.949, 57.9, 55.8 |
| development-013 | 116.0, 0.535, 75.0, 95 | 10 | 10 | 125.9, 0.717, 95.7, 55.8 |
| development-014 | 123.6, 1.140, 75.0, 145 | 10 | 9 | 135.5, 1.200, 99.3, 55.8 |
| development-015 | 123.6, 0.694, 55.0, 90 | 10 | 10 | 132.9, 0.937, 61.9, 55.8 |
| development-016 | 116.7, 1.610, 74.5, 144 | 10 | 8 | 133.5, 1.683, 95.2, 55.8 |
| development-017 | 124.0, 1.670, 72.0, 238 | 10 | 8 | 128.9, 2.096, 131.3, 55.7 |
| development-018 | 110.1, 1.520, 52.5, 153 | 10 | 10 | 133.2, 2.806, 53.8, 55.8 |
| development-019 | 118.6, 1.090, 75.0, 116 | 10 | 10 | 132.2, 1.122, 77.9, 55.8 |
| development-020 | 116.6, 0.744, 75.0, 171 | 10 | 9 | 133.1, 0.759, 83.4, 55.8 |
| development-021 | 119.3, 1.170, 75.0, 117 | 10 | 10 | 134.5, 1.190, 80.3, 55.8 |
| development-022 | 123.3, 0.574, 75.0, 123 | 10 | 10 | 130.3, 0.670, 77.1, 55.8 |
| development-023 | 124.8, 0.642, 65.0, 95 | 10 | 10 | 133.3, 0.874, 66.6, 55.8 |
| development-024 | 99.6, 0.476, 72.0, 144 | 10 | 10 | 128.1, 1.275, 87.7, 55.8 |
| development-025 | 119.1, 1.260, 65.0, 151 | 10 | 10 | 129.5, 2.358, 67.0, 55.7 |
| development-026 | 123.2, 0.442, 75.0, 105 | 10 | 9 | 129.0, 0.967, 95.9, 55.7 |
| development-027 | 128.2, 0.629, 57.5, 97 | 10 | 10 | 134.2, 0.771, 108.1, 55.8 |
| development-028 | 122.7, 0.562, 50.5, 85 | 10 | 10 | 125.7, 1.295, 105.7, 55.8 |
| development-029 | 122.6, 0.463, 75.0, 96 | 10 | 10 | 125.4, 0.476, 105.0, 55.8 |
