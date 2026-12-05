# Experiment 2 on the frontier requests (v1, min power, area ≤ 5,000 µm², 256 starts)

Goal (2026-11-30): can the system find designs better than the best validation designs? Each request takes one of
those designs as the target, with small margins on gain, UGBW and PM, area capped at 5000, power minimized, and 256
initial designs.

## Requests

`configs/specs/frontier.json` (30 requests, written by `scripts/make_frontier_specs.py --check-spice`). Each request is
the performance of one of the best validation designs, with no slack. Gain is rounded down to 0.1 dB, UGBW down to 3
significant digits, PM (capped at 75°) down to 0.5° and power up to 3 significant digits, so the design itself still
meets the request.

- **Usable designs:** 2,221 validation designs. Each is regression-eligible, passes AC rule rev1, has PM ≥ 45° and
  lies inside the design constraints. The constraints used the 10,000 µm² budget.
- **Front:** 69 of them, where no other validation design beats the design on gain, UGBW, PM (counted up to 75°) and
  power at once.
- **Selection:** 22 front designs that no training design beats, after removing 5 near-duplicates (within 0.5 dB, 5%,
  2° and 2% of another pick). These were filled to 30 with 8 front designs that one training design beats, chosen to
  spread out.
- **Rarity:** each request is met by at most 3 of the 14,749 simulated, physically acceptable designs (train + val).
  The median for the development requests is 9.9%.
- **Anchor check:** all 30 anchors were re-simulated with the verification simulator (sim_config_id
  `23b7f2266177`), and each meets its own request.
- **Area note:** four anchors are larger than the 5,000 µm² budget of this run: frontier-003 (5,128), -006 (5,029),
  -012 (5,594) and -027 (6,629 µm²).

## Settings

```sh
.venv/Scripts/python scripts/exp2_inverse.py --specs frontier --objective min_power --area-budget 5000 --n-starts 256 \
    --margin-gain-db 0.5 --margin-ugbw-rel 0.02 --margin-phase-margin-deg 1 --margin-power-rel 0.002 --tag ns256
```

- **Release:** v1-cs230-20261130.
- **Optimizer targets:** OP ≥ 0.9 and AC ≥ 0.9.
- **Verification:** 10 candidates per request, judged under SPICE acceptance with AC rule rev1.
- **Margins:** explicit, and applied to the optimizer's targets only. They are a little above the v1 calibrated
  margins (0.47 dB, 1.6%, 0.71°, 0.10%, at the 98.7% residual quantile). The power margin was not in the original
  request; it was added because power binds at the edge.
- **Report:** `artifacts/experiments/exp2/20261130T162726Z-frontier-v1-cs230-20261130-area5000-ns256/` (local).

## Results

| | value |
|---|---|
| Requests solved | **30/30** |
| SPICE acceptance | 278/290 candidates (95.9%); one request got 1 recommendation, one got 9 |
| Runs to the first pass (candidates verified in rank order) | median 2 (28 requests 2, one 4, one 8) |
| Best verified power against the anchor's power | **median −22.7%** (+0.1% to −52.4%); −41.0% on the 10 high-UGBW requests (020-029) |
| Best design at the bias floor (Ibias 1.5 µA, 55.7-55.8 µW) | 21/30 (frontier-000 to -019 and -022) |
| Passing designs that beat their anchor on all four metrics | 275/278 (the other 3 meet the request within its rounding) |
| Area of the best design | median 3,334 µm² (anchors: 4,165 µm²); every candidate is inside the constraints and on grid, with a maximum of 4,920 µm² |
| First candidate is also the best | 23/30 (median first-pass power 55.83 µW, best 55.81 µW) |
| Cost | 290 DC + 290 AC ngspice runs. Optimizer 824 s (27 s per request), verification 157 s, wall 981 s. |

**What the numbers mean.**
- *The bias floor:* for 21 requests the system reaches the floor, the lowest power the design space allows (power ≈
  37.2 µW per µA of Ibias). There the design space sets the limit, not the optimizer.
- *The other 9:* UGBW of 3.3-8.1 MHz needs more current, and the system still uses 29-52% less power than the best
  validation design.
- *Requests no training design meets:* there are 22. The system solved all of them, including the four whose
  anchors exceed the area budget, all under 5,000 µm².

**The 12 rejected candidates** were all specification misses, and none came from the OP or AC gates:
- 11 missed PM, by 0.01-5.0°. All of them are in frontier-021 and -026 to -029, the requests with UGBW ≥ 3.8 MHz,
  where the regressor over-predicted PM by 1.4-6.1°.
- 1 missed UGBW, by 0.4% (frontier-001, a regressor error of 2.3%).
- frontier-028 (6.84 MHz at PM 75°) is the hardest: 4/10 passed, and the first pass was the fourth candidate.

**Model-trust note:** 73 of the 278 passing designs have α = R0·gm23 > 4, outside the trained α range. They pass in
SPICE.

## AC response check of the 30 delivered designs

Check: do the Bode plots of the 30 delivered designs show anything suspicious in the AC response?

The check reads the stored ngspice AC trace of each request's best verified design: v(opout)/v(signal_in) from 0.1 Hz to 1 GHz, 40 points per decade. It overlays the validation design behind the request, taken from the anchor SPICE check.

![Bode plots of the 30 delivered designs](exp2-frontier-bode.png)

The interactive version, with hover readouts and the table, is `artifacts/experiments/exp2/20261130T162726Z-frontier-v1-cs230-20261130-area5000-ns256/bode_review.html` (local).

| Check | Result |
|---|---|
| Recomputed gain, UGBW, PM and GM against the validator | Identical for 30/30 |
| Unity crossings | Exactly 1 in all 30 |
| Magnitude rise anywhere in the sweep (peaking, bumps) | None: \|H\| falls monotonically from 0.1 Hz to 1 GHz in all 30 |
| Conditional stability (phase reaching −180° while the gain is above 0 dB) | None. The lowest phase margin anywhere below the crossing is 59.7° (frontier-020). |
| High-frequency end | −70 to −90 dB at 1 GHz, with no rise |
| Stimulus | v(signal_in) = 1 V within 1.3e-9 over the sweep |
| Gain margin | 12.6-33.1 dB. Five designs are below 15 dB: frontier-019 (14.0), -024 (14.0), -027 (13.9), -028 (13.1) and -029 (12.6). Four of them are the four fastest designs (UGBW 5.8-8.3 MHz). |
| Slope at the crossing (±0.25 decade) | −11.5 to −27.3 dB/decade. Eight designs are shallower than −15: frontier-004, -005, -006, -009, -013, -014, -019 and -029. |
| Phase bumps (largest phase rise) | Up to 21.2° (frontier-004). Seven designs have PM > 90°. |
| Gain read at 0.1 Hz | The dominant pole is at 0.14-0.65 Hz, so the reported gain is 0.10-1.75 dB below the true DC gain. The error is conservative, and the training labels use the same rule. |

**Verdict:** nothing contradicts the reported metrics, and nothing points to a hidden instability.

**The shallow crossing.** The 8 designs that cross shallower than −15 dB/decade (most with PM > 90° and a phase bump at the crossing) show the signature of a left-half-plane zero, from the nulling resistor, near or below the UGBW.
- *Is it a problem?* It is stable, but such a pole-zero pair can add a slow settling tail. It also makes the UGBW sensitive to where the zero sits.
- *Is it new?* No. The validation designs show the same pattern: 6 of the 30 anchors are shallower than −15 dB/decade, with phase bumps up to 35.6°.
- *Is it covered?* Settling is not among the four specifications.

Specs and measured values are gain dB, UGBW MHz, PM deg and power µW. "Train designs beating it" counts the training
designs that beat the anchor.

| request | anchor | train designs beating it | specs | anchor power µW | best verified | power vs anchor | area µm² (anchor → best) | passed | runs to first pass |
|---|---|---|---|---|---|---|---|---|---|
| frontier-000 | v2-004238_comp_000 | 0 | 126.8, 0.485, 75.0, 55.8 | 55.7 | 129.4, 0.837, 82.2, 55.77 | +0.1% | 4,679 → 4,920 | 1/1 | 2 |
| frontier-001 | v4l-000160_comp_003 | 0 | 130.2, 1.400, 64.5, 56.3 | 56.2 | 130.9, 1.414, 76.6, 55.78 | -0.7% | 3,173 → 3,633 | 9/10 | 4 |
| frontier-002 | v2-002612_comp_002 | 0 | 133.6, 1.070, 63.0, 56.3 | 56.3 | 134.3, 1.142, 69.6, 55.79 | -0.8% | 3,592 → 4,330 | 10/10 | 2 |
| frontier-003 | v3-002483_comp_003 | 1 | 130.1, 1.300, 75.0, 60.7 | 60.6 | 134.5, 1.342, 90.6, 55.79 | -8.0% | 5,128 → 3,642 | 10/10 | 2 |
| frontier-004 | v3-003235_comp_003 | 0 | 136.9, 1.110, 75.0, 61.0 | 60.9 | 137.5, 1.387, 104.0, 55.83 | -8.4% | 4,488 → 3,980 | 10/10 | 2 |
| frontier-005 | v2-001947_comp_003 | 0 | 129.9, 1.950, 63.5, 61.2 | 61.2 | 134.8, 2.437, 96.1, 55.78 | -8.8% | 3,307 → 3,319 | 10/10 | 2 |
| frontier-006 | v2-001795_comp_003 | 0 | 117.8, 2.410, 49.0, 61.6 | 61.5 | 128.6, 2.599, 101.5, 55.75 | -9.4% | 5,029 → 3,578 | 10/10 | 2 |
| frontier-007 | v5a-000405_comp_005 | 1 | 134.5, 1.270, 62.5, 62.0 | 61.9 | 135.0, 1.308, 64.1, 55.81 | -9.9% | 3,494 → 3,984 | 10/10 | 2 |
| frontier-008 | v2-001987_comp_003 | 1 | 135.2, 1.830, 66.5, 64.3 | 64.2 | 137.4, 2.206, 81.4, 55.79 | -13.1% | 3,109 → 3,538 | 10/10 | 2 |
| frontier-009 | v3-000625_comp_003 | 0 | 113.9, 1.780, 75.0, 65.8 | 65.8 | 130.6, 2.195, 95.0, 55.76 | -15.3% | 4,525 → 3,248 | 10/10 | 2 |
| frontier-010 | v5a-000512_comp_006 | 0 | 133.5, 3.360, 58.5, 68.1 | 68.1 | 134.9, 3.679, 65.5, 55.78 | -18.1% | 3,338 → 2,685 | 10/10 | 2 |
| frontier-011 | v5a-000512_comp_007 | 0 | 133.1, 2.060, 75.0, 68.1 | 68.1 | 135.5, 2.164, 86.6, 55.79 | -18.1% | 4,920 → 3,587 | 10/10 | 2 |
| frontier-012 | v5a-000235_comp_007 | 0 | 126.8, 2.280, 62.5, 69.7 | 69.6 | 135.4, 2.387, 73.9, 55.78 | -19.9% | 5,594 → 3,349 | 10/10 | 2 |
| frontier-013 | v2-000460_comp_003 | 0 | 137.1, 1.850, 67.5, 71.2 | 71.1 | 138.5, 2.330, 87.7, 55.81 | -21.5% | 3,276 → 3,284 | 10/10 | 2 |
| frontier-014 | v3-003231_comp_000 | 0 | 137.1, 1.310, 75.0, 72.3 | 72.2 | 137.8, 1.553, 100.0, 55.81 | -22.7% | 4,794 → 3,815 | 10/10 | 2 |
| frontier-015 | v3-003231_comp_003 | 0 | 137.6, 1.910, 60.5, 72.3 | 72.2 | 138.8, 2.445, 81.6, 55.81 | -22.7% | 3,841 → 3,013 | 10/10 | 2 |
| frontier-016 | v5a-000574_comp_005 | 0 | 135.9, 1.620, 75.0, 75.8 | 75.8 | 137.1, 1.666, 86.3, 55.80 | -26.4% | 3,530 → 3,532 | 10/10 | 2 |
| frontier-017 | v5a-000574_comp_009 | 1 | 136.3, 2.210, 65.5, 75.8 | 75.8 | 137.1, 2.290, 81.1, 55.79 | -26.4% | 2,962 → 3,542 | 10/10 | 2 |
| frontier-018 | v2-000237_comp_000 | 0 | 137.8, 1.670, 72.0, 76.3 | 76.3 | 138.6, 1.755, 85.1, 55.81 | -26.8% | 4,740 → 3,575 | 10/10 | 2 |
| frontier-019 | v5a-000910_comp_005 | 0 | 137.4, 1.990, 75.0, 78.8 | 78.7 | 138.2, 2.219, 95.5, 55.81 | -29.1% | 4,834 → 3,480 | 10/10 | 2 |
| frontier-020 | v5a-000639_comp_005 | 0 | 128.7, 4.510, 57.5, 97.2 | 97.2 | 134.5, 4.805, 58.5, 68.64 | -29.4% | 3,697 → 2,734 | 10/10 | 2 |
| frontier-021 | v3-000394_comp_003 | 1 | 125.7, 3.810, 60.5, 102.0 | 101.1 | 136.2, 3.914, 61.7, 66.98 | -33.7% | 3,787 → 2,558 | 9/10 | 2 |
| frontier-022 | v2-000500_comp_003 | 1 | 136.2, 2.990, 59.5, 109.0 | 108.3 | 137.1, 3.285, 70.6, 55.80 | -48.5% | 4,514 → 3,101 | 10/10 | 2 |
| frontier-023 | v3-004550_comp_000 | 0 | 134.8, 3.330, 75.0, 118.0 | 117.5 | 135.7, 3.468, 76.2, 67.88 | -42.2% | 4,625 → 2,539 | 10/10 | 2 |
| frontier-024 | v3-004550_comp_003 | 0 | 134.8, 5.330, 62.0, 118.0 | 117.5 | 136.3, 5.833, 63.1, 66.31 | -43.6% | 3,796 → 2,572 | 10/10 | 2 |
| frontier-025 | v3-000114_comp_000 | 1 | 138.2, 2.900, 75.0, 128.0 | 127.8 | 139.1, 2.986, 78.0, 62.48 | -51.1% | 4,567 → 2,819 | 10/10 | 2 |
| frontier-026 | v2-004507_comp_003 | 1 | 126.1, 3.910, 67.0, 135.0 | 134.0 | 138.8, 4.179, 75.5, 63.85 | -52.4% | 2,615 → 2,771 | 9/10 | 2 |
| frontier-027 | v3-001340_comp_003 | 0 | 111.9, 5.500, 75.0, 143.0 | 143.0 | 137.0, 6.039, 78.8, 88.15 | -38.3% | 6,629 → 2,987 | 9/10 | 2 |
| frontier-028 | v5a-000072_comp_008 | 0 | 135.0, 6.840, 75.0, 148.0 | 147.3 | 137.0, 7.617, 78.5, 88.83 | -39.7% | 3,007 → 2,673 | 4/10 | 8 |
| frontier-029 | v3-002879_comp_000 | 0 | 131.0, 8.110, 75.0, 156.0 | 155.1 | 134.6, 8.349, 83.0, 97.35 | -37.2% | 4,592 → 2,732 | 7/9 | 2 |
