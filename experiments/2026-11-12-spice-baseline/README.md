# SPICE-only optimization baseline (2026-11-12)

**Question:** using only direct SPICE evaluations (no neural surrogate), how often and how quickly can simple search find a sizing of the AnalogGym `Leung_NMCNR_Pin_3` amplifier that meets a performance target?

**Status:** completed run. The targets and settings are documented assumptions (see Limitations). Everything is frozen in [`protocol.json`](protocol.json), which was written before the full run. Its SHA-256 was recorded in every row of the run logs (`runs/`, not included). For this release only the file's `status` text was reworded (2026-12-03); no setting changed. The SHA-256 of the file as run is `2adfe60a18cac408b8d431c566108e5e1e14c8ef02678522a76cdaf2c433c478`.

## Scope

- **Simulator:** the November generator (`data/generator`, config `nmcnr_v2_5000.yaml`), run unchanged. That means the same netlists, ngspice runner, collector and validator (OP 2.2.0 + measurement 2.3.0).
  - Conditions: SKY130 tt, 25 °C, VDD 1.8 V, VCM 0.30 V, CL 10 pF.
  - Exception: `relaxed_100pF` uses CL = 100 pF. That target sets `reference_bench_verified: true` only to skip the generator's 10-pF source comparison. The netlist then carries `PARAM_CLOAD=1e-10`.
- **ngspice 47** (`hpretl/iic-osic-tools` Docker image), not the pinned 44.2.
  - Cross-check: [`crosscheck_ngspice.py`](crosscheck_ngspice.py) re-simulated 32 designs from committed run `20261027T174038Z_cfd2124fc2`.
  - All 16 OP labels agree (8 invalid, 8 valid). All 16 regression rows reproduce: max |Δgain| 5e-9 dB, |ΔPM| 1.4e-9°, relative ΔUGBW and Δpower ≤ 5e-11.
- **Design space:** the 10 regressor inputs (W1, L1, W2, L2, W3, L3, Ibias, C0, C1, R0), searched on a log scale.
  - Bounds: W/L/Ibias from the generator config; C0/C1 at 0.5–2× the AnalogGym defaults; R0 300–40,000 Ω, which covers the archive range of 344–37,654 Ω.
  - Values are snapped to the generator's grids.
- **Targets:** from an internal October designer brief, where they are labelled *illustrative* (the profiles are recorded in `protocol.json`), with two changes:
  - **Settling and overshoot are dropped.** The generator runs DC and AC only, no transient.
  - **A difficulty ladder L0–L4 is added**, stepping from relaxed to balanced at 10 pF. Under November conditions almost no archive design meets the October profiles, so the ladder makes the baseline informative.
  - "Archive rows passing" below counts rows of committed run `cfd2124fc2` (2,313 regressor rows) meeting all four specs. It is informational only; the optimizers do **not** use the archive.

  | Target | CL | Gain ≥ | UGBW ≥ | PM ≥ | Power ≤ | Archive rows passing |
  |---|---|---|---|---|---|---:|
  | L0_relaxed10 | 10 pF | 120 dB | 0.5 MHz | 60° | 111.5 µW | 346 |
  | L1 | 10 pF | 123.75 dB | 0.707 MHz | 67.5° | 111.5 µW | 159 |
  | L2 | 10 pF | 127.5 dB | 1.0 MHz | 75° | 111.5 µW | 35 |
  | L3 | 10 pF | 131.25 dB | 1.414 MHz | 82.5° | 111.5 µW | 9 |
  | L4_balanced (October "Balanced") | 10 pF | 135 dB | 2 MHz | 90° | 111.5 µW | 0 |
  | fast (October "Fast") | 10 pF | 125 dB | 4 MHz | 60° | 112 µW | 1 |
  | high_gain (October "High gain") | 10 pF | 145 dB | 1.5 MHz | 60° | 112 µW | 0 (archive max gain is 138.0 dB) |
  | relaxed_100pF (October "Relaxed") | 100 pF | 120 dB | 0.5 MHz | 60° | 112 µW | n/a |

- **Success:** the design must be OP-valid and regression-eligible (all four measurements trusted, single unity-gain crossing, phase screen passed), and it must meet all four specs in a fresh SPICE evaluation.
- **Optimizers:**
  - Random search: uniform sampling.
  - CEM: diagonal Gaussian, 16 per generation, best 4 kept as elites, smoothing 0.7, σ floor 0.02.
  - The CEM settings are untuned defaults, not copied from the October CEM.
  - Both are scored by a normalized constraint-violation objective with penalties for failed or invalid simulations (see `protocol.json`).
- **Budget:** 128 charged evaluations per run, in batches of 16, over 3 seeds. A run stops after the batch containing its first success.
  - **Every evaluation is charged**, including OP-invalid ones.
  - One evaluation = 1 DC job, plus 1 AC job only if OP-valid.

```sh
# inside the IIC-OSIC-TOOLS container, from data/generator, with data/generator/.env pointing at AnalogGym 0a9d139 + its sky130_pdk.zip
export PYTHONPATH=$PWD/src:$PWD/validator
python3 ../../experiments/2026-11-12-spice-baseline/crosscheck_ngspice.py ../../experiments/2026-11-12-spice-baseline/runs/crosscheck_01 16 16
python3 ../../experiments/2026-11-12-spice-baseline/optimize.py ../../experiments/2026-11-12-spice-baseline/runs/full_01
cd ../../experiments/2026-11-12-spice-baseline && python3 analyze.py runs/full_01
```

Raw runs (`runs/`, with every evaluation record and the netlists) are gitignored and kept locally. The full run used 48 runs and **3,584 charged evaluations** (3,584 DC jobs, 2,767 AC jobs), with 0 evaluator errors. Optimization wall time was 22.4 minutes in total on an Apple M4 Pro, with 8 parallel ngspice processes in Docker.

## Results

![Seeds solved per target](success_by_target.png)

Seeds solved (of 3) and evaluations to the first success, per seed:

| Target | Archive rows | Random | CEM |
|---|---:|---|---|
| L0_relaxed10 | 346 | **3/3** (3, 5, 6) | **3/3** (5, 4, 5) |
| L1 | 159 | **3/3** (10, 15, 72) | **3/3** (27, 1, 15) |
| L2 | 35 | 2/3 (6, 29) | **3/3** (50, 32, 8) |
| L3 | 9 | 0/3 | **3/3** (14, 37, 62) |
| L4_balanced | 0 | 0/3 | 1/3 (115) |
| fast | 1 | 1/3 (88) | 2/3 (107, 99) |
| high_gain | 0 | 0/3 | 0/3 |
| relaxed_100pF | n/a | **3/3** (14, 5, 89) | **3/3** (22, 51, 34) |

Files:
- Per-run values: [`results_per_run.csv`](results_per_run.csv).
- Summary, including best violation of unsolved runs and OP-valid fraction: [`results_summary.csv`](results_summary.csv).
- First passing design of every successful run, with its measurements: [`best_designs.csv`](best_designs.csv).

The Balanced design found by CEM seed 0 (evaluation `L4_balanced_cem_s0_0114`):
- Inputs: W1/L1 3.40/0.905 µm, W2/L2 2.39/0.65 µm, W3/L3 5.465/1.265 µm, Ibias 2.327 µA, C0 3.86 pF, C1 1.50 pF, R0 10,082 Ω.
- Measurements: gain 136.99 dB, UGBW 2.248 MHz, PM 95.58° (single crossing), power 86.57 µW.

## Reading

- **Easy targets need very few simulations.** For L0, L1 and relaxed_100pF, both methods succeed in every seed, usually within the first one or two batches of 16. For a NN-based method to beat SPICE-only search here, it has to beat roughly 5–30 evaluations, including the cost of training it.
- **CEM separates from random search as targets get harder.** On L3 it is 3/3 against 0/3 for random, with an 84–95% OP-valid rate at L3, Balanced, Fast and High gain against 64–72% for random. This is a 3-seed, untuned comparison, so it is descriptive and not a general superiority claim.
- **"No archive design passes" does not mean infeasible.** CEM met Balanced once and Fast twice, although 0 and 1 archive rows meet them. The archive's uniform sampling has few designs in these corners, so the archive count is a weak difficulty proxy at the frontier.
- **High gain (≥145 dB) was not reached** by any run. The best CEM violations were 0.63–0.68. Within 128 evaluations, that is *not* evidence of infeasibility.
- **Two runs ended close to Balanced** (violations 0.032 and 0.007). A larger budget would probably change the 1/3. The budget choice of 128 follows October and is itself a proposed assumption.
- **The Balanced winner has C1 at its lower bound (1.5 pF).** The compensation bounds may be limiting the search, and the bounds are worth reviewing.

## Limitations

- Nominal TT only, small-signal AC and DC power only. No transient, settling, overshoot, PVT, mismatch, noise or layout checks. 100 pF is checked only in the AC sense; the October transient load failures are not addressed.
- Targets are adapted from *illustrative* October profiles and transferred from October conditions (27 °C, 0.4 V) to November conditions (25 °C, 0.30 V). They are not agreed team requirements.
- 3 seeds per cell, untuned optimizer settings, a single budget. Success counts are descriptive.
- ngspice 47 instead of 44.2. The 32-design cross-check shows numerically identical results on those designs, but it is not an exhaustive equivalence proof.
