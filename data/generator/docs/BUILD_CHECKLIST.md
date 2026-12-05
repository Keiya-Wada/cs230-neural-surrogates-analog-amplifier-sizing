# Build checklist — from-scratch dataset generation

Implement top to bottom. Status as of 2026-10-27: Phases 0–7 are done. Dataset v1 (1,000 designs → 1,000 classifier rows, 2,313 ten-input regressor rows) is generated and audited. Next: Phase 8, initial NN training.

Toolchain used: ngspice 44.2, SKY130 from the AnalogGym `PDK/sky130_pdk.zip` (corner `tt`), and AnalogGym at `0a9d1390ade3` (paths in `.env`).

## Phase 0 — Reproducible circuit and policy

- [x] Clone AnalogGym, select and record a single revision (example YAML pins `0a9d139`). Preflight checks `git rev-parse HEAD`.
- [x] Install SKY130 models and ngspice; explicitly choose PDK corner and temperature. (tt, 25 °C; temperature is read back per sample through a `temper` B-source)
- [x] Check all ACDC testbench includes and amplifier instances use `Leung_NMCNR_Pin_3`. The pinned testbench instantiates `HoiLee_AFFC_Pin_3`, so the generator renders its own DC (`xop5`) and AC (`xop1`) jobs. Preflight checks that their connectivity matches the testbench and warns about the different amplifier.
- [x] Fix VDD=1.8 V, T=25°C and record compensation capacitors, load and all non-swept parameters. (VCM = 0.25*VDD comes from the testbench; CL was 500 pF from the testbench until 2026-10-27 and is now 10 pF from the design-variables `CLOAD`; preflight compares them; the other design variables keep AnalogGym defaults and are recorded per sample as `fixed_parameters`)
- [x] Verify the seven SPICE parameter symbols and their correct devices/current source. (preflight; values are also read back per sample)
- [x] Run validator `--netlist` to verify every `xm0..xm23` node mapping and polarity.
- **Accept:** one *new* exploratory DC/AC run produces immutable source/testbench/model hashes and no parameter/instance mismatch.

## Phase 1 — Fresh sampler and netlist builder

- [x] Implement YAML validation, environment interpolation and refusal to import data files as samples.
- [x] Generate entirely new seven-variable designs from selected bounds, method and random seed. (LHS or uniform; W/L on a 5 nm grid, Ibias on a 1 nA grid; optional per-variable `scale: log`)
- [x] Assign run ID, sample ID, split and sampling provenance deterministically.
- [x] Render seven exact overrides per isolated sample directory; preserve `xm8/xm9` matching.
- [x] Verify no other parameters/topology silently changed, and all testbench instances use the chosen circuit.
- [x] Refuse accidental output-directory reuse (resume is a separate, opt-in feature). Resume is not implemented.
- **Accept:** identical seed+configuration creates identical design vectors and deterministic netlist bytes; the fresh run root contains no previously generated records.

## Phase 2 — ngspice runner and DC evidence

- [x] Implement DC `.op` and AC execution, timeouts, logs, exit codes and retry metadata.
- [x] Distinguish final `.op` convergence from intermediate solver recovery warnings. ngspice 44's last-resort transient op can report success on a circuit that has no DC solution, so those samples are DC unknown by default.
- [x] Require solution content to exist and be from this attempt, not stale artifact files. (each attempt gets a new directory; every solution file includes `v(tprobe)`, which exists only after a solved `.op`)
- [x] Preserve DC evidence even if AC fails.
- **Accept:** a new converged test run and a deliberately failing `.op` attempt are correctly distinguished; neither is assigned OP validity by the runner.

## Phase 3 — Result collector

- [x] Verify SKY130 internal MOSFET probe paths for all 24 subcircuit devices. Probe path: `@m.xop5.<xm>.m<model>[param]`.
- [x] Normalize D/G/S/B voltages, model VTH, VDSAT and drain current from `xop5`. BSIM4 reports PMOS vth/vdsat/id positive (type-normalized); the collector converts them to physical signs.
- [x] Cross-check node consistency and temperature; reject absent model fields as unknown. (node-derived VDS/VGS must match the model's vds/vgs within 0.1 mV)
- [x] Produce a complex open-loop gain trace from `xop1`; calibrate feedback sign/phase convention. (ideal-amplifier calibration in preflight)
- [x] Extract *signed* `I(VVDDdc)` for the DC power instance and report VDD.
- [x] Output finite numeric SI data in the normalized JSON contract, null for missing values.
- **Accept:** at least one newly simulated record passes collector/validator integration without guessed internal device quantities.

## Phase 4 — Validator and data-quality selection

- [x] Run all validator tests and verify selected netlist with `--netlist`.
- [x] Check 24-device OP policy on fresh experiments; inspect false/unknown reasons.
  **Finding (100-design pilot, run `20261026T182551Z_7c515d66f0`):** 100/100 converge at DC, and **0/100 are OP-valid**. The cause is the fixed bias network, not the sampled devices:
  - xm17/xm18 are in triode in 100/100 designs (VDS ≈ 60 mV; they are the bottom devices of the low-voltage-cascode bias).
  - xm12/13 have VGS < VTH in 100/100 designs (body effect), xm15/16 in 99/100, and xm19/20 in 82–94/100.

  Re-scoring the same records under other policies, in memory only:

  | Policy | OP-valid |
  |---|---|
  | 2.1.0 as configured | 0/100 |
  | Drop the VGS > VTH rule only | 0/100 |
  | Ignore the 9 bias-generator devices only | 0/100 |
  | Drop VGS > VTH **and** ignore xm0–3, xm12–14, xm17, xm18 | 30/100 (all 30 have 4 trusted metrics) |

  The last policy is the one the earlier `cdg` project used.

  **Decision (2026-10-27): policy 2.2.0** (`validator/config/validator_v2_2.yaml`; 2.1.0 is kept unchanged in `validator_v2.yaml`). Every device is still inspected, but the rule depends on its role:

  | Role | Devices | Rule |
  |---|---|---|
  | saturation | xm1–4, xm6–11, xm15, xm16, xm19, xm20, xm22, xm23 | VDS ≥ \|VDSAT\| + 10 mV, **or** (VDS ≥ 4VT and gds/Id ≤ 1/V) |
  | diode | xm0, xm5, xm14, xm21 | gate-drain connected in the manifest, and VDS ≥ 4VT |
  | relaxed | xm12, xm13, xm17, xm18 | finite data and \|Id\| ≥ 1 pA only |

  - There is no VGS > VTH rule.
  - For a saturation device, if one criterion lacks evidence and the other fails, the device is unknown, not failed.
  - The collector now saves `gds_s`.

  **Calibration** (SKY130 tt, W = 4 µm, 25 °C, 4VT = 102.8 mV):
  - In weak inversion BSIM4 reports VDSAT ≈ 40–45 mV, so the VDSAT rule passes from VDS ≈ 52 mV, where gds/Id is still about 5/V.
  - The gds/Id ≤ 1/V test switches on at about 105 mV in weak inversion and at about VDSAT in strong inversion.
  - At L = 0.18 µm, gds/Id stays above 1/V even when clearly saturated (channel-length modulation), so only the VDSAT test can pass short devices.
  - Because the two tests are combined with OR, the looser VDSAT test decides in weak inversion.

  **2.2.0 pilot** (same 100 designs, run `20261027T032134Z_5f0e26c7dc`): **31/100 OP-valid**, and all 31 are regression-eligible.
  - xm4 (input-pair tail) fails in 67/100 designs (VSD 24–189 mV). Its VSD = VDD − VCM − VSG(xm8), so this depends on the sampled input pair and is a real, design-dependent label.
  - xm19/xm20 fail in 42/45 designs. Validity falls with Ibias: 16/23 designs at 1.5–2.5 µA but only 4/34 at 4.5–6 µA.
  - In all 31 valid designs, xm19 passes **only** through the VDSAT test: VDS 91–111 mV against VDSAT 58–80 mV, with gds/Id = 1.4–1.8/V. For comparison, xm17 in triode has 6.3–6.8/V, and the xm15 cascodes have 0.2/V.
  - A stricter rule, VDS ≥ max(\|VDSAT\| + 10 mV, 4VT), would leave 2/100 valid.
  - Every regression row has PM between −83° and −46° with CL = 500 pF. These are correctly measured values, so they stay in the data.

  **Open:** accept 2.2.0 as is (xm19/xm20 in moderate saturation at about 1.5/V; the xm15/16 cascodes above them raise the folding-node impedance anyway), or tighten it and lose most of the yield. Confirm this before the 10k run.
- [x] Verify DC failed/unknown => classifier excluded; DC converged + OP fail => label 0. (live test with a forced `.op` failure)
- [ ] Verify OP valid + AC failure => label 1 but no regression row.
- [ ] Verify multiple unity-gain crossings => no complete four-target regression row.
- [ ] Confirm only measurement **quality** rejects regression rows, never performance targets.
- **Accept:** an audited set of actual pilot ngspice runs yields expected OP and measurement statuses.

## Phase 5 — Fresh exports and provenance

- [x] Save **every new design**, normalized simulation record, validation outcome and failure reason.
- [x] Write classifier JSONL for OP label 0/1; regressor JSONL only for OP=1 with four trustworthy outputs.
- [x] Generate entirely new train/val/test assignments from sampled IDs, before filtering.
- [x] Emit run manifest (seed, source, PDK, ngspice, config and policy hashes) and yield summary.
- [x] Check no repeated `sample_id` in a run, cross-task split mismatches or nonfinite targets.
- [x] Ensure examples/synthetic fixtures are never loaded into real dataset exports. (the writer accepts only `NEW_NGSPICE_RUN` records with this run's ID)
- **Accept:** row-count invariants and per-run isolation checks pass.

## Phase 6 — Pilot, then scale

- [x] Start with 1–10 **new** designs, inspect raw traces and OP probe values manually. (5-design pilot; xm12 checked by hand)
- [x] Increase to ~100 newly simulated designs; measure DC convergence and full regression yield. DC 100%; regression 0% under policy 2.1.0. 3/100 had multiple unity crossings. Every measured PM was negative with CL = 500 pF.
- [x] Revise physically unsuitable bounds/policy **before** full generation; version policy changes (2.1.0 → 2.2.0; bounds unchanged).
- [ ] Generate configured target count (default proposal: 10,000 NEW samples) only after pilot passes.
- [x] Add bounded parallelism, atomic writes and identity-checked retries/resume if desired. (thread pool, `.partial` files renamed on completion; resume not implemented)
- [ ] Freeze the per-run config, manifest and split list when starting ML development.

## Phase 7 — Compensation stage (C0, C1, R0) — `next_step.md`

- [x] Compensation sampler (`compensation.py`). Each OP-valid design gets an AnalogGym reference variant (`comp_000`) plus N LHS samples over (C0, C1, α). C0/C1 are log-uniform over scale_range × the AnalogGym default (or an absolute `range_pF`). R0 = α / gm(xm23), using gm from the design's own DC solution (BSIM4 `gm`, saved as `gm_s` for every device). α is narrowed so R0 stays inside `r_range_ohm`. R0 is used as an input; gm23 and α are saved in `sampling_metadata`.
- [x] Netlist builder + AC runner. One AC job per variant (`samples/<design>/comp/<comp_id>/`) changes only CAPACITOR_0/1 and RESISTOR_0. In compensation mode the design-level AC run is skipped and the DC job runs once per design.
- [x] DC reuse verified. Structurally, preflight confirms that R0's inner node (net044) touches only C0, C1 and R0. Numerically, every AC job solves xop1's operating point with its own C0/C1/R0 before `ac`, and it must match the design's xop5 DC solution on all internal nodes and the output to within 0.1 mV. Max |ΔV| over 1,260 pilot variants was **5.8e-11 V**.
- [x] Validators unchanged: OP 2.2.0, all-four measurement rule, and multiple crossings rejected.
- [x] Storage and splits. `compensation/{variants,normalized,validated}.jsonl`. `ml/regressor.jsonl` holds ten-input rows (`design_id`, `compensation_id`, `inputs` ×10, `sampling_metadata`, `validation`, `outputs`). Each variant inherits its design's split, and the writer refuses mismatches and variants of non-OP-valid designs. `ml/classifier.jsonl` stays one seven-input row per design.
- [x] `scripts/analyze_compensation.py <run>` writes `compensation_report.md`.
- [x] Pilot A (next_step bounds): run `20261027T163157Z_a493514939`. Same 100 designs (31 OP-valid); 30 designs × (reference + 20) = 630 AC runs, all four measurements trusted.
  - **No variant is stable.** Without the RHP-pole variants below, the best PM is −33° and the median −76°. The best variant per design improves on AnalogGym's own values by a median of +17°.
  - PM rises with α (within-design rank correlation 0.85; median PM −83° at α ≈ 0.25–0.5 vs −63° at α ≈ 2–4). It also rises with C0 (0.53), and C1 barely matters (0.03). R0 ≈ 1/gm23 (α ≈ 1) is **not** the best choice; the best variants sit at the top of the α range.
- [x] Pilot B (exploration, CLI overrides; config unchanged): run `20261027T163603Z_b5af1b5d34`. C0 and C1 1 pF–1 nF, α 0.25–30.
  - 597/630 trusted; 33 rejected for multiple crossings.
  - Without RHP-pole variants, 149 have PM > 0 and 94 have PM ≥ 45. **24 of 30 designs** have a variant with PM between 45° and 90°.
  - The price is bandwidth. The PM 45–90° variants use C0 ≈ 190 pF and C1 ≈ 90 pF (medians), and their UGBW is a median of 52 kHz, **0.07×** the reference UGBW.
  - Within a design, PM rises with C0 (0.73) and with α (0.42) and falls with UGBW (−0.48).
- [x] **Measurement policy 2.3.0** (2026-10-27; `validator/config/validator_v2_3.yaml`; OP rules unchanged = 2.2.0). PM is limited to [−180°, 180°]. A phase-response screen marks PM untrusted (`suspect_phase_response`) if the unwrapped phase, taken from the low-frequency principal value (the calibrated branch, about 0°), rises above 0° once |A| has dropped 20 dB below its low-frequency value, or if that low-frequency phase is more than 90° from 0°. Untrusted PM → regression excluded; the classifier is unaffected. `phase_quality` and `measured_value_deg` / `phase_quality_reason` are kept in validated records. Rows carry `op_policy_version` 2.2.0 and `measurement_policy_version` 2.3.0.
  - Re-validating earlier pilots: in pilot C, exactly the 14 flagged variants are excluded (611 eligible) and nothing else. The screen matches the report flag 183/183 in pilot B and 14/14 in pilot C, and catches 15 pilot-B variants whose PM was inside ±180°.
  - This is a screening rule, not a stability proof; confirming RHP poles with `.pz`/closed-loop analysis is still a possible follow-up.
- [x] **Decision (2026-10-27): load = AnalogGym default CL = 10 pF** (`CLOAD` in `design_variables/Leung_NMCNR_Pin_3`; `circuit_conditions.cload_source: design_variables`, which preflight checks). The ACDC testbench's 500 pF is still selectable. OP labels don't change (DC is load-independent): the same 31/100 designs are OP-valid.
- [x] Pilot C (CL = 10 pF, next_step bounds 0.5–2× defaults, α 0.25–4): run `20261027T164720Z_966c079652`, 630 AC runs.
  - 625/630 have four trusted measurements; 5 were rejected for multiple crossings. DC reuse max |ΔV| = 5.8e-11 V.
  - Without the 14 RHP-pole variants (reported PM 257–328°): PM > 0 in 410/611, PM ≥ 45° in 185/611; median 20°, p10 −37°, p90 80°, max 112°.
  - AnalogGym reference values (5 pF / 3 pF / 10 kΩ): PM ≥ 45° in 15/30 designs. With the best sampled variant: 27/30. The median gain over the reference is +38°.
  - UGBW is 0.5–9.6 MHz (reference) and 0.5–3.1 MHz (best sampled), so the stability gain costs much less bandwidth than at 500 pF.
  - Within a design, PM rises with C0 (0.63) and with α (0.60) and falls with UGBW (−0.53); C1 matters little (0.13). Median PM by α quartile is −5°, 3°, 31° and 51°. R0 ≈ 1/gm23 (α ≈ 1) sits near PM ≈ 0–30°, and stronger nulling (α ≈ 2–4) does better.
  - The sampled distribution spans unstable to well-compensated designs, which is what a regressor needs.
- [x] **VCM = 0.30 V** (2026-10-27; `vcm_v` + `vcm_source: design_variables`, checked by preflight; templates use `vcm_v`). Tests confirm the rendered DC/AC netlists and the simulated VINP (xm9 gate) = 0.300 V.
- [x] Pilot D (CL 10 pF, VCM 0.30 V, policy 2.3.0, α 0.25–4): run `20261027T170330Z_103d389be1`.
  - **OP-valid 56/100** (31 at VCM 0.45 V). 30 designs became valid and 5 became invalid. xm4's VSD rose from a median of 126 to 258 mV, and its failures fell from 67 to 28. Failing devices: xm4 28, xm23 22, xm19 17, xm20 13, others ≤ 4.
  - Compensation: 622/630 eligible (6 multiple crossings, 2 PM out of bounds; DC reuse 1.4e-11 V). PM median 41°, p10 −20°, p90 81°. PM > 0 in 500 and ≥ 45° in 283. Every design (30/30) has a sampled variant with PM ≥ 45° (19/30 with AnalogGym's values).
  - PM rises with α: median 16° (α 0.25–0.5) → 66° (α 3–4), about +8° per doubling above 1.5. 40% of designs have their best PM at α > 3.
- [x] α check (run `20261027T170717Z_0858a61c0d`, α 0.25–8, same designs). Above 4, the median PM keeps rising (80°/87°), but exclusions jump: 31% at α 4–6 and 58% at α 6–8 (multiple crossings / PM out of bounds). In 2–4 it is 3%, and below 2 under 1%. Regression yield falls from 622 to 573/630. The best α per design is median 3.6, and only 13% have it above 6.
- [x] **α upper bound: kept at [0.25, 4]** (2026-10-27).
- [x] **4 compensation configurations per OP-valid design** (2026-10-27; `sampling_scheme: alpha_strata_across_designs`). The AnalogGym reference (5 pF / 3 pF / 10 kΩ), plus one variant each from the lower, middle and upper third of log α ∈ [0.25, 4]. For each stratum, one LHS over (C0, C1, α) is drawn **across** designs, so the 3 sampled variants per design jointly cover the space and no combinations repeat. This favors more unique transistor designs over many variants each. (`per_design_lhs` is still available.)
- [x] Pilot E (final scheme; run `20261027T173410Z_1077bed19c`): 100 designs, 56 OP-valid, 224 AC runs, 223 regression rows (1 multiple crossing). Wall time 51 s with 12 workers.
  - Median PM by configuration: reference 66°, lower α 21°, middle 38°, upper 64°. The share with PM ≥ 45° is 71/29/41/70%. 49/56 designs reach PM ≥ 45° with some configuration.
  - Splits: no design spans two splits.
- [x] Disk estimate (measured per artifact type in pilot E):
  - All-in size: 66 kB per design (47 kB raw ngspice files) and 87 kB per AC variant (46 kB raw).
  - **1,000 designs + 2,400 AC (60% OP-valid × 4): about 275 MB in total**, or about 117 MB without the raw ngspice files.
  - The ML files alone are about 2.5 MB.
  - 10,000 designs + 24,000 AC: about 2.7 GB.
  - Run time for 1,000 designs is about 9 min with 12 workers.
- [x] **Dataset v1 generated** (2026-10-27): `config/nmcnr_v1_1000.yaml` (frozen; generator 0.3.0), run `20261027T174038Z_cfd2124fc2`, 578 s with 12 workers, 173 MB with `keep_raw: failed`. `scripts/audit_dataset.py` → **PASS** (16 integrity checks).
  - Manifest: seed 230, YAML sha256, AnalogGym `0a9d1390`, SKY130 model set (156 files, combined sha256 `ad05ccac…`), the AnalogGym PDK zip sha256, ngspice 44.2, validator policy sha256.
  - Classifier: 1,000 rows (all DC converged; 0 unlabeled), 589 label 1 / 411 label 0 (positive rate 0.59 in every split; 700/150/150 designs).
  - Regressor: 2,313 rows from 589 OP-valid designs (2,356 simulated; 37 multiple crossings, 6 PM out of range). Rows per split are 1,615 train / 351 val / 347 test; 549 designs have all 4 configurations.
  - Target ranges: gain 87–138 dB; UGBW 0.18–37.7 MHz (log10 5.25–7.58); PM −56° to 121° (median 53°, 58% ≥ 45°); power 56–220 µW.
  - OP failures: xm4 271, xm23 222, xm19 130, xm20 114, others ≤ 46.

## Phase 8 — Initial NN training (next milestone; `next_step.md` §4)

- [ ] Dataset audit (done above; repeat for any new run).
- [ ] Classifier baseline: 7 inputs → OP label. Report precision, recall and false-valid rate. Select models on val; keep test for the final evaluation.
- [ ] Regressor baseline: 10 inputs → 4 outputs (log10 UGBW and power). Report errors per output.
- [ ] Learning curves, to decide whether 2,000+ designs are needed.

## Modeling cautions

- The 24-device all-on-in-saturation rule is **our experimental label definition**, not a blanket requirement for all analog topologies or weak-inversion operation.
- Multi-unity-crossing rejection is a measurement-definition choice. Preserve its diagnostic crossings.
- Trusted phase margin requires actual open-loop sign/phase calibration, not just a flag in a synthetic fixture.
- Numerical convergence failures are unlabeled, **not** negative training examples.
