# Module contracts for a fresh ngspice-generated dataset

All training data originate from **new sampler outputs followed by new ngspice analyses**. No module reads an external sample/measurement table as input. All stages are implemented; the signatures below are the actual ones.

## [1] Configuration and preflight

**Input:** `config/generator.example.yaml`, selected AnalogGym source, SKY130 PDK, ngspice and validator policy. **Output:** resolved configuration plus `{passed, warnings, errors, source_hashes}`. Fail before sampling when parameter names, 24-device connectivity, PDK includes, executable, VDD or testbench instance mapping cannot be verified.

## [2] Design sampler

**Interface:** `sample_designs(cfg) -> Iterator[DesignSample]`.

```json
{
  "sample_id": "000001",
  "inputs": {
    "W1_um": 1.1, "L1_um": 0.5,
    "W2_um": 1.2, "L2_um": 0.8,
    "W3_um": 2.0, "L3_um": 1.0,
    "Ibias_uA": 3.0
  },
  "split": "train",
  "sampling_seed": 230
}
```

Sampler produces exactly seven values for every sample. IDs and fresh train/val/test splits are deterministic from the run configuration, **assigned before simulation or filtering**. Example values are hypothetical, not retrieved measurements. Run identity is stored in the manifest and per-record provenance.

## [3] Netlist builder

**Interface:** `build_netlists(sample, cfg, sample_dir) -> NetlistArtifacts`.

Inputs: newly sampled seven-dimensional design, pinned amplifier and verified testbench. Outputs: DC and AC job files plus hashes/overrides. Convert `um` and `uA` to the corresponding SPICE units correctly; vary only the named six W/L parameters and `CURRENT_0_BIAS`. Keep `xm8/xm9` tied. Record fixed values, topology source hash and changes; all instances must reference the selected amplifier.

## [4] ngspice runner

**Interface:** `run_ngspice(jobs, cfg, sample_dir, sample_id, dc_solution_files) -> dict`.

Outputs: independent final `.op` and AC statuses, actual logs/raw files, return codes, attempt IDs, tool version and timings. Does **not** label OP validity. Keep all outputs isolated by `<RUN_ID>/<sample_id>/<attempt_id>`.

## [5] Result collector — normalized validator input

**Interface:** `collect_results(sample, run_result, cfg, circuit_context, run_context) -> dict`.

See `examples/outputs/normalized_record.template.json` for blank fields and `validator/examples/synthetic_single_crossing.json` for a **synthetic-only** complete contract fixture.

```text
sample_id                       string
inputs                          7 finite numeric variables
simulation.dc                   {returncode, converged, solution_present}
simulation.ac                   {returncode, completed}
operating_point.instance        xop5
operating_point.temperature_c   25.0 (current validator configuration)
operating_point.devices         xm0..xm23, each:
                                 {type, vd_v, vg_v, vs_v, vb_v,
                                  vth_v, vdsat_v, id_a}
ac.trace_kind                   open_loop_gain
ac.feedback_sign_calibrated     boolean
ac.frequency_hz                 increasing frequency array
ac.gain_real, ac.gain_imag      complex response as parallel arrays
power.source                    VVDDdc
power.instance                  xop5
power.temperature_c             numeric
power.supply_voltage_v          numeric
power.supply_current_a          signed ngspice voltage-source current
provenance                      run_id, attempt ID, hashes, paths, versions
```

The collector, not the validator, maps SKY130 `xm...` subcircuits to internal MOS probes. Verify each path using **new** ngspice output; never guess internal VDSAT or other measurements. Derive DC convergence from verified final solution output and status; failed DC yields unknown OP, not label 0. Calibrate AC phase/sign before asserting phase-margin trust. Use JSON `null` and reasons for missing data; no `NaN`, infinities or SPICE penalty values.

## [6] ResultValidator v2.1 (implemented)

```python
from result_validator import ResultValidator
validator = ResultValidator.from_yaml("validator/config/validator_v2.yaml")
validated = validator.validate(normalized_record)
```

Returns `sample_id`, inputs, policy version/hash, `execution_status`, `dc_convergence`, `op_valid_v2` (true/false/null), failed/unknown devices, `stability_status`, `unity_crossings`, per-metric `{value, trusted, reason}`, `classifier_eligible`, `measurement_valid`, `regression_eligible`, metric masks, trusted `training_targets` and provenance.

The regression mask is **all-or-nothing**: if any metric is missing/untrustworthy, none of the four fields is a regression target for that sample. Multiple crossings prevent trusting UGBW/PM and reject the full regression row. The OP classifier label remains independent of AC quality and performance targets.

**`gain_peaking` (annotation, added 2026-11-28).** Every record with a usable AC trace gets `gain_peaking`; it is `null` without one. `peaking` is true when |A| at any swept frequency is more than `threshold_db` (0.5 dB) above the DC gain. The DC gain is |A| at the lowest swept frequency, so `dc_gain_db` equals the `gain_db` metric. The record also has `max_gain_above_dc_db`, `peak_frequency_hz`, `dc_reference_frequency_hz`, `points_above_threshold` and `frequency_range_above_threshold_hz`. It is an annotation only: it changes no status, label, mask or target, and a peaking variant can still be a regressor row. The rule is `result_validator.gain_peaking`, configured by an optional `ac.gain_peaking` mapping (`enabled`, `threshold_db`). Policy 2.3.0 has no such mapping, so the defaults apply and the policy file and its hash are unchanged. Only sampled points are compared. When the dominant pole lies near or below the first frequency, the reference is below the true DC gain (see `phase_quality.low_frequency_phase_deg`).

**`ac_validation` and the near-multiple-crossing margin (measurement policy 2.4.0, added 2026-11-28).** Every record gets `ac_validation`:
- `unity_crossing_count`: the existing detector's count (`null` without a usable AC trace).
- `secondary_crossing_margin_db`: for a single-crossing response, min |G| over the turning points of |A| that approach 0 dB without crossing it (minima at or above 0 dB, maxima at or below 0 dB). It is the smallest uniform shift of |A| that would add crossings. `null` when there is no such turning point (any monotonic crossing) or when the policy lacks the rule.
- `near_multiple_crossing`: true when that margin is at most `margin_db` (0.5 dB); `null` when not evaluated (no AC, no or several crossings, or a policy without the rule).
- `measurement_valid`, and `failure_reasons`: machine-readable reasons without duplicates. The stability status comes first (multiple crossings as `multiple_unity_crossings`), then `near_multiple_crossing` or `near_multiple_crossing_unresolved` where the rule applies (also when an earlier check already failed), then other untrusted-metric reasons.
- `near_multiple_crossing_check`: the rule's full record (`margin_db`, `turning_point_tolerance_db`, `evaluated`, the refined margin, the `nearest` turning point with its frequency, kind and side of the crossing, `unresolved`, `unresolved_reason`).

Under policy 2.4.0 (`validator_v2_4.yaml`), a variant that passes every 2.3.0 check is rejected with status `near_multiple_crossing` when the margin is at most 0.5 dB. It is rejected with `near_multiple_crossing_unresolved` when the 40-point-per-decade sweep cannot rule that out: the parabola through a qualifying turning point reaches within the margin between samples, or a sweep end point lies within it. UGBW and PM become untrusted (`measured_value_hz` / `measured_value_deg` are kept), so the variant is not a regressor row; gain, power and the OP label are unchanged. Earlier statuses keep their precedence and meaning. Turning points use a numerical hysteresis of 1e-6 dB. The rule is `result_validator.near_multiple_crossing`, configured by `ac.near_multiple_crossing` (`enabled`, `margin_db`, `turning_point_tolerance_db`). The generator config's `validation.near_multiple_crossing` overrides it, and the policy file must define the rule (2.4.0 or later). 0.5 dB is a provisional screening margin, not a PVT guarantee.

## [7] Dataset writer

**Interface:** `DatasetWriter(run_dir, cfg, run_id, designs)`, with `.write_record(normalized, validated)` and `.finalize() -> summary`.

For each NEW run `data/generated/<RUN_ID>/`:

1. `design_samples.jsonl`: sampler outputs, including designs whose simulation later fails.
2. `samples/<sample_id>/...`: generated netlists, attempts, ngspice logs/raw traces.
3. `normalized/samples.jsonl`: collector normalized results for all sampled designs.
4. `validated/samples.jsonl`: every validation result, including unknown/fail.
5. `ml/classifier.jsonl`: only `classifier_eligible=true`, label 1 when OP true and 0 when false.
6. `ml/regressor.jsonl`: only `regression_eligible=true`. Without compensation it has seven inputs and four trusted `targets`. With `compensation.enabled` it has one row per compensation variant: `design_id`, `compensation_id`, `split` (from the design), ten `inputs` (+ `C0_pF`, `C1_pF`, `R0_ohm`), `sampling_metadata` (gm23_S, α), `validation` and four `outputs` (see `examples/outputs/regression_row_compensation.example.json`). Rows written from 2026-11-28 on also carry `annotations`: `gain_peaking` (bool), `max_gain_above_dc_db` and `secondary_crossing_margin_db` (above the margin, or `null`), from the validator. They are not targets and do not change which rows exist.
6b. `compensation/variants.jsonl`, `compensation/normalized.jsonl`, `compensation/validated.jsonl`: every planned variant, its normalized record (the design's DC evidence plus the variant's AC trace and `dc_reuse` check) and its validation result.
7. `summary.json`: yields, failure counts, multiple crossings, runtime. Gain-peaking counts are in `compensation.gain_peaking` (compensation mode) or `gain_peaking` (seven-input mode): `threshold_db`, `annotated`, `peaking`, `peaking_regressor_rows` and `max_gain_above_dc_db`. Near-crossing counts are in `compensation.near_multiple_crossing` or `near_multiple_crossing`: `margin_db`, `checked`, `evaluated_single_crossing`, `near`, `unresolved`, `excluded_by_rule` (records whose status is the new rule's), `with_secondary_turning_point` and `secondary_margin_db` quantiles.
8. `run_manifest.json`: seed, source/model/tool/config/policy hashes, split parameters, and `configuration.near_multiple_crossing` (the effective rule after the generator override; `null` for a policy without it).

The writer does not retry simulations, infer validity, apply gain/power performance targets, or import other training files. Validate unique sample IDs, matching split assignments, and finite targets. Use atomic writes and a unique run root; do not append to existing output directories.

## Serialization & unit contract

- Input design widths/lengths in **µm**, current in **µA**, with suffixes in keys.
- Normalized transistor/AC/power values in **SI**, gain in dB and phase in degrees.
- JSONL uses one object per line. Real/imag arrays represent complex AC values.
- Raw simulation evidence never lives in training rows; paths and hashes can be referenced in per-sample audit records.
- Synthetic example files are for local tests/documentation only and must never be ingested as training rows.
