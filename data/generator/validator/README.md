# AnalogGym / ngspice result validator — policy v2.1 (DC-convergence gate), v2.2 (role-based OP), v2.3 (phase screen), v2.4 (near-crossing margin)

**Policy 2.4.0** (`config/validator_v2_4.yaml`, used by the generator's example config from 2026-11-28) = policy 2.3.0
unchanged plus the near-multiple-crossing margin (added 2026-11-28):

- For a response with exactly one 0 dB crossing, the qualifying secondary extrema are the turning points of |A| that
  approach 0 dB without crossing it: minima at or above 0 dB and maxima at or below 0 dB. Their smallest |G| is
  `secondary_crossing_margin_db`, the smallest uniform shift of |A| that would add crossings. A monotonic crossing has
  none, however slowly it passes through the band.
- A margin of at most `margin_db` (0.5 dB, provisional; not a PVT guarantee) gives status `near_multiple_crossing`. If
  the sweep cannot rule it out (the parabola through a turning point reaches the band between samples, or a sweep end
  lies in the band), the status is `near_multiple_crossing_unresolved`. Both make UGBW and PM untrusted, so the variant
  is excluded from regression. The rule runs after every 2.3.0 check, so earlier statuses keep their meaning;
  `ac_validation.failure_reasons` lists every reason that applies.
- A turning point needs a reversal above `turning_point_tolerance_db` (1e-6 dB, a numerical floor). The existing
  crossing detector is unchanged, and multiple crossings are still rejected by it.
- Every record carries `ac_validation` (crossing count, margin, flag, `failure_reasons`, the rule's detail). Under 2.3.0
  the near-crossing fields are `null`. Tests: `tests/test_near_multiple_crossing.py`.

**Policy 2.3.0** (`config/validator_v2_3.yaml`, used by the generator runs v1–v5a) = the 2.2.0 operating-point
rules (`op_policy_version: 2.2.0`) plus measurement policy 2.3.0:

- Phase margin must lie in [-180, 180] deg (`phase_margin_out_of_bounds` otherwise).
- `ac.suspect_phase_response` checks the open-loop phase. It is unwrapped from the
  lowest-frequency point's principal value, which is the calibrated branch (about 0 deg for a positive DC gain).
  The response is suspect if that low-frequency phase is more than 90 deg from 0, or if the phase rises
  above 0 deg once |A| is at least 20 dB below its low-frequency value. That pattern is typical of
  right-half-plane open-loop poles, for which 180 + phase is not a stability margin. It is
  a screening rule, not a stability proof.
- A suspect or out-of-range PM is untrusted, so the sample is excluded from regression. Its classifier
  label is unaffected. The output keeps `phase_quality` and, in `metrics.phase_margin_deg`,
  `measured_value_deg` and `phase_quality_reason`.

**Gain-peaking annotation (2026-11-28, all policies).** Every record with a usable AC trace gets
`gain_peaking` (`null` without one). `peaking` is true when |A| at any swept frequency is more than
0.5 dB above the DC gain, where the DC gain is |A| at the lowest swept frequency (= `gain_db`). The
annotation only reports; it changes no status, label, mask or target. An optional `ac.gain_peaking`
mapping (`enabled`, `threshold_db`) configures it. The policy files have none, so the defaults apply
and their hashes, and therefore pooling of older and newer runs, are unchanged. Tests:
`tests/test_gain_peaking.py`.

**Policy 2.2.0** (`config/validator_v2_2.yaml`, used by the generator) replaces the
"all 24 on and saturated" operating-point rule with role-based rules. Everything else
(DC gate, AC, power, the all-or-nothing regression mask) is unchanged.

| role | devices | rule |
|---|---|---|
| saturation | xm1–4, xm6–11, xm15, xm16, xm19, xm20, xm22, xm23 | `VDS_eff >= abs(VDSAT) + 10 mV`, or (`VDS_eff >= 4 kT/q` and `abs(gds)/abs(Id) <= 1/V`) |
| diode | xm0, xm5, xm14, xm21 | gate == drain net in the manifest, and `VDS_eff >= 4 kT/q` |
| relaxed | xm12, xm13, xm17, xm18 | complete finite data and `abs(Id) >= 1 pA` |

- There is no VGS > VTH requirement (weak inversion is allowed); overdrive is reported for diagnostics only.
- A saturation device passes if any criterion with evidence passes, and fails only if both criteria have evidence and both fail. Otherwise it is unknown.
- The input record needs `gds_s` per device for the second criterion.
- `load_config` rejects role tables that don't partition xm0..xm23, or that list a non-gate-drain-connected device as a diode.
- Section "v2 operating-point semantics" below describes 2.1.0.

A working **validator**, not yet an ngspice collector or circuit simulator. It
consumes *normalized* JSON records emitted by a separate ngspice result
extractor and produces reproducible operating-point and performance labels.
Its device manifest is for `Leung_NMCNR_Pin_3`, inspected against the public
AnalogGym `main` netlist. The original project proposal names source commit
`0a9d139`; please **run the netlist preflight on that pinned checkout** before
production. The pinned revision could not be independently fetched here.

## Files

- `config/validator_v2.yaml` — versioned engineering policy; strict DC-convergence
  evidence requirements; all 24 devices with transistor type and D/G/S/B net
  mapping; OP, AC, and power rule settings.
- `result_validator/validator.py` — deterministic validator and netlist preflight.
- `result_validator/__main__.py` — validate one JSON sample.
- `result_validator/batch.py` — stream one JSON sample per line for datasets.
- `examples/make_synthetic_fixture.py` — makes clearly labeled **synthetic**
  fixtures, including a multiple-unity-crossing case.
- `tests/test_validator.py` — automated regression tests.

## Installation and smoke test

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

Validate a synthetic example (from this package root):

```bash
python -m result_validator \
  --config config/validator_v2.yaml \
  --input examples/synthetic_single_crossing.json \
  --output /tmp/validated.json
```

Validate the original amplifier netlist against the manifest **before**
simulating/labeling data:

```bash
python -m result_validator \
  --config config/validator_v2.yaml \
  --netlist /path/to/pinned/AnalogGym/AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3 \
  --input examples/synthetic_single_crossing.json \
  --output /tmp/validated.json
```

To validate many samples with one process, prepare one normalized sample JSON
per line and run:

```bash
python -m result_validator.batch \
  --config config/validator_v2.yaml \
  --netlist /path/to/pinned/AnalogGym/AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3 \
  --input /path/to/samples.jsonl \
  --output /path/to/validated.jsonl
```

Python API:

```python
from result_validator import ResultValidator
validator = ResultValidator.from_yaml("config/validator_v2.yaml")
validated = validator.validate(normalized_ngspice_record)
```

## Required input contract

All transistor quantities are SI scalars, **not** text SPICE suffix strings.
The complete, runnable example is `examples/synthetic_single_crossing.json`.
This is its abbreviated structure:

```json
{
  "sample_id": "sample_00001",
  "inputs": {
    "W1_um": 1.1, "L1_um": 0.5, "W2_um": 1.2, "L2_um": 0.8,
    "W3_um": 2.0, "L3_um": 1.0, "Ibias_uA": 3.0
  },
  "simulation": {
    "dc": {"returncode": 0, "converged": true, "solution_present": true},
    "ac": {"returncode": 0, "completed": true}
  },
  "operating_point": {
    "instance": "xop5", "temperature_c": 25.0,
    "devices": {
      "xm0": {
        "type": "pmos", "vd_v": 1.15, "vg_v": 1.15,
        "vs_v": 1.8, "vb_v": 1.8,
        "vth_v": -0.45, "vdsat_v": -0.2, "id_a": -2e-6
      }
    }
  },
  "ac": {
    "trace_kind": "open_loop_gain", "feedback_sign_calibrated": false,
    "frequency_hz": [0.1, 0.1122],
    "gain_real": [1.0, 1.0], "gain_imag": [0.0, 0.0]
  },
  "power": {
    "source": "VVDDdc", "instance": "xop5", "temperature_c": 25.0,
    "supply_voltage_v": 1.8, "supply_current_a": -0.0000666666667
  },
  "provenance": {
    "ngspice_version": "44.2", "corner": "tt", "netlist_sha256": "..."
  }
}
```

**The abbreviated JSON is NOT a valid full sample:** `operating_point.devices`
needs `xm0..xm23`, the AC trace requires at least 30 full complex samples,
and shared node voltages must agree. Use the generated fixture for an executable
sample. The `vdsat_v` sign varies with device/model; the comparison uses its
magnitude while `vd_v`, `vg_v`, `vs_v`, `vb_v` have fixed physical meanings.

### Collector responsibilities (intentionally separate module)

1. Simulate the exact **pinned** `Leung_NMCNR_Pin_3` netlist and seven-variable
   sizing/bias sample at the configured corner and 1.8 V supply. Explicitly run
   and capture an `.op` operating-point analysis. Store **separate** DC and AC
   run statuses under `simulation.dc` and `simulation.ac`: do not deduce DC
   success from the final exit code of a combined AC/DC process.
2. Record whether the **final** `.op` succeeded and whether a DC solution
   was actually written: `simulation.dc.converged`, `solution_present`, and
   `returncode`. The collector must base these on actual final solver status
   and output presence, **not** merely the absence/presence of text warnings.
   An initial GMIN or source-stepping failure can be followed by successful
   convergence. `solution_present` must be false when the output is incomplete
   or stale; use an isolated output path for each run.
3. Obtain **xop5** DC transistor D/G/S/B terminal voltages, model VTH, model
   VDSAT, and drain current for all 24 SKY130 MOS devices at **25°C**. Ensure
   their node readings agree. The transistor instances `xm...` are SKY130
   *subcircuits*, not primitive `M` lines: actual internal MOS probe paths
   depend on the PDK/model and must be discovered/tested by the collector.
   Do **not** assume `@xm23[vdsat]` works without verification. ngspice `.save`
   supports internal MOS parameters, but exact hierarchy requires inspection.
4. Capture the full complex open-loop AC transfer for the **xop1** feedback
   testbench (or a calibrated equivalent) with a frequency grid fine enough
   to detect all zero-dB crossings. For production use, **verify feedback
   sign/phase convention** independently before setting
   `feedback_sign_calibrated: true`.
5. Record DC source current for **VVDDdc**, supplying **xop5**, at 25°C.
   Report current into that voltage source according to ngspice's convention;
   validator computes `P = -VDD * I(VVDDdc)`.
6. Record ngspice binary/version, PDK corner/commit, original netlist SHA256,
   testbench SHA256, AC trace semantics, configuration hash, and run metadata.

Note that the published AnalogGym testbench initially names a **different
amplifier**, `HoiLee_AFFC_Pin_3`; configure its includes and all amplifier
instances for `Leung_NMCNR_Pin_3`. Its original AC sweep uses `ac dec 10 0.1 1G`;
for production consider ≥20–40 pts/dec and inspect frequency ranges near
crossings. At most 0.11 decades/step is enforced here.

## DC-convergence gate (new in 2.1)

The normalized input **must** explicitly report a final .op result. The
validator checks this stage **before any transistor rules or trusted metrics**:

```yaml
dc_convergence:
  require_zero_returncode: true
  require_solution_present: true
```

```json
"simulation": {
  "dc": {"returncode": 0, "converged": true, "solution_present": true},
  "ac": {"returncode": 0, "completed": true}
}
```

- `converged: false` -> `dc_convergence.status: not_converged`,
  `op_valid_v2: null`, both training sets excluded. The sample can be retried.
- Missing result, no confirmation, contradictory process return status, or no
  solution evidence -> `dc_convergence.status: unknown`; no training labels.
- All three conditions indicate success -> `dc_convergence.status: converged`;
  **then** the 24-device OP check determines whether the classifier label is
  0 or 1. A converged DC solution does not necessarily satisfy transistor
  operating-region rules.
- AC process failure does **not** invalidate an independently successful DC
  operating point: its OP label may still train the classifier.
- The final `.op` status matters. Successful solver recovery (GMIN/source
  stepping) is not a failure, but record the strategy in diagnostics.

The collector still needs to implement a reliable ngspice **status extractor**;
this package accepts its normalized assertions and checks consistency. It
cannot itself prove solver convergence from arbitrary simulator log text.

## v2 operating-point semantics

`op_valid_v2` is:

- `true`: **all 24** transistor records present and internally consistent;
  device current magnitude ≥ 1 pA; positive overdrive; and oriented VDS above
  model |VDSAT| by at least 10 mV.
- `false`: sufficiently trustworthy measurements show **at least one**
  violation; `failed_transistors` lists which ones.
- `null`: operating point did not converge, process failed, instance or
  temperature unverified, essential model/terminal data missing, or shared
  terminal readings disagree. If data disagree, return `null` even if another
  device looks invalid, because the extractor is not trustworthy.

PMOS uses `VSD = VS − VD` and `Voverdrive = VS − VG − |VTH|`;
NMOS uses `VDS = VD − VS` and `Voverdrive = VG − VS − VTH`.
`VDSAT` is a model-reported effective saturation boundary. The *choice* of
requiring strong-inversion overdrive and 10 mV saturation margin is a **new
research policy**, not an AnalogGym default or a validated SKY130 specification.
Some valid weak-inversion designs will intentionally be labeled false by this
all-on/strong-inversion policy. Validate its physical suitability against
representative SPICE cases, and version any subsequent threshold changes.

The 24-device OP policy defines labels for the newly simulated seven-input
design space. Only collector-produced ngspice records from the current run
are eligible for training exports; synthetic fixtures are for tests only.

## AC decisions

The validator derives gain from the complex transfer at the lowest frequency;
that frequency must be ≤0.11 Hz, reflecting the original 0.1 Hz testbench
measurement. It examines the entire AC magnitude trace, detects every 0 dB
crossing and linearly interpolates **log-frequency** and **unwrapped phase**.

- **No crossover:** no trusted UGBW or PM.
- **One descending crossover:** UGBW trusted if the sweep is adequately
  sampled and the crossing is interior; PM additionally requires
  `feedback_sign_calibrated: true` and the configured phase convention.
- **Two or more crossovers:** `stability_status` is
  `ambiguous_multiple_crossings`; **both** UGBW and PM are null as trusted
  targets. Frequencies and phases are preserved as diagnostics.
- **Touching zero or lying on zero over a plateau:** not a trusted crossover.
- **A positive PM is not equivalent to verified closed-loop stability.**

A `feedback_sign_calibrated` flag in synthetic examples is **only** test data,
not verification of the actual AnalogGym feedback testbench. If the collector
cannot assert phase calibration, it MUST send `false`, and the PM training
mask will remain false. The validator does not independently prove stability.

## Output and training masks

Every output includes:

- `op_valid_v2`, `op.failed_transistors`, `op.unknown_transistors`, and each
  device's overdrive/saturation margin and diagnostics;
- `metrics.gain_db`, `.ugbw_hz`, `.phase_margin_deg`, `.power_w` — each with
  `value`, `trusted`, and `reason`;
- `unity_crossings`, `stability_status`, `policy_sha256`, `execution_status`,
  `dc_convergence`, `inputs_check`, and `provenance`;
- `classifier_eligible`: known OP label plus valid seven-variable inputs;
- `measurement_valid`: all four individual metric quality flags passed;
- `metric_quality_mask`: separate per-metric *diagnostics*, not training masks;
- `metric_training_mask` and `training_targets`: **all four on together**, or
  **all off / null together**, enforcing the agreed strict multi-output model.

`regression_eligible` is true only if **all seven inputs are present, DC
converged, all 24 OP devices pass, and every performance metric is trusted**.
If even one metric is unreliable, `measurement_valid` is false and **none** of
that sample's four labels appears in `training_targets`. The independent
`metric_quality_mask` remains available for diagnostics, not partial training.

We intentionally **removed performance specification thresholds** from the
validator. Optimization targets belong in a separate downstream optimizer;
poor but correctly measured performance should remain eligible.

## Sources

- [AnalogGym amplifier SPICE netlist](https://github.com/CODA-Team/AnalogGym/blob/main/AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3)
- [AnalogGym ACDC testbench](https://github.com/CODA-Team/AnalogGym/blob/main/AnalogGym/Amplifier/amp_spice_testbench/TB_Amplifier_ACDC.cir)
- [ngspice `.save` documentation](https://nmg.gitlab.io/ngspice-manual/analysesandoutputcontrol_batchmode/batchoutput/save_namevector_s_tobesavedinrawfile.html)
