# AnalogGym + ngspice dataset generator — from scratch

**Goal:** produce a brand-new dataset by sampling and simulating the AnalogGym `Leung_NMCNR_Pin_3` amplifier with SKY130 MOSFET models. **No pre-collected training records, labels, measurements, or cached datasets are required or imported.** Each real dataset row must originate from a newly generated design and a corresponding ngspice run.

**Seven generated inputs:** `W1_um`, `L1_um`, `W2_um`, `L2_um`, `W3_um`, `L3_um`, `Ibias_uA`. `W1/L1` simultaneously size `xm8/xm9`, `W2/L2` size `xm10`, `W3/L3` size `xm23`, and `Ibias_uA` sets `CURRENT_0_BIAS`. Fixed transistor sizing outside these groups, topology, compensation, load, model corner, temperature and supply voltage are configured for this experiment.

**Measured outputs:** DC gain (dB), unity-gain bandwidth (Hz), phase margin (degrees), and DC supply power (W).

**Training policy:** classifier gets only known 24-device operating-point labels; one four-output regressor gets only OP-valid samples with *all four* trustworthy measurements. DC solver failures receive an unknown label and are excluded from both. Multiple unity-gain crossings exclude the entire regression row. Bad numerical *performance* is not a measurement failure.

## Status — what works and what needs implementation

The end-to-end generator works (ngspice 44.2, SKY130 `tt`, AnalogGym `0a9d139`).

- **Implemented and tested:** configuration loader, preflight, sampler, netlist builder, ngspice runner, result collector, dataset writer, pipeline/CLI (`tests/test_generator.py`, including live ngspice tests), and the `validator/` module (policy 2.1.0).
- **Examples only:** the JSON files under `examples/` and `validator/examples/` show shapes; they never enter generated datasets.
- **External dependencies not bundled:** AnalogGym checkout, SKY130 PDK/models and ngspice. Point `.env` at them.
- **Compensation stage:** each OP-valid design gets several AC-only variants of C0/C1/R0 (R0 = α/gm23), reusing its DC solution (checked per variant). The regressor has 10 inputs; the classifier keeps 7. Run `python scripts/analyze_compensation.py data/generated/<RUN_ID>` after a run. Pilot results and the open decisions are in `docs/BUILD_CHECKLIST.md`, Phase 7.
- **Conditions and policies:** CL = 10 pF and VCM = 0.30 V (AnalogGym's values for this amplifier, from its design-variables file), 1.8 V, 25 °C, tt. Validator policy **2.3.0**: OP rules 2.2.0 (role-based; policy 2.1.0 labeled 0/100 pilot designs valid) plus measurement policy 2.3.0 (PM in ±180°, phase-response screen). In the final pilot, 56/100 designs are OP-valid, and 30/30 compensated designs reach PM ≥ 45° with some variant. See `docs/BUILD_CHECKLIST.md`, Phase 7.
- **Gain-peaking annotation (2026-11-28):** every validated record with an AC trace carries `gain_peaking` (|A| anywhere > DC gain + 0.5 dB, DC gain = |A| at 0.1 Hz). Regressor rows carry `annotations.gain_peaking`, and `summary.json` counts it. It is an annotation, not a gate. Runs made before this date lack the field. For the 12,800-design pool it was backfilled from the stored traces: no variant peaks (experiment). See `docs/CONTRACTS.md`.
- **Near-multiple-crossing margin (2026-11-28):** the example config now uses validator policy **2.4.0** (2.3.0 + a margin rule) with `validation.near_multiple_crossing: {enabled: true, margin_db: 0.5}`. A single-crossing variant whose |A| turns back within 0.5 dB of 0 dB, or where the sweep cannot rule that out, is excluded from regression; records carry `ac_validation` with the margin and machine-readable `failure_reasons`. The margin is provisional, not a PVT guarantee. A run with a different margin records a different policy hash and does not pool with these. The v1–v5a configs keep policy 2.3.0. For the 12,800-design pool the rule was applied to the stored traces in a new dataset version (experiment).

## Folder layout

```text
analoggym_dataset_generator_from_scratch/
├── README.md
├── .env.example
├── pyproject.toml
├── config/generator.example.yaml        # sampling + simulation + output configuration
├── docs/
│   ├── ARCHITECTURE.md                   # stage-by-stage pipeline
│   ├── CONTRACTS.md                      # inputs and outputs for every module
│   └── BUILD_CHECKLIST.md                # offline implementation plan
├── src/analoggym_generator/
│   ├── config_loader.py                  # YAML + .env interpolation + schema guards
│   ├── preflight.py                      # source/commit/netlist/testbench/policy checks, AC sign calibration
│   ├── sampler.py                        # new 7-D designs (LHS or uniform), IDs, splits
│   ├── spice.py                          # small SPICE text parsers
│   ├── netlist_builder.py                # per-sample DC and AC jobs
│   ├── ngspice_runner.py                 # isolated attempts, final DC/AC status
│   ├── result_collector.py               # normalized 24-device OP, AC trace, power
│   ├── dataset_writer.py                 # audit + classifier + regressor JSONL, summary
│   └── pipeline.py                       # orchestration, manifest
├── scripts/generate_dataset.py           # CLI
├── examples/
│   ├── inputs/design_sample.example.json
│   └── outputs/                           # schema examples, NOT simulation results
├── tests/test_contracts.py, tests/test_generator.py
├── templates/                            # DC/AC testbench templates + calibration amplifier
├── third_party/README.md                 # source checkout instructions
├── data/README.md                        # expected per-run output structure
└── validator/                             # implemented v2.1 Python validator
    ├── config/validator_v2.yaml
    ├── result_validator/
    ├── examples/                          # synthetic fixtures ONLY
    ├── tests/
    └── README.md
```

## 1. Install development environment

Python 3.10+, ngspice, and a compatible SKY130 PDK are needed for real simulation (unit tests do not need ngspice).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ./validator   # the generator depends on it
python -m pip install -e .
python -m pip install pytest
python -m pytest -q                    # ngspice tests skip if .env is not configured
```

## 2. Obtain circuit source and configure ngspice

```bash
git clone https://github.com/CODA-Team/AnalogGym third_party/AnalogGym
cd third_party/AnalogGym
git checkout 0a9d139
cd ../..
cp .env.example .env
```

The checkout SHA is a **source-code reproducibility choice**, not a dataset dependency. Check that the selected revision contains `AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3` and its parameter symbols; if choosing a different revision, update the YAML and validator device manifest only after verifying connectivity. Do not silently combine files from different revisions.

Set `SKY130_PDK_ROOT` (the directory that contains `libs.tech/ngspice`; the AnalogGym `PDK/sky130_pdk.zip` unzipped works), `NGSPICE_BIN` (on Windows, `ngspice_con.exe`) and optionally `ANALOGGYM_ROOT` in `.env`. Then run `python scripts/generate_dataset.py --config config/generator.example.yaml --preflight-only`.

Configure `${SKY130_PDK_ROOT}` and an appropriate corner-specific model library. Verify the AnalogGym ACDC testbench uses **this** amplifier for all required instances. Confirm/record capacitor, load, temperature, VDD and other fixed values from your chosen testbench before generating samples. ngspice's `xm...` SKY130 devices are subcircuits; inspect valid internal probing paths offline. See `third_party/README.md` and `templates/README.md`.

## 3. Configure a fresh experiment

Edit `config/generator.example.yaml`:

- `project.dataset_mode: from_scratch`: sampler is the sole origin of design inputs.
- `sampling`: generate `n_samples` **new** seven-variable designs with your selected seed and experimental bounds. `10000` is a proposed *future generation count*, not an imported record count.
- `circuit_conditions`: VDD = 1.8 V, T = 25°C and fixed experiment settings unless intentionally changed.
- `simulation`: independent final DC `.op` and AC status, logging, timeout and frequency sweep.
- `collection`: correct `xop5` transistor probes, `xop1` complex AC gain trace, and `VVDDdc` source current (or verified equivalents).
- `validation`: `validator/config/validator_v2.yaml` controls OP/measurement rules; **no gain/UGBW/PM/power target thresholds** are used to filter training data.
- `outputs`: create a **new** `data/generated/<RUN_ID>/` for each generation run and refuse accidental appends. Each run has its own inputs, raw results, labels, datasets, manifest and summary.
- `splits`: newly assign train/val/test deterministically *from these generated sample IDs*, once before any filtering. These are not inherited splits.

Geometry bounds, current range and 24-transistor saturation thresholds are experimental and should be verified for SKY130 feasibility. A pilot run is essential to measure how many samples meet the chosen OP policy.

## 4. Implement the blocks in order

```text
Fresh experiment YAML + pinned circuit + PDK
          │
          ▼
(1) Preflight: source, parameters, models, ngspice, 24-device manifest
          │
          ▼
(2) Sampler: NEW 7-D samples → sample IDs → fresh splits
          │
          ▼
(3) Netlist builder: per-sample overrides → DC and AC jobs
          │
          ▼
(4) ngspice runner: execute + store independent DC/AC evidence
          │
          ▼
(5) Result collector: finite SI-valued 24-device OP, complex AC, power
          │
          ▼
(6) Validator v2.1: confirmed DC → 24-device OP → four metric checks
          │
          ▼
(7) Dataset writer: audit + classifier + strict four-output regressor
```

See `docs/ARCHITECTURE.md` and `docs/CONTRACTS.md` for the interactions, and `docs/BUILD_CHECKLIST.md` for concrete acceptance tests.

## 5. Training selection — one policy across all freshly generated runs

| Final DC | 24-device OP | All 4 outputs trustworthy | Classifier row | Regressor row |
|---|---|---|---|---|
| failed / unknown | not evaluated | any | no | no |
| converged | invalid | any | yes, label `0` | no |
| converged | valid | no | yes, label `1` | no |
| converged | valid | yes | yes, label `1` | yes |
| converged | unavailable/inconsistent | any | no | no |

- A converged circuit with low gain, high power, or negative *reliably calculated* PM can still enter regression.
- An AC failure must **not** overwrite an otherwise reliable OP classifier label.
- Multiple zero-dB crossings make UGBW/PM ambiguous: exclude the complete four-output regression example, but retain the audit record and classifier label.
- Save unsuccessful and unknown cases in validated JSONL for troubleshooting. Do not create penalty-valued performance targets or turn DC solver failures into negative labels.

## 6. Try the validator with clearly synthetic examples

```bash
python -m result_validator \
  --config validator/config/validator_v2.yaml \
  --input validator/examples/synthetic_single_crossing.json \
  --output /tmp/single.synthetic.validated.json

python -m result_validator \
  --config validator/config/validator_v2.yaml \
  --input validator/examples/synthetic_multiple_crossings.json \
  --output /tmp/multi.synthetic.validated.json
```

These fixtures **exercise validator logic only**; they are not simulator measurements and must **never** enter the generated training datasets. The collector will later supply real normalized JSON in the shape of `examples/outputs/normalized_record.template.json`.

To verify a real pinned netlist matches the validator manifest, pass:

```bash
python -m result_validator \
  --config validator/config/validator_v2.yaml \
  --netlist third_party/AnalogGym/AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3 \
  --input validator/examples/synthetic_single_crossing.json \
  --output /tmp/netlist-check.synthetic.json
```

Run the generator:

```bash
python scripts/generate_dataset.py --config config/generator.example.yaml --preflight-only   # checks only
python scripts/generate_dataset.py --config config/generator.example.yaml --n-samples 10     # pilot
python scripts/generate_dataset.py --config config/generator.example.yaml                    # n_samples from YAML
```

`--workers N` sets parallel ngspice processes (default: CPU count - 1). With 12 workers a design takes about 0.28 s of wall time, so 10,000 designs take about 47 min. Each design gets one DC process and one AC process, and keeps about 40 kB of raw artifacts (`outputs.keep_raw: failed` prunes those of regression-eligible samples).

How the jobs are built (see `templates/README.md`):

- **DC job:** the AnalogGym "DC ALL TB": `xop5` as a unity-gain buffer, `VVDDdc`, VCM = 0.30 V and CL = 10 pF, AnalogGym's `VCM` and `CLOAD` for this amplifier (`vcm_source` / `cload_source: design_variables`; the testbench's own 0.25*VDD and 500 pF can be selected with `testbench`). It runs `.op` at 25 °C. Node voltages, `i(VVDDdc)` and 9 BSIM4 parameters per device are written with `wrdata`. Every file includes `v(tprobe)`, so a failed `.op` writes nothing.
- **AC job:** the AnalogGym "ADM TB" `xop1`, with `A(jw) = -v(opout)/v(signal_in)`, swept from 0.1 Hz to 1 GHz at 40 points per decade.
- **Sign calibration:** preflight runs the AC bench with an ideal single-pole amplifier and requires the result to match A0/(1+jf/fp). The observed error is 1e-11 degrees. Only a passing calibration sets `feedback_sign_calibrated: true`.
- **Override check:** each sample's simulated W/L of xm8/9/10/23 and the I0 current are read back. A mismatch makes the DC status unknown.
- **Final DC status:** decided from the final-failure markers (`op simulation(s) aborted`, `DC solution failed`) plus the fresh solution files. GMIN/source-stepping warnings are recorded in `recovery_used`. A solution reached only through ngspice's last-resort transient op is DC **unknown** (`accept_transient_op_solution: false`) because it can report success when no DC solution exists.
- **AC skipping:** AC is skipped when DC did not converge.

Avoid putting synthetic fixtures under `data/generated/`.

## 7. Output files and reproducibility

Each new run should create:

```text
data/generated/<RUN_ID>/
├── design_samples.jsonl         # all fresh sampled designs
├── samples/<sample_id>/         # per-sample generated netlists, logs, raw traces
├── normalized/samples.jsonl     # collector results, including failures
├── validated/samples.jsonl      # all validation outcomes and reasons
├── ml/classifier.jsonl          # known 0/1 OP labels
├── ml/regressor.jsonl           # OP=1 + all 4 metrics trusted (one row per compensation variant: 10 inputs)
├── compensation/                # variants, normalized and validated records of the C0/C1/R0 stage
├── run_manifest.json            # configuration, git/PDK/ngspice/policy hashes
└── summary.json                 # DC/OP/measurement yield and exclusions
```

Use JSONL (one record per line), explicit units, deterministic random seed, immutable `run_id`, distinct sample/attempt IDs, atomic writes and hashes. Dataset writer must refuse to read training files or synthetic fixtures as generator inputs. It should also reject nonempty run directories unless a separately implemented, identity-checked resume workflow is explicitly enabled.

## References

- [AnalogGym repository](https://github.com/CODA-Team/AnalogGym)
- [Circuit netlist](https://github.com/CODA-Team/AnalogGym/blob/main/AnalogGym/Amplifier/spice_netlist/Leung_NMCNR_Pin_3)
- [Design variables](https://github.com/CODA-Team/AnalogGym/blob/main/AnalogGym/Amplifier/design_variables/Leung_NMCNR_Pin_3)
- `validator/README.md` — normalized input contract, physics checks and known limitations.
