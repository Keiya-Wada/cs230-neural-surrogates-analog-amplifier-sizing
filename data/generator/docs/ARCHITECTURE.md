# Architecture — newly generated designs only

## Modules and message flow

```text
[Generator configuration]   [Pinned AnalogGym source]   [SKY130 PDK]   [ngspice]
            └---------------------─---------------------─-------------┘
                                  |
                           (1) PREFLIGHT
                           Verify paths, 7 symbols, 24 devices,
                           testbench instances and chosen environment
                                  |
                           (2) SAMPLER
                           Create n NEW 7-D input vectors
                           + deterministic IDs/split per run
                                  |
                           (3) NETLIST BUILDER
                           Fixed circuit + 7 overrides
                           -> isolated DC / AC jobs per sample
                                  |
                           (4) NGSPICE RUNNER
                           Return codes, runtime, final .op evidence,
                           AC status, raw outputs and retry metadata
                                  |
                           (5) RESULT COLLECTOR
                           Normalize 24 MOS OPs, complex AC transfer,
                           signed DC supply current and provenance
                                  |
                           (6) VALIDATOR v2.1 [IMPLEMENTED]
                           DC gate -> 24-device OP label -> 4-metric quality
                                  |
                           (7) DATASET WRITER
                           - All validated JSONL (include failures)
                           - Classifier JSONL (OP label known 0/1)
                           - Regressor JSONL (OP=1 AND all 4 metrics trusted)
                           - Per-run manifest + diagnostic summary
```

The sampler produces **every design input**. No stage takes a pre-collected measurement table as input. The ngspice runner creates the measurements; the validator creates labels and trust flags; the writer selects training rows. Never recycle synthetic examples as real records.

## Stage contracts and ownership

| Stage | Consumes | Produces | Does *not* do |
|---|---|---|---|
| Preflight | source, PDK, config, policy | verified resolved experiment | supply labels |
| Sampler | seven ranges, method, seed | new 7-D design IDs and split | reuse records |
| Netlist builder | sampled design + circuit template | DC/AC jobs and hashes | decide validity |
| Runner | simulation jobs | per-analysis final status + raw traces | declare OP label |
| Collector | raw simulator outputs | normalized JSON and evidence | invent VDSAT or missing metrics |
| Validator | normalized JSON + policy | DC gate, 24-device label, trusted metrics | optimize performance targets |
| Writer | validated records + fresh split assignment | audit / classifier / regressor JSONL | recompute physical rules |

## Decision rules

### DC convergence gate

Trust the *final* `.op` solution, not intermediate GMIN/source-stepping warnings. Confirm `simulation.dc.converged`, `solution_present`, and final process status from fresh run-specific evidence. Failed, absent, contradictory or unconfirmed DC solution -> `op_valid_v2 = null`, neither model. Successful DC + failed AC can still train classifier.

### Operating-point gate

For **all 24** transistors (`xm0`...`xm23`), verify required finite OP data, consistent shared nodes, correct instance/temperature, current/overdrive/saturation margins. The all-on/saturation rule is an *experimental design definition*: it is not guaranteed that every intentionally functioning SKY130 circuit should pass it. Test with actual simulated samples and version any threshold changes.

### Measurement-quality gate

For an OP-valid design, trust gain, UGBW, PM, and power *only* when defined and numerically sound. Multiple unity-gain crossings exclude UGBW/PM and therefore exclude the **entire four-target regression row**. Poor performance, including reliably measured negative PM or large power, is not grounds for removal.

### Performance targets are not training filters

Target thresholds such as `gain >= 60 dB` or `power <= X W` are *not* used here. Such constraints belong in a later circuit optimizer.

## Train/validation/test assignment

Generate a new split assignment deterministically from the **newly sampled ID + run seed**, before validation/filtering. Preserve that assignment when a sample moves into classifier or regression exports. This prevents the same sample from leaking into multiple splits across model tasks. Do not use an external split file.

## Fresh-run identity and error handling

- One immutable run namespace: `data/generated/<RUN_ID>/`; never append to a different experiment's files.
- Every design gets a stable `sample_id`. Every retry gets an `attempt_id` and isolated artifacts.
- Store config hash, source checkout hash, model/corner ID, ngspice version, validator policy version/hash, sweep spec and timings.
- Raw artifacts and failed samples remain available for audit and retries; they never get fictitious regression targets.
- Always record counts: requested/sampled, DC converged/failed/unknown, OP valid/invalid/unknown, fully trusted measurements, classifier/regressor yield, multi-crossing rejections.
- Use a pilot of newly generated samples to calibrate probes and assess label yield before scaling sample count.
