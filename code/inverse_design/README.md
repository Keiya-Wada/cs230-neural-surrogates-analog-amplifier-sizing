# Inverse design with the OP classifier, the AC classifier rev1 and model B

This track holds the core of the closed-loop design workflow: the frozen models' forward inference, the gradient optimizer, and a 30-request design test verified in ngspice. Only designs that pass both classifiers reach the regressor. The code is ported from the `circuit_design_workflow` repository, where this model set is release `v1-cs230-20261130` ([provenance](#provenance)).

**Status (2026-11-30):** the design test was run with ngspice. It solved 30 of 30 requests, and 299 of 300 candidates passed. Every outcome and measurement equals the `circuit_design_workflow` run bit for bit ([evidence](#evidence-2026-11-30)).

## What is here

| File | What it does |
| --- | --- |
| [`inverse_design/models.py`](inverse_design/models.py) | Forward inference: loads `ctorch final` ensembles (SHA-256 checked, `weights_only`), reproduces the training preprocessing in float64 torch, and runs the strict serial chain `OP → AC → regressor`. Differentiable with respect to the physical inputs. |
| [`inverse_design/optimizer.py`](inverse_design/optimizer.py) | Gradient inverse design: multi-start Adam on the ten inputs with frozen weights, three modes (OP recovery, AC recovery, performance), a trust penalty, grid projection and candidate selection. |
| [`inverse_design/verify.py`](inverse_design/verify.py) | ngspice verification with the unchanged generator stages and validator 2.3.0, the AC label rev1 of each simulated variant, and the first-failure checklist. Needs the generator, not torch. |
| [`inverse_design/common.py`](inverse_design/common.py) | Units, design identity, the generator's grid snapping, specifications (with an optional area limit), safety margins and the area proxy (standard library only). |
| [`run_design_test.py`](run_design_test.py) | The design test, in four subcommands (below). |
| [`configs/design_test_v1.json`](configs/design_test_v1.json) | Models, data, design space, optimizer settings, margins, requests and simulator settings. Paths are relative to the repository root. |
| [`specs/development.json`](specs/development.json) | The 30 development requests (byte copy; SHA-256 `5de41839…`). |
| [`tests/test_inverse_design.py`](tests/test_inverse_design.py) | Synthetic unit tests: no data, no ngspice, no training. |

## The models

| Block | File | SHA-256 | Gate threshold |
| --- | --- | --- | --- |
| OP classifier (7 inputs, P(OP valid)) | [`models/track-a-final/op_classifier.pt`](../../models/track-a-final/README.md) | `dc32a6fa…` | 0.5 (project decision 2026-11-08) |
| AC classifier rev1 (10 inputs, P(AC acceptable)) | `experiments/2026-11-29-ac-classifier-rev1-final/classifier_ensemble.pt` | `d9948bf8…` | 0.5 (recipe value, provisional) |
| Regressor model B (gain, UGBW, PM, power) | `experiments/2026-11-27-regressor-b-final/regressor_ensemble.pt` | `bbf4461b…` | – |

Sources: [pooled classifier](../../experiments/2026-11-20-classifier-pooled-10000/README.md), [AC classifier rev1](../../experiments/2026-11-29-ac-classifier-rev1-final/README.md), [model B](../../experiments/2026-11-27-regressor-b-final/README.md). All three files are also packaged, with a standalone `predict.py`, in [`models/track-a-final/`](../../models/track-a-final/README.md).

## How the design test works

For each of the 30 requests, the optimizer proposes up to 10 candidates and ngspice checks each one:

1. **Requests.** Each request relaxes one validation design's measured performance, so at least one real circuit meets it ([datasets](../../experiments/2026-11-29-model-datasets/README.md) and the request file's `provenance`).
2. **Optimizer.** 64 starts from TRAIN designs inside the effective box, 70 warm-up steps on P(OP valid), then 350 Adam steps through the full chain. The optimizer's targets are P(OP valid) ≥ 0.9, P(AC acceptable) ≥ 0.9 and the specifications tightened by the calibrated margins (gain +0.47 dB, UGBW +1.56%, PM +0.71°, power −0.10%). Request *i* uses seed 7 + *i*.
3. **Candidates.** Each start's best state is snapped to the generator grids and re-checked. The distinct designs that still meet the targets are ranked by predicted power, and the top 10 are kept.
4. **ngspice.** One DC run per seven-input design and one AC run per candidate, with the training data's conditions (tt, 25 °C, 1.8 V, VCM 0.30 V, CL 10 pF, 0.1 Hz–1 GHz at 40 points per decade).
5. **Acceptance.** Each candidate gets the first check it fails, in this order, against the **original** specifications:

| Order | Check | Fails as |
| --- | --- | --- |
| 1 | the simulation finished with a usable result (and its AC label was computed) | `inconclusive` |
| 2 | the operating point is valid (policy 2.2.0) | `op_failure` |
| 3 | exactly one 0 dB crossing | `multiple_crossings` |
| 4 | one downward crossing inside the sweep, all four metrics trusted | `other_measurement_failure` |
| 5 | AC rule rev1: GM ≥ 12 dB, PM ≥ 0°, no near-multiple crossing (0.5 dB), no suspect phase, no gain peaking before the crossing | `ac_unacceptable` |
| 6 | gain, UGBW, PM and power meet the request | `specification_failure` |
| – | all passed | `pass` |

The AC rule is the AC classifier's own training label, computed from the simulated sweep the way cs230 built the dataset. A request is **solved** when at least one candidate passes.

## Running it

```sh
# 1. checks (repository .venv; no simulation)
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python code/inverse_design/run_design_test.py check
# 2. propose: predictions only -> runs/inverse-design/<stamp>/candidates.json
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python code/inverse_design/run_design_test.py propose
# 3. verify: launches ngspice (about 600 runs) -> results.json, summary.md next to candidates.json
PYTHONDONTWRITEBYTECODE=1 data/generator/.venv/Scripts/python code/inverse_design/run_design_test.py verify --run runs/inverse-design/<stamp>
# AC label check on the stored train/val simulations (generator .venv; no simulation)
PYTHONDONTWRITEBYTECODE=1 data/generator/.venv/Scripts/python code/inverse_design/run_design_test.py check-labels --limit 0
# unit tests
PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python -m unittest discover -s code/inverse_design/tests -v
```

- **Two environments:** torch is in the repository `.venv`, and the generator is in `data/generator/.venv`. Propose and verify run in different ones and hand over through `candidates.json`. Nothing new is installed.
- **Outputs:** everything goes to the gitignored `runs/inverse-design/`, and no run directory is overwritten. Reports record the configuration hash, the code file hashes, the git commit and whether `code/inverse_design` had uncommitted changes.

## Evidence (2026-11-30)

- **`check`, all passed.** Hashes as recorded. Parity with `circuit_torch.inference.Ensemble` on validation rows: max difference 0 (OP), 1.6e-15 (AC), 1.9e-14 relative (regressor). AC classifier validation metrics as frozen: 49 false accepts, 54 false rejects, BCE equal to 2e-16. Autograd matches finite differences (3.1e-8).
- **`check-labels --limit 0`:** all 29,426 train/val labels of the AC rev1 dataset reproduced from the stored simulations (0 mismatches, gain margin bit-identical).
- **Port parity:** `propose` on the 30 requests was compared with the `circuit_design_workflow` v1 run on the same requests (same models, margins and seeds). See the [result below](#port-parity).
- **Unit tests:** 8 pass (10 since the area port of 2026-12-02).
- **`verify` on those candidates** (`runs/inverse-design/20261130-port-parity/`, 2026-11-30 08:33 UTC): 30 of 30 requests solved; 299 of 300 candidates passed ngspice; the first candidate passed for 29 of 30 requests; the one failure is development-023, gain 124.43 dB against a 124.80 dB minimum. 300 DC + 300 AC runs, 105 s wall with 8 workers (582 s of ngspice process time).
- **Against `circuit_design_workflow`:** all 300 outcomes, measured performances and gain margins are bit-identical to its v1 run.

### Port parity

`propose` on all 30 requests (`runs/inverse-design/20261130-port-parity/candidates.json`) was compared with the `circuit_design_workflow` v1 Experiment 2 run on the same requests, models, margins and seeds:

- **Candidates:** all 300 are the same designs, in the same order.
- **Numbers:** probabilities and predicted performance are bit-identical (largest difference 0.0).
- **Optimizer counts:** the number of starts predicted feasible matches for every request.

`verify` then simulated exactly these circuits and reproduced the workflow's measurements bit for bit (above). `propose` took about 8 s per request on this laptop with one thread, the same as the workflow code timed back to back on two requests. It is slower when other applications load the CPU (21 s per request was measured earlier the same day).

## Limitations

- One topology at TT, 25 °C, 1.8 V; simulator labels only. The AC limits (12 dB, 0.5 dB) are provisional screens, not a stability or PVT guarantee.
- The 30 requests and the validation split were used for development and tuning, so results on them are not final claims. The test split is never read.
- **Area (2026-12-02):** the area proxy of the benchmark (PROTOCOL §6.4: capacitors included, fixed devices excluded) is in `common.area_um2`. A request may set `max_area_um2`, an exact limit with no margin, and the optimizer has the objectives `max_gain` and `min_area`.
  - The design test's requests set no area limit. With none, `propose` on the 30 development requests gives the 2026-11-30 candidates bit for bit (all 300).
  - `circuit_design_workflow`'s own area model, which counts its 256 fixed devices, is not ported.
- The effective bounds (R0 ≥ 1 kΩ from the engineering limits) are copied into the configuration, not re-derived here.

## Provenance

Ported on 2026-11-30 from `circuit_design_workflow` (commit `04268a7` plus the uncommitted release-v1 integration of that day). Source files and their SHA-256 at the time:

| Source | SHA-256 (first 12) | Ported into |
| --- | --- | --- |
| `circuit_design/checkpoints.py` | `72b822f98607` | `models.py` |
| `circuit_design/gradient_engine.py` | `3c956be950e7` | `models.py` (transforms, gating), `optimizer.py` |
| `circuit_design/surrogates.py` | `f8f48dda54ec` | `models.py` (`predict`), `optimizer.py` (`propose`) |
| `circuit_design/domain.py` | `6f1a9ecc7cbe` | `common.py` |
| `circuit_design/spice.py` | `cdf44429fadc` | `verify.py` |
| `circuit_design/ac_label.py` | `f0971815f44b` | `verify.py` |
| `circuit_design/verification.py` | `75d07be1a403` | `verify.py` |

The numerical code (preprocessing, ensemble rule, gating, loss, Adam loop, ranking, grid projection) is copied unchanged apart from names. Not ported: the area model and design-constraint derivation, feedback learning, active learning, Experiments 1 and 3, and the random-search baseline.
