# Track A final models (frozen)

This folder holds the three frozen models behind the inverse-design system in [`code/inverse_design/`](../../code/inverse_design/README.md), ready to use. They run in this order:

1. **OP classifier:** the probability that a sizing has a valid DC operating point. It takes the first 7 inputs.
2. **AC classifier rev1:** the probability that the frequency response is acceptable. It takes 10 inputs and runs only on designs that pass step 1.
3. **Regressor model B:** gain, unity-gain bandwidth (UGBW), phase margin and power. It takes 10 inputs and runs only on designs that pass steps 1 and 2.

The `.pt` files are byte copies of the frozen models. Their SHA-256 hashes are in [`manifest.json`](manifest.json), and nothing was retrained.

## Quick start

From the repository root, in a Python environment with PyTorch. Tested with Python 3.13.14 and torch 2.15.0+cpu; on Windows, use `.venv/Scripts/python` from this repository.

```sh
python models/track-a-final/test_predict.py
python models/track-a-final/predict.py --input models/track-a-final/example_inputs.csv --output predictions.csv
```

- **Input CSV:** the columns `W1_um,L1_um,W2_um,L2_um,W3_um,L3_um,Ibias_uA,C0_pF,C1_pF,R0_ohm`, in physical units (see [Inputs](#inputs)). An optional `design_id` column is kept, and other columns are ignored.
- **Output CSV:** each input row, followed by:
  - `p_op` and `p_ac`;
  - `op_pass` and `ac_pass`;
  - `gain_db`, `ugbw_hz`, `phase_margin_deg` and `power_uw`, filled only when both classifiers pass;
  - `outside_train_range`, which names any input outside the training data.
- **Overwriting:** `predict.py` refuses to overwrite an existing output file.
- **Thresholds:** `--op-threshold 0.9 --ac-threshold 0.9` gives stricter gates (see [Thresholds](#thresholds)).

From Python, `raw` gives gradients with respect to the inputs:

```python
import sys; sys.path.insert(0, 'models/track-a-final')
import torch
from predict import load_models
models = load_models()                       # checks each file's SHA-256 against manifest.json
x = torch.tensor([[7.55, 5.53, 1.41, 6.14, 2.6, 3.255, 5.356, 5.0, 3.0, 10000.0]], dtype=torch.float64,
                 requires_grad=True)
p_op, p_ac, y = models.raw(x)                # ungated; y = gain dB, UGBW Hz, PM deg, power uW
y[0, 3].backward()                           # x.grad = d(power)/d(inputs)
rows = models.predict(x.detach())            # gated, one dict per design
```

`predict.py` needs only torch and the standard library. `torch.load(weights_only=True)` reads tensors and plain values only, so no pickled code runs. The full gradient-based inverse design with ngspice checks is in [`code/inverse_design/`](../../code/inverse_design/README.md).

## Files

| File | What it is |
|---|---|
| `op_classifier.pt` | OP classifier: 7 → 32 → 32 → 1, ReLU, L2 α 0.1, 3 seeds (17/29/43); mean of the three probabilities |
| `ac_classifier.pt` | AC classifier rev1: 10 → 32 → 32 → 1, ReLU, L2 α 0.01, 3 seeds; mean of the three probabilities |
| `regressor.pt` | Regressor model B: 10 → 64 → 64 → 64 → 4, tanh, L2 α 1e-4, 3 seeds; mean of the standardized outputs |
| [`manifest.json`](manifest.json) | Hashes, sizes, layers, inputs and outputs, the training range of each input, and the source of each file |
| [`predict.py`](predict.py) | Command line and Python interface |
| [`test_predict.py`](test_predict.py) | Self-test: hashes, the example outputs, the gating rule, gradients, input checks and the command line |
| [`example_inputs.csv`](example_inputs.csv) | Eight training designs (details below) |
| [`example_expected_raw.csv`](example_expected_raw.csv) | Ungated outputs on the examples, from the training code's own inference ([`circuit_torch.inference.Ensemble`](../../code/circuit_torch/circuit_torch/inference.py)) run on the original files |

**Examples:** all eight are training designs.
- In simulation, `ex1`–`ex4` are AC-acceptable, `ex5`–`ex6` are AC-rejected and `ex7`–`ex8` are OP-invalid.
- `ex7` and `ex8` use the AnalogGym reference compensation (5 pF, 3 pF, 10 kΩ), because the OP classifier reads only the first seven inputs.
- At threshold 0.5, `ex1`–`ex4` get performance predictions. At 0.9, `ex1` (p_op 0.65) is rejected.

**What the inputs go through:** each input is converted to log10 and then standardized with the training mean and std. Classifier outputs are probabilities. Regressor outputs are converted back to physical units; UGBW and power were trained in log10. `predict.py` reproduces the training code's outputs to within a relative 1e-9 (`test_predict.py`) and agrees with the inverse-design loader (`code/inverse_design/inverse_design/models.py`) to 4e-16.

## Inputs

All inputs are for one amplifier, the Leung NMCNR from AnalogGym. Fixed conditions: SKY130 tt corner, 25 °C, 1.8 V supply, 0.30 V common mode and a 10 pF load (the simulator note in [`design_test_v1.json`](../../code/inverse_design/configs/design_test_v1.json)).

| Input | Unit | Range of the training data |
|---|---|---|
| `W1_um`, `W2_um`, `W3_um` (transistor widths) | µm | 0.42–8 |
| `L1_um`, `L2_um`, `L3_um` (transistor lengths) | µm | 0.18–8 |
| `Ibias_uA` (bias current) | µA | 1.5–6 |
| `C0_pF`, `C1_pF` (compensation capacitors) | pF | 2.5–10 and 1.5–6 |
| `R0_ohm` (compensation resistor) | Ω | 234–46,711 for the regressor (the AC classifier saw up to 55,707) |

The exact minimum and maximum per model are in `manifest.json` (`train_input_range`, train rows only). Any input outside them means the models are extrapolating, so `predict.py` lists it in `outside_train_range`.

## Thresholds

Both classifiers store a threshold of 0.5, and a design passes when p ≥ threshold. A higher threshold lets fewer bad designs through but rejects more good ones (see the table below). The report's inverse design requires both probabilities to be at least 0.9 (`min_op_probability` and `min_ac_probability` in [`design_test_v1.json`](../../code/inverse_design/configs/design_test_v1.json)).

## How good they are (test split, evaluated once per model)

**Classifiers.** Each model's test split was evaluated once, at thresholds fixed before the run. Precision is the share of accepted designs that really are valid.

| Model | Test set | Threshold | Precision | False accepts | False rejects | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| OP classifier | 1,500 designs | 0.5 | 99.55% | 4 | 3 | 99.53% |
| | | 0.9 | 100.00% | 0 | 65 | 95.67% |
| AC classifier rev1 | 5,160 variants | 0.5 | 98.75% | 32 | 41 | 98.59% |
| | | 0.9 | 99.92% | 2 | 161 | 96.84% |

Sources:
- OP: [`test_metrics.json`](../../experiments/2026-11-20-classifier-pooled-10000/test_metrics.json) and its [README](../../experiments/2026-11-20-classifier-pooled-10000/README.md).
- AC: [`test_metrics.json`](../../experiments/2026-11-29-ac-classifier-rev1-final/test_metrics.json) and its [README](../../experiments/2026-11-29-ac-classifier-rev1-final/README.md).
- Thresholds 0.3 and 0.7 are in the same files.

**Regressor model B.** It was tested once, on 5,057 test rows: OP-valid designs that passed the measurement gate. This measures the regressor alone, not the full chain. Source: [`test_metrics.json`](../../experiments/2026-11-27-regressor-b-final/test_metrics.json) and its [README](../../experiments/2026-11-27-regressor-b-final/README.md).

| Output | Median error | 99th-percentile error | Largest error |
|---|---:|---:|---:|
| Gain | 0.05 dB | 0.50 dB | 1.18 dB |
| UGBW | 0.22% | 2.90% | 32.1% |
| Phase margin | 0.13° | 2.19° | 33.5° |
| Power | 0.02% | 0.16% | 0.45% |

**Do not reuse the test splits** to choose thresholds or to compare new models: use validation.

## Limits

- **These are simulator results** (ngspice, one corner, one temperature), not hardware, PVT or yield checks. A design that passes both classifiers still needs an ngspice check, as the inverse design does.
- **The later stages saw only designs that passed the earlier ones.** The AC classifier and the regressor were trained on OP-valid designs only. Their outputs from `raw()` for designs the OP classifier rejects are extrapolation.
- **Rare large errors exist.** On test, the largest errors were 32% in UGBW and 33.5° in phase margin.
- **Single topology.** These models cover one amplifier with ten sizing inputs.

## Where the files came from

| File | SHA-256 (first 16) | Frozen file (gitignored) | Tracked copy before this folder | Experiment |
|---|---|---|---|---|
| `op_classifier.pt` | `dc32a6fad924b6be` | `runs/nmcnr-v2v3-10000-torch/final/classifier_ensemble.pt` (trained 2026-11-20) | none; this is the first | [pooled classifier](../../experiments/2026-11-20-classifier-pooled-10000/README.md) |
| `ac_classifier.pt` | `d9948bf84afc19e5` | `runs/acq-v2v3v4e5a-12800-nmc0p5-gm12-rev1-trainval-torch/final/classifier_ensemble.pt` (frozen 2026-11-30) | `experiments/2026-11-29-ac-classifier-rev1-final/classifier_ensemble.pt` | [AC classifier rev1](../../experiments/2026-11-29-ac-classifier-rev1-final/README.md) |
| `regressor.pt` | `bbf4461bb7195a86` | `runs/nmcnr-v2v3v4e5a-12800-trainval-torch/final/regressor_ensemble.pt` (frozen 2026-11-27) | `experiments/2026-11-27-regressor-b-final/regressor_ensemble.pt` | [model B](../../experiments/2026-11-27-regressor-b-final/README.md) |

The labels are defined in [`experiments/2026-11-29-model-datasets/`](../../experiments/2026-11-29-model-datasets/README.md):
- OP: `op_label`.
- AC: `ac_acceptable`. A design is rejected for phase margin < 0, gain margin < 12 dB, (near) multiple unity-gain crossings, a suspect phase response, or gain peaking before the first crossing.

The inverse-design config ([`design_test_v1.json`](../../code/inverse_design/configs/design_test_v1.json)) reads the OP classifier from this folder. The AC classifier and the regressor still load from their experiment folders, which hold the same bytes. The dated experiment scripts still name the original paths, because they are records of those runs. To point another script here, change its path: the SHA-256 is the same, so its hash check still passes.
