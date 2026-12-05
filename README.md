# GradSize

**Using Deep Learning for Analog Circuit Design Optimization**

This repository contains the code for our Stanford CS230 final project (see [Citation](#citation)). We train neural surrogates that predict an analog amplifier's gain, unity-gain bandwidth (UGBW), phase margin (PM) and power from its sizing, and use them in two settings. Every reported design result is checked with SPICE simulation.

**Track A: one fixed amplifier.** The circuit is the three-stage Leung NMCNR op-amp from [AnalogGym](https://github.com/CODA-Team/AnalogGym), simulated with ngspice and the SkyWater SKY130 models (typical corner, 25 °C, 1.8 V, 10 pF load). A design is a setting of 10 values: three transistor widths and lengths, the bias current, two compensation capacitors and a resistor. A three-stage surrogate predicts each design in turn:

1. an operating-point (OP) classifier: is every transistor biased in its intended region?
2. an AC classifier: is the frequency response acceptable?
3. a regressor: the four metrics.

With the weights frozen, gradient descent moves the ten inputs until the surrogate predicts that a request is met, as in adversarial attacks, and the best candidates are verified in ngspice. We call this system **GradSize** (`code/inverse_design/`). The benchmark in `benchmark/` compares this with Bayesian optimization (BO) that simulates every candidate, on pre-registered hard requests.

**Track B: topology as input.** We give the circuit's topology to the model and test whether it predicts amplifiers it has never seen, on 16 SKY130 transistor-level topologies and on Ckt-Bench-101 (4,541 behavioral op-amp topologies).

## Requirements

You need Python 3.10+ (training was verified on 3.13), ngspice 42 or newer, the SKY130 PDK, and an AnalogGym checkout.

- **ngspice:** use version 42 or later. AnalogGym warns that ngspice 41, the Conda default, gives wrong results in some DC sweeps. We used ngspice 44.2 (generator, inverse design) and 47 (baselines). The [`hpretl/iic-osic-tools`](https://github.com/iic-jku/IIC-OSIC-TOOLS) Docker image ships a working ngspice and SKY130.
- **AnalogGym and SKY130:** these are not bundled. Clone them, then point the generator at them in `data/generator/.env` (copy `.env.example`).

There are two Python environments. Model code needs PyTorch, and the generator does not:

```sh
# models, training, inverse-design proposals
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r code/circuit_torch/requirements.txt

# dataset generator and SPICE verification
cd data/generator && python -m venv .venv && source .venv/bin/activate
pip install -e ./validator   # install the validator first
pip install -e .
```

The BO baselines also need BoTorch: `pip install -r benchmark/requirements.txt` in the model environment. The sub-READMEs were written on Windows and show `.venv/Scripts/python`; on macOS and Linux use `.venv/bin/python`.

## Data

Generate a dataset with the generator (this runs ngspice):

```sh
cd data/generator
python scripts/generate_dataset.py --config config/nmcnr_v2_5000.yaml
```

The final models were trained on pooled runs v2, v3, v4 and v5a, which have a fixed train/validation/test split by design. The generated datasets are not included because of their size. The generator configs in `data/generator/config/` and their seeds reproduce them, and `experiments/2026-11-29-model-datasets/` shows how the final training sets were built from them.

## Training

All models are trained with the PyTorch training system in `code/circuit_torch/`:

```sh
python code/circuit_torch/ctorch.py --config code/circuit_torch/configs/<config>.json final --task classifier
python code/circuit_torch/ctorch.py --config code/circuit_torch/configs/<config>.json final --task regressor
```

The trained models are included (see [Pre-trained models](#pre-trained-models)), so retraining is optional. Each model's folder records its config, recipe and seeds:

| Model | Recipe and commands |
| --- | --- |
| OP classifier | `experiments/2026-11-20-classifier-pooled-10000/` (config `nmcnr_v2v3_10000.json`) |
| AC classifier rev1 | `experiments/2026-11-29-ac-classifier-rev1-final/` |
| Regressor model B | `experiments/2026-11-27-regressor-b-final/` (recipe in `regressor_selection.json`) |

## Evaluation

Most evaluation scripts read the generated training tables under `data/generated/`, which are not included (see [Data](#data)); regenerate them first. The models alone run without them through `models/track-a-final/predict.py`.

**Inverse design** (30 development requests, about 600 ngspice runs). See `code/inverse_design/README.md`.

```sh
python code/inverse_design/run_design_test.py check
python code/inverse_design/run_design_test.py propose
data/generator/.venv/bin/python code/inverse_design/run_design_test.py verify --run runs/inverse-design/<stamp>
```

**Benchmark against BO** (Experiment I: 19 hard requests × 3 repeats, budget 300 runs; Experiment II: UGBW–power front at eight power caps). The protocol is `benchmark/PROTOCOL.md`; the run commands are in `benchmark/exp1/README.md` and `benchmark/exp2/README.md`.

**Model test splits.** Each frozen model has a one-time test script next to it (`evaluate_test_thresholds.py` for the pooled OP classifier, `evaluate_test.py` for the AC classifier and model B). The scripts refuse to run again once their results exist; the recorded results are in each folder's `test_metrics.json`.

## Pre-trained models

| Model | File | SHA-256 |
| --- | --- | --- |
| OP classifier | `models/track-a-final/op_classifier.pt` | `dc32a6fa…` |
| AC classifier rev1 | `models/track-a-final/ac_classifier.pt` | `d9948bf8…` |
| Regressor model B | `models/track-a-final/regressor.pt` | `bbf4461b…` |

The model files are small (under 1 MB each) and live in git. [`models/track-a-final/`](models/track-a-final/README.md) has the three models with a manifest and a standalone `predict.py` that needs only PyTorch. The AC classifier and the regressor are also in their experiment folders (same bytes), where `code/inverse_design` loads them.

```sh
python models/track-a-final/test_predict.py
python models/track-a-final/predict.py --input models/track-a-final/example_inputs.csv --output predictions.csv
```

## Results

| Experiment | Result | Source |
| --- | --- | --- |
| Surrogate accuracy (test split, read once) | OP classifier: 7 errors on 1,500 designs (99.5%). AC classifier: 73 errors on 5,160 variants (98.6%). Regressor 99th-percentile error: gain 0.50 dB, UGBW 2.90%, PM 2.19°, power 0.16% | `models/track-a-final/README.md` |
| Development requests (30, used during development, not held out) | All 30 solved; the first candidate passed for 29 (62 simulation runs in all) | `code/inverse_design/README.md` |
| Experiment I: first SPICE-verified design for 19 hard requests × 3 repeats (budget 300 runs) | Solved of 57 (median runs to first pass, total runs): **GradSize 51 (2, 102)**, BO from stored data 57 (4, 230), BO cold start 57 (58, 3,349). A post hoc zero-margin fallback raises GradSize to 52 | `benchmark/results/2026-12-02-exp1-exp2-v1/` |
| Experiment II: UGBW–power front, eight power caps (60–210 µW) | 155 of 240 candidates passed SPICE; hypervolume of the stored front +18.0%; best verified UGBW 2.1–2.9× the stored best at 60–145 µW, 1.07× at 210 µW | `benchmark/results/2026-12-02-exp1-exp2-v1/` |
| Data coverage | Adding designs at two weak sizing edges cut regressor validation MSE by 37% (1.01×10⁻³ → 6.39×10⁻⁴) | `experiments/2026-11-24-regressor-targeted-edges-3seed/` |
| Unseen-topology prediction (16 SKY130 topologies; Ckt-Bench-101, 4,541 topologies) | SKY130: 0 of 12 topology-aware model–target pairs meet the success rule; the GNN (M4) has the lowest unseen-topology gain MAE, 14.0 dB vs 22.5 dB for the training median (p = 0.01), and 6.8 dB on seen topologies. Ckt-Bench-101: 7 of 9 pairs pass; M4 lowers gain error 0.678 → 0.095, PM 0.980 → 0.619 and bandwidth 0.708 → 0.260 (benchmark units) | `experiments/2026-11-29-multi-topology-sizing/`, `experiments/2026-11-30-cktbench101/` |

**Earlier studies, not in the final report.** Before the three-stage surrogate, a smaller two-stage surrogate (OP classifier and regressor trained on 5,000 designs) was inverted the same way and compared with random search, the cross-entropy method (CEM) and BO on 7 targets × 10 seeds with a 128-run budget. Solved of 70 (median runs to first pass): pretrained surrogate 60 (6.5), BO 60 (31.5), surrogate from scratch 54 (43), CEM 50 (49), random 33 (>128). Its random and CEM arms reuse a SPICE-only baseline (CEM 15/21 solved, random 9/21 on 7 targets × 3 seeds). These are in `experiments/2026-12-02-surrogate-inverse-search/` and `experiments/2026-11-12-spice-baseline/`, with their models in the two `2026-11-08` folders.

## Repository layout

```
data/generator/          AnalogGym NMCNR dataset generator and result validator (ngspice)
code/circuit_torch/      PyTorch training system for the classifiers and regressor
models/track-a-final/    the three frozen Track A models, predict.py and a self-test
code/inverse_design/     gradient inverse design through the frozen models, ngspice verification
benchmark/               inverse design vs BO: protocol, request sets, Experiments I and II, results
experiments/
  2026-11-20-classifier-pooled-10000/    OP classifier: training data study, test at four thresholds
  2026-11-29-ac-classifier-rev1-final/   AC classifier rev1: frozen ensemble, test at four thresholds
  2026-11-27-regressor-b-final/          regressor model B: frozen ensemble and one-time test evaluation
  2026-11-24-regressor-targeted-edges-3seed/ data-coverage study: adding targeted designs at two weak sizing edges
  2026-11-29-model-datasets/             how the final training datasets were built
  2026-11-27-topology-stock-pilot/       16 topologies at stock sizing (exploratory pilot)
  2026-11-29-multi-topology-sizing/      16 SKY130 topologies with varied sizing
  2026-11-30-cktbench101/                thousands of topologies (Ckt-Bench-101)
  2026-12-02-surrogate-inverse-search/   earlier study: two-stage surrogate vs random, CEM and BO
  2026-11-12-spice-baseline/             earlier study: random search and CEM with SPICE only
  2026-11-08-classifier-hidden-width/    earlier study: OP classifier on 5,000 designs
  2026-11-08-regressor-baseline-v2-5000/ earlier study: regressor on 5,000 designs
licenses/                third-party license texts
```

Each experiment folder has a README with its question, protocol, commands and results. The `freeze_ensemble.py` scripts document how each final model was selected. Rerunning them needs the original training runs, which are not included. The frozen ensembles and their manifests are.

## Citation

Jason Su, Huan Lu, Keiya Wada. *GradSize: Using Deep Learning for Analog Circuit Design Optimization.* Stanford CS230 final project, 2026.

```bibtex
@misc{su2026gradsize,
  title  = {{GradSize}: Using Deep Learning for Analog Circuit Design Optimization},
  author = {Su, Jason and Lu, Huan and Wada, Keiya},
  year   = {2026},
  note   = {Stanford CS230 final project}
}
```

## License

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). It builds on AnalogGym (BSD 3-Clause) and the SkyWater SKY130 PDK (Apache 2.0). See [NOTICE](NOTICE) and [licenses/](licenses/).

## Acknowledgments

We thank our project mentor Bassem Akoush for his guidance, Markus Leibl (Technical University of Munich) for feedback on how to frame the problem, and Yash Suvidh Kankariya (CS230 course staff) for suggesting reinforcement learning during project office hours.

This work builds on [AnalogGym](https://github.com/CODA-Team/AnalogGym) by CODA-Team, the [SkyWater SKY130 PDK](https://github.com/google/skywater-pdk), [ngspice](https://ngspice.sourceforge.io/), and the Stanford CS230 course staff.
