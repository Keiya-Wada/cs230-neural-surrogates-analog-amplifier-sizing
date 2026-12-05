# Surrogate-guided inverse search vs SPICE-only search and BO (2026-12-02)

How many charged SPICE simulations does a search guided by a trained neural surrogate need to reach a target,
compared with random search, CEM and constrained Bayesian optimization, under the same budget and success rule?
The design was fixed in [PROTOCOL.md](PROTOCOL.md) before any run (BO: Amendment A1, before any BO run). It was
added after the November plan.

## Result (7 targets × 10 seeds, budget 128, batches of 16)
| Arm | Solved / 70 | Median evals to first pass | Mean (unsolved = 129) |
|---|---|---|---|
| Random | 33 | >128 | 83.5 |
| CEM | 50 | 49 | 65.6 |
| BO (BoTorch, qLogNEI, cold start) | 60 | 31.5 | 41.1 |
| Inverse, scratch | 54 | 43 | 55.5 |
| **Inverse, pretrained** | **60** | **6.5** | **24.5** |

- **Pretrained vs CEM (primary):** Fisher p = 0.063 on solved counts; stratified permutation p < 0.001 on mean cost.
- **Pretrained vs BO (A1):** Fisher p = 1; mean cost difference −16.6, p < 0.001.
- **Scratch vs BO:** BO is better (+14.3, p < 0.001).
- **High gain:** no arm meets 145 dB; the best design reaches 141.3 dB.
- **Reproduction:** random and CEM seeds 0–2 match the committed SPICE baseline in 42 of 42 runs, locally and on AWS.

Full per-target tables and statistics: [results/](results/) (`results_summary.csv`, `stats.json`, `tables.tex`,
`numbers.tex`, `figures/search_cost.pdf`).

## Reproduce
```bash
cd data/generator
PYTHONPATH=src:validator OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES \
  ../../experiments/2026-12-02-surrogate-inverse-search/.venv/bin/python \
  ../../experiments/2026-12-02-surrogate-inverse-search/search.py \
  ../../experiments/2026-12-02-surrogate-inverse-search/runs/full_01
# BO arm: add --arms bo and write to runs/bo_01
cd ../../experiments/2026-12-02-surrogate-inverse-search
.venv/bin/python analyze.py runs/full_01 runs/bo_01
```
Requirements: ngspice 44.2, AnalogGym at `0a9d139` with its SKY130 PDK (`data/generator/.env`), and Python 3.11
with torch 2.15.0, BoTorch 0.18.1 and GPyTorch 1.15.2. On a Linux build with OpenMP, set `num_threads=1` in ngspice's
`spinit` (see PROTOCOL.md, "AWS threading change").

## Execution notes
- `runs/` is gitignored (about 1 GB of per-evaluation SPICE files). The `runs.jsonl` files are the result rows.
- 243 of the 280 four-arm runs ran on the laptop. The remaining 37 High-gain runs and all 70 BO runs ran on an AWS
  c7i.16xlarge. The logs are `runs-*.log` and `repro_aws.log`.
- The AWS wall times are not comparable with the laptop's, so only simulation counts are compared.
