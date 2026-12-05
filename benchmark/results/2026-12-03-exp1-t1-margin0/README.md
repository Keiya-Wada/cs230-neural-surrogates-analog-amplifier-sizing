# Experiment I, T1: the zero-margin fallback (2026-12-03 UTC, post hoc)

**What ran.** The [zero-margin fallback](../../exp1/README.md#amendment-zero-margin-fallback-2026-12-03), committed in `689136b` before the run.
- **Jobs:** the six T1 system jobs that the retry amendment still left unsolved: `hard-t40-05` and `hard-t40-07`, repeats 0–2 ([`plan_v1_margin0.json`](../../exp1/plan_v1_margin0.json)).
- **Rule:** after six rounds in a row without a new candidate at the calibrated margins, up to six more rounds with zero margins.
- **When:** 3 jobs at a time, about 13:10–13:18 UTC. 2 ngspice runs in all; no training; the test split was not read.
- **Status:** post hoc. The pre-registered v1 result ([results](../2026-12-02-exp1-exp2-v1/README.md)) stays primary, and BO got no matching change.

## Result: one of the six is now solved

| Request | Repeat | Zero-margin rounds | Rounds with a candidate | ngspice runs | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| `hard-t40-05` | 0 | 6 | 0 | 0 | declined |
| `hard-t40-05` | 1 | 6 | 0 | 0 | declined |
| `hard-t40-05` | 2 | 2 | 1 (round 7) | 2 | **solved**: its one candidate passed |
| `hard-t40-07` | 0, 1, 2 | 6 each | 0 | 0 | declined |

- **Check:** all six reproduced the retry reruns' rounds 0–5 exactly (same seeds, same optimizer summaries).
- **Search:** in 32 zero-margin rounds of 64 starts each, one start ended at a design the models predict to meet the request.

**The solved design** (`hard-t40-05`, repeat 2, round 7):

| | Specification | Predicted | ngspice |
| --- | --- | ---: | ---: |
| Gain | ≥ 135.32 dB | 136.95 | 137.03 |
| UGBW | ≥ 4.118 MHz | 4.148 | 4.261 |
| Phase margin | ≥ 74.26° | 76.49 | 76.33 |
| Power | ≤ 104.66 µW | 102.61 | 102.39 |
| Area | ≤ 2,097.94 µm² | 2,097.56 (exact) | 2,097.56 |

- **Inputs:** both capacitors at their lower bounds (2.5 and 1.5 pF), Ibias 2.752 µA, R0 7,892 Ω. It lies 0.43 from the nearest training design.
- **The margin mattered:** the calibrated UGBW margin (1.56%) rejects it, because its predicted UGBW of 4.148 MHz is below the tightened 4.182 MHz.

## T1 with the fallback, beside the pre-registered result

The same pre-registered metrics ([`analyze.py`](../../exp1/analyze.py) with `--substitute plan_v1_margin0.json`), with the six jobs replaced by their reruns. BO's rows are unchanged: 57 of 57 for both variants.

| The system | v1 (pre-registered) | With the fallback (post hoc) |
| --- | ---: | ---: |
| Solved, of 57 | 51 | 52 |
| 40% tier | 9 of 15 | 10 of 15 |
| Runs to first success, median (range) | 2 (2–2) | 2 (2–2) |
| Designs simulated, passed | 407, 405 | 408, 406 |
| Runs relative to the system, dataset-initialized BO (median, 95% CI) | 2.0 (1.0–2.0), 51 pairs | 2.0 (1.0–2.0), 52 pairs |
| The same, cold-start BO | 26 (23–32) | 26.5 (24.25–32) |
| Break-even against cold-start BO, unsolved at the budget | about 1,870 requests | about 1,550 |
| Break-even, pairs both solve | about 860 | about 850 |

- **Still declined:** `hard-t40-07` in all three repeats and `hard-t40-05` in two. BO solved both in every repeat.
- **Charging:** the first break-even row charges each declined pair the full 300-run budget, so each new solve lowers it.

## Why the other five still decline

A model-only replay of three zero-margin rounds ([analysis](../../analysis/2026-12-03-bo-designs-under-the-models/README.md#why-the-zero-margin-search-still-misses)) reproduces each round's count and shows:
- **Where the search stops:** at the edge of the trust region, a median of 0.40–0.43 from the nearest training design. BO's passing designs lie 0.50–0.69 away.
- **What it misses:** area. 60–62 of the 61–63 final designs that pass both gates exceed the area limit, by a median of 116–381 µm².
- **The loss there:** the specification terms dominate (median 0.34–2.08), and the trust term is small (median 0.000–0.025).

So for these requests the margin was not the main obstacle: the search rarely reaches the small-area corner where the solutions are. The replay does not show which part of the optimizer holds it back; only a run without the trust penalty, or with an area-seeking objective, would test that.

## Files

| File | What it holds |
| --- | --- |
| [`margin0_T1.json`](margin0_T1.json) | Per rerun: stop, metric inputs, the reproduction check, every round with its margins, and every evaluation (measured and predicted) |
| [`amended_T1/exp1_results.json`](amended_T1/exp1_results.json) | The T1 metrics with the six jobs substituted; the substituted jobs are listed under `substituted_post_hoc` |
| [`amended_T1/exp1_jobs.jsonl`](amended_T1/exp1_jobs.jsonl) | One line per T1 job, with the substitution |
| [`amended_T1/exp1_T1_success_curves.png`](amended_T1/exp1_T1_success_curves.png) | Success-rate curves with the substitution |

**Reproduce** (reads the gitignored run folders; no simulation):

```sh
.venv/Scripts/python -I benchmark/exp1/summarize_retry.py --plan benchmark/exp1/plan_v1_margin0.json \
    --v1-plan benchmark/exp1/plan_v1_retry.json --task T1 --out benchmark/results/2026-12-03-exp1-t1-margin0/margin0_T1.json
.venv/Scripts/python -I benchmark/exp1/analyze.py --plan benchmark/exp1/plan_v1.json --tasks T1 \
    --substitute benchmark/exp1/plan_v1_margin0.json --out benchmark/results/2026-12-03-exp1-t1-margin0/amended_T1
```
