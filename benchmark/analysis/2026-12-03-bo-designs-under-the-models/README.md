# BO's passing designs under the system's models (2026-12-03 UTC)

**Purpose.** The system declined `hard-t40-05` and `hard-t40-07` in T1, and BO solved both in every repeat. Why could BO find designs there, and are they inside the allowed range? This read-only check asks what the system's frozen models say about BO's passing designs on those two requests, at the calibrated safety margins scaled by s (1 = v1, 0 = no margin).

**Run.** [`predict_bo_designs.py`](predict_bo_designs.py); its full output is in [`output.txt`](output.txt).

```sh
.venv/Scripts/python -I benchmark/analysis/2026-12-03-bo-designs-under-the-models/predict_bo_designs.py .
```

- **Not run:** no simulation and no training; model inference only. The test split is not read.
- **Inputs:** the [system config](../../../code/inverse_design/configs/design_test_v1.json), the [hard request set](../../requests/hard_v1.json), and the first passing design of each of BO's 6 T1 jobs per request, from the gitignored `runs/benchmark/exp1_v1/` (local only; each file's SHA-256 prefix is in the output).
- **Accepted** means what the system's optimizer requires of a candidate: p_op and p_ac ≥ 0.9, and the predicted performance meets the margin-tightened specifications. The area is exact.

## Results

BO's passing designs the models would accept, of 6 per request:

| Request | s = 1 (v1) | 0.75 | 0.5 | 0.25 | 0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hard-t40-05` | 3 | 4 | 4 | 4 | 4 |
| `hard-t40-07` | 0 | 0 | 0 | 2 | 2 |

- **Gates:** all 12 designs pass both probability targets.
- **`hard-t40-07`:** the models predict the gain of all six designs 0.24–0.67 dB lower than ngspice measures. In ngspice the designs clear the gain spec by only 0.05–0.59 dB, so at the calibrated gain margin (0.47 dB) none is predicted to meet the tightened spec.
- **`hard-t40-05`:** the models accept 3 designs even at the calibrated margins. That the system's T1 search found none of them is a search outcome, not a model rejection.
- **Where they sit:** all 12 have both capacitors at their lower bounds (2.5 and 1.5 pF), and the six for `hard-t40-07` also have Ibias at its lower bound (1.5 µA).
  - The area limits, 2,098 and 2,076 µm², are within about 90 and 70 µm² of the box minimum, 2,006.83 µm² ([Experiment I](../../exp1/README.md#deviation-during-the-run-2026-12-02)).
  - The power limit of `hard-t40-07`, 56.0 µW, is the request set's power floor: 55.80 µW is the minimum in the box, at Ibias = 1.5 µA ([PROTOCOL §6.3](../../PROTOCOL.md#63-task-difficulty-and-request-sets)).
- **Distance from the training data:** 0.50–0.69 in the optimizer's design coordinates, beyond the trust radius of 0.40 where the optimizer's trust penalty starts.

**Inside the allowed range?** Yes. [`check_box.py`](check_box.py) checks every design simulated in execution v1 (Experiments I and II, every method, the retry reruns, and killed or interrupted folders); its output is in [`box_output.txt`](box_output.txt).
- All 5,482 evaluation records are inside the design box of the system config and on the generator's grids.
- BO searches the same box and snaps each candidate to the same grids before it is simulated.

**Use.** The [zero-margin fallback](../../exp1/README.md#amendment-zero-margin-fallback-2026-12-03) was proposed after this check. Its margin, zero, is the end point, not a value read off the table above. That table shows that half the margins would admit none of BO's designs for `hard-t40-07`. Whether the system's search reaches such designs, beyond its trust radius, is what the reruns test.

## Why the zero-margin search still misses

Added after the [fallback's reruns](../../results/2026-12-03-exp1-t1-margin0/README.md), which solved 1 of the 6 jobs. [`zero_margin_search.py`](zero_margin_search.py) replays three zero-margin rounds with the runner's own optimizer call; each replay reproduces its round's count of predicted-feasible designs. Its output is in [`zero_margin_search.txt`](zero_margin_search.txt).

| Round replayed | Predicted feasible, of 64 | Pass both gates | Over the area limit (median excess) | Distance to the training data, median (range) | Loss terms, median: specifications, trust |
| --- | ---: | ---: | --- | --- | --- |
| `hard-t40-07` r0, round 6 | 0 | 62 | 62 (+116 µm²) | 0.43 (0.25–0.49) | 0.338, 0.025 |
| `hard-t40-05` r0, round 6 | 0 | 61 | 60 (+143 µm²) | 0.41 (0.30–0.53) | 0.894, 0.002 |
| `hard-t40-05` r2, round 7 | 1 | 63 | 62 (+381 µm²) | 0.40 (0.30–0.51) | 2.076, 0.000 |

- **Where the search stops:** at the edge of the trust region, while BO's passing designs lie 0.50–0.69 away (table above).
- **What it misses:** area, for almost every final design. Many also miss UGBW and power (counts in the output).
- **The loss there:** the specification terms dominate, and the trust term is small. This rules out a guess made before the replay, that the trust term outweighs the specification terms at the final designs.
- **Not shown:** which part of the optimizer holds the search back. A replay without the trust penalty, or with an area-seeking objective, would test that.
