# How far the hard requests lie beyond the stored data (2026-12-04 UTC)

**Purpose.** This read-only check measures, for each request of the frozen [`hard_v1.json`](../../requests/hard_v1.json), how many stored train + val variants meet each specification alone, all but one, and all of them. The report's hard-set table and the counts in its request-set paragraph come from here.

**Run.** [`hard_set_difficulty.py`](hard_set_difficulty.py) writes [`difficulty.json`](difficulty.json):

```sh
.venv/Scripts/python -I benchmark/analysis/2026-12-04-hard-set-difficulty/hard_set_difficulty.py
```

- **Not run:** no simulation, no training and no model inference. The test split is not read.
- **Stored variants:** the 14,391 acceptable train + val variants of [`harness/stored.py`](../../harness/stored.py) (regression-eligible, AC rule rev1 acceptable, inside the design box); the tables' SHA-256 are in the output.
- **PM** is compared at min(PM, 75°), as the request builder does ([PROTOCOL §6.3](../../PROTOCOL.md#63-task-difficulty-and-request-sets)).

## Result

Medians over each tier's feasible requests (the four requests no design can meet are left out):

| Tier ε | Requests (feasible of built) | Gain alone | UGBW alone | PM alone | Power alone | Area alone | All but one (best) | All five |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 4 of 4 | 10.9% | 3.3% | 46.1% | 55.5% | 1.2% | 3.5 variants | 0 |
| 20% | 6 of 6 | 7.1% | 3.9% | 43.3% | 34.7% | 0.52% | 2 | 0 |
| 30% | 4 of 5 | 4.3% | 1.8% | 46.1% | 41.5% | 0.04% | 0 | 0 |
| 40% | 5 of 8 | 3.5% | 1.4% | 42.6% | 34.7% | 0.00% | 0 | 0 |

- **No stored variant meets any hard request**, as ε > 0 implies.
- **At the 30% and 40% tiers** no stored variant meets even four of the five specifications.
- **The area limit is the scarcest single specification.** At the 40% tier the limits are 2,076–2,209 µm², near the box minimum of 2,006.83 µm² ([Experiment I deviation](../../exp1/README.md#deviation-during-the-run-2026-12-02)); the smallest stored acceptable variant has 2,165.9 µm² ([request hardness](../2026-12-02-request-hardness/README.md)).
- **For comparison,** a development request is met by a median of 1,208 train variants (ε −46.1%, same source).
