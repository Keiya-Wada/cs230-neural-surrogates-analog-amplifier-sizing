# Experiment II v1: the UGBW–Power frontier

**Status (2026-12-02 UTC):** complete ([results](../results/2026-12-02-exp1-exp2-v1/README.md)). The system's sweep and this plan were committed before any of it ran; the control's code was committed before it ran.
- **Amendment (after v1):** the sweep now retries a cap with new starting points, up to five times, when none of its candidates passes ([below](#amendment-retries-with-new-starting-points-2026-12-02)). No v1 result changes, so nothing is rerun.

**Scope:** the UGBW–Power frontier only. The other frontiers were skipped ([PROTOCOL §4.2](../PROTOCOL.md#42-methodology)). Run approved on 2026-12-02. The generation procedure is listed in ([PROTOCOL §10](../PROTOCOL.md#10-execution-v1-2026-12-02)).

## Fixed before the run ([`plan_v1.json`](plan_v1.json))

- **Context limits:**
  - gain ≥ 123.4 dB and area ≤ 4,417 µm², the medians of the 14,391 acceptable stored train + val variants, rounded;
  - PM ≥ 60°;
  - a UGBW floor of 0.1 MHz, which does not bind.
- **Power caps:** 60, 70, 85, 100, 120, 145, 175 and 210 µW. The box minimum is 55.80 µW and the maximum about 223 µW.
- **Reference front:** the acceptable stored train + val variants that meet the context limits, reduced to their UGBW–Power non-dominated set. The test split is not read.
- **Hypervolume:** in (log10 UGBW in Hz, maximized; log10 power in W, minimized), with the reference point (0.1 MHz, 230 µW), which every design in the box beats on power.

## The system ([`sweep_system.py`](sweep_system.py))

For each cap, the frozen chain and the gradient optimizer:
- maximize UGBW (`max_ugbw`) under the context limits and the cap, with the design test's settings and margins;
- take the top 10 candidates (seed 7 + cap index + 10007 × repeat) and verify all of them in ngspice;
- run 3 repeats, so at most 8 × 10 × 2 = 160 runs per repeat.

A candidate counts for the front only if it passes the design test's checklist against the context limits and its cap.

## Control: multi-objective BO with a matched budget (added control)

Extra simulations near a sparse stored front tend to extend it whatever produces them. So a matched-budget control is run:
- **Method:** dataset-initialized multi-objective BO with BoTorch qLogEHVI, maximizing log10 UGBW and −log10 power.
  - The gain and PM GPs and the OP and AC GPs are constraints, as in Experiment I.
  - The area limit is a penalty of 10 per log10 unit of excess on both objectives.
- **Start:** the 150 stored variants of the first UGBW–Power non-dominated layers among those that meet the context limits, 50 random ones, and validity labels as in Experiment I.
  - This rule was made precise before the control ran. The first wording, "closest to meeting the context limits", does not single out designs when thousands of stored variants meet the limits.
- **Budget and repeats:** 160 runs per repeat, the system's maximum; 3 repeats.
- **Code:** [`bo_mobo.py`](bo_mobo.py); the analysis is [`analyze.py`](analyze.py).

## Analysis (pre-registered)

- **Hypervolume:**
  - for the reference front alone;
  - for the reference front plus each method's passing designs, per repeat and for the union of the repeats;
  - the gain over the reference front, absolute and relative.
- **Extending designs:** the number of new passing designs that no stored or earlier design dominates.
- **Per cap:**
  - the best verified UGBW at power ≤ the cap against the best stored UGBW at that power;
  - the verification pass rate;
  - the runs spent.
- **Inputs at a bound:** for every front design, the inputs within 1% of a bound in log space (PROTOCOL §4.2).
- **Figure:** the reference front, the system's and the control's designs, and the combined front.

## Amendment: retries with new starting points (2026-12-02)

**Decided 2026-12-02:** when no candidate passes, retry with new starting points up to five times; rerun on 2026-12-03 UTC.

**Rule** ([`sweep_system.py`](sweep_system.py), `run_cap`): a cap none of whose candidates passes in ngspice, including a cap with no candidate at all, is tried again with new starting points, up to five times.
- **Seeds:** attempt a uses seed 7 + cap index + 10007 × repeat + 101 × a, so attempt 0 is v1's.
- **Candidates:** a retry verifies only candidates not verified before at that cap, at most 10.
- **Counting:** retried candidates are verified and counted like the first ones. If retries ever add runs, the matched-budget control gets the system's actual total instead of 160.

**Effect on v1: none, so nothing is rerun.** Every cap passed at the first attempt in all 24 cap–repeat pairs. The fewest passing designs were 3 of 10, at 60 µW in repeat 1, and the rule acts only at a cap with none.

**Check:** [`test_run_cap.py`](test_run_cap.py) runs `run_cap` on fake proposals, with no models and no simulation. It confirms four behaviours:
- one attempt when the first passes, verifying the first 10 candidates in v1's order;
- six attempts when nothing passes;
- a stop at the first attempt with a pass;
- no candidate verified twice.
