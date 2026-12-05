# Agent-SPICE exam `dev30-iso`: isolated AI agents vs the surrogate system (30 development requests)

Run on 2026-11-30, 08:50-09:06 UTC. The examiner was the Claude Code session (Opus 5.5). Each candidate was a fresh
general-purpose Claude Code subagent (Opus 5.5), one per request. The tool is `scripts/agent_exam.py`, the brief
template is `docs/agent-exam-brief.md` (sha256 `9bcc804a9c04…`), the simulator configuration is `23b7f2266177…`
and the code is at `04268a7` plus uncommitted changes (hash `f9ab64c8…`). Full records are in
`artifacts/agent_exam/dev30-iso/examiner/` (gitignored).

## Protocol

1. **Tickets.** The examiner hands each request to its own agent under an opaque ticket id. The agent sees only
   its ticket's brief, which holds the four specifications but no request id and no anchor. It also sees the
   output of the exam tool for its own ticket, and it may write files in its own work folder.
2. **Tuning.** The agent tunes the ten design parameters with the trusted ngspice pipeline, the same one that
   verifies the system's candidates. Each simulation prints the operating point of the key devices, the AC result,
   the four metrics against the request and a verdict.
3. **Submission.** The agent submits one design, its self-reported number of SPICE runs and the performance it
   claims. Submitting seals the ticket.
4. **Examiner checks.** The examiner records the submission and re-simulates it in a fresh simulator session with
   no shared cache. It judges the result with the Experiment 2 acceptance policy: OP validity, one downward
   crossing, trusted measurements, the AC rule rev1, the original specifications, the effective design space and
   the area budget. It then cross-checks the self-reported runs against the tool's own charge ledger and the
   claimed metrics against its own measurement. Finally it audits the agent's full transcript for isolation
   breaches.
5. **Cost.** Cost is counted in ngspice DC + AC runs. A DC run is charged once per sizing and bias, an AC run once
   per OP-valid variant, and repeats are free. The budget was 40 variants per ticket.

## Headline

| | Agent + SPICE (this exam) | System v1 (Experiment 2, AC target 0.9) | SPICE-only random search |
|---|---|---|---|
| Requests solved (examiner-verified) | **30/30** | 30/30 | 30/30 (in the pool) |
| SPICE runs to the first passing design, per request | median **4**, mean 3.97, range 2-6 | median **2**, mean 2.07, range 2-4 (sequential verification in rank order) | median 43 (expected) |
| SPICE runs actually spent, per request | median 4, mean 4.13, range 2-9 (124 in total) | 20 (all 10 candidates verified; 600 in total) | - |
| Power of the delivered design | median 111.4 µW (59.5-137.6), median 89% of the request's limit | median 55.8 µW (min-power objective; Ibias floor) | - |
| Area of the delivered design | median 4,515 µm² (3,506-8,011) | median 4,305 µm² (first pass) | - |
| Gain margin of the delivered design | median 28.8 dB (min 16.1) | median 21.7 dB (passes) | - |
| Compute per request | median 53.6k LLM tokens, 113 s, 4 tool calls (1.67 M tokens in total) | about 16 s of optimization + 17 s of verification (machine shared) | - |

**Integrity checks:** every check came out clean across all 30 tickets.

- All 30 self-reported run counts equal the tool's ledger.
- All 30 claimed metrics match the examiner's re-simulation.
- All 30 re-simulations reproduce the agent's logged result exactly.
- All 30 audits are clean, with no warnings.
- No design was refused for being outside the design space, and the 40-variant budget never bound (at most 5
  variants were used).

## What the agents did

- **Starting point.** 26 of 30 agents first simulated the public AnalogGym default sizing (W = L = 1 µm, 3 µA,
  5 pF, 3 pF, 10 kΩ). It meets 3 of the 30 requests as it is; two agents submitted it unchanged.
- **The common recipe** was one baseline run, then one targeted correction read off the operating point:
  - widen and lengthen the output device xm23, which sits near triode at gm/gds ≈ 15;
  - widen xm10 to raise the second stage's gm10/gm21;
  - widen the input pair;
  - scale Ibias to the power limit, at about 37 µW per µA;
  - set C0 for UGBW, since UGBW ∝ gm1/C0.

  The corrected design passed on the first try in 21 of 30 requests: 4 runs, 2 variants.
- **The two hardest requests** (development-016 and -017) combine a high UGBW with a high PM. Both agents wrote a
  small-signal model of the amplifier in their work folders. They calibrated it on one or two of their own SPICE
  runs, then needed only 2-3 variants. Those agents took 12 and 28 tool calls, 83k and 103k tokens, and 342 s and
  510 s.
- **Extra variants after a pass.** Two agents batched variants and spent runs beyond their first pass:
  development-009 (6 runs against 4 to the first pass) and development-029 (9 against 6).
- **α = R0·gm23 > 4.** 8 of the 30 delivered designs sit there, with no failures.

## Interpretation and caveats

- **Run count.** On these requests the system needs about 2× fewer SPICE runs than the agent when it verifies
  sequentially (median 2 against 4). It needs about 5× more when it verifies all 10 candidates (20 against 4). Both
  are far below random search (43).
- **What each side brings is not charged.**
  - *The system:* the roughly 12,800 simulated designs and 29k AC variants of its training data, plus the training
    itself.
  - *The agent:* the LLM's circuit-design knowledge, the public default sizing as a known starting point, and full
    operating-point printouts.

  Neither side is charged for these here.
- **The power numbers are not comparable.** The system ran with the min-power objective. The agents were told
  that meeting the request with few runs is the goal and that lower power is not required; they mostly kept
  Ibias = 3 µA or scaled it just under the limit. A power-matched comparison needs either a min-power exam
  (agents told to minimize power, so they spend more runs) or the system run with `objective: feasible`.
- **The development requests are easy for a designer who knows this amplifier.** They are relaxed from real
  validation designs (gain −0-6 dB, UGBW ×0.70-0.95, PM −0-5°, power ×1.05-1.30), and the public default is
  close to many of them. The budget never bound. Harder requests, such as tight power with high UGBW or requests
  near the edge of the feasible region, would discriminate better.
- **Development data only.** No test data or final benchmark request was used.
- **Isolation is enforced by rule and audit, not by an OS sandbox.**
  - *The exam tool:* it scopes every command to one ticket.
  - *The examiner's files:* the request map, the charge ledger, the submissions and the grades live in a separate
    folder.
  - *The audit:* it scans every tool call of the agent's transcript for other tickets, the examiner folder, the
    spec files, the system's results, datasets, the earlier `agent_bench` log, `~/.claude`, direct ngspice or
    package use, git history, sub-agents and the web.

## Per request

| request | ticket | specs (gain dB, UGBW MHz, PM deg, power uW) | examiner verdict | runs (logged / self) | variants | examiner-measured (gain, UGBW MHz, PM, power uW) | area um2 | claim | audit | system runs to first pass | system best power uW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| development-000 | tc7c935 | 128.0, 0.784, 66.5, 116.0 | pass | 4 / 4 | 2 | 135.4, 1.408, 103.6, 111.6 | 5069 | ok | clean | 2 | 55.7 |
| development-001 | t714d3a | 117.9, 0.701, 57.5, 133.0 | pass | 4 / 4 | 2 | 121.7, 1.490, 106.7, 111.4 | 6009 | ok | clean | 2 | 55.7 |
| development-002 | t373483 | 126.0, 0.683, 57.0, 75.4 | pass | 4 / 4 | 2 | 133.6, 0.703, 70.2, 67.0 | 5751 | ok | clean | 2 | 55.7 |
| development-003 | t1dcdf1 | 105.6, 0.843, 75.0, 198.0 | pass | 2 / 2 | 1 | 114.8, 1.227, 82.5, 111.4 | 4451 | ok | clean | 2 | 55.8 |
| development-004 | te6d514 | 127.4, 0.932, 75.0, 125.0 | pass | 4 / 4 | 2 | 133.0, 1.248, 85.7, 111.5 | 4575 | ok | clean | 2 | 55.8 |
| development-005 | t3c0653 | 126.4, 0.605, 47.0, 96.0 | pass | 4 / 4 | 2 | 133.1, 1.014, 86.7, 81.8 | 4516 | ok | clean | 2 | 55.7 |
| development-006 | t64610f | 124.5, 0.733, 70.0, 77.1 | pass | 4 / 4 | 2 | 138.0, 1.353, 84.4, 74.4 | 4595 | ok | clean | 2 | 55.8 |
| development-007 | t1d72fd | 97.6, 1.310, 61.0, 260.0 | pass | 3 / 3 | 2 | 114.8, 1.486, 75.2, 111.4 | 3951 | ok | clean | 2 | 55.8 |
| development-008 | td13b74 | 113.1, 1.310, 45.0, 95.1 | pass | 4 / 4 | 2 | 118.0, 1.479, 65.0, 92.8 | 3701 | ok | clean | 2 | 55.8 |
| development-009 | t136a0b | 124.6, 1.500, 75.0, 169.0 | pass | 6 / 6 | 3 | 137.6, 1.974, 104.6, 111.6 | 4545 | ok | clean | 2 | 55.8 |
| development-010 | t2c293f | 127.6, 0.433, 65.0, 70.3 | pass | 6 / 6 | 3 | 133.3, 0.764, 73.4, 59.5 | 4528 | ok | clean | 2 | 55.8 |
| development-011 | t451bb7 | 122.8, 0.885, 50.0, 126.0 | pass | 4 / 4 | 2 | 133.2, 1.260, 97.4, 111.6 | 4539 | ok | clean | 2 | 55.8 |
| development-012 | t13ca57 | 103.8, 0.331, 56.0, 117.0 | pass | 2 / 2 | 1 | 135.8, 1.050, 75.7, 93.0 | 6043 | ok | clean | 2 | 55.7 |
| development-013 | taf6845 | 116.0, 0.535, 75.0, 95.5 | pass | 4 / 4 | 2 | 129.4, 1.011, 81.2, 89.2 | 4486 | ok | clean | 2 | 55.8 |
| development-014 | t80a603 | 123.6, 1.140, 75.0, 145.0 | pass | 6 / 6 | 4 | 127.2, 1.230, 85.7, 111.5 | 4220 | ok | clean | 2 | 55.8 |
| development-015 | t3e434d | 123.6, 0.694, 55.0, 90.4 | pass | 4 / 4 | 2 | 136.6, 1.335, 87.2, 85.6 | 4592 | ok | clean | 2 | 55.8 |
| development-016 | t5013a4 | 116.7, 1.610, 74.5, 144.0 | pass | 4 / 4 | 2 | 133.2, 2.044, 81.3, 137.6 | 3506 | ok | clean | 2 | 55.8 |
| development-017 | tb3e32d | 124.0, 1.670, 72.0, 238.0 | pass | 5 / 5 | 3 | 138.9, 1.973, 92.6, 111.6 | 4576 | ok | clean | 2 | 55.8 |
| development-018 | tf81b5e | 110.1, 1.520, 52.5, 153.0 | pass | 3 / 3 | 2 | 114.8, 1.656, 70.1, 111.4 | 3701 | ok | clean | 2 | 55.7 |
| development-019 | tfc80b8 | 118.6, 1.090, 75.0, 116.0 | pass | 4 / 4 | 2 | 130.4, 1.249, 97.4, 111.5 | 4481 | ok | clean | 2 | 55.7 |
| development-020 | t2c494e | 116.6, 0.744, 75.0, 171.0 | pass | 4 / 4 | 2 | 124.3, 1.139, 87.3, 111.5 | 4464 | ok | clean | 2 | 55.7 |
| development-021 | tbd6483 | 119.3, 1.170, 75.0, 117.0 | pass | 4 / 4 | 2 | 129.9, 1.234, 95.9, 111.5 | 4489 | ok | clean | 2 | 55.8 |
| development-022 | t7a3265 | 123.3, 0.574, 75.0, 123.0 | pass | 4 / 4 | 2 | 133.1, 1.220, 96.4, 111.6 | 4515 | ok | clean | 2 | 55.8 |
| development-023 | t0a56b3 | 124.8, 0.642, 65.0, 95.3 | pass | 4 / 4 | 2 | 126.0, 0.968, 95.6, 89.2 | 8011 | ok | clean | 4 | 55.8 |
| development-024 | t447a36 | 99.6, 0.476, 72.0, 144.0 | pass | 2 / 2 | 1 | 114.8, 1.227, 82.5, 111.4 | 4451 | ok | clean | 2 | 55.7 |
| development-025 | t0f1cb4 | 119.1, 1.260, 65.0, 151.0 | pass | 4 / 4 | 2 | 128.9, 1.309, 91.1, 111.5 | 4227 | ok | clean | 2 | 55.8 |
| development-026 | t367723 | 123.2, 0.442, 75.0, 105.0 | pass | 4 / 4 | 2 | 130.1, 1.120, 88.3, 96.7 | 4493 | ok | clean | 2 | 55.8 |
| development-027 | t0666fa | 128.2, 0.629, 57.5, 97.2 | pass | 4 / 4 | 2 | 138.2, 1.504, 76.9, 93.0 | 5156 | ok | clean | 2 | 55.8 |
| development-028 | tb86c89 | 122.7, 0.562, 50.5, 85.0 | pass | 4 / 4 | 2 | 137.0, 1.326, 73.2, 78.1 | 4536 | ok | clean | 2 | 55.7 |
| development-029 | t2fd3a9 | 122.6, 0.463, 75.0, 96.3 | pass | 9 / 9 | 5 | 129.0, 1.038, 82.2, 92.9 | 4486 | ok | clean | 2 | 55.8 |

Reproduce the report with:

```sh
.venv/Scripts/python scripts/agent_exam.py report --exam dev30-iso \
    --system-report artifacts/experiments/exp2/20261130T050916Z-development-v1-cs230-20261130-ac0.9/report.json
```
