# Benchmark of the inverse-design system

This folder benchmarks the AnalogGym `Leung_NMCNR_Pin_3` inverse-design system of [`code/inverse_design`](../code/inverse_design/README.md) against two kinds of designers:
- Bayesian Optimization with SPICE in the loop;
- an LLM agent with SPICE tools.

It also tests whether the system finds designs beyond the stored data.

**Status (2026-12-03 UTC):**
- **Execution v1:** Experiments I and II, pre-registered ([PROTOCOL §10](PROTOCOL.md#10-execution-v1-2026-12-02), [Experiment I](exp1/README.md), [Experiment II](exp2/README.md)).
  - **Results:** Experiment I task T1 and Experiment II are complete ([results](results/2026-12-02-exp1-exp2-v1/README.md)).
  - **Interrupted:** T2, T3 and T5, by a low-memory stop.
  - **Amendment:** the system retries with new starting points, up to five times. The six T1 reruns found nothing new, so T1 is unchanged ([reruns](results/2026-12-03-exp1-t1-retry/README.md)); no Experiment II cap needed a retry.
  - **Second amendment (post hoc):** when the calibrated margins give no candidate, the system tries again with zero margins ([Experiment I](exp1/README.md#amendment-zero-margin-fallback-2026-12-03)). One of its six T1 reruns is now solved, so T1 with the fallback is 52 of 57, post hoc ([reruns](results/2026-12-03-exp1-t1-margin0/README.md)).
- **Request sets:** the frozen hard set [`requests/hard_v1.json`](requests/hard_v1.json) (23 requests) and two development sets.
- **Not implemented:** the LLM-agent harness (Experiment III).
- **Open decisions:** listed in [§9](PROTOCOL.md#9-open-decisions); v1 settles them as listed in §10.

## What is here

| Path | What it is |
| --- | --- |
| [`PROTOCOL.md`](PROTOCOL.md) | The benchmark protocol: research questions, the three experiments, tasks, the request construction, counting rules and open decisions. |
| [`requests/hard_v1.json`](requests/hard_v1.json), [`requests/build_hard_v1.py`](requests/build_hard_v1.py) | The frozen hard request set of PROTOCOL §6.3 (23 requests at lookup hardness ε of 10–40%) and its generating script |
| [`requests/frontier.json`](requests/frontier.json) | 30 frontier requests: the best validation designs, with no slack (provenance [below](#request-files)) |
| [`harness/`](harness/) | Shared code: the read-only stored data (`stored.py`), the simulation server and client, acceptance with the area proxy, and run accounting (`core.py`) |
| [`exp1/`](exp1/README.md) | Experiment I: the system's runner, the BoTorch baseline, the launcher, and the frozen job plans (v1, the retry amendment and the zero-margin fallback) |
| [`exp2/`](exp2/README.md) | Experiment II (UGBW–Power): the system's power-cap sweep and its plan |
| [`requirements.txt`](requirements.txt) | BoTorch, GPyTorch and linear_operator pins for the BO baseline |
| [`../code/inverse_design/specs/development.json`](../code/inverse_design/specs/development.json) | 30 development requests. They stay with the design test, whose configuration pins their SHA-256. |
| [`analysis/2026-12-02-request-hardness/`](analysis/2026-12-02-request-hardness/README.md) | Read-only analysis: how far each request set lies beyond the stored data, and how much room is left |
| [`analysis/2026-12-03-bo-designs-under-the-models/`](analysis/2026-12-03-bo-designs-under-the-models/README.md) | Read-only check: what the system's models predict for BO's passing designs on the two requests the system declined, at scaled margins |
| [`sources/`](sources/) | Byte copies of four `circuit_design_workflow` result documents and one figure, which the protocol and the amendments cite (provenance [below](#sources)) |

## How to use it

### 1. Read the protocol

[`PROTOCOL.md`](PROTOCOL.md) defines the following:
- **System and design space:** §6.
- **Area proxy:** §6.4.
- **What one evaluation is:** one simulation run, with every point counted (§6.5).
- **Fairness rules:** §6.6.
- **Hard request construction:** §6.3.

Decisions are marked with their date; items marked *proposed* were not settled.

### 2. Measure how hard a request set is (read-only)

```sh
.venv/Scripts/python -I benchmark/analysis/2026-12-02-request-hardness/hardness.py . <circuit_design_workflow>/artifacts/experiments/exp2/20261130T162726Z-frontier-v1-cs230-20261130-area5000-ns256/report.json
```

- **Where:** run it from the repository root in the repository `.venv`. It needs only numpy; nothing is installed.
- **What it reads:**
  - the local train/val tables in `data/generated/`;
  - both request files;
  - the system's frontier-run report, which is local to the `circuit_design_workflow` checkout.
- **What it prints:** the SHA-256 of every input, then the lookup hardness ε of each set (see the [analysis README](analysis/2026-12-02-request-hardness/README.md)).
- **What it never does:** run a simulation, or read the test split.

### 3. Run the system on a request set

The design test [`code/inverse_design/run_design_test.py`](../code/inverse_design/README.md#running-it) reads the request file named in its configuration, and checks that file's SHA-256:

- **Development set:** use the commands in the [inverse-design README](../code/inverse_design/README.md#running-it) unchanged.
- **Another set:**
  1. Copy `code/inverse_design/configs/design_test_v1.json` to a new configuration.
  2. Set `requests.path` (for example `benchmark/requests/frontier.json`) and `requests.sha256`.
  3. Pass the new file with `--config`.
  - Every request needs the four specifications listed [below](#request-files); `inverse_design.common.load_requests` reads those, `request_id` and the optional `max_area_um2`.
  - This has not been run in cs230 yet.
- **Simulation:** `propose` only predicts. `verify` launches ngspice (about 600 runs for 30 requests at 10 candidates each).
- **Area:** a request's optional `max_area_um2` is applied exactly, through the area proxy of PROTOCOL §6.4 (`inverse_design.common.area_um2`).

### 4. Add a request set

1. Write its generating script in a new dated folder, `analysis/<date>-<name>/`, and write the request file to `requests/`.
2. Read train/val only, never test.
3. Record each request's measured ε and anchor id.
4. Commit the script, the request file and its SHA-256 **before any method runs on it** (PROTOCOL §6.3, "Freeze"). Do not tune on it afterwards.

### 5. Run a method (BO or LLM agent)

**Experiments I and II:** see [`exp1/README.md`](exp1/README.md#how-to-run) and [`exp2/README.md`](exp2/README.md). Every method simulates through [`harness/sim_server.py`](harness/sim_server.py) (generator environment), one server per run, and is charged by `harness.core.Evaluator`. The LLM agent is not implemented. For any method:

- **Counting:** count simulation runs as in PROTOCOL §6.5, and report failures and the exhausted budget.
- **LLM agents:**
  - Give every request and repeat a fresh agent with no memory of earlier designs (PROTOCOL §5.3).
  - Measure token cost on a pilot before fixing the budget (PROTOCOL §5.4).
- **Where results go (*proposed*):**
  - Each run's results go in their own dated folder under `benchmark/results/`, with the request-file hash, the code commit and the run counts.
  - Bulky raw simulations stay in the gitignored `runs/`.

## Request files

**Format:** JSON `{"name", "provenance", "requests": [...]}`.
- **Fields of each request:** `request_id`, `min_gain_db` (dB), `min_ugbw_hz` (Hz), `min_phase_margin_deg` (°), `max_power_w` (W) and `anchor_id`.
- **Hard set:** adds `max_area_um2`, the measured `eps`, its tier, the tightening, the anchor's metrics and inputs, and the trade-off screen (PROTOCOL §6.3).

**[`requests/hard_v1.json`](requests/hard_v1.json):**
- **Origin:** written on 2026-12-02 by [`build_hard_v1.py`](requests/build_hard_v1.py) from the acceptable train + val variants only.
- **SHA-256:** `2005796cbcc3…`.
- **Frozen:** committed before any method ran on it; never rewritten (the script refuses to overwrite it).

**[`requests/frontier.json`](requests/frontier.json):**
- **Origin:** written on 2026-11-30 by `circuit_design_workflow` `scripts/make_frontier_specs.py --check-spice`([build and run record](sources/exp2-frontier-v1-area5000-ns256.md)).
- **Copied:** on 2026-12-02. The one change: in each of the 30 `anchor_raw_ref` values, the local absolute prefix (`C:\Users\<user>\vscode\circuit_design_workflow\`) became `circuit_design_workflow\`. Those paths point into that repository's local artifacts.
- **Checked:** the copy parses to the original, with only that field changed.
- **SHA-256:** original `93fa33386ecd…`, copy `d87598c0b8d2…`.
- **Original:** it stays in `circuit_design_workflow`, untracked there.

## Sources

Copies taken on 2026-12-02 from the result documents of `circuit_design_workflow`, a companion repository that is not public. The hashes are those of the originals; for this release, lines quoting team requests were removed from the frontier record. The figure is included because the frontier record links to it.

| File | SHA-256 | What it records |
| --- | --- | --- |
| [`exp2-frontier-v1-area5000-ns256.md`](sources/exp2-frontier-v1-area5000-ns256.md) | `a5b06edd9015…` | How the frontier set was built, and the system's run on it (30 of 30 solved; 278 of 290 candidates passed) |
| [`exp2-frontier-bode.png`](sources/exp2-frontier-bode.png) | `65800e00fa96…` | Bode plots of the delivered frontier designs |
| [`agent-exam-dev30-iso.md`](sources/agent-exam-dev30-iso.md) | `50fbc1e4b444…` | The isolated LLM-agent exam on the 30 development requests |

Two more, taken on 2026-12-03 for the [zero-margin fallback](exp1/README.md#amendment-zero-margin-fallback-2026-12-03). They are tracked there: these are the bytes of commit `9bbeb45`, with LF line endings.

| File | SHA-256 | What it records |
| --- | --- | --- |
| [`exp2-development-v0-margins-none.md`](sources/exp2-development-v0-margins-none.md) | `203151edadcc…` | The system (v0 models) on the 30 development requests with zero margins: 30 of 30 solved; 280 of 300 candidates passed |
| [`exp2-development-v0-margins-calibrated.md`](sources/exp2-development-v0-margins-calibrated.md) | `96316b0ff901…` | The same run with calibrated margins: 30 of 30 solved; 290 of 300 candidates passed |

## Rules

- **Splits:** fit on train, and select or tune on validation and the development sets. The test split has not been read for this benchmark.
- **Scope:** simulator results only, for one topology at tt, 25 °C and 1.8 V. They are not hardware, PVT or layout results.
