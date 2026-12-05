"""Experiment I, T1: simulation cost and job time under serial verification (2026-12-04).

The benchmark counts serial verification: simulate the first-ranked candidate; stop at the first pass, otherwise
simulate the next. During execution v1 the system's round 0 also simulated its lower-ranked candidates, as a
diagnostic. Those simulations are not part of the benchmark's cost, because a serial search would not have run them.
Simulations are independent and deterministic, so the first-ranked candidates' results are the same either way.

Read-only: no simulation, no model, no test split. Inputs:
  exp1_jobs.jsonl (committed): one line per job;
  runs/benchmark/exp1_v1/<method>/T1/<request>/r<k>/evals.jsonl (gitignored, local): the evaluations of each job,
    in the order they were run, which for the system is the optimizer's rank order (exp1/system_runner.py).
    Each record's "seconds" is the time since the job's evaluator started (harness/core.py), and evaluations
    run one at a time, so a serial job ends at its first passing record. A job's time splits into the wall time
    of its counted simulation calls (call_runs.wall_seconds) and everything else: the system's optimizer, or
    BO's model fitting and acquisition.

  .venv/Scripts/python -I benchmark/results/2026-12-02-exp1-exp2-v1/serial_accounting.py
Writes serial_accounting.json next to this file.
"""
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "runs/benchmark/exp1_v1"
results = json.loads((HERE / "exp1_results.json").read_text(encoding="utf-8"))
INFEASIBLE = set(results["infeasible_by_construction"])
jobs = [j for j in map(json.loads, open(HERE / "exp1_jobs.jsonl", encoding="utf-8"))
        if j["task"] == "T1" and j["request_id"] not in INFEASIBLE]


def evals(method, job):
    f = RAW / method / "T1" / job["request_id"] / f"r{job['repeat']}" / "evals.jsonl"
    return [json.loads(line) for line in open(f, encoding="utf-8")] if f.exists() else []


out = {"note": __doc__.split("\n\n")[1].replace("\n", " "), "methods": {}}
for method in ("system", "bo_init", "bo_cold"):
    js = [j for j in jobs if j["method"] == method]
    designs = runs = 0
    times, sim_times, overheads, per_design, fail_positions = [], [], [], [], []
    for j in js:
        ev = evals(method, j)
        assert [e["index"] for e in ev] == list(range(len(ev)))
        assert (ev[-1]["runs_after"] if ev else 0) == j["runs_total"], j["request_id"]
        first = next((k for k, e in enumerate(ev) if e["outcome"] == "pass"), None)
        stop = first if first is not None else len(ev) - 1          # unsolved: everything it simulated counts
        designs += stop + 1 if ev else 0
        runs += ev[stop]["runs_after"] if ev else 0
        t = ev[first]["seconds"] if first is not None else j["wall_seconds"]
        counted = ev[:stop + 1] if ev else []
        sim = sum(e["call_runs"]["wall_seconds"] for e in counted)  # wall time of the counted simulation calls
        times.append(t); sim_times.append(sim); overheads.append(t - sim)
        per_design += [e["call_runs"]["wall_seconds"] for e in counted if e["call_runs"]["dc"] + e["call_runs"]["ac"] == 2]
        if first is not None:
            assert ev[first]["runs_after"] == j["first_success_runs"]
        fail_positions += [[j["request_id"], j["repeat"], k + 1, e["outcome"]]
                           for k, e in enumerate(ev) if e["outcome"] != "pass" and (first is None or k > first)]
    m = {"pairs": len(js), "solved": sum(j["solved"] for j in js), "designs_simulated": designs, "runs_spent": runs,
         "median_job_seconds": round(statistics.median(times), 1),
         "median_job_simulation_seconds": round(statistics.median(sim_times), 1),
         "median_job_other_seconds": round(statistics.median(overheads), 1),
         "median_seconds_per_new_design_simulation": round(statistics.median(per_design), 1),
         "as_run": {"designs_simulated": sum(len(evals(method, j)) for j in js),
                    "runs_spent": sum(j["runs_total"] for j in js),
                    "median_job_seconds": round(statistics.median(j["wall_seconds"] for j in js), 1)}}
    if method == "system":
        m["not_counted_failures_rank"] = fail_positions             # ranks past the first pass: never run serially
    out["methods"][method] = m

assert out["methods"]["system"]["as_run"]["runs_spent"] == results["tasks"]["T1"]["methods"]["system"]["runs_total"]
for method in ("bo_init", "bo_cold"):                                # BO already stops at its first pass
    assert out["methods"][method]["as_run"]["runs_spent"] == out["methods"][method]["runs_spent"]
(HERE / "serial_accounting.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
for k, v in out["methods"].items():
    print(k, {x: v[x] for x in ("solved", "designs_simulated", "runs_spent", "median_job_seconds")}, "as run:", v["as_run"])
