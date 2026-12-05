"""Summarize the system's reruns under the retry amendment (benchmark/exp1/README.md, "Amendment: retries
with new starting points") against their v1 jobs. Read-only: it reads run summaries only; no simulation, no model.

  .venv/Scripts/python -I benchmark/exp1/summarize_retry.py --plan benchmark/exp1/plan_v1_retry.json \
      --v1-plan benchmark/exp1/plan_v1.json --task T1 --out benchmark/results/<dir>/retry_T1.json

For each rerun it records the stop reason, the inputs of every pre-registered metric (solved, first success, runs),
whether those equal v1's, whether the rerun's first rounds reproduce v1's rounds (same seed, same optimizer summary),
and every round's optimizer outcome.

Zero-margin fallback runs (amendment of 2026-12-03; plan_v1_margin0.json with --v1-plan plan_v1_retry.json, whose
six rounds the reruns must reproduce): each round also says which margins it used, and each job lists its SPICE
evaluations from evals.jsonl (round, rank, outcome, measured and predicted metrics). Other runs keep their form.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from harness.core import sha256  # noqa: E402
from launch import ROOT, jobs_of  # noqa: E402

METRIC_INPUTS = ("solved", "first_success_runs", "runs_total", "runs", "designs_evaluated")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--v1-plan", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan, v1 = read(Path(a.plan)), read(Path(a.v1_plan))
    rows = []
    for job in jobs_of(plan):
        if job["task"] != a.task:
            continue
        new = read(job["dir"] / "summary.json")
        old = read(ROOT / v1["out"] / job["method"] / job["task"] / job["request_id"] / f"r{job['repeat']}"
                   / "summary.json")
        n_old = len(old["rounds"])
        reproduced = len(new["rounds"]) >= n_old and all(
            (x["seed"], x["optimizer"]) == (y["seed"], y["optimizer"]) for x, y in zip(new["rounds"], old["rounds"]))
        fb = new.get("margin_fallback")           # zero-margin fallback runs only
        start = None if fb is None else fb["from_round"]

        def margins_of(r):
            if fb is None:
                return {}
            return {"margins": "zero" if start is not None and r["round"] >= start else "calibrated"}
        extra = {} if fb is None else {
            "margin_fallback_from_round": start,
            "evaluations": [{"round": e["meta"]["round"], "rank": e["meta"]["rank"], "runs_after": e["runs_after"],
                             "outcome": e["outcome"], "measured": e["metrics"], "predicted": e["meta"]["predicted"]}
                            for e in (json.loads(x) for x in (job["dir"] / "evals.jsonl").read_text(
                                encoding="utf-8").splitlines() if x.strip())]}
        rows.append({"method": job["method"], "task": job["task"], "request_id": job["request_id"],
                     "repeat": job["repeat"], "stop": new["stop"], **{k: new[k] for k in METRIC_INPUTS},
                     "metric_inputs_equal_v1": all(new[k] == old[k] for k in METRIC_INPUTS),
                     "v1_rounds": n_old, "v1_rounds_reproduced": reproduced,
                     "rounds": [{"round": r["round"], "seed": r["seed"], "optimizer_s": r["optimizer_s"],
                                 "predicted_feasible": r["optimizer"]["predicted_feasible"],
                                 "unique_recommendable": r["optimizer"]["unique_recommendable"],
                                 "new_candidates": r["new_candidates"], **margins_of(r)} for r in new["rounds"]],
                     **extra,
                     "git_commit": new.get("git_commit"), "requests_sha256": new.get("requests_sha256"),
                     "config_sha256": new.get("config_sha256")})
    new_rounds = [x for r in rows for x in r["rounds"][r["v1_rounds"]:]]
    out = {"plan": Path(a.plan).as_posix(), "plan_sha256": sha256(a.plan), "v1_plan": Path(a.v1_plan).as_posix(),
           "v1_plan_sha256": sha256(a.v1_plan), "task": a.task,
           "totals": {"jobs": len(rows), "solved": sum(bool(r["solved"]) for r in rows),
                      "runs_total": sum(r["runs_total"] for r in rows),
                      "all_v1_rounds_reproduced": all(r["v1_rounds_reproduced"] for r in rows),
                      "all_metric_inputs_equal_v1": all(r["metric_inputs_equal_v1"] for r in rows),
                      "new_rounds": len(new_rounds),
                      "new_rounds_with_a_predicted_feasible_design": sum(x["predicted_feasible"] > 0 for x in new_rounds),
                      "new_rounds_with_new_candidates": sum(x["new_candidates"] > 0 for x in new_rounds)},
           "jobs": rows}
    evals = [e for r in rows for e in r.get("evaluations", [])]
    if any("evaluations" in r for r in rows):
        out["totals"].update({"zero_margin_rounds": sum(x.get("margins") == "zero" for x in new_rounds),
                              "evaluations": len(evals), "passed": sum(e["outcome"] == "pass" for e in evals)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["totals"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
