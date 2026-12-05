"""Run the jobs of a frozen Experiment I plan in parallel (resumable; finished jobs are skipped).

  .venv/Scripts/python benchmark/exp1/launch.py --plan benchmark/exp1/plan_v1.json --workers 10 [--dry-run]

Each job is one method on one request, task and repeat, in its own new directory
<out>/<method>/<task>/<request_id>/r<repeat>/ (evals.jsonl, summary.json, the raw simulations under spice/).
A directory without summary.json is from an interrupted job: it is renamed to <dir>.interrupted-<n> (never
deleted or overwritten) and the job runs again from scratch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from harness.core import load_request_file, sha256  # noqa: E402

PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
RUNNER = {"system": HERE / "system_runner.py", "bo_init": HERE / "bo_runner.py", "bo_cold": HERE / "bo_runner.py"}


def jobs_of(plan) -> list[dict]:
    requests = load_request_file(ROOT / plan["requests"]["path"], plan["requests"]["sha256"])
    out = []
    for block in plan["jobs"]:
        ids = block.get("request_ids", list(requests))       # optional: a block may name its requests
        unknown = [rid for rid in ids if rid not in requests]
        if unknown:
            raise SystemExit(f"unknown request ids in the plan: {unknown}")
        fallback = block.get("margin_fallback")             # optional, the system only (amendment of 2026-12-03)
        if fallback is not None and (fallback != "zero" or block["methods"] != ["system"]):
            raise SystemExit("margin_fallback must be 'zero' and only on a block whose methods are ['system']")
        for repeat in range(block["repeats"]):
            for rid in ids:
                for method in block["methods"]:
                    d = ROOT / plan["out"] / method / block["task"] / rid / f"r{repeat}"
                    out.append({"method": method, "task": block["task"], "request_id": rid, "repeat": repeat,
                                "budget": block["budget"], "dir": d, "margin_fallback": fallback})
    return out


def command(plan, job) -> list[str]:
    cmd = [str(PYTHON), "-W", "ignore", str(RUNNER[job["method"]]), "--requests", str(ROOT / plan["requests"]["path"]),
           "--sha256", plan["requests"]["sha256"], "--request-id", job["request_id"], "--task", job["task"],
           "--repeat", str(job["repeat"]), "--budget", str(job["budget"]), "--out", str(job["dir"])]
    if job["method"].startswith("bo_"):
        cmd += ["--variant", job["method"][3:]]
    if job.get("margin_fallback"):
        cmd += ["--margin-fallback", job["margin_fallback"]]
    return cmd


def run(plan, job) -> tuple[dict, int, float]:
    d = job["dir"]
    if d.exists():
        n = 1
        while d.with_name(f"{d.name}.interrupted-{n}").exists():
            n += 1
        d.rename(d.with_name(f"{d.name}.interrupted-{n}"))
    d.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(d.with_name(d.name + ".log"), "a", encoding="utf-8") as log:
        code = subprocess.call(command(plan, job), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return job, code, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-task")
    ap.add_argument("--only-method")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if sha256(ROOT / plan["requests"]["path"]) != plan["requests"]["sha256"]:
        raise SystemExit("request file differs from the plan's SHA-256")
    jobs = [j for j in jobs_of(plan) if (a.only_task is None or j["task"] == a.only_task)
            and (a.only_method is None or j["method"] == a.only_method)]
    todo = [j for j in jobs if not (j["dir"] / "summary.json").exists()]
    print(f"{plan['name']}: {len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run "
          f"with {a.workers} workers", flush=True)
    if a.dry_run:
        for j in todo[:5]:
            print(" ".join(command(plan, j)))
        return 0
    done = failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = []
        for k, j in enumerate(todo):
            futures.append(pool.submit(run, plan, j))
            if k < a.workers:
                time.sleep(3)                                # stagger the first starts (data loading)
        for f in as_completed(futures):
            job, code, secs = f.result()
            ok = code == 0 and (job["dir"] / "summary.json").exists()
            done += ok
            failed += not ok
            s = json.loads((job["dir"] / "summary.json").read_text()) if ok else {}
            print(f"[{done + failed}/{len(todo)}] {job['method']} {job['task']} {job['request_id']} r{job['repeat']}: "
                  + (f"solved={s.get('solved')} first={s.get('first_success_runs')} runs={s.get('runs_total')}"
                     if ok else f"FAILED (exit {code})") + f" {secs:.0f}s", flush=True)
    print(f"finished: {done} ok, {failed} failed", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
