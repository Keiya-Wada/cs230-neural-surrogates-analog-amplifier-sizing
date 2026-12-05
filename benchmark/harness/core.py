"""Shared harness of the benchmark: request files, the simulation client, acceptance and run accounting.

Every method simulates through `SimClient` (one sim_server.py process per benchmark run) and is charged by
`Evaluator`: one ngspice run is one evaluation; a DC run and an AC run count one each; a new compensation variant
of an already simulated sizing reuses its DC run; an exact repeat is served from the run's own cache and costs
nothing (PROTOCOL 6.5). Acceptance is the design test's first-failure checklist (verify.first_failure) against the
request's original specifications, with the area proxy (common.area_um2) as the last specification.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "inverse_design"))
from inverse_design.common import FEATURES, Specs, area_um2, identity  # noqa: E402
from inverse_design.verify import Result, first_failure  # noqa: E402  (numpy only; no generator import)

GENERATOR_PYTHON = ROOT / "data" / "generator" / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SERVER = Path(__file__).resolve().parent / "sim_server.py"
TASK_OBJECTIVE = {"T1": None, "T2": "gain_db", "T3": "ugbw_hz", "T5": "area_um2"}   # T4 was discarded


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def load_request_file(path, sha=None) -> dict:
    """{request_id: (request dict, Specs)}; refuses a file whose SHA-256 differs from `sha`."""
    path = Path(path)
    if sha is not None and sha256(path) != sha:
        raise SystemExit(f"{path}: SHA-256 differs from the recorded {sha[:12]}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in payload["requests"]:
        out[r["request_id"]] = (r, Specs(float(r["min_gain_db"]), float(r["min_ugbw_hz"]), float(r["min_phase_margin_deg"]),
                                         float(r["max_power_w"]), None if r.get("max_area_um2") is None
                                         else float(r["max_area_um2"])))
    return out


def relaxed(specs: Specs, task: str) -> Specs:
    """The task's constraints: the request without the objective's own specification (T2, T3, T5)."""
    key = TASK_OBJECTIVE[task]
    if key == "gain_db":
        return replace(specs, min_gain_db=-math.inf)
    if key == "ugbw_hz":
        return replace(specs, min_ugbw_hz=0.0)
    if key == "area_um2":
        return replace(specs, max_area_um2=None)
    return specs


def objective_value(metrics: dict, task: str) -> float | None:
    """The task's objective, larger is better (T2 gain dB, T3 UGBW Hz, T5 minus area um2)."""
    key = TASK_OBJECTIVE[task]
    if key is None or metrics is None:
        return None
    return -metrics["area_um2"] if key == "area_um2" else metrics[key]


def outcome(result: dict, specs: Specs, design) -> tuple[str, dict | None]:
    """(first failure or 'pass', metrics with area) of one simulated design."""
    r = Result(**{k: tuple(v) if isinstance(v, list) else v for k, v in result.items()})
    metrics = None if r.metrics is None else {**r.metrics, "area_um2": area_um2(design)}
    return first_failure(replace(r, metrics=metrics), specs), metrics


class SimClient:
    """A sim_server.py process in the generator environment; `simulate` returns (results, runs)."""

    def __init__(self, workdir: Path, workers: int = 1):
        workdir = Path(workdir)
        workdir.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(workdir.parent / f"{workdir.name}.server.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen([str(GENERATOR_PYTHON), "-u", str(SERVER), "--workdir", str(workdir),
                                      "--workers", str(workers)], cwd=ROOT, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8",
                                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        hello = self._read()
        self.sim_config_id, self.sim_config = hello["sim_config_id"], hello["sim_config"]

    def _read(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"simulation server exited (code {self.proc.poll()}); see {self.log.name}")
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError("simulation server error:\n" + msg["error"])
        return msg

    def simulate(self, designs) -> tuple[list[dict], dict]:
        self.proc.stdin.write(json.dumps({"op": "simulate", "designs": [list(map(float, d)) for d in designs]}) + "\n")
        self.proc.stdin.flush()
        msg = self._read()
        return msg["results"], {**msg["runs"], "ngspice_seconds": msg["ngspice_seconds"],
                                "wall_seconds": msg["wall_seconds"]}

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"op": "close"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()
        finally:
            self.log.close()


class Evaluator:
    """Charges, judges and logs every simulation of one benchmark run (evals.jsonl in `run_dir`)."""

    def __init__(self, run_dir: Path, specs: Specs, task: str, budget: int, workers: int = 1):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.specs, self.task, self.budget = specs, task, int(budget)
        self.constraints = relaxed(specs, task)
        self.sim = SimClient(self.run_dir / "spice", workers=workers)
        self.fh = open(self.run_dir / "evals.jsonl", "w", encoding="utf-8", newline="\n")
        self.runs = {"dc": 0, "ac": 0}
        self.n_designs, self.seen = 0, set()
        self.first_success_runs = self.first_success_index = None
        self.best = None                                   # (objective, runs, index) among constraint-satisfying
        self.best_trace = []                               # (runs, best objective) whenever it improves
        self.t0 = time.time()
        self.ngspice_seconds = 0.0

    @property
    def used(self) -> int:
        return self.runs["dc"] + self.runs["ac"]

    def exhausted(self) -> bool:
        return self.used >= self.budget

    def evaluate(self, designs, meta=None) -> list[dict]:
        """Simulate canonical designs (one call, in order) and log each; returns one record per design."""
        results, runs = self.sim.simulate(designs)
        self.runs["dc"] += runs["dc"]
        self.runs["ac"] += runs["ac"]
        self.ngspice_seconds += runs["ngspice_seconds"]
        out = []
        for j, (d, res) in enumerate(zip(designs, results)):
            o, metrics = outcome(res, self.specs, d)
            constrained_ok = o == "pass" or (o == "specification_failure"
                                             and self.constraints.meets(metrics))
            obj = objective_value(metrics, self.task) if constrained_ok else None
            vid = identity(d)
            rec = {"index": self.n_designs, "design": list(map(float, d)), "variant_id": vid,
                   "repeat": vid in self.seen, "outcome": o, "metrics": metrics, "constraints_met": constrained_ok,
                   "objective": obj, "runs_after": self.used, "call_runs": runs if j == 0 else None,
                   "seconds": round(time.time() - self.t0, 3), "result": res, "meta": meta}
            self.seen.add(vid)
            if o == "pass" and self.first_success_runs is None:
                self.first_success_runs, self.first_success_index = self.used, self.n_designs
            if obj is not None and (self.best is None or obj > self.best[0]):
                self.best = (obj, self.used, self.n_designs)
                self.best_trace.append((self.used, obj))
            self.fh.write(json.dumps(rec, default=str) + "\n")
            self.n_designs += 1
            out.append(rec)
        self.fh.flush()
        return out

    def finish(self, extra: dict) -> dict:
        self.fh.close()
        stats = {}
        try:
            self.sim.close()
        except Exception:
            pass
        summary = {"task": self.task, "budget": self.budget, "specs": self.specs.as_dict(),
                   "solved": self.first_success_runs is not None, "first_success_runs": self.first_success_runs,
                   "first_success_index": self.first_success_index, "runs": dict(self.runs), "runs_total": self.used,
                   "designs_evaluated": self.n_designs, "best_objective": None if self.best is None else self.best[0],
                   "best_objective_runs": None if self.best is None else self.best[1], "best_trace": self.best_trace,
                   "wall_seconds": round(time.time() - self.t0, 3), "ngspice_seconds": round(self.ngspice_seconds, 3),
                   "sim_config_id": self.sim.sim_config_id, "git_commit": git_commit(), **stats, **extra}
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n",
                                                  encoding="utf-8", newline="\n")
        return summary
