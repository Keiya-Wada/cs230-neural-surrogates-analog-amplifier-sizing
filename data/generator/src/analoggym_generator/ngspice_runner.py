"""Execute the DC and AC jobs of one sample and record independent evidence.

The runner reports what happened (return codes, final .op status, solution files,
AC completion). It never decides operating-point validity.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import time
from pathlib import Path

from .netlist_builder import AC_FILE, AC_NETLIST, DC_CHECK_FILE, DC_NETLIST

# Printed only when the FINAL operating point failed. Intermediate recovery messages
# ("gmin stepping failed", "Transient op failed", ...) can precede a successful solution.
DC_FINAL_FAILURE_MARKERS = (
    "op simulation(s) aborted",
    "dc solution failed",
    "operating point could not be simulated",
)
AC_FAILURE_MARKERS = ("ac simulation(s) aborted",)
MODEL_BIN_MARKER = "could not find a valid modelname"
# ngspice's last-resort pseudo-transient op can report success without a true DC solution
# (seen on a circuit with a node that has no DC path), so by default it is not trusted.
TRANSIENT_OP_SUCCESS = "transient op finished successfully"
RECOVERY_NOTES = {
    "dynamic_gmin_stepping": "starting dynamic gmin stepping",
    "true_gmin_stepping": "starting true gmin stepping",
    "source_stepping": "starting source stepping",
    "transient_op": "transient op started",
}


def read_wrdata(path: Path) -> tuple[list[str], list[list[float]]] | None:
    """Header names and numeric rows of a wrdata file (wr_vecnames + wr_singlescale)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header = [h.lower() for h in lines[0].split()]
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        try:
            rows.append([float(x) for x in line.split()])
        except ValueError:
            return None
    return header, rows


def _finite_table(path: Path, n_cols: int | None = None) -> bool:
    table = read_wrdata(path)
    if table is None or not table[1]:
        return False
    header, rows = table
    return all((n_cols is None or len(r) == n_cols) and len(r) == len(header)
               and all(math.isfinite(x) for x in r) for r in rows)


def _execute(exe: str, workdir: Path, netlist: str, timeout: float) -> dict:
    t0 = time.perf_counter()
    rec = {"returncode": None, "timed_out": False, "launch_error": None}
    try:
        proc = subprocess.run([exe, "-b", netlist], cwd=workdir, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
        rec["returncode"] = proc.returncode
        log = proc.stdout + proc.stderr
    except subprocess.TimeoutExpired as e:
        rec["timed_out"] = True
        out = e.stdout or ""
        log = out.decode(errors="replace") if isinstance(out, bytes) else out
    except OSError as e:
        rec["launch_error"] = f"{type(e).__name__}: {e}"
        log = ""
    rec["runtime_s"] = round(time.perf_counter() - t0, 3)
    (workdir / "ngspice.log").write_text(log, encoding="utf-8")
    rec["log"] = "ngspice.log"
    rec["_log_text"] = log
    return rec


def _dc_status(rec: dict, workdir: Path, solution_files: list[str], accept_transient_op: bool = False) -> dict:
    log = rec.pop("_log_text").lower()
    files_ok = [f for f in solution_files if _finite_table(workdir / f)]
    solution_present = len(files_ok) == len(solution_files)
    final_failure = [m for m in DC_FINAL_FAILURE_MARKERS if m in log]
    if rec["timed_out"] or rec["launch_error"]:
        converged, reason = None, "timeout" if rec["timed_out"] else "launch_error"
    elif MODEL_BIN_MARKER in log:
        converged, reason = None, "no_model_bin"
    elif final_failure:
        converged, reason = False, "final_op_failed"
    elif solution_present and TRANSIENT_OP_SUCCESS in log and not accept_transient_op:
        converged, reason = None, "transient_op_solution_unverified"
    elif solution_present:
        converged, reason = True, None
    else:
        converged, reason = None, "no_solution_output"
    return {**rec, "converged": converged, "solution_present": solution_present,
            "status_reason": reason, "final_failure_markers": final_failure,
            "solution_files": solution_files, "recovery_used": [k for k, m in RECOVERY_NOTES.items() if m in log]}


def _ac_status(rec: dict, workdir: Path, n_expected: int) -> dict:
    log = rec.pop("_log_text").lower()
    table = read_wrdata(workdir / AC_FILE)
    ok = (table is not None and len(table[1]) == n_expected and _finite_table(workdir / AC_FILE, 5))
    failed = [m for m in AC_FAILURE_MARKERS if m in log]
    if rec["timed_out"] or rec["launch_error"]:
        reason = "timeout" if rec["timed_out"] else "launch_error"
    elif MODEL_BIN_MARKER in log:
        reason = "no_model_bin"
    elif failed:
        reason = "ac_aborted"
    elif not ok:
        reason = "ac_output_missing_or_incomplete"
    else:
        reason = None
    completed = reason is None and rec["returncode"] == 0
    return {**rec, "completed": completed, "status_reason": reason if not completed else None,
            "trace_file": AC_FILE, "n_points": len(table[1]) if table else 0}


def expected_ac_points(cfg: dict) -> int:
    ac = cfg["simulation"]["ac"]
    decades = math.log10(float(ac["stop_hz"]) / float(ac["start_hz"]))
    return int(math.floor(int(ac["points_per_decade"]) * decades + 1e-9)) + 1


def _retryable(kind: str, status: dict, cfg: dict) -> bool:
    if status["timed_out"] or status["launch_error"]:
        return True
    only_infra_conv = cfg["simulation"].get("retries", {}).get("retry_only_on_infrastructure_or_convergence_failure", True)
    if kind == "dc" and status["converged"] is False:
        return True
    return not only_infra_conv and not (status.get("converged") or status.get("completed"))


def _run_kind(kind: str, netlist: str, sample_dir: Path, sample_id: str, cfg: dict, check) -> dict:
    exe = cfg["_meta"]["paths"]["ngspice"]
    max_attempts = int(cfg["simulation"].get("retries", {}).get("max_attempts", 1))
    attempts = []
    for n in range(1, max_attempts + 1):
        attempt_id = f"{sample_id}-{kind}-a{n}"
        workdir = sample_dir / kind / f"a{n}"
        workdir.mkdir(parents=True, exist_ok=False)   # fresh directory: no stale outputs possible
        shutil.copyfile(sample_dir / netlist, workdir / netlist)
        rec = _execute(exe, workdir, netlist, float(cfg["simulation"]["run_timeout_seconds"]))
        status = {"attempt_id": attempt_id, "workdir": workdir.relative_to(sample_dir).as_posix(), **check(rec, workdir)}
        attempts.append(status)
        if not _retryable(kind, status, cfg):
            break
    return {**attempts[-1], "n_attempts": len(attempts),
            "attempts": [{k: a[k] for k in ("attempt_id", "returncode", "timed_out", "status_reason", "runtime_s")}
                         for a in attempts]}


def run_ngspice(jobs: dict, config: dict, sample_directory: str | Path, sample_id: str, dc_solution_files: list[str],
                run_ac: bool = True) -> dict:
    """Return separate DC/AC execution evidence and raw-output paths.

    AC is skipped when the final DC operating point is not converged: the validator
    would not use it, and the DC evidence alone decides that the sample is unlabeled.
    With `run_ac=False` (compensation mode) AC runs later, once per compensation variant.
    """
    sample_dir = Path(sample_directory)
    dc = _run_kind("dc", jobs["dc"]["netlist"], sample_dir, sample_id, config,
                   lambda rec, wd: _dc_status(rec, wd, dc_solution_files,
                                              bool(config["simulation"]["dc"].get("accept_transient_op_solution", False))))
    if dc["converged"] is True and not run_ac:
        ac = {"returncode": None, "completed": False, "status_reason": "deferred_to_compensation_variants",
              "n_attempts": 0, "attempts": []}
    elif dc["converged"] is True:
        n_exp = expected_ac_points(config)
        ac = _run_kind("ac", jobs["ac"]["netlist"], sample_dir, sample_id, config,
                       lambda rec, wd: _ac_status(rec, wd, n_exp))
    else:
        ac = {"returncode": None, "completed": False, "status_reason": "skipped_dc_not_converged",
              "n_attempts": 0, "attempts": []}
    return {"dc": dc, "ac": ac, "executable": config["_meta"]["paths"]["ngspice"]}



def run_ac_variant(config: dict, variant_directory: str | Path, attempt_prefix: str) -> dict:
    """Run one compensation variant's AC job. Completion also requires the job's own
    operating-point file (used to verify that the design's DC solution is reusable)."""
    n_exp = expected_ac_points(config)

    def check(rec, wd):
        status = _ac_status(rec, wd, n_exp)
        status["dc_check_file"] = DC_CHECK_FILE
        if status["completed"] and not _finite_table(wd / DC_CHECK_FILE):
            status.update(completed=False, status_reason="ac_operating_point_missing")
        return status

    return _run_kind("ac", AC_NETLIST, Path(variant_directory), attempt_prefix, config, check)


__all__ = ["run_ngspice", "read_wrdata", "expected_ac_points", "DC_NETLIST", "AC_NETLIST"]
