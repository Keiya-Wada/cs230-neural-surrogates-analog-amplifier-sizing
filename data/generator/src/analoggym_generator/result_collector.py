"""Turn raw ngspice artifacts of one sample into the normalized validator input.

Sign convention: ngspice's BSIM4 reports PMOS vth/vdsat/id type-normalized (positive).
They are converted to physical signs (PMOS vth < 0, vdsat < 0, drain current into the
drain < 0). Terminal voltages come from node voltages, and each device's oriented
VDS/VGS is cross-checked against the model's own vds/vgs.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

from .config_loader import INPUT_NAMES
from .netlist_builder import (DC_CHECK_FILE, DC_INSTANCE, DC_INSTANCE_NETS, DEVICE_PARAMS, CircuitContext,
                             ac_dc_check, dc_wrdata_lines)
from .ngspice_runner import read_wrdata

DATA_ORIGIN = "NEW_NGSPICE_RUN"
TERMINAL_CROSS_CHECK_TOL_V = 1e-4
OVERRIDE_REL_TOL = 1e-6
FIELDS = ["vd_v", "vg_v", "vs_v", "vb_v", "vth_v", "vdsat_v", "id_a", "gds_s", "gm_s"]


def _requested_vectors(line: str) -> list[str]:
    return [t.lower() for t in line.split()[2:]]


def _read_single_row(path: Path, requested: list[str]) -> dict[str, float]:
    """Map requested vector names to the values of a one-row wrdata file."""
    table = read_wrdata(path)
    if table is None or len(table[1]) != 1:
        raise ValueError(f"{path.name}: expected one data row")
    header, (row,) = table
    if header[1:] != requested or len(row) != len(header):
        raise ValueError(f"{path.name}: header does not match the requested vectors")
    return dict(zip(requested, row[1:]))


def read_dc_solution(workdir: Path, ctx: CircuitContext, bias_param: str) -> dict[str, float]:
    lines, files = dc_wrdata_lines(ctx, bias_param)
    values: dict[str, float] = {}
    for line, fname in zip(lines.splitlines(), files):
        values.update(_read_single_row(workdir / fname, _requested_vectors(line)))
    return values


def _finite(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def _devices(values: dict[str, float], ctx: CircuitContext) -> tuple[dict, list[str]]:
    port_map = ctx.port_map

    def node_v(net: str) -> float | None:
        key = f"v({port_map[net]})" if net in port_map else f"v({DC_INSTANCE}.{net})"
        return _finite(values.get(key))

    devices, problems = {}, []
    for name, mos in ctx.subckt.mosfets.items():
        sign = -1.0 if mos.type == "pmos" else 1.0
        model = {p: _finite(values.get(ctx.probe(name, p).lower())) for p in DEVICE_PARAMS}
        vd, vg, vs, vb = (node_v(n) for n in mos.nets)
        rec = {"type": mos.type, "vd_v": vd, "vg_v": vg, "vs_v": vs, "vb_v": vb,
               "vth_v": None if model["vth"] is None else sign * model["vth"],
               "vdsat_v": None if model["vdsat"] is None else sign * model["vdsat"],
               "id_a": None if model["id"] is None else sign * model["id"],
               "gds_s": model["gds"], "gm_s": model["gm"],
               "model_vds_v": model["vds"], "model_vgs_v": model["vgs"], "model_vbs_v": model["vbs"],
               "w_um": None if model["w"] is None else model["w"] * 1e6,
               "l_um": None if model["l"] is None else model["l"] * 1e6, "m": model["m"]}
        if None not in (vd, vg, vs, model["vds"], model["vgs"]):
            vds, vgs = sign * (vd - vs), sign * (vg - vs)
            if abs(vds - model["vds"]) > TERMINAL_CROSS_CHECK_TOL_V or abs(vgs - model["vgs"]) > TERMINAL_CROSS_CHECK_TOL_V:
                problems.append(f"{name}: node voltages disagree with model vds/vgs")
                for f in FIELDS:
                    rec[f] = None
        devices[name] = rec
    return devices, problems


def _override_check(values: dict[str, float], design: dict, cfg: dict, ctx: CircuitContext) -> list[str]:
    """Confirm the simulated devices/bias carry exactly the sampled seven inputs."""
    mismatches = []
    for var in INPUT_NAMES:
        spec = cfg["sampling"]["variables"][var]
        want = float(design["inputs"][var])
        for dev in spec["applies_to"]:
            if var == "Ibias_uA":
                got = values.get(f"@i.{DC_INSTANCE}.{dev.lower()}[current]")
                got = None if got is None else got * 1e6
            else:
                got = values.get(ctx.probe(dev, var[0].lower()).lower())
                got = None if got is None else got * 1e6
            if got is None or abs(got - want) > OVERRIDE_REL_TOL * abs(want):
                mismatches.append(f"{var}->{dev}: wanted {want}, simulated {got}")
    return mismatches


def _ac_trace(workdir: Path) -> dict:
    header, rows = read_wrdata(workdir / "ac.txt")
    if header[:1] != ["frequency"] or header[1:] != ["v(opout)", "v(opout)", "v(signal_in)", "v(signal_in)"]:
        raise ValueError("ac.txt: unexpected columns")
    freq, re_, im_ = [], [], []
    for f, vo_r, vo_i, vi_r, vi_i in rows:
        vin = complex(vi_r, vi_i)
        a = -complex(vo_r, vo_i) / vin      # open-loop A = vout / (vinp - vinn), drive on vinn
        freq.append(f)
        re_.append(a.real)
        im_.append(a.imag)
    return {"frequency_hz": freq, "gain_real": re_, "gain_imag": im_}


def collect_results(design_sample: dict, run_result: dict, config: dict, ctx: CircuitContext,
                    run_context: dict) -> dict:
    """Return strict normalized JSON expected by ResultValidator.validate().

    `run_context` carries run-level provenance: run_id, ngspice_version, source hashes and
    the AC sign-calibration result from preflight.
    """
    sample_dir = Path(run_result["sample_dir"])
    dc_run, ac_run = run_result["dc"], run_result["ac"]
    cc = config["circuit_conditions"]
    dc = {"returncode": dc_run.get("returncode"), "converged": dc_run.get("converged"),
          "solution_present": dc_run.get("solution_present", False),
          "status_reason": dc_run.get("status_reason"), "recovery_used": dc_run.get("recovery_used", []),
          "attempt_id": dc_run.get("attempt_id"), "n_attempts": dc_run.get("n_attempts"),
          "runtime_s": dc_run.get("runtime_s")}
    collection = {"problems": [], "override_mismatches": []}
    devices = {name: {"type": mos.type, **{f: None for f in FIELDS}} for name, mos in ctx.subckt.mosfets.items()}
    op_temp = None
    power = {"source": "VVDDdc", "instance": DC_INSTANCE, "temperature_c": None,
             "supply_voltage_v": None, "supply_current_a": None}

    if dc["converged"] is True and dc["solution_present"]:
        try:
            values = read_dc_solution(sample_dir / dc_run["workdir"], ctx,
                                      config["sampling"]["variables"]["Ibias_uA"]["spice_parameter"])
        except (ValueError, OSError) as exc:
            values = None
            collection["problems"].append(f"dc_solution_unreadable: {exc}")
        if values is not None:
            mismatches = _override_check(values, design_sample, config, ctx)
            collection["override_mismatches"] = mismatches
            if mismatches:
                # The solution is not demonstrably for this design: treat DC as unverified.
                dc.update(converged=None, solution_present=False, status_reason="override_check_failed")
            else:
                devices, problems = _devices(values, ctx)
                collection["problems"] += problems
                op_temp = _finite(values.get("v(tprobe)"))
                power.update(temperature_c=op_temp, supply_voltage_v=_finite(values.get(f"v({DC_INSTANCE_NETS[1]})")),
                             supply_current_a=_finite(values.get("i(vvdddc)")))
        else:
            dc.update(converged=None, solution_present=False, status_reason="dc_solution_unreadable")

    ac = {"trace_kind": "open_loop_gain",
          "feedback_sign_calibrated": bool(run_context.get("ac_sign_calibrated")),
          "frequency_hz": [], "gain_real": [], "gain_imag": []}
    ac_sim = {"returncode": ac_run.get("returncode"), "completed": bool(ac_run.get("completed")),
              "status_reason": ac_run.get("status_reason"), "attempt_id": ac_run.get("attempt_id"),
              "n_attempts": ac_run.get("n_attempts"), "runtime_s": ac_run.get("runtime_s")}
    if ac_sim["completed"]:
        try:
            ac.update(_ac_trace(sample_dir / ac_run["workdir"]))
        except (ValueError, OSError, ZeroDivisionError) as exc:
            ac_sim.update(completed=False, status_reason=f"ac_trace_unreadable: {exc}")

    return {
        "sample_id": design_sample["sample_id"],
        "split": design_sample["split"],
        "inputs": dict(design_sample["inputs"]),
        "simulation": {"dc": dc, "ac": ac_sim},
        "operating_point": {"instance": DC_INSTANCE, "temperature_c": op_temp, "devices": devices},
        "ac": ac,
        "power": power,
        "collection": collection,
        "provenance": {
            "data_origin": DATA_ORIGIN,
            "source_kind": DATA_ORIGIN,
            "dataset_mode": config["project"]["dataset_mode"],
            "run_id": run_context["run_id"],
            "ngspice_version": run_context.get("ngspice_version"),
            "pdk_corner": config["sources"]["pdk_corner"],
            "analoggym_commit": run_context.get("analoggym_commit"),
            "netlist_sha256": ctx.netlist_sha256,
            "testbench_sha256": run_context.get("testbench_sha256"),
            "dc_netlist_sha256": run_result["jobs"]["dc"]["sha256"],
            "ac_netlist_sha256": run_result["jobs"]["ac"]["sha256"],
            "parameters_sha256": run_result.get("parameters_sha256"),
            "temperature_setting_c": float(cc["temperature_c"]),
            "artifacts": {"sample_dir": run_result.get("sample_dir_rel"),
                          "dc_workdir": dc_run.get("workdir"), "ac_workdir": ac_run.get("workdir")},
        },
    }


def dc_reuse_check(variant_workdir: Path, dc_values: dict[str, float], ctx: CircuitContext, tol_v: float) -> dict:
    """Compare the AC job's own operating point (xop1, this variant's C0/C1/R0) with the
    design's DC solution (xop5). Agreement shows the DC result is reusable for this variant."""
    _, pairs = ac_dc_check(ctx)
    try:
        ac_op = _read_single_row(variant_workdir / DC_CHECK_FILE, [a for a, _ in pairs])
    except (ValueError, OSError) as exc:
        return {"passed": False, "max_abs_diff_v": None, "worst_node": None, "reason": f"unreadable: {exc}"}
    diffs = {a: abs(ac_op[a] - dc_values[d]) for a, d in pairs if d in dc_values}
    if len(diffs) != len(pairs):
        return {"passed": False, "max_abs_diff_v": None, "worst_node": None, "reason": "dc_solution_incomplete"}
    worst = max(diffs, key=diffs.get)
    return {"passed": diffs[worst] <= tol_v, "max_abs_diff_v": diffs[worst], "worst_node": worst,
            "n_nodes": len(diffs), "tolerance_v": tol_v, "reason": None if diffs[worst] <= tol_v else "dc_reuse_mismatch"}


def collect_variant(design_normalized: dict, dc_values: dict[str, float], variant: dict, ac_run: dict,
                    config: dict, ctx: CircuitContext, variant_dir_rel: str, ac_netlist_sha256: str) -> dict:
    """Normalized record of one compensation variant: the design's DC evidence, operating
    point and power (reused), plus this variant's AC trace. Ten inputs."""
    rec = copy.deepcopy(design_normalized)
    workdir = Path(ac_run["variant_dir"]) / ac_run.get("workdir", "")
    rec["sample_id"] = f"{variant['design_id']}_{variant['compensation_id']}"
    rec["design_id"] = variant["design_id"]
    rec["compensation_id"] = variant["compensation_id"]
    rec["inputs"] = {**design_normalized["inputs"], **variant["inputs"]}
    rec["sampling_metadata"] = {**variant["sampling_metadata"], "kind": variant["kind"]}
    ac_sim = {"returncode": ac_run.get("returncode"), "completed": bool(ac_run.get("completed")),
              "status_reason": ac_run.get("status_reason"), "attempt_id": ac_run.get("attempt_id"),
              "n_attempts": ac_run.get("n_attempts"), "runtime_s": ac_run.get("runtime_s")}
    rec["ac"] = {**rec["ac"], "frequency_hz": [], "gain_real": [], "gain_imag": []}
    reuse = {"passed": False, "reason": "ac_not_completed"}
    if ac_sim["completed"]:
        reuse = dc_reuse_check(workdir, dc_values, ctx, float(config["compensation"]["dc_reuse_tolerance_v"]))
        if not reuse["passed"]:
            ac_sim.update(completed=False, status_reason=f"dc_reuse_check_failed: {reuse['reason']}")
        else:
            try:
                rec["ac"].update(_ac_trace(workdir))
            except (ValueError, OSError, ZeroDivisionError) as exc:
                ac_sim.update(completed=False, status_reason=f"ac_trace_unreadable: {exc}")
    rec["simulation"] = {**rec["simulation"], "ac": ac_sim}
    rec["dc_reuse"] = reuse
    rec["provenance"] = {**rec["provenance"], "ac_netlist_sha256": ac_netlist_sha256,
                         "artifacts": {**rec["provenance"].get("artifacts", {}), "variant_dir": variant_dir_rel,
                                       "ac_workdir": ac_run.get("workdir")}}
    return rec
