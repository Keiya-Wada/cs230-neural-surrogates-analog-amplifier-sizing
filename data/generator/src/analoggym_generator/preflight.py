"""Verify the pinned source, testbench, PDK, simulator and policy before any sampling."""
from __future__ import annotations

import cmath
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import spice
from .config_loader import INPUT_NAMES
from .netlist_builder import (AC_NETLIST, circuit_context, render_ac, sha256_file, spice_path)
from .ngspice_runner import _ac_status, _execute, expected_ac_points, read_wrdata

CALIBRATION = {"a0": 1000.0, "fp_hz": 1e3, "max_db_error": 0.01, "max_phase_error_deg": 0.1}


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def resolve_executable(exe: str) -> str | None:
    """Path to the executable (a file path, or a name looked up on PATH)."""
    return str(Path(exe)) if Path(exe).is_file() else shutil.which(exe)


def ngspice_version(exe: str) -> str | None:
    try:
        out = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=30, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"ngspice-(\S+)", out.stdout + out.stderr)
    return m.group(1) if m else None


def _testbench_instances(text: str) -> dict[str, list[str]]:
    return {l.split()[0].lower(): [t.lower() for t in l.split()[1:]]
            for l in spice.logical_lines(text) if l[:1].lower() in "xlcv"}


def calibrate_ac_sign(cfg: dict, workdir: Path) -> dict:
    """Run the AC testbench with an ideal single-pole amplifier and compare with theory.

    Passing proves A(jw) = -v(opout)/v(signal_in) has the expected sign and phase
    convention for this bench, which is what `feedback_sign_calibrated` asserts.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    ideal = Path(cfg["_meta"]["paths"]["templates"]) / "ideal_amp_calibration.sp"
    netlist = render_ac({"sample_id": "CALIBRATION"}, cfg, None,
                        includes=f'.include "{spice_path(ideal)}"', subckt="ideal_amp_calibration")
    (workdir / AC_NETLIST).write_text(netlist, encoding="utf-8")
    rec = _execute(cfg["_meta"]["paths"]["ngspice"], workdir, AC_NETLIST, float(cfg["simulation"]["run_timeout_seconds"]))
    status = _ac_status(rec, workdir, expected_ac_points(cfg))
    result = {"passed": False, "workdir": str(workdir), **CALIBRATION, "status": status}
    if not status["completed"]:
        result["reason"] = f"calibration AC run failed: {status['status_reason']}"
        return result
    _, rows = read_wrdata(workdir / "ac.txt")
    db_err = ph_err = 0.0
    for f, vo_r, vo_i, vi_r, vi_i in rows:
        a = -complex(vo_r, vo_i) / complex(vi_r, vi_i)
        ref = CALIBRATION["a0"] / complex(1.0, f / CALIBRATION["fp_hz"])
        db_err = max(db_err, abs(20 * math.log10(abs(a) / abs(ref))))
        ph_err = max(ph_err, abs(math.degrees(cmath.phase(a / ref))))
    result.update(max_db_error_observed=db_err, max_phase_error_deg_observed=ph_err,
                  passed=db_err <= CALIBRATION["max_db_error"] and ph_err <= CALIBRATION["max_phase_error_deg"])
    if not result["passed"]:
        result["reason"] = "ideal amplifier response does not match A0/(1+jf/fp)"
    return result


_INCLUDE = re.compile(r"""^\s*\.(?:include|inc|lib)\s+["']?([^"'\s]+)["']?""", re.I)


def model_file_set(entry: Path, pdk_root: Path) -> dict:
    """SHA256 of every model file ngspice reads from the corner library (follows .include/.lib).

    The combined hash identifies the exact SKY130 model version used by the run.
    """
    seen: dict[str, str] = {}
    stack = [Path(entry).resolve()]
    missing: list[str] = []
    while stack:
        f = stack.pop()
        key = f.relative_to(pdk_root.resolve()).as_posix() if f.is_relative_to(pdk_root.resolve()) else f.as_posix()
        if key in seen:
            continue
        if not f.is_file():
            missing.append(key)
            continue
        data = f.read_bytes()
        seen[key] = hashlib.sha256(data).hexdigest()
        for line in data.decode("utf-8", errors="replace").splitlines():
            m = _INCLUDE.match(line)
            if m:
                stack.append((f.parent / m.group(1)).resolve())
    combined = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(seen.items())).encode()).hexdigest()
    return {"combined_sha256": combined, "n_files": len(seen), "missing": sorted(missing), "files": dict(sorted(seen.items()))}


def _compensation_checks(config: dict, ctx, errors: list[str]) -> dict:
    """C0/C1/R0 parameters set exactly those elements, and the DC operating point cannot
    depend on them: R0's inner node may touch only capacitors and R0 itself."""
    comp = config["compensation"]
    seven = {v["spice_parameter"] for v in config["sampling"]["variables"].values()}
    specs = {"C0": comp["capacitors"]["C0"], "C1": comp["capacitors"]["C1"], "R0": comp["resistor"]["R0"]}
    for name, spec in specs.items():
        param = spec["spice_parameter"]
        users = sorted(n for n, t in ctx.subckt.elements.items() if param in " ".join(t[3:]))
        users += sorted(n for n, m in ctx.subckt.mosfets.items() if param in " ".join(m.params.values()))
        if param not in ctx.defaults:
            errors.append(f"compensation {name}: {param} is not a design variable of the netlist")
        elif param in seven:
            errors.append(f"compensation {name}: {param} is already one of the seven sampled inputs")
        elif users != [name.lower()]:
            errors.append(f"compensation {name}: {param} is used by {users}, expected only element {name.lower()}")
    if comp["resistor"]["R0"]["gm_device"].lower() not in ctx.subckt.mosfets:
        errors.append(f"compensation gm_device {comp['resistor']['R0']['gm_device']} is not in the netlist")
    r0 = ctx.subckt.elements.get("r0")
    if r0 is None:
        errors.append("netlist has no element R0")
        return {"dc_independent_topology": False}
    nets_r0 = [t.lower() for t in r0[1:3]]
    for net in nets_r0:
        touching = [n for n, t in ctx.subckt.elements.items() if net in (x.lower() for x in t[1:3])]
        touching += [n for n, m in ctx.subckt.mosfets.items() if net in m.nets]
        if net not in ctx.subckt.ports and all(n == "r0" or n.startswith("c") for n in touching):
            return {"dc_independent_topology": True, "isolated_node": net, "elements_on_node": sorted(touching)}
    errors.append("R0 has no node touched only by capacitors: the DC operating point may depend on R0")
    return {"dc_independent_topology": False}


def run_preflight(config: dict, workdir: str | Path | None = None, run_calibration: bool = True) -> dict:
    """Validate pinned source/bench/PDK, netlist manifest and simulator availability."""
    errors: list[str] = []
    warnings: list[str] = []
    paths = config["_meta"]["paths"]
    hashes: dict[str, str] = {}
    info: dict = {"errors": errors, "warnings": warnings, "source_hashes": hashes}

    for key in ("circuit_netlist", "design_variables", "testbench", "pdk_model_lib", "validator_policy"):
        if not Path(paths[key]).is_file():
            errors.append(f"{key} not found: {paths[key]}")
        else:
            hashes[key] = sha256_file(paths[key])
    exe = resolve_executable(paths["ngspice"])
    if exe is None:
        errors.append(f"ngspice executable not found: {paths['ngspice']} (set NGSPICE_BIN)")
    else:
        paths["ngspice"] = exe
        info["ngspice_version"] = ngspice_version(exe)
        if info["ngspice_version"] is None:
            errors.append(f"could not read the ngspice version from {exe} -v")
    if errors:
        return {**info, "passed": False}

    # Pinned AnalogGym revision.
    root = Path(paths["analoggym_root"])
    head = _git(root, "rev-parse", "HEAD")
    expected = str(config["sources"]["expected_analoggym_commit"])
    info["analoggym_commit"] = head
    if head is None:
        errors.append(f"{root} is not a git checkout; cannot confirm commit {expected}")
    elif not head.startswith(expected):
        errors.append(f"AnalogGym checkout is at {head[:12]}, expected {expected}")
    elif _git(root, "status", "--porcelain", "--untracked-files=no"):
        warnings.append("AnalogGym checkout has local modifications to tracked files")

    # Netlist vs. validator manifest (all 24 devices, polarity and D/G/S/B nets).
    from result_validator import load_config as load_policy, validate_netlist
    policy = load_policy(paths["validator_policy"])
    info["validator_policy_version"] = policy["policy_version"]
    try:
        info["netlist_check"] = validate_netlist(paths["circuit_netlist"], policy)
    except ValueError as exc:
        errors.append(str(exc))
    ctx = circuit_context(config)
    if ctx.subckt.name != config["project"]["circuit"].lower():
        errors.append(f"subckt is {ctx.subckt.name}, config circuit is {config['project']['circuit']}")
    if sorted(ctx.subckt.mosfets) != sorted(config["collection"]["device_names"]):
        errors.append("collection.device_names does not match the netlist devices")

    # The seven parameters must drive exactly the configured devices/source.
    for var in INPUT_NAMES:
        spec = config["sampling"]["variables"][var]
        param = spec["spice_parameter"]
        if param not in ctx.defaults:
            errors.append(f"{var}: {param} is not a design variable referenced by the netlist")
            continue
        if var == "Ibias_uA":
            users = sorted(n for n, t in ctx.subckt.elements.items() if param in " ".join(t[3:]))
            users += sorted(n for n, m in ctx.subckt.mosfets.items() if param in " ".join(m.params.values()))
        else:
            key = var[0].lower()
            users = sorted(n for n, m in ctx.subckt.mosfets.items() if param in m.params.get(key, ""))
            other = sorted(n for n, m in ctx.subckt.mosfets.items()
                           if param in " ".join(v for k, v in m.params.items() if k != key))
            if other:
                errors.append(f"{var}: {param} also appears in other parameters of {other}")
        if users != sorted(d.lower() for d in spec["applies_to"]):
            errors.append(f"{var}: {param} is used by {users}, config says {spec['applies_to']}")

    if config.get("compensation", {}).get("enabled"):
        info["compensation_check"] = _compensation_checks(config, ctx, errors)

    # Fixed conditions vs. the pinned testbench and the validator policy.
    tb_text = spice.read_text(Path(paths["testbench"]))
    tb_params = spice.parse_params(tb_text)
    cc = config["circuit_conditions"]
    dv_params = spice.parse_params(spice.read_text(Path(paths["design_variables"])))
    # The pinned sources disagree on CL and VCM: TB_Amplifier_ACDC.cir uses PARAM_CLOAD = 500 pF
    # and VCM_ratio = 0.25 (0.45 V at 1.8 V); the amplifier's design-variables file lists
    # CLOAD = 10 pF and VCM = 300 mV. cload_source / vcm_source pick the reference.
    tb_params = {**tb_params}
    try:   # the testbench gives VCM as a ratio of the supply
        tb_params["VCM_V"] = str(spice.spice_number(tb_params["VCM_ratio"]) * spice.spice_number(tb_params["supply_voltage"]))
    except (KeyError, ValueError):
        pass
    cload_source = cc.get("cload_source", "testbench")
    vcm_source = cc.get("vcm_source", "testbench")
    checks = [("vdd_v", "testbench", tb_params, "supply_voltage"),
              ("vcm_v", vcm_source, tb_params if vcm_source == "testbench" else dv_params,
               "VCM_V" if vcm_source == "testbench" else "VCM"),
              ("cload_f", cload_source, tb_params if cload_source == "testbench" else dv_params,
               "PARAM_CLOAD" if cload_source == "testbench" else "CLOAD")]
    tb_values = {}
    for key, source, params, src_key in checks:
        try:
            tb_values[key] = spice.spice_number(params[src_key])
        except (KeyError, ValueError):
            tb_values[key] = None
        if not cc.get("reference_bench_verified") and (tb_values[key] is None or
                                                       not math.isclose(tb_values[key], float(cc[key]), rel_tol=1e-9)):
            errors.append(f"circuit_conditions.{key}={cc[key]} differs from {source} {src_key}={params.get(src_key)}")
    tb_values.update(cload_source=cload_source, vcm_source=vcm_source)
    for name, tb_key in (("testbench_PARAM_CLOAD_f", "PARAM_CLOAD"), ("design_variables_CLOAD_f", "CLOAD"),
                         ("testbench_VCM_v", "VCM_V"), ("design_variables_VCM_v", "VCM")):
        src = tb_params if name.startswith("testbench") else dv_params
        tb_values[name] = spice.spice_number(src[tb_key]) if tb_key in src else None
    info["testbench_values"] = tb_values
    inst = _testbench_instances(tb_text)
    for name, nets in (("xop1", ["vss", "vdd", "opout_dc", "opin", "opout"]),
                       ("xop5", ["vss", "vdddc", "vout6", "opin", "vout6"])):
        if inst.get(name, [])[:5] != nets:
            errors.append(f"testbench {name} connectivity differs from the rendered jobs: {inst.get(name)}")
        elif inst[name][5] != ctx.subckt.name:
            warnings.append(f"pinned testbench instantiates {inst[name][5]} in {name}; rendered jobs use {ctx.subckt.name}")
    for name, value in (("lfb", "1t"), ("cin", "1t")):
        if inst.get(name, [None] * 3)[2] != value:
            errors.append(f"testbench {name} is not {value}: {inst.get(name)}")

    op, pw, acp = policy["operating_point"], policy["power"], policy["ac"]
    if not math.isclose(float(op["expected_temperature_c"]), float(cc["temperature_c"])):
        errors.append("temperature_c differs from the validator policy")
    if not math.isclose(float(pw["expected_supply_voltage_v"]), float(cc["vdd_v"])):
        errors.append("vdd_v differs from the validator policy")
    if op["expected_instance"].lower() != config["collection"]["dc_op_instance"].lower():
        errors.append("collection.dc_op_instance differs from the validator policy")
    ac = config["simulation"]["ac"]
    if 1.0 / int(ac["points_per_decade"]) > float(acp["max_log10_frequency_step"]):
        errors.append("AC points_per_decade is coarser than the validator allows")
    if float(ac["start_hz"]) > float(acp["max_low_frequency_hz"]):
        errors.append("AC start_hz is above the validator's low-frequency gain point")
    if expected_ac_points(config) < int(acp["min_points"]):
        errors.append("AC sweep has fewer points than the validator requires")

    if run_calibration and not errors:
        wd = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="agx_preflight_"))
        info["ac_calibration"] = calibrate_ac_sign(config, wd / "ac_calibration")
        if not info["ac_calibration"]["passed"]:
            errors.append(f"AC sign calibration failed: {info['ac_calibration'].get('reason')}")
    info["ac_sign_calibrated"] = bool(info.get("ac_calibration", {}).get("passed"))
    # Exact SKY130 model version: every file ngspice reads from the corner library, plus the
    # AnalogGym-distributed PDK archive it was unpacked from (if present in the checkout).
    models = model_file_set(Path(paths["pdk_model_lib"]), Path(paths["pdk_root"]))
    hashes["pdk_model_set"] = models
    if models["missing"]:
        errors.append(f"PDK model files referenced but missing: {models['missing'][:5]}")
    zip_path = Path(paths["analoggym_root"]) / "PDK" / "sky130_pdk.zip"
    if zip_path.is_file():
        hashes["analoggym_pdk_zip"] = sha256_file(zip_path)
    hashes["templates"] = {p.name: sha256_file(p) for p in sorted(Path(paths["templates"]).glob("*"))
                           if p.suffix in (".tmpl", ".sp")}
    return {**info, "passed": not errors}
