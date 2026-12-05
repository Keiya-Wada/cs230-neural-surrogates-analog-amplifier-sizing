"""Load, interpolate and validate the generator YAML.

The returned dict is the YAML content with ${VAR} placeholders expanded, plus a
`_meta` section holding resolved absolute paths and hashes. `${RUN_ID}` is left
in place; the pipeline substitutes it once a run ID exists.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path

import yaml

INPUT_NAMES = ["W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA"]
# SKY130 sky130_fd_pr__{n,p}fet_01v8 model bins start at W = 0.42 um (0.36 um for some nfet bins)
# and L = 0.15 um; 100 um is the upper end of both.
MIN_W_UM, MIN_L_UM, MAX_WL_UM = 0.42, 0.15, 100.0
SAMPLING_METHODS = {"latin_hypercube", "uniform_random"}
# Sampling keys that are allowed; anything else (e.g. an input file) is rejected.
SAMPLING_KEYS = {"n_samples", "method", "seed", "input_source", "enforce_device_geometry_constraints",
                 "geometry_grid_um", "current_grid_uA", "variables"}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    pass


def find_project_root(start: Path) -> Path:
    for d in [start, *start.parents]:
        if (d / "pyproject.toml").is_file() and (d / "src" / "analoggym_generator").is_dir():
            return d
    raise ConfigError(f"cannot find the generator project root above {start}")


def read_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip("'\"")
    return env


def _interpolate(value, env: dict[str, str], missing: set[str]):
    if isinstance(value, dict):
        return {k: _interpolate(v, env, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, env, missing) for v in value]
    if not isinstance(value, str):
        return value

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        if name == "RUN_ID":
            return m.group(0)
        if env.get(name):
            return env[name]
        if default is not None:
            return default
        missing.add(name)
        return m.group(0)

    return _VAR.sub(sub, value)


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _set_dotted(cfg: dict, dotted: str, value) -> None:
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: dict | None = None, environ: dict | None = None) -> dict:
    """Resolve YAML, paths/env vars, validate the seven-variable schema.

    `overrides` maps dotted keys to values (e.g. {"sampling.n_samples": 10} for a pilot);
    they are applied before validation and recorded in `_meta.overrides`.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    root = find_project_root(path.parent)
    env = {**read_dotenv(root / ".env"), **(os.environ if environ is None else environ)}
    cfg = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ConfigError("configuration must be a YAML mapping")
    for k, v in (overrides or {}).items():
        _set_dotted(cfg, k, v)
    missing: set[str] = set()
    cfg = _interpolate(cfg, env, missing)
    errors = validate_config(cfg)
    if missing:
        errors.append(f"unset environment variables: {sorted(missing)} (set them or add them to {root / '.env'})")
    if errors:
        raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(errors))
    cfg["_meta"] = {
        "config_path": str(path),
        "project_root": str(root),
        "generator_yaml_sha256": hashlib.sha256(raw).hexdigest(),
        "overrides": dict(overrides or {}),
        "resolved_config_sha256": canonical_sha256(cfg),
        "paths": resolve_paths(cfg, root),
    }
    return cfg


def resolve_paths(cfg: dict, root: Path) -> dict[str, str]:
    src = cfg["sources"]

    def under(base: Path, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (base / q)

    ag = under(root, src["analoggym_root"]).resolve()
    pdk = under(root, src["pdk_root"]).resolve()
    corner_lib = under(pdk, src.get("pdk_model_lib", "libs.tech/ngspice/corners/{corner}.spice")
                       .format(corner=src["pdk_corner"]))
    exe = cfg["simulation"]["executable"]
    exe_path = under(root, exe) if ("/" in exe or "\\" in exe) else Path(exe)
    return {
        "analoggym_root": str(ag),
        "circuit_netlist": str(under(ag, src["circuit_netlist"])),
        "design_variables": str(under(ag, src["design_variables"])),
        "testbench": str(under(ag, src["testbench"])),
        "pdk_root": str(pdk),
        "pdk_model_lib": str(corner_lib),
        "ngspice": str(exe_path),
        "validator_policy": str(under(root, cfg["validation"]["policy_file"])),
        "templates": str(root / "templates"),
        "outputs_root_template": str(under(root, cfg["outputs"]["root"])),
    }


def validate_config(cfg: dict) -> list[str]:
    errors: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    for section in ("project", "sources", "circuit_conditions", "sampling", "simulation",
                    "collection", "validation", "outputs", "splits"):
        if not isinstance(cfg.get(section), dict):
            errors.append(f"missing section '{section}'")
    if errors:
        return errors
    p, s, out, sp = cfg["project"], cfg["sampling"], cfg["outputs"], cfg["splits"]
    need(p.get("dataset_mode") == "from_scratch", "project.dataset_mode must be 'from_scratch'")
    need(s.get("input_source") == "sampler_only", "sampling.input_source must be 'sampler_only'")
    extra = set(s) - SAMPLING_KEYS
    need(not extra, f"unsupported sampling keys {sorted(extra)}: designs can only come from the sampler")
    need(isinstance(s.get("n_samples"), int) and s["n_samples"] > 0, "sampling.n_samples must be a positive integer")
    need(isinstance(s.get("seed"), int), "sampling.seed must be an integer")
    need(s.get("method") in SAMPLING_METHODS, f"sampling.method must be one of {sorted(SAMPLING_METHODS)}")
    variables = s.get("variables") or {}
    need(list(variables) == INPUT_NAMES, f"sampling.variables must be exactly {INPUT_NAMES} in this order")
    for name, v in variables.items():
        lo, hi = v.get("min"), v.get("max")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (lo, hi)) or not 0 < lo < hi:
            errors.append(f"{name}: need finite 0 < min < max")
            continue
        need(isinstance(v.get("spice_parameter"), str), f"{name}: spice_parameter missing")
        need(isinstance(v.get("applies_to"), list) and v["applies_to"], f"{name}: applies_to missing")
        need(v.get("scale", "linear") in ("linear", "log"), f"{name}: scale must be linear or log")
        if s.get("enforce_device_geometry_constraints", True) and name != "Ibias_uA":
            low = MIN_W_UM if name.startswith("W") else MIN_L_UM
            need(lo >= low and hi <= MAX_WL_UM, f"{name}: range [{lo}, {hi}] outside SKY130 01v8 limits [{low}, {MAX_WL_UM}] um")
    cc = cfg["circuit_conditions"]
    for key in ("vdd_v", "temperature_c", "vcm_v", "cload_f"):
        need(isinstance(cc.get(key), (int, float)), f"circuit_conditions.{key} must be numeric")
    for key in ("cload_source", "vcm_source"):
        need(cc.get(key, "testbench") in ("testbench", "design_variables"),
             f"circuit_conditions.{key} must be testbench or design_variables")
    need("vcm_ratio" not in cc, "circuit_conditions.vcm_ratio is replaced by vcm_v (volts) + vcm_source")
    sim = cfg["simulation"]
    need(isinstance(sim.get("run_timeout_seconds"), (int, float)) and sim["run_timeout_seconds"] > 0,
         "simulation.run_timeout_seconds must be positive")
    need(int(sim.get("retries", {}).get("max_attempts", 1)) >= 1, "simulation.retries.max_attempts must be >= 1")
    ac = sim.get("ac", {})
    need(ac.get("sweep") == "dec", "simulation.ac.sweep must be 'dec'")
    f_lo, f_hi = ac.get("start_hz"), ac.get("stop_hz")
    need(all(isinstance(x, (int, float)) for x in (f_lo, f_hi)) and 0 < f_lo < f_hi,
         "simulation.ac: need numeric 0 < start_hz < stop_hz (write 1.0e+9, not 1.0e9, in YAML)")
    need(isinstance(ac.get("points_per_decade"), int) and ac["points_per_decade"] >= 10,
         "simulation.ac.points_per_decade must be an integer >= 10")
    need(isinstance(sim.get("dc", {}).get("extra_options", []), list), "simulation.dc.extra_options must be a list")
    val = cfg["validation"]
    need(val.get("performance_spec_filter") is False, "validation.performance_spec_filter must be false")
    need(val.get("regression_policy") == "all_four_trusted", "validation.regression_policy must be 'all_four_trusted'")
    nmc = val.get("near_multiple_crossing")     # 2026-11-28: overrides the policy's ac.near_multiple_crossing rule
    if nmc is not None:
        if not isinstance(nmc, dict):
            errors.append("validation.near_multiple_crossing must be a mapping")
        else:
            extra = set(nmc) - {"enabled", "margin_db", "turning_point_tolerance_db"}
            need(not extra, f"validation.near_multiple_crossing: unsupported keys {sorted(extra)}")
            need(isinstance(nmc.get("enabled"), bool), "validation.near_multiple_crossing.enabled must be true or false")
            need(not nmc.get("enabled") or "margin_db" in nmc,
                 "validation.near_multiple_crossing.margin_db is required when the rule is enabled")
            for key in ("margin_db", "turning_point_tolerance_db"):
                v = nmc.get(key, 0.0)
                need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0,
                     f"validation.near_multiple_crossing.{key} must be a finite number >= 0")
    need("${RUN_ID}" in str(out.get("root", "")), "outputs.root must contain ${RUN_ID}")
    need(out.get("require_new_run_directory") is True and out.get("refuse_append_to_existing") is True,
         "outputs must require a new run directory and refuse appends")
    need(out.get("resume_existing_run") is False, "outputs.resume_existing_run is not implemented; keep it false")
    need(out.get("run_id_strategy") == "timestamp_plus_config_hash",
         "outputs.run_id_strategy must be 'timestamp_plus_config_hash'")
    need(out.get("keep_raw", "all") in ("all", "failed"), "outputs.keep_raw must be 'all' or 'failed'")
    root_str = str(out.get("root", "")).replace("\\", "/")
    need("examples/" not in root_str and not root_str.startswith("validator/"),
         "outputs.root must not point into examples/ or validator/")
    fr = [sp.get(k) for k in ("train", "val", "test")]
    need(all(isinstance(x, (int, float)) and x >= 0 for x in fr) and abs(sum(fr) - 1) < 1e-9,
         "splits.train/val/test must be non-negative and sum to 1")
    need(sp.get("assign_once_before_filtering") is True, "splits.assign_once_before_filtering must be true")
    comp = cfg.get("compensation")
    if comp is not None and not isinstance(comp, dict):
        errors.append("compensation must be a mapping")
    elif comp and comp.get("enabled"):
        from .compensation import config_errors   # local import: compensation imports this module
        errors += config_errors(comp)
    need(isinstance(sp.get("seed"), int), "splits.seed must be an integer")
    return errors


def public_config(cfg: dict) -> dict:
    """Config without `_meta` (what gets hashed/frozen into the run)."""
    c = copy.deepcopy(cfg)
    c.pop("_meta", None)
    return c
