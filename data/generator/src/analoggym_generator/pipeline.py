"""Orchestrate preflight -> sample -> render -> run -> collect -> validate -> write."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .compensation import (PER_DESIGN_SCHEME, STRATA_SCHEME, sample_variants, sample_variants_across,
                           spice_overrides)
from .config_loader import load_config, public_config
from .dataset_writer import DatasetWriter, write_json_atomic, write_jsonl_atomic
from .netlist_builder import build_netlists, build_variant_netlist, circuit_context, dc_wrdata_lines
from .ngspice_runner import run_ac_variant, run_ngspice
from .preflight import _git, run_preflight
from .result_collector import collect_results, collect_variant, read_dc_solution
from .sampler import sample_designs


class PreflightError(RuntimeError):
    pass


def make_run_id(cfg: dict, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%SZ}_{cfg['_meta']['resolved_config_sha256'][:10]}"


def create_run_dir(cfg: dict, run_id: str) -> Path:
    run_dir = Path(cfg["_meta"]["paths"]["outputs_root_template"].replace("${RUN_ID}", run_id))
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists, refusing to reuse it: {run_dir}")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    return run_dir


def _prune_successes(cfg: dict) -> bool:
    return cfg["outputs"].get("keep_raw", "all") == "failed"


def prune_data_files(directory: Path, skip: str | None = "comp") -> int:
    """keep_raw: failed -> delete the simulator output tables (*.txt) of a successful unit.
    Netlists (*.cir) and ngspice logs stay for auditing; every value from the tables is in the
    normalized JSONL, and the netlist reproduces the run."""
    n = 0
    for f in Path(directory).rglob("*.txt"):
        if skip and skip in f.relative_to(directory).parts:
            continue
        f.unlink()
        n += 1
    return n


def compensation_enabled(cfg: dict) -> bool:
    return bool(cfg.get("compensation", {}).get("enabled"))


def _bias_param(cfg: dict) -> str:
    return cfg["sampling"]["variables"]["Ibias_uA"]["spice_parameter"]


def process_variant(design: dict, variant: dict, design_normalized: dict, dc_values: dict, cfg: dict,
                    run_dir: Path, validator) -> tuple[dict, dict]:
    """AC job of one compensation variant, reusing the design's DC solution."""
    ctx = circuit_context(cfg)
    vdir = run_dir / cfg["outputs"]["per_sample_runs"] / design["sample_id"] / "comp" / variant["compensation_id"]
    rel = vdir.relative_to(run_dir).as_posix()
    sha = None
    try:
        built = build_variant_netlist(design, variant, spice_overrides(variant, cfg), cfg, vdir)
        sha = built["sha256"]
        ac_run = run_ac_variant(cfg, vdir, f"{design['sample_id']}-{variant['compensation_id']}")
    except Exception as exc:  # noqa: BLE001 - recorded as an untrusted measurement
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "generator_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        ac_run = {"returncode": None, "completed": False,
                  "status_reason": f"generator_error: {type(exc).__name__}: {exc}"}
    ac_run["variant_dir"] = str(vdir)
    record = collect_variant(design_normalized, dc_values, variant, ac_run, cfg, ctx, rel, sha)
    validated = validator.validate(record)
    keep = not (_prune_successes(cfg) and validated["regression_eligible"])
    record["provenance"]["artifacts"]["raw_retention"] = "kept" if keep else "data_files_pruned"
    if not keep:
        prune_data_files(vdir)
    return record, validated


def process_sample(design: dict, cfg: dict, run_dir: Path, run_context: dict, validator) -> tuple[dict, dict]:
    """Simulate, collect and validate one design. Generator errors become DC-unknown records."""
    ctx = circuit_context(cfg)
    sample_dir = run_dir / cfg["outputs"]["per_sample_runs"] / design["sample_id"]
    rel = sample_dir.relative_to(run_dir).as_posix()
    try:
        built = build_netlists(design, cfg, sample_dir)
        _, dc_files = dc_wrdata_lines(ctx, cfg["sampling"]["variables"]["Ibias_uA"]["spice_parameter"])
        sim = run_ngspice(built["jobs"], cfg, sample_dir, design["sample_id"], dc_files,
                          run_ac=not compensation_enabled(cfg))
        run_result = {**sim, **built, "sample_dir_rel": rel}
    except Exception as exc:  # noqa: BLE001 - recorded as an unlabeled sample, never as label 0
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "generator_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run_result = {"sample_dir": str(sample_dir), "sample_dir_rel": rel,
                      "jobs": {"dc": {"sha256": None}, "ac": {"sha256": None}},
                      "dc": {"returncode": None, "converged": None, "solution_present": False,
                             "status_reason": f"generator_error: {type(exc).__name__}: {exc}"},
                      "ac": {"returncode": None, "completed": False, "status_reason": "skipped_generator_error"}}
    normalized = collect_results(design, run_result, cfg, ctx, run_context)
    validated = validator.validate(normalized)
    # A design "succeeded" when its DC converged and its OP label is known (compensation mode;
    # its DC tables are still needed by the variants, so they are pruned after the run), or when
    # it is regression-eligible (seven-input mode).
    ok = (validated["op_valid_v2"] is not None) if compensation_enabled(cfg) else validated["regression_eligible"]
    keep = not (_prune_successes(cfg) and ok)
    normalized["provenance"]["artifacts"]["raw_retention"] = "kept" if keep else "data_files_pruned"
    if not keep and not compensation_enabled(cfg):
        prune_data_files(sample_dir)
    return normalized, validated


def validator_policy(cfg: dict) -> dict:
    """The validator policy file with the generator's near-multiple-crossing setting applied (2026-11-28).

    `validation.near_multiple_crossing` in the generator config (`enabled`, `margin_db`, optional
    `turning_point_tolerance_db`) overrides `ac.near_multiple_crossing` of the policy file. The policy file must
    already define that rule (measurement policy 2.4.0 or later), so a record never names an older policy for a newer
    gate. Records hash the effective policy (`policy_sha256`), so runs with different margins do not pool."""
    from result_validator import load_config as load_policy
    path = cfg["_meta"]["paths"]["validator_policy"]
    policy = load_policy(path)
    setting = cfg["validation"].get("near_multiple_crossing")
    if setting is not None:
        rule = policy.get("ac", {}).get("near_multiple_crossing")
        if not isinstance(rule, dict):
            raise ValueError(f"validation.near_multiple_crossing is set, but the validator policy {Path(path).name} "
                             f"(measurement policy {policy.get('measurement_policy_version')}) has no "
                             "ac.near_multiple_crossing rule; use validator_v2_4.yaml or later")
        policy["ac"]["near_multiple_crossing"] = {**rule, **setting}
    return policy


def _manifest(cfg: dict, pre: dict, run_id: str, run_dir: Path, status: str, n_designs: int, extra: dict) -> dict:
    s, cc, sp = cfg["sampling"], cfg["circuit_conditions"], cfg["splits"]
    root = Path(cfg["_meta"]["project_root"])
    return {
        "dataset_name": cfg["project"]["name"],
        "run_id": run_id,
        "status": status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "is_template": False,
        "dataset_mode": cfg["project"]["dataset_mode"],
        "output_run_directory": run_dir.as_posix(),
        "source": {
            "circuit": cfg["project"]["circuit"],
            "analoggym_git_commit": pre.get("analoggym_commit"),
            "expected_analoggym_commit": cfg["sources"]["expected_analoggym_commit"],
            "source_netlist_sha256": pre["source_hashes"].get("circuit_netlist"),
            "design_variables_sha256": pre["source_hashes"].get("design_variables"),
            "reference_testbench_sha256": pre["source_hashes"].get("testbench"),
            "generated_testbench_template_sha256": pre["source_hashes"].get("templates"),
            "pdk_corner": cfg["sources"]["pdk_corner"],
            "pdk_model_lib": cfg["_meta"]["paths"]["pdk_model_lib"],
            "pdk_model_lib_sha256": pre["source_hashes"].get("pdk_model_lib"),
            "pdk_model_set_sha256": pre["source_hashes"].get("pdk_model_set", {}).get("combined_sha256"),
            "pdk_model_files": pre["source_hashes"].get("pdk_model_set", {}).get("n_files"),
            "pdk_revision": ("AnalogGym PDK/sky130_pdk.zip at commit " + str(pre.get("analoggym_commit"))
                             if pre["source_hashes"].get("analoggym_pdk_zip") else None),
            "analoggym_pdk_zip_sha256": pre["source_hashes"].get("analoggym_pdk_zip"),
        },
        "environment": {
            "ngspice_executable": cfg["_meta"]["paths"]["ngspice"],
            "ngspice_version": pre.get("ngspice_version"),
            "python_version": sys.version.split()[0],
            "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
            "generator_version": cfg["project"]["generator_version"],
            "generator_git_commit": _git(root, "rev-parse", "HEAD"),
        },
        "configuration": {
            "generator_yaml": cfg["_meta"]["config_path"],
            "generator_yaml_sha256": cfg["_meta"]["generator_yaml_sha256"],
            "resolved_config_sha256": cfg["_meta"]["resolved_config_sha256"],
            "overrides": cfg["_meta"]["overrides"],
            "validator_policy_version": pre.get("validator_policy_version"),
            "validator_policy_sha256": pre["source_hashes"].get("validator_policy"),
            "validator_policy_hash_in_records": extra.get("policy_sha256"),
            # effective rule after the generator override (None: policy without the rule, i.e. before 2.4.0)
            "near_multiple_crossing": validator_policy(cfg).get("ac", {}).get("near_multiple_crossing"),
        },
        "sampling": {"seed": s["seed"], "requested_samples": s["n_samples"], "sampled_designs": n_designs,
                     "method": s["method"], "origin": "new_generator_samples_only",
                     "bounds": {k: {"min": v["min"], "max": v["max"], "scale": v.get("scale", "linear")}
                                for k, v in s["variables"].items()}},
        "conditions": {"vdd_v": cc["vdd_v"], "temperature_c": cc["temperature_c"], "vcm_v": cc["vcm_v"], "vcm_source": cc.get("vcm_source"),
                       "cload_source": cc.get("cload_source"),
                       "cload_f": cc["cload_f"], "testbench_values": pre.get("testbench_values")},
        "simulation": {"ac": cfg["simulation"]["ac"], "timeout_s": cfg["simulation"]["run_timeout_seconds"],
                       "retries": cfg["simulation"].get("retries"), "workers": extra.get("workers")},
        "ac_sign_calibration": {k: v for k, v in pre.get("ac_calibration", {}).items() if k not in ("status", "workdir")},
        "preflight": {"passed": pre["passed"], "warnings": pre["warnings"], "netlist_check": pre.get("netlist_check"),
                      "compensation_check": pre.get("compensation_check")},
        "compensation": cfg.get("compensation") if compensation_enabled(cfg) else {"enabled": False},
        "regression_inputs": (["W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA"]
                              + (["C0_pF", "C1_pF", "R0_ohm"] if compensation_enabled(cfg) else [])),
        "split": {"seed": sp["seed"], "train": sp["train"], "val": sp["val"], "test": sp["test"],
                  "assignment_source": "newly_generated_sample_ids"},
        **{k: v for k, v in extra.items() if k not in ("workers", "policy_sha256")},
    }


def generate_dataset(config_path: str, overrides: dict | None = None, workers: int | None = None,
                     preflight_only: bool = False, log=print) -> dict:
    t0 = time.perf_counter()
    cfg = load_config(config_path, overrides)
    with tempfile.TemporaryDirectory(prefix="agx_preflight_") as tmp:
        pre = run_preflight(cfg, workdir=tmp)
        for w in pre["warnings"]:
            log(f"preflight warning: {w}")
        if not pre["passed"]:
            raise PreflightError("preflight failed:\n  - " + "\n  - ".join(pre["errors"]))
        log(f"preflight passed: ngspice {pre['ngspice_version']}, AnalogGym {pre['analoggym_commit'][:7]}, "
            f"AC sign calibration max error {pre['ac_calibration']['max_phase_error_deg_observed']:.2g} deg")
        try:
            validator_policy(cfg)          # the generator's near-crossing setting must fit the policy file
        except ValueError as exc:
            raise PreflightError(f"preflight failed:\n  - {exc}") from exc
        if preflight_only:
            return {"preflight": pre}
        run_id = make_run_id(cfg)
        run_dir = create_run_dir(cfg, run_id)
        shutil.copytree(Path(tmp) / "ac_calibration", run_dir / "preflight" / "ac_calibration")
    write_json_atomic(run_dir / "preflight" / "preflight.json", pre)
    (run_dir / "config.frozen.yaml").write_text(
        yaml.safe_dump(public_config(cfg), sort_keys=False), encoding="utf-8")
    shutil.copyfile(cfg["_meta"]["config_path"], run_dir / "config.source.yaml")

    designs = sample_designs(cfg)
    write_jsonl_atomic(run_dir / cfg["outputs"]["input_samples_jsonl"], designs)
    workers = workers or int(cfg["simulation"].get("workers") or 0) or max(1, (os.cpu_count() or 2) - 1)
    manifest_path = run_dir / cfg["outputs"]["run_manifest_json"]
    write_json_atomic(manifest_path, _manifest(cfg, pre, run_id, run_dir, "running", len(designs), {"workers": workers}))
    log(f"run {run_id}: {len(designs)} new designs, {workers} workers -> {run_dir}")

    from result_validator import ResultValidator
    validator = ResultValidator(validator_policy(cfg))
    run_context = {"run_id": run_id, "ngspice_version": pre["ngspice_version"],
                   "analoggym_commit": pre["analoggym_commit"], "ac_sign_calibrated": pre["ac_sign_calibrated"],
                   "testbench_sha256": pre["source_hashes"].get("testbench")}
    writer = DatasetWriter(run_dir, cfg, run_id, designs)
    status, policy_sha = "failed", None
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = pool.map(lambda d: process_sample(d, cfg, run_dir, run_context, validator), designs)
            op_valid: list[tuple[dict, dict]] = []   # (design, normalized) of OP-valid designs, sample order
            prune_after_run: list[str] = []
            for i, (normalized, validated) in enumerate(results, start=1):
                writer.write_record(normalized, validated)
                policy_sha = validated["policy_sha256"]
                if validated["op_valid_v2"] is True:
                    op_valid.append((designs[i - 1], normalized))
                if normalized["provenance"]["artifacts"].get("raw_retention") == "data_files_pruned":
                    prune_after_run.append(normalized["sample_id"])
                if i % max(1, len(designs) // 20) == 0 or i == len(designs):
                    el = time.perf_counter() - t0
                    log(f"  {i}/{len(designs)}  dc_converged={writer.c['dc_converged']} op_valid={writer.c['op_valid']} "
                        f"regressor={writer.c['regressor_rows']}  {el:.0f}s elapsed, "
                        f"~{el / i * (len(designs) - i):.0f}s left")
            if compensation_enabled(cfg):
                _run_compensation(op_valid, cfg, run_dir, validator, writer, pool, log, t0)
                if _prune_successes(cfg):   # DC tables were needed by the variants until now
                    for sid in prune_after_run:
                        prune_data_files(run_dir / cfg["outputs"]["per_sample_runs"] / sid)
        wall = round(time.perf_counter() - t0, 2)
        summary = writer.finalize({"wall_time_s": wall, "workers": workers})
        status = "complete"
        return {"run_id": run_id, "run_dir": str(run_dir), "summary": summary}
    except BaseException:
        status = "interrupted_or_failed"
        raise
    finally:
        write_json_atomic(manifest_path, _manifest(
            cfg, pre, run_id, run_dir, status, len(designs),
            {"workers": workers, "policy_sha256": policy_sha, "wall_time_s": round(time.perf_counter() - t0, 2),
             "records_written": len(writer.seen)}))


def _run_compensation(op_valid: list[tuple[dict, dict]], cfg: dict, run_dir: Path, validator,
                      writer: DatasetWriter, pool, log, t0: float) -> None:
    """Stage 2: sample C0/C1/R0 variants for OP-valid designs and run one AC job each."""
    comp = cfg["compensation"]
    ctx = circuit_context(cfg)
    limit = comp.get("max_op_valid_designs")
    selected = op_valid if limit is None else op_valid[:int(limit)]
    jobs = []
    gm_dev = comp["resistor"]["R0"]["gm_device"]
    gms = [(design, normalized["operating_point"]["devices"][gm_dev].get("gm_s")) for design, normalized in selected]
    if comp.get("sampling_scheme", PER_DESIGN_SCHEME) == STRATA_SCHEME:
        planned = sample_variants_across(gms, cfg, ctx)      # one LHS per alpha stratum across designs
    else:
        planned = {d["sample_id"]: sample_variants(d, gm, cfg, ctx) for d, gm in gms}
    for design, normalized in selected:
        variants, reason = planned[design["sample_id"]]
        if reason:
            writer.cv[f"designs_without_variants:{reason}"] += 1
            continue
        art = normalized["provenance"]["artifacts"]
        dc_values = read_dc_solution(run_dir / art["sample_dir"] / art["dc_workdir"], ctx, _bias_param(cfg))
        writer.write_variants_planned(variants)
        jobs += [(design, v, normalized, dc_values) for v in variants]
    log(f"compensation: {len(jobs)} AC variants for {len(selected)} of {len(op_valid)} OP-valid designs")
    results = pool.map(lambda j: process_variant(j[0], j[1], j[2], j[3], cfg, run_dir, validator), jobs)
    for i, (record, validated) in enumerate(results, start=1):
        writer.write_variant(record, validated)
        if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
            log(f"  variants {i}/{len(jobs)}  measurement_valid={writer.cv['measurement_valid']} "
                f"regressor={writer.c['regressor_rows']}  {time.perf_counter() - t0:.0f}s elapsed")
