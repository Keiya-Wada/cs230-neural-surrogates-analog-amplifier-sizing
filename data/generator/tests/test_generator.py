"""Generator tests. Unit tests need no simulator; tests marked `ngspice` need the
toolchain configured in .env (they are skipped when it is missing)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from analoggym_generator import config_loader, netlist_builder, ngspice_runner, sampler
from analoggym_generator.config_loader import ConfigError, load_config
from analoggym_generator.dataset_writer import DatasetWriter

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "generator.example.yaml"
ENV = {"SKY130_PDK_ROOT": "/pdk", "NGSPICE_BIN": "ngspice"}


def write_cfg(tmp_path: Path, edit=None) -> Path:
    """Copy of the example config placed inside the project (so the project root resolves)."""
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if edit:
        edit(cfg)
    path = ROOT / "config" / f"_test_{tmp_path.name}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def cfg_file(tmp_path):
    paths = []

    def make(edit=None):
        p = write_cfg(tmp_path, edit)
        paths.append(p)
        return p

    yield make
    for p in paths:
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------- config loader

def test_env_interpolation_defaults_and_overrides(cfg_file, monkeypatch):
    monkeypatch.setattr(config_loader, "read_dotenv", lambda p: {})
    cfg = load_config(cfg_file(), overrides={"sampling.n_samples": 7}, environ=ENV)
    assert cfg["sources"]["pdk_root"] == "/pdk"
    assert cfg["sources"]["analoggym_root"] == "third_party/AnalogGym"      # ${VAR:-default}
    assert cfg["outputs"]["root"] == "data/generated/${RUN_ID}"            # RUN_ID left for the pipeline
    assert cfg["sampling"]["n_samples"] == 7
    assert cfg["_meta"]["overrides"] == {"sampling.n_samples": 7}


def test_missing_environment_variable_is_an_error(cfg_file, monkeypatch):
    monkeypatch.setattr(config_loader, "read_dotenv", lambda p: {})
    with pytest.raises(ConfigError, match="SKY130_PDK_ROOT"):
        load_config(cfg_file(), environ={})


@pytest.mark.parametrize("edit, message", [
    (lambda c: c["sampling"].__setitem__("input_file", "old.csv"), "unsupported sampling keys"),
    (lambda c: c["sampling"].__setitem__("input_source", "csv"), "sampler_only"),
    (lambda c: c["outputs"].__setitem__("root", "examples/${RUN_ID}"), "examples"),
    (lambda c: c["outputs"].__setitem__("resume_existing_run", True), "resume"),
    (lambda c: c["sampling"]["variables"]["W1_um"].__setitem__("min", 0.2), "SKY130"),
    (lambda c: c["validation"].__setitem__("performance_spec_filter", True), "performance_spec_filter"),
    (lambda c: c["splits"].__setitem__("test", 0.5), "sum to 1"),
])
def test_config_guards(cfg_file, edit, message):
    with pytest.raises(ConfigError, match=message):
        load_config(cfg_file(edit), environ=ENV)


# ---------------------------------------------------------------- sampler

def _cfg(n=200, method="latin_hypercube", seed=230, split_seed=230):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["sampling"].update(n_samples=n, method=method, seed=seed)
    cfg["splits"]["seed"] = split_seed
    return cfg


@pytest.mark.parametrize("method", ["latin_hypercube", "uniform_random"])
def test_sampler_is_deterministic_and_in_bounds(method):
    a, b = sampler.sample_designs(_cfg(method=method)), sampler.sample_designs(_cfg(method=method))
    assert a == b
    assert sampler.sample_designs(_cfg(method=method, seed=1)) != a
    variables = _cfg()["sampling"]["variables"]
    for d in a:
        assert list(d["inputs"]) == config_loader.INPUT_NAMES
        for k, x in d["inputs"].items():
            assert variables[k]["min"] <= x <= variables[k]["max"]
            grid = 0.001 if k == "Ibias_uA" else 0.005
            assert abs(x / grid - round(x / grid)) < 1e-6
    assert len({d["sample_id"] for d in a}) == len(a)


def test_latin_hypercube_fills_every_stratum():
    n = 40
    designs = sampler.sample_designs(_cfg(n=n))
    v = _cfg()["sampling"]["variables"]["L1_um"]
    strata = sorted(int((d["inputs"]["L1_um"] - v["min"]) / (v["max"] - v["min"]) * n * 0.999999) for d in designs)
    # One point per stratum, up to grid rounding at stratum edges.
    assert len(set(strata)) >= n - 3


def test_splits_exact_and_independent_of_sampling_seed():
    a = sampler.sample_designs(_cfg(n=1000))
    counts = {s: sum(d["split"] == s for d in a) for s in ("train", "val", "test")}
    assert counts == {"train": 700, "val": 150, "test": 150}
    b = sampler.sample_designs(_cfg(n=1000, seed=99))
    assert [d["split"] for d in a] == [d["split"] for d in b]


# ---------------------------------------------------------------- runner status extraction

def _status(tmp_path, log, files=("sol.txt",), write=True, **rec):
    if write:
        (tmp_path / "sol.txt").write_text("vss v(tprobe)\n 0 25\n", encoding="utf-8")
    base = {"returncode": 0, "timed_out": False, "launch_error": None, "runtime_s": 0.1, "log": "ngspice.log"}
    return ngspice_runner._dc_status({**base, **rec, "_log_text": log}, tmp_path, list(files))


def test_dc_status_recovery_warnings_are_not_failures(tmp_path):
    s = _status(tmp_path, "Warning: gmin stepping failed\nNote: Starting source stepping\n")
    assert s["converged"] is True and s["solution_present"] is True
    assert s["recovery_used"] == ["source_stepping"]


def test_dc_status_final_failure(tmp_path):
    s = _status(tmp_path, "DC solution failed -\nop simulation(s) aborted\n", write=False, returncode=1)
    assert s["converged"] is False and s["solution_present"] is False


@pytest.mark.parametrize("rec, log, reason", [
    ({"timed_out": True, "returncode": None}, "", "timeout"),
    ({"returncode": 1}, "Error: could not find a valid modelname", "no_model_bin"),
    ({}, "", "no_solution_output"),
])
def test_dc_status_unknown_cases(tmp_path, rec, log, reason):
    s = _status(tmp_path, log, write=False, **rec)
    assert s["converged"] is None and s["status_reason"] == reason


def test_transient_op_solution_is_unverified_by_default(tmp_path):
    log = "Warning: source stepping failed\nNote: Transient op started\nNote: Transient op finished successfully\n"
    assert _status(tmp_path, log)["status_reason"] == "transient_op_solution_unverified"
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "sol.txt").write_text("vss v(tprobe)\n 0 25\n", encoding="utf-8")
    base = {"returncode": 0, "timed_out": False, "launch_error": None, "_log_text": log}
    assert ngspice_runner._dc_status(base, tmp_path / "x", ["sol.txt"], accept_transient_op=True)["converged"] is True


def test_nonfinite_solution_is_not_present(tmp_path):
    (tmp_path / "sol.txt").write_text("vss v(tprobe)\n 0 nan\n", encoding="utf-8")
    s = _status(tmp_path, "", write=False)
    assert s["solution_present"] is False and s["converged"] is None


# ---------------------------------------------------------------- writer guards

def _records(sid="000001", split="train", origin="NEW_NGSPICE_RUN", run_id="R"):
    inputs = {k: 1.0 for k in config_loader.INPUT_NAMES}
    normalized = {"sample_id": sid, "split": split, "inputs": inputs,
                  "simulation": {"dc": {"returncode": None, "converged": None, "solution_present": False},
                                 "ac": {"returncode": None, "completed": False}},
                  "provenance": {"data_origin": origin, "run_id": run_id}}
    from result_validator import ResultValidator
    validated = ResultValidator.from_yaml(ROOT / "validator/config/validator_v2.yaml").validate(normalized)
    design = {"sample_id": sid, "split": split, "inputs": inputs}
    return design, normalized, validated


def test_writer_rejects_foreign_or_repeated_records(tmp_path):
    cfg = _cfg()
    design, normalized, validated = _records()
    w = DatasetWriter(tmp_path, cfg, "R", [design])
    with pytest.raises(ValueError, match="not from this run"):
        w.write_record({**normalized, "provenance": {"data_origin": "SYNTHETIC", "run_id": "R"}}, validated)
    with pytest.raises(ValueError, match="split"):
        w.write_record({**normalized, "split": "test"}, validated)
    w.write_record(normalized, validated)
    with pytest.raises(ValueError, match="repeated"):
        w.write_record(normalized, validated)
    summary = w.finalize()
    # DC unknown: audited, but in neither training set.
    assert summary["dc_unknown"] == 1 and summary["classifier_rows"] == 0 and summary["regressor_rows"] == 0
    assert (tmp_path / "validated/samples.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert (tmp_path / "ml/classifier.jsonl").read_text(encoding="utf-8") == ""
    assert not list(tmp_path.rglob("*.partial"))


# ---------------------------------------------------------------- real sources / ngspice

def _real_cfg(cfg_file, tmp_path, edit=None, **overrides):
    def e(c):
        c["outputs"]["root"] = (tmp_path / "runs").as_posix() + "/${RUN_ID}"
        if edit:
            edit(c)
    try:
        cfg = load_config(cfg_file(e), overrides=overrides or None)
    except ConfigError as exc:
        pytest.skip(f"toolchain not configured: {exc}")
    if not Path(cfg["_meta"]["paths"]["circuit_netlist"]).is_file():
        pytest.skip("pinned AnalogGym checkout not available")
    return cfg


def test_netlists_are_deterministic_and_change_only_seven_parameters(cfg_file, tmp_path):
    cfg = _real_cfg(cfg_file, tmp_path)
    design = sampler.sample_designs({**cfg, "sampling": {**cfg["sampling"], "n_samples": 3}})[1]
    a = netlist_builder.build_netlists(design, cfg, tmp_path / "a")
    b = netlist_builder.build_netlists(design, cfg, tmp_path / "b")
    assert a["jobs"] == b["jobs"]
    assert (tmp_path / "a" / "tb_dc_op.cir").read_bytes() == (tmp_path / "b" / "tb_dc_op.cir").read_bytes()
    ctx = netlist_builder.circuit_context(cfg)
    assert set(a["overrides"]) == {v["spice_parameter"] for v in cfg["sampling"]["variables"].values()}
    assert a["fixed_parameters"] == {k: v for k, v in ctx.defaults.items() if k not in a["overrides"]}
    assert float(a["overrides"]["CURRENT_0_BIAS"]) == pytest.approx(design["inputs"]["Ibias_uA"] * 1e-6)
    # xm8 and xm9 are sized by the same parameters.
    m8, m9 = ctx.subckt.mosfets["xm8"], ctx.subckt.mosfets["xm9"]
    assert m8.params == m9.params
    with pytest.raises(FileExistsError):
        netlist_builder.build_netlists(design, cfg, tmp_path / "a")


@pytest.mark.ngspice
def test_end_to_end_pilot_and_isolation(cfg_file, tmp_path):
    from analoggym_generator.pipeline import create_run_dir, generate_dataset

    def edit(c):   # seven-input mode: one DC + one AC (AnalogGym compensation) per design
        c["outputs"]["root"] = (tmp_path / "runs").as_posix() + "/${RUN_ID}"
        c["compensation"]["enabled"] = False
    cfg_path = cfg_file(edit)
    try:
        result = generate_dataset(str(cfg_path), overrides={"sampling.n_samples": 3}, workers=3, log=lambda *a: None)
    except Exception as exc:  # noqa: BLE001
        if "preflight failed" in str(exc) or isinstance(exc, ConfigError):
            pytest.skip(f"toolchain not configured: {exc}")
        raise
    run = Path(result["run_dir"])
    s = result["summary"]
    assert s["total_designs"] == 3 and all(s["invariants"].values())
    assert s["dc_converged"] == 3   # the example bounds converge in the pilot
    validated = [json.loads(l) for l in (run / "validated/samples.jsonl").read_text(encoding="utf-8").splitlines()]
    normalized = [json.loads(l) for l in (run / "normalized/samples.jsonl").read_text(encoding="utf-8").splitlines()]
    classifier = (run / "ml/classifier.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(classifier) == sum(v["classifier_eligible"] for v in validated)
    for n in normalized:
        assert n["provenance"]["data_origin"] == "NEW_NGSPICE_RUN" and n["provenance"]["run_id"] == result["run_id"]
        assert n["collection"] == {"problems": [], "override_mismatches": []}
        assert n["operating_point"]["temperature_c"] == pytest.approx(25.0)
        assert len(n["ac"]["frequency_hz"]) == 401 and n["ac"]["feedback_sign_calibrated"] is True
        for name, dev in n["operating_point"]["devices"].items():
            if dev["type"] == "pmos":
                assert dev["vth_v"] < 0 and dev["id_a"] < 0, name
            else:
                assert dev["vth_v"] > 0 and dev["id_a"] > 0, name
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["ac_sign_calibration"]["passed"] is True
    # Same config -> same designs and identical netlist bytes in a fresh run.
    again = generate_dataset(str(cfg_path), overrides={"sampling.n_samples": 3}, workers=3, log=lambda *a: None)
    run2 = Path(again["run_dir"])
    assert (run / "design_samples.jsonl").read_bytes() == (run2 / "design_samples.jsonl").read_bytes()
    assert (run / "samples/000002/tb_ac.cir").read_bytes() == (run2 / "samples/000002/tb_ac.cir").read_bytes()
    with pytest.raises(FileExistsError):
        create_run_dir(load_config(cfg_path), run.name)


@pytest.mark.ngspice
def test_forced_dc_failure_is_unlabeled(cfg_file, tmp_path):
    from analoggym_generator.pipeline import generate_dataset

    def edit(c):
        c["outputs"]["root"] = (tmp_path / "runs").as_posix() + "/${RUN_ID}"
        # Two voltage sources in parallel: no DC solution exists, every recovery method fails.
        c["simulation"]["dc"]["extra_options"] = ["Vfail1 nloop 0 1", "Vfail2 nloop 0 2"]
    cfg_path = cfg_file(edit)
    try:
        result = generate_dataset(str(cfg_path), overrides={"sampling.n_samples": 2}, workers=2, log=lambda *a: None)
    except Exception as exc:  # noqa: BLE001
        if "preflight failed" in str(exc) or isinstance(exc, ConfigError):
            pytest.skip(f"toolchain not configured: {exc}")
        raise
    s = result["summary"]
    assert s["dc_not_converged"] == 2 and s["classifier_rows"] == 0 and s["regressor_rows"] == 0
    v = json.loads((Path(result["run_dir"]) / "validated/samples.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert v["dc_convergence"]["status"] == "not_converged" and v["op_valid_v2"] is None
    assert v["execution_status"] == "dc_nonconverged"
