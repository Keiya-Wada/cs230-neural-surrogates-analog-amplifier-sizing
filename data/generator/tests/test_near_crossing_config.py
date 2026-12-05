"""Near-multiple-crossing margin in the generator (2026-11-28): the config parameter, its override of the validator
policy, and the writer's annotations and summary counts. No simulator needed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from analoggym_generator.config_loader import validate_config
from analoggym_generator.dataset_writer import DatasetWriter
from analoggym_generator.pipeline import validator_policy

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "generator.example.yaml"
POLICY23 = ROOT / "validator/config/validator_v2_3.yaml"
POLICY24 = ROOT / "validator/config/validator_v2_4.yaml"
FIXTURE = ROOT / "validator/examples/synthetic_single_crossing.json"


def _cfg():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _with_policy(cfg, policy):
    cfg["_meta"] = {"paths": {"validator_policy": str(policy)}}
    return cfg


def test_example_config_sets_the_provisional_margin():
    cfg = _cfg()
    assert cfg["validation"]["policy_file"].endswith("validator_v2_4.yaml")
    assert cfg["validation"]["near_multiple_crossing"] == {"enabled": True, "margin_db": 0.5}
    assert validate_config(cfg) == []


@pytest.mark.parametrize("setting, message", [
    ([0.5], "must be a mapping"),
    ({"enabled": "yes", "margin_db": 0.5}, "enabled must be true or false"),
    ({"enabled": True}, "margin_db is required"),
    ({"enabled": True, "margin_db": -0.1}, "margin_db must be a finite number"),
    ({"enabled": True, "margin_db": float("nan")}, "margin_db must be a finite number"),
    ({"enabled": True, "margin_db": True}, "margin_db must be a finite number"),
    ({"enabled": True, "margin_db": 0.5, "turning_point_tolerance_db": -1}, "turning_point_tolerance_db"),
    ({"enabled": True, "margin_db": 0.5, "margin": 1}, "unsupported keys"),
])
def test_config_errors(setting, message):
    cfg = _cfg()
    cfg["validation"]["near_multiple_crossing"] = setting
    assert any(message in e for e in validate_config(cfg))


def test_disabled_rule_needs_no_margin():
    cfg = _cfg()
    cfg["validation"]["near_multiple_crossing"] = {"enabled": False}
    assert validate_config(cfg) == []


def test_generator_setting_overrides_the_policy_rule():
    from result_validator import ResultValidator
    cfg = _with_policy(_cfg(), POLICY24)
    cfg["validation"]["near_multiple_crossing"] = {"enabled": True, "margin_db": 1.0}
    policy = validator_policy(cfg)
    rule = policy["ac"]["near_multiple_crossing"]
    assert rule["margin_db"] == 1.0 and rule["enabled"] is True
    assert rule["turning_point_tolerance_db"] == 1e-6                 # kept from the policy file
    assert policy["measurement_policy_version"] == "2.4.0"
    # The records hash the effective policy, so runs with different margins cannot be pooled.
    sample = json.loads(FIXTURE.read_text())
    h1 = ResultValidator(policy).validate(sample)["policy_sha256"]
    cfg["validation"]["near_multiple_crossing"]["margin_db"] = 0.5
    h2 = ResultValidator(validator_policy(cfg)).validate(sample)["policy_sha256"]
    assert h1 != h2


def test_without_the_setting_the_policy_file_applies():
    cfg = _with_policy(_cfg(), POLICY24)
    cfg["validation"].pop("near_multiple_crossing")
    assert validator_policy(cfg)["ac"]["near_multiple_crossing"]["margin_db"] == 0.5
    old = _with_policy(_cfg(), POLICY23)
    old["validation"].pop("near_multiple_crossing")
    assert "near_multiple_crossing" not in validator_policy(old)["ac"]          # v1-v5a runs: 2.3.0, no rule


def test_setting_refused_with_a_policy_that_predates_the_rule():
    cfg = _with_policy(_cfg(), POLICY23)
    with pytest.raises(ValueError, match="validator_v2_4.yaml or later"):
        validator_policy(cfg)


# ---- writer ----

GRID20 = np.logspace(-1, 9, 201)            # the fixture's grid: index i <-> log10 f = -1 + i/20


def _trace(*knots):
    i, d = zip(*knots)
    return np.interp(np.arange(len(GRID20)), i, d)


CLEAN = _trace((0, 100.5), (100, 0.5), (101, -0.5), (200, -99.5))
NEAR = _trace((0, 100.5), (100, 0.5), (101, -0.5), (103, -2.5), (104, -0.3), (105, -2.5), (200, -99.5))


def _sample(db, **edit):
    s = json.loads(FIXTURE.read_text())
    phase = -np.arctan(GRID20 / 10.0) - np.arctan(GRID20 / 1e5)
    g = 10 ** (db / 20) * np.exp(1j * phase)
    s["ac"].update(frequency_hz=GRID20.tolist(), gain_real=g.real.tolist(), gain_imag=g.imag.tolist())
    s.update(provenance={"data_origin": "NEW_NGSPICE_RUN", "run_id": "R"}, **edit)
    return s


def test_writer_excludes_near_crossing_variants_and_counts_them(tmp_path):
    from result_validator import ResultValidator
    validator = ResultValidator.from_yaml(POLICY24)
    cfg = _cfg()
    inputs = json.loads(FIXTURE.read_text())["inputs"]
    dn = _sample(CLEAN, sample_id="000001", split="train", simulation={
        "dc": {"returncode": 0, "converged": True, "solution_present": True}, "ac": {"returncode": None, "completed": False}})
    dn.pop("ac")                                               # compensation mode: no design-level AC
    w = DatasetWriter(tmp_path, cfg, "R", [{"sample_id": "000001", "split": "train", "inputs": inputs}])
    w.write_record(dn, validator.validate(dn))
    variants = [("comp_000", CLEAN), ("comp_001", NEAR)]
    w.write_variants_planned([{"design_id": "000001", "compensation_id": c} for c, _ in variants])
    for cid, db in variants:
        vn = _sample(db, sample_id=f"000001_{cid}", split="train", design_id="000001", compensation_id=cid,
                     sampling_metadata={"kind": "sampled", "alpha": 1.0})
        vn["inputs"] = {**vn["inputs"], "C0_pF": 5.0, "C1_pF": 3.0, "R0_ohm": 1e4}
        w.write_variant(vn, validator.validate(vn))
    s = w.finalize()
    rows = [json.loads(l) for l in (tmp_path / "ml/regressor.jsonl").read_text().splitlines()]
    assert [r["compensation_id"] for r in rows] == ["comp_000"]          # the near-crossing variant is excluded
    assert rows[0]["annotations"]["secondary_crossing_margin_db"] is None and rows[0]["measurement_policy_version"] == "2.4.0"
    c = s["compensation"]
    assert c["stability_status_counts"] == {"near_multiple_crossing": 1, PASS: 1}
    nmc = c["near_multiple_crossing"]
    assert nmc["margin_db"] == [0.5] and nmc["checked"] == 2 and nmc["evaluated_single_crossing"] == 2
    assert nmc["near"] == 1 and nmc["unresolved"] == 0 and nmc["with_secondary_turning_point"] == 1
    assert nmc["excluded_by_rule"] == {"near_multiple_crossing": 1, "near_multiple_crossing_unresolved": 0}
    assert nmc["secondary_margin_db"]["min"] == pytest.approx(0.3)
    validated = [json.loads(l) for l in (tmp_path / "compensation/validated.jsonl").read_text().splitlines()]
    assert [v["ac_validation"]["failure_reasons"] for v in validated] == [[], ["near_multiple_crossing"]]


PASS = "single_crossing_phase_margin_available"


def test_writer_counts_near_crossings_in_seven_input_mode(tmp_path):
    from result_validator import ResultValidator
    validator = ResultValidator.from_yaml(POLICY24)
    cfg = _cfg()
    cfg["compensation"]["enabled"] = False
    designs = [("000001", CLEAN), ("000002", NEAR)]
    w = DatasetWriter(tmp_path, cfg, "R", [{"sample_id": d, "split": "val", "inputs": json.loads(FIXTURE.read_text())["inputs"]}
                                           for d, _ in designs])
    for did, db in designs:
        s = _sample(db, sample_id=did, split="val")
        w.write_record(s, validator.validate(s))
    s = w.finalize()
    assert s["regressor_rows"] == 1 and s["stability_status_counts"]["near_multiple_crossing"] == 1
    assert s["near_multiple_crossing"]["near"] == 1 and s["near_multiple_crossing"]["checked"] == 2
