"""Policy 2.2.0: role-based operating-point rules (synthetic fixtures only)."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from result_validator import ResultValidator, load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config/validator_v2_2.yaml"
VALID = ROOT / "examples/synthetic_single_crossing.json"


@pytest.fixture
def config():
    return load_config(CFG)


@pytest.fixture
def validator(config):
    return ResultValidator(config)


@pytest.fixture
def sample():
    return json.loads(VALID.read_text())


def dev(sample, name):
    return sample["operating_point"]["devices"][name]


def test_roles_partition_all_24_devices(config):
    roles = config["operating_point"]["device_roles"]
    assert config["policy_version"] == "2.2.0"
    assert len(roles["saturation"]) == 16 and len(roles["diode"]) == 4 and len(roles["relaxed"]) == 4
    assert set().union(*map(set, roles.values())) == {f"xm{i}" for i in range(24)}


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r["relaxed"].append("xm19"), "both"),
    (lambda r: r["relaxed"].remove("xm17"), "missing"),
    (lambda r: (r["saturation"].remove("xm23"), r["diode"].append("xm23")), "not its drain"),
])
def test_bad_role_tables_are_rejected(tmp_path, mutate, message):
    cfg = yaml.safe_load(CFG.read_text())
    mutate(cfg["operating_point"]["device_roles"])
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_fixture_passes(validator, sample):
    out = validator.validate(sample)
    assert out["policy_version"] == "2.2.0"
    assert out["op_valid_v2"] is True and out["regression_eligible"] is True


def test_weak_inversion_is_not_a_failure(validator, sample):
    # VGS below VTH on a saturation device and a diode: no overdrive rule in 2.2.0.
    dev(sample, "xm19")["vth_v"] = 1.2
    dev(sample, "xm14")["vth_v"] = 1.2
    out = validator.validate(sample)
    assert out["op_valid_v2"] is True
    assert out["op"]["devices"]["xm19"]["overdrive_v"] < 0


def test_relaxed_device_may_be_in_triode(validator, sample):
    dev(sample, "xm17")["vdsat_v"] = 1.0        # far from saturation
    assert validator.validate(sample)["op_valid_v2"] is True


def test_saturation_device_in_triode_fails(validator, sample):
    # Both criteria have evidence and both fail.
    dev(sample, "xm19")["vdsat_v"] = 1.0
    dev(sample, "xm19")["gds_s"] = 5.0 * abs(dev(sample, "xm19")["id_a"])
    out = validator.validate(sample)
    assert out["op_valid_v2"] is False and out["op"]["failed_transistors"] == ["xm19"]
    assert out["op"]["devices"]["xm19"]["reasons"] == ["not_current_saturated"]
    assert out["classifier_eligible"] is True and out["regression_eligible"] is False


def test_low_output_conductance_rescues_model_vdsat_failure(validator, sample):
    d = dev(sample, "xm19")
    d["vdsat_v"] = 1.0                          # model rule fails
    d["gds_s"] = 0.5 * abs(d["id_a"])           # gds/Id = 0.5/V, VDS = 0.3 V >= 4VT
    out = validator.validate(sample)
    assert out["op_valid_v2"] is True
    assert out["op"]["devices"]["xm19"]["criteria"] == {"model_vdsat": False, "weak_inversion_gds": True}
    d["gds_s"] = 5.0 * abs(d["id_a"])
    assert validator.validate(sample)["op_valid_v2"] is False


def test_saturation_evidence_rules(validator, sample):
    d = dev(sample, "xm19")
    # vdsat missing, gds passes -> pass
    del d["vdsat_v"]
    d["gds_s"] = 0.1 * abs(d["id_a"])
    assert validator.validate(sample)["op_valid_v2"] is True
    # both missing -> unknown
    del d["gds_s"]
    out = validator.validate(sample)
    assert out["op_valid_v2"] is None and out["op"]["unknown_transistors"] == ["xm19"]
    # vdsat fails and gds missing -> unknown (the alternative might have passed)
    d["vdsat_v"] = 1.0
    out = validator.validate(sample)
    assert out["op_valid_v2"] is None
    assert out["op"]["devices"]["xm19"]["reasons"] == ["saturation_evidence_incomplete"]


def test_diode_needs_k_vt_drain_voltage(sample, config):
    cfg = copy.deepcopy(config)
    cfg["operating_point"]["min_vds_over_vt"] = 50.0     # 1.29 V: the 0.85 V xm21 diode fails
    out = ResultValidator(cfg).validate(sample)
    assert out["op_valid_v2"] is False
    assert "xm21" in out["op"]["failed_transistors"]
    assert out["op"]["devices"]["xm21"]["reasons"] == ["diode_vds_below_k_vt"]


def test_relaxed_device_still_needs_current(validator, sample):
    dev(sample, "xm17")["id_a"] = 1e-15
    out = validator.validate(sample)
    assert out["op_valid_v2"] is False and out["op"]["failed_transistors"] == ["xm17"]


def test_relaxed_device_missing_data_is_unknown(validator, sample):
    del dev(sample, "xm12")["vth_v"]
    out = validator.validate(sample)
    assert out["op_valid_v2"] is None and out["op"]["unknown_transistors"] == ["xm12"]


def test_dc_nonconvergence_still_unlabeled(validator, sample):
    sample["simulation"]["dc"]["converged"] = False
    out = validator.validate(sample)
    assert out["op_valid_v2"] is None and not out["classifier_eligible"]
