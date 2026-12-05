"""Policy 2.3.0: OP rules of 2.2.0 + phase-margin range and phase-response screening.
Synthetic transfer functions only."""
import json
from pathlib import Path

import numpy as np
import pytest

from result_validator import ResultValidator, load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config/validator_v2_3.yaml"
VALID = ROOT / "examples/synthetic_single_crossing.json"


@pytest.fixture
def validator():
    return ResultValidator.from_yaml(CFG)


def with_response(h) -> dict:
    """Fixture sample whose AC trace is h(s) on its own frequency grid."""
    sample = json.loads(VALID.read_text())
    f = np.array(sample["ac"]["frequency_hz"])
    g = h(2j * np.pi * f)
    sample["ac"]["gain_real"], sample["ac"]["gain_imag"] = g.real.tolist(), g.imag.tolist()
    return sample


def two_pole(a0=1e5, p1=10.0, p2=1e6, rhp=False):
    w1, w2 = 2 * np.pi * p1, 2 * np.pi * p2
    return lambda s: a0 / ((1 + s / w1) * ((1 - s / w2) if rhp else (1 + s / w2)))


def rhp_pair(fp, zeta=0.7):
    """Complex right-half-plane pole pair: +180 deg of phase while |H| falls 40 dB/decade."""
    w = 2 * np.pi * fp
    return lambda s: 1.0 / ((s / w) ** 2 - 2 * zeta * s / w + 1)


def dominant(a0=1e5, p1=10.0):
    return lambda s: a0 / (1 + s / (2 * np.pi * p1))


def test_versions(validator):
    cfg = load_config(CFG)
    assert cfg["policy_version"] == "2.3.0"
    out = validator.validate(json.loads(VALID.read_text()))
    assert out["op_policy_version"] == "2.2.0" and out["measurement_policy_version"] == "2.3.0"
    assert cfg["ac"]["phase_margin_bounds_deg"] == [-180.0, 180.0]


def test_well_behaved_two_pole_is_trusted(validator):
    out = validator.validate(with_response(two_pole()))
    pm = out["metrics"]["phase_margin_deg"]
    assert out["stability_status"] == "single_crossing_phase_margin_available"
    assert pm["trusted"] and pm["value"] == pytest.approx(pm["measured_value_deg"])
    assert 0 < pm["value"] < 90
    assert out["phase_quality"]["suspect"] is False and out["regression_eligible"] is True


def test_negative_pm_lhp_is_still_trusted(validator):
    # Three coincident LHP poles above the crossing frequency's neighbourhood -> PM < 0, but no phase rise.
    w = 2 * np.pi * 2e5
    out = validator.validate(with_response(lambda s: 1e5 / ((1 + s / (2 * np.pi * 10)) * (1 + s / w) ** 2)))
    pm = out["metrics"]["phase_margin_deg"]
    assert pm["trusted"] and pm["value"] < 0
    assert out["regression_eligible"] is True


def test_rhp_pole_response_is_excluded_from_regression_only(validator):
    # RHP pair below the crossing: phase near +90 deg at 0 dB -> "PM" about 270 deg.
    h1, h2 = dominant(), rhp_pair(1e5)
    out = validator.validate(with_response(lambda s: h1(s) * h2(s)))
    pm = out["metrics"]["phase_margin_deg"]
    assert out["stability_status"] == "phase_margin_out_of_bounds" and pm["measured_value_deg"] > 180
    assert pm["trusted"] is False and pm["value"] is None
    assert pm["measured_value_deg"] is not None                       # kept for diagnostics
    assert pm["phase_quality_reason"] == "phase_rises_above_threshold_after_gain_drop"
    assert out["classifier_eligible"] is True and out["op_valid_v2"] is True
    assert out["regression_eligible"] is False and out["metrics"]["ugbw_hz"]["trusted"] is True


def test_in_bounds_suspect_pm_is_caught_by_the_screen(validator):
    # RHP pair well above the crossing (1 MHz): PM about 90 deg, but the phase later rises above 0.
    h1, h2 = dominant(), rhp_pair(3e7)
    out = validator.validate(with_response(lambda s: h1(s) * h2(s)))
    pm = out["metrics"]["phase_margin_deg"]
    assert -180 <= pm["measured_value_deg"] <= 180
    assert out["stability_status"] == "suspect_phase_response" and out["regression_eligible"] is False


def test_pm_above_180_is_out_of_bounds(validator, monkeypatch):
    sample = with_response(two_pole())
    cfg = load_config(CFG)
    cfg["ac"]["suspect_phase_response"]["enabled"] = False      # isolate the range rule
    cfg["ac"]["phase_margin_bounds_deg"] = [-180.0, 50.0]
    out = ResultValidator(cfg).validate(sample)
    assert out["stability_status"] == "phase_margin_out_of_bounds"
    assert out["metrics"]["phase_margin_deg"]["measured_value_deg"] > 50


def test_low_frequency_branch_off_zero_is_suspect(validator):
    out = validator.validate(with_response(lambda s: -two_pole()(s)))   # inverted: phase starts at 180
    q = out["phase_quality"]
    assert q["suspect"] and q["reason"] == "low_frequency_phase_off_branch"
    assert out["regression_eligible"] is False and out["classifier_eligible"] is True


def test_policy_22_still_trusts_large_pm():
    h1, h2 = dominant(), rhp_pair(1e5)
    out = ResultValidator.from_yaml(ROOT / "config/validator_v2_2.yaml").validate(with_response(lambda s: h1(s) * h2(s)))
    assert out["metrics"]["phase_margin_deg"]["trusted"] is True       # the 2.2.0 gap that 2.3.0 closes
    assert out["phase_quality"] is None
