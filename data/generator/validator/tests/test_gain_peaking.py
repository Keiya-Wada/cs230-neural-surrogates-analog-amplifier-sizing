"""Open-loop gain peaking annotation (2026-11-28): |A| anywhere in the sweep > DC gain + 0.5 dB.
An annotation only: it never changes a status, label, mask or target. Synthetic transfer functions only."""
import json
from pathlib import Path

import numpy as np
import pytest

from result_validator import GAIN_PEAKING_THRESHOLD_DB, ResultValidator, gain_peaking, load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config/validator_v2_3.yaml"
VALID = ROOT / "examples/synthetic_single_crossing.json"
MULTI = ROOT / "examples/synthetic_multiple_crossings.json"


@pytest.fixture
def validator():
    return ResultValidator.from_yaml(CFG)


def with_response(h) -> dict:
    """Fixture sample whose AC trace is h(s) on its own grid (0.1 Hz to 1 GHz, 20 points/decade)."""
    sample = json.loads(VALID.read_text())
    f = np.array(sample["ac"]["frequency_hz"])
    g = h(2j * np.pi * f)
    sample["ac"]["gain_real"], sample["ac"]["gain_imag"] = g.real.tolist(), g.imag.tolist()
    return sample


def dominant(a0=1e5, p1=10.0):
    return lambda s: a0 / (1 + s / (2 * np.pi * p1))


def resonance(zeta, a0=1e5, fn=1e4):
    """Second-order low-pass: peaks 1/(2 zeta sqrt(1 - zeta^2)) above DC at fn sqrt(1 - 2 zeta^2)."""
    wn = 2 * np.pi * fn
    return lambda s: a0 / ((s / wn) ** 2 + 2 * zeta * s / wn + 1)


def lead_then_poles(a0=1e5):
    """Zero at 1 Hz before poles at 3 and 10 Hz: |A| rises about 7.4 dB above DC (broad maximum
    near 5 Hz), then one clean crossing near 3 MHz with PM about 90 deg."""
    w = lambda f: 2 * np.pi * f
    return lambda s: a0 * (1 + s / w(1)) / ((1 + s / w(3)) * (1 + s / w(10)))


def test_default_rule_and_unchanged_policy_file():
    assert GAIN_PEAKING_THRESHOLD_DB == 0.5
    assert "gain_peaking" not in load_config(CFG)["ac"]     # defaults apply; the 2.3.0 file and hash are unchanged


def test_dominant_pole_does_not_peak(validator):
    out = validator.validate(with_response(dominant()))
    gp = out["gain_peaking"]
    assert gp["peaking"] is False and gp["max_gain_above_dc_db"] == 0.0
    assert gp["peak_frequency_hz"] == gp["dc_reference_frequency_hz"] == pytest.approx(0.1)
    assert gp["dc_gain_db"] == out["metrics"]["gain_db"]["value"]          # DC gain = the gain_db metric
    assert gp["points_above_threshold"] == 0 and gp["frequency_range_above_threshold_hz"] is None
    assert gp["threshold_db"] == 0.5


@pytest.mark.parametrize("zeta, flagged", [(0.1, True), (0.5, True), (0.6, False)])
def test_resonance_peaking_matches_theory(validator, zeta, flagged):
    gp = validator.validate(with_response(resonance(zeta)))["gain_peaking"]
    theory_db = 20 * np.log10(1 / (2 * zeta * np.sqrt(1 - zeta ** 2)))     # 14.0, 1.25, 0.35 dB
    assert gp["peaking"] is flagged
    assert gp["max_gain_above_dc_db"] == pytest.approx(theory_db, abs=0.05)  # sampled on a 20/decade grid
    fr = 1e4 * np.sqrt(1 - 2 * zeta ** 2)
    assert abs(np.log10(gp["peak_frequency_hz"] / fr)) <= 0.05              # within one grid step
    lo, hi = gp["frequency_range_above_threshold_hz"] or (None, None)
    if flagged:
        assert lo <= gp["peak_frequency_hz"] <= hi and gp["points_above_threshold"] >= 1


def test_annotation_never_gates(validator):
    h = lead_then_poles()
    sample = with_response(h)
    out = validator.validate(sample)
    gp = out["gain_peaking"]
    dense = 20 * np.log10(np.abs(h(2j * np.pi * np.logspace(-1, 9, 100001))))
    assert gp["peaking"] is True and gp["max_gain_above_dc_db"] == pytest.approx(dense.max() - dense[0], abs=0.02)
    assert out["stability_status"] == "single_crossing_phase_margin_available"
    assert out["regression_eligible"] is True and out["classifier_eligible"] is True
    # The same validation with the annotation switched off differs only in that field (and the policy hash).
    cfg = load_config(CFG)
    cfg["ac"]["gain_peaking"] = {"enabled": False}
    off = ResultValidator(cfg).validate(sample)
    assert off["gain_peaking"] is None
    ignore = {"gain_peaking", "policy_sha256"}
    assert {k: v for k, v in out.items() if k not in ignore} == {k: v for k, v in off.items() if k not in ignore}


def test_bump_far_below_dc_gain_is_not_peaking(validator):
    # The multiple-crossing fixture rises from -10 dB to +15 dB, about 65 dB below its 80 dB DC gain.
    out = validator.validate(json.loads(MULTI.read_text()))
    assert out["stability_status"] == "ambiguous_multiple_crossings"
    assert out["gain_peaking"]["peaking"] is False and out["gain_peaking"]["max_gain_above_dc_db"] == 0.0


def test_threshold_is_strict_and_configurable():
    f = [1.0, 10.0, 100.0]
    assert gain_peaking(f, [0.0, 0.5, 0.0])["peaking"] is False              # equal to the threshold: not peaking
    assert gain_peaking(f, [0.0, 0.5001, 0.0])["peaking"] is True
    gp = gain_peaking(f, [0.0, 1.25, -3.0], {"threshold_db": 2.0})
    assert gp["peaking"] is False and gp["threshold_db"] == 2.0 and gp["peak_frequency_hz"] == 10.0
    assert gain_peaking(f, [0.0, 9.0, 0.0], {"enabled": False}) is None


def test_no_annotation_without_a_usable_ac_trace(validator):
    sample = with_response(dominant())
    sample["simulation"]["ac"]["completed"] = False
    assert validator.validate(sample)["gain_peaking"] is None
    sample = with_response(dominant())
    sample["simulation"]["dc"]["converged"] = False
    assert validator.validate(sample)["gain_peaking"] is None
