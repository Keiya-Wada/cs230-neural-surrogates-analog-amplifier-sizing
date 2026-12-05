"""Near-multiple-crossing margin (measurement policy 2.4.0, added 2026-11-28).

A single-crossing response is rejected when a secondary turning point of |A| comes within margin_db (0.5 dB) of 0 dB
without crossing it. Synthetic traces: |A| in dB is given at the sweep points (40 per decade, 0.1 Hz to 1 GHz, as the
generator's sweep), with a smooth two-pole phase, so every sampled extremum value is known exactly.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from result_validator import (NEAR_MULTIPLE_CROSSING_MARGIN_DB, TURNING_POINT_TOLERANCE_DB, ResultValidator,
                              load_config, near_multiple_crossing)

ROOT = Path(__file__).resolve().parents[1]
CFG23 = ROOT / "config/validator_v2_3.yaml"
CFG24 = ROOT / "config/validator_v2_4.yaml"
VALID = ROOT / "examples/synthetic_single_crossing.json"
MULTI = ROOT / "examples/synthetic_multiple_crossings.json"
GRID = np.logspace(-1, 9, 401)                          # index i <-> log10 f = -1 + i/40
PASS = "single_crossing_phase_margin_available"


@pytest.fixture
def v24():
    return ResultValidator.from_yaml(CFG24)


def trace(*knots):
    """|A| in dB at every sweep point: straight lines (in sweep index, i.e. log frequency) between (index, dB) knots."""
    i, d = zip(*knots)
    return np.interp(np.arange(len(GRID)), i, d)


# One clean -20 dB/decade crossing between indices 200 and 201 (about 10 kHz); the shapes below are built around it.
CLEAN = [(0, 100.25), (200, 0.25), (201, -0.25), (400, -79.75)]


def sample(db, calibrated=True):
    s = json.loads(VALID.read_text())
    phase = -np.arctan(GRID / 10.0) - np.arctan(GRID / 1e5)    # PM about 84 deg at 10 kHz; never above 0 deg
    g = 10 ** (np.asarray(db, float) / 20) * np.exp(1j * phase)
    s["ac"].update(frequency_hz=GRID.tolist(), gain_real=g.real.tolist(), gain_imag=g.imag.tolist(),
                   feedback_sign_calibrated=calibrated)
    return s


def check(out):
    return out["ac_validation"]["near_multiple_crossing_check"]


def assert_rejected(out, reason="near_multiple_crossing"):
    assert out["stability_status"] == reason
    assert out["measurement_valid"] is False and out["regression_eligible"] is False
    assert out["ac_validation"]["measurement_valid"] is False
    assert out["ac_validation"]["failure_reasons"] == [reason]
    for name in ("ugbw_hz", "phase_margin_deg"):
        m = out["metrics"][name]
        assert m["trusted"] is False and m["value"] is None and m["reason"] == reason
    assert out["metrics"]["ugbw_hz"]["measured_value_hz"] > 0          # kept for diagnostics
    assert out["metrics"]["gain_db"]["trusted"] and out["metrics"]["power_w"]["trusted"]
    assert out["classifier_eligible"] is True and out["op_valid_v2"] is True      # never changes the OP label


def assert_passed(out):
    assert out["stability_status"] == PASS
    assert out["measurement_valid"] is True and out["regression_eligible"] is True
    assert out["ac_validation"]["failure_reasons"] == []
    assert out["ac_validation"]["near_multiple_crossing"] is False


# ---- the five cases of the plan (update_multi-crossing_criteria.md, section 3.3) ----

def test_smooth_single_monotonic_crossing_passes(v24):
    out = v24.validate(sample(trace(*CLEAN)))
    assert_passed(out)
    av = out["ac_validation"]
    assert av["unity_crossing_count"] == 1 and av["secondary_crossing_margin_db"] is None
    c = check(out)
    assert c["evaluated"] is True and c["qualifying_turning_points"] == 0 and c["unresolved"] is False
    assert c["margin_db"] == NEAR_MULTIPLE_CROSSING_MARGIN_DB == 0.5


def test_secondary_peak_at_minus_0p3_db_after_the_crossing_is_rejected(v24):
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (204, -1.75), (206, -0.3), (208, -1.75), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(0.3, abs=1e-12)
    assert out["ac_validation"]["near_multiple_crossing"] is True and out["ac_validation"]["unity_crossing_count"] == 1
    n = check(out)["nearest"]
    assert n["kind"] == "peak_below_unity" and n["side"] == "after_crossing"
    assert n["frequency_hz"] == pytest.approx(GRID[206]) and n["refined_gain_db"] == pytest.approx(-0.3)


def test_secondary_valley_at_plus_0p4_db_before_the_crossing_is_rejected(v24):
    db = trace((0, 100.0), (188, 3.0), (190, 0.4), (192, 3.0), (200, 0.25), (201, -0.25), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(0.4, abs=1e-12)
    n = check(out)["nearest"]
    assert n["kind"] == "valley_above_unity" and n["side"] == "before_crossing"
    assert n["frequency_hz"] == pytest.approx(GRID[190])


def test_secondary_extrema_1_db_from_unity_pass_the_margin(v24):
    db = trace((0, 100.0), (188, 3.0), (190, 1.0), (192, 3.0), (200, 0.25), (201, -0.25), (204, -3.0),
               (206, -1.0), (208, -3.0), (400, -79.75))
    out = v24.validate(sample(db))
    assert_passed(out)
    assert out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(1.0, abs=1e-12)
    assert check(out)["qualifying_turning_points"] == 2


def test_genuine_multiple_crossings_are_rejected_as_before(v24):
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (204, -2.0), (208, 2.0), (212, -2.0), (400, -79.75))
    out = v24.validate(sample(db))
    assert out["stability_status"] == "ambiguous_multiple_crossings"            # existing status, unchanged
    assert out["ac_validation"]["unity_crossing_count"] == 3
    assert out["ac_validation"]["failure_reasons"] == ["multiple_unity_crossings"]
    assert out["ac_validation"]["near_multiple_crossing"] is None               # rule B is not evaluated
    c = check(out)
    assert c["evaluated"] is False and c["not_evaluated_reason"] == "multiple_unity_crossings"
    assert out["regression_eligible"] is False
    # the committed multiple-crossing fixture too
    fixture = v24.validate(json.loads(MULTI.read_text()))
    assert fixture["stability_status"] == "ambiguous_multiple_crossings"
    assert fixture["ac_validation"]["failure_reasons"] == ["multiple_unity_crossings"]


# ---- what must not be flagged ----

def test_slow_monotonic_crossing_through_the_band_is_not_flagged(v24):
    # A shelf: |A| stays within +-0.45 dB of unity for a whole decade but never turns back.
    out = v24.validate(sample(trace((0, 100.0), (180, 0.45), (220, -0.45), (260, -20.0), (400, -80.0))))
    assert_passed(out)
    assert check(out)["qualifying_turning_points"] == 0


def test_turning_points_away_from_unity_do_not_qualify(v24):
    # Four turning points: valley +6 dB, peak +12 dB (before), valley -15 dB, peak -10 dB (after). The peak above 0 dB
    # and the valley below it turn AWAY from unity and do not qualify; their neighbours do. Margin 6 dB: passes.
    db = trace((0, 100.0), (150, 6.0), (160, 12.0), (200, 0.25), (201, -0.25), (230, -15.0), (240, -10.0),
               (400, -80.0))
    out = v24.validate(sample(db))
    assert_passed(out)
    assert out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(6.0)
    c = check(out)
    assert c["qualifying_turning_points"] == 2 and c["nearest"]["kind"] == "valley_above_unity"


def test_numerical_jitter_is_not_a_turning_point():
    db = trace((0, 100.0), (199, 0.30), (201, -0.25), (400, -80.0))
    db[200] = 0.30 + 1e-8                       # a 1e-8 dB rise inside the band: below the 1e-6 dB numerical floor
    assert TURNING_POINT_TOLERANCE_DB == 1e-6
    out = ResultValidator.from_yaml(CFG24).validate(sample(db))
    assert_passed(out)
    cfg = load_config(CFG24)
    cfg["ac"]["near_multiple_crossing"]["turning_point_tolerance_db"] = 0.0
    strict = ResultValidator(cfg).validate(sample(db))
    assert_rejected(strict)
    assert strict["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(0.30)


# ---- before / after the crossing, and the sweep boundaries ----

def test_the_nearest_of_several_secondary_extrema_sets_the_margin(v24):
    db = trace((0, 100.0), (186, 5.0), (188, 3.0), (190, 5.0), (200, 0.25), (201, -0.25), (204, -1.6),
               (206, -0.2), (208, -1.6), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(0.2, abs=1e-12)
    assert check(out)["nearest"]["side"] == "after_crossing" and check(out)["qualifying_turning_points"] == 2


def test_peak_at_the_last_interior_sweep_point_is_resolved(v24):
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (300, -40.0), (397, -2.0), (399, -0.3), (400, -1.15))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert check(out)["nearest"]["frequency_hz"] == pytest.approx(GRID[399])


def test_rising_into_the_band_at_the_sweep_end_is_unresolved(v24):
    out = v24.validate(sample(trace((0, 100.25), (200, 0.25), (201, -0.25), (300, -40.0), (400, -0.3))))
    assert_rejected(out, "near_multiple_crossing_unresolved")
    c = check(out)
    assert c["unresolved"] is True and c["unresolved_reason"] == "sweep_end_within_margin"
    assert c["near_multiple_crossing"] is False and c["qualifying_turning_points"] == 0
    assert out["ac_validation"]["near_multiple_crossing"] is False


def test_rising_at_the_sweep_end_outside_the_band_passes(v24):
    out = v24.validate(sample(trace((0, 100.25), (200, 0.25), (201, -0.25), (300, -40.0), (400, -5.0))))
    assert_passed(out)


def test_valley_next_to_the_low_frequency_boundary(v24):
    db = trace((0, 5.0), (1, 0.4), (2, 5.0), (40, 60.0), (200, 0.25), (201, -0.25), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert check(out)["nearest"]["frequency_hz"] == pytest.approx(GRID[1])
    assert check(out)["nearest"]["side"] == "before_crossing"


# ---- sampling resolution ----

def test_extremum_between_samples_that_may_reach_the_band_is_unresolved(v24):
    # Sampled minimum +0.55 dB, but the parabola through it and its neighbours bottoms out at +0.262 dB.
    db = trace((0, 100.0), (189, 3.0), (190, 0.55), (191, 0.6), (192, 3.0), (200, 0.25), (201, -0.25), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out, "near_multiple_crossing_unresolved")
    c = check(out)
    assert c["unresolved_reason"] == "extremum_between_samples"
    assert c["secondary_crossing_margin_db"] == pytest.approx(0.55)
    assert c["secondary_crossing_margin_refined_db"] == pytest.approx(0.55 - 2.4 ** 2 / 20)


def test_valley_whose_parabola_crosses_unity_is_near_with_zero_refined_margin(v24):
    db = trace((0, 100.0), (189, 3.0), (190, 0.05), (191, 0.4), (192, 3.0), (200, 0.25), (201, -0.25), (400, -79.75))
    out = v24.validate(sample(db))
    assert_rejected(out)
    assert check(out)["secondary_crossing_margin_refined_db"] == 0.0


# ---- configuration ----

def test_margin_is_inclusive_and_configurable():
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (204, -1.75), (206, -0.5), (208, -1.75), (400, -79.75))
    assert_rejected(ResultValidator.from_yaml(CFG24).validate(sample(db)))          # exactly 0.5 dB: rejected
    cfg = load_config(CFG24)
    cfg["ac"]["near_multiple_crossing"]["margin_db"] = 0.25
    out = ResultValidator(cfg).validate(sample(db))
    assert_passed(out)
    assert check(out)["margin_db"] == 0.25 and out["ac_validation"]["secondary_crossing_margin_db"] == pytest.approx(0.5)


def test_policy_2_3_0_is_unchanged_by_the_new_rule():
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (204, -1.75), (206, -0.3), (208, -1.75), (400, -79.75))
    old = ResultValidator.from_yaml(CFG23).validate(sample(db))
    assert old["stability_status"] == PASS and old["regression_eligible"] is True
    av = old["ac_validation"]
    assert av["near_multiple_crossing"] is None and av["secondary_crossing_margin_db"] is None
    assert av["near_multiple_crossing_check"] is None and av["failure_reasons"] == []
    # Disabling the rule in 2.4.0 gives the 2.3.0 result apart from the policy identity.
    cfg = load_config(CFG24)
    cfg["ac"]["near_multiple_crossing"]["enabled"] = False
    off = ResultValidator(cfg).validate(sample(db))
    ignore = {"policy_version", "measurement_policy_version", "policy_sha256"}
    assert {k: v for k, v in off.items() if k not in ignore} == {k: v for k, v in old.items() if k not in ignore}


def test_policy_2_4_0_file_is_2_3_0_plus_the_rule():
    old, new = load_config(CFG23), load_config(CFG24)
    assert (new["policy_version"], new["measurement_policy_version"], new["op_policy_version"]) == ("2.4.0", "2.4.0", "2.2.0")
    rule = new["ac"].pop("near_multiple_crossing")
    assert rule["enabled"] is True and rule["margin_db"] == 0.5 and rule["turning_point_tolerance_db"] == 1e-6
    for cfg in (old, new):
        for key in ("policy_version", "measurement_policy_version"):
            cfg.pop(key)
    assert old == new


def test_an_earlier_failure_keeps_its_status_and_both_reasons_are_recorded(v24):
    db = trace((0, 100.25), (200, 0.25), (201, -0.25), (204, -1.75), (206, -0.3), (208, -1.75), (400, -79.75))
    out = v24.validate(sample(db, calibrated=False))
    assert out["stability_status"] == "phase_sign_not_calibrated"
    assert out["ac_validation"]["failure_reasons"] == ["phase_sign_not_calibrated", "near_multiple_crossing"]
    assert out["ac_validation"]["near_multiple_crossing"] is True


def test_no_crossing_analysis_without_a_usable_ac_trace(v24):
    s = sample(trace(*CLEAN))
    s["simulation"]["ac"]["completed"] = False
    out = v24.validate(s)
    av = out["ac_validation"]
    assert av["unity_crossing_count"] is None and av["near_multiple_crossing_check"] is None
    assert av["near_multiple_crossing"] is None and "ac_not_completed_or_unverified" in av["failure_reasons"]


def test_function_level_contract():
    f, db = GRID.tolist(), trace(*CLEAN).tolist()
    assert near_multiple_crossing(f, db, [{"frequency_hz": 1e4}], None) is None
    assert near_multiple_crossing(f, db, [{"frequency_hz": 1e4}], {"enabled": False}) is None
    none = near_multiple_crossing(f, db, [], {"enabled": True})
    assert none["evaluated"] is False and none["not_evaluated_reason"] == "no_unity_crossing"
    ok = near_multiple_crossing(f, db, [{"frequency_hz": 1e4}], {"enabled": True})
    assert ok["evaluated"] is True and ok["near_multiple_crossing"] is False and ok["sweep_end_gain_db"] == [db[0], db[-1]]
