"""Validate *normalized* ngspice results for Leung_NMCNR_Pin_3.

Adapter contract: numeric fields use SI units (V, A, Hz, W), except gain in dB
and phase in degrees. The simulator/collector is responsible for probing
SKY130 model internals and assembling the normalized device records. This
module does not infer BSIM internal probe names from subcircuit names.

The 24-device policy defines the OP labels for newly simulated designs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml


def finite_number(value: Any) -> float | None:
    """Reject booleans, non-numeric fields, NaN and infinite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    devs = config["operating_point"]["devices"]
    expected = {f"xm{i}" for i in range(24)}
    if set(devs) != expected:
        raise ValueError(f"Config must describe xm0..xm23; missing={sorted(expected-set(devs))}, extra={sorted(set(devs)-expected)}")
    if sum(d["type"] == "pmos" for d in devs.values()) != 12 or sum(d["type"] == "nmos" for d in devs.values()) != 12:
        raise ValueError("Expected 12 PMOS and 12 NMOS transistors")
    for key, device in devs.items():
        if len(device["terminals"]) != 4:
            raise ValueError(f"{key} must have drain/gate/source/bulk net names")
    if config["operating_point"].get("policy") == DEVICE_ROLES_POLICY:
        _check_roles(config["operating_point"])
    return config


DEVICE_ROLES_POLICY = "device_roles"
ROLES = ("saturation", "diode", "relaxed")
BOLTZMANN_OVER_Q = 8.617333262e-5  # V/K


def _check_roles(op: dict) -> None:
    """Roles must partition all 24 devices; diodes must be gate-drain connected in the manifest.

    The manifest itself is checked against the pinned netlist by validate_netlist, so the
    diode topology comes from the netlist, not from numerical gate/drain voltages.
    """
    roles = op.get("device_roles") or {}
    sets = {r: set(roles.get(r) or []) for r in ROLES}
    if set(roles) - set(ROLES):
        raise ValueError(f"unknown device roles {sorted(set(roles) - set(ROLES))}")
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            if sets[a] & sets[b]:
                raise ValueError(f"devices in both {a} and {b}: {sorted(sets[a] & sets[b])}")
    union = set().union(*sets.values())
    if union != set(op["devices"]):
        raise ValueError(f"device_roles must cover xm0..xm23 exactly; missing={sorted(set(op['devices']) - union)}, "
                         f"extra={sorted(union - set(op['devices']))}")
    for name in sets["diode"]:
        drain, gate = (t.lower() for t in op["devices"][name]["terminals"][:2])
        if drain != gate:
            raise ValueError(f"{name} is in device_roles.diode but its gate ({gate}) is not its drain ({drain})")


def validate_netlist(path: str | Path, config: dict) -> dict:
    """Preflight the local AnalogGym netlist against all 24 devices/pins.

    Checks X-MOS instance lines in the .subckt; never assumes `main` matches
    the source commit used for the dataset. Raise ValueError on divergence.
    """
    netlist = Path(path).read_text(encoding="utf-8")
    observed: dict[str, dict] = {}
    for line in netlist.splitlines():
        parts = line.strip().split()
        if len(parts) < 6 or not re.fullmatch(r"xm\d+", parts[0], re.I):
            continue
        name = parts[0].lower()
        model = parts[5].lower()
        kind = "pmos" if "pfet" in model else "nmos" if "nfet" in model else None
        observed[name] = {"type": kind, "terminals": [p.lower() for p in parts[1:5]]}
    expected = config["operating_point"]["devices"]
    problems: list[str] = []
    if set(observed) != set(expected):
        problems.append(f"device IDs differ: observed={sorted(observed)}, expected={sorted(expected)}")
    for name, spec in expected.items():
        if name in observed:
            if spec["type"] != observed[name]["type"]:
                problems.append(f"{name}: type differs")
            if [p.lower() for p in spec["terminals"]] != observed[name]["terminals"]:
                problems.append(f"{name}: D/G/S/B nets differ")
    if problems:
        raise ValueError("Netlist/config mismatch: " + "; ".join(problems))
    return {"device_count": len(observed), "sha256": hashlib.sha256(netlist.encode()).hexdigest(), "matched": True}


def _lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def _unwrap(phases: list[float]) -> list[float]:
    """Simple continuous-phase unwrapping of ordered radians."""
    result = [phases[0]]
    for phase in phases[1:]:
        delta = (phase - result[-1] + math.pi) % (2 * math.pi) - math.pi
        result.append(result[-1] + delta)
    return result


def _unity_crossings(freq: list[float], db: list[float], phase: list[float]) -> list[dict]:
    """All 0-dB crossings with log-frequency interpolation and exact-zero runs.

    An isolated zero-dB point is a crossing only if neighboring signs differ.
    Tangencies and flat zero-dB plateaus are marked ambiguous. This avoids
    falsely trusting a trace which merely touches 0 dB.
    """
    crossings: list[dict] = []
    count = len(freq)
    i = 0
    while i < count:
        if db[i] == 0.0:
            j = i
            while j + 1 < count and db[j + 1] == 0.0:
                j += 1
            if i == 0 or j == count - 1:
                direction = "boundary"
            elif j > i:
                direction = "plateau"
            elif db[i - 1] > 0 > db[j + 1]:
                direction = "down"
            elif db[i - 1] < 0 < db[j + 1]:
                direction = "up"
            else:
                direction = "tangent"
            crossings.append({"frequency_hz": freq[i], "phase_deg": math.degrees(phase[i]),
                              "direction": direction, "at_boundary": i == 0 or j == count - 1})
            i = j + 1
            continue
        if i + 1 < count and db[i] * db[i + 1] < 0:
            t = -db[i] / (db[i + 1] - db[i])
            f = 10 ** _lerp(math.log10(freq[i]), math.log10(freq[i + 1]), t)
            crossings.append({"frequency_hz": f,
                              "phase_deg": math.degrees(_lerp(phase[i], phase[i + 1], t)),
                              "direction": "down" if db[i] > 0 else "up", "at_boundary": False})
        i += 1
    return crossings


def _phase_quality(db: list[float], phase: list[float], rule: dict | None) -> dict | None:
    """Measurement-quality screen for the open-loop phase (policy 2.3.0); None if disabled.

    `phase` is unwrapped from the lowest-frequency point's principal value (-180, 180], which is
    the calibrated low-frequency branch (about 0 deg for a positive DC gain). The response is
    suspect if that branch is not near 0 deg, or if the unwrapped phase rises above
    `phase_threshold_deg` where |A| is at least `min_gain_drop_db` below its low-frequency value.
    A stable minimum-phase amplifier stays well below 0 deg there; a rise above it is typical
    of right-half-plane open-loop poles. This is a screening rule, not a stability proof.
    """
    if not rule or not rule.get("enabled"):
        return None
    deg = [math.degrees(p) for p in phase]
    offset = 360.0 * math.floor((deg[0] + 180.0) / 360.0)    # normalize: deg[0] in [-180, 180)
    deg = [d - offset for d in deg]
    drop = float(rule.get("min_gain_drop_db", 20.0))
    threshold = float(rule.get("phase_threshold_deg", 0.0))
    after = [p for d, p in zip(db, deg) if d <= db[0] - drop]
    max_after = max(after) if after else None
    lf_limit = float(rule.get("max_abs_low_frequency_phase_deg", 90.0))
    if abs(deg[0]) > lf_limit:
        reason = "low_frequency_phase_off_branch"
    elif max_after is not None and max_after > threshold:
        reason = "phase_rises_above_threshold_after_gain_drop"
    else:
        reason = None
    return {"suspect": reason is not None, "reason": reason, "low_frequency_phase_deg": deg[0],
            "max_phase_deg_after_gain_drop": max_after, "min_gain_drop_db": drop, "phase_threshold_deg": threshold}


GAIN_PEAKING_THRESHOLD_DB = 0.5


def gain_peaking(freq: list[float], db: list[float], rule: dict | None = None) -> dict | None:
    """Open-loop gain peaking annotation (added 2026-11-28). An annotation only, never a gate.

    The response peaks when |A| at any swept frequency is more than `threshold_db` (default 0.5 dB)
    above the DC gain. The DC gain is |A| at the lowest swept frequency: the same value as the
    `gain_db` metric. If the dominant pole lies near or below that frequency, the true DC gain is
    higher than this reference (`phase_quality.low_frequency_phase_deg` shows how far off the
    reference is). Only sampled points are compared, so a peak narrower than the grid, or outside
    the sweep, is not seen. The rule lives in the policy's `ac.gain_peaking` mapping (`enabled`,
    `threshold_db`); when that mapping is absent the defaults apply, so the 2.3.0 policy file (and
    its hash) is unchanged. Returns None when `enabled` is false.
    """
    rule = rule or {}
    if rule.get("enabled", True) is False:
        return None
    threshold = float(rule.get("threshold_db", GAIN_PEAKING_THRESHOLD_DB))
    dc = db[0]
    i = max(range(len(db)), key=db.__getitem__)             # first index of the largest |A|
    above = [k for k, d in enumerate(db) if d - dc > threshold]
    return {"peaking": bool(above), "max_gain_above_dc_db": db[i] - dc, "peak_frequency_hz": freq[i],
            "dc_gain_db": dc, "dc_reference_frequency_hz": freq[0], "threshold_db": threshold,
            "points_above_threshold": len(above),
            "frequency_range_above_threshold_hz": [freq[above[0]], freq[above[-1]]] if above else None}


NEAR_MULTIPLE_CROSSING_MARGIN_DB = 0.5
TURNING_POINT_TOLERANCE_DB = 1.0e-6


def _turning_points(db: list[float], tol: float) -> list[tuple[int, str]]:
    """Confirmed turning points of a sampled trace, in order: [(index, 'min' | 'max')], alternating.

    Hysteresis `tol` (dB): a maximum is confirmed once the trace has fallen more than `tol` below it, a minimum once
    it has risen more than `tol` above it. A wiggle no larger than `tol` (numerical jitter) is never a turning point.
    The first and last sweep points are never turning points: what lies beyond them is not observed.
    """
    n = len(db)
    points: list[tuple[int, str]] = []
    hi_i = lo_i = 0
    look_for_max = True
    for k in range(n):
        if db[k] > db[hi_i]:
            hi_i = k
        if db[k] < db[lo_i]:
            lo_i = k
        if look_for_max and db[k] < db[hi_i] - tol:
            points.append((hi_i, "max"))
            lo_i, look_for_max = k, False
        elif not look_for_max and db[k] > db[lo_i] + tol:
            points.append((lo_i, "min"))
            hi_i, look_for_max = k, True
    return [(i, kind) for i, kind in points if 0 < i < n - 1]


def _vertex_db(x: list[float], y: list[float]) -> float:
    """Value at the vertex of the parabola through three points (x in log10 Hz, y in dB)."""
    (x0, x1, x2), (y0, y1, y2) = x, y
    a = ((y2 - y1) / (x2 - x1) - (y1 - y0) / (x1 - x0)) / (x2 - x0)
    if a == 0:
        return y1
    b = (y1 - y0) / (x1 - x0) - a * (x1 + x0)
    c = y0 - a * x0 * x0 - b * x0
    return c - b * b / (4 * a)


def near_multiple_crossing(freq: list[float], db: list[float], crossings: list[dict],
                           rule: dict | None) -> dict | None:
    """Near-multiple-crossing margin (measurement policy 2.4.0, added 2026-11-28). None when disabled.

    For a response with exactly one 0 dB crossing, the qualifying secondary extrema are the turning points of |A|
    that approach 0 dB without crossing it: minima at or above 0 dB and maxima at or below 0 dB. The margin is
    min |G| over them (sampled points): the smallest uniform shift of |A| that would add crossings. It is None when
    the trace has no qualifying turning point; a monotonic crossing has none, however slowly it passes the band.
      near        margin <= margin_db (the provisional 0.5 dB rule).
      unresolved  not near, but the sweep cannot rule it out: the parabola through a qualifying turning point and its
                  two neighbours (log frequency) reaches within margin_db of 0 dB, or crosses it, between samples
                  ('extremum_between_samples'); or a sweep end point lies within margin_db of 0 dB, so a turning point
                  just outside the sweep is possible ('sweep_end_within_margin').
    Turning points use hysteresis `turning_point_tolerance_db` (numerical floor, default 1e-6 dB), on top of the
    existing crossing detector, which is unchanged. Responses with no crossing or with several are not evaluated
    here (multiple crossings are rejected by the existing rule). Rule settings: `ac.near_multiple_crossing`
    (`enabled`, `margin_db`, `turning_point_tolerance_db`); absent or not enabled -> None (policy 2.3.0 behaviour).
    A screening rule for robustness to small gain changes, not a PVT guarantee.
    """
    if not rule or not rule.get("enabled"):
        return None
    margin = float(rule.get("margin_db", NEAR_MULTIPLE_CROSSING_MARGIN_DB))
    tol = float(rule.get("turning_point_tolerance_db", TURNING_POINT_TOLERANCE_DB))
    out = {"margin_db": margin, "turning_point_tolerance_db": tol, "evaluated": len(crossings) == 1,
           "not_evaluated_reason": None, "secondary_crossing_margin_db": None,
           "secondary_crossing_margin_refined_db": None, "near_multiple_crossing": None, "unresolved": None,
           "unresolved_reason": None, "qualifying_turning_points": None, "nearest": None,
           "sweep_end_gain_db": [db[0], db[-1]]}
    if len(crossings) != 1:
        out["not_evaluated_reason"] = "multiple_unity_crossings" if crossings else "no_unity_crossing"
        return out
    fc = crossings[0]["frequency_hz"]
    lf = [math.log10(f) for f in freq]
    found = []
    for i, kind in _turning_points(db, tol):
        if (kind == "min" and db[i] >= 0) or (kind == "max" and db[i] <= 0):
            v = _vertex_db(lf[i - 1:i + 2], db[i - 1:i + 2])
            refined = abs(v) if (v >= 0) == (db[i] >= 0) else 0.0      # sign change: crosses between samples
            found.append({"frequency_hz": freq[i], "gain_db": db[i], "refined_gain_db": v,
                          "kind": "valley_above_unity" if kind == "min" else "peak_below_unity",
                          "side": "before_crossing" if freq[i] < fc else "after_crossing",
                          "margin_db": abs(db[i]), "refined_margin_db": refined})
    out["qualifying_turning_points"] = len(found)
    if found:
        nearest = min(found, key=lambda p: p["margin_db"])
        out.update(secondary_crossing_margin_db=nearest["margin_db"], nearest=nearest,
                   secondary_crossing_margin_refined_db=min(p["refined_margin_db"] for p in found))
    near = found != [] and out["secondary_crossing_margin_db"] <= margin
    reason = None
    if not near:
        if found and out["secondary_crossing_margin_refined_db"] <= margin:
            reason = "extremum_between_samples"
        elif min(abs(db[0]), abs(db[-1])) <= margin:
            reason = "sweep_end_within_margin"
    out.update(near_multiple_crossing=near, unresolved=reason is not None, unresolved_reason=reason)
    return out


PASS_STATUS = "single_crossing_phase_margin_available"
FAILURE_REASON_NAMES = {"ambiguous_multiple_crossings": "multiple_unity_crossings"}


def _failure_reasons(status: str, metrics: dict, near: dict | None) -> list[str]:
    """Machine-readable reasons a record is not measurement-valid (empty if it is), without duplicates.
    The stability status first (multiple crossings as `multiple_unity_crossings`), then the near-crossing rule's
    result where it applies (also when another rule already failed), then the remaining untrusted-metric reasons."""
    reasons = [] if status == PASS_STATUS else [status]
    if near and near["near_multiple_crossing"]:
        reasons.append("near_multiple_crossing")
    elif near and near["unresolved"]:
        reasons.append("near_multiple_crossing_unresolved")
    reasons += [m["reason"] for m in metrics.values() if not m["trusted"] and m.get("reason")]
    out: list[str] = []
    for r in (FAILURE_REASON_NAMES.get(r, r) for r in reasons):
        if r not in out:
            out.append(r)
    return out


class ResultValidator:
    def __init__(self, config: dict):
        self.config = config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ResultValidator":
        return cls(load_config(path))

    def _role(self, name: str) -> str:
        roles = self.config["operating_point"]["device_roles"]
        return next(r for r in ROLES if name in (roles.get(r) or []))

    def _device_check_roles(self, name: str, data: Any, spec: dict, temperature_c: float) -> dict:
        """Policy 2.2.0: rule depends on the device's circuit role.

        saturation: VDS_eff >= |VDSAT| + margin  OR  (VDS_eff >= k*VT AND |gds|/|Id| <= max).
                    Passes if any available criterion passes; fails only if every criterion
                    has evidence and fails; otherwise unknown.
        diode:      gate-drain connected (checked at load) and VDS_eff >= k*VT.
        relaxed:    finite terminal data and |Id| >= minimum; no region requirement.
        Weak inversion is allowed everywhere; overdrive is reported as a diagnostic only.
        """
        policy = self.config["operating_point"]
        role = self._role(name)
        vt = BOLTZMANN_OVER_Q * (temperature_c + 273.15)
        result = {"status": "unknown", "role": role, "reasons": [], "overdrive_v": None,
                  "vds_eff_v": None, "saturation_margin_v": None, "gds_over_id_per_v": None,
                  "abs_id_a": None, "criteria": {}}
        if not isinstance(data, dict):
            result["reasons"].append("device_measurements_missing")
            return result
        required = ("vd_v", "vg_v", "vs_v", "vb_v", "vth_v", "id_a")
        values = {k: finite_number(data.get(k)) for k in required}
        if any(v is None for v in values.values()):
            result["reasons"].append("incomplete_or_nonfinite_operating_point")
            return result
        vd, vg, vs, vb, vth, id_a = (values[k] for k in required)
        nmos = spec["type"] == "nmos"
        if "type" in data and data["type"] != spec["type"]:
            result["reasons"].append("device_type_mismatch")
            return result
        vds = (vd - vs) if nmos else (vs - vd)
        result.update(vds_eff_v=vds, abs_id_a=abs(id_a),
                      overdrive_v=(vg - vs - vth) if nmos else (vs - vg - abs(vth)))
        if abs(id_a) < float(policy["min_abs_drain_current_a"]):
            result["reasons"].append("insufficient_drain_current")
            result["status"] = "fail"
            return result
        min_vds = float(policy["min_vds_over_vt"]) * vt
        if role == "relaxed":
            result["status"] = "pass"
            return result
        if role == "diode":
            ok = vds >= min_vds
            result["criteria"]["diode_vds_ge_k_vt"] = ok
            if not ok:
                result["reasons"].append("diode_vds_below_k_vt")
            result["status"] = "pass" if ok else "fail"
            return result
        sat = finite_number(data.get("vdsat_v"))
        gds = finite_number(data.get("gds_s"))
        model_ok = None
        if sat is not None:
            result["saturation_margin_v"] = vds - abs(sat)
            model_ok = vds - abs(sat) >= float(policy["min_saturation_margin_v"])
        gds_ok = None
        if gds is not None:
            result["gds_over_id_per_v"] = abs(gds) / abs(id_a)
            gds_ok = vds >= min_vds and abs(gds) / abs(id_a) <= float(policy["max_gds_over_id_per_v"])
        result["criteria"] = {"model_vdsat": model_ok, "weak_inversion_gds": gds_ok}
        if model_ok or gds_ok:
            result["status"] = "pass"
        elif model_ok is False and gds_ok is False:
            result["status"] = "fail"
            result["reasons"].append("not_current_saturated")
        else:
            result["reasons"].append("saturation_evidence_incomplete")
        return result

    def _device_check(self, name: str, data: Any, spec: dict) -> dict:
        result = {"status": "unknown", "reasons": [], "overdrive_v": None,
                  "saturation_margin_v": None, "abs_id_a": None}
        if not isinstance(data, dict):
            result["reasons"].append("device_measurements_missing")
            return result
        required = ("vd_v", "vg_v", "vs_v", "vb_v", "vth_v", "id_a")
        values = {k: finite_number(data.get(k)) for k in required}
        if any(v is None for v in values.values()):
            result["reasons"].append("incomplete_or_nonfinite_operating_point")
            return result
        vd, vg, vs, vb, vth, id_a = (values[k] for k in required)
        polarity = spec["type"]
        if "type" in data and data["type"] != polarity:
            result["reasons"].append("device_type_mismatch")
            return result
        vds_eff = (vd - vs) if polarity == "nmos" else (vs - vd)
        overdrive = (vg - vs - vth) if polarity == "nmos" else (vs - vg - abs(vth))
        result["overdrive_v"] = overdrive
        result["abs_id_a"] = abs(id_a)
        sat = finite_number(data.get("vdsat_v"))
        policy = self.config["operating_point"]
        if sat is None and policy.get("require_model_vdsat", True):
            result["reasons"].append("model_vdsat_unavailable")
            # Even if overdrive/current reveal failure, incomplete region
            # evidence remains unknown to avoid overstating the OP label.
            return result
        sat_required = abs(sat) if sat is not None else max(0.0, overdrive)
        margin = vds_eff - sat_required
        result["saturation_margin_v"] = margin
        if overdrive <= float(policy["min_overdrive_v"]):
            result["reasons"].append("nonpositive_overdrive")
        if abs(id_a) < float(policy["min_abs_drain_current_a"]):
            result["reasons"].append("insufficient_drain_current")
        if margin < float(policy["min_saturation_margin_v"]):
            result["reasons"].append("insufficient_saturation_margin")
        result["status"] = "fail" if result["reasons"] else "pass"
        return result

    def _shared_net_errors(self, data: dict) -> list[str]:
        """Detect contradictory D/G/S/B voltages on the same schematic net.

        Net consistency errors indicate a broken collector, not an electrically
        invalid transistor; such samples must receive an unknown OP label.
        """
        policy = self.config["operating_point"]
        aliases = {k.lower(): v.lower() for k, v in policy.get("pin_aliases", {}).items()}
        seen: dict[str, tuple[str, float]] = {}
        errors: list[str] = []
        for device, spec in policy["devices"].items():
            record = data.get(device)
            if not isinstance(record, dict):
                continue
            for net, field in zip(spec["terminals"], ("vd_v", "vg_v", "vs_v", "vb_v")):
                value = finite_number(record.get(field))
                if value is None:
                    continue
                net_key = aliases.get(net.lower(), net.lower())
                if net_key not in seen:
                    seen[net_key] = (f"{device}.{field}", value)
                elif abs(seen[net_key][1] - value) > float(policy["shared_net_voltage_tolerance_v"]):
                    errors.append(f"{net_key}: {seen[net_key][0]}={seen[net_key][1]:.6g} vs "
                                  f"{device}.{field}={value:.6g}")
        return errors

    def _check_inputs(self, sample: dict) -> dict:
        params = sample.get("inputs", {})
        params = params if isinstance(params, dict) else {}
        rule = self.config["inputs"]
        absent_or_invalid = [key for key in rule["required"]
                             if (v := finite_number(params.get(key))) is None or
                             (rule.get("strictly_positive", True) and v <= 0)]
        return {"valid": not absent_or_invalid, "invalid_or_missing": absent_or_invalid}

    def _check_dc(self, sample: dict) -> dict:
        """Fail closed unless an explicit successful DC analysis is reported.

        The collector must record the final .op outcome; recovery warnings about
        attempted gmin/source stepping do NOT prove failure if .op succeeded.
        """
        sim = sample.get("simulation", {})
        dc = sim.get("dc") if isinstance(sim, dict) else None
        if not isinstance(dc, dict):
            return {"status": "unknown", "reason": "dc_status_missing"}
        converged = dc.get("converged")
        if converged is False:
            return {"status": "not_converged", "reason": "dc_solver_nonconvergence"}
        if converged is not True:
            return {"status": "unknown", "reason": "dc_convergence_unverified"}
        policy = self.config["dc_convergence"]
        if policy.get("require_zero_returncode", True):
            rc = dc.get("returncode")
            if isinstance(rc, bool) or not isinstance(rc, int) or rc != 0:
                return {"status": "unknown", "reason": "dc_process_status_conflict_or_missing"}
        if policy.get("require_solution_present", True) and dc.get("solution_present") is not True:
            return {"status": "unknown", "reason": "dc_solution_not_confirmed"}
        return {"status": "converged", "reason": None}

    def _check_op(self, sample: dict, dc: dict) -> dict:
        if dc["status"] != "converged":
            return {"op_valid_v2": None, "status": "unavailable", "failed_transistors": [],
                    "unknown_transistors": list(self.config["operating_point"]["devices"]),
                    "devices": {}, "reasons": [dc["reason"]]}
        source = sample.get("operating_point", {})
        policy = self.config["operating_point"]
        if not isinstance(source, dict) or str(source.get("instance", "")).lower() != policy["expected_instance"].lower():
            return {"op_valid_v2": None, "status": "op_instance_unverified",
                    "failed_transistors": [], "unknown_transistors": list(policy["devices"]),
                    "devices": {}, "reasons": ["op_instance_unverified"]}
        temp = finite_number(source.get("temperature_c"))
        if temp is None or abs(temp - float(policy["expected_temperature_c"])) > float(policy["temperature_tolerance_c"]):
            return {"op_valid_v2": None, "status": "op_temperature_unverified",
                    "failed_transistors": [], "unknown_transistors": list(policy["devices"]),
                    "devices": {}, "reasons": ["op_temperature_unverified"]}
        data = source.get("devices", {})
        if not isinstance(data, dict):
            data = {}
        inconsistencies = self._shared_net_errors(data)
        if policy.get("policy") == DEVICE_ROLES_POLICY:
            outcomes = {name: self._device_check_roles(name, data.get(name), spec, temp)
                        for name, spec in policy["devices"].items()}
        else:
            outcomes = {name: self._device_check(name, data.get(name), spec)
                        for name, spec in policy["devices"].items()}
        failed = [name for name, entry in outcomes.items() if entry["status"] == "fail"]
        unknown = [name for name, entry in outcomes.items() if entry["status"] == "unknown"]
        label = None if inconsistencies else False if failed else None if unknown else True
        return {"op_valid_v2": label,
                "status": "inconsistent_device_terminals" if inconsistencies else
                          "fail" if failed else "incomplete" if unknown else "pass",
                "failed_transistors": failed, "unknown_transistors": unknown,
                "devices": outcomes,
                "shared_net_errors": inconsistencies,
                "reasons": (["device_rule_violated"] if failed else []) +
                           (["device_evidence_missing"] if unknown else []) +
                           (["inconsistent_device_terminals"] if inconsistencies else [])}

    def _check_power(self, sample: dict, dc: dict) -> dict:
        values = sample.get("power", {})
        policy = self.config["power"]
        bad = {"value": None, "trusted": False, "reason": "missing_or_invalid_supply_measurement"}
        if not isinstance(values, dict):
            return bad
        voltage = finite_number(values.get("supply_voltage_v"))
        current = finite_number(values.get("supply_current_a"))
        if voltage is None or current is None:
            return bad
        if str(values.get("source", "")).lower() != policy["expected_voltage_source"].lower():
            return {**bad, "reason": "wrong_supply_source"}
        if str(values.get("instance", "")).lower() != policy["expected_instance"].lower():
            return {**bad, "reason": "wrong_circuit_instance"}
        if abs(voltage - float(policy["expected_supply_voltage_v"])) > float(policy["supply_voltage_tolerance_v"]):
            return {**bad, "reason": "unexpected_supply_voltage"}
        temperature = finite_number(values.get("temperature_c"))
        if temperature is None or abs(temperature - float(policy["expected_temperature_c"])) > float(policy["temperature_tolerance_c"]):
            return {**bad, "reason": "power_temperature_unverified"}
        power = -voltage * current
        if policy.get("require_positive_power", True) and power <= 0:
            return {**bad, "reason": "nonpositive_power_or_wrong_current_sign"}
        if dc["status"] != "converged":
            return {**bad, "reason": "dc_not_converged_or_unverified"}
        return {"value": power, "trusted": True, "reason": None}

    def _check_ac(self, sample: dict, dc: dict) -> dict:
        empty = {"gain_db": {"value": None, "trusted": False, "reason": "ac_unavailable"},
                 "ugbw_hz": {"value": None, "trusted": False, "reason": "ac_unavailable"},
                 "phase_margin_deg": {"value": None, "trusted": False, "reason": "ac_unavailable"},
                 "crossings": [], "crossings_evaluated": False, "gain_peaking": None, "near_multiple_crossing": None,
                 "stability_status": "ac_unavailable"}
        if dc["status"] != "converged":
            return {**empty, "stability_status": "dc_not_converged_or_unverified"}
        sim = sample.get("simulation", {})
        ac_run = sim.get("ac") if isinstance(sim, dict) else None
        if not isinstance(ac_run, dict) or ac_run.get("returncode") != 0 or ac_run.get("completed") is not True:
            return {**empty, "stability_status": "ac_not_completed_or_unverified"}
        ac = sample.get("ac", {})
        config = self.config["ac"]
        if not isinstance(ac, dict) or ac.get("trace_kind") != config["trace_kind"]:
            return {**empty, "stability_status": "ac_trace_kind_invalid"}
        freq = ac.get("frequency_hz")
        reals = ac.get("gain_real")
        imags = ac.get("gain_imag")
        if not all(isinstance(v, list) for v in (freq, reals, imags)):
            return {**empty, "stability_status": "ac_arrays_missing"}
        if len(freq) < int(config["min_points"]) or not (len(freq) == len(reals) == len(imags)):
            return {**empty, "stability_status": "ac_arrays_wrong_length"}
        f = [finite_number(v) for v in freq]
        r = [finite_number(v) for v in reals]
        im = [finite_number(v) for v in imags]
        if any(v is None for arr in (f, r, im) for v in arr):
            return {**empty, "stability_status": "ac_nonfinite"}
        if any(v <= 0 for v in f) or any(b <= a for a, b in zip(f, f[1:])):
            return {**empty, "stability_status": "ac_frequency_grid_invalid"}
        steps = [math.log10(b/a) for a, b in zip(f, f[1:])]
        if max(steps) > float(config["max_log10_frequency_step"]) + 1e-12:
            return {**empty, "stability_status": "ac_frequency_grid_too_coarse"}
        mag = [math.hypot(rv, iv) for rv, iv in zip(r, im)]
        if any(not math.isfinite(m) or m <= 0 for m in mag):
            return {**empty, "stability_status": "ac_magnitude_invalid"}
        db = [20*math.log10(m) for m in mag]
        phase = _unwrap([math.atan2(iv, rv) for rv, iv in zip(r, im)])
        gain = {"value": db[0], "trusted": f[0] <= float(config["max_low_frequency_hz"]),
                "reason": None if f[0] <= float(config["max_low_frequency_hz"]) else "low_frequency_not_sampled"}
        crossings = _unity_crossings(f, db, phase)
        quality = _phase_quality(db, phase, config.get("suspect_phase_response"))
        peaking = gain_peaking(f, db, config.get("gain_peaking"))     # annotation; changes no status
        near = near_multiple_crossing(f, db, crossings, config.get("near_multiple_crossing"))
        base = {"gain_db": gain, "crossings": crossings, "crossings_evaluated": True, "phase_quality": quality,
                "gain_peaking": peaking, "near_multiple_crossing": near}
        if len(crossings) != 1:
            status = "ambiguous_multiple_crossings" if len(crossings) > 1 else "no_unity_crossing"
            reason = status
            return {**base, "ugbw_hz": {"value": None, "trusted": False, "reason": reason},
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": reason},
                    "stability_status": status}
        crossing = crossings[0]
        if crossing["direction"] != "down" and config.get("require_downward_unity_crossing", True):
            reason = "non_downward_unity_crossing"
            return {**base, "ugbw_hz": {"value": None, "trusted": False, "reason": reason},
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": reason},
                    "stability_status": reason}
        if crossing["at_boundary"] and config.get("reject_crossing_at_sweep_boundary", True):
            reason = "unity_crossing_at_boundary"
            return {**base, "ugbw_hz": {"value": None, "trusted": False, "reason": reason},
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": reason},
                    "stability_status": reason}
        ugbw = {"value": crossing["frequency_hz"], "trusted": True, "reason": None}
        if config.get("require_feedback_sign_calibrated", True) and ac.get("feedback_sign_calibrated") is not True:
            return {**base, "ugbw_hz": ugbw,
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": "phase_sign_not_calibrated"},
                    "stability_status": "phase_sign_not_calibrated"}
        pm = 180.0 + crossing["phase_deg"]
        lower, upper = config["phase_margin_bounds_deg"]
        # Untrusted PMs keep value None; the measured number is kept for diagnostics.
        diag = {"measured_value_deg": pm if math.isfinite(pm) else None,
                "phase_quality_reason": quality["reason"] if quality else None}
        if not math.isfinite(pm) or not lower <= pm <= upper:
            return {**base, "ugbw_hz": ugbw,
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": "phase_margin_out_of_bounds", **diag},
                    "stability_status": "phase_margin_out_of_bounds"}
        if quality and quality["suspect"]:
            return {**base, "ugbw_hz": ugbw,
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": "suspect_phase_response", **diag},
                    "stability_status": "suspect_phase_response"}
        # Policy 2.4.0: checked last, so every earlier status keeps its meaning. UGBW and PM both come from the
        # crossing, so both become untrusted; the measured numbers are kept for diagnostics.
        if near and (near["near_multiple_crossing"] or near["unresolved"]):
            reason = "near_multiple_crossing" if near["near_multiple_crossing"] else "near_multiple_crossing_unresolved"
            return {**base,
                    "ugbw_hz": {"value": None, "trusted": False, "reason": reason, "measured_value_hz": ugbw["value"]},
                    "phase_margin_deg": {"value": None, "trusted": False, "reason": reason, **diag},
                    "stability_status": reason}
        return {**base, "ugbw_hz": ugbw, "phase_margin_deg": {"value": pm, "trusted": True, "reason": None, **diag},
                "stability_status": PASS_STATUS}

    def validate(self, sample: dict) -> dict:
        if not isinstance(sample, dict):
            raise TypeError("Sample must be a JSON mapping")
        sim = sample.get("simulation", {})
        sim = sim if isinstance(sim, dict) else {}
        input_check = self._check_inputs(sample)
        dc = self._check_dc(sample)
        op = self._check_op(sample, dc)
        ac = self._check_ac(sample, dc)
        power = self._check_power(sample, dc)
        metrics = {"gain_db": ac["gain_db"], "ugbw_hz": ac["ugbw_hz"],
                   "phase_margin_deg": ac["phase_margin_deg"], "power_w": power}
        op_valid = op["op_valid_v2"]
        classifier_eligible = bool(input_check["valid"] and op_valid is not None)
        # Strict multi-output regression: ALL four measurements must pass.
        metric_quality_mask = {name: entry["trusted"] for name, entry in metrics.items()}
        measurement_valid = all(metric_quality_mask.values())
        regression_eligible = bool(input_check["valid"] and op_valid is True and measurement_valid)
        masks = {name: regression_eligible for name in metrics}
        training_targets = {name: entry["value"] if regression_eligible else None
                            for name, entry in metrics.items()}
        ac_run = sim.get("ac")
        if dc["status"] == "not_converged":
            execution = "dc_nonconverged"
        elif dc["status"] != "converged":
            execution = "dc_unknown"
        elif isinstance(ac_run, dict) and ac_run.get("returncode") == 0 and ac_run.get("completed") is True:
            execution = "complete"
        elif isinstance(ac_run, dict) and ac_run.get("returncode") not in (None, 0):
            execution = "ac_failed"
        else:
            execution = "dc_only"
        return {
            "sample_id": sample.get("sample_id"),
            "inputs": sample.get("inputs", {}),
            "policy_version": self.config["policy_version"],
            "op_policy_version": self.config.get("op_policy_version", self.config["policy_version"]),
            "measurement_policy_version": self.config.get("measurement_policy_version", self.config["policy_version"]),
            "policy_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
            "circuit": self.config["circuit"],
            "inputs_check": input_check,
            "provenance": sample.get("provenance", {}),
            "execution_status": execution,
            "dc_convergence": dc,
            "op_valid_v2": op_valid,
            "op": op,
            "stability_status": ac["stability_status"],
            "unity_crossings": ac["crossings"],
            "phase_quality": ac.get("phase_quality"),
            "gain_peaking": ac.get("gain_peaking"),
            "ac_validation": {
                "unity_crossing_count": len(ac["crossings"]) if ac["crossings_evaluated"] else None,
                "secondary_crossing_margin_db": (ac.get("near_multiple_crossing") or {}).get("secondary_crossing_margin_db"),
                "near_multiple_crossing": (ac.get("near_multiple_crossing") or {}).get("near_multiple_crossing"),
                "measurement_valid": measurement_valid,
                "failure_reasons": _failure_reasons(ac["stability_status"], metrics, ac.get("near_multiple_crossing")),
                "near_multiple_crossing_check": ac.get("near_multiple_crossing"),
            },
            "metrics": metrics,
            "classifier_eligible": classifier_eligible,
            "measurement_valid": measurement_valid,
            "regression_eligible": regression_eligible,
            "metric_quality_mask": metric_quality_mask,
            "metric_training_mask": masks,
            "training_targets": training_targets,
        }
