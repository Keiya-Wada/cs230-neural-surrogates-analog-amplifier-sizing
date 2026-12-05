"""Shared units, design identity, grid snapping and specifications. Standard library only.

Units: W/L in um, Ibias in uA, C0/C1 in pF, R0 in ohm; gain in dB, UGBW in Hz, phase margin in degrees,
power in W, area in um2. A design's identity is its inputs at the netlist's own resolution (9 significant digits).

Area proxy (capacitors included, fixed devices excluded):
the circuit_design_workflow area model (circuit_design/area_model.py, coefficients in
configs/specs/design_constraints.json) without its 256 fixed W = L = 1 um transistors:
  A [um2] = 8 W1 (L1 + 0.6) + 4 W2 (L2 + 0.6) + 4 W3 (L3 + 0.6) + 500 (C0 + C1) + R0 * 0.69^2 / 300
8, 4 and 4 are the parallel devices each size pair sets (xm8 + xm9 with m = 4 each; xm10, m = 4; xm23, m = 4);
0.6 um is that model's per-device overhead; MIM capacitors at 2 fF/um2; R0 in P+ poly at 300 ohm/sq, 0.69 um
wide. An estimate, not a layout area.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math

FEATURES = ("W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA", "C0_pF", "C1_pF", "R0_ohm")
DC_FEATURES = FEATURES[:7]
OUTPUTS = ("gain_db", "ugbw_hz", "phase_margin_deg", "power_w")


AREA_MULTIPLICITY = (8.0, 4.0, 4.0)       # devices set by (W1, L1), (W2, L2), (W3, L3)
AREA_OVERHEAD_UM = 0.6
AREA_UM2_PER_PF = 500.0                    # MIM, 2 fF/um2
AREA_UM2_PER_OHM = 0.69 ** 2 / 300.0       # P+ poly, 300 ohm/sq, 0.69 um wide


def area_um2(x) -> float:
    """Area proxy of one design (a dict keyed by FEATURES, or a sequence in FEATURES order), in um2."""
    v = x if isinstance(x, dict) else dict(zip(FEATURES, x))
    m1, m2, m3 = AREA_MULTIPLICITY
    return float(m1 * v["W1_um"] * (v["L1_um"] + AREA_OVERHEAD_UM) + m2 * v["W2_um"] * (v["L2_um"] + AREA_OVERHEAD_UM)
                 + m3 * v["W3_um"] * (v["L3_um"] + AREA_OVERHEAD_UM) + AREA_UM2_PER_PF * (v["C0_pF"] + v["C1_pF"])
                 + AREA_UM2_PER_OHM * v["R0_ohm"])


def identity(values) -> str:
    """SHA-256 of the inputs as the netlist writes them ('%.9g'): equal netlists share one identity."""
    return sha256(json.dumps([float(f"{float(v):.9g}") for v in values]).encode()).hexdigest()


def snap_value(x: float, grid: float | None, low: float | None = None, high: float | None = None) -> float:
    """The generator's `_snap`: absolute grid multiples rounded to 9 decimals, clamped to grid-aligned bounds."""
    x = float(x)
    if grid:
        x = round(round(x / grid) * grid, 9)
        if low is not None:
            x = max(x, round(math.ceil(low / grid - 1e-9) * grid, 9))
        if high is not None:
            x = min(x, round(math.floor(high / grid + 1e-9) * grid, 9))
    else:
        if low is not None:
            x = max(x, low)
        if high is not None:
            x = min(x, high)
    return float(x)


@dataclass(frozen=True)
class Margins:
    """Safety margins for the optimizer's targets only (never for acceptance). Gain and PM additive (dB, deg);
    UGBW and power relative: target UGBW >= (1 + ugbw_rel) * spec, power <= (1 - power_rel) * spec."""
    gain_db: float = 0.0
    ugbw_rel: float = 0.0
    phase_margin_deg: float = 0.0
    power_rel: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in asdict(self).values()) or self.power_rel >= 1:
            raise ValueError("margins must be finite, nonnegative, power_rel below 1")


@dataclass(frozen=True)
class Specs:
    """A request. `max_area_um2` is optional; when it is set, `meets` and `failed` need y['area_um2'] (the area
    proxy of the design, `area_um2`), which is exact, so `tightened` applies no margin to it."""
    min_gain_db: float
    min_ugbw_hz: float
    min_phase_margin_deg: float
    max_power_w: float
    max_area_um2: float | None = None

    def meets(self, y: dict) -> bool:
        return (y["gain_db"] >= self.min_gain_db and y["ugbw_hz"] >= self.min_ugbw_hz
                and y["phase_margin_deg"] >= self.min_phase_margin_deg and y["power_w"] <= self.max_power_w
                and (self.max_area_um2 is None or y["area_um2"] <= self.max_area_um2))

    def failed(self, y: dict) -> tuple[str, ...]:
        """The outputs that miss this specification."""
        checks = [("gain_db", y["gain_db"] < self.min_gain_db), ("ugbw_hz", y["ugbw_hz"] < self.min_ugbw_hz),
                  ("phase_margin_deg", y["phase_margin_deg"] < self.min_phase_margin_deg),
                  ("power_w", y["power_w"] > self.max_power_w)]
        if self.max_area_um2 is not None:
            checks.append(("area_um2", y["area_um2"] > self.max_area_um2))
        return tuple(k for k, bad in checks if bad)

    def tightened(self, m: Margins) -> "Specs":
        return Specs(self.min_gain_db + m.gain_db, self.min_ugbw_hz * (1 + m.ugbw_rel),
                     self.min_phase_margin_deg + m.phase_margin_deg, self.max_power_w * (1 - m.power_rel),
                     self.max_area_um2)

    def as_dict(self) -> dict:
        d = asdict(self)
        if d["max_area_um2"] is None:          # requests without an area limit keep their earlier form
            del d["max_area_um2"]
        return d


def load_requests(path) -> list[tuple[str, Specs]]:
    """(request_id, Specs) for every request of a specification set (circuit_design_workflow format, plus the
    optional `max_area_um2` of the benchmark's hard sets)."""
    from pathlib import Path
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = ("min_gain_db", "min_ugbw_hz", "min_phase_margin_deg", "max_power_w")
    return [(r["request_id"], Specs(**{k: float(r[k]) for k in keys},
                                    max_area_um2=None if r.get("max_area_um2") is None else float(r["max_area_um2"])))
            for r in payload["requests"]]
