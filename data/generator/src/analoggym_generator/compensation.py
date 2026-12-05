"""Stage 2: compensation-network variants (C0, C1, R0) for OP-valid designs.

The Miller capacitors C0 (net050-net044) and C1 (net049-net044) are open at DC and R0
(net044-VOUT) carries no DC current, so the operating point does not depend on them.
One DC solution per design is therefore reused for every compensation variant; each
AC job re-solves its own operating point and the pipeline checks the two agree.

R0 is sampled as alpha / gm23 (gm of the output-stage transistor from that design's DC
solution), restricted to the configured practical resistor range.
"""
from __future__ import annotations

import math

import numpy as np

from . import spice
from .netlist_builder import CircuitContext

COMP_INPUTS = ["C0_pF", "C1_pF", "R0_ohm"]
CAPACITORS = ["C0", "C1"]
REFERENCE_KIND, SAMPLED_KIND = "analoggym_reference", "sampled"


def config_errors(comp: dict) -> list[str]:
    """Schema checks for the `compensation` section (only used when enabled)."""
    errors: list[str] = []
    if not isinstance(comp.get("variants_per_design"), int) or comp["variants_per_design"] < 1:
        errors.append("compensation.variants_per_design must be a positive integer")
    if not isinstance(comp.get("seed"), int):
        errors.append("compensation.seed must be an integer")
    scheme = comp.get("sampling_scheme", PER_DESIGN_SCHEME)
    if scheme not in (PER_DESIGN_SCHEME, STRATA_SCHEME):
        errors.append(f"compensation.sampling_scheme must be {PER_DESIGN_SCHEME} or {STRATA_SCHEME}")
    edges = comp.get("alpha_strata_edges")
    if edges is not None:
        a_range = ((comp.get("resistor") or {}).get("R0") or {}).get("alpha_range")
        if scheme != STRATA_SCHEME:
            errors.append(f"compensation.alpha_strata_edges needs sampling_scheme {STRATA_SCHEME}")
        elif not (isinstance(edges, list) and len(edges) >= 2 and all(isinstance(x, (int, float)) for x in edges)
                  and all(0 < lo < hi for lo, hi in zip(edges, edges[1:]))):
            errors.append("compensation.alpha_strata_edges must be a strictly increasing list of >= 2 positive numbers")
        elif not (isinstance(a_range, list) and len(a_range) == 2
                  and math.isclose(edges[0], a_range[0]) and math.isclose(edges[-1], a_range[1])):
            errors.append("compensation.alpha_strata_edges must start and end at resistor.R0.alpha_range")
        elif comp.get("variants_per_design") != len(edges) - 1 or comp.get("alpha_strata", len(edges) - 1) != len(edges) - 1:
            errors.append("compensation: with alpha_strata_edges, variants_per_design (and alpha_strata, if given) must "
                          "equal the number of strata, len(alpha_strata_edges) - 1 (one sampled variant per stratum)")
    elif scheme == STRATA_SCHEME and comp.get("variants_per_design") != comp.get("alpha_strata", 3):
        errors.append("compensation: with alpha_strata_across_designs, variants_per_design must equal alpha_strata "
                      "(one sampled variant per alpha stratum)")
    if comp.get("method") not in ("latin_hypercube", "uniform_random"):
        errors.append("compensation.method must be latin_hypercube or uniform_random")
    m = comp.get("max_op_valid_designs")
    if m is not None and (not isinstance(m, int) or m < 1):
        errors.append("compensation.max_op_valid_designs must be null or a positive integer")
    caps = comp.get("capacitors") or {}
    if sorted(caps) != CAPACITORS:
        errors.append("compensation.capacitors must define exactly C0 and C1")
    for name, c in caps.items():
        rng = c.get("scale_range") if c.get("reference") == "analoggym_default" else c.get("range_pF")
        if c.get("reference") not in ("analoggym_default", None):
            errors.append(f"compensation.capacitors.{name}.reference must be analoggym_default or omitted")
        if not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(x, (int, float)) for x in rng) and 0 < rng[0] < rng[1]):
            errors.append(f"compensation.capacitors.{name}: need scale_range (with reference) or range_pF as [lo, hi], 0 < lo < hi")
        if c.get("scale", "log") not in ("log", "linear") or not isinstance(c.get("spice_parameter"), str):
            errors.append(f"compensation.capacitors.{name}: spice_parameter and scale (log|linear) required")
    r = (comp.get("resistor") or {}).get("R0") or {}
    if r.get("method") != "gm_guided":
        errors.append("compensation.resistor.R0.method must be gm_guided")
    for key in ("alpha_range", "r_range_ohm"):
        v = r.get(key)
        if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and 0 < v[0] < v[1]):
            errors.append(f"compensation.resistor.R0.{key} must be [lo, hi] with 0 < lo < hi (write 1.0e+6, not 1e6)")
    if r.get("alpha_scale", "log") not in ("log", "linear") or not isinstance(r.get("gm_device"), str) \
            or not isinstance(r.get("spice_parameter"), str):
        errors.append("compensation.resistor.R0: spice_parameter, gm_device and alpha_scale (log|linear) required")
    tol = comp.get("dc_reuse_tolerance_v")
    if not isinstance(tol, (int, float)) or tol <= 0:
        errors.append("compensation.dc_reuse_tolerance_v must be positive")
    return errors


def reference_values(cfg: dict, ctx: CircuitContext) -> dict[str, float]:
    """AnalogGym default C0/C1 (pF) and R0 (ohm) from the pinned design-variables file."""
    comp = cfg["compensation"]
    return {"C0_pF": spice.spice_number(ctx.defaults[comp["capacitors"]["C0"]["spice_parameter"]]) * 1e12,
            "C1_pF": spice.spice_number(ctx.defaults[comp["capacitors"]["C1"]["spice_parameter"]]) * 1e12,
            "R0_ohm": spice.spice_number(ctx.defaults[comp["resistor"]["R0"]["spice_parameter"]])}


def spice_overrides(variant: dict, cfg: dict) -> dict[str, str]:
    comp, x = cfg["compensation"], variant["inputs"]
    return {comp["capacitors"]["C0"]["spice_parameter"]: f"{x['C0_pF'] * 1e-12:.9g}",
            comp["capacitors"]["C1"]["spice_parameter"]: f"{x['C1_pF'] * 1e-12:.9g}",
            comp["resistor"]["R0"]["spice_parameter"]: f"{x['R0_ohm']:.9g}"}


def _interp(u: float, lo: float, hi: float, scale: str) -> float:
    if scale == "log":
        return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    return lo + u * (hi - lo)


def _round(x: float, grid: float) -> float:
    return float(round(round(x / grid) * grid, 9))


STRATA_SCHEME, PER_DESIGN_SCHEME = "alpha_strata_across_designs", "per_design_lhs"
STRATUM_NAMES = {3: ["lower", "middle", "upper"]}


def _alpha_window(gm_s: float | None, cfg: dict) -> tuple[float, float] | str:
    """Effective alpha range for one design, or a reason why there is none."""
    if gm_s is None or not math.isfinite(gm_s) or gm_s <= 0:
        return "gm_unavailable"
    r = cfg["compensation"]["resistor"]["R0"]
    a_lo, a_hi = (float(x) for x in r["alpha_range"])
    r_lo, r_hi = (float(x) for x in r["r_range_ohm"])
    # Restrict alpha so that R0 = alpha/gm stays inside the practical resistor range.
    eff_lo, eff_hi = max(a_lo, r_lo * gm_s), min(a_hi, r_hi * gm_s)
    return (eff_lo, eff_hi) if eff_lo < eff_hi else "alpha_range_infeasible_for_resistor_range"


def _cap_bounds(name: str, cfg: dict, ref: dict) -> tuple[float, float]:
    c = cfg["compensation"]["capacitors"][name]
    if c.get("reference") == "analoggym_default":
        return tuple(float(s) * ref[f"{name}_pF"] for s in c["scale_range"])
    return tuple(float(x) for x in c["range_pF"])


def _make_variant(u_c0: float, u_c1: float, alpha: float, gm_s: float, cfg: dict, ref: dict, meta: dict) -> dict:
    comp = cfg["compensation"]
    inputs = {}
    for u, name in ((u_c0, "C0"), (u_c1, "C1")):
        c = comp["capacitors"][name]
        lo, hi = _cap_bounds(name, cfg, ref)
        inputs[f"{name}_pF"] = _round(_interp(u, lo, hi, c.get("scale", "log")), float(c.get("grid_pF", 0.001)))
    inputs["R0_ohm"] = _round(alpha / gm_s, float(comp["resistor"]["R0"].get("grid_ohm", 1.0)))
    return {"inputs": inputs, "kind": SAMPLED_KIND, "sampling_metadata": {**meta, "alpha": inputs["R0_ohm"] * gm_s}}


def _finish(design: dict, sampled: list[dict], gm_s: float, window: tuple[float, float],
            cfg: dict, ref: dict) -> list[dict]:
    comp = cfg["compensation"]
    meta = {"gm_device": comp["resistor"]["R0"]["gm_device"], "gm23_S": gm_s, "alpha_range_effective": list(window)}
    variants = []
    if comp.get("include_reference_variant", True):
        variants.append({"inputs": dict(ref), "kind": REFERENCE_KIND,
                         "sampling_metadata": {**meta, "alpha": ref["R0_ohm"] * gm_s}})
    for v in sampled:
        v["sampling_metadata"] = {**meta, **v["sampling_metadata"]}
        variants.append(v)
    for k, v in enumerate(variants):
        v.update(design_id=design["sample_id"], compensation_id=f"comp_{k:03d}", split=design["split"])
    return variants


def _lhs(rng: np.random.Generator, n: int, d: int, method: str) -> np.ndarray:
    if method == "uniform_random":
        return rng.random((n, d))
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return u


def sample_variants(design: dict, gm_s: float | None, cfg: dict, ctx: CircuitContext) -> tuple[list[dict], str | None]:
    """per_design_lhs scheme: N LHS variants within one design (plus the reference)."""
    comp = cfg["compensation"]
    window = _alpha_window(gm_s, cfg)
    if isinstance(window, str):
        return [], window
    ref = reference_values(cfg, ctx)
    n = int(comp["variants_per_design"])
    u = _lhs(np.random.default_rng([int(comp["seed"]), int(design["sample_index"])]), n, 3, comp["method"])
    scale = comp["resistor"]["R0"].get("alpha_scale", "log")
    sampled = [_make_variant(u[k, 0], u[k, 1], _interp(u[k, 2], *window, scale), gm_s, cfg, ref, {})
               for k in range(n)]
    return _finish(design, sampled, gm_s, window, cfg, ref), None


def alpha_strata(cfg: dict) -> list[tuple[str, float, float]]:
    """Alpha strata as (name, lo, hi).

    Default: `alpha_strata` equal-width strata of the configured alpha range (log or linear).
    With `alpha_strata_edges` (added 2026-11-25 for targeted runs): the given edges, so strata can be
    unequal and the sampled variants concentrated in part of the range. Each design still gets one
    variant per stratum, so the share of variants in a band is (strata in the band) / (all strata).
    """
    r = cfg["compensation"]["resistor"]["R0"]
    edges = cfg["compensation"].get("alpha_strata_edges")
    if edges is not None:
        return [(f"stratum_{i}", float(lo), float(hi)) for i, (lo, hi) in enumerate(zip(edges, edges[1:]))]
    a_lo, a_hi = (float(x) for x in r["alpha_range"])
    k = int(cfg["compensation"].get("alpha_strata", 3))
    edges = [_interp(i / k, a_lo, a_hi, r.get("alpha_scale", "log")) for i in range(k + 1)]
    names = STRATUM_NAMES.get(k, [f"stratum_{i}" for i in range(k)])
    return [(names[i], edges[i], edges[i + 1]) for i in range(k)]


def sample_variants_across(designs: list[tuple[dict, float | None]], cfg: dict,
                           ctx: CircuitContext) -> dict[str, tuple[list[dict], str | None]]:
    """alpha_strata_across_designs scheme: each design gets the reference plus one variant per
    alpha stratum (lower / middle / upper, or the `alpha_strata_edges` strata). For each stratum, one Latin hypercube over
    (C0, C1, alpha-within-stratum) is drawn ACROSS the designs, so the few variants per design
    still cover the compensation space collectively and no two designs repeat a combination.
    Deterministic given the seed and the ordered list of designs.
    """
    comp = cfg["compensation"]
    ref = reference_values(cfg, ctx)
    out: dict[str, tuple[list[dict], str | None]] = {}
    usable = []
    for design, gm in designs:
        window = _alpha_window(gm, cfg)
        if isinstance(window, str):
            out[design["sample_id"]] = ([], window)
        else:
            usable.append((design, gm, window))
    strata = alpha_strata(cfg)
    scale = comp["resistor"]["R0"].get("alpha_scale", "log")
    rng = np.random.default_rng([int(comp["seed"]), len(usable)])
    draws = [_lhs(rng, len(usable), 3, comp["method"]) for _ in strata] if usable else []
    for i, (design, gm, window) in enumerate(usable):
        sampled = []
        for (name, lo, hi), u in zip(strata, draws):
            # Intersect the stratum with this design's feasible alpha window.
            s_lo, s_hi = max(lo, window[0]), min(hi, window[1])
            if s_lo >= s_hi:
                continue
            v = _make_variant(u[i, 0], u[i, 1], _interp(u[i, 2], s_lo, s_hi, scale), gm, cfg, ref,
                              {"alpha_stratum": name, "alpha_stratum_range": [lo, hi]})
            sampled.append(v)
        out[design["sample_id"]] = (_finish(design, sampled, gm, window, cfg, ref), None)
    return out
