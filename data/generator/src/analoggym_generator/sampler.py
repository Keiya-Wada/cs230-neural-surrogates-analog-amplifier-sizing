"""Create NEW seven-input designs with stable IDs and fresh split labels.

Everything is a pure function of the configuration: the same seed, bounds, method
and n_samples always give the same design vectors, IDs and splits.
"""
from __future__ import annotations

import math

import numpy as np

from .config_loader import INPUT_NAMES

DESIGN_ORIGIN = "NEW_SAMPLER_OUTPUT"


def _unit_samples(method: str, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if method == "uniform_random":
        return rng.random((n, d))
    # Latin hypercube: one point per 1/n stratum in every dimension, strata randomly paired.
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return u


def _snap(x: float, grid: float | None, lo: float, hi: float) -> float:
    if grid:
        x = round(round(x / grid) * grid, 9)
        lo_g, hi_g = math.ceil(lo / grid - 1e-9) * grid, math.floor(hi / grid + 1e-9) * grid
        x = min(max(x, round(lo_g, 9)), round(hi_g, 9))
    return float(x)


def assign_splits(n: int, cfg: dict) -> list[str]:
    """Exact-proportion random split of sample positions, from splits.seed only."""
    sp = cfg["splits"]
    if not sp.get("enabled", True):
        return ["train"] * n
    n_train = int(round(n * sp["train"]))
    n_val = min(int(round(n * sp["val"])), n - n_train)
    labels = np.array(["test"] * n, dtype=object)
    order = np.random.default_rng(sp["seed"]).permutation(n)
    labels[order[:n_train]] = "train"
    labels[order[n_train:n_train + n_val]] = "val"
    return [str(x) for x in labels]


def sample_designs(cfg: dict) -> list[dict]:
    """Return `n_samples` new design samples (see docs/CONTRACTS.md [2])."""
    s = cfg["sampling"]
    n, seed = int(s["n_samples"]), int(s["seed"])
    variables = s["variables"]
    assert list(variables) == INPUT_NAMES
    u = _unit_samples(s["method"], n, len(INPUT_NAMES), np.random.default_rng(seed))
    splits = assign_splits(n, cfg)
    width = max(6, len(str(n)))
    designs = []
    for i in range(n):
        inputs = {}
        for j, name in enumerate(INPUT_NAMES):
            v = variables[name]
            lo, hi = float(v["min"]), float(v["max"])
            if v.get("scale", "linear") == "log":
                x = math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo)))
            else:
                x = lo + u[i, j] * (hi - lo)
            grid = s.get("current_grid_uA") if name == "Ibias_uA" else s.get("geometry_grid_um")
            inputs[name] = _snap(x, grid, lo, hi)
        designs.append({
            "sample_id": f"{i + 1:0{width}d}",
            "sample_index": i,
            "inputs": inputs,
            "split": splits[i],
            "sampling_seed": seed,
            "sampling_method": s["method"],
            "design_origin": DESIGN_ORIGIN,
        })
    return designs
