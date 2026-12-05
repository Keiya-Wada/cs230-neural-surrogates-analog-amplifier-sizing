"""Read-only access to the stored train + val simulations of the 12,800-design pool. The test split is never read:
every table is the train/val copy, and loading stops at the first row of another split.

Tables (local only, data/README.md), the data the system's models were fit and selected on:
  DC   pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/classifier.jsonl     7 DC inputs, op_label
  AC   acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/ml/classifier.jsonl   10 inputs, ac_acceptable
  REG  pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/regressor.jsonl     regression-eligible variants, metrics
An *acceptable* stored variant is regression-eligible, AC rule rev1 acceptable and inside the effective design box
(as in benchmark/analysis/2026-12-02-request-hardness). Needs numpy only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "inverse_design"))
from inverse_design.common import (AREA_MULTIPLICITY, AREA_OVERHEAD_UM, AREA_UM2_PER_OHM, AREA_UM2_PER_PF,  # noqa: E402
                                   FEATURES)

DC_TABLE = "data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/classifier.jsonl"
AC_TABLE = "data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/ml/classifier.jsonl"
REG_TABLE = "data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/regressor.jsonl"
DESIGN_CONFIG = "code/inverse_design/configs/design_test_v1.json"
PM_CAP = 75.0


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bounds(root=ROOT) -> dict:
    cfg = json.loads((Path(root) / DESIGN_CONFIG).read_text(encoding="utf-8"))
    return {k: (float(b["low"]), float(b["high"])) for k, b in cfg["design_space"]["bounds"].items()}


def area_np(X) -> np.ndarray:
    """common.area_um2 for an N x 10 array in FEATURES order."""
    X = np.asarray(X, float)
    m1, m2, m3 = AREA_MULTIPLICITY
    o = AREA_OVERHEAD_UM
    return (m1 * X[:, 0] * (X[:, 1] + o) + m2 * X[:, 2] * (X[:, 3] + o) + m3 * X[:, 4] * (X[:, 5] + o)
            + AREA_UM2_PER_PF * (X[:, 7] + X[:, 8]) + AREA_UM2_PER_OHM * X[:, 9])


def in_box(X, box: dict) -> np.ndarray:
    X = np.asarray(X, float)
    names = FEATURES[:X.shape[1]]
    lo = np.array([box[k][0] for k in names]) * (1 - 1e-9)
    hi = np.array([box[k][1] for k in names]) * (1 + 1e-9)
    return np.all((X >= lo) & (X <= hi), axis=1)


def _rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["split"] not in ("train", "val"):
                    raise SystemExit(f"{path}: a {r['split']} row; only train/val copies may be read")
                yield r


def load(root=ROOT) -> dict:
    """All three tables as numpy arrays, plus `hashes` (SHA-256 of each table)."""
    root = Path(root)
    box = bounds(root)
    out = {"hashes": {name: sha256(root / rel) for name, rel in
                      (("dc", DC_TABLE), ("ac", AC_TABLE), ("regressor", REG_TABLE))}, "box": box}
    dc = list(_rows(root / DC_TABLE))
    out["dc"] = {"X": np.array([[r["inputs"][k] for k in FEATURES[:7]] for r in dc], float),
                 "op_valid": np.array([int(r["op_label"]) for r in dc]),
                 "split": np.array([r["split"] for r in dc]), "sample_id": np.array([r["sample_id"] for r in dc])}
    ac = list(_rows(root / AC_TABLE))
    out["ac"] = {"X": np.array([[r["inputs"][k] for k in FEATURES] for r in ac], float),
                 "acceptable": np.array([int(r["ac_acceptable"]) for r in ac]),
                 "split": np.array([r["split"] for r in ac]), "sample_id": np.array([r["sample_id"] for r in ac])}
    label = dict(zip(out["ac"]["sample_id"], out["ac"]["acceptable"]))
    reg = [r for r in _rows(root / REG_TABLE) if r["validation"]["regressor_eligible"]]
    X = np.array([[r["inputs"][k] for k in FEATURES] for r in reg], float)
    out["reg"] = {"X": X, "split": np.array([r["split"] for r in reg]),
                  "sample_id": np.array([r["sample_id"] for r in reg]),
                  "gain_db": np.array([r["outputs"]["gain_db"] for r in reg], float),
                  "ugbw_hz": np.array([r["outputs"]["ugbw_hz"] for r in reg], float),
                  "phase_margin_deg": np.array([r["outputs"]["phase_margin_deg"] for r in reg], float),
                  "power_w": np.array([r["outputs"]["power_w"] for r in reg], float),
                  "ac_acceptable": np.array([label.get(s, -1) for s in (r["sample_id"] for r in reg)]),
                  "area_um2": area_np(X), "in_box": in_box(X, box)}
    out["dc"]["in_box"] = in_box(out["dc"]["X"], box)
    out["ac"]["in_box"] = in_box(out["ac"]["X"], box)
    return out


def acceptable(data: dict) -> dict:
    """The acceptable stored variants (regression-eligible, AC rev1 acceptable, inside the box) as arrays."""
    r = data["reg"]
    m = (r["ac_acceptable"] == 1) & r["in_box"]
    return {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def front_indices(Y) -> np.ndarray:
    """Indices of the non-dominated rows of Y (every column maximized); ties handled, duplicates kept once."""
    Y = np.asarray(Y, float)
    order = np.lexsort(tuple(-Y[:, k] for k in reversed(range(Y.shape[1]))))   # descending lexicographic
    keep = []
    for i in order:
        if keep:
            K = Y[keep]
            if np.any(np.all(K >= Y[i], axis=1)):          # weakly dominated, or a duplicate of a kept row
                continue
        keep.append(i)
    return np.array(keep, int)
