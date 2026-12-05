"""Build the hard request set hard_v1 (benchmark/PROTOCOL.md section 6.3). Read-only: train + val only, no
simulation, no model. Run from the repository root in the repository .venv:

  .venv/Scripts/python -I benchmark/requests/build_hard_v1.py            # writes benchmark/requests/hard_v1.json

Construction (PROTOCOL 6.3, steps 1-8):
  1 anchors: the acceptable stored variants on the 5-objective front (gain, UGBW, min(PM, 75), -power, -area)
  2 joint tightening by (1 + k): gain + 20 log10(1 + k) dB, UGBW x (1 + k), power / (1 + k), area / (1 + k);
    PM stays at the anchor's min(PM, 75)
  3 power floor: no power limit below 56.0 uW (the box minimum is 55.80 uW at Ibias = 1.5 uA)
  4 trade-off screen: dropping any one of the five specifications must lower the request's eps by >= 5 points
  5 tiers: k is set by bisection so that the request's measured eps is exactly 10, 20, 30 or 40%; ten requests
    per tier, chosen greedily for spread (farthest point in the standardized specification space, starting from
    the highest-UGBW candidate); no two requests in the whole set within 0.5 dB, 5%, 2 deg, 5% and 5% of each
    other on all five specifications at once
  6-8 the file records each request's eps, tier, tightening, anchor and screen; it is frozen (committed with its
    SHA-256) before any method runs on it
eps (lookup hardness, benchmark/analysis/2026-12-02-request-hardness): the smallest common relative relaxation of
linear gain, UGBW, power and area at which an acceptable stored train + val variant meets the request, with PM a
hard constraint.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness import stored  # noqa: E402

TIERS = (0.10, 0.20, 0.30, 0.40)
PER_TIER = 10
POWER_FLOOR_UW = 56.0
SCREEN_POINTS = 0.05
SPACING = {"gain_db": 0.5, "ugbw_rel": 0.05, "pm_deg": 2.0, "power_rel": 0.05, "area_rel": 0.05}
SPECS = ("gain", "ugbw", "pm", "power", "area")
OUT = HERE / "hard_v1.json"

data = stored.load()
acc = stored.acceptable(data)
G, U, PM, P, A = acc["gain_db"], acc["ugbw_hz"], acc["phase_margin_deg"], acc["power_w"] * 1e6, acc["area_um2"]
print(f"acceptable train+val variants inside the box: {len(G)}")


def eps(q, drop=None):
    """Lookup hardness of request q = (gain dB, UGBW Hz, PM deg, power uW, area um2); `drop` removes one spec."""
    g, u, pm, p, a = q
    ok = np.ones(len(G), bool) if drop == "pm" else PM >= min(pm, stored.PM_CAP)
    parts = [10 ** ((g - G) / 20) - 1, u / U - 1, P / p - 1, A / a - 1]
    keep = [s for s in ("gain", "ugbw", "power", "area") if s != drop]
    short = np.maximum.reduce([parts[("gain", "ugbw", "power", "area").index(s)] for s in keep])
    return float(np.where(ok, short, np.inf).min())


def request(i, k):
    return (G[i] + 20 * np.log10(1 + k), U[i] * (1 + k), min(PM[i], stored.PM_CAP),
            max(P[i] / (1 + k), POWER_FLOOR_UW), A[i] / (1 + k))


def tighten_to(i, target):
    """k with eps(request(i, k)) = target (eps is continuous and nondecreasing in k; eps(target) <= target)."""
    lo, hi = target, max(2 * target, 0.5)
    while eps(request(i, hi)) < target:
        hi *= 2
        if hi > 64:
            return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if eps(request(i, mid)) < target else (lo, mid)
    return hi


Y = np.column_stack([G, U, np.minimum(PM, stored.PM_CAP), -P, -A])
anchors = stored.front_indices(Y)
print(f"anchors (5-objective front of train+val): {len(anchors)}")

# Standardized specification space for spreading: gain dB, log10 UGBW, PM, log10 power, log10 area (anchor stds).
def coords(q):
    return np.array([q[0], np.log10(q[1]), q[2], np.log10(q[3]), np.log10(q[4])])


scale = np.array([coords((G[i], U[i], min(PM[i], 75.0), P[i], A[i])) for i in anchors]).std(axis=0)


def too_close(q1, q2):
    return (abs(q1[0] - q2[0]) < SPACING["gain_db"] and abs(q1[1] / q2[1] - 1) < SPACING["ugbw_rel"]
            and abs(q1[2] - q2[2]) < SPACING["pm_deg"] and abs(q1[3] / q2[3] - 1) < SPACING["power_rel"]
            and abs(q1[4] / q2[4] - 1) < SPACING["area_rel"])


selected, per_tier = [], {}
for t in TIERS:
    cands = []
    for i in anchors:
        k = tighten_to(i, t)
        if k is None:
            continue
        q = request(i, k)
        e = eps(q)
        drops = {s: e - eps(q, drop=s) for s in SPECS}
        if min(drops.values()) >= SCREEN_POINTS:
            cands.append({"i": int(i), "k": k, "q": q, "eps": e, "drops": drops})
    chosen = []
    pool = sorted(cands, key=lambda c: -c["q"][1])                   # first pick: the highest UGBW
    while pool and len(chosen) < PER_TIER:
        if not chosen:
            pick = pool[0]
        else:
            Z = np.array([coords(c["q"]) / scale for c in chosen])
            dist = [np.linalg.norm(Z - coords(c["q"]) / scale, axis=1).min() for c in pool]
            pick = pool[int(np.argmax(dist))]
        pool.remove(pick)
        if any(too_close(pick["q"], s["q"]) for s in selected + chosen):
            continue
        chosen.append(pick)
    per_tier[t] = {"anchors_tried": int(len(anchors)), "passed_screen": len(cands), "selected": len(chosen)}
    print(f"tier {t:.0%}: {len(cands)} of {len(anchors)} anchors pass the trade-off screen; {len(chosen)} selected")
    selected += [{**c, "tier": t} for c in chosen]

requests = []
for t in TIERS:
    for n, c in enumerate([s for s in selected if s["tier"] == t], 1):
        i, q = c["i"], c["q"]
        requests.append({
            "request_id": f"hard-t{round(t * 100):02d}-{n:02d}", "tier_eps": t, "eps": round(c["eps"], 6),
            "min_gain_db": float(q[0]), "min_ugbw_hz": float(q[1]), "min_phase_margin_deg": float(q[2]),
            "max_power_w": float(q[3]) * 1e-6, "max_area_um2": float(q[4]),
            "tightening": round(float(c["k"]), 6), "power_floor_applied": bool(P[i] / (1 + c["k"]) < POWER_FLOOR_UW),
            "screen_eps_drop": {s: round(v, 6) for s, v in c["drops"].items()},
            "anchor_id": str(acc["sample_id"][i]), "anchor_split": str(acc["split"][i]),
            "anchor": {"gain_db": float(G[i]), "ugbw_hz": float(U[i]), "phase_margin_deg": float(PM[i]),
                       "power_w": float(P[i]) * 1e-6, "area_um2": float(A[i]),
                       "inputs": dict(zip(stored.FEATURES, map(float, acc["X"][i])))}})

payload = {
    "name": "hard_v1",
    "provenance": {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "benchmark/requests/build_hard_v1.py", "protocol": "benchmark/PROTOCOL.md section 6.3",
        "inputs_sha256": data["hashes"], "split": "train + val only; the test split was not read",
        "anchors": int(len(anchors)), "acceptable_variants": int(len(G)), "tiers": list(TIERS),
        "per_tier": {f"{t:.2f}": v for t, v in per_tier.items()}, "power_floor_uw": POWER_FLOOR_UW,
        "screen_points": SCREEN_POINTS, "spacing": SPACING,
        "fields": "the four circuit_design_workflow specification fields plus max_area_um2 (area proxy, "
                  "code/inverse_design/inverse_design/common.py area_um2); eps = measured lookup hardness against "
                  "the acceptable train + val variants; feasibility is not guaranteed for eps > 0"},
    "requests": requests}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} exists; a frozen request set is never rewritten")
OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"{len(requests)} requests -> {OUT} (sha256 {stored.sha256(OUT)})")
