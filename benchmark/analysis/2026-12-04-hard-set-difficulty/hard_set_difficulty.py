"""How hard is the frozen hard request set (benchmark/requests/hard_v1.json) relative to the stored data?

For each request, count the acceptable stored train + val variants (benchmark/harness/stored.py: regression-eligible,
AC rule rev1 acceptable, inside the design box) that meet each specification alone, all but one, and all of them.
PM is compared at min(PM, 75 deg), as the request builder does (PROTOCOL 6.3).

Read-only: no simulation, no training, no model; the test split is never read (stored.py stops at a test row).
  .venv/Scripts/python -I benchmark/analysis/2026-12-04-hard-set-difficulty/hard_set_difficulty.py
Writes difficulty.json next to this file.
"""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
from harness import stored  # noqa: E402

REQ = ROOT / "benchmark/requests/hard_v1.json"
INFEASIBLE = set(json.loads((ROOT / "benchmark/results/2026-12-02-exp1-exp2-v1/exp1_results.json")
                            .read_text(encoding="utf-8"))["infeasible_by_construction"])

data = stored.load(ROOT)
A = stored.acceptable(data)
assert set(A["split"]) <= {"train", "val"}
n = len(A["gain_db"])
pm = np.minimum(A["phase_margin_deg"], stored.PM_CAP)
requests = json.loads(REQ.read_text(encoding="utf-8"))["requests"]

rows = []
for q in requests:
    meets = {
        "gain": A["gain_db"] >= q["min_gain_db"],
        "ugbw": A["ugbw_hz"] >= q["min_ugbw_hz"],
        "pm": pm >= min(q["min_phase_margin_deg"], stored.PM_CAP),
        "power": A["power_w"] <= q["max_power_w"],
        "area": A["area_um2"] <= q["max_area_um2"],
    }
    M = np.column_stack(list(meets.values()))
    all_but = {k: int(np.sum(np.all(np.delete(M, i, axis=1), axis=1))) for i, k in enumerate(meets)}
    a = q["anchor"]
    rows.append({
        "request_id": q["request_id"], "tier": q["tier_eps"], "eps": q["eps"], "feasible": q["request_id"] not in INFEASIBLE,
        "alone_share": {k: float(v.mean()) for k, v in meets.items()},
        "all_but_one": all_but, "all": int(np.sum(np.all(M, axis=1))),
        "tightening": {"gain_db": q["min_gain_db"] - a["gain_db"], "ugbw_factor": q["min_ugbw_hz"] / a["ugbw_hz"],
                       "power_factor": a["power_w"] / q["max_power_w"], "area_factor": a["area_um2"] / q["max_area_um2"]},
        "specs": {"min_gain_db": q["min_gain_db"], "min_ugbw_mhz": q["min_ugbw_hz"] / 1e6,
                  "min_pm_deg": q["min_phase_margin_deg"], "max_power_uw": q["max_power_w"] * 1e6,
                  "max_area_um2": q["max_area_um2"]},
    })

tiers = {}
for t in sorted({r["tier"] for r in rows}):
    rs = [r for r in rows if r["tier"] == t and r["feasible"]]
    hardest_alone = [min(r["alone_share"].values()) for r in rs]
    tiers[f"{t:.2f}"] = {
        "requests_feasible": len(rs), "requests_total": sum(r["tier"] == t for r in rows),
        "gain_tightening_db": 20 * math.log10(1 + t),
        "median_share_meeting_hardest_single_spec": statistics.median(hardest_alone),
        "median_share_meeting_each_spec": {k: statistics.median(r["alone_share"][k] for r in rs)
                                           for k in rs[0]["alone_share"]},
        "median_best_all_but_one": statistics.median(max(r["all_but_one"].values()) for r in rs),
        "requests_met_by_a_stored_variant": sum(r["all"] > 0 for r in rs),
        "spec_ranges": {k: [min(r["specs"][k] for r in rs), max(r["specs"][k] for r in rs)] for k in rs[0]["specs"]},
    }

out = {"stored_acceptable_variants": n, "hashes": data["hashes"], "requests_file": str(REQ.relative_to(ROOT)),
       "requests": rows, "tiers": tiers,
       "stored_percentiles": {k: {p: float(np.percentile(A[k], p)) for p in (50, 99)}
                              for k in ("gain_db", "ugbw_hz", "power_w", "area_um2")}}
(HERE / "difficulty.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("acceptable stored variants:", n)
for t, v in tiers.items():
    print(t, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k not in ("spec_ranges", "median_share_meeting_each_spec")})
    print("   each spec median share:", {k: round(x, 3) for k, x in v["median_share_meeting_each_spec"].items()})
    print("   spec ranges:", {k: [round(a, 2), round(b, 2)] for k, (a, b) in v["spec_ranges"].items()})
print("any feasible request met by a stored variant:", sum(r["all"] > 0 for r in rows if r["feasible"]))
