"""Read-only: why the system's zero-margin T1 rounds mostly end without a candidate. Replays one round of the
zero-margin fallback reruns (runs/benchmark/exp1_v1_margin0) with the same optimizer call as system_runner.py, and
splits each final design's loss into its specification-violation and trust-penalty terms.

Model inference only: no simulation, no training, no test split. The replay must reproduce the run's own count of
predicted-feasible designs for that round (it stops otherwise).

  .venv/Scripts/python -I benchmark/analysis/2026-12-03-bo-designs-under-the-models/zero_margin_search.py .
"""
import json
import statistics
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "code" / "inverse_design"))
sys.path.insert(0, str(root / "benchmark"))
sys.path.insert(0, str(root / "benchmark" / "exp1"))
from harness.core import load_request_file  # noqa: E402
from inverse_design.common import FEATURES, area_um2  # noqa: E402
from inverse_design.models import load_chain  # noqa: E402
from inverse_design.optimizer import DesignGoal, DesignSpace, InverseDesigner, nearest_anchor_distance  # noqa: E402
from system_runner import train_anchors  # noqa: E402

CASES = (("hard-t40-07", 0, 6), ("hard-t40-05", 0, 6), ("hard-t40-05", 2, 7))   # (request, repeat, round)
RUNS = root / "runs/benchmark/exp1_v1_margin0/system/T1"

torch.set_num_threads(1)
cfg = json.loads((root / "code/inverse_design/configs/design_test_v1.json").read_text(encoding="utf-8"))
o = cfg["optimizer"]
chain = load_chain(cfg["models"], root)
space = DesignSpace.from_config(cfg["design_space"])
anchors = train_anchors(cfg)
seeds = [d for d in anchors if space.contains(d)]
trusted = space.encode(torch.tensor(anchors, dtype=torch.float64))
requests = load_request_file(root / "benchmark/requests/hard_v1.json", None)
radius = o["trust_radius"]


def median(xs):
    return statistics.median(xs) if xs else float("nan")


for rid, rep, rnd in CASES:
    _, specs = requests[rid]
    summary = json.loads((RUNS / rid / f"r{rep}" / "summary.json").read_text(encoding="utf-8"))
    record = summary["rounds"][rnd]
    assert record["round"] == rnd and summary["margin_fallback"]["from_round"] <= rnd, "not a zero-margin round"
    assert abs(record["optimizer"]["robust_specs"]["min_gain_db"] - specs.min_gain_db) < 1e-9, "margins not zero"
    goal = DesignGoal(specs.min_gain_db, specs.min_ugbw_hz, specs.min_phase_margin_deg, specs.max_power_w,
                      o["min_op_probability"], o["min_ac_probability"], "feasible", max_area_um2=specs.max_area_um2)
    engine = InverseDesigner(chain, space, goal, trusted_train_designs=anchors, trust_radius=radius)
    rows = engine.optimize(o["n_starts"], o["warmup_steps"], o["steps"], o["lr"], record["seed"],
                           initial_designs=seeds)
    feasible = sum(r["predicted_feasible"] for r in rows)
    assert feasible == record["optimizer"]["predicted_feasible"], (feasible, record["optimizer"])
    dist = nearest_anchor_distance(space.encode(torch.tensor([r["inputs"] for r in rows], dtype=torch.float64)),
                                   trusted).tolist()
    print(f"\n{rid} r{rep} round {rnd} (seed {record['seed']}, zero margins): replay matches the run, "
          f"{feasible} of {len(rows)} final designs predicted feasible")
    print(f"  limits: gain >= {specs.min_gain_db:.2f} dB, UGBW >= {specs.min_ugbw_hz / 1e6:.3f} MHz, "
          f"PM >= {specs.min_phase_margin_deg:.1f} deg, power <= {specs.max_power_w * 1e6:.2f} uW, "
          f"area <= {specs.max_area_um2:.1f} um2")
    gated = [(r, d) for r, d in zip(rows, dist) if r["passed_gates"]]
    print(f"  pass both gates: {len(gated)} of {len(rows)}")
    fails, excess, short, spec_terms, trust_terms = {}, [], [], [], []
    for r, d in gated:
        y, area = r["predictions"], area_um2(r["inputs"])
        terms = {"gain": max(0.0, (specs.min_gain_db - y["gain_db"]) / 10) ** 2,
                 "UGBW": max(0.0, (specs.min_ugbw_hz - y["ugbw_hz"]) / specs.min_ugbw_hz) ** 2,
                 "PM": max(0.0, (specs.min_phase_margin_deg - y["phase_margin_deg"]) / 20) ** 2,
                 "power": max(0.0, (y["power_w"] - specs.max_power_w) / specs.max_power_w) ** 2,
                 "area": max(0.0, (area - specs.max_area_um2) / specs.max_area_um2) ** 2}
        for k, v in terms.items():
            fails[k] = fails.get(k, 0) + (v > 0)
        excess.append(area - specs.max_area_um2)
        short.append(specs.min_gain_db - y["gain_db"])
        spec_terms.append(25 * sum(terms.values()))
        trust_terms.append(5 * max(0.0, (d - radius) / radius) ** 2)
    print("  specifications missed (gated designs): " + ", ".join(f"{k} {v}" for k, v in fails.items()))
    print(f"  area minus its limit, median {median(excess):+.1f} um2 (min {min(excess):+.1f}); "
          f"gain minus its spec, median {-median(short):+.2f} dB")
    print(f"  loss terms, median over gated designs: specifications 25*perf = {median(spec_terms):.3f}, "
          f"trust 5*relu((d-{radius})/{radius})^2 = {median(trust_terms):.3f}")
    print(f"  distance to the nearest training design: median {median([d for _, d in gated]):.2f} "
          f"(range {min(d for _, d in gated):.2f}-{max(d for _, d in gated):.2f}); trust radius {radius}")
    c = {k: median([r["inputs"][FEATURES.index(k)] for r, _ in gated]) for k in ("C0_pF", "C1_pF", "Ibias_uA")}
    print("  median C0 {C0_pF:.3f} pF, C1 {C1_pF:.3f} pF, Ibias {Ibias_uA:.3f} uA (box minimum 2.5, 1.5, 1.5)"
          .format(**c))
