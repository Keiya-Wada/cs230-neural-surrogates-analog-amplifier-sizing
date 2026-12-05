"""Read-only: are the designs simulated in benchmark execution v1 inside the design box and on the generator grids?
Covers runs/benchmark/exp1_v1, exp1_v1_retry and exp2_v1 (every method, killed and interrupted folders included).
Also lists which inputs of each method's first passing T1 designs sit exactly at a bound. No simulation, no model.

  .venv/Scripts/python -I benchmark/analysis/2026-12-03-bo-designs-under-the-models/check_box.py .
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "code" / "inverse_design"))
from inverse_design.common import FEATURES  # noqa: E402
from inverse_design.optimizer import DesignSpace  # noqa: E402

RUNS = ("exp1_v1", "exp1_v1_retry", "exp2_v1")
cfg = json.loads((root / "code/inverse_design/configs/design_test_v1.json").read_text(encoding="utf-8"))
space = DesignSpace.from_config(cfg["design_space"])
bounds = {b.name: b for b in space.bounds}


def records(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


stats = defaultdict(Counter)
for run in RUNS:
    for f in sorted((root / "runs/benchmark" / run).glob("**/evals.jsonl")):
        key = f"{run}/{f.relative_to(root / 'runs/benchmark' / run).parts[0]}"
        for e in records(f):
            d = e["design"]
            stats[key]["designs"] += 1
            stats[key]["outside_box"] += not space.contains(d)
            stats[key]["off_grid"] += tuple(space.canonical(d)) != tuple(d)
print("simulated designs (evaluation records): inside the box and on the grids?")
for k in sorted(stats):
    s = stats[k]
    print(f"  {k:22s} {s['designs']:6d} designs, outside the box {s['outside_box']}, off the grids {s['off_grid']}")
total = sum((stats[k] for k in stats), Counter())
print(f"  total {total['designs']} designs, outside the box {total['outside_box']}, off the grids {total['off_grid']}")


def at_bounds(d):
    return [n for n, v in zip(FEATURES, d) if abs(v - bounds[n].low) < 1e-9 or abs(v - bounds[n].high) < 1e-9]


print("\nT1 first passing designs (exp1_v1), inputs exactly at a bound:")
for method in ("system", "bo_init", "bo_cold"):
    count, n = Counter(), 0
    for f in sorted((root / f"runs/benchmark/exp1_v1/{method}/T1").glob("*/r[0-9]/evals.jsonl")):
        first = next((e for e in records(f) if e["outcome"] == "pass"), None)
        if first is not None:
            n += 1
            count.update(at_bounds(first["design"]))
    print(f"  {method:8s} {n} passing designs; at a bound: {dict(sorted(count.items()))}")
