"""Check generator runs for duplicate or near-duplicate designs before they are pooled.

Reads only design_samples.jsonl (the sampler output, written before any simulation), so it can run
while a generation is still in progress. Reports exact duplicates of the 7 sizing inputs within and
across runs, and nearest-neighbour distances in the unit box defined by the sampling bounds:
from each run's test designs to the other runs and to the pooled training designs. A cross-run
test-to-train distance that matches the within-run one means no near-duplicate leakage.

Usage (from data/generator/):
  .venv/Scripts/python scripts/check_run_overlap.py --config config/nmcnr_v3_5000.yaml \
      --run v1=../generated/<RUN> --run v2=../generated/<RUN> --run v3=../generated/<RUN> [--json out.json]
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

NAMES = ["W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA"]


def load(d):
    rows = [json.loads(line) for line in open(Path(d) / "design_samples.jsonl", encoding="utf-8") if line.strip()]
    return np.array([[r["inputs"][k] for k in NAMES] for r in rows], float), np.array([r["split"] for r in rows])


def nn_dist(a, b):
    out = np.empty(len(a))
    for i in range(0, len(a), 500):
        out[i:i + 500] = np.sqrt(((a[i:i + 500, None, :] - b[None, :, :]) ** 2).sum(-1).min(1))
    return out


def stats(d):
    return {"n": int(len(d)), "min": float(d.min()), "p1": float(np.percentile(d, 1)),
            "p5": float(np.percentile(d, 5)), "median": float(np.median(d))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="generator YAML whose sampling bounds define the unit box")
    p.add_argument("--run", action="append", required=True, metavar="TAG=DIR")
    p.add_argument("--json", help="write the report here as JSON")
    a = p.parse_args(argv)
    var = yaml.safe_load(open(a.config, encoding="utf-8"))["sampling"]["variables"]
    if any(var[k].get("scale", "linear") != "linear" for k in NAMES):
        raise SystemExit("only linear sampling scales are supported")
    lo = np.array([var[k]["min"] for k in NAMES], float)
    hi = np.array([var[k]["max"] for k in NAMES], float)
    runs = {}
    for spec in a.run:
        tag, _, d = spec.partition("=")
        x, s = load(d)
        runs[tag] = ((x - lo) / (hi - lo), s, {tuple(r) for r in x}, len(x))

    rep = {"unit_box": {"lo": lo.tolist(), "hi": hi.tolist()}, "designs": {t: r[3] for t, r in runs.items()},
           "exact_duplicates_within": {t: r[3] - len(r[2]) for t, r in runs.items()},
           "exact_duplicates_across": {f"{x}|{y}": len(runs[x][2] & runs[y][2]) for x, y in combinations(runs, 2)},
           "nn_from_test": {}}
    pooled_train = np.vstack([u[s == "train"] for u, s, _, _ in runs.values()])
    for t, (u, s, _, _) in runs.items():
        test, row = u[s == "test"], {}
        for o, (uo, so, _, _) in runs.items():
            row[f"{o}-train"] = stats(nn_dist(test, uo[so == "train"]))
            if o != t:
                row[f"{o}-all"] = stats(nn_dist(test, uo))
        row["pooled-train"] = stats(nn_dist(test, pooled_train))
        rep["nn_from_test"][t] = row

    print("designs:", rep["designs"])
    print("exact duplicates within:", rep["exact_duplicates_within"], " across:", rep["exact_duplicates_across"])
    for t, row in rep["nn_from_test"].items():
        print(f"nearest-neighbour distance (unit box) from {t}-test to:")
        for k, v in row.items():
            print(f"  {k:<14} n={v['n']:<5} min {v['min']:.4f}  p1 {v['p1']:.4f}  p5 {v['p5']:.4f}  median {v['median']:.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
