"""SPICE-only optimization baseline: random search and CEM over the 10-variable design space.

Reads protocol.json (frozen before runs) and writes, under OUT_DIR:
  evaluations_cl<pF>.jsonl   every charged SPICE evaluation (from SpiceEvaluator)
  runs.jsonl                 one summary row per (target, optimizer, seed)
  protocol.frozen.json       copy of the protocol with its SHA-256

Usage (inside the container, from data/generator):
  python3 ../../experiments/2026-11-12-spice-baseline/optimize.py OUT_DIR [--targets a,b] [--optimizers random,cem]
        [--seeds 0,1,2] [--budget 128] [--workers 8]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spice_eval import ALL_VARS, SpiceEvaluator, finite  # noqa: E402

CONFIG = HERE.parents[1] / "data/generator/config/nmcnr_v2_5000.yaml"


# ---------------------------------------------------------------- design space
class Space:
    def __init__(self, proto: dict):
        v = proto["design_space"]["variables"]
        self.lo = np.log(np.array([v[k][0] for k in ALL_VARS], float))
        self.hi = np.log(np.array([v[k][1] for k in ALL_VARS], float))

    def decode(self, u: np.ndarray) -> dict:
        u = np.clip(u, 0.0, 1.0)
        return {k: float(math.exp(a + t * (b - a))) for k, a, b, t in zip(ALL_VARS, self.lo, self.hi, u)}


# ---------------------------------------------------------------- objective
def violation(rec: dict, t: dict) -> float:
    if rec["error"] or not rec["dc_converged"] or rec["op_valid"] is None:
        return 100.0
    if rec["op_valid"] is False:
        return 10.0 + 0.5 * len(rec.get("op_failed_transistors") or [])
    m = rec["metrics"]
    if not rec["regression_eligible"] or not all(finite(m[k]) for k in m):
        return 5.0
    if m["ugbw_hz"] <= 0:
        return 5.0
    gain_v = max(0.0, (t["gain_db_min"] - m["gain_db"]) / 10.0)
    ugbw_v = max(0.0, math.log10(t["ugbw_hz_min"] / m["ugbw_hz"]))
    pm_v = max(0.0, (t["pm_deg_min"] - m["phase_margin_deg"]) / 30.0)
    power_v = max(0.0, m["power_w"] * 1e6 / t["power_uw_max"] - 1.0)
    return gain_v + ugbw_v + pm_v + power_v


def passes(rec: dict, t: dict) -> bool:
    m = rec["metrics"]
    return bool(rec["regression_eligible"] and all(finite(m[k]) for k in m)
                and m["gain_db"] >= t["gain_db_min"] and m["ugbw_hz"] >= t["ugbw_hz_min"]
                and m["phase_margin_deg"] >= t["pm_deg_min"] and m["power_w"] * 1e6 <= t["power_uw_max"])


# ---------------------------------------------------------------- optimizers
class RandomSearch:
    def __init__(self, rng, d, cfg):
        self.rng, self.d = rng, d

    def ask(self, n):
        return self.rng.random((n, self.d))

    def tell(self, u, f):
        pass


class CEM:
    def __init__(self, rng, d, cfg):
        self.rng, self.d = rng, d
        self.mu, self.sigma = np.full(d, 0.5), np.full(d, 0.3)
        self.n_elite, self.smooth, self.floor = 4, 0.7, 0.02
        self.first = True

    def ask(self, n):
        if self.first:
            return self.rng.random((n, self.d))
        return np.clip(self.mu + self.sigma * self.rng.standard_normal((n, self.d)), 0.0, 1.0)

    def tell(self, u, f):
        self.first = False
        elite = u[np.argsort(f, kind="stable")[: self.n_elite]]
        self.mu = (1 - self.smooth) * self.mu + self.smooth * elite.mean(0)
        self.sigma = np.maximum((1 - self.smooth) * self.sigma + self.smooth * elite.std(0), self.floor)


OPTIMIZERS = {"random": RandomSearch, "cem": CEM}


# ---------------------------------------------------------------- driver
def run_one(ev: SpiceEvaluator, space: Space, target: dict, opt_name: str, seed: int, budget: int,
            batch: int, workers: int, tidx: int) -> dict:
    rng = np.random.default_rng([20261112, tidx, list(OPTIMIZERS).index(opt_name), seed])
    opt = OPTIMIZERS[opt_name](rng, len(ALL_VARS), None)
    t0 = time.perf_counter()
    used, first_success, best, best_rec = 0, None, math.inf, None
    n_dc = n_ac = n_op_valid = n_eligible = 0
    while used < budget and first_success is None:
        n = min(batch, budget - used)
        u = opt.ask(n)
        xs = [space.decode(row) for row in u]
        ids = [f"{target['id']}_{opt_name}_s{seed}_{used + i:04d}" for i in range(n)]
        metas = [{"target": target["id"], "optimizer": opt_name, "seed": seed, "run_index": used + i} for i in range(n)]
        recs = ev.evaluate_batch(xs, ids, metas, workers=workers)
        f = np.array([violation(r, target) for r in recs])
        for i, r in enumerate(recs):
            n_dc += 1
            n_ac += int(r["ac_run"])
            n_op_valid += int(r["op_valid"] is True)
            n_eligible += int(r["regression_eligible"])
            if f[i] < best:
                best, best_rec = float(f[i]), r
            if first_success is None and passes(r, target):
                first_success = used + i + 1
        opt.tell(u, f)
        used += n
    return {"target": target["id"], "optimizer": opt_name, "seed": seed, "budget": budget,
            "success": first_success is not None, "evals_to_first_success": first_success,
            "charged_evaluations": used, "dc_jobs": n_dc, "ac_jobs": n_ac, "op_valid": n_op_valid,
            "regression_eligible": n_eligible, "best_violation": best,
            "best_eval_id": best_rec["eval_id"] if best_rec else None,
            "best_inputs": best_rec["inputs"] if best_rec else None,
            "best_metrics": best_rec["metrics"] if best_rec else None,
            "wall_s": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--targets", default=None)
    ap.add_argument("--optimizers", default="random,cem")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    proto_path = HERE / "protocol.json"
    raw = proto_path.read_bytes()
    proto = json.loads(raw)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.frozen.json").write_bytes(raw)
    proto_sha = hashlib.sha256(raw).hexdigest()

    targets = proto["targets"]["list"]
    if a.targets:
        keep = a.targets.split(",")
        targets = [t for t in targets if t["id"] in keep]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else proto["budget"]["seeds"]
    budget = a.budget or proto["budget"]["evaluations_per_run"]
    batch = proto["budget"]["batch_size"]
    space = Space(proto)
    all_ids = [t["id"] for t in proto["targets"]["list"]]

    evaluators: dict[float, SpiceEvaluator] = {}
    with (out / "runs.jsonl").open("a", encoding="utf-8") as runs_fh:
        for t in targets:
            cl = float(t["cl_pF"])
            if cl not in evaluators:
                ov = {"circuit_conditions.cload_f": cl * 1e-12}
                if cl != 10.0:   # intentional non-default load: skip the 10 pF design-variables comparison
                    ov["circuit_conditions.reference_bench_verified"] = True
                evaluators[cl] = SpiceEvaluator(CONFIG, out / f"cl{cl:g}pF", overrides=ov)
                print(f"evaluator CL={cl:g} pF ready: {evaluators[cl].preflight['ngspice_version']}", flush=True)
            for opt_name in a.optimizers.split(","):
                for seed in seeds:
                    row = run_one(evaluators[cl], space, t, opt_name, seed, budget, batch, a.workers, all_ids.index(t["id"]))
                    row["protocol_sha256"] = proto_sha
                    runs_fh.write(json.dumps(row, default=str) + "\n")
                    runs_fh.flush()
                    print(f"{t['id']:>14} {opt_name:>6} s{seed}: success={row['success']} "
                          f"first={row['evals_to_first_success']} charged={row['charged_evaluations']} "
                          f"best_v={row['best_violation']:.3f} opvalid={row['op_valid']} {row['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
