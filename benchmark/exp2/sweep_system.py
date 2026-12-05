"""Experiment II (UGBW-Power frontier, 2026-12-02), the system: a sweep of power caps. For each cap the
frozen chain and the gradient optimizer (code/inverse_design, settings of configs/design_test_v1.json) maximize
UGBW under the plan's context limits (gain, PM, area) and the cap; the top candidates are verified in ngspice.
Pre-registered in benchmark/exp2/README.md.

Retries (the amendment of 2026-12-02, made after v1): a cap none of whose candidates passes in ngspice,
including a cap with no candidate at all, is tried again with new starting points, up to five times. Attempt a uses
seed 7 + cap index + 10007 * repeat + 101 * a, so attempt 0 is exactly v1's; only candidates not verified before at
that cap are verified. In v1 every cap passed at attempt 0, so the rule changes no v1 result.

  .venv/Scripts/python benchmark/exp2/sweep_system.py --plan benchmark/exp2/plan_v1.json --repeat 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "exp1"))
from harness.core import ROOT, SimClient, git_commit, outcome, sha256  # noqa: E402
from inverse_design.common import FEATURES, Margins, Specs  # noqa: E402
from system_runner import train_anchors  # noqa: E402

MAX_RETRIES = 5   # 2026-12-02 (after v1): new starting points while a cap has no passing design


def run_cap(propose_at, verify, per_cap, max_retries=MAX_RETRIES):
    """One power cap: attempt 0, then up to `max_retries` attempts with new starting points while no candidate of
    the cap has passed. propose_at(attempt) -> (candidates, info); verify(attempt, fresh, info) -> (passed, runs).
    Only candidates not verified before at this cap are verified, at most `per_cap` per attempt."""
    seen, attempts = set(), []
    for attempt in range(max_retries + 1):
        cands, info = propose_at(attempt)
        fresh = [x for x in cands if x["variant_id"] not in seen][:per_cap]
        seen.update(x["variant_id"] for x in fresh)
        passed, runs = verify(attempt, fresh, info)
        attempts.append({**info, "attempt": attempt, "candidates": len(fresh), "passed": passed, "runs": runs})
        if any(x["passed"] for x in attempts):
            break
    return attempts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "code/inverse_design/configs/design_test_v1.json"))
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = ROOT / plan["out"] / "system" / f"r{a.repeat}"
    out.mkdir(parents=True, exist_ok=False)

    import torch
    from inverse_design.models import load_chain
    from inverse_design.optimizer import DesignSpace, OptimizerSettings, propose

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    o = cfg["optimizer"]
    torch.set_num_threads(int(o.get("torch_threads") or 1))
    chain = load_chain(cfg["models"], ROOT)
    space = DesignSpace.from_config(cfg["design_space"])
    anchors = train_anchors(cfg)
    seeds = [d for d in anchors if space.contains(d)]
    settings = OptimizerSettings(**{**{k: o[k] for k in OptimizerSettings.__dataclass_fields__},
                                    "objective": plan["system"]["objective"]})
    margins = Margins(**{k: float(cfg["margins"][k]) for k in ("gain_db", "ugbw_rel", "phase_margin_deg", "power_rel")})
    c = plan["context"]
    sim = SimClient(out / "spice", workers=int(plan["system"]["sim_workers"]))
    fh = open(out / "evals.jsonl", "w", encoding="utf-8", newline="\n")
    runs, per_cap, t0 = {"dc": 0, "ac": 0}, [], time.time()
    for k, cap in enumerate(plan["power_caps_uw"]):
        specs = Specs(c["min_gain_db"], c["min_ugbw_hz"], c["min_phase_margin_deg"], cap * 1e-6, c["max_area_um2"])

        def propose_at(attempt):
            seed = 7 + k + 10007 * a.repeat + 101 * attempt
            t1 = time.perf_counter()
            cands, summary = propose(chain, space, specs, settings=settings, margins=margins, anchors=anchors,
                                     seeds=seeds, seed=seed, limit=64)
            return cands, {"seed": seed, "optimizer_s": round(time.perf_counter() - t1, 3), "optimizer": summary}

        def verify(attempt, fresh, info):
            designs = [tuple(x["inputs"][f] for f in FEATURES) for x in fresh]
            results, r = sim.simulate(designs) if designs else ([], {"dc": 0, "ac": 0})
            runs["dc"] += r["dc"]
            runs["ac"] += r["ac"]
            passed = 0
            for rank, (cand, d, res) in enumerate(zip(fresh, designs, results)):
                o_, metrics = outcome(res, specs, d)
                passed += o_ == "pass"
                fh.write(json.dumps({"cap_uw": cap, "attempt": attempt, "rank": rank, "seed": info["seed"],
                                     "design": list(map(float, d)), "outcome": o_, "metrics": metrics,
                                     "predicted": cand["predicted"], "p_op": cand["p_op"], "p_ac": cand["p_ac"],
                                     "result": res}, default=str) + "\n")
            fh.flush()
            return passed, {"dc": r["dc"], "ac": r["ac"]}

        attempts = run_cap(propose_at, verify, int(plan["system"]["candidates_per_cap"]))
        passed = sum(x["passed"] for x in attempts)
        n = sum(x["candidates"] for x in attempts)
        cap_runs = {key: sum(x["runs"][key] for x in attempts) for key in ("dc", "ac")}
        per_cap.append({"cap_uw": cap, "seed": attempts[0]["seed"], "candidates": n, "passed": passed,
                        "runs": cap_runs, "optimizer_s": round(sum(x["optimizer_s"] for x in attempts), 3),
                        "optimizer": attempts[0]["optimizer"], "attempts": attempts})
        print(f"cap {cap} uW: {passed}/{n} pass in {len(attempts)} attempt(s); runs {cap_runs['dc']}+{cap_runs['ac']}",
              flush=True)
    fh.close()
    sim.close()
    summary = {"method": "system", "repeat": a.repeat, "runs": runs, "runs_total": runs["dc"] + runs["ac"],
               "per_cap": per_cap, "wall_seconds": round(time.time() - t0, 3), "sim_config_id": sim.sim_config_id,
               "plan_sha256": sha256(a.plan), "config_sha256": sha256(a.config), "git_commit": git_commit()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8",
                                      newline="\n")
    print(f"repeat {a.repeat}: {sum(p['passed'] for p in per_cap)} passing designs, {summary['runs_total']} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
