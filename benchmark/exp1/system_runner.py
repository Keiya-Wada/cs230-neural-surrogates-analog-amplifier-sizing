"""Experiment I, the inverse-design system on one request: the frozen OP -> AC -> regressor chain and the gradient
optimizer of code/inverse_design (settings of configs/design_test_v1.json, unchanged), verified in ngspice.

Online loop (PROTOCOL 3.2 step 6, pre-registered in benchmark/exp1/README.md):
  round r: `propose` with seed 7 + request index + 10007 * repeat + 101 * r; the first 10 distinct candidates
           not simulated before in this run, in the optimizer's rank order
  verify one candidate at a time, in rank order. Round 0 always verifies all of its candidates, so that the
           all-ten (batch) policy can be reported; its first pass gives the sequential cost. From round 1 on, T1
           stops at the first pass.
  T1 stops when solved; T2, T3 and T5 continue until the budget is spent. Six rounds in a row without any new
           candidate end the run: the first attempt plus up to five retries, each with new starting points (the
           round's new seed draws a new random set of 64 stored training designs as the optimizer's starts). This
           is the amendment of 2026-12-02, made after the v1 results; v1 stopped after three such rounds.
           The models are never retrained; no simulation result reaches the optimizer.
  --margin-fallback zero (amendment of 2026-12-03, post hoc, off by default): when those six rounds end
           the run, the system drops the safety margins to zero (optimizer targets = the request's own specs) and
           gets up to six more rounds, numbered on (rounds 6-11 when no round found a candidate), same seed formula.
           Everything else is unchanged: gates, probability targets, trust penalty, acceptance by SPICE.
Objectives: T1 'feasible' (ranked by the classifiers' confidence), T2 'max_gain', T3 'max_ugbw', T5 'min_area'.

  .venv/Scripts/python benchmark/exp1/system_runner.py --requests benchmark/requests/hard_v1.json \
      --request-id hard-t10-01 --task T1 --repeat 0 --budget 300 --out runs/benchmark/<...>
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness.core import ROOT, Evaluator, load_request_file, sha256  # noqa: E402
from inverse_design.common import FEATURES, Margins, identity  # noqa: E402

OBJECTIVE = {"T1": "feasible", "T2": "max_gain", "T3": "max_ugbw", "T5": "min_area"}
CANDIDATES_PER_ROUND = 10
MAX_EMPTY_ROUNDS = 6   # 1 attempt + up to 5 retries with new starting points (2026-12-02; v1 used 3)


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def train_anchors(cfg):
    """Regression-eligible TRAIN variants in AC-table order: run_design_test.train_anchors, unchanged."""
    eligible = {r["sample_id"] for r in read_jsonl(ROOT / cfg["data"]["regressor_table"]) if r["split"] == "train"}
    return [tuple(float(r["inputs"][k]) for k in FEATURES) for r in read_jsonl(ROOT / cfg["data"]["ac_table"])
            if r["split"] == "train" and r["sample_id"] in eligible]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--sha256")
    ap.add_argument("--request-id", required=True)
    ap.add_argument("--task", choices=sorted(OBJECTIVE), required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "code/inverse_design/configs/design_test_v1.json"))
    ap.add_argument("--margin-fallback", choices=("none", "zero"), default="none",
                    help="post-hoc amendment of 2026-12-03: zero margins once the calibrated ones run out")
    a = ap.parse_args()

    import torch
    from inverse_design.models import load_chain
    from inverse_design.optimizer import DesignSpace, OptimizerSettings, propose

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    o = cfg["optimizer"]
    torch.set_num_threads(int(o.get("torch_threads") or 1))
    requests = load_request_file(a.requests, a.sha256)
    ids = list(requests)
    request, specs = requests[a.request_id]
    index = ids.index(a.request_id)
    chain = load_chain(cfg["models"], ROOT)
    space = DesignSpace.from_config(cfg["design_space"])
    anchors = train_anchors(cfg)
    seeds = [d for d in anchors if space.contains(d)]
    settings = OptimizerSettings(**{**{k: o[k] for k in OptimizerSettings.__dataclass_fields__},
                                    "objective": OBJECTIVE[a.task]})
    margins = Margins(**{k: float(cfg["margins"][k]) for k in ("gain_db", "ugbw_rel", "phase_margin_deg", "power_rel")})

    ev = Evaluator(Path(a.out), specs, a.task, a.budget)
    rounds, empty, r = [], 0, 0
    batch = None
    fallback_round = None                    # first round with zero margins (--margin-fallback zero)
    while not ev.exhausted():
        if empty >= MAX_EMPTY_ROUNDS:
            if a.margin_fallback != "zero" or fallback_round is not None:
                break
            margins, fallback_round, empty = Margins(), r, 0
        seed = 7 + index + 10007 * a.repeat + 101 * r
        t0 = time.perf_counter()
        cands, summary = propose(chain, space, specs, settings=settings, margins=margins, anchors=anchors,
                                 seeds=seeds, seed=seed, limit=64)
        fresh = [c for c in cands if c["variant_id"] not in ev.seen][:CANDIDATES_PER_ROUND]
        rounds.append({"round": r, "seed": seed, "optimizer_s": round(time.perf_counter() - t0, 3),
                       "optimizer": summary, "new_candidates": len(fresh)})
        empty = empty + 1 if not fresh else 0
        for rank, c in enumerate(fresh):
            if ev.exhausted():
                break
            if a.task == "T1" and r > 0 and ev.first_success_runs is not None:
                break
            design = tuple(c["inputs"][k] for k in FEATURES)
            ev.evaluate([design], meta={"round": r, "rank": rank, "seed": seed, "p_op": c["p_op"],
                                        "p_ac": c["p_ac"], "predicted": c["predicted"]})
        if r == 0:
            batch = {"runs": ev.used, "solved": ev.first_success_runs is not None, "candidates": len(fresh)}
        if a.task == "T1" and ev.first_success_runs is not None:
            break
        r += 1
    stop = ("solved" if a.task == "T1" and ev.first_success_runs is not None else
            "budget" if ev.exhausted() else "no_new_candidates")
    fallback = ({"margin_fallback": {"margins": "zero", "from_round": fallback_round}}
                if a.margin_fallback == "zero" else {})   # v1 summaries keep their form when the option is off
    s = ev.finish({"method": "system", "request_id": a.request_id, "repeat": a.repeat, "stop": stop,
                   "rounds": rounds, "round0_batch": batch, "requests_file": str(a.requests),
                   "requests_sha256": sha256(a.requests), "config_sha256": sha256(a.config),
                   "objective": OBJECTIVE[a.task], **fallback})
    print(f"{a.request_id} {a.task} r{a.repeat}: solved={s['solved']} first_success_runs={s['first_success_runs']} "
          f"runs={s['runs_total']} stop={stop} wall={s['wall_seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
