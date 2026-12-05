"""Experiment I analysis (the metrics pre-registered in benchmark/exp1/README.md). Reads the job summaries and
evaluation logs of a plan; writes exp1_results.json and the success-rate figure to --out.

  .venv/Scripts/python benchmark/exp1/analyze.py --plan benchmark/exp1/plan_v1.json --out benchmark/results/<dir>

Amortized cost: the system and dataset-initialized BO both use the stored simulations (47,386 runs, PROTOCOL 3.3),
so only the system against cold-start BO compares offline-plus-online cost with online-only cost.

Requests whose area limit is below the smallest area in the design box cannot be met (README, deviation of
2026-12-02). They are left out of every success metric, for every method, and reported on their own.

Post-hoc amendments: --substitute <plan> reads that plan's jobs from its own directory in place of the same jobs of
--plan (for example plan_v1_margin0.json, the zero-margin fallback's reruns), with the same metrics, and lists the
substituted jobs under "substituted_post_hoc". Without it the output is the pre-registered analysis, unchanged.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness.core import ROOT, load_request_file, sha256  # noqa: E402

OFFLINE_RUNS = 47386
METHODS = ("system", "bo_init", "bo_cold")
LABEL = {"system": "system (sequential)", "bo_init": "BO, dataset-initialized", "bo_cold": "BO, cold start"}


def bootstrap_median(values_by_request, n=10000, seed=0):
    keys = sorted(values_by_request)
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    per = np.array([np.median(values_by_request[k]) for k in keys])
    meds = np.median(per[rng.integers(0, len(per), size=(n, len(per)))], axis=1)
    return {"median": float(np.median(per)), "ci95": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
            "requests": len(keys), "pairs": int(sum(len(v) for v in values_by_request.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", help="comma-separated tasks to analyse (default: all of the plan)")
    ap.add_argument("--substitute", action="append", default=[],
                    help="a plan whose jobs replace the same jobs of --plan: a post-hoc amendment's reruns, reported "
                         "as such (repeatable; the later plan wins)")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    if a.tasks:
        keep = set(a.tasks.split(","))
        plan = {**plan, "jobs": [b for b in plan["jobs"] if b["task"] in keep]}
    all_requests = load_request_file(ROOT / plan["requests"]["path"], plan["requests"]["sha256"])
    cfg = json.loads((ROOT / "code/inverse_design/configs/design_test_v1.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "code" / "inverse_design"))
    from inverse_design.common import FEATURES, area_um2
    box_min_area = area_um2([cfg["design_space"]["bounds"][k]["low"] for k in FEATURES])
    infeasible = {rid for rid, (_, sp) in all_requests.items()
                  if sp.max_area_um2 is not None and sp.max_area_um2 < box_min_area}
    requests = {rid: v for rid, v in all_requests.items() if rid not in infeasible}
    tier = {rid: r["tier_eps"] for rid, (r, _) in all_requests.items()}
    base = ROOT / plan["out"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    subs, substituted = {}, {}                        # (method, task, request, repeat) -> the rerun's directory
    if a.substitute:
        sys.path.insert(0, str(HERE))
        from launch import jobs_of
        for p in a.substitute:
            sp = json.loads(Path(p).read_text(encoding="utf-8"))
            if sp["requests"]["sha256"] != plan["requests"]["sha256"]:
                raise SystemExit(f"{p}: another request file than --plan")
            jobs = [j for j in jobs_of(sp) if any(b["task"] == j["task"] for b in plan["jobs"])]
            subs.update({(j["method"], j["task"], j["request_id"], j["repeat"]): j["dir"] for j in jobs})
            substituted[Path(p).as_posix()] = {"sha256": sha256(p), "jobs": [
                f"{j['method']} {j['task']} {j['request_id']} r{j['repeat']}" for j in jobs]}

    def job_dir(method, task, rid, rep):
        return subs.get((method, task, rid, rep), base / method / task / rid / f"r{rep}")

    S = {}                                            # (method, task, request, repeat) -> summary
    for block in plan["jobs"]:
        for method in block["methods"]:
            for rid in requests:
                for rep in range(block["repeats"]):
                    f = job_dir(method, block["task"], rid, rep) / "summary.json"
                    if f.exists():
                        S[(method, block["task"], rid, rep)] = json.loads(f.read_text())
    res = {"plan_sha256": sha256(a.plan), "requests_sha256": plan["requests"]["sha256"],
           "requests_analysed": len(requests), "box_min_area_um2": box_min_area,
           "jobs_planned": sum(len(b["methods"]) * b["repeats"] * len(all_requests) for b in plan["jobs"]),
           "jobs_found_feasible_requests": len(S), "tasks": {}}
    if substituted:                                   # absent without --substitute, so v1's output keeps its form
        res["substituted_post_hoc"] = substituted
    # the requests that cannot be met: what each method did with them
    inf = {}
    for rid in sorted(infeasible):
        rows = []
        for block in plan["jobs"]:
            for method in block["methods"]:
                for rep in range(block["repeats"]):
                    d = job_dir(method, block["task"], rid, rep)
                    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
                    killed = []
                    for k in sorted(d.parent.glob(f"r{rep}.killed-infeasible-*")):
                        ev = [json.loads(x) for x in open(k / "evals.jsonl", encoding="utf-8")]
                        killed.append({"runs": ev[-1]["runs_after"] if ev else 0,
                                       "passes": sum(e["outcome"] == "pass" for e in ev)})
                    rows.append({"method": method, "task": block["task"], "repeat": rep,
                                 "stop": s and s.get("stop"), "runs_total": s and s["runs_total"],
                                 "solved": s and s["solved"], "best_objective": s and s.get("best_objective"),
                                 "stopped_partial_runs": killed})
        inf[rid] = {"max_area_um2": all_requests[rid][1].max_area_um2, "jobs": rows}
    res["infeasible_by_construction"] = inf

    for block in plan["jobs"]:
        task, budget, reps = block["task"], block["budget"], block["repeats"]
        T = {"budget": budget, "repeats": reps, "methods": {}}
        for method in block["methods"]:
            runs = {}                                  # (rid, rep) -> runs to first success or inf
            rows = [(rid, rep, S[(method, task, rid, rep)]) for rid in requests for rep in range(reps)
                    if (method, task, rid, rep) in S]
            for rid, rep, s in rows:
                runs[(rid, rep)] = s["first_success_runs"] if s["solved"] else math.inf
            vals = np.array(list(runs.values()), float)
            curve = [float(np.mean(vals <= n)) if len(vals) else None for n in range(budget + 2)]
            by_tier = {}
            for t in sorted(set(tier.values())):
                v = np.array([x for (rid, _), x in runs.items() if tier[rid] == t], float)
                by_tier[f"{t:.2f}"] = {"pairs": int(len(v)), "solved": int(np.isfinite(v).sum()),
                                       "solved_within_100": int((v <= 100).sum()),
                                       "median_runs_solved": float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None,
                                       "curve": [float(np.mean(v <= n)) if len(v) else None for n in range(budget + 2)]}
            outcomes = Counter()
            wall, ngs = [], []
            for rid, rep, s in rows:
                wall.append(s["wall_seconds"])
                ngs.append(s["ngspice_seconds"])
                ev = job_dir(method, task, rid, rep) / "evals.jsonl"
                for line in open(ev, encoding="utf-8"):
                    outcomes[json.loads(line)["outcome"]] += 1
            capped = np.minimum(vals, budget)          # unsolved counted at the budget (a lower bound)
            m = {"pairs": len(vals), "solved": int(np.isfinite(vals).sum()),
                 "solved_within_100": int((vals <= 100).sum()), "solved_within_300": int((vals <= 300).sum()),
                 "median_runs_solved": float(np.median(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else None,
                 "mean_runs_capped": float(capped.mean()) if len(capped) else None,
                 "runs_total": int(sum(s["runs_total"] for _, _, s in rows)),
                 "median_wall_s": float(np.median(wall)) if wall else None,
                 "total_wall_s": float(np.sum(wall)), "total_ngspice_s": float(np.sum(ngs)),
                 "outcomes": dict(outcomes), "by_tier": by_tier, "curve": curve,
                 "per_request": {rid: [None if not math.isfinite(runs[(rid, r)]) else int(runs[(rid, r)])
                                       for r in range(reps) if (rid, r) in runs] for rid in requests}}
            if method == "system":
                b = [s.get("round0_batch") for _, _, s in rows if s.get("round0_batch")]
                m["round0_batch"] = {"solved": int(sum(x["solved"] for x in b)), "pairs": len(b),
                                     "median_runs": float(np.median([x["runs"] for x in b])) if b else None}
                m["stops"] = dict(Counter(s["stop"] for _, _, s in rows))
            if TASK_HAS_OBJECTIVE(task):
                m["objective_vs_target"] = objective_vs_target(task, rows, requests)
            T["methods"][method] = m
        # sample-efficiency ratio against the system, over request-repeat pairs both solve
        sysr = {k: v for k, v in ((k[2:], S[k]) for k in S if k[0] == "system" and k[1] == task)}
        T["ratio_vs_system"] = {}
        for method in block["methods"]:
            if method == "system":
                continue
            per = defaultdict(list)
            for rid in requests:
                for rep in range(reps):
                    s1, s2 = S.get(("system", task, rid, rep)), S.get((method, task, rid, rep))
                    if s1 and s2 and s1["solved"] and s2["solved"]:
                        per[rid].append(s2["first_success_runs"] / s1["first_success_runs"])
            T["ratio_vs_system"][method] = bootstrap_median(per)
        res["tasks"][task] = T

    t1 = res["tasks"].get("T1")
    if t1 and all(k in t1["methods"] for k in ("system", "bo_cold")):
        ms, mc = t1["methods"]["system"]["mean_runs_capped"], t1["methods"]["bo_cold"]["mean_runs_capped"]
        res["amortized_T1"] = {"offline_runs": OFFLINE_RUNS, "system_mean_online": ms, "bo_cold_mean_online": mc,
                               "bo_init_mean_online": t1["methods"].get("bo_init", {}).get("mean_runs_capped"),
                               "break_even_requests_vs_cold": (OFFLINE_RUNS / (mc - ms)) if mc > ms else None,
                               "note": "unsolved runs counted at the budget, so BO's mean is a lower bound"}
        both = [(S[("system", "T1", rid, rep)]["first_success_runs"], S[("bo_cold", "T1", rid, rep)]["first_success_runs"])
                for rid in requests for rep in range(t1["repeats"])
                if S.get(("system", "T1", rid, rep), {}).get("solved") and S.get(("bo_cold", "T1", rid, rep), {}).get("solved")]
        if both:
            s_, c_ = np.mean([b[0] for b in both]), np.mean([b[1] for b in both])
            res["amortized_T1_both_solved"] = {"pairs": len(both), "system_mean_online": float(s_),
                                               "bo_cold_mean_online": float(c_),
                                               "break_even_requests_vs_cold": OFFLINE_RUNS / (c_ - s_) if c_ > s_ else None,
                                               "note": "sensitivity: request-repeat pairs that both methods solved"}
    (out / "exp1_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8",
                                           newline="\n")
    export_jobs(plan, all_requests, job_dir, out)
    plot(res, out)
    for task, T in res["tasks"].items():
        print(task, {m: (v["solved"], v["pairs"], v["median_runs_solved"]) for m, v in T["methods"].items()},
              {m: (r and (round(r["median"], 2), r["pairs"])) for m, r in T["ratio_vs_system"].items()})
    return 0


def export_jobs(plan, requests, job_dir, out):
    """One line per job (all 23 requests): its summary fields and its first passing design (inputs and metrics)."""
    keys = ("method", "task", "request_id", "repeat", "budget", "solved", "first_success_runs", "runs", "runs_total",
            "designs_evaluated", "best_objective", "best_objective_runs", "stop", "wall_seconds", "ngspice_seconds",
            "round0_batch", "iterations", "subset", "fast_posterior_max_rel_diff", "not_run", "sim_config_id",
            "git_commit")
    with open(out / "exp1_jobs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for block in plan["jobs"]:
            for method in block["methods"]:
                for rid in requests:
                    for rep in range(block["repeats"]):
                        d = job_dir(method, block["task"], rid, rep)
                        if not (d / "summary.json").exists():
                            continue
                        s = json.loads((d / "summary.json").read_text())
                        row = {k: s.get(k) for k in keys}
                        row.update(method=method, task=block["task"], request_id=rid, repeat=rep)
                        first = None
                        if s.get("first_success_index") is not None:
                            with open(d / "evals.jsonl", encoding="utf-8") as ev:
                                for line in ev:
                                    e = json.loads(line)
                                    if e["index"] == s["first_success_index"]:
                                        first = {"design": e["design"], "metrics": e["metrics"]}
                                        break
                        row["first_pass"] = first
                        fh.write(json.dumps(row, default=float) + "\n")


def TASK_HAS_OBJECTIVE(task):
    return task in ("T2", "T3", "T5")


def objective_vs_target(task, rows, requests):
    """Best objective among designs meeting the other specifications, relative to the request's own target."""
    out = []
    for rid, rep, s in rows:
        r, specs = requests[rid]
        best = s["best_objective"]
        if best is None:
            out.append(None)
        elif task == "T2":
            out.append(best - specs.min_gain_db)                 # dB above the target
        elif task == "T3":
            out.append(best / specs.min_ugbw_hz)                 # ratio to the target
        else:
            out.append(-best / specs.max_area_um2)               # area ratio to the limit (lower is better)
    v = [x for x in out if x is not None]
    return {"found": len(v), "of": len(out), "median": float(np.median(v)) if v else None, "values": out}


def plot(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = res["tasks"].get("T1")
    if not T:
        return
    tiers = sorted(next(iter(T["methods"].values()))["by_tier"])
    fig, axes = plt.subplots(1, 1 + len(tiers), figsize=(3.0 * (1 + len(tiers)), 3.1), dpi=150, sharey=True)
    colors = {"system": "#1f6fb4", "bo_init": "#d9771b", "bo_cold": "#7a7a7a"}
    for k, ax in enumerate(axes):
        for method, m in T["methods"].items():
            curve = m["curve"] if k == 0 else m["by_tier"][tiers[k - 1]]["curve"]
            n = m["pairs"] if k == 0 else m["by_tier"][tiers[k - 1]]["pairs"]
            ax.step(range(len(curve)), curve, where="post", c=colors[method], lw=1.4,
                    label=f"{LABEL[method]}" if k == 0 else None)
        ax.set_title("all tiers" if k == 0 else f"tier ε = {float(tiers[k - 1]):.0%}", fontsize=9)
        ax.set_xlabel("simulation runs (log scale)")
        ax.set_xscale("log")
        ax.set_xlim(1, T["budget"])
        ax.set_ylim(-0.02, 1.02)
        for x in (100, 300):
            ax.axvline(x, c="#e6e6e6", lw=0.6, zorder=0)
    axes[0].set_ylabel("share of request-repeat pairs solved")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "exp1_T1_success_curves.png")


if __name__ == "__main__":
    raise SystemExit(main())
