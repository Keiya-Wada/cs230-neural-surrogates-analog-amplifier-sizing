"""The 30-request design test: propose circuits with the frozen models, verify every candidate in ngspice.

Four steps, each in the environment that has what it needs (paths relative to the repository root):

  .venv/Scripts/python code/inverse_design/run_design_test.py check
      model hashes; parity with circuit_torch.inference on validation rows; the AC classifier's recorded
      validation metrics; autograd vs finite-difference gradients. No simulation, no training.
  .venv/Scripts/python code/inverse_design/run_design_test.py propose [--requests 30]
      gradient inverse design for each request -> runs/inverse-design/<stamp>/candidates.json (predictions)
  data/generator/.venv/Scripts/python code/inverse_design/run_design_test.py verify --run runs/inverse-design/<stamp>
      ngspice DC + AC for every candidate (cs230 generator, validator 2.3.0, AC label rev1) and the first-failure
      checklist against the original specifications -> results.json, summary.md. This launches simulations.
  data/generator/.venv/Scripts/python code/inverse_design/run_design_test.py check-labels [--limit 3000]
      the AC label rev1 recomputed from the stored train/val simulations of the AC dataset (no simulation)

Development requests and validation data only; the test split is never read. See README.md for the protocol.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from inverse_design.common import FEATURES, Margins, Specs, identity, load_requests  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "design_test_v1.json"


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def code_record(config_path) -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "code/inverse_design"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        rev, dirty = None, None
    files = sorted(p for p in HERE.rglob("*.py") if "__pycache__" not in p.parts)
    return {"git_commit": rev, "code_inverse_design_uncommitted": dirty, "config": str(Path(config_path)),
            "config_sha256": sha(config_path),
            "files_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files},
            "python": platform.python_version()}


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- check (torch)
def cmd_check(cfg, a):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "code" / "circuit_torch"))
    from circuit_torch.inference import Ensemble as CTEnsemble
    from inverse_design.models import load_chain

    chain = load_chain(cfg["models"], ROOT)                       # refuses any hash mismatch
    rows = [r for r in read_jsonl(ROOT / cfg["data"]["ac_table"]) if r["split"] == "val"]
    reg = {r["sample_id"]: r for r in read_jsonl(ROOT / cfg["data"]["regressor_table"]) if r["split"] == "val"}
    x = np.array([[r["inputs"][k] for k in FEATURES] for r in rows])
    xe = np.array([[reg[r["sample_id"]]["inputs"][k] for k in FEATURES] for r in rows if r["sample_id"] in reg])
    out, ok = {}, True

    def check(name, passed, **detail):
        nonlocal ok
        ok &= bool(passed)
        out[name] = {"pass": bool(passed), **detail}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(detail, default=str)[:240]}")

    for name, comp, xx in (("op_classifier", chain.op, x[:, :7]), ("ac_classifier", chain.ac, x),
                           ("regressor", chain.regressor, xe)):
        check(f"hash_{name}", comp.sha256 == cfg["models"][name]["sha256"], sha256=comp.sha256)
        ref = CTEnsemble(comp.path).predict(xx)
        with torch.no_grad():
            mine = comp.predict_raw(torch.tensor(xx)).numpy()
        if comp.task == "classifier":
            diff = float(np.abs(mine - ref[0]).max())
            check(f"parity_{name}", diff < 1e-12, max_abs_diff=diff, rows=len(xx))
        else:
            ref = ref.copy()
            ref[:, 3] *= 1e-6                                      # report units uW -> W
            diff = float((np.abs(mine - ref) / np.abs(ref)).max())
            check(f"parity_{name}", diff < 1e-12, max_rel_diff=diff, rows=len(xx))

    freeze = json.loads((ROOT / "experiments/2026-11-29-ac-classifier-rev1-final/freeze_manifest.json").read_text())
    want = freeze["val_at_0.5"]
    with torch.no_grad():
        p = chain.ac.predict_raw(torch.tensor(x)).numpy()
    y = np.array([r["ac_acceptable"] for r in rows])
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    bce = float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())
    fa, fr = int(((y == 0) & (p >= 0.5)).sum()), int(((y == 1) & (p < 0.5)).sum())
    check("val_metrics_ac_classifier", fa == want["fp_invalid_accepted"] and fr == want["fn_valid_rejected"]
          and abs(bce - want["bce"]) < 1e-12, bce=bce, false_accepts=fa, false_rejects=fr, recorded=want)

    x0 = torch.tensor(xe[:5])
    worst = 0.0
    for name, fn in (("p_op", lambda v: chain.op.predict_raw(v[:, :7])), ("p_ac", lambda v: chain.ac.predict_raw(v)),
                     ("gain", lambda v: chain.regressor.predict_raw(v)[:, 0]),
                     ("log_power", lambda v: torch.log(chain.regressor.predict_raw(v)[:, 3]))):
        v = x0.clone().requires_grad_(True)
        fn(v).sum().backward()
        g, fd = v.grad.detach(), torch.zeros_like(x0)
        for j in range(10):
            h = 1e-6 * x0[:, j]
            xp, xm = x0.clone(), x0.clone()
            xp[:, j] += h
            xm[:, j] -= h
            with torch.no_grad():
                fd[:, j] = (fn(xp) - fn(xm)) / (2 * h)
        worst = max(worst, float(((g - fd).abs() * x0).max() / max(float((g.abs() * x0).max()), 1e-30)))
    check("gradients_finite_difference", worst < 1e-5, max_relative_elasticity_error=worst)
    path = ROOT / cfg["outputs"] / f"check-{stamp()}.json"
    write_json(path, {"checks": out, "all_passed": ok, "code": code_record(a.config)})
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'} -> {path}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- propose (torch)
def train_anchors(cfg):
    """Regression-eligible TRAIN variants, in AC-table order (N x 10 physical inputs)."""
    eligible = {r["sample_id"] for r in read_jsonl(ROOT / cfg["data"]["regressor_table"]) if r["split"] == "train"}
    return [tuple(float(r["inputs"][k]) for k in FEATURES) for r in read_jsonl(ROOT / cfg["data"]["ac_table"])
            if r["split"] == "train" and r["sample_id"] in eligible]


def cmd_propose(cfg, a):
    import torch
    from inverse_design.models import load_chain
    from inverse_design.optimizer import DesignSpace, OptimizerSettings, propose

    o = cfg["optimizer"]
    torch.set_num_threads(int(o.get("torch_threads") or 1))       # tiny MLPs: one thread is fastest
    req_path = ROOT / cfg["requests"]["path"]
    if sha(req_path) != cfg["requests"]["sha256"]:
        raise SystemExit(f"{req_path} differs from the recorded request set")
    requests = load_requests(req_path)[:a.requests]
    chain = load_chain(cfg["models"], ROOT)
    space = DesignSpace.from_config(cfg["design_space"])
    anchors = train_anchors(cfg)
    seeds = [d for d in anchors if space.contains(d)]             # starts only inside the effective box
    settings = OptimizerSettings(**{k: o[k] for k in OptimizerSettings.__dataclass_fields__})
    margins = Margins(**{k: float(cfg["margins"][k]) for k in ("gain_db", "ugbw_rel", "phase_margin_deg", "power_rel")})
    limit = a.limit or int(o["candidates_per_request"])
    out_dir = Path(a.out) if a.out else ROOT / cfg["outputs"] / stamp()
    if (out_dir / "candidates.json").exists():
        raise SystemExit(f"{out_dir} already holds candidates; runs are never overwritten")
    per = []
    for i, (rid, specs) in enumerate(requests):
        t0 = time.perf_counter()
        cands, summary = propose(chain, space, specs, settings=settings, margins=margins, anchors=anchors,
                                 seeds=seeds, seed=int(o["seed"]) + i, limit=limit)
        dt = time.perf_counter() - t0
        per.append({"request_id": rid, "specs": specs.as_dict(), "seed": int(o["seed"]) + i, "optimizer_s": dt,
                    "optimizer": summary, "candidates": cands})
        print(f"{rid}: {len(cands)} candidates in {dt:.1f} s ({summary['predicted_feasible']} of "
              f"{summary['starts']} starts predicted feasible)", flush=True)
    write_json(out_dir / "candidates.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": "propose",
        "config": cfg, "settings": {**settings.__dict__, "limit": limit, "margins": margins.__dict__,
                                    "anchors": len(anchors), "seeds": len(seeds)},
        "models": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in cfg["models"].items()},
        "code": code_record(a.config), "command": sys.argv, "requests": per})
    print(f"\n{sum(len(p['candidates']) for p in per)} candidates for {len(per)} requests "
          f"(median {statistics.median(p['optimizer_s'] for p in per):.1f} s per request) -> {out_dir / 'candidates.json'}")
    print(f"next: data/generator/.venv/Scripts/python code/inverse_design/run_design_test.py verify --run {out_dir}")
    return 0


# ----------------------------------------------------------------------------- verify (generator)
def cmd_verify(cfg, a):
    from dataclasses import asdict
    from inverse_design.verify import OUTCOMES, NgspiceVerifier, first_failure

    run = Path(a.run)
    proposal = json.loads((run / "candidates.json").read_text(encoding="utf-8"))
    if (run / "results.json").exists():
        raise SystemExit(f"{run} is already verified; runs are never overwritten")
    pcfg = proposal["config"]
    grids = {k: b.get("grid") for k, b in pcfg["design_space"]["bounds"].items()}
    sim = NgspiceVerifier(ROOT / pcfg["simulator"]["generator_config"], ROOT / pcfg["simulator"]["ac_label_policy"],
                          run / "spice", grids=grids, workers=a.workers or int(pcfg["simulator"]["workers"]))
    print(f"ngspice {sim.sim_config['ngspice_version']}; sim_config_id {sim.sim_config_id[:12]}; runs under {sim.workdir}")
    per, counts = [], Counter()
    for req in proposal["requests"]:
        specs = Specs(**req["specs"])
        designs = [tuple(c["inputs"][k] for k in FEATURES) for c in req["candidates"]]
        before = dict(sim.stats)
        results = sim.simulate_many(designs) if designs else []
        outcomes = [first_failure(r, specs) for r in results]
        counts.update(outcomes)
        passing = [(c, r) for c, r, o in zip(req["candidates"], results, outcomes) if o == "pass"]
        best = min(passing, key=lambda cr: cr[1].metrics["power_w"]) if passing else None
        per.append({"request_id": req["request_id"], "specs": req["specs"], "recommended": len(designs),
                    "passed": len(passing), "solved": bool(passing), "outcomes": outcomes,
                    "first_pass_position": outcomes.index("pass") + 1 if "pass" in outcomes else None,
                    "simulations": {k: sim.stats[k] - before[k] for k in ("dc_runs", "ac_runs", "ngspice_seconds")},
                    "best": {"inputs": best[0]["inputs"], "actual": best[1].metrics} if best else None,
                    "candidates": [{**c, "actual": asdict(r), "outcome": o,
                                    "reason": ("specification_failure: " + ",".join(specs.failed(r.metrics)))
                                    if o == "specification_failure" else r.reason if o != "pass" else ""}
                                   for c, r, o in zip(req["candidates"], results, outcomes)]})
        print(f"{req['request_id']}: {len(passing)}/{len(designs)} pass; first failures "
              f"{dict(Counter(o for o in outcomes if o != 'pass'))}", flush=True)
    n = sum(counts.values())
    report = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": "verify",
              "candidates_file_sha256": sha(run / "candidates.json"), "sim_config": sim.sim_config,
              "sim_config_id": sim.sim_config_id, "requests": len(per),
              "requests_with_a_candidate": sum(p["recommended"] > 0 for p in per),
              "requests_solved": sum(p["solved"] for p in per), "candidates_verified": n,
              "passed": counts["pass"], "spice_acceptance": counts["pass"] / n if n else None,
              "first_failure_counts": {o: counts[o] for o in OUTCOMES},
              "first_candidate_passes": sum(p["first_pass_position"] == 1 for p in per),
              "simulations": sim.stats, "code": code_record(a.config), "command": sys.argv, "per_request": per}
    write_json(run / "results.json", report)
    md = summary_markdown(report)
    (run / "summary.md").write_text(md + "\n", encoding="utf-8", newline="\n")
    print("\n" + md + f"\n\nresults -> {run / 'results.json'}")
    return 0


def summary_markdown(r: dict) -> str:
    pct = (lambda x: "n/a" if x is None else f"{100 * x:.1f}%")
    lines = [f"# Design test: {r['requests']} development requests", "",
             "| requests solved | candidates verified | passed SPICE | first candidate passes | ngspice runs (DC + AC) |",
             "|---|---|---|---|---|",
             f"| {r['requests_solved']} of {r['requests']} | {r['candidates_verified']} | {r['passed']} "
             f"({pct(r['spice_acceptance'])}) | {r['first_candidate_passes']} of {r['requests']} | "
             f"{r['simulations']['dc_runs']} + {r['simulations']['ac_runs']} |", "",
             "First failure of each candidate (checked in this order; a candidate counts once, at the first check "
             "it fails):", "", "| outcome | candidates |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in r["first_failure_counts"].items()]
    lines += ["", "| request | passed | best verified design: gain dB, UGBW MHz, PM deg, power uW |", "|---|---|---|"]
    for p in r["per_request"]:
        b = p["best"]["actual"] if p["best"] else None
        lines.append(f"| {p['request_id']} | {p['passed']} of {p['recommended']} | " + (
            f"{b['gain_db']:.1f}, {b['ugbw_hz'] / 1e6:.3f}, {b['phase_margin_deg']:.1f}, {b['power_w'] * 1e6:.1f}"
            if b else "-") + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- check-labels (generator)
def cmd_check_labels(cfg, a):
    from result_validator import ResultValidator, load_config as load_policy
    from inverse_design.verify import ac_label, policy_2_4_validator

    table = ROOT / cfg["data"]["ac_table"]
    rows = {(r["run_id"], r["source_sample_id"]): r for r in read_jsonl(table)}
    if any(r["split"] not in ("train", "val") for r in rows.values()):
        raise SystemExit("the AC table holds non-train/val rows; refusing")
    v23 = ResultValidator(load_policy(ROOT / "data/generator/validator/config/validator_v2_3.yaml"))
    v24 = policy_2_4_validator(ROOT / cfg["simulator"]["ac_label_policy"])
    seen, bad, gm_worst = 0, [], 0.0
    for run_id in sorted({k[0] for k in rows}):
        for norm in read_jsonl(ROOT / f"data/generated/{run_id}/compensation/normalized.jsonl"):
            if norm["split"] == "test":
                continue                                           # never used
            r = rows[(run_id, norm["sample_id"])]
            o23 = v23.validate(norm)
            lab = ac_label(norm, o23, v24)
            want = ["gain_peaking_before_crossing" if x == "owner_review_reject" else x for x in r["reject_reasons"]]
            if (o23["stability_status"] != r["stability_status"] or lab["acceptable"] is None
                    or int(lab["acceptable"]) != r["ac_acceptable"] or lab["reasons"] != want
                    or lab["status_v2_4"] != r["stability_status_v2_4"]
                    or (lab["gain_margin_db"] is None) != (r["gain_margin_db"] is None)):
                bad.append(r["sample_id"])
            elif lab["gain_margin_db"] is not None:
                gm_worst = max(gm_worst, abs(lab["gain_margin_db"] - r["gain_margin_db"]))
            seen += 1
            if a.limit and seen >= a.limit:
                break
        if a.limit and seen >= a.limit:
            break
    ok = not bad and gm_worst <= 1e-9
    print(f"{seen} train/val variants: {len(bad)} label mismatches, max gain-margin difference {gm_worst:.3g} dB"
          f"\n{'REPRODUCED EXACTLY' if ok else 'MISMATCHES: ' + ', '.join(bad[:10])}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("propose")
    p.add_argument("--requests", type=int, default=30)
    p.add_argument("--limit", type=int, help="candidates per request (default: the configuration's)")
    p.add_argument("--out", help="output directory (default: runs/inverse-design/<stamp>)")
    v = sub.add_parser("verify")
    v.add_argument("--run", required=True, help="a directory written by `propose`")
    v.add_argument("--workers", type=int)
    c = sub.add_parser("check-labels")
    c.add_argument("--limit", type=int, default=3000, help="train/val variants to check (0 = all 29,426)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    return {"check": cmd_check, "propose": cmd_propose, "verify": cmd_verify, "check-labels": cmd_check_labels}[a.cmd](cfg, a)


if __name__ == "__main__":
    raise SystemExit(main())
