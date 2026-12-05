"""Experiment II analysis (UGBW-Power frontier): the stored reference front, each method's SPICE-passing designs,
hypervolumes, per-cap comparisons, inputs at a bound and a figure. Read-only (train + val, never test).

  .venv/Scripts/python benchmark/exp2/analyze.py --plan benchmark/exp2/plan_v1.json --out benchmark/results/<dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness import stored  # noqa: E402
from harness.core import ROOT, sha256  # noqa: E402

FEAT = stored.FEATURES


def hypervolume_2d(u, p, ref_u, ref_p) -> float:
    """Area dominated by points (maximize u, minimize p) and bounded by (ref_u, ref_p)."""
    pts = sorted({(float(a), float(b)) for a, b in zip(u, p) if a > ref_u and b < ref_p}, key=lambda t: (t[1], -t[0]))
    hv, best_u = 0.0, ref_u
    for k, (a, b) in enumerate(pts):                 # ascending power; each step adds the strip up to the next power
        best_u = max(best_u, a)
        nxt = pts[k + 1][1] if k + 1 < len(pts) else ref_p
        hv += (nxt - b) * (best_u - ref_u)
    return hv


def nondominated(u, p) -> np.ndarray:
    return stored.front_indices(np.column_stack([u, -p]))


def at_bound(X, box, tol=0.01):
    lo = np.log([box[k][0] for k in FEAT])
    hi = np.log([box[k][1] for k in FEAT])
    z = (np.log(np.asarray(X, float)) - lo) / (hi - lo)
    return (z <= tol) | (z >= 1 - tol)


def load_method(plan, method):
    """Passing designs of each repeat: list of dicts with u, p, metrics, design, cap, repeat."""
    base = ROOT / plan["out"] / method
    out, runs = [], {}
    for rdir in sorted(base.glob("r*")):
        if not (rdir / "summary.json").exists():
            continue
        s = json.loads((rdir / "summary.json").read_text())
        rep = int(rdir.name[1:])
        runs[rep] = {"runs_total": s["runs_total"], "per_cap": s.get("per_cap")}
        for line in open(rdir / "evals.jsonl", encoding="utf-8"):
            e = json.loads(line)
            if e["outcome"] == "pass":
                m = e["metrics"]
                out.append({"repeat": rep, "cap_uw": e.get("cap_uw"), "u": math.log10(m["ugbw_hz"]),
                            "p": math.log10(m["power_w"]), "metrics": m, "design": e["design"]})
    return out, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="system,mobo")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    c = plan["context"]
    ref = plan["hypervolume"]["reference_point"]
    ref_u, ref_p = math.log10(ref["ugbw_hz"]), math.log10(ref["power_w"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = stored.load()
    acc = stored.acceptable(data)
    ok = ((acc["phase_margin_deg"] >= c["min_phase_margin_deg"]) & (acc["gain_db"] >= c["min_gain_db"])
          & (acc["area_um2"] <= c["max_area_um2"]) & (acc["ugbw_hz"] >= c["min_ugbw_hz"]))
    U, P = np.log10(acc["ugbw_hz"][ok]), np.log10(acc["power_w"][ok])
    XS = acc["X"][ok]
    F = nondominated(U, P)
    hv_ref = hypervolume_2d(U[F], P[F], ref_u, ref_p)
    res = {"plan_sha256": sha256(a.plan), "tables_sha256": data["hashes"], "context": c,
           "reference": {"variants_meeting_context": int(ok.sum()), "front_size": int(len(F)), "hypervolume": hv_ref,
                         "front": [{"ugbw_hz": 10 ** U[i], "power_w": 10 ** P[i],
                                    "inputs_at_bound": [f for f, b in zip(FEAT, at_bound(XS[i:i + 1], data["box"])[0]) if b]}
                                   for i in F[np.argsort(P[F])]]},
           "methods": {}}
    caps = plan["power_caps_uw"]
    figure_sets = {}
    for method in a.methods.split(","):
        designs, runs = load_method(plan, method)
        if not runs:
            continue
        figure_sets[method] = designs
        per = {}
        for rep in sorted(runs):
            dd = [d for d in designs if d["repeat"] == rep]
            uu = np.concatenate([U[F], [d["u"] for d in dd]])
            pp = np.concatenate([P[F], [d["p"] for d in dd]])
            G = nondominated(uu, pp)
            per[rep] = {"runs": runs[rep]["runs_total"], "passing": len(dd),
                        "hypervolume": hypervolume_2d(uu[G], pp[G], ref_u, ref_p),
                        "new_on_front": int(sum(g >= len(F) for g in G))}
            per[rep]["hv_gain_rel"] = per[rep]["hypervolume"] / hv_ref - 1
        uu = np.concatenate([U[F], [d["u"] for d in designs]])
        pp = np.concatenate([P[F], [d["p"] for d in designs]])
        G = nondominated(uu, pp)
        new = [designs[g - len(F)] for g in G if g >= len(F)]
        cap_rows = []
        for cap in caps:
            lim = math.log10(cap * 1e-6)
            stored_best = float(U[P <= lim].max()) if bool((P <= lim).any()) else None
            mine = [d["u"] for d in designs if d["p"] <= lim]
            cap_rows.append({"cap_uw": cap, "stored_best_ugbw_hz": None if stored_best is None else 10 ** stored_best,
                             "method_best_ugbw_hz": 10 ** max(mine) if mine else None,
                             "ratio": (10 ** (max(mine) - stored_best)) if mine and stored_best is not None else None})
        bounds = at_bound([d["design"] for d in new], data["box"]) if new else np.zeros((0, 10), bool)
        res["methods"][method] = {
            "per_repeat": per, "runs_total": sum(r["runs_total"] for r in runs.values()), "passing": len(designs),
            "union": {"hypervolume": hypervolume_2d(uu[G], pp[G], ref_u, ref_p), "new_on_front": len(new)},
            "per_cap": cap_rows, "per_cap_runs": {rep: r["per_cap"] for rep, r in runs.items()},
            "new_front_inputs_at_bound": {f: int(bounds[:, j].sum()) for j, f in enumerate(FEAT) if bounds[:, j].any()},
            "new_front_any_bound": int(bounds.any(1).sum()) if len(new) else 0}
        res["methods"][method]["union"]["hv_gain_rel"] = res["methods"][method]["union"]["hypervolume"] / hv_ref - 1
    (out / "exp2_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8",
                                           newline="\n")
    with open(out / "exp2_passing_designs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for method, designs in figure_sets.items():
            for x in designs:
                fh.write(json.dumps({"method": method, "repeat": x["repeat"], "cap_uw": x["cap_uw"],
                                     "inputs": dict(zip(FEAT, x["design"])), "metrics": x["metrics"]}) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    ax.scatter(10 ** P * 1e6, 10 ** U / 1e6, s=4, c="#c8c8c8", label=f"stored, meets context ({int(ok.sum())})")
    o = np.argsort(P[F])
    ax.step(10 ** P[F][o] * 1e6, 10 ** U[F][o] / 1e6, where="post", c="k", lw=1.2, label="stored front")
    colors = {"system": "#1f6fb4", "mobo": "#d9771b"}
    for method, designs in figure_sets.items():
        if designs:
            ax.scatter([10 ** d["p"] * 1e6 for d in designs], [10 ** d["u"] / 1e6 for d in designs], s=14,
                       c=colors.get(method, "C2"), label=f"{method}: passing in SPICE ({len(designs)})", zorder=3)
    for cap in caps:
        ax.axvline(cap, c="#e6e6e6", lw=0.6, zorder=0)
    ax.set_xlabel("power (µW)")
    ax.set_ylabel("UGBW (MHz)")
    ax.set_yscale("log")
    ax.set_title("UGBW–Power: gain ≥ %.1f dB, PM ≥ %.0f°, area ≤ %.0f µm²" % (c["min_gain_db"], c["min_phase_margin_deg"],
                                                                            c["max_area_um2"]), fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "exp2_ugbw_power.png")
    print(json.dumps({"reference_hv": hv_ref, "front_size": len(F),
                      **{m: {"union_hv_gain_rel": v["union"]["hv_gain_rel"], "new_on_front": v["union"]["new_on_front"],
                             "passing": v["passing"], "runs": v["runs_total"]} for m, v in res["methods"].items()}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
