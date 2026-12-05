#!/usr/bin/env python3
"""POST HOC few-shot adaptation curve (PROTOCOL.md P1). Reuses each fold's selected M1/M3 hyperparameters."""
import argparse, csv, json, pickle, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

KS = (0, 1, 2, 4, 8, 16)


def job(args):
    D, topo, k, res = args
    torch.set_num_threads(1)
    rows = np.where(D["functional"])[0]
    circ, siz = D["circuit"][rows], D["sizing"][rows]
    test = rows[(circ == topo) & (siz >= 49)]
    add = rows[(circ == topo) & (siz >= 1) & (siz <= k)]
    train = np.concatenate([rows[circ != topo], add])
    out = {}
    hp3 = pickle.loads((res / "jobs" / f"M3_reg_unseen_topology_{topo}.pkl").read_bytes())
    P, _ = E.fit_predict("M3", "reg", D, train, test, hp3["hp"], E.FINAL_SEEDS, epochs=hp3["epochs"])
    out["pooled_M3"] = P
    hp1 = pickle.loads((res / "jobs" / f"M1_reg_unseen_topology_{topo}.pkl").read_bytes())
    out["pooled_M1"], _ = E.fit_predict("M1", "reg", D, train, test, hp1["hp"], None)
    if k >= 2 and len(add):
        X = E.design_matrix(D, "M3")
        (Xtr, Xte), _, _ = E.standardize(X[add], X[test])
        P = np.zeros((len(test), len(E.TARGETS)))
        for t in range(len(E.TARGETS)):
            ok = np.isfinite(D["y"][add, t])
            P[:, t] = Ridge(alpha=10.0).fit(Xtr[ok], D["y"][add][ok, t]).predict(Xte) if ok.sum() >= 2 else np.nanmedian(D["y"][add, t])
        out["local_ridge"] = P
    return topo, k, test, out, int(len(add))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--sizings", required=True)
    a.add_argument("--upstream", required=True); a.add_argument("--res", type=Path, required=True)
    a.add_argument("--workers", type=int, default=4)
    c = a.parse_args()
    D = E.load(c.data, c.sizings, c.upstream)
    topo = sorted(set(D["circuit"]))
    jobs = [(D, t, k, c.res) for t in topo for k in KS]
    with get_context("fork").Pool(c.workers) as pool:
        results = pool.map(job, jobs, chunksize=1)
    pred = []
    for t, k, test, out, n_add in results:
        for model, P in out.items():
            for j, row in enumerate(test):
                r = dict(topology=t, k=k, added_rows=n_add, model=model, sizing_id=int(D["sizing"][row]))
                for ti, name in enumerate(E.TARGETS):
                    r[f"true_{name}"] = D["y"][row, ti]; r[f"pred_{name}"] = P[j, ti]
                pred.append(r)
    with (c.res / "fewshot_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred[0])); w.writeheader(); w.writerows(pred)
    # macro MAE: per topology, then mean over topologies
    summary = []
    for model in ("pooled_M1", "local_ridge", "pooled_M3"):
        for k in KS:
            sub = [r for r in pred if r["model"] == model and r["k"] == k]
            if not sub: continue
            row = dict(model=model, k=k, topologies=len({r["topology"] for r in sub}))
            for name in E.TARGETS:
                per = []
                for t in sorted({r["topology"] for r in sub}):
                    e = [abs(r[f"true_{name}"] - r[f"pred_{name}"]) for r in sub if r["topology"] == t and np.isfinite(r[f"true_{name}"])]
                    if e: per.append(np.mean(e))
                row[name] = float(np.mean(per))
            summary.append(row)
    with (c.res / "fewshot_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    for r in summary:
        print(r["model"], r["k"], " ".join(f"{n}={r[n]:.3f}" for n in E.TARGETS))


if __name__ == "__main__":
    main()
