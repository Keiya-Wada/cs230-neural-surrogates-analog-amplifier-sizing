#!/usr/bin/env python3
"""Ckt-Bench-101 many-topology evaluation (PROTOCOL.md). Usage: evaluate.py --out results [--workers 4]."""
import argparse, collections, csv, hashlib, json, pickle, sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from safe_load import load as safe_load  # noqa: E402

DATA = HERE / "ext/ocb/OCB/CktBench101"
TARGETS = ("gain", "pm", "log_bw")
DEV_TYPES = range(6)            # 0-5 devices; 8 input port, 9 output port
BW_FLOOR = 1.0001e-5
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
MLP_GRID = [dict(width=w, depth=d, wd=wd) for w in (64, 128) for d in (2, 3) for wd in (1e-4, 1e-3)]
GNN_GRID = [dict(layers=l, hidden=h, wd=wd) for l in (2, 3) for h in (64, 128) for wd in (1e-4, 1e-3)]
SEEDS = (0, 1, 2)
MAX_EPOCHS, PATIENCE, BATCH, LR = 200, 20, 256, 1e-3
CURVE_N = (15, 60, 240, 960, None)  # None = all outer-train topologies


# ----------------------------------------------------------------------------- data
def wl_hash(n, edges, types, rounds=4):
    out, inn = collections.defaultdict(list), collections.defaultdict(list)
    for a, b in edges: out[a].append(b); inn[b].append(a)
    lab = [str(t) for t in types]
    for _ in range(rounds):
        lab = [hashlib.sha1(repr((lab[v], sorted(lab[u] for u in out[v]), sorted(lab[u] for u in inn[v]))).encode()).hexdigest()
               for v in range(n)]
    return hashlib.sha1(repr(sorted(lab)).encode()).hexdigest()[:16]


def load():
    raw = safe_load(DATA / "ckt_bench_101.pkl")
    items = raw[0] + raw[1]
    perf = list(csv.DictReader(open(DATA / "perform101.csv")))
    assert len(items) == len(perf) == 10000
    D = dict(topo=[], types=[], vals=[], edges=[], y=[])
    for (gs, gd), r in zip(items, perf):
        D["topo"].append(wl_hash(gs.args[0], gs.args[1], gs.args[4]["type"]))
        t = np.array(gd.args[4]["type"]); f = np.array(gd.args[4]["feat"], float)
        D["types"].append(t); D["vals"].append(np.where(t < 8, f / 101.0, 0.0)); D["edges"].append(np.array(gd.args[1]))
        bw = float(r["bw"])
        D["y"].append([float(r["gain"]), float(r["pm"]), np.log10(bw) if bw > BW_FLOOR else np.nan])
    D["topo"] = np.array(D["topo"]); D["y"] = np.array(D["y"])
    return D


def features(D, model):
    rows = []
    for t, v, e in zip(D["types"], D["vals"], D["edges"]):
        dv = v[t < 8]
        if model == "M1":
            rows.append([dv.mean(), dv.min(), dv.max(), dv.std()])
            continue
        cnt = [float((t == k).sum()) for k in DEV_TYPES] + [float(len(t)), float(len(e))]
        if model == "M2":
            rows.append(cnt); continue
        per = []
        for k in DEV_TYPES:
            vk = v[t == k]
            per += [vk.mean(), vk.min(), vk.max()] if len(vk) else [0.0, 0.0, 0.0]
        rows.append(cnt + per)
    return np.array(rows, float)


def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d_in, width, depth, n_out):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth): layers += [nn.Linear(d, width), nn.ReLU()]; d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, n_out))

    def forward(self, x): return self.net(x)


class GNN(nn.Module):
    """Directed message passing: separate weights for in-edges and out-edges; mean+max readout."""
    def __init__(self, layers, hidden, n_out, d_in=11):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.self_ = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.fwd = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.bwd = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x, src, dst, gid, n_graphs):
        h = torch.relu(self.inp(x)); n = h.shape[0]
        ones = torch.ones(len(src))
        deg_in = torch.zeros(n).index_add_(0, dst, ones).clamp(min=1)[:, None]
        deg_out = torch.zeros(n).index_add_(0, src, ones).clamp(min=1)[:, None]
        for s, f, b, ln in zip(self.self_, self.fwd, self.bwd, self.norm):
            m_in = torch.zeros_like(h).index_add_(0, dst, f(h)[src]) / deg_in
            m_out = torch.zeros_like(h).index_add_(0, src, b(h)[dst]) / deg_out
            h = ln(h + torch.relu(s(h) + m_in + m_out))
        cnt = torch.zeros(n_graphs).index_add_(0, gid, torch.ones(n)).clamp(min=1)[:, None]
        mean = torch.zeros(n_graphs, h.shape[1]).index_add_(0, gid, h) / cnt
        mx = torch.full((n_graphs, h.shape[1]), -1e9).index_reduce_(0, gid, h, "amax", include_self=True)
        return self.head(torch.cat([mean, mx], 1))


class GraphBank:
    """All device graphs flattened once; batches are gathered by index."""
    def __init__(self, D):
        self.x = [np.concatenate([np.eye(10)[t], v[:, None]], 1).astype(np.float32) for t, v in zip(D["types"], D["vals"])]
        self.e = D["edges"]

    def batch(self, idx):
        xs, src, dst, gid, off = [], [], [], [], 0
        for j, i in enumerate(idx):
            x = self.x[i]; xs.append(x); e = self.e[i]
            src.append(e[:, 0] + off); dst.append(e[:, 1] + off); gid.append(np.full(len(x), j)); off += len(x)
        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(src)).long(),
                torch.from_numpy(np.concatenate(dst)).long(), torch.from_numpy(np.concatenate(gid)).long(), len(idx))


def _forward(model, kind, X, bank, idx):
    return model(*bank.batch(idx)) if kind == "M4" else model(X[idx])


def train_net(kind, hp, D, bank, X, tr, va, seed, epochs=None, steps=None):
    """Masked MSE on standardized targets. With va: early stopping, returns (model, best_epoch, val_score).
    Without va: trains for `epochs` epochs or exactly `steps` optimizer steps."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Y = D["y"]; mu, sd = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0)
    Ys = torch.tensor(np.nan_to_num((Y - mu) / sd), dtype=torch.float32); M = torch.tensor(np.isfinite(Y), dtype=torch.float32)
    Xt = None
    if kind == "M3":
        Xtr, Xall = standardize(X[tr], X); Xt = torch.tensor(Xall, dtype=torch.float32)
        model = MLP(X.shape[1], hp["width"], hp["depth"], len(TARGETS))
    else:
        model = GNN(hp["layers"], hp["hidden"], len(TARGETS))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=hp["wd"])
    best, best_ep, best_state, bad, step = np.inf, 0, None, 0, 0
    n_ep = MAX_EPOCHS if va is not None else (epochs if steps is None else 10**9)
    for ep in range(1, n_ep + 1):
        model.train(); perm = rng.permutation(tr)
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            loss = (((_forward(model, kind, Xt, bank, idx) - Ys[idx]) ** 2) * M[idx]).sum() / M[idx].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if steps is not None and step >= steps: break
        if steps is not None and step >= steps: break
        if va is not None:
            P = predict_std(model, kind, Xt, bank, va)
            err = np.nanmean([np.nanmean(np.abs(P[:, t] - Ys[va, t].numpy())[M[va, t].numpy() > 0]) for t in range(len(TARGETS))])
            if err < best: best, best_ep, bad, best_state = err, ep, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
    if va is not None: model.load_state_dict(best_state)
    model.mu, model.sd, model.Xt = mu, sd, Xt
    return model, best_ep, best


@torch.no_grad()
def predict_std(model, kind, Xt, bank, idx):
    model.eval()
    return np.concatenate([_forward(model, kind, Xt, bank, idx[b:b + 2048]).numpy() for b in range(0, len(idx), 2048)])


def predict(model, kind, bank, idx):
    return predict_std(model, kind, model.Xt, bank, idx) * model.sd + model.mu


def ridge_fit_predict(X, Y, tr, te, alphas):
    Xtr, Xte = standardize(X[tr], X[te]); P = np.zeros((len(te), Y.shape[1]))
    for t in range(Y.shape[1]):
        ok = np.isfinite(Y[tr, t]); P[:, t] = Ridge(alpha=alphas[t]).fit(Xtr[ok], Y[tr][ok, t]).predict(Xte)
    return P


def ridge_select(X, Y, tr, va):
    best = []
    for t in range(Y.shape[1]):
        Xtr, Xva = standardize(X[tr], X[va]); ok, okv = np.isfinite(Y[tr, t]), np.isfinite(Y[va, t])
        errs = [np.mean(np.abs(Ridge(alpha=a).fit(Xtr[ok], Y[tr][ok, t]).predict(Xva[okv]) - Y[va][okv, t])) for a in RIDGE_ALPHAS]
        best.append(RIDGE_ALPHAS[int(np.argmin(errs))])
    return best


# ----------------------------------------------------------------------------- jobs
G = {}  # shared via fork


def inner_split(tr, seed=0):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(tr, groups=G["D"]["topo"][tr]))
    return tr[a], tr[b]


def job_fold(args):
    """Selection + final fit for one (model, split, fold). Returns predictions and chosen settings."""
    model, split, fold, tr, te, res = args
    path = res / "jobs" / f"{model}_{split}_{fold}.pkl"
    if path.exists(): return pickle.loads(path.read_bytes())
    torch.set_num_threads(1)
    D, bank = G["D"], G["bank"]; Y = D["y"]
    out = dict(model=model, split=split, fold=fold, te=te)
    if model == "M0":
        out["pred"] = np.tile(np.nanmedian(Y[tr], 0), (len(te), 1))
    elif model in ("M1", "M2"):
        X = G["X"][model]; itr, iva = inner_split(tr)
        out["alphas"] = ridge_select(X, Y, itr, iva)
        out["pred"] = ridge_fit_predict(X, Y, tr, te, out["alphas"])
    else:
        X = G["X"].get(model); grid = MLP_GRID if model == "M3" else GNN_GRID; itr, iva = inner_split(tr)
        sel = []
        for hp in grid:
            _, ep, sc = train_net(model, hp, D, bank, X, itr, iva, seed=0)
            sel.append(dict(hp=hp, epochs=ep, score=float(sc)))
        b = min(sel, key=lambda s: s["score"]); epochs = max(b["epochs"], 20)
        preds = [predict(train_net(model, b["hp"], D, bank, X, tr, None, seed=s, epochs=epochs)[0], model, bank, te) for s in SEEDS]
        out.update(selection=sel, hp=b["hp"], epochs=epochs, steps=epochs * int(np.ceil(len(tr) / BATCH)), pred=np.mean(preds, 0))
    path.write_bytes(pickle.dumps(out))
    return out


def job_curve(args):
    model, fold, n_topo, draw, tr, te, res, fitted = args
    path = res / "jobs" / f"curve_{model}_{fold}_{n_topo}_{draw}.pkl"
    if path.exists(): return pickle.loads(path.read_bytes())
    torch.set_num_threads(1)
    D, bank = G["D"], G["bank"]; Y = D["y"]
    topos = np.unique(D["topo"][tr])
    if n_topo is not None:
        pick = np.random.default_rng(1000 * fold + draw).choice(topos, size=n_topo, replace=False)
        sub = tr[np.isin(D["topo"][tr], pick)]
    else:
        sub = tr
    if model == "M0":
        pred = np.tile(np.nanmedian(Y[sub], 0), (len(te), 1))
    elif model == "M1":
        pred = ridge_fit_predict(G["X"]["M1"], Y, sub, te, fitted["alphas"])
    else:
        preds = [predict(train_net(model, fitted["hp"], D, bank, G["X"].get(model), sub, None, seed=s, steps=fitted["steps"])[0], model, bank, te)
                 for s in SEEDS]
        pred = np.mean(preds, 0)
    out = dict(model=model, fold=fold, n_topo=n_topo or len(topos), draw=draw, n_rows=len(sub), te=te, pred=pred)
    path.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE / "results"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stage", choices=("folds", "curve", "all"), default="all")
    c = ap.parse_args(); (c.out / "jobs").mkdir(parents=True, exist_ok=True)
    D = load(); G["D"] = D; G["bank"] = GraphBank(D)
    G["X"] = {m: features(D, m) for m in ("M1", "M2", "M3")}
    idx = np.arange(len(D["y"]))
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=20261130).split(idx, groups=D["topo"]))
    # seen topology: last circuit (by index) of each topology is test
    last = {t: i for i, t in enumerate(D["topo"])}
    seen_te = np.array(sorted(last.values())); seen_tr = np.setdiff1d(idx, seen_te)
    summ = dict(circuits=len(idx), topologies=int(len(set(D["topo"]))), bw_missing=int(np.isnan(D["y"][:, 2]).sum()),
                fold_test_topologies=[int(len(set(D["topo"][te]))) for _, te in folds])
    (c.out / "data_summary.json").write_text(json.dumps(summ, indent=1)); print(summ, flush=True)
    jobs = [(m, "unseen_topology", f, tr, te, c.out) for m in ("M0", "M1", "M2", "M3", "M4") for f, (tr, te) in enumerate(folds)]
    jobs += [(m, "seen_topology", 0, seen_tr, seen_te, c.out) for m in ("M0", "M1", "M2", "M3", "M4")]
    jobs.sort(key=lambda j: {"M4": 0, "M3": 1}.get(j[0], 2))  # long jobs first
    ctx = get_context("fork")
    with ctx.Pool(c.workers) as pool:
        fitted = pool.map(job_fold, jobs, chunksize=1)
    rows = []
    for o in fitted:
        for j, i in enumerate(o["te"]):
            r = dict(model=o["model"], split=o["split"], fold=o["fold"], circuit=int(i), topology=D["topo"][i])
            for t, name in enumerate(TARGETS): r[f"true_{name}"] = D["y"][i, t]; r[f"pred_{name}"] = o["pred"][j, t]
            rows.append(r)
    with (c.out / "predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sel = {f"{o['model']}_{o['split']}_{o['fold']}": {k: o[k] for k in ("alphas", "hp", "epochs", "steps", "selection") if k in o} for o in fitted}
    (c.out / "selection.json").write_text(json.dumps(sel, indent=1, default=str))
    print("folds done", flush=True)
    if c.stage == "folds": return
    fit = {(o["model"], o["fold"]): o for o in fitted if o["split"] == "unseen_topology"}
    cj = []
    for f, (tr, te) in enumerate(folds):
        for n in CURVE_N:
            for d in (range(3) if n is not None else range(1)):
                for m in ("M4", "M3", "M1", "M0"):
                    cj.append((m, f, n, d, tr, te, c.out, fit.get((m, f), {})))
    with ctx.Pool(c.workers) as pool:
        curve = pool.map(job_curve, cj, chunksize=1)
    crow = []
    for o in curve:
        for t, name in enumerate(TARGETS):
            per = collections.defaultdict(list)
            for j, i in enumerate(o["te"]):
                if np.isfinite(D["y"][i, t]): per[D["topo"][i]].append(abs(D["y"][i, t] - o["pred"][j, t]))
            crow.append(dict(model=o["model"], fold=o["fold"], n_topo=o["n_topo"], draw=o["draw"], n_rows=o["n_rows"], target=name,
                             macro_mae=float(np.mean([np.mean(v) for v in per.values()]))))
    with (c.out / "curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
    print("curve done", flush=True)


if __name__ == "__main__":
    main()
