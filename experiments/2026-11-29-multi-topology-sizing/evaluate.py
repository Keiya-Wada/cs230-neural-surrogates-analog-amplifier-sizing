#!/usr/bin/env python3
"""Nested leave-one-topology-out evaluation (PROTOCOL.md §3-§4, deviations D2, D4-D6).

Usage: evaluate.py --data audited.csv --sizings sizings.csv --upstream ext/upstream --out results/
"""
import argparse, csv, json, math, pickle, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROLES, counts, graph, parse_devices, sizing_summary  # noqa: E402

TARGETS = ("gain_dB", "log_ugbw", "pm_deg", "log_power")
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
MLP_GRID = [dict(width=w, depth=d, wd=wd) for w in (64, 128) for d in (2, 3) for wd in (1e-4, 1e-3)]
GNN_GRID = [dict(layers=l, hidden=h, wd=wd) for l in (2, 3) for h in (64, 128) for wd in (1e-4, 1e-3)]
MAX_EPOCHS, PATIENCE, BATCH, LR = 300, 30, 128, 1e-3
FINAL_SEEDS = (0, 1, 2)


# ----------------------------------------------------------------------------- data
def load(data_csv, sizings_csv, upstream):
    sizing = {(r["circuit"], int(r["sizing_id"])): json.loads(r["params"]) for r in csv.DictReader(open(sizings_csv))}
    rows = list(csv.DictReader(open(data_csv)))
    graphs, summ, cnt, bias = {}, {}, {}, {}
    for (circ, k), p in sizing.items():
        d = Path(upstream) / "simulation_files" / circ
        net, = d.glob("*HSPICE*")
        devs = parse_devices(net, p)
        graphs[(circ, k)] = graph(devs)
        summ[(circ, k)] = sizing_summary(devs)
        if circ not in cnt:
            cnt[circ] = counts(net)
    D = dict(circuit=[], sizing=[], cond=[], counts=[], summary=[], y=[], functional=[], gkey=[])
    for r in rows:
        if r["status"] != "dc_ac_ok":
            continue
        circ, k = r["circuit"], int(r["sizing_id"])
        gain, vout = float(r["gain_dB"]), float(r["output_DC_V"])
        func = abs(vout - 0.45) <= 0.100 and gain >= 20.0          # D2
        ug = float(r["ugbw_Hz"]) if r["ugbw_Hz"] else math.nan
        pm = float(r["phase_margin_deg"]) if r["phase_margin_deg"] else math.nan
        pw = float(r["supply_power_uW"])
        y = [gain, math.log10(ug) if ug > 0 else math.nan, pm, math.log10(pw) if pw > 0 else math.nan]
        D["circuit"].append(circ); D["sizing"].append(k); D["gkey"].append((circ, k))
        D["cond"].append([math.log10(float(r["load_pF"])), math.log10(float(r["bias_uA"]))])
        D["counts"].append(cnt[circ]); D["summary"].append(summ[(circ, k)])
        D["y"].append(y); D["functional"].append(func)
    for k in ("cond", "counts", "summary", "y"):
        D[k] = np.array(D[k], np.float64)
    D["circuit"] = np.array(D["circuit"]); D["sizing"] = np.array(D["sizing"])
    D["functional"] = np.array(D["functional"])
    D["graphs"] = graphs
    return D


def design_matrix(D, model):
    if model == "M1": return D["cond"]
    if model == "M2": return np.hstack([D["cond"], D["counts"]])
    if model == "M3": return np.hstack([D["cond"], D["counts"], D["summary"]])
    raise ValueError(model)


# ----------------------------------------------------------------------------- neural nets
class MLP(nn.Module):
    def __init__(self, n_in, n_out, width, depth):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]; d = width
        layers.append(nn.Linear(d, n_out))
        self.f = nn.Sequential(*layers)

    def forward(self, x, _g=None):
        return self.f(x)


class GNN(nn.Module):
    """Bipartite device/net message passing with one weight matrix per terminal role."""
    def __init__(self, n_cond, n_out, layers, hidden):
        super().__init__()
        H, R = hidden, len(ROLES)
        self.H, self.R = H, R
        self.dev_in = nn.Linear(7, H); self.net_in = nn.Linear(7, H)
        self.d2n = nn.ModuleList(nn.Linear(H, H * R) for _ in range(layers))
        self.n2d = nn.ModuleList(nn.Linear(H, H * R) for _ in range(layers))
        self.n_self = nn.ModuleList(nn.Linear(H, H) for _ in range(layers))
        self.d_self = nn.ModuleList(nn.Linear(H, H) for _ in range(layers))
        self.n_norm = nn.ModuleList(nn.LayerNorm(H) for _ in range(layers))
        self.d_norm = nn.ModuleList(nn.LayerNorm(H) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(6 * H + n_cond, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, n_out))

    def forward(self, cond, g):
        dx, nx, ei, dev_batch, net_batch, ports, n_graphs = g
        hd, hn = torch.relu(self.dev_in(dx)), torch.relu(self.net_in(nx))
        src, dst, role = ei[:, 0], ei[:, 1], ei[:, 2]
        dv = hd.device
        deg_n = torch.zeros(len(hn), device=dv).index_add_(0, dst, torch.ones(len(dst), device=dv)).clamp(min=1)[:, None]
        deg_d = torch.zeros(len(hd), device=dv).index_add_(0, src, torch.ones(len(src), device=dv)).clamp(min=1)[:, None]
        for l in range(len(self.d2n)):
            m = self.d2n[l](hd).view(-1, self.R, self.H)[src, role]
            agg = torch.zeros_like(hn).index_add_(0, dst, m) / deg_n
            hn = hn + torch.relu(self.n_norm[l](self.n_self[l](hn) + agg))
            m = self.n2d[l](hn).view(-1, self.R, self.H)[dst, role]
            agg = torch.zeros_like(hd).index_add_(0, src, m) / deg_d
            hd = hd + torch.relu(self.d_norm[l](self.d_self[l](hd) + agg))
        cnt_d = torch.zeros(n_graphs, device=dv).index_add_(0, dev_batch, torch.ones(len(hd), device=dv)).clamp(min=1)[:, None]
        cnt_n = torch.zeros(n_graphs, device=dv).index_add_(0, net_batch, torch.ones(len(hn), device=dv)).clamp(min=1)[:, None]
        mean_d = torch.zeros(n_graphs, self.H, device=dv).index_add_(0, dev_batch, hd) / cnt_d
        mean_n = torch.zeros(n_graphs, self.H, device=dv).index_add_(0, net_batch, hn) / cnt_n
        max_d = torch.full((n_graphs, self.H), -1e9, device=dv).index_reduce_(0, dev_batch, hd, "amax")
        port_h = hn[ports].view(n_graphs, -1)          # vout, vinp, ib
        return self.head(torch.cat([mean_d, max_d, mean_n, port_h, cond], 1))


class GraphBank:
    """Pre-tensorized graphs; batches rows that may share a graph."""
    def __init__(self, graphs, keys, dev_mu, dev_sd):
        dxs, nxs, eis, ports = [], [], [], []
        for k in keys:
            dx, nx, ei = graphs[k]
            dx = dx.copy(); dx[:, 4:] = (dx[:, 4:] - dev_mu) / dev_sd
            dxs.append(dx); nxs.append(nx); eis.append(ei)
            # port one-hot columns in graph(): 4 = vout, 3 = vinp, 5 = ib
            ports.append([int(np.argmax(nx[:, c])) if nx[:, c].any() else 0 for c in (4, 3, 5)])
        self.dx, self.nx, self.ei = np.concatenate(dxs), np.concatenate(nxs), np.concatenate(eis)
        self.ports = np.array(ports)
        self.nd, self.nn, self.ne = (np.array([len(a) for a in x]) for x in (dxs, nxs, eis))
        self.od, self.on, self.oe = (np.concatenate([[0], np.cumsum(c)[:-1]]) for c in (self.nd, self.nn, self.ne))

    @staticmethod
    def _ranges(starts, counts):
        """Concatenated aranges [starts[i], starts[i]+counts[i]) and the batch position of each element."""
        pos = np.repeat(np.arange(len(counts)), counts)
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        return np.repeat(starts, counts) + np.arange(counts.sum()) - np.repeat(first, counts), pos, first

    def batch(self, idx):
        idx = np.asarray(idx)
        di, db, dfirst = self._ranges(self.od[idx], self.nd[idx])
        ni, nb, nfirst = self._ranges(self.on[idx], self.nn[idx])
        ei, eb, _ = self._ranges(self.oe[idx], self.ne[idx])
        e = self.ei[ei].copy()
        e[:, 0] += dfirst[eb]; e[:, 1] += nfirst[eb]
        ports = (self.ports[idx] + nfirst[:, None]).reshape(-1)
        t = torch.from_numpy
        return (t(self.dx[di]), t(self.nx[ni]), t(e), t(db), t(nb), t(ports), len(idx))


def _loss(out, y, mask, task):
    if task == "cls":
        return nn.functional.binary_cross_entropy_with_logits(out[:, 0], y[:, 0])
    return ((out - y) ** 2 * mask).sum() / mask.sum().clamp(min=1)


def train_net(kind, hp, Xtr, Ytr, Mtr, gtr, Xva=None, Yva=None, Mva=None, gva=None, task="reg",
              seed=0, epochs=MAX_EPOCHS, bank=None):
    """Returns (model, best_epoch). Early stops on validation if given; else trains `epochs`."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_out = 1 if task == "cls" else len(TARGETS)
    if kind == "M3":
        net = MLP(Xtr.shape[1], n_out, hp["width"], hp["depth"])
    else:
        net = GNN(Xtr.shape[1], n_out, hp["layers"], hp["hidden"])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=hp["wd"])
    Xtr_t, Ytr_t, Mtr_t = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Ytr, Mtr))
    best, best_ep, best_state, bad = math.inf, 0, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            g = bank.batch(gtr[b]) if kind == "M4" else None
            loss = _loss(net(Xtr_t[b], g), Ytr_t[b], Mtr_t[b], task)
            opt.zero_grad(); loss.backward(); opt.step()
        if Xva is not None:
            v = float(_loss(predict(net, kind, Xva, gva, bank), torch.tensor(Yva, dtype=torch.float32),
                            torch.tensor(Mva, dtype=torch.float32), task))
            if v < best - 1e-6:
                best, best_ep, bad = v, ep, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE: break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, (best_ep if Xva is not None else epochs)


@torch.no_grad()
def predict(net, kind, X, gidx, bank):
    net.eval()
    X = torch.tensor(X, dtype=torch.float32)
    outs = []
    for s in range(0, len(X), 512):
        g = bank.batch(gidx[s:s + 512]) if kind == "M4" else None
        outs.append(net(X[s:s + 512], g))
    return torch.cat(outs)


# ----------------------------------------------------------------------------- one fold
def standardize(train, *others):
    mu, sd = np.nanmean(train, 0), np.nanstd(train, 0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return [(a - mu) / sd for a in (train,) + others], mu, sd


def macro_mae(err, groups):
    """err: (n, T) abs errors with nan for missing. Mean within topology, then mean over topologies."""
    out = []
    for t in range(err.shape[1]):
        per = [np.nanmean(err[groups == g, t]) for g in np.unique(groups) if np.isfinite(err[groups == g, t]).any()]
        out.append(np.mean(per))
    return np.array(out)


def fit_predict(model, task, D, rows_tr, rows_te, hp, seeds, epochs=None, val=None):
    """Fit on rows_tr, predict rows_te. Returns predictions in target units (reg) or probability (cls),
    and best epoch when `val` (row indices for early stopping) is supplied."""
    Y = D["y"] if task == "reg" else D["functional"][:, None].astype(float)
    if model == "M0":
        if task == "reg":
            return np.tile(np.nanmedian(Y[rows_tr], 0), (len(rows_te), 1)), None
        return np.full((len(rows_te), 1), float(np.mean(Y[rows_tr]) >= 0.5)), None
    Xall = D["cond"] if model == "M4" else design_matrix(D, model)
    (Xtr, Xte), _, _ = standardize(Xall[rows_tr], Xall[rows_te])
    if model in ("M1", "M2"):
        if task == "reg":
            P = np.zeros((len(rows_te), len(TARGETS)))
            for t in range(len(TARGETS)):
                ok = np.isfinite(Y[rows_tr, t])
                P[:, t] = Ridge(alpha=hp["alpha"][t]).fit(Xtr[ok], Y[rows_tr][ok, t]).predict(Xte)
            return P, None
        y = Y[rows_tr, 0]
        if y.min() == y.max():
            return np.full((len(rows_te), 1), y[0]), None
        return LogisticRegression(C=1.0 / hp["alpha"], max_iter=2000).fit(Xtr, y).predict_proba(Xte)[:, 1:], None
    # neural
    if task == "reg":
        (Ytr, Yte), ymu, ysd = standardize(Y[rows_tr], Y[rows_te])
        Mtr, Mte = np.isfinite(Ytr).astype(float), np.isfinite(Yte).astype(float)
        Ytr, Yte = np.nan_to_num(Ytr), np.nan_to_num(Yte)
    else:
        Ytr, Yte = Y[rows_tr], Y[rows_te]; Mtr, Mte = np.ones_like(Ytr), np.ones_like(Yte)
    bank = gtr = gte = None
    if model == "M4":
        keys = sorted({D["gkey"][i] for i in np.concatenate([rows_tr, rows_te])})
        kidx = {k: j for j, k in enumerate(keys)}
        trk = sorted({D["gkey"][i] for i in rows_tr})
        devf = np.concatenate([D["graphs"][k][0][:, 4:] for k in trk])
        bank = GraphBank(D["graphs"], keys, devf.mean(0), devf.std(0) + 1e-6)
        gtr = np.array([kidx[D["gkey"][i]] for i in rows_tr]); gte = np.array([kidx[D["gkey"][i]] for i in rows_te])
    preds, eps = [], []
    for s in seeds:
        if val is not None:   # early stopping on the inner-validation rows (= rows_te)
            net, ep = train_net(model, hp, Xtr, Ytr, Mtr, gtr, Xte, Yte, Mte, gte, task, s, bank=bank)
        else:
            net, ep = train_net(model, hp, Xtr, Ytr, Mtr, gtr, task=task, seed=s, epochs=epochs, bank=bank)
        out = predict(net, model, Xte, gte, bank).numpy()
        preds.append(out); eps.append(ep)
    P = np.mean(preds, 0)
    P = P * ysd + ymu if task == "reg" else 1 / (1 + np.exp(-P))
    return P, int(np.median(eps))


def score(task, D, rows, P):
    if task == "reg":
        err = np.abs(D["y"][rows] - P)
        return macro_mae(err, D["circuit"][rows])
    y = D["functional"][rows].astype(float); p = np.clip(P[:, 0], 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.array([np.mean([ll[D["circuit"][rows] == g].mean() for g in np.unique(D["circuit"][rows])])])


def grid(model):
    if model == "M0": return [{}]
    if model in ("M1", "M2"): return [dict(alpha=a) for a in RIDGE_ALPHAS]
    return MLP_GRID if model == "M3" else GNN_GRID


def cached_job(args):
    """Run one outer-fold job, caching its result so an interrupted run can resume."""
    path, job = args
    if path.exists():
        return pickle.loads(path.read_bytes())
    r = select_and_fit(job)
    tmp = path.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(r)); tmp.replace(path)
    print(f"done {path.name} {r['seconds']:.0f}s", flush=True)
    return r


def select_and_fit(args):
    """One outer fold: inner grouped 5-fold selection, then refit on all outer-train rows."""
    model, task, D, rows_tr, rows_te, inner_groups = args
    torch.set_num_threads(1)
    t0 = time.monotonic()
    folds = list(GroupKFold(5).split(rows_tr, groups=inner_groups))
    # target std on outer-train for standardized selection score
    ysd = np.nanstd(D["y"][rows_tr], 0) if task == "reg" else np.ones(1)
    log = []
    if model in ("M1", "M2") and task == "reg":
        # ridge: choose alpha per target independently
        per_t = np.zeros((len(RIDGE_ALPHAS), len(TARGETS)))
        for ai, a in enumerate(RIDGE_ALPHAS):
            s = np.mean([score(task, D, rows_tr[va], fit_predict(model, task, D, rows_tr[tr], rows_tr[va],
                         dict(alpha=[a] * 4), None)[0]) for tr, va in folds], 0)
            per_t[ai] = s; log.append(dict(alpha=a, inner=list(s)))
        best = dict(alpha=[RIDGE_ALPHAS[i] for i in per_t.argmin(0)])
        P, _ = fit_predict(model, task, D, rows_tr, rows_te, best, None)
        return dict(hp=best, inner=log, P=P, seconds=time.monotonic() - t0)
    best, best_s, best_ep = None, math.inf, None
    for hp in grid(model):
        scores, eps = [], []
        for tr, va in folds:
            P, ep = fit_predict(model, task, D, rows_tr[tr], rows_tr[va], hp, (0,), val=True)
            scores.append(score(task, D, rows_tr[va], P) / ysd); eps.append(ep or 0)
        s = float(np.mean(scores))
        log.append(dict(hp=hp, inner=s, epochs=eps))
        if s < best_s:
            best, best_s, best_ep = hp, s, max(20, int(np.median(eps)))
    seeds = FINAL_SEEDS if model in ("M3", "M4") else None
    P, _ = fit_predict(model, task, D, rows_tr, rows_te, best, seeds, epochs=best_ep)
    return dict(hp=best, epochs=best_ep, inner=log, P=P, seconds=time.monotonic() - t0)


# ----------------------------------------------------------------------------- driver
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True); a.add_argument("--sizings", required=True)
    a.add_argument("--upstream", required=True); a.add_argument("--out", type=Path, required=True)
    a.add_argument("--models", default="M0,M1,M2,M3,M4"); a.add_argument("--tasks", default="reg,cls")
    a.add_argument("--splits", default="unseen_topology,seen_topology")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--max-outer", type=int, default=None, help="smoke test only")
    c = a.parse_args(); c.out.mkdir(parents=True, exist_ok=True)
    D = load(c.data, c.sizings, c.upstream)
    topo = sorted(set(D["circuit"]))
    jobs, meta = [], []
    for task in c.tasks.split(","):
        rows_all = np.where(D["functional"])[0] if task == "reg" else np.arange(len(D["circuit"]))
        for split in c.splits.split(","):
            if split == "unseen_topology":
                outer = [(rows_all[D["circuit"][rows_all] != t], rows_all[D["circuit"][rows_all] == t], t) for t in topo]
                inner_key = lambda r: D["circuit"][r]
            else:
                outer = [(rows_all[D["sizing"][rows_all] <= 48], rows_all[D["sizing"][rows_all] >= 49], "sizings_49_64")]
                inner_key = lambda r: np.array([f"{x}|{y}" for x, y in zip(D["circuit"][r], D["sizing"][r])])
            for tr, te, name in outer[: c.max_outer]:
                for m in c.models.split(","):
                    jobs.append((m, task, D, tr, te, inner_key(tr)))
                    meta.append(dict(model=m, task=task, split=split, fold=name, rows_te=te))
    cache = c.out / "jobs"; cache.mkdir(exist_ok=True)
    paths = [cache / f"{m['model']}_{m['task']}_{m['split']}_{m['fold']}.pkl" for m in meta]
    # longest jobs first
    order = sorted(range(len(jobs)), key=lambda i: -{"M4": 4, "M3": 3}.get(jobs[i][0], 0))
    t0 = time.monotonic()
    with get_context("fork").Pool(c.workers) as pool:
        res = dict(zip(order, pool.map(cached_job, [(paths[i], jobs[i]) for i in order], chunksize=1)))
    print(f"{len(jobs)} jobs in {time.monotonic()-t0:.0f}s")
    pred_rows, fold_rows = [], []
    for i, m in enumerate(meta):
        r, te = res[i], m["rows_te"]
        fold_rows.append(dict(model=m["model"], task=m["task"], split=m["split"], fold=m["fold"], hp=json.dumps(r["hp"]),
                              epochs=r.get("epochs"), seconds=round(r["seconds"], 1), inner=json.dumps(r["inner"])))
        for j, row in enumerate(te):
            base = dict(model=m["model"], task=m["task"], split=m["split"], fold=m["fold"],
                        circuit=D["circuit"][row], sizing_id=int(D["sizing"][row]), load_log10_pF=D["cond"][row, 0])
            if m["task"] == "reg":
                for t, name in enumerate(TARGETS):
                    base[f"true_{name}"] = D["y"][row, t]; base[f"pred_{name}"] = r["P"][j, t]
            else:
                base["true_functional"] = int(D["functional"][row]); base["p_functional"] = r["P"][j, 0]
            pred_rows.append(base)
    for name, rows in (("predictions.csv", pred_rows), ("folds.csv", fold_rows)):
        for task in ("reg", "cls"):
            sub = [r for r in rows if r["task"] == task]
            if sub:
                with (c.out / f"{task}_{name}").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(sub[0])); w.writeheader(); w.writerows(sub)
    data_summary = dict(rows=int(len(D["circuit"])), functional=int(D["functional"].sum()),
                        per_topology={t: dict(rows=int((D["circuit"] == t).sum()),
                                              functional=int(D["functional"][D["circuit"] == t].sum()),
                                              ugbw_pm_reportable=int(np.isfinite(D["y"][(D["circuit"] == t) & D["functional"], 1]).sum()))
                                      for t in topo})
    (c.out / "data_summary.json").write_text(json.dumps(data_summary, indent=1))


if __name__ == "__main__":
    main()
