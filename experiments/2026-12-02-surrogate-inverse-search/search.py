"""Surrogate inverse design vs SPICE-only search (task #2). See PROTOCOL.md (written before any run).

Arms: random, cem (baseline code, unchanged), inverse_pretrained, inverse_scratch.
Reuses the baseline's evaluator, design space, violation/passes and optimizers unchanged.

Usage (repo root):
  OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES PYTHONPATH=data/generator/src:data/generator/validator \
    <venv>/bin/python experiments/2026-12-02-surrogate-inverse-search/search.py OUT_DIR [--arms ...] [--targets ...] [--seeds ...]
Run from data/generator is not required: the config path is absolute and .env is found by the config loader.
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
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "experiments/2026-11-12-spice-baseline"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT / "code/circuit_torch"))
from optimize import CEM, OPTIMIZERS as BASE_OPT, RandomSearch, Space, passes, violation  # noqa: E402
from spice_eval import ALL_VARS, SpiceEvaluator  # noqa: E402
from circuit_torch.models import build_model  # noqa: E402

CONFIG = ROOT / "data/generator/config/nmcnr_v2_5000.yaml"
REG_PT = ROOT / "experiments/2026-11-08-regressor-baseline-v2-5000/baseline/final.pt"
CLF_PT = ROOT / "experiments/2026-11-08-classifier-hidden-width/baseline/final.pt"
TARGETS_10PF = ["L0_relaxed10", "L1", "L2", "L3", "L4_balanced", "fast", "high_gain"]
ARMS = ["random", "cem", "inverse_pretrained", "inverse_scratch", "bo"]  # "bo": amendment A1
LN10 = math.log(10.0)
DT = torch.float64

# Fixed in PROTOCOL.md
N_STARTS, INV_STEPS, INV_LR = 512, 150, 0.05
MIN_DIST = 0.03
FT_STEPS, FT_LR, ANCHOR = 200, 1e-3, 1e-3
SC_STEPS, SC_LR, SC_WD = 1000, 3e-3, 1e-4
M_GAIN, M_UGBW, M_PM, M_POW = 0.6, 1.045, 2.0, 0.994
SLACK_W, Q_MIN, Q_W = 0.02, 0.6, 5.0


# ---------------------------------------------------------------- surrogate
class Surrogate:
    """Regressor + OP classifier as differentiable functions of u in [0,1]^10."""

    def __init__(self, space: Space, pretrained: bool, seed: int):
        self.lo = torch.tensor(space.lo, dtype=DT)
        self.hi = torch.tensor(space.hi, dtype=DT)
        self.pretrained = pretrained
        if pretrained:
            r = torch.load(REG_PT, map_location="cpu", weights_only=False)
            c = torch.load(CLF_PT, map_location="cpu", weights_only=False)
            assert r["config"]["features"] == ALL_VARS and c["config"]["features"] == ALL_VARS[:7]
            self.reg = build_model("regressor", r["config"]["model"], 10, 4)
            self.reg.load_state_dict(r["model_state_dict"])
            self.clf = build_model("classifier", c["config"]["model"], 7, 1)
            self.clf.load_state_dict(c["model_state_dict"])
            pr, pc = r["preprocessing"], c["preprocessing"]
            self.rx_m, self.rx_s = torch.tensor(pr["x_mean"], dtype=DT), torch.tensor(pr["x_scale"], dtype=DT)
            self.ry_m, self.ry_s = torch.tensor(pr["y_mean"], dtype=DT), torch.tensor(pr["y_scale"], dtype=DT)
            self.cx_m, self.cx_s = torch.tensor(pc["x_mean"], dtype=DT), torch.tensor(pc["x_scale"], dtype=DT)
            # targets: gain dB, log10 ugbw Hz, pm deg, log10 power uW (checkpoint target spec)
            logs = [t.get("log10", False) for t in r["config"]["targets"]]
            assert logs == [False, True, False, True], logs
            self.pow_scale = r["config"]["targets"][3]["scale"]
            self.reg0 = [p.detach().clone() for p in self.reg.parameters()]
            self.clf0 = [p.detach().clone() for p in self.clf.parameters()]
            self.clf_ready = True
        else:
            self.seed = seed
            self.reg = self.clf = None
            self.clf_ready = False
            self.pow_scale = 1e6

    # inputs
    def _log10raw(self, u):
        return (self.lo + u * (self.hi - self.lo)) / LN10

    def predict(self, u):
        """u (n,10) tensor -> (gain_db, log10 ugbw, pm, log10 power_uW, q)."""
        if self.pretrained:
            y = self.reg((self._log10raw(u) - self.rx_m) / self.rx_s) * self.ry_s + self.ry_m
            q = torch.sigmoid(self.clf((self._log10raw(u)[:, :7] - self.cx_m) / self.cx_s).squeeze(-1))
        else:
            y = self.reg(u) * self.ry_s + self.ry_m
            q = torch.sigmoid(self.clf(u[:, :7]).squeeze(-1)) if self.clf_ready else torch.ones(len(u), dtype=DT)
        return y[:, 0], y[:, 1], y[:, 2], y[:, 3], q

    # training data from this run's evaluations
    @staticmethod
    def _rows(hist):
        u_all = np.array([h[0] for h in hist])
        recs = [h[1] for h in hist]
        dc = np.array([r["dc_converged"] and r["op_valid"] is not None and not r["error"] for r in recs])
        opv = np.array([r["op_valid"] is True for r in recs], float)
        el = [i for i, r in enumerate(recs) if r["regression_eligible"]
              and all(isinstance(r["metrics"][k], (int, float)) for k in r["metrics"]) and r["metrics"]["ugbw_hz"] > 0]
        return u_all, dc, opv, el, recs

    def _targets(self, recs, el):
        m = [recs[i]["metrics"] for i in el]
        return torch.tensor([[x["gain_db"], math.log10(x["ugbw_hz"]), x["phase_margin_deg"],
                              math.log10(x["power_w"] * self.pow_scale)] for x in m], dtype=DT)

    def update(self, hist) -> bool:
        """Fine-tune (pretrained) or retrain from scratch. Returns False if the scratch model is not usable yet."""
        u_all, dc, opv, el, recs = self._rows(hist)
        U = torch.tensor(u_all, dtype=DT)
        if self.pretrained:
            if el:
                Y = (self._targets(recs, el) - self.ry_m) / self.ry_s
                X = (self._log10raw(U[el]) - self.rx_m) / self.rx_s
                self._fit(self.reg, lambda: ((self.reg(X) - Y) ** 2).mean(), FT_STEPS, FT_LR, 0.0, self.reg0)
            if dc.any():
                Xc = (self._log10raw(U[dc])[:, :7] - self.cx_m) / self.cx_s
                L = torch.tensor(opv[dc], dtype=DT)
                bce = torch.nn.functional.binary_cross_entropy_with_logits
                self._fit(self.clf, lambda: bce(self.clf(Xc).squeeze(-1), L), FT_STEPS, FT_LR, 0.0, self.clf0)
            return True
        if len(el) < 4:
            return False
        Yraw = self._targets(recs, el)
        self.ry_m, self.ry_s = Yraw.mean(0), Yraw.std(0).clamp_min(1e-6)
        Y = (Yraw - self.ry_m) / self.ry_s
        g = torch.Generator().manual_seed(self.seed)
        self.reg = build_model("regressor", {"hidden": [64, 64], "activation": "tanh", "dtype": "float64"}, 10, 4)
        _glorot(self.reg, g)
        self._fit(self.reg, lambda: ((self.reg(U[el]) - Y) ** 2).mean(), SC_STEPS, SC_LR, SC_WD, None)
        labels = opv[dc]
        if dc.any() and 0 < labels.sum() < len(labels):
            self.clf = build_model("classifier", {"hidden": [128, 128], "activation": "relu", "dtype": "float64"}, 7, 1)
            _glorot(self.clf, g)
            Xc, L = U[dc][:, :7], torch.tensor(labels, dtype=DT)
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            self._fit(self.clf, lambda: bce(self.clf(Xc).squeeze(-1), L), SC_STEPS, SC_LR, SC_WD, None)
            self.clf_ready = True
        else:
            self.clf_ready = False   # all OP-valid so far -> q = 1
        return True

    @staticmethod
    def _fit(model, loss_fn, steps, lr, wd, anchor):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = loss_fn()
            if anchor is not None:
                loss = loss + ANCHOR * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), anchor))
            loss.backward()
            opt.step()
        model.eval()


def _glorot(model, g):
    with torch.no_grad():
        for layer in model.linears:
            fo, fi = layer.weight.shape
            b = math.sqrt(6.0 / (fi + fo))
            layer.weight.uniform_(-b, b, generator=g)
            layer.bias.uniform_(-b, b, generator=g)


def surrogate_objective(s: Surrogate, u, t):
    g, lb, p, lw, q = s.predict(u)
    terms = torch.stack([
        ((t["gain_db_min"] + M_GAIN) - g) / 10.0,
        math.log10(M_UGBW * t["ugbw_hz_min"]) - lb,
        ((t["pm_deg_min"] + M_PM) - p) / 30.0,
        10 ** lw / (M_POW * t["power_uw_max"]) - 1.0,
    ], 1)
    viol = terms.clamp_min(0).sum(1)
    slack = (-terms).clamp(0, 1).sum(1)
    return viol - SLACK_W * slack + Q_W * (Q_MIN - q).clamp_min(0)


class InverseSearch:
    """ask/tell like the baseline optimizers; tell() receives the full records."""

    def __init__(self, rng, space, target, pretrained, seed):
        self.rng, self.t = rng, target
        torch.manual_seed(seed)
        self.s = Surrogate(space, pretrained, seed)
        self.hist: list[tuple[np.ndarray, dict]] = []
        self.ready = pretrained
        self.surrogate_s = 0.0

    def ask(self, n):
        t0 = time.perf_counter()
        if not self.ready:
            out = self.rng.random((n, 10))
        else:
            u0 = np.clip(self.rng.random((N_STARTS, 10)), 1e-4, 1 - 1e-4)
            z = torch.tensor(np.log(u0 / (1 - u0)), dtype=DT, requires_grad=True)
            opt = torch.optim.Adam([z], lr=INV_LR)
            for _ in range(INV_STEPS):
                opt.zero_grad()
                surrogate_objective(self.s, torch.sigmoid(z), self.t).sum().backward()
                opt.step()
            with torch.no_grad():
                u = torch.sigmoid(z)
                f = surrogate_objective(self.s, u, self.t).numpy()
            u = u.numpy()
            prev = np.array([h[0] for h in self.hist]) if self.hist else np.zeros((0, 10))
            kept = []
            for i in np.argsort(f, kind="stable"):
                ref = np.vstack([prev] + [u[kept]]) if kept else prev
                if len(ref) == 0 or np.abs(ref - u[i]).max(1).min() >= MIN_DIST:
                    kept.append(i)
                if len(kept) == n:
                    break
            out = u[kept]
            if len(out) < n:
                out = np.vstack([out, self.rng.random((n - len(out), 10))])
        self.surrogate_s += time.perf_counter() - t0
        return out

    def tell_records(self, u, recs):
        t0 = time.perf_counter()
        self.hist += list(zip(u, recs))
        self.ready = self.s.update(self.hist)
        self.surrogate_s += time.perf_counter() - t0


class BOSearch(InverseSearch):
    """Amendment A1: cold-start constrained batch BO (BoTorch). Same ask/tell_records interface."""

    def __init__(self, rng, space, target, seed):
        from torch.quasirandom import SobolEngine
        self.rng, self.t = rng, target
        torch.manual_seed(seed)
        self.sobol = SobolEngine(10, scramble=True, seed=seed)
        self.hist = []
        self.surrogate_s = 0.0
        self.models = None

    def tell_records(self, u, recs):
        t0 = time.perf_counter()
        self.hist += list(zip(u, recs))
        self.models = self._fit()
        self.surrogate_s += time.perf_counter() - t0

    def _fit(self):
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import ModelListGP, SingleTaskGP
        from gpytorch.mlls import SumMarginalLogLikelihood
        u_all, dc, opv, el, recs = Surrogate._rows(self.hist)
        valid = np.zeros(len(recs)); valid[el] = 1.0
        if len(el) < 4 or valid.min() == valid.max():
            return None
        U = torch.tensor(u_all, dtype=DT)
        m = [recs[i]["metrics"] for i in el]
        Y = torch.tensor([[x["gain_db"], math.log10(x["ugbw_hz"]), x["phase_margin_deg"],
                           math.log10(x["power_w"] * 1e6)] for x in m], dtype=DT)
        gps = [SingleTaskGP(U[el], Y[:, j:j + 1]) for j in range(4)]
        gps.append(SingleTaskGP(U, torch.tensor(valid, dtype=DT).unsqueeze(-1)))
        model = ModelListGP(*gps)
        try:
            fit_gpytorch_mll(SumMarginalLogLikelihood(model.likelihood, model))
        except Exception as exc:  # noqa: BLE001 - record and fall back to Sobol for this batch
            print("GP fit failed:", type(exc).__name__, exc, flush=True)
            return None
        return model

    def ask(self, n):
        t0 = time.perf_counter()
        if self.models is None:
            out = self.sobol.draw(n).to(DT).numpy()
        else:
            from botorch.acquisition.logei import qLogNoisyExpectedImprovement
            from botorch.acquisition.objective import GenericMCObjective
            from botorch.optim import optimize_acqf
            t = self.t

            def obj(Z, X=None):
                g, lb, p, lw = Z[..., 0], Z[..., 1], Z[..., 2], Z[..., 3]
                v = (((t["gain_db_min"] - g) / 10.0).clamp_min(0) + (math.log10(t["ugbw_hz_min"]) - lb).clamp_min(0)
                     + ((t["pm_deg_min"] - p) / 30.0).clamp_min(0) + (10 ** lw / t["power_uw_max"] - 1.0).clamp_min(0))
                return -v

            X_base = torch.tensor(np.array([h[0] for h in self.hist]), dtype=DT)
            acq = qLogNoisyExpectedImprovement(self.models, X_baseline=X_base, objective=GenericMCObjective(obj),
                                               constraints=[lambda Z: 0.5 - Z[..., 4]], prune_baseline=True)
            bounds = torch.stack([torch.zeros(10, dtype=DT), torch.ones(10, dtype=DT)])
            cand, _ = optimize_acqf(acq, bounds=bounds, q=n, num_restarts=4, raw_samples=256, sequential=True,
                                    options={"maxiter": 75})
            out = cand.detach().numpy()
        self.surrogate_s += time.perf_counter() - t0
        return out


# ---------------------------------------------------------------- driver
def run_one(ev, space, target, arm, seed, budget, batch, workers, tidx):
    if arm in BASE_OPT:   # identical RNG stream to the baseline
        rng = np.random.default_rng([20261112, tidx, list(BASE_OPT).index(arm), seed])
        opt = BASE_OPT[arm](rng, len(ALL_VARS), None)
    elif arm == "bo":
        rng = np.random.default_rng([20261202, tidx, ARMS.index(arm), seed])
        opt = BOSearch(rng, space, target, 1000 * tidx + seed)
    else:
        rng = np.random.default_rng([20261202, tidx, ARMS.index(arm), seed])
        opt = InverseSearch(rng, space, target, arm == "inverse_pretrained", 1000 * tidx + seed)
    t0 = time.perf_counter()
    used, first, best, best_rec = 0, None, math.inf, None
    n_ac = n_opv = n_el = 0
    spice_s = 0.0
    while used < budget and first is None:
        n = min(batch, budget - used)
        u = opt.ask(n)
        xs = [space.decode(r) for r in u]
        ids = [f"{target['id']}_{arm}_s{seed}_{used + i:04d}" for i in range(n)]
        metas = [{"target": target["id"], "optimizer": arm, "seed": seed, "run_index": used + i} for i in range(n)]
        ts = time.perf_counter()
        recs = ev.evaluate_batch(xs, ids, metas, workers=workers)
        spice_s += time.perf_counter() - ts
        f = np.array([violation(r, target) for r in recs])
        for i, r in enumerate(recs):
            n_ac += int(r["ac_run"]); n_opv += int(r["op_valid"] is True); n_el += int(r["regression_eligible"])
            if f[i] < best:
                best, best_rec = float(f[i]), r
            if first is None and passes(r, target):
                first = used + i + 1
        used += n
        if first is None and used < budget:
            if isinstance(opt, InverseSearch):
                opt.tell_records(u, recs)
            else:
                opt.tell(u, f)
    return {"target": target["id"], "optimizer": arm, "seed": seed, "budget": budget,
            "success": first is not None, "evals_to_first_success": first, "charged_evaluations": used,
            "dc_jobs": used, "ac_jobs": n_ac, "op_valid": n_opv, "regression_eligible": n_el,
            "best_violation": best, "best_eval_id": best_rec["eval_id"] if best_rec else None,
            "best_inputs": best_rec["inputs"] if best_rec else None,
            "best_metrics": best_rec["metrics"] if best_rec else None,
            "wall_s": round(time.perf_counter() - t0, 2), "spice_s": round(spice_s, 2),
            "surrogate_s": round(getattr(opt, "surrogate_s", 0.0), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--arms", default=",".join(ARMS[:4]))
    ap.add_argument("--targets", default=",".join(TARGETS_10PF))
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(2)

    proto_raw = (BASE / "protocol.json").read_bytes()
    proto = json.loads(proto_raw)
    my_proto = (HERE / "PROTOCOL.md").read_bytes()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    space = Space(proto)
    all_ids = [t["id"] for t in proto["targets"]["list"]]
    tmap = {t["id"]: t for t in proto["targets"]["list"]}
    done = set()
    runs_path = out / "runs.jsonl"
    if runs_path.exists():   # resume: skip completed (target, arm, seed)
        for l in runs_path.open():
            r = json.loads(l)
            done.add((r["target"], r["optimizer"], r["seed"]))
    ev = SpiceEvaluator(CONFIG, out / "cl10pF")
    print("evaluator ready:", ev.preflight["ngspice_version"], flush=True)
    meta = {"baseline_protocol_sha256": hashlib.sha256(proto_raw).hexdigest(),
            "protocol_md_sha256": hashlib.sha256(my_proto).hexdigest(),
            "regressor_sha256": hashlib.sha256(REG_PT.read_bytes()).hexdigest(),
            "classifier_sha256": hashlib.sha256(CLF_PT.read_bytes()).hexdigest(),
            "ngspice": ev.preflight["ngspice_version"], "torch": torch.__version__}
    with runs_path.open("a") as fh:
        for tid in a.targets.split(","):
            for arm in a.arms.split(","):
                for seed in [int(s) for s in a.seeds.split(",")]:
                    if (tid, arm, seed) in done:
                        continue
                    row = run_one(ev, space, tmap[tid], arm, seed, a.budget, 16, a.workers, all_ids.index(tid))
                    row.update(meta)
                    fh.write(json.dumps(row, default=str) + "\n"); fh.flush()
                    print(f"{tid:>13} {arm:>18} s{seed}: ok={row['success']} first={row['evals_to_first_success']} "
                          f"charged={row['charged_evaluations']} best_v={row['best_violation']:.3f} "
                          f"spice={row['spice_s']}s sur={row['surrogate_s']}s", flush=True)


if __name__ == "__main__":
    main()
