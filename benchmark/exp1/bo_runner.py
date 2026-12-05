"""Experiment I, Bayesian Optimization with SPICE in the loop (BoTorch 0.18.1, GPyTorch 1.15.2) on one request.

Search space: the system's design box and grids (code/inverse_design/configs/design_test_v1.json), as [0,1]^10 in
log coordinates (DesignSpace); every candidate is snapped to the generator grids before it is simulated.

Models (independent exact GPs, SingleTaskGP with BoTorch's default dimension-scaled priors, standardized outputs):
  gain dB, log10 UGBW, PM deg, log10 power   on designs with trusted measurements
  OP validity (+1/-1, 7 DC inputs only)       on every design (a design that does not simulate counts as -1)
  AC acceptability (+1/-1, rule rev1)         on OP-valid designs (no label counts as -1)
Acquisition: qLogExpectedImprovement (default; ngspice is deterministic) or qLogNoisyExpectedImprovement (--acq
  qlognei), q = 1, with the PM, OP and AC models as outcome constraints. qLogEI's incumbent is the best observed
  value among designs that meet the constraints; while there is none, it is the lowest observed value minus one.
  T1  maximize min(gain slack, UGBW slack, power slack, area slack) in log10 units (gain dB / 20); success at >= 0
  T2  maximize gain; T3 maximize log10 UGBW; T5 minimize log10 area; the other specifications are constraints
  The area proxy is exact, so it enters through X: the slack in T1, the objective in T5, and a penalty of 10 per
  log10 unit of excess area in T2 and T3.
Variants (PROTOCOL 3.2):
  init  dataset-initialized, the main baseline: the GPs start from a request-specific subset of the stored train + val
        simulations (no simulation cost): the 150 regression-eligible variants closest to meeting the request (largest
        relative shortfall over the five specifications), 50 random regression-eligible variants, and, for the
        validity models, the AC and OP labels of those designs plus the 100 nearest rejected designs and 50 random
        ones of each table
  cold  no stored data: 20 scrambled Sobol designs first, then BO
Each repeat uses its own seed for the subset's random part, the Sobol designs, the MC sampler and the optimizer
starts. Hyperparameters are refit every `--refit-every` iterations, warm-started; T1 stops when solved, the other
tasks spend the budget.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harness import stored  # noqa: E402
from harness.core import ROOT, TASK_OBJECTIVE, Evaluator, load_request_file, sha256  # noqa: E402
from inverse_design.common import FEATURES, area_um2, identity  # noqa: E402

N_CLOSEST, N_RANDOM, N_NEAR_REJECTED, N_RANDOM_LABELS = 150, 50, 100, 50
N_SOBOL = 20
AREA_PENALTY = 10.0


def fast_posterior_model(models):
    """The same exact GP posteriors as a ModelListGP of the fitted single-output SingleTaskGPs (RBF kernel with
    ARD lengthscales and optional active dims, constant mean, Gaussian likelihood, Standardize), computed with
    cached Cholesky factors in plain torch. For q = 1 the outputs are independent, so the posterior is diagonal.
    It only removes GPyTorch's per-call overhead; `check_fast_posterior` compares it with BoTorch's posterior."""
    import torch
    from botorch.models.model import Model
    from botorch.posteriors.posterior import Posterior

    class DiagNormalPosterior(Posterior):
        """Independent normal outputs [..., q, m]; samples = mean + sd * base samples (BoTorch's samplers)."""

        def __init__(self, mean, var):
            self._mean, self._var = mean, var

        @property
        def device(self):
            return self._mean.device

        @property
        def dtype(self):
            return self._mean.dtype

        @property
        def mean(self):
            return self._mean

        @property
        def variance(self):
            return self._var

        @property
        def base_sample_shape(self):
            return self._mean.shape

        @property
        def batch_range(self):
            return (0, -2)

        def _extended_shape(self, sample_shape=torch.Size()):
            return torch.Size(sample_shape) + self._mean.shape

        def rsample_from_base_samples(self, sample_shape, base_samples):
            return self._mean + self._var.sqrt() * base_samples

        def rsample(self, sample_shape=None):
            shape = self._extended_shape(torch.Size([1]) if sample_shape is None else sample_shape)
            return self.rsample_from_base_samples(shape[:-self._mean.dim()], torch.randn(shape, dtype=self.dtype))

    parts = []
    for m in models:
        Xtr = m.train_inputs[0]
        dims = m.covar_module.active_dims
        Xa = Xtr[..., dims] if dims is not None else Xtr
        ls = m.covar_module.lengthscale.detach().reshape(-1)
        Z = Xa / ls
        d2 = (Z ** 2).sum(-1)[:, None] + (Z ** 2).sum(-1)[None, :] - 2 * Z @ Z.T
        K = torch.exp(-0.5 * d2.clamp_min(0)) + m.likelihood.noise.detach().reshape(()) * torch.eye(len(Z), dtype=Z.dtype)
        L = torch.linalg.cholesky(K)
        c = m.mean_module.constant.detach().reshape(())
        alpha = torch.cholesky_solve((m.train_targets.detach() - c).reshape(-1, 1), L)
        ot = m.outcome_transform
        parts.append((dims, ls, Z, L, alpha, c, ot.means.detach().reshape(()), ot.stdvs.detach().reshape(())))

    class Fast(Model):
        _num_outputs = len(parts)

        @property
        def num_outputs(self):
            return self._num_outputs

        @property
        def batch_shape(self):
            return torch.Size([])

        def posterior(self, X, output_indices=None, observation_noise=False, posterior_transform=None, **kwargs):
            means, variances = [], []
            for dims, ls, Z, L, alpha, c, mu, sd in parts:
                Xa = X[..., dims] if dims is not None else X
                Zx = Xa / ls
                d2 = (Zx ** 2).sum(-1, keepdim=True) + (Z ** 2).sum(-1) - 2 * Zx @ Z.T
                k = torch.exp(-0.5 * d2.clamp_min(0))                       # [..., q, n]
                mean = c + (k @ alpha).squeeze(-1)
                v = torch.linalg.solve_triangular(L, k.transpose(-1, -2), upper=False)
                var = (1.0 - (v ** 2).sum(-2)).clamp_min(1e-12)
                means.append(mean * sd + mu)
                variances.append(var * sd ** 2)
            return DiagNormalPosterior(torch.stack(means, -1), torch.stack(variances, -1))   # [..., q, m]

    return Fast()


def check_fast_posterior(fast, models, d, seed) -> float:
    """Largest relative difference of mean and standard deviation against BoTorch's posteriors (16 points)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(16, 1, d, dtype=torch.float64, generator=g)
    worst = 0.0
    with torch.no_grad():
        pf = fast.posterior(X)
        for j, m in enumerate(models):
            pm = m.posterior(X)
            mean_ref, sd_ref = pm.mean[..., 0], pm.variance[..., 0].sqrt()
            mean_f, sd_f = pf.mean[..., j], pf.variance[..., j].sqrt()
            scale = float(m.outcome_transform.stdvs.reshape(()))
            worst = max(worst, float(((mean_f - mean_ref).abs() / scale).max()),
                        float(((sd_f - sd_ref).abs() / scale).max()))
    return worst


def min_sq_dist(A, B) -> np.ndarray:
    """For each row of A, the smallest squared Euclidean distance to a row of B (chunked)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    out = np.empty(len(A))
    bb = (B ** 2).sum(1)[None, :]
    for s in range(0, len(A), 4096):
        blk = A[s:s + 4096]
        out[s:s + 4096] = ((blk ** 2).sum(1)[:, None] + bb - 2 * blk @ B.T).min(1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--sha256")
    ap.add_argument("--request-id", required=True)
    ap.add_argument("--task", choices=sorted(TASK_OBJECTIVE), required=True)
    ap.add_argument("--variant", choices=("init", "cold"), required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refit-every", type=int, help="default: 10 for init, 5 for cold (hyperparameter refits)")
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--raw-samples", type=int, default=512)
    ap.add_argument("--mc-samples", type=int, default=64)
    ap.add_argument("--acq", choices=("qlogei", "qlognei"), default="qlogei")
    ap.add_argument("--config", default=str(ROOT / "code/inverse_design/configs/design_test_v1.json"))
    a = ap.parse_args()

    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement, qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
    from botorch.optim import optimize_acqf
    from botorch.sampling import SobolQMCNormalSampler
    import gpytorch
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from torch.quasirandom import SobolEngine
    from inverse_design.optimizer import DesignSpace, area_torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    if a.refit_every is None:
        a.refit_every = 10 if a.variant == "init" else 5
    dt = torch.float64
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    space = DesignSpace.from_config(cfg["design_space"])
    requests = load_request_file(a.requests, a.sha256)
    ids = list(requests)
    request, specs = requests[a.request_id]
    index = ids.index(a.request_id)
    # Deviation recorded in benchmark/exp1/README.md (2026-12-02, during the run): the area proxy grows with every
    # input, so no design in the box is smaller than all inputs at their lower bounds. A request whose area limit is
    # below that cannot be met; T1, T2 and T3 would spend the whole budget by construction, so they are not run.
    box_min_area = area_um2(tuple(b.low for b in space.bounds))
    if a.task in ("T1", "T2", "T3") and specs.max_area_um2 is not None and specs.max_area_um2 < box_min_area:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        summary = {"method": f"bo_{a.variant}", "task": a.task, "request_id": a.request_id, "repeat": a.repeat,
                   "budget": a.budget, "specs": specs.as_dict(), "solved": False, "first_success_runs": None,
                   "runs": {"dc": 0, "ac": 0}, "runs_total": 0, "designs_evaluated": 0, "best_objective": None,
                   "best_trace": [], "wall_seconds": 0.0, "ngspice_seconds": 0.0,
                   "stop": "not_run_infeasible_by_construction",
                   "not_run": {"reason": "the area limit is below the smallest area in the design box",
                               "max_area_um2": specs.max_area_um2, "box_min_area_um2": box_min_area}}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{a.request_id} {a.task} bo_{a.variant} r{a.repeat}: not run, area limit {specs.max_area_um2:.1f} "
              f"< box minimum {box_min_area:.2f} um2", flush=True)
        return 0
    seed = 1000 * index + 7919 * a.repeat + (0 if a.variant == "init" else 500)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g_t, u_t, pm_t, p_t = specs.min_gain_db, specs.min_ugbw_hz, specs.min_phase_margin_deg, specs.max_power_w
    a_t = specs.max_area_um2 if specs.max_area_um2 is not None else math.inf
    lu_t, lp_t, la_t = math.log10(u_t), math.log10(p_t), math.log10(a_t) if math.isfinite(a_t) else math.inf

    def unit(X):                                             # physical N x 10 -> [0,1]^10
        return space.encode(torch.as_tensor(np.asarray(X, float), dtype=dt))

    # ---------------------------------------------------------------- training data
    data = {"m_X": [], "m_Y": [], "m_ac": [], "op_X": [], "op_y": [], "ac_X": [], "ac_y": []}
    known = set()                                            # identities already simulated or stored

    def add(u, op, ac, metrics):
        data["op_X"].append(u)
        data["op_y"].append(1.0 if op else -1.0)
        if op:
            data["ac_X"].append(u)
            data["ac_y"].append(1.0 if ac else -1.0)
        if metrics is not None:
            data["m_X"].append(u)
            data["m_Y"].append([metrics["gain_db"], math.log10(metrics["ugbw_hz"]), metrics["phase_margin_deg"],
                                math.log10(metrics["power_w"])])
            data["m_ac"].append(1.0 if ac else -1.0)

    subset = None
    if a.variant == "init":
        d = stored.load()
        reg, acd, dcd = d["reg"], d["ac"], d["dc"]
        m = reg["in_box"]
        RX = reg["X"][m]
        short = np.maximum.reduce([10 ** ((g_t - reg["gain_db"][m]) / 20) - 1, u_t / reg["ugbw_hz"][m] - 1,
                                   reg["power_w"][m] / p_t - 1, reg["area_um2"][m] / a_t - 1 if math.isfinite(a_t)
                                   else np.full(m.sum(), -1.0), (pm_t - reg["phase_margin_deg"][m]) / max(pm_t, 1.0)])
        order = np.argsort(short, kind="stable")
        closest = order[:N_CLOSEST]
        rest = order[N_CLOSEST:]
        chosen = np.concatenate([closest, rng.choice(rest, size=min(N_RANDOM, len(rest)), replace=False)])
        UX = unit(RX[chosen]).numpy()
        for j, i in enumerate(chosen):
            data["m_X"].append(UX[j])
            data["m_Y"].append([reg["gain_db"][m][i], math.log10(reg["ugbw_hz"][m][i]),
                                reg["phase_margin_deg"][m][i], math.log10(reg["power_w"][m][i])])
            data["m_ac"].append(1.0 if reg["ac_acceptable"][m][i] == 1 else -1.0)
            known.add(identity(RX[i]))
        # AC labels: the chosen variants' own labels, the nearest unacceptable variants, random labelled variants
        am = acd["in_box"]
        AX, Ay = acd["X"][am], acd["acceptable"][am]
        AU = unit(AX).numpy()
        CU = unit(RX[closest]).numpy()
        label = dict(zip(acd["sample_id"][am], Ay))
        own = [i for i in chosen if reg["sample_id"][m][i] in label]
        bad = np.flatnonzero(Ay == 0)
        dist = min_sq_dist(AU[bad], CU) if len(bad) else np.array([])
        near_bad = bad[np.argsort(dist, kind="stable")[:N_NEAR_REJECTED]]
        rand_ac = rng.choice(len(AX), size=min(N_RANDOM_LABELS, len(AX)), replace=False)
        for i in own:
            data["ac_X"].append(UX[list(chosen).index(i)])
            data["ac_y"].append(1.0 if label[reg["sample_id"][m][i]] == 1 else -1.0)
        for i in np.concatenate([near_bad, rand_ac]):
            data["ac_X"].append(AU[i])
            data["ac_y"].append(1.0 if Ay[i] == 1 else -1.0)
            known.add(identity(AX[i]))
        # OP labels (7 DC inputs; the compensation columns are ignored by the OP kernel)
        dm = dcd["in_box"]
        DX, Dy = dcd["X"][dm], dcd["op_valid"][dm]
        DU = space.encode(torch.as_tensor(np.column_stack([DX, np.tile([2.5, 1.5, 1000.0], (len(DX), 1))]),
                                          dtype=dt)).numpy()
        own_dc = {identity(RX[i][:7]): UX[list(chosen).index(i)] for i in chosen}
        invalid = np.flatnonzero(Dy == 0)
        dist = min_sq_dist(DU[invalid][:, :7], CU[:, :7]) if len(invalid) else np.array([])
        near_inv = invalid[np.argsort(dist, kind="stable")[:N_NEAR_REJECTED]]
        rand_dc = rng.choice(len(DX), size=min(N_RANDOM_LABELS, len(DX)), replace=False)
        for u in own_dc.values():
            data["op_X"].append(u)
            data["op_y"].append(1.0)
        for i in np.concatenate([near_inv, rand_dc]):
            data["op_X"].append(DU[i])
            data["op_y"].append(1.0 if Dy[i] == 1 else -1.0)
        subset = {"metric": len(data["m_X"]), "ac": len(data["ac_X"]), "op": len(data["op_X"]),
                  "closest_shortfall": [float(short[closest].min()), float(short[closest].max())],
                  "tables_sha256": d["hashes"]}

    # ---------------------------------------------------------------- models
    state = {}

    def gp(name, X, y, active=None):
        X = torch.as_tensor(np.asarray(X), dtype=dt)
        y = torch.as_tensor(np.asarray(y), dtype=dt).reshape(-1, 1)
        covar = get_covar_module_with_dim_scaled_prior(ard_num_dims=len(active), active_dims=active) if active else None
        model = SingleTaskGP(X, y, covar_module=covar, outcome_transform=Standardize(m=1))
        if name in state:
            model.load_state_dict(state[name], strict=False)
        return model

    def build(refit: bool):
        mX = np.asarray(data["m_X"])
        mY = np.asarray(data["m_Y"])
        models = [gp(n, mX, mY[:, j]) for j, n in enumerate(("gain", "logu", "pm", "logp"))]
        models += [gp("op", data["op_X"], data["op_y"], active=list(range(7))), gp("ac", data["ac_X"], data["ac_y"])]
        names = ("gain", "logu", "pm", "logp", "op", "ac")
        for n, model in zip(names, models):
            if refit or n not in state:
                try:
                    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
                except Exception:
                    pass                                     # keep the warm-started hyperparameters
            state[n] = {k: v for k, v in model.state_dict().items() if not k.startswith("outcome_transform")}
            model.eval()
        return models

    def area_log10(X):                                       # X [..., 10] unit -> log10 area
        return torch.log10(area_torch(space.decode(X)))

    task = a.task

    def objective(Y, X=None):
        gain, lu, lp = Y[..., 0], Y[..., 1], Y[..., 3]
        la = area_log10(X).expand(gain.shape) if X is not None else None
        excess = torch.relu(la - la_t) if math.isfinite(la_t) else torch.zeros_like(gain)
        if task == "T1":
            parts = [(gain - g_t) / 20, lu - lu_t, lp_t - lp]
            if math.isfinite(la_t):
                parts.append(la_t - la)
            return torch.stack(parts, dim=-1).min(dim=-1).values
        if task == "T2":
            return gain / 20 - AREA_PENALTY * excess
        if task == "T3":
            return lu - AREA_PENALTY * excess
        return -la                                           # T5

    cons = [lambda Y: pm_t - Y[..., 2], lambda Y: -Y[..., 4], lambda Y: -Y[..., 5]]
    if task in ("T3", "T5"):
        cons.append(lambda Y: (g_t - Y[..., 0]) / 20)
    if task in ("T2", "T5"):
        cons.append(lambda Y: lu_t - Y[..., 1])
    if task in ("T2", "T3", "T5"):
        cons.append(lambda Y: Y[..., 3] - lp_t)

    # ---------------------------------------------------------------- loop
    ev = Evaluator(Path(a.out), specs, task, a.budget)

    def evaluate(u, meta):
        x = space.quantize(space.decode(torch.as_tensor(u, dtype=dt).reshape(1, -1)))
        design = space.canonical(x[0].tolist())
        rec = ev.evaluate([design], meta=meta)[0]
        res = rec["result"]
        uu = unit([design]).numpy()[0]
        add(uu, res["op_valid"] is True, res["ac_acceptable"] is True, res["metrics"])
        known.add(identity(design))
        return rec

    sobol = SobolEngine(10, scramble=True, seed=seed)
    if a.variant == "cold":
        for k in range(N_SOBOL):
            if ev.exhausted():
                break
            evaluate(sobol.draw(1, dtype=dt)[0].numpy(), {"phase": "sobol", "k": k})
    it, timings, fast_check = 0, [], None
    exact = gpytorch.settings.max_cholesky_size(100000)      # exact Cholesky everywhere (default switch: 800)
    exact.__enter__()
    while not ev.exhausted() and not (task == "T1" and ev.first_success_runs is not None):
        if len(data["m_X"]) < 3 or len(data["ac_X"]) < 2:
            evaluate(sobol.draw(1, dtype=dt)[0].numpy(), {"phase": "sobol_until_models", "iteration": it})
            it += 1
            continue
        t0 = time.perf_counter()
        models = build(refit=(it % max(1, a.refit_every) == 0))
        fast = fast_posterior_model(models)
        if fast_check is None:                               # once per run: same posterior as BoTorch's?
            fast_check = check_fast_posterior(fast, models, 10, seed)
            if fast_check > 1e-6:
                raise SystemExit(f"fast posterior differs from BoTorch's by {fast_check:.3g}")
        t1 = time.perf_counter()
        sampler = SobolQMCNormalSampler(torch.Size([a.mc_samples]), seed=seed + it)
        mX = torch.as_tensor(np.asarray(data["m_X"]), dtype=dt)
        if a.acq == "qlognei":
            acq = qLogNoisyExpectedImprovement(ModelListGP(*models), X_baseline=mX, sampler=sampler,
                                               objective=GenericMCObjective(objective), constraints=cons,
                                               prune_baseline=True)
        else:                                                # observed values: op = +1 for measured designs
            n = len(data["m_Y"])
            Yo = torch.cat([torch.as_tensor(np.asarray(data["m_Y"]), dtype=dt), torch.ones(n, 1, dtype=dt),
                            torch.as_tensor(np.asarray(data["m_ac"]), dtype=dt).reshape(-1, 1)], dim=1)
            fo = objective(Yo, mX)
            ok = torch.stack([c(Yo) <= 0 for c in cons], dim=-1).all(dim=-1)
            best_f = float(fo[ok].max()) if bool(ok.any()) else float(fo.min()) - 1.0
            acq = qLogExpectedImprovement(fast, best_f=best_f, sampler=sampler,
                                          objective=GenericMCObjective(objective), constraints=cons)
        bounds = torch.stack([torch.zeros(10, dtype=dt), torch.ones(10, dtype=dt)])
        cands, vals = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=a.restarts, raw_samples=a.raw_samples,
                                    options={"maxiter": 100}, return_best_only=False)   # all restarts in one batch
        t2 = time.perf_counter()
        pick, fallback = None, False
        for j in torch.argsort(vals.reshape(-1), descending=True).tolist():
            u = cands[j].reshape(-1)
            x = space.quantize(space.decode(u.reshape(1, -1)))
            if identity(space.canonical(x[0].tolist())) not in known:
                pick = u.detach().numpy()
                break
        if pick is None:                                     # every restart lands on a known design
            pick, fallback = sobol.draw(1, dtype=dt)[0].numpy(), True
        rec = evaluate(pick, {"phase": "bo", "iteration": it, "acq_log": float(vals.max()), "fallback": fallback,
                              "fit_s": round(t1 - t0, 3), "acq_s": round(t2 - t1, 3)})
        timings.append((t1 - t0, t2 - t1))
        it += 1
    stop = "solved" if task == "T1" and ev.first_success_runs is not None else "budget"
    tim = np.array(timings) if timings else np.zeros((1, 2))
    s = ev.finish({"method": f"bo_{a.variant}", "request_id": a.request_id, "repeat": a.repeat, "seed": seed,
                   "stop": stop, "iterations": it, "subset": subset, "fast_posterior_max_rel_diff": fast_check,
                   "settings": {"acq": a.acq, "refit_every": a.refit_every, "restarts": a.restarts,
                                "raw_samples": a.raw_samples,
                                "mc_samples": a.mc_samples, "n_sobol": N_SOBOL if a.variant == "cold" else 0,
                                "area_penalty": AREA_PENALTY},
                   "timing_median_s": {"fit": float(np.median(tim[:, 0])), "acq": float(np.median(tim[:, 1]))},
                   "requests_file": str(a.requests), "requests_sha256": sha256(a.requests),
                   "versions": {"torch": torch.__version__, "botorch": __import__("botorch").__version__,
                                "gpytorch": __import__("gpytorch").__version__}})
    print(f"{a.request_id} {task} bo_{a.variant} r{a.repeat}: solved={s['solved']} first_success_runs="
          f"{s['first_success_runs']} runs={s['runs_total']} iters={it} wall={s['wall_seconds']:.0f}s "
          f"(median fit {s['timing_median_s']['fit']:.1f}s, acq {s['timing_median_s']['acq']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
