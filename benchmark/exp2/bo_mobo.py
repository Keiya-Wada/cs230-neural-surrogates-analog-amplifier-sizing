"""Experiment II control: dataset-initialized multi-objective BO on the UGBW-Power frontier with a matched budget
(benchmark/exp2/README.md; an added control). BoTorch 0.18.1 qLogExpectedHypervolumeImprovement, q = 1.

Objectives (maximized): log10 UGBW and -log10 power, each minus 10 per log10 unit of area above the context limit
(the area proxy is exact). Constraints: GPs for gain and PM against the context limits, and the OP and AC validity
GPs of Experiment I. Incumbent: the non-dominated set of the observed designs that meet every context limit.
Start: the 150 stored train + val variants of the first UGBW-Power non-dominated layers among those meeting the
context limits, 50 random regression-eligible variants, and validity labels as in Experiment I (the variants' own
labels, the 100 nearest rejected designs and 50 random ones per table). Stored designs are never proposed again.
Models, priors, refits (every 10 iterations), the fast exact posterior and its check are those of
benchmark/exp1/bo_runner.py.

  .venv/Scripts/python benchmark/exp2/bo_mobo.py --plan benchmark/exp2/plan_v1.json --repeat 0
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
sys.path.insert(0, str(HERE.parent / "exp1"))
from harness import stored  # noqa: E402
from harness.core import ROOT, Evaluator, sha256  # noqa: E402
from inverse_design.common import Specs, identity  # noqa: E402
from bo_runner import check_fast_posterior, fast_posterior_model, min_sq_dist  # noqa: E402

N_LAYERS, N_RANDOM, N_NEAR_REJECTED, N_RANDOM_LABELS = 150, 50, 100, 50
AREA_PENALTY = 10.0
REFIT_EVERY = 10
BUDGET_RUNS = 160          # the system's maximum per repeat: 8 caps x 10 candidates x (DC + AC); README


def layers_first(U, P, n):
    """Indices of the first non-dominated layers (maximize U, minimize P) until n are collected."""
    left = np.arange(len(U))
    chosen = []
    while len(chosen) < n and len(left):
        F = stored.front_indices(np.column_stack([U[left], -P[left]]))
        layer = left[F]
        chosen += list(layer[: n - len(chosen)])
        left = np.setdiff1d(left, layer)
    return np.array(chosen, int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "code/inverse_design/configs/design_test_v1.json"))
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))

    import torch
    import gpytorch
    from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import GenericMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
    from botorch.optim import optimize_acqf
    from botorch.sampling import SobolQMCNormalSampler
    from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from torch.quasirandom import SobolEngine
    from inverse_design.optimizer import DesignSpace, area_torch

    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = torch.float64
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    space = DesignSpace.from_config(cfg["design_space"])
    c = plan["context"]
    g_t, pm_t, a_t, u_min = c["min_gain_db"], c["min_phase_margin_deg"], c["max_area_um2"], c["min_ugbw_hz"]
    la_t = math.log10(a_t)
    ref = plan["hypervolume"]["reference_point"]
    ref_point = torch.tensor([math.log10(ref["ugbw_hz"]), -math.log10(ref["power_w"])], dtype=dt)
    seed = 424242 + 7919 * a.repeat
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def unit(X):
        return space.encode(torch.as_tensor(np.asarray(X, float), dtype=dt))

    data = {"m_X": [], "m_Y": [], "m_ac": [], "op_X": [], "op_y": [], "ac_X": [], "ac_y": []}
    known = set()
    d = stored.load()
    reg, acd, dcd = d["reg"], d["ac"], d["dc"]
    m = reg["in_box"]
    RX = reg["X"][m]
    meets = ((reg["gain_db"][m] >= g_t) & (reg["phase_margin_deg"][m] >= pm_t) & (reg["area_um2"][m] <= a_t)
             & (reg["ugbw_hz"][m] >= u_min) & (reg["ac_acceptable"][m] == 1))
    cand = np.flatnonzero(meets)
    first = cand[layers_first(np.log10(reg["ugbw_hz"][m][cand]), np.log10(reg["power_w"][m][cand]), N_LAYERS)]
    rest = np.setdiff1d(np.arange(len(RX)), first)
    chosen = np.concatenate([first, rng.choice(rest, size=min(N_RANDOM, len(rest)), replace=False)])
    UX = unit(RX[chosen]).numpy()
    for j, i in enumerate(chosen):
        data["m_X"].append(UX[j])
        data["m_Y"].append([reg["gain_db"][m][i], math.log10(reg["ugbw_hz"][m][i]), reg["phase_margin_deg"][m][i],
                            math.log10(reg["power_w"][m][i])])
        data["m_ac"].append(1.0 if reg["ac_acceptable"][m][i] == 1 else -1.0)
        known.add(identity(RX[i]))
    am = acd["in_box"]
    AX, Ay = acd["X"][am], acd["acceptable"][am]
    AU = unit(AX).numpy()
    CU = unit(RX[first]).numpy()
    label = dict(zip(acd["sample_id"][am], Ay))
    bad = np.flatnonzero(Ay == 0)
    near_bad = bad[np.argsort(min_sq_dist(AU[bad], CU), kind="stable")[:N_NEAR_REJECTED]]
    for j, i in enumerate(chosen):
        sid = reg["sample_id"][m][i]
        if sid in label:
            data["ac_X"].append(UX[j])
            data["ac_y"].append(1.0 if label[sid] == 1 else -1.0)
    for i in np.concatenate([near_bad, rng.choice(len(AX), size=min(N_RANDOM_LABELS, len(AX)), replace=False)]):
        data["ac_X"].append(AU[i])
        data["ac_y"].append(1.0 if Ay[i] == 1 else -1.0)
        known.add(identity(AX[i]))
    dm = dcd["in_box"]
    DX, Dy = dcd["X"][dm], dcd["op_valid"][dm]
    DU = space.encode(torch.as_tensor(np.column_stack([DX, np.tile([2.5, 1.5, 1000.0], (len(DX), 1))]), dtype=dt)).numpy()
    for u in {identity(RX[i][:7]): UX[j] for j, i in enumerate(chosen)}.values():
        data["op_X"].append(u)
        data["op_y"].append(1.0)
    invalid = np.flatnonzero(Dy == 0)
    near_inv = invalid[np.argsort(min_sq_dist(DU[invalid][:, :7], CU[:, :7]), kind="stable")[:N_NEAR_REJECTED]]
    for i in np.concatenate([near_inv, rng.choice(len(DX), size=min(N_RANDOM_LABELS, len(DX)), replace=False)]):
        data["op_X"].append(DU[i])
        data["op_y"].append(1.0 if Dy[i] == 1 else -1.0)
    subset = {"metric": len(data["m_X"]), "ac": len(data["ac_X"]), "op": len(data["op_X"]),
              "front_layers_variants": int(len(first)), "tables_sha256": d["hashes"]}

    state = {}

    def gp(name, X, y, active=None):
        X = torch.as_tensor(np.asarray(X), dtype=dt)
        y = torch.as_tensor(np.asarray(y), dtype=dt).reshape(-1, 1)
        covar = get_covar_module_with_dim_scaled_prior(ard_num_dims=len(active), active_dims=active) if active else None
        model = SingleTaskGP(X, y, covar_module=covar, outcome_transform=Standardize(m=1))
        if name in state:
            model.load_state_dict(state[name], strict=False)
        return model

    def build(refit):
        mX, mY = np.asarray(data["m_X"]), np.asarray(data["m_Y"])
        models = [gp(n, mX, mY[:, j]) for j, n in enumerate(("gain", "logu", "pm", "logp"))]
        models += [gp("op", data["op_X"], data["op_y"], active=list(range(7))), gp("ac", data["ac_X"], data["ac_y"])]
        for n, model in zip(("gain", "logu", "pm", "logp", "op", "ac"), models):
            if refit or n not in state:
                try:
                    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
                except Exception:
                    pass
            state[n] = {k: v for k, v in model.state_dict().items() if not k.startswith("outcome_transform")}
            model.eval()
        return models

    def objectives(Y, X=None):
        excess = torch.relu(torch.log10(area_torch(space.decode(X))) - la_t).expand(Y[..., 1].shape)
        return torch.stack([Y[..., 1] - AREA_PENALTY * excess, -Y[..., 3] - AREA_PENALTY * excess], dim=-1)

    cons = [lambda Y: (g_t - Y[..., 0]) / 20, lambda Y: pm_t - Y[..., 2], lambda Y: -Y[..., 4], lambda Y: -Y[..., 5]]
    specs = Specs(g_t, u_min, pm_t, ref["power_w"], a_t)
    ev = Evaluator(ROOT / plan["out"] / "mobo" / f"r{a.repeat}", specs, "T1", BUDGET_RUNS)
    sobol = SobolEngine(10, scramble=True, seed=seed)
    exact = gpytorch.settings.max_cholesky_size(100000)
    exact.__enter__()
    it, fast_check, timings = 0, None, []
    while not ev.exhausted():
        t0 = time.perf_counter()
        models = build(refit=(it % REFIT_EVERY == 0))
        fast = fast_posterior_model(models)
        if fast_check is None:
            fast_check = check_fast_posterior(fast, models, 10, seed)
            if fast_check > 1e-6:
                raise SystemExit(f"fast posterior differs from BoTorch's by {fast_check:.3g}")
        n = len(data["m_Y"])
        Yo = torch.cat([torch.as_tensor(np.asarray(data["m_Y"]), dtype=dt), torch.ones(n, 1, dtype=dt),
                        torch.as_tensor(np.asarray(data["m_ac"]), dtype=dt).reshape(-1, 1)], dim=1)
        mX = torch.as_tensor(np.asarray(data["m_X"]), dtype=dt)
        ok = torch.stack([cn(Yo) <= 0 for cn in cons], dim=-1).all(dim=-1)
        fo = objectives(Yo, mX)[ok]
        partitioning = FastNondominatedPartitioning(ref_point=ref_point, Y=fo)
        acq = qLogExpectedHypervolumeImprovement(fast, ref_point=ref_point, partitioning=partitioning,
                                                 sampler=SobolQMCNormalSampler(torch.Size([64]), seed=seed + it),
                                                 objective=GenericMCMultiOutputObjective(objectives), constraints=cons)
        t1 = time.perf_counter()
        bounds = torch.stack([torch.zeros(10, dtype=dt), torch.ones(10, dtype=dt)])
        cands, vals = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=512,
                                    options={"maxiter": 100}, return_best_only=False)
        t2 = time.perf_counter()
        pick, fallback = None, False
        for j in torch.argsort(vals.reshape(-1), descending=True).tolist():
            x = space.quantize(space.decode(cands[j].reshape(1, -1)))
            if identity(space.canonical(x[0].tolist())) not in known:
                pick = cands[j].reshape(-1).detach().numpy()
                break
        if pick is None:
            pick, fallback = sobol.draw(1, dtype=dt)[0].numpy(), True
        x = space.quantize(space.decode(torch.as_tensor(pick, dtype=dt).reshape(1, -1)))
        design = space.canonical(x[0].tolist())
        rec = ev.evaluate([design], meta={"phase": "mobo", "iteration": it, "acq_log": float(vals.max()),
                                          "fallback": fallback, "fit_s": round(t1 - t0, 3), "acq_s": round(t2 - t1, 3)})[0]
        res = rec["result"]
        uu = unit([design]).numpy()[0]
        data["op_X"].append(uu)
        data["op_y"].append(1.0 if res["op_valid"] is True else -1.0)
        if res["op_valid"] is True:
            data["ac_X"].append(uu)
            data["ac_y"].append(1.0 if res["ac_acceptable"] is True else -1.0)
        if res["metrics"] is not None:
            mm = res["metrics"]
            data["m_X"].append(uu)
            data["m_Y"].append([mm["gain_db"], math.log10(mm["ugbw_hz"]), mm["phase_margin_deg"], math.log10(mm["power_w"])])
            data["m_ac"].append(1.0 if res["ac_acceptable"] is True else -1.0)
        known.add(identity(design))
        timings.append((t1 - t0, t2 - t1))
        it += 1
    tim = np.array(timings) if timings else np.zeros((1, 2))
    s = ev.finish({"method": "mobo", "repeat": a.repeat, "seed": seed, "iterations": it, "subset": subset,
                   "fast_posterior_max_rel_diff": fast_check, "plan_sha256": sha256(a.plan),
                   "timing_median_s": {"fit": float(np.median(tim[:, 0])), "acq": float(np.median(tim[:, 1]))},
                   "versions": {"torch": torch.__version__, "botorch": __import__("botorch").__version__}})
    print(f"mobo r{a.repeat}: runs={s['runs_total']} designs={s['designs_evaluated']} iters={it} "
          f"wall={s['wall_seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
