"""Parallel soft-constrained inverse design: methods B (`parallel`) and C (`parallel_soft`) of the parallel inverse-design
plan (v1.0, 2026-12-03).

The serial method A (optimizer.py, unchanged) gates every step: OP classifier -> AC classifier -> regressor.
Here all three frozen models run on every row at every step, and the two classifiers become continuous terms:

  L = w_op (-log p_op) + w_cross (-log p_ac)
      + T (w_perf L_perf + w_power P/P_ref)
      + w_area_c [A/A_max - 1]_+^2 + w_area A/A_ref + w_ood [(d - r)/r]_+^2
  B: T = 1.   C: T = stopgrad(q^gamma), q = p_op p_ac, recomputed every step and detached, so the performance
  branch contributes T * grad(L_perf) and never L_perf * grad(T) (plan 3.5).

In this repository the plan's "crossing classifier" is the AC classifier rev1, P(AC acceptable). Its label is
broader than a single crossing (GM >= 12 dB, PM >= 0, no (near-)multiple crossing, no suspect phase, no peaking).
q is a joint score of the two classifiers, not a calibrated probability that a design passes ngspice.

L_perf (plan 3.2), on the margin-tightened specifications (G*, B*, PM*, P*):
  [(G* - G)/s_G]_+^2 + [(log10 B* - log10 B)/s_B]_+^2 + [(PM* - PM)/s_PM]_+^2 + [(P - P*)/s_P]_+^2
Model B predicts log10 UGBW and log10 power, so both are positive by construction; a non-positive or non-finite
output still isolates its row (it stops moving and is never a candidate).

-log p uses the ensemble's own rule, the mean of the members' sigmoid probabilities, through
logsumexp(logsigmoid(member logits)) - log M: the same value, but finite with a usable gradient when p is tiny.

Selection (plan 3.6) is separate from the dynamic loss. After every step each start's current point is scored
with a fixed rule: its normalized violation of the tightened specifications plus the exact area limit, and the
fixed score -log q + w_power P/P_ref + w_area A/A_ref + w_ood L_OOD. Each start keeps its best point
(no violation first, then lower violation, then lower score) and its last point. Both are snapped to the
generator grids and re-predicted; a point is recommendable when it is finite, inside the box, predicted to meet
the tightened and the original specifications, and inside the area limit. There is no p_op or p_ac threshold.
Each start contributes at most one candidate (its recommendable point with the lower fixed score); candidates
are deduplicated by design identity and ranked by the fixed score. Results are predictions, not verified circuits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Optional

import torch
import torch.nn.functional as F

from .common import FEATURES, OUTPUTS, Margins, Specs, area_um2, identity
from .models import LoadedEnsemble, SerialChain
from .optimizer import DesignSpace, area_torch, nearest_anchor_distance

METHODS = ("parallel", "parallel_soft")
TERMS = ("op", "crossing", "performance", "power", "area_constraint", "area", "ood")


@dataclass(frozen=True)
class ParallelSettings:
    """Plan section 5 initial values (not tuned). Scales are loss normalizations, not circuit limits."""
    method: str = "parallel_soft"
    n_starts: int = 64
    steps: int = 420                      # serial: 70 warm-up + 350 steps; parallel: the same total
    lr: float = 0.025
    w_op: float = 1.0
    w_crossing: float = 1.0
    w_performance: float = 10.0
    w_area_constraint: float = 10.0
    w_power: float = 0.5
    w_area: float = 0.5
    w_ood: float = 1.0
    gamma: float = 2.0
    eps: float = 1e-12                    # floor for log(q) in the fixed score only
    s_gain_db: float = 10.0
    s_log10_ugbw: float = 0.3
    s_pm_deg: float = 20.0
    s_power_w: float = 120e-6
    area_ref_um2: float = 10000.0
    power_ref_w: float = 120e-6
    ood_radius: float = 0.40              # same radius and coordinates as the serial trust penalty
    grad_checkpoints: tuple = (0, 105, 210, 315, 419)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.n_starts < 1 or self.steps < 1 or not self.lr > 0:
            raise ValueError("invalid optimizer settings")
        positive = (self.s_gain_db, self.s_log10_ugbw, self.s_pm_deg, self.s_power_w, self.area_ref_um2,
                    self.power_ref_w, self.ood_radius, self.eps)
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("scales, references, radius and eps must be positive")
        weights = (self.w_op, self.w_crossing, self.w_performance, self.w_area_constraint, self.w_power,
                   self.w_area, self.w_ood, self.gamma)
        if not all(math.isfinite(v) and v >= 0 for v in weights):
            raise ValueError("weights and gamma must be finite and nonnegative")

    @classmethod
    def from_dict(cls, d: dict, method: Optional[str] = None) -> "ParallelSettings":
        keys = cls.__dataclass_fields__
        values = {k: (tuple(v) if k == "grad_checkpoints" else v) for k, v in d.items() if k in keys}
        if method is not None:
            values["method"] = method
        return cls(**values)


def ensemble_log_prob(ens: LoadedEnsemble, x: torch.Tensor) -> torch.Tensor:
    """log of the ensemble's P(class 1) = mean of member sigmoids, computed stably; shape (N,)."""
    z = ens.x_transform.encode(x)
    logits = torch.stack([m(z).squeeze(-1) for m in ens.module.members])
    return torch.logsumexp(F.logsigmoid(logits), dim=0) - math.log(len(ens.module.members))


def predict_all(chain: SerialChain, x: torch.Tensor):
    """Every model on every row, no gate (plan P1): (log p_op, log p_ac, y in SI units). Differentiable."""
    if x.ndim != 2 or x.shape[-1] != 10:
        raise ValueError("x must be a 2D batch of ten physical inputs")
    log_p_op = ensemble_log_prob(chain.op, x[:, :7])
    log_p_ac = ensemble_log_prob(chain.ac, x)
    y = chain.regressor.y_transform.decode(chain.regressor.module(chain.regressor.x_transform.encode(x)))
    return log_p_op, log_p_ac, y


def _hinge2(u: torch.Tensor) -> torch.Tensor:
    return F.relu(u) ** 2


def performance_terms(y: torch.Tensor, robust: Specs, s: ParallelSettings) -> dict:
    """Per-row squared hinges of plan 3.2 on the tightened specs (zero when met), shape (N,) each."""
    gain, bw, pm, power = y.unbind(dim=-1)
    log_bw = torch.log10(bw.clamp_min(1e-30))
    return {"gain": _hinge2((robust.min_gain_db - gain) / s.s_gain_db),
            "ugbw": _hinge2((math.log10(robust.min_ugbw_hz) - log_bw) / s.s_log10_ugbw),
            "pm": _hinge2((robust.min_phase_margin_deg - pm) / s.s_pm_deg),
            "power": _hinge2((power - robust.max_power_w) / s.s_power_w)}


class ParallelDesigner:
    """Multi-start Adam on [0,1] design coordinates with every model running on every row."""

    def __init__(self, chain: SerialChain, space: DesignSpace, specs: Specs, robust: Specs,
                 settings: ParallelSettings, trusted_train_designs):
        self.chain, self.space, self.specs, self.robust, self.s = chain, space, specs, robust, settings
        anchor = torch.as_tensor(trusted_train_designs, dtype=torch.float64)
        if anchor.ndim != 2 or anchor.shape[1] != 10 or len(anchor) == 0:
            raise ValueError("trusted_train_designs must be nonempty N x 10")
        self.trusted_q = space.encode(anchor).detach()

    # ---------------------------------------------------------------- terms
    def terms(self, q: torch.Tensor) -> dict:
        """Every per-row term at coordinates q (differentiable); `total` is the dynamic loss of the method."""
        s = self.s
        x = self.space.decode(q)
        log_p_op, log_p_ac, y = predict_all(self.chain, x)
        log_q = log_p_op + log_p_ac
        finite = torch.isfinite(log_q) & torch.isfinite(y).all(dim=1) & (y[:, 1] > 0) & (y[:, 3] > 0)
        perf = performance_terms(y, self.robust, s)
        l_perf = perf["gain"] + perf["ugbw"] + perf["pm"] + perf["power"]
        power_obj = y[:, 3] / s.power_ref_w
        area = area_torch(x)
        if self.robust.max_area_um2 is not None:
            area_violation = _hinge2(area / self.robust.max_area_um2 - 1)
        else:
            area_violation = torch.zeros_like(area)
        d = nearest_anchor_distance(q, self.trusted_q)
        ood = _hinge2((d - s.ood_radius) / s.ood_radius)
        if s.method == "parallel_soft":
            trust = torch.exp(s.gamma * log_q).detach()
        else:
            trust = torch.ones_like(log_q)
        parts = {"op": s.w_op * -log_p_op, "crossing": s.w_crossing * -log_p_ac,
                 "performance": trust * s.w_performance * l_perf, "power": trust * s.w_power * power_obj,
                 "area_constraint": s.w_area_constraint * area_violation, "area": s.w_area * area / s.area_ref_um2,
                 "ood": s.w_ood * ood}
        total = sum(parts.values())
        finite = finite & torch.isfinite(total)
        return {"x": x, "y": y, "log_p_op": log_p_op, "log_p_ac": log_p_ac, "log_q": log_q, "trust": trust,
                "perf": perf, "l_perf": l_perf, "area": area, "area_violation": area_violation, "d": d,
                "ood": ood, "parts": parts, "total": total, "finite": finite}

    def fixed_rank(self, t: dict):
        """(violation, score) per row: the fixed selection rule. It never uses the trust weight, so B and C rank
        points the same way. violation = unweighted tightened-spec hinges + area hinge (0 = all met, area exact)."""
        s = self.s
        violation = t["l_perf"] + t["area_violation"]
        log_q = torch.clamp(t["log_q"], min=math.log(s.eps))
        score = (-log_q + s.w_power * t["y"][:, 3] / s.power_ref_w + s.w_area * t["area"] / s.area_ref_um2
                 + s.w_ood * t["ood"])
        bad = ~t["finite"]
        violation = torch.where(bad, torch.full_like(violation, math.inf), violation)
        score = torch.where(bad, torch.full_like(score, math.inf), score)
        return violation.detach(), score.detach()

    @staticmethod
    def _better(v_new, s_new, v_old, s_old):
        feas_new, feas_old = v_new <= 0, v_old <= 0
        return ((feas_new & ~feas_old) | (feas_new & feas_old & (s_new < s_old))
                | (~feas_new & ~feas_old & (v_new < v_old)))

    def initial_q(self, seed: int, initial_designs=None) -> torch.Tensor:
        """The serial optimizer's starts, drawn with the same generator calls (optimizer.InverseDesigner.optimize):
        the same seed gives the same initial physical points as method A."""
        rng = torch.Generator(device="cpu").manual_seed(seed)
        q0 = torch.rand(self.s.n_starts, 10, generator=rng, dtype=torch.float64)
        seeds = initial_designs if initial_designs is not None else self.space.decode(self.trusted_q)
        starts = torch.as_tensor(seeds, dtype=torch.float64)
        if starts.ndim != 2 or starts.shape[1] != 10 or len(starts) == 0:
            raise ValueError("initial_designs must be a nonempty N x 10 array")
        n = min(self.s.n_starts, len(starts))
        index = torch.randperm(len(starts), generator=rng)[:n]
        q0[:n] = self.space.encode(starts[index])
        return q0

    # ---------------------------------------------------------------- optimize
    def optimize(self, seed: int, initial_designs=None) -> tuple[list[dict], dict]:
        s = self.s
        q = torch.nn.Parameter(self.initial_q(seed, initial_designs).clone())
        opt = torch.optim.Adam([q], lr=s.lr)
        n = s.n_starts
        dead = torch.zeros(n, dtype=torch.bool)
        with torch.no_grad():
            t = self.terms(q)
            best_v, best_s = self.fixed_rank(t)
        best_q = q.detach().clone()
        first_feasible = torch.full((n,), -1, dtype=torch.long)
        first_feasible[best_v <= 0] = 0
        grad_log, rows_evaluated, nonfinite_events = [], n, 0
        for step in range(s.steps):
            opt.zero_grad(set_to_none=True)
            t = self.terms(q)
            alive = t["finite"] & ~dead
            if step in s.grad_checkpoints:
                grad_log.append(self._grad_norms(q, t, alive, step))
            new_dead = ~t["finite"] & ~dead
            nonfinite_events += int(new_dead.sum())
            dead |= new_dead
            total = torch.where(alive, t["total"], torch.zeros_like(t["total"]))
            (total.sum() / n).backward()       # = mean over starts; rows are independent, so per-row gradients
            with torch.no_grad():              # are those of each row's own loss (divided by n, like .mean())
                q.grad[~alive] = 0.0           # an isolated row's gradient is dropped, never NaN * 0
            frozen = q.detach()[dead].clone()
            opt.step()
            rows_evaluated += n
            with torch.no_grad():
                if dead.any():                 # an isolated row never moves again, and keeps no Adam momentum
                    q[dead] = frozen
                    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if name in opt.state[q]:
                            opt.state[q][name][dead] = 0
                q.clamp_(0, 1)
                t = self.terms(q)
                rows_evaluated += n
                v, sc = self.fixed_rank(t)
                better = self._better(v, sc, best_v, best_s) & ~dead
                best_v = torch.where(better, v, best_v)
                best_s = torch.where(better, sc, best_s)
                best_q = torch.where(better[:, None], q.detach(), best_q)
                newly = (v <= 0) & (first_feasible < 0) & ~dead
                first_feasible[newly] = step + 1
        last_q = q.detach().clone()
        rows = self._finalize(best_q, last_q, dead)
        diag = {"steps": s.steps, "model_row_evaluations": rows_evaluated * 3, "nonfinite_rows": int(dead.sum()),
                "nonfinite_events": nonfinite_events,
                "continuous_feasible_starts": int((best_v <= 0).sum()),
                "first_feasible_step": [int(v) for v in first_feasible.tolist()],
                "grad_norms": grad_log}
        return rows, diag

    def _grad_norms(self, q, t, alive, step) -> dict:
        """Median over live rows of ||d(term)/dq|| for each weighted term (plan section 5 diagnostics)."""
        out = {"step": step}
        if not bool(alive.any()):
            return out
        for name in TERMS:
            part = t["parts"][name]
            if not part.requires_grad:
                out[name] = 0.0
                continue
            g, = torch.autograd.grad(part[alive].sum(), q, retain_graph=True, allow_unused=True)
            out[name] = 0.0 if g is None else float(g[alive].norm(dim=1).median())
        return out

    def _finalize(self, best_q, last_q, dead) -> list[dict]:
        """Snap each start's best and last point to the grids, re-predict, keep the recommendable one with the
        lower fixed score (no probability threshold)."""
        n = self.s.n_starts
        with torch.no_grad():
            points = torch.cat([best_q, last_q])
            snapped = self.space.quantize(self.space.decode(points))
            canon = [self.space.canonical(r) for r in snapped.tolist()]
            x = torch.tensor(canon, dtype=torch.float64)
            t = self.terms(self.space.encode(x))
            v, sc = self.fixed_rank(t)
        rows = []
        for i in range(n):
            options = []
            for k, label in ((i, "best"), (n + i, "last")):
                design = canon[k]
                rec = self._record(design, t, k, float(v[k]), float(sc[k]), label)
                if not bool(dead[i]):
                    options.append(rec)
            recommendable = [r for r in options if r["recommendable"]]
            pick = min(recommendable, key=lambda r: r["score"]) if recommendable else (options[0] if options else None)
            if pick is not None:
                rows.append({**pick, "start": i})
        return rows

    def _record(self, design, t, k, violation, score, label) -> dict:
        finite = bool(t["finite"][k])
        y = {name: float(t["y"][k, j]) for j, name in enumerate(OUTPUTS)}
        area = area_um2(design)
        y_area = {**y, "area_um2": area}
        ok = (finite and self.space.contains(design) and y["ugbw_hz"] > 0 and y["power_w"] > 0
              and self.robust.meets(y_area) and self.specs.meets(y_area))
        p_op, p_ac = math.exp(float(t["log_p_op"][k])), math.exp(float(t["log_p_ac"][k]))
        return {"inputs": list(design), "predicted": y_area, "p_op": p_op, "p_ac": p_ac, "q": p_op * p_ac,
                "trust": float(t["trust"][k]), "distance": float(t["d"][k]), "ood": float(t["ood"][k]),
                "violation": violation, "score": score, "finite": finite, "recommendable": ok, "point": label}


def propose_parallel(chain: SerialChain, space: DesignSpace, specs: Specs, *, settings: ParallelSettings,
                     margins: Margins, anchors, seeds=None, seed: int = 7, limit: int = 10) -> tuple[list[dict], dict]:
    """Up to `limit` distinct recommendable candidates, best (lowest fixed score) first, plus a run summary.
    Same call shape as optimizer.propose; candidates carry the same keys plus q, trust, distance and score."""
    t0 = time.perf_counter()
    robust = specs.tightened(margins)
    engine = ParallelDesigner(chain, space, specs, robust, settings, anchors)
    rows, diag = engine.optimize(seed, initial_designs=seeds)
    rec = sorted((r for r in rows if r["recommendable"]), key=lambda r: r["score"])
    unique = {}
    for r in rec:
        vid = identity(r["inputs"])
        unique.setdefault(vid, {"inputs": dict(zip(FEATURES, r["inputs"])), "p_op": r["p_op"], "p_ac": r["p_ac"],
                                "q": r["q"], "trust": r["trust"], "distance": r["distance"],
                                "predicted": r["predicted"], "score": r["score"], "point": r["point"],
                                "start": r["start"], "variant_id": vid, "design_id": identity(r["inputs"][:7])})
    cands = list(unique.values())
    below = {f"{name}_below_{thr}": sum(c[name] < thr for c in cands) for name in ("p_op", "p_ac") for thr in (0.5, 0.9)}
    summary = {"method": settings.method, "starts": settings.n_starts, "continuous_feasible_starts":
               diag["continuous_feasible_starts"], "recommendable_points": len(rec), "unique_recommendable": len(cands),
               "candidate_probabilities_below_reference": below,
               "candidate_q_median": _median([c["q"] for c in cands]),
               "candidate_distance_median": _median([c["distance"] for c in cands]),
               "final_points_over_area": sum(r["predicted"]["area_um2"] > specs.max_area_um2 for r in rows)
               if specs.max_area_um2 is not None else None,
               "first_feasible_step_median": _median([v for v in diag["first_feasible_step"] if v >= 0]),
               "nonfinite_rows": diag["nonfinite_rows"], "model_row_evaluations": diag["model_row_evaluations"],
               "grad_norms": diag["grad_norms"], "robust_specs": robust.as_dict(),
               "optimizer_s": round(time.perf_counter() - t0, 3)}
    return cands[:limit], summary


def _median(values):
    values = sorted(values)
    if not values:
        return None
    m = len(values) // 2
    return values[m] if len(values) % 2 else 0.5 * (values[m - 1] + values[m])


def settings_record(settings: ParallelSettings) -> dict:
    return asdict(settings)
