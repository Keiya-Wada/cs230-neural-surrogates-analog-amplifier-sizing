"""Gradient-based inverse design: multi-start Adam on the ten physical inputs, network weights frozen.

The loss runs through the strict serial chain at every step, and each start is in one of three modes,
decided by the gates at its current point:
  OP recovery    P(OP valid) below its target: OP feasibility penalty - log p; only the 7 DC inputs move
                 (C0/C1/R0 and their Adam moments are frozen for that row)
  AC recovery    OP passes, P(AC acceptable) below its target: OP + AC feasibility penalties
  performance    both gates pass: gate penalties + specification violations + objective + trust penalty
A warm-up first maximizes P(OP valid). Each start keeps its best state, ranked by gate status, then exact
(tightened) specifications, then loss. Best states are snapped to the generator grids, re-evaluated, and
`propose` keeps the distinct ones that still pass both optimizer targets and the tightened specifications.
The trust penalty (distance to the nearest TRAIN design beyond a radius, in [0,1] design coordinates) is a
heuristic against extrapolation, not an uncertainty estimate. Results are predictions, not verified circuits.

Port of circuit_design_workflow's gradient_engine.InverseCircuitDesigner and surrogates.GradientOptimizer.
The area proxy (common.area_um2) was added on 2026-12-02 for the benchmark:
an optional exact area limit (`max_area_um2`, a hinge penalty like the power limit, no margin) and the
objectives 'max_gain' and 'min_area'. Without an area limit and with the earlier objectives, every computation
is the same as before.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .common import (AREA_MULTIPLICITY, AREA_OVERHEAD_UM, AREA_UM2_PER_OHM, AREA_UM2_PER_PF, FEATURES, OUTPUTS,
                     Margins, Specs, area_um2, identity, snap_value)
from .models import SerialChain

OBJECTIVES = ("min_power", "max_ugbw", "feasible", "max_gain", "min_area")


def area_torch(x: torch.Tensor) -> torch.Tensor:
    """The area proxy (common.area_um2) of physical designs [..., 10] in FEATURES order, differentiable."""
    m1, m2, m3 = AREA_MULTIPLICITY
    o = AREA_OVERHEAD_UM
    return (m1 * x[..., 0] * (x[..., 1] + o) + m2 * x[..., 2] * (x[..., 3] + o) + m3 * x[..., 4] * (x[..., 5] + o)
            + AREA_UM2_PER_PF * (x[..., 7] + x[..., 8]) + AREA_UM2_PER_OHM * x[..., 9])


@dataclass(frozen=True)
class ParameterBound:
    name: str
    low: float
    high: float
    log_space: bool = True
    grid_step: Optional[float] = None

    def __post_init__(self):
        if not self.high > self.low or (self.log_space and self.low <= 0):
            raise ValueError(f"invalid bounds for {self.name}")
        if self.grid_step is not None and self.grid_step <= 0:
            raise ValueError(f"grid step must be positive: {self.name}")


class DesignSpace:
    """Maps [0,1] design coordinates to bounded physical units (log space for every input by default)."""

    def __init__(self, bounds: Sequence[ParameterBound]):
        self.bounds = tuple(bounds)
        if tuple(b.name for b in self.bounds) != FEATURES:
            raise ValueError(f"bounds must be in order: {FEATURES}")

    @classmethod
    def from_config(cls, cfg: dict) -> "DesignSpace":
        return cls([ParameterBound(k, float(b["low"]), float(b["high"]), bool(cfg.get("log_space", True)),
                                   b.get("grid")) for k, b in cfg["bounds"].items()])

    def decode(self, q: torch.Tensor) -> torch.Tensor:
        columns = []
        for i, b in enumerate(self.bounds):
            f = q[..., i].clamp(0.0, 1.0)
            if b.log_space:
                value = b.low * torch.exp(f * torch.log(f.new_tensor(b.high / b.low)))
            else:
                value = b.low + f * (b.high - b.low)
            columns.append(value)
        return torch.stack(columns, dim=-1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        columns = []
        for i, b in enumerate(self.bounds):
            xi = x[..., i]
            if b.log_space:
                value = torch.log((xi / b.low).clamp_min(1e-30)) / torch.log(xi.new_tensor(b.high / b.low))
            else:
                value = (xi - b.low) / (b.high - b.low)
            columns.append(value.clamp(0, 1))
        return torch.stack(columns, dim=-1)

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Snap to the generator grids, clipped to the grid-aligned bounds (`canonical` gives exact floats)."""
        columns = []
        for i, b in enumerate(self.bounds):
            xi, low, high = x[..., i], b.low, b.high
            if b.grid_step is not None:
                xi = torch.round(xi / b.grid_step) * b.grid_step
                low = math.ceil(b.low / b.grid_step - 1e-9) * b.grid_step
                high = math.floor(b.high / b.grid_step + 1e-9) * b.grid_step
            columns.append(xi.clamp(low, high))
        return torch.stack(columns, dim=-1)

    def canonical(self, values: Sequence[float]) -> tuple[float, ...]:
        """Exact grid-snapped Python floats (the generator's `_snap`), inside the bounds."""
        return tuple(snap_value(v, b.grid_step, b.low, b.high) for v, b in zip(values, self.bounds))

    def contains(self, values: Sequence[float], tol: float = 1e-12) -> bool:
        return all(b.low * (1 - tol) <= v <= b.high * (1 + tol) for v, b in zip(values, self.bounds))

    @property
    def grids(self) -> dict:
        return {b.name: b.grid_step for b in self.bounds}


def nearest_anchor_distance(q: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """min over anchors of ||q - a||, differentiable w.r.t. q: the nearest anchor is found without autograd and
    only the distance to it is differentiated (same value and gradient as cdist().min almost everywhere)."""
    with torch.no_grad():
        idx = torch.cdist(q.detach(), anchors).argmin(dim=1)
    diff = q - anchors[idx]
    return torch.sqrt((diff * diff).sum(dim=1).clamp_min(1e-30))


@dataclass(frozen=True)
class DesignGoal:
    min_gain_db: Optional[float] = None
    min_ugbw_hz: Optional[float] = None
    min_phase_margin_deg: Optional[float] = None
    max_power_w: Optional[float] = None
    min_op_probability: float = 0.9
    min_ac_probability: float = 0.9
    objective: str = "min_power"           # one of OBJECTIVES
    power_scale_w: float = 100e-6          # numerical loss normalization, NOT a circuit limit
    bandwidth_scale_hz: float = 1e6        # numerical loss normalization, NOT a circuit limit
    max_area_um2: Optional[float] = None   # exact area-proxy limit (common.area_um2); None = no limit
    area_scale_um2: float = 1000.0         # numerical loss normalization ('min_area'), NOT a circuit limit
    gain_scale_db: float = 10.0            # numerical loss normalization ('max_gain'), NOT a circuit limit

    def __post_init__(self):
        if not (0 < self.min_op_probability < 1 and 0 < self.min_ac_probability < 1):
            raise ValueError("probability targets must be within (0,1)")
        if self.objective not in OBJECTIVES:
            raise ValueError("unknown design objective")
        if self.max_area_um2 is not None and not self.max_area_um2 > 0:
            raise ValueError("max_area_um2 must be positive")


class InverseDesigner:
    def __init__(self, chain: SerialChain, space: DesignSpace, goal: DesignGoal,
                 trusted_train_designs=None, trust_radius: float = 0.40):
        """trusted_train_designs: N x 10 physical TRAIN designs (OP-valid, measured) for the trust penalty."""
        if trust_radius <= 0:
            raise ValueError("trust_radius must be positive")
        self.chain, self.space, self.goal, self.trust_radius = chain, space, goal, trust_radius
        self.trusted_q = None
        if trusted_train_designs is not None:
            anchor = torch.as_tensor(trusted_train_designs, dtype=torch.float64)
            if anchor.ndim != 2 or anchor.shape[1] != 10 or len(anchor) == 0:
                raise ValueError("trusted_train_designs must be nonempty N x 10")
            self.trusted_q = space.encode(anchor).detach()
            self.trusted_dc_q = self.trusted_q[:, :7].contiguous()

    def _terms(self, q: torch.Tensor):
        x = self.space.decode(q)
        g = self.goal
        p, pc, accepted, y = self.chain.stages(x, g.min_op_probability, g.min_ac_probability)
        op_ok = p >= g.min_op_probability
        # Rows the OP gate rejects get no performance loss: they recover OP feasibility only.
        op_violation = F.relu((g.min_op_probability - p) / 0.05) ** 2
        loss = 25.0 * op_violation - torch.log(p.clamp_min(1e-8))
        violation = op_violation.clone()
        if op_ok.any():
            ac_violation = F.relu((g.min_ac_probability - pc[op_ok]) / 0.05) ** 2
            loss = loss.clone()
            loss[op_ok] = loss[op_ok] + 25 * ac_violation - torch.log(pc[op_ok].clamp_min(1e-8))
            violation[op_ok] = ac_violation
        if accepted.any():
            gain, bw, pm, power = y[accepted].unbind(dim=-1)
            perf = torch.zeros_like(gain)
            if g.min_gain_db is not None:
                perf = perf + F.relu((g.min_gain_db - gain) / 10.) ** 2
            if g.min_ugbw_hz is not None:
                perf = perf + F.relu((g.min_ugbw_hz - bw) / g.min_ugbw_hz) ** 2
            if g.min_phase_margin_deg is not None:
                perf = perf + F.relu((g.min_phase_margin_deg - pm) / 20.) ** 2
            if g.max_power_w is not None:
                perf = perf + F.relu((power - g.max_power_w) / g.max_power_w) ** 2
            if g.max_area_um2 is not None:
                perf = perf + F.relu((area_torch(x[accepted]) - g.max_area_um2) / g.max_area_um2) ** 2
            perf = perf + 10 * F.relu(0.001 - bw / g.bandwidth_scale_hz) ** 2
            perf = perf + 10 * F.relu(0.001 - power / g.power_scale_w) ** 2
            if g.objective == "min_power":
                objective = power / g.power_scale_w
            elif g.objective == "max_ugbw":
                objective = -bw / g.bandwidth_scale_hz
            elif g.objective == "max_gain":
                objective = -gain / g.gain_scale_db
            elif g.objective == "min_area":
                objective = area_torch(x[accepted]) / g.area_scale_um2
            else:
                objective = torch.zeros_like(power)
            trust = torch.zeros_like(perf)
            if self.trusted_q is not None:
                d = nearest_anchor_distance(q[accepted], self.trusted_q)
                trust = F.relu((d - self.trust_radius) / self.trust_radius) ** 2
            loss = loss.clone()
            loss[accepted] = loss[accepted] + 25.0 * perf + 0.05 * objective + 5.0 * trust
            violation[accepted] = perf
        return loss, violation, p, pc, accepted, y, x

    def _is_feasible(self, p: float, pred: dict, area: Optional[float] = None) -> bool:
        g = self.goal
        return bool(p >= g.min_op_probability and pred["ugbw_hz"] > 0 and pred["power_w"] > 0
                    and (g.min_gain_db is None or pred["gain_db"] >= g.min_gain_db)
                    and (g.min_ugbw_hz is None or pred["ugbw_hz"] >= g.min_ugbw_hz)
                    and (g.min_phase_margin_deg is None or pred["phase_margin_deg"] >= g.min_phase_margin_deg)
                    and (g.max_power_w is None or pred["power_w"] <= g.max_power_w)
                    and (g.max_area_um2 is None or (area is not None and area <= g.max_area_um2)))

    def _rank(self, p, accepted, y, x) -> torch.Tensor:
        """0 specs met, 1 both gates pass, 2 AC rejected, 3 OP rejected."""
        rank = torch.full_like(p, 3, dtype=torch.long)
        rank[p >= self.goal.min_op_probability] = 2
        rank[accepted] = 1
        for i in accepted.nonzero(as_tuple=True)[0].tolist():
            area = float(area_torch(x[i])) if self.goal.max_area_um2 is not None else None
            if self._is_feasible(float(p[i]), dict(zip(OUTPUTS, y[i].tolist())), area):
                rank[i] = 0
        return rank

    def optimize(self, n_starts: int = 64, warmup_steps: int = 70, steps: int = 350, lr: float = 0.025,
                 seed: int = 7, initial_designs=None) -> list[dict]:
        """Multi-start Adam on the [0,1] design coordinates. Returns every start's best canonical state,
        sorted (predicted feasible first, then gates, then loss). Predictions, not verified circuits."""
        if n_starts < 1 or steps < 1 or warmup_steps < 0 or lr <= 0:
            raise ValueError("invalid optimizer settings")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        q0 = torch.rand(n_starts, 10, generator=rng, dtype=torch.float64)
        seeds = initial_designs
        if seeds is None and self.trusted_q is not None:
            seeds = self.space.decode(self.trusted_q)
        if seeds is not None:
            starts = torch.as_tensor(seeds, dtype=torch.float64)
            if starts.ndim != 2 or starts.shape[1] != 10 or len(starts) == 0:
                raise ValueError("initial_designs must be a nonempty N x 10 array")
            n = min(n_starts, len(starts))
            index = torch.randperm(len(starts), generator=rng)[:n]
            q0[:n] = self.space.encode(starts[index])

        q = torch.nn.Parameter(q0.clone())
        opt = torch.optim.Adam([q], lr=lr)
        for _ in range(warmup_steps):                      # feasibility seeking: P(OP valid) only
            opt.zero_grad()
            p = self.chain.classify(self.space.decode(q))
            warmup_loss = -torch.log(p.clamp_min(1e-8))
            if self.trusted_q is not None:
                d = nearest_anchor_distance(q[:, :7], self.trusted_dc_q)
                warmup_loss = warmup_loss + F.relu(d - self.trust_radius) ** 2 * 5
            warmup_loss.mean().backward()
            opt.step()
            with torch.no_grad():
                q.clamp_(0, 1)

        opt = torch.optim.Adam([q], lr=lr)                 # reset the warm-up momentum
        best_q = q.detach().clone()
        with torch.no_grad():
            best_loss, _, p, _, accepted, y, xd = self._terms(q)
            best_rank = self._rank(p, accepted, y, xd)
        for _ in range(steps):
            opt.zero_grad()
            loss, _, p, _, _, _, _ = self._terms(q)
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("surrogate produced a non-finite loss")
            rejected = p.detach() < self.goal.min_op_probability
            previous_rc = q.detach()[rejected, 7:].clone()
            loss.mean().backward()
            opt.step()
            with torch.no_grad():
                # Adam momentum from earlier valid iterations must not move C0/C1/R0 on OP-rejected rows.
                q[rejected, 7:] = previous_rc
                for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if name in opt.state[q]:
                        opt.state[q][name][rejected, 7:] = 0
                q.clamp_(0, 1)
                candidate_loss, _, p, _, accepted, y, xd = self._terms(q)
                rank = self._rank(p, accepted, y, xd)
                improved = (rank < best_rank) | ((rank == best_rank) & (candidate_loss < best_loss))
                best_loss = torch.where(improved, candidate_loss, best_loss)
                best_rank = torch.where(improved, rank, best_rank)
                best_q = torch.where(improved[:, None], q.detach(), best_q)

        # Grid projection through Python floats (the exact values the netlist renders), then re-evaluation.
        with torch.no_grad():
            snapped = self.space.quantize(self.space.decode(best_q))
            final_x = torch.tensor([self.space.canonical(row) for row in snapped.tolist()], dtype=torch.float64)
            losses, violations, probs, pc, passed, predictions, _ = self._terms(self.space.encode(final_x))
            rows = []
            for i in range(n_starts):
                p = float(probs[i])
                accepted = bool(passed[i])
                pred = {name: float(predictions[i, j]) for j, name in enumerate(OUTPUTS)} if accepted else None
                area = area_um2(final_x[i].tolist()) if self.goal.max_area_um2 is not None else None
                rows.append({"inputs": [float(v) for v in final_x[i]], "predictions": pred, "p_op": p,
                             "p_ac": float(pc[i]) if torch.isfinite(pc[i]) else None,
                             "op_ok": p >= self.goal.min_op_probability, "passed_gates": accepted,
                             "predicted_feasible": accepted and self._is_feasible(p, pred, area),
                             "violation": float(violations[i]), "score": float(losses[i])})
        rows.sort(key=lambda r: (not r["predicted_feasible"], not r["passed_gates"], not r["op_ok"],
                                 r["violation"] > 1e-10, r["score"]))
        return rows


@dataclass(frozen=True)
class OptimizerSettings:
    n_starts: int = 64
    warmup_steps: int = 70
    steps: int = 350
    lr: float = 0.025
    objective: str = "min_power"
    trust_radius: float = 0.40
    min_op_probability: float = 0.9      # optimizer targets; never looser than the gate thresholds
    min_ac_probability: float = 0.9


def propose(chain: SerialChain, space: DesignSpace, specs: Specs, *, settings: OptimizerSettings,
            margins: Margins, anchors, seeds=None, seed: int = 7, limit: int = 10) -> tuple[list[dict], dict]:
    """Up to `limit` distinct candidates predicted to pass both optimizer targets and the margin-tightened
    specifications, best first, plus a summary of the run. Candidates are canonical (on the generator grids)."""
    if settings.min_op_probability < chain.op_threshold or settings.min_ac_probability < chain.ac_threshold:
        raise ValueError("optimizer probability targets may not be looser than the gate thresholds")
    robust = specs.tightened(margins)
    goal = DesignGoal(robust.min_gain_db, robust.min_ugbw_hz, robust.min_phase_margin_deg, robust.max_power_w,
                      settings.min_op_probability, settings.min_ac_probability, settings.objective,
                      max_area_um2=robust.max_area_um2)
    engine = InverseDesigner(chain, space, goal, trusted_train_designs=anchors, trust_radius=settings.trust_radius)
    rows = engine.optimize(settings.n_starts, settings.warmup_steps, settings.steps, settings.lr, seed,
                           initial_designs=seeds)
    feasible = [r for r in rows if r["predicted_feasible"]]
    designs = [space.canonical(r["inputs"]) for r in feasible]
    kept = [(r, d) for r, d in zip(feasible, designs) if space.contains(d)]
    unique = {}
    for (row, design), pred in zip(kept, chain.predict([d for _, d in kept])):   # re-check at the canonical design
        y = pred["performance"]
        if y is not None and specs.max_area_um2 is not None:
            y = {**y, "area_um2": area_um2(design)}
        if (y is not None and robust.meets(y) and specs.meets(y) and pred["p_op"] >= settings.min_op_probability
                and pred["p_ac"] is not None and pred["p_ac"] >= settings.min_ac_probability):
            unique.setdefault(identity(design), {"inputs": dict(zip(FEATURES, design)), "p_op": pred["p_op"],
                                                 "p_ac": pred["p_ac"], "predicted": y, "score": row["score"],
                                                 "variant_id": identity(design), "design_id": identity(design[:7])})
    summary = {"starts": len(rows), "predicted_feasible": len(feasible), "outside_space": len(feasible) - len(kept),
               "unique_recommendable": len(unique), "robust_specs": robust.as_dict()}
    return list(unique.values())[:limit], summary
