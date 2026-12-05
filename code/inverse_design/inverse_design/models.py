"""Forward inference: frozen circuit_torch ensembles as differentiable, hash-checked torch modules.

File format (`ctorch final` / the freeze scripts, loadable with weights_only=True): task, features, targets,
threshold, model (recipe), preprocessing, member_state_dicts, member_run_ids.

Preprocessing reproduced exactly (circuit_torch.data.Preprocessor):
  inputs   x -> (log10(x) - x_mean) / x_scale           (train statistics)
  targets  z -> z * y_scale + y_mean -> 10**(.) where the target is log10 -> / target scale
Ensemble rule (circuit_torch.inference.Ensemble):
  classifier  mean of the members' sigmoid probabilities
  regressor   mean of the members' standardized outputs, then the inverse target transform
Everything is plain torch in float64, so gradients reach the physical inputs. The regressor is trained with
power in uW (scale 1e6); the transform returns watts.

Strict serial order (SerialChain): OP classifier (7 inputs) -> AC classifier (10 inputs) -> regressor (10
inputs). The AC classifier runs only on rows the OP gate accepted, the regressor only on rows both accepted.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch import nn

from .common import DC_FEATURES, FEATURES, OUTPUTS

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}
DTYPES = {"float64": torch.float64, "float32": torch.float32}


class IntegrityError(RuntimeError):
    """A model file does not match its recorded hash or contract."""


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Transform:
    """Training-time preprocessing in torch, so d(output)/d(input) survives. center/scale apply after the
    optional log10 of the listed columns."""

    def __init__(self, center, scale, log10_indices=()):
        self.center = torch.tensor(center, dtype=torch.float64)
        self.scale = torch.tensor(scale, dtype=torch.float64)
        self.log10_indices = tuple(log10_indices)
        if self.center.ndim != 1 or self.center.shape != self.scale.shape:
            raise ValueError("center and scale must be same-length 1D arrays")
        if not torch.isfinite(self.center).all() or not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("transform statistics must be finite, scales positive")

    def encode(self, raw: torch.Tensor) -> torch.Tensor:
        if raw.shape[-1] != len(self.center):
            raise ValueError("transform input dimension mismatch")
        x = raw.clone()
        if self.log10_indices:
            idx = list(self.log10_indices)
            x[..., idx] = torch.log10(x[..., idx].clamp_min(1e-30))
        return (x - self.center.to(x)) / self.scale.to(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != len(self.center):
            raise ValueError("transform output dimension mismatch")
        x = z * self.scale.to(z) + self.center.to(z)
        if self.log10_indices:
            idx = list(self.log10_indices)
            x = x.clone()
            x[..., idx] = torch.pow(10.0, x[..., idx])
        return x


class MLP(nn.Module):
    """Same structure and state_dict keys as circuit_torch.models.MLP."""

    def __init__(self, n_in, hidden, n_out, activation):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.act = ACTIVATIONS[activation]()

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = self.act(layer(x))
        return self.linears[-1](x)


class Ensemble(nn.Module):
    """Equal-weight ensemble on standardized inputs: P(class 1) for a classifier, standardized outputs for the
    regressor. member_outputs() exposes the members (disagreement)."""

    def __init__(self, members, kind):
        super().__init__()
        if kind not in ("classifier", "regressor") or not members:
            raise ValueError("Ensemble needs members and kind 'classifier' or 'regressor'")
        self.members = nn.ModuleList(members)
        self.kind = kind

    def member_outputs(self, z):
        outs = [m(z) for m in self.members]
        if self.kind == "classifier":
            outs = [torch.sigmoid(o.squeeze(-1)) for o in outs]
        return torch.stack(outs)

    def forward(self, z):
        return self.member_outputs(z).mean(0)


def target_transform(targets, y_mean, y_scale) -> Transform:
    """Standardized regressor outputs -> SI units in OUTPUTS order. For a log10 target, dividing by the report
    scale shifts the log-space center by log10(scale); otherwise it divides center and scale (exact)."""
    keys = tuple(t["key"] for t in targets)
    if keys != OUTPUTS:
        raise IntegrityError(f"regressor targets {keys} differ from {OUTPUTS}")
    center, scale, logs = [], [], []
    for i, (t, m, s) in enumerate(zip(targets, y_mean, y_scale)):
        k = float(t.get("scale", 1.0))
        if not (math.isfinite(k) and k > 0):
            raise IntegrityError(f"invalid target scale for {t['key']}")
        if t.get("log10"):
            center.append(float(m) - math.log10(k))
            scale.append(float(s))
            logs.append(i)
        else:
            center.append(float(m) / k)
            scale.append(float(s) / k)
    return Transform(center, scale, log10_indices=logs)


@dataclass
class LoadedEnsemble:
    path: Path
    sha256: str
    task: str
    features: tuple
    module: Ensemble
    x_transform: Transform
    y_transform: Transform | None
    recipe: dict
    member_run_ids: list
    stored_threshold: float | None

    def _as_input(self, x_raw):
        # float64 throughout; a float32 tensor has already lost precision, so it is refused, not upcast.
        if not torch.is_tensor(x_raw):
            return torch.as_tensor(x_raw, dtype=torch.float64)
        if x_raw.dtype in (torch.float32, torch.float16, torch.bfloat16):
            raise TypeError(f"physical inputs must be float64; got {x_raw.dtype}")
        return x_raw.to(torch.float64)

    def predict_raw(self, x_raw) -> torch.Tensor:
        """Differentiable: physical inputs -> P(class 1) or SI outputs."""
        out = self.module(self.x_transform.encode(self._as_input(x_raw)))
        return out if self.y_transform is None else self.y_transform.decode(out)

    def member_predictions(self, x_raw) -> torch.Tensor:
        """Per-member P(class 1) (M x N) or SI outputs (M x N x 4)."""
        out = self.module.member_outputs(self.x_transform.encode(self._as_input(x_raw)))
        return out if self.y_transform is None else self.y_transform.decode(out)


def load_ensemble(path, task: str, n_inputs: int, expected_sha256: str | None = None) -> LoadedEnsemble:
    """Load a `ctorch final` ensemble; refuse a file whose hash, task or features differ."""
    path = Path(path)
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise IntegrityError(f"{path}: SHA-256 {digest} differs from the recorded {expected_sha256}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    features = tuple(blob["features"])
    if blob["task"] != task:
        raise IntegrityError(f"{path.name}: task {blob['task']!r}, expected {task!r}")
    if features != (DC_FEATURES if n_inputs == 7 else FEATURES):
        raise IntegrityError(f"{path.name}: features {features}")
    prep, recipe = blob["preprocessing"], blob["model"]
    if prep.get("task") != task or recipe.get("dtype", "float64") != "float64":
        raise IntegrityError(f"{path.name}: preprocessing task or dtype mismatch")
    n_out = 1 if task == "classifier" else len(blob["targets"])
    members = []
    for state in blob["member_state_dicts"]:
        m = MLP(len(features), recipe["hidden"], n_out, recipe["activation"]).to(torch.float64)
        m.load_state_dict(state)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        members.append(m)
    x_transform = Transform(prep["x_mean"], prep["x_scale"], log10_indices=range(len(features)))
    y_transform = target_transform(blob["targets"], prep["y_mean"], prep["y_scale"]) if task == "regressor" else None
    return LoadedEnsemble(path, digest, task, features, Ensemble(members, task).eval(), x_transform, y_transform,
                          recipe, list(blob.get("member_run_ids", [])), blob.get("threshold"))


class SerialChain:
    """OP classifier -> AC classifier -> regressor with gate thresholds; differentiable `stages`."""

    def __init__(self, op: LoadedEnsemble, ac: LoadedEnsemble, regressor: LoadedEnsemble, *,
                 op_threshold: float, ac_threshold: float):
        if op.task != "classifier" or ac.task != "classifier" or regressor.task != "regressor":
            raise IntegrityError("SerialChain needs two classifiers and a regressor")
        if not all(0 < t < 1 for t in (op_threshold, ac_threshold)):
            raise ValueError("thresholds must be in (0, 1)")
        self.op, self.ac, self.regressor = op, ac, regressor
        self.op_threshold, self.ac_threshold = op_threshold, ac_threshold

    @staticmethod
    def _probability(p, n):
        p = p.reshape(n)
        if not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise FloatingPointError("invalid classifier probability")
        return p

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """P(OP valid) from the first seven inputs of an N x 10 batch."""
        if x.ndim != 2 or x.shape[-1] != 10:
            raise ValueError("x must be a 2D batch of ten physical inputs")
        return self._probability(self.op.module(self.op.x_transform.encode(x[:, :7])), len(x))

    def stages(self, x: torch.Tensor, op_threshold: float | None = None, ac_threshold: float | None = None):
        """(p_op, p_ac, accepted, y): strict gating; NaN marks a stage a row never reached."""
        op_t = self.op_threshold if op_threshold is None else op_threshold
        ac_t = self.ac_threshold if ac_threshold is None else ac_threshold
        if not 0 < op_t < 1 or not 0 < ac_t < 1:
            raise ValueError("thresholds must be strictly within (0,1)")
        p = self.classify(x)
        op_ok = p >= op_t
        pc = x.new_full((len(x),), float("nan"))
        accepted = op_ok.clone()
        if op_ok.any():
            pc[op_ok] = self._probability(self.ac.module(self.ac.x_transform.encode(x[op_ok])), int(op_ok.sum()))
            accepted = op_ok & (pc >= ac_t)
        y = x.new_full((len(x), 4), float("nan"))
        if accepted.any():
            y[accepted] = self.regressor.y_transform.decode(
                self.regressor.module(self.regressor.x_transform.encode(x[accepted])))
        return p, pc, accepted, y

    @torch.no_grad()
    def predict(self, designs, batch_size: int = 4096) -> list[dict]:
        """One record per design (10 physical inputs): p_op, p_ac (None if OP-rejected), performance (None
        unless both gates accept and the prediction is physical)."""
        designs = [tuple(float(v) for v in d) for d in designs]
        out = []
        for start in range(0, len(designs), batch_size):
            chunk = designs[start:start + batch_size]
            p, pc, accepted, y = self.stages(torch.tensor(chunk, dtype=torch.float64))
            for i in range(len(chunk)):
                perf = None
                if bool(accepted[i]):
                    vals = dict(zip(OUTPUTS, y[i].tolist()))
                    if all(math.isfinite(v) for v in vals.values()) and vals["ugbw_hz"] > 0 and vals["power_w"] > 0:
                        perf = vals
                out.append({"p_op": float(p[i]), "p_ac": float(pc[i]) if torch.isfinite(pc[i]) else None,
                            "performance": perf})
        return out


def load_chain(models_cfg: dict, root) -> SerialChain:
    """The three ensembles of a configuration's `models` section (paths relative to `root`), hash-checked."""
    root = Path(root)
    m = models_cfg
    op = load_ensemble(root / m["op_classifier"]["path"], "classifier", 7, m["op_classifier"]["sha256"])
    ac = load_ensemble(root / m["ac_classifier"]["path"], "classifier", 10, m["ac_classifier"]["sha256"])
    reg = load_ensemble(root / m["regressor"]["path"], "regressor", 10, m["regressor"]["sha256"])
    return SerialChain(op, ac, reg, op_threshold=float(m["op_classifier"]["threshold"]),
                       ac_threshold=float(m["ac_classifier"]["threshold"]))
