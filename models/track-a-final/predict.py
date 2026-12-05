"""Run the frozen Track A models: OP classifier -> AC classifier rev1 -> regressor model B.

Command line (CSV in, CSV out; the output file must not exist yet):

    python models/track-a-final/predict.py --input designs.csv --output predictions.csv
    python models/track-a-final/predict.py --input designs.csv --output strict.csv --op-threshold 0.9 --ac-threshold 0.9

Python (differentiable in the inputs, for gradient-based design):

    import sys; sys.path.insert(0, 'models/track-a-final')
    import torch
    from predict import FEATURES, load_models
    models = load_models()
    x = torch.tensor([[7.55, 5.53, 1.41, 6.14, 2.6, 3.255, 5.356, 5.0, 3.0, 10000.0]], dtype=torch.float64)
    p_op, p_ac, y = models.raw(x)            # ungated; y columns = OUTPUTS, in dB, Hz, deg, uW
    rows = models.predict(x)                 # gated, one dict per design

Needs only torch and the standard library. Before loading, each weight file's SHA-256 is checked against
manifest.json, and torch.load(weights_only=True) loads tensors and plain values only (no pickled code runs).
The math is the training code's (code/circuit_torch/circuit_torch/inference.py and data.py):
  inputs     log10(x), then (x - train mean) / train std
  classifier mean of the three members' sigmoid probabilities
  regressor  mean of the three members' standardized outputs -> * std + mean -> 10**(.) for log10 targets
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
FEATURES = ('W1_um', 'L1_um', 'W2_um', 'L2_um', 'W3_um', 'L3_um', 'Ibias_uA', 'C0_pF', 'C1_pF', 'R0_ohm')
OP_FEATURES = FEATURES[:7]
OUTPUTS = ('gain_db', 'ugbw_hz', 'phase_margin_deg', 'power_uw')
DEFAULT_THRESHOLD = 0.5          # the stored threshold of both classifiers
ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh}


class MLP(nn.Module):
    """Same layers and state_dict keys as circuit_torch.models.MLP."""

    def __init__(self, n_in, hidden, n_out, activation):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.act = ACTIVATIONS[activation]()

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = self.act(layer(x))
        return self.linears[-1](x)


class FrozenEnsemble:
    """One frozen three-member ensemble, in float64, with its training-time preprocessing."""

    def __init__(self, path, entry):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != entry['sha256']:
            raise RuntimeError(f'{path}: SHA-256 {digest} differs from manifest.json ({entry["sha256"]})')
        blob = torch.load(path, map_location='cpu', weights_only=True)
        if blob['task'] != entry['task'] or list(blob['features']) != list(entry['inputs']):
            raise RuntimeError(f'{path}: task or inputs differ from manifest.json')
        self.task, self.features, self.targets = blob['task'], tuple(blob['features']), blob['targets']
        prep, recipe = blob['preprocessing'], blob['model']
        f64 = dict(dtype=torch.float64)
        self.x_mean, self.x_scale = torch.tensor(prep['x_mean'], **f64), torch.tensor(prep['x_scale'], **f64)
        n_out = 1 if self.task == 'classifier' else len(self.targets)
        self.members = []
        for state in blob['member_state_dicts']:
            m = MLP(len(self.features), recipe['hidden'], n_out, recipe['activation']).to(torch.float64)
            m.load_state_dict(state)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.members.append(m)
        if self.task == 'regressor':
            self.y_mean, self.y_scale = torch.tensor(prep['y_mean'], **f64), torch.tensor(prep['y_scale'], **f64)
            self.log10 = [bool(t.get('log10')) for t in self.targets]

    def __call__(self, x):
        """x: N x len(features) float64 tensor of physical inputs (all > 0). Classifier: P(class 1), shape N.
        Regressor: N x 4 in report units (dB, Hz, deg, uW)."""
        z = (torch.log10(x) - self.x_mean) / self.x_scale
        outs = torch.stack([m(z) for m in self.members])
        if self.task == 'classifier':
            return torch.sigmoid(outs.squeeze(-1)).mean(0)
        s = outs.mean(0) * self.y_scale + self.y_mean
        return torch.stack([10 ** s[:, i] if lg else s[:, i] for i, lg in enumerate(self.log10)], dim=1)


class TrackAModels:
    """The three models in their serial order."""

    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        by_key = {e['key']: e for e in self.manifest['models']}
        self.op = FrozenEnsemble(folder / by_key['op_classifier']['file'], by_key['op_classifier'])
        self.ac = FrozenEnsemble(folder / by_key['ac_classifier']['file'], by_key['ac_classifier'])
        self.regressor = FrozenEnsemble(folder / by_key['regressor']['file'], by_key['regressor'])
        if self.op.features != OP_FEATURES or self.ac.features != FEATURES or self.regressor.features != FEATURES:
            raise RuntimeError('unexpected input order in a weight file')
        if tuple('power_uw' if t['key'] == 'power_w' else t['key'] for t in self.regressor.targets) != OUTPUTS:
            raise RuntimeError('unexpected regressor outputs')
        self.ranges = [e['train_input_range'] for e in self.manifest['models']]

    @staticmethod
    def _as_x(x):
        x = torch.as_tensor(x, dtype=torch.float64) if not torch.is_tensor(x) else x
        if x.dtype != torch.float64:
            raise TypeError(f'inputs must be float64, got {x.dtype}')
        if x.ndim != 2 or x.shape[1] != len(FEATURES):
            raise ValueError(f'inputs must be N x {len(FEATURES)} in the order {FEATURES}')
        return x

    def raw(self, x):
        """Ungated outputs of all three models for every row: (p_op, p_ac, y). Differentiable in x.
        The AC classifier and the regressor were trained only on OP-valid designs, so their outputs for
        designs the OP classifier rejects are extrapolation."""
        x = self._as_x(x)
        return self.op(x[:, :len(OP_FEATURES)]), self.ac(x), self.regressor(x)

    def outside_train_range(self, row):
        """Names of the inputs outside the min/max of the training rows of any model that uses them."""
        values = dict(zip(FEATURES, (float(v) for v in row)))
        return [f for f in FEATURES if any(f in r and not r[f][0] <= values[f] <= r[f][1] for r in self.ranges)]

    @torch.no_grad()
    def predict(self, x, op_threshold=DEFAULT_THRESHOLD, ac_threshold=DEFAULT_THRESHOLD):
        """Gated chain, one dict per row. A row passes a classifier when its probability is >= the threshold.
        p_ac is None when the OP classifier rejects the row; the performance is None unless both pass."""
        for t in (op_threshold, ac_threshold):
            if not 0 < t < 1:
                raise ValueError('thresholds must be strictly between 0 and 1')
        x = self._as_x(x)
        p_op, p_ac, y = self.raw(x)
        out = []
        for i in range(len(x)):
            op_pass = bool(p_op[i] >= op_threshold)
            ac_pass = op_pass and bool(p_ac[i] >= ac_threshold)
            out.append({'p_op': float(p_op[i]), 'p_ac': float(p_ac[i]) if op_pass else None,
                        'op_pass': op_pass, 'ac_pass': ac_pass if op_pass else None,
                        'performance': dict(zip(OUTPUTS, map(float, y[i]))) if ac_pass else None,
                        'outside_train_range': self.outside_train_range(x[i].tolist())})
        return out


def load_models(folder=HERE):
    return TrackAModels(folder)


def read_designs(path):
    """CSV with the ten FEATURES columns (physical units, all > 0). design_id is kept; other columns are ignored."""
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = [c for c in FEATURES if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'{path}: missing columns {missing}; need exactly these names: {", ".join(FEATURES)}')
        ids, rows = [], []
        for n, r in enumerate(reader, start=2):
            try:
                vals = [float(r[c]) for c in FEATURES]
            except (TypeError, ValueError):
                raise ValueError(f'{path}, line {n}: a feature value is empty or not a number') from None
            if not all(math.isfinite(v) and v > 0 for v in vals):
                raise ValueError(f'{path}, line {n}: every input must be a finite number > 0')
            ids.append(r.get('design_id') or str(n - 1))
            rows.append(vals)
    if not rows:
        raise ValueError(f'{path}: no designs')
    return ids, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--input', required=True, help='CSV with columns ' + ','.join(FEATURES))
    ap.add_argument('--output', required=True, help='CSV to write; must not exist')
    ap.add_argument('--op-threshold', type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument('--ac-threshold', type=float, default=DEFAULT_THRESHOLD)
    a = ap.parse_args(argv)
    out = Path(a.output)
    if out.exists():
        sys.exit(f'{out} already exists; choose a new output file')
    ids, rows = read_designs(a.input)
    models = load_models()
    preds = models.predict(rows, a.op_threshold, a.ac_threshold)
    with out.open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['design_id', *FEATURES, 'p_op', 'p_ac', 'op_pass', 'ac_pass', *OUTPUTS, 'outside_train_range'])
        for i, v, p in zip(ids, rows, preds):
            perf = p['performance'] or {}
            w.writerow([i, *(repr(x) for x in v), repr(p['p_op']), '' if p['p_ac'] is None else repr(p['p_ac']),
                        int(p['op_pass']), '' if p['ac_pass'] is None else int(p['ac_pass']),
                        *(repr(perf[k]) if k in perf else '' for k in OUTPUTS), ';'.join(p['outside_train_range'])])
    n_op = sum(p['op_pass'] for p in preds)
    n_both = sum(bool(p['ac_pass']) for p in preds)
    n_out = sum(bool(p['outside_train_range']) for p in preds)
    print(f'{len(preds)} designs: {n_op} pass the OP classifier (p >= {a.op_threshold}), {n_both} pass both '
          f'(AC p >= {a.ac_threshold}) and get performance; {n_out} have inputs outside the training range. '
          f'Wrote {out}')


if __name__ == '__main__':
    main()
