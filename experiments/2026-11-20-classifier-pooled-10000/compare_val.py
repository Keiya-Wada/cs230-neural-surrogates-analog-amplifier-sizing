"""Validation-only comparison: the pooled-data ensemble (10k) vs the frozen 2026-11-08 ensemble (5k), same recipe.

Both ensembles are scored on the pooled validation split (v2-val + v3-val, 1,500 designs), overall and per source.
v2-val was the 5k model's own validation set; v3-val is new to both models. Also reports each member seed.
Never loads test. Writes val_comparison.json, val_comparison.csv and val_probabilities.csv here.

  .venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/compare_val.py
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
from circuit_torch.cli import load_config  # noqa: E402
from circuit_torch.data import load_task  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import classifier_metrics  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3_10000.json'
MODELS = {'pooled_10k': ROOT / 'runs/nmcnr-v2v3-10000-torch/final/classifier_ensemble.pt',
          'frozen_5k': ROOT / 'runs/nmcnr-v2-5000-torch/final/classifier_ensemble.pt'}
THRESHOLD = 0.5


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def score(y, p):
    m = classifier_metrics(y, p, THRESHOLD)
    m['errors'] = m['fp_invalid_accepted'] + m['fn_valid_rejected']
    m['n'] = int(len(y))
    m['error_rate_wilson95'] = wilson(m['errors'], m['n'])
    return m


def member_probs(ens, x):
    """P(valid) of each ensemble member separately (the ensemble output is their mean)."""
    xt = torch.as_tensor(ens.prep.x(np.asarray(x, float)), dtype=ens.dtype)
    return [torch.sigmoid(m(xt).squeeze(-1)).numpy() for m in ens.members]


def main():
    cfg = load_config(CONFIG)
    val = load_task('classifier', cfg['tasks']['classifier'], cfg['data'], ROOT, ('train', 'val')).splits['val']
    ids = np.array(val.design_id).astype(str)
    subsets = {'pooled_val': np.ones(len(ids), bool), 'v2_val': np.char.startswith(ids, 'v2-'),
               'v3_val': np.char.startswith(ids, 'v3-')}
    report, rows, probs = {'threshold': THRESHOLD, 'split': 'val', 'subsets_n': {k: int(v.sum()) for k, v in subsets.items()},
                           'models': {}}, [], {}
    for name, path in MODELS.items():
        ens = Ensemble(path)
        p = ens.raw_outputs(val.x_raw)
        probs[name] = p
        entry = {'ensemble': {s: score(val.y[mask], p[mask]) for s, mask in subsets.items()},
                 'members': {}, 'member_run_ids': ens.member_run_ids,
                 'ensemble_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        mp = member_probs(ens, val.x_raw)
        assert np.allclose(np.mean(mp, axis=0), p, atol=1e-12)  # the member mean reproduces the ensemble
        for rid, pm in zip(ens.member_run_ids, mp):
            entry['members'][rid] = {s: score(val.y[mask], pm[mask]) for s, mask in subsets.items()}
        report['models'][name] = entry
        for who, res in [('ensemble', entry['ensemble'])] + list(entry['members'].items()):
            for s, m in res.items():
                rows.append({'model': name, 'member': who, 'subset': s, 'n': m['n'], 'errors': m['errors'],
                             'fp_invalid_accepted': m['fp_invalid_accepted'], 'fn_valid_rejected': m['fn_valid_rejected'],
                             'accuracy': round(m['accuracy'], 5), 'bce': round(m['bce'], 5),
                             'precision': round(m['precision'], 5), 'valid_retention': round(m['valid_retention'], 5)})
    (HERE / 'val_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    with open(HERE / 'val_comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(HERE / 'val_probabilities.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'true_op_label', 'p_valid_pooled_10k', 'p_valid_frozen_5k'])
        for i in range(len(ids)):
            w.writerow([ids[i], int(val.y[i]), f"{probs['pooled_10k'][i]:.6g}", f"{probs['frozen_5k'][i]:.6g}"])
    for name, entry in report['models'].items():
        for s, m in entry['ensemble'].items():
            print(f"{name:<10} {s:<10} n={m['n']:<5} errors {m['errors']:>3} (FP {m['fp_invalid_accepted']}, FN {m['fn_valid_rejected']})"
                  f"  acc {m['accuracy']:.4f}  bce {m['bce']:.4f}")


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    main()
