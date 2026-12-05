"""ONE-TIME test evaluation of the pooled-data classifier ensemble (frozen 2026-11-08 recipe, threshold 0.5).

Reports the two test subsets separately, per the 2026-11-20 split decision:
  - v3-test (750 designs): never loaded before -> the clean estimate;
  - v2-test (750 designs): evaluated once for the 2026-11-08 classifier -> NOT a fresh holdout, shown for reference.
Refuses to run if a result already exists here or in runs/.../final/, so the test split is evaluated once.
(`ctorch final --evaluate-test` is not used: it does not separate the subsets and its warning refers to v1.)

  .venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/evaluate_test.py
"""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
from circuit_torch.cli import load_config  # noqa: E402
from circuit_torch.data import load_task  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import classifier_metrics  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3_10000.json'
ENSEMBLE = ROOT / 'runs/nmcnr-v2v3-10000-torch/final/classifier_ensemble.pt'
OUT_LOCAL = HERE / 'test_metrics.json'
OUT_RUNS = ROOT / 'runs/nmcnr-v2v3-10000-torch/final/classifier_test_metrics.json'
THRESHOLD = 0.5  # 2026-11-08 project decision, unchanged


def metrics(y, p):
    m = classifier_metrics(y, p, THRESHOLD)
    tp, tn, fp, fn = m['tp'], m['tn'], m['fp_invalid_accepted'], m['fn_valid_rejected']
    m.update({'recall': tp / (tp + fn), 'specificity': tn / (tn + fp), 'f1': 2 * tp / (2 * tp + fp + fn),
              'errors': fp + fn, 'n': int(len(p))})
    return m


def main():
    for p in (OUT_LOCAL, OUT_RUNS):
        if p.exists():
            raise SystemExit(f'{p} exists; the test split is evaluated once.')
    cfg = load_config(CONFIG)
    test = load_task('classifier', cfg['tasks']['classifier'], cfg['data'], ROOT, ('test',)).splits['test']
    ens = Ensemble(ENSEMBLE)
    p = ens.raw_outputs(test.x_raw)
    ids = np.array(test.design_id)
    subsets = {'v3_test_clean': np.char.startswith(ids.astype(str), 'v3-'),
               'v2_test_previously_used': np.char.startswith(ids.astype(str), 'v2-')}
    assert subsets['v3_test_clean'].sum() + subsets['v2_test_previously_used'].sum() == len(ids)
    result = {
        'task': 'classifier', 'split': 'test', 'threshold': THRESHOLD,
        'evaluated_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'note': ('first and only evaluation of the pooled test split. v3_test_clean had never been loaded; '
                 'v2_test_previously_used was evaluated once on 2026-11-08 and is not a fresh holdout.'),
        'ensemble': str(ENSEMBLE.relative_to(ROOT)).replace('\\', '/'),
        'ensemble_sha256': hashlib.sha256(ENSEMBLE.read_bytes()).hexdigest(),
        'member_run_ids': ens.member_run_ids, 'model': ens.model_cfg,
        'metrics': {name: metrics(test.y[mask], p[mask]) for name, mask in subsets.items()}}
    text = json.dumps(result, indent=2) + '\n'
    OUT_RUNS.write_text(text)
    OUT_LOCAL.write_text(text)
    with open(HERE / 'test_errors.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'subset', 'true_op_label', 'p_valid_ensemble', 'error_type'])
        for i in range(len(p)):
            pred = int(p[i] >= THRESHOLD)
            if pred != int(test.y[i]):
                sub = 'v3_test_clean' if ids[i].startswith('v3-') else 'v2_test_previously_used'
                w.writerow([ids[i], sub, int(test.y[i]), float(p[i]), 'invalid_accepted' if pred else 'valid_rejected'])
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
