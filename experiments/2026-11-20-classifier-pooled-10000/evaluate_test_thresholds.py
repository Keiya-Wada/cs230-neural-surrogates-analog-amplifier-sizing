"""ONE-TIME test evaluation of the pooled OP classifier at four thresholds (2026-12-03).

This supersedes evaluate_test.py, which was committed on 2026-11-20 and never run. It runs one test
evaluation of each classifier, at thresholds 0.3/0.5/0.7/0.9 with precision reported
(false positives matter most for design).

It uses the same model, test data and subsets as evaluate_test.py, with three additions:
  - the thresholds 0.3, 0.7 and 0.9 next to the stored 0.5;
  - an 'all' subset;
  - every test probability saved, so the test split never has to be read again.
The thresholds are fixed here, before any test row is loaded:
  - 0.5 is the stored gate threshold (project decision, 2026-11-08, unchanged);
  - 0.9 is the probability inverse design requires of its candidates;
  - 0.3 and 0.7 complete the report table.
Nothing is selected or tuned on these numbers.

Test subsets (per the 2026-11-20 split decision):
  - v3_test_clean (750 designs): never loaded for any OP classifier. Model B's test evaluation (2026-11-27) loaded the
    regressor rows of v3-test's OP-valid designs, which implies their OP label. This model was frozen on 2026-11-20,
    and no choice about it has been made since.
  - v2_test_previously_used (750 designs): evaluated once, on 2026-11-08, for the earlier 5k classifier.

  --check-val  runs the identical pipeline on the validation split of the train/val copy (no test row exists there),
               checks it against the recorded validation results, and writes nothing.
  (no flag)    the one test evaluation. Refuses if any of its outputs, or evaluate_test.py's, already exist.

  .venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/evaluate_test_thresholds.py --check-val
  .venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/evaluate_test_thresholds.py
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
import torch  # noqa: E402
from circuit_torch.cli import load_config  # noqa: E402
from circuit_torch.data import load_task  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import classifier_metrics  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3_10000.json'
FULL = ROOT / 'data/generated/pooled_nmcnr_v2_v3_10000'
TRAINVAL = ROOT / 'data/generated/pooled_nmcnr_v2_v3_10000_trainval'
ENSEMBLE = ROOT / 'runs/nmcnr-v2v3-10000-torch/final/classifier_ensemble.pt'
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
STORED = 0.5
OUT_JSON, OUT_PROB, OUT_ERR = HERE / 'test_metrics.json', HERE / 'test_probabilities.csv', HERE / 'test_errors.csv'
OUT_RUNS = ROOT / 'runs/nmcnr-v2v3-10000-torch/final/classifier_test_metrics.json'
SUBSET_STATUS = {
    'all': 'all 1,500 test designs',
    'v3_test_clean': ("never loaded for any OP classifier; model B's 2026-11-27 test read the regressor rows of its "
                      'OP-valid designs; no OP-classifier choice since this model was frozen on 2026-11-20'),
    'v2_test_previously_used': 'evaluated once on 2026-11-08 for the earlier 5k classifier; not a fresh holdout'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def metrics(y, p):
    """Threshold-free BCE plus, per threshold, the confusion counts, precision and accuracy (1 = OP-valid)."""
    out = {'n': int(len(y)), 'n_valid': int((y == 1).sum()), 'n_invalid': int((y == 0).sum()),
           'bce': classifier_metrics(y, p, STORED)['bce'], 'by_threshold': {}}
    for t in THRESHOLDS:
        m = classifier_metrics(y, p, t)
        fa, fr = m['fp_invalid_accepted'], m['fn_valid_rejected']
        out['by_threshold'][str(t)] = {
            'accepted': m['tp'] + fa, 'tp': m['tp'], 'tn': m['tn'], 'false_accepts': fa, 'false_rejects': fr,
            'errors': fa + fr, 'accuracy': m['accuracy'], 'precision': m['precision'],
            'false_accept_rate_of_invalid': m['false_acceptance_rate'], 'valid_kept': m['valid_retention'],
            'error_rate_wilson95': wilson(fa + fr, len(y))}
    return out


def member_probabilities(ens, x_raw):
    x = torch.as_tensor(ens.prep.x(np.asarray(x_raw, float)), dtype=ens.dtype)
    with torch.no_grad():
        pm = np.stack([torch.sigmoid(m(x).squeeze(-1)).numpy() for m in ens.members])
    p = ens.raw_outputs(x_raw)
    assert np.allclose(p, pm.mean(0), rtol=0, atol=1e-12), 'ensemble is not the member mean'
    return p, pm


def subsets(ids):
    ids = np.asarray(ids).astype(str)
    s = {'all': np.ones(len(ids), bool), 'v3_test_clean': np.char.startswith(ids, 'v3-'),
         'v2_test_previously_used': np.char.startswith(ids, 'v2-')}
    assert s['v3_test_clean'].sum() + s['v2_test_previously_used'].sum() == len(ids)
    return s


def show(res):
    for name, m in res.items():
        print(f'{name} (n={m["n"]}, valid {m["n_valid"]}, invalid {m["n_invalid"]}, BCE {m["bce"]:.4f})')
        for t, r in m['by_threshold'].items():
            print(f'  t={t}: precision {100 * r["precision"]:.2f}%  false accepts {r["false_accepts"]}  '
                  f'false rejects {r["false_rejects"]}  accuracy {100 * r["accuracy"]:.2f}%')


def provenance(cfg, ens):
    """Frozen model, unchanged data: checked before anything is loaded."""
    recorded = json.loads((HERE / 'val_comparison.json').read_text())['models']['pooled_10k']['ensemble_sha256']
    assert sha(ENSEMBLE) == recorded, 'ensemble differs from the one scored on validation; refusing'
    tcfg = cfg['tasks']['classifier']
    selected = json.loads((HERE / 'selection_classifier.json').read_text())['selected_model']   # the recipe used
    assert ens.task == 'classifier' and ens.features == tcfg['features'] and ens.model_cfg == selected
    assert ens.threshold == STORED == tcfg['threshold']
    ext = json.loads((TRAINVAL / 'extract_manifest.json').read_text())
    assert ext['source_dir'] == FULL.name and ext['dropped_splits'] == ['test']
    assert sha(FULL / ext['source_manifest']['file']) == ext['source_manifest']['sha256']
    for f, h in ext['source_files_sha256'].items():
        assert sha(FULL / f) == h, f'full pool {f} changed since the train/val copy was made'
    for f, h in ext['files_sha256'].items():
        assert sha(TRAINVAL / f) == h, f'train/val copy {f} changed'
    return tcfg, ext


def check_val():
    cfg = load_config(CONFIG)
    ens = Ensemble(ENSEMBLE)
    tcfg, _ = provenance(cfg, ens)
    val = load_task('classifier', tcfg, {'ml_dir': str(TRAINVAL.relative_to(ROOT) / 'ml')}, ROOT, ('val',)).splits['val']
    p, _ = member_probabilities(ens, val.x_raw)
    res = {k: metrics(val.y[m], p[m]) for k, m in {'all': np.ones(len(p), bool)}.items()}
    rec = json.loads((HERE / 'val_comparison.json').read_text())['models']['pooled_10k']['ensemble']['pooled_val']
    r = res['all']['by_threshold'][str(STORED)]
    assert (r['false_accepts'], r['false_rejects'], res['all']['n']) == (
        rec['fp_invalid_accepted'], rec['fn_valid_rejected'], rec['n'])
    assert np.isclose(res['all']['bce'], rec['bce'], rtol=1e-9, atol=0)
    with (HERE / 'val_probabilities.csv').open() as f:
        old = {row['sample_id']: float(row['p_valid_pooled_10k']) for row in csv.DictReader(f)}
    assert set(old) == set(val.sample_id)
    worst = max(abs(old[s] - q) / max(abs(q), 1e-300) for s, q in zip(val.sample_id, p) if q > 1e-12)
    assert worst < 1e-5, f'probabilities differ from val_probabilities.csv (max rel {worst:.2e})'
    show(res)
    print(f'check-val passed: matches val_comparison.json at {STORED} and val_probabilities.csv '
          f'(max rel diff {worst:.1e}); nothing written, no test row loaded')


def main():
    for p in (OUT_JSON, OUT_PROB, OUT_ERR, OUT_RUNS):
        if p.exists():
            raise SystemExit(f'{p} exists; the test split is evaluated once.')
    cfg = load_config(CONFIG)
    ens = Ensemble(ENSEMBLE)
    tcfg, ext = provenance(cfg, ens)
    test = load_task('classifier', tcfg, cfg['data'], ROOT, ('test',)).splits['test']
    assert len(test.y) == ext['counts']['classifier']['dropped_rows'], 'test rows must be exactly the dropped rows'
    trainval_ids = {json.loads(line)['sample_id'] for line in (TRAINVAL / 'ml/classifier.jsonl').open()}
    assert not set(test.sample_id) & trainval_ids, 'a test design is also a train/val design'
    evaluated_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    p, pm = member_probabilities(ens, test.x_raw)
    masks = subsets(test.sample_id)
    res = {k: metrics(test.y[m], p[m]) for k, m in masks.items()}
    members = {f'seed_{i}': metrics(test.y, pm[i]) for i in range(len(pm))}
    result = {
        'task': 'classifier (OP validity, 7 inputs)', 'split': 'test', 'evaluated_utc': evaluated_utc,
        'thresholds': list(THRESHOLDS), 'stored_threshold': STORED,
        'note': ('first and only evaluation of this ensemble on test (supersedes the unrun evaluate_test.py). '
                 'Thresholds fixed before loading test; nothing is selected on these numbers.'),
        'ensemble': str(ENSEMBLE.relative_to(ROOT)).replace('\\', '/'), 'ensemble_sha256': sha(ENSEMBLE),
        'member_run_ids': ens.member_run_ids, 'model': ens.model_cfg,
        'test_source_files_sha256': ext['source_files_sha256'], 'subset_status': SUBSET_STATUS,
        'metrics': res, 'members_all': members}
    text = json.dumps(result, indent=2) + '\n'
    OUT_JSON.write_text(text)
    OUT_RUNS.write_text(text)
    sub = np.where(masks['v3_test_clean'], 'v3_test_clean', 'v2_test_previously_used')
    with OUT_PROB.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'subset', 'true_op_label', 'p_valid_ensemble'] +
                   [f'p_member_{i}' for i in range(len(pm))])
        for i in range(len(p)):
            w.writerow([test.sample_id[i], sub[i], int(test.y[i]), f'{p[i]:.9g}'] + [f'{q:.9g}' for q in pm[:, i]])
    with OUT_ERR.open('w', newline='') as f:   # the error list at the stored threshold, as evaluate_test.py wrote
        w = csv.writer(f)
        w.writerow(['sample_id', 'subset', 'true_op_label', 'p_valid_ensemble', 'error_type'])
        for i in range(len(p)):
            pred = int(p[i] >= STORED)
            if pred != int(test.y[i]):
                w.writerow([test.sample_id[i], sub[i], int(test.y[i]), f'{p[i]:.9g}',
                            'invalid_accepted' if pred else 'valid_rejected'])
    show(res)


if __name__ == '__main__':
    check_val() if '--check-val' in sys.argv[1:] else main()
