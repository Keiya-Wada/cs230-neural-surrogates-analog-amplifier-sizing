"""ONE-TIME test evaluation of the frozen AC classifier rev1 at four thresholds (2026-12-03).

One test evaluation of each classifier, at thresholds 0.3/0.5/0.7/0.9 with precision reported
(false positives matter most for design). The ensemble was frozen on
2026-11-30 by freeze_ensemble.py, before this script existed. Its SHA-256 must equal freeze_manifest.json, or nothing
is loaded.

The thresholds are fixed here, before any test row is loaded:
  - 0.5 is the stored threshold (the recipe value, unchanged);
  - 0.9 is the probability inverse design requires of its candidates;
  - 0.3 and 0.7 complete the report table.
Nothing is selected or tuned on these numbers.

The test rows come from the full rev1 dataset. Its train/val rows must equal the train/val copy that the members
were trained and validated on, row for row.

What the test split has been exposed to before:
  - Its labels come from the fixed rules only. The data build looked only at aggregate counts (dataset manifest).
  - Model B's test evaluation (2026-11-27) loaded the inputs and regressor targets of the gate-passing test variants,
    but not these AC labels.
  - No test variant was plotted or reviewed.
Results are given for all test variants, by source run (v3 and v2 sample the uniform box; v4w, v4l and v5a are
targeted runs) and by label source.

  --check-val  runs the identical pipeline on the validation split of the train/val copy (no test row exists there),
               checks it against the frozen validation records, and writes nothing.
  (no flag)    the one test evaluation. Refuses if any of its outputs already exist.

  .venv/Scripts/python experiments/2026-11-29-ac-classifier-rev1-final/evaluate_test.py --check-val
  .venv/Scripts/python experiments/2026-11-29-ac-classifier-rev1-final/evaluate_test.py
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

CONFIG = ROOT / 'code/circuit_torch/configs/acq_v2v3v4e5a_12800_nmc0p5_gm12_rev1_trainval.json'
FULL = ROOT / 'data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1'
TRAINVAL = ROOT / 'data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval'
MANIFEST = HERE / 'freeze_manifest.json'
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
STORED = 0.5
GM_LIMIT_DB, GM_BAND_DB = 12.0, 1.0
OUT_JSON, OUT_PROB = HERE / 'test_metrics.json', HERE / 'test_probabilities.csv'
SOURCES = ('v2', 'v3', 'v4w', 'v4l', 'v5a')
SOURCE_STATUS = {
    'v3': 'uniform box; labels never read; inputs of gate-passing variants loaded once by the model B test',
    'v2': ('uniform box; designs loaded once for the 2026-11-08 OP classifier test; inputs of gate-passing variants '
           'loaded once by the model B test; AC labels never read'),
    'v4w': 'targeted run (narrow W2); AC labels never read',
    'v4l': 'targeted run (short L3); AC labels never read',
    'v5a': 'targeted run (10 variants per design, mostly alpha 2.52-4); AC labels never read'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def metrics(y, p, gm):
    """Threshold-free BCE plus, per threshold, confusion counts, precision and accuracy (1 = AC acceptable)."""
    out = {'n': int(len(y)), 'n_acceptable': int((y == 1).sum()), 'n_reject': int((y == 0).sum()),
           'bce': classifier_metrics(y, p, STORED)['bce'] if len(y) else float('nan'), 'by_threshold': {}}
    for t in THRESHOLDS:
        m = classifier_metrics(y, p, t)
        fa, fr = m['fp_invalid_accepted'], m['fn_valid_rejected']
        wrong = (p >= t) != (y == 1)
        near = wrong & np.isfinite(gm) & (np.abs(gm - GM_LIMIT_DB) <= GM_BAND_DB)
        out['by_threshold'][str(t)] = {
            'accepted': m['tp'] + fa, 'tp': m['tp'], 'tn': m['tn'], 'false_accepts': fa, 'false_rejects': fr,
            'errors': fa + fr, 'accuracy': m['accuracy'], 'precision': m['precision'],
            'false_accept_rate_of_rejects': m['false_acceptance_rate'], 'acceptable_kept': m['valid_retention'],
            'error_rate_wilson95': wilson(fa + fr, len(y)),
            'errors_within_1db_of_12db_gm': int(near.sum())}
    return out


def member_probabilities(ens, x_raw):
    x = torch.as_tensor(ens.prep.x(np.asarray(x_raw, float)), dtype=ens.dtype)
    with torch.no_grad():
        pm = np.stack([torch.sigmoid(m(x).squeeze(-1)).numpy() for m in ens.members])
    p = ens.raw_outputs(x_raw)
    assert np.allclose(p, pm.mean(0), rtol=0, atol=1e-12), 'ensemble is not the member mean'
    return p, pm


def show(res):
    for name, m in res.items():
        print(f'{name} (n={m["n"]}, acceptable {m["n_acceptable"]}, reject {m["n_reject"]}, BCE {m["bce"]:.4f})')
        for t, r in m['by_threshold'].items():
            print(f'  t={t}: precision {100 * r["precision"]:.2f}%  false accepts {r["false_accepts"]}  '
                  f'false rejects {r["false_rejects"]}  accuracy {100 * r["accuracy"]:.2f}%  '
                  f'errors near 12 dB GM {r["errors_within_1db_of_12db_gm"]}')


def provenance(cfg):
    """Frozen model, unchanged data: checked before anything is loaded."""
    man = json.loads(MANIFEST.read_text())
    ens_path = ROOT / man['ensemble']
    assert sha(ens_path) == man['ensemble_sha256'], 'ensemble differs from the frozen file; refusing'
    assert sha(HERE / 'classifier_ensemble.pt') == man['ensemble_sha256'], 'tracked copy differs from the frozen file'
    ens = Ensemble(ens_path)
    tcfg = cfg['tasks']['classifier']
    assert ens.task == 'classifier' and ens.features == tcfg['features'] and ens.model_cfg == tcfg['model']
    assert ens.threshold == STORED == tcfg['threshold'] and tcfg['label_key'] == 'ac_acceptable'
    sel = json.loads((HERE / 'classifier_selection.json').read_text())
    full_man = json.loads((FULL / 'manifest.json').read_text())
    tv_man = json.loads((TRAINVAL / 'manifest.json').read_text())
    assert full_man['kept_splits'] == ['train', 'val', 'test'] and tv_man['kept_splits'] == ['train', 'val']
    assert sha(FULL / 'ml/classifier.jsonl') == full_man['files_sha256']['ml/classifier.jsonl'], 'full file changed'
    assert sha(TRAINVAL / 'ml/classifier.jsonl') == tv_man['files_sha256']['ml/classifier.jsonl'] \
        == sel['dataset_hashes']['classifier.jsonl'], 'train/val copy differs from the one the members saw'
    return man, ens, tcfg, sel, full_man


def check_val():
    cfg = load_config(CONFIG)
    man, ens, tcfg, sel, _ = provenance(cfg)
    data = load_task('classifier', tcfg, cfg['data'], ROOT, ('val',))
    assert data.split_hash == sel['split_hash']
    val = data.splits['val']
    gm = {r['sample_id']: r['gain_margin_db'] for r in read_jsonl(TRAINVAL / 'ml/classifier.jsonl') if r['split'] == 'val'}
    g = np.array([np.nan if gm[s] is None else gm[s] for s in val.sample_id], float)
    p, _ = member_probabilities(ens, val.x_raw)
    res = {'all': metrics(val.y, p, g)}
    r, rec = res['all']['by_threshold'][str(STORED)], man['val_at_0.5']
    assert (r['false_accepts'], r['false_rejects']) == (rec['fp_invalid_accepted'], rec['fn_valid_rejected'])
    assert np.isclose(res['all']['bce'], rec['bce'], rtol=1e-9, atol=0)
    assert r['errors_within_1db_of_12db_gm'] == 64
    with (HERE / 'threshold_sweep_val.csv').open() as f:
        sweep = {float(row['threshold']): row for row in csv.DictReader(f)}
    for t in THRESHOLDS:
        rt, st = res['all']['by_threshold'][str(t)], sweep[t]
        assert (rt['false_accepts'], rt['false_rejects']) == (int(st['false_accepts']), int(st['false_rejects'])), t
    with (HERE / 'val_probabilities.csv').open() as f:
        old = {row['sample_id']: float(row['p_acceptable_ensemble']) for row in csv.DictReader(f)}
    assert set(old) == set(val.sample_id)
    worst = max(abs(old[s] - q) / max(abs(q), 1e-300) for s, q in zip(val.sample_id, p) if q > 1e-12)
    assert worst < 1e-5, f'probabilities differ from val_probabilities.csv (max rel {worst:.2e})'
    show(res)
    print(f'check-val passed: matches freeze_manifest.json at {STORED}, threshold_sweep_val.csv at {THRESHOLDS} and '
          f'val_probabilities.csv (max rel diff {worst:.1e}); nothing written, no test row loaded')


def main():
    cfg = load_config(CONFIG)
    man, ens, tcfg, sel, full_man = provenance(cfg)
    out_runs = (ROOT / man['ensemble']).parent / 'classifier_test_metrics.json'
    for p in (OUT_JSON, OUT_PROB, out_runs):
        if p.exists():
            raise SystemExit(f'{p} exists; the test split is evaluated once.')
    full_rows = read_jsonl(FULL / 'ml/classifier.jsonl')
    tv_rows = read_jsonl(TRAINVAL / 'ml/classifier.jsonl')
    assert [r for r in full_rows if r['split'] != 'test'] == tv_rows, 'full train/val rows differ from the copy'
    rows = [r for r in full_rows if r['split'] == 'test']
    assert len(rows) == full_man['counts']['test']['rows'], 'test row count differs from the dataset manifest'
    assert not {r['design_id'] for r in rows} & {r['design_id'] for r in tv_rows}, 'a test design is in train/val'
    test = load_task('classifier', tcfg, {'ml_dir': str(FULL.relative_to(ROOT) / 'ml')}, ROOT, ('test',)).splits['test']
    assert test.sample_id == [r['sample_id'] for r in rows]
    assert (test.y == np.array([r['ac_acceptable'] for r in rows])).all()
    evaluated_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')

    p, pm = member_probabilities(ens, test.x_raw)
    gm = np.array([np.nan if r['gain_margin_db'] is None else r['gain_margin_db'] for r in rows], float)
    src = np.array([r['design_id'].split('-')[0] for r in rows])
    assert set(src) <= set(SOURCES)
    lab = np.array([r['label_source'] for r in rows])
    masks = {'all': np.ones(len(rows), bool), 'v2_v3_uniform_box': np.isin(src, ['v2', 'v3']),
             **{f'source_{s}': src == s for s in SOURCES},
             **{f'label_source_{s.replace(" ", "_")}': lab == s for s in sorted(set(lab))}}
    res = {k: metrics(test.y[m], p[m], gm[m]) for k, m in masks.items()}
    members = {f'seed_{seed}': metrics(test.y, pm[i], gm) for i, seed in enumerate(sel['seeds'])}
    result = {
        'task': 'classifier (AC acceptable, 10 inputs)', 'split': 'test', 'evaluated_utc': evaluated_utc,
        'frozen_utc': man['frozen_utc'], 'thresholds': list(THRESHOLDS), 'stored_threshold': STORED,
        'note': ('first and only evaluation of the AC classifier rev1 on test. Thresholds fixed before loading test; '
                 'nothing is selected on these numbers.'),
        'ensemble': man['ensemble'], 'ensemble_sha256': man['ensemble_sha256'], 'member_run_ids': ens.member_run_ids,
        'test_source': str(FULL.relative_to(ROOT)).replace('\\', '/') + '/ml/classifier.jsonl',
        'test_source_sha256': full_man['files_sha256']['ml/classifier.jsonl'],
        'test_counts': {'variants': len(rows), 'designs': len({r['design_id'] for r in rows})},
        'source_status': SOURCE_STATUS, 'gm_band': f'|GM - {GM_LIMIT_DB} dB| <= {GM_BAND_DB} dB',
        'metrics': res, 'members_all': members}
    text = json.dumps(result, indent=2) + '\n'
    OUT_JSON.write_text(text)
    out_runs.write_text(text)
    with OUT_PROB.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'design_id', 'source', 'ac_acceptable', 'p_acceptable_ensemble'] +
                   [f'p_s{s}' for s in sel['seeds']] +
                   ['gain_margin_db', 'phase_margin_deg', 'reject_reasons', 'label_source'])
        for i, r in enumerate(rows):
            w.writerow([r['sample_id'], r['design_id'], src[i], r['ac_acceptable'], f'{p[i]:.9g}'] +
                       [f'{q:.9g}' for q in pm[:, i]] +
                       [r['gain_margin_db'], r['phase_margin_deg'], ';'.join(r['reject_reasons']), r['label_source']])
    show(res)


if __name__ == '__main__':
    check_val() if '--check-val' in sys.argv[1:] else main()
