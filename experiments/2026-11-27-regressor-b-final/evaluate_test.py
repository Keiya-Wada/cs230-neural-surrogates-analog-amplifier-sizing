"""ONE-TIME test evaluation of the frozen model B regressor (2026-11-27).

The ensemble was frozen by freeze_ensemble.py before this
script existed; here its SHA-256 must equal freeze_manifest.json, or nothing is loaded.

Test rows come from the full pool pooled_nmcnr_v2_v3_v4edges_v5a_12800, whose train/val rows are, byte for byte, the
train/val copy the members were trained and validated on (checked through the copy's extract_manifest.json). Test is
reported as a whole and by source run, because the runs differ in what has been read before:
  - v3-test: never loaded by anything -> the clean estimate on the uniform sampling box;
  - v2-test: its designs were loaded once for the 2026-11-08 classifier test (inputs + OP labels), and one regressor
    row was printed once on 2026-11-21 in a file-format check. Regressor targets never evaluated. Not untouched;
  - v4w / v4l / v5a test: never read; TARGETED runs (narrow W2, short L3, high alpha), not a uniform sample.
Validation rows are scored with the same definitions, side by side. Nothing is selected or tuned on these numbers.
The regressor rows are OP-valid designs whose variants passed the measurement gate, so this measures the regressor
alone, not the classifier + regressor chain.

Writes test_metrics.json and test_vs_val.csv here, and runs/.../final/regressor_test_metrics.json.
Refuses to run if any of them exists, so the test split is evaluated once.

  .venv/Scripts/python experiments/2026-11-27-regressor-b-final/evaluate_test.py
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
from circuit_torch.metrics import regressor_metrics, target_errors  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3v4e5a_12800_trainval.json'
FULL = ROOT / 'data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800'
TRAINVAL = ROOT / 'data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval'
MANIFEST = HERE / 'freeze_manifest.json'
OUT_LOCAL, OUT_CSV = HERE / 'test_metrics.json', HERE / 'test_vs_val.csv'
SHORT = {'gain_db': 'gain', 'ugbw_hz': 'ugbw', 'pm_deg': 'pm', 'power_uw': 'power'}
HI = 2.52
N_BOOT, BOOT_SEED = 2000, 20261127
SOURCE_STATUS = {
    'v3': 'never loaded before; clean (uniform box)',
    'v2': ('designs loaded once for the 2026-11-08 classifier test; one regressor row printed once on 2026-11-21 '
           '(format check); regressor targets never evaluated; not untouched'),
    'v4w': 'never read; targeted run (W2 0.42-1.2 um)',
    'v4l': 'never read; targeted run (L3 0.18-0.6 um)',
    'v5a': 'never read; targeted run (10 variants per design, mostly alpha 2.52-4)'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def unit(t):
    return 'pct' if t['error'] == 'rel' else ('db' if t['name'] == 'gain_db' else 'deg')


def row_errors(targets, y, yp):
    return np.stack([target_errors(t, y[:, i], yp[:, i]) * (100 if t['error'] == 'rel' else 1)
                     for i, t in enumerate(targets)], axis=1)


def summarize(targets, e, se, design):
    out = {'n_rows': int(len(e)), 'n_designs': len(set(design)), 'mse_std_total': float(se.mean())}
    for i, t in enumerate(targets):
        n, u = SHORT[t['name']], unit(t)
        out[f'mse_std_{n}'] = float(se[:, i].mean())
        out[f'{n}_mean_{u}'] = float(e[:, i].mean())
        for q in (50, 95, 99):
            out[f'{n}_p{q}_{u}'] = float(np.quantile(e[:, i], q / 100))
        out[f'{n}_max_{u}'] = float(e[:, i].max())
    return out


def bootstrap(targets, e, se, design, rng):
    """95% interval by resampling whole designs (a design's variants stay together)."""
    ids = np.unique(design, return_inverse=True)[1]
    groups = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    keys = ['mse_std_total'] + [f'{SHORT[t["name"]]}_p99_{unit(t)}' for t in targets]
    draws = {k: [] for k in keys}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        draws['mse_std_total'].append(se[idx].mean())
        for i, t in enumerate(targets):
            draws[f'{SHORT[t["name"]]}_p99_{unit(t)}'].append(np.quantile(e[idx, i], .99))
    return {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in draws.items()}


def main():
    for p in (OUT_LOCAL, OUT_CSV):
        if p.exists():
            raise SystemExit(f'{p} exists; the test split is evaluated once.')
    man = json.loads(MANIFEST.read_text())
    ens_path = ROOT / man['ensemble']
    out_runs = ens_path.parent / 'regressor_test_metrics.json'
    if out_runs.exists():
        raise SystemExit(f'{out_runs} exists; the test split is evaluated once.')
    assert sha(ens_path) == man['ensemble_sha256'], 'ensemble differs from the frozen file; refusing to load test'

    # provenance: the train/val copy the members saw is the full pool minus its test rows, byte for byte
    ext = json.loads((TRAINVAL / 'extract_manifest.json').read_text())
    assert ext['source_dir'] == FULL.name and ext['dropped_splits'] == ['test']
    assert sha(FULL / ext['source_manifest']['file']) == ext['source_manifest']['sha256']
    for f, h in ext['source_files_sha256'].items():
        assert sha(FULL / f) == h, f'full pool {f} changed since the train/val copy was made'
    for f, h in ext['files_sha256'].items():
        assert sha(TRAINVAL / f) == h, f'train/val copy {f} changed'
    ens = Ensemble(ens_path)
    sel = torch.load(ens_path, map_location='cpu', weights_only=True)['selection']
    assert sel['dataset_hashes'] == {k.split('/')[-1]: v for k, v in ext['files_sha256'].items() if k.startswith('ml/')}

    exp = load_config(CONFIG)
    tcfg = exp['tasks']['regressor']
    assert ens.features == tcfg['features'] and ens.targets == tcfg['targets'] and ens.model_cfg == tcfg['model']
    test_data = load_task('regressor', tcfg, {'ml_dir': str(FULL.relative_to(ROOT) / 'ml')}, ROOT, ('test',))
    val_data = load_task('regressor', tcfg, exp['data'], ROOT, ('val',))
    assert val_data.dataset_hashes == sel['dataset_hashes'] and val_data.split_hash == sel['split_hash']
    test, val = test_data.splits['test'], val_data.splits['val']
    assert len(test.y) == ext['counts']['regressor']['dropped_rows'], 'test rows must be exactly the dropped rows'
    trainval_designs = {r['sample_id'] for r in read_jsonl(TRAINVAL / 'ml/classifier.jsonl')}
    assert not set(test.design_id) & trainval_designs, 'a test design is also a train/val design'
    pool = json.loads((FULL / 'pool_manifest.json').read_text())
    tag = lambda ids: np.array([d.split('-')[0] for d in ids])
    ttag, vtag = tag(test.design_id), tag(val.design_id)
    for t_, src in pool['sources'].items():
        assert (ttag == t_).sum() == src['regressor_rows']['test'], t_

    meta = {}
    for path, split in ((FULL / 'ml/regressor.jsonl', 'test'), (TRAINVAL / 'ml/regressor.jsonl', 'val')):
        for r in read_jsonl(path):
            if r['split'] == split:
                meta[r['sample_id']] = r['sampling_metadata'].get('alpha')
    targets = ens.targets
    names = [SHORT[t['name']] for t in targets]
    ip = [t['name'] for t in targets].index('pm_deg')

    evaluated_utc = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    res = {}
    for split, sp, stag in (('test', test, ttag), ('val', val, vtag)):
        x = torch.as_tensor(ens.prep.x(sp.x_raw), dtype=ens.dtype)
        with torch.no_grad():
            z_mem = [m(x).numpy() for m in ens.members]
        z = ens.raw_outputs(sp.x_raw)
        assert np.allclose(z, np.mean(z_mem, axis=0), rtol=0, atol=1e-12)
        zt = ens.prep.y(sp)
        alpha = np.array([meta[s] for s in sp.sample_id], float)
        assert np.isfinite(alpha).all()
        pm = sp.y[:, ip]
        masks = {'all': np.ones(len(pm), bool), 'v2_v3_uniform_box': np.isin(stag, ['v2', 'v3']),
                 **{f'source_{s}': stag == s for s in ('v2', 'v3', 'v4w', 'v4l', 'v5a')},
                 'alpha_ge_2.52': alpha >= HI, 'alpha_lt_2.52': alpha < HI,
                 'v2_v3_alpha_ge_2.52': np.isin(stag, ['v2', 'v3']) & (alpha >= HI),
                 'true_pm_le_90': pm <= 90, 'true_pm_gt_90': pm > 90}
        members = {'ensemble': z, **{f's{seed}': zm for seed, zm in zip(sel['seeds'], z_mem)}}
        rows = {}
        for mem, zz in members.items():
            yp = ens.prep.physical(zz)
            e, se = row_errors(targets, sp.y, yp), (zz - zt) ** 2
            design = np.asarray(sp.design_id)
            rows[mem] = {k: summarize(targets, e[m], se[m], design[m]) for k, m in masks.items()}
            if mem == 'ensemble':
                rng = np.random.default_rng(BOOT_SEED)
                ci = {k: bootstrap(targets, e[m], se[m], design[m], rng)
                      for k, m in masks.items() if k in ('all', 'v2_v3_uniform_box', 'source_v3', 'alpha_ge_2.52')}
                iu = names.index('ugbw')
                top = np.argsort(-e[:, iu])[:int(np.ceil(0.01 * len(e)))]
                worst = {'n': int(len(top)), 'share_true_pm_gt_90': float((pm[top] > 90).mean()),
                         'share_alpha_ge_2.52': float((alpha[top] >= HI).mean()),
                         'all_rows_share_true_pm_gt_90': float((pm > 90).mean()),
                         'all_rows_share_alpha_ge_2.52': float((alpha >= HI).mean())}
                standard = regressor_metrics(targets, sp.y, yp, zt, zz, sp.design_id)
        res[split] = {'subsets': rows, 'bootstrap_95ci_ensemble': ci, 'ugbw_worst_1pct_ensemble': worst,
                      'circuit_torch_metrics_ensemble': standard}

    result = {
        'task': 'regressor', 'model': 'B = ha-C12k seeds 17/29/43, 3-member ensemble (frozen)',
        'evaluated_utc': evaluated_utc, 'frozen_utc': man['frozen_utc'],
        'note': ('first and only evaluation of model B on test. Test numbers are reported, not used for any choice. '
                 'Any later model scored on these rows reuses this holdout.'),
        'ensemble': man['ensemble'], 'ensemble_sha256': man['ensemble_sha256'], 'member_run_ids': ens.member_run_ids,
        'test_source': str(FULL.relative_to(ROOT)).replace('\\', '/') + '/ml',
        'test_source_files_sha256': ext['source_files_sha256'],
        'test_split_status_by_source': SOURCE_STATUS,
        'mse_scale': "model B's own train-fitted target scaler (standardized model space)",
        'bootstrap': f'{N_BOOT} design-level resamples, numpy default_rng({BOOT_SEED})',
        'units': 'gain dB abs, UGBW and power relative %, PM deg abs', **res}
    text = json.dumps(result, indent=2) + '\n'
    OUT_LOCAL.write_text(text)
    out_runs.write_text(json.dumps({'task': 'regressor', 'member_run_ids': ens.member_run_ids, 'split': 'test',
                                    'note': result['note'], 'evaluated_utc': evaluated_utc,
                                    'metrics': res['test']['circuit_torch_metrics_ensemble']}, indent=2) + '\n')
    with OUT_CSV.open('w', newline='') as f:
        flat = [{'subset': k, 'split': s, 'member': mem, **v}
                for k in res['test']['subsets']['ensemble']
                for s in ('test', 'val') for mem, by in res[s]['subsets'].items() for kk, v in by.items() if kk == k]
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()} for r in flat)

    show = ['n_rows', 'mse_std_total', 'gain_p99_db', 'ugbw_p50_pct', 'ugbw_p99_pct', 'pm_p99_deg', 'power_p99_pct']
    print('ensemble:', ' '.join(f'{c:>12s}' for c in show))
    for k in res['test']['subsets']['ensemble']:
        for s in ('test', 'val'):
            r = res[s]['subsets']['ensemble'][k]
            print(f'{k:22s} {s:4s}', ' '.join(f'{r[c]:12.4g}' for c in show))
    print(json.dumps({s: res[s]['bootstrap_95ci_ensemble'] for s in res}, indent=1))
    print(json.dumps({s: res[s]['ugbw_worst_1pct_ensemble'] for s in res}, indent=1))


if __name__ == '__main__':
    main()
