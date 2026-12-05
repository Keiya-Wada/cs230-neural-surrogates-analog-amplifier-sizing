"""Freeze model B, the regressor selected on 2026-11-27, into one ensemble file. Train + val only.

Model B = the three ha-C12k runs (seeds 17/29/43) of experiments/2026-11-25-regressor-high-alpha, trained on the
v2 + v3 + v4w + v4l + v5a train/val pool with the agreed recipe. Nothing is re-selected or retrained: the end-of-recipe
weights (checkpoints/final.pt, epoch 12,000) of those three runs are packed, unchanged, in the format `ctorch final`
writes, so `circuit_torch.inference.Ensemble` and `ctorch predict` load it.

Checks before writing:
  - exactly one completed ha-C12k run per seed; 12,000/12,000 epochs; train + val loaded, 0 test rows;
  - every run's recipe equals the config's regressor model, and the three recipes are identical;
  - dataset and split hashes and the train-fitted preprocessing equal what the current train/val pool gives;
  - each run's logged final validation loss is reproduced from its final.pt.
After writing, the loaded ensemble must reproduce the mean of the members' standardized outputs, and its validation
UGBW errors by true PM must equal those of the 2026-11-27 diagnosis (same model, computed independently).

Writes (refuses to overwrite any of them):
  runs/nmcnr-v2v3v4e5a-12800-trainval-torch/final/regressor_ensemble.pt   (gitignored)
  runs/nmcnr-v2v3v4e5a-12800-trainval-torch/final/regressor_selection.json  (+ tracked copy here)
  runs/nmcnr-v2v3v4e5a-12800-trainval-torch/final/regressor_val_metrics.json
  freeze_manifest.json here: SHA-256 of the ensemble and of each member final.pt, written before test is loaded.
The selection record is deliberately NOT written as selection_regressor.json in the experiment folder: `ctorch final`
would then train three new 'final'-stage runs.

  .venv/Scripts/python experiments/2026-11-27-regressor-b-final/freeze_ensemble.py
"""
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
from circuit_torch import checkpoints as ck  # noqa: E402
from circuit_torch.cli import load_config, prepare  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import regressor_metrics, target_errors  # noqa: E402
from circuit_torch.models import build_model  # noqa: E402
from circuit_torch.runs import atomic_write_json, environment  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3v4e5a_12800_trainval.json'
STAGE, SEEDS = 'ha-C12k', [17, 29, 43]
DIAGNOSIS = ROOT / 'experiments/2026-11-27-ugbw-tail-diagnosis/ugbw_tail_diagnosis.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace('\\', '/')


def main():
    exp = load_config(CONFIG)
    exp_dir = ROOT / exp['runs_root'] / exp['experiment_id']
    out_dir = exp_dir / 'final'
    ens_path, sel_path = out_dir / 'regressor_ensemble.pt', out_dir / 'regressor_selection.json'
    val_path, sel_copy, manifest_path = out_dir / 'regressor_val_metrics.json', HERE / 'regressor_selection.json', HERE / 'freeze_manifest.json'
    for p in (ens_path, sel_path, val_path, sel_copy, manifest_path):
        if p.exists():
            raise SystemExit(f'{p} exists; model B is frozen once and never overwritten.')

    tcfg, data, prep = prepare(exp, 'regressor')  # train + val only; the pool on disk has no test rows
    assert data.split_counts['test']['rows'] == 0 and sorted(data.splits) == ['train', 'val']
    meta = prep.metadata()
    val = data.splits['val']

    runs = []
    for seed in SEEDS:
        hits = []
        for d in sorted((exp_dir / 'regressor').glob(f'{STAGE}-*-s{seed}-*')):
            cfg, st = json.loads((d / 'config.json').read_text()), json.loads((d / 'status.json').read_text())
            if cfg['stage'] == STAGE and cfg['seed'] == seed and st.get('state') == 'completed':
                hits.append((d, cfg, st))
        assert len(hits) == 1, f'seed {seed}: expected one completed {STAGE} run, found {len(hits)}'
        d, cfg, st = hits[0]
        assert st['completed_epoch'] == cfg['model']['adam']['epochs'] == 12000, (seed, st['completed_epoch'])
        assert cfg['splits_loaded'] == ['train', 'val'] and cfg['split_counts']['test']['rows'] == 0
        assert cfg['model'] == tcfg['model'], f'seed {seed}: run recipe differs from the config'
        assert cfg['dataset_hashes'] == data.dataset_hashes and cfg['split_hash'] == data.split_hash, seed
        assert cfg['preprocessing_sha256'] == meta['sha256'], f'seed {seed}: preprocessing differs'
        final_pt = d / 'checkpoints/final.pt'
        payload = ck.load_checkpoint(final_pt, restore_rng=False)
        assert payload['preprocessing']['sha256'] == meta['sha256']
        model = build_model('regressor', cfg['model'], len(data.features), len(data.targets))
        model.load_state_dict(payload['model_state_dict'])
        model.eval()
        with torch.no_grad():
            z = model(torch.as_tensor(prep.x(val), dtype=torch.float64)).numpy()
        got = float(((z - prep.y(val)) ** 2).mean())
        assert np.isclose(got, st['final_validation_loss'], rtol=1e-9), (seed, got, st['final_validation_loss'])
        runs.append({'seed': seed, 'dir': d, 'cfg': cfg, 'status': st, 'final_pt': final_pt,
                     'state': payload['model_state_dict'], 'z_val': z})

    selection = {
        'task': 'regressor',
        'stage': ('owner decision 2026-11-27 on validation evidence: model B (no grid search; '
                  'train + val only, test not loaded)'),
        'decision': {'date': '2026-11-27', 'by': 'owner',
                     'quote': 'Yes. I am going to select B, and going to target the tail issue with UGBW',
                     'freeze_request': "OK. Let's run the test set and froze the model. Next step will be integrating the two models",
                     'record': 'docs/decisions.md, entry 2026-11-25 (regressor training data: add the high-alpha designs)'},
        'evidence': ['experiments/2026-11-25-regressor-high-alpha', 'experiments/2026-11-27-ugbw-tail-diagnosis'],
        'member_stage': STAGE, 'seeds': SEEDS, 'member_run_ids': [r['cfg']['run_id'] for r in runs],
        'weights': 'end-of-recipe checkpoints/final.pt (epoch 12000); not best.pt',
        'ensemble_rule': 'mean of the members\' standardized outputs, then the train-fitted inverse transform',
        'selected_model': tcfg['model'],
        'config': rel(CONFIG), 'config_sha256': sha(CONFIG),
        'data': exp['data'], 'dataset_hashes': data.dataset_hashes, 'split_hash': data.split_hash,
        'split_counts': data.split_counts, 'preprocessing_sha256': meta['sha256'],
    }
    out_dir.mkdir(exist_ok=True)
    torch.save({'task': 'regressor', 'features': data.features, 'targets': data.targets,
                'threshold': tcfg.get('threshold'), 'model': tcfg['model'], 'preprocessing': meta,
                'member_state_dicts': [r['state'] for r in runs], 'member_run_ids': selection['member_run_ids'],
                'selection': selection, 'environment': environment()}, ens_path)

    # the file, as loaded, must be exactly model B
    ens = Ensemble(ens_path)
    z_ens = ens.raw_outputs(val.x_raw)
    assert np.allclose(z_ens, np.mean([r['z_val'] for r in runs], axis=0), rtol=0, atol=1e-12)
    assert ens.member_run_ids == selection['member_run_ids'] and ens.features == data.features
    y_pred = ens.prep.physical(z_ens)
    diag = json.loads(DIAGNOSIS.read_text())
    iu, ip = [t['name'] for t in data.targets].index('ugbw_hz'), [t['name'] for t in data.targets].index('pm_deg')
    err = target_errors(data.targets[iu], val.y[:, iu], y_pred[:, iu]) * 100
    checked = 0
    for r in diag['by_pm']:
        if r['split'] == 'val' and r['scope'] == 'all_alpha' and r['n']:
            m = (val.y[:, ip] > r['pm_lo']) & (val.y[:, ip] <= r['pm_hi'])
            assert m.sum() == r['n'] and np.isclose(np.quantile(err[m], .99), r['p99_pct'], rtol=1e-12), r
            checked += 1
    assert checked == 7

    val_metrics = regressor_metrics(data.targets, val.y, y_pred, ens.prep.y(val), z_ens, val.design_id)
    atomic_write_json(val_path, {'task': 'regressor', 'member_run_ids': ens.member_run_ids, 'split': 'val',
                                 'metrics': val_metrics})
    text = json.dumps(selection, indent=2) + '\n'
    sel_path.write_text(text)
    sel_copy.write_text(text)
    manifest = {
        'frozen_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'model': 'B = ha-C12k seeds 17/29/43, 3-member ensemble',
        'note': 'written before the test split was loaded; evaluate_test.py refuses to run if the hash differs',
        'ensemble': rel(ens_path), 'ensemble_sha256': sha(ens_path), 'ensemble_bytes': ens_path.stat().st_size,
        'selection': rel(sel_path), 'selection_sha256': sha(sel_path),
        'members': [{'seed': r['seed'], 'run_id': r['cfg']['run_id'], 'final_pt': rel(r['final_pt']),
                     'final_pt_sha256': sha(r['final_pt']), 'final_val_loss_logged': r['status']['final_validation_loss']}
                    for r in runs],
        'checks': {'members_reproduce_logged_val_loss': True, 'ensemble_equals_member_mean_atol': 1e-12,
                   'val_ugbw_p99_by_pm_matches_diagnosis_bins': checked},
        'val_metrics': rel(val_path), 'val_mse_std_total': val_metrics['mse_std_total'],
        'environment': environment()}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('frozen_utc', 'ensemble', 'ensemble_sha256', 'val_mse_std_total')}, indent=2))


if __name__ == '__main__':
    main()
