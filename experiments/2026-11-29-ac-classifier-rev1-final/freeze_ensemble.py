"""Freeze the rev1 AC classifier into one ensemble file. Train + val only; test is never loaded.

2026-11-29, after the AC classifier tuning (experiments/2026-11-29-ac-classifier-tuning; the recommendation was
keeping rev1): "OK. Freeze rev 1".
rev1 = the three acq-rev1-h32-a0.01 runs (seeds 17/29/43) of experiments/2026-11-29-rev1-training: 10 -> 32 -> 32 -> 1
ReLU, L2 alpha 0.01, Adam 1e-3, batch 64, 500 epochs, on the acq_..._gm12_rev1 train/val copy. Nothing is re-selected or
retrained: the end-of-recipe weights (checkpoints/final.pt, epoch 500) of those runs are packed, unchanged, in the format
`ctorch final` writes, so `circuit_torch.inference.Ensemble` and `ctorch predict` load it. The ensemble's P(acceptable)
is the mean of the members' probabilities; a variant is predicted acceptable if P >= threshold. The stored threshold is
the recipe's 0.5, which every reported count used.

Checks before writing:
  - exactly one completed run of the stage per seed; 500/500 epochs; train + val loaded, 0 test rows;
  - every run's recipe equals the config's classifier model (the three are therefore identical); threshold 0.5;
  - dataset and split hashes and the train-fitted preprocessing equal what the current train/val copy gives;
  - each member's final.pt reproduces its logged final val BCE and its predictions_val.csv probabilities.
After writing, the loaded ensemble must equal the mean of the members' probabilities, and its validation metrics must
equal the rev1 ensemble's in the tuning experiment's final_comparison.json (computed independently, from the CSVs).

Writes (refuses to overwrite any of them):
  runs/acq-v2v3v4e5a-12800-nmc0p5-gm12-rev1-trainval-torch/final/classifier_ensemble.pt   (gitignored)
  runs/acq-v2v3v4e5a-12800-nmc0p5-gm12-rev1-trainval-torch/final/classifier_selection.json  (+ tracked copy here)
  runs/acq-v2v3v4e5a-12800-nmc0p5-gm12-rev1-trainval-torch/final/classifier_val_metrics.json
  here: freeze_manifest.json (SHA-256 of the ensemble and of each member final.pt), threshold_sweep_val.csv and
  val_probabilities.csv.
The selection record is deliberately NOT written as selection_classifier.json in the runs experiment folder: `ctorch
final` would then train three new 'final'-stage runs.

  .venv/Scripts/python experiments/2026-11-29-ac-classifier-rev1-final/freeze_ensemble.py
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
from circuit_torch import checkpoints as ck  # noqa: E402
from circuit_torch.cli import load_config, prepare  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import bce, classifier_metrics  # noqa: E402
from circuit_torch.models import build_model  # noqa: E402
from circuit_torch.runs import atomic_write_json, environment  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/acq_v2v3v4e5a_12800_nmc0p5_gm12_rev1_trainval.json'
STAGE, SEEDS, EPOCHS = 'acq-rev1-h32-a0.01', [17, 29, 43], 500
TUNING = ROOT / 'experiments/2026-11-29-ac-classifier-tuning'
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.951, 0.05)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace('\\', '/')


def main():
    exp = load_config(CONFIG)
    exp_dir = ROOT / exp['runs_root'] / exp['experiment_id']
    out_dir = exp_dir / 'final'
    ens_path, sel_path, val_path = (out_dir / f'classifier_{n}' for n in ('ensemble.pt', 'selection.json',
                                                                         'val_metrics.json'))
    sel_copy, manifest_path = HERE / 'classifier_selection.json', HERE / 'freeze_manifest.json'
    sweep_path, prob_path = HERE / 'threshold_sweep_val.csv', HERE / 'val_probabilities.csv'
    for p in (ens_path, sel_path, val_path, sel_copy, manifest_path, sweep_path, prob_path):
        if p.exists():
            raise SystemExit(f'{p} exists; rev1 is frozen once and never overwritten.')

    tcfg, data, prep = prepare(exp, 'classifier')  # train + val only; the copy on disk has no test rows
    assert data.split_counts['test']['rows'] == 0 and sorted(data.splits) == ['train', 'val']
    assert tcfg['label_key'] == 'ac_acceptable' and tcfg['threshold'] == 0.5
    meta = prep.metadata()
    val = data.splits['val']
    x_val = torch.as_tensor(prep.x(val), dtype=torch.float64)

    runs = []
    for seed in SEEDS:
        hits = []
        for d in sorted((exp_dir / 'classifier').glob(f'{STAGE}-*-s{seed}-*')):
            cfg, st = json.loads((d / 'config.json').read_text()), json.loads((d / 'status.json').read_text())
            if cfg['stage'] == STAGE and cfg['seed'] == seed and st.get('state') == 'completed':
                hits.append((d, cfg, st))
        assert len(hits) == 1, f'seed {seed}: expected one completed {STAGE} run, found {len(hits)}'
        d, cfg, st = hits[0]
        assert st['completed_epoch'] == cfg['model']['adam']['epochs'] == EPOCHS, (seed, st['completed_epoch'])
        assert cfg['splits_loaded'] == ['train', 'val'] and cfg['split_counts']['test']['rows'] == 0
        assert cfg['model'] == tcfg['model'], f'seed {seed}: run recipe differs from the config'
        assert cfg['model']['hidden'] == [32, 32] and cfg['model']['alpha'] == 0.01 and cfg['threshold'] == 0.5
        assert cfg['dataset_hashes'] == data.dataset_hashes and cfg['split_hash'] == data.split_hash, seed
        assert cfg['preprocessing_sha256'] == meta['sha256'], f'seed {seed}: preprocessing differs'
        final_pt = d / 'checkpoints/final.pt'
        payload = ck.load_checkpoint(final_pt, restore_rng=False)
        assert payload['preprocessing']['sha256'] == meta['sha256']
        model = build_model('classifier', cfg['model'], len(data.features), 1)
        model.load_state_dict(payload['model_state_dict'])
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(x_val).squeeze(-1)).numpy()
        assert np.isclose(bce(val.y, p), st['final_validation_loss'], rtol=1e-9), (seed, bce(val.y, p))
        with (d / 'predictions_val.csv').open() as f:
            logged = {r['design_id']: float(r['prob_valid']) for r in csv.DictReader(f)}  # column holds sample_id
        assert sorted(logged) == sorted(val.sample_id)
        assert np.allclose(p, [logged[s] for s in val.sample_id], rtol=1e-12, atol=1e-15), seed
        runs.append({'seed': seed, 'dir': d, 'cfg': cfg, 'status': st, 'final_pt': final_pt,
                     'state': payload['model_state_dict'], 'p_val': p})

    selection = {
        'task': 'classifier (AC acceptability: 1 = AC acceptable)',
        'label_key': tcfg['label_key'],
        'stage': ('owner decision 2026-11-29 on validation evidence: rev1, the recipe kept after the width/depth/L2 '
                  'tuning (train + val only, test not loaded)'),
        'decision': {'date': '2026-11-29', 'by': 'owner', 'quote': 'OK. Freeze rev 1',
                     'context': ("reply to the tuning result; the agent's recommendation was option (a), keep rev1 "
                                 '(32 x 32, alpha 0.01)'),
                     'record': 'docs/decisions.md, entry 2026-11-29 (AC classifier: width, depth and L2 after tuning)'},
        'evidence': ['experiments/2026-11-29-rev1-training', 'experiments/2026-11-29-ac-classifier-tuning'],
        'member_stage': STAGE, 'seeds': SEEDS, 'member_run_ids': [r['cfg']['run_id'] for r in runs],
        'weights': f'end-of-recipe checkpoints/final.pt (epoch {EPOCHS}); not best.pt',
        'ensemble_rule': "mean of the members' P(acceptable); predicted acceptable if the mean >= threshold",
        'threshold': tcfg['threshold'],
        'threshold_note': 'the recipe threshold, used for every reported count; no other threshold has been chosen',
        'selected_model': tcfg['model'],
        'config': rel(CONFIG), 'config_sha256': sha(CONFIG),
        'data': exp['data'], 'dataset_hashes': data.dataset_hashes, 'split_hash': data.split_hash,
        'split_counts': data.split_counts, 'preprocessing_sha256': meta['sha256'],
    }
    out_dir.mkdir(exist_ok=True)
    torch.save({'task': 'classifier', 'features': data.features, 'targets': data.targets,
                'threshold': tcfg['threshold'], 'model': tcfg['model'], 'preprocessing': meta,
                'member_state_dicts': [r['state'] for r in runs], 'member_run_ids': selection['member_run_ids'],
                'selection': selection, 'environment': environment()}, ens_path)

    # the file, as loaded, must be exactly rev1
    ens = Ensemble(ens_path)
    p_ens = ens.raw_outputs(val.x_raw)
    assert np.allclose(p_ens, np.mean([r['p_val'] for r in runs], axis=0), rtol=0, atol=1e-12)
    assert ens.member_run_ids == selection['member_run_ids'] and ens.features == data.features
    assert ens.threshold == 0.5 and np.array_equal(ens.predict(val.x_raw)[1], p_ens >= 0.5)
    m = classifier_metrics(val.y, p_ens, 0.5)
    ref = json.loads((TUNING / 'final_comparison.json').read_text())
    assert ref['runs']['rev1'] == selection['member_run_ids']
    r1 = ref['rev1']['ensemble']
    assert np.isclose(m['bce'], r1['val_bce'], rtol=1e-9) and np.isclose(m['accuracy'], r1['val_accuracy'], rtol=1e-12)
    assert (m['fp_invalid_accepted'], m['fn_valid_rejected']) == (r1['false_accepts'], r1['false_rejects'])

    atomic_write_json(val_path, {'task': 'classifier', 'member_run_ids': ens.member_run_ids, 'split': 'val',
                                 'metrics': m})
    text = json.dumps(selection, indent=2) + '\n'
    sel_path.write_text(text)
    sel_copy.write_text(text)

    # validation threshold sweep (information only; the stored threshold stays 0.5)
    sweep = []
    for t in THRESHOLDS:
        mt = classifier_metrics(val.y, p_ens, t)
        sweep.append({'threshold': t, 'predicted_acceptable': int(mt['tp'] + mt['fp_invalid_accepted']),
                      'false_accepts': mt['fp_invalid_accepted'], 'false_rejects': mt['fn_valid_rejected'],
                      'errors': mt['fp_invalid_accepted'] + mt['fn_valid_rejected'], 'accuracy': mt['accuracy'],
                      'false_accept_rate_of_rejects': mt['false_acceptance_rate'],
                      'acceptable_kept': mt['valid_retention'], 'precision': mt['precision']})
    with sweep_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)

    rows = {}
    with (ROOT / exp['data']['ml_dir'] / 'classifier.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['split'] == 'val':
                rows[r['sample_id']] = r
    assert sorted(rows) == sorted(val.sample_id)
    with prob_path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'design_id', 'ac_acceptable', 'p_acceptable_ensemble', 'p_s17', 'p_s29', 'p_s43',
                    'predicted_acceptable_at_0.5', 'gain_margin_db', 'phase_margin_deg', 'reject_reasons', 'label_source'])
        for i, sid in enumerate(val.sample_id):
            r = rows[sid]
            assert r['ac_acceptable'] == int(val.y[i])
            gm, pm = r['gain_margin_db'], r['phase_margin_deg']
            w.writerow([sid, r['design_id'], r['ac_acceptable'], f'{p_ens[i]:.6g}']
                       + [f"{x['p_val'][i]:.6g}" for x in runs] + [int(p_ens[i] >= 0.5),
                       '' if gm is None else f'{gm:.4f}', '' if pm is None else f'{pm:.4f}',
                       '+'.join(r['reject_reasons']), r['label_source']])

    manifest = {
        'frozen_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'model': 'AC classifier rev1 = acq-rev1-h32-a0.01 seeds 17/29/43, 3-member ensemble',
        'note': 'frozen on validation evidence only; the test split has not been loaded for this model',
        'ensemble': rel(ens_path), 'ensemble_sha256': sha(ens_path), 'ensemble_bytes': ens_path.stat().st_size,
        'selection': rel(sel_path), 'selection_sha256': sha(sel_path),
        'members': [{'seed': r['seed'], 'run_id': r['cfg']['run_id'], 'final_pt': rel(r['final_pt']),
                     'final_pt_sha256': sha(r['final_pt']), 'final_val_bce_logged': r['status']['final_validation_loss'],
                     'val_metrics_at_0.5': classifier_metrics(val.y, r['p_val'], 0.5)} for r in runs],
        'checks': {'members_reproduce_logged_val_bce_and_predictions_csv': True,
                   'ensemble_equals_member_mean_atol': 1e-12,
                   'val_metrics_equal_tuning_final_comparison_rev1': rel(TUNING / 'final_comparison.json')},
        'val_metrics': rel(val_path), 'val_at_0.5': m,
        'environment': environment()}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('frozen_utc', 'ensemble', 'ensemble_sha256', 'ensemble_bytes')}, indent=2))
    print({k: m[k] for k in ('bce', 'accuracy', 'fp_invalid_accepted', 'fn_valid_rejected')})
    for s in sweep:
        print(s)


if __name__ == '__main__':
    main()
