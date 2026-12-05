"""Carry the frozen 2026-11-08 classifier selection, unchanged, to the pooled v2 + v3 dataset.

Copies `selected_model` verbatim from ../2026-11-08-classifier-final-h32-a0.1/selection_classifier.json
(7 -> 32 -> 32 -> 1 ReLU, alpha 0.1, Adam lr 1e-3, batch 64, 500 epochs, no L-BFGS; seeds 17/29/43;
threshold 0.5 from the config) and records the pooled dataset/split hashes that `ctorch final` checks.
No hyperparameter is re-selected. Writes runs/nmcnr-v2v3-10000-torch/selection_classifier.json and a
tracked copy here; refuses to overwrite either. Trains nothing; loads train + val only, never test.

  .venv/Scripts/python experiments/2026-11-20-classifier-pooled-10000/carry_selection.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
from circuit_torch.cli import load_config  # noqa: E402
from circuit_torch.data import load_task  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3_10000.json'
FROZEN = ROOT / 'experiments/2026-11-08-classifier-final-h32-a0.1/selection_classifier.json'
FROZEN_CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2_5000.json'


def main():
    cfg, old_cfg = load_config(CONFIG), load_config(FROZEN_CONFIG)
    out = ROOT / cfg['runs_root'] / cfg['experiment_id'] / 'selection_classifier.json'
    copy = HERE / 'selection_classifier.json'
    for p in (out, copy):
        if p.exists():
            raise SystemExit(f'{p} exists; the selection is frozen and never overwritten.')
    frozen = json.loads(FROZEN.read_text())
    tcfg, old_tcfg = cfg['tasks']['classifier'], old_cfg['tasks']['classifier']
    # Everything except the data location must match the configuration the frozen classifier was trained with.
    for key in ('features', 'threshold'):
        if tcfg[key] != old_tcfg[key]:
            raise SystemExit(f'classifier {key} differs from the frozen configuration')
    if cfg['seeds'] != old_cfg['seeds'] or cfg.get('instrumentation') != old_cfg.get('instrumentation'):
        raise SystemExit('seeds or instrumentation differ from the frozen configuration')
    data = load_task('classifier', tcfg, cfg['data'], ROOT, ('train', 'val'))
    sel = {
        'task': 'classifier', 'seed': frozen['seed'],
        'stage': ('owner instruction 2026-11-20: retrain the frozen 2026-11-08 selection unchanged on the pooled '
                  'v2 + v3 dataset (no re-selection; train + val only, test not loaded)'),
        'metric': frozen['metric'], 'candidates': frozen['candidates'],
        'selected_overrides': frozen['selected_overrides'], 'selected_model': frozen['selected_model'],
        'carried_from': {'selection': str(FROZEN.relative_to(ROOT)).replace('\\', '/'),
                         'dataset_hashes': frozen['dataset_hashes'], 'split_hash': frozen['split_hash']},
        'dataset_hashes': data.dataset_hashes, 'split_hash': data.split_hash, 'split_counts': data.split_counts,
        'evidence': frozen['evidence'] + ['experiments/2026-11-08-classifier-final-h32-a0.1'],
        'threshold': tcfg['threshold'],
        'threshold_note': 'threshold 0.5 kept from the 2026-11-08 owner decision; not re-tuned',
    }
    text = json.dumps(sel, indent=2) + '\n'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    copy.write_text(text)
    print(f'carried selection -> {out}\n  model: {sel["selected_model"]}\n  splits: {data.split_counts}')


if __name__ == '__main__':
    main()
