"""Freeze the current PyTorch classifier result as the baseline for this experiment.

Baseline = the 2026-10-30 `compare` run (7 -> 128 -> 128 -> 1, ReLU, alpha 0.01, 500 Adam epochs, seed 17,
train + val only). Copies its small records and final.pt into ./baseline/ and writes baseline.json with
SHA-256 hashes. Refuses to overwrite an existing baseline. Reads runs/ only; trains nothing.

  .venv/Scripts/python experiments/2026-11-08-classifier-hidden-width/freeze_baseline.py
"""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runs/nmcnr-v1-1000-torch/classifier/compare-fe578cbb-s17-20261030T175109Z-7325'
OUT = HERE / 'baseline'
FILES = ['config.json', 'status.json', 'metrics.jsonl', 'events.jsonl', 'predictions_val.csv', 'misclassified_val.csv']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def last_eval(run_dir):
    rows = [json.loads(l) for l in (run_dir / 'metrics.jsonl').read_text().splitlines() if l]
    return [r for r in rows if 'loss/val_prediction' in r][-1]


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; the baseline is frozen and never overwritten.')
    OUT.mkdir()
    for name in FILES:
        shutil.copy2(RUN / name, OUT / name)
    shutil.copy2(RUN / 'checkpoints' / 'final.pt', OUT / 'final.pt')
    cfg, st, m = json.loads((RUN / 'config.json').read_text()), json.loads((RUN / 'status.json').read_text()), last_eval(RUN)
    record = {
        'name': 'classifier baseline (hidden 128x128, seed 17)',
        'source_run': str(RUN.relative_to(ROOT)).replace('\\', '/'),
        'run_id': cfg['run_id'], 'config_name': cfg['config_name'], 'training_fingerprint': cfg['training_fingerprint'],
        'model': cfg['model'], 'architecture': cfg['architecture'], 'seed': cfg['seed'],
        'dataset_hashes': cfg['dataset_hashes'], 'split_hash': cfg['split_hash'], 'split_counts': cfg['split_counts'],
        'splits_loaded': cfg['splits_loaded'],
        'validation_at_end': {
            'bce': m['loss/val_prediction'], 'train_bce': m['loss/train_prediction'],
            'accuracy': m['classifier/val_accuracy'], 'invalid_accepted_fp': m['classifier/val_fp_invalid_accepted'],
            'valid_rejected_fn': m['classifier/val_fn_valid_rejected'], 'n_invalid': m['classifier/val_n_invalid'],
            'n_valid': m['classifier/val_n_valid'], 'precision': m['classifier/val_precision']},
        'best_val_bce_observed': st['best_validation_loss'], 'best_val_step_observed': st['best_validation_step'],
        'note': 'Validation only; test not loaded. The model is the end-of-recipe final.pt, not best.pt.',
        'sha256': {name: sha256(OUT / name) for name in [*FILES, 'final.pt']},
    }
    (OUT / 'baseline.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'froze baseline -> {OUT}')


if __name__ == '__main__':
    main()
