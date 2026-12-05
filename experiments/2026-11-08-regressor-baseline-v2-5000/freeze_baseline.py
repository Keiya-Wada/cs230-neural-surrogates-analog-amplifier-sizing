"""Freeze the regressor baseline on the 5,000-design dataset: the seed-17 `baseline-nolbfgs` run.

Recipe = config default with L-BFGS off: 10 -> 64 -> 64 -> 4, tanh, alpha 1e-4, Adam 4,000 epochs, batch 256,
fresh Glorot initialization, train + val only. Copies the run's small records and final.pt into ./baseline/ and
writes baseline.json with SHA-256 hashes. Refuses to overwrite. Trains nothing; never loads test.

  .venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/freeze_baseline.py
"""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'runs/nmcnr-v2-5000-torch/regressor'
OUT = HERE / 'baseline'
FILES = ['config.json', 'status.json', 'metrics.jsonl', 'events.jsonl', 'worst_val_predictions.csv']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; the baseline is frozen and never overwritten.')
    hits = sorted(d for d in RUNS.glob('baseline-nolbfgs-*-s17-*')
                  if json.loads((d / 'status.json').read_text()).get('state') == 'completed')
    if len(hits) != 1:
        raise SystemExit(f'expected exactly one completed seed-17 baseline-nolbfgs run, found {len(hits)}')
    run = hits[0]
    OUT.mkdir()
    for name in FILES:
        shutil.copy2(run / name, OUT / name)
    shutil.copy2(run / 'checkpoints' / 'final.pt', OUT / 'final.pt')
    cfg, st = json.loads((run / 'config.json').read_text()), json.loads((run / 'status.json').read_text())
    m = [json.loads(l) for l in (run / 'metrics.jsonl').read_text().splitlines() if 'loss/val_prediction' in l][-1]
    record = {
        'name': 'regressor baseline on nmcnr-v2-5000 (config default, L-BFGS off, seed 17)',
        'source_run': str(run.relative_to(ROOT)).replace('\\', '/'), 'run_id': cfg['run_id'],
        'training_fingerprint': cfg['training_fingerprint'], 'model': cfg['model'], 'architecture': cfg['architecture'],
        'seed': cfg['seed'], 'dataset_hashes': cfg['dataset_hashes'], 'split_hash': cfg['split_hash'],
        'split_counts': cfg['split_counts'], 'splits_loaded': cfg['splits_loaded'],
        'validation_at_end': {k.split('/', 1)[1]: v for k, v in m.items() if k.startswith(('loss/', 'regressor/'))},
        'best_val_mse_observed': st['best_validation_loss'], 'best_val_step_observed': st['best_validation_step'],
        'note': 'Validation only; test not loaded. The model is the end-of-recipe final.pt, not best.pt.',
        'sha256': {name: sha256(OUT / name) for name in [*FILES, 'final.pt']},
    }
    (OUT / 'baseline.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'froze baseline {run.name} -> {OUT}')


if __name__ == '__main__':
    main()
