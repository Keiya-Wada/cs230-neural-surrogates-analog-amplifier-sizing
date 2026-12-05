"""Check that a longer regressor run is an exact continuation of shorter runs with the same seed and recipe.

With a constant learning rate and seeded minibatch order, a run of N epochs should equal the first N epochs of a
longer run. For each shorter run, compares every logged loss/regressor metric at its final epoch with the longer
run's metrics at that epoch, and writes prefix_check.json into --out. Read-only; never loads test.

  .venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/prefix_check.py \
      --long nolbfgs-12000ep --short baseline-nolbfgs,nolbfgs-8000ep --seed 17 --out experiments/2026-11-08-regressor-12000ep-s17
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/nmcnr-v2-5000-torch/regressor'


def run_dir(stage, seed):
    hits = sorted(d for d in RUNS.glob(f'{stage}-*-s{seed}-*')
                  if json.loads((d / 'status.json').read_text()).get('state') == 'completed')
    if not hits:
        raise SystemExit(f'no completed {stage} seed {seed} run')
    return hits[-1]


def evals(d):
    return {r['step']: r for r in map(json.loads, (d / 'metrics.jsonl').read_text().splitlines())
            if 'loss/val_prediction' in r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', required=True)
    ap.add_argument('--short', required=True, help='comma-separated stages')
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    long_dir = run_dir(a.long, a.seed)
    long_cfg, long_ev = json.loads((long_dir / 'config.json').read_text()), evals(long_dir)
    results = []
    for stage in a.short.split(','):
        d = run_dir(stage, a.seed)
        cfg, ev = json.loads((d / 'config.json').read_text()), evals(d)
        end = max(ev)
        same_recipe = ({k: v for k, v in cfg['model'].items() if k != 'adam'} ==
                       {k: v for k, v in long_cfg['model'].items() if k != 'adam'} and
                       {k: v for k, v in cfg['model']['adam'].items() if k != 'epochs'} ==
                       {k: v for k, v in long_cfg['model']['adam'].items() if k != 'epochs'})
        keys = [k for k in ev[end] if k.startswith(('loss/', 'regressor/'))]
        diffs = [k for k in keys if long_ev[end].get(k) != ev[end][k]]
        results.append({'short_run': d.name, 'epoch': end, 'same_recipe_except_epochs': same_recipe,
                        'metrics_compared': len(keys), 'identical': not diffs and same_recipe, 'differing': diffs})
        print(f'{stage} @ epoch {end}: {len(keys)} metrics, identical={not diffs and same_recipe}')
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prefix_check.json').write_text(json.dumps({'long_run': long_dir.name, 'seed': a.seed, 'checks': results},
                                                      indent=2) + '\n')


if __name__ == '__main__':
    main()
