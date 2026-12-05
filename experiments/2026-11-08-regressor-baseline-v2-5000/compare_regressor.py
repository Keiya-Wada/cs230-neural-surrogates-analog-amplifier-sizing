"""Summarize regressor runs on the 5,000-design dataset (validation only), grouped by run stage.

Reads every completed run under runs/nmcnr-v2-5000-torch/regressor/ whose stage starts with one of --stages,
and writes into --out (default: this folder):
  results_per_run.csv   one row per run: end-of-recipe validation metrics (final.pt), best observed val MSE
  results_summary.csv   mean / std / min / max over seeds per stage
  loss_curves.csv       stage, seed, run_id, epoch, train_mse, val_mse: the values in the plot
  loss_curves.png       drawn from loss_curves.csv (--plot-only redraws without runs/)
Loss = mean squared error over all rows and the 4 standardized targets (gain, log10 UGBW, PM, log10 power),
as logged (equals regressor/val_mse_std_total; the selection metric).
Derived outputs only; safe to regenerate. Trains nothing and never loads test.

  .venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/compare_regressor.py --stages baseline-nolbfgs
"""
import argparse
import csv
import json
from pathlib import Path
import statistics as stats
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'runs/nmcnr-v2-5000-torch/regressor'
CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2_5000.json'
_VAL = {}
CATEGORICAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
# (column, metrics.jsonl key) reported per run; units: dB, %, deg, %
METRICS = [
    ('val_mse_std', 'loss/val_prediction'), ('train_mse_std', 'loss/train_prediction'),
    ('mse_gain', 'regressor/val_mse_std_gain_db'), ('mse_ugbw', 'regressor/val_mse_std_ugbw_hz'),
    ('mse_pm', 'regressor/val_mse_std_pm_deg'), ('mse_power', 'regressor/val_mse_std_power_uw'),
    ('gain_mae_db', 'regressor/val_gain_db_mae'), ('gain_p95_db', 'regressor/val_gain_db_p95_abs'),
    ('gain_p99_db', 'regressor/val_gain_db_p99_abs'), ('gain_max_db', 'regressor/val_gain_db_max_abs'),
    ('ugbw_median_rel_pct', 'regressor/val_ugbw_hz_median_rel_pct'), ('ugbw_p95_rel_pct', 'regressor/val_ugbw_hz_p95_rel_pct'),
    ('ugbw_max_rel_pct', 'regressor/val_ugbw_hz_max_rel_pct'),
    ('pm_mae_deg', 'regressor/val_pm_deg_mae'), ('pm_p95_deg', 'regressor/val_pm_deg_p95_abs'),
    ('pm_p99_deg', 'regressor/val_pm_deg_p99_abs'), ('pm_max_deg', 'regressor/val_pm_deg_max_abs'),
    ('pm_design_worst_variant_mean_deg', 'regressor/val_pm_deg_design_worst_variant_mean_abs'),
    ('power_median_rel_pct', 'regressor/val_power_uw_median_rel_pct'), ('power_p95_rel_pct', 'regressor/val_power_uw_p95_rel_pct'),
    ('power_max_rel_pct', 'regressor/val_power_uw_max_rel_pct'),
]


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]


def p99_from_checkpoint(run_dir, cfg):
    """Gain and PM 99th-percentile absolute error of final.pt on validation, for runs logged before the
    pipeline recorded p99 (2026-11-08). Same computation as metrics.regressor_metrics (numpy linear quantile)."""
    sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
    import torch
    from circuit_torch.data import Preprocessor, load_task
    from circuit_torch.models import build_model
    if 'val' not in _VAL:
        exp = json.loads(CONFIG.read_text())
        _VAL['val'] = load_task('regressor', exp['tasks']['regressor'], exp['data'], ROOT, ('val',)).splits['val']
    val = _VAL['val']
    p = torch.load(run_dir / 'checkpoints/final.pt', map_location='cpu', weights_only=True)
    prep = Preprocessor.from_metadata(p['preprocessing'])
    model = build_model('regressor', cfg['model'], len(cfg['features']), len(cfg['targets']))
    model.load_state_dict(p['model_state_dict'])
    model.eval()
    with torch.no_grad():
        y = prep.physical(model(torch.as_tensor(prep.x(val), dtype=torch.float64)).numpy())
    names = [t['name'] for t in cfg['targets']]
    return {f'regressor/val_{n}_p99_abs': float(np.quantile(np.abs(y[:, names.index(n)] - val.y[:, names.index(n)]), .99))
            for n in ('gain_db', 'pm_deg')}


def collect(stages):
    found = {}
    for d in sorted(RUNS.glob('*')):
        if not (d / 'config.json').exists():
            continue
        cfg, st = json.loads((d / 'config.json').read_text()), json.loads((d / 'status.json').read_text())
        if st.get('state') != 'completed' or not any(cfg['stage'].startswith(s) for s in stages):
            continue
        assert cfg['splits_loaded'] == ['train', 'val']
        found[(cfg['stage'], cfg['seed'])] = (d, cfg, st)  # latest run wins
    if not found:
        raise SystemExit(f'no completed runs with stage prefix {stages} under {RUNS}')
    rows, curves = [], []
    for (stage, seed), (d, cfg, st) in sorted(found.items()):
        evals = [r for r in read_jsonl(d / 'metrics.jsonl') if 'loss/val_prediction' in r]
        m = evals[-1]
        if 'regressor/val_gain_db_p99_abs' not in m:
            m = {**m, **p99_from_checkpoint(d, cfg)}
        model = cfg['model']
        row = {'stage': stage, 'seed': seed, 'run_id': d.name, 'hidden': json.dumps(model['hidden']),
               'activation': model['activation'], 'alpha': model['alpha'], 'epochs': model['adam']['epochs'],
               'lbfgs': model['lbfgs'] is not None, 'final_phase': m['phase']}
        row.update({c: m[k] for c, k in METRICS})
        row.update({'best_val_mse_observed': st['best_validation_loss'], 'best_val_step_observed': st['best_validation_step'],
                    'elapsed_s': st['elapsed_s'], 'data_key': json.dumps([cfg['dataset_hashes'], cfg['split_hash']])})
        rows.append(row)
        curves += [{'stage': stage, 'seed': seed, 'run_id': d.name, 'epoch': r['step'],
                    'train_mse': r['loss/train_prediction'], 'val_mse': r['loss/val_prediction']} for r in evals]
    if len({r['data_key'] for r in rows}) != 1:
        raise SystemExit('runs differ in dataset or split; not comparable')
    for r in rows:
        del r['data_key']
    return rows, curves


def summarize(rows):
    out = []
    for stage in dict.fromkeys(r['stage'] for r in rows):
        g = [r for r in rows if r['stage'] == stage]
        row = {'stage': stage, 'n_seeds': len(g), 'seeds': ' '.join(str(r['seed']) for r in g)}
        for c in [c for c, _ in METRICS] + ['best_val_mse_observed', 'best_val_step_observed', 'elapsed_s']:
            vals = [r[c] for r in g]
            row[f'{c}_mean'] = stats.mean(vals)
            row[f'{c}_std'] = stats.stdev(vals) if len(vals) > 1 else 0.0
            row[f'{c}_min'], row[f'{c}_max'] = min(vals), max(vals)
        out.append(row)
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_curves(path):
    with open(path, newline='') as f:
        return [{**r, 'seed': int(r['seed']), 'epoch': int(r['epoch']), 'train_mse': float(r['train_mse']),
                 'val_mse': float(r['val_mse'])} for r in csv.DictReader(f)]


def plot(curves, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stages = list(dict.fromkeys(c['stage'] for c in curves))
    if len(stages) > len(CATEGORICAL):
        raise SystemExit('more stages than distinct colours')
    color = dict(zip(stages, CATEGORICAL))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, facecolor=SURFACE, layout='constrained')
    for ax, key, panel in ((axes[0], 'train_mse', 'Train MSE (standardized targets)'),
                           (axes[1], 'val_mse', 'Validation MSE (standardized targets)')):
        for stage in stages:
            seeds = sorted({c['seed'] for c in curves if c['stage'] == stage})
            for i, s in enumerate(seeds):
                pts = [c for c in curves if c['stage'] == stage and c['seed'] == s]
                ax.plot([p['epoch'] for p in pts], [p[key] for p in pts], color=color[stage],
                        lw=1.6 if i == 0 else 1.0, alpha=1 if i == 0 else 0.45,
                        label=f'{stage} (seed {s} bold)' if i == 0 else None)
        ax.set_yscale('log')
        ax.set_title(panel, fontsize=9, color=INK, loc='left')
        ax.set_xlabel('Adam epoch', fontsize=8, color=INK2)
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(which='both', colors=INK2, labelsize=7)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel('mean squared error (log scale)', fontsize=8, color=INK2)
    axes[1].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha='left')
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Summarize regressor runs by stage (validation only).')
    ap.add_argument('--stages', default='baseline-nolbfgs', help='comma-separated stage prefixes')
    ap.add_argument('--out', default=str(HERE))
    ap.add_argument('--title', default='Regressor on nmcnr-v2-5000 (validation only)')
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    if not a.plot_only:
        out.mkdir(parents=True, exist_ok=True)
        rows, curves = collect([s for s in a.stages.split(',') if s])
        summary = summarize(rows)
        write_csv(out / 'results_per_run.csv', rows)
        write_csv(out / 'results_summary.csv', summary)
        write_csv(out / 'loss_curves.csv', curves)
        for s in summary:
            print(f"{s['stage']} ({s['n_seeds']} seeds)  val MSE {s['val_mse_std_mean']:.5f} ± {s['val_mse_std_std']:.5f}  "
                  f"train {s['train_mse_std_mean']:.5f}  gain MAE {s['gain_mae_db_mean']:.3f} dB  "
                  f"gain p99 {s['gain_p99_db_mean']:.2f} dB  UGBW med {s['ugbw_median_rel_pct_mean']:.2f}%  "
                  f"PM MAE {s['pm_mae_deg_mean']:.2f} p99 {s['pm_p99_deg_mean']:.1f} (max {s['pm_max_deg_mean']:.1f}) deg  "
                  f"power med {s['power_median_rel_pct_mean']:.2f}%  best obs {s['best_val_mse_observed_mean']:.5f} "
                  f"@ {s['best_val_step_observed_mean']:.0f}")
    plot(read_curves(out / 'loss_curves.csv'), out / 'loss_curves.png', a.title)


if __name__ == '__main__':
    main()
