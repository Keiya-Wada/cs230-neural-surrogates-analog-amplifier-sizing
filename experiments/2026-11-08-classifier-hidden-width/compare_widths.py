"""Compare classifier hidden widths 128 / 64 / 32 (two hidden layers each) on validation.

Reads the `width-h<N>` runs under runs/<experiment>/classifier/ (seeds 17, 29, 43) and writes, into --out:
  results_per_run.csv   one row per run (end-of-recipe final.pt metrics; best observed val BCE for reference)
  results_summary.csv   mean / std / min / max over seeds per width
  reproducibility.json  (v1 only) checks that the width-h128 seed-17 rerun equals the frozen baseline bit for bit
  loss_curves.csv       width, seed, run_id, epoch, train_bce, val_bce: the exact values in the plot
  loss_curves_widths.png  drawn from loss_curves.csv (--plot-only redraws it without runs/)
Derived outputs only; safe to regenerate. Trains nothing and never loads test.

  .venv/Scripts/python experiments/2026-11-08-classifier-hidden-width/compare_widths.py          # v1 (defaults)
  .venv/Scripts/python experiments/2026-11-08-classifier-hidden-width/compare_widths.py \
      --experiment nmcnr-v2-5000-torch --out experiments/2026-11-08-classifier-width-v2-5000 --no-baseline-check
"""
import argparse
import csv
import json
from pathlib import Path
import statistics as stats

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / 'runs/nmcnr-v1-1000-torch/classifier'  # set from --experiment in main()
WIDTHS = [128, 64, 32]
SEEDS = [17, 29, 43]
COLORS = {128: '#2a78d6', 64: '#eb6834', 32: '#1baf7a'}  # validated reference palette, categorical slots 1-3
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]


def find_run(width, seed):
    hits = sorted(d for d in RUNS.glob(f'width-h{width}-*-s{seed}-*')
                  if json.loads((d / 'status.json').read_text()).get('state') == 'completed')
    if not hits:
        raise SystemExit(f'no completed width-h{width} seed {seed} run under {RUNS}')
    return hits[-1]


def n_params(state_dict):
    return int(sum(v.numel() for v in state_dict.values()))


def collect():
    rows, curves = [], {}
    for w in WIDTHS:
        for s in SEEDS:
            d = find_run(w, s)
            cfg, st = json.loads((d / 'config.json').read_text()), json.loads((d / 'status.json').read_text())
            assert cfg['model']['hidden'] == [w, w] and cfg['seed'] == s and cfg['splits_loaded'] == ['train', 'val']
            evals = [r for r in read_jsonl(d / 'metrics.jsonl') if 'loss/val_prediction' in r]
            m = evals[-1]
            sd = torch.load(d / 'checkpoints' / 'final.pt', map_location='cpu', weights_only=True)['model_state_dict']
            rows.append({
                'width': w, 'seed': s, 'run_id': d.name, 'params': n_params(sd),
                'val_bce': m['loss/val_prediction'], 'train_bce': m['loss/train_prediction'],
                'val_accuracy': m['classifier/val_accuracy'],
                'fp_invalid_accepted': m['classifier/val_fp_invalid_accepted'],
                'fn_valid_rejected': m['classifier/val_fn_valid_rejected'],
                'errors': m['classifier/val_fp_invalid_accepted'] + m['classifier/val_fn_valid_rejected'],
                'n_val': m['classifier/val_n_valid'] + m['classifier/val_n_invalid'],
                'best_val_bce_observed': st['best_validation_loss'], 'best_val_step_observed': st['best_validation_step'],
                'elapsed_s': st['elapsed_s'], 'dataset_hashes': json.dumps(cfg['dataset_hashes'], sort_keys=True),
                'split_hash': cfg['split_hash']})
            curves[(w, s)] = [(r['step'], r['loss/train_prediction'], r['loss/val_prediction']) for r in evals]
    if len({(r['dataset_hashes'], r['split_hash']) for r in rows}) != 1:
        raise SystemExit('runs differ in dataset or split; not comparable')
    for r in rows:
        del r['dataset_hashes']
    return rows, curves


def summarize(rows):
    out = []
    for w in WIDTHS:
        g = [r for r in rows if r['width'] == w]
        row = {'width': w, 'hidden': f'[{w},{w}]', 'params': g[0]['params'], 'n_seeds': len(g)}
        for k in ('val_bce', 'train_bce', 'val_accuracy', 'errors', 'fp_invalid_accepted', 'fn_valid_rejected',
                  'best_val_bce_observed', 'best_val_step_observed', 'elapsed_s'):
            vals = [r[k] for r in g]
            row[f'{k}_mean'] = stats.mean(vals)
            row[f'{k}_std'] = stats.stdev(vals)
            row[f'{k}_min'], row[f'{k}_max'] = min(vals), max(vals)
        out.append(row)
    return out


def reproducibility():
    base = HERE / 'baseline'
    rerun = find_run(128, 17)
    a = torch.load(base / 'final.pt', map_location='cpu', weights_only=True)
    b = torch.load(rerun / 'checkpoints' / 'final.pt', map_location='cpu', weights_only=True)
    same = all(torch.equal(a['model_state_dict'][k], b['model_state_dict'][k]) for k in a['model_state_dict'])
    return {'baseline_run': json.loads((base / 'baseline.json').read_text())['run_id'], 'rerun': rerun.name,
            'same_training_fingerprint': a['config_fingerprint'] == b['config_fingerprint'],
            'final_weights_bit_identical': same}


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_curves(path, rows, curves):
    """loss_curves.csv: the exact values drawn in loss_curves_widths.png (one row per run and evaluation)."""
    run_id = {(r['width'], r['seed']): r['run_id'] for r in rows}
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['width', 'seed', 'run_id', 'epoch', 'train_bce', 'val_bce'])
        for (width, seed), c in curves.items():
            w.writerows([width, seed, run_id[(width, seed)], step, tr, va] for step, tr, va in c)


def read_curves(path):
    curves = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            curves.setdefault((int(r['width']), int(r['seed'])), []).append(
                (int(r['epoch']), float(r['train_bce']), float(r['val_bce'])))
    return curves


def plot(curves, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=SURFACE, layout='constrained')
    for ax, idx, panel in ((axes[0], 1, 'Train BCE (unpenalized)'), (axes[1], 2, 'Validation BCE')):
        for w in WIDTHS:
            for i, s in enumerate(SEEDS):
                c = curves[(w, s)]
                ax.plot([p[0] for p in c], [p[idx] for p in c], color=COLORS[w], lw=1.6 if i == 0 else 1.0,
                        alpha=1 if i == 0 else 0.45, label=f'{w}x{w}' if i == 0 else None)
        ax.set_yscale('log')
        ax.set_title(panel, fontsize=9, color=INK, loc='left')
        ax.set_xlabel('Adam epoch', fontsize=8, color=INK2)
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, labelsize=7)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel('binary cross-entropy (log scale)', fontsize=8, color=INK2)
    axes[1].legend(title='hidden width', frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK)
    fig.suptitle(title,fontsize=10, color=INK, x=0.01, ha='left')
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    global RUNS
    ap = argparse.ArgumentParser(description='Compare classifier hidden widths on validation.')
    ap.add_argument('--experiment', default='nmcnr-v1-1000-torch')
    ap.add_argument('--out', default=str(HERE))
    ap.add_argument('--no-baseline-check', action='store_true', help='skip the v1 baseline reproducibility check')
    ap.add_argument('--plot-only', action='store_true',
                    help='redraw loss_curves_widths.png from --out/loss_curves.csv alone (runs/ not needed)')
    a = ap.parse_args()
    RUNS = ROOT / 'runs' / a.experiment / 'classifier'
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    title = 'Classifier hidden width, seeds 17 / 29 / 43 (seed 17 bold)'
    if a.experiment != 'nmcnr-v1-1000-torch':
        title = f'Classifier hidden width on {a.experiment}, seeds 17 / 29 / 43 (seed 17 bold)'
    if a.plot_only:
        plot(read_curves(out / 'loss_curves.csv'), out / 'loss_curves_widths.png', title)
        return
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = collect()
    summary = summarize(rows)
    write_csv(out / 'results_per_run.csv', rows)
    write_csv(out / 'results_summary.csv', summary)
    if not a.no_baseline_check:
        (out / 'reproducibility.json').write_text(json.dumps(reproducibility(), indent=2) + '\n')
    write_curves(out / 'loss_curves.csv', rows, curves)
    plot(read_curves(out / 'loss_curves.csv'), out / 'loss_curves_widths.png', title)  # drawn from the CSV itself
    for s in summary:
        print(f"h{s['width']:>3} params {s['params']:>6}  val BCE {s['val_bce_mean']:.4f} ± {s['val_bce_std']:.4f}  "
              f"acc {s['val_accuracy_mean']:.4f}  errors {s['errors_mean']:.2f} (FP {s['fp_invalid_accepted_mean']:.2f} / "
              f"FN {s['fn_valid_rejected_mean']:.2f})  best obs {s['best_val_bce_observed_mean']:.4f} "
              f"@ {s['best_val_step_observed_mean']:.0f}")


if __name__ == '__main__':
    main()
