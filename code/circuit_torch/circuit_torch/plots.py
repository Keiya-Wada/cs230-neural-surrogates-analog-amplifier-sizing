"""Optional static plot of a run's recorded losses: train and validation in distinct colors.

Reads metrics.jsonl only (unsmoothed values) and writes <run_dir>/loss_curves.png. Derived and
safe to regenerate; it never touches checkpoints or training state.
"""
import json
from pathlib import Path

INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
TRAIN, VAL = '#2a78d6', '#eb6834'


def plot_run(run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'config.json').read_text())
    rows = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines() if line]
    rows = [r for r in rows if r.get('loss/train_prediction') is not None]
    if not rows:
        raise SystemExit(f'{run_dir} has no recorded losses yet')
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE, layout='constrained')
    steps = [r['step'] for r in rows]
    ax.plot(steps, [r['loss/train_prediction'] for r in rows], color=TRAIN, lw=1.6, marker='o', ms=3,
            label='Train prediction loss')
    ax.plot(steps, [r['loss/val_prediction'] for r in rows], color=VAL, lw=1.6, ls='--', marker='s', ms=3,
            label='Validation prediction loss')
    lbfgs = [r for r in rows if r.get('phase') == 'lbfgs']
    if lbfgs:
        adam_end = max(r['step'] for r in rows if r.get('phase') == 'adam')
        ax.axvline(adam_end, color=INK2, lw=1, ls=':')
        ax.annotate('Adam -> L-BFGS', xy=(adam_end, 1), xycoords=('data', 'axes fraction'), xytext=(-4, -4),
                    textcoords='offset points', ha='right', va='top', fontsize=8, color=INK2)
    ax.set_yscale('log')
    loss = 'cross-entropy' if cfg['task'] == 'classifier' else 'MSE, standardized targets'
    ax.set_xlabel('step (Adam epoch; L-BFGS point at epochs + iterations)', fontsize=8, color=INK2)
    ax.set_ylabel(f'unpenalized {loss}', fontsize=8, color=INK2)
    ax.set_title(f'{cfg["task"]}  seed {cfg["seed"]}  {cfg["stage"]}  ({cfg["run_id"]})', fontsize=9, color=INK, loc='left')
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=7)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    out = run_dir / 'loss_curves.png'
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out
