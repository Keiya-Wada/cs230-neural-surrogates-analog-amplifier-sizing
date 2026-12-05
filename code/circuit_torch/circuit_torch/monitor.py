"""TrainingMonitor: generic sink for named scalar metrics, histograms and events.

Writes TensorBoard event files (read-only dashboard), append-only metrics.jsonl / events.jsonl,
and a console line. It knows nothing about layers, tasks or output counts; tasks supply an
optional dashboard layout of regex tag patterns.
"""
import json
import math
from pathlib import Path
import time

from .fileio import replace

try:
    from torch.utils.tensorboard import SummaryWriter  # needs the `tensorboard` package
except ImportError:  # dashboard optional; files and console still work
    SummaryWriter = None

# Numeric codes so run state and optimizer phase can be charted next to the losses.
RUN_STATE_CODES = {'running': 0, 'stopping': 1, 'stopped': 2, 'completed': 3, 'failed': 4}
PHASE_CODES = {'init': 0, 'adam': 0, 'lbfgs_pending': 0, 'lbfgs': 1, 'done': 2}

# Generic panels shared by every task. Tag entries are regexes (TensorBoard custom scalars).
# Colors distinguish runs; within a run the two loss lines differ by marker and are named in the tooltip.
BASE_LAYOUT = {
    '1 Loss': {
        'Train prediction loss (loss/train_prediction) vs Validation prediction loss (loss/val_prediction), unpenalized':
            [r'loss/(train|val)_prediction'],
        'Training objective (includes L2 penalty)': [r'optimization/.*objective'],
        'Optimizer phase at each evaluation (0 = Adam, 1 = L-BFGS)': [r'optimization/phase_lbfgs'],
    },
    '4 Health': {
        'Run state (0 running, 1 stopping, 2 stopped, 3 completed, 4 failed)': [r'status/run_state'],
        'Optimizer phase (0 Adam, 1 L-BFGS, 2 done)': [r'status/optimizer_phase'],
        'Gradient and parameter L2 norms (no clipping)': [r'health/(grad|param)_norm'],
        'Non-finite values (1 = failure)': [r'health/nonfinite'],
        'Adam throughput (train samples/s)': [r'time/samples_per_s'],
        'Training time per epoch (s)': [r'time/epoch_s'],
        'Monitoring overhead (fraction of elapsed time)': [r'time/monitor_overhead_frac'],
        'Progress (fraction of Adam epochs)': [r'progress/fraction'],
    },
}


def _finite_or_none(v):
    v = float(v)
    return v if math.isfinite(v) else None


class TrainingMonitor:
    def __init__(self, run_dir, tensorboard=True, layout=None, purge_step=None, console_label=None):
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / 'metrics.jsonl'
        self.events_path = self.run_dir / 'events.jsonl'
        self.label = console_label or self.run_dir.name
        self.writer = None
        if tensorboard and SummaryWriter is not None:
            self.writer = SummaryWriter(str(self.run_dir / 'tensorboard'), purge_step=purge_step, flush_secs=5)
            full = {**BASE_LAYOUT, **(layout or {})}
            self.writer.add_custom_scalars({cat: {title: ['Multiline', tags] for title, tags in charts.items()}
                                            for cat, charts in sorted(full.items())})
        elif tensorboard:
            self.event('warning', 'tensorboard not installed; dashboard disabled, files still written', step=0)

    @staticmethod
    def truncate_after(run_dir, step):
        """On resume, drop log rows written after the checkpoint being resumed (atomic rewrite)."""
        for name in ('metrics.jsonl', 'events.jsonl'):
            path = Path(run_dir) / name
            if not path.exists():
                continue
            keep = [line for line in path.read_text().splitlines() if line and json.loads(line)['step'] <= step]
            tmp = path.with_suffix('.tmp')
            tmp.write_text(''.join(line + '\n' for line in keep))
            replace(tmp, path)

    def log(self, step, metrics, phase=None):
        row = {'step': int(step), 'time': time.time(), 'phase': phase,
               **{k: _finite_or_none(v) if isinstance(v, float) else v for k, v in metrics.items()}}
        with self.metrics_path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        if self.writer is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.writer.add_scalar(k, float(v), int(step))

    def state(self, step, state, phase):
        """Chart the run state and optimizer phase, and note each change in the Text tab."""
        self.log(step, {'status/run_state': float(RUN_STATE_CODES[state]),
                        'status/optimizer_phase': float(PHASE_CODES.get(phase, 0))}, phase)
        if self.writer is not None:
            self.writer.add_text('status', f'step {step}: {state} (phase {phase})', int(step))
            self.writer.flush()

    def histogram(self, tag, values, step):
        if self.writer is not None:
            self.writer.add_histogram(tag, values, int(step))

    def event(self, kind, message, step, **extra):
        """kind: info | warning | error. Warnings are observations, never control signals."""
        row = {'step': int(step), 'time': time.time(), 'kind': kind, 'message': message, **extra}
        with self.events_path.open('a') as f:
            f.write(json.dumps(row, default=str) + '\n')
        if self.writer is not None:
            self.writer.add_text(f'events/{kind}', f'step {step}: {message}', int(step))
        print(f'[{self.label}] {kind.upper()} step {step}: {message}', flush=True)

    def console(self, text):
        print(f'[{self.label}] {text}', flush=True)

    def flush(self):
        if self.writer is not None:
            self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()
