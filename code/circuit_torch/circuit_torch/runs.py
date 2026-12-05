"""Run manager: unique run directories, config.json, status.json, fingerprints, atomic writes.

Layout: <runs_root>/<experiment_id>/<task>/<run_id>/
"""
import datetime as dt
import json
import os
from pathlib import Path
import platform
import secrets
import subprocess
import sys

from .data import sha256_json
from .fileio import replace

ENGINE_VERSION = 'torch-mlp/1'  # bump if the training loop's numerics change
STATUSES = ('running', 'stopping', 'stopped', 'completed', 'failed')


def atomic_write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n')
    replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def training_fingerprint(run_cfg):
    """Everything that defines the optimization. Instrumentation settings are deliberately excluded,
    so changing logging or checkpoint cadence never makes a run 'incompatible'."""
    keys = ('task', 'seed', 'model', 'features', 'targets', 'threshold', 'engine_version',
            'dataset_hashes', 'split_hash', 'preprocessing_sha256')
    return sha256_json({k: run_cfg[k] for k in keys})


def code_revision(root):
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'code/circuit_torch'], cwd=root,
                                    capture_output=True, text=True).stdout.strip())
        return {'git_commit': rev, 'circuit_torch_dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'git_commit': None, 'circuit_torch_dirty': None}


def environment():
    import numpy, torch
    return {'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': numpy.__version__,
            'torch': str(torch.__version__), 'torch_threads': torch.get_num_threads(),
            'cuda_available': torch.cuda.is_available()}


def new_run_id(stage, short_cfg, seed):
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f'{stage}-{short_cfg}-s{seed}-{stamp}-{secrets.token_hex(2)}'


class Run:
    """One model + configuration + seed + stage. Never reuses an existing directory."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.config_path, self.status_path = self.dir / 'config.json', self.dir / 'status.json'
        self.ckpt_dir = self.dir / 'checkpoints'
        self.stop_file = self.dir / 'STOP_REQUESTED'

    @classmethod
    def create(cls, runs_root, experiment_id, run_cfg, run_id=None):
        run_id = run_id or new_run_id(run_cfg['stage'], run_cfg['config_name'], run_cfg['seed'])
        run = cls(Path(runs_root) / experiment_id / run_cfg['task'] / run_id)
        run.dir.mkdir(parents=True, exist_ok=False)  # refuse to reuse a run directory
        run.ckpt_dir.mkdir()
        run_cfg = {**run_cfg, 'experiment_id': experiment_id, 'run_id': run_id}
        run_cfg['training_fingerprint'] = training_fingerprint(run_cfg)
        atomic_write_json(run.config_path, run_cfg)
        run.update_status(state='running', phase='init', completed_epoch=0, created=_now())
        return run

    @property
    def config(self):
        return read_json(self.config_path)

    @property
    def status(self):
        return read_json(self.status_path) if self.status_path.exists() else {}

    def update_status(self, **fields):
        st = {**self.status, **fields, 'updated': _now()}
        assert st.get('state') in STATUSES, st.get('state')
        atomic_write_json(self.status_path, st)
        return st


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
