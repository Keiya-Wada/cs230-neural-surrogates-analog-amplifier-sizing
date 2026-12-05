"""CheckpointManager: atomic .pt saves, safe loading, inspection and resume-compatibility checks.

Checkpoints contain only tensors, state_dicts and plain Python values, so they load with
torch.load(weights_only=True): loading never executes pickled code.

  latest     last safely completed epoch          resume source
  best       best validation selection metric     inspection only, never substituted for final
  pre_lbfgs  exact state before the L-BFGS call   recovery boundary for an interrupted L-BFGS
  final      state after the full fixed recipe    the run's model; never overwritten
"""
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .fileio import replace

KINDS = ('latest', 'best', 'pre_lbfgs', 'final')


def capture_rng_state():
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {'python_random': random.getstate(), 'torch_cpu': torch.get_rng_state(),
             'numpy_global': [name, keys.tolist(), int(pos), int(has_gauss), float(cached)]}
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state['python_random'])
    torch.set_rng_state(state['torch_cpu'])
    name, keys, pos, has_gauss, cached = state['numpy_global']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    if 'torch_cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['torch_cuda'])


class CheckpointManager:
    def __init__(self, ckpt_dir):
        self.dir = Path(ckpt_dir)

    def path(self, kind):
        assert kind in KINDS, kind
        return self.dir / f'{kind}.pt'

    def exists(self, kind):
        return self.path(kind).exists()

    def save(self, kind, payload):
        path = self.path(kind)
        if kind == 'final' and path.exists():
            raise FileExistsError(f'{path} exists; a completed run is never overwritten (start a new run)')
        payload = {**payload, 'kind': kind, 'saved_unix': time.time(), 'rng_state': capture_rng_state()}
        tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
        torch.save(payload, tmp)
        replace(tmp, path)  # atomic on the same filesystem; a crash leaves the previous file intact
        return path

    def load(self, kind, restore_rng=True):
        return load_checkpoint(self.path(kind), restore_rng)


def load_checkpoint(path, restore_rng=True):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if restore_rng and payload.get('rng_state'):
        restore_rng_state(payload['rng_state'])
    return payload


def inspect(path):
    p = load_checkpoint(path, restore_rng=False)
    keep = ('kind', 'optimizer_phase', 'completed_epoch', 'seed', 'best_validation_loss', 'best_validation_step',
            'config_fingerprint', 'dataset_hashes', 'split_hash', 'environment', 'engine_version', 'saved_unix')
    out = {k: p.get(k) for k in keep}
    out['run_id'] = p['config']['run_id']
    out['preprocessing_sha256'] = p['preprocessing']['sha256']
    out['parameters'] = {k: list(v.shape) for k, v in p['model_state_dict'].items()}
    return out


def compatibility_problems(payload, expected):
    """Differences between a checkpoint and the run as it would be configured now.
    An empty list means an ordinary resume continues the same experiment."""
    problems = []
    cfg = payload['config']
    checks = [('training configuration fingerprint', payload['config_fingerprint'], expected['training_fingerprint']),
              ('dataset file hashes', payload['dataset_hashes'], expected['dataset_hashes']),
              ('train/val/test split assignment hash', payload['split_hash'], expected['split_hash']),
              ('train-fitted preprocessing hash', payload['preprocessing']['sha256'], expected['preprocessing_sha256']),
              ('seed', payload['seed'], expected['seed']),
              ('run id', cfg['run_id'], expected['run_id']),
              ('training engine version', payload['engine_version'], expected['engine_version']),
              ('PyTorch version', payload['environment']['torch'], expected['environment']['torch'])]
    for name, got, want in checks:
        if got != want:
            problems.append(f'{name} differs: checkpoint={_short(got)} current={_short(want)}')
    if payload['config_fingerprint'] != expected['training_fingerprint']:
        diffs = [k for k in ('model', 'features', 'targets', 'threshold', 'task') if cfg.get(k) != expected.get(k)]
        if diffs:
            problems.append('changed training settings: ' + ', '.join(
                f'{k}: {_short(cfg.get(k))} -> {_short(expected.get(k))}' for k in diffs))
    return problems


def _short(v, n=90):
    s = str(v)
    return s if len(s) <= n else s[:n] + '...'
