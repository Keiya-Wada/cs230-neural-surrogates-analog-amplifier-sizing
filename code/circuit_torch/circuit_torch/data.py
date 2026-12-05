"""Load generator ML tables, apply train-only preprocessing, and fingerprint data and splits.

Transforms match the frozen scikit-learn pipeline: log10 inputs -> standardize with train mean
and scale; regressor targets -> per-target log10 (where configured) -> standardize with train
statistics. Statistics are stored as plain lists so checkpoints stay loadable with
torch.load(weights_only=True).
"""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ('train', 'val', 'test')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass
class SplitData:
    x_raw: np.ndarray            # raw physical inputs, in the task's feature order
    y: np.ndarray                # classifier: 0/1 labels; regressor: physical targets (report units)
    sample_id: list
    design_id: list
    compensation_id: list


@dataclass
class TaskData:
    task: str
    features: list
    targets: list
    splits: dict
    dataset_hashes: dict
    split_hash: str
    split_counts: dict = field(default_factory=dict)


def _read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def load_task(task, task_cfg, data_cfg, root, splits=('train', 'val')):
    """Load one task. Only the requested splits are materialized; dev/select never load test.

    Classifier options (task config): `label_key` names the 0/1 label field of classifier.jsonl rows (default
    'op_label'). A classifier-only dataset may omit regressor.jsonl. Rows that carry a `design_id` (e.g. one row per
    compensation variant) must share their design's split; designs are counted by `design_id`.
    """
    ml = (Path(root) / data_cfg['ml_dir']).resolve()
    cls_path, reg_path = ml / 'classifier.jsonl', ml / 'regressor.jsonl'
    if task == 'regressor' or reg_path.exists():
        reg_rows = _read_jsonl(reg_path)
    else:
        reg_rows = None
    cls_rows = _read_jsonl(cls_path)
    design_split = {r['sample_id']: r['split'] for r in cls_rows}
    leaks = [r['sample_id'] for r in reg_rows or [] if design_split.get(r['design_id']) != r['split']]
    if leaks:
        raise ValueError(f'{len(leaks)} regressor rows are not in their design split, e.g. {leaks[:3]}')
    group_split = {}
    for r in cls_rows:
        if 'design_id' in r and group_split.setdefault(r['design_id'], r['split']) != r['split']:
            raise ValueError(f'design {r["design_id"]} has classifier rows in more than one split')
    hashes = {'classifier.jsonl': sha256_file(cls_path)}
    if reg_rows is not None:
        hashes['regressor.jsonl'] = sha256_file(reg_path)
    split_hash = sha256_json(sorted(design_split.items()))
    label_key = task_cfg.get('label_key', 'op_label')
    features, targets = list(task_cfg['features']), list(task_cfg.get('targets', []))
    rows = cls_rows if task == 'classifier' else reg_rows
    if task == 'regressor' and not all(r['validation']['regressor_eligible'] for r in rows):
        raise ValueError('regressor table contains rows that are not regressor-eligible')
    out = {}
    for s in splits:
        rs = [r for r in rows if r['split'] == s]
        x = np.array([[r['inputs'][f] for f in features] for r in rs], float)
        if task == 'classifier':
            y = np.array([r[label_key] for r in rs], int)
            if not set(np.unique(y)) <= {0, 1}:
                raise ValueError(f'classifier/{s}: label {label_key!r} must be 0 or 1')
            design, comp = [r['sample_id'] for r in rs], [r.get('compensation_id', '') for r in rs]
        else:
            y = np.array([[r['outputs'][t['key']] * t.get('scale', 1.0) for t in targets] for r in rs], float)
            design, comp = [r['design_id'] for r in rs], [r['compensation_id'] for r in rs]
        if not (np.isfinite(x).all() and np.isfinite(y).all() and (x > 0).all()):
            raise ValueError(f'{task}/{s}: non-finite or non-positive inputs/targets')
        out[s] = SplitData(x, y, [r['sample_id'] for r in rs], design, comp)
    counts = {}
    for s in SPLITS:
        rs = [r for r in rows if r['split'] == s]
        counts[s] = {'rows': len(rs), 'designs': len({r.get('design_id', r['sample_id']) for r in rs})}
    return TaskData(task, features, targets, out, hashes, split_hash, counts)


def _mean_scale(a):
    """Same statistics as sklearn StandardScaler: population std, zero variance -> scale 1."""
    mean, std = a.mean(axis=0), a.std(axis=0)
    return mean, np.where(std == 0, 1.0, std)


class Preprocessor:
    """Train-only transforms, fitted once per run on the train split and stored as numbers."""

    def __init__(self, task, targets, x_mean=None, x_scale=None, y_mean=None, y_scale=None):
        self.task, self.targets = task, targets
        self.x_mean, self.x_scale = x_mean, x_scale
        self.y_mean, self.y_scale = y_mean, y_scale

    def fit(self, train):
        self.x_mean, self.x_scale = _mean_scale(np.log10(train.x_raw))
        if self.task == 'regressor':
            self.y_mean, self.y_scale = _mean_scale(self.to_model_space(train.y))
        return self

    def to_model_space(self, y):
        z = np.array(y, float, copy=True)
        for i, t in enumerate(self.targets):
            if t.get('log10'):
                z[:, i] = np.log10(z[:, i])
        return z

    def from_model_space(self, z):
        y = np.array(z, float, copy=True)
        for i, t in enumerate(self.targets):
            if t.get('log10'):
                y[:, i] = 10 ** y[:, i]
        return y

    def x(self, split_or_raw):
        raw = split_or_raw.x_raw if hasattr(split_or_raw, 'x_raw') else np.asarray(split_or_raw, float)
        return (np.log10(raw) - self.x_mean) / self.x_scale

    def y(self, split):
        """Training targets: 0/1 labels (classifier) or standardized model-space targets (regressor)."""
        if self.task == 'classifier':
            return split.y.astype(float)
        return (self.to_model_space(split.y) - self.y_mean) / self.y_scale

    def physical(self, z_pred):
        """Standardized regressor outputs -> report units (dB, Hz, deg, uW)."""
        return self.from_model_space(np.asarray(z_pred) * self.y_scale + self.y_mean)

    def metadata(self):
        meta = {'task': self.task, 'targets': self.targets, 'input_transform': 'log10 -> (x - mean) / scale (train)',
                'x_mean': np.asarray(self.x_mean).tolist(), 'x_scale': np.asarray(self.x_scale).tolist()}
        if self.task == 'regressor':
            meta.update(target_transform='per-target log10 where configured -> (z - mean) / scale (train)',
                        y_mean=np.asarray(self.y_mean).tolist(), y_scale=np.asarray(self.y_scale).tolist())
        meta['sha256'] = sha256_json({k: v for k, v in meta.items() if k != 'sha256'})
        return meta

    @classmethod
    def from_metadata(cls, meta):
        arr = lambda k: np.asarray(meta[k], float) if k in meta else None
        return cls(meta['task'], meta['targets'], arr('x_mean'), arr('x_scale'), arr('y_mean'), arr('y_scale'))
