"""MetricAdapters: task-specific metrics computed from prediction arrays (model-independent).

Classifier outputs are P(valid); regressor outputs are standardized model-space predictions.
Everything here runs on train or validation data only.
"""
import csv
import json
from pathlib import Path

import numpy as np

from .fileio import replace

EPS = np.finfo(float).eps


def bce(y, p):
    """Mean binary cross-entropy with probabilities clipped to [eps, 1 - eps]."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------------------- classifier
def classifier_metrics(y, p, threshold):
    """Confusion counts and rates. 1 = OP-valid; predicted valid means p >= threshold."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    ratio = lambda a, b: a / b if b else float('nan')
    return {'bce': bce(y, p), 'accuracy': ratio(tp + tn, len(y)),
            'tp': tp, 'tn': tn, 'fp_invalid_accepted': fp, 'fn_valid_rejected': fn,
            'false_acceptance_rate': ratio(fp, fp + tn),   # of all invalid designs
            'valid_retention': ratio(tp, tp + fn),          # of all valid designs (= recall)
            'precision': ratio(tp, tp + fp), 'n_valid': tp + fn, 'n_invalid': fp + tn}


# ----------------------------------------------------------------------------- regressor
def target_errors(t, y_true, y_pred):
    """Per-row error for one target: absolute (report units) or relative (fraction)."""
    if t['error'] == 'rel':
        return np.abs(y_pred / y_true - 1)
    return np.abs(y_pred - y_true)


def regressor_metrics(targets, y_true, y_pred, z_true, z_pred, design_ids):
    """Row-level and design-grouped metrics. y_* in report units, z_* standardized model space."""
    out = {'mse_std_total': float(((z_pred - z_true) ** 2).mean())}
    order = {d: i for i, d in enumerate(dict.fromkeys(design_ids))}
    group = np.array([order[d] for d in design_ids])
    n_groups = len(order)
    for i, t in enumerate(targets):
        name = t['name']
        out[f'mse_std_{name}'] = float(((z_pred[:, i] - z_true[:, i]) ** 2).mean())
        abs_err = np.abs(y_pred[:, i] - y_true[:, i])
        out[f'{name}_mae'] = float(abs_err.mean())
        if t['error'] == 'rel':
            rel = target_errors(t, y_true[:, i], y_pred[:, i]) * 100
            out[f'{name}_median_rel_pct'] = float(np.median(rel))
            out[f'{name}_p95_rel_pct'] = float(np.quantile(rel, .95))
            out[f'{name}_max_rel_pct'] = float(rel.max())
            err, unit = rel, 'pct'
        else:
            out[f'{name}_p95_abs'] = float(np.quantile(abs_err, .95))
            out[f'{name}_p99_abs'] = float(np.quantile(abs_err, .99))
            out[f'{name}_max_abs'] = float(abs_err.max())
            err, unit = abs_err, 'abs'
        per_mean = np.bincount(group, err, n_groups) / np.bincount(group, minlength=n_groups)
        per_worst = np.full(n_groups, -np.inf)
        np.maximum.at(per_worst, group, err)
        out[f'{name}_design_mean_{unit}'] = float(per_mean.mean())
        out[f'{name}_design_worst_variant_mean_{unit}'] = float(per_worst.mean())
        if t.get('spec_min') is not None:  # diagnostic only, when the spec applies
            s = t['spec_min']
            out[f'{name}_spec_false_pass'] = int(((y_pred[:, i] >= s) & (y_true[:, i] < s)).sum())
            out[f'{name}_spec_false_fail'] = int(((y_pred[:, i] < s) & (y_true[:, i] >= s)).sum())
    return out


# ----------------------------------------------------------------------------- adapters
def write_csv(path, rows):
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    replace(tmp, path)


class ClassifierAdapter:
    prefix = 'classifier'

    def __init__(self, threshold, features):
        self.threshold, self.features = threshold, features

    @staticmethod
    def selection_loss(p, y):
        """Unpenalized validation BCE (the selection metric)."""
        return bce(y, p)

    def evaluate(self, p_val, data_val, prep):
        m = classifier_metrics(data_val.y, p_val, self.threshold)
        scalars = {f'{self.prefix}/val_{k}': v for k, v in m.items() if k != 'bce'}
        return scalars, {f'{self.prefix}/val_prob_valid': np.asarray(p_val)}

    def evaluate_train(self, p_train, y_train):
        """Train-split accuracy and error counts at the same evaluation (the train BCE is logged by the engine)."""
        m = classifier_metrics(y_train, p_train, self.threshold)
        keep = ('accuracy', 'fp_invalid_accepted', 'fn_valid_rejected', 'n_invalid', 'n_valid')
        return {f'{self.prefix}/train_{k}': m[k] for k in keep}

    def dashboard_layout(self):
        return {'2 Classifier (validation)': {
            'Errors with denominators: FP of n_invalid, FN of n_valid':
                [r'classifier/val_(fp_invalid_accepted|fn_valid_rejected|n_invalid|n_valid)$'],
            'False-acceptance rate (of invalid) and valid retention (of valid)': [r'classifier/val_(false_acceptance_rate|valid_retention)'],
            'Accuracy and precision': [r'classifier/val_(accuracy|precision)'],
            'Accuracy: train and validation': [r'classifier/(train|val)_accuracy$'],
        }}

    def export(self, p_val, data_val, prep, run_dir, validated_path=None):
        pred = (np.asarray(p_val) >= self.threshold).astype(int)
        rows = [{'design_id': d, 'true_op_label': int(y), 'prob_valid': float(pi), 'pred_op_label': int(k),
                 'correct': int(k == y), 'error_type': '' if k == y else ('invalid_accepted' if y == 0 else 'valid_rejected')}
                for d, y, pi, k in zip(data_val.design_id, data_val.y, p_val, pred)]
        write_csv(Path(run_dir) / 'predictions_val.csv', rows)
        wrong = [r for r in rows if not r['correct']]
        if wrong and validated_path and Path(validated_path).exists():
            # join device-level SPICE diagnostics for inspection only; they are not model inputs
            want, diag = {r['design_id'] for r in wrong}, {}
            with Path(validated_path).open() as f:
                for line in f:
                    rec = json.loads(line)
                    if rec['sample_id'] in want:
                        devs = rec['op']['devices']
                        margins = {k: v['saturation_margin_v'] for k, v in devs.items()
                                   if v.get('saturation_margin_v') is not None}
                        tight = min(margins, key=margins.get) if margins else ''
                        diag[rec['sample_id']] = {
                            'op_status': rec['op']['status'],
                            'failed_devices': ';'.join(k for k, v in devs.items() if v['status'] != 'pass'),
                            'tightest_device': tight, 'tightest_margin_v': margins.get(tight)}
            wrong = [{**r, **diag.get(r['design_id'], {})} for r in wrong]
        if wrong:
            write_csv(Path(run_dir) / 'misclassified_val.csv', wrong)
        return len(wrong)


class RegressorAdapter:
    prefix = 'regressor'

    def __init__(self, targets, features, worst_k=10):
        self.targets, self.features, self.worst_k = targets, features, worst_k

    @staticmethod
    def selection_loss(z_pred, z_true):
        """Unpenalized standardized-target MSE (the selection metric)."""
        return float(((np.asarray(z_pred) - z_true) ** 2).mean())

    def evaluate(self, z_val, data_val, prep):
        m = regressor_metrics(self.targets, data_val.y, prep.physical(z_val), prep.y(data_val), z_val, data_val.design_id)
        return {f'{self.prefix}/val_{k}': v for k, v in m.items()}, {}

    def dashboard_layout(self):
        charts = {'Standardized MSE per target (selection metric = total)': [r'regressor/val_mse_std_']}
        for t in self.targets:
            n, unit = t['name'], t.get('unit', '')
            if t['error'] == 'rel':
                charts[f'{n}: median and 95th-percentile relative error (%)'] = [rf'regressor/val_{n}_(median|p95)_rel_pct']
                charts[f'{n}: mean absolute error ({unit})'] = [rf'regressor/val_{n}_mae']
            else:
                charts[f'{n}: MAE, 95th/99th-percentile and max absolute error ({unit})'] = [
                    rf'regressor/val_{n}_(mae|p95_abs|p99_abs|max_abs)']
            if t.get('spec_min') is not None:
                charts[f'{n}: spec boundary disagreements (diagnostic)'] = [rf'regressor/val_{n}_spec_']
        charts['Design-grouped: mean and worst variant per design_id'] = [r'regressor/val_.*_design_']
        return {'3 Regressor (validation)': charts}

    def export(self, z_val, data_val, prep, run_dir, validated_path=None):
        y_pred = prep.physical(z_val)
        rows = []
        for i, t in enumerate(self.targets):
            err = target_errors(t, data_val.y[:, i], y_pred[:, i])
            for rank, j in enumerate(np.argsort(-err)[:self.worst_k], 1):
                row = {'worst_for': t['name'], 'rank': rank, 'sample_id': data_val.sample_id[j],
                       'design_id': data_val.design_id[j], 'compensation_id': data_val.compensation_id[j],
                       'error': float(err[j]), 'error_kind': 'relative' if t['error'] == 'rel' else 'absolute'}
                row.update({f: float(v) for f, v in zip(self.features, data_val.x_raw[j])})
                for k, tt in enumerate(self.targets):
                    row[f'true_{tt["name"]}'] = float(data_val.y[j, k])
                    row[f'pred_{tt["name"]}'] = float(y_pred[j, k])
                rows.append(row)
        write_csv(Path(run_dir) / 'worst_val_predictions.csv', rows)
        return len(rows)


def make_adapter(task, task_cfg, features):
    if task == 'classifier':
        return ClassifierAdapter(task_cfg['threshold'], features)
    return RegressorAdapter(task_cfg['targets'], features, task_cfg.get('worst_k', 10))
