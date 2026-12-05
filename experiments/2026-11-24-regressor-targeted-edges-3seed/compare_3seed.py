"""Compare the 3 targeted-edge regressor seeds with the 3 baseline seeds on the same rows (validation only).

  baseline  lrd-C-tail12000 seeds 17/29/43 (2026-11-21 LR-decay experiment): v2 + v3 train, recipe C, alpha 1e-4
  targeted  tgt-C12k seeds 17/29/43 (2026-11-23 seed 17; seeds 29/43 from run_targeted_seeds.py): v2 + v3 + v4w + v4l
Both families are evaluated on the SAME rows of the pooled train/val data (no test rows on disk), with the subsets of
the seed-17 comparison (old_val and its edges, old_val_tail13, the fresh new_val_*, old_train). Standardized MSE uses
ONE common scale: the baseline's train-fitted target scaler (identical for the three baseline seeds, asserted).
Errors are also given in report units (gain dB and PM degrees absolute, UGBW and power relative %).
The 3-seed ensemble averages the seeds' outputs in model space (log10 for UGBW and power), as in the L2 alpha experiment.
Reading criteria A1, A2, B1 and B2 were fixed in README.md before seeds 29 and 43 were trained.

Writes per_model.csv, summary.csv, criteria.json, tail_stability.csv, large_errors_val.csv, training_summary.csv,
epoch_metrics.csv.gz (seeds 29 and 43; seed 17's is in the 2026-11-23 folder) and comparison.json. Trains nothing.

  .venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/compare_3seed.py
"""
import csv
import gzip
import io
import json
from pathlib import Path
import statistics as stats
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
import torch  # noqa: E402
from circuit_torch import cli  # noqa: E402
from circuit_torch.data import Preprocessor, load_task  # noqa: E402
from circuit_torch.metrics import target_errors  # noqa: E402
from circuit_torch.models import build_model  # noqa: E402

NEW_CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3v4e_11800_trainval.json'
OLD_CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3_10000_trainval.json'
FAMILIES = {'baseline': (ROOT / 'runs/nmcnr-v2v3-10000-trainval-torch/regressor', 'lrd-C-tail12000'),
            'targeted': (ROOT / 'runs/nmcnr-v2v3v4e-11800-trainval-torch/regressor', 'tgt-C12k')}
SEEDS = [17, 29, 43]
NEW_SEEDS = [29, 43]
S17_COMPARISON = ROOT / 'experiments/2026-11-23-regressor-targeted-edges-s17/comparison.csv'
TAIL13 = ROOT / 'experiments/2026-11-21-regressor-lr-decay-pooled/large_errors_val.csv'
SHORT = {'gain_db': 'gain', 'ugbw_hz': 'ugbw', 'pm_deg': 'pm', 'power_uw': 'power'}
EDGE_SUBSETS = ['old_val_narrow_W2', 'old_val_short_L3', 'new_val_v4_all']
ALPHA_UPPER = 0.25 * (4.0 / 0.25) ** (2 / 3)  # 1.587: lower edge of the upper third of log alpha in [0.25, 4]
EPOCH_COLS = [
    ('lr', 'optimization/learning_rate'), ('train_mse', 'loss/train_prediction'), ('val_mse', 'loss/val_prediction'),
    ('val_mse_gain', 'regressor/val_mse_std_gain_db'), ('val_mse_ugbw', 'regressor/val_mse_std_ugbw_hz'),
    ('val_mse_pm', 'regressor/val_mse_std_pm_deg'), ('val_mse_power', 'regressor/val_mse_std_power_uw'),
    ('val_gain_p99_db', 'regressor/val_gain_db_p99_abs'), ('val_pm_p99_deg', 'regressor/val_pm_deg_p99_abs'),
    ('grad_norm', 'health/grad_norm'),
]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def unit(t):
    return 'rel_pct' if t['error'] == 'rel' else ('db' if t['name'] == 'gain_db' else 'deg')


def errs(targets, y, yp):
    """Per-row errors in report units, shape (rows, targets)."""
    return np.stack([target_errors(t, y[:, i], yp[:, i]) * (100 if t['error'] == 'rel' else 1)
                     for i, t in enumerate(targets)], axis=1)


def find_run(runs_dir, stage, seed):
    hits = []
    for d in sorted(runs_dir.glob(f'{stage}-*-s{seed}-*')):
        cfg, st = json.loads((d / 'config.json').read_text()), json.loads((d / 'status.json').read_text())
        if cfg['stage'] == stage and cfg['seed'] == seed and st.get('state') == 'completed':
            assert cfg['splits_loaded'] == ['train', 'val'] and cfg['split_counts']['test']['rows'] == 0
            assert st.get('completed_epoch') == cfg['model']['adam']['epochs'] == 12000
            hits.append((d, cfg, st))
    assert len(hits) == 1, f'expected exactly one completed {stage} seed {seed} run in {runs_dir}, found {len(hits)}'
    return hits[0]


def load(d, cfg):
    p = torch.load(d / 'checkpoints/final.pt', map_location='cpu', weights_only=True)
    model = build_model('regressor', cfg['model'], len(cfg['features']), len(cfg['targets']))
    model.load_state_dict(p['model_state_dict'])
    model.eval()
    return model, Preprocessor.from_metadata(p['preprocessing'])


def common_z(base, y_phys):
    """Physical targets -> the baseline's standardized model space (the common scale)."""
    return (base.to_model_space(y_phys) - base.y_mean) / base.y_scale


def subset_metrics(targets, y, yp, zt, zp, sample_ids, design_ids):
    se_t = (zp - zt) ** 2
    se = se_t.sum(axis=1)
    e = errs(targets, y, yp)
    out = {'mse_common': float(se_t.mean())}
    for i, t in enumerate(targets):
        n, u = SHORT[t['name']], unit(t)
        out[f'mse_common_{n}'] = float(se_t[:, i].mean())
        out[f'{n}_mean_{u}'] = float(e[:, i].mean())
        for q in (50, 95, 99):
            out[f'{n}_p{q}_{u}'] = float(np.quantile(e[:, i], q / 100))
        out[f'{n}_max_{u}'] = float(e[:, i].max())
    per_design = {d: se[design_ids == d].sum() for d in set(design_ids)}
    worst_d = max(per_design, key=per_design.get)
    rest = design_ids != worst_d
    out.update({'worst_row': sample_ids[se.argmax()], 'worst_row_share_of_se': float(se.max() / se.sum()),
                'worst_design': worst_d, 'worst_design_share_of_se': float(per_design[worst_d] / se.sum()),
                'mse_common_without_worst_design': float(se[rest].sum() / (rest.sum() * zt.shape[1]))})
    return out


def write_csv(path, rows, gz=False):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    fmt = lambda v: f'{v:.6g}' if isinstance(v, float) else v

    def dump(f):
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    if gz:
        with open(path, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as z, io.TextIOWrapper(z, newline='') as f:
            dump(f)
    else:
        with open(path, 'w', newline='') as f:
            dump(f)


def main():
    exp_new, exp_old = cli.load_config(NEW_CONFIG), cli.load_config(OLD_CONFIG)
    data = load_task('regressor', exp_new['tasks']['regressor'], exp_new['data'], ROOT, ('train', 'val'))
    old = load_task('regressor', exp_old['tasks']['regressor'], exp_old['data'], ROOT, ('train', 'val'))
    assert data.split_counts['test']['rows'] == 0 and old.split_counts['test']['rows'] == 0
    targets, features = data.targets, data.features
    names = [SHORT[t['name']] for t in targets]
    assert features == old.features and [t['name'] for t in targets] == [t['name'] for t in old.targets]
    val, train = data.splits['val'], data.splits['train']
    tag = lambda ids: np.array([d.split('-')[0] for d in ids])
    vtag, ttag = tag(val.design_id), tag(train.design_id)
    # the v2 + v3 rows of the new pool must be exactly the old pool's rows
    for name, split, tg in (('val', val, vtag), ('train', train, ttag)):
        m = np.isin(tg, ['v2', 'v3'])
        o = old.splits[name]
        assert sorted(np.asarray(split.sample_id)[m]) == sorted(o.sample_id), f'old {name} rows differ'
        order_new, order_old = np.argsort(np.asarray(split.sample_id)[m]), np.argsort(np.asarray(o.sample_id))
        assert np.array_equal(split.y[m][order_new], o.y[order_old])
        assert np.array_equal(split.x_raw[m][order_new], o.x_raw[order_old])
    tail13 = sorted({r['design_id'] for r in csv.DictReader(open(TAIL13)) if r['arm'] == 'C12k' and r['ge_p99_gain'] == '1'})
    assert len(tail13) == 13
    xv = lambda f: val.x_raw[:, features.index(f)]
    oldv = np.isin(vtag, ['v2', 'v3'])
    w2, l3 = xv('W2_um') <= 1.0, xv('L3_um') <= 0.45
    subsets = {'old_val': oldv, 'old_val_narrow_W2': oldv & w2, 'old_val_short_L3': oldv & l3,
               'old_val_neither_edge': oldv & ~w2 & ~l3, 'old_val_tail13': np.isin(val.design_id, tail13),
               'new_val_v4w': vtag == 'v4w', 'new_val_v4l': vtag == 'v4l', 'new_val_v4_all': np.isin(vtag, ['v4w', 'v4l'])}
    old_train = np.isin(ttag, ['v2', 'v3'])
    meta = {}
    for r in read_jsonl(ROOT / exp_new['data']['ml_dir'] / 'regressor.jsonl'):
        if r['split'] == 'val':
            sm = r['sampling_metadata']
            meta[r['sample_id']] = (sm.get('alpha'), sm.get('alpha_stratum', 'reference'))
    alpha = np.array([meta[s][0] for s in val.sample_id], float)
    stratum = np.array([meta[s][1] for s in val.sample_id])
    hi_alpha = alpha >= ALPHA_UPPER

    # ---- load the six models, predict train and val ----
    runs, preds = {}, {}
    for fam, (runs_dir, stage) in FAMILIES.items():
        for seed in SEEDS:
            d, cfg, st = find_run(runs_dir, stage, seed)
            runs[fam, seed] = (d, cfg, st)
            model, prep = load(d, cfg)
            with torch.no_grad():
                z = {s: model(torch.as_tensor(prep.x(sp), dtype=torch.float64)).numpy() for s, sp in (('val', val), ('train', train))}
            preds[fam, seed] = {'z': z, 'prep': prep, **{s: prep.physical(z[s]) for s in z}}
    m0 = runs['targeted', 17][1]['model']
    assert all(runs[k][1]['model'] == m0 for k in runs), 'the six runs must share one recipe'
    for fam in FAMILIES:  # train-fitted scalers are identical within a family (same train rows)
        p0 = preds[fam, 17]['prep']
        for seed in SEEDS[1:]:
            p = preds[fam, seed]['prep']
            for k in ('x_mean', 'x_scale', 'y_mean', 'y_scale'):
                assert np.array_equal(getattr(p, k), getattr(p0, k)), (fam, seed, k)
        # ensemble: mean of standardized outputs (affine in model space, so scale-independent)
        zs = {s: np.mean([preds[fam, seed]['z'][s] for seed in SEEDS], axis=0) for s in ('val', 'train')}
        preds[fam, 'ensemble'] = {'z': zs, 'prep': p0, **{s: p0.physical(zs[s]) for s in zs}}
    base = preds['baseline', 17]['prep']
    zt_val, zt_tr = common_z(base, val.y), common_z(base, train.y)

    # sanity: each run's logged final val loss is reproduced (baseline: old val; targeted: pooled val), own scale
    for (fam, seed), (d, cfg, st) in runs.items():
        prep, mask = preds[fam, seed]['prep'], (oldv if fam == 'baseline' else np.ones(len(val.y), bool))
        own = (prep.to_model_space(val.y[mask]) - prep.y_mean) / prep.y_scale
        got = float(((preds[fam, seed]['z']['val'][mask] - own) ** 2).mean())
        assert np.isclose(got, st['final_validation_loss'], rtol=1e-9), (fam, seed, got, st['final_validation_loss'])

    members = SEEDS + ['ensemble']
    rows = []
    for s, m in list(subsets.items()) + [('old_train', None)]:
        sp, mask = (train, old_train) if m is None else (val, m)
        zt = (zt_tr if m is None else zt_val)[mask]
        for fam in FAMILIES:
            for mem in members:
                yp = preds[fam, mem]['train' if m is None else 'val'][mask]
                rows.append({'subset': s, 'family': fam, 'member': str(mem),
                             'run_id': runs[fam, mem][0].name if mem != 'ensemble' else 'mean of 3 seeds',
                             'n_rows': int(mask.sum()), 'n_designs': len(set(np.asarray(sp.design_id)[mask])),
                             **subset_metrics(targets, sp.y[mask], yp, zt, common_z(base, yp),
                                              np.asarray(sp.sample_id)[mask], np.asarray(sp.design_id)[mask])})
    write_csv(HERE / 'per_model.csv', rows)
    get = lambda s, fam, mem: next(r for r in rows if r['subset'] == s and r['family'] == fam and r['member'] == str(mem))

    # sanity: seed 17 reproduces the seed-17 comparison
    for r in csv.DictReader(open(S17_COMPARISON)):
        mine = get(r['subset'], r['model'], 17)
        for k in ['mse_common'] + [f'mse_common_{n}' for n in names] + ['gain_p99_db', 'pm_p99_deg', 'ugbw_p99_rel_pct']:
            assert np.isclose(mine[k], float(r[k]), rtol=1e-5), (r['subset'], r['model'], k, mine[k], r[k])

    # ---- summary over seeds ----
    keys = [k for k in rows[0] if isinstance(rows[0][k], float) and 'share' not in k]
    summary = []
    for s in list(subsets) + ['old_train']:
        for fam in FAMILIES:
            out = {'subset': s, 'family': fam, 'n_rows': get(s, fam, 17)['n_rows'], 'n_designs': get(s, fam, 17)['n_designs']}
            for k in keys:
                v = [get(s, fam, seed)[k] for seed in SEEDS]
                out.update({f'{k}_mean': stats.mean(v), f'{k}_std': stats.stdev(v), f'{k}_min': min(v), f'{k}_max': max(v),
                            f'{k}_ensemble': get(s, fam, 'ensemble')[k]})
            summary.append(out)
        b, t = (next(x for x in summary if x['subset'] == s and x['family'] == f) for f in FAMILIES)
        summary.append({'subset': s, 'family': 'targeted_vs_baseline_rel', 'n_rows': b['n_rows'], 'n_designs': b['n_designs'],
                        **{f'{k}_{w}': t[f'{k}_{w}'] / b[f'{k}_{w}'] - 1 for k in keys for w in ('mean', 'ensemble')
                           if b[f'{k}_{w}'] != 0},
                        **{f'mse_common_paired_s{seed}': get(s, 'targeted', seed)['mse_common'] / get(s, 'baseline', seed)['mse_common'] - 1
                           for seed in SEEDS}})
    write_csv(HERE / 'summary.csv', summary)
    summ = lambda s, fam: next(x for x in summary if x['subset'] == s and x['family'] == fam)

    # ---- reading criteria (fixed in README.md before training) ----
    a1 = {s: {str(seed): {'targeted': get(s, 'targeted', seed)['mse_common'], 'baseline': get(s, 'baseline', seed)['mse_common'],
                          'pass': get(s, 'targeted', seed)['mse_common'] < get(s, 'baseline', seed)['mse_common']}
              for seed in SEEDS} for s in EDGE_SUBSETS}
    a2 = {s: {'targeted_mean': summ(s, 'targeted')['mse_common_mean'], 'baseline_min_seed': summ(s, 'baseline')['mse_common_min'],
              'pass': summ(s, 'targeted')['mse_common_mean'] < summ(s, 'baseline')['mse_common_min']} for s in EDGE_SUBSETS}
    nb, nt = summ('old_val_neither_edge', 'baseline')['mse_common_mean'], summ('old_val_neither_edge', 'targeted')['mse_common_mean']
    b1 = {'targeted_mean': nt, 'baseline_mean': nb, 'rel': nt / nb - 1, 'pass': nt / nb - 1 <= 0.05}
    b2 = {}
    for t in targets:
        k = f"{SHORT[t['name']]}_p99_{unit(t)}_mean"
        vb, vt = summ('old_val', 'baseline')[k], summ('old_val', 'targeted')[k]
        b2[SHORT[t['name']]] = {'targeted_mean': vt, 'baseline_mean': vb, 'rel': vt / vb - 1, 'pass': vt / vb - 1 <= 0.05}
    criteria = {'A1_edges_paired_by_seed': {'pass': all(x['pass'] for s in a1.values() for x in s.values()), 'detail': a1},
                'A2_edges_beyond_seed_noise': {'pass': all(x['pass'] for x in a2.values()), 'detail': a2},
                'B1_rest_not_worse': {'pass': b1['pass'], 'detail': b1},
                'B2_old_val_p99_guard': {'pass': all(x['pass'] for x in b2.values()), 'detail': b2}}
    criteria['all_pass'] = all(c['pass'] for c in criteria.values())
    (HERE / 'criteria.json').write_text(json.dumps(criteria, indent=2) + '\n')

    # ---- tail stability (exploratory): do the seeds share their top-1% val rows? ----
    e_val = {(fam, mem): errs(targets, val.y, preds[fam, mem]['val']) for fam in FAMILIES for mem in members}
    top = {}
    tail_rows = []
    for fam in FAMILIES:
        for i, n in enumerate(names):
            sets = {seed: set(np.flatnonzero(e_val[fam, seed][:, i] >= np.quantile(e_val[fam, seed][:, i], .99)))
                    for seed in SEEDS}
            top[fam, n] = sets
            count = {j: sum(j in sets[seed] for seed in SEEDS) for j in set().union(*sets.values())}
            in_all = {j for j, c in count.items() if c == 3}
            ens = e_val[fam, 'ensemble'][:, i]
            ens_top = np.flatnonzero(ens >= np.quantile(ens, .99))
            tail_rows.append({
                'family': fam, 'target': n, 'n_top_per_seed': ' / '.join(str(len(sets[s])) for s in SEEDS),
                'rows_in_all_3': len(in_all), 'rows_in_2': sum(c == 2 for c in count.values()),
                'rows_in_1': sum(c == 1 for c in count.values()),
                'share_of_seed_top_in_all_3_mean': stats.mean(len(sets[s] & in_all) / len(sets[s]) for s in SEEDS),
                'designs_in_all_3': len({val.design_id[j] for j in in_all}),
                'ensemble_top_rows': len(ens_top), 'ensemble_top_designs': len({val.design_id[j] for j in ens_top}),
                'ensemble_top_share_alpha_ge_1.59': float(hi_alpha[ens_top].mean()), 'all_val_share_alpha_ge_1.59': float(hi_alpha.mean()),
                'ensemble_top_share_upper_stratum': float((stratum[ens_top] == 'upper').mean()),
                'all_val_share_upper_stratum': float((stratum == 'upper').mean()),
                'ensemble_top_share_at_an_edge': float((w2 | l3)[ens_top].mean()), 'all_val_share_at_an_edge': float((w2 | l3).mean()),
                'ensemble_top_share_new_v4': float((~oldv)[ens_top].mean()),
                'ensemble_top_error_min': float(ens[ens_top].min()), 'ensemble_top_error_max': float(ens[ens_top].max())})
    write_csv(HERE / 'tail_stability.csv', tail_rows)

    # ---- large errors of the targeted ensemble (val rows >= its p95 for any target) ----
    e_ens = e_val['targeted', 'ensemble']
    q95, q99 = np.quantile(e_ens, .95, axis=0), np.quantile(e_ens, .99, axis=0)
    keep = np.flatnonzero((e_ens >= q95).any(axis=1))
    large = []
    for j in keep:
        row = {'sample_id': val.sample_id[j], 'design_id': val.design_id[j], 'source_run': vtag[j],
               'narrow_W2': int(w2[j]), 'short_L3': int(l3[j]), 'tail13': int(val.design_id[j] in tail13),
               'alpha': float(alpha[j]), 'alpha_stratum': stratum[j],
               **{f: float(val.x_raw[j, c]) for c, f in enumerate(features)}}
        for i, t in enumerate(targets):
            n, u = names[i], unit(t)
            ps = [preds['targeted', seed]['val'][j, i] for seed in SEEDS]
            spread = max(ps) - min(ps)
            row.update({f'true_{n}': float(val.y[j, i]), f'pred_{n}': float(preds['targeted', 'ensemble']['val'][j, i]),
                        f'err_{n}_{u}': float(e_ens[j, i]),
                        **{f'err_{n}_s{seed}': float(e_val['targeted', seed][j, i]) for seed in SEEDS},
                        f'seed_spread_{n}_{u}': float(spread / abs(val.y[j, i]) * 100 if t['error'] == 'rel' else spread),
                        f'n_seeds_top1pct_{n}': sum(j in top['targeted', n][seed] for seed in SEEDS),
                        f'ge_p95_{n}': int(e_ens[j, i] >= q95[i]), f'ge_p99_{n}': int(e_ens[j, i] >= q99[i]),
                        f'baseline_ens_err_{n}_{u}': float(e_val['baseline', 'ensemble'][j, i])})
        row['n_targets_ge_p95'] = int((e_ens[j] >= q95).sum())
        large.append(row)
    write_csv(HERE / 'large_errors_val.csv', sorted(large, key=lambda r: (-r['n_targets_ge_p95'], r['sample_id'])))

    # ---- training curves of the targeted runs ----
    train_rows, epochs = [], []
    for seed in SEEDS:
        d, cfg, st = runs['targeted', seed]
        log = [r for r in read_jsonl(d / 'metrics.jsonl') if r.get('phase') == 'adam' and 'loss/val_prediction' in r]
        assert [r['step'] for r in log] == list(range(1, 12001)), f'seed {seed}: expected every epoch logged once'
        v = np.array([r['loss/val_prediction'] for r in log])
        tail_min = int(np.argmin(v[9000:])) + 9001
        train_rows.append({'seed': seed, 'run_id': d.name, 'final_val_mse_own_scale': float(v[-1]),
                           'last100_val_mean': float(v[-100:].mean()), 'last500_val_std': float(v[-500:].std(ddof=1)),
                           'best_val_mse': float(v.min()), 'best_val_epoch': int(v.argmin()) + 1,
                           'tail_min_val_mse': float(v[tail_min - 1]), 'tail_min_epoch': tail_min,
                           'final_vs_best_pct': float((v[-1] / v.min() - 1) * 100),
                           'final_vs_tail_min_pct': float((v[-1] / v[tail_min - 1] - 1) * 100),
                           'mean_val_8001_9000': float(v[8000:9000].mean()), 'std_val_8001_9000': float(v[8000:9000].std(ddof=1)),
                           'final_train_mse': float(log[-1]['loss/train_prediction']), 'elapsed_s': st.get('elapsed_s'),
                           'created': st.get('created'), 'updated': st.get('updated')})
        if seed in NEW_SEEDS:
            epochs += [{'seed': seed, 'epoch': r['step'], **{c: r.get(k) for c, k in EPOCH_COLS}} for r in log]
    write_csv(HERE / 'training_summary.csv', train_rows)
    write_csv(HERE / 'epoch_metrics.csv.gz', epochs, gz=True)

    out = {'runs': {f'{fam}_s{seed}': runs[fam, seed][0].name for fam in FAMILIES for seed in SEEDS},
           'common_scale': 'baseline (v2 + v3 train-fitted) target scaler', 'criteria': criteria,
           'summary': summary, 'tail_stability': tail_rows, 'training': train_rows,
           'note': '3 seeds per family; validation only; the dataset read has no test rows; no selection frozen'}
    (HERE / 'comparison.json').write_text(json.dumps(out, indent=2) + '\n')

    for s in list(subsets) + ['old_train']:
        b, t, rel = summ(s, 'baseline'), summ(s, 'targeted'), summ(s, 'targeted_vs_baseline_rel')
        print(f"{s:22s} MSE mean {b['mse_common_mean']:.3e} -> {t['mse_common_mean']:.3e} ({rel['mse_common_mean']:+.1%}); "
              f"ens {b['mse_common_ensemble']:.3e} -> {t['mse_common_ensemble']:.3e} ({rel['mse_common_ensemble']:+.1%}); "
              'paired ' + ' '.join(f"{rel[f'mse_common_paired_s{x}']:+.0%}" for x in SEEDS))
    for k, c in criteria.items():
        print(f'{k}: {c if isinstance(c, bool) else c["pass"]}')


if __name__ == '__main__':
    main()
