"""Collect the full simulation record of one design from the v2 dataset, plus the baseline models' predictions.

Reads the generated run (DC operating point, 4 compensation-variant AC results and raw AC traces) and the three
baseline-nolbfgs regressor checkpoints (validation/train data only). Writes design_<id>/ next to this script:
  devices.csv        24-device DC operating point: voltages, currents, gm, gds, vth, vdsat, policy role/status/margins
  variants.csv       per compensation variant: C0/C1/R0, measured gain/UGBW/PM/power, crossing, phase screen,
                     and each baseline seed's prediction
  ac_traces.csv      raw open-loop AC response per variant (frequency, gain dB, phase deg)
  neighbors.csv      the 15 nearest TRAIN designs in the model's input space (log10, train-standardized 7-D sizing)
  bode.png           magnitude/phase of the 4 variants, drawn from ac_traces.csv
  summary.json
Read-only on data and runs; never loads the test split. Refuses designs from the test split.

  .venv/Scripts/python experiments/2026-11-08-regressor-baseline-v2-5000/inspect_design.py 001910
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
from circuit_torch.data import Preprocessor  # noqa: E402
from circuit_torch.models import build_model  # noqa: E402

RUN = ROOT / 'data/generated/20261108T132003Z_360d9d22a8'
RUNS = ROOT / 'runs/nmcnr-v2-5000-torch/regressor'
SIZING = ['W1_um', 'L1_um', 'W2_um', 'L2_um', 'W3_um', 'L3_um', 'Ibias_uA']
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def jsonl(path, match=None):
    with open(path) as f:
        return [json.loads(l) for l in f if match is None or match in l]


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def baseline_predictions(variants_inputs):
    out = {}
    for d in sorted(RUNS.glob('baseline-nolbfgs-*')):
        cfg = json.loads((d / 'config.json').read_text())
        p = torch.load(d / 'checkpoints/final.pt', map_location='cpu', weights_only=True)
        prep = Preprocessor.from_metadata(p['preprocessing'])
        model = build_model('regressor', cfg['model'], len(cfg['features']), len(cfg['targets']))
        model.load_state_dict(p['model_state_dict'])
        model.eval()
        x = np.array([[v[f] for f in cfg['features']] for v in variants_inputs], float)
        with torch.no_grad():
            z = model(torch.as_tensor(prep.x(x), dtype=torch.float64)).numpy()
        out[cfg['seed']] = (prep.physical(z), [t['name'] for t in cfg['targets']])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('design_id')
    a = ap.parse_args()
    did = a.design_id
    out = HERE / f'design_{did}'
    out.mkdir(exist_ok=True)
    norm = jsonl(RUN / 'normalized/samples.jsonl', f'"{did}"')[0]
    if norm['split'] == 'test':
        raise SystemExit('design is in the test split; not inspected (test stays untouched)')
    val = jsonl(RUN / 'validated/samples.jsonl', f'"{did}"')[0]

    # DC operating point
    devs = []
    for name, nd in norm['operating_point']['devices'].items():
        vd = val['op']['devices'].get(name, {})
        devs.append({'device': name, 'type': nd['type'], 'w_um': nd['w_um'], 'l_um': nd['l_um'], 'm': nd['m'],
                     'vd_v': nd['vd_v'], 'vg_v': nd['vg_v'], 'vs_v': nd['vs_v'], 'vb_v': nd['vb_v'],
                     'vgs_v': nd['model_vgs_v'], 'vds_v': nd['model_vds_v'], 'vth_v': nd['vth_v'], 'vdsat_v': nd['vdsat_v'],
                     'id_a': nd['id_a'], 'gm_s': nd['gm_s'], 'gds_s': nd['gds_s'],
                     'gm_over_id_per_v': abs(nd['gm_s'] / nd['id_a']) if nd['id_a'] else None,
                     'intrinsic_gain_gm_over_gds': abs(nd['gm_s'] / nd['gds_s']) if nd['gds_s'] else None,
                     'policy_role': vd.get('role'), 'policy_status': vd.get('status'),
                     'overdrive_v': vd.get('overdrive_v'), 'saturation_margin_v': vd.get('saturation_margin_v'),
                     'gds_over_id_per_v': vd.get('gds_over_id_per_v')})
    write_csv(out / 'devices.csv', devs)

    # compensation variants: measurements, traces, predictions
    cval = sorted(jsonl(RUN / 'compensation/validated.jsonl', f'"{did}_comp'), key=lambda r: r['sample_id'])
    cnorm = {r['sample_id']: r for r in jsonl(RUN / 'compensation/normalized.jsonl', f'"{did}_comp')}
    cvar = {r['compensation_id']: r for r in jsonl(RUN / 'compensation/variants.jsonl', did) if r['design_id'] == did}
    reg = {r['compensation_id']: r for r in jsonl(RUN / 'ml/regressor.jsonl', did) if r['design_id'] == did}
    inputs = [{**val['inputs'], **cvar[c['sample_id'].split('_', 1)[1]]['inputs']} for c in cval]
    preds = baseline_predictions(inputs)
    rows, traces = [], []
    for c, x in zip(cval, inputs):
        comp = c['sample_id'].split('_', 1)[1]
        m, pq, cross = c['metrics'], c['phase_quality'] or {}, c['unity_crossings']
        row = {'compensation_id': comp, 'kind': cvar[comp]['kind'], 'C0_pF': x['C0_pF'], 'C1_pF': x['C1_pF'],
               'R0_ohm': x['R0_ohm'], 'alpha_R0_x_gm23': cvar[comp]['sampling_metadata'].get('alpha'),
               'in_regressor_table': comp in reg, 'stability_status': c['stability_status'],
               'n_unity_crossings': len(cross),
               'gain_db': m['gain_db']['value'], 'ugbw_hz': m['ugbw_hz']['value'],
               'pm_deg': m['phase_margin_deg']['value'], 'power_uw': m['power_w']['value'] * 1e6,
               'low_freq_phase_deg': pq.get('low_frequency_phase_deg'), 'phase_suspect': pq.get('suspect'),
               'dc_reuse_max_dev_v': (cnorm[c['sample_id']].get('dc_reuse') or {}).get('max_abs_diff_v')}
        for seed, (y, names) in sorted(preds.items()):
            i = len(rows)
            for k, nm in enumerate(names):
                row[f'pred_s{seed}_{nm}'] = float(y[i, k])
        rows.append(row)
        ac = cnorm[c['sample_id']]['ac']
        g = np.array(ac['gain_real']) + 1j * np.array(ac['gain_imag'])
        ph = np.degrees(np.unwrap(np.angle(g)))
        traces += [{'compensation_id': comp, 'frequency_hz': f, 'gain_db': 20 * np.log10(abs(gi)), 'phase_deg': p}
                   for f, gi, p in zip(ac['frequency_hz'], g, ph)]
    write_csv(out / 'variants.csv', rows)
    write_csv(out / 'ac_traces.csv', traces)

    # nearest training designs (model input space: log10 then train standardization of the 7 sizing inputs)
    cls = jsonl(RUN / 'ml/classifier.jsonl')
    ref = {r['design_id']: r['outputs'] for r in jsonl(RUN / 'ml/regressor.jsonl') if r['compensation_id'] == 'comp_000'}
    train = [r for r in cls if r['split'] == 'train']
    X = np.log10([[r['inputs'][k] for k in SIZING] for r in train])
    mu, sd = X.mean(0), X.std(0)
    q = (np.log10([val['inputs'][k] for k in SIZING]) - mu) / sd
    dist = np.sqrt((((X - mu) / sd - q) ** 2).sum(1))
    nb = []
    for i in np.argsort(dist)[:15]:
        r = train[i]
        o = ref.get(r['sample_id'], {})
        nb.append({'sample_id': r['sample_id'], 'distance': float(dist[i]), 'op_label': r['op_label'],
                   **{k: r['inputs'][k] for k in SIZING}, 'gain_db_ref_comp': o.get('gain_db'),
                   'pm_deg_ref_comp': o.get('phase_margin_deg')})
    write_csv(out / 'neighbors.csv', nb)
    d_all = np.sqrt(((((X - mu) / sd)[:, None, :] - ((X - mu) / sd)[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d_all, np.inf)
    nn_train = d_all.min(1)

    summary = {'design_id': did, 'split': norm['split'], 'inputs': val['inputs'],
               'dc': {'status': val['dc_convergence']['status'], 'op_valid': val['op_valid_v2'],
                      'supply_current_a': norm['power']['supply_current_a'], 'power_w': val['metrics']['power_w']['value']},
               'nearest_train_distance': nb[0]['distance'],
               'train_nearest_neighbor_distance_percentiles': {p: float(np.percentile(nn_train, p)) for p in (50, 90, 99)},
               'variants': rows}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    plot(out)
    print(json.dumps({k: summary[k] for k in ('design_id', 'split', 'inputs', 'dc', 'nearest_train_distance',
                                              'train_nearest_neighbor_distance_percentiles')}, indent=1, default=float))


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with open(out / 'ac_traces.csv', newline='') as f:
        tr = list(csv.DictReader(f))
    comps = list(dict.fromkeys(r['compensation_id'] for r in tr))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, facecolor=SURFACE, layout='constrained')
    for c, col in zip(comps, COLORS):
        pts = [r for r in tr if r['compensation_id'] == c]
        f = [float(r['frequency_hz']) for r in pts]
        axes[0].plot(f, [float(r['gain_db']) for r in pts], color=col, lw=1.6, label=c)
        axes[1].plot(f, [float(r['phase_deg']) for r in pts], color=col, lw=1.6)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[1].axhline(-180, color=INK2, lw=0.8, ls='--')
    axes[0].set_ylabel('open-loop gain (dB)', fontsize=8, color=INK2)
    axes[1].set_ylabel('phase (deg, unwrapped)', fontsize=8, color=INK2)
    axes[1].set_xlabel('frequency (Hz)', fontsize=8, color=INK2)
    for ax in axes:
        ax.set_xscale('log')
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(which='both', colors=INK2, labelsize=7)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.suptitle(f'Design {out.name.split("_")[1]}: open-loop AC response of its compensation variants (ngspice)',
                 fontsize=10, color=INK, x=0.01, ha='left')
    fig.savefig(out / 'bode.png', dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    main()
