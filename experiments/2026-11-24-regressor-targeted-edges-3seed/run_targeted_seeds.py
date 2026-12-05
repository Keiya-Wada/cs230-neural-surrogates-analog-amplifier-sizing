"""Train regressor seeds 29 and 43 on the pooled v2 + v3 + targeted-edge data, in series, train/val only.

Seed 17 was trained on 2026-11-23
(experiments/2026-11-23-regressor-targeted-edges-s17); this adds seeds 29 and 43 with the identical recipe.
  data     data/generated/pooled_nmcnr_v2_v3_v4edges_11800_trainval (test rows are not on disk)
  recipe   agreed 2026-11-23: 10 -> 64 -> 64 -> 64 -> 4 tanh, L2 alpha 1e-4, Adam lr0 1e-3, batch 256, 12,000 epochs,
           schedule C (constant to 9,000, cosine to 1e-5 over 9,001..12,000), no L-BFGS, float64; every epoch evaluated
  stage    tgt-C12k, seeds 29 then 43 (series: one training process at a time)
The seed-17 run must exist, be completed and have exactly the same model configuration.
A completed run is reused and a safely stopped run is resumed; a run left 'running' or 'failed' is not touched.
Comparison: compare_3seed.py.

  .venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/run_targeted_seeds.py --check   # train nothing
  .venv/Scripts/python experiments/2026-11-24-regressor-targeted-edges-3seed/run_targeted_seeds.py
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code/circuit_torch'))
from circuit_torch import cli  # noqa: E402
from circuit_torch.runs import Run  # noqa: E402

CONFIG = ROOT / 'code/circuit_torch/configs/nmcnr_v2v3v4e_11800_trainval.json'
STAGE = 'tgt-C12k'
DONE_SEED, NEW_SEEDS = 17, [29, 43]
SCHEDULE = {'type': 'constant_then_cosine', 'decay_start': 9000, 'min_lr': 1e-5}


def now():
    return f'{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC'


def find(exp, seed, model_cfg):
    done = unfinished = None
    for d in sorted((cli.runs_root(exp) / exp['experiment_id'] / 'regressor').glob(f'{STAGE}-*-s{seed}-*')):
        r = Run(d)
        if r.config['model'] != model_cfg:
            continue
        if r.status.get('state') == 'completed':
            done = r
        else:
            unfinished = r
    return done, unfinished


def main():
    ap = argparse.ArgumentParser(description='Targeted-edge regressor seeds 29 and 43, in series, train + val only.')
    ap.add_argument('--check', action='store_true', help='verify the plan and the seed-17 run, train nothing')
    a = ap.parse_args()
    exp = cli.load_config(CONFIG)
    m = exp['tasks']['regressor']['model']
    assert m['hidden'] == [64, 64, 64] and m['activation'] == 'tanh' and m['alpha'] == 1e-4 and m['lbfgs'] is None
    assert m['adam']['epochs'] == 12000 and m['adam']['batch_size'] == 256 and m['adam']['learning_rate'] == 1e-3
    assert m['adam']['schedule'] == SCHEDULE and exp['instrumentation']['regressor']['eval_every'] == 1

    s17, _ = find(exp, DONE_SEED, m)
    assert s17, f'no completed {STAGE} seed {DONE_SEED} run with the agreed model configuration'
    c17 = s17.config
    assert c17['splits_loaded'] == ['train', 'val'] and c17['split_counts']['test']['rows'] == 0
    print(f'seed {DONE_SEED} (reference): {s17.dir.name}', flush=True)
    if a.check:
        for seed in NEW_SEEDS:
            done, unfinished = find(exp, seed, m)
            print(f'seed {seed}: ' + ('completed ' + done.dir.name if done else
                  f'{unfinished.status.get("state")} {unfinished.dir.name}' if unfinished else 'not started'))
        return

    log_path = HERE / 'run_log.json'
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log['protocol'] = {'config': str(CONFIG.relative_to(ROOT)).replace('\\', '/'), 'stage': STAGE,
                       'seeds': [DONE_SEED] + NEW_SEEDS, 'reused': {str(DONE_SEED): s17.dir.name},
                       'order': 'series: seed 29, then seed 43', 'schedule': SCHEDULE}
    log.setdefault('runs', [])

    for seed in NEW_SEEDS:
        done, unfinished = find(exp, seed, m)
        if done:
            print(f'reuse seed {seed}: {done.dir.name}', flush=True)
            run = done
        else:
            if unfinished:
                state = unfinished.status.get('state')
                if state != 'stopped':
                    raise SystemExit(f'{unfinished.dir} is {state!r}; check that no process is using it, then resume '
                                     f'it with ctorch.py --config {CONFIG.relative_to(ROOT)} resume <dir> and rerun.')
                print(f'=== {STAGE} seed {seed} resumed {now()}', flush=True)
                run, result = cli.resume_run(unfinished.dir, exp)
            else:
                print(f'=== {STAGE} seed {seed} started {now()}', flush=True)
                run, result = cli.new_run(exp, 'regressor', m, seed, STAGE)
            if result != 'completed':
                raise SystemExit(f'{STAGE} seed {seed} did not complete ({result}); rerun this script to resume it')
        r = Run(run.dir)
        cfg, st = r.config, r.status
        assert cfg['model'] == m and cfg['splits_loaded'] == ['train', 'val'] and cfg['split_counts']['test']['rows'] == 0
        log['runs'] = [x for x in log['runs'] if x['seed'] != seed] + [{
            'seed': seed, 'run_id': run.dir.name, 'state': st.get('state'), 'completed_epoch': st.get('completed_epoch'),
            'final_val_mse': st.get('final_validation_loss'), 'best_val_mse_observed': st.get('best_validation_loss'),
            'best_val_step_observed': st.get('best_validation_step'), 'elapsed_s': st.get('elapsed_s'),
            'created': st.get('created'), 'updated': st.get('updated')}]
        log_path.write_text(json.dumps(log, indent=2) + '\n')
        print(f'completed seed {seed}: {run.dir.name} at {now()}', flush=True)


if __name__ == '__main__':
    main()
