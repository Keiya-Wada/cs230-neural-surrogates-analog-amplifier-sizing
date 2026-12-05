"""Command-line interface. Run via:  python code/circuit_torch/ctorch.py <command> ...

  train      one run (train + val only), e.g. for development
  select     one run per grid candidate (train + val only) -> selection_<task>.json
  final      the frozen selection with every final seed -> ensemble .pt; test only with --evaluate-test
  resume     continue a stopped or interrupted run after compatibility checks
  extend     continue a completed Adam-only run to more epochs, in a new run directory
  stop       ask a running run to stop at its next safe boundary
  status     table of runs and their state
  inspect    print checkpoint metadata
  plot       two-color train/val loss PNG from a run's metrics.jsonl
  predict    run a final ensemble on a CSV of raw inputs
  dashboard  start TensorBoard on an experiment's runs
"""
import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import checkpoints as ck
from .data import Preprocessor, load_task, sha256_file, sha256_json
from .engine import StopController, Trainer, TrainingFailure, learning_rate
from .inference import Ensemble
from .metrics import classifier_metrics, make_adapter, regressor_metrics
from .models import architecture
from .monitor import TrainingMonitor
from .runs import ENGINE_VERSION, Run, atomic_write_json, code_revision, environment, read_json, training_fingerprint

ROOT = Path(__file__).resolve().parents[3]          # repository root
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'nmcnr_v1_1000.json'
EXIT = {'completed': 0, 'stopped': 3}
ALL = ('classifier', 'regressor')
OPTIONAL_SETTINGS = ('adam.schedule',)  # may be absent from a config; absent = constant learning rate


# ----------------------------------------------------------------------------- config helpers
def load_config(path):
    return json.loads(Path(path).read_text())


def apply_overrides(model_cfg, overrides):
    """Dotted keys, e.g. {'alpha': 0.001, 'adam.epochs': 1000}. Returns a new dict."""
    cfg = copy.deepcopy(model_cfg)
    for key, value in overrides.items():
        *parents, leaf = key.split('.')
        target = cfg
        for k in parents:
            target = target[k]
        if leaf not in target and key not in OPTIONAL_SETTINGS:
            raise KeyError(f'unknown model setting {key!r}')
        target[leaf] = value
    return cfg


def parse_sets(items):
    out = {}
    for item in items or []:
        k, _, v = item.partition('=')
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def runs_root(exp_cfg):
    return (ROOT / exp_cfg['runs_root']).resolve()


def prepare(exp_cfg, task, splits=('train', 'val')):
    tcfg = exp_cfg['tasks'][task]
    data = load_task(task, tcfg, exp_cfg['data'], ROOT, splits)
    return tcfg, data, Preprocessor(task, data.targets).fit(data.splits['train'])


def build_run_cfg(exp_cfg, task, model_cfg, seed, stage, data, prep, instr_overrides=None):
    tcfg = exp_cfg['tasks'][task]
    instr = {**exp_cfg['instrumentation'][task], 'warnings': exp_cfg['instrumentation']['warnings'],
             'tensorboard': exp_cfg['instrumentation'].get('tensorboard', True), **(instr_overrides or {})}
    meta = prep.metadata()
    return {'task': task, 'stage': stage, 'seed': seed, 'config_name': sha256_json(model_cfg)[:8], 'model': model_cfg,
            'architecture': architecture(task, model_cfg, len(data.features), len(data.targets)),
            'features': data.features, 'targets': data.targets, 'threshold': tcfg.get('threshold'),
            'engine_version': ENGINE_VERSION, 'dataset_hashes': data.dataset_hashes, 'split_hash': data.split_hash,
            'split_counts': data.split_counts, 'splits_loaded': sorted(data.splits),
            'preprocessing_sha256': meta['sha256'], 'instrumentation': instr, 'data': exp_cfg['data'],
            'code': code_revision(ROOT), 'environment': environment()}


def _validated_path(exp_cfg):
    p = exp_cfg['data'].get('validated_jsonl')
    return ROOT / p if p else None


def _layout(exp_cfg):
    """Every run declares the same panels, so TensorBoard's merged layout keeps a stable order."""
    layout = {}
    for t, tcfg in exp_cfg['tasks'].items():
        layout.update(make_adapter(t, tcfg, tcfg['features']).dashboard_layout())
    return layout


# ----------------------------------------------------------------------------- running
def execute(run, exp_cfg, data, prep, resume=None, fault_hook=None):
    cfg = run.config
    adapter = make_adapter(cfg['task'], exp_cfg['tasks'][cfg['task']], data.features)
    purge = resume['completed_epoch'] + 1 if resume else None
    if resume:
        TrainingMonitor.truncate_after(run.dir, resume['completed_epoch'])
    monitor = TrainingMonitor(run.dir, cfg['instrumentation']['tensorboard'], _layout(exp_cfg), purge,
                              console_label=f'{cfg["task"]} s{cfg["seed"]} {cfg["stage"]}')
    stop = StopController(run.stop_file).install()
    trainer = Trainer(run, data, prep, adapter, monitor, ck.CheckpointManager(run.ckpt_dir), stop,
                      _validated_path(exp_cfg), fault_hook)
    try:
        return trainer.train(resume)
    except KeyboardInterrupt:
        monitor.state(getattr(trainer, 'last_step', 0), 'failed', run.status.get('phase', 'adam'))
        run.update_status(state='failed', failure='hard interrupt (second Ctrl+C)', last_checkpoint=trainer.last_ckpt)
        monitor.event('error', f'hard interrupt; resume from the last good checkpoint ({trainer.last_ckpt})', 0)
        monitor.close()
        raise
    finally:
        stop.uninstall()
        if run.stop_file.exists():
            run.stop_file.unlink()  # handled; a later resume must not stop immediately


def new_run(exp_cfg, task, model_cfg, seed, stage, run_id=None, instr_overrides=None, fault_hook=None):
    _, data, prep = prepare(exp_cfg, task)
    run_cfg = build_run_cfg(exp_cfg, task, model_cfg, seed, stage, data, prep, instr_overrides)
    run = Run.create(runs_root(exp_cfg), exp_cfg['experiment_id'], run_cfg, run_id)
    print(f'run directory: {run.dir}', flush=True)
    return run, execute(run, exp_cfg, data, prep, fault_hook=fault_hook)


def resume_run(run_dir, exp_cfg, overrides=None, fault_hook=None):
    run = Run(run_dir)
    st, stored = run.status, run.config
    if st.get('state') == 'completed':
        raise SystemExit(f'{run.dir.name} is already completed; start a new run instead.')
    mgr = ck.CheckpointManager(run.ckpt_dir)
    kind = 'pre_lbfgs' if mgr.exists('pre_lbfgs') else 'latest'
    if not mgr.exists(kind):
        raise SystemExit('no checkpoint to resume from (the run stopped before its first checkpoint); start a new run.')
    task = stored['task']
    _, data, prep = prepare(exp_cfg, task)
    expected = build_run_cfg(exp_cfg, task, apply_overrides(stored['model'], overrides or {}), stored['seed'],
                             stored['stage'], data, prep, stored['instrumentation'])
    expected['run_id'] = stored['run_id']
    expected['training_fingerprint'] = training_fingerprint(expected)
    payload = ck.load_checkpoint(mgr.path(kind))
    problems = ck.compatibility_problems(payload, expected)
    if problems:
        raise SystemExit('Refusing to resume: this would not continue the same experiment.\n  - ' + '\n  - '.join(problems) +
                         f'\nTo try changed settings, start a NEW run, e.g.: train --task {task} --set key=value')
    print(f'resuming {run.dir.name} from {kind} (epoch {payload["completed_epoch"]})', flush=True)
    prep = Preprocessor.from_metadata(payload['preprocessing'])
    return run, execute(run, exp_cfg, data, prep, resume=payload, fault_hook=fault_hook)


def extend_run(parent_dir, exp_cfg, to_epochs, stage=None, run_id=None, fault_hook=None, schedule=None):
    """Continue a COMPLETED Adam-only run to more epochs, in a NEW run directory.

    Starts from the parent's final.pt (weights, Adam state, minibatch-generator state, best value) and runs Adam
    epochs parent+1 .. to_epochs. With a constant learning rate and no schedule this is exactly the trajectory of a
    fresh run with adam.epochs = to_epochs (tested). The parent run and its final.pt are never modified. Only
    adam.epochs (and, optionally, adam.schedule) may change; data, split, preprocessing, engine and PyTorch version
    must match the parent.

    schedule: optional learning-rate schedule for the new run (e.g. a decay tail, {'type': 'constant_then_cosine',
    'decay_start': N, 'min_lr': m}). Allowed only if the parent ran at a constant rate and the schedule gives that same
    rate at every epoch 1..parent epochs; the result is then exactly a fresh run with this schedule (tested).
    """
    parent = Run(parent_dir)
    pst, pcfg = parent.status, parent.config
    if pst.get('state') != 'completed':
        raise SystemExit(f'{parent.dir.name} is {pst.get("state")!r}; only completed runs can be extended '
                         '(use resume for stopped or interrupted runs).')
    if pcfg['model'].get('lbfgs'):
        raise SystemExit('the parent run ends with L-BFGS, so its final weights are not an Adam state; '
                         'extending it would not equal a longer Adam run. Refusing.')
    if pcfg['model']['adam'].get('schedule'):
        raise SystemExit('the parent run uses a learning-rate schedule that depends on its total epochs; extending it '
                         'would not equal a longer run. Refusing.')
    done = pcfg['model']['adam']['epochs']
    if to_epochs <= done:
        raise SystemExit(f'--to-epochs must exceed the parent\'s {done} epochs.')
    mgr = ck.CheckpointManager(parent.ckpt_dir)
    if not mgr.exists('final'):
        raise SystemExit(f'{parent.dir.name} has no final.pt.')
    task = pcfg['task']
    _, data, prep = prepare(exp_cfg, task)
    expected = build_run_cfg(exp_cfg, task, pcfg['model'], pcfg['seed'], pcfg['stage'], data, prep, pcfg['instrumentation'])
    expected['run_id'] = pcfg['run_id']
    expected['training_fingerprint'] = training_fingerprint(expected)
    payload = ck.load_checkpoint(mgr.path('final'))
    problems = ck.compatibility_problems(payload, expected)
    if payload.get('optimizer_state_dict') is None or payload.get('completed_epoch') != done:
        problems.append('final.pt does not hold the Adam state at the last epoch')
    if problems:
        raise SystemExit('Refusing to extend: the parent run is not compatible with the current data/environment.\n  - '
                         + '\n  - '.join(problems))
    overrides = {'adam.epochs': to_epochs, **({'adam.schedule': schedule} if schedule else {})}
    model_cfg = apply_overrides(pcfg['model'], overrides)
    if schedule:
        lr0 = float(model_cfg['adam']['learning_rate'])
        try:
            learning_rate(model_cfg['adam'], to_epochs)
            changed = [e for e in range(1, done + 1) if learning_rate(model_cfg['adam'], e) != lr0]
        except (KeyError, TypeError, ValueError) as err:
            raise SystemExit(f'invalid learning-rate schedule {schedule!r}: {err}')
        if changed:
            raise SystemExit(f'the schedule changes the learning rate at epoch {changed[0]}, inside the {done} parent '
                             'constant-rate epochs; the extension would not equal a fresh run with this schedule. Refusing.')
    prep = Preprocessor.from_metadata(payload['preprocessing'])
    run_cfg = build_run_cfg(exp_cfg, task, model_cfg, pcfg['seed'], stage or f'{pcfg["stage"]}-to{to_epochs}', data,
                            prep, pcfg['instrumentation'])
    run_cfg['extended_from'] = {'run_id': pcfg['run_id'], 'run_dir': str(parent.dir), 'completed_epoch': done,
                                'final_pt_sha256': sha256_file(mgr.path('final')), 'schedule_added': schedule}
    run = Run.create(runs_root(exp_cfg), exp_cfg['experiment_id'], run_cfg, run_id)
    # Carry the parent's history so metrics.jsonl and plots cover epochs 1..to_epochs (TensorBoard shows new epochs only).
    for name in ('metrics.jsonl', 'events.jsonl'):
        rows = [json.loads(l) for l in (parent.dir / name).read_text().splitlines() if l]
        keep = [r for r in rows if r['step'] <= done and r.get('phase') != 'done' and 'completed' not in r.get('message', '')]
        (run.dir / name).write_text(''.join(json.dumps(r) + '\n' for r in keep))
    print(f'run directory: {run.dir}\nextending {parent.dir.name}: epochs {done + 1}..{to_epochs}', flush=True)
    resume = {**payload, 'optimizer_phase': 'adam', 'kind': f'parent final.pt ({pcfg["run_id"]})'}
    return run, execute(run, exp_cfg, data, prep, resume=resume, fault_hook=fault_hook)


def _runs(exp_cfg, task, stage):
    base = runs_root(exp_cfg) / exp_cfg['experiment_id'] / task
    found = [Run(d) for d in sorted(base.glob('*')) if (d / 'config.json').exists()] if base.exists() else []
    return [r for r in found if r.config['stage'] == stage]


def _find(exp_cfg, task, stage, model_cfg, seed):
    """Most recent run of this exact configuration and seed (any state)."""
    want = sha256_json(model_cfg)
    hits = [r for r in _runs(exp_cfg, task, stage) if sha256_json(r.config['model']) == want and r.config['seed'] == seed]
    return hits[-1] if hits else None


def _ensure_completed(exp_cfg, task, stage, model_cfg, seed):
    """Reuse a completed run, refuse to silently replace an unfinished one, else train. Returns (run, code)."""
    run = _find(exp_cfg, task, stage, model_cfg, seed)
    if run is not None and run.status.get('state') == 'completed':
        return run, 0
    if run is not None and run.status.get('state') in ('stopped', 'failed'):
        print(f'{task} seed {seed} has an unfinished {stage} run; resume it first:\n  resume {run.dir}')
        return run, 3
    run, result = new_run(exp_cfg, task, model_cfg, seed, stage)
    if result != 'completed':
        print(f'{stage} paused. Resume with:  resume {run.dir}   then re-run {stage}.')
    return run, EXIT[result]


# ----------------------------------------------------------------------------- commands
def cmd_train(a, exp_cfg):
    instr = {k: v for k, v in {'eval_every': a.eval_every, 'checkpoint_every': a.checkpoint_every}.items() if v}
    if a.no_tensorboard:
        instr['tensorboard'] = False
    code = 0
    for task in ALL if a.task == 'all' else [a.task]:
        model_cfg = apply_overrides(exp_cfg['tasks'][task]['model'], parse_sets(a.set))
        seed = a.seed if a.seed is not None else exp_cfg['seeds']['select']
        _, result = new_run(exp_cfg, task, model_cfg, seed, a.stage, a.run_id, instr)
        code = max(code, EXIT[result])
        if result == 'stopped':
            break
    return code


def cmd_select(a, exp_cfg):
    seed = exp_cfg['seeds']['select']
    for task in ALL if a.task == 'all' else [a.task]:
        out = runs_root(exp_cfg) / exp_cfg['experiment_id'] / f'selection_{task}.json'
        if out.exists():
            print(f'{out.name} exists; selection is frozen. Skipping {task}.')
            continue
        tcfg, rows, cfg_run = exp_cfg['tasks'][task], [], None
        for cand in tcfg['select_grid']:
            run, code = _ensure_completed(exp_cfg, task, 'select', apply_overrides(tcfg['model'], cand), seed)
            if code:
                return code
            cfg_run = run
            rows.append({'overrides': cand, 'run_id': run.config['run_id'],
                         'final_val_loss': run.status['final_validation_loss'],
                         'best_val_loss_observed': run.status.get('best_validation_loss'),
                         'best_val_step_observed': run.status.get('best_validation_step')})
        chosen = min(rows, key=lambda r: r['final_val_loss'])
        atomic_write_json(out, {
            'task': task, 'seed': seed, 'stage': 'select (train fit, validation selection; test not loaded)',
            'metric': 'validation prediction loss at the end of the fixed recipe (not the best checkpoint)',
            'candidates': rows, 'selected_overrides': chosen['overrides'],
            'selected_model': apply_overrides(tcfg['model'], chosen['overrides']),
            'dataset_hashes': cfg_run.config['dataset_hashes'], 'split_hash': cfg_run.config['split_hash']})
        print(f'wrote {out}: selected {chosen["overrides"]} (val {chosen["final_val_loss"]:.5g})')
    return 0


def _metrics(task, tcfg, ens, split):
    out = ens.raw_outputs(split.x_raw)
    if task == 'classifier':
        return classifier_metrics(split.y, out, tcfg['threshold'])
    return regressor_metrics(tcfg['targets'], split.y, ens.prep.physical(out), ens.prep.y(split), out, split.design_id)


def cmd_final(a, exp_cfg):
    exp_dir = runs_root(exp_cfg) / exp_cfg['experiment_id']
    for task in ALL if a.task == 'all' else [a.task]:
        sel_path = exp_dir / f'selection_{task}.json'
        if not sel_path.exists():
            raise SystemExit(f'{sel_path} missing: run select first.')
        sel = read_json(sel_path)
        tcfg, data, prep = prepare(exp_cfg, task)
        if sel['dataset_hashes'] != data.dataset_hashes or sel['split_hash'] != data.split_hash:
            raise SystemExit(f'{task}: dataset or split changed since selection; refusing final.')
        states, run_ids = [], []
        for seed in exp_cfg['seeds']['final']:
            run, code = _ensure_completed(exp_cfg, task, 'final', sel['selected_model'], seed)
            if code:
                return code
            payload = ck.load_checkpoint(ck.CheckpointManager(run.ckpt_dir).path('final'), restore_rng=False)
            if payload['preprocessing']['sha256'] != prep.metadata()['sha256']:
                raise SystemExit('preprocessing differs between final runs; refusing to ensemble.')
            states.append(payload['model_state_dict']); run_ids.append(run.config['run_id'])
        out_dir = exp_dir / 'final'; out_dir.mkdir(exist_ok=True)
        ens_path = out_dir / f'{task}_ensemble.pt'
        if not ens_path.exists():
            torch.save({'task': task, 'features': data.features, 'targets': data.targets,
                        'threshold': tcfg.get('threshold'), 'model': sel['selected_model'],
                        'preprocessing': prep.metadata(), 'member_state_dicts': states, 'member_run_ids': run_ids,
                        'selection': sel, 'environment': environment()}, ens_path)
        ens = Ensemble(ens_path)
        val_path = out_dir / f'{task}_val_metrics.json'
        if not val_path.exists():
            atomic_write_json(val_path, {'task': task, 'member_run_ids': run_ids, 'split': 'val',
                                         'metrics': _metrics(task, tcfg, ens, data.splits['val'])})
        print(f'{task}: ensemble of {len(states)} -> {ens_path}')
        if a.evaluate_test:
            test_path = out_dir / f'{task}_test_metrics.json'
            if test_path.exists():
                raise SystemExit(f'{test_path} exists; the test set is evaluated once.')
            print('WARNING: this test split was already examined on 2026-10-28; this is not a fresh, untouched estimate.')
            test = load_task(task, tcfg, exp_cfg['data'], ROOT, ('test',)).splits['test']
            atomic_write_json(test_path, {'task': task, 'member_run_ids': run_ids, 'split': 'test',
                                          'note': 'test split previously examined; not an untouched estimate',
                                          'metrics': _metrics(task, tcfg, ens, test)})
            print(f'{task}: test metrics -> {test_path}')
    return 0


def cmd_predict(a, exp_cfg):
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'{out} exists; refusing to overwrite predictions.')
    ens = Ensemble(a.ensemble)
    with open(a.input, newline='') as f:
        rows = list(csv.DictReader(f))
    missing = [c for c in ens.features if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f'input is missing columns: {missing}')
    x = np.array([[float(r[c]) for c in ens.features] for r in rows])
    if ens.task == 'classifier':
        p, ok = ens.predict(x)
        extra = [{'prob_valid': float(pi), 'accepted': bool(k)} for pi, k in zip(p, ok)]
    else:
        y = ens.predict(x)
        extra = [{f'pred_{t["name"]}': float(v) for t, v in zip(ens.targets, row)} for row in y]
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + list(extra[0]))
        w.writeheader(); w.writerows({**r, **e} for r, e in zip(rows, extra))
    print(f'wrote {len(rows)} predictions -> {out} (surrogate estimates; confirm final designs in SPICE)')
    return 0


def cmd_resume(a, exp_cfg):
    return EXIT[resume_run(a.run_dir, exp_cfg, parse_sets(a.set))[1]]


def cmd_extend(a, exp_cfg):
    schedule = json.loads(a.schedule) if a.schedule else None
    return EXIT[extend_run(a.run_dir, exp_cfg, a.to_epochs, a.stage, a.run_id, schedule=schedule)[1]]


def cmd_stop(a, exp_cfg):
    run = Run(a.run_dir)
    run.stop_file.write_text('stop requested\n')
    print(f'stop requested for {run.dir.name}; it stops after the current epoch (or before L-BFGS).')
    return 0


def cmd_status(a, exp_cfg):
    base = runs_root(exp_cfg) / (a.experiment or exp_cfg['experiment_id'])
    rows = []
    for st_path in sorted(base.glob('*/*/status.json')):
        st, cfg = read_json(st_path), read_json(st_path.parent / 'config.json')
        best = st.get('best_validation_loss')
        rows.append([cfg['task'], cfg['stage'], str(cfg['seed']), st.get('state', ''), st.get('phase', ''),
                     f'{st.get("completed_epoch", 0)}/{st.get("total_epochs", "?")}',
                     f'{best:.4g}@{st.get("best_validation_step")}' if best is not None else '-',
                     st.get('last_checkpoint') or '-', st_path.parent.name])
    head = ['task', 'stage', 'seed', 'state', 'phase', 'epoch', 'best val', 'checkpoint', 'run_id']
    widths = [max(len(r[i]) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print('  '.join(c.ljust(w) for c, w in zip(r, widths)))
    if not rows:
        print(f'(no runs under {base})')
    return 0


def cmd_inspect(a, exp_cfg):
    print(json.dumps(ck.inspect(a.checkpoint), indent=2, default=str))
    return 0


def cmd_plot(a, exp_cfg):
    from .plots import plot_run
    for d in a.run_dirs:
        print(f'wrote {plot_run(d)}')
    return 0


def cmd_dashboard(a, exp_cfg):
    logdir = runs_root(exp_cfg) / (a.experiment or exp_cfg['experiment_id'])
    logdir.mkdir(parents=True, exist_ok=True)
    print(f'TensorBoard on {logdir}  ->  http://localhost:{a.port}  (Custom Scalars tab has the grouped panels)')
    return subprocess.call([sys.executable, '-m', 'tensorboard.main', '--logdir', str(logdir), '--port', str(a.port),
                            '--reload_interval', str(a.reload_interval)])


def main(argv=None):
    p = argparse.ArgumentParser(prog='ctorch', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(DEFAULT_CONFIG), help='experiment config JSON')
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train', help='one run on train + val')
    t.add_argument('--task', choices=[*ALL, 'all'], required=True)
    t.add_argument('--seed', type=int)
    t.add_argument('--stage', default='dev')
    t.add_argument('--set', action='append', metavar='KEY=VALUE', help='model setting override, e.g. adam.epochs=100')
    t.add_argument('--run-id')
    t.add_argument('--eval-every', type=int, help='instrumentation only')
    t.add_argument('--checkpoint-every', type=int, help='instrumentation only')
    t.add_argument('--no-tensorboard', action='store_true')
    s = sub.add_parser('select', help='grid candidates on train + val')
    s.add_argument('--task', choices=[*ALL, 'all'], default='all')
    f = sub.add_parser('final', help='final seeds for the frozen selection')
    f.add_argument('--task', choices=[*ALL, 'all'], default='all')
    f.add_argument('--evaluate-test', action='store_true', help='evaluate the ensemble on test once (previously examined split)')
    r = sub.add_parser('resume', help='continue a stopped/interrupted run')
    r.add_argument('run_dir')
    r.add_argument('--set', action='append', metavar='KEY=VALUE', help='a changed setting makes resume refuse')
    e = sub.add_parser('extend', help='continue a completed Adam-only run to more epochs (new run directory)')
    e.add_argument('run_dir')
    e.add_argument('--to-epochs', type=int, required=True, help='new total number of Adam epochs')
    e.add_argument('--stage', help='stage of the new run (default: <parent stage>-to<N>)')
    e.add_argument('--run-id')
    e.add_argument('--schedule', help='JSON learning-rate schedule for the new run; must keep the parent constant rate over '
                                      'its epochs, e.g. {"type":"constant_then_cosine","decay_start":4500,"min_lr":1e-5}')
    st = sub.add_parser('stop', help='request a safe stop')
    st.add_argument('run_dir')
    ss = sub.add_parser('status', help='list runs')
    ss.add_argument('--experiment')
    i = sub.add_parser('inspect', help='checkpoint metadata')
    i.add_argument('checkpoint')
    pl = sub.add_parser('plot', help='two-color loss PNG per run (from metrics.jsonl)')
    pl.add_argument('run_dirs', nargs='+')
    pr = sub.add_parser('predict', help='final ensemble on a CSV of raw inputs')
    pr.add_argument('--ensemble', required=True)
    pr.add_argument('--input', required=True)
    pr.add_argument('--output', required=True)
    d = sub.add_parser('dashboard', help='start TensorBoard')
    d.add_argument('--experiment')
    d.add_argument('--port', type=int, default=6006)
    d.add_argument('--reload-interval', type=int, default=2, help='seconds between server-side reloads of event files')
    a = p.parse_args(argv)
    cmds = {'train': cmd_train, 'select': cmd_select, 'final': cmd_final, 'resume': cmd_resume, 'extend': cmd_extend,
            'stop': cmd_stop,
            'status': cmd_status, 'inspect': cmd_inspect, 'plot': cmd_plot, 'predict': cmd_predict,
            'dashboard': cmd_dashboard}
    try:
        return cmds[a.cmd](a, load_config(a.config))
    except TrainingFailure as e:
        print(f'training failed: {e}', file=sys.stderr)
        return 2
