"""Acceptance tests for the PyTorch training system. Synthetic data, tiny models, no research runs.

  python -m unittest discover -s code/circuit_torch/tests -v
"""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from circuit_torch import checkpoints as ck  # noqa: E402
from circuit_torch import cli  # noqa: E402
from circuit_torch.data import load_task  # noqa: E402
from circuit_torch.engine import TrainingFailure  # noqa: E402
from circuit_torch.inference import Ensemble  # noqa: E402
from circuit_torch.metrics import bce, classifier_metrics, regressor_metrics  # noqa: E402
from circuit_torch.models import build_model, objective  # noqa: E402
from circuit_torch.runs import Run  # noqa: E402

REAL_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'nmcnr_v1_1000.json'


def write_synthetic(ml_dir, n_designs=60, variants=2, seed=0):
    rng = np.random.default_rng(seed)
    cfg = json.loads(REAL_CONFIG.read_text())
    cls_f = cfg['tasks']['classifier']['features']
    splits = rng.permutation(['train'] * 36 + ['val'] * 12 + ['test'] * 12)
    cls_rows, reg_rows = [], []
    for i in range(n_designs):
        sid = f'{i:06d}'
        x = {f: float(rng.uniform(0.5, 8)) for f in cls_f}
        label = int(x['W1_um'] / x['L1_um'] + 0.3 * rng.normal() > 1.0)
        cls_rows.append({'sample_id': sid, 'split': str(splits[i]), 'inputs': x, 'op_label': label})
        if label:
            for k in range(variants):
                xi = {**x, 'C0_pF': float(rng.uniform(2.5, 10)), 'C1_pF': float(rng.uniform(1.5, 6)),
                      'R0_ohm': float(rng.uniform(300, 4e4))}
                reg_rows.append({'sample_id': f'{sid}_comp_{k:03d}', 'design_id': sid, 'compensation_id': f'comp_{k:03d}',
                                 'split': str(splits[i]), 'inputs': xi, 'validation': {'regressor_eligible': True},
                                 'outputs': {'gain_db': float(100 + 5 * np.log(x['W1_um']) + rng.normal()),
                                             'ugbw_hz': float(1e6 * xi['C1_pF'] / xi['C0_pF']),
                                             'phase_margin_deg': float(60 - 3 * xi['C0_pF'] + rng.normal()),
                                             'power_w': float(1e-4 * x['Ibias_uA'] / 3)}})
    ml_dir.mkdir(parents=True)
    for name, rows in [('classifier.jsonl', cls_rows), ('regressor.jsonl', reg_rows)]:
        (ml_dir / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))


def tiny_config(tmp):
    cfg = json.loads(REAL_CONFIG.read_text())
    cfg.update(experiment_id='test', runs_root=str(tmp / 'runs'), seeds={'select': 3, 'final': [3, 4]},
               data={'ml_dir': str(tmp / 'ml'), 'validated_jsonl': None})
    for task in ('classifier', 'regressor'):
        m = cfg['tasks'][task]['model']
        m['hidden'], m['adam']['epochs'], m['adam']['batch_size'] = [8, 8], 12, 16
        if m['lbfgs']:
            m['lbfgs']['max_iter'] = 5
    cfg['tasks']['classifier']['select_grid'] = [{'alpha': 0.01}, {'alpha': 0.001}]
    cfg['tasks']['regressor']['select_grid'] = [{'alpha': 0.0001}, {'alpha': 0.001}]
    cfg['instrumentation'].update(tensorboard=False, classifier={'eval_every': 3, 'checkpoint_every': 4},
                                  regressor={'eval_every': 3, 'checkpoint_every': 4})
    return cfg


def final_state(run):
    return ck.CheckpointManager(run.ckpt_dir).load('final', restore_rng=False)['model_state_dict']


def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def stop_at(epoch_to_stop):
    def hook(model, epoch, trainer):
        if epoch == epoch_to_stop:
            trainer.run.stop_file.write_text('stop')
    return hook


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        write_synthetic(self.tmp / 'ml')
        self.cfg = tiny_config(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def model_cfg(self, task):
        return self.cfg['tasks'][task]['model']

    # --- instrumentation must not alter optimization
    def test_logging_cadence_does_not_change_training(self):
        for task in ('classifier', 'regressor'):
            dense, _ = cli.new_run(self.cfg, task, self.model_cfg(task), 5, 'dev', instr_overrides={'eval_every': 1, 'checkpoint_every': 1})
            sparse, _ = cli.new_run(self.cfg, task, self.model_cfg(task), 5, 'dev', instr_overrides={'eval_every': 1000, 'checkpoint_every': 1000})
            self.assertTrue(same_state(final_state(dense), final_state(sparse)), task)

    def test_run_outputs_and_guaranteed_measurements(self):
        for task in ('classifier', 'regressor'):
            run, result = cli.new_run(self.cfg, task, self.model_cfg(task), 5, 'dev')
            self.assertEqual(result, 'completed')
            kinds = {p.stem for p in run.ckpt_dir.glob('*.pt')}
            self.assertTrue({'latest', 'best', 'final'} <= kinds)
            self.assertEqual('pre_lbfgs' in kinds, task == 'regressor')
            rows = [json.loads(l) for l in (run.dir / 'metrics.jsonl').read_text().splitlines()]
            loss_rows = [r for r in rows if 'loss/train_prediction' in r]
            self.assertIn(self.model_cfg(task)['adam']['epochs'], [r['step'] for r in loss_rows if r['phase'] == 'adam'])
            self.assertEqual(any(r['phase'] == 'lbfgs' for r in loss_rows), task == 'regressor')
            states = [r['status/run_state'] for r in rows if 'status/run_state' in r]
            self.assertEqual((states[0], states[-1]), (0.0, 3.0))
            from circuit_torch.plots import plot_run
            self.assertTrue(plot_run(run.dir).exists())
            # checkpoints must load without unpickling code
            torch.load(run.ckpt_dir / 'final.pt', weights_only=True)

    # --- stop at an epoch boundary (or just before L-BFGS) and resume -> same final state
    def test_stop_and_resume_matches_uninterrupted(self):
        for task, stop_epoch in [('classifier', 5), ('regressor', 5), ('regressor', 12)]:
            ref, _ = cli.new_run(self.cfg, task, self.model_cfg(task), 6, 'dev')
            run, result = cli.new_run(self.cfg, task, self.model_cfg(task), 6, 'dev', fault_hook=stop_at(stop_epoch))
            self.assertEqual(result, 'stopped', (task, stop_epoch))
            self.assertEqual(run.status['state'], 'stopped')
            self.assertFalse(run.stop_file.exists())
            _, result = cli.resume_run(run.dir, self.cfg)
            self.assertEqual(result, 'completed')
            self.assertTrue(same_state(final_state(run), final_state(ref)), (task, stop_epoch))

    # --- extend a completed Adam-only run -> same as one longer run; parent untouched
    def test_extend_matches_longer_run(self):
        from circuit_torch.data import sha256_file
        for task in ('classifier', 'regressor'):
            long_cfg = {**self.model_cfg(task), 'lbfgs': None}
            short_cfg = cli.apply_overrides(long_cfg, {'adam.epochs': 5})
            ref, _ = cli.new_run(self.cfg, task, long_cfg, 6, 'dev')
            parent, _ = cli.new_run(self.cfg, task, short_cfg, 6, 'dev')
            parent_hash, parent_status = sha256_file(parent.ckpt_dir / 'final.pt'), parent.status
            ext, result = cli.extend_run(parent.dir, self.cfg, 12)
            self.assertEqual(result, 'completed', task)
            self.assertTrue(same_state(final_state(ext), final_state(ref)), task)
            self.assertEqual(ext.config['training_fingerprint'], ref.config['training_fingerprint'])
            self.assertEqual(ext.config['extended_from']['final_pt_sha256'], parent_hash)
            self.assertEqual(sha256_file(parent.ckpt_dir / 'final.pt'), parent_hash)  # parent untouched
            self.assertEqual(parent.status, parent_status)
            rows = lambda r: {x['step']: x for x in map(json.loads, (r.dir / 'metrics.jsonl').read_text().splitlines())
                              if 'loss/val_prediction' in x and x['phase'] == 'adam'}
            got, want = rows(ext), rows(ref)
            self.assertEqual(got[12]['loss/val_prediction'], want[12]['loss/val_prediction'])
            self.assertEqual(min(got), 1)  # parent history carried over
            # an extended run that is stopped can be resumed and still matches
            ext2, result = cli.extend_run(parent.dir, self.cfg, 12, fault_hook=stop_at(9))
            self.assertEqual(result, 'stopped')
            _, result = cli.resume_run(ext2.dir, self.cfg)
            self.assertEqual(result, 'completed')
            self.assertTrue(same_state(final_state(ext2), final_state(ref)), task)

    # --- cosine learning-rate schedule: formula, resume equivalence, extend refused
    def test_cosine_schedule(self):
        from circuit_torch.engine import learning_rate
        adam = {'learning_rate': 1e-3, 'epochs': 10, 'schedule': {'type': 'cosine', 'min_lr': 1e-5}}
        self.assertAlmostEqual(learning_rate(adam, 1), 1e-3)
        self.assertAlmostEqual(learning_rate(adam, 6), 1e-5 + 0.5 * (1e-3 - 1e-5))  # half-way
        self.assertLess(learning_rate(adam, 10), 4e-5)
        self.assertEqual(learning_rate({'learning_rate': 1e-3, 'epochs': 10}, 7), 1e-3)  # no schedule = constant
        cfg = cli.apply_overrides({**self.model_cfg('regressor'), 'lbfgs': None},
                                  {'adam.schedule': {'type': 'cosine', 'min_lr': 1e-5}})
        ref, _ = cli.new_run(self.cfg, 'regressor', cfg, 7, 'dev', instr_overrides={'eval_every': 1})
        rows = [json.loads(l) for l in (ref.dir / 'metrics.jsonl').read_text().splitlines()]
        logged = {r['step']: r['optimization/learning_rate'] for r in rows if 'optimization/learning_rate' in r}
        for e in (1, 6, 12):
            self.assertAlmostEqual(logged[e], learning_rate(cfg['adam'], e))
        run, result = cli.new_run(self.cfg, 'regressor', cfg, 7, 'dev', fault_hook=stop_at(5))
        self.assertEqual(result, 'stopped')
        cli.resume_run(run.dir, self.cfg)
        self.assertTrue(same_state(final_state(run), final_state(ref)))
        with self.assertRaises(SystemExit) as e:
            cli.extend_run(ref.dir, self.cfg, 20)
        self.assertIn('schedule', str(e.exception))

    # --- constant-then-cosine schedule: formula, and a decay tail branched from a constant run == fresh run
    def test_constant_then_cosine_and_decay_tail_extension(self):
        from circuit_torch.data import sha256_file
        from circuit_torch.engine import learning_rate
        sched = {'type': 'constant_then_cosine', 'decay_start': 6, 'min_lr': 1e-5}
        adam = {'learning_rate': 1e-3, 'epochs': 10, 'schedule': sched}
        for e in (1, 6):
            self.assertEqual(learning_rate(adam, e), 1e-3)  # exactly constant through decay_start
        self.assertAlmostEqual(learning_rate(adam, 7), 1e-3)  # the cosine tail starts at lr0
        self.assertAlmostEqual(learning_rate(adam, 9), 1e-5 + 0.5 * (1e-3 - 1e-5))  # half-way through the 4-epoch tail
        self.assertLess(learning_rate(adam, 10), 2e-4)
        cos = {'learning_rate': 1e-3, 'epochs': 10, 'schedule': {'type': 'cosine', 'min_lr': 1e-5}}
        zero = {**adam, 'schedule': {**sched, 'decay_start': 0}}
        for e in range(1, 11):
            self.assertAlmostEqual(learning_rate(zero, e), learning_rate(cos, e))  # decay_start 0 = plain cosine
        with self.assertRaises(ValueError):
            learning_rate({**adam, 'schedule': {**sched, 'decay_start': 10}}, 3)
        base = {**self.model_cfg('regressor'), 'lbfgs': None}
        tail = {'type': 'constant_then_cosine', 'decay_start': 5, 'min_lr': 1e-5}
        ref, _ = cli.new_run(self.cfg, 'regressor', cli.apply_overrides(base, {'adam.schedule': tail}), 8, 'dev',
                             instr_overrides={'eval_every': 1})
        parent, _ = cli.new_run(self.cfg, 'regressor', cli.apply_overrides(base, {'adam.epochs': 5}), 8, 'dev',
                                instr_overrides={'eval_every': 1})
        parent_hash = sha256_file(parent.ckpt_dir / 'final.pt')
        ext, result = cli.extend_run(parent.dir, self.cfg, 12, schedule=tail)
        self.assertEqual(result, 'completed')
        self.assertTrue(same_state(final_state(ext), final_state(ref)))
        self.assertEqual(ext.config['training_fingerprint'], ref.config['training_fingerprint'])
        self.assertEqual(ext.config['extended_from']['schedule_added'], tail)
        self.assertEqual(sha256_file(parent.ckpt_dir / 'final.pt'), parent_hash)
        rows = lambda r: {x['step']: x for x in map(json.loads, (r.dir / 'metrics.jsonl').read_text().splitlines())
                          if 'loss/val_prediction' in x and x['phase'] == 'adam'}
        got, want = rows(ext), rows(ref)
        self.assertEqual(sorted(got), list(range(1, 13)))  # every epoch logged, parent history carried over
        for e in range(1, 13):
            self.assertEqual(got[e]['loss/val_prediction'], want[e]['loss/val_prediction'], e)
            self.assertEqual(got[e]['optimization/learning_rate'], want[e]['optimization/learning_rate'], e)
        for bad in ({**tail, 'decay_start': 3}, {'type': 'cosine', 'min_lr': 1e-5}, {'type': 'step'}):
            with self.assertRaises(SystemExit) as e:
                cli.extend_run(parent.dir, self.cfg, 12, schedule=bad)  # would change the rate inside the parent
            self.assertIn('schedule', str(e.exception))

    def test_extend_is_refused_when_not_equivalent(self):
        lb, _ = cli.new_run(self.cfg, 'regressor', self.model_cfg('regressor'), 6, 'dev')  # ends with L-BFGS
        with self.assertRaises(SystemExit) as e:
            cli.extend_run(lb.dir, self.cfg, 20)
        self.assertIn('L-BFGS', str(e.exception))
        run, _ = cli.new_run(self.cfg, 'classifier', self.model_cfg('classifier'), 6, 'dev')
        with self.assertRaises(SystemExit):
            cli.extend_run(run.dir, self.cfg, 12)  # not longer than the parent
        stopped, _ = cli.new_run(self.cfg, 'classifier', self.model_cfg('classifier'), 7, 'dev', fault_hook=stop_at(4))
        with self.assertRaises(SystemExit) as e:
            cli.extend_run(stopped.dir, self.cfg, 20)
        self.assertIn('only completed runs', str(e.exception))

    def test_incompatible_resume_is_refused(self):
        run, result = cli.new_run(self.cfg, 'classifier', self.model_cfg('classifier'), 8, 'dev', fault_hook=stop_at(4))
        self.assertEqual(result, 'stopped')
        with self.assertRaises(SystemExit) as e:
            cli.resume_run(run.dir, self.cfg, {'hidden': [16, 16]})
        self.assertIn('training configuration fingerprint differs', str(e.exception))
        self.assertIn('hidden', str(e.exception))
        p = self.tmp / 'ml' / 'classifier.jsonl'
        p.write_text(p.read_text().replace('"op_label": 1', '"op_label": 0', 1))
        with self.assertRaises(SystemExit) as e:
            cli.resume_run(run.dir, self.cfg)
        self.assertIn('dataset file hashes differ', str(e.exception))

    def test_nonfinite_parameters_fail_safely(self):
        def hook(model, epoch, trainer):
            if epoch == 7:
                with torch.no_grad():
                    model.linears[0].weight[0, 0] = float('nan')
        with self.assertRaises(TrainingFailure):
            cli.new_run(self.cfg, 'regressor', self.model_cfg('regressor'), 9, 'dev', fault_hook=hook)
        run = Run(next((self.tmp / 'runs' / 'test' / 'regressor').glob('dev-*')))
        self.assertEqual(run.status['state'], 'failed')
        self.assertTrue((run.dir / 'diagnostics.json').exists())
        latest = ck.CheckpointManager(run.ckpt_dir).load('latest', restore_rng=False)
        self.assertEqual(latest['completed_epoch'], 4)
        self.assertTrue(all(torch.isfinite(v).all() for v in latest['model_state_dict'].values()))

    def test_final_checkpoint_never_overwritten(self):
        mgr = ck.CheckpointManager(self.tmp)
        mgr.save('final', {'x': 1})
        with self.assertRaises(FileExistsError):
            mgr.save('final', {'x': 2})

    def test_dev_and_select_never_load_test(self):
        tcfg = self.cfg['tasks']['classifier']
        self.assertEqual(sorted(load_task('classifier', tcfg, self.cfg['data'], cli.ROOT).splits), ['train', 'val'])
        run, _ = cli.new_run(self.cfg, 'classifier', tcfg['model'], 3, 'dev')
        self.assertEqual(run.config['splits_loaded'], ['train', 'val'])

    def test_variant_level_classifier_with_label_key(self):
        """A classifier-only dataset: one row per variant, a custom label field, no regressor table (added 2026-11-27)."""
        reg = [json.loads(l) for l in (self.tmp / 'ml' / 'regressor.jsonl').read_text().splitlines()]
        rows = [{'sample_id': r['sample_id'], 'design_id': r['design_id'], 'compensation_id': r['compensation_id'],
                 'split': r['split'], 'inputs': r['inputs'], 'single_crossing': int(i % 5 != 0)} for i, r in enumerate(reg)]
        ml = self.tmp / 'ml_variants'
        ml.mkdir()
        (ml / 'classifier.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        cfg = json.loads(json.dumps(self.cfg))
        cfg['data'] = {'ml_dir': str(ml)}
        tcfg = cfg['tasks']['classifier']
        tcfg.update(features=self.cfg['tasks']['regressor']['features'], label_key='single_crossing')
        data = load_task('classifier', tcfg, cfg['data'], cli.ROOT)
        self.assertEqual(sorted(data.dataset_hashes), ['classifier.jsonl'])
        want = [r['single_crossing'] for r in rows if r['split'] == 'train']
        self.assertEqual(data.splits['train'].y.tolist(), want)
        self.assertEqual(data.split_counts['train']['designs'], len({r['design_id'] for r in rows if r['split'] == 'train'}))
        self.assertEqual(data.splits['train'].x_raw.shape[1], 10)
        # train accuracy and counts are logged at every evaluation, next to the validation ones
        cfg['instrumentation']['classifier'] = {'eval_every': 1, 'checkpoint_every': 4}
        run, result = cli.new_run(cfg, 'classifier', tcfg['model'], 3, 'dev')
        self.assertEqual(result, 'completed')
        logs = [json.loads(l) for l in (run.dir / 'metrics.jsonl').read_text().splitlines()]
        adam = [r for r in logs if r.get('phase') == 'adam' and 'classifier/train_accuracy' in r]
        self.assertEqual([r['step'] for r in adam], list(range(1, tcfg['model']['adam']['epochs'] + 1)))
        self.assertTrue(all(0 <= r['classifier/train_accuracy'] <= 1 and 'loss/train_prediction' in r
                            and 'classifier/val_accuracy' in r for r in adam))
        self.assertEqual(adam[-1]['classifier/train_n_valid'] + adam[-1]['classifier/train_n_invalid'], len(want))
        # a design split across two sets is refused; a label outside {0, 1} is refused
        bad = [dict(r) for r in rows]
        idx = [i for i, r in enumerate(bad) if r['design_id'] == bad[0]['design_id']]
        self.assertEqual(len(idx), 2)
        bad[idx[1]]['split'] = 'val' if bad[idx[0]]['split'] != 'val' else 'train'
        (ml / 'classifier.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in bad))
        with self.assertRaises(ValueError):
            load_task('classifier', tcfg, cfg['data'], cli.ROOT)
        rows[0]['single_crossing'] = 2
        (ml / 'classifier.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        with self.assertRaises(ValueError):
            load_task('classifier', tcfg, cfg['data'], cli.ROOT, ('train', 'val', 'test'))

    def test_select_final_predict_workflow(self):
        self.assertEqual(cli.cmd_select(Args(task='all'), self.cfg), 0)
        exp = self.tmp / 'runs' / 'test'
        self.assertEqual(len(json.loads((exp / 'selection_regressor.json').read_text())['candidates']), 2)
        self.assertEqual(cli.cmd_final(Args(task='all', evaluate_test=False), self.cfg), 0)
        ens_path = exp / 'final' / 'regressor_ensemble.pt'
        self.assertTrue(ens_path.exists())
        self.assertFalse((exp / 'final' / 'regressor_test_metrics.json').exists())
        ens = Ensemble(ens_path)  # weights_only load
        self.assertEqual(len(ens.members), 2)
        # predict command on raw inputs
        rows = [json.loads(l) for l in (self.tmp / 'ml' / 'regressor.jsonl').read_text().splitlines()][:5]
        inp, outp = self.tmp / 'in.csv', self.tmp / 'out.csv'
        with inp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=ens.features); w.writeheader(); w.writerows(r['inputs'] for r in rows)
        self.assertEqual(cli.cmd_predict(Args(ensemble=str(ens_path), input=str(inp), output=str(outp)), self.cfg), 0)
        self.assertIn('pred_pm_deg', outp.read_text().splitlines()[0])
        with self.assertRaises(SystemExit):
            cli.cmd_predict(Args(ensemble=str(ens_path), input=str(inp), output=str(outp)), self.cfg)
        before = (exp / 'selection_regressor.json').read_text()
        cli.cmd_select(Args(task='regressor'), self.cfg)
        self.assertEqual(before, (exp / 'selection_regressor.json').read_text())


class FileReplaceTest(unittest.TestCase):
    """Windows sharing violations during atomic replace are retried, not fatal (2026-11-21 status.json crash)."""

    def test_transient_permission_error_is_retried(self):
        from unittest import mock
        from circuit_torch import fileio
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / 'a.tmp', Path(d) / 'a.json'
            src.write_text('new'); dst.write_text('old')
            real, calls = fileio.os.replace, []

            def flaky(a, b):
                calls.append(1)
                if len(calls) < 3:
                    raise PermissionError(13, 'Access is denied')
                return real(a, b)
            with mock.patch.object(fileio.os, 'replace', side_effect=flaky):
                fileio.replace(src, dst, sleep=lambda s: None)
            self.assertEqual((len(calls), dst.read_text(), src.exists()), (3, 'new', False))
            src.write_text('again')
            with mock.patch.object(fileio.os, 'replace', side_effect=PermissionError(13, 'Access is denied')):
                with self.assertRaises(PermissionError):
                    fileio.replace(src, dst, attempts=4, sleep=lambda s: None)
            self.assertEqual(dst.read_text(), 'new')  # a persistent lock still raises and leaves the old file


class ObjectiveParityTest(unittest.TestCase):
    """The PyTorch objective and gradient equal scikit-learn's for the same weights, so the new
    system optimizes the same objective as the frozen reference (skipped without scikit-learn)."""

    def test_matches_sklearn_backprop(self):
        try:
            from sklearn.neural_network import MLPClassifier, MLPRegressor
        except ImportError:
            self.skipTest('scikit-learn not installed')
        rng = np.random.default_rng(0)
        for task, cls, act, n_out in [('classifier', MLPClassifier, 'relu', 1), ('regressor', MLPRegressor, 'tanh', 4)]:
            x = rng.normal(size=(40, 7))
            y = (rng.random(40) > .5).astype(float) if task == 'classifier' else rng.normal(size=(40, 4))
            cfg = {'hidden': [8, 6], 'activation': act, 'alpha': 0.01, 'dtype': 'float64'}
            tm = build_model(task, cfg, 7, n_out, seed=1)
            sk = cls(hidden_layer_sizes=(8, 6), activation=act, alpha=0.01, max_iter=1, random_state=0)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sk.fit(x, y)
            sk.coefs_ = [l.weight.detach().numpy().T.copy() for l in tm.linears]
            sk.intercepts_ = [l.bias.detach().numpy().copy() for l in tm.linears]
            yy = y.reshape(-1, 1) if task == 'classifier' else y
            units = [7, 8, 6, n_out]
            acts = [x] + [None] * 3
            cg = [np.empty((a, b)) for a, b in zip(units[:-1], units[1:])]
            ig = [np.empty(b) for b in units[1:]]
            sk_loss, cg, ig = sk._backprop(x, yy, None, acts, [None] * 3, cg, ig)
            xt, yt = torch.as_tensor(x), torch.as_tensor(y)
            loss = objective(task, tm, tm(xt), yt, 0.01)
            loss.backward()
            if task == 'classifier':  # identical value and gradient
                self.assertAlmostEqual(float(loss.detach()), sk_loss, places=12, msg=task)
            else:  # sklearn's reported value divides the data term by k; its gradient does not
                l2 = 0.5 * 0.01 * sum(float((c ** 2).sum()) for c in sk.coefs_) / len(x)
                self.assertAlmostEqual(float(loss.detach()), (sk_loss - l2) * n_out + l2, places=12, msg=task)
            for l, g, b in zip(tm.linears, cg, ig):
                np.testing.assert_allclose(l.weight.grad.numpy().T, g, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(l.bias.grad.numpy(), b, rtol=1e-10, atol=1e-12)


class MetricsTest(unittest.TestCase):
    def test_classifier_counts_and_rates(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([.9, .6, .4, .5, .7, .2, .1, .49, .3, .05])
        m = classifier_metrics(y, p, 0.5)
        self.assertEqual((m['tp'], m['fn_valid_rejected'], m['fp_invalid_accepted'], m['tn']), (3, 1, 1, 5))
        self.assertAlmostEqual(m['false_acceptance_rate'], 1 / 6)
        self.assertAlmostEqual(m['valid_retention'], 3 / 4)
        self.assertAlmostEqual(m['precision'], 3 / 4)
        self.assertAlmostEqual(m['accuracy'], 8 / 10)
        self.assertAlmostEqual(bce(y, p), -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def test_regressor_metrics(self):
        targets = [{'name': 'gain', 'error': 'abs'}, {'name': 'bw', 'error': 'rel'}]
        y_true = np.array([[100., 1e6], [102., 2e6], [98., 1e6]])
        y_pred = np.array([[101., 1.1e6], [99., 2e6], [98., 0.5e6]])
        z_true, z_pred = np.zeros((3, 2)), np.array([[1., 0.], [0., 2.], [0., 0.]])
        m = regressor_metrics(targets, y_true, y_pred, z_true, z_pred, ['a', 'a', 'b'])
        self.assertAlmostEqual(m['mse_std_total'], 5 / 6)
        self.assertAlmostEqual(m['gain_mae'], 4 / 3)
        self.assertAlmostEqual(m['gain_max_abs'], 3)
        self.assertAlmostEqual(m['gain_p95_abs'], 2.8)   # errors [1, 3, 0], linear interpolation
        self.assertAlmostEqual(m['gain_p99_abs'], 2.96)
        self.assertAlmostEqual(m['bw_median_rel_pct'], 10)
        self.assertAlmostEqual(m['gain_design_mean_abs'], 1.0)
        self.assertAlmostEqual(m['gain_design_worst_variant_mean_abs'], 1.5)


if __name__ == '__main__':
    unittest.main()
