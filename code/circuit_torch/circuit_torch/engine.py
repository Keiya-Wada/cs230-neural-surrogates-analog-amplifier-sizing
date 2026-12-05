"""PyTorch training engine: Adam epochs, then one full-batch L-BFGS call, with monitoring,
checkpoints and safe stop/resume at completed-epoch boundaries.

Randomness is explicit: weights are initialized from torch.Generator(seed) and minibatch order
comes from a separate torch.Generator(seed + SHUFFLE_OFFSET) whose state is checkpointed, so a
stopped-and-resumed run replays the same batches. Monitoring is observational: evaluation runs in
eval()/no_grad(), the health gradient is a separate full-batch backward whose gradients are
discarded, and nothing draws from a training generator. Validation metrics never decide when
training stops.
"""
import math
import signal
import time

import numpy as np
import torch

from .models import DTYPES, build_model, objective

SHUFFLE_OFFSET = 1_000_003


def learning_rate(adam_cfg, epoch):
    """Adam learning rate for a 1-based epoch. A pure function of the epoch, so stop/resume needs no extra state.

    No 'schedule' key (or null): constant learning_rate, exactly as before schedules existed.
    {'type': 'cosine', 'min_lr': m}: lr = m + 0.5 (lr0 - m)(1 + cos(pi (epoch - 1) / epochs)), from lr0 at epoch 1
    down towards m at the last epoch; set at the start of each epoch.
    {'type': 'constant_then_cosine', 'decay_start': s, 'min_lr': m}: lr0 for epochs 1..s, then the cosine above over
    the remaining epochs - s: lr = m + 0.5 (lr0 - m)(1 + cos(pi (epoch - s - 1) / (epochs - s))). decay_start = 0 is
    the plain cosine schedule. Because epochs 1..s are constant, a constant-LR run of s epochs can be extended into
    this schedule (cli.extend_run) and gives exactly the same trajectory as a fresh run.
    """
    lr0, sched = float(adam_cfg['learning_rate']), adam_cfg.get('schedule')
    if not sched:
        return lr0
    epochs = adam_cfg['epochs']
    if sched['type'] == 'cosine':
        m = float(sched.get('min_lr', 0.0))
        return m + 0.5 * (lr0 - m) * (1 + math.cos(math.pi * (epoch - 1) / epochs))
    if sched['type'] == 'constant_then_cosine':
        s, m = int(sched['decay_start']), float(sched.get('min_lr', 0.0))
        if not 0 <= s < epochs:
            raise ValueError(f'decay_start must be in [0, epochs); got {s} for {epochs} epochs')
        if epoch <= s:
            return lr0
        return m + 0.5 * (lr0 - m) * (1 + math.cos(math.pi * (epoch - s - 1) / (epochs - s)))
    raise ValueError(f'unknown learning-rate schedule {sched["type"]!r}')


class TrainingFailure(RuntimeError):
    """Non-finite loss, gradient or parameters. The last good checkpoint is left untouched."""


class StopController:
    """Ctrl+C or a STOP_REQUESTED file asks for a stop at the next safe boundary. A second Ctrl+C
    is a hard interrupt; the run then falls back to its last good checkpoint."""

    def __init__(self, stop_file):
        self.stop_file, self.requested, self.reason, self._previous = stop_file, False, None, None

    def install(self):
        def handler(signum, frame):
            if self.requested:
                signal.signal(signal.SIGINT, signal.default_int_handler)
                raise KeyboardInterrupt
            self.requested, self.reason = True, 'Ctrl+C'
            print('\nStop requested: finishing the current step safely (press Ctrl+C again to abort).', flush=True)
        self._previous = signal.signal(signal.SIGINT, handler)
        return self

    def uninstall(self):
        if self._previous is not None:
            signal.signal(signal.SIGINT, self._previous)

    def poll(self):
        if not self.requested and self.stop_file.exists():
            self.requested, self.reason = True, 'STOP_REQUESTED file'
        return self.requested


def _norm(tensors):
    return float(math.sqrt(sum(float((t.detach() ** 2).sum()) for t in tensors)))


def _finite(model):
    return all(torch.isfinite(p).all() for p in model.parameters())


class Trainer:
    def __init__(self, run, data, prep, adapter, monitor, ckpt, stop, validated_path=None, fault_hook=None):
        self.run, self.cfg = run, run.config
        self.data, self.prep, self.adapter, self.monitor, self.ckpt, self.stop = data, prep, adapter, monitor, ckpt, stop
        self.validated_path, self.fault_hook = validated_path, fault_hook  # fault_hook: tests only
        instr = self.cfg['instrumentation']
        self.eval_every, self.ckpt_every, self.warn = instr['eval_every'], instr['checkpoint_every'], instr['warnings']
        self.task, m = self.cfg['task'], self.cfg['model']
        self.mcfg, self.alpha = m, m['alpha']
        self.epochs, self.batch_size, self.lbfgs = m['adam']['epochs'], m['adam']['batch_size'], m.get('lbfgs')
        self.device, self.dtype = torch.device(m.get('device', 'cpu')), DTYPES[m.get('dtype', 'float64')]
        tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)
        tr, va = data.splits['train'], data.splits['val']
        self.ytr_np, self.yva_np = prep.y(tr), prep.y(va)  # labels or standardized targets
        self.xtr, self.ytr, self.xva = tensor(prep.x(tr)), tensor(self.ytr_np), tensor(prep.x(va))
        self.n_train, self.n_in = self.xtr.shape
        self.n_out = 1 if self.task == 'classifier' else self.ytr.shape[1]

    # -- model helpers
    def _new_model(self, seed=None):
        return build_model(self.task, self.mcfg, self.n_in, self.n_out, seed).to(self.device)

    def _adam(self, model):
        a = self.mcfg['adam']
        return torch.optim.Adam(model.parameters(), lr=a['learning_rate'], betas=tuple(a.get('betas', (0.9, 0.999))),
                                eps=a.get('eps', 1e-8))

    def predict(self, model, x):
        """Probabilities (classifier) or standardized outputs (regressor), as numpy; eval mode, no grad."""
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out = model(x)
            out = torch.sigmoid(out.squeeze(-1)) if self.task == 'classifier' else out
        model.train(was_training)
        return out.cpu().numpy()

    def _full_batch_objective_and_grad_norm(self, model):
        """Observational: training objective on the full train split and its gradient norm.
        Gradients are discarded afterwards; optimizer state and generators are untouched."""
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            obj = objective(self.task, model, model(self.xtr), self.ytr, self.alpha)
            obj.backward()
        gnorm = _norm(p.grad for p in model.parameters())
        model.zero_grad(set_to_none=True)
        return float(obj.detach()), gnorm

    # -- state helpers
    def _payload(self, model, opt, gen, epoch, phase):
        return {'model_state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict() if opt else None,
                'data_generator_state': gen.get_state(), 'optimizer_phase': phase, 'completed_epoch': epoch,
                'seed': self.cfg['seed'], 'config': self.cfg, 'config_fingerprint': self.cfg['training_fingerprint'],
                'dataset_hashes': self.cfg['dataset_hashes'], 'split_hash': self.cfg['split_hash'],
                'preprocessing': self.prep.metadata(), 'environment': self.cfg['environment'],
                'engine_version': self.cfg['engine_version'], 'best_validation_loss': float(self.best[0]),
                'best_validation_step': self.best[1], 'elapsed_s': self._elapsed(), 'warning_state': dict(self.wstate)}

    def _elapsed(self):
        return self.elapsed_offset + (time.perf_counter() - self.t_start)

    def _save(self, kind, model, opt, gen, epoch, phase):
        t = time.perf_counter()
        path = self.ckpt.save(kind, self._payload(model, opt, gen, epoch, phase))
        self.monitor_s += time.perf_counter() - t
        return path

    def _fail(self, epoch, phase, reason, details):
        from .runs import atomic_write_json
        self.monitor.state(self.last_step, 'failed', phase)
        self.run.update_status(state='failed', phase=phase, failure=reason, completed_epoch=epoch - 1,
                               last_checkpoint=self.last_ckpt, elapsed_s=self._elapsed())
        atomic_write_json(self.run.dir / 'diagnostics.json', {'epoch': epoch, 'phase': phase, 'reason': reason, **details,
                                                              'last_good_checkpoint': self.last_ckpt})
        self.monitor.event('error', f'{reason}; training halted, last good checkpoint kept: {self.last_ckpt}', epoch)
        self.monitor.close()
        raise TrainingFailure(reason)

    def _check_finite(self, model, epoch, phase, loss):
        bad_loss, bad_params = not math.isfinite(loss), not _finite(model)
        if bad_loss or bad_params:
            self.monitor.log(epoch, {'health/nonfinite': 1.0}, phase)
            self._fail(epoch, phase, 'non-finite ' + ' and '.join(k for k, b in [('training loss', bad_loss),
                                                                                  ('parameters', bad_params)] if b),
                       {'loss': loss, 'nonfinite_parameters': [k for k, v in model.state_dict().items()
                                                               if not torch.isfinite(v).all()]})

    # -- evaluation and logging (observational)
    def _evaluate(self, model, epoch, phase, step, epoch_objective=None, lr=None, extra=None):
        t = time.perf_counter()
        a = self.adapter
        out_tr, out_va = self.predict(model, self.xtr), self.predict(model, self.xva)
        metrics = {**(extra or {}), 'loss/train_prediction': a.selection_loss(out_tr, self.ytr_np),
                   'loss/val_prediction': a.selection_loss(out_va, self.yva_np)}
        obj, gnorm = self._full_batch_objective_and_grad_norm(model)
        metrics['optimization/train_total_objective'] = obj
        if epoch_objective is not None:
            metrics['optimization/epoch_mean_minibatch_objective'] = epoch_objective
        if lr is not None:
            metrics['optimization/learning_rate'] = lr
        metrics.update({'optimization/phase_lbfgs': float(phase == 'lbfgs'), 'health/grad_norm': gnorm,
                        'health/param_norm': _norm(model.parameters()), 'health/nonfinite': float(not math.isfinite(gnorm)),
                        'progress/epoch': float(epoch), 'progress/fraction': epoch / self.epochs if phase == 'adam' else 1.0})
        scalars, hists = a.evaluate(out_va, self.data.splits['val'], self.prep)
        metrics.update(scalars)
        if hasattr(a, 'evaluate_train'):  # observational: train-split counts at the same evaluation
            metrics.update(a.evaluate_train(out_tr, self.ytr_np))
        if not math.isfinite(gnorm):
            self._fail(epoch, phase, 'non-finite gradient', {'grad_norm': gnorm})
        elapsed = self._elapsed()
        epochs_done = max(epoch - self.last_eval_epoch, 1)
        train_s = max(elapsed - self.last_eval_elapsed - (self.monitor_s - self.last_eval_monitor_s), 1e-9)
        metrics['time/elapsed_s'] = elapsed
        if phase == 'adam':
            metrics.update({'time/epoch_s': train_s / epochs_done, 'time/samples_per_s': epochs_done * self.n_train / train_s})
        self.monitor_s += time.perf_counter() - t
        metrics.update({'time/monitor_s': self.monitor_s, 'time/monitor_overhead_frac': self.monitor_s / max(elapsed, 1e-9)})
        self.last_eval_epoch, self.last_eval_elapsed, self.last_eval_monitor_s = epoch, elapsed, self.monitor_s
        t = time.perf_counter()
        self.last_step = step
        self.monitor.log(step, metrics, phase)
        for tag, values in hists.items():
            self.monitor.histogram(tag, values, step)
        self._warnings(metrics, step)
        self.monitor.flush()
        self.monitor_s += time.perf_counter() - t
        return metrics

    def _warnings(self, metrics, step):
        """Observations only, on recorded (unsmoothed) values. They never change training."""
        val, w, st = metrics['loss/val_prediction'], self.warn, self.wstate
        if metrics['health/grad_norm'] > w['grad_norm']:
            self.monitor.event('warning', f'large gradient norm {metrics["health/grad_norm"]:.3g} '
                                          f'(> {w["grad_norm"]:g}); no clipping is applied', step)
        best = self.best[0]
        if math.isfinite(best) and val > best * (1 + w['val_increase_frac']):
            st['above_best'] += 1
            if st['above_best'] == w['patience_evals']:
                self.monitor.event('warning', f'validation loss {val:.4g} has been >{w["val_increase_frac"]:.0%} above its '
                                              f'best {best:.4g} (step {self.best[1]}) for {w["patience_evals"]} evaluations', step)
        else:
            st['above_best'] = 0
        st['since_best'] = 0 if val < best else st['since_best'] + 1
        if st['since_best'] == w['plateau_evals']:
            self.monitor.event('warning', f'no new best validation loss for {w["plateau_evals"]} evaluations '
                                          f'(best {best:.4g} at step {self.best[1]})', step)

    def _maybe_best(self, model, opt, gen, step, phase, val):
        if val < self.best[0]:
            self.best = (val, step)
            self._save('best', model, opt, gen, min(step, self.epochs), phase)

    def _status(self, **kw):
        self.monitor.state(self.last_step, kw['state'], kw['phase'])
        self.run.update_status(completed_epoch=kw.pop('epoch'), total_epochs=self.epochs,
                               best_validation_loss=self.best[0] if math.isfinite(self.best[0]) else None,
                               best_validation_step=self.best[1], last_checkpoint=self.last_ckpt,
                               elapsed_s=round(self._elapsed(), 2), **kw)

    def _line(self, phase, epoch, m):
        speed = f'{m["time/samples_per_s"]:.0f} samples/s' if 'time/samples_per_s' in m else 'L-BFGS done'
        self.monitor.console(f'{phase:5s} epoch {epoch:>5}/{self.epochs} | train {m["loss/train_prediction"]:.4g} '
                             f'val {m["loss/val_prediction"]:.4g} | best {self.best[0]:.4g}@step {self.best[1]} | '
                             f'{speed} | monitor {m["time/monitor_overhead_frac"]:.0%}')

    # -- main
    def train(self, resume=None):
        """Returns 'completed' or 'stopped'. Raises TrainingFailure on non-finite values."""
        torch.use_deterministic_algorithms(True)
        self.t_start, self.monitor_s = time.perf_counter(), 0.0
        seed = self.cfg['seed']
        gen = torch.Generator().manual_seed(seed + SHUFFLE_OFFSET)
        if resume is None:
            model = self._new_model(seed)
            opt = self._adam(model)
            start, phase, self.best, self.elapsed_offset = 0, 'adam', (math.inf, None), 0.0
            self.wstate, self.last_ckpt = {'above_best': 0, 'since_best': 0}, None
        else:
            model = self._new_model()
            model.load_state_dict(resume['model_state_dict'])
            opt = self._adam(model)
            opt.load_state_dict(resume['optimizer_state_dict'])
            gen.set_state(resume['data_generator_state'])
            start, phase = resume['completed_epoch'], resume['optimizer_phase']
            self.best = (resume['best_validation_loss'], resume['best_validation_step'])
            self.elapsed_offset, self.wstate = resume['elapsed_s'], dict(resume['warning_state'])
            self.last_ckpt = resume['kind']
            self.monitor.event('info', f'resumed from {resume["kind"]} at epoch {start} (phase {phase})', start)
        self.last_eval_epoch, self.last_eval_elapsed, self.last_eval_monitor_s = start, self.elapsed_offset, 0.0
        self.last_step = start
        after_adam = 'lbfgs_pending' if self.lbfgs else 'done'
        lr = learning_rate(self.mcfg['adam'], max(start, 1))

        if phase == 'adam':
            self._status(state='running', phase='adam', epoch=start)
            model.train()
            for epoch in range(start + 1, self.epochs + 1):
                lr = learning_rate(self.mcfg['adam'], epoch)
                for group in opt.param_groups:
                    group['lr'] = lr
                perm = torch.randperm(self.n_train, generator=gen).to(self.device)
                accumulated = 0.0
                for b in range(0, self.n_train, self.batch_size):
                    idx = perm[b:b + self.batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = objective(self.task, model, model(self.xtr[idx]), self.ytr[idx], self.alpha)
                    loss.backward()
                    opt.step()
                    accumulated += float(loss.detach()) * len(idx)
                epoch_objective = accumulated / self.n_train
                if self.fault_hook:
                    self.fault_hook(model, epoch, self)
                self._check_finite(model, epoch, 'adam', epoch_objective)
                stopping = self.stop.poll()
                last = epoch == self.epochs
                if epoch == 1 or epoch % self.eval_every == 0 or last or stopping:
                    m = self._evaluate(model, epoch, 'adam', epoch, epoch_objective, lr)
                    self._maybe_best(model, opt, gen, epoch, 'adam', m['loss/val_prediction'])
                    self._line('adam', epoch, m)
                if epoch % self.ckpt_every == 0 or last or stopping:
                    self._save('latest', model, opt, gen, epoch, after_adam if last else 'adam')
                    self.last_ckpt = 'latest'
                if stopping and not last:
                    self.monitor.state(epoch, 'stopping', 'adam')
                    self.run.update_status(state='stopping', phase='adam')
                    self._status(state='stopped', phase='adam', epoch=epoch, stop_reason=self.stop.reason)
                    self.monitor.event('info', f'stopped safely after epoch {epoch} ({self.stop.reason}); '
                                               f'resume with: resume {self.run.dir}', epoch)
                    self.monitor.close()
                    return 'stopped'
                if epoch % self.eval_every == 0:
                    self._status(state='running', phase='adam', epoch=epoch)
            phase = after_adam

        if phase == 'lbfgs_pending':
            if resume is None or resume['kind'] != 'pre_lbfgs':
                self._save('pre_lbfgs', model, opt, gen, self.epochs, 'lbfgs_pending')
            self.last_ckpt = 'pre_lbfgs'
            if self.stop.poll():
                self._status(state='stopped', phase='lbfgs_pending', epoch=self.epochs, stop_reason=self.stop.reason)
                self.monitor.event('info', 'stopped before L-BFGS; resume restarts L-BFGS from pre_lbfgs', self.epochs)
                self.monitor.close()
                return 'stopped'
            self._status(state='running', phase='lbfgs', epoch=self.epochs)
            lb_cfg = self.lbfgs
            self.monitor.event('info', f'L-BFGS started (max_iter={lb_cfg["max_iter"]}); it runs to completion and '
                                       'is not interrupted mid-call', self.epochs)
            lbfgs = torch.optim.LBFGS(model.parameters(), lr=lb_cfg.get('lr', 1.0), max_iter=lb_cfg['max_iter'],
                                      max_eval=lb_cfg['max_fun'], tolerance_grad=lb_cfg['tol'],
                                      tolerance_change=lb_cfg.get('tolerance_change', 1e-9),
                                      history_size=lb_cfg.get('history_size', 10), line_search_fn='strong_wolfe')

            def closure():
                lbfgs.zero_grad(set_to_none=True)
                loss = objective(self.task, model, model(self.xtr), self.ytr, self.alpha)  # full batch
                loss.backward()
                return loss
            t = time.perf_counter()
            model.train()
            lbfgs.step(closure)
            lbfgs_s = time.perf_counter() - t
            with torch.no_grad():
                final_obj = float(objective(self.task, model, model(self.xtr), self.ytr, self.alpha))
            st = lbfgs.state[next(iter(model.parameters()))]
            self._check_finite(model, self.epochs + 1, 'lbfgs', final_obj)
            step = self.epochs + int(st.get('n_iter', 0))
            m = self._evaluate(model, self.epochs, 'lbfgs', step,
                               extra={'optimization/lbfgs_iterations': float(st.get('n_iter', 0)),
                                      'optimization/lbfgs_function_evals': float(st.get('func_evals', 0)),
                                      'time/lbfgs_s': lbfgs_s})
            self._maybe_best(model, None, gen, step, 'lbfgs', m['loss/val_prediction'])
            self._line('lbfgs', self.epochs, m)
            if self.stop.requested:
                self.monitor.event('info', 'a stop was requested during L-BFGS; the call was completed first', step)
            opt = None  # the Adam state no longer describes the weights
            phase = 'done'

        self._save('final', model, opt, gen, self.epochs, 'done')
        self.last_ckpt = 'final'
        out_va = self.predict(model, self.xva)
        n_rows = self.adapter.export(out_va, self.data.splits['val'], self.prep, self.run.dir, self.validated_path)
        self._status(state='completed', phase='done', epoch=self.epochs,
                     final_validation_loss=self.adapter.selection_loss(out_va, self.yva_np), exported_rows=n_rows)
        self.monitor.event('info', 'completed; final checkpoint saved (best.pt is for inspection only)', self.epochs)
        self.monitor.close()
        return 'completed'
