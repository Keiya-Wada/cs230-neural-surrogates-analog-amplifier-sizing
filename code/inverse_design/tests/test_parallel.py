"""Unit tests for inverse_design.parallel (plan section 8). Synthetic models only: no data, no ngspice, no training.

  PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python -m unittest discover -s code/inverse_design/tests -v
"""
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inverse_design.common import AREA_MULTIPLICITY, AREA_OVERHEAD_UM, AREA_UM2_PER_OHM, AREA_UM2_PER_PF, FEATURES, \
    Margins, Specs, area_um2  # noqa: E402
from inverse_design.models import SerialChain, load_ensemble  # noqa: E402
from inverse_design.optimizer import InverseDesigner, DesignGoal, area_torch  # noqa: E402
from inverse_design.parallel import (ParallelDesigner, ParallelSettings, ensemble_log_prob, performance_terms,  # noqa: E402
                                     predict_all, propose_parallel)
from test_inverse_design import X, space, write_ensemble  # noqa: E402

FAST = dict(n_starts=4, steps=6, grad_checkpoints=(0, 5))


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def chain(self, op_bias=None, ac_bias=None, seed=3):
        paths = {}
        for name, task, n_in, bias in (("op", "classifier", 7, op_bias), ("ac", "classifier", 10, ac_bias),
                                       ("reg", "regressor", 10, None)):
            paths[name] = self.dir / f"{name}{seed}{op_bias}{ac_bias}.pt"
            write_ensemble(paths[name], task, n_in, seed=seed, bias=None if bias is None else [bias])
        return SerialChain(load_ensemble(paths["op"], "classifier", 7), load_ensemble(paths["ac"], "classifier", 10),
                           load_ensemble(paths["reg"], "regressor", 10), op_threshold=0.5, ac_threshold=0.5)

    def loose(self, chain, area=None):
        y = predict_all(chain, torch.tensor(X))[2][0].tolist()
        return Specs(y[0] - 40, y[1] / 50, y[2] - 90, y[3] * 50, max_area_um2=area)

    def test_every_model_runs_on_every_row(self):
        chain = self.chain(op_bias=-8.0, ac_bias=-8.0)          # the serial gates reject every row
        x = torch.tensor(X)
        log_p_op, log_p_ac, y = predict_all(chain, x)
        self.assertTrue(bool(torch.isfinite(y).all()) and bool(torch.isfinite(log_p_ac).all()))
        np.testing.assert_allclose(log_p_op.exp().numpy(), chain.classify(x).numpy(), rtol=1e-12)
        _, pc, ok, y_serial = chain.stages(x)                    # the serial chain still gates (no regressor)
        self.assertFalse(bool(ok.any()))
        self.assertTrue(bool(torch.isnan(pc).all()) and bool(torch.isnan(y_serial).all()))

    def test_stable_log_probability(self):
        chain = self.chain(op_bias=-800.0)                       # sigmoid underflows to 0 in float64
        x = torch.tensor(X, requires_grad=True)
        lp = ensemble_log_prob(chain.op, x[:, :7])
        np.testing.assert_allclose(lp.detach().numpy(), [-800.0, -800.0], rtol=1e-12)
        free = self.chain(seed=5)                                # random weights: gradient reaches the inputs
        x = torch.tensor(X, requires_grad=True)
        ensemble_log_prob(free.ac, x).sum().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()) and bool((x.grad.abs().sum(1) > 0).all()))
        z = free.ac.x_transform.encode(torch.tensor(X))
        np.testing.assert_allclose(ensemble_log_prob(free.ac, torch.tensor(X)).exp().numpy(),
                                   free.ac.module(z).numpy(), rtol=1e-12)

    def test_performance_hinges(self):
        robust = Specs(100.0, 1e6, 60.0, 100e-6)
        s = ParallelSettings()
        y = torch.tensor([[110.0, 2e6, 70.0, 90e-6], [95.0, 0.5e6, 50.0, 112e-6]], dtype=torch.float64)
        t = performance_terms(y, robust, s)
        for k in t:
            self.assertEqual(float(t[k][0]), 0.0, k)             # met: exactly zero
        self.assertAlmostEqual(float(t["gain"][1]), (5 / 10) ** 2, places=12)
        self.assertAlmostEqual(float(t["ugbw"][1]), (math.log10(2) / 0.3) ** 2, places=12)
        self.assertAlmostEqual(float(t["pm"][1]), (10 / 20) ** 2, places=12)
        self.assertAlmostEqual(float(t["power"][1]), (12e-6 / 120e-6) ** 2, places=12)
        self.assertEqual(tuple(t["gain"].shape), (2,))

    def test_area_gradient_is_analytic(self):
        x = torch.tensor(X, requires_grad=True)
        area_torch(x).sum().backward()
        m1, m2, m3 = AREA_MULTIPLICITY
        o = AREA_OVERHEAD_UM
        for i, r in enumerate(X):
            want = [m1 * (r[1] + o), m1 * r[0], m2 * (r[3] + o), m2 * r[2], m3 * (r[5] + o), m3 * r[4], 0.0,
                    AREA_UM2_PER_PF, AREA_UM2_PER_PF, AREA_UM2_PER_OHM]
            np.testing.assert_allclose(x.grad[i].numpy(), want, rtol=1e-12, atol=1e-15)
        self.assertAlmostEqual(float(area_torch(torch.tensor(X))[0]), area_um2(X[0]), places=9)

    def designer(self, chain, method, gamma=2.0, area=None):
        specs = Specs(200.0, 1e9, 120.0, 1e-9, max_area_um2=area)  # unreachable: every hinge is active
        s = ParallelSettings(method=method, gamma=gamma, **FAST)
        return ParallelDesigner(chain, space(), specs, specs, s, X.tolist()), s

    def test_trust_is_detached(self):
        chain = self.chain(seed=7)
        q = space().encode(torch.tensor(X)).clone().requires_grad_(True)
        soft, s = self.designer(chain, "parallel_soft")
        t = soft.terms(q)
        self.assertFalse(t["trust"].requires_grad)
        g_soft, = torch.autograd.grad(t["total"].sum(), q)
        # reference: the same loss with T a constant tensor, built by hand from the method-B terms
        plain, _ = self.designer(chain, "parallel")
        tb = plain.terms(q)
        T = torch.exp(s.gamma * tb["log_q"]).detach()
        ref = (tb["parts"]["op"] + tb["parts"]["crossing"] + T * (tb["parts"]["performance"] + tb["parts"]["power"])
               + tb["parts"]["area_constraint"] + tb["parts"]["area"] + tb["parts"]["ood"])
        g_ref, = torch.autograd.grad(ref.sum(), q, retain_graph=True)
        np.testing.assert_allclose(g_soft.numpy(), g_ref.numpy(), rtol=1e-10, atol=1e-14)
        # not detached, the gradient would also hold L_perf * grad(T): a different vector here
        T_live = torch.exp(s.gamma * tb["log_q"])
        live = ref - T * (tb["parts"]["performance"] + tb["parts"]["power"]) \
            + T_live * (tb["parts"]["performance"] + tb["parts"]["power"])
        g_live, = torch.autograd.grad(live.sum(), q)
        self.assertGreater(float((g_live - g_soft).abs().max()), 1e-8)

    def test_gamma_zero_is_method_b(self):
        chain = self.chain(seed=7)
        q = space().encode(torch.tensor(X)).clone().requires_grad_(True)
        b, _ = self.designer(chain, "parallel")
        c0, _ = self.designer(chain, "parallel_soft", gamma=0.0)
        gb, = torch.autograd.grad(b.terms(q)["total"].sum(), q)
        gc, = torch.autograd.grad(c0.terms(q)["total"].sum(), q)
        np.testing.assert_allclose(gb.numpy(), gc.numpy(), rtol=0, atol=0)

    def test_gradient_matches_finite_differences(self):
        chain = self.chain(seed=7)
        d, s = self.designer(chain, "parallel", area=3000.0)
        q0 = space().encode(torch.tensor(X)) * 0.9 + 0.05         # interior: no clamp in decode
        q = q0.clone().requires_grad_(True)
        g, = torch.autograd.grad(d.terms(q)["total"].sum(), q)
        h = 1e-6
        for i in range(2):
            for j in range(10):
                e = torch.zeros_like(q0)
                e[i, j] = h
                fd = (d.terms(q0 + e)["total"].sum() - d.terms(q0 - e)["total"].sum()) / (2 * h)
                self.assertAlmostEqual(float(fd), float(g[i, j]), delta=1e-5 * max(1.0, abs(float(fd))))

    def test_starts_equal_the_serial_optimizer(self):
        chain = self.chain(seed=7)
        anchors = (X.tolist() * 4)[:6]
        anchors = [[v * (1 + 0.01 * k) for v in row] for k, row in enumerate(anchors)]
        d = ParallelDesigner(chain, space(), self.loose(chain), self.loose(chain),
                             ParallelSettings(n_starts=4, steps=1), anchors)
        q0 = d.initial_q(seed=11, initial_designs=anchors)
        serial = InverseDesigner(chain, space(), DesignGoal(), trusted_train_designs=anchors)
        rows = serial.optimize(n_starts=4, warmup_steps=0, steps=1, lr=1e-14, seed=11, initial_designs=anchors)
        want = sorted(space().canonical(r) for r in space().quantize(space().decode(q0)).tolist())
        self.assertEqual(sorted(tuple(r["inputs"]) for r in rows), want)

    def test_no_hidden_probability_threshold(self):
        chain = self.chain(op_bias=-8.0, ac_bias=-8.0)          # p_op = p_ac = sigmoid(-8): the gates reject all
        specs = self.loose(chain)
        s = ParallelSettings(method="parallel", **FAST)
        cands, summary = propose_parallel(chain, space(), specs, settings=s, margins=Margins(), anchors=X.tolist(),
                                          seed=1, limit=4)
        self.assertTrue(cands)
        self.assertTrue(all(c["p_op"] < 0.5 and c["p_ac"] < 0.5 for c in cands))
        self.assertEqual(summary["candidate_probabilities_below_reference"]["p_op_below_0.5"], len(cands))

    def test_candidates_are_canonical_ranked_reproducible_and_inside_area(self):
        chain = self.chain(seed=7)
        specs = self.loose(chain, area=4500.0)
        s = ParallelSettings(method="parallel_soft", n_starts=6, steps=8, grad_checkpoints=())
        runs = [propose_parallel(chain, space(), specs, settings=s, margins=Margins(gain_db=0.5), anchors=X.tolist(),
                                 seed=2, limit=6)[0] for _ in range(2)]
        self.assertEqual(runs[0], runs[1])
        cands = runs[0]
        self.assertTrue(cands)
        self.assertEqual(len({c["variant_id"] for c in cands}), len(cands))
        self.assertEqual([c["score"] for c in cands], sorted(c["score"] for c in cands))
        robust = specs.tightened(Margins(gain_db=0.5))
        for c in cands:
            values = tuple(c["inputs"][k] for k in FEATURES)
            self.assertEqual(values, space().canonical(values))
            self.assertLessEqual(area_um2(values), 4500.0)
            self.assertTrue(robust.meets(c["predicted"]))

    def test_nonfinite_row_is_isolated(self):
        chain = self.chain(seed=7)
        specs = self.loose(chain)
        s = ParallelSettings(method="parallel", n_starts=4, steps=8, grad_checkpoints=())
        anchors = [[v * (1 + 0.02 * k) for v in X[k % 2]] for k in range(4)]
        clean = ParallelDesigner(chain, space(), specs, specs, s, anchors)
        rows_clean, _ = clean.optimize(seed=3, initial_designs=anchors)
        broken = ParallelDesigner(chain, space(), specs, specs, s, anchors)
        original, calls = broken.terms, {"n": 0}

        def poisoned(q):
            t = original(q)
            calls["n"] += 1
            if calls["n"] > 5 and q.requires_grad:             # row 0 turns non-finite after a few steps
                t["total"] = torch.cat([t["total"][:1] * float("nan"), t["total"][1:]])
                t["finite"] = torch.cat([torch.zeros(1, dtype=torch.bool), t["finite"][1:]])
            return t
        broken.terms = poisoned
        rows_broken, diag = broken.optimize(seed=3, initial_designs=anchors)
        self.assertEqual(diag["nonfinite_rows"], 1)
        self.assertNotIn(0, [r["start"] for r in rows_broken])
        by_start = {r["start"]: r for r in rows_clean}
        for r in rows_broken:                                     # the other rows are unaffected, bit for bit
            self.assertEqual(r["inputs"], by_start[r["start"]]["inputs"])

    def test_weights_unchanged(self):
        chain = self.chain(seed=7)

        def digest():
            h = hashlib.sha256()
            for ens in (chain.op, chain.ac, chain.regressor):
                for p in ens.module.parameters():
                    h.update(p.detach().numpy().tobytes())
            return h.hexdigest()
        before = digest()
        propose_parallel(chain, space(), self.loose(chain), settings=ParallelSettings(**FAST), margins=Margins(),
                         anchors=X.tolist(), seed=1)
        self.assertEqual(before, digest())

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            ParallelSettings(method="serial")
        with self.assertRaises(ValueError):
            ParallelSettings(s_log10_ugbw=0.0)
        with self.assertRaises(ValueError):
            ParallelSettings(gamma=-1.0)
        self.assertEqual(ParallelSettings.from_dict({"gamma": 1.0, "unknown": 3}, method="parallel").method, "parallel")


if __name__ == "__main__":
    unittest.main()
