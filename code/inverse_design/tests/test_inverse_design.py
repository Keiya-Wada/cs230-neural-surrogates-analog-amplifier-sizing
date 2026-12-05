"""Unit tests for code/inverse_design. Synthetic models only: no data, no ngspice, no training.

  PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python -m unittest discover -s code/inverse_design/tests -v
"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inverse_design.common import FEATURES, Margins, Specs, area_um2, identity, load_requests, snap_value  # noqa: E402
from inverse_design.models import MLP, IntegrityError, SerialChain, load_ensemble  # noqa: E402
from inverse_design.optimizer import (DesignSpace, InverseDesigner, DesignGoal, OptimizerSettings, area_torch,  # noqa: E402
                                      propose)
from inverse_design import verify  # noqa: E402

TARGETS = [{"key": "gain_db", "log10": False, "scale": 1.0}, {"key": "ugbw_hz", "log10": True, "scale": 1.0},
           {"key": "phase_margin_deg", "log10": False, "scale": 1.0}, {"key": "power_w", "log10": True, "scale": 1e6}]
BOUNDS = {"W1_um": (0.42, 8.0, 0.005), "L1_um": (0.18, 8.0, 0.005), "W2_um": (0.42, 8.0, 0.005),
          "L2_um": (0.18, 8.0, 0.005), "W3_um": (0.42, 8.0, 0.005), "L3_um": (0.18, 8.0, 0.005),
          "Ibias_uA": (1.5, 6.0, 0.001), "C0_pF": (2.5, 10.0, 0.001), "C1_pF": (1.5, 6.0, 0.001),
          "R0_ohm": (1000.0, 46711.0, 1.0)}
X = np.array([[4.18, 4.26, 1.825, 7.955, 2.24, 3.825, 2.514, 5.0, 3.0, 10000.0],
              [0.5, 0.2, 7.0, 0.3, 1.1, 6.0, 5.5, 2.6, 5.8, 1400.0]])


def space():
    return DesignSpace.from_config({"bounds": {k: {"low": lo, "high": hi, "grid": g} for k, (lo, hi, g) in BOUNDS.items()}})


def write_ensemble(path, task, n_in, *, seed=0, bias=None):
    """A `ctorch final`-format ensemble with random weights (or constant outputs when `bias` is given)."""
    g = torch.Generator().manual_seed(seed)
    n_out = 4 if task == "regressor" else 1
    states = []
    for _ in range(2):
        m = MLP(n_in, [8], n_out, "tanh").double()
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(0.5 * torch.randn(p.shape, generator=g, dtype=torch.float64))
            if bias is not None:
                m.linears[-1].weight.zero_()
                m.linears[-1].bias.copy_(torch.tensor(bias, dtype=torch.float64))
        states.append(m.state_dict())
    features = list(FEATURES[:n_in])
    prep = {"task": task, "x_mean": [0.5] * n_in, "x_scale": [0.3] * n_in, "sha256": "synthetic"}
    if task == "regressor":
        prep.update(y_mean=[110.0, 6.0, 50.0, 2.0], y_scale=[10.0, 0.3, 30.0, 0.15])
    torch.save({"task": task, "features": features, "targets": TARGETS if task == "regressor" else [],
                "threshold": 0.5, "preprocessing": prep, "member_state_dicts": states, "member_run_ids": ["a", "b"],
                "model": {"hidden": [8], "activation": "tanh", "alpha": 1e-4, "dtype": "float64"}}, path)


def reference(path, x):
    """Independent numpy implementation of circuit_torch's Preprocessor + Ensemble, in SI units."""
    blob = torch.load(path, weights_only=True)
    prep = blob["preprocessing"]
    z = (np.log10(np.asarray(x, float)) - np.asarray(prep["x_mean"])) / np.asarray(prep["x_scale"])
    outs = []
    for s in blob["member_state_dicts"]:
        h = np.tanh(z @ s["linears.0.weight"].numpy().T + s["linears.0.bias"].numpy())
        h = h @ s["linears.1.weight"].numpy().T + s["linears.1.bias"].numpy()
        outs.append(1 / (1 + np.exp(-h[:, 0])) if blob["task"] == "classifier" else h)
    out = np.mean(outs, axis=0)
    if blob["task"] == "classifier":
        return out
    y = out * np.asarray(prep["y_scale"]) + np.asarray(prep["y_mean"])
    for i, t in enumerate(TARGETS):
        if t["log10"]:
            y[:, i] = 10 ** y[:, i]
        y[:, i] /= t["scale"]
    return y


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_inference_matches_reference_preprocessing(self):
        for task, n_in in (("classifier", 7), ("classifier", 10), ("regressor", 10)):
            path = self.dir / f"{task}{n_in}.pt"
            write_ensemble(path, task, n_in, seed=n_in)
            ens = load_ensemble(path, task, n_in)
            got = ens.predict_raw(X[:, :n_in].tolist()).detach().numpy()
            np.testing.assert_allclose(got, reference(path, X[:, :n_in]), rtol=1e-12)

    def test_integrity_errors(self):
        path = self.dir / "c.pt"
        write_ensemble(path, "classifier", 10)
        with self.assertRaises(IntegrityError):
            load_ensemble(path, "classifier", 10, expected_sha256="0" * 64)
        with self.assertRaises(IntegrityError):
            load_ensemble(path, "classifier", 7)                       # 10 features, not 7
        with self.assertRaises(IntegrityError):
            load_ensemble(path, "regressor", 10)
        with self.assertRaises(TypeError):
            load_ensemble(path, "classifier", 10).predict_raw(torch.tensor(X, dtype=torch.float32))

    def chain(self, op_bias=8.0, ac_bias=8.0):
        paths = {}
        for name, task, n_in, bias in (("op", "classifier", 7, [op_bias]), ("ac", "classifier", 10, [ac_bias]),
                                       ("reg", "regressor", 10, None)):
            paths[name] = self.dir / f"{name}.pt"
            write_ensemble(paths[name], task, n_in, seed=3, bias=bias)
        return SerialChain(load_ensemble(paths["op"], "classifier", 7), load_ensemble(paths["ac"], "classifier", 10),
                           load_ensemble(paths["reg"], "regressor", 10), op_threshold=0.5, ac_threshold=0.5)

    def test_strict_serial_gating_and_gradients(self):
        x = torch.tensor(X, requires_grad=True)
        p, pc, ok, y = self.chain().stages(x)
        self.assertTrue(bool(ok.all()))
        (p.sum() + pc.sum() + y[:, 0].sum()).backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()) and bool((x.grad.abs().sum(1) > 0).all()))
        closed = self.chain(op_bias=-8.0)                              # OP gate rejects every row
        p, pc, ok, y = closed.stages(torch.tensor(X))
        self.assertFalse(bool(ok.any()))
        self.assertTrue(bool(torch.isnan(pc).all()) and bool(torch.isnan(y).all()))
        self.assertTrue(all(r["p_ac"] is None and r["performance"] is None for r in closed.predict(X.tolist())))
        ac_closed = self.chain(ac_bias=-8.0)                           # AC gate rejects: no regressor
        self.assertTrue(all(r["p_ac"] is not None and r["performance"] is None for r in ac_closed.predict(X.tolist())))

    def test_propose_returns_canonical_distinct_candidates(self):
        chain = self.chain()
        s = space()
        perf = chain.predict(X.tolist())[0]["performance"]
        loose = Specs(perf["gain_db"] - 40, perf["ugbw_hz"] / 50, perf["phase_margin_deg"] - 90, perf["power_w"] * 50)
        settings = OptimizerSettings(n_starts=4, warmup_steps=2, steps=5)
        cands, summary = propose(chain, s, loose, settings=settings, margins=Margins(gain_db=0.5), anchors=X.tolist(),
                                 seed=1, limit=3)
        self.assertTrue(0 < len(cands) <= 3 and summary["starts"] == 4)
        self.assertEqual(len({c["variant_id"] for c in cands}), len(cands))
        for c in cands:
            values = tuple(c["inputs"][k] for k in FEATURES)
            self.assertEqual(values, s.canonical(values))
            self.assertTrue(loose.tightened(Margins(gain_db=0.5)).meets(c["predicted"]))
        with self.assertRaises(ValueError):                             # targets looser than the gates
            propose(chain, s, loose, settings=OptimizerSettings(min_op_probability=0.4), margins=Margins(),
                    anchors=X.tolist())
        with self.assertRaises(ValueError):
            InverseDesigner(chain, s, DesignGoal(), trust_radius=0)

    def test_area_limit_and_new_objectives(self):
        chain = self.chain()
        s = space()
        perf = chain.predict(X.tolist())[0]["performance"]
        limit = 4500.0                                                  # both anchors are below it (4,280 and 4,260)
        specs = Specs(perf["gain_db"] - 40, perf["ugbw_hz"] / 50, perf["phase_margin_deg"] - 90, perf["power_w"] * 50,
                      max_area_um2=limit)
        for objective in ("feasible", "max_gain", "min_area"):
            settings = OptimizerSettings(n_starts=6, warmup_steps=2, steps=8, objective=objective)
            cands, _ = propose(chain, s, specs, settings=settings, margins=Margins(), anchors=X.tolist(), seed=2,
                               limit=6)
            self.assertTrue(cands, objective)
            for c in cands:
                self.assertLessEqual(area_um2(c["inputs"]), limit)
                self.assertEqual(c["predicted"]["area_um2"], area_um2(c["inputs"]))
                self.assertTrue(specs.meets(c["predicted"]))
        with self.assertRaises(ValueError):
            DesignGoal(max_area_um2=0.0)
        with self.assertRaises(ValueError):
            DesignGoal(objective="max_area")


class CommonTests(unittest.TestCase):
    def test_area_proxy_and_area_specs(self):
        want = (8 * 4.18 * (4.26 + 0.6) + 4 * 1.825 * (7.955 + 0.6) + 4 * 2.24 * (3.825 + 0.6) + 500 * (5.0 + 3.0)
                + 10000.0 * 0.69 ** 2 / 300)
        self.assertAlmostEqual(area_um2(dict(zip(FEATURES, X[0]))), want, places=9)
        self.assertAlmostEqual(area_um2(tuple(X[0])), want, places=9)
        self.assertAlmostEqual(float(area_torch(torch.tensor(X))[0]), want, places=9)
        s = Specs(100, 1e6, 60, 120e-6, max_area_um2=4000.0)
        y = {"gain_db": 110, "ugbw_hz": 2e6, "phase_margin_deg": 65, "power_w": 1e-4, "area_um2": 4100.0}
        self.assertFalse(s.meets(y))
        self.assertEqual(s.failed(y), ("area_um2",))
        self.assertTrue(s.meets({**y, "area_um2": 3999.0}))
        with self.assertRaises(KeyError):                               # an area limit needs the design's area
            s.meets({k: v for k, v in y.items() if k != "area_um2"})
        self.assertEqual(s.tightened(Margins(1, 0.05, 2, 0.1)).max_area_um2, 4000.0)   # exact: no margin
        self.assertEqual(s.as_dict()["max_area_um2"], 4000.0)
        self.assertNotIn("max_area_um2", Specs(100, 1e6, 60, 120e-6).as_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text('{"requests": [{"request_id": "a", "min_gain_db": 100, "min_ugbw_hz": 1e6, '
                            '"min_phase_margin_deg": 60, "max_power_w": 1.2e-4, "max_area_um2": 4000},'
                            '{"request_id": "b", "min_gain_db": 100, "min_ugbw_hz": 1e6, '
                            '"min_phase_margin_deg": 60, "max_power_w": 1.2e-4}]}', encoding="utf-8")
            self.assertEqual([r[1].max_area_um2 for r in load_requests(path)], [4000.0, None])

    def test_snapping_identity_and_specs(self):
        self.assertEqual(snap_value(0.42 + 13 * 0.005, 0.005), 0.485)
        self.assertEqual(snap_value(0.4199, 0.005, 0.42, 8.0), 0.42)
        a = tuple(X[0])
        self.assertEqual(identity(a), identity(tuple(v * (1 + 1e-13) for v in a)))
        s = Specs(100, 1e6, 60, 120e-6)
        t = s.tightened(Margins(1, 0.05, 2, 0.1))
        np.testing.assert_allclose(list(t.as_dict().values()), [101, 1.05e6, 62, 108e-6], rtol=1e-12)
        y = {"gain_db": 99, "ugbw_hz": 2e6, "phase_margin_deg": 59, "power_w": 130e-6}
        self.assertEqual(s.failed(y), ("gain_db", "phase_margin_deg", "power_w"))


class VerifyTests(unittest.TestCase):
    F = np.logspace(-1, 9, 401)

    def test_gain_margin_and_rise(self):
        s = 1j * self.F / 1e4
        for k, want in ((4.0, 20 * np.log10(2)), (16.0, -20 * np.log10(2))):   # K/(1+s)^3: GM = 20 log10(8/K)
            gm, f180 = verify.gain_margin(self.F, k / (1 + s) ** 3)
            self.assertAlmostEqual(gm, want, delta=0.05)
            self.assertAlmostEqual(f180 / (np.sqrt(3) * 1e4), 1, delta=0.01)
        self.assertEqual(verify.gain_margin(self.F, 1e3 / (1 + s)), (None, None))
        db = np.full(self.F.size, 60.0)
        db[100:110], db[200:] = 59.0, -10.0
        self.assertAlmostEqual(verify.gain_rise_before_first_crossing(10 ** (db / 20)), 1.0, places=12)

    def test_reject_reasons(self):
        P, M = verify.PASS, verify.MULTIPLE
        cases = [((P, P, 60.0, 20.0, 0.0), ()), ((P, P, 60.0, None, 0.0), ()),
                 ((P, P, 60.0, 11.9, 0.0), ("gm_below_12db",)),
                 ((P, P, -5.0, -3.0, 0.0), ("pm_below_0deg", "gm_below_12db")),
                 ((P, "near_multiple_crossing_unresolved", 60.0, 20.0, 0.0), ("near_multiple_crossing",)),
                 ((M, M, None, 5.0, 0.0), ("multiple_crossing", "gm_below_12db")),
                 (("suspect_phase_response",) * 2 + (None, None, 0.0), ("suspect_phase_response",)),
                 ((P, P, 60.0, 20.0, 2e-6), ("gain_peaking_before_crossing",)),
                 ((P, P, 60.0, 11.0, 0.3), ("gm_below_12db",)),
                 (("no_unity_crossing",) * 2 + (None, 30.0, 0.0), None)]
        for args, want in cases:
            self.assertEqual(verify.reject_reasons(*args), want, args)

    def test_first_failure_order(self):
        s = Specs(100, 1e6, 60, 120e-6)
        good = {"gain_db": 110, "ugbw_hz": 2e6, "phase_margin_deg": 65, "power_w": 1e-4}
        R = verify.Result
        cases = [(R(None), "inconclusive"), (R(False), "op_failure"), (R(True, False, False, None, 3), "multiple_crossings"),
                 (R(True, None, False, None, 0), "other_measurement_failure"), (R(True), "inconclusive"),
                 (R(True, True, False, None, 1), "other_measurement_failure"),
                 (R(True, True, True, good, 1), "inconclusive"),                     # AC label missing: fails closed
                 (R(True, True, True, good, 1, ac_acceptable=False, ac_reasons=("gm_below_12db",)), "ac_unacceptable"),
                 (R(True, True, True, {**good, "phase_margin_deg": 30}, 1, ac_acceptable=True), "specification_failure"),
                 (R(True, True, True, good, 1, ac_acceptable=True), "pass")]
        for result, want in cases:
            self.assertEqual(verify.first_failure(result, s), want, result)


if __name__ == "__main__":
    unittest.main()
