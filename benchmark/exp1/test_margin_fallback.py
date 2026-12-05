"""Check the system runner's round loop and its zero-margin fallback (--margin-fallback zero, amendment of
2026-12-03) with fake proposals, a fake evaluator and no models: no simulation, no training, no request file read.

  .venv/Scripts/python -I benchmark/exp1/test_margin_fallback.py
"""
import contextlib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import system_runner as sr  # noqa: E402
import inverse_design.models as models  # noqa: E402
import inverse_design.optimizer as optimizer  # noqa: E402
from inverse_design.common import FEATURES, Margins  # noqa: E402

REPEAT, INDEX = 1, 0


def run(task, scripted, passing, fallback, budget=300):
    """scripted[round] -> candidate ids proposed that round (none otherwise); an id passes if it is in `passing`.
    Returns (rounds proposed with their margins, evaluated (round, id), the summary's extra fields)."""
    proposed, evaluated, out = [], [], {}

    class FakeEvaluator:
        def __init__(self, run_dir, specs, task, budget):
            self.budget, self.used, self.seen, self.first_success_runs = budget, 0, set(), None

        def exhausted(self):
            return self.used >= self.budget

        def evaluate(self, designs, meta=None):
            vid = f"v{int(designs[0][0])}"
            self.used += 1
            self.seen.add(vid)
            evaluated.append((meta["round"], vid))
            if vid in passing and self.first_success_runs is None:
                self.first_success_runs = self.used

        def finish(self, extra):
            out.update(extra)
            return {**extra, "solved": self.first_success_runs is not None,
                    "first_success_runs": self.first_success_runs, "runs_total": self.used, "wall_seconds": 0.0}

    def fake_propose(chain, space, specs, *, settings, margins, anchors, seeds, seed, limit):
        r = (seed - 7 - INDEX - 10007 * REPEAT) // 101
        assert seed == 7 + INDEX + 10007 * REPEAT + 101 * r, "seed formula changed"
        proposed.append((r, "zero" if margins == Margins() else "calibrated"))
        ids = scripted.get(r, [])
        cands = [{"inputs": dict(zip(FEATURES, (float(i[1:]),) + (1.0,) * 9)), "variant_id": i, "p_op": 1.0,
                  "p_ac": 1.0, "predicted": {}} for i in ids]
        return cands, {"robust_specs": {}}

    class FakeSpace:
        def contains(self, d):
            return True

    patches = [(sr, "Evaluator", FakeEvaluator), (sr, "load_request_file", lambda path, sha: {"req": (None, None)}),
               (sr, "train_anchors", lambda cfg: []), (sr, "sha256", lambda path: "x"),
               (models, "load_chain", lambda cfg, root: None), (optimizer, "propose", fake_propose),
               (optimizer.DesignSpace, "from_config", staticmethod(lambda cfg: FakeSpace()))]
    saved = [(obj, name, vars(obj)[name]) for obj, name, _ in patches]     # raw attributes (classmethod kept)
    argv = sys.argv
    try:
        for obj, name, new in patches:
            setattr(obj, name, new)
        sys.argv = ["system_runner.py", "--requests", "x.json", "--request-id", "req", "--task", task,
                    "--repeat", str(REPEAT), "--budget", str(budget), "--out", "unused"]
        sys.argv += ["--margin-fallback", "zero"] if fallback else []
        with contextlib.redirect_stdout(io.StringIO()):
            sr.main()
    finally:
        sys.argv = argv
        for obj, name, old in saved:
            setattr(obj, name, old)
    return proposed, evaluated, out


def main():
    calibrated = [(r, "calibrated") for r in range(6)]
    # 1. default (v1 + retries): six empty rounds end the run, calibrated margins throughout, summary form unchanged
    p, e, out = run("T1", {}, set(), fallback=False)
    assert p == calibrated and e == [] and out["stop"] == "no_new_candidates" and "margin_fallback" not in out, p
    # 2. fallback: six empty calibrated rounds, then six empty zero-margin rounds (6-11), then the run ends
    p, e, out = run("T1", {}, set(), fallback=True)
    assert p == calibrated + [(r, "zero") for r in range(6, 12)] and e == [], p
    assert out["stop"] == "no_new_candidates" and out["margin_fallback"] == {"margins": "zero", "from_round": 6}
    # 3. fallback finds a candidate at round 8 that fails, a pass at round 9: T1 stops there (sequential policy)
    p, e, out = run("T1", {8: ["v1"], 9: ["v2", "v3"]}, {"v2"}, fallback=True)
    assert p == calibrated + [(6, "zero"), (7, "zero"), (8, "zero"), (9, "zero")], p
    assert e == [(8, "v1"), (9, "v2")] and out["stop"] == "solved", (e, out)
    # 4. a solved job never reaches the fallback (v1's 51 solved T1 jobs are unchanged)
    p, e, out = run("T1", {0: ["v1", "v2"]}, {"v2"}, fallback=True)
    assert p == [(0, "calibrated")] and e == [(0, "v1"), (0, "v2")] and out["margin_fallback"]["from_round"] is None
    # 5. candidates at round 2 that all fail, then empty rounds: six in a row after round 2 trigger the fallback
    p, e, out = run("T1", {2: ["v1"]}, set(), fallback=True)
    assert p == [(r, "calibrated") for r in range(9)] + [(r, "zero") for r in range(9, 15)], p
    assert e == [(2, "v1")] and out["margin_fallback"]["from_round"] == 9
    # 6. the budget ends a fallback run: a T2 job with budget 3 stops after its third evaluation
    p, e, out = run("T2", {6: ["v1", "v2", "v3", "v4"]}, {"v1"}, fallback=True, budget=3)
    assert e == [(6, "v1"), (6, "v2"), (6, "v3")] and out["stop"] == "budget", (e, out)
    print("6/6 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
