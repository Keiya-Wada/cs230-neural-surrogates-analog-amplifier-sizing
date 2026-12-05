"""Check sweep_system.run_cap, the per-cap retry rule, with fake proposals and verdicts: no models, no simulation.

  .venv/Scripts/python -I benchmark/exp2/test_run_cap.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep_system as s  # noqa: E402


def fake(proposals, passing):
    """proposals[attempt] -> candidate ids (none beyond the list); an id passes if it is in `passing`."""
    log = []

    def propose_at(attempt):
        ids = proposals[attempt] if attempt < len(proposals) else []
        return [{"variant_id": i} for i in ids], {"seed": 7 + 101 * attempt, "optimizer_s": 0.0, "optimizer": {}}

    def verify(attempt, fresh, info):
        ids = [x["variant_id"] for x in fresh]
        log.append((attempt, ids))
        return sum(i in passing for i in ids), {"dc": len(ids), "ac": len(ids)}

    return propose_at, verify, log


def main():
    # 1. a pass at attempt 0: one attempt, verifying the first 10 candidates in rank order (as v1 did)
    p, v, log = fake([list(range(15))], passing={3})
    att = s.run_cap(p, v, per_cap=10)
    assert len(att) == 1 and log == [(0, list(range(10)))], (att, log)

    # 2. nothing ever passes: the first attempt plus five retries; repeated candidates are not verified again
    p, v, log = fake([[1, 2]] * 10, passing=set())
    att = s.run_cap(p, v, per_cap=10)
    assert len(att) == 6 == s.MAX_RETRIES + 1, len(att)
    assert log[0] == (0, [1, 2]) and all(ids == [] for _, ids in log[1:]), log

    # 3. no candidate at attempts 0 and 1, a pass at attempt 2: three attempts
    p, v, log = fake([[], [], [7, 8]], passing={8})
    att = s.run_cap(p, v, per_cap=10)
    assert [x["attempt"] for x in att] == [0, 1, 2] and att[-1]["passed"] == 1, att

    # 4. retries verify only new candidates, at most per_cap per attempt
    p, v, log = fake([[1, 2, 3], [2, 3, 4, 5, 6], [2, 3, 4, 5, 6]], passing={6})
    att = s.run_cap(p, v, per_cap=2)
    assert log == [(0, [1, 2]), (1, [3, 4]), (2, [5, 6])], log

    print(f"run_cap: 4 of 4 checks passed (MAX_RETRIES = {s.MAX_RETRIES})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
