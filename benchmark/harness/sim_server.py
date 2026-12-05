"""Simulation server: one NgspiceVerifier (code/inverse_design/inverse_design/verify.py, unchanged) per process,
driven by JSON lines on stdin/stdout. Runs in the generator environment (data/generator/.venv), which has the
generator and validator but no torch; every method of the benchmark simulates through it (harness/sim.py).

Request:  {"op": "simulate", "designs": [[10 floats on the generator grids], ...]}
Reply:    {"results": [Result as a dict, ...], "runs": {"dc": n, "ac": n}, "ngspice_seconds": s, "wall_seconds": s}
          `runs` are the ngspice runs this call started (verify.py counts attempts). A design simulated before by
          this process is served from its cache and costs nothing; a new compensation variant of a known DC design
          reuses that DC run (PROTOCOL 6.5). Each benchmark run gets its own server, so nothing is shared.
Close:    {"op": "close"}
"""
import argparse
from dataclasses import asdict
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "inverse_design"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True, help="a new directory for the raw simulations")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--config", default=str(ROOT / "code/inverse_design/configs/design_test_v1.json"))
    a = ap.parse_args()
    protocol = sys.stdout
    sys.stdout = sys.stderr                         # library output must not reach the protocol stream
    from inverse_design.verify import NgspiceVerifier

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    grids = {k: b.get("grid") for k, b in cfg["design_space"]["bounds"].items()}
    sim = NgspiceVerifier(ROOT / cfg["simulator"]["generator_config"], ROOT / cfg["simulator"]["ac_label_policy"],
                          Path(a.workdir), grids=grids, workers=a.workers)

    def send(obj):
        protocol.write(json.dumps(obj, default=str) + "\n")
        protocol.flush()

    send({"ready": True, "sim_config_id": sim.sim_config_id, "sim_config": sim.sim_config})
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
            if msg.get("op") == "close":
                send({"closed": True, "stats": sim.stats})
                return 0
            before = dict(sim.stats)
            results = sim.simulate_many(msg["designs"])
            send({"results": [asdict(r) for r in results],
                  "runs": {"dc": sim.stats["dc_runs"] - before["dc_runs"], "ac": sim.stats["ac_runs"] - before["ac_runs"]},
                  "ngspice_seconds": sim.stats["ngspice_seconds"] - before["ngspice_seconds"],
                  "wall_seconds": sim.stats["wall_seconds"] - before["wall_seconds"]})
        except Exception:                           # report, keep serving; the client decides
            send({"error": traceback.format_exc()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
