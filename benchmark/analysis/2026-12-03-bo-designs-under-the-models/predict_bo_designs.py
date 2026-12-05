"""Read-only: what the system's frozen models predict for BO's SPICE-passing T1 designs on the two requests the
system declined (hard-t40-05 and hard-t40-07), and whether the system's optimizer would accept each design if the
calibrated safety margins were scaled by s (1 = v1, 0 = no margin). Also each design's distance to the nearest
training design, in the optimizer's [0, 1] design coordinates (the trust penalty starts at 0.40).

No simulation and no training; model inference only. The test split is not read: the training designs are the
TRAIN rows of the train/val tables (system_runner.train_anchors).

  .venv/Scripts/python -I benchmark/analysis/2026-12-03-bo-designs-under-the-models/predict_bo_designs.py .
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "code" / "inverse_design"))
sys.path.insert(0, str(root / "benchmark"))
sys.path.insert(0, str(root / "benchmark" / "exp1"))
from harness.core import load_request_file  # noqa: E402
from inverse_design.common import FEATURES, Margins, area_um2  # noqa: E402
from inverse_design.models import load_chain  # noqa: E402
from inverse_design.optimizer import DesignSpace, nearest_anchor_distance  # noqa: E402
from system_runner import train_anchors  # noqa: E402

REQUESTS = ("hard-t40-05", "hard-t40-07")
SCALES = (1.0, 0.75, 0.5, 0.25, 0.0)
CONFIG = root / "code/inverse_design/configs/design_test_v1.json"
HARD = root / "benchmark/requests/hard_v1.json"


def sha12(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def first_pass(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e["outcome"] == "pass":
                return e
    raise SystemExit(f"no passing design in {path}")


torch.set_num_threads(1)
cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
o = cfg["optimizer"]
chain = load_chain(cfg["models"], root)
space = DesignSpace.from_config(cfg["design_space"])
base = Margins(**{k: float(cfg["margins"][k]) for k in ("gain_db", "ugbw_rel", "phase_margin_deg", "power_rel")})
requests = load_request_file(HARD, None)
trusted = space.encode(torch.tensor([d for d in train_anchors(cfg) if space.contains(d)], dtype=torch.float64))
print(f"inputs: {CONFIG.relative_to(root).as_posix()} {sha12(CONFIG)}, {HARD.relative_to(root).as_posix()} {sha12(HARD)}")
print(f"training designs in the box: {len(trusted)}; calibrated margins (scale 1): "
      + ", ".join(f"{k} {v:.4g}" for k, v in base.__dict__.items()))


def scaled(s):
    return Margins(gain_db=base.gain_db * s, ugbw_rel=base.ugbw_rel * s,
                   phase_margin_deg=base.phase_margin_deg * s, power_rel=base.power_rel * s)


def slack(v, specs):
    return (v["gain_db"] - specs.min_gain_db, (v["ugbw_hz"] / specs.min_ugbw_hz - 1) * 100,
            v["phase_margin_deg"] - specs.min_phase_margin_deg, (1 - v["power_w"] / specs.max_power_w) * 100)


for rid in REQUESTS:
    _, specs = requests[rid]
    jobs = [(m, r) for m in ("bo_init", "bo_cold") for r in range(3)]
    files = [root / f"runs/benchmark/exp1_v1/{m}/T1/{rid}/r{r}/evals.jsonl" for m, r in jobs]
    evals = [first_pass(f) for f in files]
    designs = [tuple(e["design"]) for e in evals]
    preds = chain.predict(designs)
    dist = nearest_anchor_distance(space.encode(torch.tensor(designs, dtype=torch.float64)), trusted).tolist()
    print(f"\n{rid}: gain >= {specs.min_gain_db:.2f} dB, UGBW >= {specs.min_ugbw_hz / 1e6:.3f} MHz, PM >= "
          f"{specs.min_phase_margin_deg:.1f} deg, power <= {specs.max_power_w * 1e6:.2f} uW, area <= "
          f"{specs.max_area_um2:.0f} um2")
    print("  BO job (first passing design) | p_op p_ac | slack predicted: gain dB, UGBW %, PM deg, power % | "
          "slack in ngspice | C0 pF, C1 pF, Ibias uA | distance | accepted at margin scale " + " ".join(f"{s:g}" for s in SCALES))
    counts = dict.fromkeys(SCALES, 0)
    for (m, r), f, d, p, e, dd in zip(jobs, files, designs, preds, evals, dist):
        y = p["performance"]
        gates = p["p_op"] >= o["min_op_probability"] and p["p_ac"] is not None and p["p_ac"] >= o["min_ac_probability"]
        if y is None:
            print(f"  {m} r{r} (evals {sha12(f)}): a gate rejects it, p_op {p['p_op']:.2f}")
            continue
        y = {**y, "area_um2": area_um2(d)}
        marks = []
        for s in SCALES:
            ok = gates and specs.tightened(scaled(s)).meets(y) and specs.meets(y)
            counts[s] += ok
            marks.append("Y" if ok else ".")
        pac = "-" if p["p_ac"] is None else f"{p['p_ac']:.2f}"
        print(f"  {m} r{r} at run {e['runs_after']:3d} (evals {sha12(f)}) | {p['p_op']:.2f} {pac} | "
              + ", ".join(f"{v:+.2f}" for v in slack(y, specs)) + " | "
              + ", ".join(f"{v:+.2f}" for v in slack(e["metrics"], specs)) + " | "
              + ", ".join(f"{d[FEATURES.index(k)]:g}" for k in ("C0_pF", "C1_pF", "Ibias_uA"))
              + f" | {dd:.2f} | " + " ".join(marks))
    print("  accepted, of 6: " + ", ".join(f"scale {s:g}: {counts[s]}" for s in SCALES))
