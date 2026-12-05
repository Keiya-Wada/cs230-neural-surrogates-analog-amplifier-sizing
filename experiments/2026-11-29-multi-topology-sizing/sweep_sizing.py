#!/usr/bin/env python3
"""Sizing sweep across the 16 AnalogGym-Opt amplifiers (PROTOCOL.md §2).

Reuses the pilot's `sweep()` measurement unchanged; only the `_vars.spice`
text differs per sizing. Bias stays at the stock I_Ib (factor 1.0).
"""
import argparse, concurrent.futures, csv, hashlib, json, math, random, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments/2026-11-27-topology-stock-pilot"))
import yaml  # noqa: E402
from run_topology_sweep import BIAS, LOAD, sweep, typical_setup  # noqa: E402

PARAM = re.compile(r"(?m)^(\.param\s+)(\S+)(\s*=\s*)(\S+)\s*$")
SEED0 = 20261129
LOADS = (10.0, 30.0, 100.0)


def quantize(value, lo, hi, step):
    value = min(max(value, lo), hi)
    return round(round((value - lo) / step) * step + lo, 10)


def sample_sizing(varstxt, cfg, rng):
    """Log-uniform 0.5x..2x of stock, clipped and snapped to the upstream range/step."""
    out = {}
    for _, name, _, val in PARAM.findall(varstxt):
        if name == "I_Ib":
            continue
        kind, dev = name.split("_", 1)
        rng_def = cfg["device"][dev]
        lo, hi = rng_def["range"][kind]
        step = rng_def.get("step", {}).get(kind, 1 if kind == "M" else 0.1)
        out[name] = quantize(float(val) * 2 ** rng.uniform(-1, 1), lo, hi, step)
        if kind == "M":
            out[name] = int(round(out[name]))
    return out


def apply_sizing(varstxt, sizing):
    def sub(m):
        return f"{m[1]}{m[2]}{m[3]}{sizing[m[2]]:.10g}" if m[2] in sizing else m[0]
    return PARAM.sub(sub, varstxt)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--upstream", type=Path, required=True)
    a.add_argument("--ngspice", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--sizings", type=int, default=64)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--points-per-decade", type=int, default=40)
    a.add_argument("--only", help="repeat only (circuit,sizing,load) keys listed in this CSV")
    c = a.parse_args()
    sim = (c.upstream / "simulation_files").resolve()
    out = c.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    only = None
    if c.only:
        with open(c.only) as f:
            only = {(r["circuit"], int(r["sizing_id"]), float(r["load_pF"])) for r in csv.DictReader(f)}
    tasks, sizings_rows, manifest = [], [], []
    for t_idx, d in enumerate(sorted(sim.glob("amp_*"))):
        cfg = yaml.safe_load((c.upstream / "circuit_configs" / f"{d.name}.yaml").read_text())
        f, = d.glob("*ACDC.cir")
        pre = typical_setup(f.read_text())
        native = float(LOAD.search(pre)[2])
        vname = re.search(r"(?im)^\.include\s+\./(.*_vars\.spice)\s*$", pre)[1]
        stock = (d / vname).read_text()
        mb = BIAS.search(stock)
        manifest.append(dict(circuit=d.name, bench_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                             vars_sha256=hashlib.sha256((d / vname).read_bytes()).hexdigest()))
        rng = random.Random(SEED0 + t_idx)
        for k in range(c.sizings + 1):
            sizing = {} if k == 0 else sample_sizing(stock, cfg, rng)
            varstxt = apply_sizing(stock, sizing) if sizing else stock
            sizings_rows.append(dict(circuit=d.name, sizing_id=k,
                                     params=json.dumps(sizing or {m[1]: float(m[3]) for m in PARAM.findall(stock) if m[1] != "I_Ib"})))
            spec = (d.name, d, f.name, pre, vname, varstxt, native, float(mb[2]), mb[3])
            for load in LOADS:
                if only is not None and (d.name, k, load) not in only:
                    continue
                stage = out / "sims" / f"{d.name}_s{k:02d}"
                tasks.append((spec, load, k, stage))

    stages = {t[3] for t in tasks}
    for s in stages:
        s.mkdir(parents=True)
        (s / "sky130_pdk").symlink_to(sim / "sky130_pdk", target_is_directory=True)

    def run(task):
        spec, load, k, stage = task
        row = sweep(spec, load, 1.0, stage, c.ngspice, c.points_per_decade)
        row["sizing_id"] = k
        return row

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c.workers) as ex:
        results = list(ex.map(run, tasks))
    fields = ["circuit", "sizing_id"] + [k for k in results[0] if k not in ("circuit", "sizing_id")]
    fields += sorted({k for r in results for k in r} - set(fields))
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)
    with (out / "sizings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sizings_rows[0])); w.writeheader(); w.writerows(sizings_rows)
    with (out / "input-manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    from collections import Counter
    print(len(results), f"{time.monotonic()-t0:.0f}s", Counter((r["status"], r["metric_status"]) for r in results))


if __name__ == "__main__":
    main()
