"""Read-only lookup-hardness analysis of the stored train/val data and the existing request sets.

Usage (repository root, repository .venv; reads local files only, no simulation or training):
  .venv/Scripts/python -I benchmark/analysis/2026-12-02-request-hardness/hardness.py . <frontier-run report.json>

Inputs (train/val copies only; the script stops if it meets a test row):
  data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/regressor.jsonl        (local only)
  data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/ml/classifier.jsonl (local only)
  code/inverse_design/specs/development.json, benchmark/requests/frontier.json
  the circuit_design_workflow frontier run report.json (SPICE-verified system candidates; local only)

Acceptable stored variant: regression-eligible, AC rule rev1 acceptable, and inside the effective design box.
Area proxy without the fixed devices (2026-12-02):
  A = 8 W1(L1+0.6) + 4 W2(L2+0.6) + 4 W3(L3+0.6) + 500 (C0+C1) + R0 * 0.69^2 / 300   [um2]
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

CS, RUN = Path(sys.argv[1]), Path(sys.argv[2])
REG = CS / "data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval/ml/regressor.jsonl"
ACQ = CS / "data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1_trainval/ml/classifier.jsonl"
SPECS = {"development": CS / "code/inverse_design/specs/development.json",
         "frontier": CS / "benchmark/requests/frontier.json"}
# Effective box of code/inverse_design/configs/design_test_v1.json (training box with R0 >= 1 kohm).
BOUNDS = {"W1_um": (0.42, 8), "L1_um": (0.18, 8), "W2_um": (0.42, 8), "L2_um": (0.18, 8),
          "W3_um": (0.42, 8), "L3_um": (0.18, 8), "Ibias_uA": (1.5, 6), "C0_pF": (2.5, 10),
          "C1_pF": (1.5, 6), "R0_ohm": (1000, 46711)}
FEAT = list(BOUNDS)
PM_CAP = 75.0

for path in (REG, ACQ, *SPECS.values(), RUN):
    print(f"input {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}  {path.name}")

def area(x):
    return (8*x["W1_um"]*(x["L1_um"]+0.6) + 4*x["W2_um"]*(x["L2_um"]+0.6) + 4*x["W3_um"]*(x["L3_um"]+0.6)
            + 500*(x["C0_pF"]+x["C1_pF"]) + x["R0_ohm"]*0.69**2/300)

def in_box(x):
    return all(lo*(1-1e-9) <= x[f] <= hi*(1+1e-9) for f, (lo, hi) in BOUNDS.items())

ac = {}
for line in open(ACQ, encoding="utf-8"):
    r = json.loads(line)
    assert r["split"] in ("train", "val"), "test row found"
    ac[r["sample_id"]] = r["ac_acceptable"]
rows, outside = [], 0
for line in open(REG, encoding="utf-8"):
    r = json.loads(line)
    assert r["split"] in ("train", "val"), "test row found"
    if not r["validation"]["regressor_eligible"] or ac.get(r["sample_id"]) != 1:
        continue
    if not in_box(r["inputs"]):
        outside += 1
        continue
    o, x = r["outputs"], r["inputs"]
    rows.append((r["split"], o["gain_db"], o["ugbw_hz"], o["phase_margin_deg"], o["power_w"]*1e6, area(x),
                 *[x[f] for f in FEAT]))
split = np.array([r[0] for r in rows]); M = np.array([r[1:] for r in rows], float)
G, U, PM, P, A = M[:, 0], M[:, 1], M[:, 2], M[:, 3], M[:, 4]; X = M[:, 5:]
tr = split == "train"; everything = np.ones_like(tr)
print(f"\nacceptable variants inside the box: train {tr.sum()}, val {(~tr).sum()} "
      f"({outside} acceptable variants outside the box left out)")
for name, v in (("gain dB", G), ("UGBW MHz", U/1e6), ("PM deg", PM), ("power uW", P), ("area um2", A)):
    q = np.percentile(v, [0, 1, 50, 99, 100])
    print(f"  {name:9s} min {q[0]:9.3f}  p1 {q[1]:9.3f}  p50 {q[2]:9.3f}  p99 {q[3]:9.3f}  max {q[4]:9.3f}")
ib = X[:, 6]; a, b = np.polyfit(ib[tr], P[tr], 1); res = P[tr] - (a*ib[tr] + b)
floor = a*1.5 + b
print(f"power = {a:.4f} uW/uA * Ibias + {b:.4f} uW (train, R2 {1-res.var()/P[tr].var():.6f}); "
      f"floor at 1.5 uA = {floor:.2f} uW")
cap = 500*(X[:, 7] + X[:, 8])
print(f"area share of C0+C1: median {np.median(cap/A)*100:.1f}% "
      f"(transistors median {np.median(A - cap - X[:, 9]*0.69**2/300):.0f} um2, capacitors {np.median(cap):.0f} um2)")

# Lookup hardness eps(q): the smallest common relative relaxation of linear gain, UGBW, power and area at which
# a stored variant meets q; PM is a hard constraint at min(PM_q, 75). eps <= 0: a stored variant meets q.
def eps(g, u, pm, p, a_, mask):
    ok = mask & (PM >= min(pm, PM_CAP))
    short = np.maximum.reduce([10**((g - G)/20) - 1, u/U - 1, P/p - 1, A/a_ - 1])
    return np.where(ok, short, np.inf).min()

def meeting(q, mask):
    return int((mask & (G >= q["min_gain_db"]) & (U >= q["min_ugbw_hz"]) & (PM >= q["min_phase_margin_deg"])
                & (P <= q["max_power_w"]*1e6)).sum())

pct = lambda v: " / ".join(f"{x*100:.1f}%" for x in np.percentile(v, [10, 50, 90]))
print("\nlookup baseline (no area specification in these sets; eps against train, p10 / median / p90)")
for name, path in SPECS.items():
    reqs = json.load(open(path, encoding="utf-8"))["requests"]
    ct = np.array([meeting(q, tr) for q in reqs]); cv = np.array([meeting(q, everything) for q in reqs])
    e = np.array([eps(q["min_gain_db"], q["min_ugbw_hz"], q["min_phase_margin_deg"], q["max_power_w"]*1e6,
                      np.inf, tr) for q in reqs])
    print(f"  {name:11s}: train lookup solves {np.sum(ct > 0)}/{len(reqs)} (median {np.median(ct):.0f} matching); "
          f"train+val {np.sum(cv > 0)}/{len(reqs)}; eps {pct(e)}")
    if "simulated_designs_meeting" in reqs[0]:
        rec = np.array([q["simulated_designs_meeting"] for q in reqs])
        print(f"    cross-check with the file's simulated_designs_meeting: equal for {np.sum(rec == cv)}/{len(reqs)}")

# 5-objective front of train+val: maximise gain, UGBW, min(PM, 75); minimise power and area.
Y = np.column_stack([G, U, np.minimum(PM, PM_CAP), -P, -A])
def front(Y):
    order = np.lexsort(tuple(-Y[:, k] for k in reversed(range(Y.shape[1]))))   # descending lexicographic
    keep = []
    for i in order:
        if keep:
            K = Y[keep]
            if np.any(np.all(K >= Y[i], axis=1) & np.any(K > Y[i], axis=1)):
                continue
        keep.append(i)
    return np.array(keep)
F = front(Y)
lo = np.array([BOUNDS[f][0] for f in FEAT]); hi = np.array([BOUNDS[f][1] for f in FEAT])
def at_bound(Xs, tol=0.01):   # within 1% of the log range of a bound
    z = (np.log(Xs) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (z <= tol) | (z >= 1 - tol)
print(f"\n5-objective front of train+val: {len(F)} variants; with an input at a bound {at_bound(X[F]).any(1).mean()*100:.1f}% "
      f"(all acceptable {at_bound(X).any(1).mean()*100:.1f}%); at the Ibias floor {np.mean(P[F] <= 1.01*floor)*100:.1f}%")
Fv = np.array([i for i in F if not tr[i]])
Ev = np.array([eps(G[i], U[i], PM[i], P[i], A[i], tr) for i in Fv])
print(f"  the {len(Fv)} val variants on this front, eps against train: {pct(Ev)}")

run = json.load(open(RUN, encoding="utf-8"))
cand = [(r, c) for r in run["per_request"] for c in r["candidates"] if c.get("outcome") == "pass"]
C = np.array([[c["actual"]["gain_db"], c["actual"]["ugbw_hz"], c["actual"]["phase_margin_deg"],
               c["actual"]["power_w"]*1e6, area(c["inputs"])] + [c["inputs"][f] for f in FEAT] for _, c in cand])
YC = np.column_stack([C[:, 0], C[:, 1], np.minimum(C[:, 2], PM_CAP), -C[:, 3], -C[:, 4]])
dominated = np.array([np.any(np.all(Y >= y, axis=1)) for y in YC])
print(f"\nsystem's SPICE-passing frontier-run candidates: {len(C)}; all inside the box: {all(in_box(c['inputs']) for _, c in cand)}; "
      f"not weakly dominated by a stored train+val variant: {np.sum(~dominated)}")
E = np.array([eps(*c[:5], everything) for c in C])
print(f"  eps against train+val: {pct(E)}")
cb = at_bound(C[:, 5:])
print(f"  with an input at a bound: {cb.any(1).mean()*100:.0f}%; " +
      ", ".join(f"{f.split('_')[0]} {cb[:, i].mean()*100:.0f}%" for i, f in enumerate(FEAT) if cb[:, i].mean() >= 0.05))
ratio = np.array([[c["actual"]["ugbw_hz"]/r["specs"]["min_ugbw_hz"], c["actual"]["power_w"]/r["specs"]["max_power_w"],
                   c["actual"]["gain_db"] - r["specs"]["min_gain_db"]] for r, c in cand])
print(f"  against their own request (medians): UGBW x{np.median(ratio[:, 0]):.2f}, power x{np.median(ratio[:, 1]):.2f}, "
      f"gain +{np.median(ratio[:, 2]):.1f} dB")
