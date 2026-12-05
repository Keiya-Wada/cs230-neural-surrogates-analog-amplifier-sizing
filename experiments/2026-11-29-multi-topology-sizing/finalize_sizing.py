#!/usr/bin/env python3
"""Merge 80-pt/decade repeats into the 40-pt sweep using the pilot's rule (finalize_audit.py).

flagged  := status ok but not a single downward crossing, or PM outside [-180, 180]
usage:   finalize_sizing.py flag  run-40/results.csv flagged.csv
         finalize_sizing.py merge run-40/results.csv run-80/results.csv audited.csv
A flagged point never gets UGBW/PM. If the dense repeat finds a unique crossing, the
point is marked grid_sensitive_excluded (the measurement depends on the grid).
"""
import csv, sys


def read(p):
    with open(p) as f: return list(csv.DictReader(f))


def key(r): return r["circuit"], int(r["sizing_id"]), float(r["load_pF"])


def flagged(r):
    if r["status"] != "dc_ac_ok": return False
    if r["metric_status"] != "unique_downward_crossing": return True
    return not -180 <= float(r["phase_margin_deg"]) <= 180


def main():
    mode = sys.argv[1]
    rows = read(sys.argv[2])
    assert len(rows) == len({key(r) for r in rows})
    if mode == "flag":
        out = [dict(circuit=r["circuit"], sizing_id=r["sizing_id"], load_pF=r["load_pF"]) for r in rows if flagged(r)]
        with open(sys.argv[3], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["circuit", "sizing_id", "load_pF"]); w.writeheader(); w.writerows(out)
        print(f"{len(out)} flagged of {len(rows)}")
        return
    dense = {key(r): r for r in read(sys.argv[3])}
    n_flag = 0
    for r in rows:
        r.setdefault("raw_phase_margin_deg", "")
        r["raw_phase_margin_deg"] = r["raw_phase_margin_deg"] or r.get("phase_margin_deg", "")
        t = dense.get(key(r))
        r["dense_repeat_crossings"] = t["crossings"] if t else ""
        r["dense_repeat_status"] = t["metric_status"] if t else ""
        if flagged(r):
            n_flag += 1
            assert t is not None, f"missing dense repeat for {key(r)}"
            if r["phase_margin_deg"] and not -180 <= float(r["phase_margin_deg"]) <= 180:
                r["metric_status"] = "phase_out_of_reporting_range"
            if t["metric_status"] == "unique_downward_crossing":
                r["metric_status"] = "grid_sensitive_excluded"
            r["phase_margin_deg"] = ""; r["ugbw_Hz"] = ""
    assert n_flag == len(dense), (n_flag, len(dense))
    fields = list(rows[0])
    with open(sys.argv[4], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"merged {n_flag} dense repeats into {len(rows)} rows")


if __name__ == "__main__":
    main()
