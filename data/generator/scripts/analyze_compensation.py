#!/usr/bin/env python3
"""Compensation-pilot report: phase-margin distribution, measurement yield, bandwidth tradeoff
and the effect of alpha = R0 * gm23. Reads a generated run directory and writes
<run>/compensation_report.md (also printed).

usage: python scripts/analyze_compensation.py data/generated/<RUN_ID>

Diagnostic flag (not a validator rule): `phase_lead` marks variants whose unwrapped
open-loop phase rises above 0 deg once |A| is 20 dB below its low-frequency value. A
stable minimum-phase amplifier stays near or below -90 deg there (a single LHP zero adds at
most +90 deg), so a phase above 0 indicates right-half-plane open-loop poles. In that case
the Bode phase margin (180 deg + phase at 0 dB) does not describe closed-loop stability.
"""
from __future__ import annotations

import json
from collections import Counter
import math
import sys
from pathlib import Path

import numpy as np

PM_BINS = [-360, -90, -60, -45, -30, 0, 30, 45, 60, 90, 180, 360]


def phase_lead(ac: dict) -> bool | None:
    if not ac.get("frequency_hz"):
        return None
    g = np.array(ac["gain_real"]) + 1j * np.array(ac["gain_imag"])
    db = 20 * np.log10(np.abs(g))
    ph = np.degrees(np.unwrap(np.angle(g)))
    band = db < db[0] - 20
    return bool(band.any() and ph[band].max() > 0.0)


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def q(xs, f) -> float:
    return float(np.quantile(np.asarray(xs, float), f))


def fmt(x, nd=1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def load(run: Path) -> list[dict]:
    norm = {}
    for line in (run / "compensation/normalized.jsonl").open(encoding="utf-8"):
        n = json.loads(line)
        norm[n["sample_id"]] = n
    rows = []
    for line in (run / "compensation/validated.jsonl").open(encoding="utf-8"):
        v = json.loads(line)
        n = norm[v["sample_id"]]
        m = v["metrics"]
        rows.append({
            "design_id": n["design_id"], "compensation_id": n["compensation_id"],
            "kind": n["sampling_metadata"]["kind"], "alpha": n["sampling_metadata"]["alpha"],
            "C0_pF": n["inputs"]["C0_pF"], "C1_pF": n["inputs"]["C1_pF"], "R0_ohm": n["inputs"]["R0_ohm"],
            "pm": m["phase_margin_deg"]["value"] if m["phase_margin_deg"]["trusted"] else None,
            "ugbw": m["ugbw_hz"]["value"] if m["ugbw_hz"]["trusted"] else None,
            "gain": m["gain_db"]["value"] if m["gain_db"]["trusted"] else None,
            "measurement_valid": v["measurement_valid"], "stability": v["stability_status"],
            "dc_reuse": n.get("dc_reuse", {}).get("max_abs_diff_v"),
            "phase_lead": phase_lead(n["ac"]),
            "pm_measured": m["phase_margin_deg"].get("measured_value_deg", m["phase_margin_deg"]["value"]),
            "policy": f"{v['policy_version']} (measurement {v.get('measurement_policy_version', v['policy_version'])})",
        })
    return rows


def report(run: Path) -> str:
    rows = load(run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    cfg, cond = manifest["compensation"], manifest["conditions"]
    out = [f"# Compensation pilot report — run `{run.name}`", ""]
    caps = {k: (c.get("scale_range"), c.get("range_pF")) for k, c in cfg["capacitors"].items()}
    out += ["## Setup", "",
            f"- Designs: {summary['total_designs']} sampled, {summary['op_valid']} OP-valid (policy 2.2.0); "
            f"{len({r['design_id'] for r in rows})} received compensation variants.",
            f"- Variants per design: {cfg['variants_per_design']} sampled"
            + (" + 1 AnalogGym reference (C0 5 pF, C1 3 pF, R0 10 kΩ)" if cfg.get("include_reference_variant") else "") + ".",
            f"- Capacitor bounds (scale_range × default, or absolute pF): C0 {caps['C0']}, C1 {caps['C1']}; "
            f"R0 = α/gm23 with α in {cfg['resistor']['R0']['alpha_range']}, R0 in {cfg['resistor']['R0']['r_range_ohm']} Ω.",
            f"- CL = {cond['cload_f'] * 1e12:g} pF, VDD = {cond['vdd_v']} V, VCM = {cond.get('vcm_v', 'n/a')} V, {cond['temperature_c']} °C, tt.", ""]
    reuse = [r["dc_reuse"] for r in rows if r["dc_reuse"] is not None]
    valid = [r for r in rows if r["measurement_valid"]]
    out += ["## Yield and DC reuse", "",
            f"- AC variants simulated: {len(rows)}; four trusted measurements: {len(valid)} "
            f"({100 * len(valid) / max(1, len(rows)):.0f}%).",
            f"- Stability statuses: {dict(sorted(summary['compensation']['stability_status_counts'].items()))}.",
            f"- DC reuse: every AC job's own operating point (xop1, its C0/C1/R0) vs the design's DC solution "
            f"(xop5, AnalogGym C0/C1/R0): max |ΔV| = {max(reuse):.2g} V over {len(reuse)} variants "
            f"(tolerance {cfg['dc_reuse_tolerance_v']} V).", ""]
    pms = [r["pm"] for r in rows if r["pm"] is not None]
    lead = [r for r in rows if r["pm"] is not None and r["phase_lead"]]
    clean = [r for r in rows if r["pm"] is not None and not r["phase_lead"]]
    cpm = [r["pm"] for r in clean]
    all_lead = [r for r in rows if r["phase_lead"]]
    lead_pm = [r["pm_measured"] for r in all_lead if r["pm_measured"] is not None]
    excluded = {k: v for k, v in sorted(Counter(r["stability"] for r in rows).items())
                if k != "single_crossing_phase_margin_available"}
    policy = rows[0]["policy"] if rows else "n/a"
    hist = np.histogram(pms, bins=PM_BINS)[0]
    out += ["## Phase-margin distribution", "",
            "| PM bin (deg) | all trusted PMs | without phase-lead (RHP-pole) variants |", "|---|---|---|"]
    hist_c = np.histogram(cpm, bins=PM_BINS)[0] if cpm else [0] * (len(PM_BINS) - 1)
    for lo, hi, a, b in zip(PM_BINS[:-1], PM_BINS[1:], hist, hist_c):
        out.append(f"| [{lo}, {hi}) | {a} | {b} |")
    out += ["",
            f"- All trusted PMs (n = {len(pms)}): min {fmt(min(pms))}, p10 {fmt(q(pms, .1))}, median {fmt(q(pms, .5))}, "
            f"p90 {fmt(q(pms, .9))}, max {fmt(max(pms))}." if pms else "- No trusted PMs.",
            f"- Phase-lead (RHP-pole signature) variants among all {len(rows)}: **{len(all_lead)}** "
            f"(measured PM {fmt(min(lead_pm)) if lead_pm else 'n/a'} to {fmt(max(lead_pm)) if lead_pm else 'n/a'} deg); "
            f"still trusted by this run's validator: **{len(lead)}**. Their Bode PM is not a stability margin "
            "(measurement policy 2.3.0 excludes them; 2.2.0 trusted PMs in [-180, 360]).",
            f"- Validator exclusions (policy {policy}): {excluded or 'none'}.",
            f"- Without them (n = {len(cpm)}): PM > 0 in **{sum(p > 0 for p in cpm)}**, PM ≥ 45 in **{sum(p >= 45 for p in cpm)}**; "
            f"median {fmt(q(cpm, .5)) if cpm else 'n/a'}, max {fmt(max(cpm)) if cpm else 'n/a'}.", ""]
    # Per design: reference vs best sampled (clean)
    out += ["## Per design: AnalogGym reference vs best sampled variant (phase-lead variants excluded)", "",
            "| design | ref PM | ref UGBW (kHz) | best sampled PM | its UGBW (kHz) | its C0, C1 (pF), R0 (Ω), α | phase-lead variants |",
            "|---|---|---|---|---|---|---|"]
    by_design: dict[str, list[dict]] = {}
    for r in rows:
        by_design.setdefault(r["design_id"], []).append(r)
    gains = []
    for did, rs in by_design.items():
        ref = next((r for r in rs if r["kind"] == "analoggym_reference"), None)
        cand = [r for r in rs if r["kind"] == "sampled" and r["pm"] is not None and not r["phase_lead"]]
        best = max(cand, key=lambda r: r["pm"], default=None)
        if ref and best and ref["pm"] is not None and not ref["phase_lead"]:
            gains.append(best["pm"] - ref["pm"])
        out.append(f"| {did} | {fmt(ref['pm']) if ref else 'n/a'} | {fmt(ref['ugbw'] / 1e3 if ref and ref['ugbw'] else None, 0)} | "
                   f"{fmt(best['pm']) if best else 'n/a'} | {fmt(best['ugbw'] / 1e3 if best and best['ugbw'] else None, 0)} | "
                   + (f"{best['C0_pF']:.2f}, {best['C1_pF']:.2f}, {best['R0_ohm']:.0f}, {best['alpha']:.2f}" if best else "n/a")
                   + f" | {sum(bool(r['phase_lead']) for r in rs)} |")
    if gains:
        out += ["", f"Best sampled minus reference PM: median {fmt(q(gains, .5))} deg, range {fmt(min(gains))} to {fmt(max(gains))} deg."]
    # Tradeoffs
    out += ["", "## Tradeoffs (Spearman rank correlation, phase-lead variants excluded)", "",
            "| quantity | vs log C0 | vs log C1 | vs log α | vs UGBW |", "|---|---|---|---|---|"]
    cl = [r for r in clean if r["ugbw"] is not None]
    for name, key in (("PM (all variants pooled)", "pm"), ("UGBW (all variants pooled)", "ugbw")):
        ys = [r[key] for r in cl]
        out.append(f"| {name} | {fmt(spearman([math.log(r['C0_pF']) for r in cl], ys), 2)} | "
                   f"{fmt(spearman([math.log(r['C1_pF']) for r in cl], ys), 2)} | "
                   f"{fmt(spearman([math.log(r['alpha']) for r in cl], ys), 2)} | "
                   + (fmt(spearman([r['ugbw'] for r in cl], ys), 2) if key == "pm" else "—") + " |")
    within = {k: [] for k in ("C0_pF", "C1_pF", "alpha", "ugbw")}
    for rs in by_design.values():
        rs = [r for r in rs if r["kind"] == "sampled" and r["pm"] is not None and not r["phase_lead"] and r["ugbw"]]
        for k in within:
            s = spearman([r[k] for r in rs], [r["pm"] for r in rs])
            if s is not None:
                within[k].append(s)
    out.append("| PM within a design (median over designs) | "
               + " | ".join(fmt(float(np.median(within[k])) if within[k] else None, 2) for k in ("C0_pF", "C1_pF", "alpha", "ugbw")) + " |")
    alphas = [r for r in clean if r["kind"] == "sampled"]
    if alphas:
        edges = np.quantile([r["alpha"] for r in alphas], [0, .25, .5, .75, 1])
        out += ["", "PM by α quartile (sampled variants, phase-lead excluded):", "",
                "| α range | n | median PM | median UGBW (kHz) |", "|---|---|---|---|"]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r in alphas if lo <= r["alpha"] <= hi]
            ug = [r["ugbw"] for r in sel if r["ugbw"]]
            out.append(f"| {lo:.2f}–{hi:.2f} | {len(sel)} | {fmt(q([r['pm'] for r in sel], .5))} | "
                       f"{fmt(q(ug, .5) / 1e3 if ug else None, 0)} |")
    lead_a = [r["alpha"] for r in lead]
    if lead_a:
        out += ["", f"Phase-lead variants have α {min(lead_a):.2f}–{max(lead_a):.2f} "
                f"(all sampled α: {min(r['alpha'] for r in rows if r['kind'] == 'sampled'):.2f}–"
                f"{max(r['alpha'] for r in rows if r['kind'] == 'sampled'):.2f})."]
    return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run = Path(sys.argv[1])
    text = report(run)
    (run / "compensation_report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
