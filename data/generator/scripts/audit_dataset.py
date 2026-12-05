#!/usr/bin/env python3
"""Pre-training audit of a generated run: label balance, regression counts, target
distributions, split integrity and data integrity. Writes <run>/audit.md and <run>/audit.json.

usage: python scripts/audit_dataset.py data/generated/<RUN_ID>
Exit code 1 if any integrity check fails.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
TARGETS = ("gain_db", "ugbw_hz", "phase_margin_deg", "power_w")
LOG_TARGETS = {"ugbw_hz", "power_w"}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stats(xs: list[float]) -> dict:
    a = np.asarray(xs, float)
    return {"n": int(a.size), "min": float(a.min()), "p5": float(np.quantile(a, .05)),
            "median": float(np.median(a)), "p95": float(np.quantile(a, .95)), "max": float(a.max()),
            "mean": float(a.mean()), "std": float(a.std())}


def audit(run: Path) -> tuple[dict, list[str]]:
    designs = {d["sample_id"]: d for d in jsonl(run / "design_samples.jsonl")}
    validated = jsonl(run / "validated/samples.jsonl")
    clf = jsonl(run / "ml/classifier.jsonl")
    reg = jsonl(run / "ml/regressor.jsonl")
    comp_val = jsonl(run / "compensation/validated.jsonl") if (run / "compensation/validated.jsonl").exists() else []
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    res: dict = {"run_id": run.name, "manifest_status": manifest["status"]}

    # Classifier
    labels = Counter((r["split"], r["op_label"]) for r in clf)
    res["classifier"] = {
        "rows": len(clf), "designs": len(designs),
        "unlabeled_designs (DC failed/unknown or OP unknown)": len(designs) - len(clf),
        "label_counts": {s: {"0": labels[(s, 0)], "1": labels[(s, 1)]} for s in SPLITS},
        "positive_rate": {s: labels[(s, 1)] / max(1, labels[(s, 0)] + labels[(s, 1)]) for s in SPLITS},
        "design_split_counts": dict(Counter(d["split"] for d in designs.values())),
    }
    # Regressor
    by_design = defaultdict(list)
    for r in reg:
        by_design[r["design_id"]].append(r)
    res["regressor"] = {
        "rows": len(reg), "designs": len(by_design),
        "rows_per_split": dict(Counter(r["split"] for r in reg)),
        "designs_per_split": dict(Counter(rs[0]["split"] for rs in by_design.values())),
        "rows_per_design": dict(sorted(Counter(len(rs) for rs in by_design.values()).items())),
        "rows_by_configuration": dict(Counter(r["sampling_metadata"].get("alpha_stratum", r["sampling_metadata"].get("kind"))
                                              for r in reg)),
        "variants_simulated": len(comp_val),
        "variant_exclusions": dict(Counter(v["stability_status"] for v in comp_val
                                           if not v["regression_eligible"])),
        "targets": {t: stats([r["outputs"][t] for r in reg]) for t in TARGETS} if reg else {},
        "log10_targets": {t: stats([math.log10(r["outputs"][t]) for r in reg]) for t in LOG_TARGETS} if reg else {},
        "pm_ge_45_share": float(np.mean([r["outputs"]["phase_margin_deg"] >= 45 for r in reg])) if reg else None,
        "inputs": {k: stats([r["inputs"][k] for r in reg]) for k in (reg[0]["inputs"] if reg else [])},
    }
    # Integrity
    split_of = {k: d["split"] for k, d in designs.items()}
    checks["classifier rows reference sampled designs with their split"] = all(
        r["sample_id"] in split_of and split_of[r["sample_id"]] == r["split"] for r in clf)
    checks["regressor rows keep their design's split"] = all(
        r["design_id"] in split_of and split_of[r["design_id"]] == r["split"] for r in reg)
    checks["no design spans two splits"] = all(len({r["split"] for r in rs}) == 1 for rs in by_design.values())
    checks["regressor designs are OP-valid (label 1)"] = {r["design_id"] for r in reg} <= {
        r["sample_id"] for r in clf if r["op_label"] == 1}
    checks["unique classifier sample_ids"] = len({r["sample_id"] for r in clf}) == len(clf)
    checks["unique regressor (design, compensation) ids"] = len({(r["design_id"], r["compensation_id"]) for r in reg}) == len(reg)
    checks["all regressor targets finite"] = all(math.isfinite(r["outputs"][t]) for r in reg for t in TARGETS)
    checks["regressor PM within [-180, 180]"] = all(-180 <= r["outputs"]["phase_margin_deg"] <= 180 for r in reg)
    checks["UGBW and power positive"] = all(r["outputs"]["ugbw_hz"] > 0 and r["outputs"]["power_w"] > 0 for r in reg)
    checks["ten regressor inputs, seven classifier inputs"] = (all(len(r["inputs"]) == 10 for r in reg)
                                                              and all(len(r["inputs"]) == 7 for r in clf))
    checks["all rows from this run"] = all(r["run_id"] == run.name for r in clf + reg)
    # measurement 2.4.0 (2026-11-28) = 2.3.0 + the near-multiple-crossing margin; one run uses one policy
    checks["policies OP 2.2.0 / one measurement policy (2.3.0 or 2.4.0)"] = (
        all(r.get("op_policy_version") == "2.2.0" for r in clf + reg)
        and len({r.get("measurement_policy_version") for r in clf + reg}) == 1
        and {r.get("measurement_policy_version") for r in clf + reg} <= {"2.3.0", "2.4.0"})
    checks["writer invariants passed"] = all(summary["invariants"].values())
    checks["run manifest complete"] = manifest["status"] == "complete"
    checks["every validated design written"] = len(validated) == len(designs)
    res["checks"] = checks
    res["manifest_provenance"] = {
        "seed": manifest["sampling"]["seed"], "generator_yaml_sha256": manifest["configuration"]["generator_yaml_sha256"],
        "analoggym_commit": manifest["source"]["analoggym_git_commit"],
        "pdk_model_set_sha256": manifest["source"].get("pdk_model_set_sha256"),
        "pdk_model_files": manifest["source"].get("pdk_model_files"),
        "ngspice_version": manifest["environment"]["ngspice_version"],
        "validator_policy_sha256": manifest["configuration"]["validator_policy_sha256"],
    }
    checks["manifest records seed, YAML, AnalogGym, SKY130 model set, ngspice and policy hashes"] = all(
        v is not None for v in res["manifest_provenance"].values())
    failures = [k for k, ok in checks.items() if not ok]
    return res, failures


def markdown(res: dict, failures: list[str]) -> str:
    c, r = res["classifier"], res["regressor"]
    out = [f"# Dataset audit — run `{res['run_id']}`", "", "## Classifier (7 inputs, OP label)", "",
           "| split | label 0 | label 1 | positive rate |", "|---|---|---|---|"]
    for s in SPLITS:
        out.append(f"| {s} | {c['label_counts'][s]['0']} | {c['label_counts'][s]['1']} | {c['positive_rate'][s]:.2f} |")
    out += ["", f"Rows {c['rows']} of {c['designs']} designs ({c['unlabeled_designs (DC failed/unknown or OP unknown)']} unlabeled).",
            "", "## Regressor (10 inputs, 4 outputs)", "",
            f"- Rows {r['rows']} from {r['designs']} OP-valid designs; {r['variants_simulated']} variants simulated; "
            f"exclusions {r['variant_exclusions'] or 'none'}.",
            f"- Rows per split {r['rows_per_split']}; designs per split {r['designs_per_split']}.",
            f"- Rows per design {r['rows_per_design']}; by configuration {r['rows_by_configuration']}.",
            f"- PM ≥ 45° share: {r['pm_ge_45_share']:.2f}." if r["pm_ge_45_share"] is not None else "", "",
            "| target | min | p5 | median | p95 | max |", "|---|---|---|---|---|---|"]
    for t, st in r["targets"].items():
        out.append(f"| {t} | {st['min']:.4g} | {st['p5']:.4g} | {st['median']:.4g} | {st['p95']:.4g} | {st['max']:.4g} |")
    for t, st in r["log10_targets"].items():
        out.append(f"| log10 {t} | {st['min']:.3f} | {st['p5']:.3f} | {st['median']:.3f} | {st['p95']:.3f} | {st['max']:.3f} |")
    out += ["", "## Integrity checks", ""] + [f"- [{'x' if ok else ' '}] {k}" for k, ok in res["checks"].items()]
    out += ["", "## Provenance (from run_manifest.json)", ""] + [f"- {k}: `{v}`" for k, v in res["manifest_provenance"].items()]
    out += ["", f"**Result: {'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}**", ""]
    return "\n".join(out)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    run = Path(sys.argv[1])
    res, failures = audit(run)
    (run / "audit.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    text = markdown(res, failures)
    (run / "audit.md").write_text(text, encoding="utf-8")
    print(text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
