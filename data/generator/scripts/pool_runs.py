"""Pool completed generator runs into one derived dataset, keeping every design's original split.

Each source run keeps its own 70/15/15 design split; nothing is re-split or relabelled. Sample and
design IDs restart at 000001 in every run, so pooled IDs get a run tag prefix ("v2-000001",
"v3-000001_comp_000"); the original ID is kept in `source_sample_id` / `source_design_id`.

Refuses to pool unless: every run is complete; the frozen configs are identical apart from the
name, seeds, n_samples and output root; the provenance (AnalogGym commit, netlist/testbench
hashes, ngspice, validator policy) matches; no two designs share the same 7-input vector; and
every regressor row is in its design's split. Writes ml/, validated/ and pool_manifest.json into a
new directory (never overwrites).

--allow-bound-diff additionally lets the per-input sampling bounds (sampling.variables.<input>.min/max)
differ, for TARGETED runs that sample a sub-box of the design space. The pooled set is then not a
uniform sample of one box; each source's bounds are recorded in the manifest. Nothing else is relaxed.

--allow-alpha-strata-diff (added 2026-11-25) lets the compensation alpha strata differ:
compensation.alpha_strata, compensation.alpha_strata_edges and compensation.variants_per_design, for
TARGETED runs that concentrate the sampled variants in part of the (unchanged) alpha range. The pooled
set then has a different alpha mix per source; each source's strata are recorded in the manifest.
alpha_range, the capacitor ranges and everything else must still match.

Usage (from data/generator/):
  .venv/Scripts/python scripts/pool_runs.py --run v2=../generated/<RUN_A> --run v3=../generated/<RUN_B> \
      --out ../generated/pooled_<NAME> --note "v2 test split used once for the classifier on 2026-11-08"
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

SPLITS = ("train", "val", "test")
DESIGN_INPUTS = ["W1_um", "L1_um", "W2_um", "L2_um", "W3_um", "L3_um", "Ibias_uA"]
# Frozen-config keys allowed to differ between pooled runs (everything else must be identical).
ALLOWED_DIFF = {("project", "name"), ("project", "seed"), ("sampling", "n_samples"), ("sampling", "seed"),
                ("compensation", "seed"), ("splits", "seed"), ("outputs", "root")}
PROVENANCE = [("source", "analoggym_git_commit"), ("source", "source_netlist_sha256"),
              ("source", "design_variables_sha256"), ("source", "reference_testbench_sha256"),
              ("source", "generated_testbench_template_sha256"), ("environment", "ngspice_version"),
              ("environment", "generator_version"), ("configuration", "validator_policy_version"),
              ("configuration", "validator_policy_sha256"), ("configuration", "validator_policy_hash_in_records")]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def fail(msg):
    sys.exit(f"pool_runs: refused: {msg}")


def is_bound_key(k):
    """sampling.variables.<input>.min / .max: the only extra keys --allow-bound-diff lets differ."""
    return len(k) == 4 and k[:2] == ("sampling", "variables") and k[2] in DESIGN_INPUTS and k[3] in ("min", "max")


STRATA_KEYS = {("compensation", "alpha_strata"), ("compensation", "alpha_strata_edges"),
               ("compensation", "variants_per_design")}


def config_diff(cfg, base_cfg, allow_bounds=False, allow_strata=False):
    """Frozen-config keys that differ and are not allowed to (sorted)."""
    return sorted(k for k in set(cfg) | set(base_cfg) if cfg.get(k) != base_cfg.get(k) and k not in ALLOWED_DIFF
                  and not (allow_bounds and is_bound_key(k)) and not (allow_strata and k in STRATA_KEYS))


def alpha_strata_spec(cfg):
    """The compensation strata settings of one source (flattened frozen config), for the manifest."""
    return {k[1]: cfg.get(k) for k in sorted(STRATA_KEYS)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, metavar="TAG=DIR", help="source run (2 or more)")
    p.add_argument("--out", required=True, help="new output directory (must not exist)")
    p.add_argument("--note", action="append", default=[], help="usage note recorded in the manifest")
    p.add_argument("--allow-bound-diff", action="store_true",
                   help="allow sampling.variables.<input>.min/max to differ (targeted runs); recorded in the manifest")
    p.add_argument("--allow-alpha-strata-diff", action="store_true",
                   help="allow compensation alpha_strata/alpha_strata_edges/variants_per_design to differ (targeted "
                        "alpha runs); recorded in the manifest")
    a = p.parse_args(argv)

    runs = []
    for spec in a.run:
        tag, _, d = spec.partition("=")
        if not tag or not d or "-" in tag:
            fail(f"bad --run {spec!r} (use TAG=DIR, tag without '-')")
        runs.append((tag, Path(d).resolve()))
    if len(runs) < 2 or len({t for t, _ in runs}) != len(runs):
        fail("need at least two runs with distinct tags")
    out = Path(a.out).resolve()
    if out.exists():
        fail(f"{out} already exists")

    src, base_cfg, base_prov = {}, None, None
    for tag, d in runs:
        man = json.loads((d / "run_manifest.json").read_text(encoding="utf-8"))
        if man.get("status") != "complete" or not (d / "summary.json").exists():
            fail(f"{tag}: run {d.name} is not complete")
        cfg = flatten(yaml.safe_load((d / "config.frozen.yaml").read_text(encoding="utf-8")))
        prov = {".".join(k): man[k[0]][k[1]] for k in PROVENANCE}
        if base_cfg is None:
            base_cfg, base_prov = cfg, prov
        else:
            diff = config_diff(cfg, base_cfg, a.allow_bound_diff, a.allow_alpha_strata_diff)
            if diff:
                fail(f"{tag}: frozen config differs from {runs[0][0]} at {['.'.join(k) for k in diff]}")
            bad = [k for k in prov if prov[k] != base_prov[k]]
            if bad:
                fail(f"{tag}: provenance differs from {runs[0][0]} at {bad}")
        files = {"classifier": d / "ml" / "classifier.jsonl", "regressor": d / "ml" / "regressor.jsonl",
                 "validated": d / "validated" / "samples.jsonl"}
        src[tag] = {"dir": d, "run_id": man["run_id"], "dataset_name": man["dataset_name"],
                    "seeds": {k: cfg[(k, "seed")] for k in ("project", "sampling", "compensation", "splits")},
                    "sampling_bounds": {v: [cfg[("sampling", "variables", v, "min")], cfg[("sampling", "variables", v, "max")]]
                                        for v in DESIGN_INPUTS},
                    "alpha_strata": alpha_strata_spec(cfg),
                    "files": files, "sha256": {k: sha256_file(f) for k, f in files.items()},
                    "rows": {k: read_jsonl(f) for k, f in files.items()}}

    pooled = {"classifier": [], "regressor": [], "validated": []}
    seen_inputs, design_split = {}, {}
    for tag, s in src.items():
        for r in s["rows"]["classifier"]:
            if r["run_id"] != s["run_id"]:
                fail(f"{tag}: classifier row {r['sample_id']} has run_id {r['run_id']}")
            key = tuple(r["inputs"][k] for k in DESIGN_INPUTS)
            if key in seen_inputs:
                fail(f"identical design inputs in {seen_inputs[key]} and {tag}-{r['sample_id']}")
            new_id = f"{tag}-{r['sample_id']}"
            seen_inputs[key], design_split[new_id] = new_id, r["split"]
            pooled["classifier"].append({**r, "sample_id": new_id, "source_sample_id": r["sample_id"]})
        for r in s["rows"]["regressor"]:
            did = f"{tag}-{r['design_id']}"
            if design_split.get(did) != r["split"]:
                fail(f"{tag}: regressor row {r['sample_id']} is not in its design's split")
            pooled["regressor"].append({**r, "sample_id": f"{tag}-{r['sample_id']}", "design_id": did,
                                        "source_sample_id": r["sample_id"], "source_design_id": r["design_id"]})
        for r in s["rows"]["validated"]:
            pooled["validated"].append({**r, "sample_id": f"{tag}-{r['sample_id']}", "source_sample_id": r["sample_id"],
                                        "source_run_id": s["run_id"]})

    paths = {"classifier": out / "ml" / "classifier.jsonl", "regressor": out / "ml" / "regressor.jsonl",
             "validated": out / "validated" / "samples.jsonl"}
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        fail(f"{tmp} exists from an interrupted pooling; inspect and remove it first")
    for k, path in paths.items():
        t = tmp / path.relative_to(out)
        t.parent.mkdir(parents=True, exist_ok=True)
        with open(t, "w", encoding="utf-8", newline="\n") as f:
            for r in pooled[k]:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")

    def counts(rows, tag=None, key="sample_id"):
        rows = [r for r in rows if tag is None or r[key].startswith(tag + "-")]
        return {sp: sum(r["split"] == sp for r in rows) for sp in SPLITS}

    manifest = {
        "kind": "pooled_generator_runs",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_policy": "each design keeps the split label assigned by its source run; no re-split or relabelling",
        "id_policy": "sample_id/design_id = '<tag>-<source id>'; source ids kept in source_sample_id/source_design_id",
        "notes": a.note,
        "sources": {tag: {"run_id": s["run_id"], "dataset_name": s["dataset_name"], "seeds": s["seeds"],
                          "sampling_bounds": s["sampling_bounds"], "alpha_strata": s["alpha_strata"],
                          "files_sha256": s["sha256"],
                          "classifier_rows": counts(pooled["classifier"], tag),
                          "classifier_valid": {sp: sum(r["split"] == sp and r["op_label"] == 1 for r in pooled["classifier"]
                                                       if r["sample_id"].startswith(tag + "-")) for sp in SPLITS},
                          "regressor_rows": counts(pooled["regressor"], tag, "design_id")}
                    for tag, s in src.items()},
        "shared_provenance": base_prov,
        "totals": {"classifier_rows": counts(pooled["classifier"]), "regressor_rows": counts(pooled["regressor"]),
                   "validated_rows": len(pooled["validated"])},
        "checks": {"identical_design_inputs": 0, "regressor_rows_outside_design_split": 0,
                   "frozen_config_allowed_differences": sorted(".".join(k) for k in ALLOWED_DIFF)
                   + (["sampling.variables.<input>.min/max (--allow-bound-diff)"] if a.allow_bound_diff else [])
                   + (["compensation.alpha_strata/alpha_strata_edges/variants_per_design (--allow-alpha-strata-diff)"]
                      if a.allow_alpha_strata_diff else [])},
        "sampling": ("targeted: per-source bounds differ (sources.<tag>.sampling_bounds); not a uniform sample of one box"
                     if len({json.dumps(s["sampling_bounds"]) for s in src.values()}) > 1 else "identical bounds in every source"),
        "alpha_sampling": ("targeted: per-source alpha strata differ (sources.<tag>.alpha_strata); the pooled alpha mix "
                           "is not that of one run" if len({json.dumps(s["alpha_strata"]) for s in src.values()}) > 1
                           else "identical alpha strata in every source"),
        "files_sha256": {str(p.relative_to(out)).replace("\\", "/"): sha256_file(tmp / p.relative_to(out)) for p in paths.values()},
    }
    (tmp / "pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.rename(out)
    print(json.dumps({"out": str(out), "totals": manifest["totals"],
                      "sources": {t: v["classifier_rows"] for t, v in manifest["sources"].items()}}, indent=2))


if __name__ == "__main__":
    main()
