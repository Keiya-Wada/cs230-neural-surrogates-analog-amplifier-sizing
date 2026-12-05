"""Copy selected splits of a dataset into a new directory, so experiments physically cannot read the others.

Every design keeps its split; rows are copied byte for byte (no re-split, no relabelling, no reformatting),
so train/val rows and their train-fitted preprocessing are identical to the source. A design's rows are
always kept or dropped together: the split of every regressor row and validated record is taken from its
design's classifier row, and the script refuses if any regressor row disagrees with its design's split.
Dropped rows are only counted; nothing else is read from them.

Writes ml/classifier.jsonl, ml/regressor.jsonl, validated/samples.jsonl (if present) and
extract_manifest.json into a new directory (never overwrites).

Usage (from the repository root):
  .venv/Scripts/python -I data/generator/scripts/extract_splits.py \
      --source data/generated/pooled_nmcnr_v2_v3_10000 --out data/generated/pooled_nmcnr_v2_v3_10000_trainval \
      --keep train,val --note "regressor LR-decay experiments, 2026-11-21: test physically excluded"
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SPLITS = ("train", "val", "test")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg):
    sys.exit(f"extract_splits: refused: {msg}")


def lines(path):
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield line if line.endswith(b"\n") else line + b"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True, help="dataset directory with ml/ (and optionally validated/)")
    p.add_argument("--out", required=True, help="new output directory (must not exist)")
    p.add_argument("--keep", default="train,val", help="comma-separated splits to keep (default train,val)")
    p.add_argument("--note", action="append", default=[], help="usage note recorded in the manifest")
    a = p.parse_args(argv)

    src, out = Path(a.source).resolve(), Path(a.out).resolve()
    keep = [s for s in a.keep.split(",") if s]
    if not keep or any(s not in SPLITS for s in keep) or len(set(keep)) != len(keep):
        fail(f"--keep must list distinct splits from {SPLITS}")
    if out.exists():
        fail(f"{out} already exists")
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        fail(f"{tmp} exists from an interrupted extract; inspect and remove it first")
    files = {"classifier": src / "ml" / "classifier.jsonl", "regressor": src / "ml" / "regressor.jsonl",
             "validated": src / "validated" / "samples.jsonl"}
    for k in ("classifier", "regressor"):
        if not files[k].exists():
            fail(f"missing {files[k]}")
    if not files["validated"].exists():
        del files["validated"]

    # design -> split, from the classifier table (one row per design)
    design_split = {}
    for line in lines(files["classifier"]):
        r = json.loads(line)
        if r["sample_id"] in design_split:
            fail(f"design {r['sample_id']} appears twice in the classifier table")
        if r["split"] not in SPLITS:
            fail(f"design {r['sample_id']} has unknown split {r['split']!r}")
        design_split[r["sample_id"]] = r["split"]

    kept = {k: [] for k in files}
    counts = {k: {"kept_rows": {s: 0 for s in keep}, "dropped_rows": 0} for k in files}
    kept_designs = {k: {s: set() for s in keep} for k in files}
    for kind, path in files.items():
        for line in lines(path):
            r = json.loads(line)
            design = r["sample_id"] if kind != "regressor" else r["design_id"]
            if design not in design_split:
                fail(f"{kind} row {r['sample_id']} has no design in the classifier table")
            split = design_split[design]
            if kind != "validated" and r["split"] != split:
                fail(f"{kind} row {r['sample_id']} is in split {r['split']!r} but its design is in {split!r}")
            if split in keep:
                kept[kind].append(line)
                counts[kind]["kept_rows"][split] += 1
                kept_designs[kind][split].add(design)
            else:
                counts[kind]["dropped_rows"] += 1
    for s in keep:  # a design is in exactly one split, so kept design sets never overlap
        for t in keep:
            if s < t and kept_designs["classifier"][s] & kept_designs["classifier"][t]:
                fail(f"designs shared between {s} and {t}")

    paths = {"classifier": Path("ml/classifier.jsonl"), "regressor": Path("ml/regressor.jsonl"),
             "validated": Path("validated/samples.jsonl")}
    for kind, rel in paths.items():
        if kind not in kept:
            continue
        t = tmp / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        with open(t, "wb") as f:
            f.writelines(kept[kind])

    src_manifest = next((src / n for n in ("pool_manifest.json", "run_manifest.json") if (src / n).exists()), None)
    manifest = {
        "kind": "split_extract",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_dir": src.name,
        "source_manifest": {"file": src_manifest.name, "sha256": sha256_file(src_manifest)} if src_manifest else None,
        "source_files_sha256": {str(paths[k]).replace("\\", "/"): sha256_file(f) for k, f in files.items()},
        "kept_splits": keep,
        "dropped_splits": [s for s in SPLITS if s not in keep],
        "policy": "rows copied byte for byte; each design keeps its source split; a design's rows are kept or dropped "
                  "together (split taken from its classifier row); dropped rows are only counted",
        "notes": a.note,
        "counts": {k: {**c, "kept_designs": {s: len(v) for s, v in kept_designs[k].items()}} for k, c in counts.items()},
        "checks": {"regressor_rows_outside_design_split": 0, "designs_in_more_than_one_kept_split": 0},
        "files_sha256": {str(paths[k]).replace("\\", "/"): sha256_file(tmp / paths[k]) for k in kept},
    }
    (tmp / "extract_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.rename(out)
    print(json.dumps({"out": str(out), "kept_splits": keep, "counts": manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
