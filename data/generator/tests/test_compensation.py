"""Compensation stage (C0, C1, R0 variants). Unit tests need no simulator; `ngspice` tests
need the toolchain from .env and skip otherwise."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from analoggym_generator import compensation
from analoggym_generator.config_loader import INPUT_NAMES, ConfigError, load_config
from analoggym_generator.dataset_writer import DatasetWriter

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "generator.example.yaml"
CTX = SimpleNamespace(defaults={"CAPACITOR_0": "5p", "CAPACITOR_1": "3p", "RESISTOR_0": "10k"})


def _cfg(**comp):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["compensation"].update(comp)
    return cfg


def _design(i=0, split="train"):
    return {"sample_id": f"{i + 1:06d}", "sample_index": i, "split": split,
            "inputs": {k: 1.0 for k in INPUT_NAMES}}


def test_example_config_section_is_valid():
    assert compensation.config_errors(_cfg()["compensation"]) == []


def test_variants_are_deterministic_bounded_and_share_the_design_split():
    cfg, gm = _cfg(), 4e-4
    a, reason = compensation.sample_variants(_design(3, "val"), gm, cfg, CTX)
    b, _ = compensation.sample_variants(_design(3, "val"), gm, cfg, CTX)
    assert reason is None and a == b
    assert compensation.sample_variants(_design(4, "val"), gm, cfg, CTX)[0] != a
    assert len(a) == 1 + cfg["compensation"]["variants_per_design"]
    ref, sampled = a[0], a[1:]
    assert ref["kind"] == "analoggym_reference" and ref["inputs"] == {"C0_pF": 5.0, "C1_pF": 3.0, "R0_ohm": 10000.0}
    assert len({v["compensation_id"] for v in a}) == len(a)
    for v in a:
        assert v["split"] == "val" and v["design_id"] == "000004"
        assert v["sampling_metadata"]["gm23_S"] == gm
        assert v["sampling_metadata"]["alpha"] == pytest.approx(v["inputs"]["R0_ohm"] * gm)
    for v in sampled:
        x = v["inputs"]
        assert 2.5 - 1e-9 <= x["C0_pF"] <= 10.0 + 1e-9 and 1.5 - 1e-9 <= x["C1_pF"] <= 6.0 + 1e-9
        assert 0.25 - 1e-3 <= v["sampling_metadata"]["alpha"] <= 4.0 + 1e-3     # R0 rounded to 1 ohm
        assert 100 <= x["R0_ohm"] <= 1e6


def test_resistor_range_narrows_alpha():
    cfg = _cfg()
    cfg["compensation"]["resistor"]["R0"]["r_range_ohm"] = [100.0, 2000.0]
    variants, _ = compensation.sample_variants(_design(), 1e-3, cfg, CTX)   # alpha <= 2000 * 1e-3 = 2
    assert all(v["inputs"]["R0_ohm"] <= 2000 for v in variants if v["kind"] == "sampled")
    assert variants[1]["sampling_metadata"]["alpha_range_effective"] == [0.25, 2.0]
    assert compensation.sample_variants(_design(), 1e-9, cfg, CTX) == ([], "alpha_range_infeasible_for_resistor_range")
    assert compensation.sample_variants(_design(), None, cfg, CTX) == ([], "gm_unavailable")


@pytest.mark.parametrize("edit, message", [
    (lambda c: c["capacitors"].pop("C1"), "C0 and C1"),
    (lambda c: c["resistor"]["R0"].__setitem__("alpha_range", [4.0, 0.25]), "alpha_range"),
    (lambda c: c.__setitem__("variants_per_design", 0), "variants_per_design"),
])
def test_config_errors(edit, message):
    cfg = _cfg()
    edit(cfg["compensation"])
    assert any(message in e for e in compensation.config_errors(cfg["compensation"]))


def _variant_records(did="000001", split="train", op_valid=True):
    from result_validator import ResultValidator
    validator = ResultValidator.from_yaml(ROOT / "validator/config/validator_v2_2.yaml")
    inputs = {k: 1.0 for k in INPUT_NAMES}
    design_norm = {"sample_id": did, "split": split, "inputs": inputs,
                   "simulation": {"dc": {"returncode": None, "converged": None, "solution_present": False},
                                  "ac": {"returncode": None, "completed": False}},
                   "provenance": {"data_origin": "NEW_NGSPICE_RUN", "run_id": "R"}}
    design_val = validator.validate(design_norm)
    design_val["op_valid_v2"] = op_valid       # pretend OP-valid for the writer guard
    var_norm = {**design_norm, "sample_id": f"{did}_comp_000", "design_id": did, "compensation_id": "comp_000",
                "inputs": {**inputs, "C0_pF": 5.0, "C1_pF": 3.0, "R0_ohm": 1e4},
                "sampling_metadata": {"kind": "sampled", "alpha": 1.0}}
    return {"sample_id": did, "split": split, "inputs": inputs}, design_norm, design_val, var_norm, validator.validate(var_norm)


def test_writer_keeps_variants_in_their_design_split_and_requires_op_valid(tmp_path):
    cfg = _cfg()
    design, dn, dv, vn, vv = _variant_records()
    w = DatasetWriter(tmp_path, cfg, "R", [design])
    w.write_record(dn, dv)
    with pytest.raises(ValueError, match="split"):
        w.write_variant({**vn, "split": "test"}, vv)
    w.write_variants_planned([{"design_id": "000001", "compensation_id": "comp_000"}])
    w.write_variant(vn, vv)
    with pytest.raises(ValueError, match="repeated"):
        w.write_variant(vn, vv)
    s = w.finalize()
    assert s["compensation"]["variants_simulated"] == 1 and s["regressor_rows"] == 0
    assert s["regression_inputs"][-3:] == ["C0_pF", "C1_pF", "R0_ohm"]

    design, dn, dv, vn, vv = _variant_records(op_valid=False)
    w = DatasetWriter(tmp_path / "b", cfg, "R", [design])
    w.write_record(dn, dv)
    with pytest.raises(ValueError, match="not OP-valid"):
        w.write_variant(vn, vv)


def _synthetic(h=None, **edit):
    """The validator's synthetic fixture (fully OP-valid under policy 2.3.0), optionally with AC trace h(s)."""
    import numpy as np
    sample = json.loads((ROOT / "validator/examples/synthetic_single_crossing.json").read_text())
    if h is not None:
        f = np.array(sample["ac"]["frequency_hz"])
        g = h(2j * np.pi * f)
        sample["ac"]["gain_real"], sample["ac"]["gain_imag"] = g.real.tolist(), g.imag.tolist()
    sample.update(provenance={"data_origin": "NEW_NGSPICE_RUN", "run_id": "R"}, **edit)
    return sample


def _peaking_h(s):            # zero at 1 Hz, poles at 3 and 10 Hz: about 7.4 dB above DC, clean crossing
    import numpy as np
    w = lambda f: 2 * np.pi * f
    return 1e5 * (1 + s / w(1)) / ((1 + s / w(3)) * (1 + s / w(10)))


def test_writer_carries_gain_peaking_annotation_to_variant_rows_and_summary(tmp_path):
    from result_validator import ResultValidator
    validator = ResultValidator.from_yaml(ROOT / "validator/config/validator_v2_3.yaml")
    design = {"sample_id": "000001", "split": "train", "inputs": _synthetic()["inputs"]}
    dn = _synthetic(sample_id="000001", split="train", simulation={
        "dc": {"returncode": 0, "converged": True, "solution_present": True}, "ac": {"returncode": None, "completed": False}})
    dn.pop("ac")                                               # compensation mode: no design-level AC
    dv = validator.validate(dn)
    assert dv["op_valid_v2"] is True and dv["gain_peaking"] is None
    w = DatasetWriter(tmp_path, _cfg(), "R", [design])
    w.write_record(dn, dv)
    variants = [("comp_000", None), ("comp_001", _peaking_h)]   # fixture trace (one pole) vs peaking trace
    w.write_variants_planned([{"design_id": "000001", "compensation_id": c} for c, _ in variants])
    for cid, h in variants:
        vn = _synthetic(h, sample_id=f"000001_{cid}", split="train", design_id="000001", compensation_id=cid,
                        sampling_metadata={"kind": "sampled", "alpha": 1.0})
        vn["inputs"] = {**vn["inputs"], "C0_pF": 5.0, "C1_pF": 3.0, "R0_ohm": 1e4}
        vv = validator.validate(vn)
        assert vv["regression_eligible"] is True                # peaking is an annotation, not a gate
        w.write_variant(vn, vv)
    s = w.finalize()
    rows = {json.loads(l)["compensation_id"]: json.loads(l) for l in (tmp_path / "ml/regressor.jsonl").read_text().splitlines()}
    assert rows["comp_000"]["annotations"] == {"gain_peaking": False, "max_gain_above_dc_db": 0.0,
                                               "secondary_crossing_margin_db": None}   # 2.3.0: rule not in policy
    assert rows["comp_001"]["annotations"]["gain_peaking"] is True
    assert rows["comp_001"]["annotations"]["max_gain_above_dc_db"] == pytest.approx(7.4, abs=0.1)
    gp = s["compensation"]["gain_peaking"]
    assert gp == {"threshold_db": [0.5], "annotated": 2, "peaking": 1, "peaking_regressor_rows": 1,
                  "max_gain_above_dc_db": rows["comp_001"]["annotations"]["max_gain_above_dc_db"]}
    validated = [json.loads(l) for l in (tmp_path / "compensation/validated.jsonl").read_text().splitlines()]
    assert [v["gain_peaking"]["peaking"] for v in validated] == [False, True]   # full record per variant


def test_writer_annotates_seven_input_regressor_rows(tmp_path):
    from result_validator import ResultValidator
    validator = ResultValidator.from_yaml(ROOT / "validator/config/validator_v2_3.yaml")
    cfg = _cfg(enabled=False)
    sample = _synthetic(_peaking_h, sample_id="000001", split="val")
    w = DatasetWriter(tmp_path, cfg, "R", [{"sample_id": "000001", "split": "val", "inputs": sample["inputs"]}])
    w.write_record(sample, validator.validate(sample))
    s = w.finalize()
    row = json.loads((tmp_path / "ml/regressor.jsonl").read_text())
    assert row["annotations"]["gain_peaking"] is True and set(row["targets"]) == {"gain_db", "ugbw_hz", "phase_margin_deg", "power_w"}
    assert s["gain_peaking"]["peaking"] == s["gain_peaking"]["peaking_regressor_rows"] == 1


@pytest.mark.ngspice
def test_compensation_end_to_end(tmp_path):
    from analoggym_generator.pipeline import generate_dataset
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["outputs"]["root"] = (tmp_path / "runs").as_posix() + "/${RUN_ID}"
    path = ROOT / "config" / f"_test_comp_{tmp_path.name}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    overrides = {"sampling.n_samples": 12, "compensation.max_op_valid_designs": 2,
                 "compensation.variants_per_design": 3, "compensation.sampling_scheme": "per_design_lhs",
                 "outputs.keep_raw": "failed"}
    try:
        try:
            result = generate_dataset(str(path), overrides=overrides, workers=6, log=lambda *a: None)
        except Exception as exc:  # noqa: BLE001
            if "preflight failed" in str(exc) or isinstance(exc, ConfigError):
                pytest.skip(f"toolchain not configured: {exc}")
            raise
    finally:
        path.unlink(missing_ok=True)
    run, s = Path(result["run_dir"]), result["summary"]
    c = s["compensation"]
    assert all(s["invariants"].values())
    assert s["op_valid"] >= 2, "pilot designs at seed 230 include OP-valid ones"
    assert c["designs_with_variants"] == 2 and c["variants_simulated"] == 8   # 2 x (reference + 3)
    assert c["dc_reuse_failed"] == 0 and c["dc_reuse_max_abs_diff_v"] < 1e-4
    designs = {json.loads(l)["sample_id"]: json.loads(l) for l in (run / "design_samples.jsonl").read_text().splitlines()}
    rows = [json.loads(l) for l in (run / "ml/regressor.jsonl").read_text().splitlines()]
    assert len(rows) == c["regressor_rows"] == c["measurement_valid"]
    for r in rows:
        assert list(r["inputs"]) == INPUT_NAMES + ["C0_pF", "C1_pF", "R0_ohm"]
        assert r["split"] == designs[r["design_id"]]["split"]
        assert set(r["outputs"]) == {"gain_db", "ugbw_hz", "phase_margin_deg", "power_w"}
        assert r["validation"]["op_valid"] is True and r["validation"]["regressor_eligible"] is True
        assert set(r["annotations"]) == {"gain_peaking", "max_gain_above_dc_db", "secondary_crossing_margin_db"}
        assert isinstance(r["annotations"]["gain_peaking"], bool)
        m = r["annotations"]["secondary_crossing_margin_db"]
        assert m is None or m > 0.5                      # rows inside the near-crossing margin are excluded
    assert c["gain_peaking"]["annotated"] == c["variants_simulated"] and c["gain_peaking"]["threshold_db"] == [0.5]
    nmc = c["near_multiple_crossing"]                     # example config: policy 2.4.0, margin 0.5 dB
    assert nmc["margin_db"] == [0.5] and nmc["checked"] == c["variants_simulated"]
    assert sum(nmc["excluded_by_rule"].values()) == c["stability_status_counts"].get("near_multiple_crossing", 0) +         c["stability_status_counts"].get("near_multiple_crossing_unresolved", 0)
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["configuration"]["near_multiple_crossing"]["margin_db"] == 0.5
    # The same transistor design always yields the same DC power in every variant.
    by_design = {}
    for r in rows:
        by_design.setdefault(r["design_id"], set()).add(r["outputs"]["power_w"])
    assert all(len(p) == 1 for p in by_design.values())
    for r in rows:
        assert r["op_policy_version"] == "2.2.0" and r["measurement_policy_version"] == "2.4.0"
    # VCM = 0.30 V reaches both benches: rendered netlists and the simulated non-inverting input
    # (xm9's gate is VINP) of every converged design.
    sample_dir = next((run / "samples").iterdir())
    assert ".param vcm_v=0.3\n" in (sample_dir / "tb_dc_op.cir").read_text()
    comp_dir = next(d for d in (run / "samples").iterdir() if (d / "comp").is_dir())
    assert ".param vcm_v=0.3\n" in (comp_dir / "comp" / "comp_000" / "tb_ac.cir").read_text()
    for line in (run / "normalized/samples.jsonl").read_text().splitlines():
        n = json.loads(line)
        if n["simulation"]["dc"]["converged"]:
            assert n["operating_point"]["devices"]["xm9"]["vg_v"] == pytest.approx(0.30, abs=1e-9)
    # keep_raw: failed -> successful units lose their output tables but keep netlists and logs.
    for line in (run / "compensation/normalized.jsonl").read_text().splitlines():
        n = json.loads(line)
        vdir = run / n["provenance"]["artifacts"]["variant_dir"]
        eligible = any(r["sample_id"] == n["sample_id"] for r in rows)
        assert n["provenance"]["artifacts"]["raw_retention"] == ("data_files_pruned" if eligible else "kept")
        assert (vdir / "tb_ac.cir").is_file() and list(vdir.rglob("ngspice.log"))
        assert bool(list(vdir.rglob("*.txt"))) is (not eligible)
    for line in (run / "normalized/samples.jsonl").read_text().splitlines():
        n = json.loads(line)
        ddir = run / n["provenance"]["artifacts"]["sample_dir"] / "dc"
        pruned = n["provenance"]["artifacts"]["raw_retention"] == "data_files_pruned"
        assert pruned is n["simulation"]["dc"]["converged"] is True or not pruned
        assert bool(list(ddir.rglob("*.txt"))) is (not pruned) and list(ddir.rglob("*.cir"))
    classifier = (run / "ml/classifier.jsonl").read_text().splitlines()
    assert len(classifier) == s["classifier_rows"] == 12 - s["dc_failed_or_unknown"]
    assert set(json.loads(classifier[0])["inputs"]) == set(INPUT_NAMES)


def test_alpha_strata_across_designs():
    cfg = _cfg()
    assert cfg["compensation"]["sampling_scheme"] == "alpha_strata_across_designs"
    designs = [(_design(i, "train"), 2e-4 + 1e-5 * i) for i in range(40)]
    out = compensation.sample_variants_across(designs, cfg, CTX)
    again = compensation.sample_variants_across(designs, cfg, CTX)
    assert out == again
    strata = compensation.alpha_strata(cfg)
    assert [s[0] for s in strata] == ["lower", "middle", "upper"]
    assert strata[0][1] == pytest.approx(0.25) and strata[-1][2] == pytest.approx(4.0)
    per_stratum = {name: [] for name, _, _ in strata}
    for (design, gm) in designs:
        variants, reason = out[design["sample_id"]]
        assert reason is None and len(variants) == 4 and variants[0]["kind"] == "analoggym_reference"
        assert [v["sampling_metadata"].get("alpha_stratum") for v in variants[1:]] == ["lower", "middle", "upper"]
        for v, (name, lo, hi) in zip(variants[1:], strata):
            a = v["sampling_metadata"]["alpha"]
            assert lo * 0.99 <= a <= hi * 1.01          # R0 rounding to 1 ohm
            per_stratum[name].append(v)
    # Each stratum's C0 values fill every 1/40 slice of log C0 range (LHS across designs) up to rounding.
    import math
    for name, vs in per_stratum.items():
        c0 = sorted(math.log(v["inputs"]["C0_pF"] / 2.5) / math.log(4) for v in vs)
        assert len({min(39, int(x * 40)) for x in c0}) >= 37
        assert len({(v["inputs"]["C0_pF"], v["inputs"]["C1_pF"]) for v in vs}) == len(vs)


def test_strata_scheme_requires_one_variant_per_stratum():
    cfg = _cfg(variants_per_design=5)
    assert any("alpha_strata" in e for e in compensation.config_errors(cfg["compensation"]))


# alpha_strata_edges (2026-11-25): explicit, unequal strata to concentrate the sampled variants in part of the
# alpha range (targeted run nmcnr_v5a_highalpha_1000: 6 of 9 sampled variants per design in alpha 2.52-4).
EDGES = [0.25, 0.63, 1.587, 2.52, 2.722, 2.94, 3.175, 3.429, 3.704, 4.0]


def test_alpha_strata_edges_concentrate_variants():
    cfg = _cfg(alpha_strata_edges=EDGES, variants_per_design=9)
    cfg["compensation"].pop("alpha_strata")
    assert compensation.config_errors(cfg["compensation"]) == []
    strata = compensation.alpha_strata(cfg)
    assert [(lo, hi) for _, lo, hi in strata] == list(zip(EDGES, EDGES[1:]))
    designs = [(_design(i, "train"), 2e-4 + 1e-5 * i) for i in range(40)]
    out = compensation.sample_variants_across(designs, cfg, CTX)
    assert out == compensation.sample_variants_across(designs, cfg, CTX)   # deterministic
    in_target = 0
    for design, gm in designs:
        variants, reason = out[design["sample_id"]]
        assert reason is None and len(variants) == 10 and variants[0]["kind"] == "analoggym_reference"
        assert [v["compensation_id"] for v in variants] == [f"comp_{k:03d}" for k in range(10)]
        for v, (name, lo, hi) in zip(variants[1:], strata):
            a = v["sampling_metadata"]["alpha"]
            assert v["sampling_metadata"]["alpha_stratum"] == name
            assert lo * 0.99 <= a <= hi * 1.01          # R0 rounding to 1 ohm
            in_target += a >= 2.52 * 0.99
    assert in_target == 6 * len(designs)


def test_default_strata_unchanged_without_edges():
    # Configs without alpha_strata_edges (every run up to v4) keep the three equal log strata.
    strata = compensation.alpha_strata(_cfg())
    assert [s[0] for s in strata] == ["lower", "middle", "upper"]
    assert [s[1] for s in strata] == pytest.approx([0.25, 0.25 * 16 ** (1 / 3), 0.25 * 16 ** (2 / 3)])
    assert compensation.alpha_strata(_cfg(alpha_strata_edges=None)) == strata


@pytest.mark.parametrize("comp, message", [
    ({"alpha_strata_edges": EDGES, "variants_per_design": 3}, "number of strata"),
    ({"alpha_strata_edges": EDGES, "variants_per_design": 9, "alpha_strata": 3}, "number of strata"),
    ({"alpha_strata_edges": [0.25, 2.0, 1.0, 4.0], "variants_per_design": 3}, "strictly increasing"),
    ({"alpha_strata_edges": [0.3, 1.0, 4.0], "variants_per_design": 2}, "alpha_range"),
    ({"alpha_strata_edges": [0.25, 1.0, 4.0], "variants_per_design": 2, "sampling_scheme": "per_design_lhs"},
     "needs sampling_scheme"),
])
def test_alpha_strata_edges_config_errors(comp, message):
    cfg = _cfg(**comp)
    if "alpha_strata" not in comp:
        cfg["compensation"].pop("alpha_strata")
    assert any(message in e for e in compensation.config_errors(cfg["compensation"]))
