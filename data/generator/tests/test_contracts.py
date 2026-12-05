"""Minimal contract tests for examples only; NOT a simulated run."""
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_generator_config_seven_parameters_and_role_separation():
    cfg = yaml.safe_load((ROOT / 'config/generator.example.yaml').read_text())
    vars_ = cfg['sampling']['variables']
    assert list(vars_) == ['W1_um', 'L1_um', 'W2_um', 'L2_um', 'W3_um', 'L3_um', 'Ibias_uA']
    assert cfg['validation']['regression_policy'] == 'all_four_trusted'
    assert not cfg['validation']['performance_spec_filter']


def test_normalized_template_has_24_devices():
    record = json.loads((ROOT / 'examples/outputs/normalized_record.template.json').read_text())
    assert set(record['operating_point']['devices']) == {f'xm{i}' for i in range(24)}
    assert record['simulation']['dc']['converged'] is None
    assert record['provenance']['data_origin'] == 'TEMPLATE_NOT_A_REAL_SIMULATION'


def test_training_example_schema():
    c = json.loads((ROOT / 'examples/outputs/classifier_row.example.json').read_text())
    r = json.loads((ROOT / 'examples/outputs/regression_row.example.json').read_text())
    assert c['op_label'] in (0, 1)
    assert set(r['targets']) == {'gain_db', 'ugbw_hz', 'phase_margin_deg', 'power_w'}
    assert c['sample_id'] == r['sample_id']


def test_generator_only_uses_new_samples_and_new_run_root():
    cfg = yaml.safe_load((ROOT / 'config/generator.example.yaml').read_text())
    assert cfg['project']['dataset_mode'] == 'from_scratch'
    assert cfg['sampling']['input_source'] == 'sampler_only'
    assert cfg['outputs']['require_new_run_directory'] is True
    assert cfg['outputs']['refuse_append_to_existing'] is True
    assert cfg['outputs']['resume_existing_run'] is False
    assert '${RUN_ID}' in cfg['outputs']['root']
    assert cfg['splits']['assign_once_before_filtering'] is True


def test_fresh_manifest_and_summary_examples():
    manifest = json.loads((ROOT / 'examples/outputs/run_manifest.template.json').read_text())
    summary = json.loads((ROOT / 'examples/outputs/summary.template.json').read_text())
    assert manifest['dataset_mode'] == 'from_scratch'
    assert manifest['sampling']['origin'] == 'new_generator_samples_only'
    assert summary['dataset_mode'] == 'from_scratch'


def test_example_design_is_illustrative_only():
    example = json.loads((ROOT / 'examples/inputs/design_sample.example.json').read_text())
    assert example['example_only'] is True
    assert example['design_origin'] == 'ILLUSTRATIVE_NEW_SAMPLER_OUTPUT_NOT_REAL_RUN'
