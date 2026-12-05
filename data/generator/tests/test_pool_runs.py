"""pool_runs.py frozen-config comparison: what --allow-bound-diff relaxes, and what it does not. No runs, no I/O."""
import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('pool_runs', ROOT / 'scripts/pool_runs.py')
pool_runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pool_runs)


def _cfg(name):
    return pool_runs.flatten(yaml.safe_load((ROOT / 'config' / name).read_text(encoding='utf-8')))


def test_v2_v3_differ_only_in_allowed_keys():
    assert pool_runs.config_diff(_cfg('nmcnr_v3_5000.yaml'), _cfg('nmcnr_v2_5000.yaml')) == []


def test_targeted_bounds_refused_by_default_and_allowed_with_flag():
    base = _cfg('nmcnr_v3_5000.yaml')
    for name, var in (('nmcnr_v4w_w2edge_1000.yaml', 'W2_um'), ('nmcnr_v4l_l3edge_800.yaml', 'L3_um')):
        cfg = _cfg(name)
        assert pool_runs.config_diff(cfg, base) == [('sampling', 'variables', var, 'max')]
        assert pool_runs.config_diff(cfg, base, allow_bounds=True) == []


def test_flag_relaxes_only_input_sampling_bounds():
    base = _cfg('nmcnr_v3_5000.yaml')
    changed = dict(base)
    changed[('sampling', 'variables', 'W2_um', 'min')] = 0.5
    changed[('compensation', 'resistor', 'R0', 'alpha_range')] = [0.25, 8.0]
    changed[('sampling', 'method')] = 'uniform_random'
    changed[('circuit_conditions', 'cload_f')] = 2.0e-11
    assert pool_runs.config_diff(changed, base, allow_bounds=True) == sorted([
        ('compensation', 'resistor', 'R0', 'alpha_range'), ('sampling', 'method'), ('circuit_conditions', 'cload_f')])
    assert not pool_runs.is_bound_key(('compensation', 'capacitors', 'C0', 'min'))
    assert not pool_runs.is_bound_key(('sampling', 'variables', 'W2_um', 'spice_parameter'))


def test_alpha_strata_refused_by_default_and_allowed_with_flag():
    base = _cfg('nmcnr_v3_5000.yaml')
    cfg = _cfg('nmcnr_v5a_highalpha_1000.yaml')
    strata = [('compensation', 'alpha_strata'), ('compensation', 'alpha_strata_edges'),
              ('compensation', 'variants_per_design')]
    assert pool_runs.config_diff(cfg, base) == strata
    assert pool_runs.config_diff(cfg, base, allow_strata=True) == []
    assert pool_runs.config_diff(cfg, base, allow_bounds=True) == strata
    assert pool_runs.alpha_strata_spec(base) == {'alpha_strata': 3, 'alpha_strata_edges': None, 'variants_per_design': 3}


def test_strata_flag_relaxes_only_the_strata_keys():
    base = _cfg('nmcnr_v3_5000.yaml')
    changed = dict(base)
    changed[('compensation', 'alpha_strata_edges')] = [0.25, 2.52, 4.0]
    changed[('compensation', 'resistor', 'R0', 'alpha_range')] = [0.25, 8.0]
    changed[('compensation', 'capacitors', 'C0', 'scale_range')] = [0.5, 4.0]
    changed[('sampling', 'variables', 'W2_um', 'max')] = 1.2
    assert pool_runs.config_diff(changed, base, allow_strata=True) == sorted([
        ('compensation', 'capacitors', 'C0', 'scale_range'), ('compensation', 'resistor', 'R0', 'alpha_range'),
        ('sampling', 'variables', 'W2_um', 'max')])
