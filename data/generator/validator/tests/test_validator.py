import copy
import json
from pathlib import Path

import pytest

from result_validator import ResultValidator, load_config, validate_netlist

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'config/validator_v2.yaml'
VALID = ROOT / 'examples/synthetic_single_crossing.json'
MULTI = ROOT / 'examples/synthetic_multiple_crossings.json'


@pytest.fixture
def validator():
    return ResultValidator.from_yaml(CFG)


@pytest.fixture
def sample():
    return json.loads(VALID.read_text())


def test_config_has_all_24_and_correct_polarities():
    cfg = load_config(CFG)
    devs = cfg['operating_point']['devices']
    assert len(devs) == 24
    assert all(devs[f'xm{i}']['type'] == 'pmos' for i in range(12))
    assert all(devs[f'xm{i}']['type'] == 'nmos' for i in range(12, 24))
    assert cfg['policy_version'] == '2.1.0'


def test_valid_all_24(validator, sample):
    out = validator.validate(sample)
    assert out['op_valid_v2'] is True
    assert out['regression_eligible'] is True
    assert not out['op']['failed_transistors']
    assert not out['op']['unknown_transistors']
    assert out['op']['shared_net_errors'] == []
    assert sum(out['metric_training_mask'].values()) == 4
    assert out['metrics']['phase_margin_deg']['value'] == pytest.approx(90, abs=0.05)
    assert out['metrics']['ugbw_hz']['value'] == pytest.approx(1e7, rel=1e-3)
    assert out['metrics']['power_w']['value'] == pytest.approx(120e-6)


def test_missing_device_is_unknown_not_false(validator, sample):
    del sample['operating_point']['devices']['xm23']
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert 'xm23' in out['op']['unknown_transistors']
    assert not out['regression_eligible']


def test_xm23_is_actual_physical_failure(validator, sample):
    # Change xm23's VDS and keep the shared VOUT/VINN voltages aligned.
    # Shared node inconsistency is a collector error and must not masquerade
    # as an electrical failure; so reduce model VDSAT instead? Here increase
    # VDSAT to force a real saturation-margin failure.
    sample['operating_point']['devices']['xm23']['vdsat_v'] = 1.0
    out = validator.validate(sample)
    assert out['op_valid_v2'] is False
    assert out['op']['failed_transistors'] == ['xm23']
    assert out['op']['devices']['xm23']['saturation_margin_v'] < 0
    assert not any(out['metric_training_mask'].values())


def test_device_current_off_fails_even_with_saturation(validator, sample):
    sample['operating_point']['devices']['xm14']['id_a'] = 0.0
    out = validator.validate(sample)
    assert out['op_valid_v2'] is False
    assert 'insufficient_drain_current' in out['op']['devices']['xm14']['reasons']


def test_missing_vdsat_means_unknown_not_saturated_guess(validator, sample):
    del sample['operating_point']['devices']['xm8']['vdsat_v']
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert 'xm8' in out['op']['unknown_transistors']
    assert out['op']['devices']['xm8']['reasons'] == ['model_vdsat_unavailable']


def test_dc_nonconvergence_retains_no_op_label(validator, sample):
    sample['simulation']['dc']['converged'] = False
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert len(out['op']['unknown_transistors']) == 24
    assert out['metrics']['power_w']['trusted'] is False
    assert out['dc_convergence']['status'] == 'not_converged'
    assert out['classifier_eligible'] is False
    assert out['measurement_valid'] is False


def test_shared_node_inconsistency_returns_unknown_not_false(validator, sample):
    sample['operating_point']['devices']['xm23']['vd_v'] += 0.15
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert out['op']['status'] == 'inconsistent_device_terminals'
    assert len(out['op']['shared_net_errors']) > 0


def test_multiple_crossings_mask_only_ac_targets(validator):
    multi = json.loads(MULTI.read_text())
    out = validator.validate(multi)
    assert out['op_valid_v2'] is True
    assert out['stability_status'] == 'ambiguous_multiple_crossings'
    assert len(out['unity_crossings']) == 3
    assert out['metric_quality_mask'] == {
        'gain_db': True, 'ugbw_hz': False, 'phase_margin_deg': False, 'power_w': True
    }
    assert not any(out['metric_training_mask'].values())
    assert out['training_targets']['gain_db'] is None
    assert out['training_targets']['power_w'] is None
    assert out['classifier_eligible'] is True
    assert out['measurement_valid'] is False
    assert out['training_targets']['ugbw_hz'] is None
    assert out['training_targets']['phase_margin_deg'] is None
    assert out['metrics']['power_w']['trusted'] is True


def test_uncalibrated_phase_sign_preserves_ugbw(validator, sample):
    sample['ac']['feedback_sign_calibrated'] = False
    out = validator.validate(sample)
    assert out['stability_status'] == 'phase_sign_not_calibrated'
    assert out['metric_quality_mask']['ugbw_hz'] is True
    assert out['metric_quality_mask']['phase_margin_deg'] is False
    assert not out['regression_eligible']


def test_unexpected_supply_source_does_not_break_op(validator, sample):
    sample['power']['source'] = 'V1'
    out = validator.validate(sample)
    assert out['op_valid_v2'] is True
    assert out['metrics']['power_w']['trusted'] is False
    assert out['metrics']['power_w']['reason'] == 'wrong_supply_source'
    assert out['metric_quality_mask']['gain_db'] is True
    assert out['metric_training_mask']['gain_db'] is False


def test_unexpected_supply_voltage_rejected(validator, sample):
    sample['power']['supply_voltage_v'] = 1.2
    out = validator.validate(sample)
    assert out['metrics']['power_w']['reason'] == 'unexpected_supply_voltage'


def test_no_unity_crossing_excludes_pm_ugbw(validator, sample):
    # Magnitude always > 1 across whole band.
    sample['ac']['gain_real'] = [10.0] * len(sample['ac']['frequency_hz'])
    sample['ac']['gain_imag'] = [0.0] * len(sample['ac']['frequency_hz'])
    out = validator.validate(sample)
    assert out['stability_status'] == 'no_unity_crossing'
    assert out['metrics']['gain_db']['trusted'] is True
    assert out['metrics']['ugbw_hz']['trusted'] is False


def test_coarse_ac_grid_rejects_ac_but_keeps_power(validator, sample):
    sample['ac']['frequency_hz'] = sample['ac']['frequency_hz'][::5]
    sample['ac']['gain_real'] = sample['ac']['gain_real'][::5]
    sample['ac']['gain_imag'] = sample['ac']['gain_imag'][::5]
    out = validator.validate(sample)
    assert out['stability_status'] == 'ac_frequency_grid_too_coarse'
    assert out['metrics']['power_w']['trusted'] is True
    assert out['metrics']['gain_db']['trusted'] is False


def test_netlist_preflight_exact_device_ids_types_and_connections(tmp_path):
    cfg = load_config(CFG)
    lines = ['.subckt Leung_NMCNR_Pin_3 gnda vdda vinn vinp vout']
    for name, spec in cfg['operating_point']['devices'].items():
        model = 'sky130_fd_pr__pfet_01v8' if spec['type'] == 'pmos' else 'sky130_fd_pr__nfet_01v8'
        lines.append(f"{name} {' '.join(spec['terminals'])} {model} w=1 l=1")
    lines.append('.ends Leung_NMCNR_Pin_3')
    path = tmp_path / 'netlist'
    path.write_text('\n'.join(lines))
    result = validate_netlist(path, cfg)
    assert result['matched'] and result['device_count'] == 24
    path.write_text('\n'.join(lines).replace('xm23 VOUT net049 GNDA GNDA', 'xm23 VOUT net043 GNDA GNDA'))
    with pytest.raises(ValueError, match='D/G/S/B nets differ'):
        validate_netlist(path, cfg)


def test_nonfinite_device_operating_point_is_unknown(validator, sample):
    sample['operating_point']['devices']['xm0']['vd_v'] = float('nan')
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert 'xm0' in out['op']['unknown_transistors']


def test_exact_zero_db_tangency_is_not_crossover(validator, sample):
    size = len(sample['ac']['frequency_hz'])
    sample['ac']['gain_real'] = [10.0] * size
    sample['ac']['gain_imag'] = [0.0] * size
    sample['ac']['gain_real'][100] = 1.0
    out = validator.validate(sample)
    assert len(out['unity_crossings']) == 1
    assert out['unity_crossings'][0]['direction'] == 'tangent'
    assert out['metrics']['ugbw_hz']['trusted'] is False
    assert out['metrics']['phase_margin_deg']['trusted'] is False


def test_exact_zero_db_on_sample_detects_single_real_crossing(validator, sample):
    size = len(sample['ac']['frequency_hz'])
    sample['ac']['gain_real'] = [10**((100-i)/20) for i in range(size)]
    sample['ac']['gain_imag'] = [0.0] * size
    sample['ac']['gain_real'][100] = 1.0
    out = validator.validate(sample)
    assert len(out['unity_crossings']) == 1
    assert out['unity_crossings'][0]['direction'] == 'down'
    assert out['metrics']['ugbw_hz']['trusted'] is True


def test_dc_process_error_with_claimed_convergence_is_unknown(validator, sample):
    sample['simulation']['dc']['returncode'] = 1
    out = validator.validate(sample)
    assert out['dc_convergence']['status'] == 'unknown'
    assert out['execution_status'] == 'dc_unknown'
    assert out['op_valid_v2'] is None
    assert not out['classifier_eligible']
    assert not out['regression_eligible']


def test_ac_failure_keeps_classifier_label(validator, sample):
    sample['simulation']['ac'] = {'returncode': 1, 'completed': False}
    out = validator.validate(sample)
    assert out['execution_status'] == 'ac_failed'
    assert out['dc_convergence']['status'] == 'converged'
    assert out['op_valid_v2'] is True
    assert out['classifier_eligible'] is True
    assert out['regression_eligible'] is False
    assert out['measurement_valid'] is False


def test_missing_explicit_dc_convergence_is_unknown(validator, sample):
    del sample['simulation']['dc']
    out = validator.validate(sample)
    assert out['dc_convergence']['reason'] == 'dc_status_missing'
    assert out['op_valid_v2'] is None
    assert not out['classifier_eligible']


def test_dc_success_without_solution_evidence_is_unknown(validator, sample):
    sample['simulation']['dc']['solution_present'] = False
    out = validator.validate(sample)
    assert out['dc_convergence']['reason'] == 'dc_solution_not_confirmed'
    assert out['op_valid_v2'] is None
    assert not out['regression_eligible']


def test_dc_warning_then_final_success_remains_eligible(validator, sample):
    # Logging a recovery attempt does not override a confirmed converged .op.
    sample['simulation']['dc']['recovery_method'] = 'source_stepping'
    sample['simulation']['dc']['warnings'] = ['initial gmin stepping failed']
    out = validator.validate(sample)
    assert out['dc_convergence']['status'] == 'converged'
    assert out['classifier_eligible'] is True
    assert out['regression_eligible'] is True


def test_missing_bias_input_prevents_seven_variable_training(validator, sample):
    del sample['inputs']['Ibias_uA']
    out = validator.validate(sample)
    assert out['op_valid_v2'] is True
    assert out['inputs_check']['valid'] is False
    assert out['regression_eligible'] is False
    assert all(v is None for v in out['training_targets'].values())


def test_wrong_op_instance_is_unknown(validator, sample):
    sample['operating_point']['instance'] = 'xop1'
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert out['op']['status'] == 'op_instance_unverified'


def test_wrong_op_temperature_is_unknown(validator, sample):
    sample['operating_point']['temperature_c'] = 85.0
    out = validator.validate(sample)
    assert out['op_valid_v2'] is None
    assert out['op']['status'] == 'op_temperature_unverified'
