"""Generate a deterministic SELF-CONSISTENT, NOT-SPICE synthetic smoke fixture.

This is for exercising the validator interface; NEVER mix with training data.
"""
import cmath
import json
import math
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / 'config/validator_v2.yaml').read_text())
# Illustrative node voltages. No claim that they solve the ngspice circuit.
nodes = {
    'gnda': 0.0, 'vdda': 1.8, 'vinn': 0.60, 'vinp': 0.45, 'vout': 0.60,
    'net013': 1.15, 'net31': 1.3, 'voutn': 1.1,
    'dm_2': 0.3, 'net063': 0.3, 'vb3': 1.05, 'vb4': 0.9,
    'net050': 0.95, 'net043': 0.85, 'net049': 0.85,
    'dm_1': 0.85, 'net54': 0.4, 'net56': 0.4,
}
devices = {}
for dev, info in cfg['operating_point']['devices'].items():
    voltage = [nodes[n.lower()] for n in info['terminals']]
    is_nmos = info['type'] == 'nmos'
    devices[dev] = {
        'type': info['type'],
        'vd_v': voltage[0], 'vg_v': voltage[1], 'vs_v': voltage[2], 'vb_v': voltage[3],
        'vth_v': 0.45 if is_nmos else -0.45,
        'vdsat_v': 0.20 if is_nmos else -0.20,
        'id_a': 2e-6 if is_nmos else -2e-6,
    }

# 20 points / decade; one unity crossing around 10 MHz.
freq = [10**(-1+i*0.05) for i in range(201)]
values = [1e4 / (1+1j*f/1e3) for f in freq]
ac = {
    'trace_kind': 'open_loop_gain',
    'feedback_sign_calibrated': True,  # synthetic test flag, NOT real hardware proof
    'frequency_hz': freq,
    'gain_real': [v.real for v in values],
    'gain_imag': [v.imag for v in values]
}
sample = {
    'sample_id': 'SYNTHETIC_ONLY_000',
    'inputs': {'W1_um':1.1,'L1_um':0.5,'W2_um':1.2,'L2_um':0.8,'W3_um':2.0,'L3_um':1.0,'Ibias_uA':3.0},
    'simulation': {'dc': {'returncode': 0, 'converged': True, 'solution_present': True}, 'ac': {'returncode': 0, 'completed': True}},
    'operating_point': {'instance': 'xop5', 'temperature_c':25.0, 'devices': devices},
    'ac': ac,
    'power': {'supply_voltage_v': 1.8, 'supply_current_a': -(120e-6/1.8),
              'source': 'VVDDdc', 'instance':'xop5', 'temperature_c':25.0},
    'provenance': {'dataset_origin': 'generated_synthetic_test_fixture', 'ngspice_ran': False},
}
(ROOT / 'examples/synthetic_single_crossing.json').write_text(json.dumps(sample, indent=2)+'\n')

# Three crossings in a deliberately nonmonotonic synthetic response.
# Choose gain levels with descending/ascending/descending 0-dB crossings.
anchors = [(-1, 80), (2, 10), (3, -10), (5, 15), (7, -15), (9, -40)]
def db_at(logf):
    for (a, va), (b, vb) in zip(anchors, anchors[1:]):
        if a <= logf <= b:
            return va + (vb-va)*(logf-a)/(b-a)
    return anchors[-1][1]
for i, f in enumerate(freq):
    amp = 10**(db_at(math.log10(f))/20)
    phase = -math.atan(f/1e3)
    v = cmath.rect(amp, phase)
    ac['gain_real'][i], ac['gain_imag'][i] = v.real, v.imag
sample['sample_id'] = 'SYNTHETIC_ONLY_MULTICROSS'
(ROOT / 'examples/synthetic_multiple_crossings.json').write_text(json.dumps(sample, indent=2)+'\n')
print('Generated two clearly labeled synthetic fixtures')
