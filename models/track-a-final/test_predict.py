"""Self-test of models/track-a-final (no training, no simulator, nothing outside this folder is written).

Checks: the weight-file hashes; predict.py reproduces example_expected_raw.csv, which was computed with the training
code's own inference (circuit_torch.inference.Ensemble) on the original files; the gating rule; gradients reach the
inputs; bad inputs are refused; the command line writes the expected file and refuses to overwrite it.

    python models/track-a-final/test_predict.py
"""
import csv
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from predict import FEATURES, OUTPUTS, load_models, main, read_designs  # noqa: E402

RTOL = 1e-9


def close(a, b, atol=1e-12):
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=atol)


def run():
    models = load_models()                      # raises if a SHA-256 differs from manifest.json
    ids, rows = read_designs(HERE / 'example_inputs.csv')
    with (HERE / 'example_expected_raw.csv').open(newline='') as f:
        expected = list(csv.DictReader(f))
    assert [e['design_id'] for e in expected] == ids

    x = torch.tensor(rows, dtype=torch.float64)
    p_op, p_ac, y = models.raw(x)
    for i, e in enumerate(expected):
        assert close(float(p_op[i]), float(e['p_op'])), f'{ids[i]} p_op'
        assert close(float(p_ac[i]), float(e['p_ac'])), f'{ids[i]} p_ac'
        for j, k in enumerate(OUTPUTS):
            assert close(float(y[i, j]), float(e[k])), f'{ids[i]} {k}'

    for t_op, t_ac in ((0.5, 0.5), (0.9, 0.9)):
        for i, p in enumerate(models.predict(rows, t_op, t_ac)):
            assert p['op_pass'] == (float(p_op[i]) >= t_op)
            assert (p['p_ac'] is None) == (not p['op_pass'])
            both = p['op_pass'] and float(p_ac[i]) >= t_ac
            assert bool(p['ac_pass']) == both and (p['performance'] is None) == (not both)

    xg = x.clone().requires_grad_(True)
    _, _, yg = models.raw(xg)
    yg[:, 0].sum().backward()
    assert xg.grad is not None and xg.grad.shape == x.shape and torch.isfinite(xg.grad).all()

    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / 'bad.csv'
        bad.write_text(','.join(FEATURES) + '\n' + ','.join(['1'] * 9 + ['-5']) + '\n')
        try:
            read_designs(bad)
            raise AssertionError('a negative input was accepted')
        except ValueError:
            pass
        out = Path(d) / 'pred.csv'
        main(['--input', str(HERE / 'example_inputs.csv'), '--output', str(out)])
        with out.open(newline='') as f:
            written = list(csv.DictReader(f))
        assert [r['design_id'] for r in written] == ids
        for r, e in zip(written, expected):
            assert close(float(r['p_op']), float(e['p_op']))
            if r['ac_pass'] == '1':
                assert all(close(float(r[k]), float(e[k])) for k in OUTPUTS)
            else:
                assert all(r[k] == '' for k in OUTPUTS)
        try:
            main(['--input', str(HERE / 'example_inputs.csv'), '--output', str(out)])
            raise AssertionError('an existing output file was overwritten')
        except SystemExit:
            pass
    return len(ids)


if __name__ == '__main__':
    n = run()
    print(f'track-a-final self-test passed: 3 hashes, {n} example designs reproduced (rtol {RTOL}), gating, '
          f'gradients, input checks, command line')
