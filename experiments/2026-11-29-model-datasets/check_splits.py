"""Split-integrity check for the current datasets (2026-11-29).

Read-only; counts only (no test value is printed). For the OP classifier, the AC classifier (rev1) and the regressor
(rev1), all splits and train/val copies:
  1  every design id lies in exactly one split (all compensation variants of a design share it)
  2  each design's split equals its split in the source run (run ml/classifier.jsonl, design level)
  3  every variant row's split equals its design's OP-classifier split, and every variant belongs to an OP-valid design
  4  the train/val copies contain no test row
  5  no transistor design (7 inputs) and no variant (10 inputs) appears with identical input values in two splits under
     different ids (inputs rounded to 1e-9)
Writes split_check.json (refuses to overwrite) and exits non-zero if any check fails.

  .venv/Scripts/python experiments/2026-11-29-model-datasets/check_splits.py
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / 'data/generated'
OUT = HERE / 'split_check.json'
RUNS = {'v2': '20261108T132003Z_360d9d22a8', 'v3': '20261120T152713Z_30699bbeb2', 'v4w': '20261123T152717Z_1151181639',
        'v4l': '20261123T153721Z_64675da195', 'v5a': '20261125T180702Z_c0e3b296d1'}
TRANSISTOR = ['W1_um', 'L1_um', 'W2_um', 'L2_um', 'W3_um', 'L3_um', 'Ibias_uA']
VARIANT = TRANSISTOR + ['C0_pF', 'C1_pF', 'R0_ohm']
AC, REG = 'acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1', 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8_rev1'
DATASETS = {   # name: (file, design key, unit)
    'OP classifier': (f'{REG}/ml/classifier.jsonl', 'sample_id', 'design'),
    'OP classifier, train/val copy': (f'{REG}_trainval/ml/classifier.jsonl', 'sample_id', 'design'),
    'AC classifier': (f'{AC}/ml/classifier.jsonl', 'design_id', 'variant'),
    'AC classifier, train/val copy': (f'{AC}_trainval/ml/classifier.jsonl', 'design_id', 'variant'),
    'Regressor': (f'{REG}/ml/regressor.jsonl', 'design_id', 'variant'),
    'Regressor, train/val copy': (f'{REG}_trainval/ml/regressor.jsonl', 'design_id', 'variant'),
}


def rows(rel):
    return [json.loads(ln) for ln in (GEN / rel).read_text(encoding='utf-8').splitlines()]


def duplicates(rs, keys, idkey):
    split, ids = defaultdict(set), defaultdict(set)
    for r in rs:
        k = tuple(round(float(r['inputs'][x]), 9) for x in keys)
        split[k].add(r['split'])
        ids[k].add(r[idkey])
    return {'distinct_input_vectors': len(split), 'identical_inputs_in_more_than_one_split': sum(len(s) > 1 for s in split.values()),
            'identical_inputs_under_more_than_one_id': sum(len(i) > 1 for i in ids.values())}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; built once and never overwritten.')
    source = {}
    for tag, rid in RUNS.items():
        for ln in (GEN / rid / 'ml/classifier.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(ln)
            assert f'{tag}-{r["sample_id"]}' not in source
            source[f'{tag}-{r["sample_id"]}'] = r['split']
    op = {r['sample_id']: r for r in rows(DATASETS['OP classifier'][0])}
    report, failures = {'source_run_designs': dict(Counter(source.values())), 'datasets': {}}, []
    for name, (rel, key, unit) in DATASETS.items():
        rs = rows(rel)
        by = defaultdict(set)
        for r in rs:
            by[r[key]].add(r['split'])
        res = {'file': rel, 'rows': len(rs), 'designs': len(by), 'rows_by_split': dict(Counter(r['split'] for r in rs)),
               'designs_in_more_than_one_split': sum(len(s) > 1 for s in by.values()),
               'designs_whose_split_differs_from_the_source_run': sum(source.get(d) not in s for d, s in by.items()),
               'test_rows': sum(r['split'] == 'test' for r in rs) if 'train/val' in name else None}
        if unit == 'variant':
            res['variant_rows_whose_split_differs_from_their_design_op_row'] = sum(
                op[r['design_id']]['split'] != r['split'] for r in rs)
            res['variant_rows_of_op_invalid_designs'] = sum(op[r['design_id']]['op_label'] != 1 for r in rs)
            res['duplicates_10_inputs'] = duplicates(rs, VARIANT, 'sample_id')
            res['duplicates_7_transistor_inputs_across_designs'] = duplicates(rs, TRANSISTOR, key)
        else:
            res['duplicates_7_transistor_inputs'] = duplicates(rs, TRANSISTOR, 'sample_id')
        bad = [k for k, v in res.items() if isinstance(v, int) and k not in ('rows', 'designs') and v] + [
            f'{k}.{kk}' for k, v in res.items() if isinstance(v, dict) and k.startswith('duplicates')
            for kk, vv in v.items() if kk != 'distinct_input_vectors' and vv]
        if res['test_rows']:
            bad.append('test_rows')
        res['pass'] = not bad
        failures += [f'{name}: {b}' for b in bad]
        report['datasets'][name] = res
    report['all_pass'] = not failures
    report['failures'] = failures
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    for name, res in report['datasets'].items():
        print(f"{'PASS' if res['pass'] else 'FAIL'}  {name}: {res['rows']} rows, {res['designs']} designs, {res['rows_by_split']}")
    print('all pass' if not failures else f'FAILURES: {failures}')
    sys.exit(0 if not failures else 1)


if __name__ == '__main__':
    main()
