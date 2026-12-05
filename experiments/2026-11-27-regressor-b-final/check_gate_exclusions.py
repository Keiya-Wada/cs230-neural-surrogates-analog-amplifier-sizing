"""Check that no variant excluded by the measurement gate (multiple unity crossings, PM out of bounds, suspect phase)
is a row of any regressor table used by model B: the train/val copy (training and validation) and the full pool's
test rows (the 2026-11-27 test evaluation).

Reads each source run's compensation/validated.jsonl (every line, test designs included, because the test rows must be
checked too) and compares by (run_id, source_sample_id). Only aggregate counts by split are written; no per-design
result. Also checks, for every regressor row, that its validated record has status single_crossing_phase_margin_available,
exactly one stored unity crossing and all four metrics trusted. Trains, simulates and evaluates nothing.
Writes gate_exclusion_check.json.

  .venv/Scripts/python experiments/2026-11-27-regressor-b-final/check_gate_exclusions.py
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT / 'data/generated'
FULL, TRAINVAL = GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800', GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_trainval'
PASS = 'single_crossing_phase_margin_available'
METRICS = ('gain_db', 'ugbw_hz', 'phase_margin_deg', 'power_w')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def main():
    pool = json.loads((FULL / 'pool_manifest.json').read_text())
    runs = {tag: v['run_id'] for tag, v in pool['sources'].items()}
    man = json.loads((HERE / 'freeze_manifest.json').read_text())
    sel = json.loads((HERE / 'regressor_selection.json').read_text())
    # the tables checked are the ones the frozen model was trained / tested on
    assert sha(TRAINVAL / 'ml/regressor.jsonl') == sel['dataset_hashes']['regressor.jsonl']
    test_res = json.loads((HERE / 'test_metrics.json').read_text())
    assert sha(FULL / 'ml/regressor.jsonl') == test_res['test_source_files_sha256']['ml/regressor.jsonl']

    split_of = {r['sample_id']: r['split'] for r in read_jsonl(FULL / 'ml/classifier.jsonl')}  # pooled design id -> split
    status, n_cross, trusted = {}, {}, {}
    for tag, run_id in runs.items():
        for r in read_jsonl(GEN / run_id / 'compensation/validated.jsonl'):
            key = (run_id, r['sample_id'])
            status[key] = r['stability_status']
            n_cross[key] = len(r.get('unity_crossings') or [])
            trusted[key] = all(r['metrics'][m].get('trusted') for m in METRICS)
    excluded = {k for k, s in status.items() if s != PASS}

    def tag_of(run_id):
        return next(t for t, r in runs.items() if r == run_id)

    excl_by_split = Counter()
    for run_id, sid in excluded:
        design = f"{tag_of(run_id)}-{sid.rsplit('_comp_', 1)[0]}"
        excl_by_split[(split_of[design], status[(run_id, sid)])] += 1

    out = {'question': 'are gate-excluded variants (multiple crossings etc.) used in model B training, validation or test?',
           'variants_with_a_gate_record': len(status), 'gate_status_counts': dict(Counter(status.values())),
           'excluded_variants_by_split_and_status': {f'{s} / {st}': n for (s, st), n in sorted(excl_by_split.items())},
           'tables': {}}
    for name, path, splits in (('trainval_copy (training + validation)', TRAINVAL / 'ml/regressor.jsonl', ('train', 'val')),
                               ('full_pool test rows (test evaluation)', FULL / 'ml/regressor.jsonl', ('test',))):
        rows = [r for r in read_jsonl(path) if r['split'] in splits]
        keys = [(r['run_id'], r['source_sample_id']) for r in rows]
        res = {}
        for s in splits:
            ks = [k for k, r in zip(keys, rows) if r['split'] == s]
            res[s] = {'rows': len(ks),
                      'rows_without_gate_record': sum(k not in status for k in ks),
                      'rows_that_are_gate_excluded': sum(k in excluded for k in ks),
                      'rows_with_status_multiple_crossings': sum(status.get(k) == 'ambiguous_multiple_crossings' for k in ks),
                      'rows_with_more_than_one_stored_crossing': sum(n_cross.get(k, 0) > 1 for k in ks),
                      'rows_with_exactly_one_stored_crossing': sum(n_cross.get(k) == 1 for k in ks),
                      'rows_with_all_four_metrics_trusted': sum(bool(trusted.get(k)) for k in ks),
                      'rows_with_measurement_valid_flag': sum(bool(r['validation']['measurement_valid'])
                                                              for k, r in zip(keys, rows) if r['split'] == s)}
        out['tables'][name] = {'file': str(path.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha(path), 'by_split': res}
    # classifier rows are per design (OP label only): count designs that own at least one excluded variant
    owner = Counter()
    for run_id, sid in excluded:
        owner[f"{tag_of(run_id)}-{sid.rsplit('_comp_', 1)[0]}"] += 1
    out['classifier_note'] = ('the classifier is trained on design rows with the OP label only (no AC data). Designs that own '
                              'an excluded variant are in it as OP-valid designs; the excluded variants themselves are not.')
    out['designs_owning_an_excluded_variant_by_split'] = dict(Counter(split_of[d] for d in owner))
    ok = all(v['rows_without_gate_record'] == 0 and v['rows_that_are_gate_excluded'] == 0
             and v['rows_with_more_than_one_stored_crossing'] == 0 and v['rows_with_exactly_one_stored_crossing'] == v['rows']
             and v['rows_with_all_four_metrics_trusted'] == v['rows'] and v['rows_with_measurement_valid_flag'] == v['rows']
             for t in out['tables'].values() for v in t['by_split'].values())
    out['all_checks_pass'] = ok
    out['ensemble_sha256'] = man['ensemble_sha256']
    (HERE / 'gate_exclusion_check.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
