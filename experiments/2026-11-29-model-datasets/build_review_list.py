"""One review list for the new datasets' open questions (2026-11-29).

All three open points of build_model_datasets.py go to manual review: gain peaking among AC accepts, earlier
peaking rejects that the new rules keep, and the 191 suspect-phase variants.

Train/val only (test is counted, never listed). Four groups, one per variant:
  1 AC accept, |A| rises before the crossing                       ac_acceptable = 1 and a rise of |A| above an
                                                                   earlier minimum before the first 0 dB crossing
                                                                   (round-1 measure, 1e-6 dB floor), not in group 2
  2 ... and rejected in the peaking review                          as 1, and the earlier peaking review rejected it
  3 regressor row only (8 < GM < 12 dB), rejected in the review    a regressor row of the gm8 dataset that the
                                                                   earlier peaking review rejected (review rounds 1-3,
                                                                   phase rule, steep-drop rule) and an AC reject
  4 suspect phase response (AC reject)                             reject reason suspect_phase_response
"Earlier peaking rejects that the new rules keep" = groups 2 + 3 (156); "gain peaking among AC accepts" = groups
1 + 2 (100); "suspect-phase variants" = group 4 (172 train/val of the 191; 19 are test).
Decisions: accept, reject, or reject_keep_regressor (an AC reject that
stays in the regressor set; refused for suspect-phase variants, which have no trusted PM).
Each entry carries the round-1 bump (if any), the gain margin, the AC label and reasons, regressor membership, the
earlier review state and the steepest phase drop before the crossing (flag_phase_change.measure).
Writes (refuses to overwrite): experiments/2026-11-28-peaking-review/candidates_dataset_review.json (decisions then
go to review_decisions_dataset_review.jsonl). It replaces candidates_ac_peaking.json (groups 1 + 2 only), which was
deleted unused.

  .venv/Scripts/python experiments/2026-11-29-model-datasets/build_review_list.py
"""
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_model_datasets as bm  # noqa: E402  (paths, hashing, review state; same experiment)
from build_model_datasets import AC, GEN, REG, REVIEW, RISE_FLOOR_DB, TRAINVAL, r1, review_state, sha  # noqa: E402
sys.path.insert(0, str(REVIEW))
from flag_phase_change import measure  # noqa: E402

OUT = REVIEW / 'candidates_dataset_review.json'
REJECTED = ('round 1: you rejected it (peaking)', 'round 2: you rejected it', 'round 3: you rejected it',
            'rejected by the phase rule (round 2), not by you', 'rejected by the steep-drop rule (round 2), not by you')
G1, G2 = 'AC accept, |A| rises before the crossing', 'AC accept, |A| rises before the crossing, rejected in the peaking review'
G3, G4 = 'regressor row only (8 < GM < 12 dB), rejected in the peaking review', 'suspect phase response (AC reject)'
PRETTY = {'gm_below_12db': 'GM < 12 dB', 'pm_below_0deg': 'PM < 0°', 'multiple_crossing': 'multiple crossing',
          'near_multiple_crossing': 'near-multiple crossing', 'suspect_phase_response': 'suspect phase response'}


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; built once and never overwritten.')
    for d, f in ((AC, 'ml/classifier.jsonl'), (REG, 'ml/regressor.jsonl')):
        man = json.loads((d / ('manifest.json' if d == AC else 'pool_manifest.json')).read_text())
        assert sha(d / f) == man['files_sha256'][f], f'{d.name}/{f} changed'
    ac = {}
    for line in bm.lines(AC / 'ml/classifier.jsonl'):
        r = json.loads(line)
        ac[r['sample_id']] = r
    reg = {json.loads(ln)['sample_id'] for ln in bm.lines(REG / 'ml/regressor.jsonl')}
    state = review_state()
    review_rejected = {i for i, r in ac.items() if r['split'] in TRAINVAL and i in reg and state(i) in REJECTED}
    suspect = {i for i, r in ac.items() if 'suspect_phase_response' in r['reject_reasons']}
    old = json.loads((REVIEW / 'candidates.json').read_text(encoding='utf-8'))

    saved, r1.MIN_RISE_DB = r1.MIN_RISE_DB, RISE_FLOOR_DB
    cands, test_counts = [], Counter()
    try:
        for tag, rid in r1.RUNS.items():
            npath, vpath = GEN / rid / 'compensation/normalized.jsonl', GEN / rid / 'compensation/validated.jsonl'
            assert npath.stat().st_size == old['sources'][tag]['normalized_bytes']
            with open(npath, 'rb') as nf, open(vpath, encoding='utf-8') as vf:
                while True:
                    offset = nf.tell()
                    nline = nf.readline()
                    if not nline:
                        break
                    vline = vf.readline()
                    pid = f"{tag}-{json.loads(nline[:200].split(b',')[0] + b'}')['sample_id']}"
                    a = ac[pid]
                    if not (a['ac_acceptable'] or pid in review_rejected or pid in suspect):
                        continue
                    n, v = json.loads(nline), json.loads(vline)
                    assert f"{tag}-{n['sample_id']}" == pid and n['sample_id'] == v['sample_id'] and n['split'] == a['split']
                    f, g = np.asarray(n['ac']['frequency_hz']), np.asarray(n['ac']['gain_real']) + 1j * np.asarray(n['ac']['gain_imag'])
                    b, _ = r1.bump(f, g)
                    if pid in suspect:
                        group = G4
                    elif a['ac_acceptable'] and b is not None:
                        group = G2 if pid in review_rejected else G1
                    elif pid in review_rejected:
                        assert not a['ac_acceptable'] and 8 < a['gain_margin_db'] < 12
                        group = G3
                    else:
                        continue
                    if n['split'] == 'test':                    # counted, never listed
                        test_counts[group] += 1
                        continue
                    m = measure(f, g)
                    first = v['unity_crossings'][0]['frequency_hz']
                    if b is not None:
                        assert first > b['peak_hz']
                        b.update(first_crossing_hz=first, crossing_over_peak=first / b['peak_hz'])
                    met, pmd = v['metrics'], v['metrics']['phase_margin_deg']
                    gm = a['gain_margin_db']
                    rows = [['Gain margin', f'{gm:.1f} dB' if gm is not None else 'none (phase never reaches −180°)'],
                            ['AC label', 'accept' if a['ac_acceptable'] else
                             'reject: ' + ', '.join(PRETTY[x] for x in a['reject_reasons'])],
                            ['Regressor row', 'yes' if pid in reg else 'no'],
                            ['Phase drop before crossing',
                             'none (the phase rises)' if m['s_pre_deg_per_sample'] <= 0 else
                             f"steepest {40 * m['s_pre_deg_per_sample']:.0f}°/decade"
                             + (', centred before the crossing' if m['centred_before'] else '')]]
                    if group == G4:
                        pq = v.get('phase_quality') or {}
                        rows += [['Measured PM (untrusted)', f"{pmd['measured_value_deg']:.0f}°"],
                                 ['Max phase, 20 dB down', f"{pq['max_phase_deg_after_gain_drop']:.0f}°"
                                  if pq.get('max_phase_deg_after_gain_drop') is not None else '—']]
                    else:
                        rows.append(['Earlier peaking review', state(pid)])
                    cands.append({
                        'sample_id': pid, 'split': n['split'], 'source': tag, 'design_id': f"{tag}-{n['design_id']}",
                        'compensation_id': n['compensation_id'], 'variant_kind': n['sampling_metadata']['kind'],
                        'alpha': n['sampling_metadata']['alpha'], 'inputs': {k: n['inputs'][k] for k in r1.INPUTS},
                        'stability_status': v['stability_status'], 'regressor_row': pid in reg,
                        'gain_db': met['gain_db']['value'], 'ugbw_hz': first,
                        'pm_deg': pmd['value'] if pmd['trusted'] else None, 'pm_measured_deg': pmd.get('measured_value_deg'),
                        'crossings_hz': [c['frequency_hz'] for c in v['unity_crossings']],
                        'gate': ('passes (regressor row)' if group != G4 else
                                 f"fails: {v['stability_status']} (the phase rises again after the gain drops)"),
                        'regressor_possible': group != G4,          # a suspect-phase variant has no trusted PM
                        'group': group, 'extra_rows': rows, 'score': b['rise_db'] if b else 0.0, 'bump': b,
                        'trace': {'source': tag, 'offset': offset, 'source_sample_id': n['sample_id']}})
    finally:
        r1.MIN_RISE_DB = saved
    by = Counter(c['group'] for c in cands)
    assert by[G1] + by[G2] == 100 and by[G2] + by[G3] == len(review_rejected) == 156 and by[G4] == 172, by
    cands.sort(key=lambda c: ([G1, G2, G3, G4].index(c['group']), -c['score']))
    OUT.write_text(json.dumps({
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), 'round': 'dataset-review',
        'title': 'Dataset review: gain peaking, earlier peaking rejects, suspect phase',
        'hint': 'train/val variants for the dataset review, in four groups (filter "Group").',
        'decisions': ['accept', 'reject', 'reject_keep_regressor'],
        'decision_help': ('Accept = acceptable design: keep it where the new rules put it (for a suspect-phase variant: '
                          'the response is acceptable, so not an AC reject). Reject = bad design: an AC reject, and '
                          'out of the regressor. Reject, keep in regressor = an AC reject that stays in the regressor '
                          'set, so the two sets overlap (not possible for a suspect-phase variant: no trusted PM). '
                          'For the regressor-only group, Accept and Reject-keep give the same result.'),
        'rule': 'groups 1-4 of build_review_list.py (see its docstring)', 'group_name': 'Group',
        'score_name': 'Peak − valley', 'score_unit': 'dB', 'score_default_min': 0, 'min_rise_db': 0,
        'splits': list(TRAINVAL), 'sources': old['sources'], 'n': len(cands),
        'groups': dict(by), 'test_counts_only': dict(test_counts), 'candidates': cands},
        separators=(',', ':'), ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'n': len(cands), 'groups': dict(by), 'test_counts_only': dict(test_counts)}, indent=1,
                     ensure_ascii=True))


if __name__ == '__main__':
    main()
