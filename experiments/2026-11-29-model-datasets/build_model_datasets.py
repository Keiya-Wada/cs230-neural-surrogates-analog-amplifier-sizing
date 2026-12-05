"""New datasets for the three models: OP classifier, AC classifier and regressor (2026-11-29).

Requested rules: the OP classifier dataset is unchanged; the AC classifier covers every OP-valid variant and
flags PM < 0, GM < 12 dB and (near) multiple crossings as rejects, with gain peaking before the first crossing sent
for manual review; the regressor keeps OP-valid variants with no (near) multiple crossing and GM > 8 dB.

Inputs (hashes checked against their manifests; no simulation):
  margins_nmcnr_v2_v3_v4edges_v5a_12800        one row per variant of an OP-valid design (34,586), with GM and PM
  pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5  policy 2.4.0 pool: design-level OP rows, regressor rows that pass
                                               2.4.0, per-variant 2.3.0 / 2.4.0 outcomes (ac_validation.jsonl)
Definitions:
  GM  gain_margin_db: -|A| at the first -180 deg phase crossing; null when the sweep never reaches -180 deg (then
      above any limit: the phase stays above -148 deg up to 1 GHz in every gate-passing case)
  PM  phase_margin_deg: the validator's trusted PM (policy 2.3.0); null where the variant fails the gate
AC classifier (label ac_acceptable; one row per OP-valid variant, every split):
  0 (reject) for each of these reasons, all recorded in reject_reasons:
    multiple_crossing        more than one 0 dB crossing (2.3.0 status ambiguous_multiple_crossings)
    near_multiple_crossing   policy 2.4.0 near-multiple-crossing rule (near, or unresolved by the sweep)
    pm_below_0deg            PM < 0 deg
    gm_below_12db            GM < 12 dB
    suspect_phase_response   the phase rises again after the gain has dropped (2.3.0 statuses
                             phase_margin_out_of_bounds and suspect_phase_response: no trusted PM; typical of
                             right-half-plane open-loop poles). Not in the review list; such a variant cannot be
                             labelled acceptable, so it is a reject with its own reason (the 2.4.0 AC-quality
                             dataset left these out)
  1 (accept) otherwise.
Regressor: the 2.4.0 pool's regressor rows (single crossing, no near-multiple crossing, trusted PM) with GM > 8 dB,
  byte copies in the original order; ml/classifier.jsonl and validated/samples.jsonl are byte copies (the OP
  classifier's data, unchanged).
Review list: train/val variants with ac_acceptable = 1 whose |A| rises anywhere before the first 0 dB crossing
  (round-1 measure find_candidates.bump with the 0.5 dB floor lowered to RISE_FLOOR_DB, a numerical floor), written
  for review_app.py; test variants are counted only.
Writes (refuses to overwrite):
  data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12{,_trainval}/     AC classifier
  data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8{,_trainval}/   regressor (+ the OP classifier rows)
  experiments/2026-11-29-model-datasets/datasets_report.json
  experiments/2026-11-28-peaking-review/candidates_ac_peaking.json              review list (train/val); superseded
                                         by build_review_list.py's combined list and deleted unused (2026-11-29)

  .venv/Scripts/python experiments/2026-11-29-model-datasets/build_model_datasets.py
"""
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEN = ROOT / 'data/generated'
REVIEW = ROOT / 'experiments/2026-11-28-peaking-review'
sys.path.insert(0, str(REVIEW))
import find_candidates as r1  # noqa: E402  (round-1 bump measure, reused unchanged)

MARGINS = GEN / 'margins_nmcnr_v2_v3_v4edges_v5a_12800'
POOL = GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5'
POOL_TV = GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_trainval'
AC, AC_TV = GEN / 'acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12', GEN / 'acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_trainval'
REG, REG_TV = GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8', GEN / 'pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8_trainval'
REPORT, CANDS = HERE / 'datasets_report.json', REVIEW / 'candidates_ac_peaking.json'
AC_GM_MIN_DB, REG_GM_MIN_DB, PM_MIN_DEG = 12.0, 8.0, 0.0
RISE_FLOOR_DB = 1e-6          # numerical floor, as in the 2.4.0 near-crossing rule
SPLITS, TRAINVAL = ('train', 'val', 'test'), ('train', 'val')
PASS = 'single_crossing_phase_margin_available'
SUSPECT = ('phase_margin_out_of_bounds', 'suspect_phase_response')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def lines(path):
    return path.read_text(encoding='utf-8').splitlines()


def write_lines(path, ls):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        for line in ls:
            fh.write(line + '\n')


def reasons_for(row, acv):
    s3, s4 = acv['v2_3']['stability_status'], acv['v2_4']['stability_status']
    gm, pm = row['gain_margin_db'], row['phase_margin_deg']
    out = []
    if s3 == 'ambiguous_multiple_crossings':
        out.append('multiple_crossing')
    if s4 in ('near_multiple_crossing', 'near_multiple_crossing_unresolved'):
        out.append('near_multiple_crossing')
    if s3 in SUSPECT:
        out.append('suspect_phase_response')
    if pm is not None and pm < PM_MIN_DEG:
        out.append('pm_below_0deg')
    if gm is not None and gm < AC_GM_MIN_DB:
        out.append('gm_below_12db')
    return out


def review_state():
    """Earlier peaking-review state of a train/val variant (round 1, the merged round-2 flag, round-3 decisions)."""
    def latest(path):
        cur = {}
        for line in lines(path):
            if line.strip():
                d = json.loads(line)
                cur.pop(d['sample_id'], None) if d['decision'] == 'clear' else cur.__setitem__(d['sample_id'], d['decision'])
        return cur
    flag = {r['sample_id']: r['flag'] for r in csv.DictReader((REVIEW / 'peaking_flags_after_round2.csv').open())}
    rd3 = latest(REVIEW / 'review_decisions_round3.jsonl')

    def state(i):
        if i in rd3:
            return f'round 3: you {"rejected" if rd3[i] == "reject" else "accepted"} it'
        f = flag.get(i)
        return {None: 'not flagged by the peaking review', 'reject: owner, round 1': 'round 1: you rejected it (peaking)',
                'reject: owner, round 2': 'round 2: you rejected it',
                'reject: phase rule': 'rejected by the phase rule (round 2), not by you',
                'reject: steep drop right before the first crossing':
                    'rejected by the steep-drop rule (round 2), not by you',
                'uncertain: owner review, round 3': 'in round 3, not yet decided'}[f]
    return state


def main():
    for p in (AC, AC_TV, REG, REG_TV, REPORT, CANDS):
        if p.exists():
            raise SystemExit(f'{p} exists; built once and never overwritten.')
    mman = json.loads((MARGINS / 'manifest.json').read_text())
    assert sha(MARGINS / 'ml/classifier.jsonl') == mman['files_sha256']['ml/classifier.jsonl'], 'margins dataset changed'
    for d in (POOL, POOL_TV):
        pman = json.loads((d / 'pool_manifest.json').read_text())
        for f, h in pman['files_sha256'].items():
            assert sha(d / f) == h, f'{d.name}/{f} changed'
    pman = json.loads((POOL / 'pool_manifest.json').read_text())

    acv = {}
    for line in lines(POOL / 'compensation/ac_validation.jsonl'):
        r = json.loads(line)
        acv[r['sample_id']] = r
    mrows = lines(MARGINS / 'ml/classifier.jsonl')
    assert len(mrows) == len(acv)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    state = review_state()

    # ---------------------------------------------------------------- AC classifier
    ac_lines, info = [], {}
    for line in mrows:
        row = json.loads(line)
        a = acv[row['sample_id']]
        assert a['split'] == row['split'] and a['v2_3']['stability_status'] == row['stability_status']
        rs = reasons_for(row, a)
        info[row['sample_id']] = {'split': row['split'], 'reasons': rs, 'gm': row['gain_margin_db'],
                                  'pm': row['phase_margin_deg'], 'design': row['design_id']}
        extra = {'stability_status_v2_4': a['v2_4']['stability_status'], 'ac_acceptable': int(not rs), 'reject_reasons': rs}
        assert line.endswith('}') and not set(extra) & set(row)
        ac_lines.append((row['split'], line[:-1] + ',' + json.dumps(extra, separators=(',', ':'))[1:]))

    def ac_counts(kept):
        out = {}
        for s in kept:
            v = [x for x in info.values() if x['split'] == s]
            out[s] = {'rows': len(v), 'designs': len({x['design'] for x in v}),
                      'accept': sum(not x['reasons'] for x in v), 'reject': sum(bool(x['reasons']) for x in v),
                      'reject_by_reason': dict(Counter(r for x in v for r in x['reasons'])),
                      'reject_by_reason_combination': dict(Counter(' + '.join(x['reasons']) for x in v if x['reasons']))}
        return out
    label = ('ac_acceptable = 0 (reject) if any of: more than one 0 dB crossing; the policy 2.4.0 near-multiple-crossing '
             'rule (near or unresolved); PM < 0 deg; GM < 12 dB; a suspect phase response (2.3.0 phase_margin_out_of_bounds'
             ' or suspect_phase_response: the phase rises again after the gain drops, no trusted PM). 1 (accept) '
             'otherwise. reject_reasons lists every reason that applies.')
    for out, kept in ((AC, SPLITS), (AC_TV, TRAINVAL)):
        write_lines(out / 'ml/classifier.jsonl', [ln for s, ln in ac_lines if s in kept])
        (out / 'manifest.json').write_text(json.dumps({
            'kind': 'ac_classifier_dataset', 'created_utc': now, 'kept_splits': list(kept),
            'request': 'owner 2026-11-29: AC classifier over all OP-valid variants; rejects = PM < 0, GM < 12 dB or '
                       '(near) multiple crossing',
            'features': mman['features'], 'label_key': 'ac_acceptable', 'label': label,
            'thresholds': {'gm_min_db': AC_GM_MIN_DB, 'pm_min_deg': PM_MIN_DEG,
                           'near_multiple_crossing_margin_db': pman['policy']['effective_rule']['margin_db']},
            'definitions': {k: mman['labels'][k] for k in ('gain_margin_db', 'phase_margin_deg')},
            'unit': 'one row per simulated compensation variant of an OP-valid design (all of them)',
            'split_policy': pman['split_policy'],
            'source_datasets': {
                'rows': {'dir': MARGINS.name, 'classifier_sha256': mman['files_sha256']['ml/classifier.jsonl'],
                         'note': 'every source field byte-identical; three keys appended'},
                'policy_2_4_outcomes': {'dir': POOL.name, 'ac_validation_sha256': pman['files_sha256'][
                    'compensation/ac_validation.jsonl'], 'policy': pman['policy']}},
            'counts': ac_counts(kept),
            'files_sha256': {'ml/classifier.jsonl': sha(out / 'ml/classifier.jsonl')},
            'script': 'experiments/2026-11-29-model-datasets/build_model_datasets.py',
            'note': 'the test split is physically removed here' if out == AC_TV else
                    'includes the test split (labels by the fixed rule); only aggregate counts were looked at'},
            indent=2) + '\n')

    # ---------------------------------------------------------------- regressor (+ OP classifier rows, unchanged)
    reg_src = lines(POOL / 'ml/regressor.jsonl')
    reg_keep, dropped = [], Counter()
    for line in reg_src:
        r = json.loads(line)
        x = info[r['sample_id']]
        assert x['pm'] is not None and r['validation']['regressor_eligible']
        if x['gm'] is None or x['gm'] > REG_GM_MIN_DB:
            assert x['pm'] >= PM_MIN_DEG
            reg_keep.append((r['split'], r['design_id'], line))
        else:
            dropped[r['split']] += 1
    cls_src, val_src = lines(POOL / 'ml/classifier.jsonl'), lines(POOL / 'validated/samples.jsonl')
    split_of = {json.loads(ln)['sample_id']: json.loads(ln)['split'] for ln in cls_src}
    for out, kept in ((REG, SPLITS), (REG_TV, TRAINVAL)):
        write_lines(out / 'ml/regressor.jsonl', [ln for s, _, ln in reg_keep if s in kept])
        write_lines(out / 'ml/classifier.jsonl', [ln for ln in cls_src if json.loads(ln)['split'] in kept])
        write_lines(out / 'validated/samples.jsonl', [ln for ln in val_src if split_of[json.loads(ln)['sample_id']] in kept])
        files = {f: sha(out / f) for f in ('ml/classifier.jsonl', 'ml/regressor.jsonl', 'validated/samples.jsonl')}
        src = POOL if out == REG else POOL_TV
        src_files = json.loads((src / 'pool_manifest.json').read_text())['files_sha256']
        for f in ('ml/classifier.jsonl', 'validated/samples.jsonl'):        # the OP classifier's data, unchanged
            assert files[f] == src_files[f], f'{out.name}/{f} differs from {src.name}'
        counts = {}
        for s in kept:
            rows_s = [d for sp, d, _ in reg_keep if sp == s]
            designs_before = {json.loads(ln)['design_id'] for ln in reg_src if json.loads(ln)['split'] == s}
            counts[s] = {'regressor_rows': len(rows_s), 'regressor_designs': len(set(rows_s)),
                         'rows_before_gm_limit': sum(1 for ln in reg_src if json.loads(ln)['split'] == s),
                         'rows_removed_gm_at_or_below_8db': dropped[s],
                         'designs_that_lose_every_row': len(designs_before - set(rows_s)),
                         'op_classifier_designs': sum(1 for v in split_of.values() if v == s)}
        (out / 'pool_manifest.json').write_text(json.dumps({
            'kind': 'regressor_pool', 'created_utc': now, 'kept_splits': list(kept),
            'request': 'owner 2026-11-29: regressor rows = OP-valid variants with no (near) multiple crossing and '
                       'GM > 8 dB; OP classifier dataset unchanged',
            'rule': 'the policy 2.4.0 regressor rows (single 0 dB crossing, no near-multiple crossing, trusted PM) whose '
                    'gain margin (first -180 deg crossing) is above 8 dB; a variant whose sweep never reaches -180 deg '
                    'counts as above the limit',
            'gm_min_db_exclusive': REG_GM_MIN_DB, 'policy': pman['policy'],
            'files': {'ml/regressor.jsonl': f'byte copies of the {src.name} regressor rows that meet the rule, in the '
                                            'original order',
                      'ml/classifier.jsonl': f'byte copy of {src.name} (design-level OP labels: the OP classifier '
                                             'dataset, unchanged)',
                      'validated/samples.jsonl': f'byte copy of {src.name}'},
            'source_pool': {'dir': src.name, 'files_sha256': src_files},
            'gain_margin_source': {'dir': MARGINS.name, 'classifier_sha256': mman['files_sha256']['ml/classifier.jsonl']},
            'split_policy': pman['split_policy'], 'counts': counts, 'files_sha256': files,
            'script': 'experiments/2026-11-29-model-datasets/build_model_datasets.py',
            'note': 'the test split is physically removed here' if out == REG_TV else
                    'includes the test split; only aggregate counts were looked at'}, indent=2) + '\n')

    # ---------------------------------------------------------------- review list: AC-accepted variants with a rise
    old = json.loads((REVIEW / 'candidates.json').read_text(encoding='utf-8'))
    saved, r1.MIN_RISE_DB = r1.MIN_RISE_DB, RISE_FLOOR_DB
    cands, test_rises, sources = [], Counter(), {}
    try:
        for tag, rid in r1.RUNS.items():
            npath, vpath = GEN / rid / 'compensation/normalized.jsonl', GEN / rid / 'compensation/validated.jsonl'
            s = old['sources'][tag]
            assert npath.stat().st_size == s['normalized_bytes'] and sha(npath) == s['normalized_sha256']
            sources[tag] = s
            with open(npath, 'rb') as nf, open(vpath, encoding='utf-8') as vf:
                while True:
                    offset = nf.tell()
                    nline = nf.readline()
                    if not nline:
                        break
                    n, v = json.loads(nline), json.loads(vf.readline())
                    pid = f"{tag}-{n['sample_id']}"
                    assert n['sample_id'] == v['sample_id']
                    if info[pid]['reasons']:
                        continue
                    assert v['stability_status'] == PASS
                    ac = n['ac']
                    b, _ = r1.bump(np.asarray(ac['frequency_hz']), np.asarray(ac['gain_real']) + 1j * np.asarray(ac['gain_imag']))
                    if b is None:
                        continue
                    if n['split'] == 'test':                       # counted, never listed
                        test_rises['> 0.5 dB' if b['rise_db'] > 0.5 else '<= 0.5 dB'] += 1
                        continue
                    first = v['unity_crossings'][0]['frequency_hz']
                    assert first > b['peak_hz']
                    b.update(first_crossing_hz=first, crossing_over_peak=first / b['peak_hz'])
                    m = v['metrics']
                    st = state(pid)
                    cands.append({
                        'sample_id': pid, 'split': n['split'], 'source': tag, 'design_id': f"{tag}-{n['design_id']}",
                        'compensation_id': n['compensation_id'], 'variant_kind': n['sampling_metadata']['kind'],
                        'alpha': n['sampling_metadata']['alpha'], 'inputs': {k: n['inputs'][k] for k in r1.INPUTS},
                        'stability_status': v['stability_status'], 'regressor_row': True,
                        'gain_db': m['gain_db']['value'], 'ugbw_hz': m['ugbw_hz']['value'],
                        'pm_deg': m['phase_margin_deg']['value'], 'pm_measured_deg': m['phase_margin_deg']['value'],
                        'crossings_hz': [c['frequency_hz'] for c in v['unity_crossings']],
                        'group': 'you rejected it in round 1 (peaking)' if st.startswith('round 1')
                                 else 'not reviewed before' if st.startswith('not flagged') else st,
                        'extra_rows': [['Gain margin', f"{info[pid]['gm']:.1f} dB" if info[pid]['gm'] is not None
                                        else 'none (phase never reaches −180°)'],
                                       ['AC label', 'accept (PM ≥ 0°, GM ≥ 12 dB, no (near) multiple crossing)']],
                        'bump': b, 'trace': {'source': tag, 'offset': offset, 'source_sample_id': n['sample_id']}})
    finally:
        r1.MIN_RISE_DB = saved
    cands.sort(key=lambda c: -c['bump']['rise_db'])
    CANDS.write_text(json.dumps({
        'created_utc': now, 'round': 'ac-peaking',
        'rule': f'train/val variants the new AC classifier labels acceptable (ac_acceptable = 1 in {AC.name}) whose '
                f'|A| rises (> {RISE_FLOOR_DB} dB) anywhere before the first 0 dB crossing; round-1 measure',
        'min_rise_db': 0, 'score_default_min': 0, 'group_name': 'Earlier review', 'splits': list(TRAINVAL),
        'sources': sources, 'n': len(cands), 'candidates': cands}, separators=(',', ':'), ensure_ascii=False) + '\n',
        encoding='utf-8')

    # ---------------------------------------------------------------- report
    tv = {i: x for i, x in info.items() if x['split'] in TRAINVAL}
    reg_ids = {json.loads(ln)['sample_id'] for _, _, ln in reg_keep}
    peak_states = Counter()                       # where the earlier peaking-review outcomes land under the new labels
    for i, x in tv.items():
        st = state(i)
        if st != 'not flagged by the peaking review':
            peak_states[f"{st} / AC {'accept' if not x['reasons'] else 'reject'} / "
                        f"{'in' if i in reg_ids else 'not in'} the regressor"] += 1
    rises = [c['bump']['rise_db'] for c in cands]
    report = {
        'created_utc': now,
        'ac_classifier': {'dir': AC.name, 'counts': ac_counts(SPLITS)},
        'regressor': {'dir': REG.name, 'counts': json.loads((REG / 'pool_manifest.json').read_text())['counts']},
        'op_classifier': f'unchanged: {POOL.name}/ml/classifier.jsonl (byte copies in {REG.name})',
        'review_list': {'file': CANDS.name, 'n_trainval': len(cands), 'by_group': dict(Counter(c['group'] for c in cands)),
                        'rise_db_above': {str(t): sum(r > t for r in rises) for t in (0.5, 0.1, 0.01, 0.001)},
                        'rise_db_max': max(rises) if rises else None,
                        'test_counts_only': dict(test_rises)},
        'trainval_peaking_review_rejects_by_new_labels': dict(sorted(peak_states.items())),
        'test_note': 'test: aggregate counts only; no test variant is listed'}
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
