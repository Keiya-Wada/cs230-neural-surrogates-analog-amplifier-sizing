"""Apply the manual dataset review to the AC-classifier and regressor datasets (new version, 2026-11-29).

A reviewer went through all 387 train/val variants of candidates_dataset_review.json (14:13-14:17 UTC; 0 accept, 303 reject,
84 reject_keep_regressor).

Train/val: the review decisions, exactly.
  reject                  AC reject (reason owner_review_reject) and out of the regressor
  reject_keep_regressor   AC reject (reason owner_review_reject), stays a regressor row
  accept                  unchanged (none were made)
  Suspect-phase variants were already AC rejects; the review's 172 rejects confirm them (label_source records it).
Test (never listed or looked at; the rule is fixed from the train/val review and applied to counts only):
  AC                      an AC accept whose |A| rises before the first 0 dB crossing (round-1 measure, 1e-6 dB
                          floor) becomes an AC reject (reason gain_peaking_before_crossing): the review rejected all
                          100 such train/val variants
  regressor               unchanged: every test regressor row of the gm8 version stays. Some AC rejects are kept in the regressor
                          on purpose, so it sees more examples
  suspect phase           unchanged (AC rejects): the review rejected all 172 train/val ones
label_source on every AC row: 'rule' (the GM/PM/crossing rules), 'owner review' (train/val, in the review list) or
'rule from the owner review' (test rows the review-derived rule decides).
History: a first rev1 build (14:20 UTC) also removed 19 test regressor
rows (rise > 0.5 dB); it was deleted before anything used it and rebuilt without that rule.
Writes (refuses to overwrite):
  data/generated/acq_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm12_rev1{,_trainval}/
  data/generated/pooled_nmcnr_v2_v3_v4edges_v5a_12800_nmc0p5_gm8_rev1{,_trainval}/
  experiments/2026-11-29-model-datasets/review_applied_report.json

  .venv/Scripts/python experiments/2026-11-29-model-datasets/apply_review.py
"""
from collections import Counter
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_model_datasets as bm  # noqa: E402  (same experiment)
from build_model_datasets import AC, GEN, MARGINS, REG, REVIEW, RISE_FLOOR_DB, SPLITS, TRAINVAL, r1, sha  # noqa: E402

AC2 = GEN / f'{AC.name}_rev1'
AC2_TV = GEN / f'{AC.name}_rev1_trainval'
REG2 = GEN / f'{REG.name}_rev1'
REG2_TV = GEN / f'{REG.name}_rev1_trainval'
LIST, DECISIONS = REVIEW / 'candidates_dataset_review.json', REVIEW / 'review_decisions_dataset_review.jsonl'
REPORT = HERE / 'review_applied_report.json'
REVIEWED_RISE_DB = 0.5     # check only: every train/val regressor row rising more than this was reviewed


def main():
    for p in (AC2, AC2_TV, REG2, REG2_TV, REPORT):
        if p.exists():
            raise SystemExit(f'{p} exists; built once and never overwritten.')
    aman, rman = json.loads((AC / 'manifest.json').read_text()), json.loads((REG / 'pool_manifest.json').read_text())
    assert sha(AC / 'ml/classifier.jsonl') == aman['files_sha256']['ml/classifier.jsonl']
    for f, h in rman['files_sha256'].items():
        assert sha(REG / f) == h, f
    cands = {c['sample_id']: c for c in json.loads(LIST.read_text(encoding='utf-8'))['candidates']}
    dec = {}
    for line in bm.lines(DECISIONS):
        if line.strip():
            d = json.loads(line)
            dec.pop(d['sample_id'], None) if d['decision'] == 'clear' else dec.__setitem__(d['sample_id'], d['decision'])
    assert set(dec) == set(cands), 'the review is not complete'
    assert all(cands[s]['split'] in TRAINVAL for s in dec)

    ac_lines, mrows = bm.lines(AC / 'ml/classifier.jsonl'), bm.lines(MARGINS / 'ml/classifier.jsonl')
    rows = [json.loads(ln) for ln in ac_lines]
    by_id = {r['sample_id']: r for r in rows}
    reg_lines = bm.lines(REG / 'ml/regressor.jsonl')
    reg_ids = [json.loads(ln)['sample_id'] for ln in reg_lines]
    reg_set = set(reg_ids)

    # rise before the first crossing for every gate-passing variant (train/val: to check coverage; test: the rule)
    rise = {}
    saved, r1.MIN_RISE_DB = r1.MIN_RISE_DB, RISE_FLOOR_DB
    try:
        for tag, rid in r1.RUNS.items():
            with open(GEN / rid / 'compensation/normalized.jsonl', 'rb') as nf:
                for nline in nf:
                    pid = f"{tag}-{json.loads(nline[:200].split(b',')[0] + b'}')['sample_id']}"
                    r = by_id[pid]
                    if r['stability_status'] != bm.PASS:
                        continue
                    n = json.loads(nline)
                    b, _ = r1.bump(np.asarray(n['ac']['frequency_hz']),
                                   np.asarray(n['ac']['gain_real']) + 1j * np.asarray(n['ac']['gain_imag']))
                    rise[pid] = b['rise_db'] if b else 0.0
    finally:
        r1.MIN_RISE_DB = saved

    # ---------------------------------------------------------------- AC classifier
    out_lines, changes, ac_label = [], Counter(), {}
    for mline, r in zip(mrows, rows):
        assert json.loads(mline)['sample_id'] == r['sample_id']
        sid, reasons, source = r['sample_id'], list(r['reject_reasons']), 'rule'
        if sid in dec:
            source = 'owner review'
            if dec[sid] in ('reject', 'reject_keep_regressor') and r['ac_acceptable']:
                reasons.append('owner_review_reject')
                changes[f"{r['split']} / AC accept -> reject (owner review)"] += 1
        elif r['split'] == 'test':
            if r['ac_acceptable'] and rise.get(sid, 0.0) > 0:
                reasons.append('gain_peaking_before_crossing')
                source = 'rule from the owner review'
                changes['test / AC accept -> reject (rule: rise before the crossing)'] += 1
            elif 'suspect_phase_response' in reasons:
                source = 'rule from the owner review'
        else:
            assert not (r['ac_acceptable'] and rise.get(sid, 0.0) > 0), 'unreviewed train/val AC accept with a rise'
        extra = {'stability_status_v2_4': r['stability_status_v2_4'], 'ac_acceptable': int(not reasons),
                 'reject_reasons': reasons, 'label_source': source}
        ac_label[sid] = extra['ac_acceptable']
        out_lines.append((r['split'], mline[:-1] + ',' + json.dumps(extra, separators=(',', ':'))[1:]))
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')

    def ac_counts(kept):
        out = {}
        for s in kept:
            v = [json.loads(ln) for sp, ln in out_lines if sp == s]
            out[s] = {'rows': len(v), 'designs': len({x['design_id'] for x in v}),
                      'accept': sum(x['ac_acceptable'] for x in v), 'reject': sum(1 - x['ac_acceptable'] for x in v),
                      'reject_by_reason': dict(Counter(q for x in v for q in x['reject_reasons'])),
                      'label_source': dict(Counter(x['label_source'] for x in v))}
        return out
    label = aman['label'] + (' Version rev1 adds: owner_review_reject (train/val: the owner rejected it in the dataset '
                             'review, with or without keeping it in the regressor) and gain_peaking_before_crossing '
                             '(test: an AC accept whose |A| rises before the first 0 dB crossing; the rule fixed from '
                             'the review, where the review rejected all 100 such train/val variants).')
    for out, kept in ((AC2, SPLITS), (AC2_TV, TRAINVAL)):
        bm.write_lines(out / 'ml/classifier.jsonl', [ln for s, ln in out_lines if s in kept])
        (out / 'manifest.json').write_text(json.dumps({
            **{k: aman[k] for k in ('features', 'label_key', 'thresholds', 'definitions', 'unit', 'split_policy')},
            'kind': 'ac_classifier_dataset', 'version': 'rev1', 'created_utc': now, 'kept_splits': list(kept),
            'request': aman['request'] + '; rev1 applies the owner dataset review (2026-11-29)', 'label': label,
            'review': {'list': LIST.name, 'list_sha256': sha(LIST), 'decisions': DECISIONS.name,
                       'decisions_sha256': sha(DECISIONS), 'decided': len(dec), 'by_decision': dict(Counter(dec.values()))},
            'source_datasets': {**aman['source_datasets'], 'previous_version': {
                'dir': AC.name, 'classifier_sha256': aman['files_sha256']['ml/classifier.jsonl']}},
            'counts': ac_counts(kept), 'files_sha256': {'ml/classifier.jsonl': sha(out / 'ml/classifier.jsonl')},
            'script': 'experiments/2026-11-29-model-datasets/apply_review.py',
            'note': 'the test split is physically removed here' if out == AC2_TV else
                    'includes the test split (labels by fixed rules); only aggregate counts were looked at'},
            indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # ---------------------------------------------------------------- regressor
    keep, removed = [], Counter()
    for ln, sid in zip(reg_lines, reg_ids):
        s = by_id[sid]['split']
        if sid in dec:
            drop = dec[sid] == 'reject'
            why = 'owner review: reject'
        elif s == 'test':
            drop = False                       # test regressor rows are not filtered by a peaking rule
        else:
            assert rise[sid] <= REVIEWED_RISE_DB, f'unreviewed train/val regressor row with a rise > 0.5 dB: {sid}'
            drop = False
        if drop:
            removed[f'{s} / {why}'] += 1
        else:
            keep.append((s, ln))
    kept_by_owner = Counter(f"{cands[s]['split']} / {d}" for s, d in dec.items() if d == 'reject_keep_regressor')
    cls_lines = {sp: bm.lines((REG if sp == 'all' else REG.parent / f'{REG.name}_trainval') / 'ml/classifier.jsonl')
                 for sp in ('all', 'tv')}
    val_lines = {sp: bm.lines((REG if sp == 'all' else REG.parent / f'{REG.name}_trainval') / 'validated/samples.jsonl')
                 for sp in ('all', 'tv')}
    for out, kept, key in ((REG2, SPLITS, 'all'), (REG2_TV, TRAINVAL, 'tv')):
        bm.write_lines(out / 'ml/regressor.jsonl', [ln for s, ln in keep if s in kept])
        bm.write_lines(out / 'ml/classifier.jsonl', cls_lines[key])
        bm.write_lines(out / 'validated/samples.jsonl', val_lines[key])
        files = {f: sha(out / f) for f in ('ml/classifier.jsonl', 'ml/regressor.jsonl', 'validated/samples.jsonl')}
        src = REG if key == 'all' else REG.parent / f'{REG.name}_trainval'
        sm = json.loads((src / 'pool_manifest.json').read_text())
        for f in ('ml/classifier.jsonl', 'validated/samples.jsonl'):
            assert files[f] == sm['files_sha256'][f]
        counts = {}
        for s in kept:
            ids_s = [json.loads(ln)['design_id'] for sp, ln in keep if sp == s]
            counts[s] = {'regressor_rows': len(ids_s), 'regressor_designs': len(set(ids_s)),
                         'rows_in_previous_version': sm['counts'][s]['regressor_rows'],
                         'removed': {k.split(' / ', 1)[1]: v for k, v in removed.items() if k.startswith(s + ' /')},
                         'ac_rejects_kept_as_regressor_rows': sum(
                             1 for sp, ln in keep if sp == s and not ac_label[json.loads(ln)['sample_id']])}
        (out / 'pool_manifest.json').write_text(json.dumps({
            **{k: sm[k] for k in ('gm_min_db_exclusive', 'policy', 'split_policy')},
            'kind': 'regressor_pool', 'version': 'rev1', 'created_utc': now, 'kept_splits': list(kept),
            'request': sm['request'] + '; rev1 applies the owner dataset review (2026-11-29)',
            'rule': sm['rule'] + ('. rev1: train/val rows the owner rejected in the dataset review are removed '
                                  '("reject"; "reject, keep in regressor" keeps them); test rows are unchanged '
                                  '(owner: AC rejects in the regressor are deliberate, for robustness)'),
            'files': {'ml/regressor.jsonl': f'byte copies of the {src.name} regressor rows that remain, in order',
                      'ml/classifier.jsonl': f'byte copy of {src.name} (the OP classifier dataset, unchanged)',
                      'validated/samples.jsonl': f'byte copy of {src.name}'},
            'previous_version': {'dir': src.name, 'files_sha256': sm['files_sha256']},
            'review': {'list': LIST.name, 'decisions': DECISIONS.name, 'decisions_sha256': sha(DECISIONS)},
            'counts': counts, 'files_sha256': files, 'script': 'experiments/2026-11-29-model-datasets/apply_review.py',
            'note': 'the test split is physically removed here' if key == 'tv' else
                    'includes the test split; only aggregate counts were looked at'}, indent=2) + '\n')

    # ---------------------------------------------------------------- report
    ac_final = {json.loads(ln)['sample_id']: json.loads(ln) for _, ln in out_lines}
    reg_final = {json.loads(ln)['sample_id'] for _, ln in keep}
    overlap = Counter(f"{ac_final[s]['split']} / {'AC accept' if ac_final[s]['ac_acceptable'] else 'AC reject'}"
                      for s in reg_final)
    report = {
        'created_utc': now,
        'review': {'decided': len(dec), 'by_group_and_decision': dict(Counter(
            f"{cands[s]['group']} / {d}" for s, d in dec.items()))},
        'ac_classifier': {'dir': AC2.name, 'changes': dict(changes), 'counts': ac_counts(SPLITS)},
        'regressor': {'dir': REG2.name, 'removed': dict(removed), 'kept_by_owner_reject_keep_regressor': dict(kept_by_owner),
                      'rows': {s: sum(1 for sp, _ in keep if sp == s) for s in SPLITS},
                      'rows_by_ac_label': dict(overlap)},
        'test_note': 'test: aggregate counts only; no test variant is listed'}
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1, ensure_ascii=True))


if __name__ == '__main__':
    main()
