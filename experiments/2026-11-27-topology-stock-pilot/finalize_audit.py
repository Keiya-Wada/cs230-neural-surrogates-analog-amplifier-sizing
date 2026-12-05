import csv, sys
from pathlib import Path
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def key(r): return r['circuit'],float(r['load_pF']),float(r['bias_factor'])
base, dense, out = map(Path,sys.argv[1:4])
rows=read(base); d={key(x): x for x in read(dense)}
assert len(rows)==len({key(r) for r in rows})==168
assert all(x['status']=='dc_ac_ok' for x in rows)
assert all(x['status']=='dc_ac_ok' for x in d.values())
assert len(d)==13
for r in rows:
    r['raw_phase_margin_deg']=r.get('raw_phase_margin_deg') or r['phase_margin_deg']
    t=d.get(key(r))
    r['dense_repeat_crossings']=t['crossings'] if t else ''
    r['dense_repeat_status']=t['metric_status'] if t else ''
    if r['phase_margin_deg'] and not -180<=float(r['phase_margin_deg'])<=180:
        r['phase_margin_deg']=''; r['ugbw_Hz']=''
        r['metric_status']='phase_out_of_reporting_range'
    if t and t['metric_status']=='unique_downward_crossing':
        r['metric_status']='grid_sensitive_excluded'
        r['phase_margin_deg']=''; r['ugbw_Hz']=''
assert len({r['circuit'] for r in rows})==16
assert len([r for r in rows if r['native_point']=='1' and r['phase_margin_deg']])==16
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
