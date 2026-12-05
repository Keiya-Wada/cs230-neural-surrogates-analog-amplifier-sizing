#!/usr/bin/env python3
"""Exploratory leave-one-topology-out prediction on the common load grid."""
import argparse, csv, math, re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def structural_features(path):
    lines=[]
    for line in path.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith(('*','.')): continue
        if line.startswith('+'):
            lines[-1]+=' '+line[1:]
        else: lines.append(line)
    device=Counter(); degrees=Counter(); diodes=0; port_devices=0
    for line in lines:
        tok=line.lower().split()
        first=tok[0]
        kind=next((k for k in ('nfet','pfet') if any('__'+k+'_' in x for x in tok)),None)
        kind=kind or ('cap' if first.startswith('c') or any('__cap_' in x for x in tok) else
                      'res' if first.startswith('r') or any('__res_' in x for x in tok) else None)
        if not kind: raise ValueError(f'Unsupported primitive in {path}: {line}')
        device[kind]+=1
        nodes=tok[1:5] if kind in ('nfet','pfet') else tok[1:3]
        degrees.update(set(nodes))
        diodes+=int(kind in ('nfet','pfet') and nodes[0]==nodes[1])
        port_devices+=int('vout' in nodes)
    internal=[v for k,v in degrees.items() if k not in {'gnda','vdda','vinn','vinp','vout','ib','0'}]
    return [device[k] for k in ('nfet','pfet','cap','res')]+[diodes,port_devices,len(internal),max(internal,default=0)]

def save(path,rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--upstream',type=Path,required=True);p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    with a.results.open() as f: rows=[r for r in csv.DictReader(f) if r['status']=='dc_ac_ok' and float(r['load_pF']) in (10.,30.,100.)]
    groups=sorted({r['circuit'] for r in rows})
    feat={}
    for g in groups:
        path,=(a.upstream/'simulation_files'/g).glob('*HSPICE*')
        feat[g]=structural_features(path)
    save(a.out/'topology-features.csv',[dict(zip(['circuit','nfet','pfet','caps','resistors','diode_connected','output_incident','internal_nodes','max_internal_degree'],[g]+v)) for g,v in feat.items()])
    models=['train_median','conditions_ridge','topology_counts_ridge']; detail=[]; summary=[]
    for col, log in [('gain_dB',False),('ugbw_Hz',True),('phase_margin_deg',False),('supply_power_uW',True)]:
        z=[r for r in rows if r[col] and (not log or float(r[col])>0)]
        y=np.array([math.log10(float(r[col])) if log else float(r[col]) for r in z])
        grp=np.array([r['circuit'] for r in z])
        x=np.array([[math.log10(float(r['load_pF'])),math.log10(float(r['bias_uA']))]+feat[r['circuit']] for r in z])
        errors={m:[] for m in models}; sizes=[]
        for hold in sorted(set(grp)):
            test=grp==hold; train=~test
            assert train.any() and test.any() and not set(grp[train])&set(grp[test])
            yy=y[test]; sizes.append(int(sum(test)))
            for m in models:
                if m=='train_median': est=np.full(len(yy),np.median(y[train]))
                else:
                    k=2 if m=='conditions_ridge' else x.shape[1]
                    fit=make_pipeline(StandardScaler(),Ridge(alpha=10.))
                    fit.fit(x[train,:k],y[train]); est=fit.predict(x[test,:k])
                abs_err=np.abs(yy-est)
                errors[m].append(float(np.mean(abs_err)))
                for r,truth,guess,e in zip(np.array(z,dtype=object)[test],yy,est,abs_err):
                    detail.append(dict(metric=col,scale='log10' if log else 'native',model=m,held_out_topology=hold,
                                       load_pF=r['load_pF'],bias_factor=r['bias_factor'],truth=truth,prediction=guess,abs_error=e))
        for m,ls in errors.items():
            summary.append(dict(metric=col,scale='log10' if log else 'native',model=m,topologies=len(ls),points=sum(sizes),
                                macro_mean_MAE=np.mean(ls),median_topology_MAE=np.median(ls),worst_topology_MAE=max(ls)))
    save(a.out/'holdout-summary.csv',summary); save(a.out/'holdout-predictions.csv',detail)
if __name__=='__main__': main()
