#!/usr/bin/env python3
"""Measure shipped AnalogGym-Opt amplifier instances with one nominal DC/AC harness."""
import argparse, cmath, concurrent.futures, csv, hashlib, itertools, math, os, re, subprocess, time
from pathlib import Path

FL = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
LOAD = re.compile(r"(?im)^(\.param\s+PARAM_CLOAD\s*=\s*)("+FL+r")p\s*$")
BIAS = re.compile(r"(?im)^(\.param\s+I_Ib\s*=\s*)("+FL+r")([a-z]*)\s*$")
ERR = re.compile(r"(?im)^\s*(?:Error(?: on line|:)|fatal error|.*timestep too small|.*simulation interrupted)")
def die_if_bad(ok, msg):
    if not ok: raise ValueError(msg)
def typical_setup(deck):
    stop = re.search(r"(?im)^\.control\s*$", deck)
    die_if_bad(stop, "stock control marker missing")
    pre = deck[:stop.start()].rstrip()
    die_if_bad(re.search(r"(?im)^x1\s+vss\s+vdd\s+opout_dc\s+opin\s+opout\s+Ib\s+",pre), "unexpected x1 pins")
    die_if_bad(re.search(r"(?im)^Vin\s+signal_in.*\bac\s+1\b",pre), "unexpected signal source")
    die_if_bad(re.search(r"(?im)^VVDDdc\s+VDDdc\s+0\s+'supply_voltage'",pre), "no supply probe")
    die_if_bad(re.search(r"(?im)^\.param\s+supply_voltage\s*=\s*1\.8\s*$",pre), "unexpected supply")
    die_if_bad(re.search(r"(?im)^\.param\s+VCM_ratio\s*=\s*0\.25\s*$",pre), "unexpected common mode")
    return pre

def read_one_vec(path, names):
    # dc.txt uses ngspice print's name = scalar format.
    out=[]
    x=path.read_text()
    for name in names:
        m=re.search(r"(?im)^\s*"+re.escape(name)+r"\s*=\s*("+FL+r")\s*$",x)
        die_if_bad(m, "missing DC scalar " + name)
        out.append(float(m.group(1)))
    return out

def sweep(spec, load_pf, bias_factor, stage, ngspice, points_per_decade):
    name, directory, filename, pre, varsname, varstxt, native, nom_bias, old_unit=spec
    low = name.removeprefix("amp_")
    dst=stage/(f"{low}_L{load_pf:g}_I{bias_factor:g}")
    dst.mkdir()
    for f in directory.iterdir():
        if f.is_file() and f.suffix.lower() in {".txt",".spice",".inc"} and f.name != varsname:
            (dst/f.name).symlink_to(f)
    deck,n=LOAD.subn(lambda m:f"{m[1]}{load_pf:g}p",pre)
    vars_out,n_bias=BIAS.subn(lambda m:f"{m[1]}{nom_bias*bias_factor:.10g}{old_unit}",varstxt)
    row=dict(circuit=name,load_pF=load_pf,native_load_pF=native,bias_factor=bias_factor,
             bias_uA=nom_bias*bias_factor*{"u":1,"m":1000,"n":.001,"":1e6}[old_unit.lower()],
             native_point=int(load_pf==native and bias_factor==1),vdd_V=1.8,vcm_V=0.45,temp_C=25)
    t=time.monotonic()
    try:
        die_if_bad(n==1 and n_bias==1,"expected exactly one load and bias parameter")
        (dst/varsname).write_text(vars_out+"\n")
        (dst/"bench.cir").write_text(deck+"""
.temp 25
.control
set filetype=ascii
set numdgt=12
op
print v(vout6) i(VVDDdc) > dc.txt
set wr_singlescale
ac dec POINTS_PER_DECADE 0.1 1G
wrdata ac.txt v(opout)
quit
.endc
.end
""".replace("POINTS_PER_DECADE",str(points_per_decade)))
        r=subprocess.run([ngspice,"-b","-o","sim.log","bench.cir"],cwd=dst,capture_output=True,text=True,timeout=45)
        log=(dst/"sim.log").read_text(errors="replace")
        errs=ERR.findall(log)
        die_if_bad(r.returncode==0 and not errs, f"ngspice rc={r.returncode}; see sim.log")
        vout,idd=read_one_vec(dst/"dc.txt",["v(vout6)","i(vvdddc)"])
        triples=[list(map(float,l.split())) for l in (dst/"ac.txt").read_text().splitlines() if l.strip()]
        die_if_bad(len(triples)==10*points_per_decade+1 and all(len(t)==3 and all(math.isfinite(v) for v in t) for t in triples),f"unexpected AC shape {len(triples)}")
        freq=[t[0] for t in triples]
        die_if_bad(all(b>a for a,b in itertools.pairwise(freq)) and math.isclose(freq[0],0.1) and math.isclose(freq[-1],1e9),"invalid frequency grid")
        h=[-complex(re_,im_) for _,re_,im_ in triples]
        db=[20*math.log10(max(1e-99,abs(z))) for z in h]
        phases=[math.degrees(cmath.phase(z)) for z in h]
        for i in range(1,len(phases)):
            phases[i]+=360*round((phases[i-1]-phases[i])/360)
        roots=[i for i in range(len(db)-1) if (db[i]>=0>db[i+1]) or (db[i]<0<=db[i+1])]
        row.update(gain_dB=db[0],phase_lf_deg=phases[0],output_DC_V=vout,offset_mV=(vout-.45)*1000,
                   supply_power_uW=-1.8*idd*1e6,crossings=len(roots),status="dc_ac_ok")
        if len(roots)!=1:
            row["metric_status"]="no_crossing" if not roots else "multiple_crossings"
        elif not (db[roots[0]]>=0>db[roots[0]+1] and abs(phases[0])<45):
            row["metric_status"]="unexpected_polarity_or_upward_crossing"
        else:
            i=roots[0]; weight=-db[i]/(db[i+1]-db[i])
            log_f=math.log10(freq[i])*(1-weight)+math.log10(freq[i+1])*weight
            raw_pm=180+phases[i]*(1-weight)+phases[i+1]*weight
            row["raw_phase_margin_deg"]=raw_pm
            if -180<=raw_pm<=180:
                row.update(ugbw_Hz=10**log_f,phase_margin_deg=raw_pm,metric_status="unique_downward_crossing")
            else:
                row["metric_status"]="phase_out_of_reporting_range"
    except (ValueError,OSError,subprocess.TimeoutExpired) as e:
        row.update(status="failed",metric_status="not_measured",error=str(e))
    row["seconds"]=round(time.monotonic()-t,4)
    return row

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--upstream",type=Path,required=True)
    a.add_argument("--ngspice",required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--workers",type=int,default=4)
    a.add_argument("--pilot",action="store_true")
    a.add_argument("--points-per-decade",type=int,default=40)
    a.add_argument("--repeat-flagged",type=Path)
    c=a.parse_args()
    sim=(c.upstream/"simulation_files").resolve(); out=c.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"sky130_pdk").symlink_to(sim/"sky130_pdk",target_is_directory=True)
    tasks=[]; manifest=[]; repeat=None
    if c.repeat_flagged:
        with c.repeat_flagged.open() as f:
            repeat={(r['circuit'],float(r['load_pF']),float(r['bias_factor'])) for r in csv.DictReader(f)
                    if r['metric_status']!='unique_downward_crossing' or
                    (r['phase_margin_deg'] and not -180<=float(r['phase_margin_deg'])<=180)}
    for d in sorted(sim.glob("amp_*")):
        if c.pilot and d.name not in {"amp_smc","amp_nmcf","amp_nmcnr","amp_az"}: continue
        f,=d.glob("*ACDC.cir")
        orig=f.read_text()
        pre=typical_setup(orig)
        native=float(LOAD.search(pre)[2])
        v=re.search(r"(?im)^\.include\s+\./(.*_vars\.spice)\s*$",pre)[1]
        varstxt=(d/v).read_text()
        mb=BIAS.search(varstxt)
        if mb is None: raise ValueError(f"I_Ib parameter not recognized: {d.name}")
        spec=(d.name,d,f.name,pre,v,varstxt,float(native),float(mb[2]),mb[3])
        manifest.append(dict(circuit=d.name,bench=f.name,bench_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                             vars=v,vars_sha256=hashlib.sha256((d/v).read_bytes()).hexdigest()))
        loads=sorted({10.,30.,100.,native})
        factors=[.75,1.,1.25]
        for load,factor in ([(native,1.)] if c.pilot else itertools.product(loads,factors)):
            if repeat is None or (d.name,load,factor) in repeat:
                tasks.append((spec,load,factor,out,c.ngspice,c.points_per_decade))
    with concurrent.futures.ThreadPoolExecutor(max_workers=c.workers) as ex:
        results=list(ex.map(lambda args:sweep(*args),tasks))
    fields="circuit load_pF native_load_pF bias_factor bias_uA native_point vdd_V vcm_V temp_C gain_dB phase_lf_deg ugbw_Hz phase_margin_deg raw_phase_margin_deg supply_power_uW output_DC_V offset_mV crossings status metric_status seconds error".split()
    with (out/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(results)
    with (out/"input-manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    from collections import Counter
    print(len(results),Counter((r["status"],r["metric_status"]) for r in results))
    failures=[r for r in results if r["status"]=="failed"]
    for row in (failures if failures else results[:2]):
        print(row)
    return int(bool(failures))
if __name__=="__main__": raise SystemExit(main())
