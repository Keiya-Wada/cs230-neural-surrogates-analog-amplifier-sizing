import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
results, dest = map(Path,sys.argv[1:3])
dest.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#19314b','xtick.color':'#19314b','ytick.color':'#19314b',
                     'figure.dpi':135,'pdf.fonttype':42})
def save(name): plt.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.05);plt.close()
fig,ax=plt.subplots(figsize=(6.1,2.05),layout='constrained')
x=[0,16,32,64,96,128]
for vals,c,name in [([0,6,7,7,9,9],'#52677f','Random'),([0,7,9,12,12,15],'#00675c','CEM')]:
    ax.step(x,vals,where='post',color=c,lw=1.8,label=name)
    ax.plot(x[1:],vals[1:],'o',ms=3,color=c)
ax.set(xlim=(0,131),ylim=(0,21),xticks=x,yticks=[0,7,14,21],
       xlabel='Charged candidates per run',ylabel='Runs meeting all four targets')
ax.grid(axis='y',alpha=.23);ax.legend(loc='upper left',frameon=False,ncol=2)
save('search_budget')
if not results.is_file(): raise SystemExit('No topology results file')
with results.open() as f: data=list(csv.DictReader(f))
fig,ax=plt.subplots(figsize=(6.2,3.5),layout='constrained')
names=sorted({r['circuit'] for r in data})
matrix=np.full((len(names),3),np.nan)
for r in data:
    L=float(r['load_pF'])
    if L not in (10,30,100) or float(r['bias_factor'])!=1 or not r['phase_margin_deg']: continue
    matrix[names.index(r['circuit']),(10,30,100).index(L)]=float(r['phase_margin_deg'])
im=ax.imshow(matrix,aspect='auto',vmin=-20,vmax=110,cmap='RdYlBu',interpolation='nearest')
im.cmap.set_bad('#e8edf2')
for i,j in np.ndindex(matrix.shape):
    m=matrix[i,j]
    ax.text(j,i,'n/a' if np.isnan(m) else f'{m:.1f}',ha='center',va='center',fontsize=7,
            color='white' if np.isfinite(m) and (m<3 or m>95) else '#172635')
ax.set(xticks=range(3),xticklabels=['10 pF','30 pF','100 pF'],yticks=range(len(names)),
       yticklabels=[s.removeprefix('amp_').upper() for s in names])
ax.tick_params(length=0)
fig.colorbar(im,ax=ax,label='Phase margin (degrees)',shrink=.9)
save('topology_phase_margin')
