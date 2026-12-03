"""Plot frozen U0 predictions against the full test-family DFT labels."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ase.io import read

p=argparse.ArgumentParser()
p.add_argument('results_dir',type=Path)
a=p.parse_args(); root=a.results_dir; out=Path(__file__).resolve().parent
frames=read(root/'test_full.extxyz',':')
with np.load(root/'test_predictions.npz') as q:
    e=q['energy'].copy(); force=q['forces'].copy(); indices=q['source_index'].copy(); bounds=q['offsets'].copy()
assert np.array_equal(indices,[int(x.info['source_index']) for x in frames])
metrics=json.loads((root/'metrics.json').read_text())
dft_e=np.array([x.get_potential_energy() for x in frames]); dft_f=np.concatenate([x.get_forces(apply_constraint=False) for x in frames]); z=np.concatenate([x.numbers for x in frames]); species=np.array([x.get_chemical_formula() for x in frames]); correction=np.array([metrics['energy_offsets_eV'][s] for s in species]); raw=e-dft_e; aligned=raw-correction
stats={}
for label in ['Cu54','H2Cu54']:
 mask=species==label
 stats[label]={'n':int(mask.sum()),'raw_mean_signed_error':float(np.mean(raw[mask])),'raw_mae':float(np.mean(abs(raw[mask]))),'aligned_mean_signed_error':float(np.mean(aligned[mask])),'aligned_mae':float(np.mean(abs(aligned[mask])))}
for label,mask in [('H',z==1),('Cu',z==29)]:
 err=(force[mask]-dft_f[mask]).ravel(); stats[label+'_force']={'mae':float(np.mean(abs(err))),'rmse':float(np.sqrt(np.mean(err**2))),'p90_abs_error':float(np.percentile(abs(err),90)),'p99_abs_error':float(np.percentile(abs(err),99)),'max_abs_error':float(np.max(abs(err)))}
print(json.dumps(stats,indent=2)); (out/'analysis_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax,values,title in [(axes[0],raw,'Raw energy error'),(axes[1],aligned,'Aligned energy error')]:
 for comp,col in [('Cu54','#3172a6'),('H2Cu54','#e17b38')]:
  ax.hist(values[species==comp],bins=45,alpha=.58,label=f'{comp} (n={sum(species==comp)})',color=col)
 ax.axvline(0,color='black',lw=1); ax.set(xlabel='U0 − DFT energy (eV/configuration)',ylabel='Configurations',title=title); ax.legend(fontsize=9)
fig.suptitle('Frozen U0 — energy residuals on 1,035 test-family configurations')
fig.savefig(out/'01_energy_residuals.png',dpi=190); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for ax,(label,mask,col) in zip(axes,[('H',z==1,'#db762f'),('Cu',z==29,'#2472a5')]):
 x=dft_f[mask].ravel(); y=force[mask].ravel(); boundsxy=[min(x.min(),y.min()),max(x.max(),y.max())]
 if label=='Cu':
  im=ax.hexbin(x,y,gridsize=65,mincnt=1,bins='log',cmap='Blues'); fig.colorbar(im,ax=ax,label='Component count (log color)')
 else: ax.scatter(x,y,s=7,color=col,alpha=.38,rasterized=True)
 ax.plot(boundsxy,boundsxy,color='#333',lw=1,ls='--'); ax.set(xlabel='DFT force (eV/Å)',ylabel='U0 predicted force (eV/Å)',title=f'{label} force components · MAE {stats[label+"_force"]["mae"]:.4f} eV/Å')
fig.suptitle('Force parity — dashed line indicates agreement')
fig.savefig(out/'02_force_parity.png',dpi=190); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),layout='constrained')
for ax,(label,mask,col) in zip(axes,[('H',z==1,'#db762f'),('Cu',z==29,'#2472a5')]):
 err=np.abs((force[mask]-dft_f[mask]).ravel()); x=np.sort(err); y=np.arange(1,len(x)+1)/len(x); limit=np.quantile(err,.995)
 ax.plot(x,y,color=col,lw=2); ax.axhline(.9,color='#777',lw=.8,ls='--'); ax.axvline(np.percentile(err,90),color='#777',lw=.8,ls='--'); ax.set(xlim=(0,limit),ylim=(0,1.02),xlabel='Absolute force component error (eV/Å)',ylabel='Fraction of components',title=f'{label} · 90th percentile {np.percentile(err,90):.4f} eV/Å'); ax.grid(alpha=.2)
fig.suptitle('Cumulative force errors · x-axis limited at 99.5th percentile')
fig.savefig(out/'03_force_error_distribution.png',dpi=190); plt.close(fig)
