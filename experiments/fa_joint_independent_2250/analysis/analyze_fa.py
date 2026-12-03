from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ase.io import read
p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--val',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
b=a.repo/'experiments/full_lora/full_2250_12epochs/artifacts'; base=json.loads((b/'checkpoint_val_metrics.json').read_text()); cal=json.loads((b/'calibration.json').read_text()); random=list(csv.DictReader((a.repo/'experiments/random_lora/analysis/run_metrics.csv').open())); names=['U0','Full LoRA']+[f'Random {i}' for i in range(1,6)]+['FA-JOINT','FA-Independent']; keys=['aligned_energy_MAE_eV_per_configuration','raw_energy_MAE_eV_per_configuration','H_force_component_MAE_eV_per_A','Cu_force_component_MAE_eV_per_A','normalized_objective']; scores=[base['models']['U0'],base['models']['Full_LoRA']]+[{k:float(r[k]) for k in keys} for r in random]; pred=[np.load(b/'U0_checkpoint_val_predictions.npz'),np.load(b/'Full_LoRA_checkpoint_val_predictions.npz')]; records={}; ids=pred[0]['source_index']; assert len(ids)==466 and np.array_equal(ids,pred[1]['source_index']); frames={int(f.info['source_index']):f for f in read(a.val,':')}; frames=[frames[int(i)] for i in ids]; labels=np.array([f.get_potential_energy() for f in frames]); fs=np.concatenate([f.get_forces(apply_constraint=False) for f in frames]); z=np.concatenate([f.numbers for f in frames]); offsets=np.r_[0,np.cumsum([len(f) for f in frames])]; shift=np.array([cal['offsets'][f'54,{int((f.numbers==1).sum())}'] for f in frames]); summary=json.loads((a.suite/'selection/summary.json').read_text());
for method in ('FA-JOINT','FA-Independent'):
 e=a.suite/f'{method}_evaluation'; m=json.loads((e/'metrics.json').read_text()); q=np.load(e/'checkpoint_val_predictions.npz'); assert m['dataset']=='checkpoint_val' and m['n_configurations']==466 and np.array_equal(q['source_index'],ids) and np.array_equal(q['offsets'],offsets); assert m['selector_split_sha256']=='3b09a5151071606b9ac178c6e8a80c2f0467368ce79b339a7246fc76465f57b6' and m['calibration_sha256']=='908cea92780c4a947d5cd774c8155940c78a54b2a0612f337ef997346f93737b'; vals=[m['train_offset_aligned_energy_mae_eV_per_configuration'],m['raw_energy_mae_eV_per_configuration'],m['forces']['H']['mae_eV_per_A'],m['forces']['Cu']['mae_eV_per_A'],m['normalized_objective']]; assert np.isclose(vals[0],np.abs(q['energy']-labels-shift).mean()) and np.isclose(vals[1],np.abs(q['energy']-labels).mean()); assert np.isclose(vals[2],np.abs(q['forces'][z==1]-fs[z==1]).mean()) and np.isclose(vals[3],np.abs(q['forces'][z==29]-fs[z==29]).mean()); scores.append(dict(zip(keys,vals))); pred.append(q); records[method]=[json.loads(x) for x in (a.suite/method/'training.jsonl').read_text().splitlines()]; assert records[method][-1]['step']==27000 and len([r for r in records[method] if 'val_loss' in r])==24
with (a.out/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['method']+keys);w.writeheader();w.writerows([{'method':n,**s} for n,s in zip(names,scores)])
fig,ax=plt.subplots(figsize=(9,5));full=[json.loads(x) for x in (b/'training.jsonl').read_text().splitlines()];full=[r for r in full if 'val_loss' in r];ax.plot([r['step']/2250 for r in full],[r['val_loss'] for r in full],label='Full LoRA',lw=2,ls='--');
for method,rows in records.items():
 v=[r for r in rows if 'val_loss' in r];ax.plot([r['step']/2250 for r in v],[r['val_loss'] for r in v],label=method,marker='.',lw=1.3)
ax.set(xlabel='Epoch',ylabel='Normalized validation objective',yscale='log',title='Checkpoint validation');ax.grid(alpha=.2);ax.legend();fig.savefig(a.out/'01_validation_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained');colors=['#999999','#345c89']+['#df9157']*5+['#3a8f70','#8057a1'];
for ax,k,t in zip(axes,[keys[0],keys[2],keys[3]],['Aligned energy (eV/config.)','H force (eV/Å)','Cu force (eV/Å)']):
 ax.bar(names,[s[k] for s in scores],color=colors);ax.set(title=t,ylabel='MAE');ax.tick_params(axis='x',rotation=50);ax.grid(alpha=.2,axis='y')
fig.suptitle('Shared checkpoint_val: lower is better');fig.savefig(a.out/'02_metric_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained');
for name,q in zip(['U0','Full LoRA','FA-JOINT','FA-Independent'],pred):
 axes[0].hist(q['energy']-labels-shift,bins=60,density=True,histtype='step',label=name)
 for ax,element in zip(axes[1:],[1,29]):ax.hist((q['forces'][z==element]-fs[z==element]).ravel(),bins=100,density=True,histtype='step',label=name)
for ax,t in zip(axes,['Aligned energy residual (eV)','H force residual (eV/Å)','Cu force residual (eV/Å)']):ax.set(title=t,ylabel='Density');ax.legend()
fig.savefig(a.out/'03_residual_distributions.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
for ax,name,q in zip(axes,['Full LoRA','FA-JOINT','FA-Independent'],[pred[1],pred[2],pred[3]]):
 x=labels; y=q['energy']-shift; ax.scatter(x,y,s=9,alpha=.55); lo=min(x.min(),y.min());hi=max(x.max(),y.max());ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set(title=name,xlabel='DFT energy (eV)',ylabel='Aligned prediction (eV)')
fig.suptitle('Checkpoint validation energy parity');fig.savefig(a.out/'04_energy_parity.png',dpi=180,bbox_inches='tight');plt.close(fig)
print(json.dumps({'methods':dict(zip(names,scores)),'selection':summary['methods']},indent=2))
