from pathlib import Path
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ase.io import read
p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--val',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
names=['Random_01','Random_02','Random_03','RandomFill_01','RandomFill_02','RandomFill_03'];u=a.suite/'U0/eval_checkpoint_val';base=np.load(u/'checkpoint_val_predictions.npz',allow_pickle=False);ids=base['source_index'];assert len(ids)==466 and len(set(ids.tolist()))==466;byid={int(x.info['source_index']):x for x in read(a.val,':')};frames=[byid[int(i)] for i in ids];off=np.r_[0,np.cumsum([len(x) for x in frames])];assert np.array_equal(off,base['offsets']);y=np.array([x.get_potential_energy() for x in frames]);f=np.concatenate([x.get_forces(apply_constraint=False) for x in frames]);z=np.concatenate([x.numbers for x in frames]);cal=json.loads(a.calibration.read_text());offset=np.array([cal['offsets'][f'54,{int((x.numbers==1).sum())}'] for x in frames]);plots={};training={};table=[]
for name in ['U0']+names:
 d=u if name=='U0' else a.suite/name/'eval_checkpoint_val'; m=json.loads((d/'metrics.json').read_text());q=np.load(d/'checkpoint_val_predictions.npz',allow_pickle=False);assert m['dataset']=='checkpoint_val' and m['n_configurations']==466 and np.array_equal(ids,q['source_index']) and np.array_equal(off,q['offsets']); assert m['selector_split_sha256']=='3b09a5151071606b9ac178c6e8a80c2f0467368ce79b339a7246fc76465f57b6' and m['calibration_sha256']=='908cea92780c4a947d5cd774c8155940c78a54b2a0612f337ef997346f93737b'
 raw=np.abs(q['energy']-y).mean();aligned=np.abs(q['energy']-y-offset).mean();h=np.abs(q['forces'][z==1]-f[z==1]).mean();cu=np.abs(q['forces'][z==29]-f[z==29]).mean();assert np.isclose(raw,m['raw_energy_mae_eV_per_configuration']) and np.isclose(aligned,m['train_offset_aligned_energy_mae_eV_per_configuration']) and np.isclose(h,m['forces']['H']['mae_eV_per_A']) and np.isclose(cu,m['forces']['Cu']['mae_eV_per_A']); t={'method':name,'family':'U0' if name=='U0' else ('RandomFill' if name.startswith('RandomFill') else 'Random'),'parameters':m['trainable_params'],'normalized_objective':m['normalized_objective'],'aligned_energy_mae':aligned,'raw_energy_mae':raw,'H_force_mae':h,'Cu_force_mae':cu,'best_step':''}
 if name!='U0':
  logs=[json.loads(x) for x in (a.suite/name/'training.jsonl').read_text().splitlines()];v=[r for r in logs if 'val_loss' in r];assert len(logs)==27000 and len(v)==24;t['best_step']=json.loads((a.suite/name/'training_summary.json').read_text())['best_step'];plots[name]=v;training[name]=np.array([r['train_loss'] for r in logs]);assert np.isfinite(training[name]).all()
 table.append(t)
with (a.out/'comparison.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
fig,ax=plt.subplots(figsize=(9,5))
for name,rows in plots.items(): ax.plot([r['step']/2250 for r in rows],[r['val_loss'] for r in rows],label=name,ls='--' if name.startswith('RandomFill') else '-',marker='.',lw=1.2)
ax.set(xlabel='Epoch',ylabel='Normalized checkpoint validation objective',yscale='log',title='30-group Random LoRA validation');ax.grid(alpha=.2);ax.legend(ncol=2);fig.savefig(a.out/'01_validation_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained'); colors=['#999999']+['#df9157']*3+['#426e9c']*3
for ax,key,title in zip(axes,['aligned_energy_mae','H_force_mae','Cu_force_mae'],['Aligned energy (eV/config.)','H force (eV/Å)','Cu force (eV/Å)']):
 ax.bar([r['method'] for r in table],[r[key] for r in table],color=colors);ax.set(title=title,ylabel='MAE');ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2,axis='y')
fig.suptitle('Shared checkpoint validation');fig.savefig(a.out/'02_metric_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5));window=200
for name,loss in training.items():
 means=np.convolve(loss,np.ones(window)/window,mode='valid');steps=np.arange(window,len(loss)+1)
 ax.plot(steps[::50]/2250,means[::50],label=name,ls='--' if name.startswith('RandomFill') else '-',lw=1.2)
ax.set(xlabel='Epoch',ylabel='Training objective (200-step moving mean)',yscale='log',title='30-group Random LoRA training');ax.grid(alpha=.2);ax.legend(ncol=2);fig.savefig(a.out/'03_training_curves.png',dpi=180,bbox_inches='tight');plt.close(fig)
(a.out/'summary.json').write_text(json.dumps(table,indent=2)+'\n');print('Verified metrics and wrote 30-group analysis')
