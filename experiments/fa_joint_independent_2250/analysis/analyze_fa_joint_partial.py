from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent; root=here.parents[2]; exp=here.parent
full=root/'experiments/full_lora/full_2250_12epochs/artifacts'; base=json.loads((full/'checkpoint_val_metrics.json').read_text())['models']; m=json.loads((exp/'fa_joint/evaluation/metrics.json').read_text()); joint={'aligned_energy_MAE_eV_per_configuration':m['train_offset_aligned_energy_mae_eV_per_configuration'],'raw_energy_MAE_eV_per_configuration':m['raw_energy_mae_eV_per_configuration'],'H_force_component_MAE_eV_per_A':m['forces']['H']['mae_eV_per_A'],'Cu_force_component_MAE_eV_per_A':m['forces']['Cu']['mae_eV_per_A'],'normalized_objective':m['normalized_objective']}; keys=list(joint); r=list(csv.DictReader((root/'experiments/random_lora/analysis/run_metrics.csv').open())); names=['U0','Full LoRA']+[f'Random {i}' for i in range(1,6)]+['FA-JOINT']; scores=[base['U0'],base['Full_LoRA']]+[{k:float(row[k]) for k in keys} for row in r]+[joint]
with (here/'comparison_partial.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['method']+keys);w.writeheader();w.writerows([{'method':n,**s} for n,s in zip(names,scores)])
fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained');colors=['#999','#345c89']+['#df9157']*5+['#3a8f70']
for ax,k,title in zip(axes,[keys[0],keys[2],keys[3]],['Aligned energy (eV/config.)','H force (eV/Å)','Cu force (eV/Å)']):
 ax.bar(names,[s[k] for s in scores],color=colors);ax.set(title=title,ylabel='MAE');ax.tick_params(axis='x',rotation=45);ax.grid(axis='y',alpha=.2)
fig.suptitle('Checkpoint validation: FA-Independent training in progress');fig.savefig(here/'01_metric_comparison_partial.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5))
for name,path in [('Full LoRA',full/'training.jsonl'),('FA-JOINT',exp/'fa_joint/training.jsonl')]:
 rows=[json.loads(x) for x in path.read_text().splitlines()];v=[r for r in rows if 'val_loss' in r];assert len(v)==24;ax.plot([r['step']/2250 for r in v],[r['val_loss'] for r in v],label=name,marker='.',lw=1.5)
ax.set(xlabel='Epoch',ylabel='Normalized validation objective',yscale='log',title='Checkpoint validation across epochs');ax.legend();ax.grid(alpha=.2);fig.savefig(here/'02_validation_curves_partial.png',dpi=180,bbox_inches='tight');plt.close(fig)
print('Wrote provisional FA-JOINT comparison')
