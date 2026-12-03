#!/usr/bin/env python3
"""Analyze five completed Random LoRA runs on the same checkpoint validation split."""
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--full',type=Path,required=True)
    p.add_argument('--val',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.suite/'mask_manifest.json').read_text())
    assert len(manifest['runs'])==5 and len({r['candidate_index'] for r in manifest['runs']})==5
    baseline=json.loads((args.full/'checkpoint_val_metrics.json').read_text())
    cal=json.loads((args.full/'calibration.json').read_text())
    keys=['normalized_objective','aligned_energy_MAE_eV_per_configuration','raw_energy_MAE_eV_per_configuration','H_force_component_MAE_eV_per_A','Cu_force_component_MAE_eV_per_A']
    labels=['Normalized objective','Aligned energy MAE (eV/config.)','Raw energy MAE (eV/config.)','H force MAE (eV/Å)','Cu force MAE (eV/Å)']
    preds={name:np.load(args.full/f'{name}_checkpoint_val_predictions.npz') for name in ['U0','Full_LoRA']}
    scores={'U0':baseline['models']['U0'],'Full LoRA':baseline['models']['Full_LoRA']}
    ids=preds['U0']['source_index']; assert len(ids)==len(set(ids))==466
    frames_by_id={int(a.info['source_index']):a for a in read(args.val,index=':')}
    frames=[frames_by_id[int(i)] for i in ids]; offsets=np.r_[0,np.cumsum([len(a) for a in frames])]
    labels_e=np.array([a.get_potential_energy() for a in frames]); labels_f=np.concatenate([a.get_forces(apply_constraint=False) for a in frames]); species=np.concatenate([a.numbers for a in frames])
    energy_offsets=np.array([cal['offsets'][f"54,{int((a.numbers==1).sum())}"] for a in frames])
    logs={}; best={}
    for entry in manifest['runs']:
        name=entry['name']; run=args.suite/name
        assert (run/'training_complete.txt').read_text().strip()=='TRAINING_COMPLETE'
        assert (run/'evaluation_complete.txt').read_text().strip()=='EVALUATION_COMPLETE'
        m=json.loads((run/'checkpoint_val_metrics.json').read_text())
        assert m['n_frames']==466 and m['test_used'] is False
        scores[name]=m['models']['Random_LoRA']; best[name]=m['best_checkpoint']
        preds[name]=np.load(run/'Random_LoRA_checkpoint_val_predictions.npz')
        records=[json.loads(x) for x in (run/'training.jsonl').read_text().splitlines()]
        records=list({r['step']:r for r in records}.values()); records.sort(key=lambda r:r['step'])
        assert records[-1]['step']==27000 and sum('val_loss' in r for r in records)==24
        logs[name]=records
    for name,pred in preds.items():
        assert np.array_equal(ids,pred['source_index']) and np.array_equal(offsets,pred['offsets'])
        lookup='Full LoRA' if name=='Full_LoRA' else name; m=scores[lookup]
        assert np.isclose(np.abs(pred['energy']-energy_offsets-labels_e).mean(),m[keys[1]],rtol=1e-6)
        for e,k in [(1,keys[3]),(29,keys[4])]: assert np.isclose(np.abs(pred['forces'][species==e]-labels_f[species==e]).mean(),m[k],rtol=1e-6)
    def save(fig,name):fig.savefig(args.out/name,dpi=200,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for name,records in logs.items():
        v=[r for r in records if 'val_loss' in r];ax.plot([r['step']/2250 for r in v],[r['val_loss'] for r in v],marker='.',lw=1,label=name)
    fv=[json.loads(x) for x in (args.full/'training.jsonl').read_text().splitlines()];fv=[r for r in fv if 'val_loss' in r]
    ax.plot([r['step']/2250 for r in fv],[r['val_loss'] for r in fv],color='black',lw=2,ls='--',label='Full LoRA')
    ax.set(xlabel='Epoch',ylabel='Normalized validation objective',yscale='log',title='Checkpoint validation across random masks');ax.grid(alpha=.2);ax.legend(ncol=2);save(fig,'01_validation_curves.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
    names=['U0','Full LoRA']+[r['name'] for r in manifest['runs']]; colors=['#999999','#344d7a']+['#e48451']*5
    for ax,k,title in zip(axes,[keys[1],keys[3],keys[4]],['Aligned energy (eV/config.)','H force (eV/Å)','Cu force (eV/Å)']):
        ax.bar(names,[scores[n][k] for n in names],color=colors);ax.set(title=title,ylabel='MAE');ax.tick_params(axis='x',rotation=45);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Best checkpoints on shared checkpoint_val');save(fig,'02_metric_comparison.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    for name in ['U0','Full_LoRA']+[r['name'] for r in manifest['runs']]:
        pred=preds[name]; style={'lw':2} if name in ('U0','Full_LoRA') else {'alpha':.6,'lw':1}
        axes[0].hist(pred['energy']-energy_offsets-labels_e,bins=60,density=True,histtype='step',label=name,**style)
        for ax,e in zip(axes[1:],[1,29]):ax.hist((pred['forces'][species==e]-labels_f[species==e]).ravel(),bins=100,density=True,histtype='step',label=name,**style)
    for ax,title in zip(axes,['Aligned energy residual','H force residual','Cu force residual']):ax.set(title=title,ylabel='Density');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);save(fig,'03_residual_distributions.png')
    fig,axes=plt.subplots(2,4,figsize=(16,8),sharex=True,sharey=True,layout='constrained')
    for ax,name in zip(axes.flat,['U0','Full_LoRA']+[r['name'] for r in manifest['runs']]):
        y=preds[name]['energy']-energy_offsets; ax.scatter(labels_e,y,s=6,alpha=.4)
        lo=min(labels_e.min(),y.min());hi=max(labels_e.max(),y.max());ax.plot([lo,hi],[lo,hi],'k--',lw=.8)
        ax.set(title=name,xlabel='DFT energy (eV)',ylabel='Aligned prediction (eV)');ax.grid(alpha=.15)
    axes.flat[-1].axis('off');fig.suptitle('Energy parity on checkpoint validation');save(fig,'04_energy_parity.png')
    with (args.out/'per_configuration.csv').open('w',newline='') as f:
        headers=['source_index','n_H','DFT_energy_eV']
        for name in preds:headers += [f'{name}_energy_residual_eV',f'{name}_Cu_force_MAE',f'{name}_H_force_MAE']
        writer=csv.writer(f);writer.writerow(headers)
        for i,frame in enumerate(frames):
            sl=slice(offsets[i],offsets[i+1]);num=frame.numbers;row=[int(ids[i]),int((num==1).sum()),labels_e[i]]
            for pred in preds.values():
                diff=pred['forces'][sl]-labels_f[sl]
                row += [float(pred['energy'][i]-energy_offsets[i]-labels_e[i]),float(np.abs(diff[num==29]).mean()),float(np.abs(diff[num==1]).mean()) if (num==1).any() else '']
            writer.writerow(row)
    rows=[]
    for entry in manifest['runs']:
        n=entry['name'];rows.append({'run':n,'candidate_index':entry['candidate_index'],'groups':','.join(entry['groups']),'trainable_parameters':entry['trainable_parameters'],'best_step':best[n]['step'],**{k:scores[n][k] for k in keys}})
    with (args.out/'run_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    stats={k:{'mean':float(np.mean([r[k] for r in rows])),'sample_std':float(np.std([r[k] for r in rows],ddof=1))} for k in keys}
    result={'split':'checkpoint_val','n_frames':466,'test_used':False,'full_checkpoint':baseline['best_checkpoint'],'masks':rows,'random_mean_sample_std':stats,'baseline':scores['U0'],'full_lora':scores['Full LoRA']}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Random LoRA full-data results','', 'Five distinct masks sampled uniformly without replacement from 11 inclusion-maximal candidates; the training seed was 41 for all five. The 50% budget is an upper bound and actual parameter counts differ.', '', '| Metric | U0 | Full LoRA | Random mean ± sample SD |','|---|---:|---:|---:|']
    for label,k in zip(labels,keys):lines.append(f"| {label} | {scores['U0'][k]:.6g} | {scores['Full LoRA'][k]:.6g} | {stats[k]['mean']:.6g} ± {stats[k]['sample_std']:.6g} |")
    lines+=['','Each method was evaluated on the same 466 checkpoint_val frames, also used to select its best checkpoint. This is not an independent final test estimate. Earlier work evaluated frozen U0 on the test family; no test labels were opened in these runs. Five masks with one shared training seed characterize mask variability only; sampling without replacement is not independent sampling. Energy alignment uses offsets fitted from frozen U0 on the training set.','']
    (args.out/'ANALYSIS.md').write_text('\n'.join(lines))
    print('Validated and analyzed five runs.')

if __name__=='__main__':main()
