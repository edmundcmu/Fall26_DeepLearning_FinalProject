"""Inference-time leave-one-adapter-group-out on checkpoint_val; no retraining or test set."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import torch,yaml
from src.data import load_dataset
from src.LoRA import AdaptedUMA,LoRAConfig
from src.objective import objective_from_config
from src.evaluate import evaluate_model
from src.utils.runtime import seed_everything,file_sha256

base=Path.home()/'runs/fa30_group_ablation_s41';base.mkdir(parents=True,exist_ok=True)
config=Path('configs/adapter_selection_30g_L1000.yaml');cfg=yaml.safe_load(config.read_text());checkpoint=Path.home()/'uma_cuh_baseline/checkpoints/checkpoints/uma-m-1p1.pt'
expected_ckpt='c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68';assert file_sha256(checkpoint)==expected_ckpt
expected={'FA-JOINT':'9e47d275cc77a2d1c29b66fbe634f2472bb45cad9f3f94425782d8ae8b404625','FA-Independent':'1f66f73cc2738b1703be5e23e5a44c54dfb917101a8674c7b19e3944194e9bb6'}
def status(x):
 temp=base/'status.tmp';temp.write_text(json.dumps(x,indent=2)+'\n');os.replace(temp,base/'status.json')
seed_everything(41);objective,calibration=objective_from_config(cfg['objective']);frames=load_dataset('checkpoint_val');assert len(frames)==466
model=AdaptedUMA.from_checkpoint(checkpoint,LoRAConfig.from_yaml(config),device='cuda',task=cfg['model']['task']);start=time.perf_counter();done=[]
for name in expected:
 d=base/name;d.mkdir(exist_ok=True);adapter=d/'best_adapters.pt';assert file_sha256(adapter)==expected[name]
 model.load_adapters(adapter);active=model.active_groups();assert len(active)==(19 if name=='FA-JOINT' else 21)
 # First reproduce the published model's own predictions, not merely its objective.
 target=np.load(d/'reference_predictions.npz',allow_pickle=False);assert np.array_equal(target['source_index'],[int(a.info['source_index']) for a in frames])
 metrics,energy,forces=evaluate_model(model,frames,calibration,objective);f=np.concatenate(forces);assert np.allclose(energy,target['energy'],rtol=0,atol=3e-5) and np.allclose(f,target['forces'],rtol=0,atol=3e-5), 'baseline predictions do not reproduce reference'
 baseline=float(metrics['normalized_objective']);(d/'baseline.json').write_text(json.dumps({'metrics':metrics,'adapter_sha256':expected[name],'active_groups':active},indent=2,allow_nan=False)+'\n')
 for group in active:
  dest=d/f'without_{group}.json'
  if dest.exists(): done.append(f'{name}:{group}');continue
  status({'status':'RUNNING','model':name,'removed_group':group,'completed':done,'elapsed_seconds':time.perf_counter()-start})
  model.activate([g for g in active if g!=group]);t=time.perf_counter();out,e,f=evaluate_model(model,frames,calibration,objective)
  record={'method':name,'removed_group':group,'remaining_groups':model.active_groups(),'removed_params':model.param_count([group]),'baseline_objective':baseline,'ablated_objective':out['normalized_objective'],'delta_objective':out['normalized_objective']-baseline,'metrics':out,'elapsed_prediction_seconds':time.perf_counter()-t,'adapter_sha256':expected[name]}
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');os.replace(tmp,dest);done.append(f'{name}:{group}')
  model.activate(active)
status({'status':'COMPLETE','completed':done,'elapsed_seconds':time.perf_counter()-start});print('Completed all',len(done),'ablations',flush=True)
