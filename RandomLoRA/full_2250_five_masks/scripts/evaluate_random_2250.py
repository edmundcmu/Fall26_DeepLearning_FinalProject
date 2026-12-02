"""Evaluate frozen U0 and best Full LoRA on the recorded checkpoint_val only."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from src.data import CuHData, SelectorSplit, SELECTOR_SPLIT_PATH, composition_key
from src.LoRA.uma import load_uma_model
from src.LoRA.config import LoRAConfig
from src.LoRA.model import LoRAModel
from src.objective import EnergyCalibration, SpeciesBalancedObjective
from scripts.train_full_2250 import make_graph, predict, CHECKPOINT
RUN = Path(os.environ["RANDOM_RUN_DIR"])


def main():
    torch.manual_seed(41)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = CuHData()
    split = SelectorSplit.load(SELECTOR_SPLIT_PATH, data)
    frames = split.subset(data.load('val'), 'checkpoint_val')
    assert len(frames) == 466
    ids = np.array([int(a.info['source_index']) for a in frames])
    graphs = [make_graph(a) for a in frames]
    cal = EnergyCalibration.load(RUN/'calibration.json')
    objective = SpeciesBalancedObjective(cal, weights=(.10,.45,.45), no_h_policy='population_unbiased')
    model = load_uma_model(CHECKPOINT, device='cuda')
    lora = LoRAModel(model, LoRAConfig.from_yaml('configs/adapter_selection.yaml'))
    best = lora.load_adapters(RUN/'best_adapters.pt')
    groups = lora.active_groups()
    model.to('cuda').eval()
    labels_e = np.array([a.get_potential_energy() for a in frames])
    labels_f = np.concatenate([a.get_forces(apply_constraint=False) for a in frames])
    species = np.concatenate([a.numbers for a in frames])
    offsets = np.array([cal.offsets[composition_key(a)] for a in frames])
    result = {'split':'checkpoint_val', 'n_frames':len(frames), 'best_checkpoint':best,
              'fixed_calibration':'U0 offsets and scales fitted on 2250 training frames',
              'test_used':False, 'models':{}}
    for name,active in [('Random_LoRA', groups)]:
        lora.activate(active); energies=[]; forces=[]; losses=[]
        with torch.enable_grad():
            for i,(frame, graph) in enumerate(zip(frames,graphs)):
                energy, force = predict(model,graph)
                losses.append(float(objective.torch_loss(energy,force,[frame]).detach()))
                energies.append(float(energy.detach().cpu().reshape(-1)[0]))
                forces.append(force.detach().cpu().numpy().reshape(-1,3))
                if (i+1)%100 == 0: print(f'{name} {i+1}/{len(frames)}',flush=True)
        energies=np.array(energies); forces=np.concatenate(forces)
        if not np.isfinite(energies).all() or not np.isfinite(forces).all():
            raise FloatingPointError(f'{name} predictions are non-finite')
        result['models'][name]={'raw_energy_MAE_eV_per_configuration':float(np.abs(energies-labels_e).mean()),
            'aligned_energy_MAE_eV_per_configuration':float(np.abs(energies-offsets-labels_e).mean()),
            'H_force_component_MAE_eV_per_A':float(np.abs(forces[species==1]-labels_f[species==1]).mean()),
            'Cu_force_component_MAE_eV_per_A':float(np.abs(forces[species==29]-labels_f[species==29]).mean()),
            'normalized_objective':float(np.mean(losses))}
        np.savez_compressed(RUN/f'{name}_checkpoint_val_predictions.npz', energy=energies, forces=forces, source_index=ids, offsets=np.r_[0,np.cumsum([len(a) for a in frames])])
    (RUN/'checkpoint_val_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2),flush=True)
    print('EVALUATION_COMPLETE',flush=True)

if __name__=='__main__': main()
