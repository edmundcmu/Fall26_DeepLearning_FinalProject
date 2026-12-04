"""Compute fixed U0 calibration on the full 2,250-frame training split."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from fairchem.core import FAIRChemCalculator
from src.data import CuHData
from src.objective import EnergyCalibration

RUN = Path('runs/full_2250_seed41')
CHECKPOINT = Path('/home/ubuntu/uma_cuh_baseline/checkpoints/checkpoints/uma-m-1p1.pt')
EXPECTED = 'c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    torch.manual_seed(41)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    print(f'GPU: {torch.cuda.get_device_name()}',flush=True)
    print('Verifying original U0 checkpoint hash...',flush=True)
    assert sha(CHECKPOINT)==EXPECTED
    print('U0 checkpoint hash verified.',flush=True)
    data=CuHData(); frames=data.load('train')
    ids=np.array([int(a.info['source_index']) for a in frames]); assert len(frames)==2250
    offsets=np.r_[0,np.cumsum([len(a) for a in frames])]
    energies=np.zeros(len(frames)); forces=np.zeros((offsets[-1],3)); start=0
    partial=RUN/'U0_train_partial.npz'
    final=RUN/'calibration.json'
    if final.exists(): raise FileExistsError('Calibration already exists; preserve completed run')
    if partial.exists():
        with np.load(partial) as state:
            assert np.array_equal(state['source_index'],ids)
            assert str(state['checkpoint_sha256'])==EXPECTED
            energies[:]=state['energy']; forces[:]=state['forces']; start=int(state['completed'])
        print(f'Resuming calibration inference at {start}/2250',flush=True)
    calc=FAIRChemCalculator.from_model_checkpoint(str(CHECKPOINT),task_name='oc20',inference_settings='traineval',device='cuda')
    for i in range(start,len(frames)):
        a=frames[i].copy(); a.info={'charge':0,'spin':0}; a.calc=calc
        e=float(a.get_potential_energy()); f=np.asarray(a.get_forces(apply_constraint=False),dtype=float)
        if not np.isfinite(e) or not np.isfinite(f).all(): raise FloatingPointError(f'Invalid prediction at source index {ids[i]}')
        energies[i]=e; forces[offsets[i]:offsets[i+1]]=f
        if (i+1)%50==0 or i+1==len(frames):
            tmp=RUN/'U0_train_partial.tmp.npz'
            np.savez_compressed(tmp,energy=energies,forces=forces,offsets=offsets,source_index=ids,completed=i+1,checkpoint_sha256=EXPECTED)
            tmp.replace(partial); print(f'U0 train inference {i+1}/2250',flush=True)
    ref=json.loads(Path('experiments/uma_cuh_baseline/reports/U0_val/metrics.json').read_text())
    assert ref['checkpoint_sha256']==EXPECTED
    calibration=EnergyCalibration.fit(frames,energies,forces,statistic='rms')
    assert calibration.provenance['n_frames']==2250
    calibration.save(final)
    print(final.read_text(),flush=True)
    print('CALIBRATION_COMPLETE',flush=True)

if __name__=='__main__': main()
