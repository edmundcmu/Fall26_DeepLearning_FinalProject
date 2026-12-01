"""Frozen UMA U0 inference on all 1,035 previously held-out test-family frames."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from ase.io import read
from fairchem.core import FAIRChemCalculator

ROOT = Path('/home/ubuntu/uma_cuh_baseline')
RUN = ROOT/'reports/U0_test_full_1035'
sys.path.insert(0, str(ROOT/'scripts'))
from common import metrics


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    checkpoint = ROOT/'checkpoints/checkpoints/uma-m-1p1.pt'
    expected = 'c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68'
    testfile = RUN/'test_full.extxyz'
    manifest = json.loads((RUN/'test_manifest.json').read_text())
    assert digest(testfile) == manifest['test_file_sha256']
    actual_checkpoint = digest(checkpoint)
    assert actual_checkpoint == expected, f'Unexpected checkpoint hash: {actual_checkpoint}'
    frames = read(testfile, ':')
    ids = np.array([int(a.info['source_index']) for a in frames])
    assert len(frames) == 1035 and ids.tolist() == manifest['test_source_indices']
    cal = json.loads((RUN/'calibration.json').read_text())
    offsets = {'Cu54': float(cal['offsets']['54,0']), 'H2Cu54': float(cal['offsets']['54,2'])}
    sizes = np.array([len(a) for a in frames]); boundaries = np.r_[0, sizes.cumsum()]
    energies = np.zeros(len(frames)); forces = np.zeros((boundaries[-1], 3))
    start = 0
    partial = RUN/'partial_predictions.npz'
    if partial.exists():
        with np.load(partial) as state:
            assert np.array_equal(state['source_index'], ids)
            assert str(state['checkpoint_sha256']) == expected
            energies[:] = state['energy']; forces[:] = state['forces']; start = int(state['completed'])
        print(f'Resuming at {start}/{len(frames)}', flush=True)
    torch.manual_seed(41)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    calc = FAIRChemCalculator.from_model_checkpoint(str(checkpoint), task_name='oc20', inference_settings='traineval', device='cuda')
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    for i in range(start, len(frames)):
        a = frames[i].copy(); a.info = {'charge': 0, 'spin': 0}; a.calc = calc
        e = float(a.get_potential_energy()); f = np.array(a.get_forces(apply_constraint=False), copy=True)
        if not np.isfinite(e) or not np.isfinite(f).all():
            raise ValueError(f'Non-finite U0 prediction at source index {ids[i]}')
        energies[i] = e; forces[boundaries[i]:boundaries[i+1]] = f
        if (i+1) % 25 == 0 or i+1 == len(frames):
            tmp = RUN/'partial_predictions.tmp.npz'
            np.savez_compressed(tmp, energy=energies, forces=forces, offsets=boundaries, source_index=ids, completed=i+1, checkpoint_sha256=expected)
            tmp.replace(partial)
            print(f'Inference {i+1}/{len(frames)}', flush=True)
    torch.cuda.synchronize()
    result = metrics(frames, energies, [forces[boundaries[i]:boundaries[i+1]] for i in range(len(frames))], offsets)
    result.update(label='Frozen U0', split='full test cell family', checkpoint_sha256=actual_checkpoint, test_file_sha256=manifest['test_file_sha256'], calibration='fixed U0 offsets fitted on original 500 training configurations', energy_offsets_eV=offsets, task='oc20', inference_settings='traineval', test_frames_previously_sealed=True, gpu=torch.cuda.get_device_name(), gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), prediction_seconds_this_invocation=time.perf_counter()-clock, resumed_from=start, force_mask='all stored atoms')
    (RUN/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(RUN/'test_predictions.npz', energy=energies, forces=forces, offsets=boundaries, source_index=ids)
    print(json.dumps(result, indent=2), flush=True)
    print('INFERENCE_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
