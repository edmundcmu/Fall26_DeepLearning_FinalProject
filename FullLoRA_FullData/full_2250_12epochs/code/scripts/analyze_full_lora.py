#!/usr/bin/env python3
"""Analyze the recorded checkpoint-validation predictions; does not open test data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--val', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--expected-steps', type=int, default=27000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((args.run / 'checkpoint_val_metrics.json').read_text())
    calibration = json.loads((args.run / 'calibration.json').read_text())
    models = {name: np.load(args.run / f'{name}_checkpoint_val_predictions.npz')
              for name in ('U0', 'Full_LoRA')}
    ids = models['U0']['source_index']
    assert len(ids) == len(set(ids)) == metrics['n_frames'] == 466
    assert np.array_equal(ids, models['Full_LoRA']['source_index'])
    frames_by_id = {int(a.info['source_index']): a for a in read(args.val, index=':')}
    frames = [frames_by_id[int(i)] for i in ids]
    atom_offsets = np.r_[0, np.cumsum([len(a) for a in frames])]
    for pred in models.values():
        assert np.array_equal(atom_offsets, pred['offsets'])
    labels_e = np.array([a.get_potential_energy() for a in frames])
    labels_f = np.concatenate([a.get_forces(apply_constraint=False) for a in frames])
    species = np.concatenate([a.numbers for a in frames])
    energy_offsets = np.array([calibration['offsets'][f"54,{int((a.numbers == 1).sum())}"] for a in frames])
    records = [json.loads(line) for line in (args.run / 'training.jsonl').read_text().splitlines()]
    by_step = {r['step']: r for r in records}
    records = [by_step[s] for s in sorted(by_step)]
    assert records[-1]['step'] == args.expected_steps
    steps = np.array([r['step'] for r in records])
    train = np.array([r['train_loss'] for r in records])
    val = [r for r in records if 'val_loss' in r]
    assert len(val) == args.expected_steps // 1125
    for name, pred in models.items():
        m = metrics['models'][name]
        assert np.isclose(np.abs(pred['energy'] - energy_offsets - labels_e).mean(), m['aligned_energy_MAE_eV_per_configuration'], rtol=1e-6)
        for element, key in [(1, 'H_force_component_MAE_eV_per_A'), (29, 'Cu_force_component_MAE_eV_per_A')]:
            assert np.isclose(np.abs(pred['forces'][species == element] - labels_f[species == element]).mean(), m[key], rtol=1e-6)
    def save(fig, name):
        fig.savefig(args.out / name, dpi=200, bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    n = 225
    smooth = np.convolve(train, np.ones(n) / n, mode='valid')
    ax.plot(steps[n-1:]/2250, smooth, color='#6996c7', label='Training loss (225-step mean)')
    ax.plot([r['step']/2250 for r in val], [r['val_loss'] for r in val], 'o-', color='#cc524b', label='Checkpoint validation')
    ax.axvline(metrics['best_checkpoint']['step']/2250, color='black', ls='--', lw=1, label='Selected checkpoint')
    ax.set(xlabel='Epoch (2,250 updates)', ylabel='Normalized objective', yscale='log', title='Full LoRA learning and checkpoint selection')
    ax.grid(alpha=.2); ax.legend(); save(fig, '01_training_validation.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True, sharey=True)
    for ax, (name, pred) in zip(axes, models.items()):
        aligned = pred['energy'] - energy_offsets
        ax.scatter(labels_e, aligned, s=9, alpha=.4)
        lo, hi = min(labels_e.min(), aligned.min()), max(labels_e.max(), aligned.max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        mae = metrics['models'][name]['aligned_energy_MAE_eV_per_configuration']
        ax.set(title=f'{name}: MAE {mae:.4f} eV/config.', xlabel='DFT energy (eV)', ylabel='Aligned prediction (eV)')
        ax.grid(alpha=.2)
    fig.suptitle('Checkpoint validation: energy parity, training-derived offsets'); save(fig, '02_energy_parity.png')
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout='constrained')
    for row, (name, pred) in enumerate(models.items()):
        for col, (element, label, key) in enumerate([(1, 'H', 'H_force_component_MAE_eV_per_A'), (29, 'Cu', 'Cu_force_component_MAE_eV_per_A')]):
            ax = axes[row, col]; ref = labels_f[species == element].ravel(); estimated = pred['forces'][species == element].ravel()
            ax.hexbin(ref, estimated, gridsize=60, mincnt=1, bins='log', cmap='viridis')
            lo, hi = min(ref.min(), estimated.min()), max(ref.max(), estimated.max())
            ax.plot([lo, hi], [lo, hi], 'r--', lw=1)
            ax.set(title=f'{name} {label}: MAE {metrics["models"][name][key]:.4f} eV/Å', xlabel='DFT force component (eV/Å)', ylabel='Predicted force component (eV/Å)')
    fig.suptitle('Checkpoint validation: force parity'); save(fig, '03_force_parity.png')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for name, pred in models.items():
        axes[0].hist(pred['energy']-energy_offsets-labels_e, bins=60, histtype='step', density=True, label=name)
        for ax, element in zip(axes[1:], [1, 29]):
            ax.hist((pred['forces'][species == element]-labels_f[species == element]).ravel(), bins=100, histtype='step', density=True, label=name)
    for ax, title, unit in zip(axes, ['Aligned energy residual', 'H force residual', 'Cu force residual'], ['eV/config.', 'eV/Å', 'eV/Å']):
        ax.set(title=title, xlabel=unit, ylabel='Density'); ax.legend(); ax.grid(alpha=.2)
    save(fig, '04_error_distributions.png')
    with (args.out / 'per_configuration.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['source_index','n_H','DFT_energy_eV','U0_aligned_energy_error_eV','Full_LoRA_aligned_energy_error_eV','U0_Cu_force_MAE','Full_LoRA_Cu_force_MAE','U0_H_force_MAE','Full_LoRA_H_force_MAE'])
        for i, frame in enumerate(frames):
            sl = slice(atom_offsets[i], atom_offsets[i+1]); nums = frame.numbers
            errs = {name: pred['forces'][sl] - labels_f[sl] for name,pred in models.items()}
            force_mae = lambda name, element: float(np.abs(errs[name][nums == element]).mean()) if (nums == element).any() else ''
            writer.writerow([int(ids[i]), int((nums == 1).sum()), labels_e[i], *[float(pred['energy'][i]-energy_offsets[i]-labels_e[i]) for pred in models.values()], force_mae('U0',29), force_mae('Full_LoRA',29), force_mae('U0',1), force_mae('Full_LoRA',1)])
    a, b = metrics['models']['U0'], metrics['models']['Full_LoRA']
    fields = [('Normalized objective', 'normalized_objective'),
              ('Aligned energy MAE (eV/configuration)', 'aligned_energy_MAE_eV_per_configuration'),
              ('Raw energy MAE (eV/configuration)', 'raw_energy_MAE_eV_per_configuration'),
              ('H force component MAE (eV/Å)', 'H_force_component_MAE_eV_per_A'),
              ('Cu force component MAE (eV/Å)', 'Cu_force_component_MAE_eV_per_A')]
    lines = ['# Full LoRA: 2,250-frame training and checkpoint validation', '',
             f"Training: {args.expected_steps:,} updates, batch size 1, seed 41; {args.expected_steps/2250:g} epochs. Calibration was fitted only on the 2,250 training frames.",
             f"Validation: {len(ids)} checkpoint_val frames; best checkpoint step {metrics['best_checkpoint']['step']:,} (epoch {metrics['best_checkpoint']['step']/2250:g}).", '',
             '| Metric | Frozen U0 | Best Full LoRA |', '| --- | ---: | ---: |']
    for label, key in fields:
        lines.append(f'| {label} | {a[key]:.6g} | {b[key]:.6g} |')
    lines += ['', 'Energy alignment uses fixed composition-dependent offsets estimated from frozen U0 on the training split; raw and aligned energy errors answer different questions.',
              'The same checkpoint_val frames selected the best checkpoint and produced these metrics, so they are not an independent final performance estimate. The test split was not read during this training or analysis; frozen U0 was evaluated on that test family in an earlier experiment, so it is not a completely unseen test set for the project.',
              'The figure 01 shows the 225-update moving average of single-frame training losses and half-epoch validation measurements. Figures 02–04 compare energy and force predictions; per_configuration.csv records per-frame residuals. The results cover one training seed.', '']
    (args.out / 'ANALYSIS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Analyzed {len(ids)} validation frames; best step {metrics["best_checkpoint"]["step"]}.')

if __name__ == '__main__':
    main()
