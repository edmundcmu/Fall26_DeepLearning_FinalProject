"""Tests for src.data and src.objective (IDL Eq. 2).

The objective tests use small stand-ins for ase.Atoms, so they need only NumPy and
PyTorch. Tests that read the real extxyz files are skipped when ase is not installed.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import PREPARED_DIR, REPO_ROOT, composition_key
from src.objective import (ROW_E, ROW_F_CU, ROW_F_H, EnergyCalibration,
                           SpeciesBalancedObjective, TargetStack)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((PREPARED_DIR / "manifest.json").read_text())


def source_ids(split):
    return [int(s["source_index"]) for s in MANIFEST["structures"] if s["split"] == split]


class FakeAtoms:
    """The part of ase.Atoms the objective reads."""

    def __init__(self, n_h, source_index, rng):
        self.numbers = np.array([29] * 54 + [1] * n_h)
        self.info = {"source_index": source_index}
        self._energy = float(rng.normal(-170.0, 1.0))
        self._forces = rng.normal(0.0, 0.1, size=(len(self.numbers), 3))

    def __len__(self):
        return len(self.numbers)

    def get_potential_energy(self):
        return self._energy

    def get_forces(self, apply_constraint=False):
        return self._forces.copy()


def calibration():
    return EnergyCalibration(offsets={(54, 0): -0.14, (54, 2): -2.46}, sigma_e=0.29,
                             sigma_h=0.18, sigma_cu=0.045, provenance={})


def batch_and_predictions(n_h_per_frame, seed=0):
    rng = np.random.default_rng(seed)
    batch = [FakeAtoms(n_h, 1000 + i, rng) for i, n_h in enumerate(n_h_per_frame)]
    energy = np.array([a.get_potential_energy() for a in batch]) + rng.normal(0.0, 0.5, len(batch))
    forces = np.concatenate([a.get_forces() for a in batch]) + rng.normal(0.0, 0.05, (sum(map(len, batch)), 3))
    return batch, energy, forces


def residual_stack(batch, energy, forces, cal):
    """Rows [E, F_0x, F_0y, F_0z, ...] per frame, as TargetStack documents."""
    values, frame, row_type, atom = [], [], [], []
    start = 0
    for i, a in enumerate(batch):
        offset = cal.offsets[composition_key(a)]
        values.append(energy[i] - offset - a.get_potential_energy())
        frame.append(i), row_type.append(ROW_E), atom.append(-1)
        res = forces[start:start + len(a)] - a.get_forces()
        for j, z in enumerate(a.numbers):
            for c in range(3):
                values.append(res[j, c])
                frame.append(i), row_type.append(ROW_F_H if z == 1 else ROW_F_CU), atom.append(j)
        start += len(a)
    return TargetStack(np.array(values), np.array(frame), np.array(row_type), np.array(atom),
                       np.array([a.info["source_index"] for a in batch]))


@pytest.mark.parametrize("policy", ["renormalize", "skip_term", "population_unbiased"])
@pytest.mark.parametrize("n_h_per_frame", [[2], [0], [2, 0, 2], [0, 0]])
def test_numpy_and_torch_objective_agree(policy, n_h_per_frame):
    cal = calibration()
    objective = SpeciesBalancedObjective(cal, no_h_policy=policy)
    batch, energy, forces = batch_and_predictions(n_h_per_frame)
    loss = objective.torch_loss(torch.tensor(energy, dtype=torch.float64),
                                torch.tensor(forces, dtype=torch.float64), batch)
    value = objective.numpy_value(residual_stack(batch, energy, forces, cal))
    assert value == pytest.approx(float(loss), rel=1e-10)


def test_default_policy_is_the_locked_one():
    import yaml
    locked = yaml.safe_load((REPO_ROOT / "configs/adapter_selection.yaml").read_text())
    assert SpeciesBalancedObjective(calibration()).no_h_policy == locked["objective"]["no_h_policy"]


@pytest.mark.parametrize("policy", ["renormalize", "population_unbiased"])
def test_row_weights_reproduce_eq2(policy):
    cal = calibration()
    objective = SpeciesBalancedObjective(cal, no_h_policy=policy)
    batch, energy, forces = batch_and_predictions([2, 0, 2])
    stack = residual_stack(batch, energy, forces, cal)
    r = stack.values
    e, h, cu = (stack.row_type == t for t in (ROW_E, ROW_F_H, ROW_F_CU))
    w_h = 0.45 if policy == "renormalize" else 0.45 * (2 / 3) / objective.training_h_fraction
    expected = (0.10 * np.mean((r[e] / cal.sigma_e) ** 2) + w_h * np.mean((r[h] / cal.sigma_h) ** 2)
                + 0.45 * np.mean((r[cu] / cal.sigma_cu) ** 2))
    assert objective.numpy_value(stack) == pytest.approx(expected, rel=1e-12)


def test_no_h_policies_weight_a_cu_only_batch():
    cal = calibration()
    weights = {p: SpeciesBalancedObjective(cal, no_h_policy=p)._weights(False)
               for p in ("renormalize", "skip_term")}
    assert weights["renormalize"] == pytest.approx((0.10 / 0.55, 0.0, 0.45 / 0.55))
    assert weights["skip_term"] == pytest.approx((0.10, 0.0, 0.45))


def test_calibration_refuses_non_training_frames():
    rng = np.random.default_rng(0)
    frames = [FakeAtoms(2, source_ids("train")[0], rng), FakeAtoms(2, source_ids("val")[0], rng)]
    with pytest.raises(ValueError, match="Non-training"):
        EnergyCalibration.fit(frames, np.zeros(2), np.zeros((112, 3)))


def test_calibration_save_refuses_overwrite(tmp_path):
    path = tmp_path / "calibration.json"
    calibration().save(path)
    assert EnergyCalibration.load(path) == calibration()
    with pytest.raises(FileExistsError):
        calibration().save(path)


# --- real data (needs ase) ----------------------------------------------------------------

def test_test_split_is_locked():
    pytest.importorskip("ase")
    from src.data import CuHData

    with pytest.raises(PermissionError):
        CuHData().load("test")


def test_calibration_reproduces_the_full_lora_run():
    """src/ must give the calibration experiments/random_lora_preliminary/runs/lall used (legacy 500/100/200)."""
    pytest.importorskip("ase")
    from src.data import LEGACY_PREPARED_DIR, CuHData

    u0 = np.load(ROOT / "experiments/uma_cuh_baseline/reports/U0_val/train_predictions.npz")
    by_id = {int(a.info["source_index"]): a for a in CuHData(LEGACY_PREPARED_DIR).load("train")}
    frames = [by_id[int(i)] for i in u0["source_index"]]
    fitted = EnergyCalibration.fit(frames, u0["energy"], u0["forces"], statistic="rms",
                                   prepared_dir=LEGACY_PREPARED_DIR)
    saved = EnergyCalibration.load(ROOT / "experiments/random_lora_preliminary/runs/lall/calibration.json")
    assert fitted.offsets.keys() == saved.offsets.keys()
    for key in saved.offsets:
        assert fitted.offsets[key] == pytest.approx(saved.offsets[key], rel=1e-9)
    for name in ("sigma_e", "sigma_h", "sigma_cu"):
        assert getattr(fitted, name) == pytest.approx(getattr(saved, name), rel=1e-9)
    assert fitted.provenance == saved.provenance


# --- TargetStack ---------------------------------------------------------------------------

def test_target_stack_layout_matches_the_documented_rows():
    cal = calibration()
    batch, energy, forces = batch_and_predictions([2, 0, 2])
    pred = TargetStack.from_predictions(batch, energy, forces, cal)
    labels = TargetStack.from_labels(batch)
    expected = residual_stack(batch, energy, forces, cal)  # prediction - label, by hand
    diff = pred - labels
    diff.assert_aligned(expected)
    assert np.allclose(diff.values, expected.values, rtol=0, atol=1e-12)
    assert len(labels.values) == 169 + 163 + 169  # 1 + 56*3, 1 + 54*3, 1 + 56*3
    assert objective_value_matches(diff, expected)


def objective_value_matches(a, b):
    objective = SpeciesBalancedObjective(calibration())
    return objective.numpy_value(a) == pytest.approx(objective.numpy_value(b), rel=1e-12)


def test_target_stack_concat_round_trip_and_alignment_checks():
    cal = calibration()
    batch, energy, forces = batch_and_predictions([2, 0, 2, 0])
    whole = TargetStack.from_predictions(batch, energy, forces, cal)
    n0 = len(batch[0]) + len(batch[1])
    parts = [TargetStack.from_predictions(batch[:2], energy[:2], forces[:n0], cal),
             TargetStack.from_predictions(batch[2:], energy[2:], forces[n0:], cal)]
    joined = TargetStack.concat(parts)
    joined.assert_aligned(whole)
    assert np.array_equal(joined.values, whole.values)
    with pytest.raises(ValueError, match="more than one"):
        TargetStack.concat([parts[0], parts[0]])
    back = TargetStack.from_arrays(whole.to_arrays("x"), "x")
    back.assert_aligned(whole)
    with pytest.raises(ValueError, match="not aligned"):
        parts[0] - parts[1]
    with pytest.raises(ValueError, match="shape"):
        TargetStack.from_predictions(batch, energy[:-1], forces, cal)
