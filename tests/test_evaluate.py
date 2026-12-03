"""Tests for src.evaluate on CPU with FakeAdaptedUMA: the U0 metric, offsets and CLI guards."""
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402

from src.evaluate import (BASELINE_COMMON, energy_offsets, evaluate_model,  # noqa: E402
                          evaluate_predictions, main, reference_metrics)
from src.LoRA.interface import FakeAdaptedUMA  # noqa: E402
from src.objective import EnergyCalibration  # noqa: E402

CAL = EnergyCalibration({(2, 0): 0.1, (2, 2): -0.2}, 1.0, 1.0, 1.0, {})


def make_frames(n=6, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        n_h = 2 if i % 2 == 0 else 0  # Cu2H2 and Cu2 frames, like Cu54H2 / Cu54
        atoms = Atoms("Cu2" + "H2" * (n_h > 0), positions=rng.normal(size=(2 + n_h, 3)))
        atoms.calc = SinglePointCalculator(atoms, energy=float(rng.normal()),
                                           forces=rng.normal(size=(2 + n_h, 3)))
        atoms.info["source_index"] = i
        frames.append(atoms)
    return frames


def test_metric_is_the_u0_baseline_function():
    assert Path(reference_metrics().__code__.co_filename).resolve() == BASELINE_COMMON.resolve()


def test_offsets_are_rekeyed_by_formula():
    # Keys are whatever ASE's get_chemical_formula() returns (e.g. "H2Cu2"), the lookup metrics() uses.
    frames = make_frames()
    with_h, without_h = frames[0].get_chemical_formula(), frames[1].get_chemical_formula()
    assert energy_offsets(frames, CAL) == {with_h: -0.2, without_h: 0.1}


def test_perfect_predictions_have_zero_force_error():
    frames = make_frames()
    energies = [a.get_potential_energy() for a in frames]
    forces = [a.get_forces(apply_constraint=False) for a in frames]
    result = evaluate_predictions(frames, energies, forces, CAL)
    assert result["raw_energy_mae_eV_per_configuration"] == 0.0
    assert all(result["forces"][s]["mae_eV_per_A"] == 0.0 for s in ("H", "Cu", "all"))


def test_model_metrics_match_a_direct_computation():
    frames = make_frames()
    model = FakeAdaptedUMA(frames, {"g": 3}, seed=0)
    model.activate(["g"])
    with torch.no_grad():
        model.model.theta["g"].normal_()
    result, energies, forces = evaluate_model(model, frames, CAL)

    e, f = model.predict(frames, create_graph=False)
    assert np.allclose(energies, e.numpy()) and np.allclose(np.concatenate(forces), f.numpy())
    labels_e = np.array([a.get_potential_energy() for a in frames])
    labels_f = np.concatenate([a.get_forces(apply_constraint=False) for a in frames])
    species = np.concatenate([a.numbers for a in frames])
    for name, z in (("H", 1), ("Cu", 29)):
        mae = np.abs(f.numpy()[species == z] - labels_f[species == z]).mean()
        assert result["forces"][name]["mae_eV_per_A"] == pytest.approx(mae)
    assert result["raw_energy_mae_eV_per_configuration"] == pytest.approx(np.abs(e.numpy() - labels_e).mean())
    offsets = np.array([0.1 if len(a) == 2 else -0.2 for a in frames])
    aligned = np.abs(e.numpy() - offsets - labels_e).mean()
    assert result["train_offset_aligned_energy_mae_eV_per_configuration"] == pytest.approx(aligned)


def test_normalized_objective_is_the_mean_training_loss():
    from src.objective import SpeciesBalancedObjective
    from src.train import AdapterTrainer, TrainConfig

    frames = make_frames()
    model = FakeAdaptedUMA(frames, {"g": 3}, seed=0)
    model.activate(["g"])
    with torch.no_grad():
        model.model.theta["g"].normal_()
    objective = SpeciesBalancedObjective(CAL)
    result, _, _ = evaluate_model(model, frames, CAL, objective)
    checkpoint_val_loss = AdapterTrainer(model, objective, TrainConfig(1, 1, 1e-3, 0.0, 41)).evaluate(frames)
    assert result["normalized_objective"] == pytest.approx(checkpoint_val_loss, rel=1e-12)
    assert "normalized_objective" not in evaluate_model(model, frames, CAL)[0]


def test_test_split_is_sealed(tmp_path):
    with pytest.raises(SystemExit):
        main(["--checkpoint", "uma.pt", "--label", "x", "--dataset", "test", "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        main(["--checkpoint", "uma.pt", "--label", "x", "--dataset", "test", "--output", str(tmp_path / "out"),
              "--unlock-test", "--selection-record", str(tmp_path / "missing.json")])


def test_completed_evaluation_is_never_overwritten(tmp_path):
    (tmp_path / "done").mkdir()
    with pytest.raises(SystemExit):
        main(["--checkpoint", "uma.pt", "--label", "x", "--output", str(tmp_path / "done")])
