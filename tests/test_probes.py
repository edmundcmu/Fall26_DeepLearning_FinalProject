"""Tests for src.probes on CPU with FakeAdaptedUMA, then loading the probes into selection.

FakeAdaptedUMA predicts base + sum_g J_g @ theta_g, so a probe of group g can only
move the outputs inside span(J_g): q_g must equal J_g @ theta_g for the saved theta_g.
"""
import json

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
pytest.importorskip("scipy")

from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402

from src.LoRA.interface import FakeAdaptedUMA  # noqa: E402
from src.objective import EnergyCalibration, SpeciesBalancedObjective, TargetStack  # noqa: E402
from src.probes import (Q_SUBSETS, ForceGradientScorer, ProbeRecord, ProbeRunner,  # noqa: E402
                        load_or_predict_u0)
from src.selection import ResponseBank, run_fa_selectors  # noqa: E402

GROUPS = {"g1": 3, "g2": 2, "g3": 4}
PROBE_CFG = {"steps": 6, "batch_size": 1, "optimizer": "AdamW", "frame_order": "permutation",
             "lr": 0.05, "weight_decay": 0.0, "relative_update_cap": None, "seeds": [41, 42],
             "save_adapters": True}


def make_frames(first_id, n, rng):
    frames = []
    for i in range(n):
        n_h = 2 if i % 2 == 0 else 0  # Cu2H2 and Cu2 frames, like Cu54H2 / Cu54
        atoms = Atoms("Cu2" + "H2" * (n_h > 0), positions=rng.normal(size=(2 + n_h, 3)))
        atoms.calc = SinglePointCalculator(atoms, energy=float(rng.normal()),
                                           forces=rng.normal(size=(2 + n_h, 3)))
        atoms.info["source_index"] = first_id + i
        frames.append(atoms)
    return frames


@pytest.fixture()
def setup(tmp_path):
    rng = np.random.default_rng(0)
    datasets = {"probe_pool": make_frames(0, 6, rng), "probe_extra_a": make_frames(10, 3, rng),
                "probe_extra_b": make_frames(20, 3, rng), "selector_dev": make_frames(30, 6, rng)}
    model = FakeAdaptedUMA([a for name in Q_SUBSETS for a in datasets[name]], GROUPS, seed=0)
    cal = EnergyCalibration({(2, 0): 0.1, (2, 2): -0.2}, 1.0, 1.0, 1.0, {})
    objective = SpeciesBalancedObjective(cal)
    u0 = load_or_predict_u0(model, datasets, cal, tmp_path / "u0.npz")
    runner = ProbeRunner(model, objective, cal, datasets, u0, PROBE_CFG, tmp_path)
    return model, objective, cal, datasets, u0, runner, tmp_path


def rows_of(model, frames):
    return torch.cat([torch.arange(s, s + 1 + 3 * n)
                      for s, n in (model._rows[int(a.info["source_index"])] for a in frames)])


def test_u0_is_saved_once_and_reloaded(setup):
    model, _, cal, datasets, u0, _, out = setup
    again = load_or_predict_u0(model, datasets, cal, out / "u0.npz")
    for name in Q_SUBSETS:
        assert np.array_equal(again[name].values, u0[name].values)
    labels = TargetStack.from_labels(datasets["selector_dev"])
    labels.assert_aligned(u0["selector_dev"])


def test_probe_response_matches_known_direction_on_fake_model(setup):
    model, _, _, datasets, u0, runner, out = setup
    records = runner.run_all(list(GROUPS), [41, 42])
    assert len(records) == 6 and len(json.loads((out / "index.json").read_text())) == 6
    for record in records:
        assert record.trainable_params == GROUPS[record.group_id] and record.cap_hits == 0
        theta = torch.load(out / record.adapter_path, weights_only=True)["state"][record.group_id]
        arrays = np.load(out / record.path)
        for name in Q_SUBSETS:
            q = TargetStack.from_arrays(arrays, name)
            q.assert_aligned(u0[name])
            expected = (model.J[record.group_id][rows_of(model, datasets[name])] @ theta).numpy()
            assert np.allclose(q.values, expected, atol=1e-10), (record.group_id, name)
            assert np.abs(q.values).max() > 1e-3  # the probe moved the outputs
    assert model.active_groups() == []  # left at U0
    assert all(float(p.abs().sum()) == 0 for p in model.model.theta.values())


def test_finished_probes_are_kept_and_partial_ones_redone(setup):
    _, _, _, _, _, runner, out = setup
    first = runner.run("g1", 41)
    stamp = (out / "g1_seed41/record.json").stat().st_mtime_ns
    runner.run_all(["g1"], [41])
    assert (out / "g1_seed41/record.json").stat().st_mtime_ns == stamp
    with pytest.raises(FileExistsError):
        runner.run("g1", 41)
    (out / "g2_seed41.partial").mkdir()
    (out / "g2_seed41.partial/junk").write_text("interrupted")
    runner.run("g2", 41)
    assert not (out / "g2_seed41.partial").exists() and not (out / "g2_seed41/junk").exists()
    assert ProbeRecord.from_json(out / "g1_seed41/record.json") == first


def test_response_bank_loads_probe_directory(setup):
    _, objective, _, datasets, u0, runner, out = setup
    runner.run_all(list(GROUPS), [41])
    bank = ResponseBank.load(out, objective, 41, ("probe_pool",), datasets, list(GROUPS))
    labels = TargetStack.from_labels(datasets["probe_pool"])
    assert list(bank.cost) == [3, 2, 4]
    assert np.allclose(bank.r_probe, labels.values - u0["probe_pool"].values)
    q1 = TargetStack.from_arrays(np.load(out / "g1_seed41/response.npz"), "probe_pool")
    assert np.array_equal(bank.Q_probe[:, 0], q1.values)
    assert np.array_equal(bank.d_dev, objective.row_weights(labels.__class__.from_labels(datasets["selector_dev"])))
    wide = ResponseBank.load(out, objective, 41, ("probe_pool", "probe_extra_a"), datasets, list(GROUPS))
    assert len(wide.probe_stack.source_index) == 9 and wide.Q_dev.shape == bank.Q_dev.shape
    _, results = run_fa_selectors(bank, {"ridge_lambda": 1e-3, "stop_policy": "fill_budget"}, budget=5)
    assert all(res.total_params <= 5 for res in results.values())
    with pytest.raises(FileNotFoundError):
        ResponseBank.load(out, objective, 42, ("probe_pool",), datasets, list(GROUPS))


def test_selection_main_checks_protocol_and_seeds_before_writing(setup, monkeypatch, tmp_path_factory):
    import yaml

    from src.random_masks import protocol_sha256
    from src.selection import main

    _, objective, cal, datasets, _, runner, probes = setup
    runner.run_all(list(GROUPS), [41])  # seed 42 still "running"
    sel = {"parameter_budget": 5, "ridge_lambda": 1e-3, "stop_policy": "fill_budget",
           "fit_sets": [["probe_pool"]], "bootstrap_resamples": 3, "bootstrap_seed": 0,
           "random_mask_seed": 0, "n_random_masks": 1}
    cfg = {"data": {"split": "fake"}, "model": {"checkpoint": "fake"}, "objective": {"fake": True},
           "adapters": {"groups": {g: [] for g in GROUPS}}, "probe": PROBE_CFG, "selection": sel}
    work = tmp_path_factory.mktemp("selection")
    (work / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    (work / "longer.yaml").write_text(yaml.safe_dump({**cfg, "probe": {**PROBE_CFG, "steps": 7}}))
    protocol = protocol_sha256(yaml.safe_load((work / "cfg.yaml").read_text()))
    (probes / "manifest.json").write_text(json.dumps(  # as src.probes main() writes it
        {"protocol_sha256": protocol, "groups": list(GROUPS), "probe": PROBE_CFG}))
    monkeypatch.setattr("src.data.load_datasets", lambda names: {n: datasets[n] for n in names})
    monkeypatch.setattr("src.objective.objective_from_config", lambda section: (objective, cal))

    def run(config, out, *extra):
        main(["--config", str(work / config), "--probes", str(probes), "--out", str(work / out), *extra])

    with pytest.raises(ValueError, match="probe.steps: probes 6, config 7"):
        run("longer.yaml", "a")  # probes of another protocol
    with pytest.raises(FileNotFoundError, match="seed 42.*--seeds 41"):
        run("cfg.yaml", "b")  # config seeds [41, 42], seed 42 not probed yet
    assert not (work / "a").exists() and not (work / "b").exists()  # refused before writing

    run("cfg.yaml", "c", "--seeds", "41")
    summary = json.loads((work / "c/summary.json").read_text())
    assert summary["probe_protocol_sha256"] == protocol and summary["probe_steps"] == 6
    assert summary["probe_seeds_skipped"] == [42] and (work / "c/FA-JOINT.json").exists()
    assert summary["enumeration_mode"] == "all" and (work / "c/enumeration.json").exists()  # auto, 3 groups
    (probes / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        run("cfg.yaml", "d", "--seeds", "41")


def test_force_gradient_scores_every_group(setup):
    model, objective, _, datasets, _, _, _ = setup
    scores = ForceGradientScorer(model, objective, seed=41, cost_normalized=True).score(
        list(GROUPS), datasets["probe_pool"])
    for g, s in scores.items():
        assert s["raw"] > 0 and s["cost"] == GROUPS[g]
        assert s["score"] == pytest.approx(s["raw"] / GROUPS[g])
    assert model.active_groups() == []


def test_check_against_reference_catches_a_different_predict_path(setup):
    from src.probes import check_against_reference

    model, _, _, datasets, _, _, out = setup
    frames = datasets["selector_dev"]
    energy, forces = model.predict(frames, create_graph=False)
    offsets = np.r_[0, np.cumsum([len(a) for a in frames])]
    ids = np.array([a.info["source_index"] for a in frames])
    np.savez(out / "ref.npz", energy=energy.numpy(), forces=forces.numpy(), source_index=ids, offsets=offsets)
    report = check_against_reference(model, out / "ref.npz", frames, n_frames=4)
    assert report["frames"] == 4 and report["max_force_diff"] < 1e-12
    np.savez(out / "bad.npz", energy=energy.numpy() + 0.01, forces=forces.numpy(), source_index=ids,
             offsets=offsets)
    with pytest.raises(RuntimeError, match="differs"):
        check_against_reference(model, out / "bad.npz", frames)
