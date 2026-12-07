"""Tests for src.train on CPU with FakeAdaptedUMA.

AdapterTrainer replaced the Full / Random LoRA training scripts (train_*_2250.py, last
present in commit b03b57a), so it must reproduce their loop exactly, and a resumed run
must end where an uninterrupted one does.
"""
import json

import numpy as np
import pytest
import torch

pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402

from src.LoRA.interface import FakeAdaptedUMA  # noqa: E402
from src.objective import EnergyCalibration, SpeciesBalancedObjective  # noqa: E402
from src.data import REPO_ROOT  # noqa: E402
from src.train import AdapterTrainer, TrainConfig, groups_from_mask, main  # noqa: E402

CAL = EnergyCalibration({(2, 0): 0.1, (2, 2): -0.2}, 1.0, 1.0, 1.0, {})
GROUPS = {"g1": 3, "g2": 2, "g3": 4}
ACTIVE = ["g1", "g3"]
SEED, LR, WD, VALIDATE_EVERY = 41, 0.05, 0.001, 6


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
def data():
    rng = np.random.default_rng(0)
    return make_frames(0, 7, rng), make_frames(100, 4, rng)  # 7 train frames: epochs wrap mid-run


def fresh_model(data):
    train, val = data
    model = FakeAdaptedUMA(train + val, GROUPS, seed=0)
    model.reset(ACTIVE, SEED)
    return model


def trainer(model, max_updates, state_every=5):
    return AdapterTrainer(model, SpeciesBalancedObjective(CAL), TrainConfig(
        max_updates=max_updates, batch_size=1, lr=LR, weight_decay=WD, seed=SEED,
        checkpoint_every=VALIDATE_EVERY, state_every=state_every))


def rows(out_dir):
    return [json.loads(line) for line in (out_dir / "training.jsonl").read_text().splitlines()]


def theta(path):
    return torch.load(path, weights_only=True)["state"]


def reference_run(model, train, val, max_updates):
    """The loop of train_random_2250.py / train_full_2250.py, on the fake model."""
    objective = SpeciesBalancedObjective(CAL)
    torch.manual_seed(SEED)
    model.activate(ACTIVE)
    model.model.train()
    params = list(model.adapter_parameters(ACTIVE))
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    rng = np.random.default_rng(SEED)
    order, cursor = rng.permutation(len(train)), 0
    best_val, best, records = float("inf"), None, []
    for step in range(1, max_updates + 1):
        if cursor >= len(order):
            order, cursor = rng.permutation(len(train)), 0
        idx = int(order[cursor])
        cursor += 1
        optimizer.zero_grad(set_to_none=True)
        energy, forces = model.predict([train[idx]], create_graph=True)
        loss = objective.torch_loss(energy, forces, [train[idx]])
        loss.backward()
        optimizer.step()
        record = {"step": step, "train_loss": float(loss.detach()),
                  "source_index": int(train[idx].info["source_index"])}
        if step % VALIDATE_EVERY == 0:
            model.model.eval()
            total = 0.0
            with torch.enable_grad():
                for frame in val:
                    e, f = model.predict([frame], create_graph=False)
                    total += float(objective.torch_loss(e, f, [frame]).detach())
            model.model.train()
            record["val_loss"] = total / len(val)
            if record["val_loss"] < best_val:
                best_val = record["val_loss"]
                best = (step, {g: model.model.theta[g].detach().clone() for g in ACTIVE})
        records.append(record)
    return records, best, {g: model.model.theta[g].detach().clone() for g in ACTIVE}


def test_fit_reproduces_the_full_lora_training_loop(data, tmp_path):
    train, val = data
    expected, (best_step, best_theta), final_theta = reference_run(fresh_model(data), train, val, 20)

    result = trainer(fresh_model(data), 20).fit(ACTIVE, train, val, out_dir=tmp_path / "run")
    got = rows(tmp_path / "run")
    assert [{k: v for k, v in r.items() if k != "grad_norm"} for r in got] == expected  # bitwise
    assert result.log == got and all(r["grad_norm"] > 0 for r in got)
    assert result.best_step == best_step and result.trainable_params == 7
    saved = torch.load(tmp_path / "run/best_adapters.pt", weights_only=True)
    assert saved["metadata"] == {"step": best_step, "val_loss": result.best_val_loss, "seed": SEED}
    for g in ACTIVE:
        assert torch.equal(saved["state"][g], best_theta[g])
        assert torch.equal(theta(tmp_path / "run/final_adapters.pt")[g], final_theta[g])


@pytest.mark.parametrize("crash_at", [3, 13])
def test_interrupted_run_resumes_to_the_same_result(data, tmp_path, crash_at):
    train, val = data
    trainer(fresh_model(data), 20).fit(ACTIVE, train, val, out_dir=tmp_path / "whole")

    # Crash in update 13: latest_state.pt is from update 10, training.jsonl already has 11 and 12,
    # and best_adapters.pt may come from the validation at 12. Crash in update 3: only the state
    # saved before update 1 exists.
    model = fresh_model(data)
    predict, calls = model.predict, {"n": 0}

    def crashing_predict(frames, create_graph):
        calls["n"] += create_graph
        if calls["n"] == crash_at:
            raise KeyboardInterrupt
        return predict(frames, create_graph)

    model.predict = crashing_predict
    with pytest.raises(KeyboardInterrupt):
        trainer(model, 20).fit(ACTIVE, train, val, out_dir=tmp_path / "cut")
    saved_step = (crash_at - 1) // 5 * 5
    assert len(rows(tmp_path / "cut")) == crash_at - 1
    assert torch.load(tmp_path / "cut/latest_state.pt", weights_only=False)["step"] == saved_step

    result = trainer(fresh_model(data), 20).fit(ACTIVE, train, val, out_dir=tmp_path / "cut", resume=True)
    assert rows(tmp_path / "cut") == rows(tmp_path / "whole")
    assert [r["step"] for r in result.log] == list(range(saved_step + 1, 21))
    for name in ("best_adapters.pt", "final_adapters.pt"):
        a, b = torch.load(tmp_path / "cut" / name, weights_only=True), torch.load(tmp_path / "whole" / name,
                                                                                  weights_only=True)
        assert a["metadata"] == b["metadata"]
        assert all(torch.equal(a["state"][g], b["state"][g]) for g in ACTIVE)


def test_resume_can_extend_a_finished_run(data, tmp_path):
    # The Full LoRA run: 4 epochs first, then resumed to 12 epochs.
    train, val = data
    whole = trainer(fresh_model(data), 20).fit(ACTIVE, train, val, out_dir=tmp_path / "whole")
    trainer(fresh_model(data), 10).fit(ACTIVE, train, val, out_dir=tmp_path / "ext")
    longer = trainer(fresh_model(data), 20).fit(ACTIVE, train, val, out_dir=tmp_path / "ext", resume=True)
    assert rows(tmp_path / "ext") == rows(tmp_path / "whole")
    assert (longer.best_step, longer.best_val_loss) == (whole.best_step, whole.best_val_loss)
    assert all(torch.equal(theta(tmp_path / "ext/final_adapters.pt")[g], theta(tmp_path / "whole/final_adapters.pt")[g])
               for g in ACTIVE)
    with pytest.raises(ValueError, match="past max_updates"):
        trainer(fresh_model(data), 15).fit(ACTIVE, train, val, out_dir=tmp_path / "ext", resume=True)


def test_fresh_run_never_overwrites_training_output(data, tmp_path):
    train, val = data
    (tmp_path / "run").mkdir()
    (tmp_path / "run/provenance.json").write_text("{}")  # other files may share the directory
    trainer(fresh_model(data), 6).fit(ACTIVE, train, val, out_dir=tmp_path / "run")
    with pytest.raises(FileExistsError):
        trainer(fresh_model(data), 6).fit(ACTIVE, train, val, out_dir=tmp_path / "run")
    with pytest.raises(FileNotFoundError):
        trainer(fresh_model(data), 6).fit(ACTIVE, train, val, out_dir=tmp_path / "new", resume=True)


def test_cli_guards(tmp_path):
    (tmp_path / "done").mkdir()
    (tmp_path / "done/training.jsonl").write_text("")
    base = ["--checkpoint", "uma.pt"]
    with pytest.raises(SystemExit):  # a directory holding a run is only continued with --resume
        main(base + ["--groups", "all", "--out", str(tmp_path / "done")])
    with pytest.raises(SystemExit):  # --resume needs latest_state.pt
        main(base + ["--groups", "all", "--out", str(tmp_path / "done"), "--resume"])
    for groups in (["R_early", "X_late"], ["R_early", "R_early"]):
        with pytest.raises(SystemExit):
            main(base + ["--groups", *groups, "--out", str(tmp_path / "new")])
    for extra in (["--mask", str(MANIFEST)],                              # which mask?
                  ["--mask", str(MANIFEST), "--run", "random_06"],
                  ["--groups", "all", "--run", "random_01"],              # --run without --mask
                  ["--groups", "all", "--mask", str(MANIFEST), "--run", "random_01"]):
        with pytest.raises(SystemExit):
            main(base + extra + ["--out", str(tmp_path / "new")])
    # --budget: only with --mask, a positive count, and the one the mask file records (checked
    # before the checkpoint is read; the default config is the thirty-group one, budget 171,520)
    half = tmp_path / "FA-JOINT.json"
    half.write_text(json.dumps({"method": "FA-JOINT", "group_ids": ["R9", "A9"], "total_params": 14336,
                                "budget": 171520}))
    for extra in (["--groups", "all", "--budget", "17152"],
                  ["--mask", str(half), "--budget", "5%"],
                  ["--mask", str(half), "--budget", "0"],
                  ["--mask", str(half), "--budget", "17152"]):
        with pytest.raises(SystemExit):
            main(base + extra + ["--out", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


MANIFEST = REPO_ROOT / "experiments/random_lora/mask_manifest.json"


@pytest.fixture()
def cfg():
    import yaml

    return yaml.safe_load((REPO_ROOT / "configs/adapter_selection.yaml").read_text())


def test_mask_manifest_gives_the_random_lora_groups(cfg):
    manifest = json.loads(MANIFEST.read_text())
    for run in manifest["runs"]:
        groups, record = groups_from_mask(MANIFEST, run["name"], cfg)
        assert groups == run["groups"] and record["params"] == run["trainable_parameters"]
    assert groups_from_mask(MANIFEST, "random_03", cfg)[0] == ["R_late", "S_early", "A_early"]


def test_tampered_mask_manifest_is_refused(cfg, tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    manifest["runs"][0]["groups"] = ["R_late", "S_late", "A_early"]  # not what the seed draws
    (tmp_path / "m.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs from predeclare"):
        groups_from_mask(tmp_path / "m.json", "random_01", cfg)


def test_selection_result_gives_its_groups(cfg, tmp_path):
    result = {"method": "FA-JOINT", "group_ids": ["R_early", "A_late"], "total_params": 71680,
              "budget": cfg["selection"]["parameter_budget"]}
    (tmp_path / "FA-JOINT.json").write_text(json.dumps(result))
    groups, record = groups_from_mask(tmp_path / "FA-JOINT.json", None, cfg)
    assert groups == ["R_early", "A_late"] and record == {"kind": "selection_result", "method": "FA-JOINT",
                                                          "params": 71680, "budget": 171520}
    with pytest.raises(ValueError, match="--run"):
        groups_from_mask(tmp_path / "FA-JOINT.json", "random_01", cfg)
    (tmp_path / "other.json").write_text(json.dumps({**result, "budget": 1}))
    with pytest.raises(ValueError, match="budget"):
        groups_from_mask(tmp_path / "other.json", None, cfg)


def test_selection_result_under_another_budget(cfg, tmp_path):
    path = tmp_path / "FA-JOINT.json"
    path.write_text(json.dumps({"method": "FA-JOINT", "group_ids": ["R_early"], "total_params": 39680,
                                "budget": 85760}))
    with pytest.raises(ValueError, match="budget"):  # the config budget, 171,520
        groups_from_mask(path, None, cfg)
    with pytest.raises(ValueError, match="budget"):
        groups_from_mask(path, None, cfg, 34304)
    assert groups_from_mask(path, None, cfg, 85760)[1]["budget"] == 85760
    over = tmp_path / "over.json"  # a file whose groups do not fit the budget it records
    over.write_text(json.dumps({"method": "FA-JOINT", "group_ids": ["R_early"], "total_params": 39680,
                                "budget": 39679}))
    with pytest.raises(ValueError, match="more than its budget"):
        groups_from_mask(over, None, cfg, 39679)


def test_mask_manifest_under_another_budget_is_refused(cfg):
    with pytest.raises(ValueError, match="budget"):
        groups_from_mask(MANIFEST, "random_01", cfg, 17152)
