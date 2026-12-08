"""FA-JOINT-Full (src/fa_joint_full.py): the response files src.selection reads, on synthetic frames.

The CPU paths (check, select) are also checked end to end on the real probes: with the original
probes and every Eq. 2 row, select reproduces the committed FA-JOINT / -prune / FA-Independent
masks at 10% and 25%, and check gives FA-JOINT's Spearman of -0.15 against the final objective.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from src.fa_joint_full import (HForceRows, additivity, method_names, objective_for,
                               write_group_responses)
from src.objective import ROW_F_H, TargetStack
from src.probes import load_records
from src.selection import ResponseBank

GROUPS = ["R0", "S0", "A0"]
SUBSETS = ("probe_pool", "selector_dev")


def _frames(start: int, n: int, rng) -> list:
    frames = []
    for i in range(n):
        numbers = [29, 29, 1] if i % 2 == 0 else [29, 29]
        a = Atoms(numbers=numbers, positions=rng.normal(size=(len(numbers), 3)))
        a.info["source_index"] = start + i
        a.calc = SinglePointCalculator(a, energy=float(rng.normal()), forces=rng.normal(size=(len(numbers), 3)))
        frames.append(a)
    return frames


def _stack(frames, rng) -> TargetStack:
    return TargetStack._build(frames, rng.normal(size=len(frames)), rng.normal(size=(sum(map(len, frames)), 3)))


class FakeModel:
    """Predictions = U0 + the sum of the active groups' fixed contributions (exactly additive)."""

    def __init__(self, u0, contrib, datasets):
        self.u0, self.contrib, self.active = u0, contrib, list(GROUPS)
        self.name_of = {id(frames): name for name, frames in datasets.items()}

    def activate(self, groups):
        self.active = list(groups)

    def param_count(self, groups):
        return 100 * len(groups)

    def relative_update(self, g):
        return {"site": 0.01}

    def predict(self, frames):
        name = self.name_of[id(frames)]
        values = self.u0[name].values + sum((self.contrib[g][name] for g in self.active),
                                            np.zeros_like(self.u0[name].values))
        return TargetStack(values, *(getattr(self.u0[name], k) for k in ("frame", "row_type", "atom",
                                                                           "source_index")))


class OnesObjective:
    def row_weights(self, stack):
        return np.ones_like(stack.values)


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    datasets = {"probe_pool": _frames(0, 4, rng), "selector_dev": _frames(100, 3, rng)}
    u0 = {name: _stack(frames, rng) for name, frames in datasets.items()}
    contrib = {g: {name: rng.normal(size=u0[name].values.shape) for name in SUBSETS} for g in GROUPS}
    model = FakeModel(u0, contrib, datasets)
    payload = {}
    for name, stack in u0.items():
        payload.update(stack.to_arrays(name))
    np.savez_compressed(tmp_path / "u0.npz", **payload)
    return tmp_path, datasets, u0, contrib, model


def test_responses_are_read_by_selection(setup):
    out, datasets, u0, contrib, model = setup
    records = write_group_responses(model, model.predict, datasets, u0, GROUPS, out)
    assert [r.group_id for r in records] == GROUPS
    assert model.active == GROUPS  # every group switched back on
    assert sorted(r.group_id for r in load_records(out)) == sorted(GROUPS)
    assert {r.trainable_params for r in records} == {100}
    bank = ResponseBank.load(out, OnesObjective(), 41, ("probe_pool",), datasets, GROUPS)
    for k, g in enumerate(GROUPS):  # column g = that group's contribution alone
        np.testing.assert_allclose(bank.Q_probe[:, k], contrib[g]["probe_pool"], atol=1e-12)
        np.testing.assert_allclose(bank.Q_dev[:, k], contrib[g]["selector_dev"], atol=1e-12)
    assert not list(out.glob("*.partial"))


def test_rerun_skips_written_groups(setup):
    out, datasets, u0, contrib, model = setup
    write_group_responses(model, model.predict, datasets, u0, GROUPS[:1], out)
    before = (out / "R0_seed41" / "response.npz").read_bytes()
    contrib["R0"]["probe_pool"] += 1.0  # a rerun must not recompute R0
    write_group_responses(model, model.predict, datasets, u0, GROUPS, out)
    assert (out / "R0_seed41" / "response.npz").read_bytes() == before
    assert json.loads((out / "S0_seed41" / "record.json").read_text())["group_id"] == "S0"


def test_additivity(setup):
    out, datasets, u0, contrib, model = setup
    write_group_responses(model, model.predict, datasets, u0, GROUPS, out)
    full = {name: model.predict(datasets[name]) - u0[name] for name in SUBSETS}  # all groups on
    exact = additivity(out, GROUPS, full, OnesObjective())
    assert all(v == pytest.approx(0, abs=1e-12) for e in exact.values() for v in e.values())
    off = {n: TargetStack(s.values * 1.5, s.frame, s.row_type, s.atom, s.source_index) for n, s in full.items()}
    # sum = full / 1.5, so the relative distance is |1/1.5 - 1| = 1/3 on every row set
    assert additivity(out, GROUPS, off, OnesObjective())["selector_dev"]["all"] == pytest.approx(1 / 3)


def test_h_force_rows_only(setup):
    _, _, u0, _, _ = setup
    stack = u0["probe_pool"]
    d = HForceRows(OnesObjective()).row_weights(stack)
    assert np.all(d[stack.row_type == ROW_F_H] == 1) and np.all(d[stack.row_type != ROW_F_H] == 0)
    assert (stack.row_type == ROW_F_H).any()


def test_names_and_rows():
    assert method_names("H") == {"FA-JOINT": "FA-JOINT-Full-H", "FA-JOINT-prune": "FA-JOINT-Full-H-prune",
                                 "FA-Independent": "FA-Independent-Full-H"}
    assert method_names("all")["FA-JOINT"] == "FA-JOINT-Full"
    obj = OnesObjective()
    assert objective_for("all", obj) is obj and isinstance(objective_for("H", obj), HForceRows)
    with pytest.raises(ValueError):
        objective_for("Cu", obj)
