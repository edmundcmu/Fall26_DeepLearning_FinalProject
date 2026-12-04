"""Tests for src.additivity on CPU.

FakeAdaptedUMA is exactly linear in the coefficients, so every case must be additive and
the J of the FA-JOINT set must equal the selection code's J(S). CurvedFake adds a
quadratic term kappa * (sum_g a_g J_g theta_g)^2, so the error of a single group at
scale a is proportional to |a - 1| (q_g is measured at a = 1).
"""
import json
import math

import numpy as np
import pytest
import torch

pytest.importorskip("ase")
pytest.importorskip("scipy")

from ase import Atoms  # noqa: E402
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402

from src.additivity import (AdditivityRunner, analyse, build_cases, make_plan,  # noqa: E402
                            take_frames)
from src.LoRA.interface import FakeAdaptedUMA  # noqa: E402
from src.objective import EnergyCalibration, SpeciesBalancedObjective, TargetStack  # noqa: E402
from src.probes import Q_SUBSETS, ProbeRunner, load_or_predict_u0  # noqa: E402

GROUPS = {"g1": 3, "g2": 2, "g3": 4}
PROBE_CFG = {"steps": 6, "batch_size": 1, "optimizer": "AdamW", "frame_order": "permutation",
             "lr": 0.05, "weight_decay": 0.0, "relative_update_cap": None, "seeds": [41],
             "save_adapters": True}
SEL_CFG = {"ridge_lambda": 1e-3, "stop_policy": "fill_budget", "parameter_budget": 5}
SCALES = (0.5, 1.0, 2.0, 5.0)
SUBSETS = ("probe_pool", "selector_dev")


def make_frames(first_id, n, rng):
    frames = []
    for i in range(n):
        n_h = 2 if i % 2 == 0 else 0
        atoms = Atoms("Cu2" + "H2" * (n_h > 0), positions=rng.normal(size=(2 + n_h, 3)))
        atoms.calc = SinglePointCalculator(atoms, energy=float(rng.normal()),
                                           forces=rng.normal(size=(2 + n_h, 3)))
        atoms.info["source_index"] = first_id + i
        frames.append(atoms)
    return frames


class CurvedFake(FakeAdaptedUMA):
    """FakeAdaptedUMA plus kappa * lin^2 on every row; NaN when any active a exceeds nan_above."""

    kappa = 0.5
    nan_above = math.inf

    def predict(self, frames, create_graph):
        rows = torch.cat([torch.arange(s, s + 1 + 3 * n)
                          for s, n in (self._rows[int(a.info["source_index"])] for a in frames)])
        lin = torch.zeros(len(rows), dtype=torch.float64)
        for g in self._active:
            lin = lin + self._coefficients[g] * (self.J[g][rows] @ self.model.theta[g])
        out = self.base[rows] + lin + self.kappa * lin ** 2
        if any(self._coefficients[g] > self.nan_above for g in self._active):
            out = out * float("nan")
        energy, forces, start = [], [], 0
        for a in frames:
            energy.append(out[start])
            forces.append(out[start + 1:start + 1 + 3 * len(a)].reshape(-1, 3))
            start += 1 + 3 * len(a)
        energy, forces = torch.stack(energy), torch.cat(forces)
        if not create_graph:
            energy, forces = energy.detach(), forces.detach()
        return energy, forces


def run_probes(tmp_path, model_cls):
    rng = np.random.default_rng(0)
    datasets = {"probe_pool": make_frames(0, 6, rng), "probe_extra_a": make_frames(10, 3, rng),
                "probe_extra_b": make_frames(20, 3, rng), "selector_dev": make_frames(30, 6, rng)}
    model = model_cls([a for name in Q_SUBSETS for a in datasets[name]], GROUPS, seed=0)
    cal = EnergyCalibration({(2, 0): 0.1, (2, 2): -0.2}, 1.0, 1.0, 1.0, {})
    objective = SpeciesBalancedObjective(cal)
    probe_dir = tmp_path / "probes"
    u0 = load_or_predict_u0(model, datasets, cal, probe_dir / "u0.npz")
    ProbeRunner(model, objective, cal, datasets, u0, PROBE_CFG, probe_dir).run_all(list(GROUPS), [41])
    return model, objective, cal, datasets, probe_dir


def run_check(tmp_path, model_cls, tolerance=0.1, **plan_kwargs):
    model, objective, cal, datasets, probe_dir = run_probes(tmp_path, model_cls)
    plan = make_plan(probe_dir, objective, SEL_CFG, 41, list(GROUPS), datasets, SUBSETS, SCALES,
                     **plan_kwargs)
    runner = AdditivityRunner(model, cal, plan.frames, plan.adapters, tmp_path / "additivity")
    u0, preds = runner.run_all(plan.cases)
    return model, plan, runner, analyse(plan, u0, preds, objective, tolerance)


def test_build_cases_names_scales_and_merged_sets():
    cases = build_cases(["g1", "g2", "g3"], scales=(2.0, 5.0), a_free={"g1": 5.0, "g2": -1.0, "g3": 12.345},
                        sets={"FA-JOINT": {"g2": 1.0, "g1": 0.4}, "FA-Independent": {"g1": 0.4, "g2": 1.0}},
                        pair_scale=0.5)
    names = [c.name for c in cases]
    assert len(set(names)) == len(names)
    singles = {g: sorted(c.coefficients[g] for c in cases if c.kind == "single" and g in c.coefficients)
               for g in ("g1", "g2", "g3")}
    assert singles == {"g1": [0.5, 1.0, 2.0, 5.0], "g2": [0.5, 1.0, 2.0, 5.0], "g3": [0.5, 1.0, 2.0, 5.0, 12.35]}
    g1_at_5 = next(c for c in cases if c.name == "single__g1__a5")
    assert g1_at_5.labels == ("unbounded singleton a",)  # a_free coincides with a scale
    assert sum(c.kind == "pair" for c in cases) == 3
    (merged,) = [c for c in cases if c.kind == "set"]
    assert merged.labels == ("FA-JOINT", "FA-Independent") and list(merged.coefficients) == ["g1", "g2"]
    with pytest.raises(ValueError):
        build_cases(["g1"], scales=(0.0, 1.0))


def test_take_frames_matches_the_labels_of_the_same_frames():
    rng = np.random.default_rng(1)
    frames = make_frames(0, 5, rng)
    full = TargetStack.from_labels(frames)
    ids = [3, 0, 4]
    part = take_frames(full, ids)
    ref = TargetStack.from_labels([frames[i] for i in ids])
    part.assert_aligned(ref)
    assert np.array_equal(part.values, ref.values)


def test_linear_model_is_additive_and_reproduces_the_selection_J(tmp_path):
    model, plan, _, report = run_check(tmp_path, FakeAdaptedUMA)
    assert all(row["nonfinite"] is False for row in report["cases"])
    for row in report["cases"]:
        for s in SUBSETS:
            assert row["metrics"][s]["rel_error"] < 1e-9, row["name"]
    assert max(v for p in report["reproduction"]["q"].values() for v in p.values()) < 1e-12
    assert all(v["max_abs_diff"] == 0 for v in report["reproduction"]["u0"].values())
    for g, s in report["groups"].items():
        assert s["validated_up_to"] == s["largest_tested"] and s["first_failure"] is None
        assert s["a_free"] == pytest.approx(plan.ref.a_free[g])
    joint = next(row for row in report["sets"] if "FA-JOINT" in row["labels"])
    assert joint["by_subset"]["selector_dev"]["J_proxy"] == pytest.approx(
        plan.ref.J_selector_dev["FA-JOINT"], rel=1e-10)
    assert any("FA-JOINT_no_upper_bound" in row["labels"] for row in report["sets"])
    for p in report["pairs"]:  # exact additivity: the proxy and actual overlaps agree
        assert p["max_overlap_error"] < 1e-8
        for m in p["by_subset"].values():
            assert m["overlap_actual"] == pytest.approx(m["overlap_proxy"], rel=1e-8, abs=1e-12)
    assert model.active_groups() == [] and all(c == 1.0 for c in model._coefficients.values())
    assert report["recommendations"][-1].startswith("Nothing in Eq. 5")
    json.dumps(report, allow_nan=False)


def test_curvature_shows_up_as_error_growing_with_a(tmp_path):
    _, plan, _, report = run_check(tmp_path, CurvedFake)
    for g in GROUPS:
        per_unit = []
        for row in report["cases"]:
            if row["kind"] == "single" and list(row["coefficients"]) == [g] and row["coefficients"][g] != 1.0:
                a = row["coefficients"][g]
                per_unit += [row["metrics"][s]["rel_error"] / abs(a - 1) for s in SUBSETS[:1]]
        assert len(per_unit) >= 3 and max(per_unit) == pytest.approx(min(per_unit), rel=1e-6)
        s = report["groups"][g]
        errors = {float(a): e for a, e in s["max_rel_error"].items()}
        v = s["validated_up_to"]
        assert all(e <= 0.1 for a, e in errors.items() if v is not None and a <= v)
        if s["first_failure"] is not None:
            assert s["first_failure"][1] > 0.1
    assert max(p["max_rel_error"] for p in report["pairs"]) > 1e-3  # the quadratic term couples pairs
    # singles at a = 1 are exact, so the overlap error is the pair's J error over the two single gains
    rows = {row["name"]: row["metrics"] for row in report["cases"]}
    for p in report["pairs"]:
        g, h = p["groups"]
        pair, mg, mh = rows[f"pair__{g}+{h}__a1"], rows[f"single__{g}__a1"], rows[f"single__{h}__a1"]
        for s, m in p["by_subset"].items():
            gains = sum(x[s]["J_empty"] - x[s]["J_proxy"] for x in (mg, mh))
            expected = abs(pair[s]["J_actual"] - pair[s]["J_proxy"]) / abs(gains)
            assert m["overlap_error"] == pytest.approx(expected, rel=1e-9)
    assert any(line.startswith(tuple(GROUPS)) for line in report["recommendations"])


def test_finished_cases_are_skipped_and_nonfinite_cases_recorded(tmp_path):
    CurvedFake.nan_above = 3.0
    try:
        _, plan, runner, report = run_check(tmp_path, CurvedFake)
    finally:
        CurvedFake.nan_above = math.inf
    bad = [row for row in report["cases"] if any(a > 3.0 for a in row["coefficients"].values())]
    assert bad and all(row["nonfinite"] and row["metrics"] is None for row in bad)
    for s in report["groups"].values():
        assert s["validated_up_to"] is None or s["validated_up_to"] <= 3.0
    path = runner.case_path(plan.cases[0])
    stamp = path.stat().st_mtime_ns
    runner.run_all(plan.cases)
    assert path.stat().st_mtime_ns == stamp


def test_selector_dev_subsample_is_seeded(tmp_path):
    _, plan, _, report = run_check(tmp_path, FakeAdaptedUMA, max_dev_frames=4, subsample_seed=7)
    ids = [int(a.info["source_index"]) for a in plan.frames["selector_dev"]]
    assert len(ids) == 4 and ids == sorted(ids) and report["settings"]["frames"]["selector_dev"] == 4
    again = np.sort(np.random.default_rng(7).choice(6, 4, replace=False)) + 30
    assert ids == again.tolist()
