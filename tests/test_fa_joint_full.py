"""FA-JOINT-Full (src/fa_joint_full.py).

Synthetic frames: the response files that src.selection reads, rerun skipping, additivity, H rows,
the cancellation index.
Real probes (experiments_30groups/probes_30g_L1000_s41, committed): the selection code with every
Eq. 2 row reproduces the committed FA-JOINT / -prune / FA-Independent masks at 10% and 25%, and the
check code reproduces the final report's Spearman of -0.15 and top-direction share of 0.881.
The same probes, relabelled as a responses directory, run select / plan / enumerate end to end.
Guards: only final_adapters.pt, and --responses / --probes directories of the right kind.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from src.fa_joint_full import (CONFIG, CORE, PRIMARY, REFERENCE, RESPONSE_KIND, HForceRows, additivity,
                               cancellation, check_source, collinearity, fitter_for, load_bank, main,
                               method_names, objective_for, reference_masks, score_masks, split_core,
                               write_group_responses)
from src.loo_ablation import check_final_adapters
from src.objective import ROW_F_H, TargetStack
from src.probes import load_records
from src.selection import ResponseBank, run_fa_selectors

GROUPS = ["R0", "S0", "A0"]
SUBSETS = ("probe_pool", "selector_dev")
REPO = CONFIG.parents[1]
PROBES = REPO / "experiments_30groups/probes_30g_L1000_s41"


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


# --- guards ------------------------------------------------------------------------------------

def test_only_final_adapters(tmp_path):
    import torch

    cfg = {"final_training": {"max_updates": 27000}}
    files = {"final": {"step": 27000, "seed": 41}, "best": {"step": 24750, "val_loss": 0.02, "seed": 41},
             "best_at_end": {"step": 27000, "val_loss": 0.02, "seed": 41}, "short": {"step": 1125, "seed": 41}}
    for name, meta in files.items():
        torch.save({"metadata": meta, "state": {}}, tmp_path / f"{name}.pt")
    assert check_final_adapters(tmp_path / "final.pt", cfg)["step"] == 27000
    for name in ("best", "best_at_end", "short"):  # chosen on checkpoint_val, or not the last update
        with pytest.raises(ValueError):
            check_final_adapters(tmp_path / f"{name}.pt", cfg)


def test_directory_kind(tmp_path):
    responses, probes = tmp_path / "responses", tmp_path / "probes"
    for d, manifest in ((responses, {"response_source": {"kind": RESPONSE_KIND}}), (probes, {"probe": {}})):
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps(manifest))
    check_source(responses, "responses")
    check_source(probes, "probes")
    check_source(PROBES, "probes")
    for path, kind in ((probes, "responses"), (PROBES, "responses"), (responses, "probes")):
        with pytest.raises(ValueError):
            check_source(path, kind)


# --- the real probes: the unchanged FA-JOINT code path ---------------------------------------

def _yaml(path):
    import yaml

    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("budget", ["b10", "b25"])
def test_select_reproduces_committed_fa_joint(budget):
    cfg = _yaml(REPO / f"configs/adapter_selection_30g_L1000_{budget}.yaml")
    bank = load_bank(PROBES, "all", cfg, kind="probes")
    _, results = run_fa_selectors(bank, cfg["selection"], int(cfg["selection"]["parameter_budget"]))
    for name, res in results.items():
        committed = json.loads((REPO / f"experiments_30groups/selection_30g_L1000_{budget}/{name}.json").read_text())
        assert res.group_ids == committed["group_ids"]
        assert res.J_selector_dev == pytest.approx(committed["J_selector_dev"], rel=1e-12)
        assert res.coefficients == pytest.approx(committed["coefficients"], rel=1e-9, abs=1e-12)


def test_check_reproduces_final_report():
    from src.short_runs import spearman

    cfg, reference = _yaml(CONFIG), json.loads(REFERENCE.read_text())
    names = list(reference["runs"])
    bank = load_bank(PROBES, "all", cfg, kind="probes")
    J = score_masks(fitter_for(bank, cfg["selection"]), list(cfg["adapters"]["groups"]),
                    {n: reference["runs"][n]["groups"] for n in names})
    rho = spearman([J[n] for n in names], [reference["runs"][n]["objective"] for n in names])
    assert rho == pytest.approx(-0.15)  # final report: proxy J vs final objective
    assert collinearity(bank)["selector_dev"] == pytest.approx(0.881, abs=5e-4)  # final report: 88%


# --- A5 additions: cancellation, core arm, plan, enumeration ---------------------------------

def test_cancellation():
    def bank(Q):
        Q = np.asarray(Q, dtype=float)
        return SimpleNamespace(d_probe=np.ones(len(Q)), Q_probe=Q, d_dev=np.full(len(Q), 2.0), Q_dev=Q)

    assert cancellation(bank([[1, 0], [0, 1]]))["fit"] == pytest.approx(1)        # orthogonal
    assert cancellation(bank([[1, 1], [2, 2]]))["selector_dev"] == pytest.approx(2)  # parallel: K
    assert cancellation(bank([[1, -1], [2, -2]]))["fit"] == pytest.approx(0)      # cancel exactly
    assert cancellation(bank([[1, -1, 0], [2, -2, 1]]), [0, 2])["fit"] == pytest.approx(10 / 6)


@pytest.fixture(scope="module")
def relabelled(tmp_path_factory):
    """The original probes as if `responses` had written them, then select at 10%."""
    import shutil

    root = tmp_path_factory.mktemp("fajf")
    resp = root / "responses"
    shutil.copytree(PROBES, resp)
    manifest = json.loads((resp / "manifest.json").read_text())
    manifest["response_source"] = {"kind": RESPONSE_KIND}
    (resp / "manifest.json").write_text(json.dumps(manifest))
    sel = root / "sel_b10"
    main(["select", "--responses", str(resp), "--config", str(REPO / "configs/adapter_selection_30g_L1000_b10.yaml"),
          "--out", str(sel)])
    return root, resp, sel


def test_select_core_and_summary(relabelled):
    _, _, sel = relabelled
    committed = REPO / "experiments_30groups/selection_30g_L1000_b10"
    summary = json.loads((sel / "summary.json").read_text())
    assert not sel.with_name(sel.name + ".partial").exists()
    # every Eq. 2 row: FA-JOINT unchanged, renamed
    assert summary["variants"]["FA-JOINT-Full"]["groups"] == json.loads((committed / "FA-JOINT.json").read_text())["group_ids"]
    primary = json.loads((sel / f"{PRIMARY}.json").read_text())
    core, fill = split_core(SimpleNamespace(**primary))
    assert core and fill  # on these probes, A4 and A7 are fill (a* = 0)
    written = json.loads((sel / f"{CORE}.json").read_text())
    assert written["group_ids"] == core and written["budget"] == primary["budget"] == 34304
    assert written["total_params"] < primary["total_params"]
    assert written["J_selector_dev"] == pytest.approx(primary["J_selector_dev"], rel=1e-9)  # a* = 0 adds nothing
    v = summary["variants"][PRIMARY]
    assert (v["core"], v["fill"]) == (core, fill) and set(v["cancellation"]) == {"fit", "selector_dev"}
    masks = summary["J_by_mask"]["masks"]
    assert set(reference_masks(34304)) | {PRIMARY, CORE, "FA-JOINT-Full"} <= set(masks)
    assert masks["FA-JOINT"]["all"] == pytest.approx(json.loads((committed / "FA-JOINT.json").read_text())["J_selector_dev"])
    with pytest.raises(FileExistsError):
        main(["select", "--responses", str(relabelled[1]), "--config",
              str(REPO / "configs/adapter_selection_30g_L1000_b10.yaml"), "--out", str(sel)])


def test_plan_order_dedupe_and_rerun(relabelled):
    root, _, sel = relabelled
    out = root / "runs_b10.txt"
    main(["plan", "--selection", str(sel), "--out", str(out)])
    text = out.read_text()
    runs = [line.split()[0] for line in text.splitlines() if line and not line.startswith("#")]
    assert runs == [PRIMARY, "RandomFill_01", "RandomFill_02", "RandomFill_03", CORE]
    assert "# FA-JOINT-Full: skipped, same groups as FA-JOINT" in text  # Tier 1 trains it
    assert "--mask experiments_30groups/random_lora_30g_fill_b10/RandomFill_01.json" in text
    main(["plan", "--selection", str(sel), "--out", str(out)])  # rerun: same bytes, accepted
    assert out.read_text() == text
    out.write_text(text.replace("RandomFill_02", "RandomFill_9"))
    with pytest.raises(ValueError):  # run_suite would refuse a changed runs file
        main(["plan", "--selection", str(sel), "--out", str(out)])


def test_plan_keeps_primary_equal_to_tier1(tmp_path):
    committed = REPO / "experiments_30groups/selection_30g_L1000_b10"
    sel = tmp_path / "sel"
    sel.mkdir()
    (sel / "summary.json").write_text(json.dumps({"budget": 34304, "config": "configs/x.yaml"}))
    for name, source in ((PRIMARY, committed / "FA-JOINT.json"),
                         ("FA-JOINT-Full", REPO / "experiments_30groups/random_lora_30g_fill_b10/RandomFill_02.json")):
        payload = json.loads(source.read_text())
        payload["method"] = name
        (sel / f"{name}.json").write_text(json.dumps(payload))
    main(["plan", "--selection", str(sel), "--out", str(tmp_path / "runs.txt")])
    text = (tmp_path / "runs.txt").read_text()
    runs = [line.split()[0] for line in text.splitlines() if line and not line.startswith("#")]
    assert runs == [PRIMARY, "RandomFill_01", "RandomFill_02", "RandomFill_03"]  # no core file
    assert f"# {PRIMARY} has the same groups as FA-JOINT; the primary is trained anyway" in text
    assert "# FA-JOINT-Full: skipped, same groups as RandomFill_02" in text


def test_enumerate(relabelled):
    _, resp, sel = relabelled
    main(["enumerate", "--responses", str(resp), "--selection", str(sel), "--workers", "1"])
    for rows in ("H", "all"):
        enum = json.loads((sel / f"enumeration_{rows}.json").read_text())
        assert enum["rows"] == rows and enum["n_maximal"] == 7237  # inclusion-maximal masks at 10%
        assert {PRIMARY, CORE, "FA-JOINT", "RandomFill_03"} <= set(enum["methods"])
        assert all(m["rank_maximal"] >= 1 for m in enum["methods"].values())
    all_rows = json.loads((sel / "enumeration_all.json").read_text())
    committed = json.loads((REPO / "experiments_30groups/selection_30g_L1000_b10/enumeration.json").read_text())
    assert all_rows["best_maximal"]["groups"] == committed["best_maximal"]["groups"]
