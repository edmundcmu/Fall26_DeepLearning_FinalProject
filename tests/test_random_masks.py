"""Tests for src.random_masks: the population by type equals the enumerated one, draws are
uniform over masks, and the written masks are accepted by src.train."""
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.random_masks import (_draw_one, cost_classes, costs_from_probe_manifest, draw_masks, main,
                              maximal_types, protocol_sha256, verify_manifest, write_masks)
from src.selection import maximal_feasible_sets

REPO = Path(__file__).resolve().parents[1]
CFG_30 = REPO / "configs/adapter_selection_30g_L1000.yaml"
SIX = {"R_early": 39680, "R_late": 39680, "S_early": 99840, "S_late": 99840,
       "A_early": 32000, "A_late": 32000}
BUDGET = 171520


def thirty_costs():
    cfg = yaml.safe_load(CFG_30.read_text())
    per_block = {"R": 7936, "S": 19968, "A": 6400}  # six-group costs / 5
    return cfg, {g: per_block[g[0]] for g in cfg["adapters"]["groups"]}


def expand(groups, classes, types):
    """Every mask of every type, as group tuples in config order."""
    order = {g: i for i, g in enumerate(groups)}
    out = set()
    for t in types:
        parts = [itertools.combinations(members, n) for (_, members), n in zip(classes, t.counts)]
        for combo in itertools.product(*parts):
            out.add(tuple(sorted((g for part in combo for g in part), key=order.__getitem__)))
    return out


@pytest.mark.parametrize("costs,budget", [
    (SIX, BUDGET),
    ({f"g{i}": c for i, c in enumerate([3, 5, 7, 3, 5, 3, 7, 5, 3])}, 15),  # three classes, uneven sizes
    ({f"g{i}": c for i, c in enumerate([2, 3, 5, 7, 11, 13, 17])}, 20),     # every cost distinct
])
def test_types_list_exactly_the_enumerated_maximal_masks(costs, budget):
    groups = list(costs)
    classes = cost_classes(groups, costs)
    types = maximal_types(classes, budget)
    enumerated = {tuple(groups[g] for g in combo)
                  for combo in maximal_feasible_sets(np.array([costs[g] for g in groups]), budget)}
    assert len(classes) < len(groups) or len(set(costs.values())) == len(groups)
    assert expand(groups, classes, types) == enumerated
    assert sum(t.masks for t in types) == len(enumerated)
    for t in types:
        assert t.params == sum(k * c for k, (c, _) in zip(t.counts, classes))


def test_draws_are_uniform_over_the_masks():
    groups = list(SIX)
    classes = cost_classes(groups, SIX)
    types = maximal_types(classes, BUDGET)
    population = sum(t.masks for t in types)
    assert population == 11
    rng = random.Random(0)
    counts = Counter(tuple(sorted(_draw_one(rng, classes, types, population)[1])) for _ in range(22000))
    assert len(counts) == 11 and max(abs(c - 2000) for c in counts.values()) < 200  # sd ~43


def test_thirty_groups_weight_each_type_by_its_number_of_masks():
    cfg, costs = thirty_costs()
    groups = list(cfg["adapters"]["groups"])
    classes = cost_classes(groups, costs)
    types = maximal_types(classes, BUDGET)
    population = sum(t.masks for t in types)
    assert population == 75_988_930 and len(types) == 41
    rng = random.Random(1)
    seen = Counter(_draw_one(rng, classes, types, population)[0].counts for _ in range(20000))
    biggest = max(types, key=lambda t: t.masks)
    assert biggest.counts == (5, 5, 5)
    assert seen[biggest.counts] / 20000 == pytest.approx(biggest.masks / population, abs=0.015)


def test_thirty_group_masks_are_maximal_distinct_and_reproducible():
    cfg, costs = thirty_costs()
    groups = list(cfg["adapters"]["groups"])
    sel = cfg["selection"]
    a = draw_masks(groups, costs, BUDGET, sel["random_mask_seed"], sel["n_random_masks"])
    b = draw_masks(groups, costs, BUDGET, sel["random_mask_seed"], sel["n_random_masks"])
    assert a == b and len(a["masks"]) == 3
    assert len({tuple(m["groups"]) for m in a["masks"]}) == 3
    for m in a["masks"]:
        total = sum(costs[g] for g in m["groups"])
        assert total == m["trainable_parameters"] <= BUDGET
        assert all(total + costs[g] > BUDGET for g in groups if g not in m["groups"])  # maximal
        assert m["groups"] == [g for g in groups if g in m["groups"]]  # config order
    other = draw_masks(groups, costs, BUDGET, sel["random_mask_seed"] + 1, 3)
    assert other["masks"] != a["masks"]
    assert a["method"] == "maximal_uniform" and [m["name"] for m in a["masks"]] == [
        "Random_01", "Random_02", "Random_03"]


def test_order_fill_masks_are_those_of_the_selection_sampler():
    from src.selection import RandomMaskSampler

    cfg, costs = thirty_costs()
    groups = list(cfg["adapters"]["groups"])
    fill = draw_masks(groups, costs, BUDGET, 20261203, 3, method="random_order_fill")
    ref = RandomMaskSampler.predeclare(groups, np.array([costs[g] for g in groups]), BUDGET, 20261203, 3,
                                       method="random_order_fill")
    assert [m["groups"] for m in fill["masks"]] == [run["groups"] for run in ref["runs"]]
    assert [m["name"] for m in fill["masks"]] == ["RandomFill_01", "RandomFill_02", "RandomFill_03"]
    assert fill["method"] == "random_order_fill" and fill["draws"] is None
    for m in fill["masks"]:
        total = sum(costs[g] for g in m["groups"])
        assert total == m["trainable_parameters"] <= BUDGET
        assert all(total + costs[g] > BUDGET for g in groups if g not in m["groups"])  # maximal
        assert m["counts"] == [sum(g.startswith(r) for g in m["groups"]) for r in "RSA"]
    uniform = draw_masks(groups, costs, BUDGET, 20261203, 3)
    assert (fill["population"], fill["types"]) == (uniform["population"], uniform["types"])
    with pytest.raises(ValueError, match="random_mask_method"):
        draw_masks(groups, costs, BUDGET, 20261203, 3, method="bogus")


def test_verify_manifest_refuses_masks_it_does_not_reproduce():
    cfg, costs = thirty_costs()
    groups = list(cfg["adapters"]["groups"])
    for method in ("maximal_uniform", "random_order_fill"):
        manifest = json.loads(json.dumps(draw_masks(groups, costs, BUDGET, 7, 2, method)))
        verify_manifest(manifest, groups, costs, BUDGET, 7, 2)  # method from the manifest
        with pytest.raises(ValueError, match="do not reproduce"):
            verify_manifest(manifest, groups, costs, BUDGET, 8, 2)
        with pytest.raises(ValueError, match="do not reproduce"):
            verify_manifest(manifest, groups, {**costs, "A9": 6401}, BUDGET, 7, 2)


def probe_manifest(cfg, costs):
    return {"protocol_sha256": protocol_sha256(cfg), "groups": list(cfg["adapters"]["groups"]),
            "trainable_params": costs}


def test_costs_come_only_from_a_manifest_of_the_same_protocol(tmp_path):
    cfg, costs = thirty_costs()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(probe_manifest(cfg, costs)))
    assert costs_from_probe_manifest(path, cfg) == costs
    six = yaml.safe_load((REPO / "configs/adapter_selection_v2_L1000.yaml").read_text())
    with pytest.raises(ValueError):
        costs_from_probe_manifest(path, six)


def test_written_masks_are_read_by_train_and_the_command_reproduces(tmp_path):
    from src.train import groups_from_mask

    cfg, costs = thirty_costs()
    costs_file = tmp_path / "manifest.json"
    costs_file.write_text(json.dumps(probe_manifest(cfg, costs)))
    out = tmp_path / "masks"
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out)])
    manifest = json.loads((out / "mask_manifest.json").read_text())
    for mask in manifest["masks"]:
        groups, record = groups_from_mask(out / f"{mask['name']}.json", None, cfg)
        assert groups == mask["groups"] and record["params"] == mask["trainable_parameters"]
    with pytest.raises(ValueError):  # the manifest itself is not a mask src.train accepts
        groups_from_mask(out / "mask_manifest.json", "Random_01", cfg)
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out), "--check"])
    with pytest.raises(FileExistsError):
        write_masks(manifest, out, list(cfg["adapters"]["groups"]))
    manifest["masks"][0]["groups"] = manifest["masks"][0]["groups"][1:]
    (out / "mask_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out), "--check"])

    fill = tmp_path / "fill"  # the other predeclared method, next to the config's
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(fill),
          "--method", "random_order_fill"])
    manifest = json.loads((fill / "mask_manifest.json").read_text())
    assert manifest["method"] == "random_order_fill"
    for mask in manifest["masks"]:
        groups, record = groups_from_mask(fill / f"{mask['name']}.json", None, cfg)
        assert groups == mask["groups"] and mask["name"].startswith("RandomFill_")
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(fill), "--check"])
    with pytest.raises(ValueError, match="method"):
        main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(fill), "--check",
              "--method", "maximal_uniform"])


@pytest.mark.parametrize("budget, population", [
    (14336, 145),  # FA-JOINT-stop's R9 + A9: one R and one A (100 masks) or two A (45)
    (17152, 190),  # 5% of 343,040: also two R groups (45 more); no S group fits
])
def test_budget_option_draws_the_masks_for_another_budget(tmp_path, budget, population):
    from src.train import groups_from_mask

    cfg, costs = thirty_costs()
    costs_file = tmp_path / "manifest.json"
    costs_file.write_text(json.dumps(probe_manifest(cfg, costs)))
    out = tmp_path / "masks"
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out), "--budget", str(budget)])
    manifest = json.loads((out / "mask_manifest.json").read_text())
    assert manifest["budget"] == budget and manifest["population"] == population
    assert manifest["mask_sampling_seed"] == cfg["selection"]["random_mask_seed"]
    assert len(manifest["masks"]) == cfg["selection"]["n_random_masks"]
    for mask in manifest["masks"]:
        path = out / f"{mask['name']}.json"
        written = json.loads(path.read_text())
        assert written["group_ids"] == mask["groups"] and written["budget"] == budget
        assert written["total_params"] == mask["trainable_parameters"] <= budget
        # src.train reads it only under its own budget (src.train --budget)
        with pytest.raises(ValueError, match="selected under budget"):
            groups_from_mask(path, None, cfg)
        assert groups_from_mask(path, None, cfg, budget)[0] == mask["groups"]
    main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out), "--budget", str(budget),
          "--check"])
    with pytest.raises(ValueError, match="budget"):  # --check without --budget: the configured one
        main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(out), "--check"])


def test_budget_option_refuses_a_malformed_budget(tmp_path):
    cfg, costs = thirty_costs()
    costs_file = tmp_path / "manifest.json"
    costs_file.write_text(json.dumps(probe_manifest(cfg, costs)))
    for bad in ("5%", "0.5", "five"):  # a parameter count only
        with pytest.raises(SystemExit):
            main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(tmp_path / "x"),
                  "--budget", bad])
    for bad in ("0", "-17152"):
        with pytest.raises(ValueError, match="positive"):
            main(["--config", str(CFG_30), "--costs", str(costs_file), "--out", str(tmp_path / "x"),
                  "--budget", bad])
    assert not (tmp_path / "x").exists()
