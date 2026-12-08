"""Tests for the tight-budget code (docs/TIGHT_BUDGET.md): the SH pool, the SH driver's rungs and
ranking, the LOO knapsack, the proxy-validation gate and the budget configs. CPU only: the
launcher is replaced by a fake that never calls src.train or src.evaluate."""
import itertools
import json
from pathlib import Path

import pytest
import yaml

from src import proxy_validation as pv
from src.loo_ablation import best_mask
from src.random_masks import cost_classes, maximal_types
from src.short_runs import Launcher, check_mask, is_maximal, spearman
from src.successive_halving import Driver, draw_pool, rank

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs/adapter_selection_30g_L1000.yaml"
PER_ROLE = {"R": 7936, "S": 19968, "A": 6400}
BUDGETS = {"b10": 34304, "b25": 85760}


def thirty():
    cfg = yaml.safe_load(BASE.read_text())
    groups = list(cfg["adapters"]["groups"])
    return groups, {g: PER_ROLE[g[0]] for g in groups}


def all_maximal(groups, costs, budget):
    """Every inclusion-maximal mask, listed by type (fine at 10%: 7,237 masks)."""
    classes = cost_classes(groups, costs)
    out = []
    for t in maximal_types(classes, budget):
        parts = [itertools.combinations(members, k) for (_, members), k in zip(classes, t.counts)]
        for combo in itertools.product(*parts):
            out.append([g for part in combo for g in part])
    return out


# --- configs --------------------------------------------------------------------------------

@pytest.mark.parametrize("tag,budget", BUDGETS.items())
def test_budget_configs_change_only_the_budget(tag, budget):
    base = yaml.safe_load(BASE.read_text())
    cfg = yaml.safe_load((REPO / f"configs/adapter_selection_30g_L1000_{tag}.yaml").read_text())
    assert cfg["selection"]["parameter_budget"] == budget
    cfg["selection"]["parameter_budget"] = base["selection"]["parameter_budget"]
    assert cfg == base


def test_budget_fractions():
    groups, costs = thirty()
    total = sum(costs.values())
    assert total == 343040
    assert BUDGETS["b10"] == total // 10 and BUDGETS["b25"] == total // 4
    assert len(all_maximal(groups, costs, BUDGETS["b10"])) == 7237
    assert sum(t.masks for t in maximal_types(cost_classes(groups, costs), BUDGETS["b25"])) == 3373725


# --- masks ----------------------------------------------------------------------------------

def test_check_mask():
    groups, costs = thirty()
    assert check_mask(["A0", "R9", "S9"], costs, BUDGETS["b10"], groups) == ["R9", "S9", "A0"]
    with pytest.raises(ValueError):
        check_mask(["R9", "A9"], costs, BUDGETS["b10"], groups)  # 14,336: another S fits
    with pytest.raises(ValueError):
        check_mask(["S0", "S1"], costs, BUDGETS["b10"], groups)  # over budget
    assert is_maximal([f"R{b}" for b in range(10)] + ["A0"], costs, BUDGETS["b25"])


@pytest.mark.parametrize("tag", BUDGETS)
def test_pool_is_distinct_maximal_and_excludes(tag):
    groups, costs = thirty()
    budget = BUDGETS[tag]
    first = draw_pool(groups, costs, budget, 20261207, 27, 31)
    exclude = [first["masks"][0]["groups"], first["masks"][5]["groups"]]
    pool = draw_pool(groups, costs, budget, 20261207, 27, 31, exclude)
    masks = [tuple(m["groups"]) for m in pool["masks"]]
    assert len(masks) == 58 == len(set(masks))
    assert all(is_maximal(m, costs, budget) for m in masks)
    assert not {tuple(e) for e in exclude} & set(masks)
    assert [m["role"] for m in pool["masks"]].count("pool") == 27
    assert pool == draw_pool(groups, costs, budget, 20261207, 27, 31, exclude)  # deterministic


# --- SH driver ------------------------------------------------------------------------------

class FakeLauncher(Launcher):
    """Training is free; the selector_dev H-force MAE of a mask falls with updates and is fixed per mask."""

    def __init__(self, quality):
        super().__init__(Path("ckpt.pt"), BASE)
        self.quality, self.trained = quality, []

    def train_to(self, run_dir, updates, seed, *, groups=None, mask=None):
        self.trained.append((Path(run_dir).name, updates))
        return {"wall_seconds": 1.0, "adapters": str(Path(run_dir) / f"adapters_u{updates}.pt")}

    def evaluate(self, adapters, dataset, out_dir, label):
        name = Path(adapters).parent.name
        h = self.quality[name] + 1.0 / max(1, int(Path(adapters).stem.split("_u")[-1]) if "_u" in Path(adapters).stem else 1)
        return {"forces": {"H": {"mae_eV_per_A": h}, "Cu": {"mae_eV_per_A": 0.005}},
                "train_offset_aligned_energy_mae_eV_per_configuration": 0.1,
                "normalized_objective": 0.03, "elapsed_prediction_seconds": 1.0}


def test_driver_halves_and_resumes_the_winner(tmp_path):
    groups, costs = thirty()
    pool = draw_pool(groups, costs, BUDGETS["b10"], 7, 27, 31)
    names = [m["name"] for m in pool["masks"]]
    quality = {n: 0.008 + 0.0001 * ((i * 7) % 27) for i, n in enumerate(names)}
    launcher = FakeLauncher(quality)
    ledger = Driver(launcher, pool, tmp_path).run()
    sizes = [len(r["ranked"]) for r in ledger["rungs"]]
    assert sizes == [27, 9, 3]
    best = min(names[:27], key=quality.get)
    assert ledger["SH"] == best == ledger["RS-rung0"]
    assert (best, 27000) in launcher.trained  # the winner is resumed to the final length
    counts = {u: sum(1 for _, x in launcher.trained if x == u) for u in (1125, 3375, 10125, 27000)}
    assert counts == {1125: 27, 3375: 9, 10125: 3, 27000: 1}
    assert json.loads((tmp_path / "ledger.json").read_text())["SH"] == best


def test_driver_sh18_and_rank_ties():
    groups, costs = thirty()
    pool = draw_pool(groups, costs, BUDGETS["b25"], 7, 27, 31)
    d = Driver(FakeLauncher({}), pool, Path("unused"), (2250, 6750, 20250), (6, 2), n_candidates=18)
    assert len(d.candidates) == 18
    with pytest.raises(ValueError):
        Driver(FakeLauncher({}), pool, Path("unused"), (1125, 27000), (9,))
    tied = [{"name": "b", "index": 1, "H_force_mae": 1.0, "Cu_force_mae": 2.0},
            {"name": "a", "index": 0, "H_force_mae": 1.0, "Cu_force_mae": 2.0},
            {"name": "c", "index": 2, "H_force_mae": 1.0, "Cu_force_mae": 1.0}]
    assert [e["name"] for e in rank(tied)] == ["c", "a", "b"]


# --- LOO knapsack ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loo_knapsack_is_the_best_maximal_mask(seed):
    import random

    groups, costs = thirty()
    rng = random.Random(seed)
    delta = {g: rng.uniform(-0.001, 0.003) for g in groups}
    chosen, total, _ = best_mask(delta, groups, costs, BUDGETS["b10"])
    brute = max(sum(delta[g] for g in m) for m in all_maximal(groups, costs, BUDGETS["b10"]))
    assert total == pytest.approx(brute)
    assert is_maximal(chosen, costs, BUDGETS["b10"])


# --- proxy validation gate ------------------------------------------------------------------

def gate(rho_half, ratio_half, rho_one, ratio_one, ceiling, repro=0.001):
    return pv.decide({
        "stages": {"1125": {"spearman_vs_final_H": rho_half, "noise_ratio": ratio_half},
                   "2250": {"spearman_vs_final_H": rho_one, "noise_ratio": ratio_one}},
        "ceiling": {"spearman_selector_dev_vs_checkpoint_val": ceiling},
        "reproducibility_rel_diff_val_loss_1125": {"FA-JOINT": repro}})["outcome"]


def test_gate_outcomes():
    assert gate(0.6, 0.3, 0.2, 0.9, 0.9) == "PASS"
    assert gate(0.6, 0.6, 0.7, 0.3, 0.9) == "PASS-1ep"
    assert gate(0.1, 0.3, 0.2, 0.3, 0.3) == "UNDECIDED"
    assert gate(0.1, 0.3, 0.2, 0.3, 0.8) == "FAIL"
    assert gate(0.9, 0.1, 0.9, 0.1, 0.9, repro=0.05) == "REPRO-ANOMALY"


def test_validation_jobs_and_reference():
    ref = json.loads(pv.REFERENCE.read_text())
    assert len(ref["runs"]) == 9
    assert all((REPO / r["mask"]).is_file() for r in ref["runs"].values())
    jobs = pv.jobs(ref)
    assert len(jobs) == 9 + 3 and len({j[0] for j in jobs}) == len(jobs)


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, rel=1e-6)
