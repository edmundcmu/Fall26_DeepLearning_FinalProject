"""Tests for src.selection (Eq. 5 fit, J(S), FA-JOINT, FA-Independent and the controls).

Banks are built directly from small arrays; tests/test_probes.py covers loading one
from a probe directory.
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from src.objective import ROW_E, ROW_F_CU, ROW_F_H, SpeciesBalancedObjective, TargetStack  # noqa: E402
from src.selection import (ENUMERATION_MAX_GROUPS, TIE_BREAK, ExactEnumerator,  # noqa: E402
                           GradientRankSelector, GreedyForwardSelector, IndependentSelector,
                           JointResidualFitter, MaximalEnumerator, PrunedGreedySelector, RandomMaskSampler,
                           ResponseBank, SelectionResult, StoppingGreedySelector, bootstrap, bound_hits,
                           budget_matched, check_selection_config, feasible, load_random_masks,
                           maximal_feasible_sets, random_results, resolve_probe_seeds,
                           run_fa_selectors)

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["R_early", "R_late", "S_early", "S_late", "A_early", "A_late"]  # config order
COSTS = np.array([39680, 39680, 99840, 99840, 32000, 32000])             # Random LoRA suite
BUDGET = 171520
GROUPS30 = [f"{role}{b}" for role in "RSA" for b in range(10)]         # adapter_selection_30g_L1000.yaml
COSTS30 = np.array([7936] * 10 + [19968] * 10 + [6400] * 10)           # a fifth of COSTS per block


def bank_from(r, Q, cost, d=None, groups=None):
    """Same rows for the fit set and selector_dev, D = I unless d is given."""
    r, Q = np.asarray(r, float), np.asarray(Q, float)
    d = np.ones(len(r)) if d is None else np.asarray(d, float)
    groups = groups or [f"g{i + 1}" for i in range(Q.shape[1])]
    return ResponseBank(groups, np.asarray(cost), r, r.copy(), Q, Q.copy(), d, d.copy())


def toy_bank():
    # rows: (H force, Cu force); r = (1.0, 0.5); q1 = (0.9, 0), q2 = (0.7, 0), q3 = (0, 0.4)
    return bank_from([1.0, 0.5], [[0.9, 0.7, 0.0], [0.0, 0.0, 0.4]], [1, 1, 1])


def test_toy_example_joint_picks_complementary_groups():
    bank = toy_bank()
    fitter = JointResidualFitter(bank, 0.0, mode="absolute")
    expected = {(): 1.25, (0,): 0.26, (1,): 0.34, (2,): 1.01, (0, 1): 0.25, (0, 2): 0.02, (1, 2): 0.10}
    for S, J in expected.items():
        assert fitter.score(S) == pytest.approx(J, abs=1e-12), S
    joint = GreedyForwardSelector(fitter).select(bank, budget=2)
    independent = IndependentSelector(fitter).select(bank, budget=2)
    assert joint.group_ids == ["g1", "g3"]          # refits: g3 fixes what g1 cannot
    assert independent.group_ids == ["g1", "g2"]    # singletons: g2 repeats g1's direction
    table = ExactEnumerator().run(fitter, bank, 2, {"FA-JOINT": joint, "FA-Independent": independent})
    assert table["best"]["groups"] == ["g1", "g3"]
    assert table["methods"]["FA-JOINT"]["regret"] == pytest.approx(0.0)
    assert table["methods"]["FA-Independent"]["regret"] == pytest.approx(0.23)


def test_coefficients_respect_bounds():
    big = JointResidualFitter(bank_from([10.0, 0.0], [[1.0], [0.0]], [1]), 0.0, "absolute")
    assert big.fit({0}) == pytest.approx([1.0])     # unbounded optimum would be 10
    opposite = JointResidualFitter(bank_from([-1.0, 0.0], [[1.0], [0.0]], [1]), 0.0, "absolute")
    assert opposite.fit({0}) == pytest.approx([0.0])
    assert opposite.score({0}) == pytest.approx(opposite.score(()))
    inside = JointResidualFitter(bank_from([0.3, 0.0], [[1.0], [0.0]], [1]), 0.0, "absolute")
    assert inside.fit({0}) == pytest.approx([0.3])


def test_upper_bound_is_configurable():
    bank = bank_from([10.0, 0.0], [[1.0], [0.0]], [1])
    assert JointResidualFitter(bank, 0.0, "absolute", upper_bound=5).fit({0}) == pytest.approx([5.0])
    assert JointResidualFitter(bank, 0.0, "absolute", upper_bound=None).fit({0}) == pytest.approx([10.0])
    assert JointResidualFitter(bank, 0.0, "absolute", upper_bound=None).upper_bound is None
    opposite = JointResidualFitter(bank_from([-1.0, 0.0], [[1.0], [0.0]], [1]), 0.0, "absolute", None)
    assert opposite.fit({0}) == pytest.approx([0.0])  # the lower bound 0 stays
    with pytest.raises(ValueError, match="positive or null"):
        JointResidualFitter(bank, 0.0, "absolute", upper_bound=0)


def test_toy_example_without_upper_bound():
    # Each probe may now be scaled up until it closes its own residual direction.
    fitter = JointResidualFitter(toy_bank(), 0.0, mode="absolute", upper_bound=None)
    expected = {(0,): 0.25, (1,): 0.25, (2,): 1.0, (0, 1): 0.25, (0, 2): 0.0, (1, 2): 0.0}
    for S, J in expected.items():
        assert fitter.score(S) == pytest.approx(J, abs=1e-12), S
    assert fitter.fit({0}) == pytest.approx([1 / 0.9]) and fitter.fit({1}) == pytest.approx([1 / 0.7])
    assert fitter.coef_norm({0, 2}) == pytest.approx((1 / 0.9) ** 2 + 1.25 ** 2)


def test_ties_go_to_the_smaller_coefficient_norm_not_group_order():
    # "weak" points like "strong" but its probe moved less. Without an upper bound both
    # reach J = 0.25 alone (a = 1/0.7 vs 1/0.9) and both give J = 0 with "cu"; the tie
    # goes to the choice that extrapolates less, although "weak" comes first in order.
    bank = bank_from([1.0, 0.5], [[0.7, 0.9, 0.0], [0.0, 0.0, 0.4]], [1, 1, 1],
                     groups=["weak", "strong", "cu"])
    fitter = JointResidualFitter(bank, 0.0, "absolute", upper_bound=None)
    joint = GreedyForwardSelector(fitter).select(bank, budget=2)
    assert joint.group_ids == ["strong", "cu"]
    assert joint.log[0]["chosen"] == "strong" and set(joint.log[0]["tied"]) == {"weak", "strong"}
    independent = IndependentSelector(fitter).select(bank, budget=2)
    assert [row["group"] for row in independent.log] == ["strong", "weak", "cu"]
    assert independent.log[0]["tied"] == ["weak", "strong"]
    table = ExactEnumerator().run(fitter, bank, 2, {"FA-JOINT": joint})
    assert [t["groups"] for t in table["table"][:2]] == [["strong", "cu"], ["weak", "cu"]]
    assert table["best"]["groups"] == ["strong", "cu"] and table["methods"]["FA-JOINT"]["rank_all"] == 1
    # With the bound at 1 the weaker probe simply scores worse: nothing is tied.
    bounded = JointResidualFitter(bank, 0.0, "absolute")
    assert "tied" not in GreedyForwardSelector(bounded).select(bank, budget=2).log[0]


def test_upper_bound_or_relative_ridge_contains_a_near_zero_probe():
    # g4 barely moved (90x less than g1) but points between H and Cu. With no upper bound
    # and no ridge it is scaled ~106x and beats every real group; a bound of 10 or the
    # relative ridge keeps it out.
    bank = bank_from([1.0, 0.5], [[0.9, 0.7, 0.0, 0.01], [0.0, 0.0, 0.4, 0.002]], [1, 1, 1, 1])
    free = JointResidualFitter(bank, 0.0, "absolute", upper_bound=None)
    assert free.fit({3}) == pytest.approx([0.011 / 0.000104])
    assert free.score({3}) < free.score({0})
    assert "g4" in GreedyForwardSelector(free).select(bank, 2).group_ids
    for fitter in (JointResidualFitter(bank, 0.0, "absolute", upper_bound=10),
                   JointResidualFitter(bank, 1e-3, "relative", upper_bound=None)):
        assert GreedyForwardSelector(fitter).select(bank, 2).group_ids == ["g1", "g3"]
        assert IndependentSelector(fitter).select(bank, 2).group_ids == ["g1", "g2"]


def prune_bank(w_dev=0.3):
    # rows (H, Cu, third component); r = (1, 1, 0.3). X fixes H and Cu at once but pushes the
    # third component the wrong way; Y and Z each fix one of H / Cu cleanly; W fixes the third
    # component but is expensive. Costs X, Y, Z = 1, W = 5, budget 7. w_dev is W's response
    # on selector_dev (the fit set always sees 0.3).
    r = np.array([1.0, 1.0, 0.3])
    Q = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [-0.6, 0.0, 0.0, 0.3]])
    Q_dev = Q.copy()
    Q_dev[2, 3] = w_dev
    return ResponseBank(["X", "Y", "Z", "W"], np.array([1, 1, 1, 5]), r, r.copy(), Q, Q_dev,
                        np.ones(3), np.ones(3))


def test_prune_replaces_a_group_that_ends_at_zero():
    bank = prune_bank()
    fitter = JointResidualFitter(bank, 0.0, "absolute")
    joint = GreedyForwardSelector(fitter).select(bank, budget=7)
    # X is the best single group, so greedy takes it first; once Y and Z are in, X can only
    # hurt the third component, so a*_X = 0 and W no longer fits the remaining budget
    assert joint.group_ids == ["X", "Y", "Z"] and joint.coefficients["X"] == pytest.approx(0.0)
    assert joint.J_selector_dev == pytest.approx(0.09)
    pruned = PrunedGreedySelector(fitter).select(bank, budget=7)
    assert pruned.method == "FA-JOINT-prune"
    assert pruned.group_ids == ["Y", "Z", "W"] and pruned.J_selector_dev == pytest.approx(0.0, abs=1e-12)
    events = [e for e in pruned.log if "pruned" in e]
    assert events == [{"pruned": ["X"], "J_after": pytest.approx(0.09)}]  # dropping X costs nothing
    assert pruned.log[-1]["kept"] == "J lowered" and pruned.log[-1]["unused_budget"] == 0
    assert pruned.total_params == 7 and joint.total_params == 3


def test_prune_keeps_the_full_set_when_nothing_better_can_be_refilled():
    # Budget 3: after dropping X (a* = 0) only X itself would fit the freed slot, and X never
    # comes back. {Y, Z} has the same J but leaves budget unused, so FA-JOINT's set stands.
    bank = prune_bank()
    fitter = JointResidualFitter(bank, 0.0, "absolute")
    joint = GreedyForwardSelector(fitter).select(bank, budget=3)
    pruned = PrunedGreedySelector(fitter).select(bank, budget=3)
    assert joint.group_ids == pruned.group_ids == ["X", "Y", "Z"] and pruned.total_params == 3
    assert pruned.log[-1]["reverted"] == "J not lowered"
    assert pruned.log[-1]["unused_budget_if_kept"] == 1 and pruned.log[-1]["refilled_groups"] == ["Y", "Z"]


def test_prune_reverts_when_the_refill_raises_J():
    # W helps on the fit set but points the wrong way on selector_dev: the refill (forced by
    # fill_budget) would raise J from 0.09 to 0.36, so FA-JOINT's set is kept.
    bank = prune_bank(w_dev=-0.3)
    fitter = JointResidualFitter(bank, 0.0, "absolute")
    pruned = PrunedGreedySelector(fitter).select(bank, budget=7)
    assert pruned.group_ids == ["X", "Y", "Z"] == GreedyForwardSelector(fitter).select(bank, 7).group_ids
    assert pruned.log[-1]["reverted"] == "refill raised J"
    assert pruned.log[-1]["J_refilled"] == pytest.approx(0.36) and pruned.log[-1]["J_kept"] == pytest.approx(0.09)


def test_prune_changes_nothing_without_zero_coefficients():
    bank = toy_bank()
    fitter = JointResidualFitter(bank, 0.0, "absolute")
    pruned = PrunedGreedySelector(fitter).select(bank, budget=2)
    assert pruned.group_ids == GreedyForwardSelector(fitter).select(bank, 2).group_ids == ["g1", "g3"]
    assert not any("pruned" in e or "reverted" in e for e in pruned.log)
    _, results = run_fa_selectors(bank, {"ridge_lambda": 0.0, "ridge_lambda_mode": "absolute",
                                         "stop_policy": "fill_budget"}, 2)
    assert "FA-JOINT-prune" not in results  # only when the config asks for it


def test_bound_hits_use_the_configured_bound():
    assert bound_hits({"a": 1.0, "b": 0.0, "c": 0.5}) == {"at_0": 1, "at_upper": 1, "upper": 1.0,
                                                         "n": 3, "max_a": 1.0}
    assert bound_hits({"a": 10.0, "b": 3.0}, 10.0)["at_upper"] == 1
    assert bound_hits({"a": 106.0}, None) == {"at_0": 0, "at_upper": 0, "upper": None,
                                              "n": 1, "max_a": 106.0}


def test_collinear_columns_are_stable():
    bank = bank_from([0.8, 0.2, 0.1], [[0.5, 0.5], [0.1, 0.1], [0.0, 0.0]], [1, 1])
    fitter = JointResidualFitter(bank, 1e-3)
    a = fitter.fit({0, 1})
    assert np.all(np.isfinite(a)) and a[0] == pytest.approx(a[1], abs=1e-9)
    # Without ridge the Gram matrix is singular; the pair acts as one column t * q with
    # t = a1 + a2 in [0, 2], so it reaches the unbounded optimum t = 0.42 / 0.26 that a
    # single copy (a <= 1) cannot.
    no_ridge = JointResidualFitter(bank, 0.0, "absolute")
    assert no_ridge.score({0}) == pytest.approx(0.11, abs=1e-12)
    assert no_ridge.score({0, 1}) == pytest.approx(0.69 - 0.42 ** 2 / 0.26, abs=1e-12)
    assert sum(no_ridge.fit({0, 1})) == pytest.approx(0.42 / 0.26)


def test_relative_ridge_is_scaled_by_the_responses():
    bank = toy_bank()
    fitter = JointResidualFitter(bank, 1e-3)
    assert fitter.lam == pytest.approx(1e-3 * np.mean([0.81, 0.49, 0.16]))
    scaled = JointResidualFitter(bank_from([10.0, 5.0], 10 * bank.Q_probe, [1, 1, 1]), 1e-3)
    assert scaled.fit({0, 2}) == pytest.approx(fitter.fit({0, 2}))  # unit-free


def test_d_weights_change_the_fit():
    bank = toy_bank()
    heavy_cu = bank_from(bank.r_probe, bank.Q_probe, bank.cost, d=[1.0, 10.0])
    J = JointResidualFitter(heavy_cu, 0.0, "absolute")
    assert J.score(()) == pytest.approx(1.0 + 25.0)
    assert IndependentSelector(J).select(heavy_cu, 1).group_ids == ["g3"]


def test_budget_is_never_exceeded_and_masks_are_maximal():
    rng = np.random.default_rng(0)
    for trial in range(30):
        K = int(rng.integers(3, 7))
        cost = rng.integers(1, 10, size=K)
        budget = int(rng.integers(cost.min(), cost.sum() + 1))
        bank = bank_from(rng.normal(size=20), rng.normal(size=(20, K)), cost)
        fitter = JointResidualFitter(bank, 1e-3)
        maximal = set(maximal_feasible_sets(cost, budget))
        scores = {g: float(s) for g, s in zip(bank.group_ids, rng.normal(size=K))}
        for selector in (GreedyForwardSelector(fitter), IndependentSelector(fitter),
                         GradientRankSelector(scores, fitter)):
            res = selector.select(bank, budget)
            S = tuple(i for i, m in enumerate(res.mask) if m)
            assert res.total_params == cost[list(S)].sum() <= budget, (trial, selector.name)
            assert S in maximal, (trial, selector.name)  # fill_budget + skip -> nothing else fits
        stop = GreedyForwardSelector(fitter, "positive_gain").select(bank, budget)
        assert stop.total_params <= budget


class _Nudged:
    """A fitter whose J is lower by delta for every set holding group g: g gains delta."""

    def __init__(self, fitter, g, delta):
        self.fitter, self.g, self.delta = fitter, g, delta

    def __getattr__(self, name):
        return getattr(self.fitter, name)

    def score(self, S):
        return self.fitter.score(S) - (self.delta if self.g in {int(x) for x in S} else 0.0)


def test_positive_gain_stops_at_a_rounding_size_gain():
    # g2 is orthogonal to the residual, so a*_g2 = 0 and adding g2 changes J only by rounding
    # (the thirty-group smoke run: +2.6e-20, and the stop rule added A7 at a* = 0)
    bank = bank_from([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [1, 1])
    fitter = JointResidualFitter(bank, 0.0, "absolute")
    for delta, expected in ((1e-15, ["g1"]), (1e-3, ["g1", "g2"])):  # rounding / a real gain
        nudged = _Nudged(fitter, 1, delta)
        assert GreedyForwardSelector(nudged, "positive_gain").select(bank, 2).group_ids == expected
        assert StoppingGreedySelector(nudged).select(bank, 2).group_ids == expected
        assert IndependentSelector(nudged, "positive_gain").select(bank, 2).group_ids == expected
        assert GreedyForwardSelector(nudged).select(bank, 2).group_ids == ["g1", "g2"]  # fill_budget


def two_group_bank(seed=2, rows=60):
    """Thirty groups; only R9 and A9 explain the residual, the others are noise."""
    rng = np.random.default_rng(seed)

    def block():
        Q = rng.normal(size=(rows, 30)) * 0.1
        return Q[:, [9, 29]].sum(axis=1) + rng.normal(size=rows) * 0.01, Q

    (r, Q), (rd, Qd) = block(), block()
    return ResponseBank(GROUPS30, COSTS30.copy(), r, rd, Q, Qd, np.ones(rows), np.ones(rows))


def test_fa_joint_stop_is_reported_only_when_configured_and_is_a_prefix_of_fa_joint():
    bank = two_group_bank()
    _, plain = run_fa_selectors(bank, SEL, BUDGET)
    assert "FA-JOINT-stop" not in plain
    _, results = run_fa_selectors(bank, {**SEL, "report_stop_variant": True}, BUDGET)
    assert {k: r.group_ids for k, r in results.items() if k != "FA-JOINT-stop"} == \
        {k: r.group_ids for k, r in plain.items()}  # the other methods do not change
    stop, joint = results["FA-JOINT-stop"], results["FA-JOINT"]
    path = [e["chosen"] for e in joint.log if "chosen" in e]
    assert stop.group_ids and set(stop.group_ids) == set(path[:len(stop.group_ids)])
    assert {"R9", "A9"} <= set(stop.group_ids)
    assert stop.total_params < joint.total_params <= BUDGET and stop.budget == BUDGET
    J = [e["J_after"] for e in stop.log if "chosen" in e]
    assert all(b < a for a, b in zip(J, J[1:])) and "stopped" in stop.log[-1]


def test_budget_matched_controls_run_at_fa_joint_stops_parameter_count(tmp_path):
    from src.random_masks import draw_masks

    budget = 26000  # small enough to enumerate in a test
    bank = random_bank(COSTS30, seed=4, groups=GROUPS30)
    sel = {**SEL, "report_stop_variant": True, "random_mask_seed": 11, "n_random_masks": 3}
    fitter, results = run_fa_selectors(bank, sel, budget)
    stop = results["FA-JOINT-stop"]
    b = stop.total_params
    assert 0 < b <= budget
    path = tmp_path / "mask_manifest.json"
    path.write_text(json.dumps(draw_masks(GROUPS30, dict(zip(GROUPS30, COSTS30.tolist())), b, 11, 3,
                                          "maximal_uniform")))
    masks = load_random_masks([path], sel, GROUPS30, COSTS30, b)
    scores = {g: float(i) for i, g in enumerate(GROUPS30)}
    matched = budget_matched(stop, fitter, bank, sel, scores, masks)
    assert list(matched) == ["FA-JOINT-stop", "FA-Independent", "Force-Gradient",
                             "Random_01", "Random_02", "Random_03"]
    assert matched["FA-JOINT-stop"].group_ids == stop.group_ids
    for name, res in matched.items():
        assert res.budget == b and res.total_params <= b, name
    enumeration = MaximalEnumerator().run(fitter, bank, b, matched)
    for name in list(matched)[1:]:  # the controls fill b*
        assert enumeration["methods"][name]["maximal"], name
    assert "Force-Gradient" not in budget_matched(stop, fitter, bank, sel, None, [])
    with pytest.raises(ValueError, match="do not reproduce"):  # drawn for another count
        load_random_masks([path], sel, GROUPS30, COSTS30, b + 1)


def test_independent_skips_a_group_that_no_longer_fits():
    class Scores:  # stand-in fitter: J({g}) chosen so the ranking is S_late > S_early > R_early > A_late
        J_empty = 10.0
        single = {"S_late": 1.0, "S_early": 2.0, "R_early": 7.0, "A_late": 8.0,
                  "R_late": 9.5, "A_early": 9.9}

        def score(self, S):
            S = list(S)
            return self.J_empty if not S else (self.single[GROUPS[S[0]]] if len(S) == 1 else 0.0)

        def fit(self, S):
            return np.ones(len(list(S)))

        def coefficients(self, S):
            return {GROUPS[g]: 1.0 for g in S}

        def coef_norm(self, S):
            return float(len(list(S)))

        upper_bound = 1.0

    bank = bank_from(np.zeros(2), np.zeros((2, 6)), COSTS, groups=GROUPS)
    res = IndependentSelector(Scores()).select(bank, BUDGET)
    assert res.group_ids == ["R_early", "S_late", "A_late"] and res.total_params == BUDGET
    decisions = {row["group"]: row["decision"] for row in res.log}
    assert decisions["S_early"] == "skipped: over budget"
    stop = IndependentSelector(Scores(), infeasible_policy="stop").select(bank, BUDGET)
    assert stop.group_ids == ["S_late"]


def test_random_masks_reproduce_the_predeclared_suite(tmp_path):
    assert len(maximal_feasible_sets(COSTS, BUDGET)) == 11
    manifest = RandomMaskSampler.predeclare(GROUPS, COSTS, BUDGET, 20261202, 5, tmp_path / "m.json")
    assert [run["candidate_index"] for run in manifest["runs"]] == [2, 9, 4, 0, 5]
    assert [run["groups"] for run in manifest["runs"]] == [
        ["R_early", "S_late", "A_early"], ["S_late", "A_early", "A_late"],
        ["R_late", "S_early", "A_early"], ["R_early", "S_early", "A_early"],
        ["R_late", "S_early", "A_late"]]
    with pytest.raises(FileExistsError):
        RandomMaskSampler.predeclare(GROUPS, COSTS, BUDGET, 20261202, 5, tmp_path / "m.json")
    RandomMaskSampler.verify(manifest, GROUPS, COSTS, BUDGET)
    tampered = json.loads(json.dumps(manifest))
    tampered["runs"][0]["groups"] = ["R_late", "S_late", "A_early"]
    with pytest.raises(ValueError, match="runs"):
        RandomMaskSampler.verify(tampered, GROUPS, COSTS, BUDGET)
    bank = bank_from(np.zeros(2), np.zeros((2, 6)), COSTS, groups=GROUPS)
    assert RandomMaskSampler(manifest, 1).select(bank, BUDGET).group_ids == ["S_late", "A_early", "A_late"]


def test_random_order_fill_draws_maximal_masks_for_many_groups(tmp_path):
    assert COSTS30.sum() == 2 * BUDGET
    with pytest.raises(ValueError, match="too many"):
        maximal_feasible_sets(COSTS30, BUDGET)  # 2^30 subsets: maximal_uniform is unavailable
    manifest = RandomMaskSampler.predeclare(GROUPS30, COSTS30, BUDGET, 20261202, 5,
                                            tmp_path / "m30.json", method="random_order_fill")
    assert manifest["method"] == "random_order_fill" and manifest["candidate_count"] is None
    assert len({tuple(run["groups"]) for run in manifest["runs"]}) == 5
    for run in manifest["runs"]:
        idx = [GROUPS30.index(g) for g in run["groups"]]
        used = int(COSTS30[idx].sum())
        assert used == run["trainable_parameters"] <= BUDGET
        assert all(used + COSTS30[g] > BUDGET for g in range(30) if g not in idx)  # inclusion-maximal
        assert idx == sorted(idx)  # listed in config order
    RandomMaskSampler.verify(manifest, GROUPS30, COSTS30, BUDGET)  # reproducible from the seed
    with pytest.raises(ValueError, match="random_mask_method"):
        RandomMaskSampler.predeclare(GROUPS, COSTS, BUDGET, 1, 1, method="bogus")


def test_enumeration_refuses_too_many_groups_but_greedy_still_runs():
    K = ENUMERATION_MAX_GROUPS + 1
    bank = bank_from(np.linspace(1.0, 2.0, 3), np.random.default_rng(0).normal(size=(3, K)),
                     np.ones(K, dtype=int))
    fitter = JointResidualFitter(bank, 1e-3)
    with pytest.raises(ValueError, match="too many"):
        ExactEnumerator().run(fitter, bank, 4, {})
    joint = GreedyForwardSelector(fitter).select(bank, 4)
    assert len(joint.group_ids) == 4
    maximal = MaximalEnumerator().run(fitter, bank, 4, {"FA-JOINT": joint})  # maximal sets only
    assert maximal["n_maximal"] == 2380 and maximal["methods"]["FA-JOINT"]["maximal"]  # C(17, 4)


def random_bank(cost, seed=0, rows=60, groups=None):
    """Overlapping responses (a shared direction) and different fit / selector_dev rows."""
    rng = np.random.default_rng(seed)
    K = len(cost)
    w = rng.uniform(0.2, 1.6, K)

    def block():
        Q = rng.normal(size=(rows, K)) * 0.1 + rng.normal(size=(rows, 1)) * 0.08
        return Q @ w + rng.normal(size=rows) * 0.05, Q

    (r, Q), (rd, Qd) = block(), block()
    return ResponseBank(groups or [f"g{i}" for i in range(K)], np.asarray(cost), r, rd, Q, Qd,
                        rng.uniform(0.5, 2.0, rows), rng.uniform(0.5, 2.0, rows))


SEL = {"ridge_lambda": 1e-3, "stop_policy": "fill_budget", "prune_zero_coefficients": True}


@pytest.mark.parametrize("cost,budget,upper", [
    (COSTS, BUDGET, 1.0),
    (COSTS, BUDGET, None),
    ([3, 5, 7, 3, 5, 3, 7, 5, 3], 15, 1.0),      # three cost classes of uneven size
    ([2, 3, 5, 7, 11, 13, 17], 20, 1.0),         # every cost distinct
])
def test_maximal_enumeration_matches_the_exact_one(cost, budget, upper):
    bank = random_bank(cost)
    fitter, results = run_fa_selectors(bank, {**SEL, "coefficient_upper_bound": upper}, budget)
    exact = ExactEnumerator().run(fitter, bank, budget, results)
    stream = MaximalEnumerator(top=5).run(fitter, bank, budget, results)
    assert stream["n_maximal"] == exact["n_maximal"]
    for key in ("groups", "params", "coefficients", "a_sq_norm"):
        assert stream["best_maximal"][key] == exact["best_maximal"][key], key
    assert stream["best_maximal"]["J"] == exact["best_maximal"]["J"]
    for name, m in exact["methods"].items():
        s = stream["methods"][name]
        assert s["rank_maximal"] == m["rank_maximal"] and s["J"] == m["J"], name
        assert s["regret_maximal"] == pytest.approx(m["regret_maximal"], abs=1e-15)
    maximal_J = sorted(t["J"] for t in exact["table"] if t["maximal"])
    assert [t["J"] for t in stream["top_maximal"]] == maximal_J[:5]
    dist = stream["distribution"]
    assert sum(dist["histogram"]["counts"]) == exact["n_maximal"]
    assert dist["quantiles"]["0"] == pytest.approx(maximal_J[0], rel=1e-6)
    assert dist["quantiles"]["1"] == pytest.approx(maximal_J[-1], rel=1e-6)
    assert dist["mean"] == pytest.approx(np.mean(maximal_J), rel=1e-6)
    assert sum(t["masks"] for t in stream["types"]) == exact["n_maximal"]
    assert min(t["J_min"] for t in stream["types"]) == maximal_J[0]
    json.dumps(stream, allow_nan=False)


def test_maximal_enumeration_of_thirty_groups_matches_brute_force():
    import itertools

    budget = 26000  # at most four groups fit: 1,240 maximal sets
    bank = random_bank(COSTS30, seed=3)
    fitter, results = run_fa_selectors(bank, SEL, budget)
    stream = MaximalEnumerator().run(fitter, bank, budget, results)
    brute = []
    for size in range(1, 5):
        for combo in itertools.combinations(range(30), size):
            used = int(COSTS30[list(combo)].sum())
            if used <= budget and all(used + COSTS30[g] > budget for g in range(30) if g not in combo):
                brute.append((fitter.score(combo), combo))
    assert stream["n_maximal"] == len(brute) == 1240
    brute.sort()
    assert stream["best_maximal"]["groups"] == [bank.group_ids[g] for g in brute[0][1]]
    for name, res in results.items():
        J = fitter.score([bank.group_ids.index(g) for g in res.group_ids])
        rank = 1 + sum(b < J - 1e-9 * fitter.J_empty for b, _ in brute)
        assert stream["methods"][name]["rank_maximal"] == rank, name


def test_six_group_random_manifest_gives_the_same_results_as_before(tmp_path):
    manifest = RandomMaskSampler.predeclare(GROUPS, COSTS, BUDGET, 20261202, 5, tmp_path / "m.json")
    bank = random_bank(COSTS, seed=1, groups=GROUPS)
    fitter, _ = run_fa_selectors(bank, SEL, BUDGET)
    sel = {"random_mask_seed": 20261202, "n_random_masks": 5}
    got = random_results(load_random_masks([tmp_path / "m.json"], sel, GROUPS, COSTS, BUDGET),
                         bank, BUDGET, fitter)
    before = {f"Random_{i + 1:02d}": RandomMaskSampler(manifest, i, fitter).select(bank, BUDGET)
              for i in range(5)}
    assert {k: asdict(v) for k, v in got.items()} == {k: asdict(v) for k, v in before.items()}
    with pytest.raises(ValueError, match="seed or mask count"):
        load_random_masks([tmp_path / "m.json"], {**sel, "n_random_masks": 3}, GROUPS, COSTS, BUDGET)


def test_both_kinds_of_thirty_group_random_masks_are_checked_scored_and_ranked(tmp_path):
    from src.random_masks import draw_masks

    budget = 26000  # small enough to enumerate in a test
    bank = random_bank(COSTS30, seed=4, groups=GROUPS30)
    costs = dict(zip(GROUPS30, COSTS30.tolist()))
    sel = {**SEL, "random_mask_seed": 11, "n_random_masks": 3}
    paths = []
    for method in ("maximal_uniform", "random_order_fill"):
        path = tmp_path / f"{method}.json"
        path.write_text(json.dumps(draw_masks(GROUPS30, costs, budget, 11, 3, method)))
        paths.append(path)
    masks = load_random_masks(paths, sel, GROUPS30, COSTS30, budget)
    names = ["Random_01", "Random_02", "Random_03", "RandomFill_01", "RandomFill_02", "RandomFill_03"]
    assert [m["name"] for m in masks] == names
    fitter, results = run_fa_selectors(bank, sel, budget)
    scored = random_results(masks, bank, budget, fitter)
    for m in masks:
        res = scored[m["name"]]
        assert res.group_ids == m["groups"] and res.log[0]["sampler"] == "src.random_masks"
        assert res.J_selector_dev == fitter.score([GROUPS30.index(g) for g in m["groups"]])
    enumeration = MaximalEnumerator().run(fitter, bank, budget, {**results, **scored})
    for name in names:
        assert enumeration["methods"][name]["maximal"] and enumeration["methods"][name]["rank_maximal"] >= 1

    with pytest.raises(ValueError, match="repeat"):
        load_random_masks([paths[0], paths[0]], sel, GROUPS30, COSTS30, budget)
    with pytest.raises(ValueError, match="seed or mask count"):
        load_random_masks(paths, {**sel, "random_mask_seed": 12}, GROUPS30, COSTS30, budget)
    tampered = json.loads(paths[1].read_text())
    tampered["masks"][0]["groups"] = tampered["masks"][1]["groups"]
    paths[1].write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="do not reproduce"):
        load_random_masks(paths, sel, GROUPS30, COSTS30, budget)
    with pytest.raises(ValueError, match="do not reproduce"):  # costs differ from the probes'
        load_random_masks(paths[:1], sel, GROUPS30, COSTS30 + 1, budget)


def test_maximal_enumeration_does_not_depend_on_the_workers():
    bank = random_bank([3, 5, 7, 3, 5, 3, 7, 5, 3, 4, 6, 4], seed=5)
    fitter, results = run_fa_selectors(bank, SEL, 18)
    one = MaximalEnumerator(workers=1).run(fitter, bank, 18, results)
    two = MaximalEnumerator(workers=2).run(fitter, bank, 18, results)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def test_resolve_probe_seeds():
    assert resolve_probe_seeds([41, 42]) == [41, 42]
    assert resolve_probe_seeds([41, 42], [41]) == [41]          # seed-42 probes not run yet
    assert resolve_probe_seeds([41, 42], [42, 41]) == [41, 42]  # config order: reported seed first
    with pytest.raises(ValueError, match="reported probe seed 41"):
        resolve_probe_seeds([41, 42], [42])
    with pytest.raises(ValueError, match="not in config"):
        resolve_probe_seeds([41, 42], [41, 7])


def test_project_budget_admits_one_s_group():
    for S in maximal_feasible_sets(COSTS, BUDGET):
        assert sum(GROUPS[g].startswith("S") for g in S) <= 1
        assert not any(feasible(set(S), g, COSTS, BUDGET) for g in range(6))


def stacked_bank(rng, n_frames=8, K=3):
    """A bank with a real row layout (energy + H / Cu force rows), for resampling."""
    values, frame, row_type, atom = [], [], [], []
    for f in range(n_frames):
        n_h = 2 if f % 2 == 0 else 0
        types = [ROW_E] + [ROW_F_CU] * 6 + [ROW_F_H] * (3 * n_h)
        values += list(rng.normal(size=len(types)))
        frame += [f] * len(types)
        row_type += types
        atom += [-1] + list(np.repeat(np.arange(2 + n_h), 3))
    stack = TargetStack(np.array(values), np.array(frame), np.array(row_type), np.array(atom),
                        np.arange(100, 100 + n_frames))
    objective = SpeciesBalancedObjective(_calibration())
    Q = rng.normal(size=(len(values), K))
    d = objective.row_weights(stack)
    bank = ResponseBank([f"g{i}" for i in range(K)], np.array([1] * K), stack.values, stack.values.copy(),
                        Q, Q.copy(), d, d.copy(), probe_stack=stack)
    return bank, objective


def _calibration():
    from src.objective import EnergyCalibration
    return EnergyCalibration({(2, 0): 0.0, (2, 2): 0.0}, 1.0, 1.0, 1.0, {})


def test_bootstrap_resamples_whole_frames_and_is_reproducible():
    bank, objective = stacked_bank(np.random.default_rng(1))
    boot = bank.resample(np.random.default_rng(5), objective)
    assert len(boot.probe_stack.source_index) == len(bank.probe_stack.source_index)
    for f in range(len(boot.probe_stack.source_index)):  # every drawn frame keeps all its rows
        rows = boot.probe_stack.frame == f
        src = np.flatnonzero(bank.probe_stack.source_index == boot.probe_stack.source_index[f])[0]
        assert np.array_equal(boot.probe_stack.row_type[rows], bank.probe_stack.row_type[bank.probe_stack.frame == src])
    assert np.array_equal(boot.r_dev, bank.r_dev)  # selector_dev never resampled
    cfg = {"ridge_lambda": 1e-3, "ridge_lambda_mode": "relative", "stop_policy": "fill_budget",
           "infeasible_policy": "skip"}
    a = bootstrap(bank, objective, cfg, 2, 20, seed=3)
    b = bootstrap(bank, objective, cfg, 2, 20, seed=3)
    assert a == b and sum(s["count"] for s in a["selections"]["FA-JOINT"]) == 20
    pruned = bootstrap(bank, objective, {**cfg, "prune_zero_coefficients": True}, 2, 5, seed=3)
    assert set(pruned["selections"]) == {"FA-JOINT", "FA-JOINT-prune", "FA-Independent"}


def test_selection_result_round_trip_and_no_overwrite(tmp_path):
    _, results = run_fa_selectors(toy_bank(), {"ridge_lambda": 0.0, "ridge_lambda_mode": "absolute",
                                               "stop_policy": "fill_budget"}, 2)
    path = tmp_path / "FA-Independent.json"
    results["FA-Independent"].to_json(path)
    assert SelectionResult.from_json(path) == results["FA-Independent"]
    with pytest.raises(FileExistsError):
        results["FA-Independent"].to_json(path)


def test_selection_result_records_the_bound(tmp_path):
    _, results = run_fa_selectors(toy_bank(), {"ridge_lambda": 0.0, "ridge_lambda_mode": "absolute",
                                               "stop_policy": "fill_budget",
                                               "coefficient_upper_bound": None}, 2)
    res = results["FA-JOINT"]
    assert res.coefficient_upper_bound is None  # JSON null, not Infinity
    res.to_json(tmp_path / "free.json")
    assert SelectionResult.from_json(tmp_path / "free.json") == res
    # files written before the bound was configurable were fitted with a <= 1
    old = {k: v for k, v in asdict(res).items() if k != "coefficient_upper_bound"}
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert SelectionResult.from_json(tmp_path / "old.json").coefficient_upper_bound == 1.0


def test_config_selection_section_is_usable():
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/adapter_selection.yaml").read_text())
    sel = cfg["selection"]
    assert list(cfg["adapters"]["groups"]) == GROUPS
    assert sel["parameter_budget"] == BUDGET and sel["fit_sets"][0] == ["probe_pool"]
    assert sel["coefficient_upper_bound"] == 1.0  # the reported selection, as run
    assert sel["coefficient_upper_bound_sensitivity"] == [10.0, None]
    assert tuple(sel["tie_break"]) == TIE_BREAK and sel["prune_zero_coefficients"] is True
    fitter, results = run_fa_selectors(toy_bank(), sel, 2)  # every key the selectors read exists
    assert set(results) == {"FA-JOINT", "FA-JOINT-prune", "FA-Independent"} and fitter.upper == 1.0
    assert sel["random_mask_method"] == "maximal_uniform"
    assert cfg["probe"]["steps"] == 50  # v1 as run; longer probes have their own config files


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "configs").glob("adapter_selection*.yaml")))
def test_every_selection_config_is_accepted(name):
    # src.selection main() refuses a selection section it would not run as written (e.g. the
    # v2 file kept tie_break [cost, group_order] after the code moved to three keys)
    import yaml

    sel = yaml.safe_load((ROOT / "configs" / name).read_text())["selection"]
    check_selection_config(sel)
    run_fa_selectors(toy_bank(), sel, 2)  # every key the selectors read exists


def test_default_experiment_is_thirty_groups_with_a_up_to_10():
    import yaml

    from src.data import DEFAULT_CONFIG

    assert DEFAULT_CONFIG == ROOT / "configs/adapter_selection_30g_L1000.yaml"
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    assert list(cfg["adapters"]["groups"]) == GROUPS30 and cfg["probe"]["steps"] == 1000
    assert cfg["selection"]["coefficient_upper_bound"] == 10.0
    # every CLI defaults --config to it (the six-group protocols need --config explicitly)
    for module in ("data", "probes", "selection", "random_masks", "train", "evaluate", "additivity",
                   "LoRA/__main__"):
        source = (ROOT / "src" / f"{module}.py").read_text()
        assert 'add_argument("--config"' in source and "default=DEFAULT_CONFIG" in source, module
        assert 'configs/adapter_selection.yaml"' not in source, module
    suite = (ROOT / "scripts/run_suite.sh").read_text()
    assert "default_config=configs/adapter_selection_30g_L1000.yaml" in suite


def test_enumeration_auto_is_everything_for_six_groups_reported_for_thirty():
    from src.selection import resolve_enumeration

    assert resolve_enumeration("auto", 6) == "all"            # exact, seconds
    assert resolve_enumeration("auto", ENUMERATION_MAX_GROUPS) == "all"
    assert resolve_enumeration("auto", 30) == "reported"      # one maximal-set enumeration
    for mode in ("all", "reported", "none"):
        assert resolve_enumeration(mode, 30) == mode == resolve_enumeration(mode, 6)
    with pytest.raises(ValueError):
        resolve_enumeration("some", 6)


def test_check_selection_config_refuses_what_the_code_does_not_implement():
    with pytest.raises(ValueError, match="tie_break"):
        check_selection_config({"tie_break": ["cost", "group_order"]})
    with pytest.raises(ValueError, match="random_mask_method"):
        check_selection_config({"random_mask_method": "uniform"})
    with pytest.raises(ValueError, match="positive"):
        check_selection_config({"coefficient_upper_bound_sensitivity": [10.0, 0.0]})
    with pytest.raises(ValueError, match="report_stop_variant"):
        check_selection_config({"report_stop_variant": "yes"})
    assert check_selection_config({"coefficient_upper_bound_sensitivity": [10.0, None]}) == [10.0, None]
    assert check_selection_config({}) == []  # absent keys: the defaults as run


def test_30_group_config_differs_only_in_groups_random_masks_and_bound():
    """adapter_selection_30g_L1000.yaml: every section but adapters / selection is v2's
    (1000-update probes); adapters and selection are the main config's except the groups,
    the Random LoRA seed and count, the Eq. 5 upper bound (10; 1 is a sensitivity) and the
    post hoc FA-JOINT-stop report (docs/FA_JOINT_STOP.md)."""
    import yaml

    def load(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())

    main, v2 = load("adapter_selection.yaml"), load("adapter_selection_v2_L1000.yaml")
    alt = load("adapter_selection_30g_L1000.yaml")
    assert set(alt) == set(main) == set(v2)
    for key in main:
        if key not in ("adapters", "selection"):
            assert alt[key] == v2[key], key
    assert alt["probe"]["steps"] == 1000

    def drop(d, *keys):
        return {k: v for k, v in d.items() if k not in keys}

    assert drop(alt["adapters"], "groups") == drop(main["adapters"], "groups")
    own = ("random_mask_seed", "n_random_masks", "coefficient_upper_bound",
           "coefficient_upper_bound_sensitivity", "report_stop_variant")
    assert drop(alt["selection"], *own) == drop(main["selection"], *own)
    assert [alt["selection"].get(k) for k in own] == [20261203, 3, 10.0, [1.0, None], True]
    assert main["selection"]["coefficient_upper_bound"] == 1.0  # six groups: as run
    assert list(alt["adapters"]["groups"]) == GROUPS30
    for old, patterns in main["adapters"]["groups"].items():  # R_early = R0..R4, block by block
        role, half = old.split("_")
        span, blocks = ("[0-4]", range(5)) if half == "early" else ("[5-9]", range(5, 10))
        for b in blocks:
            assert alt["adapters"]["groups"][f"{role}{b}"] == [p.replace(span, str(b)) for p in patterns]
