"""FA-JOINT adapter selection and its controls (IDL §4.2, Table 2). CPU only.

Inputs: the probe directory written by probes.py (u0.npz, <group>_seed<seed>/response.npz
and record.json), the DFT labels of the same frames (src.data) and the shared objective.
No model is loaded. Never reads checkpoint-validation or test labels.

    python -m src.selection --probes runs/probes --out runs/selection
        [--gradient-scores runs/probes/force_gradient.json]
        [--random-manifest RandomLoRA/full_2250_five_masks/mask_manifest.json]
        [--seeds 41] [--config configs/adapter_selection_30groups.yaml]

With more than ENUMERATION_MAX_GROUPS groups (the 30-group config) the exact enumeration,
ranks among maximal sets and the maximal_uniform Random masks are unavailable.

Notation (IDL §4.2): r = DFT label - aligned U0 prediction (one row per energy and per
force component), q_g = response of group g's probe, D = diag(d) the Eq. 2 row weights,
so that sum((d * residual) ** 2) is the objective. For a group set S:
    Eq. 5   a*_S = argmin_{0 <= a <= u} ||D_fit (r_fit - Q_fit,S a)||^2 + lambda ||a||^2
    J(S)    = ||D_dev (r_dev - Q_dev,S a*_S)||^2        (fit on probe frames, score on selector_dev)
    Eq. 6   gain(g | S) = (J(S) - J(S + g)) / c_g
u = config selection.coefficient_upper_bound: 1 (as run) uses at most the whole probe update,
never more; null drops the upper bound (a >= 0 only). The lower bound 0 is fixed: a probe is a
gradient step, so a < 0 would run a group against its own descent direction, and nearly
collinear groups would trade large opposite-sign coefficients that fit noise.

FA-JOINT-prune (config selection.prune_zero_coefficients) is FA-JOINT followed by replacing
groups that end at a* = 0; see PrunedGreedySelector. It is reported beside FA-JOINT.

Ties (config selection.tie_break): gains, or J in the enumeration, that agree to TIE_RTOL
are equal. They go to the smaller cost, then the smaller ||a*||^2 (the choice that
extrapolates its probes least, the same preference as the ridge term), then group order.
"""
from __future__ import annotations

import itertools
import json
import math
import random
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .objective import TargetStack

DEV_SUBSET = "selector_dev"
BOUND_TOL = 1e-9  # a* this close (relative) to 0 or the upper bound counts as sitting on it
TIE_RTOL = 1e-9   # values this close (relative to their scale) are equal: rounding, not data
TIE_BREAK = ("cost", "coefficient_norm", "group_order")  # must match config selection.tie_break
ENUMERATION_MAX_GROUPS = 16  # 2^K subsets: exact enumeration / maximal-set listing only up to here
RANDOM_MASK_METHODS = ("maximal_uniform", "random_order_fill")  # config selection.random_mask_method


def resolve_probe_seeds(config_seeds, requested=None) -> list[int]:
    """Probe seeds a selection run uses: config probe.seeds, or the subset given by --seeds.

    The reported selection always uses config probe.seeds[0], so a subset must contain it;
    the others (stability checks) can be left out while their probes are still running.
    """
    config_seeds = [int(s) for s in config_seeds]
    if not requested:
        return config_seeds
    requested = {int(s) for s in requested}
    unknown = sorted(requested - set(config_seeds))
    if unknown:
        raise ValueError(f"--seeds {unknown} are not in config probe.seeds {config_seeds}")
    if config_seeds[0] not in requested:
        raise ValueError(f"--seeds must include the reported probe seed {config_seeds[0]}")
    return [s for s in config_seeds if s in requested]


def coefficient_upper_bound(value) -> float:
    """Config selection.coefficient_upper_bound -> the numeric bound; null means none."""
    if value is None:
        return math.inf
    value = float(value)
    if not value > 0:
        raise ValueError("coefficient_upper_bound must be positive or null")
    return value


@dataclass
class ResponseBank:
    """Residual vectors, design matrices and weights for Eq. (5)."""

    group_ids: list[str]
    cost: np.ndarray     # (K,) trainable parameter count c_g
    r_probe: np.ndarray  # (M_p,) DFT - aligned U0 on the fit set (probe frames)
    r_dev: np.ndarray    # (M_d,) same on the selector-development subset
    Q_probe: np.ndarray  # (M_p, K) design matrix, column g = response signature q_g
    Q_dev: np.ndarray    # (M_d, K)
    d_probe: np.ndarray  # (M_p,) diagonal of D on the fit set
    d_dev: np.ndarray    # (M_d,)
    fit_set: tuple = ("probe_pool",)
    seed: int | None = None
    probe_stack: TargetStack | None = None  # row layout of r_probe, for frame resampling
    inputs_sha256: dict = field(default_factory=dict)

    @classmethod
    def load(cls, probe_dir, objective, seed: int, fit_set=("probe_pool",),
             datasets: dict | None = None, group_ids=None) -> ResponseBank:
        """fit_set: one entry of config selection.fit_sets. The *_probe arrays stack these
        subsets in order; ("probe_pool",) is the reported selection, the longer sets are
        the predeclared 100 / 150-frame sensitivity fits. datasets: {name: frames}
        (default: src.data.load_datasets). group_ids: column order (default: the order
        probes.py recorded, which is the config order)."""
        from .probes import load_records
        from .utils.runtime import file_sha256

        probe_dir = Path(probe_dir)
        fit_set = tuple(fit_set)
        names = list(fit_set) + [DEV_SUBSET]
        if datasets is None:
            from .data import load_datasets
            datasets = load_datasets(names)

        records = {r.group_id: r for r in load_records(probe_dir) if r.seed == seed}
        if group_ids is None:
            manifest = probe_dir / "manifest.json"
            group_ids = (json.loads(manifest.read_text())["groups"] if manifest.exists()
                         else sorted(records))
        missing = [g for g in group_ids if g not in records]
        if missing:
            raise FileNotFoundError(f"No probe with seed {seed} for {missing} in {probe_dir}")

        u0_arrays = np.load(probe_dir / "u0.npz")
        residual = {}
        for name in names:
            labels = TargetStack.from_labels(datasets[name])
            residual[name] = labels - TargetStack.from_arrays(u0_arrays, name)  # checks alignment
        r_fit = TargetStack.concat([residual[n] for n in fit_set])
        r_dev = residual[DEV_SUBSET]

        q_fit, q_dev = [], []
        sha = {"u0.npz": file_sha256(probe_dir / "u0.npz")}
        for g in group_ids:
            path = probe_dir / records[g].path
            sha[records[g].path] = file_sha256(path)
            arrays = np.load(path)
            fit = TargetStack.concat([TargetStack.from_arrays(arrays, n) for n in fit_set])
            dev = TargetStack.from_arrays(arrays, DEV_SUBSET)
            fit.assert_aligned(r_fit)
            dev.assert_aligned(r_dev)
            q_fit.append(fit.values)
            q_dev.append(dev.values)

        bank = cls(list(group_ids), np.array([records[g].trainable_params for g in group_ids]),
                   r_fit.values, r_dev.values, np.stack(q_fit, axis=1), np.stack(q_dev, axis=1),
                   objective.row_weights(r_fit), objective.row_weights(r_dev),
                   fit_set, int(seed), r_fit, sha)
        for name in ("r_probe", "r_dev", "Q_probe", "Q_dev", "d_probe", "d_dev"):
            if not np.isfinite(getattr(bank, name)).all():
                raise FloatingPointError(f"Non-finite {name}")
        return bank

    def resample(self, rng, objective) -> ResponseBank:
        """Bootstrap copy: fit-set FRAMES drawn with replacement (all rows of a frame move
        together); D is recomputed for the new frame mix. selector_dev is unchanged."""
        stack = self.probe_stack
        n = len(stack.source_index)
        rows_of = [np.flatnonzero(stack.frame == f) for f in range(n)]
        pick = rng.integers(0, n, size=n)
        idx = np.concatenate([rows_of[f] for f in pick])
        new = TargetStack(self.r_probe[idx],
                          np.concatenate([np.full(len(rows_of[f]), i) for i, f in enumerate(pick)]),
                          stack.row_type[idx], stack.atom[idx], stack.source_index[pick])
        return replace(self, r_probe=new.values, Q_probe=self.Q_probe[idx],
                       d_probe=objective.row_weights(new), probe_stack=new)


def _box_ridge_solve(G: np.ndarray, h: np.ndarray, upper: float = 1.0) -> np.ndarray:
    """argmin_{0 <= a <= upper} a^T G a - 2 h^T a for a small symmetric PSD G.

    Written as a bounded least-squares problem ||M a - c||^2 with M^T M = G and
    M^T c = h (eigendecomposition, so a singular G from identical columns is fine)
    and solved exactly by bounded-variable least squares. upper=math.inf keeps only
    a >= 0. A singular G (identical columns, no ridge) has many minimisers; the
    ridge term makes a* unique.
    """
    from scipy.optimize import lsq_linear

    w, V = np.linalg.eigh(G)
    keep = w > max(float(w.max(initial=0.0)), 1e-300) * 1e-12
    if not keep.any():  # every response is zero: the objective does not depend on a
        return np.zeros(len(h))
    root = np.sqrt(w[keep])
    M = (V[:, keep] * root).T
    c = (V[:, keep].T @ h) / root
    if M.shape[0] < M.shape[1]:  # rank deficient (no ridge): pad to a square system
        M = np.vstack([M, np.zeros((M.shape[1] - M.shape[0], M.shape[1]))])
        c = np.concatenate([c, np.zeros(M.shape[0] - len(c))])
    return np.clip(lsq_linear(M, c, bounds=(0.0, upper), method="bvls").x, 0.0, upper)


class JointResidualFitter:
    """Eq. (5) on the fit set, then J(S) on the selector-development subset.

    Both are quadratic in a, so the (M x K) arrays are reduced once to K x K Gram
    matrices; every fit and score afterwards costs a few microseconds.
    upper_bound: config selection.coefficient_upper_bound (None = no upper bound).
    """

    def __init__(self, bank: ResponseBank, ridge_lambda: float, mode: str = "relative",
                 upper_bound: float | None = 1.0):
        self.upper = coefficient_upper_bound(upper_bound)
        A = bank.d_probe[:, None] * bank.Q_probe
        b = bank.d_probe * bank.r_probe
        self.G, self.h = A.T @ A, A.T @ b
        if mode == "relative":  # lambda = ridge_lambda * mean_g ||D q_g||^2 (config selection)
            self.lam = float(ridge_lambda) * float(np.mean(np.diag(self.G)))
        elif mode == "absolute":
            self.lam = float(ridge_lambda)
        else:
            raise ValueError("ridge_lambda_mode must be relative or absolute")
        Ad = bank.d_dev[:, None] * bank.Q_dev
        bd = bank.d_dev * bank.r_dev
        self.Gd, self.hd, self.J_empty = Ad.T @ Ad, Ad.T @ bd, float(bd @ bd)
        self.group_ids = list(bank.group_ids)
        self._cache: dict[frozenset, tuple[np.ndarray, float]] = {}

    def _solve(self, S) -> tuple[np.ndarray, float]:
        key = frozenset(int(g) for g in S)
        if key not in self._cache:
            idx = sorted(key)
            if not idx:
                self._cache[key] = (np.zeros(0), self.J_empty)
            else:
                G = self.G[np.ix_(idx, idx)] + self.lam * np.eye(len(idx))
                a = _box_ridge_solve(G, self.h[idx], self.upper)
                J = self.J_empty - 2 * self.hd[idx] @ a + a @ self.Gd[np.ix_(idx, idx)] @ a
                self._cache[key] = (a, max(float(J), 0.0))
        return self._cache[key]

    def fit(self, S) -> np.ndarray:
        """a*_S, ordered like sorted(S)."""
        return self._solve(S)[0]

    def score(self, S) -> float:
        """J(S); J(empty) is the unadapted U0 objective on selector_dev."""
        return self._solve(S)[1]

    def coefficients(self, S) -> dict[str, float]:
        idx = sorted(int(g) for g in S)
        return {self.group_ids[g]: float(a) for g, a in zip(idx, self.fit(S))}

    def coef_norm(self, S) -> float:
        """||a*_S||^2: how far, in total, the fit extrapolates the probes (tie-break)."""
        a = self.fit(S)
        return float(a @ a)

    @property
    def upper_bound(self) -> float | None:
        """The bound as written in config and JSON (None = no upper bound)."""
        return None if math.isinf(self.upper) else self.upper


@dataclass
class SelectionResult:
    method: str
    group_ids: list[str]  # the selected groups, in config order
    mask: list[int]       # adapter mask over all K groups (1 = selected)
    total_params: int
    budget: int
    coefficients: dict    # a*_S of the selected set (reporting; final training starts fresh)
    J_selector_dev: float | None  # J(S) of the selected set
    J_empty: float | None         # J of U0
    fit_set: list
    probe_seed: int | None
    log: list[dict]
    inputs_sha256: dict
    coefficient_upper_bound: float | None = 1.0  # Eq. 5 bound (None = none); older files: 1

    def to_json(self, path) -> None:
        # refuse to overwrite; final training reads this file
        with Path(path).open("x") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    @classmethod
    def from_json(cls, path) -> SelectionResult:
        return cls(**json.loads(Path(path).read_text()))


def feasible(S, g: int, cost: np.ndarray, budget: int) -> bool:
    return g not in S and int(cost[list(S)].sum()) + int(cost[g]) <= budget


def _rank_key(value: float, g: int, cost: np.ndarray):
    # Force-Gradient ranking: larger score first; ties: smaller cost, then group order
    return (-value, int(cost[g]), g)


def _pick_best(candidates, value: dict, tie_key, scale: float):
    """(best, tied): the largest value; values within TIE_RTOL * scale of it are ties,
    resolved by the smallest tie_key (config selection.tie_break)."""
    top = max(value[c] for c in candidates)
    tied = [c for c in candidates if value[c] >= top - TIE_RTOL * scale]
    return (tied[0] if len(tied) == 1 else min(tied, key=tie_key)), tied


def _gain_scale(fitter: JointResidualFitter, cost: np.ndarray) -> float:
    return fitter.J_empty / float(np.min(cost))  # the size of a gain, for TIE_RTOL


def _result(method, bank, S, budget, log, fitter=None) -> SelectionResult:
    idx = sorted(int(g) for g in S)
    return SelectionResult(
        method=method, group_ids=[bank.group_ids[g] for g in idx],
        mask=[int(g in idx) for g in range(len(bank.group_ids))],
        total_params=int(bank.cost[idx].sum()), budget=int(budget),
        coefficients=fitter.coefficients(idx) if fitter else {},
        J_selector_dev=fitter.score(idx) if fitter else None,
        J_empty=fitter.J_empty if fitter else None,
        fit_set=list(bank.fit_set), probe_seed=bank.seed, log=log,
        inputs_sha256=dict(bank.inputs_sha256),
        coefficient_upper_bound=fitter.upper_bound if fitter else None)


class Selector(ABC):
    name: str

    @abstractmethod
    def select(self, bank: ResponseBank, budget: int) -> SelectionResult: ...


class GreedyForwardSelector(Selector):
    """FA-JOINT: greedy forward selection with cost-normalized marginal gain (Eq. 6)."""

    name = "FA-JOINT"

    def __init__(self, fitter: JointResidualFitter, stop_policy: str = "fill_budget"):
        if stop_policy not in ("fill_budget", "positive_gain"):
            raise ValueError("stop_policy must be fill_budget or positive_gain")
        self.fitter, self.stop_policy = fitter, stop_policy

    def _grow(self, bank, budget, S, log, banned=frozenset()):
        """Greedy steps from S until nothing fits (or no positive gain); never adds banned."""
        J_cur, scale = self.fitter.score(S), _gain_scale(self.fitter, bank.cost)
        while True:
            candidates = [g for g in range(len(bank.group_ids))
                          if g not in banned and feasible(S, g, bank.cost, budget)]
            if not candidates:
                return S
            J = {g: self.fitter.score(S | {g}) for g in candidates}  # refits a* for each set
            gain = {g: (J_cur - J[g]) / bank.cost[g] for g in candidates}
            best, tied = _pick_best(candidates, gain, scale=scale, tie_key=lambda g: (
                int(bank.cost[g]), self.fitter.coef_norm(S | {g}), g))
            entry = {"iteration": 1 + sum("iteration" in e for e in log), "J_before": J_cur,
                     "candidates": [{"group": bank.group_ids[g], "J": J[g], "gain": gain[g],
                                     "a_sq_norm": self.fitter.coef_norm(S | {g})}
                                    for g in candidates]}
            if len(tied) > 1:
                entry["tied"] = [bank.group_ids[g] for g in tied]
            if self.stop_policy == "positive_gain" and gain[best] <= 0:
                log.append({**entry, "stopped": "no positive gain"})
                return S
            S, J_cur = S | {best}, J[best]
            log.append({**entry, "chosen": bank.group_ids[best],
                        "coefficients": self.fitter.coefficients(S), "J_after": J_cur})

    def select(self, bank, budget):
        log = []
        S = self._grow(bank, budget, frozenset(), log)
        return _result(self.name, bank, S, budget, log, self.fitter)


class PrunedGreedySelector(GreedyForwardSelector):
    """FA-JOINT-prune: FA-JOINT, then replace groups whose a* = 0 (config prune_zero_coefficients).

    Greedy selection never removes a group, so one chosen early can end at a* = 0 once later
    groups cover its direction: it adds nothing (J is identical without it) but spends budget.
    Such groups are dropped and never re-added, the freed budget is refilled by the same
    greedy steps, and this repeats until no a* = 0 is left.

    The new set is kept only if it LOWERS J(selector_dev); otherwise FA-JOINT's set stands.
    Two cases revert: the refill raised J (under fill_budget it adds the best candidate even
    at a negative gain), or nothing better could be refilled, e.g. the freed budget fits
    only dropped or already chosen groups. Dropping alone never changes J, so keeping such a
    set would leave budget unused for nothing; FA-JOINT's set is inclusion-maximal like
    every other method's. Reported next to FA-JOINT, which is unchanged; FA-Independent (the
    no-interaction control) is never pruned.
    """

    name = "FA-JOINT-prune"

    def select(self, bank, budget):
        log = []
        first = S = self._grow(bank, budget, frozenset(), log)
        banned = frozenset()
        while True:
            zeros = frozenset(g for g, a in zip(sorted(S), self.fitter.fit(S)) if a <= BOUND_TOL)
            if not zeros:
                break
            S, banned = S - zeros, banned | zeros
            log.append({"pruned": [bank.group_ids[g] for g in sorted(zeros)],
                        "J_after": self.fitter.score(S)})  # unchanged: those a* were 0
            S = self._grow(bank, budget, S, log, banned)
        if S == first:
            return _result(self.name, bank, S, budget, log, self.fitter)
        J_first, J_new, tol = self.fitter.score(first), self.fitter.score(S), TIE_RTOL * self.fitter.J_empty
        unused = int(budget - bank.cost[sorted(S)].sum())
        if J_new < J_first - tol:
            log.append({"kept": "J lowered", "J_before": J_first, "J_after": J_new,
                        "unused_budget": unused})
        else:
            log.append({"reverted": "refill raised J" if J_new > J_first + tol else "J not lowered",
                        "J_refilled": J_new, "J_kept": J_first, "unused_budget_if_kept": unused,
                        "refilled_groups": [bank.group_ids[g] for g in sorted(S)]})
            S = first
        return _result(self.name, bank, S, budget, log, self.fitter)


class IndependentSelector(Selector):
    """FA-Independent: singleton probe ranking, no complementarity.

    gain_g = (J(empty) - J({g})) / c_g, each a fitted with g alone; groups are added
    in that order, never refit against each other. A group that no longer fits the
    budget is skipped (infeasible_policy "skip") or ends the selection ("stop").
    """

    name = "FA-Independent"

    def __init__(self, fitter: JointResidualFitter, stop_policy: str = "fill_budget",
                 infeasible_policy: str = "skip"):
        if stop_policy not in ("fill_budget", "positive_gain"):
            raise ValueError("stop_policy must be fill_budget or positive_gain")
        if infeasible_policy not in ("skip", "stop"):
            raise ValueError("infeasible_policy must be skip or stop")
        self.fitter, self.stop_policy, self.infeasible_policy = fitter, stop_policy, infeasible_policy

    def select(self, bank, budget):
        K, J0 = len(bank.group_ids), self.fitter.score(())
        J = {g: self.fitter.score({g}) for g in range(K)}
        gain = {g: (J0 - J[g]) / bank.cost[g] for g in range(K)}
        scale, left, order, ties = _gain_scale(self.fitter, bank.cost), list(range(K)), [], {}
        while left:  # rank by gain; ties as in FA-JOINT, with a* of the group alone
            g, tied = _pick_best(left, gain, scale=scale, tie_key=lambda c: (
                int(bank.cost[c]), self.fitter.coef_norm({c}), c))
            order.append(g)
            left.remove(g)
            if len(tied) > 1:
                ties[g] = [bank.group_ids[t] for t in tied]
        S, log = frozenset(), []
        for rank, g in enumerate(order, start=1):
            entry = {"rank": rank, "group": bank.group_ids[g], "J_single": J[g],
                     "a_single": float(self.fitter.fit({g})[0]), "gain": gain[g],
                     "cost": int(bank.cost[g])}
            if g in ties:
                entry["tied"] = ties[g]
            if self.stop_policy == "positive_gain" and gain[g] <= 0:
                log.append({**entry, "decision": "stop: no positive gain"})
                break
            if feasible(S, g, bank.cost, budget):
                S = S | {g}
                log.append({**entry, "decision": "added"})
            elif self.infeasible_policy == "skip":
                log.append({**entry, "decision": "skipped: over budget"})
            else:
                log.append({**entry, "decision": "stop: over budget"})
                break
        return _result(self.name, bank, S, budget, log, self.fitter)


class GradientRankSelector(Selector):
    """Force-Gradient: rank by scores from probes.ForceGradientScorer, fill the budget."""

    name = "Force-Gradient"

    def __init__(self, scores: dict[str, float], fitter: JointResidualFitter | None = None):
        self.scores, self.fitter = dict(scores), fitter

    def select(self, bank, budget):
        order = sorted(range(len(bank.group_ids)),
                       key=lambda g: _rank_key(self.scores[bank.group_ids[g]], g, bank.cost))
        S, log = frozenset(), []
        for rank, g in enumerate(order, start=1):
            added = feasible(S, g, bank.cost, budget)
            S = S | {g} if added else S
            log.append({"rank": rank, "group": bank.group_ids[g],
                        "score": self.scores[bank.group_ids[g]],
                        "decision": "added" if added else "skipped: over budget"})
        return _result(self.name, bank, S, budget, log, self.fitter)


def maximal_feasible_sets(cost: np.ndarray, budget: int) -> list[tuple[int, ...]]:
    """Every inclusion-maximal group set within the budget (no further group fits).

    Order: subset size, then itertools.combinations over the fixed group order; the
    Random LoRA suite indexed its candidate population this way. Lists all 2^K subsets, so
    it refuses K > ENUMERATION_MAX_GROUPS.
    """
    cost, K, out = np.asarray(cost), len(cost), []
    if K > ENUMERATION_MAX_GROUPS:
        raise ValueError(f"{K} groups: too many to list every subset (max {ENUMERATION_MAX_GROUPS})")
    for size in range(1, K + 1):
        for combo in itertools.combinations(range(K), size):
            total = int(cost[list(combo)].sum())
            if total <= budget and not any(g not in combo and total + cost[g] <= budget
                                           for g in range(K)):
                out.append(combo)
    return out


class RandomMaskSampler(Selector):
    """Random: predeclared feasible masks, one per training run."""

    name = "Random"

    @staticmethod
    def predeclare(group_ids, cost, budget, seed, n_masks, path=None,
                   method: str = "maximal_uniform") -> dict:
        """n_masks distinct inclusion-maximal masks (config selection.random_mask_method).

        maximal_uniform: random.Random(seed).sample from maximal_feasible_sets, uniform over
          the maximal sets; reproduces RandomLoRA/full_2250_five_masks/mask_manifest.json
          (seed 20261202, 5 masks). Needs K <= ENUMERATION_MAX_GROUPS.
        random_order_fill: for many groups. Each mask visits the groups in a
          random.Random(seed) order and adds every group that still fits, which ends in a
          maximal set; repeats are redrawn. Not uniform over maximal sets (a set reachable
          by more orders is likelier).
        Must run BEFORE any probe response is inspected; refuses to overwrite.
        """
        if method not in RANDOM_MASK_METHODS:
            raise ValueError(f"random_mask_method must be one of {RANDOM_MASK_METHODS}")
        cost = np.asarray(cost)
        if method == "maximal_uniform":
            population = maximal_feasible_sets(cost, budget)
            picks = random.Random(seed).sample(range(len(population)), n_masks)
            masks = [(k, population[k]) for k in picks]
            algorithm = ("Python random.Random(seed).sample of indices without replacement "
                         "from enumerated inclusion-maximal feasible subsets")
            ordering = "fixed group order, then subset size, then itertools.combinations order"
            count = len(population)
        else:
            rng, masks, seen = random.Random(seed), [], set()
            for _ in range(1000 * n_masks):
                if len(masks) == n_masks:
                    break
                chosen, used = [], 0
                for g in rng.sample(range(len(cost)), len(cost)):
                    if used + int(cost[g]) <= budget:
                        chosen.append(g)
                        used += int(cost[g])
                combo = tuple(sorted(chosen))
                if combo not in seen:
                    seen.add(combo)
                    masks.append((None, combo))
            if len(masks) < n_masks:
                raise ValueError(f"found only {len(masks)} distinct maximal masks")
            algorithm = ("Python random.Random(seed): per mask, visit the groups in random order "
                         "and add each one that still fits (inclusion-maximal); repeats redrawn")
            ordering, count = None, None
        manifest = {
            "mask_sampling_seed": seed,
            "method": method,
            "algorithm": algorithm,
            "ordering": ordering,
            "group_costs": {g: int(c) for g, c in zip(group_ids, cost)},
            "budget": int(budget),
            "candidate_count": count,
            "runs": [{"name": f"random_{i + 1:02d}", "candidate_index": k,
                      "groups": [group_ids[g] for g in combo],
                      "trainable_parameters": int(cost[list(combo)].sum())}
                     for i, (k, combo) in enumerate(masks)],
        }
        if path is not None:
            with Path(path).open("x") as f:
                json.dump(manifest, f, indent=2)
        return manifest

    @staticmethod
    def verify(manifest: dict, group_ids, cost, budget) -> None:
        """Refuse a mask manifest that predeclare() does not reproduce exactly. Manifests
        without a "method" key (the 6-group Random LoRA suite) are maximal_uniform."""
        again = RandomMaskSampler.predeclare(group_ids, cost, budget,
                                             manifest["mask_sampling_seed"], len(manifest["runs"]),
                                             method=manifest.get("method", "maximal_uniform"))
        for key in ("group_costs", "budget", "candidate_count", "runs"):
            mine = again[key]
            theirs = manifest[key] if key != "runs" else [
                {k: run[k] for k in ("name", "candidate_index", "groups", "trainable_parameters")}
                for run in manifest["runs"]]
            if mine != theirs:
                raise ValueError(f"Random mask manifest differs from predeclare() in {key}")

    def __init__(self, manifest: dict, repeat: int, fitter: JointResidualFitter | None = None):
        self.run, self.fitter = manifest["runs"][repeat], fitter
        self.name = f"Random_{repeat + 1:02d}"

    def select(self, bank, budget):
        S = frozenset(bank.group_ids.index(g) for g in self.run["groups"])
        if int(bank.cost[list(S)].sum()) > budget:
            raise ValueError(f"{self.run['name']} exceeds the budget")
        return _result(self.name, bank, S, budget, [dict(self.run)], self.fitter)


class ExactEnumerator:
    """Diagnostic only: J(S) for every feasible subset; K <= ENUMERATION_MAX_GROUPS."""

    def run(self, fitter: JointResidualFitter, bank: ResponseBank, budget: int,
            results: dict[str, SelectionResult]) -> dict:
        K, cost = len(bank.group_ids), bank.cost
        if K > ENUMERATION_MAX_GROUPS:
            raise ValueError(f"{K} groups: too many to enumerate (max {ENUMERATION_MAX_GROUPS})")
        maximal = set(maximal_feasible_sets(cost, budget))
        rows = []  # (combo, row); combos come in group order, the last tie-break
        for size in range(K + 1):
            for combo in itertools.combinations(range(K), size):
                if int(cost[list(combo)].sum()) <= budget:
                    rows.append((combo, {"groups": [bank.group_ids[g] for g in combo],
                                         "params": int(cost[list(combo)].sum()),
                                         "J": fitter.score(combo), "maximal": combo in maximal,
                                         "coefficients": fitter.coefficients(combo),
                                         "a_sq_norm": fitter.coef_norm(combo)}))
        # J within TIE_RTOL * J(empty) of a level's first value is a tie: fewer parameters,
        # then smaller ||a*||^2, then group order (config selection.tie_break)
        tol = TIE_RTOL * fitter.J_empty
        rows.sort(key=lambda cr: cr[1]["J"])
        level, start, levels = -1, None, []
        for _, row in rows:
            if start is None or row["J"] > start + tol:
                level, start = level + 1, row["J"]
            levels.append(level)
        order = sorted(range(len(rows)), key=lambda i: (
            levels[i], rows[i][1]["params"], rows[i][1]["a_sq_norm"], rows[i][0]))
        table = [rows[i][1] for i in order]
        best = table[0]
        best_max = next(t for t in table if t["maximal"])
        methods = {}
        for name, res in results.items():
            J = fitter.score([bank.group_ids.index(g) for g in res.group_ids])
            methods[name] = {
                "groups": res.group_ids, "J": J,
                "rank_all": 1 + sum(t["J"] < J - tol for t in table),
                "rank_maximal": 1 + sum(t["J"] < J - tol for t in table if t["maximal"]),
                "regret": J - best["J"], "regret_maximal": J - best_max["J"]}
        return {"budget": int(budget), "J_empty": fitter.J_empty,
                "coefficient_upper_bound": fitter.upper_bound, "n_feasible": len(table),
                "n_maximal": len(maximal), "best": best, "best_maximal": best_max,
                "methods": methods, "table": table}


def run_fa_selectors(bank, sel_cfg, budget) -> tuple[JointResidualFitter, dict[str, SelectionResult]]:
    """sel_cfg: config selection; a missing coefficient_upper_bound means 1 (as run) and a
    missing prune_zero_coefficients means FA-JOINT-prune is not run."""
    fitter = JointResidualFitter(bank, sel_cfg["ridge_lambda"], sel_cfg.get("ridge_lambda_mode", "relative"),
                                 sel_cfg.get("coefficient_upper_bound", 1.0))
    results = {"FA-JOINT": GreedyForwardSelector(fitter, sel_cfg["stop_policy"]).select(bank, budget)}
    if sel_cfg.get("prune_zero_coefficients", False):
        results["FA-JOINT-prune"] = PrunedGreedySelector(fitter, sel_cfg["stop_policy"]).select(bank, budget)
    results["FA-Independent"] = IndependentSelector(
        fitter, sel_cfg["stop_policy"], sel_cfg.get("infeasible_policy", "skip")).select(bank, budget)
    return fitter, results


def bootstrap(bank: ResponseBank, objective, sel_cfg, budget, n: int, seed: int) -> dict:
    """How often each group set is chosen when the fit-set frames are resampled."""
    rng = np.random.default_rng(seed)
    counts: dict[str, Counter] = {}
    for _ in range(n):
        _, results = run_fa_selectors(bank.resample(rng, objective), sel_cfg, budget)
        for name, res in results.items():
            counts.setdefault(name, Counter())[tuple(res.group_ids)] += 1
    return {"resamples": n, "seed": seed, "unit": "fit-set frame", "fit_set": list(bank.fit_set),
            "selections": {name: [{"groups": list(k), "count": c, "fraction": c / n}
                                  for k, c in counter.most_common()]
                           for name, counter in counts.items()}}


def bound_hits(coefficients: dict, upper: float | None = 1.0) -> dict:
    """How many a* sit on 0 or on the upper bound (None = no upper bound)."""
    a = list(coefficients.values())
    at_upper = 0 if upper is None else sum(x >= upper * (1 - BOUND_TOL) for x in a)
    return {"at_0": sum(x <= BOUND_TOL for x in a), "at_upper": at_upper, "upper": upper,
            "n": len(a), "max_a": max(a, default=None)}


def main(argv=None) -> None:
    import argparse

    import yaml

    from .data import REPO_ROOT, load_datasets
    from .objective import objective_from_config

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/adapter_selection.yaml")
    parser.add_argument("--probes", type=Path, required=True, help="probes.py output directory")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--gradient-scores", type=Path, help="force_gradient.json from probes.py")
    parser.add_argument("--random-manifest", type=Path, help="predeclared Random LoRA masks")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="probe seeds to use (default: probe.seeds); must include probe.seeds[0], "
                             "e.g. --seeds 41 before the seed-42 probes exist")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    sel = cfg["selection"]
    budget = int(sel["parameter_budget"])
    config_seeds = [int(s) for s in cfg["probe"]["seeds"]]
    seeds = resolve_probe_seeds(config_seeds, args.seeds)
    fit_sets = [tuple(f) for f in sel["fit_sets"]]
    groups = list(cfg["adapters"]["groups"])
    enumerable = len(groups) <= ENUMERATION_MAX_GROUPS  # else no enumeration.json, no ranks
    mask_method = sel.get("random_mask_method", "maximal_uniform")
    if tuple(sel.get("tie_break", TIE_BREAK)) != TIE_BREAK:
        raise ValueError(f"selection.tie_break must be {list(TIE_BREAK)} (implemented order)")
    coefficient_upper_bound(sel.get("coefficient_upper_bound", 1.0))
    bound_variants = list(sel.get("coefficient_upper_bound_sensitivity") or [])
    for ub in bound_variants:
        coefficient_upper_bound(ub)
    objective, _ = objective_from_config(cfg["objective"])
    datasets = load_datasets(sorted({n for f in fit_sets for n in f} | {DEV_SUBSET}))

    out = args.out
    if out.exists():
        raise FileExistsError(f"{out} exists; selections are never overwritten")

    banks = {}

    def bank_for(seed, fs):
        if (seed, fs) not in banks:
            banks[seed, fs] = ResponseBank.load(args.probes, objective, seed, fs, datasets, groups)
        return banks[seed, fs]

    manifest = None
    if args.random_manifest:
        manifest = json.loads(args.random_manifest.read_text())
        if manifest["mask_sampling_seed"] != sel["random_mask_seed"] or \
                len(manifest["runs"]) != sel["n_random_masks"] or \
                manifest.get("method", "maximal_uniform") != mask_method:
            raise ValueError("Random mask manifest does not match the config")

    def add_random(results, fitter, bank):
        if manifest is None:
            return
        for i in range(len(manifest["runs"])):
            sampler = RandomMaskSampler(manifest, i, fitter)
            results[sampler.name] = sampler.select(bank, budget)

    # --- the reported selections: probe seed seeds[0], fit set fit_sets[0] -------------
    bank = bank_for(seeds[0], fit_sets[0])
    if manifest:
        RandomMaskSampler.verify(manifest, groups, bank.cost, budget)
    out.mkdir(parents=True)
    fitter, results = run_fa_selectors(bank, sel, budget)
    if args.gradient_scores:
        payload = json.loads(args.gradient_scores.read_text())
        scores = {g: v["score"] for g, v in payload["scores"].items()}
        results["Force-Gradient"] = GradientRankSelector(scores, fitter).select(bank, budget)
    add_random(results, fitter, bank)
    for name, res in results.items():
        res.to_json(out / f"{name}.json")
    enumeration = ExactEnumerator().run(fitter, bank, budget, results) if enumerable else None
    if enumeration:
        (out / "enumeration.json").write_text(json.dumps(enumeration, indent=2) + "\n")

    # --- reported only: fit-set size, probe seed, bootstrap -----------------------------
    sensitivity = {}
    variants = [(f"fit_{sum(len(datasets[n]) for n in fs)}_frames", seeds[0], fs) for fs in fit_sets[1:]]
    variants += [(f"probe_seed_{s}", s, fit_sets[0]) for s in seeds[1:]]
    for label, seed, fs in variants:
        (out / "sensitivity" / label).mkdir(parents=True)
        _, alt = run_fa_selectors(bank_for(seed, fs), sel, budget)
        for name, res in alt.items():
            res.to_json(out / "sensitivity" / label / f"{name}.json")
        sensitivity[label] = {name: res.group_ids for name, res in alt.items()}
    boot = bootstrap(bank, objective, sel, budget, int(sel["bootstrap_resamples"]),
                     int(sel["bootstrap_seed"]))
    (out / "bootstrap.json").write_text(json.dumps(boot, indent=2) + "\n")

    # --- reported only: predeclared Eq. 5 upper bounds (never replace the selection) ----
    def singleton_a(res):
        return {row["group"]: row["a_single"] for row in res.log}

    bound_sensitivity = {}
    for ub in bound_variants:
        label = "upper_bound_" + ("none" if ub is None else f"{float(ub):g}")
        alt_cfg = {**sel, "coefficient_upper_bound": ub}
        entry = {"upper_bound": ub}
        for seed in seeds:
            sub = label if seed == seeds[0] else f"{label}_probe_seed_{seed}"
            (out / "sensitivity" / sub).mkdir(parents=True)
            alt_bank = bank_for(seed, fit_sets[0])
            alt_fitter, alt = run_fa_selectors(alt_bank, alt_cfg, budget)
            for name, res in alt.items():
                res.to_json(out / "sensitivity" / sub / f"{name}.json")
            picks = {name: res.group_ids for name, res in alt.items()}
            if seed != seeds[0]:  # stability check: a noise-driven a* moves with the seed
                entry[f"probe_seed_{seed}"] = {**picks, "singleton_a": singleton_a(alt["FA-Independent"])}
                continue
            add_random(alt, alt_fitter, alt_bank)
            entry.update(picks)
            entry.update({
                "singleton_a": singleton_a(alt["FA-Independent"]),
                "J_selector_dev": {name: res.J_selector_dev for name, res in alt.items()},
                "bound_hits": {name: bound_hits(res.coefficients, alt_fitter.upper_bound)
                               for name, res in alt.items() if name.startswith("FA-")}})
            if enumerable:
                alt_enum = ExactEnumerator().run(alt_fitter, alt_bank, budget, alt)
                (out / "sensitivity" / sub / "enumeration.json").write_text(json.dumps(alt_enum, indent=2) + "\n")
                entry["rank_maximal"] = {name: m["rank_maximal"] for name, m in alt_enum["methods"].items()}
                entry["best_maximal"] = alt_enum["best_maximal"]["groups"]
        bound_sensitivity[label] = entry

    singles = singleton_a(results["FA-Independent"])
    summary = {
        "budget": budget, "probe_seed": seeds[0], "fit_set": list(fit_sets[0]),
        "probe_seeds_used": seeds,
        "probe_seeds_skipped": [s for s in config_seeds if s not in seeds],  # stability not checked
        "n_groups": len(groups), "enumerated": enumerable,
        "J_empty": fitter.J_empty, "ridge_lambda_effective": fitter.lam,
        "coefficient_upper_bound": fitter.upper_bound,
        "methods": {name: {"groups": res.group_ids, "params": res.total_params,
                           "J_selector_dev": res.J_selector_dev,
                           "rank_maximal": enumeration["methods"][name]["rank_maximal"] if enumeration else None,
                           "bound_hits": bound_hits(res.coefficients, fitter.upper_bound)}
                    for name, res in results.items()},
        "singleton_bound_hits": bound_hits(singles, fitter.upper_bound),
        "best_maximal": enumeration["best_maximal"] if enumeration else None,
        "sensitivity": sensitivity,
        "upper_bound_sensitivity": bound_sensitivity,
        "bootstrap_fraction_of_reported": {
            name: next((s["fraction"] for s in boot["selections"][name]
                        if s["groups"] == results[name].group_ids), 0.0)
            for name in boot["selections"]},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
