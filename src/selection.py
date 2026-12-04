"""FA-JOINT adapter selection and its controls (IDL §4.2, Table 2). CPU only.

Inputs: the probe directory written by probes.py (u0.npz, <group>_seed<seed>/response.npz
and record.json), the DFT labels of the same frames (src.data) and the shared objective.
No model is loaded. Never reads checkpoint-validation or test labels. The probes must have
been run under --config's protocol (manifest.json protocol_sha256; check_probe_protocol),
and every probe the run needs is loaded before anything is written to --out.

    python -m src.selection --probes runs/probes --out runs/selection
        [--gradient-scores runs/probes/force_gradient.json]
        [--random-manifest <masks>/mask_manifest.json [more manifests]]
        [--seeds 41] [--config configs/adapter_selection.yaml]   (default: src.data.DEFAULT_CONFIG,
        [--workers 8] [--enumeration auto | all | reported | none]  thirty groups, a <= 10)
        [--stop-random-manifest <masks at FA-JOINT-stop's parameter count>/mask_manifest.json]

Diagnostic enumeration (enumeration.json): up to ENUMERATION_MAX_GROUPS groups, J(S) of every
feasible subset (ExactEnumerator, seconds). Beyond (the 30-group config), J(S) of every
inclusion-maximal feasible set, streamed over --workers processes (MaximalEnumerator;
75,988,930 sets, several CPU-hours and 0.7 GB per enumeration). --enumeration all: the
reported selection and each upper-bound sensitivity fit; reported: the reported selection
only; none: skipped; auto (default): all up to ENUMERATION_MAX_GROUPS groups, reported beyond.

Random masks (--random-manifest, one or more): RandomMaskSampler.predeclare manifests (six
groups) or src.random_masks ones (any number of groups; maximal_uniform Random_0k or
random_order_fill RandomFill_0k). Each must reproduce exactly from the config seed and count
and the probes' group costs; its masks are scored and ranked like the selectors' sets.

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

FA-JOINT-stop (config selection.report_stop_variant; post hoc, not in IDL) is FA-JOINT that
stops at the first step without a positive gain, so it may use fewer parameters than the
budget; see StoppingGreedySelector. Its own parameter count b* is then a second budget:
FA-Independent, Force-Gradient and the --stop-random-manifest masks (drawn at b* with
src.random_masks --budget) are run at b*, and every inclusion-maximal set at b* is scored
(budget_matched/). The comparison at the configured budget is unchanged. docs/FA_JOINT_STOP.md.

Ties (config selection.tie_break): gains, or J in the enumeration, that agree to TIE_RTOL
are equal. They go to the smaller cost, then the smaller ||a*||^2 (the choice that
extrapolates its probes least, the same preference as the ridge term), then group order.
For the same reason stop_policy positive_gain counts a gain within TIE_RTOL of 0 as no gain:
a group whose a* is 0 changes J only by rounding (seen: +2.6e-20) and must not be added.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .objective import TargetStack
from .random_masks import cost_classes, maximal_types, protocol_sha256

DEV_SUBSET = "selector_dev"
BOUND_TOL = 1e-9  # a* this close (relative) to 0 or the upper bound counts as sitting on it
TIE_RTOL = 1e-9   # values this close (relative to their scale) are equal: rounding, not data
TIE_BREAK = ("cost", "coefficient_norm", "group_order")  # must match config selection.tie_break
ENUMERATION_MAX_GROUPS = 16  # 2^K subsets: exact enumeration / maximal-set listing only up to here
ENUMERATION_MODES = ("auto", "all", "reported", "none")  # src.selection --enumeration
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


def resolve_enumeration(mode: str, n_groups: int) -> str:
    """--enumeration -> all | reported | none. auto: all while the exact enumeration is cheap
    (n_groups <= ENUMERATION_MAX_GROUPS, seconds); beyond, reported only, since each
    maximal-set enumeration of thirty groups takes CPU-hours."""
    if mode not in ENUMERATION_MODES:
        raise ValueError(f"--enumeration must be one of {ENUMERATION_MODES}")
    if mode != "auto":
        return mode
    return "all" if n_groups <= ENUMERATION_MAX_GROUPS else "reported"


def coefficient_upper_bound(value) -> float:
    """Config selection.coefficient_upper_bound -> the numeric bound; null means none."""
    if value is None:
        return math.inf
    value = float(value)
    if not value > 0:
        raise ValueError("coefficient_upper_bound must be positive or null")
    return value


def check_selection_config(sel: dict) -> list:
    """Refuse a config selection section that src.selection would not run as written (the
    tests apply this to every configs/adapter_selection*.yaml). Returns the upper-bound
    sensitivity values (selection.coefficient_upper_bound_sensitivity)."""
    if sel.get("random_mask_method", "maximal_uniform") not in RANDOM_MASK_METHODS:
        raise ValueError(f"selection.random_mask_method must be one of {RANDOM_MASK_METHODS}")
    if tuple(sel.get("tie_break", TIE_BREAK)) != TIE_BREAK:
        raise ValueError(f"selection.tie_break must be {list(TIE_BREAK)} (implemented order)")
    coefficient_upper_bound(sel.get("coefficient_upper_bound", 1.0))
    if not isinstance(sel.get("report_stop_variant", False), bool):
        raise ValueError("selection.report_stop_variant must be true or false")
    bound_variants = list(sel.get("coefficient_upper_bound_sensitivity") or [])
    for ub in bound_variants:
        coefficient_upper_bound(ub)
    return bound_variants


def check_probe_protocol(probe_dir, cfg: dict) -> str:
    """Refuse probes run under another protocol than cfg: src.probes hashes the data, model,
    objective, adapters and probe sections into <probe_dir>/manifest.json (e.g. 50-update
    probes read with a 1000-update config). The selection section is not part of it. Returns
    the protocol hash."""
    path = Path(probe_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: not a src.probes output directory")
    manifest = json.loads(path.read_text())
    expected = protocol_sha256(cfg)
    if manifest.get("protocol_sha256") != expected:
        ran = manifest.get("probe", {})
        diff = [f"probe.{k}: probes {ran.get(k)!r}, config {cfg['probe'].get(k)!r}"
                for k in sorted(set(ran) | set(cfg["probe"])) if ran.get(k) != cfg["probe"].get(k)]
        if manifest.get("groups") != list(cfg["adapters"]["groups"]):
            diff.append("adapter groups")
        raise ValueError(f"{probe_dir} was probed under another protocol than this config ("
                         + ("; ".join(diff) or "data / model / objective / adapters sections") + ")")
    return expected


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


def _fit_and_score(G, h, Gd, hd, J_empty, lam, upper, idx: list[int]) -> tuple[np.ndarray, float]:
    """a*_S (Eq. 5 on the fit set) and J(S) (selector_dev) for the sorted group indices idx.
    The one implementation of both: JointResidualFitter and the MaximalEnumerator workers."""
    if not idx:
        return np.zeros(0), J_empty
    a = _box_ridge_solve(G[np.ix_(idx, idx)] + lam * np.eye(len(idx)), h[idx], upper)
    J = J_empty - 2 * hd[idx] @ a + a @ Gd[np.ix_(idx, idx)] @ a
    return a, max(float(J), 0.0)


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

    @property
    def kernel(self) -> tuple:
        """The arguments of _fit_and_score before idx: all a fit or a score needs."""
        return self.G, self.h, self.Gd, self.hd, self.J_empty, self.lam, self.upper

    def _solve(self, S) -> tuple[np.ndarray, float]:
        key = frozenset(int(g) for g in S)
        if key not in self._cache:
            self._cache[key] = _fit_and_score(*self.kernel, sorted(key))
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
            if self.stop_policy == "positive_gain" and gain[best] <= TIE_RTOL * scale:
                log.append({**entry, "stopped": "no positive gain (within TIE_RTOL of 0)"})
                return S
            S, J_cur = S | {best}, J[best]
            log.append({**entry, "chosen": bank.group_ids[best],
                        "coefficients": self.fitter.coefficients(S), "J_after": J_cur})

    def select(self, bank, budget):
        log = []
        S = self._grow(bank, budget, frozenset(), log)
        return _result(self.name, bank, S, budget, log, self.fitter)


class StoppingGreedySelector(GreedyForwardSelector):
    """FA-JOINT-stop (config selection.report_stop_variant): FA-JOINT under stop_policy
    positive_gain, whatever the configured stop_policy. Post hoc, not in IDL: added after the
    thirty-group smoke selection showed FA-JOINT's J(selector_dev) lowest after two steps and
    then flat or rising while fill_budget kept adding groups. Its set is a prefix of
    FA-JOINT's greedy path and may leave budget unused, so it is compared with the other
    methods at its own parameter count (budget_matched), never at the configured budget.
    """

    name = "FA-JOINT-stop"

    def __init__(self, fitter: JointResidualFitter):
        super().__init__(fitter, "positive_gain")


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
            if self.stop_policy == "positive_gain" and gain[g] <= TIE_RTOL * scale:
                log.append({**entry, "decision": "stop: no positive gain (within TIE_RTOL of 0)"})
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
          the maximal sets; reproduces experiments/random_lora/mask_manifest.json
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


def load_random_masks(paths, sel_cfg: dict, group_ids, cost, budget: int) -> list[dict]:
    """The Random masks ({name, groups, log}) of every predeclared manifest in paths, each
    checked to reproduce exactly from config selection (random_mask_seed, n_random_masks), the
    budget and the probes' group costs. Two formats, both a Random control:
      "runs":  RandomMaskSampler.predeclare (the six-group suite); masks Random_0k
      "masks": src.random_masks, any number of groups; maximal_uniform masks are Random_0k,
               random_order_fill masks RandomFill_0k
    Mask names must not repeat across manifests."""
    from .random_masks import verify_manifest

    seed, n = int(sel_cfg["random_mask_seed"]), int(sel_cfg["n_random_masks"])
    group_ids, cost = list(group_ids), np.asarray(cost)
    masks = []
    for path in paths:
        manifest = json.loads(Path(path).read_text())
        entries = manifest["runs"] if "runs" in manifest else manifest["masks"]
        if manifest["mask_sampling_seed"] != seed or len(entries) != n:
            raise ValueError(f"{path}: seed or mask count differs from config selection "
                             "(random_mask_seed, n_random_masks)")
        if "runs" in manifest:
            RandomMaskSampler.verify(manifest, group_ids, cost, budget)
            masks += [{"name": f"Random_{i + 1:02d}", "groups": run["groups"], "log": dict(run)}
                      for i, run in enumerate(entries)]
        else:
            try:
                verify_manifest(manifest, group_ids, {g: int(c) for g, c in zip(group_ids, cost)},
                                budget, seed, n)
            except ValueError as err:
                raise ValueError(f"{path}: {err}") from None
            masks += [{"name": m["name"], "groups": m["groups"],
                       "log": {**m, "sampler": "src.random_masks", "method": manifest["method"]}}
                      for m in entries]
    names = [m["name"] for m in masks]
    if len(set(names)) != len(names):
        raise ValueError(f"Random mask names repeat across manifests: {names}")
    return masks


def random_results(masks: list[dict], bank: ResponseBank, budget: int,
                   fitter: JointResidualFitter | None = None) -> dict[str, SelectionResult]:
    """A SelectionResult per mask of load_random_masks, scored with fitter."""
    out = {}
    for m in masks:
        S = [bank.group_ids.index(g) for g in m["groups"]]
        if int(bank.cost[S].sum()) > budget:
            raise ValueError(f"{m['name']} exceeds the budget")
        out[m["name"]] = _result(m["name"], bank, S, budget, [m["log"]], fitter)
    return out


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


_ENUM_STATE: dict | None = None  # per MaximalEnumerator worker: the fitter's kernel and the types
QUANTILES = (0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


def _enum_init(state: dict | None) -> None:
    global _ENUM_STATE
    _ENUM_STATE = state


def _enum_task(task) -> dict:
    """J(S) for the maximal sets of one type whose first cost class holds the groups `head`."""
    task_id, t, head = task
    st = _ENUM_STATE
    counts = st["types"][t]
    combos, values = [], []
    for parts in itertools.product(*(itertools.combinations(members, k)
                                     for members, k in zip(st["classes"][1:], counts[1:]))):
        idx = sorted(head + tuple(g for part in parts for g in part))
        combos.append(tuple(idx))
        values.append(_fit_and_score(*st["kernel"], idx)[1])
    J = np.array(values)
    near = np.flatnonzero(J <= J.min() + st["tol"])  # every candidate for the best, with ties
    k = min(st["top"], len(J))
    top = np.argpartition(J, k - 1)[:k]
    return {"task": task_id, "type": t, "J": J,
            "better": (J[:, None] < st["thresholds"][None, :]).sum(axis=0),
            "near": [(float(J[i]), combos[i]) for i in near],
            "top": [(float(J[i]), combos[i]) for i in top]}


class _SingleThreadedBLAS:
    """Worker processes inherit one BLAS thread each (the matrices are at most K x K)."""

    KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        os.environ.update({k: "1" for k in self.KEYS})

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class MaximalEnumerator:
    """Diagnostic only, any K: J(S) for every inclusion-maximal feasible set, streamed.

    For many groups (the thirty-group config) the full table of ExactEnumerator does not
    fit in memory. Groups of equal cost are interchangeable for feasibility, so the maximal
    sets are listed by type (groups per cost class, src.random_masks.maximal_types) instead
    of walking all 2^K subsets: 75,988,930 sets in 41 types for thirty groups. One task is a
    type plus its groups from the first cost class; it returns J of its sets (kept as one
    float32 per set, for the distribution), how many beat each method by more than the tie
    tolerance, its sets within the tolerance of its best, and its `top` best sets. Nothing
    is cached. Every J comes from _fit_and_score, as in JointResidualFitter; ties for the
    best set are broken as in ExactEnumerator. The result does not depend on `workers`.
    """

    def __init__(self, workers: int = 1, top: int = 20, progress: bool = False):
        self.workers, self.top, self.progress = max(1, int(workers)), int(top), progress

    def _map(self, state, tasks):
        if self.workers == 1:
            _enum_init(state)
            try:
                yield from map(_enum_task, tasks)
            finally:
                _enum_init(None)
            return
        import multiprocessing

        chunk = max(1, len(tasks) // (16 * self.workers))
        with _SingleThreadedBLAS():
            pool = multiprocessing.get_context("spawn").Pool(self.workers, _enum_init, (state,))
        with pool:
            yield from pool.imap_unordered(_enum_task, tasks, chunksize=chunk)

    def run(self, fitter: JointResidualFitter, bank: ResponseBank, budget: int,
            results: dict[str, SelectionResult]) -> dict:
        K, cost = len(bank.group_ids), np.asarray(bank.cost)
        classes = cost_classes(list(range(K)), {g: int(cost[g]) for g in range(K)})
        types = maximal_types(classes, budget)
        members = [m for _, m in classes]
        n = sum(t.masks for t in types)
        if n == 0:
            raise ValueError("No group fits the budget")
        tol = TIE_RTOL * fitter.J_empty
        names = list(results)
        chosen = {name: [bank.group_ids.index(g) for g in results[name].group_ids] for name in names}
        method_J = {name: fitter.score(chosen[name]) for name in names}

        tasks, offsets, start = [], [], 0
        for t, mt in enumerate(types):
            size = math.prod(math.comb(len(m), k) for m, k in zip(members[1:], mt.counts[1:]))
            for head in itertools.combinations(members[0], mt.counts[0]):
                tasks.append((len(tasks), t, head))
                offsets.append(start)
                start += size
        assert start == n
        state = {"kernel": fitter.kernel, "classes": members, "types": [t.counts for t in types],
                 "tol": tol, "top": self.top,
                 "thresholds": np.array([method_J[name] - tol for name in names])}

        J_all = np.empty(n, dtype=np.float32)
        better = np.zeros(len(names), dtype=np.int64)
        near, top, lowest = [], [], math.inf  # near: candidates within tol of the lowest J so far
        per_type = [{"n": 0, "sums": [], "min": math.inf} for _ in types]  # fsum: any task order
        done, clock, shown = 0, time.monotonic(), 0
        for out in self._map(state, tasks):
            J = out["J"]
            J_all[offsets[out["task"]]:offsets[out["task"]] + len(J)] = J
            better += out["better"]
            lowest = min(lowest, float(J.min()))
            near = [x for x in near + out["near"] if x[0] <= lowest + tol]
            top = sorted(top + out["top"])[:self.top]
            s = per_type[out["type"]]
            s["n"], s["min"] = s["n"] + len(J), min(s["min"], float(J.min()))
            s["sums"].append(float(J.sum()))
            done += len(J)
            if self.progress and (done * 20 // n > shown or done == n):
                shown = done * 20 // n
                print(f"maximal-set enumeration: {done:,} / {n:,} ({100 * done / n:.0f}%), "
                      f"{(time.monotonic() - clock) / 60:.1f} min", file=sys.stderr, flush=True)
        assert done == n

        def row(combo):
            idx = list(combo)
            return {"groups": [bank.group_ids[g] for g in idx], "params": int(cost[idx].sum()),
                    "J": fitter.score(idx), "maximal": True, "coefficients": fitter.coefficients(idx),
                    "a_sq_norm": fitter.coef_norm(idx)}

        tied = sorted({c for _, c in near})
        best = row(min(tied, key=lambda c: (int(cost[list(c)].sum()), fitter.coef_norm(c), c)))
        best["tied"] = len(tied)

        methods = {}
        for i, name in enumerate(names):
            S, total = chosen[name], int(cost[chosen[name]].sum())
            methods[name] = {
                "groups": results[name].group_ids, "J": method_J[name],
                "maximal": total <= budget and all(total + cost[g] > budget for g in range(K) if g not in S),
                "rank_maximal": 1 + int(better[i]), "fraction_better": int(better[i]) / n,
                "regret_maximal": method_J[name] - best["J"]}
        counts, edges = np.histogram(J_all, bins=100)
        quantiles = np.quantile(J_all, QUANTILES)
        return {
            "scope": "inclusion-maximal feasible sets only", "budget": int(budget),
            "J_empty": fitter.J_empty, "coefficient_upper_bound": fitter.upper_bound,
            "n_maximal": n,
            "cost_classes": [{"cost": c, "groups": [bank.group_ids[g] for g in m]} for c, m in classes],
            "best_maximal": best,
            "top_maximal": [{"groups": [bank.group_ids[g] for g in c], "params": int(cost[list(c)].sum()),
                             "J": J} for J, c in top],
            "methods": methods,
            "types": [{"counts": list(t.counts), "params": t.params, "masks": t.masks,
                       "J_min": s["min"], "J_mean": math.fsum(s["sums"]) / s["n"]}
                      for t, s in zip(types, per_type)],
            "distribution": {
                "note": "J over all maximal sets, stored as float32",
                "mean": float(J_all.mean(dtype=np.float64)),
                "quantiles": {f"{q:g}": float(v) for q, v in zip(QUANTILES, quantiles)},
                "histogram": {"edges": edges.astype(float).tolist(), "counts": counts.tolist()}},
        }


def run_fa_selectors(bank, sel_cfg, budget) -> tuple[JointResidualFitter, dict[str, SelectionResult]]:
    """sel_cfg: config selection; a missing coefficient_upper_bound means 1 (as run), a
    missing prune_zero_coefficients means FA-JOINT-prune is not run, and a missing
    report_stop_variant means FA-JOINT-stop is not run."""
    fitter = JointResidualFitter(bank, sel_cfg["ridge_lambda"], sel_cfg.get("ridge_lambda_mode", "relative"),
                                 sel_cfg.get("coefficient_upper_bound", 1.0))
    results = {"FA-JOINT": GreedyForwardSelector(fitter, sel_cfg["stop_policy"]).select(bank, budget)}
    if sel_cfg.get("prune_zero_coefficients", False):
        results["FA-JOINT-prune"] = PrunedGreedySelector(fitter, sel_cfg["stop_policy"]).select(bank, budget)
    if sel_cfg.get("report_stop_variant", False):
        results["FA-JOINT-stop"] = StoppingGreedySelector(fitter).select(bank, budget)
    results["FA-Independent"] = IndependentSelector(
        fitter, sel_cfg["stop_policy"], sel_cfg.get("infeasible_policy", "skip")).select(bank, budget)
    return fitter, results


def budget_matched(stop: SelectionResult, fitter: JointResidualFitter, bank: ResponseBank,
                   sel_cfg: dict, scores: dict | None, masks: list[dict]) -> dict[str, SelectionResult]:
    """The controls at FA-JOINT-stop's own parameter count b* = stop.total_params: FA-Independent
    and Force-Gradient (scores None: not run) selected with budget b*, and the Random masks
    (load_random_masks at b*). FA-JOINT-stop itself is listed with budget b*."""
    b = int(stop.total_params)
    out = {stop.method: replace(stop, budget=b),
           "FA-Independent": IndependentSelector(fitter, sel_cfg["stop_policy"],
                                                 sel_cfg.get("infeasible_policy", "skip")).select(bank, b)}
    if scores is not None:
        out["Force-Gradient"] = GradientRankSelector(scores, fitter).select(bank, b)
    out.update(random_results(masks, bank, b, fitter))
    return out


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

    from .data import DEFAULT_CONFIG, load_datasets
    from .objective import objective_from_config

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--probes", type=Path, required=True, help="probes.py output directory")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--gradient-scores", type=Path, help="force_gradient.json from probes.py")
    parser.add_argument("--random-manifest", type=Path, nargs="+",
                        help="predeclared Random LoRA masks: one or more mask_manifest.json "
                             "(RandomMaskSampler.predeclare or src.random_masks, either method)")
    parser.add_argument("--stop-random-manifest", type=Path, nargs="+",
                        help="Random masks drawn at FA-JOINT-stop's parameter count b* "
                             "(src.random_masks --budget b*), scored in budget_matched/; needs "
                             "config selection.report_stop_variant")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="probe seeds to use (default: probe.seeds); must include probe.seeds[0], "
                             "e.g. --seeds 41 before the seed-42 probes exist")
    parser.add_argument("--enumeration", choices=ENUMERATION_MODES, default="auto",
                        help="diagnostic enumeration for the reported selection and each upper-bound "
                             "sensitivity fit (all), the reported selection only, or none; auto: all "
                             f"up to {ENUMERATION_MAX_GROUPS} groups (seconds), reported beyond "
                             "(CPU-hours each)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="processes for the maximal-set enumeration of more than "
                             f"{ENUMERATION_MAX_GROUPS} groups (default: every CPU)")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    sel = cfg["selection"]
    budget = int(sel["parameter_budget"])
    config_seeds = [int(s) for s in cfg["probe"]["seeds"]]
    seeds = resolve_probe_seeds(config_seeds, args.seeds)
    fit_sets = [tuple(f) for f in sel["fit_sets"]]
    groups = list(cfg["adapters"]["groups"])
    exact = len(groups) <= ENUMERATION_MAX_GROUPS  # every feasible subset; else maximal sets only
    enumeration_mode = resolve_enumeration(args.enumeration, len(groups))

    def enumerate_sets(fitter, bank, results, at_budget=budget) -> dict:
        if exact:
            return ExactEnumerator().run(fitter, bank, at_budget, results)
        return MaximalEnumerator(args.workers, progress=True).run(fitter, bank, at_budget, results)

    bound_variants = check_selection_config(sel)
    stop_variant = bool(sel.get("report_stop_variant", False))
    if args.stop_random_manifest and not stop_variant:
        raise ValueError("--stop-random-manifest needs config selection.report_stop_variant: true")
    protocol = check_probe_protocol(args.probes, cfg)
    out = args.out
    if out.exists():
        raise FileExistsError(f"{out} exists; selections are never overwritten")
    objective, _ = objective_from_config(cfg["objective"])
    datasets = load_datasets(sorted({n for f in fit_sets for n in f} | {DEV_SUBSET}))

    banks = {}

    def bank_for(seed, fs):
        if (seed, fs) not in banks:
            banks[seed, fs] = ResponseBank.load(args.probes, objective, seed, fs, datasets, groups)
        return banks[seed, fs]

    # Every probe and input the run reads is loaded before anything is written, so a missing
    # seed (or file) fails here, not after the reported selection is already in --out.
    try:
        for seed in seeds:
            bank_for(seed, fit_sets[0])
        for fs in fit_sets[1:]:
            bank_for(seeds[0], fs)
    except FileNotFoundError as err:
        raise FileNotFoundError(f"{err}. Nothing was written; probe seeds still running can be "
                                f"left out with --seeds {seeds[0]}") from None
    scores = None
    if args.gradient_scores:
        scores = {g: v["score"] for g, v in json.loads(args.gradient_scores.read_text())["scores"].items()}

    # --- the reported selections: probe seed seeds[0], fit set fit_sets[0] -------------
    bank = bank_for(seeds[0], fit_sets[0])
    random_masks = load_random_masks(args.random_manifest or [], sel, groups, bank.cost, budget)

    def add_random(results, fitter, bank):
        results.update(random_results(random_masks, bank, budget, fitter))

    fitter, results = run_fa_selectors(bank, sel, budget)
    matched = None
    # b* is known only now; its masks are checked before anything is written. An empty
    # FA-JOINT-stop set (no positive first gain) has nothing to match.
    if stop_variant and results["FA-JOINT-stop"].group_ids:
        b_stop = results["FA-JOINT-stop"].total_params
        try:
            stop_masks = load_random_masks(args.stop_random_manifest or [], sel, groups, bank.cost, b_stop)
        except ValueError as err:
            raise ValueError(f"{err}. FA-JOINT-stop uses b* = {b_stop:,} parameters: draw its masks "
                             f"with python -m src.random_masks --budget {b_stop}. Nothing was "
                             "written") from None
        matched = budget_matched(results["FA-JOINT-stop"], fitter, bank, sel, scores, stop_masks)
    out.mkdir(parents=True)
    if scores is not None:
        results["Force-Gradient"] = GradientRankSelector(scores, fitter).select(bank, budget)
    add_random(results, fitter, bank)
    for name, res in results.items():
        res.to_json(out / f"{name}.json")
    enumeration = enumerate_sets(fitter, bank, results) if enumeration_mode != "none" else None
    if enumeration:
        (out / "enumeration.json").write_text(json.dumps(enumeration, indent=2) + "\n")

    # --- reported only: every method at FA-JOINT-stop's own parameter count b* ----------
    # The enumeration at b* always runs: its mean is the uniform-Random expectation at b*
    # (145 maximal sets for R9 + A9; a b* near the budget costs as much as the one above).
    matched_summary = None
    if matched is not None:
        b_stop = results["FA-JOINT-stop"].total_params
        (out / "budget_matched").mkdir()
        for name, res in matched.items():
            if name != "FA-JOINT-stop":  # its selection is FA-JOINT-stop.json above
                res.to_json(out / "budget_matched" / f"{name}.json")
        matched_enum = enumerate_sets(fitter, bank, matched, at_budget=b_stop)
        (out / "budget_matched" / "enumeration.json").write_text(json.dumps(matched_enum, indent=2) + "\n")
        matched_summary = {
            "note": "post hoc (config report_stop_variant): every method at FA-JOINT-stop's "
                    "parameter count; the configured-budget comparison is the reported one",
            "params": b_stop, "fraction_of_budget": b_stop / budget,
            "n_maximal": matched_enum.get("n_maximal"),
            "uniform_random_mean_J": matched_enum["distribution"]["mean"] if "distribution" in matched_enum
            else float(np.mean([t["J"] for t in matched_enum["table"] if t["maximal"]])),
            "best_maximal": matched_enum["best_maximal"],
            "methods": {name: {"groups": res.group_ids, "params": res.total_params,
                               "J_selector_dev": res.J_selector_dev,
                               "rank_maximal": matched_enum["methods"][name]["rank_maximal"]}
                        for name, res in matched.items()}}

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
            if enumeration_mode == "all":
                alt_enum = enumerate_sets(alt_fitter, alt_bank, alt)
                (out / "sensitivity" / sub / "enumeration.json").write_text(json.dumps(alt_enum, indent=2) + "\n")
                entry["rank_maximal"] = {name: m["rank_maximal"] for name, m in alt_enum["methods"].items()}
                entry["best_maximal"] = alt_enum["best_maximal"]["groups"]
        bound_sensitivity[label] = entry

    singles = singleton_a(results["FA-Independent"])
    summary = {
        "budget": budget, "probe_seed": seeds[0], "fit_set": list(fit_sets[0]),
        "probe_protocol_sha256": protocol, "probe_steps": int(cfg["probe"]["steps"]),
        "probe_seeds_used": seeds,
        "probe_seeds_skipped": [s for s in config_seeds if s not in seeds],  # stability not checked
        "n_groups": len(groups), "enumeration_mode": enumeration_mode,
        "enumerated": enumeration is not None,
        "enumeration_scope": None if enumeration is None else (
            "all feasible sets" if exact else "inclusion-maximal sets"),
        "J_empty": fitter.J_empty, "ridge_lambda_effective": fitter.lam,
        "coefficient_upper_bound": fitter.upper_bound,
        "methods": {name: {"groups": res.group_ids, "params": res.total_params,
                           "J_selector_dev": res.J_selector_dev,
                           "rank_maximal": enumeration["methods"][name]["rank_maximal"] if enumeration else None,
                           "bound_hits": bound_hits(res.coefficients, fitter.upper_bound)}
                    for name, res in results.items()},
        "singleton_bound_hits": bound_hits(singles, fitter.upper_bound),
        "best_maximal": enumeration["best_maximal"] if enumeration else None,
        "budget_matched": matched_summary,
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
