"""FA-JOINT adapter selection and its controls (IDL §4.2, Table 2). CPU only.

Inputs: the probe directory written by probes.py (u0.npz, <group>_seed<seed>/response.npz
and record.json), the DFT labels of the same frames (src.data) and the shared objective.
No model is loaded. Never reads checkpoint-validation or test labels.

    python -m src.selection --probes runs/probes --out runs/selection
        [--gradient-scores runs/probes/force_gradient.json]
        [--random-manifest RandomLoRA/full_2250_five_masks/mask_manifest.json]

Notation (IDL §4.2): r = DFT label - aligned U0 prediction (one row per energy and per
force component), q_g = response of group g's probe, D = diag(d) the Eq. 2 row weights,
so that sum((d * residual) ** 2) is the objective. For a group set S:
    Eq. 5   a*_S = argmin_{0 <= a <= 1} ||D_fit (r_fit - Q_fit,S a)||^2 + lambda ||a||^2
    J(S)    = ||D_dev (r_dev - Q_dev,S a*_S)||^2        (fit on probe frames, score on selector_dev)
    Eq. 6   gain(g | S) = (J(S) - J(S + g)) / c_g
"""
from __future__ import annotations

import itertools
import json
import random
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .objective import TargetStack

DEV_SUBSET = "selector_dev"
BOUND_TOL = 1e-9  # a* this close to 0 or 1 counts as sitting on the bound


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


def _box_ridge_solve(G: np.ndarray, h: np.ndarray) -> np.ndarray:
    """argmin_{0 <= a <= 1} a^T G a - 2 h^T a for a small symmetric PSD G.

    Written as a bounded least-squares problem ||M a - c||^2 with M^T M = G and
    M^T c = h (eigendecomposition, so a singular G from identical columns is fine)
    and solved exactly by bounded-variable least squares.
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
    return np.clip(lsq_linear(M, c, bounds=(0.0, 1.0), method="bvls").x, 0.0, 1.0)


class JointResidualFitter:
    """Eq. (5) on the fit set, then J(S) on the selector-development subset.

    Both are quadratic in a, so the (M x K) arrays are reduced once to K x K Gram
    matrices; every fit and score afterwards costs a few microseconds.
    """

    def __init__(self, bank: ResponseBank, ridge_lambda: float, mode: str = "relative"):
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
                a = _box_ridge_solve(G, self.h[idx])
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
    # larger value first; ties: smaller cost, then group order (config selection.tie_break)
    return (-value, int(cost[g]), g)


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
        inputs_sha256=dict(bank.inputs_sha256))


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

    def select(self, bank, budget):
        S, J_cur, log = frozenset(), self.fitter.score(()), []
        while True:
            candidates = [g for g in range(len(bank.group_ids)) if feasible(S, g, bank.cost, budget)]
            if not candidates:
                break
            J = {g: self.fitter.score(S | {g}) for g in candidates}  # refits a* for each set
            gain = {g: (J_cur - J[g]) / bank.cost[g] for g in candidates}
            best = min(candidates, key=lambda g: _rank_key(gain[g], g, bank.cost))
            entry = {"iteration": len(log) + 1, "J_before": J_cur,
                     "candidates": [{"group": bank.group_ids[g], "J": J[g], "gain": gain[g]}
                                    for g in candidates]}
            if self.stop_policy == "positive_gain" and gain[best] <= 0:
                log.append({**entry, "stopped": "no positive gain"})
                break
            S, J_cur = S | {best}, J[best]
            log.append({**entry, "chosen": bank.group_ids[best],
                        "coefficients": self.fitter.coefficients(S), "J_after": J_cur})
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
        order = sorted(range(K), key=lambda g: _rank_key(gain[g], g, bank.cost))
        S, log = frozenset(), []
        for rank, g in enumerate(order, start=1):
            entry = {"rank": rank, "group": bank.group_ids[g], "J_single": J[g],
                     "a_single": float(self.fitter.fit({g})[0]), "gain": gain[g],
                     "cost": int(bank.cost[g])}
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
    Random LoRA suite indexed its candidate population this way.
    """
    cost, K, out = np.asarray(cost), len(cost), []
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
    def predeclare(group_ids, cost, budget, seed, n_masks, path=None) -> dict:
        """random.Random(seed).sample of n_masks distinct sets from maximal_feasible_sets.

        This reproduces RandomLoRA/full_2250_five_masks/mask_manifest.json (seed 20261202,
        5 masks). Must run BEFORE any probe response is inspected; refuses to overwrite.
        """
        cost = np.asarray(cost)
        population = maximal_feasible_sets(cost, budget)
        picks = random.Random(seed).sample(range(len(population)), n_masks)
        manifest = {
            "mask_sampling_seed": seed,
            "algorithm": "Python random.Random(seed).sample of indices without replacement "
                         "from enumerated inclusion-maximal feasible subsets",
            "ordering": "fixed group order, then subset size, then itertools.combinations order",
            "group_costs": {g: int(c) for g, c in zip(group_ids, cost)},
            "budget": int(budget),
            "candidate_count": len(population),
            "runs": [{"name": f"random_{i + 1:02d}", "candidate_index": k,
                      "groups": [group_ids[g] for g in population[k]],
                      "trainable_parameters": int(cost[list(population[k])].sum())}
                     for i, k in enumerate(picks)],
        }
        if path is not None:
            with Path(path).open("x") as f:
                json.dump(manifest, f, indent=2)
        return manifest

    @staticmethod
    def verify(manifest: dict, group_ids, cost, budget) -> None:
        """Refuse a mask manifest that predeclare() does not reproduce exactly."""
        again = RandomMaskSampler.predeclare(group_ids, cost, budget,
                                             manifest["mask_sampling_seed"], len(manifest["runs"]))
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
    """Diagnostic only: J(S) for every feasible subset (K <= 8 -> at most 256 sets)."""

    def run(self, fitter: JointResidualFitter, bank: ResponseBank, budget: int,
            results: dict[str, SelectionResult]) -> dict:
        K, cost = len(bank.group_ids), bank.cost
        maximal = set(maximal_feasible_sets(cost, budget))
        table = []
        for size in range(K + 1):
            for combo in itertools.combinations(range(K), size):
                if int(cost[list(combo)].sum()) <= budget:
                    table.append({"groups": [bank.group_ids[g] for g in combo],
                                  "params": int(cost[list(combo)].sum()),
                                  "J": fitter.score(combo), "maximal": combo in maximal})
        table.sort(key=lambda t: (t["J"], t["params"]))
        best = table[0]
        best_max = next(t for t in table if t["maximal"])
        methods = {}
        for name, res in results.items():
            J = fitter.score([bank.group_ids.index(g) for g in res.group_ids])
            methods[name] = {
                "groups": res.group_ids, "J": J,
                "rank_all": 1 + sum(t["J"] < J for t in table),
                "rank_maximal": 1 + sum(t["J"] < J for t in table if t["maximal"]),
                "regret": J - best["J"], "regret_maximal": J - best_max["J"]}
        return {"budget": int(budget), "J_empty": fitter.J_empty, "n_feasible": len(table),
                "n_maximal": len(maximal), "best": best, "best_maximal": best_max,
                "methods": methods, "table": table}


def run_fa_selectors(bank, sel_cfg, budget) -> tuple[JointResidualFitter, dict[str, SelectionResult]]:
    fitter = JointResidualFitter(bank, sel_cfg["ridge_lambda"], sel_cfg.get("ridge_lambda_mode", "relative"))
    results = {
        "FA-JOINT": GreedyForwardSelector(fitter, sel_cfg["stop_policy"]).select(bank, budget),
        "FA-Independent": IndependentSelector(fitter, sel_cfg["stop_policy"],
                                              sel_cfg.get("infeasible_policy", "skip")).select(bank, budget),
    }
    return fitter, results


def bootstrap(bank: ResponseBank, objective, sel_cfg, budget, n: int, seed: int) -> dict:
    """How often each group set is chosen when the fit-set frames are resampled."""
    rng = np.random.default_rng(seed)
    counts = {"FA-JOINT": Counter(), "FA-Independent": Counter()}
    for _ in range(n):
        _, results = run_fa_selectors(bank.resample(rng, objective), sel_cfg, budget)
        for name, res in results.items():
            counts[name][tuple(res.group_ids)] += 1
    return {"resamples": n, "seed": seed, "unit": "fit-set frame", "fit_set": list(bank.fit_set),
            "selections": {name: [{"groups": list(k), "count": c, "fraction": c / n}
                                  for k, c in counter.most_common()]
                           for name, counter in counts.items()}}


def bound_hits(coefficients: dict) -> dict:
    return {"at_0": sum(a <= BOUND_TOL for a in coefficients.values()),
            "at_1": sum(a >= 1 - BOUND_TOL for a in coefficients.values()),
            "n": len(coefficients)}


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
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    sel = cfg["selection"]
    budget = int(sel["parameter_budget"])
    seeds = [int(s) for s in cfg["probe"]["seeds"]]
    fit_sets = [tuple(f) for f in sel["fit_sets"]]
    groups = list(cfg["adapters"]["groups"])
    objective, _ = objective_from_config(cfg["objective"])
    datasets = load_datasets(sorted({n for f in fit_sets for n in f} | {DEV_SUBSET}))

    out = args.out
    if out.exists():
        raise FileExistsError(f"{out} exists; selections are never overwritten")

    # --- the reported selections: probe seed seeds[0], fit set fit_sets[0] -------------
    bank = ResponseBank.load(args.probes, objective, seeds[0], fit_sets[0], datasets, groups)
    out.mkdir(parents=True)
    fitter, results = run_fa_selectors(bank, sel, budget)
    if args.gradient_scores:
        payload = json.loads(args.gradient_scores.read_text())
        scores = {g: v["score"] for g, v in payload["scores"].items()}
        results["Force-Gradient"] = GradientRankSelector(scores, fitter).select(bank, budget)
    if args.random_manifest:
        manifest = json.loads(args.random_manifest.read_text())
        RandomMaskSampler.verify(manifest, groups, bank.cost, budget)
        if manifest["mask_sampling_seed"] != sel["random_mask_seed"] or \
                len(manifest["runs"]) != sel["n_random_masks"]:
            raise ValueError("Random mask manifest does not match the config")
        for i in range(len(manifest["runs"])):
            sampler = RandomMaskSampler(manifest, i, fitter)
            results[sampler.name] = sampler.select(bank, budget)
    for name, res in results.items():
        res.to_json(out / f"{name}.json")
    enumeration = ExactEnumerator().run(fitter, bank, budget, results)
    (out / "enumeration.json").write_text(json.dumps(enumeration, indent=2) + "\n")

    # --- reported only: fit-set size, probe seed, bootstrap -----------------------------
    sensitivity = {}
    variants = [(f"fit_{sum(len(datasets[n]) for n in fs)}_frames", seeds[0], fs) for fs in fit_sets[1:]]
    variants += [(f"probe_seed_{s}", s, fit_sets[0]) for s in seeds[1:]]
    for label, seed, fs in variants:
        (out / "sensitivity" / label).mkdir(parents=True)
        _, alt = run_fa_selectors(ResponseBank.load(args.probes, objective, seed, fs, datasets, groups),
                                  sel, budget)
        for name, res in alt.items():
            res.to_json(out / "sensitivity" / label / f"{name}.json")
        sensitivity[label] = {name: res.group_ids for name, res in alt.items()}
    boot = bootstrap(bank, objective, sel, budget, int(sel["bootstrap_resamples"]),
                     int(sel["bootstrap_seed"]))
    (out / "bootstrap.json").write_text(json.dumps(boot, indent=2) + "\n")

    singles = {row["group"]: row["a_single"] for row in results["FA-Independent"].log}
    summary = {
        "budget": budget, "probe_seed": seeds[0], "fit_set": list(fit_sets[0]),
        "J_empty": fitter.J_empty, "ridge_lambda_effective": fitter.lam,
        "methods": {name: {"groups": res.group_ids, "params": res.total_params,
                           "J_selector_dev": res.J_selector_dev,
                           "rank_maximal": enumeration["methods"][name]["rank_maximal"],
                           "bound_hits": bound_hits(res.coefficients)}
                    for name, res in results.items()},
        "singleton_bound_hits": bound_hits(singles),
        "best_maximal": enumeration["best_maximal"],
        "sensitivity": sensitivity,
        "bootstrap_fraction_of_reported": {
            name: next((s["fraction"] for s in boot["selections"][name]
                        if s["groups"] == results[name].group_ids), 0.0)
            for name in ("FA-JOINT", "FA-Independent")},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
