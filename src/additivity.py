"""Additivity check of the probe responses (IDL §4.3, first check). GPU stage.

Eq. 5 and J(S) treat the probe responses as additive and linear in the coefficients:
    f(theta + sum_{g in S} a_g Delta_g) - f(theta)  ~  sum_{g in S} a_g q_g,
where Delta_g is the update of group g's probe and q_g its saved response (IDL Eq. 4).
This script loads the saved probe adapters into one model, scales each group with
set_coefficients (Delta W = a_g B A), predicts for real and compares. The forces are
-dE/dR of the combined model, never a sum of force responses.

    python -m src.additivity --config <selection config> --checkpoint <uma-m-1p1.pt> \
        --probes runs/probes --out runs/additivity
        [--scales 0.5 1 2 5 10 30] [--subsets probe_pool selector_dev]
        [--max-dev-frames N] [--no-pairs] [--report-only]

Read-only with respect to the selection: a* comes from src.selection as it stands (its
bound, its config), and nothing in Eq. 5 is changed. The report ends with
recommendations about the coefficients a, for whoever owns Eq. 5.

Cases (probe seed probe.seeds[0] unless --seed):
    single   each group alone at every --scales value (1 is always added) and at its
             unbounded singleton coefficient a_free = h_g / (G_gg + lambda)
    pair     every pair of groups, both at --pair-scale (default 1)
    set      every selection of src.selection.run_fa_selectors at its a*, and the
             FA-JOINT set refitted with a >= 0 only (diagnostic: no upper bound)

Measures on each subset, with D the Eq. 2 row weights and U0 and q_g predicted again on
this device (q_g = single case at a = 1 minus U0, so nonlinearity is not mixed with
device noise; the saved q_g are compared separately under "reproduction"):
    rel_error = ||D (delta - lin)|| / ||D lin||,   delta = case - U0,  lin = sum a_g q_g
    J_proxy   = ||D (r - lin)||^2,  J_actual = ||D (r - delta)||^2,  r = DFT - U0

Output directory:
    manifest.json      inputs (sha256), frames, cases, git commit, device
    u0.npz             U0 on this device
    cases/<name>.npz   predictions of each case; a rerun skips finished cases
    report.json        every number above, per-group summaries and the recommendations
"""
from __future__ import annotations

import itertools
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from .objective import ROW_E, ROW_F_CU, ROW_F_H, TargetStack
from .probes import Q_SUBSETS, load_records, predict_stack

DEFAULT_SCALES = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)
DEFAULT_SUBSETS = ("probe_pool", "selector_dev")
DEFAULT_TOLERANCE = 0.10  # [proposed] largest accepted rel_error; IDL §4.3 gives no number
REPRODUCTION_WARN = 1e-2  # re-predicted vs saved q_g (relative) above this is reported
ROW_NAMES = {ROW_E: "energy", ROW_F_H: "force_H", ROW_F_CU: "force_Cu"}


# --- cases ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    name: str
    kind: str                       # single | pair | set
    coefficients: dict[str, float]  # the active groups and their a_g, in config order
    labels: tuple[str, ...] = ()    # e.g. ("FA-JOINT",) or ("unbounded singleton a",)


def _fmt(a: float) -> str:
    return f"{a:.4g}"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_")


def build_cases(group_ids, scales=DEFAULT_SCALES, a_free: dict | None = None,
                sets: dict | None = None, pair_scale: float = 1.0, pairs: bool = True) -> list[Case]:
    """Every case of the check. A single case at a = 1 exists for every group (it defines
    q_g on this device), and at pair_scale (the pair overlaps need it)."""
    if min(scales, default=1.0) <= 0 or pair_scale <= 0:
        raise ValueError("scales must be positive")
    cases = []
    for g in group_ids:
        values = {float(s): () for s in scales}
        for a in (1.0, float(pair_scale)):
            values.setdefault(a, ())
        free = (a_free or {}).get(g)
        if free is not None and math.isfinite(free) and free > 0:
            key = float(_fmt(free))
            values[key] = values.get(key, ()) + ("unbounded singleton a",)
        for a in sorted(values):
            cases.append(Case(f"single__{g}__a{_fmt(a)}", "single", {g: a}, values[a]))
    if pairs:
        for g, h in itertools.combinations(group_ids, 2):
            cases.append(Case(f"pair__{g}+{h}__a{_fmt(pair_scale)}", "pair",
                              {g: float(pair_scale), h: float(pair_scale)}))
    seen: dict[tuple, int] = {}
    for label, coeffs in (sets or {}).items():
        coeffs = {g: float(coeffs[g]) for g in group_ids if g in coeffs}
        key = tuple(coeffs.items())
        if not coeffs:
            continue
        if key in seen:  # e.g. FA-JOINT and FA-Independent chose the same set and a*
            i = seen[key]
            cases[i] = replace(cases[i], labels=cases[i].labels + (label,))
            continue
        seen[key] = len(cases)
        cases.append(Case(f"set__{_slug(label)}", "set", coeffs, (label,)))
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate case names")
    return cases


def _single(cases, group: str, a: float) -> Case:
    return next(c for c in cases if c.kind == "single" and c.coefficients == {group: a})


# --- what the selection code says (read only) -------------------------------------------

@dataclass
class Eq5Reference:
    """Eq. 5 as src.selection fits it now, on the probe fit set, plus two diagnostics."""

    group_ids: list[str]
    a_star: dict[str, float]          # singleton fit of the selection code (its bound)
    a_free: dict[str, float]          # singleton fit without bounds: h_g / (G_gg + lambda)
    upper_bound: float | None         # the selection code's upper bound (None = none)
    sets: dict[str, dict[str, float]]  # label -> coefficients of each case of kind set
    J_selector_dev: dict[str, float]  # J(S) of each selection as the selection code scores it
    fit_set: list[str]
    ridge_lambda_effective: float


def _nonneg_ridge(G: np.ndarray, h: np.ndarray) -> np.ndarray:
    """argmin_{a >= 0} a^T G a - 2 h^T a for symmetric positive definite G (ridge added)."""
    from scipy.optimize import nnls

    L = np.linalg.cholesky(G)  # G = L L^T: the objective is ||L^T a - L^-1 h||^2 + const
    return nnls(L.T, np.linalg.solve(L, h))[0]


def eq5_reference(probe_dir, objective, sel_cfg: dict, seed: int, datasets: dict,
                  group_ids) -> Eq5Reference:
    from .selection import ResponseBank, run_fa_selectors

    fit_set = tuple(sel_cfg.get("fit_sets", [["probe_pool"]])[0])
    bank = ResponseBank.load(probe_dir, objective, seed, fit_set, datasets, list(group_ids))
    fitter, results = run_fa_selectors(bank, sel_cfg, int(sel_cfg["parameter_budget"]))
    upper = getattr(fitter, "upper_bound", 1.0)  # newer selection code: property, None = no bound
    upper = upper() if callable(upper) else upper
    groups = list(bank.group_ids)
    a_star = {g: float(fitter.fit({k})[0]) for k, g in enumerate(groups)}
    a_free = {g: float(fitter.h[k] / (fitter.G[k, k] + fitter.lam)) for k, g in enumerate(groups)}
    sets = {name: dict(res.coefficients) for name, res in results.items()}
    joint = results["FA-JOINT"].group_ids
    if joint:
        idx = [groups.index(g) for g in joint]
        G = fitter.G[np.ix_(idx, idx)] + fitter.lam * np.eye(len(idx))
        sets["FA-JOINT_no_upper_bound"] = dict(zip(joint, map(float, _nonneg_ridge(G, fitter.h[idx]))))
    return Eq5Reference(groups, a_star, a_free, None if upper is None else float(upper), sets,
                        {name: res.J_selector_dev for name, res in results.items()},
                        list(fit_set), float(fitter.lam))


# --- the plan: frames, saved probe outputs, cases ---------------------------------------

def take_frames(stack: TargetStack, source_ids) -> TargetStack:
    """The rows of the given frames (by source_index), in that order."""
    pos = {int(s): i for i, s in enumerate(stack.source_index)}
    rows = [np.flatnonzero(stack.frame == pos[int(s)]) for s in source_ids]
    idx = np.concatenate(rows)
    return TargetStack(stack.values[idx], np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)]),
                       stack.row_type[idx], stack.atom[idx], np.asarray(source_ids, dtype=np.int64))


@dataclass
class Plan:
    ref: Eq5Reference
    cases: list[Case]
    frames: dict[str, list]                     # subset -> the frames checked here
    labels: dict[str, TargetStack]              # their DFT labels
    adapters: dict[str, Path]                   # group -> the probe's saved adapters
    saved_u0: dict[str, TargetStack]            # the probe run's U0 on these frames
    saved_q: dict[str, dict[str, TargetStack]]  # group -> subset -> the probe run's q_g
    probe_seed: int
    probe_steps: int
    inputs_sha256: dict = field(default_factory=dict)


def make_plan(probe_dir, objective, sel_cfg: dict, seed: int, group_ids, datasets: dict,
              subsets=DEFAULT_SUBSETS, scales=DEFAULT_SCALES, pair_scale: float = 1.0,
              pairs: bool = True, max_dev_frames: int | None = None, subsample_seed: int = 0) -> Plan:
    from .utils.runtime import file_sha256

    probe_dir, group_ids = Path(probe_dir), list(group_ids)
    unknown = [s for s in subsets if s not in Q_SUBSETS]
    if unknown:
        raise ValueError(f"No saved probe responses for {unknown}; choose from {Q_SUBSETS}")
    records = {r.group_id: r for r in load_records(probe_dir) if r.seed == seed}
    missing = [g for g in group_ids if g not in records]
    if missing:
        raise FileNotFoundError(f"No probe with seed {seed} for {missing} in {probe_dir}")
    no_adapter = [g for g in group_ids if records[g].adapter_path is None]
    if no_adapter:
        raise ValueError(f"Probes of {no_adapter} kept no adapters (config probe.save_adapters)")
    steps = {records[g].steps for g in group_ids}
    if len(steps) != 1:
        raise ValueError(f"Probes of different lengths in {probe_dir}: {sorted(steps)}")

    frames = {s: list(datasets[s]) for s in subsets}
    dev = frames.get("selector_dev")
    if dev is not None and max_dev_frames and max_dev_frames < len(dev):
        keep = np.sort(np.random.default_rng(subsample_seed).choice(len(dev), max_dev_frames, replace=False))
        frames["selector_dev"] = [dev[i] for i in keep]
    ids = {s: [int(a.info["source_index"]) for a in f] for s, f in frames.items()}

    u0_arrays = np.load(probe_dir / "u0.npz")
    saved_u0 = {s: take_frames(TargetStack.from_arrays(u0_arrays, s), ids[s]) for s in subsets}
    labels = {s: TargetStack.from_labels(frames[s]) for s in subsets}
    for s in subsets:
        labels[s].assert_aligned(saved_u0[s])
    saved_q = {}
    sha = {"u0.npz": file_sha256(probe_dir / "u0.npz")}
    for g in group_ids:
        arrays = np.load(probe_dir / records[g].path)
        saved_q[g] = {s: take_frames(TargetStack.from_arrays(arrays, s), ids[s]) for s in subsets}
        sha[records[g].path] = file_sha256(probe_dir / records[g].path)
        sha[records[g].adapter_path] = file_sha256(probe_dir / records[g].adapter_path)

    ref = eq5_reference(probe_dir, objective, sel_cfg, seed, datasets, group_ids)
    cases = build_cases(group_ids, scales, ref.a_free, ref.sets, pair_scale, pairs)
    return Plan(ref, cases, frames, labels, {g: probe_dir / records[g].adapter_path for g in group_ids},
                saved_u0, saved_q, int(seed), steps.pop(), sha)


# --- GPU stage ----------------------------------------------------------------------------

def _save_stacks(path: Path, stacks: dict[str, TargetStack] | None) -> None:
    payload = {"nonfinite": np.array(stacks is None)}
    for name, stack in (stacks or {}).items():
        payload.update(stack.to_arrays(name))
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
    tmp.replace(path)


def _load_stacks(path: Path, frames: dict[str, list]) -> dict[str, TargetStack] | None:
    arrays = np.load(path)
    if bool(arrays["nonfinite"]):
        return None
    stacks = {s: TargetStack.from_arrays(arrays, s) for s in frames}
    for s, f in frames.items():
        if not np.array_equal(stacks[s].source_index, [int(a.info["source_index"]) for a in f]):
            raise ValueError(f"{path}: {s} frames differ from this check's frames")
    return stacks


class AdditivityRunner:
    """Loads every probe adapter of one seed into the model once, then predicts each case."""

    def __init__(self, model, calibration, frames: dict[str, list], adapters: dict[str, Path], out_dir):
        self.model, self.calibration, self.frames = model, calibration, frames
        self.out_dir = Path(out_dir)
        (self.out_dir / "cases").mkdir(parents=True, exist_ok=True)
        for path in adapters.values():
            model.load_adapters(path)  # one group per probe file: the others are untouched
        self._neutral()

    def _neutral(self) -> None:
        self.model.set_coefficients({g: 1.0 for g in self.model.group_ids()})
        self.model.activate([])

    def _predict(self) -> dict[str, TargetStack]:
        return {s: predict_stack(self.model, f, self.calibration) for s, f in self.frames.items()}

    def case_path(self, case: Case) -> Path:
        return self.out_dir / "cases" / f"{case.name}.npz"

    def u0(self) -> dict[str, TargetStack]:
        path = self.out_dir / "u0.npz"
        if not path.exists():
            self._neutral()
            _save_stacks(path, self._predict())
        return _load_stacks(path, self.frames)

    def run(self, case: Case) -> None:
        if self.case_path(case).exists():
            return
        try:
            self.model.set_coefficients(case.coefficients)
            self.model.activate(list(case.coefficients))
            try:
                stacks = self._predict()
            except FloatingPointError:  # a large a can push the model to non-finite outputs
                stacks = None
        finally:
            self._neutral()
        _save_stacks(self.case_path(case), stacks)

    def run_all(self, cases) -> tuple[dict[str, TargetStack], dict[str, dict | None]]:
        start = time.perf_counter()
        u0 = self.u0()
        todo = [c for c in cases if not self.case_path(c).exists()]
        print(f"U0 ready ({time.perf_counter() - start:.0f} s); {len(todo)} of {len(cases)} cases to run",
              flush=True)
        start = time.perf_counter()
        for i, case in enumerate(todo, 1):
            self.run(case)
            per = (time.perf_counter() - start) / i
            print(f"case {i}/{len(todo)} {case.name}: {per:.0f} s per case, "
                  f"ETA {per * (len(todo) - i) / 60:.0f} min", flush=True)
        return u0, load_cases(self.out_dir, cases, self.frames)


def load_cases(out_dir, cases, frames) -> dict[str, dict | None]:
    missing = [c.name for c in cases if not (Path(out_dir) / "cases" / f"{c.name}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"Unfinished cases in {out_dir}: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    return {c.name: _load_stacks(Path(out_dir) / "cases" / f"{c.name}.npz", frames) for c in cases}


# --- analysis (CPU) -----------------------------------------------------------------------

def _norm(x) -> float:
    return float(np.linalg.norm(x))


def _ratio(num: float, den: float) -> float:
    return num / den if den != 0 else (0.0 if num == 0 else math.inf)


def compare(delta, lin, residual, d, row_type) -> dict:
    """Actual change delta vs surrogate lin, D-weighted (see the module docstring)."""
    err, dl, dd = d * (delta - lin), d * lin, d * delta
    J_empty = float(np.sum((d * residual) ** 2))
    J_proxy = float(np.sum((d * (residual - lin)) ** 2))
    J_actual = float(np.sum((d * (residual - delta)) ** 2))
    return {
        "rel_error": _ratio(_norm(err), _norm(dl)),
        "norm_ratio": _ratio(_norm(dd), _norm(dl)),  # ||D delta|| / ||D lin||: magnitude
        "cosine": float(dd @ dl / (_norm(dd) * _norm(dl))) if _norm(dd) and _norm(dl) else math.nan,
        "rel_error_by_row_type": {name: _ratio(_norm(err[row_type == t]), _norm(dl[row_type == t]))
                                  for t, name in ROW_NAMES.items() if np.any(row_type == t)},
        "J_empty": J_empty, "J_proxy": J_proxy, "J_actual": J_actual,
        "J_gap": (J_actual - J_proxy) / J_empty if J_empty else math.nan,  # in units of J(U0)
    }


def _worst(metrics: dict | None) -> float:
    return math.inf if metrics is None else max(m["rel_error"] for m in metrics.values())


def analyse(plan: Plan, u0: dict[str, TargetStack], preds: dict[str, dict | None], objective,
            tolerance: float = DEFAULT_TOLERANCE) -> dict:
    subsets, ref, cases = list(plan.frames), plan.ref, plan.cases
    for s in subsets:
        u0[s].assert_aligned(plan.labels[s])
    d = {s: objective.row_weights(plan.labels[s]) for s in subsets}
    r = {s: plan.labels[s].values - u0[s].values for s in subsets}
    types = {s: plan.labels[s].row_type for s in subsets}

    q = {}
    for g in ref.group_ids:
        unit = preds[_single(cases, g, 1.0).name]
        if unit is None:
            raise FloatingPointError(f"{g}: non-finite prediction at a = 1")
        q[g] = {s: unit[s].values - u0[s].values for s in subsets}

    metrics = {}
    for c in cases:
        p = preds[c.name]
        metrics[c.name] = None if p is None else {
            s: compare(p[s].values - u0[s].values, sum(a * q[g][s] for g, a in c.coefficients.items()),
                       r[s], d[s], types[s]) for s in subsets}

    reproduction = {
        "u0": {s: {"max_abs_diff": float(np.max(np.abs(u0[s].values - plan.saved_u0[s].values))),
                   "rel_to_residual": _ratio(_norm(d[s] * (u0[s].values - plan.saved_u0[s].values)),
                                             _norm(d[s] * r[s]))} for s in subsets},
        "q": {g: {s: _ratio(_norm(d[s] * (q[g][s] - plan.saved_q[g][s].values)),
                            _norm(d[s] * plan.saved_q[g][s].values)) for s in subsets}
              for g in ref.group_ids},
    }

    fit_subset = ref.fit_set[0] if len(ref.fit_set) == 1 and ref.fit_set[0] in subsets else None
    groups = {}
    for g in ref.group_ids:
        singles = sorted((c.coefficients[g], c) for c in cases if c.kind == "single" and g in c.coefficients)
        errors = {a: _worst(metrics[c.name]) for a, c in singles}
        validated = None
        for a, _ in singles:
            if errors[a] > tolerance:
                break
            validated = a
        J = {s: {_fmt(a): None if metrics[c.name] is None else metrics[c.name][s]["J_actual"]
                 for a, c in singles} for s in subsets}
        J_proxy = {s: {_fmt(a): None if metrics[c.name] is None else metrics[c.name][s]["J_proxy"]
                       for a, c in singles} for s in subsets}
        lowest = {s: min(((v, float(a)) for a, v in J[s].items() if v is not None), default=(None, None))[1]
                  for s in subsets}
        upper = ref.upper_bound
        groups[g] = {
            "a_star": ref.a_star[g], "a_free": ref.a_free[g],
            "at_upper_bound": upper is not None and ref.a_star[g] >= upper * (1 - 1e-9),
            "max_rel_error": {_fmt(a): e for a, e in errors.items()},
            "validated_up_to": validated,  # largest tested a with every tested a' <= a within tolerance
            "first_failure": next(([a, e] for a, e in errors.items() if e > tolerance), None),
            "largest_tested": singles[-1][0],
            "J_actual": J, "J_proxy": J_proxy, "lowest_J_actual_at": lowest,
        }

    pairs = []
    for c in (c for c in cases if c.kind == "pair"):
        (g, a), (h, _) = c.coefficients.items()
        row = {"groups": [g, h], "scale": a, "max_rel_error": _worst(metrics[c.name]),
               "max_overlap_error": math.inf, "by_subset": {}}
        mp, mg, mh = metrics[c.name], metrics[_single(cases, g, a).name], metrics[_single(cases, h, a).name]
        if mp is not None and mg is not None and mh is not None:
            for s in subsets:
                gain = {k: (mg[s]["J_empty"] - mg[s][k]) + (mh[s]["J_empty"] - mh[s][k]) for k in ("J_proxy", "J_actual")}
                overlap = {k: gain[k] - (mp[s]["J_empty"] - mp[s][k]) for k in ("J_proxy", "J_actual")}
                row["by_subset"][s] = {
                    "rel_error": mp[s]["rel_error"], "cosine": mp[s]["cosine"],
                    "overlap_proxy": overlap["J_proxy"], "overlap_actual": overlap["J_actual"],
                    "overlap_proxy_fraction": _ratio(overlap["J_proxy"], gain["J_proxy"]),
                    "overlap_actual_fraction": _ratio(overlap["J_actual"], gain["J_actual"]),
                    # error of the proxy overlap, in units of the two single gains it is subtracted from
                    "overlap_error": _ratio(abs(overlap["J_actual"] - overlap["J_proxy"]), abs(gain["J_proxy"]))}
            row["max_overlap_error"] = max(m["overlap_error"] for m in row["by_subset"].values())
        pairs.append(row)

    sets = []
    for c in (c for c in cases if c.kind == "set"):
        m = metrics[c.name]
        sets.append({"labels": list(c.labels), "coefficients": c.coefficients,
                     "max_rel_error": _worst(m),
                     "J_selector_dev_selection_code": {lab: ref.J_selector_dev.get(lab) for lab in c.labels},
                     "by_subset": None if m is None else {
                         s: {k: m[s][k] for k in ("rel_error", "cosine", "norm_ratio", "J_empty",
                                                  "J_proxy", "J_actual", "J_gap")} for s in subsets}})

    report = {
        "settings": {"tolerance": tolerance, "tolerance_source": "[proposed] IDL §4.3 gives no number",
                     "probe_seed": plan.probe_seed, "probe_steps": plan.probe_steps,
                     "upper_bound": ref.upper_bound, "fit_set": ref.fit_set, "fit_subset": fit_subset,
                     "ridge_lambda_effective": ref.ridge_lambda_effective,
                     "frames": {s: len(f) for s, f in plan.frames.items()}},
        "reproduction": reproduction,
        "eq5": asdict(ref),
        "groups": groups, "pairs": pairs, "sets": sets,
        "cases": [{"name": c.name, "kind": c.kind, "coefficients": c.coefficients, "labels": list(c.labels),
                   "nonfinite": preds[c.name] is None, "metrics": metrics[c.name]} for c in cases],
    }
    report["recommendations"] = recommend(report)
    return _json_safe(report)


def recommend(report: dict) -> list[str]:
    """Plain-language advice about a. Advice only: nothing in Eq. 5 or the config changes."""
    st, tol = report["settings"], report["settings"]["tolerance"]
    upper = st["upper_bound"]
    bound = "no upper bound" if upper is None else f"upper bound {upper:g}"
    lines = []

    worst_q = max(v for per in report["reproduction"]["q"].values() for v in per.values())
    if worst_q > REPRODUCTION_WARN:
        lines.append(f"Reproduction: the loaded probe adapters give q_g that differ from the saved q_g by "
                     f"up to {worst_q:.1%} (D-weighted). Selection used the saved q_g; differences of that "
                     f"size come from the device or code version, not from nonlinearity.")

    for g, s in report["groups"].items():
        t, a_star, a_free = s["validated_up_to"], s["a_star"], s["a_free"]
        if t is None:
            a_bad, e_bad = s["first_failure"]
            valid = f"the linear surrogate already fails at a = {a_bad:g} (error {e_bad:.2f})"
        elif s["first_failure"] is None:
            valid = f"linear within tolerance at every tested a (up to {s['largest_tested']:g})"
        else:
            a_bad, e_bad = s["first_failure"]
            valid = f"linear within tolerance up to a = {t:g} (error {e_bad:.2f} at a = {a_bad:g})"
        if s["at_upper_bound"] and a_free > upper:
            if t is not None and a_free <= t:
                verdict = ("a* sits on the bound although the surrogate still holds at the unbounded a: "
                           "a larger upper bound is supported for this group")
            else:
                verdict = ("a* sits on the bound and the unbounded a lies outside the validated range: "
                           "dropping the bound would extrapolate the surrogate; keep a bound inside the "
                           "validated range, or make the probe responses larger (longer probes)")
        elif t is not None and a_star <= t:
            verdict = "a* lies inside the validated range"
        else:
            verdict = "a* lies OUTSIDE the validated range: the Eq. 5 gain of this group is not reliable"
        lines.append(f"{g}: a* = {a_star:.3g} ({bound}), unbounded a = {a_free:.3g}; {valid}. {verdict}.")

    validated = {g: s["validated_up_to"] for g, s in report["groups"].items()}
    if all(v is not None for v in validated.values()):
        lines.append(f"Largest upper bound validated for every group: a <= {min(validated.values()):g} "
                     f"(per group: {', '.join(f'{g} {v:g}' for g, v in validated.items())}). This is the "
                     f"range in which Eq. 5's linear model was checked, not a fitted optimum.")
    else:
        failing = [g for g, v in validated.items() if v is None]
        lines.append(f"{', '.join(failing)}: the surrogate fails below a = 1, so even the current Eq. 5 "
                     f"fit is outside the validated range for them.")

    fs = st["fit_subset"]
    if fs and upper is not None:
        past = [g for g, s in report["groups"].items()
                if s["lowest_J_actual_at"].get(fs) is not None and s["lowest_J_actual_at"][fs] > upper]
        if past:
            lines.append(f"On {fs} (the Eq. 5 fit set) the actual objective of {', '.join(past)} is lowest "
                         f"at a tested a above {upper:g}: the bound leaves real fit-set gain unused there "
                         f"(J_actual per a in report.json, groups.<g>.J_actual).")

    if report["pairs"]:
        scale = report["pairs"][0]["scale"]
        for key, what, ok_text, bad_text in (
                ("max_rel_error", "response error",
                 "the combined predictions are additive within tolerance",
                 "the combined predictions are NOT additive within tolerance"),
                ("max_overlap_error", "overlap error (units of the summed single gains)",
                 "the overlaps Eq. 5 computes from q_g match the combined model",
                 "the overlaps Eq. 5 computes from q_g do NOT match the combined model; "
                 "FA-JOINT's overlap subtraction is unreliable for these pairs")):
            worst = max(report["pairs"], key=lambda p: p[key])
            failing = [f"{'+'.join(p['groups'])} {p[key]:.2f}" for p in report["pairs"] if p[key] > tol]
            if not failing:
                lines.append(f"Pairs at a = {scale:g}, {what}: largest {worst[key]:.3f} "
                             f"({'+'.join(worst['groups'])}); {ok_text}.")
            else:
                lines.append(f"Pairs at a = {scale:g}, {what} above {tol:g}: {', '.join(failing)}; {bad_text}.")

    for row in report["sets"]:
        name = " = ".join(row["labels"])
        coeffs = ", ".join(f"{g} {a:.3g}" for g, a in row["coefficients"].items())
        if row["by_subset"] is None:
            lines.append(f"{name} ({coeffs}): non-finite predictions; the surrogate is meaningless there.")
            continue
        gaps = ", ".join(f"{s} {m['J_gap']:+.2%}" for s, m in row["by_subset"].items())
        ok = "holds" if row["max_rel_error"] <= tol else "FAILS"
        lines.append(f"{name} ({coeffs}): error {row['max_rel_error']:.3f}, surrogate {ok}; "
                     f"J_actual - J_proxy in units of J(U0): {gaps}.")

    lines.append("Nothing in Eq. 5, the selection code or the config was changed. A different bound on a "
                 "is a protocol change: fix it before the probes it applies to and report it "
                 "(config selection.report_bound_hits: never re-tune on bound hits).")
    return lines


def _json_safe(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.generic):
        return _json_safe(x.item())
    return x


def _f(x, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def print_report(report: dict) -> None:
    st = report["settings"]
    print(f"\nAdditivity check: probe seed {st['probe_seed']}, {st['probe_steps']} probe updates, "
          f"tolerance {st['tolerance']:g}; frames " + ", ".join(f"{s} {n}" for s, n in st["frames"].items()))
    u0 = report["reproduction"]["u0"]
    q = report["reproduction"]["q"]
    print("reproduction: U0 max |diff| " + ", ".join(f"{s} {v['max_abs_diff']:.1e}" for s, v in u0.items())
          + f"; q_g max rel diff {max(v for p in q.values() for v in p.values()):.1e}")
    print("\nsingle groups: max rel_error over subsets at each a ('-' = a = 1 defines q_g)")
    for g, s in report["groups"].items():
        errs = "  ".join(f"a={a}:{'-' if float(a) == 1.0 else ('nan' if e is None else f'{e:.3f}')}"
                         for a, e in s["max_rel_error"].items())
        v = s["validated_up_to"]
        print(f"  {g:8s} a*={s['a_star']:.3g} a_free={s['a_free']:.3g} validated<= "
              f"{'none' if v is None else f'{v:g}'} | {errs}")
    if report["pairs"]:
        print("\npairs: rel_error | overlap as a fraction of the summed single gains, proxy vs actual")
        for p in report["pairs"]:
            parts = [f"{s} {_f(m['rel_error'], '.3f')} | {_f(m['overlap_proxy_fraction'], '+.2f')} vs "
                     f"{_f(m['overlap_actual_fraction'], '+.2f')}" for s, m in p["by_subset"].items()]
            print(f"  {'+'.join(p['groups']):18s} " + ("; ".join(parts) or "non-finite"))
    print("\nrecommendations about a:")
    for line in report["recommendations"]:
        print(f"  - {line}")


# --- command line -------------------------------------------------------------------------

def main(argv=None) -> None:
    import argparse

    import yaml

    from .data import REPO_ROOT, load_datasets
    from .LoRA import AdaptedUMA, LoRAConfig
    from .objective import objective_from_config
    from .utils.runtime import file_sha256, git_commit, seed_everything, select_device

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/adapter_selection.yaml")
    parser.add_argument("--checkpoint", type=Path, help="required unless --report-only")
    parser.add_argument("--probes", type=Path, required=True, help="probes.py output with saved adapters")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="probe seed (default: probe.seeds[0])")
    parser.add_argument("--scales", nargs="+", type=float, default=list(DEFAULT_SCALES))
    parser.add_argument("--pair-scale", type=float, default=1.0)
    parser.add_argument("--no-pairs", action="store_true")
    parser.add_argument("--subsets", nargs="+", default=list(DEFAULT_SUBSETS), choices=Q_SUBSETS)
    parser.add_argument("--max-dev-frames", type=int, help="check a seeded subsample of selector_dev")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--device", default=None, help="default: cuda when available")
    parser.add_argument("--report-only", action="store_true", help="rebuild report.json from finished cases")
    args = parser.parse_args(argv)
    if not args.report_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --report-only")

    cfg = yaml.safe_load(args.config.read_text())
    sel_cfg, groups = cfg["selection"], list(cfg["adapters"]["groups"])
    seed = args.seed if args.seed is not None else int(cfg["probe"]["seeds"][0])
    seed_everything(seed)
    probe_manifest = args.probes / "manifest.json"
    if probe_manifest.exists():
        pm = json.loads(probe_manifest.read_text())
        if pm["inputs_sha256"]["checkpoint"] != cfg["model"]["checkpoint_sha256"]:
            raise ValueError("The probes were run on another checkpoint than --config locks")
        if pm["probe"] != cfg["probe"]:
            raise ValueError(f"The probes were run with a different probe section than {args.config}")

    objective, calibration = objective_from_config(cfg["objective"])
    fit_set = sel_cfg.get("fit_sets", [["probe_pool"]])[0]
    datasets = load_datasets(sorted(set(args.subsets) | set(fit_set) | {"selector_dev"}))
    plan = make_plan(args.probes, objective, sel_cfg, seed, groups, datasets, args.subsets, args.scales,
                     args.pair_scale, not args.no_pairs, args.max_dev_frames, int(cfg["data"]["split_seed"]))

    out = args.out
    (out / "cases").mkdir(parents=True, exist_ok=True)
    manifest = json.loads(json.dumps({
        "config": str(args.config), "config_sha256": file_sha256(args.config),
        "checkpoint_sha256": cfg["model"]["checkpoint_sha256"],
        "probe_dir": str(args.probes), "probe_seed": seed, "probe_steps": plan.probe_steps,
        "inputs_sha256": plan.inputs_sha256,
        "frames": {s: [int(a.info["source_index"]) for a in f] for s, f in plan.frames.items()},
        "cases": [asdict(c) for c in plan.cases],
    }))
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if {k: old.get(k) for k in manifest} != manifest:
            raise ValueError(f"{out} was written with different inputs, frames or cases; use a new --out")

    if args.report_only:
        u0 = _load_stacks(out / "u0.npz", plan.frames)
        preds = load_cases(out, plan.cases, plan.frames)
    else:
        checkpoint_sha = file_sha256(args.checkpoint)
        if checkpoint_sha != cfg["model"]["checkpoint_sha256"]:
            raise ValueError(f"{args.checkpoint}: sha256 {checkpoint_sha} is not the locked checkpoint")
        device = args.device or str(select_device())
        if not manifest_path.exists():
            manifest_path.write_text(json.dumps({**manifest, "git_commit": git_commit(), "device": device},
                                                indent=2) + "\n")
        model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config),
                                           device=device, task=cfg["model"]["task"])
        if list(model.group_ids()) != groups:
            raise ValueError("Adapter groups differ from the config")
        print(f"{len(plan.cases)} cases on " + ", ".join(f"{s} ({len(f)} frames)" for s, f in plan.frames.items()),
              flush=True)
        u0, preds = AdditivityRunner(model, calibration, plan.frames, plan.adapters, out).run_all(plan.cases)

    report = analyse(plan, u0, preds, objective, args.tolerance)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print_report(report)
    print(f"\nreport: {out / 'report.json'}")


if __name__ == "__main__":
    main()
