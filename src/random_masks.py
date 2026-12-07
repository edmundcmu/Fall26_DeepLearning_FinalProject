"""Random LoRA masks for many adapter groups (IDL Table 2, Random). CPU only.

Random trains n_random_masks distinct inclusion-maximal feasible masks: group sets within the
parameter budget to which no further group can be added. Two predeclared ways to draw them
(config selection.random_mask_method, or --method), both a valid Random control:
  maximal_uniform    uniform over the maximal masks, the population of the six-group Random
                     suite (src.selection.RandomMaskSampler lists every subset; with thirty
                     groups there are 2^30, so here the masks are drawn without listing them).
                     Masks are named Random_0k.
  random_order_fill  src.selection.RandomMaskSampler's: visit the groups in a random order and
                     add each one that still fits. Maximal, but not uniform: a mask reachable by
                     more orders is likelier. Masks are named RandomFill_0k.

Groups of equal cost are interchangeable: whether a mask fits the budget, and whether it is
maximal, depends only on how many groups of each cost it holds (its type). The population is
therefore listed by type, prod(class size + 1) candidates (1,331 for thirty groups in three
cost classes), each holding prod C(class size, count) masks. One draw, with
rng = random.Random(random_mask_seed):
    k    = rng.randrange(N)                       N = number of maximal masks
    type = the first type whose cumulative mask count exceeds k
    per cost class, rng.sample(the class's groups, the type's count)
so every maximal mask has probability (masks of its type / N) * prod 1 / C(size, count) = 1 / N
(maximal_uniform). Draws repeat until n_random_masks distinct masks are found. The manifest
lists the population by type for either method.

    python -m src.random_masks --config configs/adapter_selection_30g_L1000.yaml \
        --costs <probes out>/manifest.json --out experiments_30groups/random_lora_30g [--check]
    python -m src.random_masks --config configs/adapter_selection_30g_L1000.yaml \
        --costs <probes out>/manifest.json --out experiments_30groups/random_lora_30g_fill \
        --method random_order_fill

--costs is the manifest.json that src.probes writes before its first probe (the real
adapters' trainable_params; --u0-only is enough). It holds no probe response.

--budget (default: config selection.parameter_budget) draws the masks for another parameter
count, with the same seed and count of masks: the Random control of a comparison at a tighter
budget (src.selection --budget, src.train --budget). --check takes the same --budget.
    python -m src.random_masks --costs <probes out>/manifest.json --budget 17152 \
        --out experiments_30groups/random_lora_30g_b17152

Output (never overwritten): mask_manifest.json (method, seed, population, types, masks) and
one <name>.json per mask in the selection-result format that src.train --mask reads; src.train
checks its parameter count against the model. src.selection --random-manifest reads the
manifest, checks that it reproduces and scores its masks. Draw and commit the masks before any
probe response of the protocol is inspected. --check draws again and compares with --out.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_TYPES = 10**6  # candidate types to scan; prod(class size + 1)

METHODS = ("maximal_uniform", "random_order_fill")  # config selection.random_mask_method
NAME_PREFIX = {"maximal_uniform": "Random", "random_order_fill": "RandomFill"}
ALGORITHMS = {
    "maximal_uniform": (
        "uniform over inclusion-maximal feasible masks: k = random.Random(seed).randrange(N), "
        "the type (groups per cost class) whose cumulative mask count first exceeds k, then "
        "rng.sample of that many groups from each cost class in config order; repeated until "
        "the masks are distinct (src.random_masks)"),
    "random_order_fill": (
        "src.selection.RandomMaskSampler.predeclare(method='random_order_fill'): per mask, visit "
        "the groups in a random.Random(seed) order and add each one that still fits "
        "(inclusion-maximal, not uniform); repeats redrawn"),
}


@dataclass(frozen=True)
class MaskType:
    counts: tuple[int, ...]  # groups taken from each cost class
    params: int              # trainable parameters of every mask of this type
    masks: int               # number of masks of this type


def cost_classes(group_ids, costs: dict[str, int]) -> list[tuple[int, list[str]]]:
    """(cost, groups) per distinct cost, in order of first appearance; groups in config order."""
    classes: dict[int, list[str]] = {}
    for g in group_ids:
        classes.setdefault(int(costs[g]), []).append(g)
    return list(classes.items())


def maximal_types(classes, budget: int) -> list[MaskType]:
    """Every type of inclusion-maximal mask within the budget (the empty mask excluded)."""
    sizes = [len(members) for _, members in classes]
    costs = [c for c, _ in classes]
    if math.prod(s + 1 for s in sizes) > MAX_TYPES:
        raise ValueError("Too many distinct group costs to list the mask types")
    out = []
    for counts in itertools.product(*(range(s + 1) for s in sizes)):
        total = sum(k * c for k, c in zip(counts, costs))
        if total == 0 or total > budget:
            continue
        if any(k < s and total + c <= budget for k, s, c in zip(counts, sizes, costs)):
            continue  # a group of some class still fits: not maximal
        out.append(MaskType(tuple(counts), total, math.prod(math.comb(s, k) for s, k in zip(sizes, counts))))
    return out


def _draw_one(rng: random.Random, classes, types: list[MaskType], population: int):
    k = rng.randrange(population)
    for t in types:
        if k < t.masks:
            break
        k -= t.masks
    groups = []
    for (_, members), n in zip(classes, t.counts):
        groups.extend(rng.sample(members, n))
    return t, groups


def _order_fill(group_ids, costs, budget, seed, n_masks) -> tuple[list[list[str]], None]:
    """random_order_fill masks, drawn by the one implementation in src.selection."""
    import numpy as np

    from .selection import RandomMaskSampler

    manifest = RandomMaskSampler.predeclare(group_ids, np.array([int(costs[g]) for g in group_ids]),
                                            budget, seed, n_masks, method="random_order_fill")
    return [run["groups"] for run in manifest["runs"]], None


def draw_masks(group_ids, costs: dict[str, int], budget: int, seed: int, n_masks: int,
               method: str = "maximal_uniform") -> dict:
    """The mask manifest: population by type and n_masks distinct draws of `method`."""
    if method not in METHODS:
        raise ValueError(f"random_mask_method must be one of {METHODS}")
    group_ids = list(group_ids)
    classes = cost_classes(group_ids, costs)
    types = maximal_types(classes, budget)
    population = sum(t.masks for t in types)
    if not 0 < n_masks <= population:
        raise ValueError(f"Cannot draw {n_masks} distinct masks from {population}")
    order = {g: i for i, g in enumerate(group_ids)}
    if method == "random_order_fill":
        drawn, draws = _order_fill(group_ids, costs, budget, seed, n_masks)
    else:
        rng = random.Random(seed)
        drawn, seen, draws = [], set(), 0
        while len(drawn) < n_masks:
            _, groups = _draw_one(rng, classes, types, population)
            draws += 1
            groups.sort(key=order.__getitem__)
            if tuple(groups) not in seen:
                seen.add(tuple(groups))
                drawn.append(groups)
    masks = []
    for i, groups in enumerate(drawn, 1):
        assert groups == sorted(groups, key=order.__getitem__)
        counts = [sum(g in members for g in groups) for _, members in classes]
        masks.append({"name": f"{NAME_PREFIX[method]}_{i:02d}", "groups": groups,
                      "trainable_parameters": sum(int(costs[g]) for g in groups), "counts": counts})
    return {
        "method": method, "mask_sampling_seed": int(seed), "algorithm": ALGORITHMS[method],
        "budget": int(budget), "group_costs": {g: int(costs[g]) for g in group_ids},
        "cost_classes": [{"cost": c, "groups": members} for c, members in classes],
        "population": population, "types": [asdict(t) for t in types],
        "draws": draws, "masks": masks,
    }


def protocol_sha256(cfg: dict) -> str:
    """The protocol hash src.probes writes into its manifest.json."""
    from .probes import _protocol

    return hashlib.sha256(json.dumps(_protocol(cfg), sort_keys=True).encode()).hexdigest()


def costs_from_probe_manifest(path, cfg: dict) -> dict[str, int]:
    """trainable_params per group from a src.probes manifest of this very protocol."""
    manifest = json.loads(Path(path).read_text())
    groups = list(cfg["adapters"]["groups"])
    if manifest["protocol_sha256"] != protocol_sha256(cfg):
        raise ValueError(f"{path} was written under another protocol (data / model / objective / "
                         "adapters / probe sections) than this config")
    if manifest["groups"] != groups:
        raise ValueError(f"{path}: groups differ from the config")
    return {g: int(manifest["trainable_params"][g]) for g in groups}


def write_masks(manifest: dict, out_dir, group_ids) -> list[Path]:
    """mask_manifest.json plus one selection result per mask; refuses to overwrite."""
    from .selection import SelectionResult
    from .utils.runtime import file_sha256

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "mask_manifest.json"] + [out / f"{m['name']}.json" for m in manifest["masks"]]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(f"Masks are never overwritten: {existing}")
    with paths[0].open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    sha = file_sha256(paths[0])
    for mask, path in zip(manifest["masks"], paths[1:]):
        SelectionResult(
            method=mask["name"], group_ids=mask["groups"],
            mask=[int(g in mask["groups"]) for g in group_ids],
            total_params=mask["trainable_parameters"], budget=manifest["budget"],
            coefficients={}, J_selector_dev=None, J_empty=None, fit_set=[], probe_seed=None,
            log=[{**mask, "sampler": "src.random_masks", "method": manifest["method"],
                  "mask_sampling_seed": manifest["mask_sampling_seed"],
                  "population": manifest["population"]}],
            inputs_sha256={"mask_manifest.json": sha}).to_json(path)
    return paths


DRAW_KEYS = ("method", "mask_sampling_seed", "algorithm", "budget", "group_costs", "cost_classes",
             "population", "types", "draws", "masks")


def verify_manifest(manifest: dict, group_ids, costs: dict[str, int], budget: int, seed: int,
                    n_masks: int, method: str | None = None) -> None:
    """Refuse a mask manifest that draw_masks does not reproduce exactly from these costs,
    budget, seed and count; method defaults to the manifest's own."""
    method = method or manifest.get("method", "maximal_uniform")
    again = json.loads(json.dumps(draw_masks(group_ids, costs, budget, seed, n_masks, method)))
    differ = [k for k in DRAW_KEYS if manifest.get(k) != again[k]]
    if differ:
        raise ValueError(f"the Random masks do not reproduce ({', '.join(differ)} differ)")


def main(argv=None) -> None:
    import argparse

    import yaml

    from .data import DEFAULT_CONFIG
    from .utils.runtime import file_sha256, git_commit

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="default: src.data.DEFAULT_CONFIG (thirty groups)")
    parser.add_argument("--costs", type=Path, required=True, help="manifest.json written by src.probes")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the masks")
    parser.add_argument("--method", choices=METHODS,
                        help="default: config selection.random_mask_method (maximal_uniform if absent); "
                             "with --check, the method recorded in --out")
    parser.add_argument("--budget", type=int,
                        help="parameter budget of the masks (default: config selection.parameter_budget); "
                             "another value is the Random control of a comparison at that budget")
    parser.add_argument("--check", action="store_true", help="draw again and compare with --out")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    sel, groups = cfg["selection"], list(cfg["adapters"]["groups"])
    costs = costs_from_probe_manifest(args.costs, cfg)
    budget, seed, n = int(sel["parameter_budget"]), int(sel["random_mask_seed"]), int(sel["n_random_masks"])
    if args.budget is not None:
        if args.budget <= 0:
            raise ValueError("--budget must be positive")
        budget = args.budget

    if args.check:
        old = json.loads((args.out / "mask_manifest.json").read_text())
        try:
            verify_manifest(old, groups, costs, budget, seed, n, args.method)
        except ValueError as err:
            raise ValueError(f"{args.out}: {err}") from None
        print(f"{args.out}: reproduced, {len(old['masks'])} {old['method']} masks")
        return

    method = args.method or sel.get("random_mask_method", "maximal_uniform")
    manifest = json.loads(json.dumps(draw_masks(groups, costs, budget, seed, n, method)))  # as read back

    manifest.update({"config": str(args.config), "config_sha256": file_sha256(args.config),
                     "costs_file": str(args.costs), "costs_sha256": file_sha256(args.costs),
                     "git_commit": git_commit()})
    write_masks(manifest, args.out, groups)
    print(f"{method} at budget {budget:,}; population: {manifest['population']:,} maximal masks in "
          f"{len(manifest['types'])} types; {manifest['draws'] or 'n/a'} draws")
    for mask in manifest["masks"]:
        print(f"  {mask['name']}: {mask['trainable_parameters']:,} parameters, "
              f"counts {mask['counts']}: {' '.join(mask['groups'])}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
