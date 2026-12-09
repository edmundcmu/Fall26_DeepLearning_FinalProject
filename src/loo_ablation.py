"""Full-LoRA leave-one-out (LOO) ablation + knapsack: the tight-budget fallback (prereg addendum A4).

Predeclared in docs/PREREG_TIGHT_BUDGET.md; how to run it is in docs/TIGHT_BUDGET.md.

    ablate  (GPU, one model load, 31 selector_dev evaluations of ~40 s each)
            Load the trained Full LoRA adapters into the thirty-group model (by site name, so a
            six-group Full LoRA file works: both cover exactly the same sites), score all thirty
            groups on, then each group g switched off (its coefficient set to 0, i.e. B_g A_g
            removed). delta_H[g] = H-force MAE without g - H-force MAE with every group.
            Written after every evaluation; a rerun skips the groups already done.
    select  (CPU, seconds) The inclusion-maximal mask within the config budget with the largest
            sum of delta_H. Groups of one role cost the same, so per mask type (groups taken per
            cost class) the best mask takes the largest delta_H in each class; the best type wins.
            Ties: larger sum, then more parameters, then config order. Writes a selection
            result that src.train --mask reads (method "LOO-Knapsack").

The mask is trained from scratch like every other mask (seed 41, 27,000 updates).

    python -m src.loo_ablation ablate --checkpoint <uma-m-1p1.pt> \\
        --config configs/adapter_selection_30g_L1000.yaml \\
        --adapters <Full LoRA final_adapters.pt> --out runs/loo_full_lora

The adapters must be the Full LoRA's final_adapters.pt (check_final_adapters): best_adapters.pt is
chosen on checkpoint_val, which a selection must not see.
    python -m src.loo_ablation select --loo runs/loo_full_lora/loo.json \\
        --config configs/adapter_selection_30g_L1000_b10.yaml --costs runs/probes_30g_L1000/manifest.json \\
        --out experiments_30groups/loo_b10
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

METHOD = "LOO-Knapsack"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_final_adapters(path, cfg: dict) -> dict:
    """The metadata of path if it is a run's final_adapters.pt: written after the last update
    (step = final_training.max_updates) and not chosen on checkpoint_val (no val_loss, which
    src.train writes only into best_adapters.pt). Selection must not see checkpoint_val."""
    import torch

    meta = torch.load(path, map_location="cpu", weights_only=True).get("metadata", {})
    if "val_loss" in meta:
        raise ValueError(f"{path} was chosen on checkpoint_val (best_adapters.pt); use final_adapters.pt")
    last = int(cfg["final_training"]["max_updates"])
    if meta.get("step") != last:
        raise ValueError(f"{path}: written at step {meta.get('step')}, not after the last update {last}")
    return meta


def load_full_lora(model, path) -> dict:
    """Copy every site's LoRA A and B from a Full LoRA adapter file; activate all groups at a = 1."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["state"]
    if any(abs(float(a) - 1.0) > 1e-12 for a in payload.get("coefficients", {}).values()):
        raise ValueError(f"{path}: coefficients other than 1; not a plain trained adapter file")
    used = set()
    with torch.no_grad():
        for g, layers in model.layers.items():
            for layer in layers:
                for part in ("lora_A", "lora_B"):
                    key = f"{layer.site}.{part}"
                    if key not in state:
                        raise KeyError(f"{path} has no {key}: it does not cover group {g}")
                    getattr(layer, part).copy_(state[key])
                    used.add(key)
    if set(state) != used:
        raise ValueError(f"{path} holds sites this config does not: {sorted(set(state) - used)[:3]} ...")
    groups = list(model.layers)
    model.set_coefficients({g: 1.0 for g in groups})
    model.activate(groups)
    return payload.get("metadata", {})


def best_mask(delta: dict[str, float], groups: list[str], costs: dict[str, int], budget: int):
    """(groups in config order, sum of delta, type counts) of the best inclusion-maximal mask."""
    from .random_masks import cost_classes, maximal_types

    classes = cost_classes(groups, costs)
    position = {g: i for i, g in enumerate(groups)}
    best = None
    for t in maximal_types(classes, budget):
        chosen = []
        for (_, members), k in zip(classes, t.counts):
            chosen += sorted(members, key=lambda g: (-delta[g], position[g]))[:k]
        total = sum(delta[g] for g in chosen)
        key = (-total, -t.params, sorted(position[g] for g in chosen))
        if best is None or key < best[0]:
            best = (key, sorted(chosen, key=position.get), total, list(t.counts))
    return best[1], best[2], best[3]


def ablate(args) -> None:
    import time

    import torch
    import yaml

    from .data import load_dataset
    from .evaluate import evaluate_model
    from .LoRA import AdaptedUMA, LoRAConfig
    from .objective import objective_from_config
    from .short_runs import scores
    from .utils.runtime import file_sha256, seed_everything, select_device

    if args.dataset == "test":
        raise ValueError("the test set is sealed")
    cfg = yaml.safe_load(args.config.read_text())
    check_final_adapters(args.adapters, cfg)
    seed_everything(41)  # TF32 off, deterministic cuDNN, as src.evaluate
    device = args.device or str(select_device())
    if file_sha256(args.checkpoint) != cfg["model"]["checkpoint_sha256"]:
        raise ValueError(f"{args.checkpoint} is not the locked checkpoint")
    objective, calibration = objective_from_config(cfg["objective"])
    frames = load_dataset(args.dataset)
    model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config), device=device,
                                       task=cfg["model"]["task"])
    metadata = load_full_lora(model, args.adapters)
    groups = list(cfg["adapters"]["groups"])
    if list(model.layers) != groups:
        raise ValueError("model groups differ from the config groups")

    out_path = args.out / "loo.json"
    record = json.loads(out_path.read_text()) if out_path.is_file() else {
        "method": "full_lora_leave_one_out", "dataset": args.dataset, "adapters": str(args.adapters),
        "adapters_sha256": _sha(args.adapters), "adapter_metadata": metadata,
        "config": str(args.config), "config_sha256": _sha(args.config), "full": None, "groups": {}}
    if record["adapters_sha256"] != _sha(args.adapters):
        raise ValueError(f"{out_path} was made from other adapters")
    args.out.mkdir(parents=True, exist_ok=True)

    def run(label):
        start = time.perf_counter()
        metrics = evaluate_model(model, frames, calibration, objective)[0]
        print(f"{label}: H {metrics['forces']['H']['mae_eV_per_A']:.6f} eV/A "
              f"({time.perf_counter() - start:.0f} s)", flush=True)
        return {**scores(metrics), "eval_seconds": time.perf_counter() - start}

    def save():
        out_path.write_text(json.dumps(record, indent=2) + "\n")

    if record["full"] is None:
        record["full"] = run("all 30 groups")
        save()
    for g in groups:
        if g in record["groups"]:
            continue
        model.set_coefficients({g: 0.0})
        try:
            without = run(f"without {g}")
        finally:
            model.set_coefficients({g: 1.0})
        without["delta_H"] = without["H_force_mae"] - record["full"]["H_force_mae"]
        without["delta_Cu"] = without["Cu_force_mae"] - record["full"]["Cu_force_mae"]
        record["groups"][g] = without
        save()
    if device.startswith("cuda"):
        record["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
        save()


def select(args) -> None:
    import yaml

    from .random_masks import costs_from_probe_manifest

    cfg = yaml.safe_load(args.config.read_text())
    groups, budget = list(cfg["adapters"]["groups"]), int(cfg["selection"]["parameter_budget"])
    costs = costs_from_probe_manifest(args.costs, cfg)
    loo = json.loads(args.loo.read_text())
    missing = [g for g in groups if g not in loo["groups"]]
    if missing:
        raise ValueError(f"{args.loo}: no ablation for {missing}")
    delta = {g: float(loo["groups"][g]["delta_H"]) for g in groups}
    chosen, total, counts = best_mask(delta, groups, costs, budget)
    result = {
        "method": METHOD, "group_ids": chosen, "mask": [int(g in chosen) for g in groups],
        "total_params": sum(costs[g] for g in chosen), "budget": budget, "coefficients": {},
        "J_selector_dev": None, "J_empty": None, "fit_set": [], "probe_seed": None,
        "log": [{"score": "delta_H = selector_dev H-force MAE without the group - with all 30 groups",
                 "delta_H": delta, "sum_delta_H": total, "type_counts": counts,
                 "full_lora_H_force_mae": loo["full"]["H_force_mae"]}],
        "inputs_sha256": {"loo.json": _sha(args.loo), "costs": _sha(args.costs), "config": _sha(args.config)},
        "coefficient_upper_bound": None,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{METHOD}.json").open("x") as f:  # never overwritten: final training reads it
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"{METHOD}: {chosen} ({result['total_params']:,} of {budget:,}), sum delta_H {total:.6f}")


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.loo_ablation", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ablate")
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--config", type=Path, required=True, help="any thirty-group config (same adapters)")
    a.add_argument("--adapters", type=Path, required=True, help="trained Full LoRA adapters (.pt)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--dataset", default="selector_dev")
    a.add_argument("--device", default=None)
    s = sub.add_parser("select")
    s.add_argument("--loo", type=Path, required=True)
    s.add_argument("--config", type=Path, required=True, help="the budget config (b10 / b25)")
    s.add_argument("--costs", type=Path, required=True, help="src.probes manifest.json")
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    ablate(args) if args.cmd == "ablate" else select(args)


if __name__ == "__main__":
    main()
