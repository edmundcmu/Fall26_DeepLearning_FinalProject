"""Proxy validation (the gate before successive halving), on the nine half-budget masks.

Predeclared in docs/PREREG_TIGHT_BUDGET.md; how to run it is in docs/TIGHT_BUDGET.md.

    run      (GPU, ~3 GPU-h with --with-ceiling)
             proxy    each of the nine half-budget masks, seed 41, trained to 1,125 and then
                      resumed to 2,250 updates; the end-of-stage adapters are scored on
                      selector_dev. With seed 41 these are the first 1,125 / 2,250 updates of
                      the original final runs (src.short_runs), so checkpoint_val val_loss at
                      1,125 must reproduce the original log (reproducibility check).
             noise    RandomFill_01-03 again with seed 42, the project's only other seed (the
                      probe stability seed and the planned second training seed). GPU
                      non-determinism is covered by the reproducibility check: the seed-41
                      reruns must match the original logs at update 1,125.
             ceiling  (--final NAME=best_adapters.pt ...) the existing final adapters of the
                      nine runs scored on selector_dev, to compare with checkpoint_val.
    analyze  (CPU) Spearman of the short-run selector_dev H-force MAE against the final
             checkpoint_val H-force MAE (experiments_30groups/half_budget_reference.json), the
             within-mask / between-mask SD ratio, the ceiling, the reproducibility check, and
             the predeclared decision (PASS / PASS-1ep / UNDECIDED / FAIL / REPRO-ANOMALY).

    python -m src.proxy_validation run --checkpoint <uma-m-1p1.pt> --out runs/proxy_validation \\
        [--final FA-JOINT=runs/final_30g_s41/FA-JOINT/best_adapters.pt ...] [--jobs 2]
    python -m src.proxy_validation analyze --out runs/proxy_validation
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .short_runs import REPO_ROOT, Launcher, scores, spearman

CONFIG = REPO_ROOT / "configs/adapter_selection_30g_L1000.yaml"  # the half-budget protocol
REFERENCE = REPO_ROOT / "experiments_30groups/half_budget_reference.json"
STAGES = (1125, 2250)
SEED = 41
NOISE = [("RandomFill_01", 42), ("RandomFill_02", 42), ("RandomFill_03", 42)]  # seed 41 vs 42 per mask

# Predeclared thresholds (docs/PREREG_TIGHT_BUDGET.md, "Gate")
RHO_MIN = 0.5
NOISE_RATIO_MAX = 0.5
CEILING_MIN = 0.5
REPRO_MAX_REL = 0.01


def jobs(reference: dict) -> list[tuple[str, str, int]]:
    """(run name, mask name, seed) of every short run."""
    out = [(name, name, SEED) for name in reference["runs"]]
    out += [(f"{mask}_s{seed}", mask, seed) for mask, seed in NOISE]
    return out


def run(args) -> None:
    import sys

    reference = json.loads(args.reference.read_text())
    launcher = Launcher(args.checkpoint, args.config, python=args.python or sys.executable,
                        device=args.device, dry_run=args.dry_run)

    def one(job):
        run_name, mask_name, seed = job
        mask = REPO_ROOT / reference["runs"][mask_name]["mask"]
        for updates in STAGES:
            stage = launcher.train_to(args.out / "runs" / run_name, updates, seed, mask=mask)
            launcher.evaluate(Path(stage["adapters"]), "selector_dev",
                              args.out / "evals" / f"{run_name}_u{updates}", f"{run_name}_u{updates}")

    todo = jobs(reference)
    if args.jobs <= 1:
        for job in todo:
            one(job)
    else:
        with ThreadPoolExecutor(args.jobs) as ex:
            list(ex.map(one, todo))
    for spec in args.final:
        name, path = spec.split("=", 1)
        if name not in reference["runs"]:
            raise ValueError(f"--final {name}: not one of {list(reference['runs'])}")
        launcher.evaluate(Path(path), "selector_dev", args.out / "ceiling" / name, f"{name}_final")


def _metrics(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _val_loss_at(log: Path, step: int):
    if not log.is_file():
        return None
    for line in log.read_text().splitlines():
        row = json.loads(line)
        if row.get("step") == step and "val_loss" in row:
            return row["val_loss"]
    return None


def analyze(args) -> dict:
    import numpy as np

    reference = json.loads(args.reference.read_text())
    names = list(reference["runs"])
    final_h = {n: reference["runs"][n]["H_force_mae"] for n in names}

    def h(run_name, updates):
        s = scores(_metrics(args.out / "evals" / f"{run_name}_u{updates}" / "metrics.json"))
        return s.get("H_force_mae")

    result = {"n_masks": len(names), "stages": {}, "thresholds": {
        "rho_min": RHO_MIN, "noise_ratio_max": NOISE_RATIO_MAX, "ceiling_min": CEILING_MIN,
        "repro_max_rel": REPRO_MAX_REL}}
    for updates in STAGES:
        short = {n: h(n, updates) for n in names}
        have = [n for n in names if short[n] is not None]
        rho = spearman([short[n] for n in have], [final_h[n] for n in have]) if len(have) == len(names) else None
        between = float(np.std([short[n] for n in have], ddof=1)) if len(have) > 2 else None
        groups = {}
        for mask in sorted({m for m, _ in NOISE}):
            values = [short.get(mask)] + [h(f"{mask}_s{s}", updates) for m, s in NOISE if m == mask]
            if all(v is not None for v in values):
                groups[mask] = values
        within = float(math.sqrt(np.mean([np.var(v, ddof=1) for v in groups.values()]))) if groups else None
        result["stages"][str(updates)] = {
            "selector_dev_H": short, "spearman_vs_final_H": rho,
            "between_mask_sd": between, "within_mask_sd": within,
            "noise_ratio": (within / between) if (within is not None and between) else None,
            "seed_replicates": groups,
        }
    ceiling_h = {n: scores(_metrics(args.out / "ceiling" / n / "metrics.json")).get("H_force_mae") for n in names}
    have = [n for n in names if ceiling_h[n] is not None]
    result["ceiling"] = {"selector_dev_H_final": ceiling_h,
                         "spearman_selector_dev_vs_checkpoint_val": (
                             spearman([ceiling_h[n] for n in have], [final_h[n] for n in have])
                             if len(have) == len(names) else None)}
    repro = {}
    for n in names:
        new = _val_loss_at(args.out / "runs" / n / "training.jsonl", 1125)
        old = reference["runs"][n]["checkpoint_val_objective_by_step"]["1125"]
        repro[n] = None if new is None else abs(new - old) / abs(old)
    result["reproducibility_rel_diff_val_loss_1125"] = repro
    result["decision"] = decide(result)
    (args.out / "validation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("decision",)}, indent=2))
    for updates, s in result["stages"].items():
        print(f"u{updates}: rho {s['spearman_vs_final_H']}, noise ratio {s['noise_ratio']}")
    print(f"ceiling: {result['ceiling']['spearman_selector_dev_vs_checkpoint_val']}")
    return result


def decide(result: dict) -> dict:
    """The predeclared gate (docs/PREREG_TIGHT_BUDGET.md)."""
    repro = [v for v in result["reproducibility_rel_diff_val_loss_1125"].values() if v is not None]
    if repro and max(repro) > REPRO_MAX_REL:
        return {"outcome": "REPRO-ANOMALY", "action": "run the old methods; postpone SH until the code "
                "difference is found"}

    def ok(updates):
        s = result["stages"][str(updates)]
        rho, ratio = s["spearman_vs_final_H"], s["noise_ratio"]
        if rho is None or ratio is None:
            return None
        return rho >= RHO_MIN and ratio < NOISE_RATIO_MAX

    half, one = ok(STAGES[0]), ok(STAGES[1])
    if half is None or one is None:
        return {"outcome": "INCOMPLETE", "action": "finish the validation runs first"}
    if half:
        return {"outcome": "PASS", "action": "SH-27: rungs 1125, 3375, 10125; keep 9, 3"}
    if one:
        return {"outcome": "PASS-1ep", "action": "SH-18: --n-candidates 18 --rungs 2250 6750 20250 --keep 6 2"}
    ceiling = result["ceiling"]["spearman_selector_dev_vs_checkpoint_val"]
    if ceiling is None:
        return {"outcome": "INCOMPLETE", "action": "evaluate the final adapters on selector_dev (--final)"}
    if ceiling < CEILING_MIN:
        return {"outcome": "UNDECIDED", "action": "run SH-18 anyway (--n-candidates 18 --rungs 2250 6750 "
                "20250 --keep 6 2), labelled 'proxy not validated'"}
    return {"outcome": "FAIL", "action": "cancel SH; LOO-Knapsack becomes the primary new method; spend "
            "SH's slots on RandomFill_01-03 at both budgets"}


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.proxy_validation", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--config", type=Path, default=CONFIG)
    r.add_argument("--reference", type=Path, default=REFERENCE)
    r.add_argument("--final", nargs="*", default=[], metavar="NAME=PATH",
                   help="existing final best_adapters.pt per mask, for the ceiling check")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--device", default=None)
    r.add_argument("--python", default=None)
    r.add_argument("--dry-run", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args(argv)
    run(args) if args.cmd == "run" else analyze(args)


if __name__ == "__main__":
    main()
