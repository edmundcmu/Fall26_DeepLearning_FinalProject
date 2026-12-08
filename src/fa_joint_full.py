"""FA-JOINT-Full: FA-JOINT's selection on Full-LoRA per-group responses (tight-budget primary method).

Predeclared in docs/PREREG_TIGHT_BUDGET.md; how to run it is in docs/TIGHT_BUDGET.md.

FA-JOINT failed at half budget because of its responses, not its selection rule: each probe trains
one group alone for 1,000 updates on 50 frames, the thirty responses were nearly collinear (88% of
the squared norm in one direction) and J(S) did not rank the final runs (Spearman -0.15).
FA-JOINT-Full keeps the selection rule unchanged (Eq. 5 joint fit, J on selector_dev, greedy fill,
ties) and replaces only the responses:

    q_g = f(theta + Delta_g) - f(theta),   Delta_g = group g's adapters in a trained Full LoRA,
                                           every other group switched off.

The joint fit is what lets the rule take one of several groups that do the same job: once one is
in, a second with a parallel response adds almost nothing to J. The responses are written in the
src.probes directory format (manifest.json, u0.npz, <group>_seed41/response.npz + record.json),
so src.selection reads them unchanged.

    responses (GPU, one model load, 32 predictions of the 616 Q_SUBSETS frames, ~30 min)
        U0, the Full LoRA (all groups on) and every group alone. additivity.json: how far the sum of
        the thirty responses is from the Full LoRA's own response (the linearity Eq. 5 assumes).
        A rerun skips the groups already written.
    check     (CPU, seconds) the predeclared check on the nine half-budget masks: Spearman of J(S)
        against their final checkpoint_val H-force MAE (and objective). J on every Eq. 2 row
        ("all", as FA-JOINT) and on the H-force rows only ("H"); for these responses and, with
        --probes, for the original probes (which must give FA-JOINT's -0.15 again).
    select    (CPU, seconds) at the budget of --config: FA-JOINT-Full-H, FA-JOINT-Full and their
        -prune and FA-Independent variants. Selection results that src.train --mask reads.

    python -m src.fa_joint_full responses --checkpoint <uma-m-1p1.pt> \\
        --adapters <suite>/Full-LoRA/final_adapters.pt --out runs/fa_joint_full_responses
    python -m src.fa_joint_full check --responses runs/fa_joint_full_responses \\
        --probes runs/probes_30g_L1000 --out runs/fa_joint_full_responses/check.json
    python -m src.fa_joint_full select --responses runs/fa_joint_full_responses \\
        --config configs/adapter_selection_30g_L1000_b10.yaml --out experiments_30groups/fa_joint_full_b10

Use the Full LoRA's final_adapters.pt (the last update), not best_adapters.pt: the best checkpoint is
chosen on checkpoint_val, which the selection must not see.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

SEED = 41                      # the Full LoRA's training seed = probe.seeds[0]; src.selection's default
RESPONSE_KIND = "full_lora_per_group"
RHO_MIN = 0.5                  # the check passes if Spearman(J, final H-force MAE) >= this
PRIMARY_ROWS = "H"             # the rows the check decision and the primary method use
ROWS = ("H", "all")
REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = REPO_ROOT / "experiments_30groups/half_budget_reference.json"
CONFIG = REPO_ROOT / "configs/adapter_selection_30g_L1000.yaml"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HForceRows:
    """An objective whose Eq. 2 row weights are zero on every energy and Cu-force row: Eq. 5 is fitted
    and J is scored on the H-force rows only, the tight-budget primary metric. ResponseBank only calls
    row_weights."""

    def __init__(self, objective):
        self.objective = objective

    def row_weights(self, stack):
        from .objective import ROW_F_H

        return self.objective.row_weights(stack) * (np.asarray(stack.row_type) == ROW_F_H)


def objective_for(rows: str, objective):
    if rows not in ROWS:
        raise ValueError(f"rows must be one of {ROWS}")
    return HForceRows(objective) if rows == "H" else objective


def method_names(rows: str) -> dict[str, str]:
    """src.selection's selector names -> the FA-JOINT-Full names written to disk."""
    suffix = "-Full-H" if rows == "H" else "-Full"
    return {"FA-JOINT": f"FA-JOINT{suffix}", "FA-JOINT-prune": f"FA-JOINT{suffix}-prune",
            "FA-Independent": f"FA-Independent{suffix}"}


# --- responses (GPU) -----------------------------------------------------------------------------

def write_group_responses(model, predict, datasets: dict, u0: dict, groups, out: Path,
                          seed: int = SEED) -> list:
    """q_g = predict() with only group g on, minus U0, on every dataset; one src.probes-format
    directory per group. model needs activate(), param_count() and relative_update(); predict(frames)
    returns a TargetStack. Groups already written are skipped; every group is switched back on."""
    from .probes import ProbeRecord

    records = []
    for g in groups:
        final = out / f"{g}_seed{seed}"
        if (final / "record.json").is_file():
            records.append(ProbeRecord.from_json(final / "record.json"))
            continue
        work = final.with_name(final.name + ".partial")
        if work.exists():
            shutil.rmtree(work)  # left by an interrupted run
        work.mkdir(parents=True)
        start = time.perf_counter()
        model.activate([g])
        payload = {"group_id": np.array(g), "seed": np.array(seed)}
        for name, frames in datasets.items():
            payload.update((predict(frames) - u0[name]).to_arrays(name))
        np.savez_compressed(work / "response.npz", **payload)
        record = ProbeRecord(
            group_id=g, seed=int(seed), steps=0, batch_size=0, lr=0.0, cap_hits=0,
            trainable_params=int(model.param_count([g])),
            max_relative_update=float(max(model.relative_update(g).values())),
            mean_train_loss=None, train_seconds=0.0, wall_seconds=time.perf_counter() - start,
            peak_gpu_bytes=None, path=f"{final.name}/response.npz", adapter_path=None)
        (work / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n")
        work.rename(final)
        records.append(record)
        print(f"{g}: {record.wall_seconds:.0f} s", flush=True)
    model.activate(list(groups))
    return records


def additivity(out: Path, groups, full: dict, objective) -> dict:
    """Relative weighted distance between the sum of the per-group responses and the Full LoRA's own
    response, per dataset in full ({name: TargetStack of Full LoRA - U0}), on all Eq. 2 rows and on
    the H-force rows. 0 = the responses add up exactly (Eq. 5's linear model)."""
    from .objective import TargetStack

    result = {}
    for name, q_full in full.items():
        total = np.zeros_like(q_full.values)
        for g in groups:
            q = TargetStack.from_arrays(np.load(out / f"{g}_seed{SEED}" / "response.npz"), name)
            q.assert_aligned(q_full)
            total += q.values
        entry = {}
        for rows in ROWS:
            d = objective_for(rows, objective).row_weights(q_full)
            entry[rows] = float(np.linalg.norm(d * (total - q_full.values)) / np.linalg.norm(d * q_full.values))
        result[name] = entry
    return result


def responses(args) -> None:
    import yaml

    from .data import PREPARED_DIR, SELECTOR_SPLIT_PATH, load_datasets
    from .LoRA import AdaptedUMA, LoRAConfig
    from .loo_ablation import load_full_lora
    from .objective import TargetStack, objective_from_config
    from .probes import Q_SUBSETS, load_or_predict_u0, predict_stack
    from .random_masks import protocol_sha256
    from .utils.runtime import file_sha256, git_commit, seed_everything, select_device

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(SEED)  # TF32 off, deterministic cuDNN, as src.probes
    device = args.device or str(select_device())
    objective, calibration = objective_from_config(cfg["objective"])
    checkpoint_sha = file_sha256(args.checkpoint)
    if checkpoint_sha != cfg["model"]["checkpoint_sha256"]:
        raise ValueError(f"{args.checkpoint}: sha256 {checkpoint_sha} is not the locked checkpoint")
    groups = list(cfg["adapters"]["groups"])
    datasets = load_datasets(list(Q_SUBSETS))
    model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config), device=device,
                                       task=cfg["model"]["task"])
    if list(model.group_ids()) != groups:
        raise ValueError("Adapter groups differ from the config")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol_sha256": protocol_sha256(cfg),  # data / model / objective / adapters as src.probes
        "inputs_sha256": {
            "checkpoint": checkpoint_sha,
            "calibration": cfg["objective"]["calibration_sha256"],
            "selector_split": file_sha256(SELECTOR_SPLIT_PATH),
            "prepared_manifest": file_sha256(PREPARED_DIR / "manifest.json"),
            "full_lora_adapters": _sha(args.adapters),
        },
        "groups": groups,
        "trainable_params": {g: model.param_count([g]) for g in groups},
        "probe": {},  # no probe was trained: see response_source
        "response_source": {
            "kind": RESPONSE_KIND, "adapters": str(args.adapters),
            "definition": "q_g = f(theta + Delta_g) - f(theta); Delta_g = group g's adapters of the "
                          "trained Full LoRA, every other group off; no training",
        },
        "frames": {name: len(datasets[name]) for name in Q_SUBSETS},
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if {k: old.get(k) for k in manifest} != manifest:
            raise ValueError(f"{out} was written from other inputs (adapters, config or data)")
    else:
        manifest["git_commit"], manifest["device"] = git_commit(), device
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # U0 first: load_or_predict_u0 resets every adapter, which would erase the Full LoRA.
    u0 = load_or_predict_u0(model, datasets, calibration, out / "u0.npz")
    metadata = load_full_lora(model, args.adapters)  # every group on, coefficient 1

    def predict(frames):
        return predict_stack(model, frames, calibration)

    full_path = out / "full_response.npz"
    check_sets = ("probe_pool", "selector_dev")
    if full_path.is_file():
        arrays = np.load(full_path)
        full = {name: TargetStack.from_arrays(arrays, name) for name in check_sets}
    else:
        full = {name: predict(datasets[name]) - u0[name] for name in check_sets}
        payload = {}
        for name, stack in full.items():
            payload.update(stack.to_arrays(name))
        np.savez_compressed(full_path, **payload)
    print("U0 and Full LoRA ready", flush=True)

    write_group_responses(model, predict, {n: datasets[n] for n in Q_SUBSETS}, u0, groups, out)
    report = {"full_lora_adapters": str(args.adapters), "adapter_metadata": metadata,
              "relative_distance_sum_vs_full": additivity(out, groups, full, objective)}
    (out / "additivity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["relative_distance_sum_vs_full"], indent=2))


# --- check and select (CPU) ----------------------------------------------------------------------

def collinearity(bank) -> dict:
    """Share of the first singular direction in the weighted responses D q_g, each scaled to unit
    length (the final report's definition: FA-JOINT's probes give 0.881 on selector_dev with every
    Eq. 2 row; 1/K if the K responses were orthogonal), on the fit set and on selector_dev."""
    out = {}
    for name, d, Q in (("fit", bank.d_probe, bank.Q_probe), ("selector_dev", bank.d_dev, bank.Q_dev)):
        A = d[:, None] * Q
        s = np.linalg.svd(A / np.linalg.norm(A, axis=0), compute_uv=False)
        out[name] = float(s[0] ** 2 / np.sum(s ** 2))
    return out


def load_bank(path, rows: str, cfg: dict, datasets=None):
    from .objective import objective_from_config
    from .selection import ResponseBank, check_probe_protocol

    check_probe_protocol(path, cfg)
    objective, _ = objective_from_config(cfg["objective"])
    return ResponseBank.load(path, objective_for(rows, objective), SEED, ("probe_pool",), datasets,
                             list(cfg["adapters"]["groups"]))


def fitter_for(bank, sel: dict):
    from .selection import JointResidualFitter

    return JointResidualFitter(bank, sel["ridge_lambda"], sel.get("ridge_lambda_mode", "relative"),
                               sel.get("coefficient_upper_bound", 1.0))


def score_masks(fitter, groups, masks: dict) -> dict[str, float]:
    """J(S) of named group lists."""
    index = {g: i for i, g in enumerate(groups)}
    return {name: fitter.score(frozenset(index[g] for g in S)) for name, S in masks.items()}


def check(args) -> dict:
    import yaml

    from .data import load_datasets
    from .short_runs import spearman

    cfg = yaml.safe_load(args.config.read_text())
    reference = json.loads(args.reference.read_text())
    names = list(reference["runs"])
    masks = {n: reference["runs"][n]["groups"] for n in names}
    final_h = [reference["runs"][n]["H_force_mae"] for n in names]
    final_obj = [reference["runs"][n]["objective"] for n in names]
    datasets = load_datasets(["probe_pool", "selector_dev"])
    groups = list(cfg["adapters"]["groups"])

    sources = {"full_lora": args.responses}
    if args.probes:
        sources["probes"] = args.probes
    cells = {}
    for source, path in sources.items():
        for rows in ROWS:
            bank = load_bank(path, rows, cfg, datasets)
            fitter = fitter_for(bank, cfg["selection"])
            J = score_masks(fitter, groups, masks)
            cells[f"{source}/{rows}"] = {
                "J": J, "J_empty": fitter.J_empty,
                "spearman_vs_final_H": spearman([J[n] for n in names], final_h),
                "spearman_vs_final_objective": spearman([J[n] for n in names], final_obj),
                "top_direction_share": collinearity(bank),
            }
    rho = cells[f"full_lora/{PRIMARY_ROWS}"]["spearman_vs_final_H"]
    result = {
        "masks": names, "config": str(args.config), "reference": str(args.reference),
        "responses_manifest_sha256": _sha(Path(args.responses) / "manifest.json"),
        "rule": f"PASS if Spearman(J on {PRIMARY_ROWS} rows from the Full-LoRA responses, final "
                f"checkpoint_val H-force MAE) >= {RHO_MIN} over the nine half-budget masks",
        "cells": cells,
        "decision": {"spearman": rho, "outcome": "PASS" if rho >= RHO_MIN else "FAIL",
                     "action": "train FA-JOINT-Full-H at 10% and 25%" if rho >= RHO_MIN else
                     "do not train FA-JOINT-Full-H; report the check; LOO-Knapsack is the fallback"},
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'cell':<16}{'rho vs H':>10}{'rho vs obj':>12}{'top dir (dev)':>15}")
    for key, c in cells.items():
        print(f"{key:<16}{c['spearman_vs_final_H']:>10.3f}{c['spearman_vs_final_objective']:>12.3f}"
              f"{c['top_direction_share']['selector_dev']:>15.3f}")
    print(json.dumps(result["decision"], indent=2))
    return result


def select(args) -> dict:
    import yaml

    from .data import load_datasets
    from .selection import bound_hits, run_fa_selectors

    cfg = yaml.safe_load(args.config.read_text())
    sel, budget = cfg["selection"], int(cfg["selection"]["parameter_budget"])
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; selections are never overwritten")
    datasets = load_datasets(["probe_pool", "selector_dev"])
    banks = {rows: load_bank(args.responses, rows, cfg, datasets) for rows in ROWS}  # all read first
    manifest_sha = _sha(Path(args.responses) / "manifest.json")
    args.out.mkdir(parents=True)
    summary = {"budget": budget, "config": str(args.config), "config_sha256": _sha(args.config),
               "responses": str(args.responses), "responses_manifest_sha256": manifest_sha,
               "primary": method_names(PRIMARY_ROWS)["FA-JOINT"], "variants": {}}
    for rows in ROWS:
        fitter, results = run_fa_selectors(banks[rows], sel, budget)
        for name, res in results.items():
            method = method_names(rows)[name]
            res = replace(res, method=method, inputs_sha256={**res.inputs_sha256, "manifest.json": manifest_sha})
            res.to_json(args.out / f"{method}.json")
            summary["variants"][method] = {
                "rows": rows, "groups": res.group_ids, "params": res.total_params,
                "J_selector_dev": res.J_selector_dev, "J_empty": res.J_empty,
                "coefficients": res.coefficients, "bound_hits": bound_hits(res.coefficients, fitter.upper_bound)}
            print(f"{method:<26} {' '.join(res.group_ids):<40} {res.total_params:>7,} / {budget:,}")
        summary.setdefault("top_direction_share", {})[rows] = collinearity(banks[rows])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.fa_joint_full", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("responses")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--adapters", type=Path, required=True, help="the Full LoRA's final_adapters.pt")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--config", type=Path, default=CONFIG, help="any thirty-group config (same protocol)")
    r.add_argument("--device", default=None)
    c = sub.add_parser("check")
    c.add_argument("--responses", type=Path, required=True)
    c.add_argument("--probes", type=Path, help="the original probe directory, for the FA-JOINT row")
    c.add_argument("--config", type=Path, default=CONFIG)
    c.add_argument("--reference", type=Path, default=REFERENCE)
    c.add_argument("--out", type=Path)
    s = sub.add_parser("select")
    s.add_argument("--responses", type=Path, required=True)
    s.add_argument("--config", type=Path, required=True, help="the budget config (b10 / b25)")
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    {"responses": responses, "check": check, "select": select}[args.cmd](args)


if __name__ == "__main__":
    main()
