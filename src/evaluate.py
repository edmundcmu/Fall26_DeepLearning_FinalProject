"""Final evaluation (IDL §4.3): U0 or a trained adapter mask on one locked dataset.

Every error comes from the function that produced the U0 baseline,
experiments/uma_cuh_baseline/scripts/common.py:metrics (H / Cu / all force-component
MAE and RMSE, raw energy MAE, and energy MAE after the U0 train offsets), so U0 and
every adapted model are compared under one definition. normalized_objective is the
mean per-frame training objective (objective.torch_loss), as in the Full / Random
LoRA evaluations (the evaluate_*.py scripts, last present in commit b03b57a).

    python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label U0 \\
        --dataset checkpoint_val --output runs/eval/U0_checkpoint_val
    python -m src.evaluate --checkpoint <uma-m-1p1.pt> --label FA-JOINT_s41 \\
        --adapters runs/final/fa_joint_s41/best_adapters.pt \\
        --dataset checkpoint_val --output runs/eval/FA-JOINT_s41_checkpoint_val

test is sealed: it also needs --unlock-test and --selection-record (the frozen record
of every choice), as in the U0 baseline. Inference matches U0: unmerged traineval
weights, FP32 without TF32, no torch.no_grad() (forces are -dE/dR), and the model
never sees the DFT labels.
"""
from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import DATASETS, REPO_ROOT, composition_key

BASELINE_COMMON = REPO_ROOT / "experiments/uma_cuh_baseline/scripts/common.py"


@lru_cache(maxsize=1)
def reference_metrics():
    """The U0 baseline's metrics(frames, energies, forces, energy_offsets), from its own file."""
    spec = importlib.util.spec_from_file_location("uma_cuh_baseline_common", BASELINE_COMMON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.metrics


def energy_offsets(frames, calibration) -> dict[str, float]:
    """The calibration's U0 train offsets, keyed by chemical formula as metrics() expects."""
    return {a.get_chemical_formula(): float(calibration.offsets[composition_key(a)]) for a in frames}


def predict_frames(model, frames, log_every: int = 100, objective=None):
    """Predict one frame at a time in eval() mode: (energy per frame, forces per frame, losses).

    With an objective, losses holds objective.torch_loss of each frame, computed on the
    predicted tensors themselves; otherwise it is None.
    """
    import torch

    module = getattr(model, "model", None)
    if isinstance(module, torch.nn.Module):
        module.eval()
    energies, forces, losses = [], [], []
    with torch.enable_grad():  # the forces themselves are a gradient
        for i, frame in enumerate(frames):
            energy, force = model.predict([frame], create_graph=False)
            e = float(energy.detach().cpu().reshape(-1)[0])
            f = force.detach().cpu().double().numpy().reshape(len(frame), 3)
            if not np.isfinite(e) or not np.isfinite(f).all():
                raise FloatingPointError(f"non-finite prediction, source_index {frame.info.get('source_index')}")
            energies.append(e)
            forces.append(f)
            if objective is not None:
                losses.append(float(objective.torch_loss(energy, force, [frame]).detach()))
            if log_every and (i + 1) % log_every == 0:
                print(f"predicted {i + 1}/{len(frames)}", flush=True)
    return np.array(energies), forces, (losses if objective is not None else None)


def evaluate_predictions(frames, energies, forces, calibration) -> dict:
    """U0-baseline metrics of given predictions against the DFT labels stored in frames."""
    return reference_metrics()(frames, np.asarray(energies), list(forces), energy_offsets(frames, calibration))


def evaluate_model(model, frames, calibration, objective=None):
    """(metrics, energies, forces) of a model with the AdaptedUMAProtocol predict().

    With an objective, metrics also holds normalized_objective: the mean per-frame
    training objective, as reported by the Full / Random LoRA evaluations.
    """
    energies, forces, losses = predict_frames(model, frames, objective=objective)
    result = evaluate_predictions(frames, energies, forces, calibration)
    if losses is not None:
        result["normalized_objective"] = float(np.mean(losses))
    return result, energies, forces


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m src.evaluate", description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="the pinned uma-m-1p1.pt")
    parser.add_argument("--label", required=True, help="e.g. U0, Full_LoRA_s41, FA-JOINT_s41")
    parser.add_argument("--adapters", type=Path, help="saved adapters (best_adapters.pt); omit for U0")
    parser.add_argument("--dataset", choices=list(DATASETS), default="checkpoint_val")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the results")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/adapter_selection.yaml")
    parser.add_argument("--device", default=None, help="default: cuda when available")
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--selection-record", type=Path, help="frozen decision record; required for test")
    args = parser.parse_args(argv)

    if args.dataset == "test" and not (args.unlock_test and args.selection_record
                                       and args.selection_record.is_file()):
        parser.error("test is sealed: pass --unlock-test and --selection-record after every choice is fixed")
    if args.output.exists():
        parser.error(f"{args.output} exists; a completed evaluation is never overwritten")
    if args.adapters is not None and not args.adapters.is_file():
        parser.error(f"{args.adapters} is not a file")

    import importlib.metadata
    import time

    import torch
    import yaml

    from .data import PREPARED_DIR, SELECTOR_SPLIT_PATH, load_dataset
    from .LoRA import AdaptedUMA, LoRAConfig
    from .objective import objective_from_config
    from .utils.runtime import file_sha256, git_commit, seed_everything, select_device

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(41)  # TF32 off, deterministic cuDNN, as in the U0 baseline
    device = args.device or str(select_device())
    objective, calibration = objective_from_config(cfg["objective"])
    checkpoint_sha = file_sha256(args.checkpoint)
    if checkpoint_sha != cfg["model"]["checkpoint_sha256"]:
        raise ValueError(f"{args.checkpoint}: sha256 {checkpoint_sha} is not the locked checkpoint")

    frames = load_dataset(args.dataset, unlock_test=args.dataset == "test")
    model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config),
                                       device=device, task=cfg["model"]["task"])
    adapter_metadata = model.load_adapters(args.adapters) if args.adapters else None  # activates them
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result, energies, forces = evaluate_model(model, frames, calibration, objective)
    elapsed = time.perf_counter() - start

    result.update(
        label=args.label, dataset=args.dataset, model="U0" if args.adapters is None else "adapted",
        active_groups=model.active_groups(),
        trainable_params=model.param_count(model.active_groups()),
        adapters=str(args.adapters) if args.adapters else None,
        adapters_sha256=file_sha256(args.adapters) if args.adapters else None,
        adapter_metadata=adapter_metadata,
        checkpoint_sha256=checkpoint_sha, task=cfg["model"]["task"], inference_settings="traineval",
        calibration_sha256=cfg["objective"]["calibration_sha256"],
        energy_offsets_eV=energy_offsets(frames, calibration),
        config_sha256=file_sha256(args.config),
        selector_split_sha256=file_sha256(SELECTOR_SPLIT_PATH),
        prepared_manifest_sha256=file_sha256(PREPARED_DIR / "manifest.json"),
        selection_record_sha256=file_sha256(args.selection_record) if args.selection_record else None,
        metric_source=str(BASELINE_COMMON.relative_to(REPO_ROOT)),
        metric_source_sha256=file_sha256(BASELINE_COMMON),
        git_commit=git_commit(), device=device,
        cuda_device=torch.cuda.get_device_name() if device.startswith("cuda") else None,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
        elapsed_prediction_seconds=elapsed,
        fairchem_version=importlib.metadata.version("fairchem-core"), torch_version=torch.__version__,
    )
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / f"{args.dataset}_predictions.npz", energy=energies,
                        forces=np.concatenate(forces),
                        offsets=np.r_[0, np.cumsum([len(a) for a in frames])],
                        source_index=np.array([int(a.info["source_index"]) for a in frames]))
    # metrics.json is written last: its presence marks a complete evaluation
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
