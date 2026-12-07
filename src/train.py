"""Adapter training: short probes and final fresh training (IDL §4.1-4.3).

AdapterTrainer is the one training loop of the project. Probes call it for a few
updates; `python -m src.train` runs final fresh training of one adapter mask with the
locked final_training settings, for every method (Full, Random, FA-JOINT, ...):

    python -m src.train --checkpoint <uma-m-1p1.pt> --groups all --out runs/final_s41/Full_LoRA
    python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/final_s41/Random_03 \\
        --mask experiments/random_lora/mask_manifest.json --run random_03
    python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/final_s41/FA-JOINT \\
        --mask runs/selection/FA-JOINT.json
    # a mask selected under another parameter budget names it (here 17,152, 5% of 343,040):
    python -m src.train --checkpoint <uma-m-1p1.pt> --out runs/final_b17152_s41/FA-JOINT \\
        --mask runs/selection_b17152/FA-JOINT.json --budget 17152
    # after an interruption, the same command with --resume continues from latest_state.pt

scripts/run_suite.sh runs a list of such runs and evaluates each (docs/TRAINING.md).

It reproduces the loop of the Full / Random LoRA runs (the train_*_2250.py scripts,
last present in commit b03b57a): AdamW, batch 1, one numpy permutation of the train
frames per epoch, the shared objective, checkpoint_val loss every checkpoint_every
updates with the best adapters kept, a resumable state every state_every updates, and
one training.jsonl row per update (step, train_loss, grad_norm, source_index, val_loss).

The model is LoRA.uma.AdaptedUMA, or LoRA.interface.FakeAdaptedUMA on CPU.
apply_relative_update_cap is still PSEUDOCODE, so fit() refuses a relative_update_cap;
the locked probe settings use none (config probe section).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrainConfig:
    max_updates: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int
    checkpoint_every: int | None = None        # None for probes
    relative_update_cap: float | None = None   # probes only
    state_every: int | None = None             # resumable latest_state.pt; None for probes
    print_every: int | None = None             # progress line with the time per update


@dataclass
class TrainResult:
    log: list[dict] = field(default_factory=list)  # the training.jsonl rows of this call
    best_step: int | None = None
    best_val_loss: float | None = None
    best_adapter_path: Path | None = None
    wall_seconds: float = 0.0
    peak_gpu_bytes: int | None = None
    trainable_params: int = 0
    cap_hits: int = 0


def apply_relative_update_cap(model, group_ids, kappa: float) -> int:
    """Common relative-update cap for probes (IDL §4.1). Returns the number of clipped sites."""
    # hits = 0
    # for g in group_ids:
    #     ratios = model.relative_update(g)            # ||B A||_F / ||W||_F per site
    #     factors = {site: kappa / ratio for site, ratio in ratios.items() if ratio > kappa}
    #     model.rescale_update(g, factors); hits += len(factors)
    # return hits
    raise NotImplementedError


def _source_index(batch):
    ids = [int(a.info["source_index"]) for a in batch if "source_index" in a.info]
    if len(ids) != len(batch):
        return None
    return ids[0] if len(ids) == 1 else ids


class AdapterTrainer:
    STATE_FILE = "latest_state.pt"
    LOG_FILE = "training.jsonl"
    OUTPUT_FILES = (STATE_FILE, LOG_FILE, "best_adapters.pt", "final_adapters.pt")

    def __init__(self, model, objective, config: TrainConfig):
        if config.max_updates < 1 or config.batch_size < 1:
            raise ValueError("Invalid training configuration")
        if config.lr <= 0 or config.weight_decay < 0:
            raise ValueError("Invalid optimizer settings")

        self.model = model
        self.objective = objective
        self.config = config

    def fit(self, group_ids, train_frames,
            checkpoint_val_frames=None,
            out_dir: Path | None = None,
            resume: bool = False) -> TrainResult:
        """Train group_ids from their current values. The caller resets them first.

        resume=True continues from out_dir/latest_state.pt (adapters, optimizer, frame
        order and RNG states) and replays the updates after it, so an interrupted run
        follows the same update sequence as an uninterrupted one.
        """
        import json
        import time

        import numpy as np
        import torch

        if not train_frames or out_dir is None:
            raise ValueError("Training data and output directory required")
        if self.config.relative_update_cap is not None:
            raise NotImplementedError("Probe update cap is not used in L-All")
        if self.config.checkpoint_every and checkpoint_val_frames is None:
            raise ValueError("Checkpoint selection requires validation data")
        if not callable(getattr(self.model, "predict", None)):
            raise NotImplementedError(
                "Differentiable UMA predict() has not been connected"
            )

        out_dir = Path(out_dir)
        state_path = out_dir / self.STATE_FILE
        log_path = out_dir / self.LOG_FILE
        if resume:
            if not state_path.is_file():
                raise FileNotFoundError(f"{state_path}: nothing to resume")
        else:
            # A fresh run may share its directory (e.g. with provenance.json) but no training output.
            done = [n for n in self.OUTPUT_FILES if (out_dir / n).exists()]
            if done:
                raise FileExistsError(f"{out_dir} already holds {done}; pass resume=True to continue")
            out_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(self.config.seed)
        rng = np.random.default_rng(self.config.seed)
        order = rng.permutation(len(train_frames))
        cursor = 0

        self.model.activate(group_ids)

        params = list(self.model.adapter_parameters(group_ids))
        if not params or not all(p.requires_grad for p in params):
            raise RuntimeError("No trainable adapters")

        named = {
            name: p for name, p in self.model.model.named_parameters()
            if p.requires_grad
        }
        if {id(p) for p in params} != {id(p) for p in named.values()}:
            raise RuntimeError(
                "Trainable parameters are not exclusively LoRA"
            )

        optimizer = torch.optim.AdamW(
            params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        self.model.model.train()
        use_cuda = any(p.device.type == "cuda" for p in params)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        result = TrainResult(
            trainable_params=sum(p.numel() for p in params)
        )

        start_step, best_val = 0, float("inf")
        if resume:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            if set(state["adapters"]) != set(named):
                raise ValueError("Saved adapters differ from the trainable parameters")
            if state["step"] > self.config.max_updates:
                raise ValueError(f"Saved step {state['step']} is past max_updates")
            with torch.no_grad():
                for name, value in state["adapters"].items():
                    named[name].copy_(value.to(named[name].device))
            optimizer.load_state_dict(state["optimizer"])
            order, cursor = np.asarray(state["order"]), int(state["cursor"])
            rng.bit_generator.state = state["numpy_rng"]
            torch.set_rng_state(state["torch_rng"])
            if state.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            start_step, best_val = int(state["step"]), float(state["best_val"])
            best_path = out_dir / "best_adapters.pt"
            if best_path.is_file():
                best = torch.load(best_path, map_location="cpu", weights_only=True)["metadata"]
                if best["step"] <= start_step:
                    result.best_step, result.best_val_loss = int(best["step"]), best.get("val_loss")
                    result.best_adapter_path = best_path
            # Rows written after the saved state are replayed, so drop them.
            if log_path.exists():
                kept = [line for line in log_path.read_text().splitlines()
                        if line and json.loads(line)["step"] <= start_step]
                log_path.write_text("".join(line + "\n" for line in kept))
            print(f"Resumed from update {start_step}", flush=True)

        def save_state(step):
            payload = {
                "step": step,
                "max_updates": self.config.max_updates,
                "best_val": best_val,
                "adapters": {name: p.detach().cpu().clone() for name, p in named.items()},
                "optimizer": optimizer.state_dict(),
                "order": order,
                "cursor": cursor,
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            temp = state_path.with_suffix(".tmp")
            torch.save(payload, temp)
            temp.replace(state_path)

        if self.config.state_every and not resume:
            save_state(0)  # so an interruption before the first state_every updates can resume

        start = time.perf_counter()

        for step in range(start_step + 1, self.config.max_updates + 1):
            if cursor >= len(order):
                order = rng.permutation(len(train_frames))
                cursor = 0

            indices = order[cursor:cursor+self.config.batch_size]
            cursor += len(indices)
            batch = [train_frames[int(i)] for i in indices]

            optimizer.zero_grad(set_to_none=True)

            energy, forces = self.model.predict(
                batch, create_graph=True
            )
            loss = self.objective.torch_loss(
                energy, forces, batch
            )

            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f"Nonfinite loss at step {step}"
                )

            loss.backward()

            grads = [
                p.grad for p in params if p.grad is not None
            ]

            if not grads or not all(
                torch.isfinite(g).all().item() for g in grads
            ):
                raise FloatingPointError(
                    f"Missing/nonfinite gradients at step {step}"
                )

            grad_norm = float(torch.sqrt(sum(
                g.detach().square().sum() for g in grads
            )))

            optimizer.step()

            row = {
                "step": step,
                "train_loss": float(loss.detach()),
                "grad_norm": grad_norm,
                "source_index": _source_index(batch),
            }

            if (
                self.config.checkpoint_every
                and step % self.config.checkpoint_every == 0
            ):
                val_loss = self.evaluate(checkpoint_val_frames)
                if not np.isfinite(val_loss):
                    raise FloatingPointError(f"Nonfinite validation loss at step {step}")
                row["val_loss"] = val_loss

                if val_loss < best_val:
                    best_val = val_loss
                    path = out_dir / "best_adapters.pt"
                    self.model.save_adapters(
                        path, group_ids,
                        metadata={
                            "step": step,
                            "val_loss": val_loss,
                            "seed": self.config.seed,
                        }
                    )
                    result.best_adapter_path = path
                    result.best_step = step
                    result.best_val_loss = val_loss

                print(f"Validation at {step}: loss={val_loss:.6f}, best={best_val:.6f}", flush=True)
                self.model.model.train()

            result.log.append(row)
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

            if self.config.state_every and step % self.config.state_every == 0:
                save_state(step)

            if self.config.print_every and step % self.config.print_every == 0:
                if use_cuda:
                    torch.cuda.synchronize()
                per_update = (time.perf_counter() - start) / (step - start_step)
                eta = (self.config.max_updates - step) * per_update / 3600
                print(f"Update {step}/{self.config.max_updates} | loss {row['train_loss']:.6f} | "
                      f"{per_update:.2f} s/update | ETA {eta:.2f} h", flush=True)

        final_path = out_dir / "final_adapters.pt"

        self.model.save_adapters(
            final_path,
            group_ids,
            metadata={
                "step": self.config.max_updates,
                "seed": self.config.seed,
            },
        )
        if self.config.state_every:
            save_state(self.config.max_updates)

        result.best_adapter_path = (
            result.best_adapter_path or final_path
        )
        result.best_step = (
            result.best_step or self.config.max_updates
        )
        result.wall_seconds = time.perf_counter() - start

        if use_cuda:
            result.peak_gpu_bytes = (
                torch.cuda.max_memory_allocated()
            )

        return result

    def evaluate(self, frames) -> float:
        import torch

        if not frames:
            raise ValueError("Empty validation set")

        self.model.model.eval()
        total = 0.0

        # Force prediction may require coordinate autograd.
        with torch.enable_grad():
            for frame in frames:
                energy, forces = self.model.predict(
                    [frame], create_graph=False
                )
                loss = self.objective.torch_loss(
                    energy, forces, [frame]
                )
                # Plain running sum, as in the Full / Random LoRA runs (Python >= 3.12 sum()
                # is compensated and differs in the last bit).
                total += float(loss.detach())

        return total / len(frames)


def _check_fits(path, params: int, budget: int) -> None:
    if params > budget:
        raise ValueError(f"{path}: holds {params:,} parameters, more than its budget {budget:,}")


def groups_from_mask(path: Path, run: str | None, cfg: dict,
                     budget: int | None = None) -> tuple[list[str], dict]:
    """The groups one mask file selects, and what to record about it in provenance.json.

    path is either a selection result written by src.selection or src.random_masks
    (<out>/<method>.json, e.g. FA-JOINT.json or Random_03.json), or a Random LoRA mask
    manifest (experiments/random_lora/mask_manifest.json), of which run names one entry.
    budget: the parameter budget the file must record (src.train --budget; default: config
    selection.parameter_budget); its groups must also fit in it. The returned record holds it.
    """
    import json

    from .selection import RandomMaskSampler

    payload = json.loads(Path(path).read_text())
    known = list(cfg["adapters"]["groups"])
    if budget is None:
        budget = int(cfg["selection"]["parameter_budget"])
    if not ("runs" in payload or ("group_ids" in payload and "method" in payload)):
        raise ValueError(f"{path}: neither a selection result nor a mask manifest")
    own = int(payload["budget"])
    if own != budget:
        raise ValueError(f"{path}: selected under budget {own:,}, expected {budget:,} "
                         "(config selection.parameter_budget, or --budget)")
    if "runs" in payload:  # Random LoRA mask manifest
        sel = cfg["selection"]
        if payload["mask_sampling_seed"] != sel["random_mask_seed"] or \
                len(payload["runs"]) != sel["n_random_masks"]:
            raise ValueError(f"{path}: mask manifest does not match the config selection section")
        if list(payload["group_costs"]) != known:
            raise ValueError(f"{path}: mask manifest groups differ from the config")
        RandomMaskSampler.verify(payload, known, [payload["group_costs"][g] for g in known], own)
        names = [r["name"] for r in payload["runs"]]
        if run not in names:
            raise ValueError(f"{path} is a mask manifest: --run must be one of {names}")
        entry = payload["runs"][names.index(run)]
        _check_fits(path, entry["trainable_parameters"], budget)
        return list(entry["groups"]), {"kind": "random_mask_manifest", "run": run,
                                       "params": entry["trainable_parameters"], "budget": own,
                                       "group_costs": payload["group_costs"]}
    # src.selection / src.random_masks SelectionResult
    if run is not None:
        raise ValueError("--run only applies to a mask manifest")
    _check_fits(path, payload["total_params"], budget)
    return list(payload["group_ids"]), {"kind": "selection_result", "method": payload["method"],
                                        "params": payload["total_params"], "budget": own}


def main(argv=None) -> None:
    import argparse
    import json

    import yaml

    from .data import DEFAULT_CONFIG

    parser = argparse.ArgumentParser(prog="python -m src.train",
                                     description="Final fresh training of one adapter mask (IDL §4.2-4.3).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the pinned uma-m-1p1.pt")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--groups", nargs="+", help="adapter groups to train, or 'all' (Full LoRA)")
    which.add_argument("--mask", type=Path,
                       help="selection result (<selection out>/<method>.json) or Random LoRA mask manifest")
    parser.add_argument("--run", help="with a mask manifest: which mask, e.g. random_03")
    parser.add_argument("--budget", type=int,
                        help="with --mask: the parameter budget (a parameter count, e.g. 17152) the mask "
                             "was selected under; the mask file must record it (default: config "
                             "selection.parameter_budget)")
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--seed", type=int, help="default: final_training.repeat_seeds[0]")
    parser.add_argument("--max-updates", type=int, help="default: final_training.max_updates")
    parser.add_argument("--state-every", type=int, default=50, help="updates between resumable states")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/latest_state.pt")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default=None, help="default: cuda when available")
    args = parser.parse_args(argv)

    # The run directory may already hold console logs; it may not hold another run's output.
    if args.resume and not (args.out / AdapterTrainer.STATE_FILE).is_file():
        parser.error(f"--resume needs {args.out / AdapterTrainer.STATE_FILE}")
    if not args.resume and any((args.out / n).exists() for n in AdapterTrainer.OUTPUT_FILES):
        parser.error(f"{args.out} already holds a training run; pass --resume to continue it")
    if args.run is not None and args.mask is None:
        parser.error("--run needs --mask")
    if args.budget is not None and args.mask is None:
        parser.error("--budget needs --mask")
    if args.budget is not None and args.budget <= 0:
        parser.error("--budget must be a positive parameter count")
    cfg = yaml.safe_load(args.config.read_text())
    known = list(cfg["adapters"]["groups"])
    mask = None
    if args.mask is not None:
        try:
            requested, mask = groups_from_mask(args.mask, args.run, cfg, args.budget)
        except (ValueError, KeyError) as err:
            parser.error(str(err))
    else:
        requested = known if args.groups == ["all"] else list(args.groups)
    if any(g not in known for g in requested) or len(set(requested)) != len(requested):
        parser.error(f"groups must be distinct names from {known}, or 'all'; got {requested}")
    groups = [g for g in known if g in requested]  # config order
    ft = cfg["final_training"]
    if (ft["optimizer"], ft["lr_schedule"], ft["grad_clip"], ft["precision"]) != ("AdamW", "constant", None, "float32"):
        raise NotImplementedError("AdapterTrainer implements AdamW, constant lr, no clipping, float32 only")
    seed = args.seed if args.seed is not None else int(ft["repeat_seeds"][0])
    max_updates = args.max_updates or int(ft["max_updates"])

    import torch

    from .data import PREPARED_DIR, SELECTOR_SPLIT_PATH, load_datasets
    from .LoRA import AdaptedUMA, LoRAConfig
    from .objective import objective_from_config
    from .utils.runtime import file_sha256, git_commit, seed_everything, select_device

    seed_everything(seed)  # TF32 off, deterministic cuDNN
    device = args.device or str(select_device())
    objective, _ = objective_from_config(cfg["objective"])
    inputs = {
        "checkpoint": file_sha256(args.checkpoint),
        "config": file_sha256(args.config),
        "calibration": cfg["objective"]["calibration_sha256"],
        "selector_split": file_sha256(SELECTOR_SPLIT_PATH),
        "prepared_manifest": file_sha256(PREPARED_DIR / "manifest.json"),
        "trainer": file_sha256(Path(__file__)),
    }
    if inputs["checkpoint"] != cfg["model"]["checkpoint_sha256"]:
        raise ValueError(f"{args.checkpoint}: sha256 {inputs['checkpoint']} is not the locked checkpoint")
    if mask is not None:
        mask = {"file": str(args.mask), "sha256": file_sha256(args.mask), **mask}
    provenance_path = args.out / "provenance.json"
    fixed = {"groups": groups, "seed": seed, "mask": mask, "inputs_sha256": inputs}
    if args.resume:
        saved = json.loads(provenance_path.read_text())
        if {k: saved.get(k) for k in fixed} != fixed:
            raise ValueError("Groups, mask, seed or inputs differ from the run being resumed")

    data = load_datasets(["train", "checkpoint_val"])
    model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config),
                                       device=device, task=cfg["model"]["task"])
    if list(model.group_ids()) != known:
        raise ValueError("Adapter groups differ from the config")
    if mask is not None:
        costs = mask.get("group_costs", {})
        if any(model.param_count([g]) != c for g, c in costs.items()) or model.param_count(groups) != mask["params"]:
            raise ValueError(f"{args.mask}: parameter counts differ from this model's adapters")
        print(f"Mask {args.mask}: {mask['params']:,} of a {mask['budget']:,}-parameter budget "
              f"({mask['budget'] / model.param_count(known):.1%} of all adapter parameters)", flush=True)
    model.reset(groups, seed)  # fresh adapters: A from the (seed, group) stream, B = 0
    trainer = AdapterTrainer(model, objective, TrainConfig(
        max_updates=max_updates, batch_size=int(ft["batch_size"]), lr=float(ft["lr"]),
        weight_decay=float(ft["weight_decay"]), seed=seed, checkpoint_every=int(ft["checkpoint_every"]),
        state_every=args.state_every, print_every=25))

    invocation = {"max_updates": max_updates, "git_commit": git_commit(), "device": device,
                  "cuda_device": torch.cuda.get_device_name() if device.startswith("cuda") else None,
                  "resume": args.resume}
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=True)
        provenance = {**fixed, "trainable_params": model.param_count(groups),
                      "train_frames": len(data["train"]), "checkpoint_val_frames": len(data["checkpoint_val"]),
                      "final_training": ft, "state_every": args.state_every, "test_used": False,
                      "invocations": [invocation]}
    else:
        provenance = saved
        provenance["invocations"].append(invocation)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Training {groups} ({model.param_count(groups):,} parameters), seed {seed}, "
          f"{max_updates} updates", flush=True)

    result = trainer.fit(groups, data["train"], data["checkpoint_val"], out_dir=args.out,
                         resume=args.resume)
    summary = {"best_step": result.best_step, "best_val_loss": result.best_val_loss,
               "best_adapters": str(result.best_adapter_path), "trainable_params": result.trainable_params,
               "wall_seconds_this_invocation": result.wall_seconds, "peak_gpu_bytes": result.peak_gpu_bytes}
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
