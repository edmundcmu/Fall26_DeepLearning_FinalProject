"""Adaptation probes and the Force-Gradient control (IDL §4.1, Table 2).

GPU stage. Each candidate group is trained alone for a few updates from the original
checkpoint (U0), and the resulting change in predictions is saved as that group's
response signature q_g = f(theta + Delta_g) - f(theta) (IDL Eq. 4). selection.py
reads these files; it never loads the model.

    python -m src.probes --checkpoint <uma-m-1p1.pt> --out runs/probes
        [--groups R_early ...] [--seeds 41 42] [--force-gradient] [--u0-only]

Output directory:
    manifest.json            inputs (sha256), probe settings, adapter costs, git commit
    u0.npz                   U0 TargetStack of every Q_SUBSETS entry (predicted once)
    <group>_seed<seed>/      response.npz (q per subset), record.json, train/ (log, adapters)
    index.json               every ProbeRecord
    force_gradient.json      Force-Gradient scores (with --force-gradient)

Each (group, seed) is independent: rerunning skips finished probes, and an
interrupted probe (a *.partial directory) is redone from scratch.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .objective import TargetStack

# Subsets every probe predicts on. Only probe_pool is trained on; probe_extra_a/b feed the
# predeclared sensitivity fits (config selection.fit_sets), so they must be predicted now:
# after reset the probe is gone unless its adapters were saved.
Q_SUBSETS = ("probe_pool", "probe_extra_a", "probe_extra_b", "selector_dev")
TRAIN_SUBSET = "probe_pool"
ZERO_UPDATE_ATOL = 1e-3  # eV and eV/A; a fresh adapter (B = 0) must reproduce U0


@dataclass
class ProbeRecord:
    group_id: str
    seed: int
    steps: int
    batch_size: int
    lr: float
    cap_hits: int
    trainable_params: int        # c_g
    max_relative_update: float   # max over the group's sites of ||B A||_F / ||W||_F after the probe
    mean_train_loss: float       # mean objective over the probe's updates (diagnostic only)
    train_seconds: float
    wall_seconds: float          # training plus the predictions on every Q_SUBSETS entry
    peak_gpu_bytes: int | None
    path: str                    # response.npz, relative to the probe directory
    adapter_path: str | None     # the probe's adapter weights (config probe.save_adapters)

    @classmethod
    def from_json(cls, path) -> ProbeRecord:
        return cls(**json.loads(Path(path).read_text()))


def predict_stack(model, frames, calibration) -> TargetStack:
    """Predictions of the model as it stands, frame by frame, energies aligned."""
    import torch

    model.model.eval()
    energies, forces = [], []
    with torch.enable_grad():  # forces are -dE/dR even without a training graph
        for frame in frames:
            energy, force = model.predict([frame], create_graph=False)
            energies.append(float(energy.reshape(-1)[0]))
            forces.append(force.detach().cpu().numpy().reshape(-1, 3))
    stack = TargetStack.from_predictions(frames, np.array(energies), np.concatenate(forces),
                                         calibration)
    if not np.isfinite(stack.values).all():
        raise FloatingPointError("Non-finite predictions")
    return stack


def load_or_predict_u0(model, datasets: dict, calibration, path) -> dict[str, TargetStack]:
    """U0 predictions on every Q_SUBSETS entry: loaded from path, or predicted and saved.

    Every adapter is reset and switched off first, so the prediction is the
    unadapted checkpoint through the same predict() the probes use.
    """
    path = Path(path)
    if path.exists():
        arrays = np.load(path)
        u0 = {name: TargetStack.from_arrays(arrays, name) for name in Q_SUBSETS}
    else:
        model.reset(model.group_ids(), 0)
        model.activate([])
        u0 = {name: predict_stack(model, datasets[name], calibration) for name in Q_SUBSETS}
        payload = {}
        for name, stack in u0.items():
            payload.update(stack.to_arrays(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            np.savez_compressed(f, **payload)
    for name in Q_SUBSETS:
        ids = np.array([int(a.info["source_index"]) for a in datasets[name]])
        if not np.array_equal(u0[name].source_index, ids):
            raise ValueError(f"{path}: {name} frames differ from the dataset")
    return u0


def check_against_reference(model, reference, frames, n_frames: int = 5,
                            atol: float = ZERO_UPDATE_ATOL) -> dict:
    """Compare U0 predictions with a saved predictions npz of another run.

    reference: energy, forces, source_index, offsets (evaluate.py / Full LoRA layout),
    e.g. U0_checkpoint_val_predictions.npz of the Full LoRA run. frames: any frames that
    contain the first n_frames source indices. Only predictions are compared; no label
    is read. Raises if this predict() path differs from the one that run used.
    """
    import torch

    ref = np.load(reference)
    by_id = {int(a.info["source_index"]): a for a in frames}
    model.reset(model.group_ids(), 0)
    model.activate([])
    model.model.eval()
    worst_e = worst_f = 0.0
    with torch.enable_grad():
        for k, sid in enumerate(ref["source_index"][:n_frames]):
            energy, forces = model.predict([by_id[int(sid)]], create_graph=False)
            lo, hi = int(ref["offsets"][k]), int(ref["offsets"][k + 1])
            worst_e = max(worst_e, abs(float(energy.reshape(-1)[0]) - float(ref["energy"][k])))
            worst_f = max(worst_f, float(np.abs(forces.cpu().numpy() - ref["forces"][lo:hi]).max()))
    report = {"reference": str(reference), "frames": int(min(n_frames, len(ref["source_index"]))),
              "max_energy_diff": worst_e, "max_force_diff": worst_f}
    if max(worst_e, worst_f) > atol:
        raise RuntimeError(f"predict() differs from the reference run: {report}")
    return report


def _first_frames(stack: TargetStack, n: int) -> TargetStack:
    keep = stack.frame < n
    return TargetStack(stack.values[keep], stack.frame[keep], stack.row_type[keep],
                       stack.atom[keep], stack.source_index[:n])


class ProbeRunner:
    """Trains one group at a time on probe_pool and records its response signature."""

    def __init__(self, model, objective, calibration, datasets: dict, u0: dict, config: dict,
                 out_dir: Path):
        # datasets: {name: frames} and u0: {name: TargetStack} for every name in Q_SUBSETS
        # config: the probe section of configs/adapter_selection.yaml
        missing = [n for n in Q_SUBSETS if n not in datasets or n not in u0]
        if missing:
            raise ValueError(f"Missing subsets: {missing}")
        if config["optimizer"] != "AdamW" or config.get("frame_order", "permutation") != "permutation":
            raise ValueError("AdapterTrainer implements AdamW with one permutation per pass only")
        self.model, self.objective, self.calibration = model, objective, calibration
        self.datasets, self.u0, self.config = datasets, u0, config
        self.out_dir = Path(out_dir)

    def run_dir(self, group_id: str, seed: int) -> Path:
        return self.out_dir / f"{group_id}_seed{seed}"

    def run(self, group_id: str, seed: int) -> ProbeRecord:
        from .train import AdapterTrainer, TrainConfig

        final = self.run_dir(group_id, seed)
        if final.exists():
            raise FileExistsError(f"{final} exists; finished probes are never overwritten")
        work = final.with_name(final.name + ".partial")
        if work.exists():
            shutil.rmtree(work)  # left by an interrupted run of this same probe
        work.mkdir(parents=True)
        start = time.perf_counter()

        # Every group back to U0 (A from the (seed, group) stream, B = 0), then only g on.
        self.model.reset(self.model.group_ids(), seed)
        self.model.activate([group_id])
        check = predict_stack(self.model, self.datasets[TRAIN_SUBSET][:2], self.calibration)
        ref = _first_frames(self.u0[TRAIN_SUBSET], 2)
        check.assert_aligned(ref)
        gap = float(np.max(np.abs(check.values - ref.values)))
        if gap > ZERO_UPDATE_ATOL:
            raise RuntimeError(f"{group_id}: fresh adapter differs from U0 by {gap:g}")

        cfg = self.config
        trainer = AdapterTrainer(self.model, self.objective, TrainConfig(
            max_updates=int(cfg["steps"]), batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]), seed=int(seed), checkpoint_every=None,
            relative_update_cap=cfg["relative_update_cap"]))
        result = trainer.fit([group_id], self.datasets[TRAIN_SUBSET], out_dir=work / "train")
        ratio = max(self.model.relative_update(group_id).values())

        # q_g = probe prediction - U0 prediction, on every subset (IDL Eq. 4)
        payload = {"group_id": np.array(group_id), "seed": np.array(seed)}
        for name in Q_SUBSETS:
            q = predict_stack(self.model, self.datasets[name], self.calibration) - self.u0[name]
            payload.update(q.to_arrays(name))
        np.savez_compressed(work / "response.npz", **payload)

        adapter = None
        if cfg.get("save_adapters", True):
            adapter = f"{final.name}/train/{Path(result.best_adapter_path).name}"
        else:
            Path(result.best_adapter_path).unlink()
        record = ProbeRecord(
            group_id=group_id, seed=int(seed), steps=int(cfg["steps"]),
            batch_size=int(cfg["batch_size"]), lr=float(cfg["lr"]), cap_hits=result.cap_hits,
            trainable_params=result.trainable_params, max_relative_update=float(ratio),
            mean_train_loss=float(np.mean([row["loss"] for row in result.log])),
            train_seconds=result.wall_seconds, wall_seconds=time.perf_counter() - start,
            peak_gpu_bytes=result.peak_gpu_bytes, path=f"{final.name}/response.npz",
            adapter_path=adapter)
        (work / "record.json").write_text(json.dumps(asdict(record), indent=2) + "\n")

        self.model.reset([group_id], seed)  # leave the model at U0 for the next probe
        self.model.activate([])
        work.rename(final)
        return record

    def run_all(self, group_ids, seeds) -> list[ProbeRecord]:
        """Every (group, seed); finished probes are read back, not rerun."""
        for seed in seeds:
            for group_id in group_ids:
                if not (self.run_dir(group_id, seed) / "record.json").exists():
                    record = self.run(group_id, seed)
                    print(f"probe {group_id} seed {seed}: {record.wall_seconds:.0f} s, "
                          f"max ||BA||/||W|| {record.max_relative_update:.2e}", flush=True)
        return write_index(self.out_dir)


def load_records(probe_dir) -> list[ProbeRecord]:
    return [ProbeRecord.from_json(p) for p in sorted(Path(probe_dir).glob("*_seed*/record.json"))]


def write_index(probe_dir) -> list[ProbeRecord]:
    records = load_records(probe_dir)
    (Path(probe_dir) / "index.json").write_text(
        json.dumps([asdict(r) for r in records], indent=2) + "\n")
    return records


class ForceGradientScorer:
    """Force-Gradient control: rank groups by the force-loss gradient at initialization."""

    def __init__(self, model, objective, seed: int, cost_normalized: bool):
        self.model, self.objective = model, objective
        self.seed, self.cost_normalized = int(seed), bool(cost_normalized)

    def score(self, group_ids, frames) -> dict[str, dict]:
        """s_g = sum over the group's B matrices of ||dL_F/dB||_F^2 on the probe frames.

        L_F is the force part of Eq. 2, averaged over frames (batch size 1, as in
        training). At reset B = 0, so dL/dA = 0 and only the B matrices are scored.
        """
        import torch

        scores = {}
        for g in group_ids:
            self.model.reset(self.model.group_ids(), self.seed)
            self.model.activate([g])
            self.model.model.train()  # fairchem keeps the force graph only in train()
            params = list(self.model.lora_b_parameters(g))
            total = [torch.zeros_like(p) for p in params]
            for frame in frames:
                energy, forces = self.model.predict([frame], create_graph=True)
                loss = self.objective.force_loss(energy, forces, [frame])
                for acc, grad in zip(total, torch.autograd.grad(loss, params)):
                    acc += grad.detach() / len(frames)
            raw = float(sum(acc.square().sum() for acc in total))
            cost = self.model.param_count([g])
            scores[g] = {"raw": raw, "cost": cost,
                         "score": raw / cost if self.cost_normalized else raw}
            self.model.reset([g], self.seed)
            self.model.activate([])
        return scores


def _protocol(cfg: dict) -> dict:
    """The config sections a probe depends on; a resumed run must match them exactly."""
    return {k: cfg[k] for k in ("data", "model", "objective", "adapters", "probe")}


def main(argv=None) -> None:
    import argparse
    import hashlib

    import yaml

    from .data import PREPARED_DIR, REPO_ROOT, SELECTOR_SPLIT_PATH, load_datasets
    from .LoRA import AdaptedUMA, LoRAConfig
    from .objective import objective_from_config
    from .utils.runtime import file_sha256, git_commit, seed_everything, select_device

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/adapter_selection.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", help="default: every group in the config")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: probe.seeds")
    parser.add_argument("--device", default=None, help="default: cuda when available")
    parser.add_argument("--force-gradient", action="store_true", help="also score Force-Gradient")
    parser.add_argument("--u0-only", action="store_true", help="only predict and save U0")
    parser.add_argument("--check-u0", type=Path, help="U0 predictions npz of the Full LoRA run "
                        "(checkpoint_val); compare predict() on its first frames before probing")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    probe_cfg, sel_cfg = cfg["probe"], cfg["selection"]
    groups = args.groups or list(cfg["adapters"]["groups"])
    seeds = args.seeds or [int(s) for s in probe_cfg["seeds"]]
    if probe_cfg["relative_update_cap"] is not None:
        raise NotImplementedError("probe.relative_update_cap needs train.apply_relative_update_cap")
    seed_everything(int(probe_cfg["seeds"][0]))  # TF32 off, deterministic cuDNN
    device = args.device or str(select_device())

    objective, calibration = objective_from_config(cfg["objective"])
    checkpoint_sha = file_sha256(args.checkpoint)
    if checkpoint_sha != cfg["model"]["checkpoint_sha256"]:
        raise ValueError(f"{args.checkpoint}: sha256 {checkpoint_sha} is not the locked checkpoint")
    datasets = load_datasets(list(Q_SUBSETS))
    model = AdaptedUMA.from_checkpoint(args.checkpoint, LoRAConfig.from_yaml(args.config),
                                       device=device, task=cfg["model"]["task"])
    if list(model.group_ids()) != list(cfg["adapters"]["groups"]):
        raise ValueError("Adapter groups differ from the config")
    if args.check_u0:
        from .data import load_dataset
        report = check_against_reference(model, args.check_u0, load_dataset("checkpoint_val"))
        print(f"predict() matches the reference run: {report}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    protocol = json.dumps(_protocol(cfg), sort_keys=True).encode()
    manifest = {
        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "inputs_sha256": {
            "checkpoint": checkpoint_sha,
            "calibration": cfg["objective"]["calibration_sha256"],
            "selector_split": file_sha256(SELECTOR_SPLIT_PATH),
            "prepared_manifest": file_sha256(PREPARED_DIR / "manifest.json"),
        },
        "groups": list(model.group_ids()),
        "trainable_params": {g: model.param_count([g]) for g in model.group_ids()},
        "probe": probe_cfg,
        "frames": {name: len(datasets[name]) for name in Q_SUBSETS},
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if {k: old[k] for k in manifest} != manifest:
            raise ValueError(f"{out} was written with different inputs or settings")
    else:
        manifest["git_commit"], manifest["device"] = git_commit(), device
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    u0 = load_or_predict_u0(model, datasets, calibration, out / "u0.npz")
    print(f"U0 ready: {', '.join(f'{n} {len(datasets[n])}' for n in Q_SUBSETS)}", flush=True)
    if args.u0_only:
        return

    runner = ProbeRunner(model, objective, calibration, datasets, u0, probe_cfg, out)
    records = runner.run_all(groups, seeds)
    print(f"{len(records)} probes in {out / 'index.json'}", flush=True)

    if args.force_gradient:
        scorer = ForceGradientScorer(model, objective, sel_cfg["force_gradient_seed"],
                                     sel_cfg["force_gradient_cost_normalized"])
        scores = scorer.score(groups, datasets[TRAIN_SUBSET])
        with (out / "force_gradient.json").open("x") as f:
            json.dump({"definition": sel_cfg["force_gradient_score"],
                       "cost_normalized": sel_cfg["force_gradient_cost_normalized"],
                       "seed": sel_cfg["force_gradient_seed"], "frames": TRAIN_SUBSET,
                       "scores": scores}, f, indent=2)


if __name__ == "__main__":
    main()
