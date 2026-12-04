"""Checkpoint-validation analyses of training runs (figures, per-configuration CSVs, summaries).

suite_report reads scripts/run_suite.sh output and is the analysis of every new run. The
other reports regenerate the analyses of the finished experiments in experiments/ from the
files stored there; reproduce.py checks that they match the committed outputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .common import (EPOCH, SCORE_KEYS, SCORE_LABELS, Labels, load_log, pyplot, save, scores_from_metrics,
                     validation_rows)

REFERENCES = ("U0", "Full_LoRA")
SHOWN = {"Full_LoRA": "Full LoRA"}  # bar-chart labels
METHOD_COLORS = {"U0": "#999999", "Full_LoRA": "#344d7a", "FA-JOINT": "#2a9d5c",
                 "FA-Independent": "#7fbf7b", "Force-Gradient": "#8c6bb1"}


def bar_color(name: str) -> str:
    if name.lower().startswith("random"):
        return "#e48451"
    return METHOD_COLORS.get(name.split("_s")[0], "#4c9a6a")


# --- the finished experiments' files --------------------------------------------------------

def load_legacy_full(run_dir):
    """U0 and Full LoRA of the Full LoRA run: (metrics, calibration, predictions, training log)."""
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "checkpoint_val_metrics.json").read_text())
    calibration = json.loads((run_dir / "calibration.json").read_text())
    preds = {name: dict(np.load(run_dir / f"{name}_checkpoint_val_predictions.npz")) for name in REFERENCES}
    return metrics, calibration, preds, load_log(run_dir / "training.jsonl")


def load_legacy_random(random_dir):
    """The five Random LoRA runs: (mask manifest, run name -> scores, best, predictions, log)."""
    random_dir = Path(random_dir)
    manifest = json.loads((random_dir / "mask_manifest.json").read_text())
    if len(manifest["runs"]) != 5 or len({r["candidate_index"] for r in manifest["runs"]}) != 5:
        raise ValueError("Expected five distinct Random LoRA masks")
    runs = {}
    for entry in manifest["runs"]:
        run = random_dir / "results" / entry["name"]
        m = json.loads((run / "checkpoint_val_metrics.json").read_text())
        log = load_log(run / "training.jsonl")
        if m["n_frames"] != 466 or m["test_used"] is not False:
            raise ValueError(f"{run}: not a checkpoint_val evaluation")
        if log[-1]["step"] != 27000 or len(validation_rows(log)) != 24:
            raise ValueError(f"{run}: training log incomplete")
        runs[entry["name"]] = {"entry": entry, "scores": m["models"]["Random_LoRA"], "best": m["best_checkpoint"],
                               "pred": dict(np.load(run / "Random_LoRA_checkpoint_val_predictions.npz")), "log": log}
    return manifest, runs


# --- shared comparison outputs ----------------------------------------------------------------

def write_comparison(out, labels: Labels, energy_offsets, preds: dict, scores: dict, logs: dict,
                     reference_log, title: str, figures: bool = True) -> None:
    """Figures 01-04 and per_configuration.csv for runs compared with U0 (and Full LoRA).

    preds / scores: name -> predictions / scores, references (U0, Full_LoRA) first.
    logs: compared run -> training log. reference_log: the Full LoRA log, or None.
    """
    names = list(preds)
    if figures:
        plt = pyplot()
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, records in logs.items():
            v = validation_rows(records)
            ax.plot([r["step"] / EPOCH for r in v], [r["val_loss"] for r in v], marker=".", lw=1, label=name)
        if reference_log is not None:
            fv = validation_rows(reference_log)
            ax.plot([r["step"] / EPOCH for r in fv], [r["val_loss"] for r in fv], color="black", lw=2, ls="--",
                    label="Full LoRA")
        ax.set(xlabel="Epoch", ylabel="Normalized validation objective", yscale="log", title=title)
        ax.grid(alpha=.2)
        ax.legend(ncol=2)
        save(fig, out, "01_validation_curves.png")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
        shown, colors = [SHOWN.get(n, n) for n in names], [bar_color(n) for n in names]
        for ax, k, t in zip(axes, [SCORE_KEYS[1], SCORE_KEYS[3], SCORE_KEYS[4]],
                            ["Aligned energy (eV/config.)", "H force (eV/Å)", "Cu force (eV/Å)"]):
            ax.bar(shown, [scores[n][k] for n in names], color=colors)
            ax.set(title=t, ylabel="MAE")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=.2)
        fig.suptitle("Best checkpoints on shared checkpoint_val")
        save(fig, out, "02_metric_comparison.png")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
        for name in names:
            pred = preds[name]
            style = {"lw": 2} if name in REFERENCES else {"alpha": .6, "lw": 1}
            axes[0].hist(pred["energy"] - energy_offsets - labels.energy, bins=60, density=True, histtype="step",
                         label=name, **style)
            for ax, e in zip(axes[1:], [1, 29]):
                ax.hist((pred["forces"][labels.species == e] - labels.forces[labels.species == e]).ravel(),
                        bins=100, density=True, histtype="step", label=name, **style)
        for ax, t in zip(axes, ["Aligned energy residual", "H force residual", "Cu force residual"]):
            ax.set(title=t, ylabel="Density")
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        save(fig, out, "03_residual_distributions.png")

        nrows = -(-len(names) // 4)
        fig, axes = plt.subplots(nrows, 4, figsize=(16, 4 * nrows), sharex=True, sharey=True, layout="constrained")
        for ax, name in zip(axes.flat, names):
            y = preds[name]["energy"] - energy_offsets
            ax.scatter(labels.energy, y, s=6, alpha=.4)
            lo, hi = min(labels.energy.min(), y.min()), max(labels.energy.max(), y.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=.8)
            ax.set(title=name, xlabel="DFT energy (eV)", ylabel="Aligned prediction (eV)")
            ax.grid(alpha=.15)
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        fig.suptitle("Energy parity on checkpoint validation")
        save(fig, out, "04_energy_parity.png")

    with (Path(out) / "per_configuration.csv").open("w", newline="") as f:
        headers = ["source_index", "n_H", "DFT_energy_eV"]
        for name in names:
            headers += [f"{name}_energy_residual_eV", f"{name}_Cu_force_MAE", f"{name}_H_force_MAE"]
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, frame in enumerate(labels.frames):
            sl, num = slice(labels.offsets[i], labels.offsets[i + 1]), frame.numbers
            row = [int(labels.ids[i]), int((num == 1).sum()), labels.energy[i]]
            for pred in preds.values():
                diff = pred["forces"][sl] - labels.forces[sl]
                row += [float(pred["energy"][i] - energy_offsets[i] - labels.energy[i]),
                        float(np.abs(diff[num == 29]).mean()),
                        float(np.abs(diff[num == 1]).mean()) if (num == 1).any() else ""]
            writer.writerow(row)


def write_rows(path, rows: list[dict]) -> None:
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- the standard analysis of scripts/run_suite.sh output -------------------------------------

def suite_runs(suite: Path) -> list[str]:
    names = []
    for line in (suite / "runs.txt").read_text().splitlines():
        fields = line.split()
        if fields and not fields[0].startswith("#"):
            names.append(fields[0])
    return names


def suite_report(suites, out, full_dir=None, random_dir=None, val_path=None, calibration_path=None,
                 figures: bool = True) -> list[dict]:
    """Compare every evaluated run of one or more suites with U0, Full LoRA and Random LoRA.

    suites: run_suite.sh directories. full_dir / random_dir: the finished Full LoRA run
    (experiments/full_lora/full_2250_12epochs/artifacts) and Random LoRA runs
    (experiments/random_lora), added for comparison. Returns the run_metrics rows.
    """
    from ..data import PREPARED_DIR, REPO_ROOT

    val_path = Path(val_path or PREPARED_DIR / "val/structures.extxyz")
    calibration = json.loads(Path(calibration_path or REPO_ROOT / "configs/calibration_u0_train.json").read_text())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    preds, scores, logs, rows, reference_log = {}, {}, {}, [], None

    def evaluation(path):
        return json.loads((path / "metrics.json").read_text()), dict(np.load(path / "checkpoint_val_predictions.npz"))

    for suite in map(Path, suites):
        u0 = suite / "U0/eval_checkpoint_val"
        if "U0" not in preds and (u0 / "metrics.json").exists():
            m, preds["U0"] = evaluation(u0)
            scores["U0"] = scores_from_metrics(m)
        for name in suite_runs(suite):
            run = suite / name
            if not (run / "eval_checkpoint_val/metrics.json").exists():
                print(f"{run}: not evaluated yet, skipped")
                continue
            if name in preds or name == "U0":
                raise ValueError(f"Run name {name} appears twice")
            m, preds[name] = evaluation(run / "eval_checkpoint_val")
            prov = json.loads((run / "provenance.json").read_text())
            scores[name] = scores_from_metrics(m)
            if name == "Full_LoRA":  # a retrained Full LoRA is the Full LoRA reference
                reference_log = load_log(run / "training.jsonl")
            else:
                logs[name] = load_log(run / "training.jsonl")
            rows.append({"run": name, "suite": str(suite), "groups": ",".join(prov["groups"]),
                         "trainable_parameters": prov["trainable_params"], "seed": prov["seed"],
                         "best_step": (m.get("adapter_metadata") or {}).get("step"), **scores[name]})
    if full_dir is not None:
        if "Full_LoRA" in preds:
            raise ValueError("A suite already has a Full_LoRA run; leave out full_dir")
        metrics, _, legacy, reference_log = load_legacy_full(full_dir)
        if "U0" not in preds:
            preds["U0"], scores["U0"] = legacy["U0"], metrics["models"]["U0"]
        preds["Full_LoRA"], scores["Full_LoRA"] = legacy["Full_LoRA"], metrics["models"]["Full_LoRA"]
    if random_dir is not None:
        _, runs = load_legacy_random(random_dir)
        for name, run in runs.items():
            preds[name], scores[name], logs[name] = run["pred"], run["scores"], run["log"]
            rows.append({"run": name, "suite": str(random_dir), "groups": ",".join(run["entry"]["groups"]),
                         "trainable_parameters": run["entry"]["trainable_parameters"], "seed": 41,
                         "best_step": run["best"]["step"], **run["scores"]})
    if "U0" not in preds:
        raise ValueError("No U0 evaluation: a suite's U0/ or full_dir is needed")
    if not rows:
        raise ValueError("No evaluated runs")

    order = [n for n in REFERENCES if n in preds] + [n for n in preds if n not in REFERENCES]
    preds, scores = {n: preds[n] for n in order}, {n: scores[n] for n in order}
    labels = Labels.from_extxyz(val_path, preds["U0"]["source_index"])
    energy_offsets = labels.energy_offsets(calibration)
    for name in order:
        labels.check(preds[name], scores[name], energy_offsets)
    write_comparison(out, labels, energy_offsets, preds, scores, logs, reference_log,
                     "Checkpoint validation by run", figures)
    write_rows(out / "run_metrics.csv", rows)
    summary = {"split": "checkpoint_val", "n_frames": len(labels.ids), "test_used": False, "runs": rows,
               "references": {n: scores[n] for n in REFERENCES if n in scores}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["# Checkpoint-validation comparison", "",
             f"{len(labels.ids)} checkpoint_val frames; each run's best checkpoint (lowest checkpoint_val "
             "objective). The same frames selected the checkpoints, so these are not test estimates.", "",
             "| Run | Groups | Parameters | Best step | " + " | ".join(SCORE_LABELS) + " |",
             "|---|---|---:|---:|" + "---:|" * len(SCORE_KEYS)]
    for n in REFERENCES:
        if n in scores and n not in {r["run"] for r in rows}:  # a retrained Full LoRA has its own row
            lines.append(f"| {SHOWN.get(n, n)} | | | | " + " | ".join(f"{scores[n][k]:.6g}" for k in SCORE_KEYS) + " |")
    for r in rows:
        lines.append(f"| {r['run']} | {r['groups']} | {r['trainable_parameters']} | {r['best_step']} | "
                     + " | ".join(f"{r[k]:.6g}" for k in SCORE_KEYS) + " |")
    (out / "ANALYSIS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:]))
    return rows


# --- regeneration of the finished experiments' analyses ---------------------------------------

def full_lora_report(run_dir, val_path, out, expected_steps: int = 27000, figures: bool = True) -> None:
    """experiments/full_lora/full_2250_12epochs/analysis, from the run's artifacts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, calibration, models, records = load_legacy_full(run_dir)
    ids = models["U0"]["source_index"]
    if not len(ids) == len(set(ids)) == metrics["n_frames"] == 466:
        raise ValueError("Expected the 466 checkpoint_val frames")
    labels = Labels.from_extxyz(val_path, ids)
    energy_offsets = labels.energy_offsets(calibration)
    steps = np.array([r["step"] for r in records])
    train = np.array([r["train_loss"] for r in records])
    val = validation_rows(records)
    if records[-1]["step"] != expected_steps or len(val) != expected_steps // 1125:
        raise ValueError("Training log incomplete")
    for name, pred in models.items():
        labels.check(pred, metrics["models"][name], energy_offsets)
    labels_e, labels_f, species = labels.energy, labels.forces, labels.species
    best = metrics["best_checkpoint"]["step"]

    if figures:
        plt = pyplot()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        n = 225
        smooth = np.convolve(train, np.ones(n) / n, mode="valid")
        ax.plot(steps[n - 1:] / EPOCH, smooth, color="#6996c7", label="Training loss (225-step mean)")
        ax.plot([r["step"] / EPOCH for r in val], [r["val_loss"] for r in val], "o-", color="#cc524b",
                label="Checkpoint validation")
        ax.axvline(best / EPOCH, color="black", ls="--", lw=1, label="Selected checkpoint")
        ax.set(xlabel="Epoch (2,250 updates)", ylabel="Normalized objective", yscale="log",
               title="Full LoRA learning and checkpoint selection")
        ax.grid(alpha=.2)
        ax.legend()
        save(fig, out, "01_training_validation.png")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True, sharey=True)
        for ax, (name, pred) in zip(axes, models.items()):
            aligned = pred["energy"] - energy_offsets
            ax.scatter(labels_e, aligned, s=9, alpha=.4)
            lo, hi = min(labels_e.min(), aligned.min()), max(labels_e.max(), aligned.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            mae = metrics["models"][name]["aligned_energy_MAE_eV_per_configuration"]
            ax.set(title=f"{name}: MAE {mae:.4f} eV/config.", xlabel="DFT energy (eV)",
                   ylabel="Aligned prediction (eV)")
            ax.grid(alpha=.2)
        fig.suptitle("Checkpoint validation: energy parity, training-derived offsets")
        save(fig, out, "02_energy_parity.png")

        fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
        for row, (name, pred) in enumerate(models.items()):
            for col, (element, label, key) in enumerate([(1, "H", SCORE_KEYS[3]), (29, "Cu", SCORE_KEYS[4])]):
                ax = axes[row, col]
                ref = labels_f[species == element].ravel()
                estimated = pred["forces"][species == element].ravel()
                ax.hexbin(ref, estimated, gridsize=60, mincnt=1, bins="log", cmap="viridis")
                lo, hi = min(ref.min(), estimated.min()), max(ref.max(), estimated.max())
                ax.plot([lo, hi], [lo, hi], "r--", lw=1)
                ax.set(title=f"{name} {label}: MAE {metrics['models'][name][key]:.4f} eV/Å",
                       xlabel="DFT force component (eV/Å)", ylabel="Predicted force component (eV/Å)")
        fig.suptitle("Checkpoint validation: force parity")
        save(fig, out, "03_force_parity.png")

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for name, pred in models.items():
            axes[0].hist(pred["energy"] - energy_offsets - labels_e, bins=60, histtype="step", density=True,
                         label=name)
            for ax, element in zip(axes[1:], [1, 29]):
                ax.hist((pred["forces"][species == element] - labels_f[species == element]).ravel(), bins=100,
                        histtype="step", density=True, label=name)
        for ax, t, unit in zip(axes, ["Aligned energy residual", "H force residual", "Cu force residual"],
                               ["eV/config.", "eV/Å", "eV/Å"]):
            ax.set(title=t, xlabel=unit, ylabel="Density")
            ax.legend()
            ax.grid(alpha=.2)
        save(fig, out, "04_error_distributions.png")

    with (out / "per_configuration.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_index", "n_H", "DFT_energy_eV", "U0_aligned_energy_error_eV",
                         "Full_LoRA_aligned_energy_error_eV", "U0_Cu_force_MAE", "Full_LoRA_Cu_force_MAE",
                         "U0_H_force_MAE", "Full_LoRA_H_force_MAE"])
        for i, frame in enumerate(labels.frames):
            sl, nums = slice(labels.offsets[i], labels.offsets[i + 1]), frame.numbers
            errs = {name: pred["forces"][sl] - labels_f[sl] for name, pred in models.items()}

            def force_mae(name, element):
                return float(np.abs(errs[name][nums == element]).mean()) if (nums == element).any() else ""

            writer.writerow([int(ids[i]), int((nums == 1).sum()), labels_e[i],
                             *[float(pred["energy"][i] - energy_offsets[i] - labels_e[i]) for pred in models.values()],
                             force_mae("U0", 29), force_mae("Full_LoRA", 29), force_mae("U0", 1),
                             force_mae("Full_LoRA", 1)])

    a, b = metrics["models"]["U0"], metrics["models"]["Full_LoRA"]
    fields = [("Normalized objective", SCORE_KEYS[0]), ("Aligned energy MAE (eV/configuration)", SCORE_KEYS[1]),
              ("Raw energy MAE (eV/configuration)", SCORE_KEYS[2]), ("H force component MAE (eV/Å)", SCORE_KEYS[3]),
              ("Cu force component MAE (eV/Å)", SCORE_KEYS[4])]
    lines = ["# Full LoRA: 2,250-frame training and checkpoint validation", "",
             f"Training: {expected_steps:,} updates, batch size 1, seed 41; {expected_steps / EPOCH:g} epochs. "
             "Calibration was fitted only on the 2,250 training frames.",
             f"Validation: {len(ids)} checkpoint_val frames; best checkpoint step {best:,} (epoch {best / EPOCH:g}).",
             "", "| Metric | Frozen U0 | Best Full LoRA |", "| --- | ---: | ---: |"]
    for label, key in fields:
        lines.append(f"| {label} | {a[key]:.6g} | {b[key]:.6g} |")
    lines += ["", "Energy alignment uses fixed composition-dependent offsets estimated from frozen U0 on the "
              "training split; raw and aligned energy errors answer different questions.",
              "The same checkpoint_val frames selected the best checkpoint and produced these metrics, so they are "
              "not an independent final performance estimate. The test split was not read during this training or "
              "analysis; frozen U0 was evaluated on that test family in an earlier experiment, so it is not a "
              "completely unseen test set for the project.",
              "The figure 01 shows the 225-update moving average of single-frame training losses and half-epoch "
              "validation measurements. Figures 02–04 compare energy and force predictions; per_configuration.csv "
              "records per-frame residuals. The results cover one training seed.", ""]
    (out / "ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")


def random_lora_report(random_dir, full_dir, val_path, out, figures: bool = True) -> None:
    """experiments/random_lora/analysis: the five Random LoRA masks against U0 and Full LoRA."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, runs = load_legacy_random(random_dir)
    metrics, calibration, preds, full_log = load_legacy_full(full_dir)
    ids = preds["U0"]["source_index"]
    if not len(ids) == len(set(ids)) == 466:
        raise ValueError("Expected the 466 checkpoint_val frames")
    labels = Labels.from_extxyz(val_path, ids)
    energy_offsets = labels.energy_offsets(calibration)
    scores = {name: metrics["models"][name] for name in REFERENCES}
    logs = {}
    for name, run in runs.items():
        preds[name], scores[name], logs[name] = run["pred"], run["scores"], run["log"]
    for name in preds:
        labels.check(preds[name], scores[name], energy_offsets)
    write_comparison(out, labels, energy_offsets, preds, scores, logs, full_log,
                     "Checkpoint validation across random masks", figures)

    rows = [{"run": n, "candidate_index": run["entry"]["candidate_index"], "groups": ",".join(run["entry"]["groups"]),
             "trainable_parameters": run["entry"]["trainable_parameters"], "best_step": run["best"]["step"],
             **{k: scores[n][k] for k in SCORE_KEYS}} for n, run in runs.items()]
    write_rows(out / "run_metrics.csv", rows)
    stats = {k: {"mean": float(np.mean([r[k] for r in rows])), "sample_std": float(np.std([r[k] for r in rows], ddof=1))}
             for k in SCORE_KEYS}
    result = {"split": "checkpoint_val", "n_frames": 466, "test_used": False,
              "full_checkpoint": metrics["best_checkpoint"], "masks": rows, "random_mean_sample_std": stats,
              "baseline": scores["U0"], "full_lora": scores["Full_LoRA"]}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Random LoRA full-data results", "",
             "Five distinct masks sampled uniformly without replacement from 11 inclusion-maximal candidates; the "
             "training seed was 41 for all five. The 50% budget is an upper bound and actual parameter counts differ.",
             "", "| Metric | U0 | Full LoRA | Random mean ± sample SD |", "|---|---:|---:|---:|"]
    for label, k in zip(SCORE_LABELS, SCORE_KEYS):
        lines.append(f"| {label} | {scores['U0'][k]:.6g} | {scores['Full_LoRA'][k]:.6g} | "
                     f"{stats[k]['mean']:.6g} ± {stats[k]['sample_std']:.6g} |")
    lines += ["", "Each method was evaluated on the same 466 checkpoint_val frames, also used to select its best "
              "checkpoint. This is not an independent final test estimate. Earlier work evaluated frozen U0 on the "
              "test family; no test labels were opened in these runs. Five masks with one shared training seed "
              "characterize mask variability only; sampling without replacement is not independent sampling. Energy "
              "alignment uses offsets fitted from frozen U0 on the training set.", ""]
    (out / "ANALYSIS.md").write_text("\n".join(lines))


def preliminary_report(root, val_path, out, figures: bool = True) -> None:
    """experiments/random_lora_preliminary/analysis: three masks on the earlier 500 / 100 split."""
    from ase.io import read

    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = Labels(read(val_path, ":"))  # file order, which every predictions file must follow
    runs = root / "runs/random"
    paths = {"U0": root / "reference/u0_predictions.npz", "Full LoRA": root / "reference/val_predictions.npz",
             "Random LoRA": runs / "seed41_mask41/val_predictions.npz"}
    colors = {"U0": "#6d7480", "Full LoRA": "#2367a3", "Random LoRA": "#db7132"}
    pred = {}
    for name, path in paths.items():
        with np.load(path) as f:
            if not np.array_equal(labels.ids, f["source_index"]):
                raise ValueError(f"Frame ordering mismatch in {path}")
            pred[name] = {k: f[k].copy() for k in f.files}
    random_metrics = json.loads((runs / "seed41_mask41/validation_metrics.json").read_text())
    reference = json.loads((root / "reference/validation_metrics.json").read_text())
    metrics = {"U0": random_metrics["U0"], "Full LoRA": reference["L_All"], "Random LoRA": random_metrics["L_Random"]}
    keys = ["energy_raw_MAE_eV", "energy_aligned_MAE_eV", "H_force_component_MAE_eV_per_A",
            "Cu_force_component_MAE_eV_per_A"]
    titles = ["Raw energy", "Aligned energy", "H force components", "Cu force components"]

    masks, logs = {}, {}
    for seed in (41, 42, 43):
        folder = runs / f"seed41_mask{seed}"
        masks[seed] = json.loads((folder / "validation_metrics.json").read_text())[
            "L_Random" if seed == 41 else f"Random_mask{seed}"]
        logs[seed] = load_log(folder / "training.jsonl", dedupe=False)
        if len(logs[seed]) != 2000 or logs[seed][-1]["step"] != 2000:
            raise ValueError(f"{folder}: training log incomplete")
    full_log = load_log(root / "reference/training.jsonl", dedupe=False)

    if figures:
        plt = pyplot()
        species, dft_force = labels.species, labels.forces
        fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.5), layout="constrained")
        for ax, key, title in zip(axes, keys, titles):
            vals = [metrics[n][key] for n in metrics]
            bars = ax.bar(range(3), vals, color=[colors[n] for n in metrics])
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
            ax.set_title(title)
            ax.set_xticks(range(3), ["U0", "Full", "Random"], rotation=20)
            ax.set_ylabel("MAE (eV/config)" if "energy" in key else "MAE (eV/Å)")
            ax.set_ylim(0, max(vals) * 1.23)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Validation error on 100 configurations")
        save(fig, out, "01_validation_metrics.png", tight=False)

        fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
        for label, records in [("Full LoRA", full_log), ("Random LoRA", logs[41])]:
            vals = validation_rows(records)
            ax.plot([r["step"] for r in vals], [r["val_loss"] for r in vals], marker="o", label=label,
                    color=colors[label])
        ax.set(xlabel="Optimizer updates", ylabel="Normalized validation loss",
               title="Checkpoint selection on the validation set")
        ax.legend()
        ax.grid(alpha=.25)
        save(fig, out, "02_validation_convergence.png", tight=False)

        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for j, (name, values) in enumerate(pred.items()):
            for i, (mask, element) in enumerate([(species == 1, "H"), (species == 29, "Cu")]):
                x, y = dft_force[mask].ravel(), values["forces"][mask].ravel()
                ax = axes[i, j]
                ax.scatter(x, y, s=5, alpha=.25, color=colors[name], rasterized=True)
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                ax.plot([lo, hi], [lo, hi], color="black", lw=.8)
                ax.set_title(f"{name} · {element}")
                ax.set_xlabel("DFT force (eV/Å)")
                ax.set_ylabel("Predicted force (eV/Å)")
        fig.suptitle("Force component parity")
        save(fig, out, "03_force_parity.png", tight=False)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, (mask, element) in zip(axes, [(species == 1, "H"), (species == 29, "Cu")]):
            for name, values in pred.items():
                residual = np.abs(values["forces"][mask] - dft_force[mask]).ravel()
                xx = np.sort(residual)
                ax.plot(xx, np.arange(1, len(xx) + 1) / len(xx), label=name, color=colors[name])
            ax.set(xlabel="Absolute component error (eV/Å)", ylabel="Fraction of components", title=element,
                   xlim=(0, np.quantile(np.abs(pred["U0"]["forces"][mask] - dft_force[mask]), .99)))
            ax.grid(alpha=.2)
        axes[0].legend()
        fig.suptitle("Force error distributions")
        save(fig, out, "04_force_error_cdf.png", tight=False)

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), layout="constrained")
        for ax, key, title in zip(axes, keys, titles):
            vals = [reference["U0"][key], reference["L_All"][key]] + [masks[s][key] for s in (41, 42, 43)]
            bars = ax.bar(range(5), vals, color=["#777f89", "#2465a1", "#d87532", "#e8a554", "#a84e1c"])
            ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7, rotation=0)
            ax.set_xticks(range(5), ["U0", "Full", "R41", "R42", "R43"], rotation=35)
            ax.set_title(title)
            ax.set_ylim(0, max(vals) * 1.25)
            ax.set_ylabel("MAE (eV/config)" if "energy" in key else "MAE (eV/Å)")
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Validation comparison · Random masks 41/42/43")
        save(fig, out, "05_three_masks_metrics.png", tight=False)

        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        for seed, color in [(41, "#d87532"), (42, "#e8a554"), (43, "#a84e1c")]:
            vals = validation_rows(logs[seed])
            ax.plot([x["step"] for x in vals], [x["val_loss"] for x in vals], marker="o",
                    label=f"Random mask {seed}", color=color)
        vals = validation_rows(full_log)
        ax.plot([x["step"] for x in vals], [x["val_loss"] for x in vals], marker="o", color="#2465a1",
                label="Full LoRA")
        ax.set(xlabel="Optimizer updates", ylabel="Normalized validation loss", title="Validation convergence")
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, out, "06_three_masks_convergence.png", tight=False)

    (out / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    u0, full = reference["U0"], reference["L_All"]
    summary = {"U0": u0, "Full LoRA": full, "random_by_selection_seed": masks,
               "random_mean": {k: float(np.mean([masks[s][k] for s in masks])) for k in keys},
               "random_sample_std": {k: float(np.std([masks[s][k] for s in masks], ddof=1)) for k in keys}}
    (out / "three_masks_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
