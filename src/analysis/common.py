"""Pieces shared by the analyses: DFT labels in prediction order, training logs, figure output."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EPOCH = 2250  # updates per epoch: batch 1 over the 2,250 training frames

# Score keys of the Full / Random LoRA evaluations; every comparison table uses them.
SCORE_KEYS = ["normalized_objective", "aligned_energy_MAE_eV_per_configuration",
              "raw_energy_MAE_eV_per_configuration", "H_force_component_MAE_eV_per_A",
              "Cu_force_component_MAE_eV_per_A"]
SCORE_LABELS = ["Normalized objective", "Aligned energy MAE (eV/config.)", "Raw energy MAE (eV/config.)",
                "H force MAE (eV/Å)", "Cu force MAE (eV/Å)"]


def pyplot():
    """matplotlib.pyplot on the file-only Agg backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(fig, out: Path, name: str, dpi: int = 200, tight: bool = True) -> None:
    fig.savefig(Path(out) / name, dpi=dpi, **({"bbox_inches": "tight"} if tight else {}))
    pyplot().close(fig)


def load_log(path, dedupe: bool = True) -> list[dict]:
    """training.jsonl rows; with dedupe, the last row of each step, sorted by step."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not dedupe:
        return rows
    by_step = {r["step"]: r for r in rows}
    return [by_step[s] for s in sorted(by_step)]


def validation_rows(log: list[dict]) -> list[dict]:
    return [r for r in log if "val_loss" in r]


def scores_from_metrics(metrics: dict) -> dict:
    """src.evaluate metrics.json in the score keys of the Full / Random LoRA evaluations."""
    return {"normalized_objective": metrics["normalized_objective"],
            "aligned_energy_MAE_eV_per_configuration":
                metrics["train_offset_aligned_energy_mae_eV_per_configuration"],
            "raw_energy_MAE_eV_per_configuration": metrics["raw_energy_mae_eV_per_configuration"],
            "H_force_component_MAE_eV_per_A": metrics["forces"]["H"]["mae_eV_per_A"],
            "Cu_force_component_MAE_eV_per_A": metrics["forces"]["Cu"]["mae_eV_per_A"]}


class Labels:
    """DFT energies and forces of frames, in the order of a predictions file."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.ids = np.array([int(a.info["source_index"]) for a in self.frames])
        self.offsets = np.r_[0, np.cumsum([len(a) for a in self.frames])]
        self.energy = np.array([a.get_potential_energy() for a in self.frames])
        self.forces = np.concatenate([a.get_forces(apply_constraint=False) for a in self.frames])
        self.species = np.concatenate([a.numbers for a in self.frames])

    @classmethod
    def from_extxyz(cls, path, ids) -> Labels:
        """The frames of an extxyz file with these source indices, in this order."""
        from ase.io import read

        by_id = {int(a.info["source_index"]): a for a in read(path, index=":")}
        return cls([by_id[int(i)] for i in ids])

    def energy_offsets(self, calibration: dict) -> np.ndarray:
        """U0 train offset of each frame's composition (Cu54 or H2Cu54), from a calibration.json."""
        return np.array([calibration["offsets"][f"54,{int((a.numbers == 1).sum())}"] for a in self.frames])

    def check(self, pred, scores: dict, energy_offsets: np.ndarray) -> None:
        """pred is in this frame order and recomputes the recorded aligned-energy and H / Cu force MAEs."""
        if not (np.array_equal(self.ids, pred["source_index"]) and np.array_equal(self.offsets, pred["offsets"])):
            raise ValueError("Predictions are not in the order of the labels")
        checks = [(np.abs(pred["energy"] - energy_offsets - self.energy).mean(),
                   scores["aligned_energy_MAE_eV_per_configuration"])]
        for element, key in [(1, "H_force_component_MAE_eV_per_A"), (29, "Cu_force_component_MAE_eV_per_A")]:
            mask = self.species == element
            checks.append((np.abs(pred["forces"][mask] - self.forces[mask]).mean(), scores[key]))
        for mine, recorded in checks:
            if not np.isclose(mine, recorded, rtol=1e-6):
                raise ValueError(f"Predictions give {mine}, the recorded metric is {recorded}")
