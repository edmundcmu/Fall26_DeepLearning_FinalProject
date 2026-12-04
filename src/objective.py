"""Training-only energy calibration and the shared objective (IDL Eq. 2).

One definition of Eq. (2) is used everywhere: probe training, the selector's
J(S), and final adapter training. Its torch and numpy forms must agree.

Status: implemented. EnergyCalibration and SpeciesBalancedObjective were merged
from the Full / Random LoRA runs' code (a src/ snapshot last present in commit
1cba5ee as RandomLoRA/training/src); TargetStack stacks
labels, U0 predictions and probe responses row by row for probes.py and selection.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROW_E, ROW_F_H, ROW_F_CU = 0, 1, 2


@dataclass
class EnergyCalibration:
    """Energy offsets and scales fitted on the training subset only (IDL §3.3)."""

    offsets: dict[tuple[int, int], float]  # composition_key -> mean(E_U0 - E_DFT) on train
    sigma_e: float
    sigma_h: float
    sigma_cu: float
    provenance: dict  # U0 checkpoint sha256, train file sha256, statistic used

    @classmethod
    def fit(cls, train_frames, u0_energy, u0_forces, statistic="rms", prepared_dir=None):
        """Fit offsets and sigma_* from U0 predictions on TRAIN frames only.

        Refuses frames whose source_index is not in the train manifest of
        prepared_dir (default: data.PREPARED_DIR, the full split; pass
        data.LEGACY_PREPARED_DIR for the 500/100/200 runs).
        offsets[c] = mean over train frames of composition c of (E_U0 - E_DFT);
        aligned energy = E_U0 - offsets[c]. sigma_* = rms (or std) of the aligned
        energy residuals and of every H / Cu force component residual.
        """
        import hashlib
        import json
        from pathlib import Path
        from .data import PREPARED_DIR, REPO_ROOT, composition_key

        if statistic not in ("rms", "std"):
            raise ValueError("statistic must be rms or std")
        if not train_frames:
            raise ValueError("Empty training data")

        manifest = json.loads(
            (Path(prepared_dir or PREPARED_DIR) / "manifest.json").read_text()
        )
        allowed = {
            int(item["source_index"])
            for item in manifest["structures"]
            if item["split"] == "train"
        }
        ids = [int(a.info["source_index"]) for a in train_frames]

        if len(set(ids)) != len(ids) or not set(ids) <= allowed:
            raise ValueError("Non-training or duplicate frames")

        e_pred = np.asarray(u0_energy, dtype=float)
        f_pred = np.asarray(u0_forces, dtype=float)

        e_dft = np.array([
            a.get_potential_energy() for a in train_frames
        ])
        f_dft = np.concatenate([
            a.get_forces(apply_constraint=False)
            for a in train_frames
        ])

        numbers = np.concatenate([
            a.numbers for a in train_frames
        ])
        if e_pred.shape != e_dft.shape or f_pred.shape != f_dft.shape:
            raise ValueError("Prediction shape mismatch")
        if not (np.isfinite(e_pred).all() and np.isfinite(f_pred).all()):
            raise ValueError("Non-finite U0 predictions")

        keys = [composition_key(a) for a in train_frames]
        residual = e_pred - e_dft

        offsets = {}
        for key in set(keys):
            mask = np.array([k == key for k in keys])
            offsets[key] = float(residual[mask].mean())

        aligned = residual - np.array([offsets[k] for k in keys])
        force_res = f_pred - f_dft
        h_res = force_res[numbers == 1].ravel()
        cu_res = force_res[numbers == 29].ravel()

        def scale(x):
            if not len(x):
                raise ValueError("Missing force species")
            value = float(
                np.sqrt(np.mean(x**2))
                if statistic == "rms" else np.std(x)
            )
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Invalid scale")
            return value

        baseline_dir = REPO_ROOT / "experiments/uma_cuh_baseline"
        metrics = json.loads(
            (baseline_dir / "reports/U0_val/metrics.json").read_text()
        )
        if metrics.get("label") != "U0":
            raise ValueError("Expected U0 reference metrics")

        provenance = {
            "split": "train",
            "n_frames": len(ids),
            "statistic": statistic,
            "train_sha256": manifest["file_sha256"]["train"],
            "u0_checkpoint_sha256": metrics["checkpoint_sha256"],
            "source_ids_sha256": hashlib.sha256(
                np.asarray(ids, dtype=np.int64).tobytes()
            ).hexdigest(),
        }

        return cls(
            offsets, scale(aligned),
            scale(h_res), scale(cu_res), provenance
        )

    def aligned_energy(self, energy, comp_keys):
        """energy[i] - offsets[comp_keys[i]]"""
        energy = np.asarray(energy, dtype=float)
        if energy.shape != (len(comp_keys),):
            raise ValueError("Energy shape mismatch")
        return energy - np.array([
            self.offsets[k] for k in comp_keys
        ])

    def save(self, path):
        """JSON; refuses to overwrite (calibration is part of the locked protocol)."""
        import json
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "offsets": {
                f"{a},{b}": v
                for (a, b), v in self.offsets.items()
            },
            "sigma_e": self.sigma_e,
            "sigma_h": self.sigma_h,
            "sigma_cu": self.sigma_cu,
            "provenance": self.provenance,
        }
        with path.open("x") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path):
        import json
        from pathlib import Path

        data = json.loads(Path(path).read_text())
        offsets = {
            tuple(map(int, k.split(","))): float(v)
            for k, v in data["offsets"].items()
        }
        return cls(
            offsets,
            float(data["sigma_e"]),
            float(data["sigma_h"]),
            float(data["sigma_cu"]),
            data["provenance"],
        )


@dataclass
class TargetStack:
    """Energies and force components of a frame list stacked into one vector.

    Per frame: [E, F_0x, F_0y, F_0z, F_1x, ...]; a Cu54H2 frame gives
    1 + 56*3 = 169 rows and a Cu54 frame 163 rows. The row metadata keeps
    DFT labels, U0 predictions and every probe response aligned.
    """

    values: np.ndarray        # (M,)
    frame: np.ndarray         # (M,) position of the row's frame in the frame list
    row_type: np.ndarray      # (M,) ROW_E / ROW_F_H / ROW_F_CU
    atom: np.ndarray          # (M,) atom index, -1 for energy rows
    source_index: np.ndarray  # (n_frames,) join key back to the dataset

    @classmethod
    def _build(cls, frames, energy, forces) -> TargetStack:
        """Stack per-frame energies (n_frames,) and concatenated forces (n_atoms, 3)."""
        energy = np.asarray(energy, dtype=float).reshape(-1)
        forces = np.asarray(forces, dtype=float)
        n_atoms = [len(a) for a in frames]
        if energy.shape != (len(frames),) or forces.shape != (sum(n_atoms), 3):
            raise ValueError("Energy / force shapes do not match the frames")
        numbers = np.concatenate([np.asarray(a.numbers) for a in frames])
        if not np.all(np.isin(numbers, (1, 29))):
            raise ValueError("Unexpected chemical element")

        values, frame, row_type, atom = [], [], [], []
        start = 0
        for i, n in enumerate(n_atoms):
            z = numbers[start:start + n]
            values.append(energy[i:i + 1])
            values.append(forces[start:start + n].reshape(-1))  # F_0x, F_0y, F_0z, F_1x, ...
            frame.append(np.full(1 + 3 * n, i))
            types = np.where(z == 1, ROW_F_H, ROW_F_CU)
            row_type.append(np.concatenate([[ROW_E], np.repeat(types, 3)]))
            atom.append(np.concatenate([[-1], np.repeat(np.arange(n), 3)]))
            start += n
        return cls(np.concatenate(values), np.concatenate(frame),
                   np.concatenate(row_type), np.concatenate(atom),
                   np.array([int(a.info["source_index"]) for a in frames], dtype=np.int64))

    @classmethod
    def from_labels(cls, frames) -> TargetStack:
        """DFT labels: raw energies and forces (no constraint applied)."""
        energy = [a.get_potential_energy() for a in frames]
        forces = np.concatenate([a.get_forces(apply_constraint=False) for a in frames])
        return cls._build(frames, energy, forces)

    @classmethod
    def from_predictions(cls, frames, energy, forces, calibration: EnergyCalibration) -> TargetStack:
        """Model predictions; energy rows are aligned (E - offset of the composition)."""
        from .data import composition_key

        aligned = calibration.aligned_energy(energy, [composition_key(a) for a in frames])
        return cls._build(frames, aligned, forces)

    @classmethod
    def concat(cls, stacks) -> TargetStack:
        """One stack from several (e.g. probe_pool + probe_extra_a); frame positions continue."""
        stacks = list(stacks)
        if not stacks:
            raise ValueError("Nothing to concatenate")
        shifts = np.cumsum([0] + [len(s.source_index) for s in stacks[:-1]])
        out = cls(np.concatenate([s.values for s in stacks]),
                  np.concatenate([s.frame + k for s, k in zip(stacks, shifts)]),
                  np.concatenate([s.row_type for s in stacks]),
                  np.concatenate([s.atom for s in stacks]),
                  np.concatenate([s.source_index for s in stacks]))
        if len(set(out.source_index.tolist())) != len(out.source_index):
            raise ValueError("A frame appears in more than one stack")
        return out

    def assert_aligned(self, other: TargetStack) -> None:
        """Same frames in the same order, and the same row layout."""
        for name in ("source_index", "frame", "row_type", "atom"):
            if not np.array_equal(getattr(self, name), getattr(other, name)):
                raise ValueError(f"TargetStacks are not aligned ({name} differs)")
        if self.values.shape != other.values.shape:
            raise ValueError("TargetStacks are not aligned (values shape differs)")

    def __sub__(self, other: TargetStack) -> TargetStack:
        self.assert_aligned(other)
        return TargetStack(self.values - other.values, self.frame.copy(), self.row_type.copy(),
                           self.atom.copy(), self.source_index.copy())

    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        """For np.savez: {prefix/values, prefix/frame, ...}."""
        return {f"{prefix}/{k}": getattr(self, k)
                for k in ("values", "frame", "row_type", "atom", "source_index")}

    @classmethod
    def from_arrays(cls, arrays, prefix: str) -> TargetStack:
        return cls(*(np.asarray(arrays[f"{prefix}/{k}"])
                     for k in ("values", "frame", "row_type", "atom", "source_index")))


class SpeciesBalancedObjective:
    """L = 0.10 L_E + 0.45 L_F,H + 0.45 L_F,Cu (IDL Eq. 2), for batches of ASE Atoms.

    L_E    = mean over frames            of ((E_aligned - E_DFT) / sigma_e)^2
    L_F,H  = mean over H force components  of ((F - F_DFT) / sigma_h)^2
    L_F,Cu = mean over Cu force components of ((F - F_DFT) / sigma_cu)^2

    no_h_policy decides how a batch without H (Cu54 frames only) is weighted:
    - "renormalize": drop w_h and rescale w_e, w_cu to sum to 1
    - "skip_term": drop w_h and keep w_e, w_cu unchanged
    - "population_unbiased" (default): scale w_h by (H-frame fraction of the
      batch) / (H-frame fraction of the train split), so the expected H weight
      over random batches equals w_h. Used by the Full / Random LoRA runs and
      locked in configs/adapter_selection.yaml; the default so a directly built
      objective scores like those runs. The train split is read from prepared_dir
      (default: data.PREPARED_DIR, the full split).
    """

    def __init__(self, calibration, weights=(0.10, 0.45, 0.45),
                 no_h_policy="population_unbiased", prepared_dir=None):
        self.calibration = calibration
        self.weights = tuple(float(w) for w in weights)

        if len(self.weights) != 3 or any(w < 0 for w in self.weights):
            raise ValueError("Expected three nonnegative weights")
        if not np.isclose(sum(self.weights), 1.0):
            raise ValueError("Weights must sum to one")
        if no_h_policy not in ("renormalize", "skip_term", "population_unbiased"):
            raise ValueError("Invalid no-H policy")

        self.no_h_policy = no_h_policy
        self.training_h_fraction = None

        if no_h_policy == "population_unbiased":
            import json
            from pathlib import Path
            from .data import PREPARED_DIR

            manifest = json.loads(
                (Path(prepared_dir or PREPARED_DIR) / "manifest.json").read_text()
            )
            rows = [
                item for item in manifest["structures"]
                if item["split"] == "train"
            ]
            n_h = sum(
                item["formula"] == "H2Cu54"
                for item in rows
            )
            if not rows or not n_h:
                raise ValueError("Missing H training frames")
            self.training_h_fraction = n_h / len(rows)

        if min(calibration.sigma_e, calibration.sigma_h,
               calibration.sigma_cu) <= 0:
            raise ValueError("Invalid normalization scales")

    def _weights(self, has_h):
        we, wh, wcu = self.weights

        if not has_h:
            wh = 0.0
            if self.no_h_policy == "renormalize":
                z = we + wcu
                if z <= 0:
                    raise ValueError("Invalid non-H weights")
                we, wcu = we / z, wcu / z

        return we, wh, wcu

    def row_weights(self, stack):
        """Diagonal of D in Eq. (5): sum((d * residual) ** 2) equals Eq. (2) exactly.

        d[rows of type t] = sqrt(w_t / (n_t * sigma_t ** 2)), n_t = rows of type t.
        """
        types = np.asarray(stack.row_type)
        counts = [
            int(np.count_nonzero(types == t))
            for t in (ROW_E, ROW_F_H, ROW_F_CU)
        ]

        if counts[0] == 0 or counts[2] == 0:
            raise ValueError("Missing energy or Cu rows")
        if np.any(~np.isin(types, (ROW_E, ROW_F_H, ROW_F_CU))):
            raise ValueError("Unknown row type")

        if self.no_h_policy == "population_unbiased":
            h_frames = len(np.unique(
                stack.frame[types == ROW_F_H]
            ))
            batch_fraction = h_frames / len(stack.source_index)
            weights = (
                self.weights[0],
                self.weights[1] * batch_fraction
                / self.training_h_fraction,
                self.weights[2],
            )
        else:
            weights = self._weights(counts[1] > 0)
        scales = (
            self.calibration.sigma_e,
            self.calibration.sigma_h,
            self.calibration.sigma_cu,
        )

        out = np.zeros(len(types), dtype=float)

        for t, count in enumerate(counts):
            if count:
                out[types == t] = np.sqrt(
                    weights[t] / (count * scales[t] ** 2)
                )

        return out

    def numpy_value(self, residual):
        d = self.row_weights(residual)
        return float(np.sum((d * residual.values) ** 2))

    def _components(self, energy, forces, batch):
        import torch
        from .data import composition_key

        if not torch.is_tensor(energy) or not torch.is_tensor(forces):
            raise TypeError("Predictions must be torch tensors")
        if not isinstance(batch, (list, tuple)) or not batch:
            raise ValueError("Expected a nonempty list of ASE Atoms")

        n_atoms = sum(len(a) for a in batch)

        if energy.shape != (len(batch),):
            raise ValueError("Incorrect energy shape")
        if forces.shape != (n_atoms, 3):
            raise ValueError("Incorrect forces shape")
        if energy.device != forces.device:
            raise ValueError("Device mismatch")

        dft_e = torch.as_tensor(
            [a.get_potential_energy() for a in batch],
            device=energy.device,
            dtype=energy.dtype,
        )

        dft_f = torch.as_tensor(
            np.concatenate([
                a.get_forces(apply_constraint=False) for a in batch
            ]),
            device=forces.device,
            dtype=forces.dtype,
        )

        species = torch.as_tensor(
            np.concatenate([a.numbers for a in batch]),
            device=forces.device,
        )

        offsets = torch.as_tensor(
            [
                self.calibration.offsets[composition_key(a)]
                for a in batch
            ],
            device=energy.device,
            dtype=energy.dtype,
        )

        energy_res = (
            energy - offsets - dft_e
        ) / self.calibration.sigma_e

        force_res = forces - dft_f

        h_mask = species == 1
        cu_mask = species == 29

        if not bool(torch.all(h_mask | cu_mask)):
            raise ValueError("Unexpected chemical element")
        if not bool(torch.any(cu_mask)):
            raise ValueError("No Cu atoms")

        le = energy_res.square().mean()

        if bool(torch.any(h_mask)):
            lh = (
                force_res[h_mask] / self.calibration.sigma_h
            ).square().mean()
        else:
            lh = le.new_zeros(())

        lcu = (
            force_res[cu_mask] / self.calibration.sigma_cu
        ).square().mean()

        if self.no_h_policy == "population_unbiased":
            h_frames = sum(
                composition_key(a)[1] > 0 for a in batch
            )
            batch_fraction = h_frames / len(batch)
            weights = (
                self.weights[0],
                self.weights[1] * batch_fraction
                / self.training_h_fraction,
                self.weights[2],
            )
        else:
            weights = self._weights(bool(torch.any(h_mask)))

        return le, lh, lcu, weights

    def torch_loss(self, energy, forces, batch):
        """Scalar loss. energy: (n_sys,), forces: (n_atoms, 3); batch: list of ASE Atoms.

        Gradients reach the adapters through F = -dE/dR (double backpropagation).
        """
        le, lh, lcu, (we, wh, wcu) = self._components(
            energy, forces, batch
        )
        return we * le + wh * lh + wcu * lcu

    def force_loss(self, energy, forces, batch):
        """Force terms only, w_h L_F,H + w_cu L_F,Cu (the Force-Gradient control)."""
        _, lh, lcu, (_, wh, wcu) = self._components(energy, forces, batch)
        return wh * lh + wcu * lcu

    def parts(self, energy, forces, batch):
        le, lh, lcu, (we, wh, wcu) = self._components(
            energy, forces, batch
        )
        total = we * le + wh * lh + wcu * lcu

        return {
            "L_E": float(le.detach()),
            "L_F_H": float(lh.detach()),
            "L_F_Cu": float(lcu.detach()),
            "total": float(total.detach()),
        }


def objective_from_config(objective_cfg: dict, prepared_dir=None):
    """(SpeciesBalancedObjective, EnergyCalibration) from configs/adapter_selection.yaml.

    Refuses a calibration file whose sha256 differs from objective.calibration_sha256:
    probes, selection and final training must share one calibration.
    """
    from .data import REPO_ROOT
    from .utils.runtime import file_sha256

    path = REPO_ROOT / objective_cfg["calibration"]
    digest = file_sha256(path)
    if digest != objective_cfg["calibration_sha256"]:
        raise ValueError(f"{path}: sha256 {digest} differs from the locked calibration")
    calibration = EnergyCalibration.load(path)
    if calibration.provenance.get("statistic") != objective_cfg["scale_statistic"]:
        raise ValueError("Calibration statistic differs from objective.scale_statistic")
    objective = SpeciesBalancedObjective(
        calibration,
        weights=(objective_cfg["w_energy"], objective_cfg["w_force_h"], objective_cfg["w_force_cu"]),
        no_h_policy=objective_cfg["no_h_policy"],
        prepared_dir=prepared_dir,
    )
    return objective, calibration
