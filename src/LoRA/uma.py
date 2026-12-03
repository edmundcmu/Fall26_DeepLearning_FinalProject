"""Loading UMA from fairchem in the form the adapters need, and predicting with it."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .config import LoRAConfig
from .model import LoRAModel


def load_uma_model(checkpoint: str | Path, device: str = "cpu") -> nn.Module:
    """The raw UMA nn.Module (backbone + heads) with the unmerged traineval settings.

    The default "nitro" settings would replace the SO(2) convolutions with fused
    kernels and merge the MoLE experts, which bypasses the adapters silently.
    """
    from fairchem.core.units.mlip_unit import load_predict_unit

    unit = load_predict_unit(checkpoint, inference_settings="traineval", device=device)
    return unit.model.module


def make_graph(atoms, task: str = "oc20"):
    """ASE Atoms -> fairchem AtomicData without DFT labels (charge 0, spin 0)."""
    from fairchem.core.datasets.atomic_data import AtomicData

    clean = atoms.copy()
    clean.calc = None
    clean.info = {"charge": 0, "spin": 0}
    return AtomicData.from_ase(clean, task_name=task, r_edges=False, r_energy=False,
                               r_forces=False, r_stress=False, r_data_keys=["spin", "charge"],
                               target_dtype=torch.float32)


class AdaptedUMA(LoRAModel):
    """LoRAModel on a full UMA module, plus predict(): the whole AdaptedUMAProtocol.

    predict() is the energy / force path of the full-data Full and Random LoRA runs
    (FullLoRA_FullData/full_2250_12epochs/code/scripts/train_full_2250_12epochs.py),
    generalised from one frame to a list of frames.
    """

    def __init__(self, model: nn.Module, config: LoRAConfig, task: str = "oc20"):
        super().__init__(model, config)
        self.task = task
        self._graphs: dict[int, object] = {}  # source_index -> AtomicData (positions never change)

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, config: LoRAConfig, device: str = "cpu",
                        task: str = "oc20") -> AdaptedUMA:
        model = load_uma_model(checkpoint, device=device)
        adapted = cls(model, config, task)
        model.to(device)  # the new adapter parameters follow the base weights
        return adapted

    def _graph(self, atoms):
        key = atoms.info.get("source_index")
        if key is None:
            return make_graph(atoms, self.task)
        key = int(key)
        if key not in self._graphs:
            self._graphs[key] = make_graph(atoms, self.task)
        return self._graphs[key]

    def predict(self, frames: list, create_graph: bool):
        """(energy [n_frames], forces [n_atoms, 3]) in eV and eV/A, forces = -dE/dR.

        create_graph=True keeps the graph for a force loss; fairchem only keeps it in
        train() mode, so that combination is refused in eval() mode. With
        create_graph=False the outputs are detached (call under torch.enable_grad():
        the forces themselves are a gradient).
        """
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

        if create_graph and not self.model.training:
            raise RuntimeError("create_graph=True needs model.train(): fairchem drops the "
                               "force graph in eval() mode")
        device = next(self.model.parameters()).device
        batch = atomicdata_list_to_batch([self._graph(a) for a in frames]).to(device)
        raw = self.model(batch)

        # UMA adds batch_full / atomic_numbers_full during forward; the element
        # references are read from a CPU copy of the completed batch.
        cpu_batch = batch.clone().to("cpu")
        outputs = {}
        for name, task in self.model.tasks.items():
            if name not in raw or self.task not in task.datasets:
                continue
            prop = task.property
            if prop not in ("energy", "forces"):
                continue
            value = task.normalizer.denorm(raw[name][prop])
            if task.element_references is not None:
                # fixed constants: added without detaching the prediction
                zero = torch.zeros_like(value.detach().cpu())
                refs = task.element_references.undo_refs(cpu_batch, zero)
                value = value + refs.to(device=value.device, dtype=value.dtype)
            outputs[prop] = value

        energy = outputs["energy"].reshape(-1)
        forces = outputs["forces"].reshape(-1, 3)
        if energy.shape[0] != len(frames) or forces.shape[0] != sum(len(a) for a in frames):
            raise RuntimeError("UMA output does not match the input frames")
        if not create_graph:
            energy, forces = energy.detach(), forces.detach()
        return energy, forces
