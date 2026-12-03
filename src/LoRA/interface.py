"""What the selector code needs from the adapters, plus a CPU stand-in.

LoRA.model.LoRAModel implements every method except predict; LoRA.uma.AdaptedUMA
adds predict (fairchem batching plus F = -dE/dR) for the real model. FakeAdaptedUMA
implements the same contract with a linear toy model, so probes, training and
selection can be tested on CPU.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol


class AdaptedUMAProtocol(Protocol):
    def group_ids(self) -> list[str]: ...

    def param_count(self, group_ids: list[str]) -> int: ...
    # c_g = sum over sites of r * (d_in + d_out)   (IDL Eq. 3)

    def reset(self, group_ids: list[str], seed: int) -> None: ...
    # fresh initialization: A random, B = 0, so the output equals U0

    def activate(self, group_ids: list[str]) -> None: ...
    # only these groups contribute and require grad; backbone, routing, heads stay frozen

    def set_coefficients(self, coeffs: dict[str, float]) -> None: ...
    # scale each group's Delta W by a_g (additivity check, IDL §4.3)

    def adapter_parameters(self, group_ids: list[str]) -> Iterator: ...

    def lora_b_parameters(self, group_id: str) -> Iterator: ...
    # B matrices only; used by the Force-Gradient control

    def relative_update(self, group_id: str) -> dict[str, float]: ...
    # per site: ||B A||_F / ||W||_F

    def rescale_update(self, group_id: str, factors: dict[str, float]) -> None: ...
    # per site: B <- factor * B (Delta W = B A scales linearly)

    def predict(self, frames: list, create_graph: bool): ...
    # returns (energy [n_sys], forces [n_atoms, 3]) with forces = -dE/dR

    def save_adapters(self, path) -> None: ...

    def load_adapters(self, path) -> None: ...


class FakeAdaptedUMA:
    """Toy model with the same API for CPU unit tests.

    Each fake group g owns a fixed random linear map J_g from its parameters
    to the stacked (E, F) outputs: prediction = base + sum_g a_g J_g @ theta_g.
    Because J_g is known, probe responses and selection results are predictable:
    a probe of group g can only move the outputs inside span(J_g).
    Frames are identified by atoms.info["source_index"].
    """

    def __init__(self, frames, group_sizes: dict[str, int], seed: int):
        import numpy as np
        import torch
        from torch import nn

        self._rows = {}  # source_index -> (first row, n_atoms); rows per frame: E, F_0x, F_0y, ...
        start = 0
        for a in frames:
            self._rows[int(a.info["source_index"])] = (start, len(a))
            start += 1 + 3 * len(a)
        rng = np.random.default_rng(seed)
        self.base = torch.as_tensor(rng.normal(size=start))
        self.J = {g: torch.as_tensor(rng.normal(size=(start, n)) / np.sqrt(n))
                  for g, n in group_sizes.items()}
        self.model = nn.Module()  # holds the trainable "adapters", like LoRAModel.model
        self.model.theta = nn.ParameterDict(
            {g: nn.Parameter(torch.zeros(n, dtype=torch.float64)) for g, n in group_sizes.items()})
        self.model.requires_grad_(False)
        self._coefficients = {g: 1.0 for g in group_sizes}
        self._active: list[str] = []

    def _check(self, group_ids) -> list[str]:
        unknown = set(group_ids) - set(self.J)
        if unknown:
            raise KeyError(f"unknown adapter groups: {sorted(unknown)}")
        return list(group_ids)

    def group_ids(self) -> list[str]:
        return list(self.J)

    def param_count(self, group_ids) -> int:
        return sum(self.model.theta[g].numel() for g in self._check(group_ids))

    def reset(self, group_ids, seed: int) -> None:
        import torch

        with torch.no_grad():
            for g in self._check(group_ids):
                self.model.theta[g].zero_()
                self._coefficients[g] = 1.0

    def activate(self, group_ids) -> None:
        self._active = self._check(group_ids)
        for g, p in self.model.theta.items():
            p.requires_grad_(g in self._active)

    def active_groups(self) -> list[str]:
        return list(self._active)

    def set_coefficients(self, coeffs: dict[str, float]) -> None:
        for g, a in coeffs.items():
            self._coefficients[self._check([g])[0]] = float(a)

    def adapter_parameters(self, group_ids):
        for g in self._check(group_ids):
            yield self.model.theta[g]

    def lora_b_parameters(self, group_id: str):
        yield self.model.theta[self._check([group_id])[0]]

    def relative_update(self, group_id: str) -> dict[str, float]:
        return {f"{group_id}.theta": float(self.model.theta[group_id].detach().norm())}

    def rescale_update(self, group_id: str, factors: dict[str, float]) -> None:
        import torch

        with torch.no_grad():
            for factor in factors.values():
                self.model.theta[group_id].mul_(factor)

    def predict(self, frames: list, create_graph: bool):
        import torch

        rows = torch.cat([torch.arange(s, s + 1 + 3 * n)
                          for s, n in (self._rows[int(a.info["source_index"])] for a in frames)])
        out = self.base[rows].clone()
        for g in self._active:
            out = out + self._coefficients[g] * (self.J[g][rows] @ self.model.theta[g])
        energy, forces, start = [], [], 0
        for a in frames:
            energy.append(out[start])
            forces.append(out[start + 1:start + 1 + 3 * len(a)].reshape(-1, 3))
            start += 1 + 3 * len(a)
        energy, forces = torch.stack(energy), torch.cat(forces)
        if not create_graph:
            energy, forces = energy.detach(), forces.detach()
        return energy, forces

    def save_adapters(self, path, group_ids=None, metadata: dict | None = None) -> None:
        import torch

        groups = self._check(group_ids if group_ids is not None else self.J)
        torch.save({"state": {g: self.model.theta[g].detach().clone() for g in groups},
                    "coefficients": {g: self._coefficients[g] for g in groups},
                    "active": [g for g in self._active if g in groups],
                    "metadata": metadata or {}}, path)

    def load_adapters(self, path) -> dict:
        import torch

        payload = torch.load(path, weights_only=True)
        with torch.no_grad():
            for g, theta in payload["state"].items():
                self.model.theta[g].copy_(theta)
        self.set_coefficients(payload["coefficients"])
        self.activate(payload["active"])
        return payload["metadata"]
