"""Sparse neuron-level training wrapper for Qwen3 MLP projections.

Wraps `gate_proj`, `up_proj`, and `down_proj` so ONLY the `|S|` selected MLP neurons
per layer receive gradients and AdamW optimizer states. After training, `merge_sparse_neurons`
folds every sparse delta back into standard safetensors weights with 0ms inference overhead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseNeuronLinear(nn.Module):
    """Wraps a frozen nn.Linear and trains only a sparse subset of rows or columns.

    - For `gate_proj` and `up_proj` (shape `[intermediate, hidden]`): `dim = 0` (selected output neurons).
    - For `down_proj` (shape `[hidden, intermediate]`): `dim = 1` (selected input neurons).
    """

    def __init__(self, base_linear: nn.Linear, neuron_indices: list[int], dim: int):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.dim = dim
        self.delta_enabled = True
        idx = torch.tensor(sorted(set(neuron_indices)), dtype=torch.long, device=base_linear.weight.device)
        self.register_buffer("indices", idx)

        if len(idx) == 0:
            self.delta = None
        elif dim == 0:
            # Trainable rows: [K, in_features]
            self.delta = nn.Parameter(
                torch.zeros((len(idx), base_linear.in_features), dtype=base_linear.weight.dtype, device=base_linear.weight.device)
            )
        elif dim == 1:
            # Trainable cols: [out_features, K]
            self.delta = nn.Parameter(
                torch.zeros((base_linear.out_features, len(idx)), dtype=base_linear.weight.dtype, device=base_linear.weight.device)
            )
        else:
            raise ValueError(f"Unsupported dim={dim}; expected 0 or 1")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.delta is None or not self.delta_enabled:
            return out
        if self.dim == 0:
            # Sparse output contribution on selected neuron indices
            sparse_out = F.linear(x, self.delta)  # [..., K]
            out = out.clone()
            out.index_add_(-1, self.indices, sparse_out)
            return out
        # dim == 1: project only the selected input neuron activations
        x_sub = x.index_select(-1, self.indices)  # [..., K]
        return out + F.linear(x_sub, self.delta)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        if self.delta is not None:
            if self.dim == 0:
                self.base.weight.data.index_add_(0, self.indices, self.delta.data)
            else:
                self.base.weight.data.index_add_(1, self.indices, self.delta.data)
        return self.base


def apply_neuron_mask(model: nn.Module, layer_to_neurons: dict[int, list[int]]) -> int:
    """Freeze entire model and wrap only selected MLP neurons with SparseNeuronLinear.

    Returns total trainable parameter count.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers  # Qwen3ForCausalLM
    trainable = 0
    for layer_idx, layer in enumerate(layers):
        neurons = layer_to_neurons.get(layer_idx, [])
        if not neurons:
            continue
        mlp = layer.mlp
        mlp.gate_proj = SparseNeuronLinear(mlp.gate_proj, neurons, dim=0)
        mlp.up_proj = SparseNeuronLinear(mlp.up_proj, neurons, dim=0)
        mlp.down_proj = SparseNeuronLinear(mlp.down_proj, neurons, dim=1)
        for proj in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            if proj.delta is not None:
                trainable += proj.delta.numel()
    return trainable


def set_sparse_delta_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle sparse neuron deltas on/off so reference logprobs need zero extra VRAM."""
    for layer in model.model.layers:
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            if isinstance(mod, SparseNeuronLinear):
                mod.delta_enabled = enabled


def merge_neuron_mask(model: nn.Module) -> None:
    """Fold all SparseNeuronLinear deltas permanently into standard nn.Linear layers."""
    for layer in model.model.layers:
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            if isinstance(mod, SparseNeuronLinear):
                setattr(mlp, name, mod.merge_into_base())


def build_stratified_random_mask(
    layer_to_neurons: dict[int, list[int]],
    intermediate_size: int,
    seed: int = 2026,
) -> dict[int, list[int]]:
    """Build a layer-stratified random mask with the EXACT same neuron count per layer as `S`."""
    gen = torch.Generator().manual_seed(seed)
    rand_mask: dict[int, list[int]] = {}
    for layer_idx, neurons in layer_to_neurons.items():
        k = len(neurons)
        if k == 0:
            rand_mask[layer_idx] = []
            continue
        perm = torch.randperm(intermediate_size, generator=gen)[:k].tolist()
        rand_mask[layer_idx] = sorted(perm)
    return rand_mask
