# pyright: strict
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight LoRA adapters for pure-PyTorch linear layers."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator
import contextlib
import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Linear

__all__ = ["DEFAULT_LORA_TARGETS", "LoRALinear", "attach_lora", "disable_lora", "merge_lora"]

DEFAULT_LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


def _is_quantized_base(base: nn.Linear) -> bool:
    if isinstance(base, Linear) and base.weight_scale_inv is not None:
        return True
    return not base.weight.is_floating_point() or base.weight.element_size() <= 1


def _iter_submodules(module: nn.Module) -> Iterator[tuple[nn.Module, str, str, nn.Module]]:
    if isinstance(module, LoRALinear):
        return
    skip_prefix = ""
    entries = list(cast(Iterable[tuple[str, nn.Module]], module.named_modules(remove_duplicate=False)))
    for full_name, child in entries:
        if not full_name or (skip_prefix and full_name.startswith(skip_prefix)):
            continue
        skip_prefix = f"{full_name}." if isinstance(child, LoRALinear) else ""
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        yield parent, attr, full_name, child


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear layer with trainable low-rank adapters."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        generator: torch.Generator | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.enabled = True
        device = base.weight.device
        if device.type == "meta":
            a_tensor = torch.empty((rank, base.in_features), device=device, dtype=dtype)
        else:
            init_device = generator.device if generator is not None else torch.device("cpu")
            a_tensor = torch.empty((rank, base.in_features), device=init_device, dtype=dtype)
            nn.init.kaiming_uniform_(a_tensor, a=math.sqrt(5), generator=generator)
            a_tensor = a_tensor.to(device)
        self.lora_a = nn.Parameter(a_tensor)
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=dtype))
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.base.in_features}, out_features={self.base.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, enabled={self.enabled}"
        )


@contextlib.contextmanager
def disable_lora(module: nn.Module) -> Generator[None]:
    """Temporarily disables LoRA adapters on module to evaluate the frozen base model."""
    adapters = [m for m in module.modules() if isinstance(m, LoRALinear)]
    saved_states = [m.enabled for m in adapters]
    for adapter in adapters:
        adapter.enabled = False
    try:
        yield
    finally:
        for adapter, was_enabled in zip(adapters, saved_states, strict=True):
            adapter.enabled = was_enabled


def attach_lora(
    module: nn.Module,
    targets: Iterable[str] = DEFAULT_LORA_TARGETS,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 42,
    *,
    dtype: torch.dtype = torch.float32,
    freeze_base: bool = True,
) -> int:
    """Replaces matching nn.Linear submodules on module with LoRALinear adapters."""
    if rank < 1:
        raise ValueError(f"LoRA rank must be >= 1, got {rank}.")
    target_set = frozenset(targets)
    if freeze_base:
        for sub in module.modules():
            if not isinstance(sub, LoRALinear):
                for param in sub.parameters(recurse=False):
                    param.requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    wrapped: dict[int, LoRALinear] = {}
    for parent, attr, _, child in _iter_submodules(module):
        if isinstance(child, nn.Linear) and attr in target_set:
            adapter = wrapped.get(id(child))
            if adapter is None:
                adapter = LoRALinear(child, rank=rank, alpha=alpha, generator=gen, dtype=dtype)
                wrapped[id(child)] = adapter
            setattr(parent, attr, adapter)
    return len(wrapped)


def merge_lora(module: nn.Module) -> int:
    """Merges LoRALinear adapters into their base weights and unwraps each layer."""
    if isinstance(module, LoRALinear):
        raise ValueError("Pass the parent module containing LoRALinear layers to merge_lora.")
    adapters = [
        (parent, attr, full_name, child)
        for parent, attr, full_name, child in _iter_submodules(module)
        if isinstance(child, LoRALinear)
    ]
    for _, _, full_name, child in adapters:
        if _is_quantized_base(child.base):
            raise ValueError(
                f"Cannot merge LoRA adapter {full_name!r} in place into quantized or FP8 base layer "
                f"(weight dtype {child.base.weight.dtype})."
            )
    merged_ids: set[int] = set()
    with torch.no_grad():
        for parent, attr, _, child in adapters:
            if id(child) not in merged_ids:
                delta = (child.lora_b.detach() @ child.lora_a.detach()) * child.scale
                base_w = child.base.weight.detach()
                acc_dtype = torch.promote_types(base_w.dtype, delta.dtype)
                merged_w = (base_w.to(acc_dtype) + delta.to(acc_dtype)).to(base_w.dtype)
                child.base.weight = nn.Parameter(merged_w, requires_grad=False)
                merged_ids.add(id(child))
            setattr(parent, attr, child.base)
    return len(merged_ids)
