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

"""Input builder, argument validation, and active-bytes accounting for vxpu::bf16_indexed_matvec."""

from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x2048->2816 e=64 k=6", "8x2048->2816 e=64 k=6")

_INDEX_DTYPES: frozenset[torch.dtype] = frozenset((torch.int32, torch.int64))


def validate_bf16_indexed_matvec_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> tuple[int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::bf16_indexed_matvec.

    Returns (E, N, K, top_k) without specializing a symbolic leading M dimension on x.
    """
    if x.ndim not in (2, 3):
        raise ValueError(
            f"bf16_indexed_matvec: x must be rank-2 (M, K) or rank-3 (M, top_k, K), got {tuple(x.shape)}"
        )
    if x.dtype != torch.bfloat16:
        raise ValueError(f"bf16_indexed_matvec: x must be bfloat16, got {x.dtype}")
    if weight.ndim != 3:
        raise ValueError(f"bf16_indexed_matvec: weight must be rank-3 (E, N, K), got {tuple(weight.shape)}")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"bf16_indexed_matvec: weight must be bfloat16, got {weight.dtype}")
    if expert_indices.ndim != 2:
        raise ValueError(
            f"bf16_indexed_matvec: expert_indices must be rank-2 (M, top_k), got {tuple(expert_indices.shape)}"
        )
    if expert_indices.dtype not in _INDEX_DTYPES:
        raise ValueError(
            f"bf16_indexed_matvec: expert_indices must be int32 or int64, got {expert_indices.dtype}"
        )
    if weight.device != x.device or expert_indices.device != x.device:
        raise ValueError(
            f"bf16_indexed_matvec: weight ({weight.device}) and expert_indices ({expert_indices.device}) "
            f"must match x device ({x.device})"
        )

    E, N, K = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    top_k = int(expert_indices.shape[1])
    if E <= 0 or N <= 0 or K <= 0 or top_k <= 0:
        raise ValueError(
            f"bf16_indexed_matvec: E ({E}), N ({N}), K ({K}), and top_k ({top_k}) must be positive"
        )
    if int(x.shape[-1]) != K:
        raise ValueError(f"bf16_indexed_matvec: x K ({x.shape[-1]}) must match weight K ({K})")
    if expert_indices.shape[0] != x.shape[0]:
        raise ValueError(
            f"bf16_indexed_matvec: expert_indices rows ({expert_indices.shape[0]}) must match x rows ({x.shape[0]})"
        )
    if x.ndim == 3 and int(x.shape[1]) != top_k:
        raise ValueError(
            f"bf16_indexed_matvec: x top_k ({x.shape[1]}) must match expert_indices top_k ({top_k})"
        )
    return E, N, K, top_k


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::bf16_indexed_matvec."""
    x, weight, expert_indices = args
    if expert_indices.numel() > 0:
        torch_mod: Any = torch
        n_active = int(torch_mod.unique(expert_indices).numel())
    else:
        n_active = 0
    num_experts = int(weight.shape[0])
    per_expert = (weight.numel() // num_experts) * weight.element_size()
    total = x.numel() * x.element_size() + expert_indices.numel() * expert_indices.element_size()
    if isinstance(out, torch.Tensor):
        total += out.numel() * out.element_size()
    return total + n_active * per_expert


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds synthetic inputs for vxpu::bf16_indexed_matvec.

    Parses '{M}x{K}->{N} e={E} k={top_k}' with an optional '2d' or '3d' modifier
    to produce shared activations [M, K] (default) or per-expert activations [M, top_k, K].
    """
    tokens = shapes.strip().split()
    if not tokens or "->" not in tokens[0] or "x" not in tokens[0]:
        raise ValueError(
            f"invalid bf16_indexed_matvec shapes {shapes!r}; expected '{{M}}x{{K}}->{{N}} e={{E}} k={{top_k}}'"
        )
    left, n_str = tokens[0].split("->", 1)
    m_str, k_str = left.split("x", 1)
    M, K, N = int(m_str), int(k_str), int(n_str)

    num_experts: int | None = None
    top_k: int | None = None
    rank_tag: str | None = None
    for tok in tokens[1:]:
        if tok.startswith("e="):
            num_experts = int(tok[2:])
        elif tok.startswith("k="):
            top_k = int(tok[2:])
        elif tok in ("2d", "3d"):
            if rank_tag is not None and rank_tag != tok:
                raise ValueError(f"conflicting bf16_indexed_matvec rank modifiers in {shapes!r}")
            rank_tag = tok
        else:
            raise ValueError(f"unknown bf16_indexed_matvec modifier {tok!r} in {shapes!r}")
    if num_experts is None or top_k is None or num_experts <= 0 or top_k <= 0 or M < 0 or K <= 0 or N <= 0:
        raise ValueError(f"invalid bf16_indexed_matvec parameters in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_shape: tuple[int, ...] = (M, top_k, K) if rank_tag == "3d" else (M, K)
    x = torch.randn(x_shape, generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    weight = (torch.randn((num_experts, N, K), generator=gen, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    if M > 0 and top_k <= num_experts:
        logits = torch.rand((M, num_experts), generator=gen, dtype=torch.float32)
        expert_indices = torch.topk(logits, k=top_k, dim=-1).indices.to(device=device, dtype=torch.int64)
    else:
        expert_indices = torch.randint(0, num_experts, (M, top_k), generator=gen, dtype=torch.int64).to(device)
    return x, weight, expert_indices
