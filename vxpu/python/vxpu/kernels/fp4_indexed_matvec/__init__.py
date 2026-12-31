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

"""Input builder, argument validation, and active-bytes accounting for vxpu::fp4_indexed_matvec."""

import math
from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x5120->2304 e=384 k=6", "8x5120->2304 e=384 k=6")

_PACKED_DTYPES: frozenset[torch.dtype] = frozenset((torch.uint8, torch.int8))
_SCALE_DTYPES: frozenset[torch.dtype] = frozenset((torch.float8_e8m0fnu, torch.float32, torch.bfloat16))
_INDEX_DTYPES: frozenset[torch.dtype] = frozenset((torch.int32, torch.int64))
_WS_X_DTYPES: frozenset[torch.dtype] = frozenset((torch.bfloat16, torch.float16))
_WS_WEIGHT_DTYPES: frozenset[torch.dtype] = frozenset((torch.float32, torch.bfloat16, torch.float16))

_WEIGHT_DTYPE_NAMES: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "int8": torch.int8,
}
_SCALE_DTYPE_NAMES: dict[str, torch.dtype] = {
    "e8m0": torch.float8_e8m0fnu,
    "float8_e8m0fnu": torch.float8_e8m0fnu,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def validate_fp4_indexed_matvec_args(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::fp4_indexed_matvec.

    Returns (E, N, K, num_blocks, top_k) without specializing a symbolic leading M dimension on x.
    """
    if x.ndim not in (2, 3):
        raise ValueError(
            f"fp4_indexed_matvec: x must be rank-2 (M, K) or rank-3 (M, top_k, K), got {tuple(x.shape)}"
        )
    if x.dtype != torch.bfloat16:
        raise ValueError(f"fp4_indexed_matvec: x must be bfloat16, got {x.dtype}")
    if packed_weight.ndim != 3:
        raise ValueError(
            f"fp4_indexed_matvec: packed_weight must be rank-3 (E, N, K // 2), got {tuple(packed_weight.shape)}"
        )
    if packed_weight.dtype not in _PACKED_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec: packed_weight must be uint8 or int8, got {packed_weight.dtype}"
        )
    if scale.ndim != 3:
        raise ValueError(
            f"fp4_indexed_matvec: scale must be rank-3 (E, N, num_blocks), got {tuple(scale.shape)}"
        )
    if scale.dtype not in _SCALE_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec: scale must be float8_e8m0fnu, float32, or bfloat16, got {scale.dtype}"
        )
    if expert_indices.ndim != 2:
        raise ValueError(
            f"fp4_indexed_matvec: expert_indices must be rank-2 (M, top_k), got {tuple(expert_indices.shape)}"
        )
    if expert_indices.dtype not in _INDEX_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec: expert_indices must be int32 or int64, got {expert_indices.dtype}"
        )
    if packed_weight.device != x.device or scale.device != x.device or expert_indices.device != x.device:
        raise ValueError(
            f"fp4_indexed_matvec: packed_weight ({packed_weight.device}), scale ({scale.device}), "
            f"and expert_indices ({expert_indices.device}) must match x device ({x.device})"
        )

    E = int(packed_weight.shape[0])
    N = int(packed_weight.shape[1])
    k_half = int(packed_weight.shape[2])
    num_blocks = int(scale.shape[2])
    top_k = int(expert_indices.shape[1])
    if E <= 0 or N <= 0 or k_half <= 0 or num_blocks <= 0 or top_k <= 0:
        raise ValueError(
            f"fp4_indexed_matvec: E ({E}), N ({N}), K//2 ({k_half}), num_blocks ({num_blocks}), "
            f"and top_k ({top_k}) must be positive"
        )
    K = k_half * 2
    if int(x.shape[-1]) != K:
        raise ValueError(f"fp4_indexed_matvec: x K ({x.shape[-1]}) must match unpacked weight K ({K})")
    if int(scale.shape[0]) != E or int(scale.shape[1]) != N:
        raise ValueError(
            f"fp4_indexed_matvec: scale leading dims ({scale.shape[0]}, {scale.shape[1]}) "
            f"must match packed_weight ({E}, {N})"
        )
    if K % num_blocks != 0:
        raise ValueError(
            f"fp4_indexed_matvec: K ({K}) must be divisible by scale num_blocks ({num_blocks})"
        )
    if expert_indices.shape[0] != x.shape[0]:
        raise ValueError(
            f"fp4_indexed_matvec: expert_indices rows ({expert_indices.shape[0]}) must match x rows ({x.shape[0]})"
        )
    if x.ndim == 3 and int(x.shape[1]) != top_k:
        raise ValueError(
            f"fp4_indexed_matvec: x top_k ({x.shape[1]}) must match expert_indices top_k ({top_k})"
        )
    return E, N, K, num_blocks, top_k


def validate_fp4_indexed_matvec_swiglu_args(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[int, int, int, int, int]:
    """Validates arguments for vxpu::fp4_indexed_matvec_swiglu over [E, 2*N, K//2] weights.

    Returns (E, N, K, num_blocks, top_k) where N is the SwiGLU output width (half of the
    concatenated [gate; up] weight row count).
    """
    E, n2, K, num_blocks, top_k = validate_fp4_indexed_matvec_args(
        x, packed_weight, scale, expert_indices
    )
    if n2 % 2 != 0:
        raise ValueError(
            f"fp4_indexed_matvec_swiglu: packed_weight N ({n2}) must be even for [gate; up] split"
        )
    if not math.isfinite(swiglu_limit) or swiglu_limit < 0.0:
        raise ValueError(
            f"fp4_indexed_matvec_swiglu: swiglu_limit must be finite and non-negative, got {swiglu_limit}"
        )
    return E, n2 // 2, K, num_blocks, top_k


def validate_fp4_indexed_matvec_weighted_sum_args(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> tuple[int, int, int, int, int]:
    """Validates arguments for vxpu::fp4_indexed_matvec_weighted_sum.

    Accepts x as [M, top_k, K], [top_k, K] (M=1), or [B, S, top_k, K] (M=B*S) in bfloat16 or
    float16, expert_indices and expert_weights as [M, top_k], and optional residual [M, N].
    Returns (E, N, K, num_blocks, top_k) without specializing a symbolic leading M dimension.
    """
    if x.ndim not in (2, 3, 4):
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: x must have rank 2, 3, or 4, got {tuple(x.shape)}"
        )
    if x.dtype not in _WS_X_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: x must be bfloat16 or float16, got {x.dtype}"
        )
    if packed_weight.ndim != 3 or packed_weight.dtype not in _PACKED_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: packed_weight must be rank-3 uint8/int8, got "
            f"{tuple(packed_weight.shape)} ({packed_weight.dtype})"
        )
    if scale.ndim != 3 or scale.dtype not in _SCALE_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: scale must be rank-3 e8m0/float32/bfloat16, got "
            f"{tuple(scale.shape)} ({scale.dtype})"
        )
    if expert_indices.ndim != 2 or expert_indices.dtype not in _INDEX_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: expert_indices must be rank-2 int32/int64, got "
            f"{tuple(expert_indices.shape)} ({expert_indices.dtype})"
        )
    if expert_weights.ndim != 2 or expert_weights.dtype not in _WS_WEIGHT_DTYPES:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: expert_weights must be rank-2 float32/bfloat16/float16, got "
            f"{tuple(expert_weights.shape)} ({expert_weights.dtype})"
        )
    if (
        packed_weight.device != x.device
        or scale.device != x.device
        or expert_indices.device != x.device
        or expert_weights.device != x.device
    ):
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: all tensors must match x device ({x.device})"
        )

    E = int(packed_weight.shape[0])
    N = int(packed_weight.shape[1])
    k_half = int(packed_weight.shape[2])
    num_blocks = int(scale.shape[2])
    top_k = int(expert_indices.shape[1])
    if E <= 0 or N <= 0 or k_half <= 0 or num_blocks <= 0 or top_k <= 0:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: E ({E}), N ({N}), K//2 ({k_half}), "
            f"num_blocks ({num_blocks}), and top_k ({top_k}) must be positive"
        )
    K = k_half * 2
    if int(x.shape[-1]) != K or int(x.shape[-2]) != top_k:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: x trailing dims {tuple(x.shape[-2:])} must match ({top_k}, {K})"
        )
    if int(scale.shape[0]) != E or int(scale.shape[1]) != N or K % num_blocks != 0:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: scale shape {tuple(scale.shape)} incompatible with "
            f"packed_weight ({E}, {N}, {k_half})"
        )
    m_x = 1 if x.ndim == 2 else (x.shape[0] if x.ndim == 3 else x.shape[0] * x.shape[1])
    if expert_indices.shape[0] != m_x:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: expert_indices rows ({expert_indices.shape[0]}) "
            f"must match x tokens ({m_x})"
        )
    if expert_weights.shape[0] != expert_indices.shape[0] or int(expert_weights.shape[1]) != top_k:
        raise ValueError(
            f"fp4_indexed_matvec_weighted_sum: expert_weights shape {tuple(expert_weights.shape)} "
            f"must match expert_indices {tuple(expert_indices.shape)}"
        )
    if residual is not None:
        if residual.device != x.device:
            raise ValueError(
                f"fp4_indexed_matvec_weighted_sum: residual device ({residual.device}) must match x ({x.device})"
            )
        if residual.dtype not in (x.dtype, torch.float32):
            raise ValueError(
                f"fp4_indexed_matvec_weighted_sum: residual dtype ({residual.dtype}) must match "
                f"x ({x.dtype}) or float32"
            )
        if residual.ndim != 2 or residual.shape[0] != expert_indices.shape[0] or int(residual.shape[1]) != N:
            raise ValueError(
                f"fp4_indexed_matvec_weighted_sum: residual shape {tuple(residual.shape)} must be "
                f"({expert_indices.shape[0]}, {N})"
            )
    return E, N, K, num_blocks, top_k


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::fp4_indexed_matvec(_swiglu)."""
    x, packed_weight, scale, expert_indices = args[:4]
    num_experts = int(packed_weight.shape[0])
    if expert_indices.numel() > 0:
        torch_mod: Any = torch
        clamped = expert_indices.clamp(0, num_experts - 1)
        n_active = int(torch_mod.unique(clamped).numel())
    else:
        n_active = 0
    per_expert = (
        (packed_weight.numel() // num_experts) * packed_weight.element_size()
        + (scale.numel() // num_experts) * scale.element_size()
    )
    total = x.numel() * x.element_size() + expert_indices.numel() * expert_indices.element_size()
    if isinstance(out, torch.Tensor):
        total += out.numel() * out.element_size()
    return total + n_active * per_expert


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds synthetic inputs for vxpu::fp4_indexed_matvec.

    Parses '{M}x{K}->{N} e={E} k={top_k}' with optional modifiers:
    - 'bs={block_size}' (default 32)
    - '2d' (default) or '3d' for shared [M, K] or per-expert [M, top_k, K] activations
    - 'uint8' (default) or 'int8' for packed_weight dtype
    - 'e8m0'/'float8_e8m0fnu' (default), 'float32', or 'bfloat16' for scale dtype
    """
    tokens = shapes.strip().split()
    if not tokens or "->" not in tokens[0] or "x" not in tokens[0]:
        raise ValueError(
            f"invalid fp4_indexed_matvec shapes {shapes!r}; expected '{{M}}x{{K}}->{{N}} e={{E}} k={{top_k}}'"
        )
    left, n_str = tokens[0].split("->", 1)
    m_str, k_str = left.split("x", 1)
    M, K, N = int(m_str), int(k_str), int(n_str)

    num_experts: int | None = None
    top_k: int | None = None
    block_size = 32
    rank_tag: str | None = None
    weight_dtype: torch.dtype | None = None
    scale_dtype: torch.dtype | None = None
    for tok in tokens[1:]:
        if tok.startswith("e="):
            num_experts = int(tok[2:])
        elif tok.startswith("k="):
            top_k = int(tok[2:])
        elif tok.startswith("bs="):
            block_size = int(tok[3:])
        elif tok in ("2d", "3d"):
            if rank_tag is not None and rank_tag != tok:
                raise ValueError(f"conflicting fp4_indexed_matvec rank modifiers in {shapes!r}")
            rank_tag = tok
        elif tok in _WEIGHT_DTYPE_NAMES:
            dt = _WEIGHT_DTYPE_NAMES[tok]
            if weight_dtype is not None and weight_dtype != dt:
                raise ValueError(f"conflicting fp4_indexed_matvec weight dtypes in {shapes!r}")
            weight_dtype = dt
        elif tok in _SCALE_DTYPE_NAMES:
            dt = _SCALE_DTYPE_NAMES[tok]
            if scale_dtype is not None and scale_dtype != dt:
                raise ValueError(f"conflicting fp4_indexed_matvec scale dtypes in {shapes!r}")
            scale_dtype = dt
        else:
            raise ValueError(f"unknown fp4_indexed_matvec modifier {tok!r} in {shapes!r}")

    if (
        num_experts is None
        or top_k is None
        or num_experts <= 0
        or top_k <= 0
        or M < 0
        or K <= 0
        or N <= 0
        or K % 2 != 0
        or block_size <= 0
        or K % block_size != 0
    ):
        raise ValueError(f"invalid fp4_indexed_matvec parameters in {shapes!r}")

    w_dtype = weight_dtype if weight_dtype is not None else torch.uint8
    s_dtype = scale_dtype if scale_dtype is not None else torch.float8_e8m0fnu
    num_blocks = K // block_size

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_shape: tuple[int, ...] = (M, top_k, K) if rank_tag == "3d" else (M, K)
    x = torch.randn(x_shape, generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)

    packed_u8 = torch.randint(0, 256, (num_experts, N, K // 2), generator=gen, dtype=torch.uint8)
    packed_weight = (packed_u8 if w_dtype == torch.uint8 else packed_u8.view(torch.int8)).to(device)

    if s_dtype == torch.float8_e8m0fnu:
        # Generate exponent bytes in [119, 126] -> scales 2^-8 .. 2^-1 without a float32 intermediate.
        scale_cpu = torch.randint(119, 127, (num_experts, N, num_blocks), generator=gen, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        scale = scale_cpu.to(device)
    else:
        scale_cpu = torch.empty((num_experts, N, num_blocks), dtype=torch.float32).uniform_(
            0.005, 0.25, generator=gen
        )
        scale = scale_cpu.to(device=device, dtype=s_dtype)

    if M > 0 and top_k <= num_experts:
        logits = torch.rand((M, num_experts), generator=gen, dtype=torch.float32)
        expert_indices = torch.topk(logits, k=top_k, dim=-1).indices.to(device=device, dtype=torch.int64)
    else:
        expert_indices = torch.randint(0, num_experts, (M, top_k), generator=gen, dtype=torch.int64).to(device)
    return x, packed_weight, scale, expert_indices
