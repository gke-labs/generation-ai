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

"""Input builder, argument validation, and active-bytes accounting for vxpu::fp8_block_indexed_matvec."""

from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("8x2048->768 e=128",)

_ACT_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
)


def validate_fp8_block_indexed_matvec_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> tuple[int, int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::fp8_block_indexed_matvec.

    Returns (E, N, K, scale_n, scale_k) without specializing M or reading tensor data on CPU.
    """
    if x.ndim != 2:
        raise ValueError(f"fp8_block_indexed_matvec: x must be rank-2 (M, K), got {tuple(x.shape)}")
    if x.dtype not in _ACT_DTYPES.values():
        raise ValueError(f"fp8_block_indexed_matvec: x must be bf16/fp16/fp32, got {x.dtype}")
    if weight.ndim != 3:
        raise ValueError(f"fp8_block_indexed_matvec: weight must be rank-3 (E, N, K), got {tuple(weight.shape)}")
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"fp8_block_indexed_matvec: weight must be float8_e4m3fn, got {weight.dtype}")
    if weight_scale_inv.ndim != 3:
        raise ValueError(
            f"fp8_block_indexed_matvec: weight_scale_inv must be rank-3, got {tuple(weight_scale_inv.shape)}"
        )
    if weight_scale_inv.dtype != torch.float32:
        raise ValueError(
            f"fp8_block_indexed_matvec: weight_scale_inv must be float32, got {weight_scale_inv.dtype}"
        )
    if indices.ndim != 1:
        raise ValueError(f"fp8_block_indexed_matvec: indices must be rank-1 (M,), got {tuple(indices.shape)}")
    if indices.dtype not in _INT_DTYPES:
        raise ValueError(f"fp8_block_indexed_matvec: indices must be an integer tensor, got {indices.dtype}")

    for name, tensor in (
        ("weight", weight),
        ("weight_scale_inv", weight_scale_inv),
        ("indices", indices),
    ):
        if tensor.device != x.device:
            raise ValueError(
                f"fp8_block_indexed_matvec: {name} device ({tensor.device}) must match x device ({x.device})"
            )

    if isinstance(block_n, bool) or isinstance(block_k, bool) or block_n <= 0 or block_k <= 0:
        raise ValueError(
            f"fp8_block_indexed_matvec: block_n ({block_n}) and block_k ({block_k}) must be positive integers"
        )

    E, N, K = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    if E <= 0 or N <= 0 or K <= 0:
        raise ValueError(f"fp8_block_indexed_matvec: E ({E}), N ({N}), and K ({K}) must be positive")
    if int(x.shape[1]) != K:
        raise ValueError(f"fp8_block_indexed_matvec: x K ({x.shape[1]}) must match weight K ({K})")
    if indices.shape[0] != x.shape[0]:
        raise ValueError(
            f"fp8_block_indexed_matvec: indices length ({indices.shape[0]}) must match x rows ({x.shape[0]})"
        )

    scale_n = (N + block_n - 1) // block_n
    scale_k = (K + block_k - 1) // block_k
    if tuple(weight_scale_inv.shape) != (E, scale_n, scale_k):
        raise ValueError(
            f"fp8_block_indexed_matvec: weight_scale_inv shape {tuple(weight_scale_inv.shape)} "
            f"must be ({E}, {scale_n}, {scale_k})"
        )
    return E, N, K, scale_n, scale_k


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::fp8_block_indexed_matvec."""
    x, weight, weight_scale_inv, indices, _block_n, _block_k = args
    if indices.numel() > 0:
        torch_mod: Any = torch
        n_active = int(torch_mod.unique(indices).numel())
    else:
        n_active = 0
    num_experts = int(weight.shape[0])
    per_expert = (
        (weight.numel() // num_experts) * weight.element_size()
        + (weight_scale_inv.numel() // num_experts) * weight_scale_inv.element_size()
    )
    act = x.numel() * x.element_size() + indices.numel() * indices.element_size()
    if isinstance(out, torch.Tensor):
        act += out.numel() * out.element_size()
    return act + n_active * per_expert


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Builds synthetic inputs for vxpu::fp8_block_indexed_matvec.

    Parses '{M}x{K}->{N} e={E}' with optional 'bn={block_n}' (default 128),
    'bk={block_k}' (default 128), and dtype ('bfloat16', 'float16', 'float32').
    """
    tokens = shapes.strip().split()
    if not tokens or "->" not in tokens[0] or "x" not in tokens[0]:
        raise ValueError(f"invalid fp8_block_indexed_matvec shapes {shapes!r}; expected '{{M}}x{{K}}->{{N}} e={{E}}'")

    left, n_str = tokens[0].split("->", 1)
    m_str, k_str = left.split("x", 1)
    M, K, N = int(m_str), int(k_str), int(n_str)

    num_experts: int | None = None
    block_n = 128
    block_k = 128
    dtype: torch.dtype = torch.bfloat16
    for tok in tokens[1:]:
        if tok.startswith("e="):
            num_experts = int(tok[2:])
        elif tok.startswith("bn="):
            block_n = int(tok[3:])
        elif tok.startswith("bk="):
            block_k = int(tok[3:])
        elif tok in _ACT_DTYPES:
            dtype = _ACT_DTYPES[tok]
        else:
            raise ValueError(f"unknown fp8_block_indexed_matvec modifier {tok!r} in {shapes!r}")

    if num_experts is None or num_experts <= 0 or M < 0 or K <= 0 or N <= 0 or block_n <= 0 or block_k <= 0:
        raise ValueError(f"invalid fp8_block_indexed_matvec parameters in {shapes!r}")

    scale_n = (N + block_n - 1) // block_n
    scale_k = (K + block_k - 1) // block_k
    gen = torch.Generator(device="cpu").manual_seed(seed)

    x = torch.randn((M, K), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = torch.randn((num_experts, N, K), generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn).to(device)
    weight_scale_inv = (
        torch.empty((num_experts, scale_n, scale_k), dtype=torch.float32).uniform_(0.01, 0.25, generator=gen).to(device)
    )
    indices = torch.randint(0, num_experts, (M,), generator=gen, dtype=torch.int64).to(device)
    return x, weight, weight_scale_inv, indices, block_n, block_k
