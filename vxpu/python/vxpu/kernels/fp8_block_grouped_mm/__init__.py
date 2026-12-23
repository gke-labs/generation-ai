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

"""Input builder, argument validation, and active-bytes accounting for vxpu::fp8_block_grouped_mm."""

from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("512x2048->512 e=128 bn=128 bk=128",)

_ALLOWED_X_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_fp8_block_grouped_mm_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool,
) -> tuple[int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::fp8_block_grouped_mm.

    Returns (E, K, N) without specializing a symbolic leading M dimension on x.
    """
    if x.ndim != 2:
        raise ValueError(f"fp8_block_grouped_mm: x must be rank 2, got {tuple(x.shape)}")
    if x.dtype not in _ALLOWED_X_DTYPES:
        raise ValueError(
            f"fp8_block_grouped_mm: x dtype must be bfloat16, float16, or float32, got {x.dtype}"
        )
    if weight.ndim != 3:
        raise ValueError(f"fp8_block_grouped_mm: weight must be rank 3, got {tuple(weight.shape)}")
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"fp8_block_grouped_mm: weight dtype must be float8_e4m3fn, got {weight.dtype}")
    if weight_scale_inv.ndim != 3:
        raise ValueError(
            f"fp8_block_grouped_mm: weight_scale_inv must be rank 3, got {tuple(weight_scale_inv.shape)}"
        )
    if weight_scale_inv.dtype != torch.float32:
        raise ValueError(
            f"fp8_block_grouped_mm: weight_scale_inv dtype must be float32, got {weight_scale_inv.dtype}"
        )
    if offs.ndim != 1:
        raise ValueError(f"fp8_block_grouped_mm: offs must be rank 1, got {tuple(offs.shape)}")
    if offs.dtype != torch.int32:
        raise ValueError(f"fp8_block_grouped_mm: offs dtype must be int32, got {offs.dtype}")
    if weight.device != x.device or weight_scale_inv.device != x.device or offs.device != x.device:
        raise ValueError(
            f"fp8_block_grouped_mm: all tensors must share x device ({x.device}), got "
            f"weight={weight.device}, weight_scale_inv={weight_scale_inv.device}, offs={offs.device}"
        )
    if block_n <= 0 or block_k <= 0:
        raise ValueError(
            f"fp8_block_grouped_mm: block_n ({block_n}) and block_k ({block_k}) must be positive"
        )

    e = int(weight.shape[0])
    k = int(x.shape[1])
    if e <= 0 or k <= 0:
        raise ValueError(f"fp8_block_grouped_mm: E ({e}) and K ({k}) must be positive")
    if int(offs.shape[0]) != e:
        raise ValueError(f"fp8_block_grouped_mm: offs length ({offs.shape[0]}) must match E ({e})")

    if transpose_b:
        n = int(weight.shape[1])
        w_k = int(weight.shape[2])
        expected_scale = (e, (n + block_n - 1) // block_n, (k + block_k - 1) // block_k)
    else:
        w_k = int(weight.shape[1])
        n = int(weight.shape[2])
        expected_scale = (e, (k + block_k - 1) // block_k, (n + block_n - 1) // block_n)

    if n <= 0:
        raise ValueError(f"fp8_block_grouped_mm: N ({n}) must be positive")
    if w_k != k:
        raise ValueError(
            f"fp8_block_grouped_mm: weight K dim ({w_k}) must match x K dim ({k}) "
            f"for transpose_b={transpose_b}"
        )
    if tuple(weight_scale_inv.shape) != expected_scale:
        raise ValueError(
            f"fp8_block_grouped_mm: weight_scale_inv shape {tuple(weight_scale_inv.shape)} "
            f"does not match expected {expected_scale}"
        )
    return e, k, n


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes HBM bytes read and written for active experts, activations, and offsets."""
    x, weight, weight_scale_inv, offs, _, _, _ = args
    m = int(x.shape[0])
    e = int(weight.shape[0])
    offs_cpu: list[int] = offs.to(device="cpu", dtype=torch.int64).tolist()
    prev = 0
    active_experts = 0
    for raw_end in offs_cpu:
        end = min(max(raw_end, prev), m)
        if end > prev:
            active_experts += 1
        prev = end

    per_expert = (
        (weight.numel() // e) * weight.element_size()
        + (weight_scale_inv.numel() // e) * weight_scale_inv.element_size()
    )
    total = (
        x.numel() * x.element_size()
        + offs.numel() * offs.element_size()
        + active_experts * per_expert
    )
    if isinstance(out, torch.Tensor):
        total += out.numel() * out.element_size()
    return total


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool]:
    """Builds synthetic inputs for vxpu::fp8_block_grouped_mm.

    Parses '{M}x{K}->{N} e={E}' with optional modifiers 'bn={block_n}' (default 128),
    'bk={block_k}' (default 128), 'transpose_b=0|1|false|true' (default True), and
    dtype ('bfloat16', 'float16', 'float32', default 'bfloat16').
    """
    tokens = shapes.strip().split()
    if not tokens or "->" not in tokens[0] or "x" not in tokens[0].split("->", 1)[0]:
        raise ValueError(
            f"invalid fp8_block_grouped_mm shapes {shapes!r}; expected '{{M}}x{{K}}->{{N}} e={{E}}'"
        )
    left, n_str = tokens[0].split("->", 1)
    m_str, k_str = left.split("x", 1)
    m, k, n = int(m_str), int(k_str), int(n_str)

    num_experts: int | None = None
    block_n = 128
    block_k = 128
    transpose_b = True
    dtype: torch.dtype = torch.bfloat16

    for tok in tokens[1:]:
        if tok.startswith("e="):
            num_experts = int(tok[2:])
        elif tok.startswith("bn="):
            block_n = int(tok[3:])
        elif tok.startswith("bk="):
            block_k = int(tok[3:])
        elif tok.startswith("transpose_b="):
            val = tok[12:].lower()
            if val in ("1", "true"):
                transpose_b = True
            elif val in ("0", "false"):
                transpose_b = False
            else:
                raise ValueError(f"invalid transpose_b value {tok!r} in {shapes!r}")
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown fp8_block_grouped_mm modifier {tok!r} in {shapes!r}")

    if (
        num_experts is None
        or num_experts <= 0
        or m < 0
        or k <= 0
        or n <= 0
        or block_n <= 0
        or block_k <= 0
    ):
        raise ValueError(f"invalid fp8_block_grouped_mm dimensions in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    w_shape = (num_experts, n, k) if transpose_b else (num_experts, k, n)
    s_shape = (
        (num_experts, (n + block_n - 1) // block_n, (k + block_k - 1) // block_k)
        if transpose_b
        else (num_experts, (k + block_k - 1) // block_k, (n + block_n - 1) // block_n)
    )
    weight = (torch.randn(w_shape, generator=gen, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn).to(device)
    weight_scale_inv = (
        torch.empty(s_shape, dtype=torch.float32).uniform_(0.01, 0.2, generator=gen).to(device)
    )
    if m == 0:
        offs = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    else:
        expert_choices = torch.randint(0, num_experts, (m,), generator=gen, dtype=torch.int64)
        counts = torch.bincount(expert_choices, minlength=num_experts)
        offs = torch.cumsum(counts, dim=0).to(dtype=torch.int32, device=device)
    return x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b
