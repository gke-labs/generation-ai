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

"""Input builder, argument validation, and active-bytes accounting for vxpu::fp4_grouped_mm."""

import re
from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = (
    "512x5120->2304 e=384",
    "512x2304->5120 e=384",
)

_SHAPE_RE = re.compile(r"^(\d+)x(\d+)->(\d+)$")
_X_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
_WEIGHT_DTYPES: dict[str, torch.dtype] = {
    "uint8": torch.uint8,
    "int8": torch.int8,
}
_SCALE_DTYPES: dict[str, torch.dtype] = {
    "e8m0": torch.float8_e8m0fnu,
    "float8_e8m0fnu": torch.float8_e8m0fnu,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def validate_fp4_grouped_mm_args(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> tuple[int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::fp4_grouped_mm.

    Returns (E, N, K, num_blocks). Preserves symbolic x.shape[0] without converting it to int.
    """
    if x.ndim != 2:
        raise ValueError(f"fp4_grouped_mm: x must be rank-2 (M, K), got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"fp4_grouped_mm: x must be bfloat16 or float16, got {x.dtype}")
    if w.ndim != 3:
        raise ValueError(f"fp4_grouped_mm: w must be rank-3 (E, N, K // 2), got {tuple(w.shape)}")
    if w.dtype not in (torch.uint8, torch.int8):
        raise ValueError(f"fp4_grouped_mm: w must be uint8 or int8, got {w.dtype}")
    if scale_inv.ndim != 3:
        raise ValueError(
            f"fp4_grouped_mm: scale_inv must be rank-3 (E, N, num_blocks), got {tuple(scale_inv.shape)}"
        )
    if scale_inv.dtype not in (torch.float8_e8m0fnu, torch.float32, torch.bfloat16):
        raise ValueError(
            f"fp4_grouped_mm: scale_inv must be float8_e8m0fnu, float32, or bfloat16, got {scale_inv.dtype}"
        )
    if offs.ndim != 1:
        raise ValueError(f"fp4_grouped_mm: offs must be rank-1 (E,), got {tuple(offs.shape)}")
    if offs.dtype != torch.int32:
        raise ValueError(f"fp4_grouped_mm: offs must be int32, got {offs.dtype}")
    if w.device != x.device or scale_inv.device != x.device or offs.device != x.device:
        raise ValueError(
            f"fp4_grouped_mm: w ({w.device}), scale_inv ({scale_inv.device}), and offs ({offs.device}) "
            f"must match x device ({x.device})"
        )

    e = int(w.shape[0])
    n = int(w.shape[1])
    k_half = int(w.shape[2])
    num_blocks = int(scale_inv.shape[2])
    if e <= 0 or n <= 0 or k_half <= 0 or num_blocks <= 0:
        raise ValueError(
            f"fp4_grouped_mm: E ({e}), N ({n}), K//2 ({k_half}), and num_blocks ({num_blocks}) must be positive"
        )
    k = k_half * 2
    if int(x.shape[1]) != k:
        raise ValueError(f"fp4_grouped_mm: x K ({x.shape[1]}) must match unpacked weight K ({k})")
    if int(scale_inv.shape[0]) != e or int(scale_inv.shape[1]) != n:
        raise ValueError(
            f"fp4_grouped_mm: scale_inv leading dims ({scale_inv.shape[0]}, {scale_inv.shape[1]}) "
            f"must match w ({e}, {n})"
        )
    if k % num_blocks != 0:
        raise ValueError(f"fp4_grouped_mm: K ({k}) must be divisible by scale_inv num_blocks ({num_blocks})")
    if int(offs.shape[0]) != e:
        raise ValueError(f"fp4_grouped_mm: offs length ({offs.shape[0]}) must match E ({e})")
    return e, n, k, num_blocks


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::fp4_grouped_mm."""
    x, w, scale_inv, offs = args[:4]
    m = int(x.shape[0])
    e = int(w.shape[0])
    active_experts = 0
    if m > 0 and e > 0:
        offs_cpu = offs.to(device="cpu", dtype=torch.int64)
        prev = 0
        for raw_end in offs_cpu.tolist():
            end = min(max(int(raw_end), prev), m)
            if end > prev:
                active_experts += 1
            prev = end
    per_expert = (
        (w.numel() // e) * w.element_size() + (scale_inv.numel() // e) * scale_inv.element_size()
    )
    total = x.numel() * x.element_size() + offs.numel() * offs.element_size() + active_experts * per_expert
    if isinstance(out, torch.Tensor):
        total += out.numel() * out.element_size()
    return int(total)


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds synthetic inputs for vxpu::fp4_grouped_mm.

    Format: '{M}x{K}->{N} e={E} [bs={B}] [bfloat16|float16|x=...] [uint8|int8|w=...] [e8m0|float32|scale=...]'
    """
    tokens = shapes.split()
    if not tokens:
        raise ValueError(f"invalid fp4_grouped_mm shapes {shapes!r}")
    match = _SHAPE_RE.match(tokens[0])
    if not match:
        raise ValueError(f"invalid fp4_grouped_mm shapes {shapes!r}; expected '{{M}}x{{K}}->{{N}} e={{E}}'")
    m, k, n = (int(g) for g in match.groups())
    num_experts = 0
    block_size = 32
    x_dtype: torch.dtype | None = None
    weight_dtype: torch.dtype | None = None
    scale_dtype: torch.dtype | None = None

    for tok in tokens[1:]:
        if tok.startswith("e="):
            num_experts = int(tok[2:])
        elif tok.startswith("bs="):
            block_size = int(tok[3:])
        elif tok.startswith("x="):
            name = tok[2:]
            if name not in _X_DTYPES:
                raise ValueError(f"unknown fp4_grouped_mm x dtype {name!r} in {shapes!r}")
            if x_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm x dtypes in {shapes!r}")
            x_dtype = _X_DTYPES[name]
        elif tok.startswith("w="):
            name = tok[2:]
            if name not in _WEIGHT_DTYPES:
                raise ValueError(f"unknown fp4_grouped_mm weight dtype {name!r} in {shapes!r}")
            if weight_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm weight dtypes in {shapes!r}")
            weight_dtype = _WEIGHT_DTYPES[name]
        elif tok.startswith("scale="):
            name = tok[6:]
            if name not in _SCALE_DTYPES:
                raise ValueError(f"unknown fp4_grouped_mm scale dtype {name!r} in {shapes!r}")
            if scale_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm scale dtypes in {shapes!r}")
            scale_dtype = _SCALE_DTYPES[name]
        elif tok in _X_DTYPES:
            if x_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm x dtypes in {shapes!r}")
            x_dtype = _X_DTYPES[tok]
        elif tok in _WEIGHT_DTYPES:
            if weight_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm weight dtypes in {shapes!r}")
            weight_dtype = _WEIGHT_DTYPES[tok]
        elif tok in ("e8m0", "float8_e8m0fnu", "float32"):
            if scale_dtype is not None:
                raise ValueError(f"conflicting fp4_grouped_mm scale dtypes in {shapes!r}")
            scale_dtype = _SCALE_DTYPES[tok]
        else:
            raise ValueError(f"unknown fp4_grouped_mm modifier {tok!r} in {shapes!r}")

    if x_dtype is None:
        x_dtype = torch.bfloat16
    if weight_dtype is None:
        weight_dtype = torch.uint8
    if scale_dtype is None:
        scale_dtype = torch.float8_e8m0fnu

    if num_experts <= 0 or k <= 0 or n <= 0 or block_size <= 0:
        raise ValueError(f"invalid fp4_grouped_mm parameters in {shapes!r}")
    if k % 2 != 0:
        raise ValueError(f"fp4_grouped_mm K ({k}) must be even in {shapes!r}")
    if k % block_size != 0:
        raise ValueError(f"fp4_grouped_mm K ({k}) must be divisible by bs ({block_size}) in {shapes!r}")

    num_blocks = k // block_size
    gen = torch.Generator(device="cpu").manual_seed(seed)

    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.25).to(device=device, dtype=x_dtype)
    raw_u8 = torch.randint(0, 256, (num_experts, n, k // 2), generator=gen, dtype=torch.uint8)
    w = raw_u8.view(weight_dtype).to(device)

    if scale_dtype == torch.float8_e8m0fnu:
        # Exponents in [120, 126] correspond to 2^-7 .. 2^-1, keeping dot products in bf16/fp16 range.
        exp_u8 = torch.randint(120, 127, (num_experts, n, num_blocks), generator=gen, dtype=torch.uint8)
        scale_inv = exp_u8.view(torch.float8_e8m0fnu).to(device)
    else:
        scale_inv = torch.empty((num_experts, n, num_blocks), dtype=torch.float32).uniform_(
            0.02, 0.25, generator=gen
        ).to(device=device, dtype=scale_dtype)

    if m == 0:
        offs = torch.zeros((num_experts,), dtype=torch.int32, device=device)
    else:
        active_cap = max(1, (num_experts * 3) // 4)
        expert_choices = torch.randint(0, active_cap, (m,), generator=gen, dtype=torch.int64)
        counts = torch.bincount(expert_choices, minlength=num_experts)
        offs = torch.cumsum(counts, dim=0).to(dtype=torch.int32, device=device)

    return x, w, scale_inv, offs
