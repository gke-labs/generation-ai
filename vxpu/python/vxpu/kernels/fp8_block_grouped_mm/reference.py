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

"""Custom op, selection context, fake, and reference implementation for vxpu::fp8_block_grouped_mm."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_fp8_block_grouped_mm_args


def _dequant_fp8_block(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    b0: int,
    b1: int,
) -> torch.Tensor:
    """Dequantizes 2D block-scaled float8_e4m3fn weights to float32."""
    d0, d1 = weight.shape[-2], weight.shape[-1]
    scale = (
        scale_inv.repeat_interleave(b0, dim=-2)[..., :d0, :]
        .repeat_interleave(b1, dim=-1)[..., :d1]
    )
    return weight.to(torch.float32) * scale


@ops.register_op("vxpu::fp8_block_grouped_mm", mutates_args=())  # pure tensor work on every device: capturable
def fp8_block_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool = True,
) -> torch.Tensor:
    """Computes grouped matmul over a 3D bank of block-scaled float8_e4m3fn expert weights.

    Accepts x [M, K] in bfloat16/float16/float32, offs [E] int32 monotonically
    non-decreasing cumulative end offsets in [0, M], and 3D expert weights/scales.
    When transpose_b is True, weight is [E, N, K] and weight_scale_inv is
    [E, ceil(N / block_n), ceil(K / block_k)], computing x_e @ W_e.T. When
    transpose_b is False, weight is [E, K, N] and weight_scale_inv is
    [E, ceil(K / block_k), ceil(N / block_n)], computing x_e @ W_e.
    Returns [M, N] in x.dtype.
    """
    _, _, n = validate_fp8_block_grouped_mm_args(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b
    )
    if x.is_meta:
        return x.new_empty((x.shape[0], n))
    return cast(
        torch.Tensor,
        ops.select(
            "vxpu::fp8_block_grouped_mm",
            x,
            weight,
            weight_scale_inv,
            offs,
            block_n,
            block_k,
            transpose_b,
        ).fn(x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b),
    )


@ops.register_context("vxpu::fp8_block_grouped_mm")
def _fp8_block_grouped_mm_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count for vxpu::fp8_block_grouped_mm."""
    m = x.shape[0]
    k = int(x.shape[1])
    e = int(weight.shape[0])
    n = int(weight.shape[1]) if transpose_b else int(weight.shape[2])
    tb = "T" if transpose_b else "N"
    ctx: dict[str, Any] = {"dtype": x.dtype}
    if type(m) is int:
        ctx["rows"] = m
    return (
        x.device.type,
        f"{m}x{k}->{n} e={e} bn={block_n} bk={block_k} {tb}",
        ctx,
    )


@plan.implementation(
    "vxpu::fp8_block_grouped_mm",
    "reference",
    when="pure-PyTorch per-group block-scaled FP8 dequantization and float32 matmul",
    reference=True,
)
def _fp8_block_grouped_mm_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool = True,
    *,
    tk: Any = None,
) -> torch.Tensor:
    e, _, n = validate_fp8_block_grouped_mm_args(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b
    )
    m = x.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, n))

    b0, b1 = (block_n, block_k) if transpose_b else (block_k, block_n)

    if tk is not None or x.device.type in ("xla", "tpu") or torch.compiler.is_compiling():
        x_f32 = x.to(torch.float32)
        row_idx = torch.cumsum(torch.ones_like(x[:, 0], dtype=offs.dtype), dim=0, dtype=offs.dtype) - 1
        out_f32 = torch.zeros_like(x_f32[:, :1]).expand(-1, n)
        prev = torch.zeros((), dtype=offs.dtype, device=x.device)
        for idx in range(e):
            end = torch.maximum(offs[idx], prev)
            w_e = _dequant_fp8_block(weight[idx], weight_scale_inv[idx], b0, b1)
            rhs_e = w_e.transpose(0, 1) if transpose_b else w_e
            in_group = (row_idx >= prev) & (row_idx < end)
            out_f32 = torch.where(in_group.unsqueeze(-1), torch.matmul(x_f32, rhs_e), out_f32)
            prev = end
        return out_f32.to(x.dtype)

    out = torch.zeros((m, n), dtype=x.dtype, device=x.device)
    offs_cpu = offs.to(device="cpu", dtype=torch.int64)
    prev = 0
    for idx in range(e):
        raw_end = int(offs_cpu[idx].item())
        end = min(max(raw_end, prev), m)
        if end > prev:
            w_e = _dequant_fp8_block(weight[idx], weight_scale_inv[idx], b0, b1)
            rhs_e = w_e.transpose(0, 1) if transpose_b else w_e
            out[prev:end] = torch.matmul(x[prev:end].to(torch.float32), rhs_e).to(x.dtype)
        prev = end
    return out


@ops.register_fake("vxpu::fp8_block_grouped_mm")
def _fp8_block_grouped_mm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool = True,
) -> torch.Tensor:
    _, _, n = validate_fp8_block_grouped_mm_args(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b
    )
    return x.new_empty((x.shape[0], n))
