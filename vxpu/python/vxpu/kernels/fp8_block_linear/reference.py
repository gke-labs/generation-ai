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

"""Custom op, selection context, fake, and reference for vxpu::fp8_block_linear_swiglu."""

from typing import Any, Optional, cast

import torch

from ... import ops, plan
from . import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_N,
    apply_swiglu_f32,
    validate_fp8_block_linear_swiglu_args,
)


@ops.register_op("vxpu::fp8_block_linear_swiglu", mutates_args=())  # pure tensor work on every device: capturable
def fp8_block_linear_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Computes block-scaled FP8 linear fused with contiguous [gate; up] SwiGLU.

    Expects x (..., K) in bfloat16/float16/float32, weight (2 * N, K) in float8_e4m3fn
    with rows [0:N] as gate and [N:2*N] as up, weight_scale_inv (ceil(2*N / block_n),
    ceil(K / block_k)) in float32, optional bias (2 * N,), positive block_n and block_k,
    and finite swiglu_limit >= 0.0 (when > 0, clamps gate <= swiglu_limit and
    -swiglu_limit <= up <= swiglu_limit matching DeepSeekV41MLP). Returns (..., N)
    with dtype matching x.
    """
    _, N = validate_fp8_block_linear_swiglu_args(
        x, weight, weight_scale_inv, bias, block_n, block_k, swiglu_limit
    )
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (N,))
    return cast(
        torch.Tensor,
        ops.select(
            "vxpu::fp8_block_linear_swiglu",
            x,
            weight,
            weight_scale_inv,
            bias,
            block_n,
            block_k,
            swiglu_limit,
        ).fn(x, weight, weight_scale_inv, bias, block_n, block_k, swiglu_limit),
    )


@ops.register_context("vxpu::fp8_block_linear_swiglu")
def _fp8_block_linear_swiglu_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    swiglu_limit: float = 0.0,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and metadata for vxpu::fp8_block_linear_swiglu."""
    rows: int | torch.SymInt = x.numel() // x.shape[-1]
    ctx: dict[str, Any] = {"swiglu_limit": swiglu_limit}
    if type(rows) is int:
        ctx["rows"] = rows
    return x.device.type, f"{rows}x{x.shape[-1]}->{weight.shape[0]} limit={swiglu_limit:g}", ctx


@plan.implementation(
    "vxpu::fp8_block_linear_swiglu",
    "reference",
    when="dequantizes block-scaled float8_e4m3fn [gate; up] weight in float32 and computes matmul + bias + SwiGLU",
    reference=True,
)
def _fp8_block_linear_swiglu_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    K, N = validate_fp8_block_linear_swiglu_args(
        x, weight, weight_scale_inv, bias, block_n, block_k, swiglu_limit
    )
    n2 = 2 * N
    out_shape = tuple(x.shape[:-1]) + (N,)
    x2 = x.reshape(-1, K)
    sn, sk = int(weight_scale_inv.shape[0]), int(weight_scale_inv.shape[1])
    if n2 % block_n == 0 and K % block_k == 0:
        w_f32 = (
            weight.to(torch.float32).reshape(sn, block_n, sk, block_k)
            * weight_scale_inv.reshape(sn, 1, sk, 1)
        ).reshape(n2, K)
    else:
        scale = (
            weight_scale_inv.repeat_interleave(block_n, dim=0)[:n2, :]
            .repeat_interleave(block_k, dim=1)[:, :K]
        )
        w_f32 = weight.to(torch.float32) * scale
    y = torch.matmul(x2.to(torch.float32), w_f32.t())
    if bias is not None:
        y = y + bias.to(torch.float32)
    y = apply_swiglu_f32(y, swiglu_limit)
    return y.to(x.dtype).reshape(out_shape)


@ops.register_fake("vxpu::fp8_block_linear_swiglu")
def _fp8_block_linear_swiglu_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    _, N = validate_fp8_block_linear_swiglu_args(
        x, weight, weight_scale_inv, bias, block_n, block_k, swiglu_limit
    )
    return x.new_empty(tuple(x.shape[:-1]) + (N,))
