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

"""Custom op, selection context, fake, and reference implementation for vxpu::bf16_matvec."""

from typing import Any, Optional, cast

import torch
import torch.nn.functional as F

from ... import ops, plan
from . import validate_bf16_matvec_args


@ops.register_op("vxpu::bf16_matvec", mutates_args=())  # pure tensor work on every device: capturable
def bf16_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes linear or batched matvec y = x @ weight.T + bias for BF16 or FP16 tensors.

    Accepts 2D weight (N, K) with x (..., K) and optional bias (N,), or 3D
    batched weight (B, N, K) with x (B, M, K) and optional bias (B, N) or (N,).
    Returns (..., N) in x.dtype.
    """
    _, n = validate_bf16_matvec_args(x, weight, bias)
    if x.is_meta:
        return x.new_empty(tuple(x.shape[:-1]) + (n,))
    return cast(
        torch.Tensor,
        ops.select("vxpu::bf16_matvec", x, weight, bias).fn(x, weight, bias),
    )


@ops.register_context("vxpu::bf16_matvec")
def _bf16_matvec_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count for vxpu::bf16_matvec."""
    k, n = validate_bf16_matvec_args(x, weight, bias)
    ctx: dict[str, Any] = {}
    if weight.ndim == 3:
        b = x.shape[0]
        m = x.shape[1]
        if type(m) is int:
            ctx["rows"] = m
        shape = f"{b}x{m}x{k}->{b}x{n}"
        return x.device.type, shape, ctx

    lead = x.shape[:-1]
    if all(type(d) is int for d in lead):
        rows = 1
        for d in lead:
            rows *= int(d)
        ctx["rows"] = rows
        shape = f"{rows}x{k}->{n}"
    else:
        rows_sym: int | torch.SymInt = x.numel() // x.shape[-1]
        shape = f"{rows_sym}x{k}->{n}"
    return x.device.type, shape, ctx


@plan.implementation(
    "vxpu::bf16_matvec",
    "reference",
    when="computes 2D BF16/FP16 linear via F.linear or 3D batched matvec via torch.bmm",
    reference=True,
)
def _bf16_matvec_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    validate_bf16_matvec_args(x, weight, bias)
    if weight.ndim == 3:
        y = torch.bmm(x, weight.transpose(-1, -2))
        if bias is not None:
            y = y + (bias.unsqueeze(1) if bias.ndim == 2 else bias)
        return y
    return F.linear(x, weight, bias)


@ops.register_fake("vxpu::bf16_matvec")
def _bf16_matvec_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    _, n = validate_bf16_matvec_args(x, weight, bias)
    return x.new_empty(tuple(x.shape[:-1]) + (n,))
