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

"""Custom op, selection context, fake, and reference implementation for vxpu::hc_pre_rmsnorm."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_hc_pre_rmsnorm_args


@ops.register_op("vxpu::hc_pre_rmsnorm", mutates_args=())  # pure tensor work on every device: capturable
def hc_pre_rmsnorm(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Computes fused Hyper-Connection stream reduction and FP32 RMSNorm.

    Reduces x [..., hc, H] with pre_mix [..., hc] in FP32, casts to x.dtype, and
    applies RMSNorm with weight [H] and epsilon eps, returning [..., H] in x.dtype.
    """
    _, hidden_size = validate_hc_pre_rmsnorm_args(x, pre_mix, weight, eps)
    if x.is_meta:
        return x.new_empty((*x.shape[:-2], hidden_size))
    return cast(
        torch.Tensor,
        ops.select("vxpu::hc_pre_rmsnorm", x, pre_mix, weight, eps).fn(x, pre_mix, weight, eps),
    )


@ops.register_context("vxpu::hc_pre_rmsnorm")
def _hc_pre_rmsnorm_context(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, row count, and hc width for vxpu::hc_pre_rmsnorm."""
    hc, _ = validate_hc_pre_rmsnorm_args(x, pre_mix, weight, eps)
    lead = x.shape[:-2]
    ctx: dict[str, Any] = {"hc": hc}
    if all(type(d) is int for d in lead):
        rows = 1
        for d in lead:
            rows *= int(d)
        ctx["rows"] = rows
    shape = "x".join(str(d) for d in x.shape)
    return x.device.type, shape, ctx


@plan.implementation(
    "vxpu::hc_pre_rmsnorm",
    "reference",
    when="weighted stream reduction over hc followed by FP32 RMSNorm matching DeepSeekV41DecoderLayer",
    reference=True,
)
def _hc_pre_rmsnorm_reference(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    validate_hc_pre_rmsnorm_args(x, pre_mix, weight, eps)
    reduced = torch.sum(pre_mix.float().unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)
    h = reduced.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * weight.float()).to(x.dtype)


@ops.register_fake("vxpu::hc_pre_rmsnorm")
def _hc_pre_rmsnorm_fake(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    _, hidden_size = validate_hc_pre_rmsnorm_args(x, pre_mix, weight, eps)
    return x.new_empty((*x.shape[:-2], hidden_size))
