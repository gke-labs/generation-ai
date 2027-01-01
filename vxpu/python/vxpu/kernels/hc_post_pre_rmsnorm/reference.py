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

"""Custom op, selection context, fake, and reference implementation for vxpu::hc_post_pre_rmsnorm."""

from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from ... import ops, plan
from .. import _triton_util
from . import validate_hc_post_pre_rmsnorm_args


@ops.register_op("vxpu::hc_post_pre_rmsnorm", mutates_args=())  # pure tensor work on every device: capturable
def hc_post_pre_rmsnorm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused Hyper-Connection post-residual mixing followed by pre-reduction and RMSNorm.

    First mixes y [..., H] and residual [..., hc, H] with post [..., hc] and comb [..., hc, hc]
    in FP32 and casts to residual.dtype to produce x_next [..., hc, H]. Then reduces x_next with
    pre_mix [..., hc] in FP32, casts to residual.dtype, and applies FP32 RMSNorm with weight [H]
    and epsilon eps to produce x_normed [..., H] in residual.dtype. When ``wait_side_stream`` is
    True on CUDA, joins the cached side stream into the current stream before reading inputs.
    """
    _, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    if residual.is_meta:
        return residual.new_empty(residual.shape), residual.new_empty((*residual.shape[:-2], hidden_size))
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        ops.select(
            "vxpu::hc_post_pre_rmsnorm",
            y, residual, post, comb, pre_mix, weight, eps, wait_side_stream,
        ).fn(y, residual, post, comb, pre_mix, weight, eps, wait_side_stream),
    )


@ops.register_context("vxpu::hc_post_pre_rmsnorm")
def _hc_post_pre_rmsnorm_context(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, row count, and hc width for vxpu::hc_post_pre_rmsnorm."""
    del wait_side_stream
    hc, _ = validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    lead = residual.shape[:-2]
    ctx: dict[str, Any] = {"hc": hc}
    if all(type(d) is int for d in lead):
        rows = 1
        for d in lead:
            rows *= int(d)
        ctx["rows"] = rows
    shape = "x".join(str(d) for d in residual.shape)
    return residual.device.type, shape, ctx


@plan.implementation(
    "vxpu::hc_post_pre_rmsnorm",
    "reference",
    when="FP32 Hyper-Connection post-residual mixing followed by pre-reduction and RMSNorm matching DeepSeekV41DecoderLayer",
    reference=True,
)
def _hc_post_pre_rmsnorm_reference(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    if wait_side_stream and not is_fake(residual):
        _triton_util.wait_side_stream(residual.device)
    x_next = (
        post.float().unsqueeze(-1) * y.float().unsqueeze(-2)
        + torch.sum(comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2), dim=-3)
    ).to(residual.dtype)
    reduced = torch.sum(pre_mix.float().unsqueeze(-1) * x_next.float(), dim=-2).to(residual.dtype)
    h = reduced.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    x_normed = (h * weight.float()).to(residual.dtype)
    return x_next, x_normed


@ops.register_fake("vxpu::hc_post_pre_rmsnorm")
def _hc_post_pre_rmsnorm_fake(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del wait_side_stream
    _, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    return residual.new_empty(residual.shape), residual.new_empty((*residual.shape[:-2], hidden_size))
