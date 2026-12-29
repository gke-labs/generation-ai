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

"""Custom op, selection context, fake, and reference implementation for vxpu::hc_post_residual."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_hc_post_residual_args


@ops.register_op("vxpu::hc_post_residual", mutates_args=())  # pure tensor work on every device: capturable
def hc_post_residual(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Computes fused Hyper-Connection post-projection and residual stream mixing.

    Computes (post[..., j] * y[..., h] + sum_i comb[..., i, j] * residual[..., i, h])
    in FP32 and casts back to residual.dtype, returning residual.shape.
    """
    validate_hc_post_residual_args(y, residual, post, comb)
    if residual.is_meta:
        return residual.new_empty(residual.shape)
    return cast(
        torch.Tensor,
        ops.select("vxpu::hc_post_residual", y, residual, post, comb).fn(y, residual, post, comb),
    )


@ops.register_context("vxpu::hc_post_residual")
def _hc_post_residual_context(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, row count, and hc width for vxpu::hc_post_residual."""
    hc, _ = validate_hc_post_residual_args(y, residual, post, comb)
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
    "vxpu::hc_post_residual",
    "reference",
    when="FP32 Hyper-Connection post-scaling and residual mixing matching DeepSeekV41DecoderLayer",
    reference=True,
)
def _hc_post_residual_reference(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    validate_hc_post_residual_args(y, residual, post, comb)
    out = post.float().unsqueeze(-1) * y.float().unsqueeze(-2) + torch.sum(
        comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2), dim=-3
    )
    return out.to(residual.dtype)


@ops.register_fake("vxpu::hc_post_residual")
def _hc_post_residual_fake(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    validate_hc_post_residual_args(y, residual, post, comb)
    return residual.new_empty(residual.shape)
