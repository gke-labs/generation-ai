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

"""Custom op, selection context, fake, and reference implementation for vxpu::moe_router_topk."""

from typing import Any, cast

import torch
import torch.nn.functional as F

from ... import ops, plan
from . import validate_moe_router_topk_args


@ops.register_op("vxpu::moe_router_topk", mutates_args=())  # pure tensor work on every device: capturable
def moe_router_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused MoE gate projection, scoring, biased top-k selection, and scaling.

    Projects x [..., H] against weight [E, H] in FP32, scales by 1 / gate_temp, applies
    scoring_func ('sqrtsoftplus', 'sigmoid', or 'softmax'), selects top_k expert indices
    from (scores + e_score_correction_bias) with deterministic lowest-index tie-breaking,
    gathers unbiased scores, optionally normalizes when norm_topk_prob and top_k > 1, and
    multiplies by routed_scaling_factor. Returns (top_k_index [..., top_k] int64,
    top_k_weights [..., top_k] float32).
    """
    validate_moe_router_topk_args(
        x, weight, e_score_correction_bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
    )
    out_shape = (*x.shape[:-1], top_k)
    if x.is_meta:
        return (
            x.new_empty(out_shape, dtype=torch.int64),
            x.new_empty(out_shape, dtype=torch.float32),
        )
    res = ops.select(
        "vxpu::moe_router_topk",
        x,
        weight,
        e_score_correction_bias,
        top_k,
        scoring_func,
        gate_temp,
        norm_topk_prob,
        routed_scaling_factor,
    ).fn(
        x,
        weight,
        e_score_correction_bias,
        top_k,
        scoring_func,
        gate_temp,
        norm_topk_prob,
        routed_scaling_factor,
    )
    return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1])


@ops.register_context("vxpu::moe_router_topk")
def _moe_router_topk_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, row count, expert count, and top_k for vxpu::moe_router_topk."""
    num_experts, hidden_size = validate_moe_router_topk_args(
        x, weight, e_score_correction_bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
    )
    lead = x.shape[:-1]
    ctx: dict[str, Any] = {"num_experts": num_experts, "top_k": top_k}
    if all(type(d) is int for d in lead):
        rows = 1
        for d in lead:
            rows *= int(d)
        ctx["rows"] = rows
        shape = f"{rows}x{hidden_size}->{num_experts} k={top_k}"
    else:
        lead_str = "x".join(str(d) for d in lead)
        shape = f"{lead_str}x{hidden_size}->{num_experts} k={top_k}" if lead_str else f"{hidden_size}->{num_experts} k={top_k}"
    return x.device.type, shape, ctx


@plan.implementation(
    "vxpu::moe_router_topk",
    "reference",
    when="FP32 gate linear, scoring, biased stable top-k selection, and scaling matching DeepSeekV41Gate",
    reference=True,
)
def _moe_router_topk_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_moe_router_topk_args(
        x, weight, e_score_correction_bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
    )
    logits = F.linear(x.float(), weight.float()) / gate_temp
    if scoring_func == "softmax":
        scores = logits.softmax(dim=-1)
    elif scoring_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = F.softplus(logits).sqrt()
    biased = scores + e_score_correction_bias.float()
    _, sorted_ids = torch.sort(biased, dim=-1, descending=True, stable=True)
    top_k_index = sorted_ids[..., :top_k].to(torch.int64).contiguous()
    top_k_weights = scores.gather(-1, top_k_index)
    if norm_topk_prob and top_k > 1:
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-20)
    top_k_weights = (top_k_weights * routed_scaling_factor).contiguous()
    return top_k_index, top_k_weights


@ops.register_fake("vxpu::moe_router_topk")
def _moe_router_topk_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_moe_router_topk_args(
        x, weight, e_score_correction_bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
    )
    out_shape = (*x.shape[:-1], top_k)
    return (
        x.new_empty(out_shape, dtype=torch.int64),
        x.new_empty(out_shape, dtype=torch.float32),
    )
