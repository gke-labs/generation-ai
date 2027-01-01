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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::moe_router_topk."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import SCORING_FUNC_CODES, validate_moe_router_topk_args

MOE_ROUTER_TOPK_MAX_ROWS: int = 4
MOE_ROUTER_TOPK_MAX_EXPERTS: int = 512
MOE_ROUTER_TOPK_MAX_TOP_K: int = 16
_SINGLE_LAUNCH_MAX_EXPERTS: int = 32
_SINGLE_LAUNCH_MAX_ELEMENTS: int = 16384

_single_kernel: Any
_stage1_kernel: Any
_stage2_kernel: Any
_single_kernel, _stage1_kernel, _stage2_kernel = load_triton_kernels(
    __package__,
    "moe_router_topk_single_kernel",
    "moe_router_gemv_stage1_kernel",
    "moe_router_topk_stage2_kernel",
)
_base_applies = make_triton_applies(_single_kernel, _stage1_kernel, _stage2_kernel)


def _applies(
    plan: Any,
    rows: int = 0,
    num_experts: int = 0,
    top_k: int = 0,
    **kwargs: Any,
) -> bool:
    if rows < 1 or rows > MOE_ROUTER_TOPK_MAX_ROWS:
        return False
    if num_experts > MOE_ROUTER_TOPK_MAX_EXPERTS:
        return False
    if top_k > MOE_ROUTER_TOPK_MAX_TOP_K:
        return False
    return bool(_base_applies(plan, **kwargs))


def _select_stage1_config(num_experts: int, hidden_size: int) -> tuple[int, int, int]:
    """Selects (block_h, split_k, num_warps) for 1D split-K stage-1 gate GEMV."""
    block_h = 512 if hidden_size >= 512 else next_pow2(hidden_size, minimum=16)
    num_tiles = (hidden_size + block_h - 1) // block_h
    if num_experts <= 32:
        target_sk = 8
    elif num_experts <= 64:
        target_sk = 4
    elif num_experts <= 128:
        target_sk = 2
    else:
        target_sk = 1
    split_k = 1
    while split_k * 2 <= target_sk and split_k * 2 <= num_tiles:
        split_k *= 2
    num_warps = 4 if block_h >= 256 else 2
    return block_h, split_k, num_warps


def _run_moe_router_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_mode: int,
    gate_temp: float,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused small-M MoE routing eagerly or via wrap_triton."""
    require_cuda_triton(x, _single_kernel, _stage1_kernel, _stage2_kernel)
    if scoring_mode not in (0, 1, 2):
        raise ValueError(f"moe_router_topk: invalid scoring_mode {scoring_mode}")
    scoring_func = ("sqrtsoftplus", "sigmoid", "softmax")[scoring_mode]
    num_experts, hidden_size = validate_moe_router_topk_args(
        x, weight, e_score_correction_bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
    )
    rows = x.numel() // hidden_size
    if rows < 1 or rows > MOE_ROUTER_TOPK_MAX_ROWS:
        raise ValueError(
            f"moe_router_topk gpu_triton requires 1 <= M <= {MOE_ROUTER_TOPK_MAX_ROWS}, got {rows}"
        )
    if num_experts > MOE_ROUTER_TOPK_MAX_EXPERTS:
        raise ValueError(
            f"moe_router_topk gpu_triton supports E <= {MOE_ROUTER_TOPK_MAX_EXPERTS}, got {num_experts}"
        )
    if top_k > MOE_ROUTER_TOPK_MAX_TOP_K:
        raise ValueError(
            f"moe_router_topk gpu_triton supports top_k <= {MOE_ROUTER_TOPK_MAX_TOP_K}, got {top_k}"
        )

    x2 = x.contiguous().reshape(rows, hidden_size)
    w2 = weight if weight.is_contiguous() else weight.contiguous()
    b1 = e_score_correction_bias if e_score_correction_bias.is_contiguous() else e_score_correction_bias.contiguous()

    out_shape = (*x.shape[:-1], top_k)
    ids = torch.empty((rows, top_k), dtype=torch.int64, device=x.device)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=x.device)

    block_e_full = next_pow2(num_experts, minimum=16)
    k_pad = next_pow2(top_k, minimum=16)

    with launch_device_context(x.device, traced=traced):
        if (
            num_experts <= _SINGLE_LAUNCH_MAX_EXPERTS
            and num_experts * hidden_size <= _SINGLE_LAUNCH_MAX_ELEMENTS
        ):
            block_h = 256 if hidden_size >= 256 else next_pow2(hidden_size, minimum=16)
            kern: Any = wrap_triton(_single_kernel, traced=traced)
            kern[(rows,)](
                x2,
                w2,
                b1,
                ids,
                weights,
                num_experts,
                hidden_size,
                float(gate_temp),
                float(routed_scaling_factor),
                SCORING_MODE=scoring_mode,
                TOP_K=top_k,
                NORM_TOPK_PROB=norm_topk_prob,
                BLOCK_E=block_e_full,
                BLOCK_H=block_h,
                K_PAD=k_pad,
                EVEN_H=(hidden_size % block_h == 0),
                num_warps=8 if block_h >= 256 else 4,
            )
        else:
            block_h, split_k, num_warps_s1 = _select_stage1_config(num_experts, hidden_size)
            partials = torch.empty((rows, split_k, num_experts), dtype=torch.float32, device=x.device)
            s1: Any = wrap_triton(_stage1_kernel, traced=traced)
            s1[(rows, num_experts, split_k)](
                x2,
                w2,
                partials,
                num_experts,
                hidden_size,
                BLOCK_H=block_h,
                SPLIT_K=split_k,
                EVEN_H=(hidden_size % block_h == 0),
                num_warps=num_warps_s1,
                num_stages=1,
            )
            s2: Any = wrap_triton(_stage2_kernel, traced=traced)
            num_warps_s2 = 2 if block_e_full <= 64 else 4
            s2[(rows,)](
                partials,
                b1,
                ids,
                weights,
                num_experts,
                float(gate_temp),
                float(routed_scaling_factor),
                SCORING_MODE=scoring_mode,
                TOP_K=top_k,
                NORM_TOPK_PROB=norm_topk_prob,
                SPLIT_K=split_k,
                BLOCK_E=block_e_full,
                K_PAD=k_pad,
                num_warps=num_warps_s2,
            )

    return ids.reshape(out_shape), weights.reshape(out_shape)


@register_triton_op("vxpu_triton::moe_router_topk")
def _moe_router_topk_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_mode: int,
    gate_temp: float,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_moe_router_topk(
        x,
        weight,
        e_score_correction_bias,
        top_k,
        scoring_mode,
        gate_temp,
        norm_topk_prob,
        routed_scaling_factor,
        traced=True,
    )


@variant(
    when=(
        "fused Triton CUDA small-M MoE gate projection, scoring, biased top-k selection, "
        f"and scaling (1 <= M <= {MOE_ROUTER_TOPK_MAX_ROWS}, E <= {MOE_ROUTER_TOPK_MAX_EXPERTS}, "
        f"top_k <= {MOE_ROUTER_TOPK_MAX_TOP_K})"
    ),
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str = "sqrtsoftplus",
    gate_temp: float = 1.0,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused small-M MoE gate projection, scoring, biased top-k selection, and scaling on CUDA."""
    if scoring_func not in SCORING_FUNC_CODES:
        supported = ", ".join(sorted(SCORING_FUNC_CODES))
        raise ValueError(
            f"moe_router_topk: unsupported scoring_func {scoring_func!r}; expected one of {supported}"
        )
    scoring_mode = SCORING_FUNC_CODES[scoring_func]
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        res = op_ns.moe_router_topk(
            x,
            weight,
            e_score_correction_bias,
            int(top_k),
            int(scoring_mode),
            float(gate_temp),
            bool(norm_topk_prob),
            float(routed_scaling_factor),
        )
        return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1])
    return _run_moe_router_topk(
        x,
        weight,
        e_score_correction_bias,
        top_k,
        scoring_mode,
        gate_temp,
        norm_topk_prob,
        routed_scaling_factor,
        traced=False,
    )
