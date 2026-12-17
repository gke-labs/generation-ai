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

"""Fused Triton CUDA MoE router top-k softmax variant (gpu_triton) of vxpu::moe_topk_softmax."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernel,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_moe_topk_softmax_args

MOE_TOPK_SOFTMAX_MAX_ROWS: int = 8

_kernel: Any = load_triton_kernel(__package__, "moe_topk_softmax_kernel")


def _launch_moe_topk_softmax(
    logits2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    rows: int,
    num_experts: int,
    top_k: int,
    renormalize: bool,
    *,
    traced: bool = False,
) -> None:
    """Launches the fused router top-k softmax Triton kernel."""
    if _kernel is None:
        raise RuntimeError("Triton is not available")
    kernel: Any = wrap_triton(_kernel, traced=traced)
    block_e = next_pow2(num_experts, minimum=16)
    k_pad = next_pow2(top_k, minimum=16)
    num_warps = 1 if block_e <= 256 else (2 if block_e <= 512 else 4)
    kernel[(rows,)](
        logits2,
        weights,
        ids,
        num_experts,
        TOP_K=top_k,
        RENORMALIZE=renormalize,
        BLOCK_E=block_e,
        K_PAD=k_pad,
        num_warps=num_warps,
    )


def _run_moe_topk_softmax(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and runs fused router top-k softmax eagerly or through wrap_triton."""
    require_cuda_triton(logits, _kernel)

    num_experts = validate_moe_topk_softmax_args(logits, top_k, renormalize)
    out_shape = tuple(logits.shape[:-1]) + (top_k,)
    logits2 = logits if logits.ndim == 2 else logits.reshape(-1, num_experts)
    if not logits2.is_contiguous():
        logits2 = logits2.contiguous()
    rows = int(logits2.shape[0])

    weights = torch.empty((rows, top_k), dtype=logits.dtype, device=logits.device)
    ids = torch.empty((rows, top_k), dtype=torch.int64, device=logits.device)
    if rows == 0:
        return weights.reshape(out_shape), ids.reshape(out_shape)

    with launch_device_context(logits.device, traced=traced):
        _launch_moe_topk_softmax(logits2, weights, ids, rows, num_experts, top_k, renormalize, traced=traced)
    return weights.reshape(out_shape), ids.reshape(out_shape)


@register_triton_op("vxpu_triton::moe_topk_softmax")
def _moe_topk_softmax_triton_op(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_moe_topk_softmax(logits, top_k, renormalize, traced=True)


@variant(
    when=(
        "fused Triton CUDA MoE router fp32 softmax, deterministic top-k selection, "
        f"and optional weight renormalization for decode (M <= {MOE_TOPK_SOFTMAX_MAX_ROWS})"
    ),
    applies=make_triton_applies(_kernel, max_rows=MOE_TOPK_SOFTMAX_MAX_ROWS),
)
def gpu_triton(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool = True,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused MoE router top-k softmax and optional renormalization on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        res = op_ns.moe_topk_softmax(logits, top_k, renormalize)
        return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1])
    return _run_moe_topk_softmax(logits, top_k, renormalize, traced=False)
