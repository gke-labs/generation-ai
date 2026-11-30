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

import importlib
from typing import Any, cast

import torch

from .. import variant
from . import validate_moe_topk_softmax_args

MOE_TOPK_SOFTMAX_MAX_ROWS: int = 8

_triton: Any = None
_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel_mod: Any = importlib.import_module(f"{__package__}._triton_kernel")
    _kernel = _kernel_mod.moe_topk_softmax_kernel
except ImportError:
    _triton = None
    _kernel = None


def _applies(plan: Any, rows: int = 0, **_: Any) -> bool:
    """Returns True when Triton CUDA is available and row count fits decode routing."""
    return bool(
        plan["triton"]
        and rows <= MOE_TOPK_SOFTMAX_MAX_ROWS
        and _triton is not None
        and _kernel is not None
        and torch.cuda.is_available()
    )


def _next_pow2(n: int, minimum: int = 16) -> int:
    """Returns the smallest power of two >= max(n, minimum)."""
    p = minimum
    while p < n:
        p *= 2
    return p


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
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    kernel: Any = wrap_triton(_kernel) if traced else _kernel
    block_e = _next_pow2(num_experts, minimum=16)
    k_pad = _next_pow2(top_k, minimum=16)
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
    if _kernel is None:
        raise RuntimeError("Triton is not available")
    if not logits.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {logits.device}")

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

    if traced or logits.device.index == torch.cuda.current_device():
        _launch_moe_topk_softmax(logits2, weights, ids, rows, num_experts, top_k, renormalize, traced=traced)
    else:
        with torch.cuda.device(logits.device):
            _launch_moe_topk_softmax(logits2, weights, ids, rows, num_experts, top_k, renormalize, traced=False)
    return weights.reshape(out_shape), ids.reshape(out_shape)


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::moe_topk_softmax", mutates_args=())
    def _moe_topk_softmax_triton_op(
        logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_moe_topk_softmax(logits, top_k, renormalize, traced=True)


@variant(
    devices=("cuda",),
    numerics="rounding",
    when=(
        "fused Triton CUDA MoE router fp32 softmax, deterministic top-k selection, "
        f"and optional weight renormalization for decode (M <= {MOE_TOPK_SOFTMAX_MAX_ROWS})"
    ),
    applies=_applies,
    lowerable=True,
    condition={"max_rows": MOE_TOPK_SOFTMAX_MAX_ROWS},
    prefer=True,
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
