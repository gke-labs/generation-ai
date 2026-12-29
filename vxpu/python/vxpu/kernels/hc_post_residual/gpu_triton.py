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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::hc_post_residual."""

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
from . import validate_hc_post_residual_args

HC_POST_RESIDUAL_MAX_HC: int = 16

_kernel: Any = load_triton_kernel(__package__, "hc_post_residual_kernel")
_base_applies = make_triton_applies(_kernel)


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_POST_RESIDUAL_MAX_HC and _base_applies(plan, **kwargs))


def _run_hc_post_residual(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused hc_post residual mixing eagerly or via wrap_triton."""
    require_cuda_triton(residual, _kernel)
    hc, hidden_size = validate_hc_post_residual_args(y, residual, post, comb)
    if hc > HC_POST_RESIDUAL_MAX_HC:
        raise ValueError(f"hc_post_residual gpu_triton supports hc <= {HC_POST_RESIDUAL_MAX_HC}, got {hc}")

    rows = residual.numel() // (hc * hidden_size)
    y2 = y.contiguous().reshape(rows, hidden_size)
    r3 = residual.contiguous().reshape(rows, hc, hidden_size)
    p2 = post.contiguous().reshape(rows, hc)
    c3 = comb.contiguous().reshape(rows, hc, hc)
    out = torch.empty((rows, hc, hidden_size), dtype=residual.dtype, device=residual.device)

    if rows > 0:
        kern: Any = wrap_triton(_kernel, traced=traced)
        hc_pad = next_pow2(hc, minimum=2)
        block_n = min(512 if hc_pad <= 4 else 256, next_pow2(hidden_size, minimum=16))
        h_tiles = (hidden_size + block_n - 1) // block_n
        with launch_device_context(residual.device, traced=traced):
            kern[(rows, h_tiles)](
                y2,
                r3,
                p2,
                c3,
                out,
                hidden_size,
                HC=hc,
                HC_PAD=hc_pad,
                BLOCK_N=block_n,
                num_warps=4,
            )
    return out.reshape(residual.shape)


@register_triton_op("vxpu_triton::hc_post_residual")
def _hc_post_residual_triton_op(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return _run_hc_post_residual(y, residual, post, comb, traced=True)


@variant(
    when="fused Triton CUDA Hyper-Connection post-projection and residual stream mixing",
    applies=_applies,
)
def gpu_triton(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused Hyper-Connection post-projection and residual mixing on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.hc_post_residual(y, residual, post, comb))
    return _run_hc_post_residual(y, residual, post, comb, traced=False)
