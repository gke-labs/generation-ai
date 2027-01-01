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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::hc_post_pre_rmsnorm."""

from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from .. import _triton_util, variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_hc_post_pre_rmsnorm_args

HC_POST_PRE_RMSNORM_MAX_HC: int = 16
_SINGLE_PASS_MAX_N: int = 8192
_SPLIT_MIN_N: int = 1024

_kernel, _hc4_kernel = load_triton_kernels(
    __package__, "hc_post_pre_rmsnorm_kernel", "hc_post_pre_rmsnorm_hc4_kernel"
)
_base_applies = make_triton_applies(_kernel, _hc4_kernel)


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_POST_PRE_RMSNORM_MAX_HC and _base_applies(plan, **kwargs))


def _hc4_block_plan(hidden_size: int) -> tuple[int, int, bool]:
    """Splits non-power-of-two hidden sizes above 1024 into a full power-of-two head and tail."""
    is_pow2 = (hidden_size & (hidden_size - 1)) == 0
    if hidden_size > _SPLIT_MIN_N and not is_pow2:
        block0 = 1 << (hidden_size.bit_length() - 1)
        block1 = next_pow2(hidden_size - block0, minimum=16)
        return block0, block1, True
    return next_pow2(hidden_size, minimum=16), 16, False


def _run_hc_post_pre_rmsnorm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    wait_side_stream: bool = False,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused hc_post + hc_pre + RMSNorm eagerly or via wrap_triton."""
    require_cuda_triton(residual, _kernel, _hc4_kernel)
    hc, hidden_size = validate_hc_post_pre_rmsnorm_args(y, residual, post, comb, pre_mix, weight, eps)
    if hc > HC_POST_PRE_RMSNORM_MAX_HC:
        raise ValueError(
            f"hc_post_pre_rmsnorm gpu_triton supports hc <= {HC_POST_PRE_RMSNORM_MAX_HC}, got {hc}"
        )
    if wait_side_stream and not is_fake(residual):
        _triton_util.wait_side_stream(residual.device)

    rows = residual.numel() // (hc * hidden_size)
    y2 = y.contiguous().reshape(rows, hidden_size)
    r3 = residual.contiguous().reshape(rows, hc, hidden_size)
    p2 = post.contiguous().reshape(rows, hc)
    c3 = comb.contiguous().reshape(rows, hc, hc)
    pre2 = pre_mix.contiguous().reshape(rows, hc)
    w = weight if weight.is_contiguous() else weight.contiguous()
    x_next = torch.empty((rows, hc, hidden_size), dtype=residual.dtype, device=residual.device)
    x_normed = torch.empty((rows, hidden_size), dtype=residual.dtype, device=residual.device)

    if rows > 0:
        single_pass = hidden_size <= _SINGLE_PASS_MAX_N
        with launch_device_context(residual.device, traced=traced):
            if hc == 4 and single_pass:
                kern4: Any = wrap_triton(_hc4_kernel, traced=traced)
                block0, block1, has_tail = _hc4_block_plan(hidden_size)
                num_warps = 4 if block0 <= 2048 else 8
                kern4[(rows,)](
                    y2,
                    r3,
                    p2,
                    c3,
                    pre2,
                    w,
                    x_next,
                    x_normed,
                    hidden_size,
                    float(eps),
                    BLOCK0=block0,
                    BLOCK1=block1,
                    HAS_TAIL=has_tail,
                    num_warps=num_warps,
                )
            else:
                kern: Any = wrap_triton(_kernel, traced=traced)
                block_n = next_pow2(hidden_size, minimum=16) if single_pass else 2048
                num_warps = 4 if block_n <= 2048 else 8
                kern[(rows,)](
                    y2,
                    r3,
                    p2,
                    c3,
                    pre2,
                    w,
                    x_next,
                    x_normed,
                    hidden_size,
                    float(eps),
                    HC=hc,
                    BLOCK_N=block_n,
                    SINGLE_PASS=single_pass,
                    num_warps=num_warps,
                )
    return x_next.reshape(residual.shape), x_normed.reshape((*residual.shape[:-2], hidden_size))


@register_triton_op("vxpu_triton::hc_post_pre_rmsnorm")
def _hc_post_pre_rmsnorm_triton_op(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_hc_post_pre_rmsnorm(
        y, residual, post, comb, pre_mix, weight, eps,
        wait_side_stream=wait_side_stream, traced=True,
    )


@variant(
    when="fused Triton CUDA Hyper-Connection post-residual mixing, pre-reduction, and RMSNorm in one launch",
    applies=_applies,
)
def gpu_triton(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    wait_side_stream: bool = False,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused Hyper-Connection post-residual mixing, pre-reduction, and RMSNorm on CUDA in one launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.hc_post_pre_rmsnorm(
                y, residual, post, comb, pre_mix, weight, float(eps), bool(wait_side_stream)
            ),
        )
    return _run_hc_post_pre_rmsnorm(
        y, residual, post, comb, pre_mix, weight, eps,
        wait_side_stream=wait_side_stream, traced=False,
    )
