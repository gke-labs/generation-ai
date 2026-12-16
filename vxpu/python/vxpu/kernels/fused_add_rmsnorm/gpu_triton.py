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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fused_add_rmsnorm."""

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
from . import validate_fused_add_rmsnorm_args

_SINGLE_PASS_MAX_N: int = 8192

_kernel: Any = load_triton_kernel(__package__, "fused_add_rmsnorm_kernel")


def _launch(
    x2: torch.Tensor,
    res2: torch.Tensor,
    w: torch.Tensor,
    normed: torch.Tensor,
    hidden: torch.Tensor,
    rows: int,
    hidden_size: int,
    eps: float,
    *,
    traced: bool,
) -> None:
    """Launches the fused add+RMSNorm Triton kernel across all rows."""
    kern: Any = wrap_triton(_kernel, traced=traced)
    single_pass = hidden_size <= _SINGLE_PASS_MAX_N
    block_n = next_pow2(hidden_size, minimum=16) if single_pass else 4096
    num_warps = 4 if block_n <= 2048 else 8
    kern[(rows,)](
        x2,
        res2,
        w,
        normed,
        hidden,
        hidden_size,
        float(eps),
        BLOCK_N=block_n,
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )


def _run_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused add+RMSNorm eagerly or through wrap_triton."""
    require_cuda_triton(x, _kernel)

    hidden_size = validate_fused_add_rmsnorm_args(x, residual, weight, eps)
    rows = x.numel() // hidden_size
    x2 = x.reshape(rows, hidden_size)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    res2 = residual.reshape(rows, hidden_size)
    if not res2.is_contiguous():
        res2 = res2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()

    normed = torch.empty((rows, hidden_size), dtype=x.dtype, device=x.device)
    hidden = torch.empty((rows, hidden_size), dtype=x.dtype, device=x.device)
    if rows > 0:
        with launch_device_context(x.device, traced=traced):
            _launch(x2, res2, w, normed, hidden, rows, hidden_size, eps, traced=traced)
    return normed.reshape(x.shape), hidden.reshape(x.shape)


@register_triton_op("vxpu_triton::fused_add_rmsnorm")
def _fused_add_rmsnorm_triton_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_fused_add_rmsnorm(x, residual, weight, eps, traced=True)


@variant(
    when="fused Triton CUDA residual addition and RMSNorm in one launch",
    applies=make_triton_applies(_kernel),
)
def gpu_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused residual addition and RMSNorm on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.fused_add_rmsnorm(x, residual, weight, float(eps)),
        )
    return _run_fused_add_rmsnorm(x, residual, weight, eps, traced=False)
