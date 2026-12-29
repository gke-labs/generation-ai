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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::hc_pre_rmsnorm."""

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
from . import validate_hc_pre_rmsnorm_args

HC_PRE_RMSNORM_MAX_HC: int = 16
_SINGLE_PASS_MAX_N: int = 8192

_kernel: Any = load_triton_kernel(__package__, "hc_pre_rmsnorm_kernel")
_base_applies = make_triton_applies(_kernel)


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_PRE_RMSNORM_MAX_HC and _base_applies(plan, **kwargs))


def _run_hc_pre_rmsnorm(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused hc_pre + RMSNorm eagerly or via wrap_triton."""
    require_cuda_triton(x, _kernel)
    hc, hidden_size = validate_hc_pre_rmsnorm_args(x, pre_mix, weight, eps)
    if hc > HC_PRE_RMSNORM_MAX_HC:
        raise ValueError(f"hc_pre_rmsnorm gpu_triton supports hc <= {HC_PRE_RMSNORM_MAX_HC}, got {hc}")

    rows = x.numel() // (hc * hidden_size)
    x3 = x.contiguous().reshape(rows, hc, hidden_size)
    p2 = pre_mix.contiguous().reshape(rows, hc)
    w = weight if weight.is_contiguous() else weight.contiguous()
    out = torch.empty((rows, hidden_size), dtype=x.dtype, device=x.device)

    if rows > 0:
        kern: Any = wrap_triton(_kernel, traced=traced)
        single_pass = hidden_size <= _SINGLE_PASS_MAX_N
        block_n = next_pow2(hidden_size, minimum=16) if single_pass else 4096
        num_warps = 4 if block_n <= 2048 else 8
        with launch_device_context(x.device, traced=traced):
            kern[(rows,)](
                x3,
                p2,
                w,
                out,
                hidden_size,
                float(eps),
                HC=hc,
                BLOCK_N=block_n,
                SINGLE_PASS=single_pass,
                num_warps=num_warps,
            )
    return out.reshape((*x.shape[:-2], hidden_size))


@register_triton_op("vxpu_triton::hc_pre_rmsnorm")
def _hc_pre_rmsnorm_triton_op(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _run_hc_pre_rmsnorm(x, pre_mix, weight, eps, traced=True)


@variant(
    when="fused Triton CUDA Hyper-Connection stream reduction and RMSNorm in one launch",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused Hyper-Connection stream reduction and RMSNorm on CUDA in one Triton launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.hc_pre_rmsnorm(x, pre_mix, weight, float(eps)))
    return _run_hc_pre_rmsnorm(x, pre_mix, weight, eps, traced=False)
