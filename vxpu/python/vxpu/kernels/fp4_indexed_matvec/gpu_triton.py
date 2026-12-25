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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fp4_indexed_matvec."""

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
from . import validate_fp4_indexed_matvec_args

_kernel: Any = load_triton_kernel(__package__, "fp4_indexed_matvec_kernel")


def _select_tiles(K: int, block_size: int) -> tuple[int, int, int, int]:
    """Chooses (BN, BK, num_warps, scale_mode) for the Triton FP4 indexed matvec kernel."""
    bn = 8
    bk = min(512, next_pow2(K, minimum=16))
    num_warps = 4 if bk >= 128 else 2
    if block_size % bk == 0:
        scale_mode = 1
    elif bk % block_size == 0 and block_size % 2 == 0:
        scale_mode = 0
    else:
        scale_mode = 2
    return bn, bk, num_warps, scale_mode


def _run_fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and runs fused FP4 indexed matvec eagerly or through wrap_triton."""
    require_cuda_triton(x, _kernel)
    E, N, K, num_blocks, top_k = validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    m = x.shape[0]
    y = torch.empty((m, top_k, N), dtype=x.dtype, device=x.device)
    if type(m) is int and m == 0:
        return y

    x_c = x if x.is_contiguous() else x.contiguous()
    w_u8 = packed_weight if packed_weight.dtype == torch.uint8 else packed_weight.view(torch.uint8)
    w_c = w_u8 if w_u8.stride(2) == 1 else w_u8.contiguous()

    is_e8m0 = scale.dtype == torch.float8_e8m0fnu
    s_raw = scale.view(torch.uint8) if is_e8m0 else scale
    s_c = s_raw if s_raw.stride(2) == 1 else s_raw.contiguous()

    idx_c = expert_indices if expert_indices.is_contiguous() else expert_indices.contiguous()

    stride_xm = x_c.stride(0)
    stride_xr = x_c.stride(1) if x_c.ndim == 3 else 0

    block_size = K // num_blocks
    bn, bk, num_warps, scale_mode = _select_tiles(K, block_size)
    n_blocks = (N + bn - 1) // bn
    kern: Any = wrap_triton(_kernel, traced=traced)
    with launch_device_context(x.device, traced=traced):
        kern[(n_blocks * m * top_k,)](
            x_c,
            w_c,
            s_c,
            idx_c,
            y,
            E,
            N,
            K,
            num_blocks,
            top_k,
            stride_xm,
            stride_xr,
            w_c.stride(0),
            w_c.stride(1),
            s_c.stride(0),
            s_c.stride(1),
            BLOCK_SIZE=block_size,
            BN=bn,
            BK=bk,
            IS_E8M0=is_e8m0,
            SCALE_MODE=scale_mode,
            num_warps=num_warps,
            num_stages=2,
        )
    return y


@register_triton_op("vxpu_triton::fp4_indexed_matvec")
def _fp4_indexed_matvec_triton_op(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    return _run_fp4_indexed_matvec(x, packed_weight, scale, expert_indices, traced=True)


@variant(
    when="fused Triton CUDA FP4 E2M1 indexed matvec for packed MoE decode without weight materialization",
    applies=make_triton_applies(_kernel),
)
def gpu_triton(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes indexed block-scaled FP4 matvec on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.fp4_indexed_matvec(x, packed_weight, scale, expert_indices))
    return _run_fp4_indexed_matvec(x, packed_weight, scale, expert_indices, traced=False)
