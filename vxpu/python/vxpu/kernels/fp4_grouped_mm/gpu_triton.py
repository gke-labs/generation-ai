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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fp4_grouped_mm."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    largest_pow2_divisor,
    launch_device_context,
    load_triton_kernel,
    make_triton_applies,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_fp4_grouped_mm_args

_kernel: Any = load_triton_kernel(__package__, "fp4_grouped_mm_kernel")
_applies = make_triton_applies(_kernel)
_SM_COUNTS: dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    """Returns the cached SM count for a CUDA device without forcing host sync."""
    idx = device.index
    count = _SM_COUNTS.get(idx)
    if count is None:
        cuda_mod: Any = torch.cuda
        props: Any = cuda_mod.get_device_properties(idx)
        count = int(props.multi_processor_count)
        _SM_COUNTS[idx] = count
    return count


def _select_tile_config(
    m: Any,
    e: int,
    block_size: int,
) -> tuple[int, int, int, bool, int, int]:
    """Selects (BLOCK_M, BLOCK_N, BLOCK_K, aligned_scale, num_warps, num_stages)."""
    if type(m) is int:
        avg_m = (m + e - 1) // e
        if m <= 32 or avg_m <= 16:
            tile_m = 16
        elif avg_m <= 32:
            tile_m = 32
        else:
            tile_m = 64
    else:
        tile_m = 32

    tile_n = 64
    div_k = largest_pow2_divisor(block_size, 64)
    aligned_scale = div_k >= 16
    tile_k = div_k if aligned_scale else 32
    return tile_m, tile_n, tile_k, aligned_scale, 4, 3


def _launch(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    out: torch.Tensor,
    e: int,
    n: int,
    k: int,
    num_blocks: int,
    *,
    traced: bool,
) -> None:
    """Launches the persistent packed FP4 grouped matmul Triton kernel."""
    kern: Any = wrap_triton(_kernel, traced=traced)
    m = x.shape[0]
    block_size = k // num_blocks
    tile_m, tile_n, tile_k, aligned_scale, num_warps, num_stages = _select_tile_config(m, e, block_size)

    num_sms = _num_sms(x.device)
    grid_programs = num_sms * 2
    if type(m) is int:
        max_tiles = ((m // tile_m) + min(e, m) + 1) * ((n + tile_n - 1) // tile_n)
        grid_programs = max(1, min(grid_programs, max_tiles))

    w_u8 = w if w.dtype == torch.uint8 else w.view(torch.uint8)
    is_e8m0 = scale_inv.dtype == torch.float8_e8m0fnu
    s_in = scale_inv.view(torch.uint8) if is_e8m0 else scale_inv

    kern[(grid_programs,)](
        x,
        w_u8,
        s_in,
        offs,
        out,
        m,
        n,
        k,
        k // 2,
        num_blocks,
        e,
        x.stride(0),
        x.stride(1),
        w_u8.stride(0),
        w_u8.stride(1),
        w_u8.stride(2),
        s_in.stride(0),
        s_in.stride(1),
        s_in.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_SIZE=block_size,
        BLOCK_M=tile_m,
        BLOCK_N=tile_n,
        BLOCK_K=tile_k,
        ALIGNED_SCALE=aligned_scale,
        IS_E8M0=is_e8m0,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _run_fp4_grouped_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes packed FP4 grouped matmul eagerly or through wrap_triton."""
    require_cuda_triton(x, _kernel)
    e, n, k, num_blocks = validate_fp4_grouped_mm_args(x, w, scale_inv, offs)
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    if type(x.shape[0]) is int and x.shape[0] == 0:
        return out
    offs_c = offs if offs.is_contiguous() else offs.contiguous()
    with launch_device_context(x.device, traced=traced):
        _launch(x, w, scale_inv, offs_c, out, e, n, k, num_blocks, traced=traced)
    return out


@register_triton_op("vxpu_triton::fp4_grouped_mm")
def _fp4_grouped_mm_triton_op(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return _run_fp4_grouped_mm(x, w, scale_inv, offs, traced=True)


@variant(
    when="persistent Triton CUDA grouped matmul unpacking 4-bit E2M1 expert weights in registers",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes packed 4-bit E2M1 grouped matmul on CUDA without materializing unpacked weights."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.fp4_grouped_mm(x, w, scale_inv, offs))
    return _run_fp4_grouped_mm(x, w, scale_inv, offs, traced=False)
