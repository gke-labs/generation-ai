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
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_fp4_grouped_mm_args

# CUDA gridDim.y allows at most 65535 blocks; direct expert scheduling launches e + 1 blocks on axis 1.
_MAX_DIRECT_EXPERTS: int = 65535

_clamp_offs_kernel, _kernel = load_triton_kernels(
    __package__, "clamp_offs_kernel", "fp4_grouped_mm_kernel"
)
_applies = make_triton_applies(_clamp_offs_kernel, _kernel)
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
    n: int,
    k: int,
    block_size: int,
    scale_elem_bytes: int,
    x_dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int, int, bool]:
    """Selects (BLOCK_M, BLOCK_N, BLOCK_K, scale_mode, num_warps, num_stages, direct_expert)."""
    if type(m) is int:
        avg_m = (m + e - 1) // e
        if m <= 32 or avg_m <= 16:
            tile_m = 16
        elif avg_m <= 32:
            tile_m = 32
        else:
            tile_m = 64
        direct_expert = avg_m <= 16 and e < _MAX_DIRECT_EXPERTS
    else:
        # Wide-expert models exported with dynamic M (for example DeepSeek-V4.1-Flash E=384)
        # run in the small-avg_m prefill regime, where direct expert scheduling avoids
        # sequential offset scans and register spills.
        direct_expert = 64 <= e < _MAX_DIRECT_EXPERTS
        tile_m = 16 if direct_expert else 32

    max_k = 256 if tile_m == 16 else 128
    target_k = min(max_k, next_pow2(k, minimum=32))

    if x_dtype == torch.float16:
        # Float16 has only a 5-bit exponent, so keep post-dot float32 scaling (SCALE_MODE=1)
        # whenever block_size has a power-of-two divisor >= 16, or float32 fallback (SCALE_MODE=2).
        div_k = largest_pow2_divisor(block_size, target_k)
        if div_k >= 16:
            scale_mode = 1
            tile_k = div_k
        else:
            scale_mode = 2
            tile_k = min(64, target_k)
    elif block_size % target_k == 0:
        scale_mode = 1
        tile_k = target_k
    elif target_k % block_size == 0 and block_size % 2 == 0:
        # Cap scales loaded per K tile so shared memory stays under 100 KB on SM 8.6/8.9.
        max_scales_per_k = 16 if scale_elem_bytes == 1 else 8
        tile_k = min(target_k, block_size * max_scales_per_k)
        if tile_k >= 32 and tile_k > block_size and tile_k % block_size == 0:
            scale_mode = 0
        elif block_size % 32 == 0:
            scale_mode = 1
            tile_k = 32
        else:
            scale_mode = 2
            tile_k = min(64, target_k)
    else:
        div_k = largest_pow2_divisor(block_size, target_k)
        if div_k >= 32:
            scale_mode = 1
            tile_k = div_k
        else:
            scale_mode = 2
            tile_k = min(64, target_k)

    wide_tile = tile_m == 16 and tile_k == 256 and n >= 512 and scale_mode in (0, 1)
    tile_n = 128 if wide_tile else 64
    num_warps = 4
    num_stages = 3 if wide_tile else 2
    return tile_m, tile_n, tile_k, scale_mode, num_warps, num_stages, direct_expert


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
    """Launches the packed FP4 grouped matmul Triton kernel."""
    clamp_kern: Any = wrap_triton(_clamp_offs_kernel, traced=traced)
    kern: Any = wrap_triton(_kernel, traced=traced)
    m = x.shape[0]
    block_size = k // num_blocks
    tile_m, tile_n, tile_k, scale_mode, num_warps, num_stages, direct_expert = _select_tile_config(
        m, e, n, k, block_size, scale_inv.element_size(), x.dtype
    )

    w_u8 = w if w.dtype == torch.uint8 else w.view(torch.uint8)
    is_e8m0 = scale_inv.dtype == torch.float8_e8m0fnu
    s_in = scale_inv.view(torch.uint8) if is_e8m0 else scale_inv
    is_fp16 = x.dtype == torch.float16
    even_k = k % tile_k == 0
    even_n = n % tile_n == 0

    if direct_expert:
        ends = torch.empty((e,), dtype=torch.int32, device=offs.device)
        block_e = min(1024, next_pow2(e, minimum=32))
        clamp_kern[(1,)](offs, ends, m, e, BLOCK_E=block_e, num_warps=4)
        grid: tuple[int, ...] = ((n + tile_n - 1) // tile_n, e + 1)
        offs_arg = ends
    else:
        num_sms = _num_sms(x.device)
        grid_programs = num_sms * 4
        if type(m) is int:
            max_tiles = ((m // tile_m) + min(e, m) + 1) * ((n + tile_n - 1) // tile_n)
            grid_programs = max(1, min(grid_programs, max_tiles))
        grid = (grid_programs,)
        offs_arg = offs

    kern[grid](
        x,
        w_u8,
        s_in,
        offs_arg,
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
        SCALE_MODE=scale_mode,
        IS_E8M0=is_e8m0,
        IS_FP16=is_fp16,
        EVEN_K=even_k,
        EVEN_N=even_n,
        DIRECT_EXPERT=direct_expert,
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
    require_cuda_triton(x, _clamp_offs_kernel, _kernel)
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
    when="fused Triton CUDA grouped matmul unpacking 4-bit E2M1 expert weights in registers",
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
