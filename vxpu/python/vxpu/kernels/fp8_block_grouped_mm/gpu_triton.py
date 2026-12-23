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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fp8_block_grouped_mm."""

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
from . import validate_fp8_block_grouped_mm_args

_MIN_FP8_CAPABILITY: tuple[int, int] = (8, 9)

_kernel: Any = load_triton_kernel(__package__, "fp8_block_grouped_mm_kernel")
_base_applies = make_triton_applies(_kernel)
_SM_COUNTS: dict[int, int] = {}


def _has_fp8_capability(plan: Any) -> bool:
    """Returns True when the target CUDA device supports native FP8 (SM >= 8.9)."""
    if not torch.cuda.is_available():
        return False
    hw = getattr(plan, "hardware", None)
    if isinstance(hw, dict):
        hw_map = cast(dict[str, Any], hw)
        cap_str: Any = hw_map.get("gpu_capability")
        if isinstance(cap_str, str) and "." in cap_str:
            major_s, minor_s = cap_str.split(".", 1)
            if major_s.isdigit() and minor_s.isdigit():
                return (int(major_s), int(minor_s)) >= _MIN_FP8_CAPABILITY
    return torch.cuda.get_device_capability() >= _MIN_FP8_CAPABILITY


def _applies(plan: Any, **ctx: Any) -> bool:
    """Guards gpu_triton on CUDA, Triton, and SM >= 8.9 FP8 availability."""
    return bool(_base_applies(plan, **ctx) and _has_fp8_capability(plan))


def _num_sms(device: torch.device) -> int:
    """Returns the cached SM count for a CUDA device without forcing host sync."""
    raw_idx: Any = getattr(device, "index", None)
    idx = int(raw_idx) if isinstance(raw_idx, int) else torch.cuda.current_device()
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
    block_n: int,
    block_k: int,
    dtype: torch.dtype,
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

    div_n = largest_pow2_divisor(block_n, 64)
    div_k = largest_pow2_divisor(block_k, 32 if dtype == torch.float32 else 64)
    aligned_scale = div_n >= 16 and div_k >= 16
    tile_n = div_n if aligned_scale else 64
    tile_k = div_k if aligned_scale else 32
    num_warps = 4
    num_stages = 2 if dtype == torch.float32 else 3
    return tile_m, tile_n, tile_k, aligned_scale, num_warps, num_stages


def _launch(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    out: torch.Tensor,
    e: int,
    k: int,
    n: int,
    block_n: int,
    block_k: int,
    transpose_b: bool,
    *,
    traced: bool,
) -> None:
    """Launches the persistent grouped FP8 matmul Triton kernel."""
    kern: Any = wrap_triton(_kernel, traced=traced)
    m = x.shape[0]
    tile_m, tile_n, tile_k, aligned_scale, num_warps, num_stages = _select_tile_config(
        m, e, block_n, block_k, x.dtype
    )
    num_sms = _num_sms(x.device)
    grid_programs = num_sms * 2
    if type(m) is int:
        max_tiles = ((m // tile_m) + min(e, m) + 1) * ((n + tile_n - 1) // tile_n)
        grid_programs = max(1, min(grid_programs, max_tiles))

    stride_we = weight.stride(0)
    stride_wk = weight.stride(2) if transpose_b else weight.stride(1)
    stride_wn = weight.stride(1) if transpose_b else weight.stride(2)
    stride_se = weight_scale_inv.stride(0)
    stride_sk = weight_scale_inv.stride(2) if transpose_b else weight_scale_inv.stride(1)
    stride_sn = weight_scale_inv.stride(1) if transpose_b else weight_scale_inv.stride(2)

    kern[(grid_programs,)](
        x,
        weight,
        weight_scale_inv,
        offs,
        out,
        m,
        n,
        k,
        e,
        x.stride(0),
        x.stride(1),
        stride_we,
        stride_wk,
        stride_wn,
        stride_se,
        stride_sk,
        stride_sn,
        out.stride(0),
        out.stride(1),
        SCALE_BLOCK_N=block_n,
        SCALE_BLOCK_K=block_k,
        BLOCK_M=tile_m,
        BLOCK_N=tile_n,
        BLOCK_K=tile_k,
        TRANSPOSE_B=transpose_b,
        ALIGNED_SCALE=aligned_scale,
        IS_FP32=x.dtype == torch.float32,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _run_fp8_block_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes grouped FP8 matmul eagerly or through wrap_triton."""
    require_cuda_triton(x, _kernel)
    e, k, n = validate_fp8_block_grouped_mm_args(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b
    )
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    if type(x.shape[0]) is int and x.shape[0] == 0:
        return out
    offs_c = offs if offs.is_contiguous() else offs.contiguous()
    with launch_device_context(x.device, traced=traced):
        _launch(
            x,
            weight,
            weight_scale_inv,
            offs_c,
            out,
            e,
            k,
            n,
            block_n,
            block_k,
            transpose_b,
            traced=traced,
        )
    return out


@register_triton_op("vxpu_triton::fp8_block_grouped_mm")
def _fp8_block_grouped_mm_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool,
) -> torch.Tensor:
    return _run_fp8_block_grouped_mm(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b, traced=True
    )


@variant(
    when="persistent Triton CUDA grouped matmul dequantizing block-scaled FP8 expert weights in registers",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool = True,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes block-scaled FP8 grouped matmul on CUDA without materializing BF16 weights."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.fp8_block_grouped_mm(
                x, weight, weight_scale_inv, offs, int(block_n), int(block_k), bool(transpose_b)
            ),
        )
    return _run_fp8_block_grouped_mm(
        x, weight, weight_scale_inv, offs, block_n, block_k, transpose_b, traced=False
    )
