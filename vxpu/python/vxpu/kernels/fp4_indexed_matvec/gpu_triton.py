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
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_fp4_indexed_matvec_args

_blk32_kernel: Any
_kernel: Any
_blk32_kernel, _kernel = load_triton_kernels(
    __package__, "fp4_indexed_matvec_blk32_kernel", "fp4_indexed_matvec_kernel"
)


def _select_blk32_tiles(
    N: int, num_blocks: int, top_k: int
) -> tuple[int, int, int, int, int] | None:
    """Chooses (W_ROWS, UNROLL_N, S_PER_BK, S_TAIL, num_warps) for block_size=32 bf16 fast path.

    Returns None when num_blocks < 8 so small-K shapes use the general 2D kernel.
    """
    if num_blocks >= 32:
        rem = num_blocks % 32
        if rem == 0:
            unroll_n = 4 if N >= 4 else (2 if N >= 2 else 1)
            return 1, unroll_n, 32, 0, 1
        if rem <= 4 and N >= 8:
            return 1, 8, 32, 4, 1
        if rem <= 8 and N >= 4:
            return 1, 4, 32, 8, 1
        if num_blocks % 16 == 0 and N >= 8:
            return 2, 4, 16, 0, 1
        unroll_n = 4 if N >= 4 else (2 if N >= 2 else 1)
        return 1, unroll_n, 32, 0, 1
    if num_blocks >= 16:
        rem = num_blocks % 16
        if rem == 0:
            unroll_n = 8 if N >= 1024 and ((N + 15) // 16) * top_k >= 1024 else 4
            return 2, unroll_n, 16, 0, 1
        if rem <= 2:
            if N >= 1024 and ((N + 31) // 32) * top_k >= 512:
                return 4, 8, 16, 2, 2
            return 2, 8, 16, 2, 1
        if rem <= 4:
            return 2, 4, 16, 4, 1
        unroll_n = 4 if N >= 4 else (2 if N >= 2 else 1)
        return 1, unroll_n, 32, 0, 1
    if num_blocks >= 8:
        rem = num_blocks % 8
        if rem == 0:
            return 4, 4, 8, 0, 1
        if rem <= 2:
            return 4, 4, 8, 2, 1
        return 2, 4, 16, 0, 1
    return None


def _select_tiles(N: int, K: int, block_size: int, top_k: int) -> tuple[int, int, int, int, int]:
    """Chooses (BN, BK, BK_TAIL, num_warps, scale_mode) for the Triton FP4 indexed matvec kernel."""
    if K >= 512:
        bk = 512
    else:
        p2 = 1 << (K.bit_length() - 1) if K > 0 else 16
        if (
            K >= 32
            and (K & (K - 1)) != 0
            and p2 >= block_size
            and p2 % block_size == 0
            and block_size % 2 == 0
            and (K - p2) <= p2 // 2
        ):
            bk = p2
        else:
            bk = min(512, next_pow2(K, minimum=16))

    if block_size % bk == 0:
        scale_mode = 1
    elif bk % block_size == 0 and block_size % 2 == 0:
        scale_mode = 0
    else:
        scale_mode = 2

    rem = K % bk
    bk_tail = 0
    if scale_mode == 0 and 0 < rem <= bk // 2:
        cand = next_pow2(rem, minimum=max(16, block_size))
        if cand < bk and cand % block_size == 0:
            bk_tail = cand

    if scale_mode in (0, 1) and N >= 2048 and ((N + 15) // 16) * top_k >= 1024 and K <= 2304:
        bn = 16
        num_warps = 2
    else:
        bn = 8
        num_warps = 4 if bk >= 128 else 2

    return bn, bk, bk_tail, num_warps, scale_mode


def _run_fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and runs fused FP4 indexed matvec eagerly or through wrap_triton."""
    require_cuda_triton(x, _blk32_kernel, _kernel)
    E, N, K, num_blocks, top_k = validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    m = x.shape[0]
    y = torch.empty((m, top_k, N), dtype=x.dtype, device=x.device)
    if type(m) is int and m == 0:
        return y

    x_c = x if x.is_contiguous() else x.contiguous()
    w_u8 = packed_weight if packed_weight.dtype == torch.uint8 else packed_weight.view(torch.uint8)

    is_e8m0 = scale.dtype == torch.float8_e8m0fnu
    s_raw = scale.view(torch.uint8) if is_e8m0 else scale
    s_c = s_raw if s_raw.stride(2) == 1 else s_raw.contiguous()

    idx_c = expert_indices if expert_indices.is_contiguous() else expert_indices.contiguous()

    block_size = K // num_blocks
    blk32_cfg = _select_blk32_tiles(N, num_blocks, top_k) if block_size == 32 and x_c.dtype == torch.bfloat16 else None
    if blk32_cfg is not None:
        w_rows, unroll_n, s_per_bk, s_tail, num_warps = blk32_cfg
        w_contig = w_u8 if w_u8.is_contiguous() else w_u8.contiguous()
        x_i32 = x_c.view(torch.int32)
        w_i32 = w_contig.view(torch.int32)
        bn = w_rows * unroll_n
        rem_blocks = num_blocks % s_per_bk
        n_blocks = (N + bn - 1) // bn
        kern_blk32: Any = wrap_triton(_blk32_kernel, traced=traced)
        with launch_device_context(x.device, traced=traced):
            kern_blk32[(n_blocks * m * top_k,)](
                x_i32,
                w_i32,
                s_c,
                idx_c,
                y,
                E,
                N,
                num_blocks,
                top_k,
                x_i32.stride(0),
                x_i32.stride(1) if x_i32.ndim == 3 else 0,
                w_i32.stride(0),
                w_i32.stride(1),
                s_c.stride(0),
                s_c.stride(1),
                W_ROWS=w_rows,
                UNROLL_N=unroll_n,
                S_PER_BK=s_per_bk,
                S_TAIL=s_tail,
                IS_E8M0=is_e8m0,
                EVEN_K=(rem_blocks == 0),
                EVEN_TAIL=(s_tail > 0 and rem_blocks == s_tail),
                EVEN_N=(N % bn == 0),
                num_warps=num_warps,
                num_stages=2,
            )
        return y

    w_c = w_u8 if w_u8.stride(2) == 1 else w_u8.contiguous()
    stride_xm = x_c.stride(0)
    stride_xr = x_c.stride(1) if x_c.ndim == 3 else 0

    bn, bk, bk_tail, num_warps, scale_mode = _select_tiles(N, K, block_size, top_k)
    rem = K % bk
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
            BK_TAIL=bk_tail,
            IS_E8M0=is_e8m0,
            SCALE_MODE=scale_mode,
            EVEN_K=(rem == 0),
            EVEN_TAIL=(bk_tail > 0 and rem == bk_tail),
            EVEN_N=(N % bn == 0),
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
    applies=make_triton_applies(_blk32_kernel, _kernel),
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
