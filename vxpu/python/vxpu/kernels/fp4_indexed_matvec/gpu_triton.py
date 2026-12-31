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

"""Fused Triton CUDA variants (gpu_triton) of vxpu::fp4_indexed_matvec(_swiglu)."""

from typing import Any, cast

import torch

from ... import plan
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
from . import validate_fp4_indexed_matvec_args, validate_fp4_indexed_matvec_swiglu_args

_MIN_U32_CAPABILITY: tuple[int, int] = (8, 0)
_MIN_WIDE_SM_COUNT: int = 100
_DEVICE_INFO: dict[int | None, tuple[int, bool]] = {}

_swiglu_u32_kernel, _u32_kernel, _kernel = load_triton_kernels(
    __package__,
    "fp4_indexed_matvec_swiglu_u32_kernel",
    "fp4_indexed_matvec_u32_kernel",
    "fp4_indexed_matvec_kernel",
)


def _cuda_device_info(device: torch.device) -> tuple[int, bool]:
    """Returns cached (sm_count, supports_u32) without forcing host sync."""
    if not torch.cuda.is_available():
        return 0, False
    idx = device.index
    info = _DEVICE_INFO.get(idx)
    if info is None:
        cuda_mod: Any = torch.cuda
        props: Any = cuda_mod.get_device_properties(idx)
        cap = (int(props.major), int(props.minor))
        info = (int(props.multi_processor_count), cap >= _MIN_U32_CAPABILITY)
        _DEVICE_INFO[idx] = info
    return info


def select_swiglu_vec_tiles(
    K: int, block_size: int, sm_count: int
) -> tuple[int, int, int, bool] | None:
    """Selects (T, V_U32, num_warps, single_tile) for zero-barrier BF16 SwiGLU on wide-SM GPUs.

    Returns None on narrower GPUs where BN=8 reuse already saturates SMs and L2 throughput.
    Also returns None when K or block_size is not a multiple of 16 elements.
    """
    if sm_count < _MIN_WIDE_SM_COUNT or K < 16 or K % 16 != 0:
        return None
    if block_size < 16 or block_size % 16 != 0:
        return None
    if K <= 512:
        t_size = next_pow2(K // 16, minimum=16)
        bk = t_size * 16
        if bk % block_size != 0:
            return None
        return t_size, 2, 1, True
    if 1024 % block_size != 0:
        return None
    return 64, 2, 2, K <= 1024


def _select_tiles(N: int, K: int, block_size: int, top_k: int) -> tuple[int, int, int, int, int, bool]:
    """Chooses (BN, BK, BK_TAIL, num_warps, scale_mode, use_u32) for FP4 indexed matvec."""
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

    use_u32 = scale_mode == 0 and block_size % 8 == 0 and K % 8 == 0 and bk >= 16

    if use_u32 and N >= 2048 and ((N + 31) // 32) * top_k >= 512 and K <= 2304:
        bn = 32
        num_warps = 4 if bk >= 512 else 2
    elif use_u32 and N >= 1024 and ((N + 15) // 16) * top_k >= 256:
        bn = 16
        num_warps = 4
    elif scale_mode in (0, 1) and N >= 2048 and ((N + 15) // 16) * top_k >= 1024 and K <= 2304:
        bn = 16
        num_warps = 2
    else:
        bn = 8
        num_warps = 4 if bk >= 128 else 2

    return bn, bk, bk_tail, num_warps, scale_mode, use_u32


def _run_fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    fuse_swiglu: bool = False,
    swiglu_limit: float = 0.0,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and runs FP4 indexed matvec (with optional fused SwiGLU) on CUDA."""
    require_cuda_triton(x, _kernel)
    E, N, K, num_blocks, top_k = (
        validate_fp4_indexed_matvec_swiglu_args(x, packed_weight, scale, expert_indices, swiglu_limit)
        if fuse_swiglu
        else validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    )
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
    n_weight = 2 * N if fuse_swiglu else N
    bn_total, bk, bk_tail, num_warps, scale_mode, use_u32 = _select_tiles(n_weight, K, block_size, top_k)
    bn = bn_total // 2 if fuse_swiglu else bn_total
    rem = K % bk
    has_limit = fuse_swiglu and swiglu_limit > 0.0
    sm_count, supports_u32 = _cuda_device_info(x.device)
    w_u32_aligned = (
        supports_u32
        and w_c.stride(1) % 4 == 0
        and w_c.stride(0) % 4 == 0
        and w_c.storage_offset() % 4 == 0
    )
    if (
        fuse_swiglu
        and w_u32_aligned
        and _swiglu_u32_kernel is not None
        and x_c.dtype == torch.bfloat16
        and x_c.storage_offset() % 4 == 0
        and stride_xm % 4 == 0
        and stride_xr % 4 == 0
    ):
        vec_cfg = select_swiglu_vec_tiles(K, block_size, sm_count)
        if vec_cfg is not None:
            t_size, v_u32, vec_warps, single_tile = vec_cfg
            vec_bk = t_size * v_u32 * 8
            x_i64 = x_c.view(torch.int64)
            w_i32 = w_c.view(torch.int32)
            align4 = w_i32.stride(1) % 4 == 0 and w_i32.stride(0) % 4 == 0
            kern: Any = wrap_triton(_swiglu_u32_kernel, traced=traced)
            with launch_device_context(x.device, traced=traced):
                kern[(N * m * top_k,)](
                    x_i64,
                    w_i32,
                    s_c,
                    idx_c,
                    y,
                    E,
                    N,
                    K,
                    num_blocks,
                    top_k,
                    stride_xm // 4,
                    stride_xr // 4,
                    w_i32.stride(0),
                    w_i32.stride(1),
                    s_c.stride(0),
                    s_c.stride(1),
                    BLOCK_SIZE=block_size,
                    T=t_size,
                    V_U32=v_u32,
                    IS_E8M0=is_e8m0,
                    EVEN_K=(K % vec_bk == 0),
                    SINGLE_TILE=single_tile,
                    ALIGN4=align4,
                    swiglu_limit=float(swiglu_limit),
                    HAS_LIMIT=has_limit,
                    num_warps=vec_warps,
                    num_stages=1,
                )
            return y

    can_u32 = use_u32 and _u32_kernel is not None and w_u32_aligned
    if can_u32:
        w_i32 = w_c.view(torch.int32)
        n_blocks = (N + bn - 1) // bn
        single_main = (K // bk == 1) if bk_tail > 0 else (K <= bk)
        align4 = w_i32.stride(1) % 4 == 0 and w_i32.stride(0) % 4 == 0
        kern = wrap_triton(_u32_kernel, traced=traced)
        with launch_device_context(x.device, traced=traced):
            kern[(n_blocks * m * top_k,)](
                x_c,
                w_i32,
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
                w_i32.stride(0),
                w_i32.stride(1),
                s_c.stride(0),
                s_c.stride(1),
                BLOCK_SIZE=block_size,
                BN=bn,
                BK=bk,
                BK_TAIL=bk_tail,
                IS_E8M0=is_e8m0,
                EVEN_K=(rem == 0),
                EVEN_TAIL=(bk_tail > 0 and rem == bk_tail),
                EVEN_N=(N % bn == 0),
                ALIGN4=align4,
                SINGLE_MAIN=single_main,
                swiglu_limit=float(swiglu_limit),
                FUSE_SWIGLU=fuse_swiglu,
                HAS_LIMIT=has_limit,
                num_warps=num_warps,
                num_stages=1 if single_main else 2,
            )
        return y

    max_fallback_bn = 8 if fuse_swiglu else 16
    if use_u32 and bn > max_fallback_bn:
        bn = max_fallback_bn
        num_warps = 2
    n_blocks = (N + bn - 1) // bn
    kern = wrap_triton(_kernel, traced=traced)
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
            swiglu_limit=float(swiglu_limit),
            FUSE_SWIGLU=fuse_swiglu,
            HAS_LIMIT=has_limit,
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
    applies=make_triton_applies(_u32_kernel, _kernel),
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


@register_triton_op("vxpu_triton::fp4_indexed_matvec_swiglu")
def _fp4_indexed_matvec_swiglu_triton_op(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    return _run_fp4_indexed_matvec(
        x, packed_weight, scale, expert_indices, True, swiglu_limit, traced=True
    )


@plan.implementation(
    "vxpu::fp4_indexed_matvec_swiglu",
    "gpu_triton",
    when="fused Triton CUDA FP4 E2M1 indexed matvec with SwiGLU epilogue for packed MoE decode",
    applies=make_triton_applies(_swiglu_u32_kernel, _u32_kernel, _kernel),
)
def gpu_triton_swiglu(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes indexed block-scaled FP4 matvec with fused SwiGLU on CUDA in one Triton launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.fp4_indexed_matvec_swiglu(x, packed_weight, scale, expert_indices, swiglu_limit),
        )
    return _run_fp4_indexed_matvec(
        x, packed_weight, scale, expert_indices, True, swiglu_limit, traced=False
    )
