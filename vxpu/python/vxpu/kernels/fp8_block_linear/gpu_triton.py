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

"""Fused Triton CUDA variants (gpu_triton) of vxpu::fp8_block_linear(_swiglu)."""

import contextlib
from contextlib import AbstractContextManager
from typing import Any, Optional, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from ... import plan
from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    side_stream_context,
    wrap_triton,
)
from . import (
    DEFAULT_BLOCK_K,
    DEFAULT_BLOCK_N,
    apply_swiglu_f32,
    validate_fp8_block_linear_args,
    validate_fp8_block_linear_swiglu_args,
)

_MIN_FP8_CAPABILITY: tuple[int, int] = (8, 9)
_MIN_SM100_CAPABILITY: tuple[int, int] = (10, 0)
_MATVEC_MAX_ROWS: int = 4
_DEVICE_INFO: dict[int, tuple[int, bool]] = {}

_matvec_u32_kernel, _matvec_vec16_kernel, _matvec_1d_kernel, _matvec_kernel, _gemm_kernel = (
    load_triton_kernels(
        __package__,
        "fp8_block_matvec_u32_kernel",
        "fp8_block_matvec_vec16_kernel",
        "fp8_block_matvec_1d_kernel",
        "fp8_block_matvec_kernel",
        "fp8_block_gemm_kernel",
    )
)
_base_triton_applies = make_triton_applies(
    _matvec_u32_kernel, _matvec_vec16_kernel, _matvec_1d_kernel, _matvec_kernel, _gemm_kernel
)


def _cuda_device_info(device: torch.device) -> tuple[int, bool]:
    """Returns cached (sm_count, supports_sm100_fp8_bf16) without forcing host sync."""
    idx = device.index
    info = _DEVICE_INFO.get(idx)
    if info is None:
        cuda_mod: Any = torch.cuda
        props: Any = cuda_mod.get_device_properties(idx)
        cap = (int(props.major), int(props.minor))
        info = (int(props.multi_processor_count), cap >= _MIN_SM100_CAPABILITY)
        _DEVICE_INFO[idx] = info
    return info


def _applies(plan: Any, **ctx: Any) -> bool:
    """Returns True when Triton, CUDA, and SM >= 8.9 FP8 hardware are available."""
    if not _base_triton_applies(plan, **ctx):
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) >= _MIN_FP8_CAPABILITY


def select_u32_tiles(
    N: int,
    K: int,
    block_n: int,
    block_k: int,
    sm_count: int,
    *,
    fuse_swiglu: bool = False,
    M: int = 1,
) -> tuple[int, int, int, int, bool] | None:
    """Selects (BN, T, V, num_warps, single_tile) for packed int32/int64 M <= 4 BF16 matvec.

    Returns None when M is outside 1..4, K or block_k is not 16-element aligned, or a
    multi-tile BK=1024 loop cannot align with block_k. For M == 1, uses BN=4 for very
    short K (<= 256), V=32 for 32-aligned K in (256, 512], 2-warp single-tile for K in
    (512, 1024] to keep register usage below 40, and BN=1 128-bit W-pipelined tiles on
    narrow-N wide-K projections to avoid tail-wave quantization on high-SM GPUs. When
    M > 1, each CTA already holds M accumulators per weight row and reuses each loaded
    weight tile across all M rows, so BN is fixed to 1 (ROW_COUNT is 1 unfused and 2
    when fuse_swiglu is True) to keep register usage low and occupancy high. When
    fuse_swiglu is True, N is the post-SwiGLU width and each output row consumes two
    weight rows (gate and up), so BN=1 already matches unfused BN=2 activation reuse
    and BN=2 is reserved for M == 1 with short K <= 256 when both block_n and N are
    even.
    """
    if M < 1 or M > _MATVEC_MAX_ROWS or K % 16 != 0 or block_k < 16 or block_k % 16 != 0:
        return None
    n_rows = 2 * N if fuse_swiglu else N
    if M > 1 or fuse_swiglu:
        bn2 = 1
        bn4 = 2 if (M == 1 and block_n % 2 == 0 and N % 2 == 0 and N >= 8 * sm_count) else 0
    else:
        bn2 = 2 if (block_n % 2 == 0 and N >= 10 * sm_count) else 1
        bn4 = 4 if (block_n % 4 == 0 and N >= 16 * sm_count) else 0

    if K <= 256:
        if bn4:
            return bn4, 32, 8, 1, True
        return bn2, next_pow2(K // 16, minimum=16), 16, 1, True
    if K <= 512:
        if K % 32 == 0 and block_k % 32 == 0:
            return bn2, 16, 32, 1, True
        return bn2, 32, 16, 1, True
    if K <= 1024:
        return bn2, 64, 16, 2, True
    if K <= 1280:
        return bn2, 128, 16, 4, True
    if K < 2048:
        if n_rows < 16 * sm_count and 1024 % block_k == 0:
            return 1, 64, 16, 2, False
        return bn2, 128, 16, 4, True
    if 1024 % block_k != 0:
        return None
    return bn2, 64, 16, 2, False


def select_vec16_tiles(
    N: int, K: int, block_n: int, block_k: int, sm_count: int, *, fuse_swiglu: bool = False
) -> tuple[int, int, int, int, bool] | None:
    """Selects (BN, T, V, num_warps, single_tile) for vectorized M=1 FP8 matvec.

    Returns None when K or block_k is not 16-element aligned or when the main K-tile
    cannot align cleanly with block_k. Adapts BN, vector width V, and warp count to
    sm_count so narrow-N wide-K projections keep BN=2 activation/scale reuse and exact
    BK=1024 divisibility at 4 warps/CTA on high-SM GPUs without a second Split-K launch.
    When fuse_swiglu is True, BN is always 1 (one gate row and one up row per CTA).
    """
    if K % 16 != 0 or block_k < 16 or block_k % 16 != 0:
        return None
    n_rows = 2 * N if fuse_swiglu else N
    can_bn2 = not fuse_swiglu and block_n % 2 == 0 and N >= 2 * sm_count
    bn = 2 if (can_bn2 and N >= 10 * sm_count) else 1
    if K <= 512:
        t_size = next_pow2(K // 16, minimum=16)
        return bn, t_size, 16, 1, True
    if K <= 1024:
        # A single warp covers BK=1024 with zero bar.sync and zero shared memory
        # once CTA count fills the GPU's SMs.
        num_warps = 1 if ((fuse_swiglu or bn == 2) and (N // bn) >= 12 * sm_count) else 2
        return bn, 64, 16, num_warps, True
    if K <= 2048 and K % 1024 != 0:
        return bn, 128, 16, 4, True
    if 1024 % block_k != 0:
        return None
    if K >= 2048 and n_rows < 10 * sm_count:
        # Narrow-N wide-K projections on wide-SM GPUs (such as 1664x5120 and
        # 1152x5120 on 188-SM Blackwell) pair V=8 with T=128 and 4 warps/CTA to
        # keep 2-row activation/scale reuse and exact BK=1024 divisibility at 100% occupancy.
        if fuse_swiglu or can_bn2:
            return (1 if fuse_swiglu else 2), 128, 8, 4, False
        if N < 8 * sm_count and 2048 % block_k == 0:
            return 1, 128, 16, 4, (K == 2048)
        return 1, 64, 16, 2, False
    return bn, 64, 16, 2, False


def select_matvec_tiles(
    M: int, N: int, K: int, block_n: int, block_k: int
) -> tuple[int, int, int, int, int, bool]:
    """Selects (BN, BK, BK_TAIL, num_warps, scale_mode, use_1d) for coalesced FP8 matvec."""
    if K >= 2048 and block_k >= 16 and 1024 % block_k == 0 and (K % 1024) <= 512:
        bk = 1024
    elif K >= 512:
        bk = 512
    else:
        p2 = 1 << (K.bit_length() - 1) if K > 0 else 16
        if (
            K >= 32
            and (K & (K - 1)) != 0
            and p2 >= block_k
            and p2 % block_k == 0
            and block_k >= 16
            and (K - p2) <= p2 // 2
        ):
            bk = p2
        else:
            bk = min(512, next_pow2(K, minimum=16))

    if block_k % bk == 0:
        scale_mode = 1
    elif block_k >= 16 and bk % block_k == 0:
        scale_mode = 0
    else:
        scale_mode = 2

    rem = K % bk
    bk_tail = 0
    if scale_mode == 0 and 0 < rem <= bk // 2:
        cand = next_pow2(rem, minimum=max(16, block_k))
        if cand < bk and cand % block_k == 0:
            bk_tail = cand

    if scale_mode == 0:
        if M > 1:
            bn = 1 if (N < 512 or block_n % 2 != 0) else 2
            num_warps = 4 if bk >= 512 else 2
        else:
            bn = 1 if (N <= 1024 or block_n % 2 != 0) else 2
            if bk >= 1024:
                num_warps = 4 if bn == 1 else 2
            elif bk == 512:
                num_warps = 2 if N <= 2048 else 1
            else:
                num_warps = 1
        return bn, bk, bk_tail, num_warps, scale_mode, True

    bn = 4 if (N <= 1536 or (block_n % 8 != 0 and block_n % 4 == 0)) else 8
    num_warps = 2 if scale_mode != 2 else 4
    return bn, bk, bk_tail, num_warps, scale_mode, False


def _select_gemm_blocks(
    M: int | torch.SymInt, block_n: int, block_k: int, is_fp32: bool
) -> tuple[int, int, int, bool, int]:
    """Selects (BM, BN, BK, uniform_scale, num_stages) for tiled FP8 GEMM."""
    if type(M) is not int:
        bm = 32 if is_fp32 else 64
    elif M <= 16:
        bm = 16
    elif M <= 32 or is_fp32:
        bm = 32
    else:
        bm = 64

    bn = 64
    for candidate in (64, 32, 16):
        if block_n % candidate == 0:
            bn = candidate
            break

    bk_candidates = (32, 16) if is_fp32 else (64, 32, 16)
    bk = bk_candidates[0]
    for candidate in bk_candidates:
        if block_k % candidate == 0:
            bk = candidate
            break

    uniform_scale = (block_n % bn == 0) and (block_k % bk == 0)
    num_stages = 2 if is_fp32 else 3
    return bm, bn, bk, uniform_scale, num_stages


def _try_launch_small_m_matvec(
    x2: torch.Tensor,
    w_c: torch.Tensor,
    sc_c: torch.Tensor,
    bias_arg: torch.Tensor,
    y: torch.Tensor,
    M: int,
    N: int,
    K: int,
    sk: int,
    block_n: int,
    block_k: int,
    has_bias: bool,
    fuse_swiglu: bool,
    swiglu_limit: float,
    *,
    traced: bool,
) -> bool:
    """Attempts to launch packed u32 (M <= 4 BF16) or vec16 (M == 1) matvec; returns True on launch."""
    sm_count, use_sm100 = _cuda_device_info(x2.device)
    has_limit = fuse_swiglu and swiglu_limit > 0.0
    if (
        x2.dtype == torch.bfloat16
        and _matvec_u32_kernel is not None
        and w_c.storage_offset() % 4 == 0
        and x2.storage_offset() % 4 == 0
    ):
        u32_cfg = select_u32_tiles(
            N, K, block_n, block_k, sm_count, fuse_swiglu=fuse_swiglu, M=M
        )
        if u32_cfg is not None:
            bn, t_size, vec_size, num_warps, single_tile = u32_cfg
            bk = t_size * vec_size
            matvec_u32_kernel: Any = wrap_triton(_matvec_u32_kernel, traced=traced)
            matvec_u32_kernel[((N + bn - 1) // bn,)](
                x2.view(torch.int64),
                w_c.view(torch.int32),
                sc_c,
                bias_arg,
                y,
                N,
                K,
                sk,
                BLOCK_N_SCALE=block_n,
                BLOCK_K_SCALE=block_k,
                BN=bn,
                T=t_size,
                V=vec_size,
                USE_SM100=use_sm100,
                EVEN_K=(K % bk == 0),
                EVEN_N=(N % bn == 0),
                SINGLE_TILE=single_tile,
                HAS_BIAS=has_bias,
                swiglu_limit=float(swiglu_limit),
                FUSE_SWIGLU=fuse_swiglu,
                HAS_LIMIT=has_limit,
                M_ROWS=M,
                num_warps=num_warps,
                num_stages=1,
            )
            return True
    if M == 1:
        vec16_cfg = select_vec16_tiles(N, K, block_n, block_k, sm_count, fuse_swiglu=fuse_swiglu)
        if vec16_cfg is not None:
            bn, t_size, vec_size, num_warps, single_tile = vec16_cfg
            bk = t_size * vec_size
            matvec_vec16_kernel: Any = wrap_triton(_matvec_vec16_kernel, traced=traced)
            matvec_vec16_kernel[((N + bn - 1) // bn,)](
                x2, w_c, sc_c, bias_arg, y, N, K, sk,
                BLOCK_N_SCALE=block_n, BLOCK_K_SCALE=block_k,
                BN=bn, T=t_size, V=vec_size,
                EVEN_K=(K % bk == 0), EVEN_N=(N % bn == 0),
                SINGLE_TILE=single_tile, HAS_BIAS=has_bias,
                swiglu_limit=float(swiglu_limit),
                FUSE_SWIGLU=fuse_swiglu,
                HAS_LIMIT=has_limit,
                num_warps=num_warps, num_stages=1 if single_tile else 2,
            )
            return True
    return False


def _launch_fp8_block_linear(
    x2: torch.Tensor,
    w_c: torch.Tensor,
    sc_c: torch.Tensor,
    bias_c: torch.Tensor | None,
    y: torch.Tensor,
    M: int | torch.SymInt,
    N: int,
    K: int,
    sk: int,
    block_n: int,
    block_k: int,
    *,
    traced: bool,
) -> None:
    """Launches coalesced matvec for small static M and tiled GEMM otherwise."""
    has_bias = bias_c is not None
    # Pass a read-only input tensor as dummy pointer when HAS_BIAS is False so
    # wrap_triton never sees None or an aliased output buffer.
    bias_arg = bias_c if bias_c is not None else sc_c

    if type(M) is int and M <= _MATVEC_MAX_ROWS:
        if _try_launch_small_m_matvec(
            x2, w_c, sc_c, bias_arg, y, M, N, K, sk, block_n, block_k,
            has_bias, False, 0.0, traced=traced,
        ):
            return
        bn, bk, bk_tail, num_warps, scale_mode, use_1d = select_matvec_tiles(
            M, N, K, block_n, block_k
        )
        rem = K % bk
        if use_1d:
            matvec_1d_kernel: Any = wrap_triton(_matvec_1d_kernel, traced=traced)
            matvec_1d_kernel[((N + bn - 1) // bn,)](
                x2, w_c, sc_c, bias_arg, y, N, K, sk,
                M_ROWS=M, BLOCK_N_SCALE=block_n, BLOCK_K_SCALE=block_k,
                BN=bn, BK=bk, BK_TAIL=bk_tail,
                EVEN_K=(rem == 0), EVEN_TAIL=(bk_tail > 0 and rem == bk_tail),
                EVEN_N=(N % bn == 0), HAS_BIAS=has_bias, num_warps=num_warps, num_stages=2,
            )
            return
        matvec_kernel: Any = wrap_triton(_matvec_kernel, traced=traced)
        matvec_kernel[(((N + bn - 1) // bn) * M,)](
            x2, w_c, sc_c, bias_arg, y, M, N, K, sk,
            BLOCK_N_SCALE=block_n, BLOCK_K_SCALE=block_k, BN=bn, BK=bk,
            SCALE_MODE=scale_mode, UNIFORM_N_SCALE=(block_n % bn == 0),
            EVEN_K=(rem == 0), EVEN_N=(N % bn == 0), HAS_BIAS=has_bias,
            num_warps=num_warps, num_stages=2,
        )
        return

    gemm_kernel: Any = wrap_triton(_gemm_kernel, traced=traced)
    is_fp32 = x2.dtype == torch.float32
    bm, bn, bk, uniform_scale, num_stages = _select_gemm_blocks(M, block_n, block_k, is_fp32)
    grid = (((M + bm - 1) // bm) * ((N + bn - 1) // bn),)
    gemm_kernel[grid](
        x2,
        w_c,
        sc_c,
        bias_arg,
        y,
        M,
        N,
        K,
        sk,
        BLOCK_N_SCALE=block_n,
        BLOCK_K_SCALE=block_k,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=8,
        UNIFORM_SCALE=uniform_scale,
        HAS_BIAS=has_bias,
        IS_FP32=is_fp32,
        num_warps=4,
        num_stages=num_stages,
    )


def _run_fp8_block_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    block_n: int,
    block_k: int,
    fuse_swiglu: bool = False,
    swiglu_limit: float = 0.0,
    *,
    side_stream: bool = False,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes block-scaled FP8 linear (with optional SwiGLU) on CUDA."""
    require_cuda_triton(
        x, _matvec_u32_kernel, _matvec_vec16_kernel, _matvec_1d_kernel, _matvec_kernel, _gemm_kernel
    )

    K, N = (
        validate_fp8_block_linear_swiglu_args(
            x, weight, weight_scale_inv, bias, block_n, block_k, swiglu_limit
        )
        if fuse_swiglu
        else validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    )
    is_2d = x.ndim == 2
    M: int | torch.SymInt = x.numel() // K
    if type(M) is int and M == 0:
        y = torch.empty((0, N), dtype=x.dtype, device=x.device)
        return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))

    sk = int(weight_scale_inv.shape[1])
    use_side = side_stream and not is_fake(x)
    main_stream = torch.cuda.current_stream(x.device) if (use_side and x.is_cuda) else None
    stream_ctx: AbstractContextManager[torch.cuda.Stream | None] = (
        side_stream_context(x.device) if use_side else contextlib.nullcontext()
    )
    can_fuse_swiglu = type(M) is int and (
        M == 1 or (M <= _MATVEC_MAX_ROWS and x.dtype == torch.bfloat16)
    )
    need_y = (not fuse_swiglu) or can_fuse_swiglu
    y = torch.empty((M, N), dtype=x.dtype, device=x.device) if need_y else None

    with launch_device_context(x.device, traced=traced), stream_ctx as side:
        if side is not None:
            for tensor in (x, weight, weight_scale_inv, bias, y):
                if tensor is not None:
                    tensor.record_stream(side)
        x2 = x if is_2d else x.reshape(-1, K)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        sc_c = weight_scale_inv if weight_scale_inv.is_contiguous() else weight_scale_inv.contiguous()
        bias_c = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())

        if fuse_swiglu:
            if y is not None and type(M) is int:
                bias_arg = bias_c if bias_c is not None else sc_c
                if _try_launch_small_m_matvec(
                    x2, w_c, sc_c, bias_arg, y, M, N, K, sk, block_n, block_k,
                    bias_c is not None, True, swiglu_limit, traced=traced,
                ):
                    return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))
            y_gu = torch.empty((M, 2 * N), dtype=torch.float32, device=x.device)
            _launch_fp8_block_linear(
                x2, w_c, sc_c, bias_c, y_gu, M, 2 * N, K, sk, block_n, block_k, traced=traced
            )
            y = apply_swiglu_f32(y_gu, swiglu_limit).to(x.dtype)
            if side is not None and main_stream is not None:
                y.record_stream(main_stream)
            return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))

        assert y is not None
        _launch_fp8_block_linear(
            x2, w_c, sc_c, bias_c, y, M, N, K, sk, block_n, block_k, traced=traced
        )
    return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))


@register_triton_op("vxpu_triton::fp8_block_linear")
def _fp8_block_linear_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor],
    block_n: int,
    block_k: int,
    side_stream: bool = False,
) -> torch.Tensor:
    return _run_fp8_block_linear(
        x, weight, weight_scale_inv, bias, block_n, block_k, side_stream=side_stream, traced=True
    )


@variant(
    when="fused Triton CUDA block-scaled FP8 linear applying weight_scale_inv in registers (SM >= 8.9)",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    side_stream: bool = False,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes block-scaled FP8 linear on CUDA without materializing dequantized weights in HBM."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.fp8_block_linear(
                x, weight, weight_scale_inv, bias, int(block_n), int(block_k), bool(side_stream)
            ),
        )
    return _run_fp8_block_linear(
        x,
        weight,
        weight_scale_inv,
        bias,
        int(block_n),
        int(block_k),
        side_stream=side_stream,
        traced=False,
    )


@register_triton_op("vxpu_triton::fp8_block_linear_swiglu")
def _fp8_block_linear_swiglu_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor],
    block_n: int,
    block_k: int,
    swiglu_limit: float = 0.0,
    side_stream: bool = False,
) -> torch.Tensor:
    return _run_fp8_block_linear(
        x,
        weight,
        weight_scale_inv,
        bias,
        block_n,
        block_k,
        True,
        swiglu_limit,
        side_stream=side_stream,
        traced=True,
    )


@plan.implementation(
    "vxpu::fp8_block_linear_swiglu",
    "gpu_triton",
    when="fused Triton CUDA block-scaled FP8 linear with SwiGLU epilogue (SM >= 8.9)",
    applies=_applies,
)
def gpu_triton_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    block_n: int = DEFAULT_BLOCK_N,
    block_k: int = DEFAULT_BLOCK_K,
    swiglu_limit: float = 0.0,
    side_stream: bool = False,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes block-scaled FP8 linear with fused SwiGLU on CUDA in one Triton launch for small M."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.fp8_block_linear_swiglu(
                x,
                weight,
                weight_scale_inv,
                bias,
                int(block_n),
                int(block_k),
                float(swiglu_limit),
                bool(side_stream),
            ),
        )
    return _run_fp8_block_linear(
        x,
        weight,
        weight_scale_inv,
        bias,
        int(block_n),
        int(block_k),
        True,
        float(swiglu_limit),
        side_stream=side_stream,
        traced=False,
    )
