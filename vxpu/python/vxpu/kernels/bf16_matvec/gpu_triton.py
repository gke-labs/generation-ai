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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::bf16_matvec."""

from typing import Any, Optional, cast

import torch
import torch.nn.functional as F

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
from . import validate_bf16_matvec_args

_MATVEC_MAX_ROWS: int = 4

_matvec_1d_kernel: Any = load_triton_kernel(__package__, "bf16_matvec_1d_kernel")
_applies = make_triton_applies(_matvec_1d_kernel)


def select_matvec_tiles(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    """Selects (BN, BK, BK_TAIL, num_warps) for 1D BF16/FP16 matvec."""
    # Use a single K-pass tile with 4 warps for small-N M=1 matvecs with K=2048.
    # This removes the K-loop and increases per-SM warp occupancy when N alone
    # does not saturate wide-SM GPUs.
    if M == 1 and K == 2048 and N <= 512:
        return 1, 2048, 0, 4
    if M == 1 and K == 1024:
        bk = 1024
    elif K >= 512:
        bk = 512
    else:
        p2 = 1 << (K.bit_length() - 1) if K > 0 else 16
        if K >= 32 and (K & (K - 1)) != 0 and (K - p2) <= p2 // 2:
            bk = p2
        else:
            bk = min(512, next_pow2(K, minimum=16))

    rem = K % bk
    bk_tail = 0
    if 0 < rem <= bk // 2:
        cand = next_pow2(rem, minimum=16)
        if cand < bk:
            bk_tail = cand

    # Use BN=2 when K is much wider than N on M=1 so each CTA reuses x across
    # two output rows; otherwise keep BN=1 with a single warp (zero bar.sync,
    # zero shared memory, and high CTA count for wide-SM GPUs).
    bn = 2 if (M == 1 and K >= 4096 and 512 <= N <= 2048) else 1
    num_warps = 1
    return bn, bk, bk_tail, num_warps


def _run_bf16_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and runs small-M Triton matvec or F.linear/bmm fallback."""
    require_cuda_triton(x, _matvec_1d_kernel)
    k, n = validate_bf16_matvec_args(x, weight, bias)
    is_batched = weight.ndim == 3

    if is_batched:
        b: int | torch.SymInt = x.shape[0]
        m: int | torch.SymInt = x.shape[1]
        if (type(b) is int and b == 0) or (type(m) is int and m == 0):
            return torch.empty((b, m, n), dtype=x.dtype, device=x.device)
        if type(b) is not int or type(m) is not int or m > _MATVEC_MAX_ROWS:
            y_fb = torch.bmm(x, weight.transpose(-1, -2))
            if bias is not None:
                y_fb = y_fb + (bias.unsqueeze(1) if bias.ndim == 2 else bias)
            return y_fb
        x_c = x if x.is_contiguous() else x.contiguous()
        y = torch.empty((b, m, n), dtype=x.dtype, device=x.device)
        batched_bias = bias is not None and bias.ndim == 2
        out_shape: tuple[int | torch.SymInt, ...] | None = None
    else:
        is_2d = x.ndim == 2
        x2 = x if is_2d else x.reshape(-1, k)
        b = 1
        m = x2.shape[0]
        if type(m) is int and m == 0:
            return torch.empty(tuple(x.shape[:-1]) + (n,), dtype=x.dtype, device=x.device)
        if type(m) is not int or m > _MATVEC_MAX_ROWS:
            return F.linear(x, weight, bias)
        x_c = x2 if x2.is_contiguous() else x2.contiguous()
        y = torch.empty((m, n), dtype=x.dtype, device=x.device)
        batched_bias = False
        out_shape = None if is_2d else tuple(x.shape[:-1]) + (n,)

    w_c = weight if weight.is_contiguous() else weight.contiguous()
    bias_c = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())

    bn, bk, bk_tail, num_warps = select_matvec_tiles(m, n, k)
    rem = k % bk
    single_k = k <= bk and bk_tail == 0
    has_bias = bias_c is not None
    # Pass a read-only input tensor as dummy pointer when HAS_BIAS is False so
    # wrap_triton never sees None or an aliased output buffer.
    bias_arg = bias_c if bias_c is not None else x_c

    kern: Any = wrap_triton(_matvec_1d_kernel, traced=traced)
    with launch_device_context(x.device, traced=traced):
        kern[((n + bn - 1) // bn, b)](
            x_c,
            w_c,
            bias_arg,
            y,
            n,
            k,
            M_ROWS=m,
            BN=bn,
            BK=bk,
            BK_TAIL=bk_tail,
            EVEN_K=(rem == 0),
            EVEN_TAIL=(bk_tail > 0 and rem == bk_tail),
            EVEN_N=(n % bn == 0),
            HAS_BIAS=has_bias,
            BATCHED_BIAS=batched_bias,
            ALIGN8=(k % 8 == 0),
            SINGLE_K=single_k,
            num_warps=num_warps,
            num_stages=1 if single_k else 2,
        )
    return y if out_shape is None else y.reshape(out_shape)


@register_triton_op("vxpu_triton::bf16_matvec")
def _bf16_matvec_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _run_bf16_matvec(x, weight, bias, traced=True)


@variant(
    when="1D register-tiled Triton BF16/FP16 matvec for small-M 2D/3D decode (M <= 4) with F.linear/bmm fallback",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes 2D linear or 3D batched matvec on CUDA via small-M Triton kernel or F.linear/bmm."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.bf16_matvec(x, weight, bias))
    return _run_bf16_matvec(x, weight, bias, traced=False)
