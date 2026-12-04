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

"""Fused Triton CUDA GEMV variant (gpu_triton) of vxpu::int4_linear."""

import importlib
from typing import Any, cast

import torch

from .. import variant
from . import validate_int4_linear_args

INT4_GEMV_MAX_ROWS: int = 8

_triton: Any = None
_m1_kernel: Any = None
_tc_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel_mod: Any = importlib.import_module(f"{__package__}._triton_kernel")
    _m1_kernel = _kernel_mod.int4_gemv_m1_kernel
    _tc_kernel = _kernel_mod.int4_gemm_tc_kernel
except ImportError:
    _triton = None
    _m1_kernel = None
    _tc_kernel = None


def _applies(plan: Any, rows: int = 0, **_: Any) -> bool:
    """Returns True when Triton CUDA is available and row count fits decode GEMV."""
    return bool(
        plan["triton"]
        and rows <= INT4_GEMV_MAX_ROWS
        and _triton is not None
        and _m1_kernel is not None
        and torch.cuda.is_available()
    )


def _largest_pow2_divisor(n: int, cap: int) -> int:
    """Returns the largest power of two <= cap that divides n."""
    p = 1
    while p * 2 <= cap and n % (p * 2) == 0:
        p *= 2
    return p


def _select_m1_config(N: int, group_pack: int) -> tuple[int, int, int, int]:
    """Selects (BN, BK_PACK, num_warps, num_stages) tuned for NVIDIA L4 (58 SMs)."""
    if N > 16384:
        return 128, _largest_pow2_divisor(group_pack, 8), 8, 2
    if N >= 8192:
        return 32, _largest_pow2_divisor(group_pack, 16), 2, 2
    return 32, _largest_pow2_divisor(group_pack, 16), 4, 2


def _select_tc_config(N: int, group_pack: int) -> tuple[int, int, int]:
    """Selects (BN, BK_PACK, num_warps) for Tensor Core decode on NVIDIA L4."""
    if N > 16384:
        return 64, _largest_pow2_divisor(group_pack, 4), 4
    if N >= 8192:
        return 64, _largest_pow2_divisor(group_pack, 8), 4
    if N <= 1024:
        return 16, _largest_pow2_divisor(group_pack, 8), 2
    return 32, _largest_pow2_divisor(group_pack, 16), 4


def _launch_int4_linear(
    x2: torch.Tensor,
    qw_c: torch.Tensor,
    sc_c: torch.Tensor,
    qz_c: torch.Tensor,
    y: torch.Tensor,
    M: int,
    N: int,
    K: int,
    n_groups: int,
    group_pack: int,
    traced: bool = False,
) -> None:
    """Launches a row-count-invariant Triton kernel so M=1 and M>1 produce bit-identical results."""
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    m1_kernel: Any = wrap_triton(_m1_kernel) if traced else _m1_kernel
    tc_kernel: Any = wrap_triton(_tc_kernel) if traced else _tc_kernel
    # Use the same Tensor Core accumulation path for M=1 and M>1 on fp16/bf16 so
    # single-token decode and multi-token verification match bit-for-bit. Fall back
    # uniformly to the fp32 scalar GEMV kernel for odd group_pack (where BK < 16)
    # or fp32 inputs (where tl.dot defaults to TF32).
    use_tc = group_pack % 2 == 0 and x2.dtype in (torch.float16, torch.bfloat16)
    if not use_tc:
        block_n, bk_pack, num_warps, num_stages = _select_m1_config(N, group_pack)
        grid_m1 = ((N + block_n - 1) // block_n,)
        if M == 1:
            m1_kernel[grid_m1](
                x2,
                qw_c,
                sc_c,
                qz_c,
                y,
                N,
                n_groups,
                GROUP_PACK=group_pack,
                BK_PACK=bk_pack,
                BN=block_n,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return
        for m in range(M):
            m1_kernel[grid_m1](
                x2[m],
                qw_c,
                sc_c,
                qz_c,
                y[m],
                N,
                n_groups,
                GROUP_PACK=group_pack,
                BK_PACK=bk_pack,
                BN=block_n,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return

    block_n, bk_pack, num_warps = _select_tc_config(N, group_pack)
    block_m = 16
    grid_tc = ((N + block_n - 1) // block_n, (M + block_m - 1) // block_m)
    tc_kernel[grid_tc](
        x2,
        qw_c,
        sc_c,
        qz_c,
        y,
        M,
        N,
        K,
        n_groups,
        GROUP_PACK=group_pack,
        BK_PACK=bk_pack,
        BN=block_n,
        BM=block_m,
        num_warps=num_warps,
    )


def _run_int4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes packed INT4 linear eagerly or through wrap_triton."""
    if _m1_kernel is None or _tc_kernel is None:
        raise RuntimeError("Triton is not available")
    if not x.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {x.device}")

    K, N, n_groups, group_size = validate_int4_linear_args(x, qweight, scales, qzeros)

    is_2d = x.ndim == 2
    x2 = x if is_2d else x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.shape[0])
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))

    qw_c = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc_c = scales if scales.is_contiguous() else scales.contiguous()
    qz_c = qzeros if qzeros.is_contiguous() else qzeros.contiguous()
    group_pack = group_size >> 3

    if traced or x.device.index == torch.cuda.current_device():
        _launch_int4_linear(x2, qw_c, sc_c, qz_c, y, M, N, K, n_groups, group_pack, traced=traced)
    else:
        with torch.cuda.device(x.device):
            _launch_int4_linear(x2, qw_c, sc_c, qz_c, y, M, N, K, n_groups, group_pack, traced=False)
    return y if is_2d else y.reshape(tuple(x.shape[:-1]) + (N,))


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::int4_linear", mutates_args=())
    def _int4_linear_triton_op(
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor,
    ) -> torch.Tensor:
        return _run_int4_linear(x, qweight, scales, qzeros, traced=True)


@variant(
    when=f"fused Triton CUDA GEMV unpacking INT4 weights and zero points in registers for decode (M <= {INT4_GEMV_MAX_ROWS})",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes packed INT4 linear on CUDA by fusing 4-bit unpack, dequant, and accumulation in registers."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.int4_linear(x, qweight, scales, qzeros))
    return _run_int4_linear(x, qweight, scales, qzeros, traced=False)
