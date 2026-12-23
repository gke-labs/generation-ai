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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fp8_block_indexed_matvec."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    largest_pow2_divisor,
    launch_device_context,
    load_triton_kernel,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_fp8_block_indexed_matvec_args

_kernel: Any = load_triton_kernel(__package__, "fp8_block_indexed_matvec_kernel")
_base_applies = make_triton_applies(_kernel)


def _applies(plan: Any, **ctx: Any) -> bool:
    """Returns True when Triton CUDA is available on an SM >= 8.9 GPU with native FP8."""
    if not _base_applies(plan, **ctx):
        return False
    dev = getattr(plan, "device", None)
    idx = torch.device(dev).index if isinstance(dev, str) and dev.startswith("cuda") else None
    cap = torch.cuda.get_device_capability(idx) if idx is not None else torch.cuda.get_device_capability()
    return cap >= (8, 9)


def _select_tiles(K: int, block_k: int) -> tuple[int, int, int]:
    """Chooses (BN, BK, num_warps) for the Triton FP8 indexed matvec kernel."""
    bn = 8
    k_cap = min(128, next_pow2(K, minimum=16))
    bk = largest_pow2_divisor(block_k, k_cap)
    if bk < 16:
        bk = k_cap
    num_warps = 4 if bk >= 64 else 2
    return bn, bk, num_warps


def _run_fp8_block_indexed_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and runs fused FP8 block-indexed matvec eagerly or through wrap_triton."""
    require_cuda_triton(x, _kernel)
    E, N, K, sn, sk = validate_fp8_block_indexed_matvec_args(
        x, weight, weight_scale_inv, indices, block_n, block_k
    )
    M = x.shape[0]
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return y

    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    s_c = weight_scale_inv if weight_scale_inv.is_contiguous() else weight_scale_inv.contiguous()
    idx_c = indices if indices.is_contiguous() else indices.contiguous()

    bn, bk, num_warps = _select_tiles(K, block_k)
    kern: Any = wrap_triton(_kernel, traced=traced)
    with launch_device_context(x.device, traced=traced):
        kern[(((N + bn - 1) // bn) * M,)](
            x_c,
            w_c,
            s_c,
            idx_c,
            y,
            E,
            N,
            K,
            N * K,
            K,
            sn * sk,
            sk,
            block_n=block_n,
            block_k=block_k,
            BN=bn,
            BK=bk,
            UNIFORM_N_SCALE=(block_n % bn == 0),
            UNIFORM_K_SCALE=(block_k % bk == 0),
            num_warps=num_warps,
            num_stages=2,
        )
    return y


@register_triton_op("vxpu_triton::fp8_block_indexed_matvec")
def _fp8_block_indexed_matvec_triton_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    return _run_fp8_block_indexed_matvec(x, weight, weight_scale_inv, indices, block_n, block_k, traced=True)


@variant(
    when="fused Triton CUDA block-scaled FP8 indexed matvec for MoE decode (SM >= 8.9)",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes indexed block-scaled FP8 matvec on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.fp8_block_indexed_matvec(x, weight, weight_scale_inv, indices, int(block_n), int(block_k)),
        )
    return _run_fp8_block_indexed_matvec(x, weight, weight_scale_inv, indices, block_n, block_k, traced=False)
