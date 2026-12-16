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

"""Fused Triton CUDA grouped INT4 MoE SwiGLU variant (gpu_triton) of vxpu::int4_moe_swiglu."""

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
from . import validate_int4_moe_swiglu_args

INT4_MOE_SWIGLU_MAX_ROWS: int = 8

_swiglu_kernel: Any = load_triton_kernel(__package__, "int4_moe_swiglu_kernel")


def launch_int4_moe_swiglu(
    x2: torch.Tensor,
    ids_flat: torch.Tensor,
    gate_qw: torch.Tensor,
    gate_sc: torch.Tensor,
    gate_qz: torch.Tensor,
    up_qw: torch.Tensor,
    up_sc: torch.Tensor,
    up_qz: torch.Tensor,
    h: torch.Tensor,
    M: int,
    E: int,
    K: int,
    I: int,
    top_k: int,
    n_groups_k: int,
    group_pack_k: int,
    *,
    traced: bool = False,
) -> None:
    """Launches the fused gate+up+SwiGLU Triton kernel into output buffer h [M * top_k, I]."""
    if _swiglu_kernel is None:
        raise RuntimeError("Triton is not available")
    kernel: Any = wrap_triton(_swiglu_kernel, traced=traced)
    pairs = M * top_k
    bn = 32
    bk_pack_k = largest_pow2_divisor(group_pack_k, 16)
    # Keep num_warps independent of M so warp-level tl.sum reduction order matches
    # bit-for-bit between single-token decode (M=1) and multi-token verify (M>1).
    num_warps = 2
    kernel[((I + bn - 1) // bn, pairs)](
        x2,
        ids_flat,
        gate_qw,
        gate_sc,
        gate_qz,
        up_qw,
        up_sc,
        up_qz,
        h,
        E,
        I,
        K,
        n_groups_k,
        top_k,
        GROUP_PACK=group_pack_k,
        BK_PACK=bk_pack_k,
        BN=bn,
        num_warps=num_warps,
        num_stages=2,
    )


def _run_int4_moe_swiglu(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused grouped INT4 MoE SwiGLU eagerly or through wrap_triton."""
    require_cuda_triton(x, _swiglu_kernel)

    E, K, I, top_k, n_groups_k, group_size_k = validate_int4_moe_swiglu_args(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
    )

    out_shape = tuple(topk_ids.shape) + (I,)
    x2 = x if x.ndim == 2 else x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = int(x2.shape[0])
    h = torch.empty((M * top_k, I), dtype=x.dtype, device=x.device)
    if M == 0:
        return h.reshape(out_shape)

    ids_flat = topk_ids.reshape(-1)
    if not ids_flat.is_contiguous():
        ids_flat = ids_flat.contiguous()

    gate_qw = gate_qweight if gate_qweight.is_contiguous() else gate_qweight.contiguous()
    gate_sc = gate_scales if gate_scales.is_contiguous() else gate_scales.contiguous()
    gate_qz = gate_qzeros if gate_qzeros.is_contiguous() else gate_qzeros.contiguous()
    up_qw = up_qweight if up_qweight.is_contiguous() else up_qweight.contiguous()
    up_sc = up_scales if up_scales.is_contiguous() else up_scales.contiguous()
    up_qz = up_qzeros if up_qzeros.is_contiguous() else up_qzeros.contiguous()

    group_pack_k = group_size_k >> 3

    with launch_device_context(x.device, traced=traced):
        launch_int4_moe_swiglu(
            x2,
            ids_flat,
            gate_qw,
            gate_sc,
            gate_qz,
            up_qw,
            up_sc,
            up_qz,
            h,
            M,
            E,
            K,
            I,
            top_k,
            n_groups_k,
            group_pack_k,
            traced=traced,
        )
    return h.reshape(out_shape)


@register_triton_op("vxpu_triton::int4_moe_swiglu")
def _int4_moe_swiglu_triton_op(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
) -> torch.Tensor:
    return _run_int4_moe_swiglu(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        traced=True,
    )


@variant(
    when=(
        "fused Triton CUDA grouped INT4 MoE gate+up+SwiGLU unpacking weights in registers "
        f"for decode (M <= {INT4_MOE_SWIGLU_MAX_ROWS})"
    ),
    applies=make_triton_applies(_swiglu_kernel, max_rows=INT4_MOE_SWIGLU_MAX_ROWS),
)
def gpu_triton(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_qweight: torch.Tensor,
    gate_scales: torch.Tensor,
    gate_qzeros: torch.Tensor,
    up_qweight: torch.Tensor,
    up_scales: torch.Tensor,
    up_qzeros: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused grouped INT4 MoE gate+up+SwiGLU on CUDA without materializing unpacked weights."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.int4_moe_swiglu(
                x,
                topk_ids,
                gate_qweight,
                gate_scales,
                gate_qzeros,
                up_qweight,
                up_scales,
                up_qzeros,
            ),
        )
    return _run_int4_moe_swiglu(
        x,
        topk_ids,
        gate_qweight,
        gate_scales,
        gate_qzeros,
        up_qweight,
        up_scales,
        up_qzeros,
        traced=False,
    )
