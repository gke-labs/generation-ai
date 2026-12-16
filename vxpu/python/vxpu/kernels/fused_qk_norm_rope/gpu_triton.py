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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fused_qk_norm_rope."""

from typing import Any, cast

import torch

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
from . import validate_fused_qk_norm_rope_args

_kernel: Any = load_triton_kernel(__package__, "fused_qk_norm_rope_kernel")


def _launch(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    qw_c: torch.Tensor,
    kw_c: torch.Tensor,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    rows: int,
    s: int,
    hq: int,
    hkv: int,
    d: int,
    cos_broadcast: bool,
    eps: float,
    *,
    traced: bool,
) -> None:
    """Launches the fused QK-Norm+RoPE Triton kernel across all (row, head) pairs."""
    kern: Any = wrap_triton(_kernel, traced=traced)
    half_d = d // 2
    block_half = next_pow2(half_d, minimum=16)
    num_warps = 2 if block_half <= 128 else 4
    kern[(rows, hq + hkv)](
        q_c,
        k_c,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        q_out,
        k_out,
        s,
        hq,
        hkv,
        float(eps),
        D=d,
        HALF_D=half_d,
        BLOCK_HALF=block_half,
        COS_BROADCAST=cos_broadcast,
        num_warps=num_warps,
    )


def _run_fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused QK-Norm+RoPE eagerly or through wrap_triton."""
    require_cuda_triton(q, _kernel)

    hq, hkv, d = validate_fused_qk_norm_rope_args(q, k, q_weight, k_weight, cos, sin, eps)
    b, s = q.shape[0], q.shape[1]
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    qw_c = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
    kw_c = k_weight if k_weight.is_contiguous() else k_weight.contiguous()
    cos_c = cos if cos.is_contiguous() else cos.contiguous()
    sin_c = sin if sin.is_contiguous() else sin.contiguous()

    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    rows = b * s
    cos_broadcast = cos.ndim == 2 or cos.shape[0] == 1
    if rows > 0:
        with launch_device_context(q.device, traced=traced):
            _launch(
                q_c, k_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out,
                rows, s, hq, hkv, d, cos_broadcast, eps, traced=traced,
            )
    return q_out, k_out


@register_triton_op("vxpu_triton::fused_qk_norm_rope")
def _fused_qk_norm_rope_triton_op(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps, traced=True)


@variant(
    when="fused Triton CUDA per-head QK RMSNorm and rotate-half RoPE in one launch",
    applies=make_triton_applies(_kernel),
)
def gpu_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused per-head QK RMSNorm and rotate-half RoPE on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, float(eps)),
        )
    return _run_fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps, traced=False)
