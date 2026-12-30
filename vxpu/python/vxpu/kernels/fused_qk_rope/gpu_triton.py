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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fused_qk_rope."""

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
from . import validate_fused_qk_rope_args

FUSED_QK_ROPE_MAX_DIM: int = 4096

_kernel: Any = load_triton_kernel(__package__, "fused_qk_rope_kernel")
_base_applies = make_triton_applies(_kernel)


def _applies(plan: Any, rope_dim: int = 0, **kwargs: Any) -> bool:
    return bool(rope_dim <= FUSED_QK_ROPE_MAX_DIM and _base_applies(plan, **kwargs))


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _cos_strides(t: torch.Tensor) -> tuple[int, int]:
    if t.ndim == 2:
        return 0, t.stride(0)
    sb = 0 if t.shape[0] == 1 else t.stride(0)
    return sb, t.stride(1)


def _run_fused_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
    interleaved: bool,
    tail: bool,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused Q/K RoPE eagerly or via wrap_triton."""
    require_cuda_triton(q, _kernel)
    hq, hk, d, r = validate_fused_qk_rope_args(q, k, cos, sin, unsqueeze_dim, interleaved, tail)
    if r > FUSED_QK_ROPE_MAX_DIM:
        raise ValueError(
            f"fused_qk_rope gpu_triton supports rotary dim <= {FUSED_QK_ROPE_MAX_DIM}, got {r}"
        )

    q_in = _ensure_last_dim_contiguous(q)
    k_in = _ensure_last_dim_contiguous(k)
    cos_in = _ensure_last_dim_contiguous(cos)
    sin_in = _ensure_last_dim_contiguous(sin)

    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)

    b = q_in.shape[0]
    if unsqueeze_dim == 1:
        s = q_in.shape[2]
        q_sb, q_sh, q_ss, _ = q_in.stride()
        k_sb, k_sh, k_ss, _ = k_in.stride()
        qo_sb, qo_sh, qo_ss, _ = q_out.stride()
        ko_sb, ko_sh, ko_ss, _ = k_out.stride()
    else:
        s = q_in.shape[1]
        q_sb, q_ss, q_sh, _ = q_in.stride()
        k_sb, k_ss, k_sh, _ = k_in.stride()
        qo_sb, qo_ss, qo_sh, _ = q_out.stride()
        ko_sb, ko_ss, ko_sh, _ = k_out.stride()

    cs_sb, cs_ss = _cos_strides(cos_in)
    sn_sb, sn_ss = _cos_strides(sin_in)

    rows = b * s
    if rows > 0:
        half_r = r // 2
        block_half = next_pow2(half_r, minimum=16)
        nope = d - r
        rope_off = nope if tail else 0
        nope_off = 0 if tail else r
        block_copy = min(1024, next_pow2(nope, minimum=16)) if nope > 0 else 16
        max_block = max(block_half * (2 if interleaved else 1), block_copy if nope > 0 else 0)
        if max_block <= 64:
            num_warps = 1
        elif max_block <= 256:
            num_warps = 2
        else:
            num_warps = 4

        kern: Any = wrap_triton(_kernel, traced=traced)
        with launch_device_context(q.device, traced=traced):
            kern[(rows, hq + hk)](
                q_in,
                k_in,
                cos_in,
                sin_in,
                q_out,
                k_out,
                s,
                hq,
                q_sb,
                q_ss,
                q_sh,
                k_sb,
                k_ss,
                k_sh,
                cs_sb,
                cs_ss,
                sn_sb,
                sn_ss,
                qo_sb,
                qo_ss,
                qo_sh,
                ko_sb,
                ko_ss,
                ko_sh,
                HALF_R=half_r,
                BLOCK_HALF=block_half,
                ROPE_OFF=rope_off,
                NOPE=nope,
                NOPE_OFF=nope_off,
                BLOCK_COPY=block_copy,
                INTERLEAVED=interleaved,
                num_warps=num_warps,
            )
    return q_out, k_out


@register_triton_op("vxpu_triton::fused_qk_rope")
def _fused_qk_rope_triton_op(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_fused_qk_rope(q, k, cos, sin, unsqueeze_dim, interleaved, tail, traced=True)


@variant(
    when="fused Triton CUDA rotary position embedding for Q and K in one launch",
    applies=_applies,
)
def gpu_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused Q and K rotary position embeddings on CUDA in one Triton launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.fused_qk_rope(
                q, k, cos, sin, int(unsqueeze_dim), bool(interleaved), bool(tail)
            ),
        )
    return _run_fused_qk_rope(q, k, cos, sin, unsqueeze_dim, interleaved, tail, traced=False)
