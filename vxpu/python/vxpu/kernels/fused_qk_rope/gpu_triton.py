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


def _bsh_strides(t: torch.Tensor, unsqueeze_dim: int) -> tuple[int, int, int]:
    s0, s1, s2, _ = t.stride()
    return (s0, s2, s1) if unsqueeze_dim == 1 else (s0, s1, s2)


def _cos_strides(t: torch.Tensor) -> tuple[int, int]:
    if t.ndim == 2:
        return 0, t.stride(0)
    return (0 if t.shape[0] == 1 else t.stride(0)), t.stride(1)


def _launch(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    cos_in: torch.Tensor,
    sin_in: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    rows: int,
    s: int,
    hq: int,
    hk: int,
    d: int,
    r: int,
    unsqueeze_dim: int,
    interleaved: bool,
    tail: bool,
    *,
    traced: bool,
) -> None:
    """Launches the fused Q/K RoPE Triton kernel across all (row, head) pairs."""
    half_r = r // 2
    block_half = next_pow2(half_r, minimum=16)
    nope = d - r
    block_copy = min(1024, next_pow2(nope, minimum=16)) if nope > 0 else 16
    max_block = max(block_half * (2 if interleaved else 1), block_copy if nope > 0 else 0)
    num_warps = 1 if max_block <= 64 else (2 if max_block <= 256 else 4)

    strides = (
        *_bsh_strides(q_in, unsqueeze_dim),
        *_bsh_strides(k_in, unsqueeze_dim),
        *_cos_strides(cos_in),
        *_cos_strides(sin_in),
        *_bsh_strides(q_out, unsqueeze_dim),
        *_bsh_strides(k_out, unsqueeze_dim),
    )
    kern: Any = wrap_triton(_kernel, traced=traced)
    kern[(rows, hq + hk)](
        q_in, k_in, cos_in, sin_in, q_out, k_out,
        s, hq, *strides,
        HALF_R=half_r,
        BLOCK_HALF=block_half,
        ROPE_OFF=(nope if tail else 0),
        NOPE=nope,
        NOPE_OFF=(0 if tail else r),
        BLOCK_COPY=block_copy,
        INTERLEAVED=interleaved,
        num_warps=num_warps,
    )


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
    s = q_in.shape[2] if unsqueeze_dim == 1 else q_in.shape[1]
    rows = b * s
    if rows > 0:
        with launch_device_context(q.device, traced=traced):
            _launch(
                q_in, k_in, cos_in, sin_in, q_out, k_out,
                rows, s, hq, hk, d, r, unsqueeze_dim, interleaved, tail, traced=traced,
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
            op_ns.fused_qk_rope(q, k, cos, sin, int(unsqueeze_dim), bool(interleaved), bool(tail)),
        )
    return _run_fused_qk_rope(q, k, cos, sin, unsqueeze_dim, interleaved, tail, traced=False)
