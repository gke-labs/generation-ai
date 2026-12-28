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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::csa2_attention."""

import math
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
from . import validate_csa2_attention_args

CSA2_ATTENTION_MAX_HEAD_DIM: int = 256
_LOG2E: float = 1.0 / math.log(2.0)
_kernel: Any = load_triton_kernel(__package__, "csa2_attention_kernel")


def _run_csa2_attention(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float, *, traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused CSA2 attention eagerly or via wrap_triton."""
    require_cuda_triton(q, _kernel)
    bsz, seq_len, num_heads, t_len, head_dim = validate_csa2_attention_args(q, rows, valid, attn_sink, scale)
    if head_dim > CSA2_ATTENTION_MAX_HEAD_DIM:
        raise ValueError(f"csa2_attention gpu_triton supports head_dim <= {CSA2_ATTENTION_MAX_HEAD_DIM}, got {head_dim}")
    if bsz == 0 or seq_len == 0:
        return q.new_empty(q.shape)
    if t_len == 0:
        return torch.zeros_like(q)

    q_in = q if q.stride(-1) == 1 else q.contiguous()
    r_in = rows if rows.stride(-1) == 1 else rows.contiguous()
    if r_in.dtype != q_in.dtype:
        q_in, r_in = q_in.float(), r_in.float()

    out = torch.empty((bsz, seq_len, num_heads, head_dim), dtype=q.dtype, device=q.device)
    is_fp32 = q_in.dtype == torch.float32
    bd = next_pow2(head_dim, minimum=16)
    block_h = min(32, next_pow2(num_heads, minimum=16))
    block_t = min(32 if is_fp32 or bd > 128 else 64, next_pow2(t_len, minimum=16))
    h_tiles = (num_heads + block_h - 1) // block_h

    kern: Any = wrap_triton(_kernel, traced=traced)
    with launch_device_context(q.device, traced=traced):
        kern[(bsz * seq_len, h_tiles)](
            q_in, r_in, valid, attn_sink, out,
            q_in.stride(0), q_in.stride(1), q_in.stride(2),
            r_in.stride(0), r_in.stride(1), r_in.stride(2),
            valid.stride(0), valid.stride(1), valid.stride(2),
            attn_sink.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            float(scale) * _LOG2E, seq_len, num_heads, t_len,
            D=head_dim, BD=bd, BLOCK_H=block_h, BLOCK_T=block_t, IS_FP32=is_fp32,
            num_warps=4, num_stages=1 if (is_fp32 and bd > 128) else 2,
        )
    return out


@register_triton_op("vxpu_triton::csa2_attention")
def _csa2_attention_triton_op(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float,
) -> torch.Tensor:
    return _run_csa2_attention(q, rows, valid, attn_sink, scale, traced=True)


@variant(
    when="fused Triton CUDA online-softmax CSA2 attention with per-head attention sink",
    applies=make_triton_applies(_kernel, max_head_dim=CSA2_ATTENTION_MAX_HEAD_DIM),
)
def gpu_triton(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float, *, tk: Any = None,
) -> torch.Tensor:
    """Computes fused sink-augmented CSA2 attention on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.csa2_attention(q, rows, valid, attn_sink, float(scale)))
    return _run_csa2_attention(q, rows, valid, attn_sink, scale, traced=False)
