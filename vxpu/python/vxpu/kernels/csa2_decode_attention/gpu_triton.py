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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::csa2_decode_attention."""

import math
from typing import Any, cast

import torch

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
from . import validate_csa2_decode_attention_args

CSA2_DECODE_ATTENTION_MAX_HEAD_DIM: int = 256
_LOG2E: float = 1.0 / math.log(2.0)

_kernel, _verify_kernel = load_triton_kernels(
    __package__, "csa2_decode_attention_kernel", "csa2_verify_attention_kernel"
)
_base_applies = make_triton_applies(_kernel, _verify_kernel, max_head_dim=CSA2_DECODE_ATTENTION_MAX_HEAD_DIM)


def _applies(plan: Any, head_dim: int = 0, **kwargs: Any) -> bool:
    return bool(head_dim % 2 == 0 and _base_applies(plan, head_dim=head_dim, **kwargs))


def _run_csa2_decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused CSA2 decode or verify attention in one Triton launch."""
    require_cuda_triton(q, _kernel, _verify_kernel)
    bsz, seq_len, num_heads, head_dim, d_rope, max_cache_len = validate_csa2_decode_attention_args(
        q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
    )
    if head_dim > CSA2_DECODE_ATTENTION_MAX_HEAD_DIM:
        raise ValueError(
            f"csa2_decode_attention gpu_triton supports head_dim <= {CSA2_DECODE_ATTENTION_MAX_HEAD_DIM}, "
            f"got {head_dim}"
        )
    if head_dim % 2 != 0:
        raise ValueError(f"csa2_decode_attention gpu_triton requires even head_dim, got {head_dim}")

    q_in = q if q.stride(-1) == 1 else q.contiguous()
    k_in = k if k.stride(-1) == 1 else k.contiguous()
    kw_in = kv_norm_weight if kv_norm_weight.stride(0) == 1 else kv_norm_weight.contiguous()
    cos_in = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin_in = sin if sin.stride(-1) == 1 else sin.contiguous()
    pos_1d = cache_pos.reshape(-1)
    pos_in = pos_1d if pos_1d.is_contiguous() else pos_1d.contiguous()
    sink_in = attn_sink if attn_sink.is_contiguous() else attn_sink.contiguous()

    out = torch.empty((bsz, seq_len, num_heads, head_dim), dtype=q.dtype, device=q.device)
    is_fp32 = q_in.dtype == torch.float32 or kv_cache.dtype != q_in.dtype
    bd = next_pow2(head_dim, minimum=16)
    block_h = min(32, next_pow2(num_heads, minimum=16))
    if is_fp32 or bd > 128:
        max_block_t = 32
    elif block_h <= 16:
        max_block_t = 128
    else:
        max_block_t = 64
    block_t = min(max_block_t, next_pow2(max(int(window_size) - 1, 1), minimum=16))
    num_stages = 1 if (block_t >= 128 or (is_fp32 and bd > 128)) else 2
    h_tiles = (num_heads + block_h - 1) // block_h

    if cos_in.ndim == 3:
        sc_b = 0 if cos_in.shape[0] == 1 else cos_in.stride(0)
        ss_b = 0 if sin_in.shape[0] == 1 else sin_in.stride(0)
        sc_t = cos_in.stride(1)
        ss_t = sin_in.stride(1)
        cos_table_len = cos_in.shape[1]
    elif cos_in.ndim == 2:
        sc_b = 0
        ss_b = 0
        sc_t = cos_in.stride(0)
        ss_t = sin_in.stride(0)
        cos_table_len = cos_in.shape[0]
    else:
        sc_b = 0
        ss_b = 0
        sc_t = 0
        ss_t = 0
        cos_table_len = 1
    nope_pairs = (head_dim - d_rope) // 2
    half_rope = d_rope // 2

    with launch_device_context(q.device, traced=traced):
        if type(seq_len) is int and seq_len == 1:
            kern: Any = wrap_triton(_kernel, traced=traced)
            kern[(bsz, h_tiles)](
                q_in,
                k_in,
                kw_in,
                cos_in,
                sin_in,
                kv_cache,
                pos_in,
                sink_in,
                out,
                q_in.stride(0),
                q_in.stride(2),
                k_in.stride(0),
                sc_b,
                sc_t,
                ss_b,
                ss_t,
                kv_cache.stride(0),
                kv_cache.stride(1),
                kv_cache.stride(2),
                sink_in.stride(0),
                out.stride(0),
                out.stride(2),
                float(scale) * _LOG2E,
                float(eps),
                num_heads,
                max_cache_len,
                cos_table_len,
                int(window_size),
                D=head_dim,
                BD=bd,
                HALF_BD=bd // 2,
                NOPE_PAIRS=nope_pairs,
                HALF_ROPE=half_rope,
                BLOCK_H=block_h,
                BLOCK_T=block_t,
                IS_FP32=is_fp32,
                num_warps=4,
                num_stages=num_stages,
            )
        else:
            kern_v: Any = wrap_triton(_verify_kernel, traced=traced)
            kern_v[(bsz, seq_len, h_tiles)](
                q_in,
                k_in,
                kw_in,
                cos_in,
                sin_in,
                kv_cache,
                pos_in,
                sink_in,
                out,
                q_in.stride(0),
                q_in.stride(1),
                q_in.stride(2),
                k_in.stride(0),
                k_in.stride(1),
                sc_b,
                sc_t,
                ss_b,
                ss_t,
                kv_cache.stride(0),
                kv_cache.stride(1),
                kv_cache.stride(2),
                sink_in.stride(0),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                float(scale) * _LOG2E,
                float(eps),
                seq_len,
                num_heads,
                max_cache_len,
                cos_table_len,
                int(window_size),
                D=head_dim,
                BD=bd,
                HALF_BD=bd // 2,
                NOPE_PAIRS=nope_pairs,
                HALF_ROPE=half_rope,
                BLOCK_H=block_h,
                BLOCK_T=block_t,
                IS_FP32=is_fp32,
                num_warps=4,
                num_stages=num_stages,
            )
    return out


@register_triton_op("vxpu_triton::csa2_decode_attention", mutates_args=("kv_cache",))
def _csa2_decode_attention_triton_op(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _run_csa2_decode_attention(
        q,
        k,
        kv_norm_weight,
        cos,
        sin,
        kv_cache,
        cache_pos,
        attn_sink,
        scale,
        window_size,
        eps,
        traced=True,
    )


@variant(
    when="single-launch Triton CUDA fused CSA2 sliding-window decode attention with K RMSNorm, KV update, and RoPE",
    applies=_applies,
)
def gpu_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused CSA2 sliding-window decode attention on CUDA in one Triton launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            torch.Tensor,
            op_ns.csa2_decode_attention(
                q,
                k,
                kv_norm_weight,
                cos,
                sin,
                kv_cache,
                cache_pos,
                attn_sink,
                float(scale),
                int(window_size),
                float(eps),
            ),
        )
    return _run_csa2_decode_attention(
        q,
        k,
        kv_norm_weight,
        cos,
        sin,
        kv_cache,
        cache_pos,
        attn_sink,
        scale,
        window_size,
        eps,
        traced=False,
    )
