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

"""Fused Triton CUDA FlashDecoding / split-KV variant (gpu_triton) of vxpu::gqa_attention."""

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
from . import validate_gqa_attention_args

GQA_ATTENTION_MAX_ROWS: int = 8
GQA_ATTENTION_MAX_HEAD_DIM: int = 256
_LOG2E: float = 1.0 / math.log(2.0)

_single_stage_kernel, _split_stage1_kernel, _split_reduce_kernel = load_triton_kernels(
    __package__,
    "gqa_decode_single_stage_kernel",
    "gqa_decode_split_kv_stage1_kernel",
    "gqa_decode_split_kv_reduce_kernel",
)


def _select_launch_config(
    bsz: int,
    hkv: int,
    group_size: int,
    seq_len: int,
    s_max: int,
) -> tuple[int, int, int, int, int]:
    """Selects (block_qm, block_n, num_splits, num_warps, num_stages) tuned for L4."""
    block_qm = min(64, next_pow2(group_size * seq_len, minimum=16))
    block_n = 32
    max_blocks = (s_max + block_n - 1) // block_n
    if s_max <= 64 or max_blocks <= 2:
        num_splits = 1
    else:
        bhkv = bsz * hkv
        # Target 32 CTAs (one wave on L4's 58 SMs with small L2-resident split buffers).
        target_splits = (32 + bhkv - 1) // bhkv
        num_splits = max(1, min(32, max_blocks, target_splits))
    num_warps = 4
    num_stages = 3
    return block_qm, block_n, num_splits, num_warps, num_stages


def _launch_gqa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    bsz: int,
    hq: int,
    hkv: int,
    seq_len: int,
    s_max: int,
    head_dim: int,
    *,
    traced: bool = False,
) -> None:
    """Launches single-stage or FlashDecoding split-KV Triton kernels into out."""
    if _single_stage_kernel is None or _split_stage1_kernel is None or _split_reduce_kernel is None:
        raise RuntimeError("Triton is not available")
    group_size = hq // hkv
    bd = next_pow2(head_dim, minimum=16)
    m_pad = next_pow2(seq_len)
    block_qm, block_n, num_splits, num_warps, num_stages = _select_launch_config(
        bsz, hkv, group_size, seq_len, s_max
    )
    qm_tiles = (group_size * seq_len + block_qm - 1) // block_qm
    scale_log2 = float(scale) * _LOG2E
    is_fp32 = q.dtype == torch.float32

    if num_splits == 1:
        k_single: Any = wrap_triton(_single_stage_kernel, traced=traced)
        k_single[(bsz * hkv, qm_tiles)](
            q,
            k_cache,
            v_cache,
            cache_position,
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale_log2,
            hkv,
            s_max,
            G=group_size,
            M=seq_len,
            M_PAD=m_pad,
            D=head_dim,
            BD=bd,
            BLOCK_QM=block_qm,
            BLOCK_N=block_n,
            IS_FP32=is_fp32,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return

    mid_o = torch.empty((bsz, hq, seq_len, num_splits, head_dim), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((bsz, hq, seq_len, num_splits), dtype=torch.float32, device=q.device)
    split_pad = next_pow2(num_splits)

    k_stage1: Any = wrap_triton(_split_stage1_kernel, traced=traced)
    k_stage1[(bsz * hkv, num_splits, qm_tiles)](
        q,
        k_cache,
        v_cache,
        cache_position,
        mid_o,
        mid_lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        scale_log2,
        hkv,
        s_max,
        NUM_SPLITS=num_splits,
        G=group_size,
        M=seq_len,
        M_PAD=m_pad,
        D=head_dim,
        BD=bd,
        BLOCK_QM=block_qm,
        BLOCK_N=block_n,
        IS_FP32=is_fp32,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    k_reduce: Any = wrap_triton(_split_reduce_kernel, traced=traced)
    k_reduce[(bsz * hq, seq_len)](
        mid_o,
        mid_lse,
        cache_position,
        out,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        hq,
        s_max,
        NUM_SPLITS=num_splits,
        SPLIT_PAD=split_pad,
        M=seq_len,
        M_PAD=m_pad,
        D=head_dim,
        BD=bd,
        BLOCK_N=block_n,
        num_warps=2,
    )


def _run_gqa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused GQA decode attention eagerly or via wrap_triton."""
    require_cuda_triton(q, _single_stage_kernel, _split_stage1_kernel, _split_reduce_kernel)

    bsz, hq, hkv, seq_len, s_max, head_dim = validate_gqa_attention_args(
        q, k_cache, v_cache, cache_position, scale
    )
    if head_dim > GQA_ATTENTION_MAX_HEAD_DIM:
        raise ValueError(
            f"gqa_attention gpu_triton supports head_dim <= {GQA_ATTENTION_MAX_HEAD_DIM}, got {head_dim}"
        )

    q_in = q if q.stride(-1) == 1 else q.contiguous()
    k_in = k_cache if k_cache.stride(-1) == 1 else k_cache.contiguous()
    v_in = v_cache if v_cache.stride(-1) == 1 else v_cache.contiguous()
    pos_in = cache_position if cache_position.is_contiguous() else cache_position.contiguous()

    out = torch.empty((bsz, hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    if seq_len == 0:
        return out

    with launch_device_context(q.device, traced=traced):
        _launch_gqa_attention(
            q_in,
            k_in,
            v_in,
            pos_in,
            out,
            scale,
            bsz,
            hq,
            hkv,
            seq_len,
            s_max,
            head_dim,
            traced=traced,
        )
    return out


@register_triton_op("vxpu_triton::gqa_attention")
def _gqa_attention_triton_op(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return _run_gqa_attention(q, k_cache, v_cache, cache_position, scale, traced=True)


@variant(
    when=(
        "fused Triton CUDA FlashDecoding split-KV GQA decode attention over static KV caches "
        f"(M <= {GQA_ATTENTION_MAX_ROWS})"
    ),
    applies=make_triton_applies(
        _single_stage_kernel,
        _split_stage1_kernel,
        _split_reduce_kernel,
        max_rows=GQA_ATTENTION_MAX_ROWS,
        max_head_dim=GQA_ATTENTION_MAX_HEAD_DIM,
    ),
)
def gpu_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused GQA decode attention on CUDA without expanding KV heads or materializing masks."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.gqa_attention(q, k_cache, v_cache, cache_position, scale))
    return _run_gqa_attention(q, k_cache, v_cache, cache_position, scale, traced=False)
