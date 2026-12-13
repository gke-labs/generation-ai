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

"""Fused Triton CUDA FlashDecoding / prefill variant (gpu_triton) of vxpu::paged_gqa_attention."""

import importlib
import math
from typing import Any, cast

import torch

from .. import variant
from .._paged_kv import next_pow2
from . import validate_paged_gqa_attention_args

PAGED_GQA_DECODE_MAX_SEQ: int = 8
PAGED_GQA_MAX_HEAD_DIM: int = 256
_LOG2E: float = 1.0 / math.log(2.0)

_triton: Any = None
_decode_stage1_kernel: Any = None
_split_reduce_kernel: Any = None
_prefill_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel_mod: Any = importlib.import_module(f"{__package__}._triton_kernel")
    _decode_stage1_kernel = _kernel_mod.paged_gqa_decode_stage1_kernel
    _split_reduce_kernel = _kernel_mod.paged_gqa_split_kv_reduce_kernel
    _prefill_kernel = _kernel_mod.paged_gqa_prefill_kernel
except ImportError:
    _triton = None
    _decode_stage1_kernel = None
    _split_reduce_kernel = None
    _prefill_kernel = None


def _applies(plan: Any, head_dim: int = 0, **_: Any) -> bool:
    """Returns True when Triton CUDA is available and head_dim fits paged_gqa_attention."""
    return bool(
        plan["triton"]
        and head_dim <= PAGED_GQA_MAX_HEAD_DIM
        and _triton is not None
        and _decode_stage1_kernel is not None
        and _split_reduce_kernel is not None
        and _prefill_kernel is not None
        and torch.cuda.is_available()
    )


def _select_block_n(page_size: int) -> tuple[int, bool]:
    """Returns (block_n, page_aligned) for page_size."""
    if page_size % 32 == 0:
        return 32, True
    if page_size % 16 == 0:
        return 16, True
    return 16, False


def _select_decode_config(
    bsz: int,
    hkv: int,
    group_size: int,
    seq_len: int,
    s_cap: int,
    page_size: int,
) -> tuple[int, int, bool, int, int, int]:
    """Selects (block_qm, block_n, page_aligned, num_splits, num_warps, num_stages)."""
    block_qm = min(64, max(16, next_pow2(group_size * seq_len)))
    block_n, page_aligned = _select_block_n(page_size)
    max_blocks = (s_cap + block_n - 1) // block_n
    if s_cap <= 64 or max_blocks <= 2:
        num_splits = 1
    else:
        bhkv = bsz * hkv
        target_splits = (32 + bhkv - 1) // bhkv
        num_splits = max(1, min(32, max_blocks, target_splits))
    return block_qm, block_n, page_aligned, num_splits, 4, 3


def _launch_prefill(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    out: torch.Tensor,
    scale_log2: float,
    bsz: int,
    hq: int,
    group_size: int,
    seq_len: int,
    page_size: int,
    s_cap: int,
    head_dim: int,
    bd: int,
    *,
    traced: bool,
) -> None:
    """Launches the tiled causal paged FlashAttention kernel for prefill."""
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    block_m = 32
    block_n, page_aligned = _select_block_n(page_size)
    k_prefill: Any = wrap_triton(_prefill_kernel) if traced else _prefill_kernel
    m_tiles = (seq_len + block_m - 1) // block_m
    k_prefill[(m_tiles, bsz * hq)](
        q,
        k_pool,
        v_pool,
        block_table,
        cache_position,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        block_table.stride(0),
        block_table.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        scale_log2,
        hq,
        seq_len,
        s_cap,
        PAGE_SIZE=page_size,
        PAGE_ALIGNED=page_aligned,
        G=group_size,
        D=head_dim,
        BD=bd,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        IS_FP32=q.dtype == torch.float32,
        num_warps=4,
        num_stages=2,
    )


def _launch_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    out: torch.Tensor,
    scale_log2: float,
    bsz: int,
    hq: int,
    hkv: int,
    group_size: int,
    seq_len: int,
    page_size: int,
    s_cap: int,
    head_dim: int,
    bd: int,
    *,
    traced: bool,
) -> None:
    """Launches FlashDecoding stage 1 (and split-KV reduction when num_splits > 1)."""
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    m_pad = next_pow2(seq_len)
    block_qm, block_n, page_aligned, num_splits, num_warps, num_stages = _select_decode_config(
        bsz, hkv, group_size, seq_len, s_cap, page_size
    )
    qm_tiles = (group_size * seq_len + block_qm - 1) // block_qm

    if num_splits == 1:
        stage1_o = out
        stage1_lse = torch.empty((1,), dtype=torch.float32, device=q.device)
        sm_sp, sl_b, sl_h, sl_m = 0, 0, 0, 0
    else:
        stage1_o = torch.empty((bsz, hq, seq_len, num_splits, head_dim), dtype=torch.float32, device=q.device)
        stage1_lse = torch.empty((bsz, hq, seq_len, num_splits), dtype=torch.float32, device=q.device)
        sm_sp = stage1_o.stride(3)
        sl_b, sl_h, sl_m = stage1_lse.stride(0), stage1_lse.stride(1), stage1_lse.stride(2)

    k_stage1: Any = wrap_triton(_decode_stage1_kernel) if traced else _decode_stage1_kernel
    k_stage1[(bsz * hkv, num_splits, qm_tiles)](
        q,
        k_pool,
        v_pool,
        block_table,
        cache_position,
        stage1_o,
        stage1_lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        block_table.stride(0),
        block_table.stride(1),
        stage1_o.stride(0),
        stage1_o.stride(1),
        stage1_o.stride(2),
        sm_sp,
        sl_b,
        sl_h,
        sl_m,
        scale_log2,
        hkv,
        s_cap,
        PAGE_SIZE=page_size,
        PAGE_ALIGNED=page_aligned,
        NUM_SPLITS=num_splits,
        G=group_size,
        M=seq_len,
        M_PAD=m_pad,
        D=head_dim,
        BD=bd,
        BLOCK_QM=block_qm,
        BLOCK_N=block_n,
        IS_FP32=q.dtype == torch.float32,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    if num_splits == 1:
        return

    k_reduce: Any = wrap_triton(_split_reduce_kernel) if traced else _split_reduce_kernel
    k_reduce[(bsz * hq, seq_len)](
        stage1_o,
        stage1_lse,
        cache_position,
        out,
        stage1_o.stride(0),
        stage1_o.stride(1),
        stage1_o.stride(2),
        sm_sp,
        sl_b,
        sl_h,
        sl_m,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        hq,
        s_cap,
        NUM_SPLITS=num_splits,
        SPLIT_PAD=next_pow2(num_splits),
        M=seq_len,
        M_PAD=m_pad,
        D=head_dim,
        BD=bd,
        BLOCK_N=block_n,
        num_warps=2,
    )


def _launch_paged_gqa_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    bsz: int,
    hq: int,
    hkv: int,
    seq_len: int,
    page_size: int,
    s_cap: int,
    head_dim: int,
    *,
    traced: bool = False,
) -> None:
    """Dispatches paged prefill or FlashDecoding decode/verify Triton kernels into out."""
    if _decode_stage1_kernel is None or _split_reduce_kernel is None or _prefill_kernel is None:
        raise RuntimeError("Triton is not available")
    group_size = hq // hkv
    bd = max(16, next_pow2(head_dim))
    scale_log2 = float(scale) * _LOG2E
    if seq_len > PAGED_GQA_DECODE_MAX_SEQ:
        _launch_prefill(
            q, k_pool, v_pool, block_table, cache_position, out, scale_log2,
            bsz, hq, group_size, seq_len, page_size, s_cap, head_dim, bd, traced=traced,
        )
    else:
        _launch_decode(
            q, k_pool, v_pool, block_table, cache_position, out, scale_log2,
            bsz, hq, hkv, group_size, seq_len, page_size, s_cap, head_dim, bd, traced=traced,
        )


def _run_paged_gqa_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
    *,
    traced: bool = False,
) -> torch.Tensor:
    """Validates inputs and executes fused paged GQA attention eagerly or via wrap_triton."""
    if _decode_stage1_kernel is None:
        raise RuntimeError("Triton is not available")
    if not q.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {q.device}")

    bsz, hq, hkv, seq_len, _num_pages, page_size, max_blocks, head_dim = validate_paged_gqa_attention_args(
        q, k_pool, v_pool, block_table, cache_position, scale
    )
    if head_dim > PAGED_GQA_MAX_HEAD_DIM:
        raise ValueError(
            f"paged_gqa_attention gpu_triton supports head_dim <= {PAGED_GQA_MAX_HEAD_DIM}, got {head_dim}"
        )

    q_in = q if q.stride(-1) == 1 else q.contiguous()
    k_in = k_pool if k_pool.stride(-1) == 1 else k_pool.contiguous()
    v_in = v_pool if v_pool.stride(-1) == 1 else v_pool.contiguous()
    pos_in = cache_position if cache_position.is_contiguous() else cache_position.contiguous()

    out = torch.empty((bsz, hq, seq_len, head_dim), dtype=q.dtype, device=q.device)
    if seq_len == 0:
        return out

    s_cap = max_blocks * page_size
    if traced or q.device.index == torch.cuda.current_device():
        _launch_paged_gqa_attention(
            q_in, k_in, v_in, block_table, pos_in, out, scale, bsz, hq, hkv, seq_len, page_size, s_cap, head_dim, traced=traced
        )
    else:
        with torch.cuda.device(q.device):
            _launch_paged_gqa_attention(
                q_in, k_in, v_in, block_table, pos_in, out, scale, bsz, hq, hkv, seq_len, page_size, s_cap, head_dim, traced=False
            )
    return out


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::paged_gqa_attention", mutates_args=())
    def _paged_gqa_attention_triton_op(
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
        cache_position: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        return _run_paged_gqa_attention(q, k_pool, v_pool, block_table, cache_position, scale, traced=True)


@variant(
    when="fused Triton CUDA paged FlashDecoding split-KV (M <= 8) and tiled prefill (M > 8) GQA attention",
    applies=_applies,
)
def gpu_triton(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Computes fused paged causal GQA attention on CUDA without scanning unused pool pages."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(torch.Tensor, op_ns.paged_gqa_attention(q, k_pool, v_pool, block_table, cache_position, scale))
    return _run_paged_gqa_attention(q, k_pool, v_pool, block_table, cache_position, scale, traced=False)
