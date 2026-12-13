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

"""Triton JIT kernels for paged causal GQA attention (FlashDecoding decode/verify and prefill)."""

import triton
import triton.language as tl


@triton.jit
def paged_gqa_decode_stage1_kernel(
    q_ptr,
    k_pool_ptr,
    v_pool_ptr,
    bt_ptr,
    pos_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    sq_b,
    sq_h,
    sq_m,
    skp_p,
    skp_h,
    skp_s,
    svp_p,
    svp_h,
    svp_s,
    sbt_b,
    sbt_k,
    sm_b,
    sm_h,
    sm_m,
    sm_sp,
    sl_b,
    sl_h,
    sl_m,
    scale_log2,
    Hkv,
    S_cap,
    PAGE_SIZE: tl.constexpr,
    PAGE_ALIGNED: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_QM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Stage 1 of paged FlashDecoding GQA attention (writes out directly when NUM_SPLITS == 1)."""
    pid_bhkv = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)
    pid_qm = tl.program_id(2).to(tl.int64)

    if M == 1:
        max_pos = tl.load(pos_ptr).to(tl.int64)
    else:
        m_pad = tl.arange(0, M_PAD)
        pos_all = tl.load(pos_ptr + m_pad, mask=m_pad < M, other=-1).to(tl.int64)
        max_pos = tl.max(pos_all, axis=0)
    kv_len = tl.minimum(tl.maximum(max_pos + 1, 0), S_cap)
    num_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N

    if NUM_SPLITS == 1:
        start_block = tl.cast(0, tl.int64)
        end_block = num_blocks
    else:
        base_blocks = num_blocks // NUM_SPLITS
        rem_blocks = num_blocks % NUM_SPLITS
        start_block = split_id * base_blocks + tl.minimum(split_id, rem_blocks)
        split_blocks = base_blocks + tl.where(split_id < rem_blocks, 1, 0)
        if split_blocks <= 0:
            return
        end_block = start_block + split_blocks

    b = pid_bhkv // Hkv
    kv_head = pid_bhkv % Hkv

    qm_offs = pid_qm * BLOCK_QM + tl.arange(0, BLOCK_QM)
    qm_mask = qm_offs < (G * M)
    g_offs = qm_offs // M
    m_offs = qm_offs % M
    qh_offs = kv_head * G + g_offs

    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    q_ptrs = q_ptr + b * sq_b + qh_offs[:, None] * sq_h + m_offs[:, None] * sq_m + d_offs[None, :]
    q_tile = tl.load(q_ptrs, mask=qm_mask[:, None] & d_mask[None, :], other=0.0)
    q_pos = tl.load(pos_ptr + m_offs, mask=qm_mask, other=-1).to(tl.int64)

    bt_base = bt_ptr + b * sbt_b
    k_head_base = k_pool_ptr + kv_head * skp_h
    v_head_base = v_pool_ptr + kv_head * svp_h

    m_i = tl.full((BLOCK_QM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_QM,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_QM, BD), dtype=tl.float32)
    scale_f32 = tl.cast(scale_log2, tl.float32)

    n_arange = tl.arange(0, BLOCK_N)
    for block_idx in range(start_block, end_block):
        n_base = block_idx.to(tl.int64) * BLOCK_N
        n_offs = n_base + n_arange
        n_mask = n_offs < kv_len

        if PAGE_ALIGNED:
            logical_page = n_base // PAGE_SIZE
            slot_start = n_base % PAGE_SIZE
            phys_page = tl.load(bt_base + logical_page * sbt_k).to(tl.int64)
            k_ptrs = k_head_base + phys_page * skp_p + (slot_start + n_arange)[:, None] * skp_s + d_offs[None, :]
            v_ptrs = v_head_base + phys_page * svp_p + (slot_start + n_arange)[:, None] * svp_s + d_offs[None, :]
        else:
            logical_pages = n_offs // PAGE_SIZE
            slots = n_offs % PAGE_SIZE
            phys_pages = tl.load(bt_base + logical_pages * sbt_k, mask=n_mask, other=0).to(tl.int64)
            k_ptrs = k_head_base + phys_pages[:, None] * skp_p + slots[:, None] * skp_s + d_offs[None, :]
            v_ptrs = v_head_base + phys_pages[:, None] * svp_p + slots[:, None] * svp_s + d_offs[None, :]

        k_tile = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")
        v_tile = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0, eviction_policy="evict_first")

        if IS_FP32:
            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32, input_precision="ieee")
        else:
            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
        scores = scores * scale_f32

        valid = (n_offs[None, :] <= q_pos[:, None]) & n_mask[None, :] & qm_mask[:, None]
        scores = tl.where(valid, scores, float("-inf"))

        block_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, block_max)
        safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m_new)
        p = tl.math.exp2(scores - safe_m_new[:, None])

        if IS_FP32:
            pv = tl.dot(p, v_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)

        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    o_split = acc * inv_l[:, None]

    mid_o_ptrs = (
        mid_o_ptr
        + b * sm_b
        + qh_offs[:, None] * sm_h
        + m_offs[:, None] * sm_m
        + split_id * sm_sp
        + d_offs[None, :]
    )
    if NUM_SPLITS == 1:
        tl.store(mid_o_ptrs, o_split.to(mid_o_ptr.dtype.element_ty), mask=qm_mask[:, None] & d_mask[None, :])
    else:
        tl.store(mid_o_ptrs, o_split, mask=qm_mask[:, None] & d_mask[None, :])
        lse_split = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        mid_lse_ptrs = mid_lse_ptr + b * sl_b + qh_offs * sl_h + m_offs * sl_m + split_id
        tl.store(mid_lse_ptrs, lse_split, mask=qm_mask)


@triton.jit
def paged_gqa_split_kv_reduce_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    pos_ptr,
    out_ptr,
    sm_b,
    sm_h,
    sm_m,
    sm_sp,
    sl_b,
    sl_h,
    sl_m,
    so_b,
    so_h,
    so_m,
    Hq,
    S_cap,
    NUM_SPLITS: tl.constexpr,
    SPLIT_PAD: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Stage 2 reduction combining active split-KV partial outputs and log-sum-exp stats."""
    pid_bhq = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)

    b = pid_bhq // Hq
    qh = pid_bhq % Hq

    if M == 1:
        max_pos = tl.load(pos_ptr).to(tl.int64)
    else:
        m_pad = tl.arange(0, M_PAD)
        pos_all = tl.load(pos_ptr + m_pad, mask=m_pad < M, other=-1).to(tl.int64)
        max_pos = tl.max(pos_all, axis=0)
    kv_len = tl.minimum(tl.maximum(max_pos + 1, 0), S_cap)
    num_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
    active_splits = tl.minimum(num_blocks, NUM_SPLITS)

    s_offs = tl.arange(0, SPLIT_PAD)
    s_mask = s_offs < active_splits
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    lse_base = mid_lse_ptr + b * sl_b + qh * sl_h + m * sl_m
    lse = tl.load(lse_base + s_offs, mask=s_mask, other=float("-inf"))

    max_lse = tl.max(lse, axis=0)
    safe_max_lse = tl.where(max_lse == float("-inf"), 0.0, max_lse)
    w = tl.math.exp2(lse - safe_max_lse)
    sum_w = tl.sum(w, axis=0)
    inv_sum_w = tl.where(sum_w > 0.0, 1.0 / sum_w, 0.0)
    norm_w = w * inv_sum_w

    o_base = mid_o_ptr + b * sm_b + qh * sm_h + m * sm_m
    o_tile = tl.load(
        o_base + s_offs[:, None] * sm_sp + d_offs[None, :],
        mask=s_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    out_vec = tl.sum(norm_w[:, None] * o_tile, axis=0)

    out_ptrs = out_ptr + b * so_b + qh * so_h + m * so_m + d_offs
    tl.store(out_ptrs, out_vec.to(out_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def paged_gqa_prefill_kernel(
    q_ptr,
    k_pool_ptr,
    v_pool_ptr,
    bt_ptr,
    pos_ptr,
    out_ptr,
    sq_b,
    sq_h,
    sq_m,
    skp_p,
    skp_h,
    skp_s,
    svp_p,
    svp_h,
    svp_s,
    sbt_b,
    sbt_k,
    so_b,
    so_h,
    so_m,
    scale_log2,
    Hq,
    M,
    S_cap,
    PAGE_SIZE: tl.constexpr,
    PAGE_ALIGNED: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Tiled causal paged FlashAttention kernel for prefill (M > 8)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_bhq = tl.program_id(1).to(tl.int64)

    b = pid_bhq // Hq
    qh = pid_bhq % Hq
    kv_head = qh // G

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    q_ptrs = q_ptr + b * sq_b + qh * sq_h + m_offs[:, None] * sq_m + d_offs[None, :]
    q_tile = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    q_pos = tl.load(pos_ptr + m_offs, mask=m_mask, other=-1).to(tl.int64)

    tile_max_pos = tl.max(q_pos, axis=0)
    tile_kv_len = tl.minimum(tl.maximum(tile_max_pos + 1, 0), S_cap)
    num_blocks = (tile_kv_len + BLOCK_N - 1) // BLOCK_N

    bt_base = bt_ptr + b * sbt_b
    k_head_base = k_pool_ptr + kv_head * skp_h
    v_head_base = v_pool_ptr + kv_head * svp_h

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BD), dtype=tl.float32)
    scale_f32 = tl.cast(scale_log2, tl.float32)

    n_arange = tl.arange(0, BLOCK_N)
    for block_idx in range(0, num_blocks):
        n_base = block_idx.to(tl.int64) * BLOCK_N
        n_offs = n_base + n_arange
        n_mask = n_offs < tile_kv_len

        if PAGE_ALIGNED:
            logical_page = n_base // PAGE_SIZE
            slot_start = n_base % PAGE_SIZE
            phys_page = tl.load(bt_base + logical_page * sbt_k).to(tl.int64)
            k_ptrs = k_head_base + phys_page * skp_p + (slot_start + n_arange)[:, None] * skp_s + d_offs[None, :]
            v_ptrs = v_head_base + phys_page * svp_p + (slot_start + n_arange)[:, None] * svp_s + d_offs[None, :]
        else:
            logical_pages = n_offs // PAGE_SIZE
            slots = n_offs % PAGE_SIZE
            phys_pages = tl.load(bt_base + logical_pages * sbt_k, mask=n_mask, other=0).to(tl.int64)
            k_ptrs = k_head_base + phys_pages[:, None] * skp_p + slots[:, None] * skp_s + d_offs[None, :]
            v_ptrs = v_head_base + phys_pages[:, None] * svp_p + slots[:, None] * svp_s + d_offs[None, :]

        k_tile = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        v_tile = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

        if IS_FP32:
            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32, input_precision="ieee")
        else:
            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
        scores = scores * scale_f32

        valid = (n_offs[None, :] <= q_pos[:, None]) & n_mask[None, :] & m_mask[:, None]
        scores = tl.where(valid, scores, float("-inf"))

        block_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, block_max)
        safe_m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m_new)
        p = tl.math.exp2(scores - safe_m_new[:, None])

        if IS_FP32:
            pv = tl.dot(p, v_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)

        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_tile = acc * inv_l[:, None]
    out_ptrs = out_ptr + b * so_b + qh * so_h + m_offs[:, None] * so_m + d_offs[None, :]
    tl.store(out_ptrs, out_tile.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])
