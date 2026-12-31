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

"""Triton JIT kernel for fused DeepSeek-V4.1 CSA2 sliding-window decode attention."""

import triton
import triton.language as tl


@triton.jit
def csa2_decode_attention_kernel(
    q_ptr,
    k_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    cache_ptr,
    pos_ptr,
    sink_ptr,
    out_ptr,
    sq_b,
    sq_h,
    sk_b,
    sc_b,
    sc_t,
    ss_b,
    ss_t,
    scache_b,
    scache_t,
    scache_d,
    ssink_h,
    so_b,
    so_h,
    scale_log2,
    eps,
    H,
    max_cache_len,
    cos_table_len,
    window_size,
    D: tl.constexpr,
    BD: tl.constexpr,
    HALF_BD: tl.constexpr,
    NOPE_PAIRS: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Fuses K RMSNorm, Q/K tail RoPE, KV cache write, sliding-window CSA2 attention, and output inverse RoPE."""
    b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    pos = tl.load(pos_ptr).to(tl.int64)
    cos_len = tl.cast(cos_table_len, tl.int64)
    cos_pos = tl.minimum(tl.where(pos > 0, pos, 0), cos_len - 1)

    p_offs = tl.arange(0, HALF_BD)
    is_rope_pair = (p_offs >= NOPE_PAIRS) & (p_offs < (NOPE_PAIRS + HALF_ROPE))
    rope_idx = p_offs - NOPE_PAIRS

    c_pair = tl.load(
        cos_ptr + b * sc_b + cos_pos * sc_t + rope_idx, mask=is_rope_pair, other=1.0
    ).to(tl.float32)
    s_pair = tl.load(
        sin_ptr + b * ss_b + cos_pos * ss_t + rope_idx, mask=is_rope_pair, other=0.0
    ).to(tl.float32)

    # K RMSNorm + trailing interleaved RoPE (kept in registers for t == pos to avoid RAW hazards).
    k_ty = k_ptr.dtype.element_ty
    cache_ty = cache_ptr.dtype.element_ty
    q_ty = q_ptr.dtype.element_ty
    out_ty = out_ptr.dtype.element_ty

    k_raw = tl.load(k_ptr + b * sk_b + d_offs, mask=d_mask, other=0.0)
    kw = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    k_f = tl.where(d_mask, k_raw.to(tl.float32), 0.0)
    k_var = tl.sum(k_f * k_f, axis=0) / tl.cast(D, tl.float32)
    k_rstd = tl.rsqrt(k_var + tl.cast(eps, tl.float32))
    k_norm = (k_f * k_rstd * kw).to(k_ty).to(tl.float32)

    k0, k1 = tl.split(tl.reshape(k_norm, (HALF_BD, 2)))
    k_rot0 = tl.where(is_rope_pair, k0 * c_pair - k1 * s_pair, k0)
    k_rot1 = tl.where(is_rope_pair, k0 * s_pair + k1 * c_pair, k1)
    k_rot_cache = tl.reshape(tl.join(k_rot0, k_rot1), (BD,)).to(k_ty).to(cache_ty)
    k_cur_f = tl.where(d_mask, k_rot_cache.to(tl.float32), 0.0)

    max_len = tl.cast(max_cache_len, tl.int64)
    win = tl.cast(window_size, tl.int64)
    pos_valid = (pos >= 0) & (pos < max_len)
    cache_b_ptr = cache_ptr + b * scache_b

    if pid_h == 0:
        if pos_valid:
            tl.store(cache_b_ptr + pos * scache_t + d_offs * scache_d, k_rot_cache, mask=d_mask)

    # Q load + trailing interleaved RoPE (leading D - D_rope channels pass through unchanged).
    q_raw = tl.load(
        q_ptr + b * sq_b + h_offs[:, None] * sq_h + d_offs[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    q0, q1 = tl.split(tl.reshape(q_raw, (BLOCK_H, HALF_BD, 2)))
    q_rot0 = tl.where(is_rope_pair[None, :], q0 * c_pair[None, :] - q1 * s_pair[None, :], q0)
    q_rot1 = tl.where(is_rope_pair[None, :], q0 * s_pair[None, :] + q1 * c_pair[None, :], q1)
    q_tile = tl.reshape(tl.join(q_rot0, q_rot1), (BLOCK_H, BD)).to(q_ty)
    q_dot = q_tile.to(tl.float32) if IS_FP32 else q_tile

    # Seed online softmax with the per-head sink (zero value vector, logit = attn_sink[h]).
    scale_f32 = tl.cast(scale_log2, tl.float32)
    log2e_f32 = tl.full((), 1.4426950408889634, dtype=tl.float32)
    sink_log2 = tl.load(sink_ptr + h_offs * ssink_h, mask=h_mask, other=0.0).to(tl.float32) * log2e_f32
    m_i = sink_log2
    l_i = tl.where(sink_log2 == float("-inf"), 0.0, 1.0)
    acc = tl.zeros((BLOCK_H, BD), dtype=tl.float32)

    # Fold current token t == pos directly from registers without rereading kv_cache.
    if pos_valid:
        q_cur_f = q_tile.to(tl.float32)
        s_cur = tl.sum(q_cur_f * k_cur_f[None, :], axis=1) * scale_f32
        m_new = tl.maximum(m_i, s_cur)
        safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m)
        p_cur = tl.math.exp2(s_cur - safe_m)
        acc = acc * alpha[:, None] + p_cur[:, None] * k_cur_f[None, :]
        l_i = l_i * alpha + p_cur
        m_i = m_new

    # Stream historical sliding-window KV rows [max(0, pos - window + 1), pos) directly from kv_cache.
    raw_start = pos - win + 1
    start_pos = tl.where(raw_start > 0, raw_start, 0)
    hist_end = tl.where(pos_valid, pos, tl.minimum(pos + 1, max_len))
    hist_end = tl.where(pos < 0, 0, hist_end)
    hist_len = tl.where(hist_end > start_pos, hist_end - start_pos, 0)
    num_blocks = ((hist_len + BLOCK_T - 1) // BLOCK_T).to(tl.int32)

    t_arange = tl.arange(0, BLOCK_T).to(tl.int64)
    for block_idx in range(0, num_blocks):
        t_rel = block_idx.to(tl.int64) * BLOCK_T + t_arange
        t_offs = start_pos + t_rel
        t_mask = t_rel < hist_len
        r_raw = tl.load(
            cache_b_ptr + t_offs[:, None] * scache_t + d_offs[None, :] * scache_d,
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        if IS_FP32:
            r_tile = r_raw.to(tl.float32)
            scores = tl.dot(q_dot, tl.trans(r_tile), out_dtype=tl.float32, input_precision="ieee")
        else:
            r_tile = r_raw.to(q_ty)
            scores = tl.dot(q_dot, tl.trans(r_tile), out_dtype=tl.float32)
        scores = tl.where(t_mask[None, :], scores * scale_f32, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m)
        p = tl.math.exp2(scores - safe_m[:, None])

        if IS_FP32:
            pv = tl.dot(p, r_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            pv = tl.dot(p.to(q_ty), r_tile, out_dtype=tl.float32)

        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    # Normalize attention output and apply inverse trailing interleaved RoPE in registers.
    o_tile = acc * tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
    o_cast_f = o_tile.to(out_ty).to(tl.float32)
    o0, o1 = tl.split(tl.reshape(o_cast_f, (BLOCK_H, HALF_BD, 2)))
    out0 = tl.where(is_rope_pair[None, :], o0 * c_pair[None, :] + o1 * s_pair[None, :], o0)
    out1 = tl.where(is_rope_pair[None, :], o1 * c_pair[None, :] - o0 * s_pair[None, :], o1)
    out_tile = tl.reshape(tl.join(out0, out1), (BLOCK_H, BD))
    tl.store(
        out_ptr + b * so_b + h_offs[:, None] * so_h + d_offs[None, :],
        out_tile.to(out_ty),
        mask=h_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def csa2_verify_attention_kernel(
    q_ptr,
    k_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    cache_ptr,
    pos_ptr,
    sink_ptr,
    out_ptr,
    sq_b,
    sq_s,
    sq_h,
    sk_b,
    sk_s,
    sc_b,
    sc_t,
    ss_b,
    ss_t,
    scache_b,
    scache_t,
    scache_d,
    ssink_h,
    so_b,
    so_s,
    so_h,
    scale_log2,
    eps,
    seq_len,
    H,
    max_cache_len,
    cos_table_len,
    window_size,
    D: tl.constexpr,
    BD: tl.constexpr,
    HALF_BD: tl.constexpr,
    NOPE_PAIRS: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Fuses multi-token causal verify K RMSNorm, Q/K tail RoPE, KV writes, sliding-window attention, and inv-RoPE."""
    b = tl.program_id(0).to(tl.int64)
    q_idx = tl.program_id(1).to(tl.int64)
    pid_h = tl.program_id(2).to(tl.int64)

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    base_pos = tl.load(pos_ptr).to(tl.int64)
    pos_q = base_pos + q_idx
    s_len = tl.cast(seq_len, tl.int64)
    cos_len = tl.cast(cos_table_len, tl.int64)
    is_presliced = cos_len == s_len
    cos_q_pos = tl.where(is_presliced, q_idx, tl.minimum(tl.where(pos_q > 0, pos_q, 0), cos_len - 1))

    p_offs = tl.arange(0, HALF_BD)
    is_rope_pair = (p_offs >= NOPE_PAIRS) & (p_offs < (NOPE_PAIRS + HALF_ROPE))
    rope_idx = p_offs - NOPE_PAIRS

    c_q = tl.load(
        cos_ptr + b * sc_b + cos_q_pos * sc_t + rope_idx, mask=is_rope_pair, other=1.0
    ).to(tl.float32)
    s_q = tl.load(
        sin_ptr + b * ss_b + cos_q_pos * ss_t + rope_idx, mask=is_rope_pair, other=0.0
    ).to(tl.float32)

    k_ty = k_ptr.dtype.element_ty
    cache_ty = cache_ptr.dtype.element_ty
    q_ty = q_ptr.dtype.element_ty
    out_ty = out_ptr.dtype.element_ty

    # Q load + trailing interleaved RoPE for token q_idx.
    q_raw = tl.load(
        q_ptr + b * sq_b + q_idx * sq_s + h_offs[:, None] * sq_h + d_offs[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    q0, q1 = tl.split(tl.reshape(q_raw, (BLOCK_H, HALF_BD, 2)))
    q_rot0 = tl.where(is_rope_pair[None, :], q0 * c_q[None, :] - q1 * s_q[None, :], q0)
    q_rot1 = tl.where(is_rope_pair[None, :], q0 * s_q[None, :] + q1 * c_q[None, :], q1)
    q_tile = tl.reshape(tl.join(q_rot0, q_rot1), (BLOCK_H, BD)).to(q_ty)
    q_dot = q_tile.to(tl.float32) if IS_FP32 else q_tile
    q_cur_f = q_tile.to(tl.float32)

    # Seed online softmax with the per-head sink (zero value vector, logit = attn_sink[h]).
    scale_f32 = tl.cast(scale_log2, tl.float32)
    log2e_f32 = tl.full((), 1.4426950408889634, dtype=tl.float32)
    sink_log2 = tl.load(sink_ptr + h_offs * ssink_h, mask=h_mask, other=0.0).to(tl.float32) * log2e_f32
    m_i = sink_log2
    l_i = tl.where(sink_log2 == float("-inf"), 0.0, 1.0)
    acc = tl.zeros((BLOCK_H, BD), dtype=tl.float32)

    max_len = tl.cast(max_cache_len, tl.int64)
    win = tl.cast(window_size, tl.int64)
    cache_b_ptr = cache_ptr + b * scache_b
    kw = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    # Fold causal in-batch keys j in [max(0, q_idx - win + 1), q_idx] from registers to avoid RAW hazards.
    raw_j_start = q_idx - win + 1
    j_start = tl.where(raw_j_start > 0, raw_j_start, 0)
    num_cur = (q_idx - j_start + 1).to(tl.int32)
    for j_rel in range(0, num_cur):
        j = j_start + j_rel.to(tl.int64)
        pos_j = base_pos + j
        pos_j_valid = (pos_j >= 0) & (pos_j < max_len)
        if pos_j_valid:
            cos_j_pos = tl.where(is_presliced, j, tl.minimum(pos_j, cos_len - 1))
            c_j = tl.load(
                cos_ptr + b * sc_b + cos_j_pos * sc_t + rope_idx, mask=is_rope_pair, other=1.0
            ).to(tl.float32)
            s_j = tl.load(
                sin_ptr + b * ss_b + cos_j_pos * ss_t + rope_idx, mask=is_rope_pair, other=0.0
            ).to(tl.float32)

            k_raw = tl.load(k_ptr + b * sk_b + j * sk_s + d_offs, mask=d_mask, other=0.0)
            k_f = tl.where(d_mask, k_raw.to(tl.float32), 0.0)
            k_var = tl.sum(k_f * k_f, axis=0) / tl.cast(D, tl.float32)
            k_rstd = tl.rsqrt(k_var + tl.cast(eps, tl.float32))
            k_norm = (k_f * k_rstd * kw).to(k_ty).to(tl.float32)

            k0, k1 = tl.split(tl.reshape(k_norm, (HALF_BD, 2)))
            k_rot0 = tl.where(is_rope_pair, k0 * c_j - k1 * s_j, k0)
            k_rot1 = tl.where(is_rope_pair, k0 * s_j + k1 * c_j, k1)
            k_rot_cache = tl.reshape(tl.join(k_rot0, k_rot1), (BD,)).to(k_ty).to(cache_ty)
            k_cur_f = tl.where(d_mask, k_rot_cache.to(tl.float32), 0.0)

            if pid_h == 0:
                if j == q_idx:
                    tl.store(cache_b_ptr + pos_j * scache_t + d_offs * scache_d, k_rot_cache, mask=d_mask)

            s_cur = tl.sum(q_cur_f * k_cur_f[None, :], axis=1) * scale_f32
            m_new = tl.maximum(m_i, s_cur)
            safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - safe_m)
            p_cur = tl.math.exp2(s_cur - safe_m)
            acc = acc * alpha[:, None] + p_cur[:, None] * k_cur_f[None, :]
            l_i = l_i * alpha + p_cur
            m_i = m_new

    # Stream historical sliding-window KV rows [max(0, pos_q - win + 1), min(max(0, base_pos), max_len)).
    raw_start = pos_q - win + 1
    start_pos = tl.where(raw_start > 0, raw_start, 0)
    hist_end = tl.where(base_pos < 0, 0, tl.minimum(base_pos, max_len))
    hist_len = tl.where(hist_end > start_pos, hist_end - start_pos, 0)
    num_blocks = ((hist_len + BLOCK_T - 1) // BLOCK_T).to(tl.int32)

    t_arange = tl.arange(0, BLOCK_T).to(tl.int64)
    for block_idx in range(0, num_blocks):
        t_rel = block_idx.to(tl.int64) * BLOCK_T + t_arange
        t_offs = start_pos + t_rel
        t_mask = t_rel < hist_len
        r_raw = tl.load(
            cache_b_ptr + t_offs[:, None] * scache_t + d_offs[None, :] * scache_d,
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        if IS_FP32:
            r_tile = r_raw.to(tl.float32)
            scores = tl.dot(q_dot, tl.trans(r_tile), out_dtype=tl.float32, input_precision="ieee")
        else:
            r_tile = r_raw.to(q_ty)
            scores = tl.dot(q_dot, tl.trans(r_tile), out_dtype=tl.float32)
        scores = tl.where(t_mask[None, :], scores * scale_f32, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m)
        p = tl.math.exp2(scores - safe_m[:, None])

        if IS_FP32:
            pv = tl.dot(p, r_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            pv = tl.dot(p.to(q_ty), r_tile, out_dtype=tl.float32)

        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    # Normalize attention output and apply inverse trailing interleaved RoPE in registers.
    o_tile = acc * tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
    o_cast_f = o_tile.to(out_ty).to(tl.float32)
    o0, o1 = tl.split(tl.reshape(o_cast_f, (BLOCK_H, HALF_BD, 2)))
    out0 = tl.where(is_rope_pair[None, :], o0 * c_q[None, :] + o1 * s_q[None, :], o0)
    out1 = tl.where(is_rope_pair[None, :], o1 * c_q[None, :] - o0 * s_q[None, :], o1)
    out_tile = tl.reshape(tl.join(out0, out1), (BLOCK_H, BD))
    tl.store(
        out_ptr + b * so_b + q_idx * so_s + h_offs[:, None] * so_h + d_offs[None, :],
        out_tile.to(out_ty),
        mask=h_mask[:, None] & d_mask[None, :],
    )
