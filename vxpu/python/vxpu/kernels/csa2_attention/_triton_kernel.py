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

"""Triton JIT kernel for fused DeepSeek-V4.1 CSA2 sink-augmented attention."""

import triton
import triton.language as tl


@triton.jit
def csa2_attention_kernel(
    q_ptr, rows_ptr, valid_ptr, sink_ptr, out_ptr,
    sq_b, sq_s, sq_h,
    sr_b, sr_s, sr_t,
    sv_b, sv_s, sv_t,
    ss_h,
    so_b, so_s, so_h,
    scale_log2, S, H, T,
    D: tl.constexpr, BD: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr, IS_FP32: tl.constexpr,
):
    """Computes fused online-softmax CSA2 attention with per-head sink for one (b, s, h_tile)."""
    pid_bs = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    b, s = pid_bs // S, pid_bs % S

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D

    q_tile = tl.load(
        q_ptr + b * sq_b + s * sq_s + h_offs[:, None] * sq_h + d_offs[None, :],
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    scale_f32 = tl.cast(scale_log2, tl.float32)
    log2e_f32 = tl.full((), 1.4426950408889634, dtype=tl.float32)
    sink_log2 = tl.load(sink_ptr + h_offs * ss_h, mask=h_mask, other=0.0).to(tl.float32) * log2e_f32

    # Seed online softmax with the per-head sink (zero value vector, logit = attn_sink[h]).
    m_i = sink_log2
    l_i = tl.where(sink_log2 == float("-inf"), 0.0, 1.0)
    acc = tl.zeros((BLOCK_H, BD), dtype=tl.float32)

    r_base = rows_ptr + b * sr_b + s * sr_s
    v_base = valid_ptr + b * sv_b + s * sv_s
    t_arange = tl.arange(0, BLOCK_T).to(tl.int64)

    for t_start in range(0, T, BLOCK_T):
        t_offs = t_start + t_arange
        t_mask = t_offs < T
        r_tile = tl.load(r_base + t_offs[:, None] * sr_t + d_offs[None, :], mask=t_mask[:, None] & d_mask[None, :], other=0.0)
        v_mask = tl.load(v_base + t_offs * sv_t, mask=t_mask, other=False).to(tl.int1) & t_mask

        if IS_FP32:
            scores = tl.dot(q_tile, tl.trans(r_tile), out_dtype=tl.float32, input_precision="ieee")
        else:
            scores = tl.dot(q_tile, tl.trans(r_tile), out_dtype=tl.float32)
        scores = tl.where(v_mask[None, :], scores * scale_f32, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        safe_m = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - safe_m)
        p = tl.math.exp2(scores - safe_m[:, None])

        if IS_FP32:
            pv = tl.dot(p, r_tile, out_dtype=tl.float32, input_precision="ieee")
        else:
            pv = tl.dot(p.to(r_tile.dtype), r_tile, out_dtype=tl.float32)

        acc = acc * alpha[:, None] + pv
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    out_tile = acc * tl.where(l_i > 0.0, 1.0 / l_i, 0.0)[:, None]
    tl.store(
        out_ptr + b * so_b + s * so_s + h_offs[:, None] * so_h + d_offs[None, :],
        out_tile.to(out_ptr.dtype.element_ty),
        mask=h_mask[:, None] & d_mask[None, :],
    )
