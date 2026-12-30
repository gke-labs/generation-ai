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

"""Triton JIT kernel for fused Q and K rotary position embeddings."""

import triton
import triton.language as tl


@triton.jit
def _copy_unrotated(
    in_base,
    out_base,
    NOPE: tl.constexpr,
    NOPE_OFF: tl.constexpr,
    BLOCK_COPY: tl.constexpr,
):
    """Copies the unrotated head-dimension slice unchanged."""
    for start in tl.static_range(0, NOPE, BLOCK_COPY):
        c_offs = start + tl.arange(0, BLOCK_COPY)
        c_mask = c_offs < NOPE
        val = tl.load(in_base + NOPE_OFF + c_offs, mask=c_mask)
        tl.store(out_base + NOPE_OFF + c_offs, val, mask=c_mask)


@triton.jit
def _apply_head_rope(
    in_base,
    out_base,
    cos_row,
    sin_row,
    HALF_R: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    NOPE: tl.constexpr,
    NOPE_OFF: tl.constexpr,
    BLOCK_COPY: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    """Rotates one head vector and copies any unrotated channels."""
    out_ty = out_base.dtype.element_ty
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_R

    if NOPE > 0:
        _copy_unrotated(in_base, out_base, NOPE, NOPE_OFF, BLOCK_COPY)

    if INTERLEAVED:
        c = tl.load(cos_row + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sin_row + offs, mask=mask, other=0.0).to(tl.float32)
        pair_offs = tl.arange(0, 2 * BLOCK_HALF)
        pair_mask = pair_offs < (2 * HALF_R)
        x_pair = tl.load(in_base + ROPE_OFF + pair_offs, mask=pair_mask, other=0.0).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x_pair, (BLOCK_HALF, 2)))
        o0 = (x0 * c - x1 * s).to(out_ty)
        o1 = (x0 * s + x1 * c).to(out_ty)
        out_pair = tl.reshape(tl.join(o0, o1), (2 * BLOCK_HALF,))
        tl.store(out_base + ROPE_OFF + pair_offs, out_pair, mask=pair_mask)
    else:
        c0 = tl.load(cos_row + offs, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(cos_row + HALF_R + offs, mask=mask, other=0.0).to(tl.float32)
        s0 = tl.load(sin_row + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_row + HALF_R + offs, mask=mask, other=0.0).to(tl.float32)
        x0 = tl.load(in_base + ROPE_OFF + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(in_base + ROPE_OFF + HALF_R + offs, mask=mask, other=0.0).to(tl.float32)
        o0 = x0 * c0 - x1 * s0
        o1 = x1 * c1 + x0 * s1
        tl.store(out_base + ROPE_OFF + offs, o0.to(out_ty), mask=mask)
        tl.store(out_base + ROPE_OFF + HALF_R + offs, o1.to(out_ty), mask=mask)


@triton.jit
def fused_qk_rope_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    S,
    Hq,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_csb,
    stride_css,
    stride_snb,
    stride_sns,
    stride_qob,
    stride_qos,
    stride_qoh,
    stride_kob,
    stride_kos,
    stride_koh,
    HALF_R: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    ROPE_OFF: tl.constexpr,
    NOPE: tl.constexpr,
    NOPE_OFF: tl.constexpr,
    BLOCK_COPY: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    """Applies rotary position embeddings to Q and K heads in a single launch."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    s64 = tl.cast(S, tl.int64)
    b = row // s64
    s = row % s64

    cos_row = cos_ptr + b * stride_csb + s * stride_css
    sin_row = sin_ptr + b * stride_snb + s * stride_sns

    if head < Hq:
        in_base = q_ptr + b * stride_qb + s * stride_qs + head * stride_qh
        out_base = q_out_ptr + b * stride_qob + s * stride_qos + head * stride_qoh
        _apply_head_rope(
            in_base,
            out_base,
            cos_row,
            sin_row,
            HALF_R,
            BLOCK_HALF,
            ROPE_OFF,
            NOPE,
            NOPE_OFF,
            BLOCK_COPY,
            INTERLEAVED,
        )
    else:
        kh = head - tl.cast(Hq, tl.int64)
        in_base = k_ptr + b * stride_kb + s * stride_ks + kh * stride_kh
        out_base = k_out_ptr + b * stride_kob + s * stride_kos + kh * stride_koh
        _apply_head_rope(
            in_base,
            out_base,
            cos_row,
            sin_row,
            HALF_R,
            BLOCK_HALF,
            ROPE_OFF,
            NOPE,
            NOPE_OFF,
            BLOCK_COPY,
            INTERLEAVED,
        )
