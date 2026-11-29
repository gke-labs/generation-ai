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

"""Triton JIT kernel for fused per-head QK RMSNorm and rotate-half RoPE."""

import triton
import triton.language as tl


@triton.jit
def fused_qk_norm_rope_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    S,
    Hq,
    Hkv,
    eps,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    COS_BROADCAST: tl.constexpr,
):
    """Applies per-head RMSNorm and rotate-half RoPE to Q and K in one launch."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D

    out_ty = q_out_ptr.dtype.element_ty
    d64 = tl.cast(D, tl.int64)
    eps_f32 = tl.cast(eps, tl.float32)

    cos_row = (row % S) if COS_BROADCAST else row
    cs_base = cos_row * d64
    c0 = tl.load(cos_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + cs_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + cs_base + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

    if head < Hq:
        base = (row * tl.cast(Hq, tl.int64) + head) * d64
        x0 = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(q_ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        w0 = tl.load(qw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(qw_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / tl.cast(D, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        n0 = ((x0 * rstd).to(out_ty).to(tl.float32) * w0).to(out_ty).to(tl.float32)
        n1 = ((x1 * rstd).to(out_ty).to(tl.float32) * w1).to(out_ty).to(tl.float32)
        o0 = (n0 * c0).to(out_ty).to(tl.float32) + ((-n1) * s0).to(out_ty).to(tl.float32)
        o1 = (n1 * c1).to(out_ty).to(tl.float32) + (n0 * s1).to(out_ty).to(tl.float32)
        tl.store(q_out_ptr + base + offs, o0.to(out_ty), mask=mask)
        tl.store(q_out_ptr + base + HALF_D + offs, o1.to(out_ty), mask=mask)
    else:
        kh = head - Hq
        base = (row * tl.cast(Hkv, tl.int64) + kh) * d64
        x0 = tl.load(k_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(k_ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        w0 = tl.load(kw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(kw_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        var = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / tl.cast(D, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        n0 = ((x0 * rstd).to(out_ty).to(tl.float32) * w0).to(out_ty).to(tl.float32)
        n1 = ((x1 * rstd).to(out_ty).to(tl.float32) * w1).to(out_ty).to(tl.float32)
        o0 = (n0 * c0).to(out_ty).to(tl.float32) + ((-n1) * s0).to(out_ty).to(tl.float32)
        o1 = (n1 * c1).to(out_ty).to(tl.float32) + (n0 * s1).to(out_ty).to(tl.float32)
        tl.store(k_out_ptr + base + offs, o0.to(out_ty), mask=mask)
        tl.store(k_out_ptr + base + HALF_D + offs, o1.to(out_ty), mask=mask)
