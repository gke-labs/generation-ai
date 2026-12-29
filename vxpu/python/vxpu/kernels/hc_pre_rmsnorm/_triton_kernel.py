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

"""Triton JIT kernel for fused Hyper-Connection stream reduction and RMSNorm."""

import triton
import triton.language as tl


@triton.jit
def hc_pre_rmsnorm_kernel(
    x_ptr,
    pre_ptr,
    w_ptr,
    out_ptr,
    N,
    eps,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Computes out = rmsnorm(sum_c(pre_mix[t, c] * x[t, c, :]).to(x.dtype), weight, eps) per token."""
    row = tl.program_id(0).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = out_ptr.dtype.element_ty
    eps_f32 = tl.cast(eps, tl.float32)

    x_row = x_ptr + row * (HC * n64)
    p_row = pre_ptr + row * HC
    out_row = out_ptr + row * n64

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in tl.static_range(HC):
            p = tl.load(p_row + c).to(tl.float32)
            xc = tl.load(x_row + c * n64 + offs, mask=mask, other=0.0).to(tl.float32)
            acc += p * xc
        h = tl.where(mask, acc.to(out_ty).to(tl.float32), 0.0)
        var = tl.sum(h * h, axis=0) / tl.cast(N, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + offs, (h * rstd * w).to(out_ty), mask=mask)
    else:
        ss = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for c in tl.static_range(HC):
                p = tl.load(p_row + c).to(tl.float32)
                xc = tl.load(x_row + c * n64 + offs, mask=mask, other=0.0).to(tl.float32)
                acc += p * xc
            reduced = acc.to(out_ty)
            tl.store(out_row + offs, reduced, mask=mask)
            h = reduced.to(tl.float32)
            ss += tl.where(mask, h * h, 0.0)
        rstd = tl.rsqrt(tl.sum(ss, axis=0) / tl.cast(N, tl.float32) + eps_f32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            h = tl.load(out_row + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_row + offs, (h * rstd * w).to(out_ty), mask=mask)
