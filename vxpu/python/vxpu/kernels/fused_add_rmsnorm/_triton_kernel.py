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

"""Triton JIT kernel for fused residual addition and RMSNorm."""

import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    normed_ptr,
    hidden_ptr,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Computes hidden = x + residual and normed = rmsnorm(hidden, weight, eps) per row."""
    row = tl.program_id(0).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    row_off = row * n64
    out_ty = normed_ptr.dtype.element_ty
    eps_f32 = tl.cast(eps, tl.float32)

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        hidden = (x + res).to(out_ty)
        tl.store(hidden_ptr + row_off + offs, hidden, mask=mask)

        h = hidden.to(tl.float32)
        var = tl.sum(h * h, axis=0) / tl.cast(N, tl.float32)
        rstd = tl.rsqrt(var + eps_f32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        normed = (h * rstd).to(out_ty).to(tl.float32) * w
        tl.store(normed_ptr + row_off + offs, normed.to(out_ty), mask=mask)
    else:
        ss = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            res = tl.load(res_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            hidden = (x + res).to(out_ty)
            tl.store(hidden_ptr + row_off + offs, hidden, mask=mask)
            h = hidden.to(tl.float32)
            ss += tl.where(mask, h * h, 0.0)
        rstd = tl.rsqrt(tl.sum(ss, axis=0) / tl.cast(N, tl.float32) + eps_f32)
        for start in range(0, N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < N
            h = tl.load(hidden_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            normed = (h * rstd).to(out_ty).to(tl.float32) * w
            tl.store(normed_ptr + row_off + offs, normed.to(out_ty), mask=mask)
