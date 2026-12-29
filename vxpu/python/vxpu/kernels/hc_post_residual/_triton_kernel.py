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

"""Triton JIT kernel for fused Hyper-Connection post-projection and residual mixing."""

import triton
import triton.language as tl


@triton.jit
def hc_post_residual_kernel(
    y_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    N,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Computes out[t, j, h] = post[t, j] * y[t, h] + sum_i comb[t, i, j] * residual[t, i, h]."""
    row = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    out_ty = out_ptr.dtype.element_ty

    h_offs = pid_h * BLOCK_N + tl.arange(0, BLOCK_N)
    h_mask = h_offs < N
    hc_offs = tl.arange(0, HC_PAD)
    hc_mask = hc_offs < HC

    y_vec = tl.load(y_ptr + row * n64 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    res_base = res_ptr + row * (HC * n64)
    res_tile = tl.load(
        res_base + hc_offs[:, None] * n64 + h_offs[None, :],
        mask=hc_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    post_base = post_ptr + row * HC
    comb_base = comb_ptr + row * (HC * HC)
    out_base = out_ptr + row * (HC * n64)
    for j in tl.static_range(HC):
        p_j = tl.load(post_base + j).to(tl.float32)
        c_col = tl.load(comb_base + hc_offs * HC + j, mask=hc_mask, other=0.0).to(tl.float32)
        acc = p_j * y_vec + tl.sum(c_col[:, None] * res_tile, axis=0)
        tl.store(out_base + j * n64 + h_offs, acc.to(out_ty), mask=h_mask)
