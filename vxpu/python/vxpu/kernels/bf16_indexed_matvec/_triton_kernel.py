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

"""Triton CUDA kernel for vxpu::bf16_indexed_matvec."""

import triton
import triton.language as tl


@triton.jit
def bf16_indexed_matvec_kernel(
    x_ptr,
    w_ptr,
    idx_ptr,
    y_ptr,
    E,
    N,
    K,
    top_k,
    stride_xm,
    stride_xr,
    stride_we,
    stride_wn,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Computes y[m, r] = weight[clamp(expert_indices[m, r], 0, E - 1)] @ x[m] or x[m, r] in registers."""
    pid = tl.program_id(0).to(tl.int64)
    n_blocks = (N + BN - 1) // BN
    pid_n = pid % n_blocks
    p = pid // n_blocks
    m_idx = p // top_k
    r_idx = p % top_k

    e = tl.load(idx_ptr + p).to(tl.int64)
    e = tl.minimum(tl.maximum(e, 0), E - 1)

    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N

    w_base = w_ptr + e * stride_we + n_offs[:, None] * stride_wn
    x_base = x_ptr + m_idx * stride_xm + r_idx * stride_xr

    acc = tl.zeros((BN, BK), dtype=tl.float32)
    k_range = tl.arange(0, BK)

    for k_start in range(0, K, BK):
        k_offs = k_start + k_range
        k_mask = k_offs < K
        w_mask = n_mask[:, None] & k_mask[None, :]

        x_vec = tl.load(
            x_base + k_offs,
            mask=k_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        w_tile = tl.load(
            w_base + k_offs[None, :],
            mask=w_mask,
            other=0.0,
        ).to(tl.float32)
        acc += w_tile * x_vec[None, :]

    out = tl.sum(acc, axis=1)
    tl.store(y_ptr + p * N + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)
