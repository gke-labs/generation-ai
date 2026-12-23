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

"""Triton CUDA kernel for vxpu::fp8_block_indexed_matvec."""

import triton
import triton.language as tl


@triton.jit
def fp8_block_indexed_matvec_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    idx_ptr,
    y_ptr,
    E,
    N,
    K,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UNIFORM_N_SCALE: tl.constexpr,
    UNIFORM_K_SCALE: tl.constexpr,
):
    """Computes y[m] = dequant(weight[clamp(indices[m], 0, E-1)]) @ x[m] in registers."""
    pid = tl.program_id(0).to(tl.int64)
    n_blocks = (N + BN - 1) // BN
    pid_n = pid % n_blocks
    m_i64 = pid // n_blocks

    e = tl.load(idx_ptr + m_i64).to(tl.int64)
    e = tl.minimum(tl.maximum(e, 0), E - 1)

    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N

    w_base = w_ptr + e * stride_we + n_offs[:, None] * stride_wn
    s_expert = s_ptr + e * stride_se
    x_base = x_ptr + m_i64 * K

    if UNIFORM_N_SCALE:
        n_blk_scalar = (pid_n * BN) // block_n
    else:
        n_blk = n_offs // block_n

    acc = tl.zeros((BN, BK), dtype=tl.float32)
    k_range = tl.arange(0, BK)

    for k_start in range(0, K, BK):
        k_offs = k_start + k_range
        k_mask = k_offs < K
        w_mask = n_mask[:, None] & k_mask[None, :]

        x_vec = tl.load(x_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        w_tile = tl.load(w_base + k_offs[None, :], mask=w_mask, other=0.0).to(tl.float32)

        if UNIFORM_K_SCALE:
            k_blk_scalar = k_start // block_k
            if UNIFORM_N_SCALE:
                s = tl.load(s_expert + n_blk_scalar * stride_sn + k_blk_scalar)
                acc += w_tile * (x_vec * s)[None, :]
            else:
                s = tl.load(s_expert + n_blk * stride_sn + k_blk_scalar, mask=n_mask, other=0.0)
                acc += (w_tile * s[:, None]) * x_vec[None, :]
        else:
            k_blk = k_offs // block_k
            if UNIFORM_N_SCALE:
                s = tl.load(s_expert + n_blk_scalar * stride_sn + k_blk, mask=k_mask, other=0.0)
                acc += w_tile * (x_vec * s)[None, :]
            else:
                s = tl.load(
                    s_expert + n_blk[:, None] * stride_sn + k_blk[None, :],
                    mask=w_mask,
                    other=0.0,
                )
                acc += (w_tile * s) * x_vec[None, :]

    out = tl.sum(acc, axis=1)
    tl.store(y_ptr + m_i64 * N + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)
