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

"""Triton JIT kernel for block-scaled FP8 (e4m3fn) dense linear layers."""

import triton
import triton.language as tl


@triton.jit
def fp8_block_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    y_ptr,
    M,
    N,
    K,
    SK,
    BLOCK_N_SCALE: tl.constexpr,
    BLOCK_K_SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    UNIFORM_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Fused tiled block-scaled FP8 GEMM for decode and prefill."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offs = pid_m.to(tl.int64) * BM + tl.arange(0, BM)
    n_offs = pid_n.to(tl.int64) * BN + tl.arange(0, BN)
    m_mask = m_offs < M
    n_mask = n_offs < N

    k64 = tl.cast(K, tl.int64)
    n64 = tl.cast(N, tl.int64)
    sk64 = tl.cast(SK, tl.int64)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if UNIFORM_SCALE:
        n_blk = (pid_n.to(tl.int64) * BN) // BLOCK_N_SCALE
        for k0 in range(0, K, BK):
            k_offs = tl.arange(0, BK).to(tl.int64) + k0
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * k64 + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_fp8 = tl.load(
                w_ptr + n_offs[None, :] * k64 + k_offs[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            # Every finite float8_e4m3fn value is bit-exact in bfloat16, float16, and float32.
            w_cast = w_fp8.to(x_tile.dtype)
            k_blk = tl.cast(k0, tl.int64) // BLOCK_K_SCALE
            sc = tl.load(s_ptr + n_blk * sk64 + k_blk)
            if IS_FP32:
                tile = tl.dot(x_tile, w_cast, input_precision="ieee")
            else:
                tile = tl.dot(x_tile, w_cast)
            acc += tile * sc
    else:
        n_blk_offs = n_offs // BLOCK_N_SCALE
        for k0 in range(0, K, BK):
            k_offs = tl.arange(0, BK).to(tl.int64) + k0
            k_mask = k_offs < K
            x_tile = tl.load(
                x_ptr + m_offs[:, None] * k64 + k_offs[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            w_fp8 = tl.load(
                w_ptr + n_offs[None, :] * k64 + k_offs[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            sc = tl.load(
                s_ptr + n_blk_offs[None, :] * sk64 + (k_offs // BLOCK_K_SCALE)[:, None],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            w_scaled = (w_fp8.to(tl.float32) * sc).to(x_tile.dtype)
            if IS_FP32:
                acc = tl.dot(x_tile, w_scaled, acc, input_precision="ieee")
            else:
                acc = tl.dot(x_tile, w_scaled, acc)

    if HAS_BIAS:
        b = tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        acc += b[None, :]

    tl.store(
        y_ptr + m_offs[:, None] * n64 + n_offs[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )
