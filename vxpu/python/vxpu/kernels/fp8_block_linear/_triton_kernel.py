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

"""Triton JIT kernels for block-scaled FP8 (e4m3fn) dense linear layers."""

import triton
import triton.language as tl


@triton.jit
def _load_matvec_xw(
    x_base, w_base, n_mask, k_start, K,
    BK: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
):
    """Loads one activation slice and row-major FP8 weight tile as float32."""
    k_offs = k_start + tl.arange(0, BK)
    if EVEN_K:
        x_vec = tl.load(x_base + k_offs, eviction_policy="evict_last").to(tl.float32)
    else:
        x_vec = tl.load(
            x_base + k_offs, mask=k_offs < K, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)

    if EVEN_K and EVEN_N:
        w = tl.load(w_base + k_offs[None, :]).to(tl.float32)
    elif EVEN_K:
        w = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
    else:
        w = tl.load(
            w_base + k_offs[None, :], mask=n_mask[:, None] & (k_offs[None, :] < K), other=0.0
        ).to(tl.float32)
    return x_vec, w


@triton.jit
def _matvec_mode0_tile(
    x_base, w_base, s_base, n_mask, k_start, K, SK,
    BLOCK_K_SCALE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    UNIFORM_N_SCALE: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr,
):
    """Computes scaled per-block dot products (BN, BK // BLOCK_K_SCALE) for one K tile."""
    S_PER_BK: tl.constexpr = BK // BLOCK_K_SCALE
    ks_offs = (k_start // BLOCK_K_SCALE) + tl.arange(0, S_PER_BK)
    x_vec, w = _load_matvec_xw(x_base, w_base, n_mask, k_start, K, BK, EVEN_K, EVEN_N)
    block_dot = tl.sum(tl.reshape(w * x_vec[None, :], (BN, S_PER_BK, BLOCK_K_SCALE)), axis=2)

    if UNIFORM_N_SCALE:
        sc = tl.load(s_base + ks_offs) if EVEN_K else tl.load(s_base + ks_offs, mask=ks_offs < SK, other=0.0)
        return block_dot * sc[None, :]

    if EVEN_K and EVEN_N:
        sc = tl.load(s_base + ks_offs[None, :])
    elif EVEN_K:
        sc = tl.load(s_base + ks_offs[None, :], mask=n_mask[:, None], other=0.0)
    else:
        sc = tl.load(s_base + ks_offs[None, :], mask=n_mask[:, None] & (ks_offs[None, :] < SK), other=0.0)
    return block_dot * sc


@triton.jit
def fp8_block_matvec_kernel(
    x_ptr, w_ptr, s_ptr, bias_ptr, y_ptr, M, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, BK_TAIL: tl.constexpr,
    SCALE_MODE: tl.constexpr, UNIFORM_N_SCALE: tl.constexpr,
    EVEN_K: tl.constexpr, EVEN_TAIL: tl.constexpr, EVEN_N: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    """Coalesced row-major block-scaled FP8 matvec for small-M decode.

    SCALE_MODE selects how weight_scale_inv aligns with the K tile:
      0: BLOCK_K_SCALE >= 16 and BK % BLOCK_K_SCALE == 0 (inner-block sum before scaling)
      1: BLOCK_K_SCALE % BK == 0 (one scale per N block per K tile)
      2: general fallback for arbitrary block_k
    """
    pid = tl.program_id(0).to(tl.int64)
    pid_n = pid // M
    pid_m = pid % M
    n_offs = pid_n * BN + tl.arange(0, BN)
    n_mask = n_offs < N

    k64, n64, sk64 = tl.cast(K, tl.int64), tl.cast(N, tl.int64), tl.cast(SK, tl.int64)
    x_base = x_ptr + pid_m * k64
    w_base = w_ptr + n_offs[:, None] * k64
    if UNIFORM_N_SCALE:
        s_base = s_ptr + ((pid_n * BN) // BLOCK_N_SCALE) * sk64
    else:
        s_base = s_ptr + (n_offs // BLOCK_N_SCALE)[:, None] * sk64

    if SCALE_MODE == 0:
        S_PER_BK: tl.constexpr = BK // BLOCK_K_SCALE
        k_main_end = (K // BK) * BK if BK_TAIL > 0 else K
        acc = tl.zeros((BN, S_PER_BK), dtype=tl.float32)
        for k_start in range(0, k_main_end, BK):
            acc += _matvec_mode0_tile(
                x_base, w_base, s_base, n_mask, k_start, K, SK,
                BLOCK_K_SCALE, BN, BK, UNIFORM_N_SCALE, EVEN_K or (BK_TAIL > 0), EVEN_N,
            )
        out = tl.sum(acc, axis=1)
        if BK_TAIL > 0:
            tail = _matvec_mode0_tile(
                x_base, w_base, s_base, n_mask, k_main_end, K, SK,
                BLOCK_K_SCALE, BN, BK_TAIL, UNIFORM_N_SCALE, EVEN_TAIL, EVEN_N,
            )
            out += tl.sum(tail, axis=1)
    elif SCALE_MODE == 1:
        out = tl.zeros((BN,), dtype=tl.float32)
        for k_start in range(0, K, BK):
            x_vec, w = _load_matvec_xw(x_base, w_base, n_mask, k_start, K, BK, EVEN_K, EVEN_N)
            k_blk = tl.cast(k_start, tl.int64) // BLOCK_K_SCALE
            if UNIFORM_N_SCALE:
                sc = tl.load(s_base + k_blk)
            else:
                sc = tl.load(s_ptr + (n_offs // BLOCK_N_SCALE) * sk64 + k_blk, mask=n_mask, other=0.0)
            out += tl.sum(w * x_vec[None, :], axis=1) * sc
    else:
        out = tl.zeros((BN,), dtype=tl.float32)
        for k_start in range(0, K, BK):
            x_vec, w = _load_matvec_xw(x_base, w_base, n_mask, k_start, K, BK, False, False)
            k_offs = k_start + tl.arange(0, BK)
            k_mask = k_offs < K
            k_blk = k_offs // BLOCK_K_SCALE
            if UNIFORM_N_SCALE:
                sc = tl.load(s_base + k_blk, mask=k_mask, other=0.0)
                out += tl.sum(w * (x_vec * sc)[None, :], axis=1)
            else:
                sc = tl.load(s_base + k_blk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                out += tl.sum((w * sc) * x_vec[None, :], axis=1)

    if HAS_BIAS:
        out += tl.load(bias_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + pid_m * n64 + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)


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
