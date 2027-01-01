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

"""Triton JIT kernel for small-M 2D and 3D batched BF16/FP16 matvec."""

import triton
import triton.language as tl


@triton.jit
def _load_vec_f32(ptr, offs, lim, EVEN: tl.constexpr, EVICT: tl.constexpr):
    """Loads a 1D vector as float32 with optional tail masking and cache policy."""
    if EVEN:
        return tl.load(ptr + offs, eviction_policy=EVICT).to(tl.float32)
    return tl.load(ptr + offs, mask=offs < lim, other=0.0, eviction_policy=EVICT).to(tl.float32)


@triton.jit
def _load_w_1d(ptr, row_valid, offs, lim, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads one 1D BF16 or FP16 weight row slice as float32."""
    if EVEN_K and EVEN_N:
        return tl.load(ptr + offs).to(tl.float32)
    if EVEN_K:
        return tl.load(ptr + offs, mask=row_valid, other=0.0).to(tl.float32)
    return tl.load(ptr + offs, mask=row_valid & (offs < lim), other=0.0).to(tl.float32)


@triton.jit
def _reduce_4(a0, a1, a2, a3, BK: tl.constexpr):
    """Reduces four 1D (BK,) vectors into a 4-element vector in one reduction."""
    return tl.sum(tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BK, 4)), axis=0)


@triton.jit
def _finish_mrow(
    a0,
    a1,
    a2,
    a3,
    w_base,
    row_valid,
    n_idx,
    x_ptr,
    bias_ptr,
    y_ptr,
    K,
    k64,
    n64,
    k_main_end,
    M_ROWS: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    EVEN_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Reduces M_ROWS (2..4) accumulators for one output row, adds tail and bias, and stores."""
    out = tl.sum(tl.join(a0, a1), axis=0) if M_ROWS == 2 else _reduce_4(a0, a1, a2, a3, BK)
    if BK_TAIL > 0:
        kt_offs = k_main_end + tl.arange(0, BK_TAIL)
        wt = _load_w_1d(w_base, row_valid, kt_offs, K, EVEN_TAIL, EVEN_N)
        t0 = wt * _load_vec_f32(x_ptr, kt_offs, K, EVEN_TAIL, "evict_last")
        t1 = wt * _load_vec_f32(x_ptr + k64, kt_offs, K, EVEN_TAIL, "evict_last")
        if M_ROWS == 2:
            out += tl.sum(tl.join(t0, t1), axis=0)
        else:
            t2 = wt * _load_vec_f32(x_ptr + 2 * k64, kt_offs, K, EVEN_TAIL, "evict_last")
            if M_ROWS == 4:
                t3 = wt * _load_vec_f32(x_ptr + 3 * k64, kt_offs, K, EVEN_TAIL, "evict_last")
            else:
                t3 = tl.zeros((BK_TAIL,), dtype=tl.float32)
            out += _reduce_4(t0, t1, t2, t3, BK_TAIL)
    if EVEN_N or row_valid:
        if HAS_BIAS:
            out += tl.load(bias_ptr + n_idx).to(tl.float32)
        if M_ROWS == 2:
            tl.store(y_ptr + tl.arange(0, 2) * n64 + n_idx, out.to(y_ptr.dtype.element_ty))
        else:
            m_offs = tl.arange(0, 4)
            if M_ROWS == 4:
                tl.store(y_ptr + m_offs * n64 + n_idx, out.to(y_ptr.dtype.element_ty))
            else:
                tl.store(
                    y_ptr + m_offs * n64 + n_idx,
                    out.to(y_ptr.dtype.element_ty),
                    mask=m_offs < M_ROWS,
                )


@triton.jit
def bf16_matvec_1d_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    y_ptr,
    N,
    K,
    M_ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BATCHED_BIAS: tl.constexpr,
    ALIGN8: tl.constexpr,
    SINGLE_K: tl.constexpr,
):
    """Barrier-free 1D K-vectorized BF16/FP16 matvec for 2D (B=1) and 3D batched M <= 4.

    Launches on a 2D grid (cdiv(N, BN), B). Accumulates BN in (1, 2) output rows
    for M_ROWS == 1, or one output row across M_ROWS in (2, 3, 4) (requiring
    BN == 1) in 1D float32 registers without inner-loop barriers or shared
    memory, then performs a single epilogue reduction.
    """
    tl.static_assert(M_ROWS == 1 or BN == 1, "BN > 1 is only supported for M_ROWS == 1")
    tl.static_assert(not SINGLE_K or BK_TAIL == 0, "SINGLE_K requires BK_TAIL == 0")
    pid_n = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)
    n0 = pid_n * BN
    if ALIGN8:
        k64 = (tl.cast(K, tl.int64) // 8) * 8
    else:
        k64 = tl.cast(K, tl.int64)
    n64 = tl.cast(N, tl.int64)

    x_batch = x_ptr + pid_b * (M_ROWS * k64)
    w_batch = w_ptr + pid_b * (n64 * k64)
    y_batch = y_ptr + pid_b * (M_ROWS * n64)
    bias_batch = bias_ptr + pid_b * n64 if BATCHED_BIAS else bias_ptr

    w_base0 = w_batch + n0 * k64
    w_base1 = w_batch + (n0 + 1) * k64

    k_arange = tl.arange(0, BK)
    k_main_end = (K // BK) * BK if BK_TAIL > 0 else K
    MAIN_EVEN: tl.constexpr = EVEN_K or (BK_TAIL > 0)

    if SINGLE_K:
        k_offs = k_arange
        x0 = _load_vec_f32(x_batch, k_offs, K, EVEN_K, "evict_last")
        if M_ROWS == 1:
            a0 = _load_w_1d(w_base0, n0 < N, k_offs, K, EVEN_K, EVEN_N) * x0
            a1 = (
                _load_w_1d(w_base1, n0 + 1 < N, k_offs, K, EVEN_K, EVEN_N) * x0
                if BN == 2
                else a0
            )
            a2 = a0
            a3 = a0
        else:
            x1 = _load_vec_f32(x_batch + k64, k_offs, K, EVEN_K, "evict_last")
            x2 = _load_vec_f32(x_batch + 2 * k64, k_offs, K, EVEN_K, "evict_last") if M_ROWS >= 3 else x0
            x3 = _load_vec_f32(x_batch + 3 * k64, k_offs, K, EVEN_K, "evict_last") if M_ROWS >= 4 else x0
            w0 = _load_w_1d(w_base0, n0 < N, k_offs, K, EVEN_K, EVEN_N)
            a0 = w0 * x0
            a1 = w0 * x1
            a2 = w0 * x2 if M_ROWS >= 3 else tl.zeros((BK,), dtype=tl.float32)
            a3 = w0 * x3 if M_ROWS >= 4 else tl.zeros((BK,), dtype=tl.float32)
    else:
        a0 = tl.zeros((BK,), dtype=tl.float32)
        a1 = tl.zeros((BK,), dtype=tl.float32)
        a2 = tl.zeros((BK,), dtype=tl.float32)
        a3 = tl.zeros((BK,), dtype=tl.float32)

        for k_start in range(0, k_main_end, BK):
            k_offs = k_start + k_arange
            x0 = _load_vec_f32(x_batch, k_offs, K, MAIN_EVEN, "evict_last")
            if M_ROWS == 1:
                a0 += _load_w_1d(w_base0, n0 < N, k_offs, K, MAIN_EVEN, EVEN_N) * x0
                if BN == 2:
                    a1 += _load_w_1d(w_base1, n0 + 1 < N, k_offs, K, MAIN_EVEN, EVEN_N) * x0
            else:
                x1 = _load_vec_f32(x_batch + k64, k_offs, K, MAIN_EVEN, "evict_last")
                x2 = _load_vec_f32(x_batch + 2 * k64, k_offs, K, MAIN_EVEN, "evict_last") if M_ROWS >= 3 else x0
                x3 = _load_vec_f32(x_batch + 3 * k64, k_offs, K, MAIN_EVEN, "evict_last") if M_ROWS >= 4 else x0
                w0 = _load_w_1d(w_base0, n0 < N, k_offs, K, MAIN_EVEN, EVEN_N)
                a0 += w0 * x0
                a1 += w0 * x1
                if M_ROWS >= 3:
                    a2 += w0 * x2
                if M_ROWS >= 4:
                    a3 += w0 * x3

    if M_ROWS == 1:
        out = tl.sum(a0, axis=0) if BN == 1 else tl.sum(tl.join(a0, a1), axis=0)
        if BK_TAIL > 0:
            kt_offs = k_main_end + tl.arange(0, BK_TAIL)
            xt = _load_vec_f32(x_batch, kt_offs, K, EVEN_TAIL, "evict_last")
            wt0 = _load_w_1d(w_base0, n0 < N, kt_offs, K, EVEN_TAIL, EVEN_N) * xt
            if BN == 1:
                out += tl.sum(wt0, axis=0)
            else:
                wt1 = _load_w_1d(w_base1, n0 + 1 < N, kt_offs, K, EVEN_TAIL, EVEN_N) * xt
                out += tl.sum(tl.join(wt0, wt1), axis=0)
        if BN == 1:
            if EVEN_N or (n0 < N):
                if HAS_BIAS:
                    out += tl.load(bias_batch + n0).to(tl.float32)
                tl.store(y_batch + n0, out.to(y_batch.dtype.element_ty))
        else:
            n_offs = n0 + tl.arange(0, 2)
            if HAS_BIAS:
                out += _load_vec_f32(bias_batch, n_offs, N, EVEN_N, "")
            if EVEN_N:
                tl.store(y_batch + n_offs, out.to(y_batch.dtype.element_ty))
            else:
                tl.store(y_batch + n_offs, out.to(y_batch.dtype.element_ty), mask=n_offs < N)
    else:
        _finish_mrow(
            a0,
            a1,
            a2,
            a3,
            w_base0,
            n0 < N,
            n0,
            x_batch,
            bias_batch,
            y_batch,
            K,
            k64,
            n64,
            k_main_end,
            M_ROWS,
            BK,
            BK_TAIL,
            EVEN_TAIL,
            EVEN_N,
            HAS_BIAS,
        )
