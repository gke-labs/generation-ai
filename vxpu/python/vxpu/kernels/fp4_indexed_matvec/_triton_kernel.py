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

"""Triton CUDA kernel for vxpu::fp4_indexed_matvec."""

import triton
import triton.language as tl


@triton.jit
def _decode_lo_f32(b32):
    """Decodes low 4-bit E2M1 nibbles to exact float32 via subnormal scaling.

    Placing sign at bit 31 and the 3 magnitude bits into bits 24..22 yields
    E2M1 * 2^-126 for all 16 codes, including 0.0 and subnormal +-0.5. One
    multiply by 2^126 restores the exact IEEE-754 float32 value without branches.
    """
    return (((b32 & 0x08) << 28) | ((b32 & 0x07) << 22)).to(tl.float32, bitcast=True) * 8.507059173023462e+37


@triton.jit
def _decode_hi_f32(b32):
    """Decodes high 4-bit E2M1 nibbles to exact float32 via subnormal scaling."""
    return (((b32 & 0x80) << 24) | ((b32 & 0x70) << 18)).to(tl.float32, bitcast=True) * 8.507059173023462e+37


@triton.jit
def _decode_scale(raw_s, IS_E8M0: tl.constexpr):
    """Converts loaded scale values (uint8 UE8M0 bytes or float) to float32."""
    if IS_E8M0:
        e = raw_s.to(tl.uint32)
        sc = tl.where(e == 0, 5.877471754111438e-39, (e << 23).to(tl.float32, bitcast=True))
        return tl.where(e == 255, float("nan"), sc)
    return raw_s.to(tl.float32)


@triton.jit
def _fma8_e2m1_bf16_f32(w_i32, xu0, xu1, xu2, xu3, acc_in):
    """Accumulates 8 exact float32 FMAs between 8 packed E2M1 nibbles and 8 packed bf16 inputs.

    Decodes 4 pairs of E2M1 nibbles via fp16x2 subnormal scaling (2^14 = 0x74007400)
    to balance INT32, FP16x2, XU (cvt.f32.f16), and FP32 FMA pipes while producing
    bit-exact float32 weights and exact float32 accumulation across the full bf16 range.
    """
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 s, m, p, c, x0, x1;
            .reg .b16 h0, h1;
            .reg .f32 w0, w1, acc;
            mov.b32 c, 0x74007400;
            mov.f32 acc, $6;

            shl.b32 s, $1, 12; shl.b32 m, $1, 9;
            and.b32 s, s, 0x80008000; lop3.b32 p, s, m, 0x0E000E00, 0xF8;
            mul.rn.f16x2 p, p, c; mov.b32 {h0, h1}, p;
            cvt.f32.f16 w0, h0; cvt.f32.f16 w1, h1;
            shl.b32 x0, $2, 16; shl.b32 x1, $4, 16;
            fma.rn.f32 acc, w0, x0, acc; fma.rn.f32 acc, w1, x1, acc;

            shl.b32 s, $1, 8; shl.b32 m, $1, 5;
            and.b32 s, s, 0x80008000; lop3.b32 p, s, m, 0x0E000E00, 0xF8;
            mul.rn.f16x2 p, p, c; mov.b32 {h0, h1}, p;
            cvt.f32.f16 w0, h0; cvt.f32.f16 w1, h1;
            and.b32 x0, $2, 0xFFFF0000; and.b32 x1, $4, 0xFFFF0000;
            fma.rn.f32 acc, w0, x0, acc; fma.rn.f32 acc, w1, x1, acc;

            shl.b32 s, $1, 4; shl.b32 m, $1, 1;
            and.b32 s, s, 0x80008000; lop3.b32 p, s, m, 0x0E000E00, 0xF8;
            mul.rn.f16x2 p, p, c; mov.b32 {h0, h1}, p;
            cvt.f32.f16 w0, h0; cvt.f32.f16 w1, h1;
            shl.b32 x0, $3, 16; shl.b32 x1, $5, 16;
            fma.rn.f32 acc, w0, x0, acc; fma.rn.f32 acc, w1, x1, acc;

            and.b32 s, $1, 0x80008000; shr.b32 m, $1, 3;
            lop3.b32 p, s, m, 0x0E000E00, 0xF8;
            mul.rn.f16x2 p, p, c; mov.b32 {h0, h1}, p;
            cvt.f32.f16 w0, h0; cvt.f32.f16 w1, h1;
            and.b32 x0, $3, 0xFFFF0000; and.b32 x1, $5, 0xFFFF0000;
            fma.rn.f32 acc, w0, x0, acc; fma.rn.f32 $0, w1, x1, acc;
        }
        """,
        constraints="=f,r,r,r,r,r,f",
        args=[w_i32, xu0, xu1, xu2, xu3, acc_in],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _load_v4_i32(ptr, mask, EVEN: tl.constexpr, EVICT: tl.constexpr, N_THREADS: tl.constexpr):
    """Loads 4 contiguous int32 words per thread as a 128-bit vector load."""
    offs = ptr[:, None] + tl.arange(0, 4)[None, :]
    if EVEN:
        v = tl.load(offs, eviction_policy=EVICT)
    else:
        v = tl.load(offs, mask=mask[:, None], other=0, eviction_policy=EVICT)
    ve, vo = tl.split(tl.reshape(v, (N_THREADS, 2, 2)))
    v0, v2 = tl.split(ve)
    v1, v3 = tl.split(vo)
    return v0, v1, v2, v3


@triton.jit
def _step_blk32(
    w_e,
    s_e,
    stride_wn_i32,
    stride_sn,
    row_idx,
    N,
    ks_idx,
    num_blocks,
    u00, u01, u02, u03, u04, u05, u06, u07,
    u08, u09, u10, u11, u12, u13, u14, u15,
    N_THREADS: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes one scaled 32-element FP4 block dot product per thread for one row group."""
    w_ptr_row = w_e + row_idx * stride_wn_i32 + ks_idx * 4
    s_ptr_row = s_e + row_idx * stride_sn + ks_idx
    if EVEN_K and EVEN_N:
        m = tl.full((N_THREADS,), True, dtype=tl.int1)
        w0, w1, w2, w3 = _load_v4_i32(w_ptr_row, m, True, "", N_THREADS)
        raw_s = tl.load(s_ptr_row)
    elif EVEN_K:
        m = row_idx < N
        w0, w1, w2, w3 = _load_v4_i32(w_ptr_row, m, False, "", N_THREADS)
        raw_s = tl.load(s_ptr_row, mask=m, other=0)
    elif EVEN_N:
        m = ks_idx < num_blocks
        w0, w1, w2, w3 = _load_v4_i32(w_ptr_row, m, False, "", N_THREADS)
        raw_s = tl.load(s_ptr_row, mask=m, other=0)
    else:
        m = (row_idx < N) & (ks_idx < num_blocks)
        w0, w1, w2, w3 = _load_v4_i32(w_ptr_row, m, False, "", N_THREADS)
        raw_s = tl.load(s_ptr_row, mask=m, other=0)
    sc = _decode_scale(raw_s, IS_E8M0)
    z = tl.zeros((N_THREADS,), dtype=tl.float32)
    acc = _fma8_e2m1_bf16_f32(w0, u00, u01, u02, u03, z)
    acc = _fma8_e2m1_bf16_f32(w1, u04, u05, u06, u07, acc)
    acc = _fma8_e2m1_bf16_f32(w2, u08, u09, u10, u11, acc)
    acc = _fma8_e2m1_bf16_f32(w3, u12, u13, u14, u15, acc)
    return acc * sc


@triton.jit
def fp4_indexed_matvec_blk32_kernel(
    x_i32_ptr,
    w_i32_ptr,
    s_ptr,
    idx_ptr,
    y_ptr,
    E,
    N,
    num_blocks,
    top_k,
    stride_xm_i32,
    stride_xr_i32,
    stride_we_i32,
    stride_wn_i32,
    stride_se,
    stride_sn,
    W_ROWS: tl.constexpr,
    UNROLL_N: tl.constexpr,
    S_PER_BK: tl.constexpr,
    S_TAIL: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes block_size=32 bfloat16 FP4 indexed matvec with one thread per 32-element block.

    Assigns N_THREADS = W_ROWS * S_PER_BK threads across W_ROWS parallel rows and S_PER_BK
    scale blocks per K-step, unrolling UNROLL_N row groups to reuse x in registers. Each
    thread issues one 128-bit weight load per row and finishes its 32-element block with
    zero inner-loop reductions or shared-memory broadcasts. When S_TAIL > 0 (requiring
    S_PER_BK == UNROLL_N * S_TAIL), one final pass distributes all BN = W_ROWS * UNROLL_N
    rows across S_TAIL remaining blocks at full thread utilization.
    """
    N_THREADS: tl.constexpr = W_ROWS * S_PER_BK
    BN: tl.constexpr = W_ROWS * UNROLL_N
    pid = tl.program_id(0).to(tl.int64)
    n_blocks = (N + BN - 1) // BN
    pid_n = pid % n_blocks
    p = pid // n_blocks
    m_idx = p // top_k
    r_idx = p % top_k

    e = tl.load(idx_ptr + p).to(tl.int64)
    e = tl.minimum(tl.maximum(e, 0), E - 1)

    n0 = pid_n * BN
    tid = tl.arange(0, N_THREADS)
    w_row = tid // S_PER_BK
    s_lane = tid % S_PER_BK

    w_e = w_i32_ptr + e * stride_we_i32
    s_e = s_ptr + e * stride_se
    x_base = x_i32_ptr + m_idx * stride_xm_i32 + r_idx * stride_xr_i32

    s_main_end = (num_blocks // S_PER_BK) * S_PER_BK if S_TAIL > 0 else num_blocks
    MAIN_EVEN: tl.constexpr = EVEN_K or (S_TAIL > 0)

    a0 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a1 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a2 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a3 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a4 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a5 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a6 = tl.zeros((N_THREADS,), dtype=tl.float32)
    a7 = tl.zeros((N_THREADS,), dtype=tl.float32)

    for ks_start in range(0, s_main_end, S_PER_BK):
        ks_idx = ks_start + s_lane
        m_x = ks_idx < num_blocks
        xb = x_base + ks_idx * 16
        u00, u01, u02, u03 = _load_v4_i32(xb + 0, m_x, MAIN_EVEN, "evict_last", N_THREADS)
        u04, u05, u06, u07 = _load_v4_i32(xb + 4, m_x, MAIN_EVEN, "evict_last", N_THREADS)
        u08, u09, u10, u11 = _load_v4_i32(xb + 8, m_x, MAIN_EVEN, "evict_last", N_THREADS)
        u12, u13, u14, u15 = _load_v4_i32(xb + 12, m_x, MAIN_EVEN, "evict_last", N_THREADS)

        a0 += _step_blk32(
            w_e, s_e, stride_wn_i32, stride_sn, n0 + w_row, N, ks_idx, num_blocks,
            u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
            N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
        )
        if UNROLL_N >= 2:
            a1 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
        if UNROLL_N >= 4:
            a2 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 2 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            a3 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 3 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
        if UNROLL_N >= 8:
            a4 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 4 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            a5 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 5 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            a6 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 6 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            a7 += _step_blk32(
                w_e, s_e, stride_wn_i32, stride_sn, n0 + 7 * W_ROWS + w_row, N, ks_idx, num_blocks,
                u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
                N_THREADS, IS_E8M0, MAIN_EVEN, EVEN_N,
            )

    o0 = tl.sum(tl.reshape(a0, (W_ROWS, S_PER_BK)), axis=1)
    if UNROLL_N >= 2:
        o1 = tl.sum(tl.reshape(a1, (W_ROWS, S_PER_BK)), axis=1)
    if UNROLL_N >= 4:
        o2 = tl.sum(tl.reshape(a2, (W_ROWS, S_PER_BK)), axis=1)
        o3 = tl.sum(tl.reshape(a3, (W_ROWS, S_PER_BK)), axis=1)
    if UNROLL_N >= 8:
        o4 = tl.sum(tl.reshape(a4, (W_ROWS, S_PER_BK)), axis=1)
        o5 = tl.sum(tl.reshape(a5, (W_ROWS, S_PER_BK)), axis=1)
        o6 = tl.sum(tl.reshape(a6, (W_ROWS, S_PER_BK)), axis=1)
        o7 = tl.sum(tl.reshape(a7, (W_ROWS, S_PER_BK)), axis=1)

    if UNROLL_N == 2:
        out_all = tl.reshape(tl.join(o0, o1), (BN,))
    elif UNROLL_N == 4:
        out_all = tl.reshape(tl.join(tl.join(o0, o2), tl.join(o1, o3)), (BN,))
    elif UNROLL_N == 8:
        g0 = tl.join(o0, o4)
        g1 = tl.join(o2, o6)
        g2 = tl.join(o1, o5)
        g3 = tl.join(o3, o7)
        out_all = tl.reshape(tl.join(tl.join(g0, g1), tl.join(g2, g3)), (BN,))
    else:
        out_all = o0

    k_idx = tl.arange(0, BN)
    out_row_local = (k_idx % UNROLL_N) * W_ROWS + (k_idx // UNROLL_N)

    if S_TAIL > 0:
        t_k = tid // S_TAIL
        t_row_local = (t_k % UNROLL_N) * W_ROWS + (t_k // UNROLL_N)
        t_ks = s_main_end + (tid % S_TAIL)
        m_xt = t_ks < num_blocks
        xbt = x_base + t_ks * 16
        u00, u01, u02, u03 = _load_v4_i32(xbt + 0, m_xt, EVEN_TAIL, "evict_last", N_THREADS)
        u04, u05, u06, u07 = _load_v4_i32(xbt + 4, m_xt, EVEN_TAIL, "evict_last", N_THREADS)
        u08, u09, u10, u11 = _load_v4_i32(xbt + 8, m_xt, EVEN_TAIL, "evict_last", N_THREADS)
        u12, u13, u14, u15 = _load_v4_i32(xbt + 12, m_xt, EVEN_TAIL, "evict_last", N_THREADS)
        at = _step_blk32(
            w_e, s_e, stride_wn_i32, stride_sn, n0 + t_row_local, N, t_ks, num_blocks,
            u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15,
            N_THREADS, IS_E8M0, EVEN_TAIL, EVEN_N,
        )
        T_ROWS: tl.constexpr = N_THREADS // S_TAIL
        out_all += tl.sum(tl.reshape(at, (T_ROWS, S_TAIL)), axis=1)

    n_offs = n0 + out_row_local
    if EVEN_N:
        tl.store(y_ptr + p * N + n_offs, out_all.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_ptr + p * N + n_offs, out_all.to(y_ptr.dtype.element_ty), mask=n_offs < N)


@triton.jit
def _load_xw_tile(
    x_base,
    w_base,
    n_mask,
    k_start,
    K,
    k_half,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Loads one activation and packed-FP4 weight tile and decodes E2M1 nibbles to float32."""
    BK_HALF: tl.constexpr = BK // 2
    k_offs = k_start + tl.arange(0, BK)
    kb_offs = (k_start // 2) + tl.arange(0, BK_HALF)

    if EVEN_K:
        x_vec = tl.load(x_base + k_offs, eviction_policy="evict_last").to(tl.float32)
    else:
        x_vec = tl.load(
            x_base + k_offs, mask=k_offs < K, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
    x_lo, x_hi = tl.split(tl.reshape(x_vec, (BK_HALF, 2)))

    if EVEN_K and EVEN_N:
        b = tl.load(w_base + kb_offs[None, :]).to(tl.uint32)
    elif EVEN_K:
        b = tl.load(w_base + kb_offs[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    else:
        b = tl.load(
            w_base + kb_offs[None, :], mask=n_mask[:, None] & (kb_offs[None, :] < k_half), other=0
        ).to(tl.uint32)

    return x_lo, x_hi, _decode_lo_f32(b), _decode_hi_f32(b)


@triton.jit
def _mode0_tile(
    x_base,
    w_base,
    s_base,
    n_mask,
    k_start,
    K,
    k_half,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes scaled per-block dot products (BN, BK // BLOCK_SIZE) for one K tile."""
    S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
    BS_HALF: tl.constexpr = BLOCK_SIZE // 2
    ks_offs = (k_start // BLOCK_SIZE) + tl.arange(0, S_PER_BK)

    x_lo, x_hi, w_lo, w_hi = _load_xw_tile(x_base, w_base, n_mask, k_start, K, k_half, BK, EVEN_K, EVEN_N)
    if EVEN_K and EVEN_N:
        raw_s = tl.load(s_base + ks_offs[None, :])
    elif EVEN_K:
        raw_s = tl.load(s_base + ks_offs[None, :], mask=n_mask[:, None], other=0)
    else:
        raw_s = tl.load(
            s_base + ks_offs[None, :], mask=n_mask[:, None] & (ks_offs[None, :] < num_blocks), other=0
        )

    sc = _decode_scale(raw_s, IS_E8M0)
    pair_dot = w_lo * x_lo[None, :] + w_hi * x_hi[None, :]
    block_dot = tl.sum(tl.reshape(pair_dot, (BN, S_PER_BK, BS_HALF)), axis=2)
    return block_dot * sc


@triton.jit
def fp4_indexed_matvec_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    idx_ptr,
    y_ptr,
    E,
    N,
    K,
    num_blocks,
    top_k,
    stride_xm,
    stride_xr,
    stride_we,
    stride_wn,
    stride_se,
    stride_sn,
    BLOCK_SIZE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    IS_E8M0: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes y[m, r] = dequant(w[clamp(idx[m, r], 0, E - 1)], s) @ x[m or m, r] in registers.

    SCALE_MODE controls block-scale alignment with BK (a power of two >= 16):
      0: BLOCK_SIZE < BK and BK % BLOCK_SIZE == 0 and BLOCK_SIZE % 2 == 0 (pre-scale block reduction)
      1: BLOCK_SIZE % BK == 0 (single scale per row per K tile)
      2: general fallback for arbitrary block sizes dividing K
    """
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

    k_half = K // 2
    w_base = w_ptr + e * stride_we + n_offs[:, None] * stride_wn
    s_base = s_ptr + e * stride_se + n_offs[:, None] * stride_sn
    s_row_base = s_ptr + e * stride_se + n_offs * stride_sn
    x_base = x_ptr + m_idx * stride_xm + r_idx * stride_xr

    if SCALE_MODE == 0:
        S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
        k_main_end = (K // BK) * BK if BK_TAIL > 0 else K
        acc_s = tl.zeros((BN, S_PER_BK), dtype=tl.float32)

        for k_start in range(0, k_main_end, BK):
            acc_s += _mode0_tile(
                x_base, w_base, s_base, n_mask, k_start, K, k_half, num_blocks,
                BLOCK_SIZE, BN, BK, IS_E8M0, EVEN_K or (BK_TAIL > 0), EVEN_N,
            )

        out = tl.sum(acc_s, axis=1)
        if BK_TAIL > 0:
            tail_s = _mode0_tile(
                x_base, w_base, s_base, n_mask, k_main_end, K, k_half, num_blocks,
                BLOCK_SIZE, BN, BK_TAIL, IS_E8M0, EVEN_TAIL, EVEN_N,
            )
            out += tl.sum(tail_s, axis=1)
    elif SCALE_MODE == 1:
        out = tl.zeros((BN,), dtype=tl.float32)

        for k_start in range(0, K, BK):
            x_lo, x_hi, w_lo, w_hi = _load_xw_tile(
                x_base, w_base, n_mask, k_start, K, k_half, BK, EVEN_K, EVEN_N
            )
            ks_idx = k_start // BLOCK_SIZE
            if EVEN_K and EVEN_N:
                raw_s = tl.load(s_row_base + ks_idx)
            elif EVEN_K:
                raw_s = tl.load(s_row_base + ks_idx, mask=n_mask, other=0)
            else:
                raw_s = tl.load(s_row_base + ks_idx, mask=n_mask & (ks_idx < num_blocks), other=0)
            sc = _decode_scale(raw_s, IS_E8M0)
            out += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1) * sc
    else:
        BK_HALF: tl.constexpr = BK // 2
        kb_range = tl.arange(0, BK_HALF)
        out = tl.zeros((BN,), dtype=tl.float32)

        for k_start in range(0, K, BK):
            x_lo, x_hi, w_lo, w_hi = _load_xw_tile(
                x_base, w_base, n_mask, k_start, K, k_half, BK, False, False
            )
            kb_offs = (k_start // 2) + kb_range
            w_mask = n_mask[:, None] & (kb_offs[None, :] < k_half)
            ks_lo = (2 * kb_offs) // BLOCK_SIZE
            ks_hi = (2 * kb_offs + 1) // BLOCK_SIZE
            s_lo = _decode_scale(
                tl.load(s_base + ks_lo[None, :], mask=w_mask & (ks_lo[None, :] < num_blocks), other=0),
                IS_E8M0,
            )
            s_hi = _decode_scale(
                tl.load(s_base + ks_hi[None, :], mask=w_mask & (ks_hi[None, :] < num_blocks), other=0),
                IS_E8M0,
            )
            out += tl.sum((w_lo * s_lo) * x_lo[None, :] + (w_hi * s_hi) * x_hi[None, :], axis=1)

    tl.store(y_ptr + p * N + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)
