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

"""Triton JIT kernels for fused Hyper-Connection RMS norm, linear projection, and Sinkhorn split."""

import triton
import triton.language as tl


@triton.jit
def _rcp_fast(x):
    """Computes an approximate float32 reciprocal using a single SFU instruction."""
    return tl.inline_asm_elementwise(
        asm="rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sigmoid_fast(x):
    """Computes float32 sigmoid using fast SFU reciprocal instead of full IEEE division."""
    return _rcp_fast(1.0 + tl.exp(-x))


@triton.jit
def _load_vec_f32(ptr, offs, lim, EVEN: tl.constexpr, EVICT: tl.constexpr):
    """Loads a 1D vector as float32 with optional tail masking and cache policy."""
    if EVEN:
        return tl.load(ptr + offs, eviction_policy=EVICT).to(tl.float32)
    return tl.load(ptr + offs, mask=offs < lim, other=0.0, eviction_policy=EVICT).to(tl.float32)


@triton.jit
def _load_w_1d(ptr, row_valid, offs, lim, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads one 1D streaming weight row slice as float32 without polluting L2."""
    if EVEN_K and EVEN_N:
        return tl.load(ptr + offs, eviction_policy="evict_first").to(tl.float32)
    if EVEN_K:
        return tl.load(ptr + offs, mask=row_valid, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
    return tl.load(
        ptr + offs, mask=row_valid & (offs < lim), other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)


@triton.jit
def _load_norm_scales(
    partial_sq_ptr,
    scale_ptr,
    row,
    inv_k_f32,
    norm_eps_f32,
    SPLIT_K: tl.constexpr,
    SK_PAD: tl.constexpr,
):
    """Reduces partial sum-of-squares across SPLIT_K and returns rsqrt-scaled (s0, s1, s2)."""
    if SPLIT_K == 1:
        sq_sum = tl.load(partial_sq_ptr + row).to(tl.float32)
    else:
        sk_offs = tl.arange(0, SK_PAD)
        if SPLIT_K == SK_PAD:
            sq_vals = tl.load(partial_sq_ptr + row * SPLIT_K + sk_offs).to(tl.float32)
        else:
            sq_vals = tl.load(
                partial_sq_ptr + row * SPLIT_K + sk_offs, mask=sk_offs < SPLIT_K, other=0.0
            ).to(tl.float32)
        sq_sum = tl.sum(sq_vals, axis=0)
    rsqrt = tl.rsqrt(sq_sum * inv_k_f32 + norm_eps_f32)
    s0 = tl.load(scale_ptr).to(tl.float32) * rsqrt
    s1 = tl.load(scale_ptr + 1).to(tl.float32) * rsqrt
    s2 = tl.load(scale_ptr + 2).to(tl.float32) * rsqrt
    return s0, s1, s2


@triton.jit
def hc_mixes_proj_norm_kernel(
    x_ptr,
    w_ptr,
    partial_mixes_ptr,
    partial_sq_ptr,
    K,
    MIX_HC,
    k_chunk,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    """Computes split-K hc_fn dot products and partial sum-of-squares for RMS normalization."""
    row = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)

    k64 = tl.cast(K, tl.int64)
    mix64 = tl.cast(MIX_HC, tl.int64)
    n0 = pid_n * BN
    k_start = tl.program_id(2) * k_chunk
    k_end = tl.minimum(k_start + k_chunk, K)

    x_row = x_ptr + row * k64
    w_base0 = w_ptr + n0 * k64
    w_base1 = w_ptr + (n0 + 1) * k64
    w_base2 = w_ptr + (n0 + 2) * k64
    w_base3 = w_ptr + (n0 + 3) * k64

    v0 = n0 < MIX_HC
    v1 = (n0 + 1) < MIX_HC
    v2 = (n0 + 2) < MIX_HC
    v3 = (n0 + 3) < MIX_HC

    k_arange = tl.arange(0, BK)
    compute_sq = pid_n == 0

    if SINGLE_TILE:
        k_offs = k_start + k_arange
        x_vec = _load_vec_f32(x_row, k_offs, k_end, EVEN_K, "evict_last")
        a0 = _load_w_1d(w_base0, v0, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
        a1 = tl.zeros((BK,), dtype=tl.float32)
        a2 = tl.zeros((BK,), dtype=tl.float32)
        a3 = tl.zeros((BK,), dtype=tl.float32)
        if BN >= 2:
            a1 = _load_w_1d(w_base1, v1, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
        if BN >= 4:
            a2 = _load_w_1d(w_base2, v2, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
            a3 = _load_w_1d(w_base3, v3, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
        sq_acc = tl.zeros((BK,), dtype=tl.float32)
        if compute_sq:
            sq_acc = x_vec * x_vec
    else:
        a0 = tl.zeros((BK,), dtype=tl.float32)
        a1 = tl.zeros((BK,), dtype=tl.float32)
        a2 = tl.zeros((BK,), dtype=tl.float32)
        a3 = tl.zeros((BK,), dtype=tl.float32)
        sq_acc = tl.zeros((BK,), dtype=tl.float32)
        for k_off in range(k_start, k_end, BK):
            k_offs = k_off + k_arange
            x_vec = _load_vec_f32(x_row, k_offs, k_end, EVEN_K, "evict_last")
            if compute_sq:
                sq_acc += x_vec * x_vec
            a0 += _load_w_1d(w_base0, v0, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
            if BN >= 2:
                a1 += _load_w_1d(w_base1, v1, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
            if BN >= 4:
                a2 += _load_w_1d(w_base2, v2, k_offs, k_end, EVEN_K, EVEN_N) * x_vec
                a3 += _load_w_1d(w_base3, v3, k_offs, k_end, EVEN_K, EVEN_N) * x_vec

    pm_base = partial_mixes_ptr + (row * SPLIT_K + pid_k) * mix64
    if BN == 1:
        out0 = tl.sum(a0, axis=0)
        if EVEN_N or v0:
            tl.store(pm_base + n0, out0)
    elif BN == 2:
        out2 = tl.sum(tl.join(a0, a1), axis=0)
        n_offs = n0 + tl.arange(0, 2)
        if EVEN_N:
            tl.store(pm_base + n_offs, out2)
        else:
            tl.store(pm_base + n_offs, out2, mask=n_offs < MIX_HC)
    else:
        out4 = tl.sum(tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BK, 4)), axis=0)
        n_offs = n0 + tl.arange(0, 4)
        if EVEN_N:
            tl.store(pm_base + n_offs, out4)
        else:
            tl.store(pm_base + n_offs, out4, mask=n_offs < MIX_HC)

    if compute_sq:
        tl.store(partial_sq_ptr + row * SPLIT_K + pid_k, tl.sum(sq_acc, axis=0))


@triton.jit
def _dual_sinkhorn_4x4_step(
    a00,
    a01,
    a02,
    a03,
    a10,
    a11,
    a12,
    a13,
    a20,
    a21,
    a22,
    a23,
    a30,
    a31,
    a32,
    a33,
    u0,
    u1,
    u2,
    u3,
    v0,
    v1,
    v2,
    v3,
    hc_eps_f32,
):
    """Performs one row-then-column dual-potential Sinkhorn update for a 4x4 matrix."""
    s0 = (a00 * v0 + a01 * v1) + (a02 * v2 + a03 * v3)
    s1 = (a10 * v0 + a11 * v1) + (a12 * v2 + a13 * v3)
    s2 = (a20 * v0 + a21 * v1) + (a22 * v2 + a23 * v3)
    s3 = (a30 * v0 + a31 * v1) + (a32 * v2 + a33 * v3)
    u0 = u0 * _rcp_fast(u0 * s0 + hc_eps_f32)
    u1 = u1 * _rcp_fast(u1 * s1 + hc_eps_f32)
    u2 = u2 * _rcp_fast(u2 * s2 + hc_eps_f32)
    u3 = u3 * _rcp_fast(u3 * s3 + hc_eps_f32)

    k0 = (a00 * u0 + a10 * u1) + (a20 * u2 + a30 * u3)
    k1 = (a01 * u0 + a11 * u1) + (a21 * u2 + a31 * u3)
    k2 = (a02 * u0 + a12 * u1) + (a22 * u2 + a32 * u3)
    k3 = (a03 * u0 + a13 * u1) + (a23 * u2 + a33 * u3)
    v0 = v0 * _rcp_fast(v0 * k0 + hc_eps_f32)
    v1 = v1 * _rcp_fast(v1 * k1 + hc_eps_f32)
    v2 = v2 * _rcp_fast(v2 * k2 + hc_eps_f32)
    v3 = v3 * _rcp_fast(v3 * k3 + hc_eps_f32)
    return u0, u1, u2, u3, v0, v1, v2, v3


@triton.jit
def _dual_sinkhorn_4x4(
    a00,
    a01,
    a02,
    a03,
    a10,
    a11,
    a12,
    a13,
    a20,
    a21,
    a22,
    a23,
    a30,
    a31,
    a32,
    a33,
    hc_eps_f32,
    ITERS: tl.constexpr,
):
    """Runs registerized 4x4 Sinkhorn-Knopp via dual scaling potentials u and v.

    Absorbs the initial column normalization into A so every column begins with
    unit sum and dual potentials stay bounded even when hc_eps is zero, then
    updates only the 4-element u and v vectors per iteration with zero shuffles.
    """
    m0 = tl.maximum(tl.maximum(a00, a01), tl.maximum(a02, a03))
    m1 = tl.maximum(tl.maximum(a10, a11), tl.maximum(a12, a13))
    m2 = tl.maximum(tl.maximum(a20, a21), tl.maximum(a22, a23))
    m3 = tl.maximum(tl.maximum(a30, a31), tl.maximum(a32, a33))

    a00 = tl.exp(a00 - m0)
    a01 = tl.exp(a01 - m0)
    a02 = tl.exp(a02 - m0)
    a03 = tl.exp(a03 - m0)
    a10 = tl.exp(a10 - m1)
    a11 = tl.exp(a11 - m1)
    a12 = tl.exp(a12 - m1)
    a13 = tl.exp(a13 - m1)
    a20 = tl.exp(a20 - m2)
    a21 = tl.exp(a21 - m2)
    a22 = tl.exp(a22 - m2)
    a23 = tl.exp(a23 - m2)
    a30 = tl.exp(a30 - m3)
    a31 = tl.exp(a31 - m3)
    a32 = tl.exp(a32 - m3)
    a33 = tl.exp(a33 - m3)

    ir0 = _rcp_fast((a00 + a01) + (a02 + a03))
    ir1 = _rcp_fast((a10 + a11) + (a12 + a13))
    ir2 = _rcp_fast((a20 + a21) + (a22 + a23))
    ir3 = _rcp_fast((a30 + a31) + (a32 + a33))

    a00 = a00 * ir0 + hc_eps_f32
    a01 = a01 * ir0 + hc_eps_f32
    a02 = a02 * ir0 + hc_eps_f32
    a03 = a03 * ir0 + hc_eps_f32
    a10 = a10 * ir1 + hc_eps_f32
    a11 = a11 * ir1 + hc_eps_f32
    a12 = a12 * ir1 + hc_eps_f32
    a13 = a13 * ir1 + hc_eps_f32
    a20 = a20 * ir2 + hc_eps_f32
    a21 = a21 * ir2 + hc_eps_f32
    a22 = a22 * ir2 + hc_eps_f32
    a23 = a23 * ir2 + hc_eps_f32
    a30 = a30 * ir3 + hc_eps_f32
    a31 = a31 * ir3 + hc_eps_f32
    a32 = a32 * ir3 + hc_eps_f32
    a33 = a33 * ir3 + hc_eps_f32

    ic0 = _rcp_fast((a00 + a10) + (a20 + a30) + hc_eps_f32)
    ic1 = _rcp_fast((a01 + a11) + (a21 + a31) + hc_eps_f32)
    ic2 = _rcp_fast((a02 + a12) + (a22 + a32) + hc_eps_f32)
    ic3 = _rcp_fast((a03 + a13) + (a23 + a33) + hc_eps_f32)
    a00 = a00 * ic0
    a10 = a10 * ic0
    a20 = a20 * ic0
    a30 = a30 * ic0
    a01 = a01 * ic1
    a11 = a11 * ic1
    a21 = a21 * ic1
    a31 = a31 * ic1
    a02 = a02 * ic2
    a12 = a12 * ic2
    a22 = a22 * ic2
    a32 = a32 * ic2
    a03 = a03 * ic3
    a13 = a13 * ic3
    a23 = a23 * ic3
    a33 = a33 * ic3

    u0 = 1.0
    u1 = 1.0
    u2 = 1.0
    u3 = 1.0
    v0 = 1.0
    v1 = 1.0
    v2 = 1.0
    v3 = 1.0

    if ITERS <= 24:
        for _ in tl.static_range(ITERS - 1):
            u0, u1, u2, u3, v0, v1, v2, v3 = _dual_sinkhorn_4x4_step(
                a00,
                a01,
                a02,
                a03,
                a10,
                a11,
                a12,
                a13,
                a20,
                a21,
                a22,
                a23,
                a30,
                a31,
                a32,
                a33,
                u0,
                u1,
                u2,
                u3,
                v0,
                v1,
                v2,
                v3,
                hc_eps_f32,
            )
    else:
        for _ in range(ITERS - 1):
            u0, u1, u2, u3, v0, v1, v2, v3 = _dual_sinkhorn_4x4_step(
                a00,
                a01,
                a02,
                a03,
                a10,
                a11,
                a12,
                a13,
                a20,
                a21,
                a22,
                a23,
                a30,
                a31,
                a32,
                a33,
                u0,
                u1,
                u2,
                u3,
                v0,
                v1,
                v2,
                v3,
                hc_eps_f32,
            )

    return (
        u0 * (v0 * a00),
        u0 * (v1 * a01),
        u0 * (v2 * a02),
        u0 * (v3 * a03),
        u1 * (v0 * a10),
        u1 * (v1 * a11),
        u1 * (v2 * a12),
        u1 * (v3 * a13),
        u2 * (v0 * a20),
        u2 * (v1 * a21),
        u2 * (v2 * a22),
        u2 * (v3 * a23),
        u3 * (v0 * a30),
        u3 * (v1 * a31),
        u3 * (v2 * a32),
        u3 * (v3 * a33),
    )


@triton.jit
def hc_mixes_reduce_sinkhorn_4_kernel(
    partial_mixes_ptr,
    partial_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    inv_k,
    norm_eps,
    hc_eps,
    SPLIT_K: tl.constexpr,
    SK_PAD: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Specialized HC=4 split-K reduction and registerized dual-potential Sinkhorn-Knopp."""
    row = tl.program_id(0).to(tl.int64)
    inv_k_f32 = tl.cast(inv_k, tl.float32)
    norm_eps_f32 = tl.cast(norm_eps, tl.float32)
    hc_eps_f32 = tl.cast(hc_eps, tl.float32)

    s0, s1, s2 = _load_norm_scales(
        partial_sq_ptr, scale_ptr, row, inv_k_f32, norm_eps_f32, SPLIT_K, SK_PAD
    )

    pm_row = partial_mixes_ptr + row * (SPLIT_K * 24)
    col = tl.arange(0, 32)
    col_mask = col < 24

    if SPLIT_K == 1:
        mix32 = tl.load(pm_row + col, mask=col_mask, other=0.0).to(tl.float32)
    elif SPLIT_K <= 32:
        sk_offs = tl.arange(0, SK_PAD)
        pm_sk = pm_row + sk_offs[:, None] * 24 + col[None, :]
        if SPLIT_K == SK_PAD:
            pm_vals = tl.load(pm_sk, mask=col_mask[None, :], other=0.0).to(tl.float32)
        else:
            pm_vals = tl.load(
                pm_sk, mask=(sk_offs < SPLIT_K)[:, None] & col_mask[None, :], other=0.0
            ).to(tl.float32)
        mix32 = tl.sum(pm_vals, axis=0)
    else:
        acc = tl.zeros((8, 32), dtype=tl.float32)
        sk8 = tl.arange(0, 8)
        for sk0 in range(0, SPLIT_K, 8):
            chunk_sk = sk0 + sk8
            pm_chunk = pm_row + chunk_sk[:, None] * 24 + col[None, :]
            if SPLIT_K % 8 == 0:
                acc += tl.load(pm_chunk, mask=col_mask[None, :], other=0.0).to(tl.float32)
            else:
                acc += tl.load(
                    pm_chunk, mask=(chunk_sk < SPLIT_K)[:, None] & col_mask[None, :], other=0.0
                ).to(tl.float32)
        mix32 = tl.sum(acc, axis=0)

    base32 = tl.load(base_ptr + col, mask=col_mask, other=0.0).to(tl.float32)
    sc32 = tl.where(col < 4, s0, tl.where(col < 8, s1, s2))
    val32 = mix32 * sc32 + base32

    lo16, hi16 = tl.split(tl.trans(tl.reshape(val32, (2, 16))))
    lo8, comb_lo8 = tl.split(tl.trans(tl.reshape(lo16, (2, 8))))
    comb_hi8, _ = tl.split(tl.trans(tl.reshape(hi16, (2, 8))))
    v_pre, v_post = tl.split(tl.trans(tl.reshape(lo8, (2, 4))))

    r4 = tl.arange(0, 4)
    tl.store(pre_ptr + row * 4 + r4, _sigmoid_fast(v_pre) + hc_eps_f32)
    tl.store(post_ptr + row * 4 + r4, 2.0 * _sigmoid_fast(v_post))

    r0_v, r1_v = tl.split(tl.trans(tl.reshape(comb_lo8, (2, 4))))
    r2_v, r3_v = tl.split(tl.trans(tl.reshape(comb_hi8, (2, 4))))
    r0a, r0b = tl.split(tl.trans(tl.reshape(r0_v, (2, 2))))
    a00, a01 = tl.split(r0a)
    a02, a03 = tl.split(r0b)
    r1a, r1b = tl.split(tl.trans(tl.reshape(r1_v, (2, 2))))
    a10, a11 = tl.split(r1a)
    a12, a13 = tl.split(r1b)
    r2a, r2b = tl.split(tl.trans(tl.reshape(r2_v, (2, 2))))
    a20, a21 = tl.split(r2a)
    a22, a23 = tl.split(r2b)
    r3a, r3b = tl.split(tl.trans(tl.reshape(r3_v, (2, 2))))
    a30, a31 = tl.split(r3a)
    a32, a33 = tl.split(r3b)

    (
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
    ) = _dual_sinkhorn_4x4(
        a00,
        a01,
        a02,
        a03,
        a10,
        a11,
        a12,
        a13,
        a20,
        a21,
        a22,
        a23,
        a30,
        a31,
        a32,
        a33,
        hc_eps_f32,
        ITERS,
    )

    out_r0 = tl.reshape(tl.trans(tl.join(tl.join(c00, c01), tl.join(c02, c03))), (4,))
    out_r1 = tl.reshape(tl.trans(tl.join(tl.join(c10, c11), tl.join(c12, c13))), (4,))
    out_r2 = tl.reshape(tl.trans(tl.join(tl.join(c20, c21), tl.join(c22, c23))), (4,))
    out_r3 = tl.reshape(tl.trans(tl.join(tl.join(c30, c31), tl.join(c32, c33))), (4,))
    out_lo = tl.reshape(tl.trans(tl.join(out_r0, out_r1)), (8,))
    out_hi = tl.reshape(tl.trans(tl.join(out_r2, out_r3)), (8,))
    out16 = tl.reshape(tl.trans(tl.join(out_lo, out_hi)), (16,))
    tl.store(comb_ptr + row * 16 + tl.arange(0, 16), out16)


@triton.jit
def _load_reduce_partial(
    pm_row,
    offs,
    mask,
    MIX_HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SK_PAD: tl.constexpr,
    UNMASKED: tl.constexpr,
):
    """Loads one slice from partial_mixes_ptr and reduces across SPLIT_K splits in float32."""
    if SPLIT_K == 1:
        if UNMASKED:
            return tl.load(pm_row + offs).to(tl.float32)
        return tl.load(pm_row + offs, mask=mask, other=0.0).to(tl.float32)
    sk_offs = tl.arange(0, SK_PAD)
    pm_sk = pm_row + sk_offs[:, None] * MIX_HC + offs[None, :]
    if UNMASKED and (SPLIT_K == SK_PAD):
        return tl.sum(tl.load(pm_sk).to(tl.float32), axis=0)
    full_mask = (sk_offs < SPLIT_K)[:, None] & mask[None, :]
    return tl.sum(tl.load(pm_sk, mask=full_mask, other=0.0).to(tl.float32), axis=0)


@triton.jit
def hc_mixes_reduce_sinkhorn_kernel(
    partial_mixes_ptr,
    partial_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    inv_k,
    norm_eps,
    hc_eps,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SK_PAD: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Reduces split-K dot products and sum-of-squares, applies rsqrt, and runs Sinkhorn-Knopp."""
    row = tl.program_id(0).to(tl.int64)
    MIX_HC: tl.constexpr = (2 + HC) * HC
    HC_SQ_PAD: tl.constexpr = HC_PAD * HC_PAD
    IS_POW2: tl.constexpr = HC == HC_PAD

    # Fix Python float scalars to fp32 so Inductor-traced fp64 arguments match eager fp32 math.
    inv_k_f32 = tl.cast(inv_k, tl.float32)
    norm_eps_f32 = tl.cast(norm_eps, tl.float32)
    hc_eps_f32 = tl.cast(hc_eps, tl.float32)

    s0, s1, s2 = _load_norm_scales(
        partial_sq_ptr, scale_ptr, row, inv_k_f32, norm_eps_f32, SPLIT_K, SK_PAD
    )

    pm_row = partial_mixes_ptr + row * (SPLIT_K * MIX_HC)
    r = tl.arange(0, HC_PAD)
    r_mask = r < HC

    m_pre = _load_reduce_partial(pm_row, r, r_mask, MIX_HC, SPLIT_K, SK_PAD, IS_POW2)
    m_post = _load_reduce_partial(pm_row, HC + r, r_mask, MIX_HC, SPLIT_K, SK_PAD, IS_POW2)

    if IS_POW2:
        b_pre = tl.load(base_ptr + r).to(tl.float32)
        b_post = tl.load(base_ptr + HC + r).to(tl.float32)
    else:
        b_pre = tl.load(base_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
        b_post = tl.load(base_ptr + HC + r, mask=r_mask, other=0.0).to(tl.float32)

    pre = _sigmoid_fast(m_pre * s0 + b_pre) + hc_eps_f32
    post = 2.0 * _sigmoid_fast(m_post * s1 + b_post)

    if IS_POW2:
        tl.store(pre_ptr + row * HC + r, pre)
        tl.store(post_ptr + row * HC + r, post)
    else:
        tl.store(pre_ptr + row * HC + r, pre, mask=r_mask)
        tl.store(post_ptr + row * HC + r, post, mask=r_mask)

    flat = tl.arange(0, HC_SQ_PAD)
    ci = flat // HC_PAD
    cj = flat % HC_PAD
    c_flat_mask = (ci < HC) & (cj < HC)
    c_offs = 2 * HC + ci * HC + cj

    m_comb = _load_reduce_partial(pm_row, c_offs, c_flat_mask, MIX_HC, SPLIT_K, SK_PAD, IS_POW2)

    ij = r[:, None] * HC + r[None, :]
    if IS_POW2:
        b_comb = tl.load(base_ptr + c_offs).to(tl.float32)
        c = tl.reshape(m_comb * s2 + b_comb, (HC_PAD, HC_PAD))
        c = tl.exp(c - tl.max(c, axis=1)[:, None])
        c = c * _rcp_fast(tl.sum(c, axis=1)[:, None]) + hc_eps_f32
        c = c * _rcp_fast(tl.sum(c, axis=0)[None, :] + hc_eps_f32)
        for _ in tl.static_range(ITERS - 1):
            c = c * _rcp_fast(tl.sum(c, axis=1)[:, None] + hc_eps_f32)
            c = c * _rcp_fast(tl.sum(c, axis=0)[None, :] + hc_eps_f32)
        tl.store(comb_ptr + row * (HC * HC) + ij, c)
    else:
        b_comb = tl.load(base_ptr + c_offs, mask=c_flat_mask, other=0.0).to(tl.float32)
        c_mask = r_mask[:, None] & r_mask[None, :]
        c = tl.reshape(m_comb * s2 + b_comb, (HC_PAD, HC_PAD))
        c_for_max = tl.where(c_mask, c, float("-inf"))
        row_max = tl.where(r_mask, tl.max(c_for_max, axis=1), 0.0)
        e = tl.where(c_mask, tl.exp(tl.where(c_mask, c - row_max[:, None], 0.0)), 0.0)
        row_sum = tl.where(r_mask, tl.sum(e, axis=1), 1.0)
        c = tl.where(c_mask, e * _rcp_fast(row_sum[:, None]) + hc_eps_f32, 0.0)
        col_sum = tl.where(r_mask, tl.sum(c, axis=0) + hc_eps_f32, 1.0)
        c = tl.where(c_mask, c * _rcp_fast(col_sum[None, :]), 0.0)
        for _ in tl.static_range(ITERS - 1):
            row_sum = tl.where(r_mask, tl.sum(c, axis=1) + hc_eps_f32, 1.0)
            c = tl.where(c_mask, c * _rcp_fast(row_sum[:, None]), 0.0)
            col_sum = tl.where(r_mask, tl.sum(c, axis=0) + hc_eps_f32, 1.0)
            c = tl.where(c_mask, c * _rcp_fast(col_sum[None, :]), 0.0)
        tl.store(comb_ptr + row * (HC * HC) + ij, c, mask=c_mask)
