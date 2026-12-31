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
def _u32_dot8_f32(w_i32, x0, x4, x1, x5, x2, x6, x3, x7):
    """Decodes 8 packed E2M1 nibbles in one 32-bit word and dots them with 8 float32 inputs.

    Each pair of nibbles separated by 16 bits shares the same shift offsets into a packed
    bfloat16x2 register containing E2M1 * 2^-126. Multiplying by 2^126 with fma.rn.bf16x2
    normalizes two weights per instruction without losing precision, because all 16 E2M1
    codes are exact in bfloat16. Shifting the two halves into float32 and accumulating with
    fma.rn.f32 matches full float32 dequantization bit for bit.
    """
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 %s, %m, %w16, %c126, %zero, %wl, %wh;
            .reg .f32 %fw0, %fw1, %acc;
            mov.b32 %c126, 0x7e807e80;
            mov.b32 %zero, 0;

            shl.b32 %s, $1, 12; and.b32 %s, %s, 0x80008000;
            shl.b32 %m, $1, 6;  lop3.b32 %w16, %s, %m, 0x01c001c0, 0xF8;
            fma.rn.bf16x2 %w16, %w16, %c126, %zero;
            shl.b32 %wl, %w16, 16; and.b32 %wh, %w16, 0xffff0000;
            mov.b32 %fw0, %wl; mov.b32 %fw1, %wh;
            mul.rn.f32 %acc, %fw0, $2;
            fma.rn.f32 %acc, %fw1, $3, %acc;

            shl.b32 %s, $1, 8;  and.b32 %s, %s, 0x80008000;
            shl.b32 %m, $1, 2;  lop3.b32 %w16, %s, %m, 0x01c001c0, 0xF8;
            fma.rn.bf16x2 %w16, %w16, %c126, %zero;
            shl.b32 %wl, %w16, 16; and.b32 %wh, %w16, 0xffff0000;
            mov.b32 %fw0, %wl; mov.b32 %fw1, %wh;
            fma.rn.f32 %acc, %fw0, $4, %acc;
            fma.rn.f32 %acc, %fw1, $5, %acc;

            shl.b32 %s, $1, 4;  and.b32 %s, %s, 0x80008000;
            shr.b32 %m, $1, 2;  lop3.b32 %w16, %s, %m, 0x01c001c0, 0xF8;
            fma.rn.bf16x2 %w16, %w16, %c126, %zero;
            shl.b32 %wl, %w16, 16; and.b32 %wh, %w16, 0xffff0000;
            mov.b32 %fw0, %wl; mov.b32 %fw1, %wh;
            fma.rn.f32 %acc, %fw0, $6, %acc;
            fma.rn.f32 %acc, %fw1, $7, %acc;

            and.b32 %s, $1, 0x80008000;
            shr.b32 %m, $1, 6;  lop3.b32 %w16, %s, %m, 0x01c001c0, 0xF8;
            fma.rn.bf16x2 %w16, %w16, %c126, %zero;
            shl.b32 %wl, %w16, 16; and.b32 %wh, %w16, 0xffff0000;
            mov.b32 %fw0, %wl; mov.b32 %fw1, %wh;
            fma.rn.f32 %acc, %fw0, $8, %acc;
            fma.rn.f32 $0, %fw1, $9, %acc;
        }
        """,
        constraints="=f,r,f,f,f,f,f,f,f,f",
        args=[w_i32, x0, x4, x1, x5, x2, x6, x3, x7],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _load_x8_f32(x_base, k_start, K, BK: tl.constexpr, EVEN_K: tl.constexpr):
    """Loads one BK activation slice as float32 and splits it into 8 strided lanes."""
    BK_U32: tl.constexpr = BK // 8
    k_offs = k_start + tl.arange(0, BK)
    if EVEN_K:
        xv = tl.load(x_base + k_offs, eviction_policy="evict_last").to(tl.float32)
    else:
        xv = tl.load(x_base + k_offs, mask=k_offs < K, other=0.0, eviction_policy="evict_last").to(tl.float32)
    x8 = tl.permute(tl.reshape(xv, (BK_U32, 2, 2, 2)), (0, 2, 3, 1))
    x_lo4, x_hi4 = tl.split(x8)
    x02, x13 = tl.split(x_lo4)
    x0, x2 = tl.split(x02)
    x1, x3 = tl.split(x13)
    x46, x57 = tl.split(x_hi4)
    x4, x6 = tl.split(x46)
    x5, x7 = tl.split(x57)
    return x0, x4, x1, x5, x2, x6, x3, x7


@triton.jit
def _mode0_u32_dot(
    w_base,
    s_base,
    n_mask,
    k_start,
    k_u32,
    num_blocks,
    x0,
    x4,
    x1,
    x5,
    x2,
    x6,
    x3,
    x7,
    BLOCK_SIZE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes scaled per-block dot products (BN, BK // BLOCK_SIZE) from preloaded x lanes."""
    BK_U32: tl.constexpr = BK // 8
    S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
    BS_U32: tl.constexpr = BLOCK_SIZE // 8
    ku_offs = (k_start // 8) + tl.arange(0, BK_U32)
    ks_offs = (k_start // BLOCK_SIZE) + tl.arange(0, S_PER_BK)

    if EVEN_K and EVEN_N:
        w = tl.load(w_base + ku_offs[None, :])
        raw_s = tl.load(s_base + ks_offs[None, :])
    elif EVEN_K:
        w = tl.load(w_base + ku_offs[None, :], mask=n_mask[:, None], other=0)
        raw_s = tl.load(s_base + ks_offs[None, :], mask=n_mask[:, None], other=0)
    else:
        w = tl.load(w_base + ku_offs[None, :], mask=n_mask[:, None] & (ku_offs[None, :] < k_u32), other=0)
        raw_s = tl.load(
            s_base + ks_offs[None, :], mask=n_mask[:, None] & (ks_offs[None, :] < num_blocks), other=0
        )

    d8 = _u32_dot8_f32(
        w,
        tl.broadcast_to(x0[None, :], (BN, BK_U32)),
        tl.broadcast_to(x4[None, :], (BN, BK_U32)),
        tl.broadcast_to(x1[None, :], (BN, BK_U32)),
        tl.broadcast_to(x5[None, :], (BN, BK_U32)),
        tl.broadcast_to(x2[None, :], (BN, BK_U32)),
        tl.broadcast_to(x6[None, :], (BN, BK_U32)),
        tl.broadcast_to(x3[None, :], (BN, BK_U32)),
        tl.broadcast_to(x7[None, :], (BN, BK_U32)),
    )
    return tl.sum(tl.reshape(d8, (BN, S_PER_BK, BS_U32)), axis=2) * _decode_scale(raw_s, IS_E8M0)


@triton.jit
def _swiglu_epilogue(gate, up, swiglu_limit, HAS_LIMIT: tl.constexpr):
    """Applies optional DeepSeek-V4.1 clamping and SiLU-multiply in float32."""
    if HAS_LIMIT:
        limit_f32 = tl.cast(swiglu_limit, tl.float32)
        gate = tl.minimum(gate, limit_f32, propagate_nan=tl.PropagateNan.ALL)
        up = tl.minimum(
            tl.maximum(up, -limit_f32, propagate_nan=tl.PropagateNan.ALL),
            limit_f32,
            propagate_nan=tl.PropagateNan.ALL,
        )
    return (gate * tl.sigmoid(gate)) * up


@triton.jit
def fp4_indexed_matvec_u32_kernel(
    x_ptr,
    w_i32_ptr,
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
    stride_we_i32,
    stride_wn_i32,
    stride_se,
    stride_sn,
    BLOCK_SIZE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BK_TAIL: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_TAIL: tl.constexpr,
    EVEN_N: tl.constexpr,
    ALIGN4: tl.constexpr,
    SINGLE_MAIN: tl.constexpr,
    swiglu_limit=0.0,
    FUSE_SWIGLU: tl.constexpr = False,
    HAS_LIMIT: tl.constexpr = False,
):
    """Computes indexed FP4 matvec (and optional fused [gate; up] SwiGLU) from int32-viewed weights."""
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
    n64 = tl.cast(N, tl.int64)

    k_u32 = K // 8
    x_base = x_ptr + m_idx * stride_xm + r_idx * stride_xr
    if ALIGN4:
        # Expressing 16-byte-aligned row strides as literal multiples of 4 lets Triton emit
        # 128-bit vector loads even when K // 8 is not a multiple of 16 (such as K=576).
        we4 = tl.cast(stride_we_i32, tl.int64) >> 2
        wn4 = tl.cast(stride_wn_i32, tl.int64) >> 2
        w_base = w_i32_ptr + (e * we4 + n_offs[:, None] * wn4) * 4
        if FUSE_SWIGLU:
            w_u_base = w_i32_ptr + (e * we4 + (n_offs[:, None] + n64) * wn4) * 4
    else:
        w_base = w_i32_ptr + e * stride_we_i32 + n_offs[:, None] * stride_wn_i32
        if FUSE_SWIGLU:
            w_u_base = w_base + n64 * tl.cast(stride_wn_i32, tl.int64)
    s_base = s_ptr + e * stride_se + n_offs[:, None] * stride_sn
    if FUSE_SWIGLU:
        s_u_base = s_base + n64 * tl.cast(stride_sn, tl.int64)

    S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
    MAIN_EVEN: tl.constexpr = EVEN_K or (BK_TAIL > 0)
    k_main_end = (K // BK) * BK if BK_TAIL > 0 else K

    if SINGLE_MAIN:
        x0, x4, x1, x5, x2, x6, x3, x7 = _load_x8_f32(x_base, 0, K, BK, MAIN_EVEN)
        acc_s = _mode0_u32_dot(
            w_base, s_base, n_mask, 0, k_u32, num_blocks,
            x0, x4, x1, x5, x2, x6, x3, x7,
            BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
        )
        if FUSE_SWIGLU:
            acc_u = _mode0_u32_dot(
                w_u_base, s_u_base, n_mask, 0, k_u32, num_blocks,
                x0, x4, x1, x5, x2, x6, x3, x7,
                BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
    else:
        acc_s = tl.zeros((BN, S_PER_BK), dtype=tl.float32)
        if FUSE_SWIGLU:
            acc_u = tl.zeros((BN, S_PER_BK), dtype=tl.float32)
        for k_start in range(0, k_main_end, BK):
            x0, x4, x1, x5, x2, x6, x3, x7 = _load_x8_f32(x_base, k_start, K, BK, MAIN_EVEN)
            acc_s += _mode0_u32_dot(
                w_base, s_base, n_mask, k_start, k_u32, num_blocks,
                x0, x4, x1, x5, x2, x6, x3, x7,
                BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            if FUSE_SWIGLU:
                acc_u += _mode0_u32_dot(
                    w_u_base, s_u_base, n_mask, k_start, k_u32, num_blocks,
                    x0, x4, x1, x5, x2, x6, x3, x7,
                    BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
                )

    out = tl.sum(acc_s, axis=1)
    if FUSE_SWIGLU:
        up = tl.sum(acc_u, axis=1)
    if BK_TAIL > 0:
        x0, x4, x1, x5, x2, x6, x3, x7 = _load_x8_f32(x_base, k_main_end, K, BK_TAIL, EVEN_TAIL)
        out += tl.sum(
            _mode0_u32_dot(
                w_base, s_base, n_mask, k_main_end, k_u32, num_blocks,
                x0, x4, x1, x5, x2, x6, x3, x7,
                BLOCK_SIZE, BN, BK_TAIL, IS_E8M0, EVEN_TAIL, EVEN_N,
            ),
            axis=1,
        )
        if FUSE_SWIGLU:
            up += tl.sum(
                _mode0_u32_dot(
                    w_u_base, s_u_base, n_mask, k_main_end, k_u32, num_blocks,
                    x0, x4, x1, x5, x2, x6, x3, x7,
                    BLOCK_SIZE, BN, BK_TAIL, IS_E8M0, EVEN_TAIL, EVEN_N,
                ),
                axis=1,
            )

    if FUSE_SWIGLU:
        out = _swiglu_epilogue(out, up, swiglu_limit, HAS_LIMIT)
    if EVEN_N:
        tl.store(y_ptr + p * n64 + n_offs, out.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_ptr + p * n64 + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _load_x_pair(x_base, k_start, K, BK: tl.constexpr, EVEN_K: tl.constexpr):
    """Loads one BK activation slice as float32 and splits even/odd K lanes."""
    BK_HALF: tl.constexpr = BK // 2
    k_offs = k_start + tl.arange(0, BK)
    if EVEN_K:
        x_vec = tl.load(x_base + k_offs, eviction_policy="evict_last").to(tl.float32)
    else:
        x_vec = tl.load(
            x_base + k_offs, mask=k_offs < K, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
    return tl.split(tl.reshape(x_vec, (BK_HALF, 2)))


@triton.jit
def _load_w_f32(w_base, n_mask, k_start, k_half, BK: tl.constexpr, EVEN_K: tl.constexpr, EVEN_N: tl.constexpr):
    """Loads one packed-FP4 weight tile and decodes low/high E2M1 nibbles to float32."""
    BK_HALF: tl.constexpr = BK // 2
    kb_offs = (k_start // 2) + tl.arange(0, BK_HALF)
    if EVEN_K and EVEN_N:
        b = tl.load(w_base + kb_offs[None, :]).to(tl.uint32)
    elif EVEN_K:
        b = tl.load(w_base + kb_offs[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
    else:
        b = tl.load(
            w_base + kb_offs[None, :], mask=n_mask[:, None] & (kb_offs[None, :] < k_half), other=0
        ).to(tl.uint32)
    return _decode_lo_f32(b), _decode_hi_f32(b)


@triton.jit
def _mode0_dot(
    w_base,
    s_base,
    n_mask,
    k_start,
    k_half,
    num_blocks,
    x_lo,
    x_hi,
    BLOCK_SIZE: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IS_E8M0: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Computes scaled per-block dot products (BN, BK // BLOCK_SIZE) from preloaded x lanes."""
    S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
    BS_HALF: tl.constexpr = BLOCK_SIZE // 2
    ks_offs = (k_start // BLOCK_SIZE) + tl.arange(0, S_PER_BK)

    w_lo, w_hi = _load_w_f32(w_base, n_mask, k_start, k_half, BK, EVEN_K, EVEN_N)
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
    swiglu_limit=0.0,
    FUSE_SWIGLU: tl.constexpr = False,
    HAS_LIMIT: tl.constexpr = False,
):
    """Computes y[m, r] = dequant(w[clamp(idx[m, r], 0, E - 1)], s) @ x[m or m, r] in registers.

    When FUSE_SWIGLU is True, weights have shape [E, 2 * N, K // 2] in contiguous [gate; up] layout
    and the epilogue computes silu(clamp(gate)) * clamp(up) before storing [M, top_k, N].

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
    n64 = tl.cast(N, tl.int64)

    k_half = K // 2
    w_base = w_ptr + e * stride_we + n_offs[:, None] * stride_wn
    s_base = s_ptr + e * stride_se + n_offs[:, None] * stride_sn
    s_row_base = s_ptr + e * stride_se + n_offs * stride_sn
    if FUSE_SWIGLU:
        w_u_base = w_base + n64 * tl.cast(stride_wn, tl.int64)
        s_u_base = s_base + n64 * tl.cast(stride_sn, tl.int64)
        s_u_row_base = s_row_base + n64 * tl.cast(stride_sn, tl.int64)
    x_base = x_ptr + m_idx * stride_xm + r_idx * stride_xr

    if SCALE_MODE == 0:
        S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
        MAIN_EVEN: tl.constexpr = EVEN_K or (BK_TAIL > 0)
        k_main_end = (K // BK) * BK if BK_TAIL > 0 else K
        acc_s = tl.zeros((BN, S_PER_BK), dtype=tl.float32)
        if FUSE_SWIGLU:
            acc_u = tl.zeros((BN, S_PER_BK), dtype=tl.float32)

        for k_start in range(0, k_main_end, BK):
            x_lo, x_hi = _load_x_pair(x_base, k_start, K, BK, MAIN_EVEN)
            acc_s += _mode0_dot(
                w_base, s_base, n_mask, k_start, k_half, num_blocks, x_lo, x_hi,
                BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
            )
            if FUSE_SWIGLU:
                acc_u += _mode0_dot(
                    w_u_base, s_u_base, n_mask, k_start, k_half, num_blocks, x_lo, x_hi,
                    BLOCK_SIZE, BN, BK, IS_E8M0, MAIN_EVEN, EVEN_N,
                )

        out = tl.sum(acc_s, axis=1)
        if FUSE_SWIGLU:
            up = tl.sum(acc_u, axis=1)
        if BK_TAIL > 0:
            x_lo, x_hi = _load_x_pair(x_base, k_main_end, K, BK_TAIL, EVEN_TAIL)
            out += tl.sum(
                _mode0_dot(
                    w_base, s_base, n_mask, k_main_end, k_half, num_blocks, x_lo, x_hi,
                    BLOCK_SIZE, BN, BK_TAIL, IS_E8M0, EVEN_TAIL, EVEN_N,
                ),
                axis=1,
            )
            if FUSE_SWIGLU:
                up += tl.sum(
                    _mode0_dot(
                        w_u_base, s_u_base, n_mask, k_main_end, k_half, num_blocks, x_lo, x_hi,
                        BLOCK_SIZE, BN, BK_TAIL, IS_E8M0, EVEN_TAIL, EVEN_N,
                    ),
                    axis=1,
                )
    elif SCALE_MODE == 1:
        out = tl.zeros((BN,), dtype=tl.float32)
        if FUSE_SWIGLU:
            up = tl.zeros((BN,), dtype=tl.float32)

        for k_start in range(0, K, BK):
            x_lo, x_hi = _load_x_pair(x_base, k_start, K, BK, EVEN_K)
            w_lo, w_hi = _load_w_f32(w_base, n_mask, k_start, k_half, BK, EVEN_K, EVEN_N)
            ks_idx = k_start // BLOCK_SIZE
            if EVEN_K and EVEN_N:
                raw_s = tl.load(s_row_base + ks_idx)
            elif EVEN_K:
                raw_s = tl.load(s_row_base + ks_idx, mask=n_mask, other=0)
            else:
                raw_s = tl.load(s_row_base + ks_idx, mask=n_mask & (ks_idx < num_blocks), other=0)
            out += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1) * _decode_scale(raw_s, IS_E8M0)
            if FUSE_SWIGLU:
                wu_lo, wu_hi = _load_w_f32(w_u_base, n_mask, k_start, k_half, BK, EVEN_K, EVEN_N)
                if EVEN_K and EVEN_N:
                    raw_su = tl.load(s_u_row_base + ks_idx)
                elif EVEN_K:
                    raw_su = tl.load(s_u_row_base + ks_idx, mask=n_mask, other=0)
                else:
                    raw_su = tl.load(s_u_row_base + ks_idx, mask=n_mask & (ks_idx < num_blocks), other=0)
                up += tl.sum(wu_lo * x_lo[None, :] + wu_hi * x_hi[None, :], axis=1) * _decode_scale(raw_su, IS_E8M0)
    else:
        BK_HALF: tl.constexpr = BK // 2
        kb_range = tl.arange(0, BK_HALF)
        out = tl.zeros((BN,), dtype=tl.float32)
        if FUSE_SWIGLU:
            up = tl.zeros((BN,), dtype=tl.float32)

        for k_start in range(0, K, BK):
            x_lo, x_hi = _load_x_pair(x_base, k_start, K, BK, False)
            w_lo, w_hi = _load_w_f32(w_base, n_mask, k_start, k_half, BK, False, False)
            kb_offs = (k_start // 2) + kb_range
            w_mask = n_mask[:, None] & (kb_offs[None, :] < k_half)
            ks_lo = (2 * kb_offs) // BLOCK_SIZE
            ks_hi = (2 * kb_offs + 1) // BLOCK_SIZE
            m_lo = w_mask & (ks_lo[None, :] < num_blocks)
            m_hi = w_mask & (ks_hi[None, :] < num_blocks)
            s_lo = _decode_scale(tl.load(s_base + ks_lo[None, :], mask=m_lo, other=0), IS_E8M0)
            s_hi = _decode_scale(tl.load(s_base + ks_hi[None, :], mask=m_hi, other=0), IS_E8M0)
            out += tl.sum((w_lo * s_lo) * x_lo[None, :] + (w_hi * s_hi) * x_hi[None, :], axis=1)
            if FUSE_SWIGLU:
                wu_lo, wu_hi = _load_w_f32(w_u_base, n_mask, k_start, k_half, BK, False, False)
                su_lo = _decode_scale(tl.load(s_u_base + ks_lo[None, :], mask=m_lo, other=0), IS_E8M0)
                su_hi = _decode_scale(tl.load(s_u_base + ks_hi[None, :], mask=m_hi, other=0), IS_E8M0)
                up += tl.sum((wu_lo * su_lo) * x_lo[None, :] + (wu_hi * su_hi) * x_hi[None, :], axis=1)

    if FUSE_SWIGLU:
        out = _swiglu_epilogue(out, up, swiglu_limit, HAS_LIMIT)
    if EVEN_N:
        tl.store(y_ptr + p * n64 + n_offs, out.to(y_ptr.dtype.element_ty))
    else:
        tl.store(y_ptr + p * n64 + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)
