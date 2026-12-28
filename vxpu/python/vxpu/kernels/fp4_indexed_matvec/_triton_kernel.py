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
