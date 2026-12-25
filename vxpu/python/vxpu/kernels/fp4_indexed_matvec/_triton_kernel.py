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
def _e2m1_to_f32(nibble):
    """Decodes 4-bit E2M1 codes (0..15) into exact IEEE-754 float32 values without SFU ops."""
    v = nibble.to(tl.uint32)
    sign = (v & 8) << 28
    u = v & 7
    normal = 0x3F000000 + (u << 22)
    sub = tl.where(u == 1, 0x3F000000, 0).to(tl.uint32)
    mag = tl.where(u >= 2, normal, sub)
    return (sign | mag).to(tl.float32, bitcast=True)


@triton.jit
def _decode_scale(raw_s, IS_E8M0: tl.constexpr):
    """Converts loaded scale values (uint8 UE8M0 bytes or float) to float32."""
    if IS_E8M0:
        e = raw_s.to(tl.uint32)
        sc = tl.where(e == 0, 5.877471754111438e-39, (e << 23).to(tl.float32, bitcast=True))
        return tl.where(e == 255, float("nan"), sc)
    return raw_s.to(tl.float32)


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
    IS_E8M0: tl.constexpr,
    SCALE_MODE: tl.constexpr,
):
    """Computes y[m, r] = dequant(w[clamp(idx[m, r], 0, E - 1)], s) @ x[m or m, r] in registers.

    SCALE_MODE controls block-scale alignment with BK (a power of two >= 16):
      0: BLOCK_SIZE < BK and BK % BLOCK_SIZE == 0 and BLOCK_SIZE % 2 == 0 (fast reshaped broadcast)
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

    BK_HALF: tl.constexpr = BK // 2
    k_range = tl.arange(0, BK)
    kb_range = tl.arange(0, BK_HALF)

    if SCALE_MODE == 0:
        S_PER_BK: tl.constexpr = BK // BLOCK_SIZE
        BS_HALF: tl.constexpr = BLOCK_SIZE // 2
        ks_range = tl.arange(0, S_PER_BK)
        acc_3d = tl.zeros((BN, S_PER_BK, BS_HALF), dtype=tl.float32)

        for k_start in range(0, K, BK):
            k_offs = k_start + k_range
            k_mask = k_offs < K
            kb_offs = (k_start // 2) + kb_range
            kb_mask = kb_offs < k_half
            ks_offs = (k_start // BLOCK_SIZE) + ks_range
            ks_mask = ks_offs < num_blocks

            x_vec = tl.load(
                x_base + k_offs,
                mask=k_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            x_lo, x_hi = tl.split(tl.reshape(x_vec, (BK_HALF, 2)))

            b = tl.load(
                w_base + kb_offs[None, :],
                mask=n_mask[:, None] & kb_mask[None, :],
                other=0,
            )
            w_lo = _e2m1_to_f32(b & 0x0F)
            w_hi = _e2m1_to_f32(b >> 4)

            raw_s = tl.load(
                s_base + ks_offs[None, :],
                mask=n_mask[:, None] & ks_mask[None, :],
                other=0,
            )
            sc = _decode_scale(raw_s, IS_E8M0)

            pair_dot = w_lo * x_lo[None, :] + w_hi * x_hi[None, :]
            acc_3d += tl.reshape(pair_dot, (BN, S_PER_BK, BS_HALF)) * sc[:, :, None]

        out = tl.sum(tl.reshape(acc_3d, (BN, BK_HALF)), axis=1)
    elif SCALE_MODE == 1:
        acc = tl.zeros((BN, BK_HALF), dtype=tl.float32)

        for k_start in range(0, K, BK):
            k_offs = k_start + k_range
            k_mask = k_offs < K
            kb_offs = (k_start // 2) + kb_range
            kb_mask = kb_offs < k_half
            ks_idx = k_start // BLOCK_SIZE

            x_vec = tl.load(
                x_base + k_offs,
                mask=k_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            x_lo, x_hi = tl.split(tl.reshape(x_vec, (BK_HALF, 2)))

            b = tl.load(
                w_base + kb_offs[None, :],
                mask=n_mask[:, None] & kb_mask[None, :],
                other=0,
            )
            w_lo = _e2m1_to_f32(b & 0x0F)
            w_hi = _e2m1_to_f32(b >> 4)

            raw_s = tl.load(
                s_row_base + ks_idx,
                mask=n_mask & (ks_idx < num_blocks),
                other=0,
            )
            sc = _decode_scale(raw_s, IS_E8M0)

            acc += (w_lo * x_lo[None, :] + w_hi * x_hi[None, :]) * sc[:, None]

        out = tl.sum(acc, axis=1)
    else:
        acc = tl.zeros((BN, BK_HALF), dtype=tl.float32)

        for k_start in range(0, K, BK):
            k_offs = k_start + k_range
            k_mask = k_offs < K
            kb_offs = (k_start // 2) + kb_range
            kb_mask = kb_offs < k_half
            w_mask = n_mask[:, None] & kb_mask[None, :]

            x_vec = tl.load(
                x_base + k_offs,
                mask=k_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            x_lo, x_hi = tl.split(tl.reshape(x_vec, (BK_HALF, 2)))

            b = tl.load(w_base + kb_offs[None, :], mask=w_mask, other=0)
            w_lo = _e2m1_to_f32(b & 0x0F)
            w_hi = _e2m1_to_f32(b >> 4)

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

            acc += (w_lo * s_lo) * x_lo[None, :] + (w_hi * s_hi) * x_hi[None, :]

        out = tl.sum(acc, axis=1)

    tl.store(y_ptr + p * N + n_offs, out.to(y_ptr.dtype.element_ty), mask=n_mask)
