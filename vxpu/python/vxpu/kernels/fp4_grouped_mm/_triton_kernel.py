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

"""Triton CUDA kernels for packed 4-bit E2M1 grouped matrix multiplication."""

import triton
import triton.language as tl


@triton.jit
def _max_combine(a, b):
    """Combines two int32 offsets by taking their elementwise maximum."""
    return tl.maximum(a, b)


@triton.jit
def clamp_offs_kernel(
    offs_ptr,
    ends_ptr,
    M,
    E,
    BLOCK_E: tl.constexpr,
):
    """Computes monotonic clamped exclusive group end offsets in [0, M] in one program."""
    prev = tl.zeros((), dtype=tl.int32)
    e_arange = tl.arange(0, BLOCK_E)
    for base in range(0, E, BLOCK_E):
        idx = base + e_arange
        mask = idx < E
        raw = tl.load(offs_ptr + idx, mask=mask, other=0).to(tl.int32)
        clamped = tl.minimum(tl.maximum(raw, 0), M)
        scanned = tl.associative_scan(clamped, 0, _max_combine)
        ends = tl.maximum(scanned, prev)
        tl.store(ends_ptr + idx, ends, mask=mask)
        prev = tl.maximum(prev, tl.max(clamped, axis=0))


@triton.jit
def _decode_lo_16(b_u16, IS_FP16: tl.constexpr):
    """Decodes low 4-bit E2M1 nibbles to exact bfloat16 or float16 via subnormal scaling.

    Placing sign at bit 15 and the 3 magnitude bits into the low exponent and top mantissa
    bits produces E2M1 * 2^-126 in bfloat16 (or E2M1 * 2^-14 in float16) for all 16 codes,
    including 0.0 and subnormal +-0.5. One multiply restores the exact value without branches.
    """
    sign = (b_u16 & 0x0008) << 12
    if IS_FP16:
        mag = (b_u16 & 0x0007) << 9
        return (sign | mag).to(tl.float16, bitcast=True) * 16384.0
    else:
        mag = (b_u16 & 0x0007) << 6
        scale = tl.full((), 0x7E80, dtype=tl.uint16).to(tl.bfloat16, bitcast=True)
        return (sign | mag).to(tl.bfloat16, bitcast=True) * scale


@triton.jit
def _decode_hi_16(b_u16, IS_FP16: tl.constexpr):
    """Decodes high 4-bit E2M1 nibbles to exact bfloat16 or float16 via subnormal scaling."""
    sign = (b_u16 & 0x0080) << 8
    if IS_FP16:
        mag = (b_u16 & 0x0070) << 5
        return (sign | mag).to(tl.float16, bitcast=True) * 16384.0
    else:
        mag = (b_u16 & 0x0070) << 2
        scale = tl.full((), 0x7E80, dtype=tl.uint16).to(tl.bfloat16, bitcast=True)
        return (sign | mag).to(tl.bfloat16, bitcast=True) * scale


@triton.jit
def _decode_scale_f32(raw_s, IS_E8M0: tl.constexpr):
    """Converts loaded scale values (uint8 UE8M0 bytes or float) to float32."""
    if IS_E8M0:
        e = raw_s.to(tl.uint32)
        sc = tl.where(e == 0, 5.877471754111438e-39, (e << 23).to(tl.float32, bitcast=True))
        return tl.where(e == 255, float("nan"), sc)
    else:
        return raw_s.to(tl.float32)


@triton.jit
def _decode_scale_bf16(raw_s, IS_E8M0: tl.constexpr):
    """Converts loaded scale values to bfloat16, preserving the full 8-bit exponent range."""
    if IS_E8M0:
        e = raw_s.to(tl.uint16)
        sc = tl.where(e == 0, 0x0040, e << 7).to(tl.uint16)
        sc = tl.where(e == 255, 0x7FC0, sc).to(tl.uint16)
        return sc.to(tl.bfloat16, bitcast=True)
    else:
        return raw_s.to(tl.bfloat16)


@triton.jit
def _load_ab_tile(
    x_ptr,
    w_e_ptr,
    rm,
    rn,
    rk,
    rkh,
    m_mask,
    n_mask,
    K,
    K_HALF,
    stride_xm64,
    stride_xk64,
    stride_wn64,
    stride_wk64,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Loads one activation tile (BLOCK_M, BLOCK_K) and packed weight tile (BLOCK_N, BLOCK_K // 2)."""
    if EVEN_K:
        a = tl.load(
            x_ptr + rm[:, None] * stride_xm64 + rk[None, :] * stride_xk64,
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
    else:
        a = tl.load(
            x_ptr + rm[:, None] * stride_xm64 + rk[None, :] * stride_xk64,
            mask=m_mask[:, None] & (rk[None, :] < K),
            other=0.0,
            eviction_policy="evict_last",
        )
    if EVEN_K and EVEN_N:
        b = tl.load(
            w_e_ptr + rn[:, None] * stride_wn64 + rkh[None, :] * stride_wk64,
            eviction_policy="evict_first",
        )
    else:
        b = tl.load(
            w_e_ptr + rn[:, None] * stride_wn64 + rkh[None, :] * stride_wk64,
            mask=n_mask[:, None] & (rkh[None, :] < K_HALF),
            other=0,
            eviction_policy="evict_first",
        )
    return a, b.to(tl.uint16)


@triton.jit
def _fp4_dot_tile(
    x_ptr,
    w_e_ptr,
    s_e_ptr,
    rm,
    rn,
    m_mask,
    n_mask,
    K,
    K_HALF,
    NUM_BLOCKS,
    stride_xm64,
    stride_xk64,
    stride_wn64,
    stride_wk64,
    stride_sn64,
    stride_sk64,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    IS_E8M0: tl.constexpr,
    IS_FP16: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Accumulates one (BLOCK_M, BLOCK_N) output tile over K by unpacking FP4 nibbles in registers."""
    BLOCK_K_HALF: tl.constexpr = BLOCK_K // 2
    k_arange = tl.arange(0, BLOCK_K)
    kh_arange = tl.arange(0, BLOCK_K_HALF)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if SCALE_MODE == 0:
        S_PER_BK: tl.constexpr = BLOCK_K // BLOCK_SIZE
        BS_HALF: tl.constexpr = BLOCK_SIZE // 2
        ks_arange = tl.arange(0, S_PER_BK)

        for k_start in range(0, K, BLOCK_K):
            rk = k_start + k_arange
            rkh = (k_start // 2) + kh_arange
            rks = (k_start // BLOCK_SIZE) + ks_arange
            a, b16 = _load_ab_tile(
                x_ptr, w_e_ptr, rm, rn, rk, rkh, m_mask, n_mask,
                K, K_HALF, stride_xm64, stride_xk64, stride_wn64, stride_wk64,
                EVEN_K=EVEN_K, EVEN_N=EVEN_N,
            )
            a_lo, a_hi = tl.split(tl.reshape(a, (BLOCK_M, BLOCK_K_HALF, 2)))

            if EVEN_K and EVEN_N:
                raw_s = tl.load(
                    s_e_ptr + rn[:, None] * stride_sn64 + rks[None, :] * stride_sk64,
                    eviction_policy="evict_first",
                )
            else:
                raw_s = tl.load(
                    s_e_ptr + rn[:, None] * stride_sn64 + rks[None, :] * stride_sk64,
                    mask=n_mask[:, None] & (rks[None, :] < NUM_BLOCKS),
                    other=0,
                    eviction_policy="evict_first",
                )
            # SCALE_MODE == 0 is selected only for bfloat16, which shares the 8-bit exponent of
            # float8_e8m0fnu and float32 so pre-dot scaling preserves full dynamic range.
            sc = _decode_scale_bf16(raw_s, IS_E8M0)
            w_lo = tl.reshape(_decode_lo_16(b16, False), (BLOCK_N, S_PER_BK, BS_HALF)) * sc[:, :, None]
            acc = tl.dot(a_lo, tl.trans(tl.reshape(w_lo, (BLOCK_N, BLOCK_K_HALF))), acc)

            w_hi = tl.reshape(_decode_hi_16(b16, False), (BLOCK_N, S_PER_BK, BS_HALF)) * sc[:, :, None]
            acc = tl.dot(a_hi, tl.trans(tl.reshape(w_hi, (BLOCK_N, BLOCK_K_HALF))), acc)
    elif SCALE_MODE == 1:
        for k_start in range(0, K, BLOCK_K):
            rk = k_start + k_arange
            rkh = (k_start // 2) + kh_arange
            sk_id = k_start // BLOCK_SIZE
            a, b16 = _load_ab_tile(
                x_ptr, w_e_ptr, rm, rn, rk, rkh, m_mask, n_mask,
                K, K_HALF, stride_xm64, stride_xk64, stride_wn64, stride_wk64,
                EVEN_K=EVEN_K, EVEN_N=EVEN_N,
            )

            if EVEN_K and EVEN_N:
                raw_s = tl.load(
                    s_e_ptr + rn * stride_sn64 + sk_id * stride_sk64,
                    eviction_policy="evict_first",
                )
            else:
                raw_s = tl.load(
                    s_e_ptr + rn * stride_sn64 + sk_id * stride_sk64,
                    mask=n_mask & (sk_id < NUM_BLOCKS),
                    other=0,
                    eviction_policy="evict_first",
                )
            if BLOCK_K_HALF >= 16:
                a_lo, a_hi = tl.split(tl.reshape(a, (BLOCK_M, BLOCK_K_HALF, 2)))
                dot = tl.dot(a_lo, tl.trans(_decode_lo_16(b16, IS_FP16)), out_dtype=tl.float32)
                dot = tl.dot(a_hi, tl.trans(_decode_hi_16(b16, IS_FP16)), dot)
            else:
                w_nk = tl.interleave(_decode_lo_16(b16, IS_FP16), _decode_hi_16(b16, IS_FP16))
                dot = tl.dot(a, tl.trans(w_nk), out_dtype=tl.float32)
            sc = _decode_scale_f32(raw_s, IS_E8M0)
            acc += dot * sc[None, :]
    else:
        for k_start in range(0, K, BLOCK_K):
            rk = k_start + k_arange
            rkh = (k_start // 2) + kh_arange
            w_mask = n_mask[:, None] & (rkh[None, :] < K_HALF)
            a, b16 = _load_ab_tile(
                x_ptr, w_e_ptr, rm, rn, rk, rkh, m_mask, n_mask,
                K, K_HALF, stride_xm64, stride_xk64, stride_wn64, stride_wk64,
                EVEN_K=False, EVEN_N=False,
            )
            a_lo, a_hi = tl.split(tl.reshape(a, (BLOCK_M, BLOCK_K_HALF, 2)))

            sk_lo = (2 * rkh) // BLOCK_SIZE
            sk_hi = (2 * rkh + 1) // BLOCK_SIZE
            raw_s_lo = tl.load(
                s_e_ptr + rn[:, None] * stride_sn64 + sk_lo[None, :] * stride_sk64,
                mask=w_mask & (sk_lo[None, :] < NUM_BLOCKS),
                other=0,
            )
            raw_s_hi = tl.load(
                s_e_ptr + rn[:, None] * stride_sn64 + sk_hi[None, :] * stride_sk64,
                mask=w_mask & (sk_hi[None, :] < NUM_BLOCKS),
                other=0,
            )
            if IS_FP16:
                # Accumulate unaligned float16 blocks in float32 so scales outside float16 range
                # never underflow to zero or overflow to inf * 0 = NaN before tl.dot.
                w_lo_f32 = _decode_lo_16(b16, True).to(tl.float32) * _decode_scale_f32(raw_s_lo, IS_E8M0)
                acc = tl.dot(a_lo.to(tl.float32), tl.trans(w_lo_f32), acc, input_precision="ieee")
                w_hi_f32 = _decode_hi_16(b16, True).to(tl.float32) * _decode_scale_f32(raw_s_hi, IS_E8M0)
                acc = tl.dot(a_hi.to(tl.float32), tl.trans(w_hi_f32), acc, input_precision="ieee")
            else:
                w_lo = _decode_lo_16(b16, False) * _decode_scale_bf16(raw_s_lo, IS_E8M0)
                acc = tl.dot(a_lo, tl.trans(w_lo), acc)
                w_hi = _decode_hi_16(b16, False) * _decode_scale_bf16(raw_s_hi, IS_E8M0)
                acc = tl.dot(a_hi, tl.trans(w_hi), acc)

    return acc


@triton.jit
def fp4_grouped_mm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    offs_ptr,
    out_ptr,
    M,
    N,
    K,
    K_HALF,
    NUM_BLOCKS,
    E,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_se,
    stride_sn,
    stride_sk,
    stride_om,
    stride_on,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    IS_E8M0: tl.constexpr,
    IS_FP16: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    DIRECT_EXPERT: tl.constexpr,
):
    """Computes grouped matmul over a 3D bank of packed 4-bit E2M1 expert weights.

    SCALE_MODE selects how per-block scales align with BLOCK_K:
      0: bfloat16 multi-scale-block K-tiling (BLOCK_SIZE < BLOCK_K, BLOCK_K % BLOCK_SIZE == 0)
      1: aligned single-scale K-tiling (BLOCK_SIZE % BLOCK_K == 0, post-dot float32 scaling)
      2: general fallback for arbitrary block sizes dividing K

    When DIRECT_EXPERT is True, the launch grid is (cdiv(N, BLOCK_N), E + 1) and
    offs_ptr holds monotonic clamped exclusive end offsets produced by clamp_offs_kernel.
    Each program handles one (tile_n, expert) pair directly (with e == E zeroing any
    trailing rows beyond ends[E - 1]). When DIRECT_EXPERT is False, persistent 1D
    programs walk offs_ptr and distribute (tile_m, tile_n) work across all SMs.
    """
    stride_xm64 = tl.cast(stride_xm, tl.int64)
    stride_xk64 = tl.cast(stride_xk, tl.int64)
    stride_we64 = tl.cast(stride_we, tl.int64)
    stride_wn64 = tl.cast(stride_wn, tl.int64)
    stride_wk64 = tl.cast(stride_wk, tl.int64)
    stride_se64 = tl.cast(stride_se, tl.int64)
    stride_sn64 = tl.cast(stride_sn, tl.int64)
    stride_sk64 = tl.cast(stride_sk, tl.int64)
    stride_om64 = tl.cast(stride_om, tl.int64)
    stride_on64 = tl.cast(stride_on, tl.int64)

    m_arange = tl.arange(0, BLOCK_M)
    n_arange = tl.arange(0, BLOCK_N)

    if DIRECT_EXPERT:
        tile_n = tl.program_id(0)
        e = tl.program_id(1)
        rn = tile_n * BLOCK_N + n_arange
        n_mask = rn < N

        if e == E:
            start_m = tl.load(offs_ptr + E - 1).to(tl.int32)
            if start_m >= M:
                return
            zero = tl.zeros((BLOCK_M, BLOCK_N), dtype=out_ptr.dtype.element_ty)
            for m_start in range(start_m, M, BLOCK_M):
                rm = m_start + m_arange
                tl.store(
                    out_ptr + rm[:, None] * stride_om64 + rn[None, :] * stride_on64,
                    zero,
                    mask=(rm[:, None] < M) & n_mask[None, :],
                )
            return

        start_m = tl.where(e == 0, 0, tl.load(offs_ptr + tl.maximum(e - 1, 0)).to(tl.int32))
        end_m = tl.load(offs_ptr + e).to(tl.int32)
        if end_m <= start_m:
            return

        w_e_ptr = w_ptr + e * stride_we64
        s_e_ptr = s_ptr + e * stride_se64
        for m_start in range(start_m, end_m, BLOCK_M):
            rm = m_start + m_arange
            m_mask = rm < end_m
            acc = _fp4_dot_tile(
                x_ptr,
                w_e_ptr,
                s_e_ptr,
                rm,
                rn,
                m_mask,
                n_mask,
                K,
                K_HALF,
                NUM_BLOCKS,
                stride_xm64,
                stride_xk64,
                stride_wn64,
                stride_wk64,
                stride_sn64,
                stride_sk64,
                BLOCK_SIZE=BLOCK_SIZE,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                SCALE_MODE=SCALE_MODE,
                IS_E8M0=IS_E8M0,
                IS_FP16=IS_FP16,
                EVEN_K=EVEN_K,
                EVEN_N=EVEN_N,
            )
            tl.store(
                out_ptr + rm[:, None] * stride_om64 + rn[None, :] * stride_on64,
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
    else:
        pid = tl.program_id(0)
        num_pids = tl.num_programs(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)

        tile_idx = pid
        tile_offset = 0
        prev_end = 0

        for e in range(E):
            raw_end = tl.load(offs_ptr + e).to(tl.int32)
            end_m = tl.minimum(tl.maximum(raw_end, prev_end), M)
            start_m = prev_end
            group_m = end_m - start_m
            if group_m > 0:
                num_m_tiles = tl.cdiv(group_m, BLOCK_M)
                num_e_tiles = num_m_tiles * num_n_tiles
                if tile_idx < tile_offset + num_e_tiles:
                    w_e_ptr = w_ptr + e * stride_we64
                    s_e_ptr = s_ptr + e * stride_se64
                    while tile_idx < tile_offset + num_e_tiles:
                        local_tile = tile_idx - tile_offset
                        tile_n = local_tile // num_m_tiles
                        tile_m = local_tile % num_m_tiles

                        rm = start_m + tile_m * BLOCK_M + m_arange
                        rn = tile_n * BLOCK_N + n_arange
                        m_mask = rm < end_m
                        n_mask = rn < N

                        acc = _fp4_dot_tile(
                            x_ptr,
                            w_e_ptr,
                            s_e_ptr,
                            rm,
                            rn,
                            m_mask,
                            n_mask,
                            K,
                            K_HALF,
                            NUM_BLOCKS,
                            stride_xm64,
                            stride_xk64,
                            stride_wn64,
                            stride_wk64,
                            stride_sn64,
                            stride_sk64,
                            BLOCK_SIZE=BLOCK_SIZE,
                            BLOCK_M=BLOCK_M,
                            BLOCK_N=BLOCK_N,
                            BLOCK_K=BLOCK_K,
                            SCALE_MODE=SCALE_MODE,
                            IS_E8M0=IS_E8M0,
                            IS_FP16=IS_FP16,
                            EVEN_K=EVEN_K,
                            EVEN_N=EVEN_N,
                        )
                        tl.store(
                            out_ptr + rm[:, None] * stride_om64 + rn[None, :] * stride_on64,
                            acc.to(out_ptr.dtype.element_ty),
                            mask=m_mask[:, None] & n_mask[None, :],
                        )
                        tile_idx += num_pids
                tile_offset += num_e_tiles
            prev_end = end_m

        if prev_end < M:
            rem_m = M - prev_end
            num_rem_m_tiles = tl.cdiv(rem_m, BLOCK_M)
            num_rem_tiles = num_rem_m_tiles * num_n_tiles
            while tile_idx < tile_offset + num_rem_tiles:
                local_tile = tile_idx - tile_offset
                tile_n = local_tile // num_rem_m_tiles
                tile_m = local_tile % num_rem_m_tiles
                rm = prev_end + tile_m * BLOCK_M + m_arange
                rn = tile_n * BLOCK_N + n_arange
                mask = (rm[:, None] < M) & (rn[None, :] < N)
                zero = tl.zeros((BLOCK_M, BLOCK_N), dtype=out_ptr.dtype.element_ty)
                tl.store(out_ptr + rm[:, None] * stride_om64 + rn[None, :] * stride_on64, zero, mask=mask)
                tile_idx += num_pids
