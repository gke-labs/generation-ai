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

"""Persistent Triton CUDA kernel for packed 4-bit E2M1 grouped matrix multiplication."""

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
    ALIGNED_SCALE: tl.constexpr,
    IS_E8M0: tl.constexpr,
):
    """Computes grouped matmul over a 3D bank of packed 4-bit E2M1 expert weights.

    Each persistent program walks expert offsets on-device without host synchronization,
    skipping empty groups and unpacking FP4 nibbles in registers inside the K-loop.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)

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

    BLOCK_K_HALF: tl.constexpr = BLOCK_K // 2
    m_arange = tl.arange(0, BLOCK_M)
    n_arange = tl.arange(0, BLOCK_N)
    k_arange = tl.arange(0, BLOCK_K)
    kh_arange = tl.arange(0, BLOCK_K_HALF)
    nibble_shifts = (tl.arange(0, 2) * 4).to(tl.uint32)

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

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                    for k_start in range(0, K, BLOCK_K):
                        rk = k_start + k_arange
                        rkh = (k_start // 2) + kh_arange
                        k_mask = rk < K
                        kh_mask = rkh < K_HALF

                        a = tl.load(
                            x_ptr + rm[:, None] * stride_xm64 + rk[None, :] * stride_xk64,
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        b = tl.load(
                            w_e_ptr + rn[:, None] * stride_wn64 + rkh[None, :] * stride_wk64,
                            mask=n_mask[:, None] & kh_mask[None, :],
                            other=0,
                        )
                        nib = (b.to(tl.uint32)[:, :, None] >> nibble_shifts[None, None, :]) & 0x0F
                        w_nk = tl.reshape(_e2m1_to_f32(nib), (BLOCK_N, BLOCK_K))

                        if ALIGNED_SCALE:
                            # Every E2M1 value is exact in bfloat16 and float16; apply the shared
                            # per-row block scale in float32 after tl.dot to preserve full dynamic range.
                            w_kn = tl.trans(w_nk).to(a.dtype)
                            dot = tl.dot(a, w_kn, out_dtype=tl.float32)
                            sk_id = k_start // BLOCK_SIZE
                            raw_s = tl.load(
                                s_e_ptr + rn * stride_sn64 + sk_id * stride_sk64,
                                mask=n_mask & (sk_id < NUM_BLOCKS),
                                other=0,
                            )
                            sc = _decode_scale(raw_s, IS_E8M0)
                            acc += dot * sc[None, :]
                        else:
                            sk_idx = rk // BLOCK_SIZE
                            raw_s = tl.load(
                                s_e_ptr + rn[:, None] * stride_sn64 + sk_idx[None, :] * stride_sk64,
                                mask=n_mask[:, None] & k_mask[None, :] & (sk_idx[None, :] < NUM_BLOCKS),
                                other=0,
                            )
                            sc = _decode_scale(raw_s, IS_E8M0)
                            w_deq = tl.trans(w_nk * sc).to(a.dtype)
                            acc = tl.dot(a, w_deq, acc)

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
