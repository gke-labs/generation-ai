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

"""Persistent Triton CUDA kernel for block-scaled FP8 grouped matrix multiplication."""

import triton
import triton.language as tl


@triton.jit
def fp8_block_grouped_mm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    offs_ptr,
    out_ptr,
    M,
    N,
    K,
    E,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_wn,
    stride_se,
    stride_sk,
    stride_sn,
    stride_om,
    stride_on,
    SCALE_BLOCK_N: tl.constexpr,
    SCALE_BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    ALIGNED_SCALE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Computes grouped matmul over a 3D bank of block-scaled float8_e4m3fn expert weights.

    Each persistent program walks expert offsets on-device without host synchronization,
    skipping empty groups and dequantizing FP8 weight blocks in registers inside the K-loop.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)

    stride_xm64 = tl.cast(stride_xm, tl.int64)
    stride_xk64 = tl.cast(stride_xk, tl.int64)
    stride_we64 = tl.cast(stride_we, tl.int64)
    stride_wk64 = tl.cast(stride_wk, tl.int64)
    stride_wn64 = tl.cast(stride_wn, tl.int64)
    stride_se64 = tl.cast(stride_se, tl.int64)
    stride_sk64 = tl.cast(stride_sk, tl.int64)
    stride_sn64 = tl.cast(stride_sn, tl.int64)
    stride_om64 = tl.cast(stride_om, tl.int64)
    stride_on64 = tl.cast(stride_on, tl.int64)

    m_arange = tl.arange(0, BLOCK_M)
    n_arange = tl.arange(0, BLOCK_N)
    k_arange = tl.arange(0, BLOCK_K)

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
                    n_start = tile_n * BLOCK_N
                    if ALIGNED_SCALE:
                        sn_id = n_start // SCALE_BLOCK_N
                    else:
                        sn_idx = rn // SCALE_BLOCK_N

                    for k_start in range(0, K, BLOCK_K):
                        rk = k_start + k_arange
                        k_mask = rk < K

                        a = tl.load(
                            x_ptr + rm[:, None] * stride_xm64 + rk[None, :] * stride_xk64,
                            mask=m_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        )
                        if TRANSPOSE_B:
                            w_nk = tl.load(
                                w_e_ptr + rn[:, None] * stride_wn64 + rk[None, :] * stride_wk64,
                                mask=n_mask[:, None] & k_mask[None, :],
                                other=0.0,
                            )
                            w_kn = tl.trans(w_nk)
                        else:
                            w_kn = tl.load(
                                w_e_ptr + rk[:, None] * stride_wk64 + rn[None, :] * stride_wn64,
                                mask=k_mask[:, None] & n_mask[None, :],
                                other=0.0,
                            )

                        if ALIGNED_SCALE:
                            # Every float8_e4m3fn value is exact in bf16, fp16, and fp32.
                            w_cast = w_kn.to(a.dtype)
                            if IS_FP32:
                                dot = tl.dot(a, w_cast, input_precision="ieee", out_dtype=tl.float32)
                            else:
                                dot = tl.dot(a, w_cast, out_dtype=tl.float32)
                            sk_id = k_start // SCALE_BLOCK_K
                            scale = tl.load(s_e_ptr + sk_id * stride_sk64 + sn_id * stride_sn64).to(tl.float32)
                            acc += dot * scale
                        else:
                            sk_idx = rk // SCALE_BLOCK_K
                            s_tile = tl.load(
                                s_e_ptr + sk_idx[:, None] * stride_sk64 + sn_idx[None, :] * stride_sn64,
                                mask=k_mask[:, None] & n_mask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            w_deq = (w_kn.to(tl.float32) * s_tile).to(a.dtype)
                            if IS_FP32:
                                acc = tl.dot(a, w_deq, acc, input_precision="ieee")
                            else:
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
