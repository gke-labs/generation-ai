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

"""Triton persistent mega-kernel and standalone stage kernels for b=1 decode."""

import triton
import triton.language as tl


@triton.jit
def _grid_barrier(count_ptr, sense_ptr, num_ctas):
    """Sense-reversing GPU-scope grid barrier; requires num_ctas <= max_active_ctas."""
    tl.debug_barrier()
    if num_ctas > 1:
        zero, one = tl.cast(0, tl.int32), tl.cast(1, tl.int32)
        prev_sense = tl.load(sense_ptr, volatile=True)
        if tl.atomic_add(count_ptr, one, sem="acq_rel", scope="gpu") == num_ctas - 1:
            tl.atomic_xchg(count_ptr, zero, sem="relaxed", scope="gpu")
            tl.atomic_xchg(sense_ptr, prev_sense ^ one, sem="release", scope="gpu")
        else:
            cur = tl.load(sense_ptr, volatile=True)
            while cur == prev_sense:
                cur = tl.load(sense_ptr, volatile=True)
            tl.atomic_add(sense_ptr, zero, sem="acquire", scope="gpu")
        tl.debug_barrier()


@triton.jit
def _stage1_hc_pre_rmsnorm(x_ptr, pre_mix_ptr, norm_w_ptr, scratch_x_ptr, H, eps, HC: tl.constexpr, BLOCK_H: tl.constexpr):
    """Computes hc_pre stream mix followed by RMSNorm into L2 scratch [1, H]."""
    out_ty = scratch_x_ptr.dtype.element_ty
    h64 = tl.cast(H, tl.int64)
    ss = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for c in tl.static_range(0, HC):
            acc += tl.load(pre_mix_ptr + c).to(tl.float32) * tl.load(x_ptr + c * h64 + offs, mask=mask, other=0.0).to(tl.float32)
        h_cast = acc.to(out_ty)
        tl.store(scratch_x_ptr + offs, h_cast, mask=mask)
        h_f32 = h_cast.to(tl.float32)
        ss += tl.where(mask, h_f32 * h_f32, 0.0)
    tl.debug_barrier()
    rstd = tl.rsqrt(tl.sum(ss, axis=0) / tl.cast(H, tl.float32) + tl.cast(eps, tl.float32))
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        h_f32 = tl.load(scratch_x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(scratch_x_ptr + offs, (h_f32 * rstd * nw).to(out_ty), mask=mask)


@triton.jit
def _stage2_fp8_matvec_tile(
    scratch_x_ptr, w_ptr, s_ptr, scratch_y_ptr, tile_n, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Computes BN outputs of block-scaled FP8 matvec into L2 scratch [1, N]."""
    S_PER_BK: tl.constexpr = BK // BLOCK_K_SCALE
    t64, k64, sk64 = tl.cast(tile_n, tl.int64), tl.cast(K, tl.int64), tl.cast(SK, tl.int64)
    n_offs = t64 * BN + tl.arange(0, BN)
    n_mask = n_offs < N
    w_base = w_ptr + n_offs[:, None] * k64
    s_base = s_ptr + (n_offs // BLOCK_N_SCALE)[:, None] * sk64
    acc = tl.zeros((BN, S_PER_BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_offs = k0 + tl.arange(0, BK)
        k_mask = k_offs < K
        ks_offs = (k0 // BLOCK_K_SCALE) + tl.arange(0, S_PER_BK)
        x_vec = tl.load(scratch_x_ptr + k_offs, mask=k_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        w = tl.load(w_base + k_offs[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        sc = tl.load(s_base + ks_offs[None, :], mask=n_mask[:, None] & (ks_offs[None, :] < SK), other=0.0)
        acc += tl.sum(tl.reshape(w * x_vec[None, :], (BN, S_PER_BK, BLOCK_K_SCALE)), axis=2) * sc
    tl.store(scratch_y_ptr + n_offs, tl.sum(acc, axis=1).to(scratch_y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _stage3_hc_post_tile(scratch_y_ptr, x_ptr, post_ptr, comb_ptr, out_ptr, h0, H, HC: tl.constexpr, BLOCK_H: tl.constexpr):
    """Applies hc_post residual mixing over one [BLOCK_H] hidden slice."""
    out_ty = out_ptr.dtype.element_ty
    h64 = tl.cast(H, tl.int64)
    offs = h0 + tl.arange(0, BLOCK_H)
    mask = offs < H
    y_vec = tl.load(scratch_y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for i in tl.static_range(0, HC):
        acc = tl.load(post_ptr + i).to(tl.float32) * y_vec
        for j in tl.static_range(0, HC):
            acc += tl.load(comb_ptr + j * HC + i).to(tl.float32) * tl.load(x_ptr + j * h64 + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + i * h64 + offs, acc.to(out_ty), mask=mask)


@triton.jit
def persistent_decode_megakernel(
    x_ptr, pre_mix_ptr, norm_w_ptr, w_ptr, s_ptr, post_ptr, comb_ptr,
    scratch_x_ptr, scratch_y_ptr, bar_ptr, out_ptr, H, N, SK, eps, num_ctas,
    HC: tl.constexpr, BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, BLOCK_H1: tl.constexpr, BLOCK_H3: tl.constexpr,
):
    """Runs hc_pre+RMSNorm -> barrier -> fp8_block_matvec -> barrier -> hc_post_residual in one launch."""
    pid = tl.program_id(0)
    if pid == 0:
        _stage1_hc_pre_rmsnorm(x_ptr, pre_mix_ptr, norm_w_ptr, scratch_x_ptr, H, eps, HC, BLOCK_H1)
    _grid_barrier(bar_ptr, bar_ptr + 1, num_ctas)
    for tile_n in range(pid, tl.cdiv(N, BN), num_ctas):
        _stage2_fp8_matvec_tile(scratch_x_ptr, w_ptr, s_ptr, scratch_y_ptr, tile_n, N, H, SK, BLOCK_N_SCALE, BLOCK_K_SCALE, BN, BK)
    _grid_barrier(bar_ptr + 2, bar_ptr + 3, num_ctas)
    for tile_h in range(pid, tl.cdiv(H, BLOCK_H3), num_ctas):
        _stage3_hc_post_tile(scratch_y_ptr, x_ptr, post_ptr, comb_ptr, out_ptr, tile_h * BLOCK_H3, H, HC, BLOCK_H3)


@triton.jit
def standalone_stage1_kernel(x_ptr, pre_mix_ptr, norm_w_ptr, scratch_x_ptr, H, eps, HC: tl.constexpr, BLOCK_H: tl.constexpr):
    _stage1_hc_pre_rmsnorm(x_ptr, pre_mix_ptr, norm_w_ptr, scratch_x_ptr, H, eps, HC, BLOCK_H)


@triton.jit
def standalone_stage2_kernel(
    scratch_x_ptr, w_ptr, s_ptr, scratch_y_ptr, N, K, SK,
    BLOCK_N_SCALE: tl.constexpr, BLOCK_K_SCALE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    _stage2_fp8_matvec_tile(scratch_x_ptr, w_ptr, s_ptr, scratch_y_ptr, tl.program_id(0), N, K, SK, BLOCK_N_SCALE, BLOCK_K_SCALE, BN, BK)


@triton.jit
def standalone_stage3_kernel(scratch_y_ptr, x_ptr, post_ptr, comb_ptr, out_ptr, H, HC: tl.constexpr, BLOCK_H: tl.constexpr):
    _stage3_hc_post_tile(scratch_y_ptr, x_ptr, post_ptr, comb_ptr, out_ptr, tl.program_id(0) * BLOCK_H, H, HC, BLOCK_H)
