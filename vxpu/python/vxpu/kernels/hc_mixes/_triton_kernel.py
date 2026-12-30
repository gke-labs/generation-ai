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
    a0 = tl.zeros((BK,), dtype=tl.float32)
    a1 = tl.zeros((BK,), dtype=tl.float32)
    a2 = tl.zeros((BK,), dtype=tl.float32)
    a3 = tl.zeros((BK,), dtype=tl.float32)
    sq_acc = tl.zeros((BK,), dtype=tl.float32)

    compute_sq = pid_n == 0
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
def hc_mixes_reduce_sinkhorn_kernel(
    partial_mixes_ptr,
    partial_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    K,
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
    norm_eps_f32 = tl.cast(norm_eps, tl.float32)
    hc_eps_f32 = tl.cast(hc_eps, tl.float32)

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
    rsqrt = tl.rsqrt(sq_sum / tl.cast(K, tl.float32) + norm_eps_f32)

    s0 = tl.load(scale_ptr).to(tl.float32)
    s1 = tl.load(scale_ptr + 1).to(tl.float32)
    s2 = tl.load(scale_ptr + 2).to(tl.float32)

    pm_row = partial_mixes_ptr + row * (SPLIT_K * MIX_HC)
    r = tl.arange(0, HC_PAD)
    r_mask = r < HC

    if SPLIT_K == 1:
        if IS_POW2:
            m_pre = tl.load(pm_row + r).to(tl.float32) * rsqrt
            m_post = tl.load(pm_row + HC + r).to(tl.float32) * rsqrt
        else:
            m_pre = tl.load(pm_row + r, mask=r_mask, other=0.0).to(tl.float32) * rsqrt
            m_post = tl.load(pm_row + HC + r, mask=r_mask, other=0.0).to(tl.float32) * rsqrt
    else:
        sk_offs = tl.arange(0, SK_PAD)
        sk_mask = sk_offs < SPLIT_K
        pm_sk = pm_row + sk_offs[:, None] * MIX_HC
        if IS_POW2 and (SPLIT_K == SK_PAD):
            m_pre = tl.sum(tl.load(pm_sk + r[None, :]).to(tl.float32), axis=0) * rsqrt
            m_post = tl.sum(tl.load(pm_sk + HC + r[None, :]).to(tl.float32), axis=0) * rsqrt
        else:
            mask_1d = sk_mask[:, None] & r_mask[None, :]
            m_pre = (
                tl.sum(tl.load(pm_sk + r[None, :], mask=mask_1d, other=0.0).to(tl.float32), axis=0)
                * rsqrt
            )
            m_post = (
                tl.sum(
                    tl.load(pm_sk + HC + r[None, :], mask=mask_1d, other=0.0).to(tl.float32), axis=0
                )
                * rsqrt
            )

    if IS_POW2:
        b_pre = tl.load(base_ptr + r).to(tl.float32)
        b_post = tl.load(base_ptr + HC + r).to(tl.float32)
    else:
        b_pre = tl.load(base_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
        b_post = tl.load(base_ptr + HC + r, mask=r_mask, other=0.0).to(tl.float32)

    pre = tl.sigmoid(m_pre * s0 + b_pre) + hc_eps_f32
    post = 2.0 * tl.sigmoid(m_post * s1 + b_post)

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

    if SPLIT_K == 1:
        if IS_POW2:
            m_comb = tl.load(pm_row + c_offs).to(tl.float32) * rsqrt
        else:
            m_comb = tl.load(pm_row + c_offs, mask=c_flat_mask, other=0.0).to(tl.float32) * rsqrt
    else:
        sk_offs = tl.arange(0, SK_PAD)
        sk_mask = sk_offs < SPLIT_K
        pm_sk = pm_row + sk_offs[:, None] * MIX_HC
        if IS_POW2 and (SPLIT_K == SK_PAD):
            m_comb = tl.sum(tl.load(pm_sk + c_offs[None, :]).to(tl.float32), axis=0) * rsqrt
        else:
            m_comb = (
                tl.sum(
                    tl.load(
                        pm_sk + c_offs[None, :],
                        mask=sk_mask[:, None] & c_flat_mask[None, :],
                        other=0.0,
                    ).to(tl.float32),
                    axis=0,
                )
                * rsqrt
            )

    ij = r[:, None] * HC + r[None, :]
    if IS_POW2:
        b_comb = tl.load(base_ptr + c_offs).to(tl.float32)
        c = tl.reshape(m_comb * s2 + b_comb, (HC_PAD, HC_PAD))
        c = tl.exp(c - tl.max(c, axis=1)[:, None])
        c = c / tl.sum(c, axis=1)[:, None] + hc_eps_f32
        c = c / (tl.sum(c, axis=0)[None, :] + hc_eps_f32)
        for _ in tl.static_range(ITERS - 1):
            c = c / (tl.sum(c, axis=1)[:, None] + hc_eps_f32)
            c = c / (tl.sum(c, axis=0)[None, :] + hc_eps_f32)
        tl.store(comb_ptr + row * (HC * HC) + ij, c)
    else:
        b_comb = tl.load(base_ptr + c_offs, mask=c_flat_mask, other=0.0).to(tl.float32)
        c_mask = r_mask[:, None] & r_mask[None, :]
        c = tl.reshape(m_comb * s2 + b_comb, (HC_PAD, HC_PAD))
        c_for_max = tl.where(c_mask, c, float("-inf"))
        row_max = tl.where(r_mask, tl.max(c_for_max, axis=1), 0.0)
        e = tl.where(c_mask, tl.exp(tl.where(c_mask, c - row_max[:, None], 0.0)), 0.0)
        row_sum = tl.where(r_mask, tl.sum(e, axis=1), 1.0)
        c = tl.where(c_mask, e / row_sum[:, None] + hc_eps_f32, 0.0)
        col_sum = tl.where(r_mask, tl.sum(c, axis=0) + hc_eps_f32, 1.0)
        c = tl.where(c_mask, c / col_sum[None, :], 0.0)
        for _ in tl.static_range(ITERS - 1):
            row_sum = tl.where(r_mask, tl.sum(c, axis=1) + hc_eps_f32, 1.0)
            c = tl.where(c_mask, c / row_sum[:, None], 0.0)
            col_sum = tl.where(r_mask, tl.sum(c, axis=0) + hc_eps_f32, 1.0)
            c = tl.where(c_mask, c / col_sum[None, :], 0.0)
        tl.store(comb_ptr + row * (HC * HC) + ij, c, mask=c_mask)
