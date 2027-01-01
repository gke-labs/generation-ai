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

"""Triton JIT kernels for fused small-M MoE gate projection, scoring, and biased top-k selection."""

import triton
import triton.language as tl


@triton.jit
def _score_bias_topk_store(
    logits,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    E,
    gate_temp,
    routed_scaling_factor,
    SCORING_MODE: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Applies gate temperature, scoring function, biased top-k selection, and scaling in registers."""
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E

    temp_f32 = tl.cast(gate_temp, tl.float32)
    scale_f32 = tl.cast(routed_scaling_factor, tl.float32)
    z = logits / temp_f32

    if SCORING_MODE == 0:
        # Match torch.nn.functional.softplus(z, beta=1.0, threshold=20.0).sqrt().
        # Sterbenz/Kahan log1p avoids precision loss when exp(z) is small.
        u = tl.exp(tl.where(z > 20.0, 0.0, z))
        y = 1.0 + u
        log1p_u = tl.where(y == 1.0, u, tl.log(y) * (u / (y - 1.0)))
        sp = tl.where(z > 20.0, z, log1p_u)
        scores = tl.sqrt(sp)
    elif SCORING_MODE == 1:
        scores = tl.sigmoid(z)
    else:
        z_masked = tl.where(mask, z, -float("inf"))
        z_max = tl.max(z_masked, axis=0)
        exps = tl.where(mask, tl.exp(z_masked - z_max), 0.0)
        scores = exps / tl.sum(exps, axis=0)

    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sel = scores + bias
    # Canonicalize -0.0 to +0.0 before bit-ordering.
    sel = tl.where(sel == 0.0, 0.0, sel)

    # Map signed IEEE-754 float32 to order-preserving uint32, packing ~expert_idx in the
    # low 32 bits so tl.max breaks exact ties deterministically toward the lowest expert index.
    sel_u32 = sel.to(tl.uint32, bitcast=True)
    sign_mask = tl.cast(0x80000000, tl.uint32)
    order_u32 = tl.where((sel_u32 & sign_mask) != 0, ~sel_u32, sel_u32 ^ sign_mask)
    inv_idx = ~offs.to(tl.uint32)
    zero_key = tl.cast(0, tl.uint64)
    keys = tl.where(mask, (order_u32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), zero_key)

    k_offs = tl.arange(0, K_PAD)
    sel_vals = tl.zeros((K_PAD,), dtype=tl.float32)
    sel_ids = tl.zeros((K_PAD,), dtype=tl.int64)
    for j in tl.static_range(TOP_K):
        best = tl.max(keys, axis=0)
        best_idx = (~(best & 0xFFFFFFFF).to(tl.uint32)).to(tl.int64)
        best_val = tl.sum(tl.where(offs == best_idx, scores, 0.0), axis=0)
        sel_vals = tl.where(k_offs == j, best_val, sel_vals)
        sel_ids = tl.where(k_offs == j, best_idx, sel_ids)
        keys = tl.where(offs == best_idx, zero_key, keys)

    if NORM_TOPK_PROB and TOP_K > 1:
        sel_vals = sel_vals / (tl.sum(sel_vals, axis=0) + 1e-20)
    sel_vals = sel_vals * scale_f32

    k_mask = k_offs < TOP_K
    tl.store(ids_ptr + k_offs, sel_ids, mask=k_mask)
    tl.store(weights_ptr + k_offs, sel_vals, mask=k_mask)


@triton.jit
def moe_router_topk_single_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    E,
    H,
    gate_temp,
    routed_scaling_factor,
    SCORING_MODE: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_PAD: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """Computes fused MoE gate GEMV, scoring, biased top-k, and scaling in one launch per row."""
    pid_m = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    h64 = tl.cast(H, tl.int64)
    x_row = x_ptr + pid_m * h64
    w_base = w_ptr + e_offs[:, None] * h64

    acc = tl.zeros((BLOCK_E, BLOCK_H), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        if EVEN_H:
            x_vec = tl.load(x_row + h_offs, eviction_policy="evict_last").to(tl.float32)
            w_tile = tl.load(w_base + h_offs[None, :], mask=e_mask[:, None], other=0.0).to(tl.float32)
        else:
            h_mask = h_offs < H
            x_vec = tl.load(x_row + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            w_tile = tl.load(
                w_base + h_offs[None, :],
                mask=e_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        acc += w_tile * x_vec[None, :]
    logits = tl.sum(acc, axis=1)

    _score_bias_topk_store(
        logits,
        bias_ptr,
        ids_ptr + pid_m * TOP_K,
        weights_ptr + pid_m * TOP_K,
        E,
        gate_temp,
        routed_scaling_factor,
        SCORING_MODE=SCORING_MODE,
        TOP_K=TOP_K,
        NORM_TOPK_PROB=NORM_TOPK_PROB,
        BLOCK_E=BLOCK_E,
        K_PAD=K_PAD,
    )


@triton.jit
def moe_router_gemv_stage1_kernel(
    x_ptr,
    w_ptr,
    partials_ptr,
    E,
    H,
    BLOCK_H: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    """Computes split-K FP32 gate GEMV partials [M, SPLIT_K, E] with one CTA per (row, expert, k-split)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_e = tl.program_id(1).to(tl.int64)
    pid_k = tl.program_id(2).to(tl.int64)

    h64 = tl.cast(H, tl.int64)
    e64 = tl.cast(E, tl.int64)
    x_row = x_ptr + pid_m * h64
    w_row = w_ptr + pid_e * h64

    num_tiles = tl.cdiv(H, BLOCK_H)
    tiles_per_split = tl.cdiv(num_tiles, SPLIT_K)
    k_start = pid_k * tiles_per_split * BLOCK_H
    k_end = tl.minimum(h64, (pid_k + 1) * tiles_per_split * BLOCK_H)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    h0 = k_start
    while h0 < k_end:
        h_offs = h0 + tl.arange(0, BLOCK_H)
        if EVEN_H:
            x_vec = tl.load(x_row + h_offs, eviction_policy="evict_last").to(tl.float32)
            w_vec = tl.load(w_row + h_offs, eviction_policy="evict_first").to(tl.float32)
        else:
            h_mask = h_offs < H
            x_vec = tl.load(x_row + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            w_vec = tl.load(w_row + h_offs, mask=h_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += w_vec * x_vec
        h0 += BLOCK_H

    tl.store(partials_ptr + (pid_m * SPLIT_K + pid_k) * e64 + pid_e, tl.sum(acc, axis=0))


@triton.jit
def moe_router_topk_stage2_kernel(
    partials_ptr,
    bias_ptr,
    ids_ptr,
    weights_ptr,
    E,
    gate_temp,
    routed_scaling_factor,
    SCORING_MODE: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK_PROB: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Reduces split-K GEMV partials [M, SPLIT_K, E], applies scoring and biased top-k, and stores outputs."""
    pid_m = tl.program_id(0).to(tl.int64)
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    e64 = tl.cast(E, tl.int64)
    partials_base = partials_ptr + pid_m * SPLIT_K * e64

    logits = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        logits += tl.load(partials_base + sk * e64 + e_offs, mask=e_mask, other=0.0)

    _score_bias_topk_store(
        logits,
        bias_ptr,
        ids_ptr + pid_m * TOP_K,
        weights_ptr + pid_m * TOP_K,
        E,
        gate_temp,
        routed_scaling_factor,
        SCORING_MODE=SCORING_MODE,
        TOP_K=TOP_K,
        NORM_TOPK_PROB=NORM_TOPK_PROB,
        BLOCK_E=BLOCK_E,
        K_PAD=K_PAD,
    )
