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

"""Triton JIT kernel for fused MoE router top-k softmax and weight renormalization."""

import triton
import triton.language as tl


@triton.jit
def moe_topk_softmax_kernel(
    logits_ptr,
    weights_ptr,
    ids_ptr,
    E,
    TOP_K: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Computes fp32 softmax, deterministic top-k selection, and optional renormalization per row.

    Each program handles one token row in registers. Because softmax probabilities are
    non-negative float32 values, their IEEE-754 bit patterns preserve numeric order. Packing
    (probs_bits, ~expert_index) into a uint64 lets one tl.max reduction return both the
    winning probability and its expert index while deterministically breaking ties in favor
    of the lowest expert index.
    """
    m = tl.program_id(0).to(tl.int64)
    e64 = tl.cast(E, tl.int64)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E

    x = tl.load(logits_ptr + m * e64 + offs, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(x, axis=0)
    exps = tl.where(mask, tl.exp(x - row_max), 0.0)
    probs = exps / tl.sum(exps, axis=0)

    probs_u32 = probs.to(tl.uint32, bitcast=True)
    inv_idx = ~offs.to(tl.uint32)
    zero_key = tl.cast(0, tl.uint64)
    keys = tl.where(mask, (probs_u32.to(tl.uint64) << 32) | inv_idx.to(tl.uint64), zero_key)

    k_offs = tl.arange(0, K_PAD)
    sel_vals = tl.zeros((K_PAD,), dtype=tl.float32)
    sel_ids = tl.zeros((K_PAD,), dtype=tl.int64)
    for j in tl.static_range(TOP_K):
        best = tl.max(keys, axis=0)
        best_val = (best >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
        best_idx = (~(best & 0xFFFFFFFF).to(tl.uint32)).to(tl.int64)
        sel_vals = tl.where(k_offs == j, best_val, sel_vals)
        sel_ids = tl.where(k_offs == j, best_idx, sel_ids)
        keys = tl.where(offs == best_idx, zero_key, keys)

    if RENORMALIZE:
        sel_vals = sel_vals / tl.sum(sel_vals, axis=0)

    k_mask = k_offs < TOP_K
    out_off = m * TOP_K + k_offs
    tl.store(weights_ptr + out_off, sel_vals.to(weights_ptr.dtype.element_ty), mask=k_mask)
    tl.store(ids_ptr + out_off, sel_ids, mask=k_mask)
