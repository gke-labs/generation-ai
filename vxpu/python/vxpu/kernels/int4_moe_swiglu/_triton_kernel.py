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

"""Triton JIT kernel for fused grouped packed INT4 MoE gate+up+SwiGLU decode."""

import triton
import triton.language as tl


@triton.jit
def int4_moe_swiglu_kernel(
    x_ptr,
    topk_ids_ptr,
    gate_qw_ptr,
    gate_sc_ptr,
    gate_qz_ptr,
    up_qw_ptr,
    up_sc_ptr,
    up_qz_ptr,
    h_ptr,
    E,
    I,
    K,
    N_GROUPS_K,
    TOP_K,
    GROUP_PACK: tl.constexpr,
    BK_PACK: tl.constexpr,
    BN: tl.constexpr,
):
    """Computes fused gate, up, and SiLU-multiply across all active (token, top_k) pairs.

    Reads the input activation vector x[tok_idx] once per quantization group and
    accumulates both gate and up projections in registers before applying
    silu(gate) * up and storing only the final intermediate tensor h [pairs, I].
    The kernel hoists zero-point subtraction to one operation per group using
    the shared activation sum, avoiding inner-loop integer subtractions.
    """
    pid_n = tl.program_id(0)
    pair_idx = tl.program_id(1).to(tl.int64)
    tok_idx = pair_idx // TOP_K
    expert_id = tl.load(topk_ids_ptr + pair_idx).to(tl.int64)
    valid_expert = (expert_id >= 0) & (expert_id < E)

    n_offs = pid_n.to(tl.int64) * BN + tl.arange(0, BN)
    n_mask = n_offs < I
    load_mask = n_mask & valid_expert
    nz_offs = n_offs >> 3
    nz_shifts = ((n_offs & 7) * 4).to(tl.int32)

    i64 = tl.cast(I, tl.int64)
    iz64 = tl.cast(I >> 3, tl.int64)
    k64 = tl.cast(K, tl.int64)
    k_pack64 = tl.cast(K >> 3, tl.int64)
    ng64 = tl.cast(N_GROUPS_K, tl.int64)

    qw_expert_off = expert_id * k_pack64 * i64
    sc_expert_off = expert_id * ng64 * i64
    qz_expert_off = expert_id * ng64 * iz64
    x_base = x_ptr + tok_idx * k64
    kp_arange = tl.arange(0, BK_PACK)

    gate_acc = tl.zeros((BN,), dtype=tl.float32)
    up_acc = tl.zeros((BN,), dtype=tl.float32)
    for g in range(0, N_GROUPS_K):
        gate_tile = tl.zeros((BK_PACK, BN), dtype=tl.float32)
        up_tile = tl.zeros((BK_PACK, BN), dtype=tl.float32)
        x_sum_tile = tl.zeros((BK_PACK,), dtype=tl.float32)
        kp_base = g * GROUP_PACK
        for kp in range(0, GROUP_PACK, BK_PACK):
            kp_offs = kp_base + kp + kp_arange
            qw_off = qw_expert_off + kp_offs[:, None] * i64 + n_offs[None, :]
            qw_g = tl.load(gate_qw_ptr + qw_off, mask=load_mask[None, :], other=0, eviction_policy="evict_first")
            qw_u = tl.load(up_qw_ptr + qw_off, mask=load_mask[None, :], other=0, eviction_policy="evict_first")
            k_offs = kp_offs * 8
            for b in tl.static_range(8):
                x_b = tl.load(x_base + k_offs + b, eviction_policy="evict_last").to(tl.float32)
                x_sum_tile += x_b
                qg_b = ((qw_g >> (b * 4)) & 0xF).to(tl.float32)
                qu_b = ((qw_u >> (b * 4)) & 0xF).to(tl.float32)
                gate_tile += qg_b * x_b[:, None]
                up_tile += qu_b * x_b[:, None]
        x_sum = tl.sum(x_sum_tile, axis=0)
        s_g = tl.load(gate_sc_ptr + sc_expert_off + g * i64 + n_offs, mask=load_mask, other=0.0).to(tl.float32)
        z_g = (
            (tl.load(gate_qz_ptr + qz_expert_off + g * iz64 + nz_offs, mask=load_mask, other=0) >> nz_shifts) & 0xF
        ).to(tl.float32)
        s_u = tl.load(up_sc_ptr + sc_expert_off + g * i64 + n_offs, mask=load_mask, other=0.0).to(tl.float32)
        z_u = (
            (tl.load(up_qz_ptr + qz_expert_off + g * iz64 + nz_offs, mask=load_mask, other=0) >> nz_shifts) & 0xF
        ).to(tl.float32)
        gate_acc += (tl.sum(gate_tile, axis=0) - z_g * x_sum) * s_g
        up_acc += (tl.sum(up_tile, axis=0) - z_u * x_sum) * s_u

    h_val = (gate_acc * tl.sigmoid(gate_acc)) * up_acc
    tl.store(h_ptr + pair_idx * i64 + n_offs, h_val.to(h_ptr.dtype.element_ty), mask=n_mask)
