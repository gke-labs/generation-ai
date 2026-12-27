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

"""Triton JIT kernel for scattering K and V tokens into paged KV pools."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["layer_idx", "skp_l", "svp_l"])
def paged_kv_write_kernel(
    k_ptr,
    v_ptr,
    k_pool_ptr,
    v_pool_ptr,
    bt_ptr,
    pos_ptr,
    sk_b,
    sk_h,
    sk_m,
    sv_b,
    sv_h,
    sv_m,
    skp_l,
    skp_p,
    skp_h,
    skp_s,
    skp_d,
    svp_l,
    svp_p,
    svp_h,
    svp_s,
    svp_d,
    sbt_b,
    sbt_k,
    layer_idx,
    Hkv,
    S_cap,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    """Scatters one (batch, kv_head, token) K and V vector into its physical KV pool slot."""
    m = tl.program_id(0).to(tl.int64)
    pid_bhkv = tl.program_id(1).to(tl.int64)
    b = pid_bhkv // Hkv
    kv_head = pid_bhkv % Hkv

    pos = tl.load(pos_ptr + m).to(tl.int64)
    if pos < 0 or pos >= S_cap:
        return
    logical_page = pos // PAGE_SIZE
    slot = pos % PAGE_SIZE
    phys_page = tl.load(bt_ptr + b * sbt_b + logical_page * sbt_k).to(tl.int64)
    if phys_page < 0 or phys_page >= num_pages:
        return

    d_offs = tl.arange(0, BD).to(tl.int64)
    d_mask = d_offs < D

    k_vec = tl.load(k_ptr + b * sk_b + kv_head * sk_h + m * sk_m + d_offs, mask=d_mask, other=0.0)
    v_vec = tl.load(v_ptr + b * sv_b + kv_head * sv_h + m * sv_m + d_offs, mask=d_mask, other=0.0)

    layer64 = tl.cast(layer_idx, tl.int64)
    k_layer_off = layer64 * tl.cast(skp_l, tl.int64)
    v_layer_off = layer64 * tl.cast(svp_l, tl.int64)
    tl.store(
        k_pool_ptr + k_layer_off + phys_page * skp_p + kv_head * skp_h + slot * skp_s + d_offs * skp_d,
        k_vec,
        mask=d_mask,
    )
    tl.store(
        v_pool_ptr + v_layer_off + phys_page * svp_p + kv_head * svp_h + slot * svp_s + d_offs * svp_d,
        v_vec,
        mask=d_mask,
    )
