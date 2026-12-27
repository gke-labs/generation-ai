# pyright: strict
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

"""Argument validation for vxpu::paged_kv_write."""

import torch

from .._paged_kv import validate_paged_kv_pool_args


def validate_paged_kv_write_args(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    *,
    layer_idx: int | None = None,
) -> tuple[int, int, int, int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, and shapes for vxpu::paged_kv_write.

    Expects k and v [B, Hkv, M, D], k_pool and v_pool [num_pages, Hkv, page_size, D]
    (or [num_layers, num_pages, Hkv, page_size, D] when layer_idx is provided),
    block_table [B, max_blocks], and cache_position [M] on the same device. Returns
    (B, Hkv, M, num_pages, page_size, max_blocks, D).
    """
    op_name = "paged_kv_write" if layer_idx is None else "paged_kv_write_layer"
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"{op_name}: k {tuple(k.shape)} and v {tuple(v.shape)} must be rank-4 tensors")
    if not k.is_floating_point():
        raise ValueError(f"{op_name}: k must be floating point, got {k.dtype}")
    if v.dtype != k.dtype:
        raise ValueError(f"{op_name}: v ({v.dtype}) must match k ({k.dtype})")
    if v.shape != k.shape:
        raise ValueError(f"{op_name}: v shape {tuple(v.shape)} must match k shape {tuple(k.shape)}")
    if v.device != k.device:
        raise ValueError(f"{op_name}: v device ({v.device}) must match k device ({k.device})")

    bsz, hkv, seq_len, head_dim = k.shape
    if bsz <= 0 or hkv <= 0 or head_dim <= 0:
        raise ValueError(f"{op_name}: dimensions must be positive (B={bsz}, Hkv={hkv}, D={head_dim})")

    num_pages, pool_hkv, page_size, max_blocks = validate_paged_kv_pool_args(
        op_name,
        k.device,
        k.dtype,
        bsz,
        seq_len,
        head_dim,
        k_pool,
        v_pool,
        block_table,
        cache_position,
        layer_idx=layer_idx,
    )
    if pool_hkv != hkv:
        raise ValueError(f"{op_name}: k_pool Hkv ({pool_hkv}) must match k Hkv ({hkv})")
    return bsz, hkv, seq_len, num_pages, page_size, max_blocks, head_dim
