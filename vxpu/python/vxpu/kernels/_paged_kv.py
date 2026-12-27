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

"""Shared helpers for paged KV cache custom ops and Triton variants."""

import torch


def validate_paged_kv_pool_args(
    op_name: str,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
    bsz: int,
    seq_len: int,
    head_dim: int,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    *,
    layer_idx: int | None = None,
) -> tuple[int, int, int, int]:
    """Validates shared pool, block_table, and cache_position arguments.

    Checks ranks, dtypes, device agreement with expected_device, matching shapes,
    and positive pool/table dimensions. When layer_idx is set, expects rank-5
    [num_layers, num_pages, Hkv, page_size, D] pools and checks layer_idx bounds.
    Returns (num_pages, hkv, page_size, max_blocks).
    """
    pool_ndim = 4 if layer_idx is None else 5
    if k_pool.ndim != pool_ndim or v_pool.ndim != pool_ndim:
        raise ValueError(
            f"{op_name}: k_pool {tuple(k_pool.shape)} and v_pool {tuple(v_pool.shape)} "
            f"must be rank-{pool_ndim} tensors"
        )
    if k_pool.dtype != expected_dtype or v_pool.dtype != expected_dtype:
        raise ValueError(
            f"{op_name}: k_pool ({k_pool.dtype}) and v_pool ({v_pool.dtype}) must match dtype {expected_dtype}"
        )
    if v_pool.shape != k_pool.shape:
        raise ValueError(
            f"{op_name}: v_pool shape {tuple(v_pool.shape)} must match k_pool shape {tuple(k_pool.shape)}"
        )
    if block_table.ndim != 2:
        raise ValueError(f"{op_name}: block_table must be rank-2, got {tuple(block_table.shape)}")
    if block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{op_name}: block_table must be int32 or int64, got {block_table.dtype}")
    if cache_position.ndim != 1:
        raise ValueError(f"{op_name}: cache_position must be rank-1, got {tuple(cache_position.shape)}")
    if cache_position.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{op_name}: cache_position must be int32 or int64, got {cache_position.dtype}")

    for name, tensor in (
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("block_table", block_table),
        ("cache_position", cache_position),
    ):
        if tensor.device != expected_device:
            raise ValueError(
                f"{op_name}: {name} device ({tensor.device}) must match device ({expected_device})"
            )

    if layer_idx is None:
        num_pages, hkv, page_size, pool_dim = k_pool.shape
    else:
        num_layers, num_pages, hkv, page_size, pool_dim = k_pool.shape
        if num_layers <= 0:
            raise ValueError(f"{op_name}: num_layers must be positive, got {num_layers}")
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(f"{op_name}: layer_idx ({layer_idx}) out of range [0, {num_layers})")
    bt_bsz, max_blocks = block_table.shape
    if pool_dim != head_dim:
        raise ValueError(f"{op_name}: k_pool head_dim ({pool_dim}) must match head_dim ({head_dim})")
    if bt_bsz != bsz:
        raise ValueError(f"{op_name}: block_table batch ({bt_bsz}) must match batch ({bsz})")
    if cache_position.shape[0] != seq_len:
        raise ValueError(
            f"{op_name}: cache_position length ({cache_position.shape[0]}) must match seq_len ({seq_len})"
        )
    if num_pages <= 0 or hkv <= 0 or page_size <= 0 or max_blocks <= 0:
        raise ValueError(
            f"{op_name}: pool and block_table dimensions must be positive "
            f"(num_pages={num_pages}, Hkv={hkv}, page_size={page_size}, max_blocks={max_blocks})"
        )
    return num_pages, hkv, page_size, max_blocks
