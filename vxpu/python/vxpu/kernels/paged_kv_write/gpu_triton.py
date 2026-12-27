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

"""Fused Triton CUDA scatter variant (gpu_triton) of vxpu::paged_kv_write."""

from typing import Any

import torch

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernel,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_paged_kv_write_args

PAGED_KV_WRITE_MAX_HEAD_DIM: int = 256

_write_kernel: Any = load_triton_kernel(__package__, "paged_kv_write_kernel")


def _launch_paged_kv_write(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    bsz: int,
    hkv: int,
    seq_len: int,
    num_pages: int,
    page_size: int,
    s_cap: int,
    head_dim: int,
    *,
    layer_idx: int = 0,
    traced: bool = False,
) -> None:
    """Launches the fused Triton K/V scatter kernel into k_pool and v_pool."""
    if _write_kernel is None:
        raise RuntimeError("Triton is not available")
    if k_pool.ndim == 5:
        skp_l, skp_p, skp_h, skp_s, skp_d = k_pool.stride()
        svp_l, svp_p, svp_h, svp_s, svp_d = v_pool.stride()
    else:
        skp_l, svp_l = 0, 0
        skp_p, skp_h, skp_s, skp_d = k_pool.stride()
        svp_p, svp_h, svp_s, svp_d = v_pool.stride()
    kernel: Any = wrap_triton(_write_kernel, traced=traced)
    bd = next_pow2(head_dim, minimum=16)
    kernel[(seq_len, bsz * hkv)](
        k,
        v,
        k_pool,
        v_pool,
        block_table,
        cache_position,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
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
        block_table.stride(0),
        block_table.stride(1),
        layer_idx,
        hkv,
        s_cap,
        num_pages,
        PAGE_SIZE=page_size,
        D=head_dim,
        BD=bd,
        num_warps=4,
    )


def _run_paged_kv_write(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    *,
    layer_idx: int | None = None,
    traced: bool = False,
) -> None:
    """Validates inputs and scatters K/V tokens into 4D or 5D paged KV pools on CUDA."""
    require_cuda_triton(k, _write_kernel)

    bsz, hkv, seq_len, num_pages, page_size, max_blocks, head_dim = validate_paged_kv_write_args(
        k, v, k_pool, v_pool, block_table, cache_position, layer_idx=layer_idx
    )
    if head_dim > PAGED_KV_WRITE_MAX_HEAD_DIM:
        op_name = "paged_kv_write" if layer_idx is None else "paged_kv_write_layer"
        raise ValueError(
            f"{op_name} gpu_triton supports head_dim <= {PAGED_KV_WRITE_MAX_HEAD_DIM}, got {head_dim}"
        )
    if seq_len == 0:
        return

    k_in = k if k.stride(-1) == 1 else k.contiguous()
    v_in = v if v.stride(-1) == 1 else v.contiguous()
    pos_in = cache_position if cache_position.is_contiguous() else cache_position.contiguous()
    s_cap = max_blocks * page_size

    with launch_device_context(k.device, traced=traced):
        _launch_paged_kv_write(
            k_in,
            v_in,
            k_pool,
            v_pool,
            block_table,
            pos_in,
            bsz,
            hkv,
            seq_len,
            num_pages,
            page_size,
            s_cap,
            head_dim,
            layer_idx=0 if layer_idx is None else layer_idx,
            traced=traced,
        )


@register_triton_op("vxpu_triton::paged_kv_write", mutates_args=("k_pool", "v_pool"))
def _paged_kv_write_triton_op(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
) -> None:
    _run_paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position, traced=True)


@register_triton_op("vxpu_triton::paged_kv_write_layer", mutates_args=("k_pool", "v_pool"))
def _paged_kv_write_layer_triton_op(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    layer_idx: int,
) -> None:
    _run_paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position, layer_idx=layer_idx, traced=True)


@variant(
    when="fused Triton CUDA kernel that scatters K and V tokens into paged KV pool slots in one launch",
    applies=make_triton_applies(_write_kernel, max_head_dim=PAGED_KV_WRITE_MAX_HEAD_DIM),
)
def gpu_triton(
    k: torch.Tensor,
    v: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    *,
    tk: Any = None,
) -> None:
    """Scatters K and V tokens into physical KV pool slots using block_table and cache_position on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        op_ns.paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position)
        return
    _run_paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position, traced=False)
