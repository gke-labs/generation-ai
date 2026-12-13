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

import importlib
from typing import Any

import torch

from .. import variant
from .._paged_kv import next_pow2
from . import validate_paged_kv_write_args

PAGED_KV_WRITE_MAX_HEAD_DIM: int = 256

_triton: Any = None
_write_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel_mod: Any = importlib.import_module(f"{__package__}._triton_kernel")
    _write_kernel = _kernel_mod.paged_kv_write_kernel
except ImportError:
    _triton = None
    _write_kernel = None


def _applies(plan: Any, head_dim: int = 0, **_: Any) -> bool:
    """Returns True when Triton CUDA is available and head_dim fits paged_kv_write."""
    return bool(
        plan["triton"]
        and head_dim <= PAGED_KV_WRITE_MAX_HEAD_DIM
        and _triton is not None
        and _write_kernel is not None
        and torch.cuda.is_available()
    )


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
    traced: bool = False,
) -> None:
    """Launches the fused Triton K/V scatter kernel into k_pool and v_pool."""
    if _write_kernel is None:
        raise RuntimeError("Triton is not available")
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    kernel: Any = wrap_triton(_write_kernel) if traced else _write_kernel
    bd = max(16, next_pow2(head_dim))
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
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        v_pool.stride(3),
        block_table.stride(0),
        block_table.stride(1),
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
    traced: bool = False,
) -> None:
    """Validates inputs and scatters K/V tokens into paged KV pools on CUDA."""
    if _write_kernel is None:
        raise RuntimeError("Triton is not available")
    if not k.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {k.device}")

    bsz, hkv, seq_len, num_pages, page_size, max_blocks, head_dim = validate_paged_kv_write_args(
        k, v, k_pool, v_pool, block_table, cache_position
    )
    if head_dim > PAGED_KV_WRITE_MAX_HEAD_DIM:
        raise ValueError(
            f"paged_kv_write gpu_triton supports head_dim <= {PAGED_KV_WRITE_MAX_HEAD_DIM}, got {head_dim}"
        )
    if seq_len == 0:
        return

    k_in = k if k.stride(-1) == 1 else k.contiguous()
    v_in = v if v.stride(-1) == 1 else v.contiguous()
    pos_in = cache_position if cache_position.is_contiguous() else cache_position.contiguous()
    s_cap = max_blocks * page_size

    if traced or k.device.index == torch.cuda.current_device():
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
            traced=traced,
        )
    else:
        with torch.cuda.device(k.device):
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
                traced=False,
            )


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::paged_kv_write", mutates_args=("k_pool", "v_pool"))
    def _paged_kv_write_triton_op(
        k: torch.Tensor,
        v: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        block_table: torch.Tensor,
        cache_position: torch.Tensor,
    ) -> None:
        _run_paged_kv_write(k, v, k_pool, v_pool, block_table, cache_position, traced=True)


@variant(
    when="fused Triton CUDA kernel that scatters K and V tokens into paged KV pool slots in one launch",
    applies=_applies,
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
