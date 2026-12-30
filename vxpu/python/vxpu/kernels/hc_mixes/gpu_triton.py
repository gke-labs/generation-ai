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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::hc_mixes."""

from typing import Any, cast

import torch

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    wrap_triton,
)
from . import validate_hc_mixes_args

HC_MIXES_MAX_HC: int = 16

_proj_norm_kernel: Any
_reduce_sinkhorn_kernel: Any
_proj_norm_kernel, _reduce_sinkhorn_kernel = load_triton_kernels(
    __package__,
    "hc_mixes_proj_norm_kernel",
    "hc_mixes_reduce_sinkhorn_kernel",
)
_base_applies = make_triton_applies(_proj_norm_kernel, _reduce_sinkhorn_kernel)


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_MIXES_MAX_HC and _base_applies(plan, **kwargs))


def _select_proj_config(
    rows: int | torch.SymInt, mix_hc: int, k_dim: int
) -> tuple[int, int, int, int]:
    """Selects (bn, bk, split_k, num_warps) for the split-K projection and norm kernel."""
    if type(rows) is not int:
        # Avoid guarding on symbolic leading dims (e.g. dynamic prefill sequence lengths).
        bn = 4 if mix_hc >= 16 else (2 if mix_hc >= 4 else 1)
        bk = 512 if k_dim >= 512 else next_pow2(k_dim, minimum=16)
        num_warps = 4 if bk >= 256 else 2
        return bn, bk, 1, num_warps

    if rows <= 2 and k_dim >= 2048:
        # Small-batch decode: use 1 output row per CTA with split-K to maximize SM occupancy
        # (~192 CTAs for hc=4, mix_hc=24, split_k=8) while keeping stage-2 reduction compact.
        bn = 1
        bk = 256
        n_tiles = mix_hc
        target_ctas = 192
        split_cap = 8 if mix_hc >= 16 else 16
        max_splits = max(1, (k_dim + bk - 1) // bk)
        raw_splits = max(1, (target_ctas + rows * n_tiles - 1) // (rows * n_tiles))
        split_k = min(next_pow2(raw_splits, minimum=1), max_splits, split_cap)
        return bn, bk, split_k, 2

    bn = 4 if mix_hc >= 16 else (2 if mix_hc >= 4 else 1)
    n_tiles = (mix_hc + bn - 1) // bn
    bk = 512 if k_dim >= 512 else next_pow2(k_dim, minimum=16)
    target_ctas = 128
    max_splits = max(1, (k_dim + bk - 1) // bk)
    split_cap = 16 if mix_hc <= 80 else 8
    raw_splits = max(1, (target_ctas + rows * n_tiles - 1) // (rows * n_tiles))
    split_k = min(next_pow2(raw_splits, minimum=1), max_splits, split_cap)
    num_warps = 4 if bk >= 256 else 2
    return bn, bk, split_k, num_warps


def _run_hc_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused hc_mixes in two Triton launches."""
    require_cuda_triton(x, _proj_norm_kernel, _reduce_sinkhorn_kernel)
    hc, hidden_size = validate_hc_mixes_args(
        x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps
    )
    if hc > HC_MIXES_MAX_HC:
        raise ValueError(f"hc_mixes gpu_triton supports hc <= {HC_MIXES_MAX_HC}, got {hc}")

    lead = x.shape[:-2]
    mix_hc = (2 + hc) * hc
    k_dim = hc * hidden_size

    x2 = x.contiguous().reshape(-1, k_dim)
    rows: int | torch.SymInt = x2.shape[0]
    w2 = hc_fn if hc_fn.is_contiguous() else hc_fn.contiguous()
    sc = hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous()
    base = hc_base if hc_base.is_contiguous() else hc_base.contiguous()

    pre = torch.empty((rows, hc), dtype=torch.float32, device=x.device)
    post = torch.empty((rows, hc), dtype=torch.float32, device=x.device)
    comb = torch.empty((rows, hc, hc), dtype=torch.float32, device=x.device)

    if type(rows) is int and rows == 0:
        return pre.reshape((*lead, hc)), post.reshape((*lead, hc)), comb.reshape((*lead, hc, hc))

    bn, bk, split_k, proj_warps = _select_proj_config(rows, mix_hc, k_dim)
    n_tiles = (mix_hc + bn - 1) // bn
    k_chunk = (((k_dim + split_k - 1) // split_k + bk - 1) // bk) * bk
    even_k = (k_dim % bk == 0) and (k_chunk % bk == 0)
    even_n = mix_hc % bn == 0
    hc_pad = next_pow2(hc, minimum=2)
    sk_pad = next_pow2(split_k, minimum=1)
    sinkhorn_warps = 1 if hc_pad <= 8 else 2

    partial_mixes = torch.empty((rows, split_k, mix_hc), dtype=torch.float32, device=x.device)
    partial_sq = torch.empty((rows, split_k), dtype=torch.float32, device=x.device)

    proj_kern: Any = wrap_triton(_proj_norm_kernel, traced=traced)
    reduce_kern: Any = wrap_triton(_reduce_sinkhorn_kernel, traced=traced)

    with launch_device_context(x.device, traced=traced):
        proj_kern[(rows, n_tiles, split_k)](
            x2,
            w2,
            partial_mixes,
            partial_sq,
            k_dim,
            mix_hc,
            k_chunk,
            SPLIT_K=split_k,
            BN=bn,
            BK=bk,
            EVEN_K=even_k,
            EVEN_N=even_n,
            num_warps=proj_warps,
        )
        reduce_kern[(rows,)](
            partial_mixes,
            partial_sq,
            sc,
            base,
            pre,
            post,
            comb,
            k_dim,
            float(norm_eps),
            float(hc_eps),
            HC=hc,
            HC_PAD=hc_pad,
            SPLIT_K=split_k,
            SK_PAD=sk_pad,
            ITERS=int(hc_sinkhorn_iters),
            num_warps=sinkhorn_warps,
        )

    return pre.reshape((*lead, hc)), post.reshape((*lead, hc)), comb.reshape((*lead, hc, hc))


@register_triton_op("vxpu_triton::hc_mixes")
def _hc_mixes_triton_op(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_hc_mixes(
        x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps, traced=True
    )


@variant(
    when="fused two-launch Triton CUDA Hyper-Connection RMS norm, hc_fn projection, and Sinkhorn split",
    applies=_applies,
)
def gpu_triton(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes fused Hyper-Connection RMS norm, hc_fn projection, and Sinkhorn split on CUDA."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        res = op_ns.hc_mixes(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            int(hc_sinkhorn_iters),
            float(norm_eps),
            float(hc_eps),
        )
        return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1]), cast(torch.Tensor, res[2])
    return _run_hc_mixes(
        x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps, traced=False
    )
