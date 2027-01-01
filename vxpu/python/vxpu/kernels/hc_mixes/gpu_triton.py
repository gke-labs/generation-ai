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

import contextlib
from contextlib import AbstractContextManager
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from .. import variant
from .._triton_util import (
    launch_device_context,
    load_triton_kernels,
    make_triton_applies,
    next_pow2,
    register_triton_op,
    require_cuda_triton,
    side_stream_context,
    wrap_triton,
)
from . import validate_hc_mixes_args

HC_MIXES_MAX_HC: int = 16
_SM_COUNTS: dict[int, int] = {}

_proj_norm_kernel: Any
_reduce_sinkhorn_4_kernel: Any
_reduce_sinkhorn_kernel: Any
_proj_norm_kernel, _reduce_sinkhorn_4_kernel, _reduce_sinkhorn_kernel = load_triton_kernels(
    __package__,
    "hc_mixes_proj_norm_kernel",
    "hc_mixes_reduce_sinkhorn_4_kernel",
    "hc_mixes_reduce_sinkhorn_kernel",
)
_base_applies = make_triton_applies(
    _proj_norm_kernel, _reduce_sinkhorn_4_kernel, _reduce_sinkhorn_kernel
)


def _cuda_sm_count(device: torch.device) -> int:
    """Returns the cached SM count for a CUDA device without forcing host sync."""
    cuda_mod: Any = torch.cuda
    idx = device.index if ":" in str(device) else int(cuda_mod.current_device())
    count = _SM_COUNTS.get(idx)
    if count is None:
        props: Any = cuda_mod.get_device_properties(idx)
        count = int(props.multi_processor_count)
        _SM_COUNTS[idx] = count
    return count


def _applies(plan: Any, hc: int = 0, **kwargs: Any) -> bool:
    return bool(hc <= HC_MIXES_MAX_HC and _base_applies(plan, **kwargs))


def select_proj_config(
    rows: int | torch.SymInt, mix_hc: int, k_dim: int, sm_count: int
) -> tuple[int, int, int, int, int, bool]:
    """Selects (bn, bk, split_k, num_warps, num_stages, single_tile) for projection and norm."""
    if type(rows) is not int:
        # Avoid guarding on symbolic leading dims (e.g. dynamic prefill sequence lengths).
        bn = 4 if mix_hc >= 16 else (2 if mix_hc >= 4 else 1)
        bk = 512 if k_dim >= 512 else next_pow2(k_dim, minimum=16)
        num_warps = 4 if bk >= 256 else 2
        single_tile = k_dim <= bk
        num_stages = 1 if single_tile else 2
        return bn, bk, 1, num_warps, num_stages, single_tile

    if rows <= 2 and k_dim >= 2048:
        # Small-batch decode: prefer exact single-tile splits without a K-loop.
        # On wide-SM GPUs (>= 128 SMs, e.g. Blackwell), BK=2048 (SPLIT_K=10, 240 CTAs
        # for K=20480) keeps proj_norm near the HBM floor while cutting partials by 4x
        # so reduce_sinkhorn_4 can unroll coalesced loads with zero 2D reduction.
        bn = 1
        n_tiles = mix_hc
        if sm_count >= 128:
            target_ctas = max(240, sm_count)
            candidates: tuple[tuple[int, int], ...] = ((2048, 4), (1024, 4), (512, 2), (256, 1))
        else:
            target_ctas = max(256, 4 * sm_count)
            candidates = ((1024, 4), (512, 2), (256, 1))
        for bk, warps in candidates:
            if k_dim % bk == 0:
                sk = k_dim // bk
                if 1 <= sk <= 64 and rows * n_tiles * sk >= target_ctas:
                    return bn, bk, sk, warps, 1, True
        bk = 512
        max_splits = max(1, (k_dim + bk - 1) // bk)
        raw_splits = max(1, (target_ctas + rows * n_tiles - 1) // (rows * n_tiles))
        split_k = min(next_pow2(raw_splits, minimum=1), max_splits, 32)
        k_chunk = (((k_dim + split_k - 1) // split_k + bk - 1) // bk) * bk
        single_tile = (k_chunk == bk) and (split_k * bk == k_dim)
        return bn, bk, split_k, 2, (1 if single_tile else 2), single_tile

    if rows <= 8 and k_dim >= 2048 and sm_count >= 128:
        # Speculative verify (e.g. rows=4..8) on wide-SM GPUs: use exact single-tile
        # BN=1 splits so every CTA streams weights in one pass and keeps SPLIT_K <= 20.
        bn = 1
        n_tiles = mix_hc
        target_ctas = max(480, 4 * sm_count)
        for bk, warps in ((1024, 4), (2048, 4), (512, 2)):
            if k_dim % bk == 0:
                sk = k_dim // bk
                if 1 <= sk <= 20 and rows * n_tiles * sk >= target_ctas:
                    return bn, bk, sk, warps, 1, True

    bn = 4 if mix_hc >= 16 else (2 if mix_hc >= 4 else 1)
    n_tiles = (mix_hc + bn - 1) // bn
    bk = 512 if k_dim >= 512 else next_pow2(k_dim, minimum=16)
    target_ctas = max(128, 2 * sm_count)
    max_splits = max(1, (k_dim + bk - 1) // bk)
    split_cap = 16 if mix_hc <= 80 else 8
    raw_splits = max(1, (target_ctas + rows * n_tiles - 1) // (rows * n_tiles))
    split_k = min(next_pow2(raw_splits, minimum=1), max_splits, split_cap)
    k_chunk = (((k_dim + split_k - 1) // split_k + bk - 1) // bk) * bk
    single_tile = (k_chunk == bk) and (split_k * bk == k_dim)
    num_warps = 4 if bk >= 256 else 2
    num_stages = 1 if single_tile else 2
    return bn, bk, split_k, num_warps, num_stages, single_tile


def _run_hc_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
    *,
    side_stream: bool = False,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused hc_mixes in two Triton launches."""
    require_cuda_triton(x, _proj_norm_kernel, _reduce_sinkhorn_4_kernel, _reduce_sinkhorn_kernel)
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

    sm_count = _cuda_sm_count(x.device)
    bn, bk, split_k, proj_warps, proj_stages, single_tile = select_proj_config(
        rows, mix_hc, k_dim, sm_count
    )
    n_tiles = (mix_hc + bn - 1) // bn
    k_chunk = (((k_dim + split_k - 1) // split_k + bk - 1) // bk) * bk
    even_k = (k_dim % bk == 0) and (k_chunk % bk == 0)
    even_n = mix_hc % bn == 0
    hc_pad = next_pow2(hc, minimum=2)
    sk_pad = next_pow2(split_k, minimum=1)
    inv_k = 1.0 / float(k_dim)

    packed_sq = hc == 4
    pm_stride = 32 if packed_sq else mix_hc
    proj_kern: Any = wrap_triton(_proj_norm_kernel, traced=traced)
    stream_ctx: AbstractContextManager[torch.cuda.Stream | None] = (
        side_stream_context(x.device) if (side_stream and not is_fake(x)) else contextlib.nullcontext()
    )

    with launch_device_context(x.device, traced=traced), stream_ctx as side:
        if side is not None:
            for tensor in (x2, w2, sc, base, pre, post, comb):
                tensor.record_stream(side)
        partial_mixes = torch.empty((rows, split_k, pm_stride), dtype=torch.float32, device=x.device)
        partial_sq = (
            partial_mixes
            if packed_sq
            else torch.empty((rows, split_k), dtype=torch.float32, device=x.device)
        )
        proj_kern[(rows, n_tiles, split_k)](
            x2,
            w2,
            partial_mixes,
            partial_sq,
            k_dim,
            mix_hc,
            k_chunk,
            SPLIT_K=split_k,
            PM_STRIDE=pm_stride,
            PACKED_SQ=packed_sq,
            BN=bn,
            BK=bk,
            EVEN_K=even_k,
            EVEN_N=even_n,
            SINGLE_TILE=single_tile,
            num_warps=proj_warps,
            num_stages=proj_stages,
        )
        if hc == 4:
            reduce4_kern: Any = wrap_triton(_reduce_sinkhorn_4_kernel, traced=traced)
            reduce4_kern[(rows,)](
                partial_mixes,
                sc,
                base,
                pre,
                post,
                comb,
                inv_k,
                float(norm_eps),
                float(hc_eps),
                SPLIT_K=split_k,
                ITERS=int(hc_sinkhorn_iters),
                num_warps=1,
            )
        else:
            sinkhorn_warps = 1 if hc_pad <= 8 else 2
            reduce_kern: Any = wrap_triton(_reduce_sinkhorn_kernel, traced=traced)
            reduce_kern[(rows,)](
                partial_mixes,
                partial_sq,
                sc,
                base,
                pre,
                post,
                comb,
                inv_k,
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
    side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_hc_mixes(
        x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps,
        side_stream=side_stream, traced=True,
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
    side_stream: bool = False,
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
            bool(side_stream),
        )
        return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1]), cast(torch.Tensor, res[2])
    return _run_hc_mixes(
        x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps,
        side_stream=side_stream, traced=False,
    )
