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

"""Custom op, selection context, fake, and reference implementation for vxpu::hc_mixes."""

import contextlib
from contextlib import AbstractContextManager
from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake
import torch.nn.functional as F

from ... import ops, plan
from .._triton_util import side_stream_context
from . import validate_hc_mixes_args


@ops.register_op("vxpu::hc_mixes", mutates_args=())  # pure tensor work on every device: capturable
def hc_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes fused Hyper-Connection RMS normalization, linear projection, and Sinkhorn split.

    Flattens x [..., hc, H] to [..., hc*H] in FP32, projects with hc_fn [(2+hc)*hc, hc*H]
    scaled by rsqrt(mean(xf^2) + norm_eps), and splits into (pre, post, comb) in FP32 with
    shapes ([..., hc], [..., hc], [..., hc, hc]). When ``side_stream`` is True on CUDA,
    runs on the cached per-device side stream so main-stream ops can overlap until a
    consumer calls ``wait_side_stream``.
    """
    hc, _ = validate_hc_mixes_args(x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps)
    if x.is_meta:
        lead = x.shape[:-2]
        return (
            x.new_empty((*lead, hc), dtype=torch.float32),
            x.new_empty((*lead, hc), dtype=torch.float32),
            x.new_empty((*lead, hc, hc), dtype=torch.float32),
        )
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ops.select(
            "vxpu::hc_mixes",
            x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps, side_stream,
        ).fn(x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps, side_stream),
    )


@ops.register_context("vxpu::hc_mixes")
def _hc_mixes_context(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    side_stream: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, row count, and hc width for vxpu::hc_mixes."""
    del side_stream
    hc, _ = validate_hc_mixes_args(x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps)
    lead = x.shape[:-2]
    ctx: dict[str, Any] = {"hc": hc}
    if all(type(d) is int for d in lead):
        rows = 1
        for d in lead:
            rows *= int(d)
        ctx["rows"] = rows
    shape = "x".join(str(d) for d in x.shape)
    return x.device.type, shape, ctx


@plan.implementation(
    "vxpu::hc_mixes",
    "reference",
    when="FP32 RMS norm, hc_fn projection, and Sinkhorn-Knopp split matching DeepSeekV41DecoderLayer._hc_mixes",
    reference=True,
)
def _hc_mixes_reference(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc, _ = validate_hc_mixes_args(x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps)
    use_side = side_stream and not is_fake(x)
    main_stream = torch.cuda.current_stream(x.device) if (use_side and x.is_cuda) else None
    stream_ctx: AbstractContextManager[torch.cuda.Stream | None] = (
        side_stream_context(x.device) if use_side else contextlib.nullcontext()
    )
    with stream_ctx as side:
        if side is not None:
            for tensor in (x, hc_fn, hc_scale, hc_base):
                tensor.record_stream(side)
        xf = x.flatten(-2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
        mixes = F.linear(xf, hc_fn.float()) * rsqrt
        sc = hc_scale.float()
        base = hc_base.float()
        pre = torch.sigmoid(mixes[..., :hc] * sc[0] + base[:hc]) + hc_eps
        post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * sc[1] + base[hc : 2 * hc])
        comb = (mixes[..., 2 * hc :] * sc[2] + base[2 * hc :]).reshape(*mixes.shape[:-1], hc, hc)
        comb = comb.softmax(dim=-1) + hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
        for _ in range(hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
        out = (pre.contiguous(), post.contiguous(), comb.contiguous())
        if side is not None and main_stream is not None:
            for tensor in out:
                tensor.record_stream(main_stream)
    return out


@ops.register_fake("vxpu::hc_mixes")
def _hc_mixes_fake(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    side_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del side_stream
    hc, _ = validate_hc_mixes_args(x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps)
    lead = x.shape[:-2]
    return (
        x.new_empty((*lead, hc), dtype=torch.float32),
        x.new_empty((*lead, hc), dtype=torch.float32),
        x.new_empty((*lead, hc, hc), dtype=torch.float32),
    )
