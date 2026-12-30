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

"""Input builder and argument validation for vxpu::hc_post_pre_rmsnorm."""

import math

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1x4x5120",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_hc_post_pre_rmsnorm_args(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[int, int]:
    """Validates tensor ranks, devices, shapes, dtypes, and epsilon for vxpu::hc_post_pre_rmsnorm.

    Returns (hc, hidden_size) without specializing symbolic leading dimensions.
    """
    if residual.ndim < 2:
        raise ValueError(f"hc_post_pre_rmsnorm: residual must have rank >= 2, got {tuple(residual.shape)}")
    if not (
        y.is_floating_point()
        and residual.is_floating_point()
        and post.is_floating_point()
        and comb.is_floating_point()
        and pre_mix.is_floating_point()
        and weight.is_floating_point()
    ):
        raise ValueError(
            "hc_post_pre_rmsnorm: y/residual/post/comb/pre_mix/weight must be floating point, "
            f"got {y.dtype}/{residual.dtype}/{post.dtype}/{comb.dtype}/{pre_mix.dtype}/{weight.dtype}"
        )
    if (
        y.device != residual.device
        or post.device != residual.device
        or comb.device != residual.device
        or pre_mix.device != residual.device
        or weight.device != residual.device
    ):
        raise ValueError(
            f"hc_post_pre_rmsnorm: y ({y.device}), post ({post.device}), comb ({comb.device}), "
            f"pre_mix ({pre_mix.device}), and weight ({weight.device}) must match residual ({residual.device})"
        )
    lead = residual.shape[:-2]
    hc = int(residual.shape[-2])
    hidden_size = int(residual.shape[-1])
    if hc <= 0 or hidden_size <= 0:
        raise ValueError(f"hc_post_pre_rmsnorm: hc ({hc}) and hidden_size ({hidden_size}) must be positive")
    if y.shape != (*lead, hidden_size):
        raise ValueError(f"hc_post_pre_rmsnorm: y {tuple(y.shape)} must match {(*lead, hidden_size)}")
    if post.shape != (*lead, hc):
        raise ValueError(f"hc_post_pre_rmsnorm: post {tuple(post.shape)} must match {(*lead, hc)}")
    if comb.shape != (*lead, hc, hc):
        raise ValueError(f"hc_post_pre_rmsnorm: comb {tuple(comb.shape)} must match {(*lead, hc, hc)}")
    if pre_mix.shape != (*lead, hc):
        raise ValueError(f"hc_post_pre_rmsnorm: pre_mix {tuple(pre_mix.shape)} must match {(*lead, hc)}")
    if weight.ndim != 1 or int(weight.shape[0]) != hidden_size:
        raise ValueError(
            f"hc_post_pre_rmsnorm: weight must have shape ({hidden_size},), got {tuple(weight.shape)}"
        )
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"hc_post_pre_rmsnorm: eps must be finite and non-negative, got {eps}")
    return hc, hidden_size


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::hc_post_pre_rmsnorm.

    Parses '{b}x{s}x{hc}x{H}' (or '{rows}x{hc}x{H}') with optional dtype
    ('bfloat16', 'float16', 'float32', default 'bfloat16') and 'eps=<float>' (default 1e-20).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty hc_post_pre_rmsnorm shapes {shapes!r}")
    dims = [int(p) for p in tokens[0].split("x")]
    if len(dims) < 2 or any(d <= 0 for d in dims):
        raise ValueError(
            f"invalid hc_post_pre_rmsnorm shape {tokens[0]!r}; expected '{{...}}x{{hc}}x{{H}}'"
        )

    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-20
    for tok in tokens[1:]:
        if tok.startswith("eps="):
            eps = float(tok[4:])
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown hc_post_pre_rmsnorm modifier {tok!r} in {shapes!r}")

    lead, hc, hidden_size = dims[:-2], dims[-2], dims[-1]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y = torch.randn((*lead, hidden_size), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    residual = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    post = (2.0 * torch.sigmoid(torch.randn((*lead, hc), generator=gen, dtype=torch.float32))).to(device=device)
    comb = torch.softmax(torch.randn((*lead, hc, hc), generator=gen, dtype=torch.float32), dim=-1).to(device=device)
    pre_mix = torch.sigmoid(torch.randn((*lead, hc), generator=gen, dtype=torch.float32)).to(device=device)
    weight = (1.0 + 0.05 * torch.randn((hidden_size,), generator=gen, dtype=torch.float32)).to(
        device=device, dtype=dtype
    )
    return y, residual, post, comb, pre_mix, weight, eps
