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

"""Input builder and argument validation for vxpu::hc_mixes."""

import math

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1x4x5120",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_hc_mixes_args(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
) -> tuple[int, int]:
    """Validates tensor ranks, devices, shapes, dtypes, and scalars for vxpu::hc_mixes.

    Returns (hc, hidden_size) without specializing symbolic leading dimensions.
    """
    if x.ndim < 2:
        raise ValueError(f"hc_mixes: x must have rank >= 2, got {tuple(x.shape)}")
    if not (
        x.is_floating_point()
        and hc_fn.is_floating_point()
        and hc_scale.is_floating_point()
        and hc_base.is_floating_point()
    ):
        raise ValueError(
            "hc_mixes: x/hc_fn/hc_scale/hc_base must be floating point, "
            f"got {x.dtype}/{hc_fn.dtype}/{hc_scale.dtype}/{hc_base.dtype}"
        )
    if hc_fn.device != x.device or hc_scale.device != x.device or hc_base.device != x.device:
        raise ValueError(
            f"hc_mixes: hc_fn ({hc_fn.device}), hc_scale ({hc_scale.device}), and "
            f"hc_base ({hc_base.device}) must match x ({x.device})"
        )
    hc = int(x.shape[-2])
    hidden_size = int(x.shape[-1])
    if hc <= 0 or hidden_size <= 0:
        raise ValueError(f"hc_mixes: hc ({hc}) and hidden_size ({hidden_size}) must be positive")
    mix_hc = (2 + hc) * hc
    hc_dim = hc * hidden_size
    if hc_fn.ndim != 2 or int(hc_fn.shape[0]) != mix_hc or int(hc_fn.shape[1]) != hc_dim:
        raise ValueError(
            f"hc_mixes: hc_fn must have shape ({mix_hc}, {hc_dim}), got {tuple(hc_fn.shape)}"
        )
    if hc_scale.ndim != 1 or int(hc_scale.shape[0]) != 3:
        raise ValueError(f"hc_mixes: hc_scale must have shape (3,), got {tuple(hc_scale.shape)}")
    if hc_base.ndim != 1 or int(hc_base.shape[0]) != mix_hc:
        raise ValueError(f"hc_mixes: hc_base must have shape ({mix_hc},), got {tuple(hc_base.shape)}")
    if hc_sinkhorn_iters < 1:
        raise ValueError(f"hc_mixes: hc_sinkhorn_iters must be >= 1, got {hc_sinkhorn_iters}")
    if not math.isfinite(norm_eps) or norm_eps < 0.0:
        raise ValueError(f"hc_mixes: norm_eps must be finite and non-negative, got {norm_eps}")
    if not math.isfinite(hc_eps) or hc_eps < 0.0:
        raise ValueError(f"hc_mixes: hc_eps must be finite and non-negative, got {hc_eps}")
    return hc, hidden_size


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, float, float]:
    """Builds synthetic inputs for vxpu::hc_mixes.

    Parses '{b}x{s}x{hc}x{H}' (or '{rows}x{hc}x{H}') with optional dtype
    ('bfloat16', 'float16', 'float32', default 'bfloat16'), 'iters=<int>'
    (default 20), 'norm_eps=<float>' (default 1e-20), and 'hc_eps=<float>'
    (default 1e-6).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty hc_mixes shapes {shapes!r}")
    dims = [int(p) for p in tokens[0].split("x")]
    if len(dims) < 2 or any(d <= 0 for d in dims):
        raise ValueError(f"invalid hc_mixes shape {tokens[0]!r}; expected '{{...}}x{{hc}}x{{H}}'")

    dtype: torch.dtype = torch.bfloat16
    hc_sinkhorn_iters: int = 20
    norm_eps: float = 1e-20
    hc_eps: float = 1e-6
    for tok in tokens[1:]:
        if tok.startswith("iters="):
            hc_sinkhorn_iters = int(tok[6:])
        elif tok.startswith("norm_eps="):
            norm_eps = float(tok[9:])
        elif tok.startswith("hc_eps="):
            hc_eps = float(tok[7:])
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown hc_mixes modifier {tok!r} in {shapes!r}")

    hc = dims[-2]
    hidden_size = dims[-1]
    mix_hc = (2 + hc) * hc
    hc_dim = hc * hidden_size

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    hc_fn = (0.02 * torch.randn((mix_hc, hc_dim), generator=gen, dtype=torch.float32)).to(device=device)
    hc_scale = (0.1 * torch.randn((3,), generator=gen, dtype=torch.float32)).to(device=device)
    hc_base = (0.1 * torch.randn((mix_hc,), generator=gen, dtype=torch.float32)).to(device=device)
    return x, hc_fn, hc_scale, hc_base, hc_sinkhorn_iters, norm_eps, hc_eps
