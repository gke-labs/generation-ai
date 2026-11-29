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

"""Input builder and argument validation for vxpu::fused_add_rmsnorm."""

import math

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x2048",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_fused_add_rmsnorm_args(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> int:
    """Validates tensor ranks, shapes, dtypes, and epsilon for vxpu::fused_add_rmsnorm.

    Returns hidden_size without specializing symbolic leading dimensions.
    """
    if x.ndim < 1:
        raise ValueError(f"fused_add_rmsnorm: x must have rank >= 1, got {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"fused_add_rmsnorm: x must be floating point, got {x.dtype}")
    if residual.shape != x.shape:
        raise ValueError(
            f"fused_add_rmsnorm: residual {tuple(residual.shape)} must match x {tuple(x.shape)}"
        )
    if residual.dtype != x.dtype:
        raise ValueError(
            f"fused_add_rmsnorm: residual dtype {residual.dtype} must match x dtype {x.dtype}"
        )
    hidden_size = int(x.shape[-1])
    if hidden_size <= 0:
        raise ValueError(f"fused_add_rmsnorm: hidden_size must be positive, got {hidden_size}")
    if weight.ndim != 1 or int(weight.shape[0]) != hidden_size:
        raise ValueError(
            f"fused_add_rmsnorm: weight must have shape ({hidden_size},), got {tuple(weight.shape)}"
        )
    if weight.dtype != x.dtype:
        raise ValueError(
            f"fused_add_rmsnorm: weight dtype {weight.dtype} must match x dtype {x.dtype}"
        )
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"fused_add_rmsnorm: eps must be finite and non-negative, got {eps}")
    return hidden_size


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::fused_add_rmsnorm.

    Parses '{rows}x{H}' or '{b}x{s}x{H}' with optional dtype ('bfloat16', 'float16',
    'float32', default 'bfloat16') and 'eps=<float>' (default 1e-6).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty fused_add_rmsnorm shapes {shapes!r}")

    dims = [int(p) for p in tokens[0].split("x")]
    if len(dims) < 2 or any(d <= 0 for d in dims):
        raise ValueError(f"invalid fused_add_rmsnorm shape {tokens[0]!r}; expected '{{rows}}x{{H}}'")

    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-6
    for tok in tokens[1:]:
        if tok.startswith("eps="):
            eps = float(tok[4:])
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown fused_add_rmsnorm modifier {tok!r} in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    residual = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = (1.0 + 0.05 * torch.randn((dims[-1],), generator=gen, dtype=torch.float32)).to(
        device=device, dtype=dtype
    )
    return x, residual, weight, eps
