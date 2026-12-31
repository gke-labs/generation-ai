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

"""Input builder and active-bytes hooks for vxpu::fp4_indexed_matvec_swiglu."""

import math
from typing import Any

import torch

from .. import fp4_indexed_matvec as base

# DeepSeek-V4.1-Flash MoE gate_up_proj + clamped SwiGLU shapes (TP=4 b=1 and b=8).
SCORE_SHAPES: tuple[str, ...] = (
    "1x5120->1152 e=384 k=6 limit=10",
    "8x5120->1152 e=384 k=6 limit=10",
)


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::fp4_indexed_matvec_swiglu."""
    return base.active_bytes(args, out)


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::fp4_indexed_matvec_swiglu.

    Accepts the same specification as vxpu::fp4_indexed_matvec with even N (concatenated
    [gate; up] weight row count) and an optional 'limit={swiglu_limit}' modifier (default 0.0).
    """
    tokens = shapes.strip().split()
    base_tokens: list[str] = []
    swiglu_limit: float | None = None
    for tok in tokens:
        if tok.startswith("limit="):
            val = float(tok[6:])
            if swiglu_limit is not None and swiglu_limit != val:
                raise ValueError(f"conflicting fp4_indexed_matvec_swiglu limits in {shapes!r}")
            swiglu_limit = val
        else:
            base_tokens.append(tok)

    limit = swiglu_limit if swiglu_limit is not None else 0.0
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError(
            f"fp4_indexed_matvec_swiglu: swiglu_limit must be finite and non-negative, got {limit}"
        )

    x, packed_weight, scale, expert_indices = base.inputs(" ".join(base_tokens), device=device, seed=seed)
    base.validate_fp4_indexed_matvec_swiglu_args(x, packed_weight, scale, expert_indices, limit)
    return x, packed_weight, scale, expert_indices, limit
