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

"""Input builder and active-bytes hooks for vxpu::fp4_indexed_matvec_weighted_sum."""

from typing import Any

import torch

from .. import fp4_indexed_matvec as base

# DeepSeek-V4.1-Flash MoE down_proj + weighted sum + residual shapes (TP=4 b=1 and b=8).
SCORE_SHAPES: tuple[str, ...] = (
    "1x1152->5120 e=384 k=6 residual",
    "8x1152->5120 e=384 k=6 residual",
)


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written for vxpu::fp4_indexed_matvec_weighted_sum."""
    total = base.active_bytes(args[:4], out)
    expert_weights = args[4]
    total += expert_weights.numel() * expert_weights.element_size()
    if len(args) > 5 and isinstance(args[5], torch.Tensor):
        total += args[5].numel() * args[5].element_size()
    return total


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Builds synthetic inputs for vxpu::fp4_indexed_matvec_weighted_sum.

    Accepts the same specification as vxpu::fp4_indexed_matvec plus optional modifiers:
    - 'residual': include an [M, N] residual tensor matching x.dtype
    - 'float16': cast x and residual to float16 (default bfloat16)
    - 'wt_bf16': cast expert_weights to bfloat16 (default float32)
    """
    tokens = shapes.strip().split()
    base_tokens: list[str] = []
    with_residual = False
    x_dtype = torch.bfloat16
    wt_dtype = torch.float32
    for tok in tokens:
        if tok == "residual":
            with_residual = True
        elif tok == "float16":
            x_dtype = torch.float16
        elif tok == "wt_bf16":
            wt_dtype = torch.bfloat16
        elif tok != "3d":
            base_tokens.append(tok)
    base_tokens.append("3d")
    x, packed_weight, scale, expert_indices = base.inputs(" ".join(base_tokens), device=device, seed=seed)
    if x_dtype != x.dtype:
        x = x.to(x_dtype)
    m, top_k = int(expert_indices.shape[0]), int(expert_indices.shape[1])
    n = int(packed_weight.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    expert_weights = torch.softmax(
        torch.randn((m, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device=device, dtype=wt_dtype)
    residual: torch.Tensor | None = None
    if with_residual:
        residual = torch.randn((m, n), generator=gen, dtype=torch.float32).to(device=device, dtype=x_dtype)
    base.validate_fp4_indexed_matvec_weighted_sum_args(
        x, packed_weight, scale, expert_indices, expert_weights, residual
    )
    return x, packed_weight, scale, expert_indices, expert_weights, residual
