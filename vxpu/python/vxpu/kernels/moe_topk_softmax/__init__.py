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

"""Input builder, argument validation, and active-bytes accounting for vxpu::moe_topk_softmax."""

from collections.abc import Sequence
from typing import Any, cast

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x128 k=8",)


def validate_moe_topk_softmax_args(
    logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
) -> int:
    """Validates tensor rank, dtype, and routing parameters for vxpu::moe_topk_softmax.

    Returns num_experts without specializing symbolic leading dimensions during torch.export.
    """
    if logits.ndim < 1:
        raise ValueError(f"moe_topk_softmax: logits must have rank >= 1, got {tuple(logits.shape)}")
    if not logits.is_floating_point():
        raise ValueError(f"moe_topk_softmax: logits must be floating point, got {logits.dtype}")
    if isinstance(top_k, bool):
        raise ValueError("moe_topk_softmax: top_k must be an int, not bool")

    num_experts = int(logits.shape[-1])
    if num_experts <= 0:
        raise ValueError(f"moe_topk_softmax: num_experts ({num_experts}) must be positive")
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"moe_topk_softmax: top_k ({top_k}) must be in [1, {num_experts}]")

    return num_experts


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes HBM bytes read and written by vxpu::moe_topk_softmax."""
    logits = args[0]
    total = int(logits.numel() * logits.element_size())
    if isinstance(out, (tuple, list)):
        for item in cast(Sequence[Any], out):
            if isinstance(item, torch.Tensor):
                total += int(item.numel() * item.element_size())
    elif isinstance(out, torch.Tensor):
        total += int(out.numel() * out.element_size())
    return total


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, int, bool]:
    """Builds synthetic inputs for vxpu::moe_topk_softmax.

    Parses shapes in '{rows}x{E} k={top_k}' format with optional whitespace-separated
    modifiers 'renorm=0|1' (default 1) and a torch dtype name such as 'bfloat16',
    'float16', or 'float32' (default bfloat16).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty moe_topk_softmax shapes {shapes!r}")

    shape_part = tokens[0]
    top_k: int | None = None
    renormalize = True
    dtype: torch.dtype = torch.bfloat16

    for tok in tokens[1:]:
        if tok.startswith("k="):
            top_k = int(tok[2:])
        elif tok.startswith("renorm="):
            val = tok[7:]
            if val not in ("0", "1"):
                raise ValueError(f"invalid renorm modifier {tok!r} in moe_topk_softmax shapes {shapes!r}")
            renormalize = val == "1"
        else:
            parsed = getattr(torch, tok, None)
            if not isinstance(parsed, torch.dtype):
                raise ValueError(f"unknown modifier {tok!r} in moe_topk_softmax shapes {shapes!r}")
            dtype = parsed

    if "x" not in shape_part:
        raise ValueError(f"invalid moe_topk_softmax shapes {shapes!r}; expected '{{rows}}x{{E}} k={{top_k}}'")
    r_str, e_str = shape_part.split("x", 1)
    rows, num_experts = int(r_str), int(e_str)

    if top_k is None:
        raise ValueError(f"moe_topk_softmax shapes {shapes!r} must specify k={{top_k}}")
    if rows <= 0 or num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        raise ValueError(
            f"rows ({rows}), E ({num_experts}), and top_k ({top_k}) must be positive with top_k <= E"
        )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn((rows, num_experts), generator=gen, dtype=dtype).to(device)
    return logits, top_k, renormalize
