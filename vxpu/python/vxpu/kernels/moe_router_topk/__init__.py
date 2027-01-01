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

"""Input builder, argument validation, and active-bytes accounting for vxpu::moe_router_topk."""

from collections.abc import Sequence
import math
from typing import Any, cast

import torch

SCORE_SHAPES: tuple[str, ...] = (
    "1x5120->384 k=6",
    "1x5120->16 k=6",
    "4x5120->384 k=6",
    "4x5120->16 k=6",
)

SCORING_FUNC_CODES: dict[str, int] = {
    "sqrtsoftplus": 0,
    "sigmoid": 1,
    "softmax": 2,
}

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_moe_router_topk_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    scoring_func: str,
    gate_temp: float,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[int, int]:
    """Validates tensor ranks, shapes, dtypes, devices, and routing parameters for vxpu::moe_router_topk.

    Returns (num_experts, hidden_size) without specializing symbolic leading dimensions on x.
    """
    if x.ndim < 1:
        raise ValueError(f"moe_router_topk: x must have rank >= 1, got {tuple(x.shape)}")
    if not (
        x.is_floating_point()
        and weight.is_floating_point()
        and e_score_correction_bias.is_floating_point()
    ):
        raise ValueError(
            "moe_router_topk: x, weight, and e_score_correction_bias must be floating point, "
            f"got {x.dtype}/{weight.dtype}/{e_score_correction_bias.dtype}"
        )
    if weight.device != x.device or e_score_correction_bias.device != x.device:
        raise ValueError(
            f"moe_router_topk: weight ({weight.device}) and e_score_correction_bias "
            f"({e_score_correction_bias.device}) must match x ({x.device})"
        )
    if weight.ndim != 2:
        raise ValueError(f"moe_router_topk: weight must have rank 2, got {tuple(weight.shape)}")
    num_experts = int(weight.shape[0])
    hidden_size = int(weight.shape[1])
    if num_experts <= 0 or hidden_size <= 0:
        raise ValueError(
            f"moe_router_topk: num_experts ({num_experts}) and hidden_size ({hidden_size}) must be positive"
        )
    if int(x.shape[-1]) != hidden_size:
        raise ValueError(
            f"moe_router_topk: x last dimension ({int(x.shape[-1])}) must match weight H ({hidden_size})"
        )
    if e_score_correction_bias.ndim != 1 or int(e_score_correction_bias.shape[0]) != num_experts:
        raise ValueError(
            f"moe_router_topk: e_score_correction_bias must have shape ({num_experts},), "
            f"got {tuple(e_score_correction_bias.shape)}"
        )
    if isinstance(top_k, bool):
        raise ValueError("moe_router_topk: top_k must be an int, not bool")
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"moe_router_topk: top_k ({top_k}) must be in [1, {num_experts}]")
    if scoring_func not in SCORING_FUNC_CODES:
        supported = ", ".join(sorted(SCORING_FUNC_CODES))
        raise ValueError(
            f"moe_router_topk: unsupported scoring_func {scoring_func!r}; expected one of {supported}"
        )
    if not math.isfinite(gate_temp) or gate_temp <= 0.0:
        raise ValueError(f"moe_router_topk: gate_temp must be finite and positive, got {gate_temp}")
    if not math.isfinite(routed_scaling_factor):
        raise ValueError(
            f"moe_router_topk: routed_scaling_factor must be finite, got {routed_scaling_factor}"
        )
    return num_experts, hidden_size


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes HBM bytes read and written by vxpu::moe_router_topk."""
    x, weight, bias = args[0], args[1], args[2]
    total = (
        int(x.numel() * x.element_size())
        + int(weight.numel() * weight.element_size())
        + int(bias.numel() * bias.element_size())
    )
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str, float, bool, float]:
    """Builds synthetic inputs for vxpu::moe_router_topk.

    Parses '{rows}x{H}->{E} k={top_k}' (or '{b}x{s}x{H}->{E} k={top_k}') with optional
    modifiers 'scoring=sqrtsoftplus|sigmoid|softmax' (default 'sqrtsoftplus'),
    'temp=<float>' (default 1.0), 'norm=0|1' (default 1), 'scale=<float>' (default 1.5),
    and a dtype name ('bfloat16', 'float16', 'float32', default 'bfloat16').
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty moe_router_topk shapes {shapes!r}")

    shape_part = tokens[0]
    if "->" not in shape_part:
        raise ValueError(
            f"invalid moe_router_topk shapes {shapes!r}; expected '{{rows}}x{{H}}->{{E}} k={{top_k}}'"
        )
    lhs, rhs = shape_part.split("->", 1)
    dims = [int(p) for p in lhs.split("x")]
    if len(dims) < 2 or any(d <= 0 for d in dims):
        raise ValueError(f"invalid moe_router_topk input shape {lhs!r}")
    num_experts = int(rhs)
    hidden_size = dims[-1]

    top_k: int | None = None
    scoring_func = "sqrtsoftplus"
    gate_temp = 1.0
    norm_topk_prob = True
    routed_scaling_factor = 1.5
    dtype: torch.dtype = torch.bfloat16

    for tok in tokens[1:]:
        if tok.startswith("k="):
            top_k = int(tok[2:])
        elif tok.startswith("scoring="):
            scoring_func = tok[8:]
        elif tok.startswith("temp="):
            gate_temp = float(tok[5:])
        elif tok.startswith("norm="):
            val = tok[5:]
            if val not in ("0", "1"):
                raise ValueError(f"invalid norm modifier {tok!r} in moe_router_topk shapes {shapes!r}")
            norm_topk_prob = val == "1"
        elif tok.startswith("scale="):
            routed_scaling_factor = float(tok[6:])
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown moe_router_topk modifier {tok!r} in {shapes!r}")

    if top_k is None:
        raise ValueError(f"moe_router_topk shapes {shapes!r} must specify k={{top_k}}")
    if num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        raise ValueError(f"invalid E ({num_experts}) or top_k ({top_k}) in {shapes!r}")
    if scoring_func not in SCORING_FUNC_CODES:
        raise ValueError(f"unknown scoring_func {scoring_func!r} in {shapes!r}")
    if not math.isfinite(gate_temp) or gate_temp <= 0.0:
        raise ValueError(f"invalid gate_temp {gate_temp} in {shapes!r}")
    if not math.isfinite(routed_scaling_factor):
        raise ValueError(f"invalid routed_scaling_factor {routed_scaling_factor} in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = (0.02 * torch.randn((num_experts, hidden_size), generator=gen, dtype=torch.float32)).to(
        device=device, dtype=dtype
    )
    bias = (0.01 * torch.randn((num_experts,), generator=gen, dtype=torch.float32)).to(device=device)
    return x, weight, bias, top_k, scoring_func, gate_temp, norm_topk_prob, routed_scaling_factor
