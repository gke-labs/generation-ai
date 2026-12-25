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

"""Custom op, selection context, fake, and reference implementation for vxpu::bf16_indexed_matvec."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_bf16_indexed_matvec_args


@ops.register_op("vxpu::bf16_indexed_matvec", mutates_args=())  # pure tensor work on every device: capturable
def bf16_indexed_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes indexed BF16 expert matvec over a 3D expert weight bank.

    Accepts x with shape [M, K] (shared per token) or [M, top_k, K] (per expert),
    weight [E, N, K] in bfloat16, and expert_indices [M, top_k] in int32 or int64.
    Returns [M, top_k, N] in bfloat16 without requiring callers to materialize
    gathered [M, top_k, N, K] weights when a fused backend is selected.
    """
    _, N, _, top_k = validate_bf16_indexed_matvec_args(x, weight, expert_indices)
    if x.is_meta:
        return x.new_empty((x.shape[0], top_k, N))
    return cast(
        torch.Tensor,
        ops.select("vxpu::bf16_indexed_matvec", x, weight, expert_indices).fn(x, weight, expert_indices),
    )


@ops.register_context("vxpu::bf16_indexed_matvec")
def _bf16_indexed_matvec_context(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count for vxpu::bf16_indexed_matvec."""
    m = x.shape[0]
    E, N, K = int(weight.shape[0]), int(weight.shape[1]), int(weight.shape[2])
    top_k = int(expert_indices.shape[1])
    rank_tag = "3d" if x.ndim == 3 else "2d"
    ctx: dict[str, Any] = {"dtype": x.dtype}
    if type(m) is int:
        ctx["rows"] = m
    return x.device.type, f"{m}x{K}->{N} e={E} k={top_k} {rank_tag}", ctx


@plan.implementation(
    "vxpu::bf16_indexed_matvec",
    "reference",
    when="gathers selected BF16 expert weights and computes float32-accumulated batched matvec",
    reference=True,
)
def _bf16_indexed_matvec_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    E, N, K, top_k = validate_bf16_indexed_matvec_args(x, weight, expert_indices)
    m = x.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, top_k, N))
    idx = expert_indices.to(torch.int64).clamp(0, E - 1).reshape(-1)
    w = torch.index_select(weight, 0, idx).to(torch.float32)
    x_flat = x.unsqueeze(1).expand(-1, top_k, K).reshape(-1, K) if x.ndim == 2 else x.reshape(-1, K)
    out = torch.bmm(w, x_flat.to(torch.float32).unsqueeze(-1)).squeeze(-1)
    return out.reshape(m, top_k, N).to(x.dtype)


@ops.register_fake("vxpu::bf16_indexed_matvec")
def _bf16_indexed_matvec_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    _, N, _, top_k = validate_bf16_indexed_matvec_args(x, weight, expert_indices)
    return x.new_empty((x.shape[0], top_k, N))
