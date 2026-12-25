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
from torch._subclasses.fake_tensor import is_fake_tensor

from ... import ops, plan
from . import validate_bf16_indexed_matvec_args


def _bf16_indexed_matvec_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
    out_features: int,
    in_features: int,
    top_k: int,
) -> torch.Tensor:
    """Computes indexed BF16 matvec on CPU directly against zero-copy weight[e] views.

    Groups hits by clamped expert index so each selected expert slice runs
    once in bfloat16 without allocating or upcasting a gathered weight copy.
    """
    m = int(x.shape[0])
    out = torch.empty((m, top_k, out_features), dtype=x.dtype, device=x.device)
    out_flat = out.view(-1, out_features)
    max_e = num_experts - 1
    flat_indices = expert_indices.reshape(-1)

    groups: dict[int, list[int]] = {}
    for pos in range(m * top_k):
        raw_e = int(flat_indices[pos].item())
        e = 0 if raw_e < 0 else (max_e if raw_e > max_e else raw_e)
        bucket = groups.get(e)
        if bucket is None:
            groups[e] = [pos]
        else:
            bucket.append(pos)

    if x.ndim == 2:
        for e, positions in groups.items():
            w_t = weight[e].t()
            if len(positions) == 1:
                p = positions[0]
                row = p // top_k
                torch.mm(x[row : row + 1], w_t, out=out_flat[p : p + 1])
                continue
            tok_rows = [p // top_k for p in positions]
            first_row = tok_rows[0]
            if all(row == first_row for row in tok_rows):
                first_pos = positions[0]
                torch.mm(x[first_row : first_row + 1], w_t, out=out_flat[first_pos : first_pos + 1])
                for p in positions[1:]:
                    out_flat[p].copy_(out_flat[first_pos])
            else:
                tok_t = torch.tensor(tok_rows, dtype=torch.int64)
                pos_t = torch.tensor(positions, dtype=torch.int64)
                out_flat.index_copy_(0, pos_t, torch.mm(x.index_select(0, tok_t), w_t))
        return out

    x_flat = x.reshape(-1, in_features)
    for e, positions in groups.items():
        w_t = weight[e].t()
        if len(positions) == 1:
            p = positions[0]
            torch.mm(x_flat[p : p + 1], w_t, out=out_flat[p : p + 1])
        else:
            pos_t = torch.tensor(positions, dtype=torch.int64)
            out_flat.index_copy_(0, pos_t, torch.mm(x_flat.index_select(0, pos_t), w_t))
    return out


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
    when="computes zero-copy per-expert BF16 matvec on eager CPU, or gathers and batches on device/traced graphs",
    reference=True,
)
def _bf16_indexed_matvec_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    E, N, K, top_k = validate_bf16_indexed_matvec_args(x, weight, expert_indices)
    m = x.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, top_k, N))
    if (
        x.device.type == "cpu"
        and tk is None
        and type(m) is int
        and not torch.compiler.is_compiling()
        and not is_fake_tensor(x)
    ):
        return _bf16_indexed_matvec_cpu(x, weight, expert_indices, E, N, K, top_k)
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
