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

"""Custom ops, selection contexts, fakes, and references for vxpu::fp4_indexed_matvec(_swiglu/_weighted_sum)."""

from typing import Any, Optional, cast

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import is_fake

from ... import ops, plan
from .. import _triton_util
from . import (
    validate_fp4_indexed_matvec_args,
    validate_fp4_indexed_matvec_swiglu_args,
    validate_fp4_indexed_matvec_weighted_sum_args,
)

# Decode batches on host CPU slice active experts directly out of the packed bank
# without allocating a gathered [M * top_k, N, K // 2] weight copy.
_CPU_SLICE_MAX_M: int = 16


def _is_eager_cpu(x: torch.Tensor) -> bool:
    return (
        x.device.type == "cpu"
        and not x.is_meta
        and not is_fake(x)
        and not torch.compiler.is_compiling()
    )


def _decode_e2m1_f32(nibble: torch.Tensor) -> torch.Tensor:
    """Decodes 4-bit E2M1 codes (0..15) into float32 without constant LUT tensors."""
    v = nibble.to(torch.int32)
    u = v & 7
    normal = (126 << 23) + (u << 22)
    sub = (u == 1).to(torch.int32) * (126 << 23)
    mag = torch.where(u >= 2, normal, sub).view(torch.float32)
    return torch.where((v & 8) != 0, -mag, mag)


def _unpack_fp4_f32(
    packed: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Unpacks E2M1 nibbles (low nibble first) and applies block scales in float32."""
    b = packed if packed.dtype == torch.uint8 else packed.view(torch.uint8)
    low = _decode_e2m1_f32(b & 0x0F)
    high = _decode_e2m1_f32((b >> 4) & 0x0F)
    vals = torch.stack((low, high), dim=-1).flatten(-2)
    num_blocks = int(scale.shape[-1])
    block_size = int(vals.shape[-1]) // num_blocks
    scale_f32 = scale.to(torch.float32)
    return (vals.reshape(*vals.shape[:-1], num_blocks, block_size) * scale_f32.unsqueeze(-1)).flatten(-2)


@ops.register_op("vxpu::fp4_indexed_matvec", mutates_args=())  # pure tensor work on every device: capturable
def fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes indexed block-scaled FP4 E2M1 expert matvec over a packed 3D weight bank.

    Accepts x with shape [M, K] (shared per token) or [M, top_k, K] (per expert) in bfloat16,
    packed_weight [E, N, K // 2] in uint8 or int8 (low nibble first), scale [E, N, num_blocks]
    in float8_e8m0fnu, float32, or bfloat16 with K % num_blocks == 0, and expert_indices
    [M, top_k] in int32 or int64. Returns [M, top_k, N] in bfloat16 with float32 accumulation.
    """
    _, N, _, _, top_k = validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    if x.is_meta:
        return x.new_empty((x.shape[0], top_k, N))
    return cast(
        torch.Tensor,
        ops.select("vxpu::fp4_indexed_matvec", x, packed_weight, scale, expert_indices).fn(
            x, packed_weight, scale, expert_indices
        ),
    )


@ops.register_context("vxpu::fp4_indexed_matvec")
def _fp4_indexed_matvec_context(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count for vxpu::fp4_indexed_matvec."""
    m = x.shape[0]
    E = int(packed_weight.shape[0])
    N = int(packed_weight.shape[1])
    K = int(packed_weight.shape[2]) * 2
    num_blocks = int(scale.shape[2])
    block_size = K // num_blocks
    top_k = int(expert_indices.shape[1])
    rank_tag = "3d" if x.ndim == 3 else "2d"
    ctx: dict[str, Any] = {
        "dtype": x.dtype,
        "weight_dtype": packed_weight.dtype,
        "scale_dtype": scale.dtype,
        "block_size": block_size,
    }
    if type(m) is int:
        ctx["rows"] = m
    return x.device.type, f"{m}x{K}->{N} e={E} k={top_k} bs={block_size} {rank_tag}", ctx


def _apply_swiglu_f32(gu_f32: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    """Applies contiguous [gate; up] SwiGLU with optional DeepSeek-V4.1 clamping in float32."""
    gate, up = gu_f32.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate) * up


def _eval_fp4_indexed_matvec(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    apply_swiglu: bool,
    swiglu_limit: float,
) -> torch.Tensor:
    """Evaluates reference FP4 indexed matvec with optional fused float32 SwiGLU epilogue."""
    E, n_weight, K, _, top_k = validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    n_out = n_weight // 2 if apply_swiglu else n_weight
    m = x.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, top_k, n_out))

    if _is_eager_cpu(x) and type(m) is int and m <= _CPU_SLICE_MAX_M:
        idx_2d = expert_indices.to(torch.int64).clamp(0, E - 1)
        x_f32 = x.to(torch.float32)
        out = torch.empty((m, top_k, n_out), dtype=x.dtype, device=x.device)
        positions_by_expert: dict[int, list[tuple[int, int]]] = {}
        for m_idx in range(m):
            for r_idx in range(top_k):
                expert_id = int(idx_2d[m_idx, r_idx].item())
                positions_by_expert.setdefault(expert_id, []).append((m_idx, r_idx))
        for expert_id, positions in positions_by_expert.items():
            # Zero-copy 2D slices keep host-RAM expert banks packed without gathering copies.
            w_f32 = _unpack_fp4_f32(packed_weight[expert_id], scale[expert_id])
            if len(positions) == 1:
                m_idx, r_idx = positions[0]
                x_vec = x_f32[m_idx] if x.ndim == 2 else x_f32[m_idx, r_idx]
                y_f32 = torch.mv(w_f32, x_vec)
                if apply_swiglu:
                    y_f32 = _apply_swiglu_f32(y_f32, swiglu_limit)
                out[m_idx, r_idx] = y_f32.to(x.dtype)
            else:
                if x.ndim == 2:
                    x_vecs = torch.stack([x_f32[m_idx] for m_idx, _ in positions], dim=0)
                else:
                    x_vecs = torch.stack([x_f32[m_idx, r_idx] for m_idx, r_idx in positions], dim=0)
                y_f32 = torch.matmul(x_vecs, w_f32.t())
                if apply_swiglu:
                    y_f32 = _apply_swiglu_f32(y_f32, swiglu_limit)
                y_vecs = y_f32.to(x.dtype)
                for pos_idx, (m_idx, r_idx) in enumerate(positions):
                    out[m_idx, r_idx] = y_vecs[pos_idx]
        return out

    idx = expert_indices.to(torch.int64).clamp(0, E - 1).reshape(-1)
    w_sel = torch.index_select(packed_weight, 0, idx)
    s_sel = torch.index_select(scale, 0, idx)
    w_f32 = _unpack_fp4_f32(w_sel, s_sel)
    x_flat = x.unsqueeze(1).expand(-1, top_k, K).reshape(-1, K) if x.ndim == 2 else x.reshape(-1, K)
    out_f32 = torch.bmm(w_f32, x_flat.to(torch.float32).unsqueeze(-1)).squeeze(-1).reshape(m, top_k, n_weight)
    if apply_swiglu:
        out_f32 = _apply_swiglu_f32(out_f32, swiglu_limit)
    return out_f32.to(x.dtype)


@plan.implementation(
    "vxpu::fp4_indexed_matvec",
    "reference",
    when="unpacks selected FP4 E2M1 expert weights with block scales and computes float32-accumulated matvec",
    reference=True,
)
def _fp4_indexed_matvec_reference(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    return _eval_fp4_indexed_matvec(x, packed_weight, scale, expert_indices, False, 0.0)


@ops.register_fake("vxpu::fp4_indexed_matvec")
def _fp4_indexed_matvec_fake(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    _, N, _, _, top_k = validate_fp4_indexed_matvec_args(x, packed_weight, scale, expert_indices)
    return x.new_empty((x.shape[0], top_k, N))


@ops.register_op("vxpu::fp4_indexed_matvec_swiglu", mutates_args=())  # pure tensor work on every device: capturable
def fp4_indexed_matvec_swiglu(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """Computes indexed FP4 E2M1 expert matvec fused with contiguous [gate; up] SwiGLU.

    Accepts x with shape [M, K] or [M, top_k, K] in bfloat16, packed_weight [E, 2 * N, K // 2]
    in uint8 or int8 with rows [0:N] as gate and [N:2*N] as up (matching RoutedExperts.gate_up_proj),
    scale [E, 2 * N, num_blocks] in float8_e8m0fnu, float32, or bfloat16, expert_indices [M, top_k]
    in int32 or int64, and swiglu_limit >= 0.0 (when > 0, clamps gate to max=swiglu_limit and up
    to [-swiglu_limit, swiglu_limit] matching DeepSeek-V4.1). Returns [M, top_k, N] in bfloat16.
    """
    _, N, _, _, top_k = validate_fp4_indexed_matvec_swiglu_args(
        x, packed_weight, scale, expert_indices, swiglu_limit
    )
    if x.is_meta:
        return x.new_empty((x.shape[0], top_k, N))
    return cast(
        torch.Tensor,
        ops.select(
            "vxpu::fp4_indexed_matvec_swiglu",
            x,
            packed_weight,
            scale,
            expert_indices,
            swiglu_limit,
        ).fn(x, packed_weight, scale, expert_indices, swiglu_limit),
    )


@ops.register_context("vxpu::fp4_indexed_matvec_swiglu")
def _fp4_indexed_matvec_swiglu_context(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and metadata for vxpu::fp4_indexed_matvec_swiglu."""
    dev, shape_key, ctx = _fp4_indexed_matvec_context(x, packed_weight, scale, expert_indices)
    ctx["swiglu_limit"] = swiglu_limit
    return dev, f"{shape_key} limit={swiglu_limit:g}", ctx


@plan.implementation(
    "vxpu::fp4_indexed_matvec_swiglu",
    "reference",
    when="unpacks selected FP4 E2M1 [gate; up] expert weights and computes float32 matvec + SwiGLU",
    reference=True,
)
def _fp4_indexed_matvec_swiglu_reference(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    validate_fp4_indexed_matvec_swiglu_args(x, packed_weight, scale, expert_indices, swiglu_limit)
    return _eval_fp4_indexed_matvec(x, packed_weight, scale, expert_indices, True, swiglu_limit)


@ops.register_fake("vxpu::fp4_indexed_matvec_swiglu")
def _fp4_indexed_matvec_swiglu_fake(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    _, N, _, _, top_k = validate_fp4_indexed_matvec_swiglu_args(
        x, packed_weight, scale, expert_indices, swiglu_limit
    )
    return x.new_empty((x.shape[0], top_k, N))


def _eval_fp4_indexed_matvec_weighted_sum(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    wait_side_stream: bool = False,
) -> torch.Tensor:
    """Computes float32-accumulated weighted expert sum plus optional residual for FP4 weights."""
    E, N, K, _, top_k = validate_fp4_indexed_matvec_weighted_sum_args(
        x, packed_weight, scale, expert_indices, expert_weights, residual
    )
    if wait_side_stream and not is_fake(x):
        _triton_util.wait_side_stream(x.device)
    m = expert_indices.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, N))
    x3 = x.unsqueeze(0) if x.ndim == 2 else (x if x.ndim == 3 else x.reshape(m, top_k, K))

    if _is_eager_cpu(x) and type(m) is int and m <= _CPU_SLICE_MAX_M:
        idx_2d = expert_indices.to(torch.int64).clamp(0, E - 1)
        wt_f32 = expert_weights.to(torch.float32)
        x_f32 = x3.to(torch.float32)
        out_f32 = (
            residual.to(torch.float32).clone()
            if residual is not None
            else torch.zeros((m, N), dtype=torch.float32, device=x.device)
        )
        positions_by_expert: dict[int, list[tuple[int, int]]] = {}
        for m_idx in range(m):
            for r_idx in range(top_k):
                expert_id = int(idx_2d[m_idx, r_idx].item())
                positions_by_expert.setdefault(expert_id, []).append((m_idx, r_idx))
        for expert_id, positions in positions_by_expert.items():
            w_f32 = _unpack_fp4_f32(packed_weight[expert_id], scale[expert_id])
            if len(positions) == 1:
                m_idx, r_idx = positions[0]
                out_f32[m_idx].add_(torch.mv(w_f32, x_f32[m_idx, r_idx]), alpha=float(wt_f32[m_idx, r_idx].item()))
            else:
                x_vecs = torch.stack([x_f32[m_idx, r_idx] for m_idx, r_idx in positions], dim=0)
                y_vecs = torch.matmul(x_vecs, w_f32.t())
                for pos_idx, (m_idx, r_idx) in enumerate(positions):
                    out_f32[m_idx].add_(y_vecs[pos_idx], alpha=float(wt_f32[m_idx, r_idx].item()))
        return out_f32.to(x.dtype)

    idx = expert_indices.to(torch.int64).clamp(0, E - 1).reshape(-1)
    w_f32 = _unpack_fp4_f32(
        torch.index_select(packed_weight, 0, idx),
        torch.index_select(scale, 0, idx),
    )
    x_flat = x3.reshape(-1, K).to(torch.float32)
    per_expert = torch.bmm(w_f32, x_flat.unsqueeze(-1)).squeeze(-1).reshape(m, top_k, N)
    out_f32 = (per_expert * expert_weights.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    if residual is not None:
        out_f32 = out_f32 + residual.to(torch.float32)
    return out_f32.to(x.dtype)


@ops.register_op(
    "vxpu::fp4_indexed_matvec_weighted_sum", mutates_args=()
)  # pure tensor work on every device: capturable
def fp4_indexed_matvec_weighted_sum(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    wait_side_stream: bool = False,
) -> torch.Tensor:
    """Computes weighted sum across active FP4 E2M1 experts with optional residual add.

    Computes sum_k(expert_weights[m, k] * fp4_matvec(x[m, k], W[expert_indices[m, k]])) + residual[m]
    in float32 and casts to x.dtype. Accepts x as [M, top_k, K], [top_k, K] (M=1), or
    [B, S, top_k, K] (M=B*S) in bfloat16 or float16, expert_indices and expert_weights as
    [M, top_k], and optional residual [M, N]. Returns [M, N] in x.dtype. When
    ``wait_side_stream`` is True on CUDA, joins the cached side stream into the current
    stream before launching so a side-stream residual tensor is safe to read.
    """
    _, N, _, _, _ = validate_fp4_indexed_matvec_weighted_sum_args(
        x, packed_weight, scale, expert_indices, expert_weights, residual
    )
    if x.is_meta:
        return x.new_empty((expert_indices.shape[0], N))
    return cast(
        torch.Tensor,
        ops.select(
            "vxpu::fp4_indexed_matvec_weighted_sum",
            x,
            packed_weight,
            scale,
            expert_indices,
            expert_weights,
            residual,
            wait_side_stream,
        ).fn(x, packed_weight, scale, expert_indices, expert_weights, residual, wait_side_stream),
    )


@ops.register_context("vxpu::fp4_indexed_matvec_weighted_sum")
def _fp4_indexed_matvec_weighted_sum_context(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    wait_side_stream: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and metadata for vxpu::fp4_indexed_matvec_weighted_sum."""
    del wait_side_stream
    E, N, K, num_blocks, top_k = validate_fp4_indexed_matvec_weighted_sum_args(
        x, packed_weight, scale, expert_indices, expert_weights, residual
    )
    block_size = K // num_blocks
    m = expert_indices.shape[0]
    ctx: dict[str, Any] = {
        "E": E,
        "N": N,
        "K": K,
        "top_k": top_k,
        "block_size": block_size,
        "has_residual": residual is not None,
    }
    if type(m) is int:
        ctx["rows"] = m
    suffix = " residual" if residual is not None else ""
    return x.device.type, f"{m}x{K}->{N} e={E} k={top_k} bs={block_size}{suffix}", ctx


@plan.implementation(
    "vxpu::fp4_indexed_matvec_weighted_sum",
    "reference",
    when="unpacks selected FP4 E2M1 expert weights and computes float32 weighted sum plus optional residual",
    reference=True,
)
def _fp4_indexed_matvec_weighted_sum_reference(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    wait_side_stream: bool = False,
) -> torch.Tensor:
    return _eval_fp4_indexed_matvec_weighted_sum(
        x, packed_weight, scale, expert_indices, expert_weights, residual, wait_side_stream
    )


@ops.register_fake("vxpu::fp4_indexed_matvec_weighted_sum")
def _fp4_indexed_matvec_weighted_sum_fake(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    wait_side_stream: bool = False,
) -> torch.Tensor:
    del wait_side_stream
    _, N, _, _, _ = validate_fp4_indexed_matvec_weighted_sum_args(
        x, packed_weight, scale, expert_indices, expert_weights, residual
    )
    return x.new_empty((expert_indices.shape[0], N))
