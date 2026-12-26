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

"""Shared pure-PyTorch transformer building blocks and FP8 linear primitives."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "Linear",
    "RMSNorm",
    "RotaryEmbedding",
    "RoutedExperts",
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "dequantize_fp4",
    "dequantize_fp8",
    "fp8_linear",
]

_GROUPED_MM = cast(Callable[..., torch.Tensor], getattr(F, "grouped_mm"))
_FP4_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _is_packed_fp4(weight: torch.Tensor) -> bool:
    return weight.dtype in (torch.int8, torch.uint8)


def dequantize_fp4(weight: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpacks 4-bit E2M1 weights (low nibble first) with per-block scales to dtype."""
    b = weight if weight.dtype == torch.uint8 else weight.view(torch.uint8)
    work_dtype = (
        torch.bfloat16
        if dtype == torch.bfloat16 and scale_inv.dtype == torch.float8_e8m0fnu
        else torch.float32
    )
    table = torch.tensor(_FP4_LUT, dtype=work_dtype, device=b.device)
    low = table[(b & 0x0F).long()]
    high = table[((b >> 4) & 0x0F).long()]
    vals = torch.stack((low, high), dim=-1).flatten(-2)
    num_blocks = scale_inv.shape[-1]
    if vals.shape[-1] % num_blocks != 0:
        raise ValueError(
            f"Unpacked FP4 width ({vals.shape[-1]}) is not divisible by scale blocks ({num_blocks})"
        )
    block_size = vals.shape[-1] // num_blocks
    out = (
        vals.reshape(*vals.shape[:-1], num_blocks, block_size) * scale_inv.to(work_dtype).unsqueeze(-1)
    ).flatten(-2)
    return out if work_dtype == dtype else out.to(dtype)


def dequantize_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, block_size: tuple[int, int], dtype: torch.dtype
) -> torch.Tensor:
    """Dequantizes a block-scaled FP8 weight tensor of shape (..., N, K) to dtype."""
    scale = scale_inv.to(dtype)
    if scale.ndim <= 1:
        return weight.to(dtype) * scale
    *lead, n, k = weight.shape
    bn, bk = block_size
    sn, sk = scale.shape[-2], scale.shape[-1]
    if n % bn == 0 and k % bk == 0 and sn == n // bn and sk == k // bk:
        w = weight.to(dtype).reshape(*lead, sn, bn, sk, bk)
        return (w * scale.reshape(*lead, sn, 1, sk, 1)).reshape(*lead, n, k)
    if sn == math.ceil(n / bn) and sk == math.ceil(k / bk):
        scale = scale.repeat_interleave(bn, dim=-2)[..., :n, :].repeat_interleave(bk, dim=-1)[..., :k]
        return weight.to(dtype) * scale
    return weight.to(dtype) * scale


def _dequant_fp8(
    weight: torch.Tensor, scale_inv: torch.Tensor, bn: int, bk: int, split_halves: bool, dtype: torch.dtype
) -> torch.Tensor:
    if split_halves:
        wg, wu = weight.chunk(2, dim=-2)
        sg, su = scale_inv.chunk(2, dim=-2)
        return torch.cat((dequantize_fp8(wg, sg, (bn, bk), dtype), dequantize_fp8(wu, su, (bn, bk), dtype)), dim=-2)
    return dequantize_fp8(weight, scale_inv, (bn, bk), dtype)


def _dequant_weight(
    weight: torch.Tensor, scale_inv: torch.Tensor, bn: int, bk: int, split_halves: bool, dtype: torch.dtype
) -> torch.Tensor:
    if _is_packed_fp4(weight):
        return dequantize_fp4(weight, scale_inv, dtype)
    return _dequant_fp8(weight, scale_inv, bn, bk, split_halves, dtype)


class _FP8LinearFunction(torch.autograd.Function):
    """Linear op with frozen quantized weights that recomputes dequantization during backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_inv: torch.Tensor,
        bias: torch.Tensor | None,
        bn: int,
        bk: int,
        split_halves: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, scale_inv)
        ctx.bn = bn
        ctx.bk = bk
        ctx.split_halves = split_halves
        ctx.has_bias = bias is not None
        w = _dequant_weight(weight, scale_inv, bn, bk, split_halves, x.dtype)
        return F.linear(x, w, bias)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, torch.Tensor | None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv = cast(tuple[torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_weight(weight, scale_inv, int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype)
        grad_x = grad_out @ w
        grad_bias = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0) if bool(ctx.has_bias) else None
        return grad_x, None, None, grad_bias, None, None, None


_FP8_LINEAR_APPLY = cast(Callable[..., torch.Tensor], getattr(_FP8LinearFunction, "apply"))


def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: tuple[int, int],
    *,
    split_halves: bool = False,
) -> torch.Tensor:
    """Applies a frozen block-scaled FP8 linear op without saving dequantized weights."""
    return _FP8_LINEAR_APPLY(x, weight, scale_inv, bias, block_size[0], block_size[1], split_halves)


class Linear(nn.Linear):
    """Linear layer supporting both BF16/FP32 weights and block-scaled FP8 weights."""

    weight_scale_inv: nn.Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        nn.Module.__init__(self)
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        self.weight_scale_inv = None
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        if self.weight.device.type != "meta":
            self.reset_parameters()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight_scale_inv is not None:
            if not self.weight.requires_grad and not self.weight_scale_inv.requires_grad:
                return fp8_linear(input, self.weight, self.weight_scale_inv, self.bias, self.block_size)
            w = dequantize_fp8(self.weight, self.weight_scale_inv, self.block_size, input.dtype)
            return F.linear(input, w, self.bias)
        return F.linear(input, self.weight, self.bias)


class RMSNorm(nn.Module):
    """RMSNorm with optional grouped normalization and zero-centered (1 + weight) scaling."""

    def __init__(
        self,
        dim: int,
        group_size: int | None = None,
        eps: float = 1e-6,
        *,
        zero_centered: bool = True,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dim) if zero_centered else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        if self.group_size is not None:
            h = h.reshape(*h.shape[:-1], -1, self.group_size)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            h = h.flatten(-2)
        scale = 1.0 + self.weight.float() if self.zero_centered else self.weight.float()
        return (h * scale).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding for 1D text positions, supporting full or partial RoPE."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        rope_theta: float = 10000.0,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        super().__init__()
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    """Applies full or partial rotary embeddings to the leading rotary_dim channels of x."""
    c, s = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    r = c.shape[-1]
    if r == x.shape[-1]:
        x1, x2 = x.chunk(2, dim=-1)
        return x * c + torch.cat((-x2, x1), dim=-1) * s
    x_rope, x_nope = x[..., :r], x[..., r:]
    x1, x2 = x_rope.chunk(2, dim=-1)
    x_rope = x_rope * c + torch.cat((-x2, x1), dim=-1) * s
    return torch.cat((x_rope, x_nope), dim=-1)


class SwiGLUMLP(nn.Module):
    """Gated SwiGLU MLP with gate, up, and down projections."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        block_size: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, block_size=block_size)
        self.up_proj = Linear(hidden_size, intermediate_size, block_size=block_size)
        self.down_proj = Linear(intermediate_size, hidden_size, block_size=block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _FP8BatchedMMFunction(torch.autograd.Function):
    """Batched matmul with frozen quantized experts that saves only compact weights and indices."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_inv: torch.Tensor,
        expert_ids: torch.Tensor,
        bn: int,
        bk: int,
        split_halves: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, scale_inv, expert_ids)
        ctx.bn, ctx.bk, ctx.split_halves = bn, bk, split_halves
        w = _dequant_weight(weight[expert_ids], scale_inv[expert_ids], bn, bk, split_halves, x.dtype)
        return torch.bmm(w, x.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv, expert_ids = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_weight(
            weight[expert_ids], scale_inv[expert_ids], int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype
        )
        grad_x = torch.bmm(grad_out.unsqueeze(1), w).squeeze(1)
        return grad_x, None, None, None, None, None, None


class _FP8GroupedMMFunction(torch.autograd.Function):
    """Grouped matmul with frozen quantized experts that recomputes dequantization during backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_inv: torch.Tensor,
        offsets: torch.Tensor,
        bn: int,
        bk: int,
        split_halves: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight, scale_inv, offsets)
        ctx.bn, ctx.bk, ctx.split_halves = bn, bk, split_halves
        w = _dequant_weight(weight, scale_inv, bn, bk, split_halves, x.dtype)
        return _GROUPED_MM(x, w.transpose(1, 2), offs=offsets)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv, offsets = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_weight(weight, scale_inv, int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype)
        grad_x = _GROUPED_MM(grad_out.contiguous(), w, offs=offsets)
        return grad_x, None, None, None, None, None, None


_FP8_BMM_APPLY = cast(Callable[..., torch.Tensor], getattr(_FP8BatchedMMFunction, "apply"))
_FP8_GROUPED_MM_APPLY = cast(Callable[..., torch.Tensor], getattr(_FP8GroupedMMFunction, "apply"))


def _apply_swiglu(gate: torch.Tensor, up: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    if swiglu_limit > 0.0:
        gf = gate.float().clamp(max=swiglu_limit)
        uf = up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        return (F.silu(gf) * uf).to(gate.dtype)
    return F.silu(gate) * up


class RoutedExperts(nn.Module):
    """Packed 3D routed MoE experts using bmm for decode and grouped_mm for prefill/training."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        block_size: tuple[int, int] = (128, 128),
        *,
        swiglu_limit: float = 0.0,
        weight_before_down: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size
        self.block_size = block_size
        self.swiglu_limit = swiglu_limit
        self.weight_before_down = weight_before_down
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.gate_up_proj_scale_inv: nn.Parameter | None = None
        self.down_proj_scale_inv: nn.Parameter | None = None
        if self.gate_up_proj.device.type != "meta":
            nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)
            nn.init.normal_(self.down_proj, mean=0.0, std=0.02)

    def _split_gu_halves(self, scale: torch.Tensor | None) -> bool:
        if scale is None or _is_packed_fp4(self.gate_up_proj):
            return False
        bn = self.block_size[0]
        return self.intermediate_size % bn != 0 and scale.shape[-2] == 2 * math.ceil(self.intermediate_size / bn)

    def _use_frozen_quant(self, weight: nn.Parameter, scale: nn.Parameter | None) -> bool:
        if _is_packed_fp4(weight) and scale is None:
            raise ValueError("Packed FP4 expert weights require scale tensors")
        return scale is not None and not weight.requires_grad and not scale.requires_grad

    def _forward_decode(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        bn, bk = self.block_size
        flat_x = x.repeat_interleave(top_k, dim=0)
        expert_ids = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1, 1)
        split_gu = self._split_gu_halves(self.gate_up_proj_scale_inv)

        if self._use_frozen_quant(self.gate_up_proj, self.gate_up_proj_scale_inv):
            assert self.gate_up_proj_scale_inv is not None
            gu = _FP8_BMM_APPLY(flat_x, self.gate_up_proj, self.gate_up_proj_scale_inv, expert_ids, bn, bk, split_gu)
        else:
            w_gu = self.gate_up_proj[expert_ids]
            if self.gate_up_proj_scale_inv is not None:
                w_gu = _dequant_weight(w_gu, self.gate_up_proj_scale_inv[expert_ids], bn, bk, split_gu, x.dtype)
            gu = torch.bmm(w_gu, flat_x.unsqueeze(-1)).squeeze(-1)

        gate, up = gu.chunk(2, dim=-1)
        mid = _apply_swiglu(gate, up, self.swiglu_limit)
        if self.weight_before_down:
            mid = (mid.float() * flat_w.float()).to(x.dtype)

        if self._use_frozen_quant(self.down_proj, self.down_proj_scale_inv):
            assert self.down_proj_scale_inv is not None
            out = _FP8_BMM_APPLY(mid, self.down_proj, self.down_proj_scale_inv, expert_ids, bn, bk, False)
        else:
            w_down = self.down_proj[expert_ids]
            if self.down_proj_scale_inv is not None:
                w_down = _dequant_weight(w_down, self.down_proj_scale_inv[expert_ids], bn, bk, False, x.dtype)
            out = torch.bmm(w_down, mid.unsqueeze(-1)).squeeze(-1)

        weighted = out if self.weight_before_down else out * flat_w.to(x.dtype)
        return weighted.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _forward_grouped(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = x.shape
        top_k = top_k_index.shape[-1]
        bn, bk = self.block_size
        expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
        x_g = x.index_select(0, perm // top_k)
        counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, expert_ids_g, torch.ones_like(expert_ids_g))
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        split_gu = self._split_gu_halves(self.gate_up_proj_scale_inv)

        if self._use_frozen_quant(self.gate_up_proj, self.gate_up_proj_scale_inv):
            assert self.gate_up_proj_scale_inv is not None
            gu = _FP8_GROUPED_MM_APPLY(x_g, self.gate_up_proj, self.gate_up_proj_scale_inv, offsets, bn, bk, split_gu)
        else:
            w_gu = (
                _dequant_weight(self.gate_up_proj, self.gate_up_proj_scale_inv, bn, bk, split_gu, x.dtype)
                if self.gate_up_proj_scale_inv is not None
                else self.gate_up_proj
            )
            gu = _GROUPED_MM(x_g, w_gu.transpose(1, 2), offs=offsets)

        gate, up = gu.chunk(2, dim=-1)
        mid = _apply_swiglu(gate, up, self.swiglu_limit)
        if self.weight_before_down:
            w_sorted = top_k_weights.reshape(-1).index_select(0, perm).unsqueeze(-1)
            mid = (mid.float() * w_sorted.float()).to(x.dtype)
        mid = mid.contiguous()

        if self._use_frozen_quant(self.down_proj, self.down_proj_scale_inv):
            assert self.down_proj_scale_inv is not None
            out_g = _FP8_GROUPED_MM_APPLY(mid, self.down_proj, self.down_proj_scale_inv, offsets, bn, bk, False)
        else:
            w_down = (
                _dequant_weight(self.down_proj, self.down_proj_scale_inv, bn, bk, False, x.dtype)
                if self.down_proj_scale_inv is not None
                else self.down_proj
            )
            out_g = _GROUPED_MM(mid, w_down.transpose(1, 2), offs=offsets)

        inv_perm = torch.argsort(perm)
        out = out_g.index_select(0, inv_perm)
        if not self.weight_before_down:
            out = out * top_k_weights.reshape(-1, 1).to(x.dtype)
        return out.view(num_tokens, top_k, hidden_dim).sum(dim=1)

    def _eval_expert_linear(
        self,
        inp: torch.Tensor,
        expert_idx: int,
        weight: nn.Parameter,
        scale: nn.Parameter | None,
        split_halves: bool,
    ) -> torch.Tensor:
        bn, bk = self.block_size
        if self._use_frozen_quant(weight, scale):
            assert scale is not None
            return fp8_linear(inp, weight[expert_idx], scale[expert_idx], None, self.block_size, split_halves=split_halves)
        w = (
            _dequant_weight(weight[expert_idx], scale[expert_idx], bn, bk, split_halves, inp.dtype)
            if scale is not None
            else weight[expert_idx]
        )
        return F.linear(inp, w)

    def _forward_per_expert(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # F.grouped_mm supports bfloat16/float16 only; evaluate float32 via zero-copy per-expert views.
        split_gu = self._split_gu_halves(self.gate_up_proj_scale_inv)
        out = torch.zeros_like(x)
        if torch.compiler.is_compiling():
            for e in range(self.num_experts):
                token_w = (top_k_weights * (top_k_index == e).to(top_k_weights.dtype)).sum(dim=-1, keepdim=True)
                gate, up = self._eval_expert_linear(x, e, self.gate_up_proj, self.gate_up_proj_scale_inv, split_gu).chunk(2, dim=-1)
                mid = _apply_swiglu(gate, up, self.swiglu_limit)
                if self.weight_before_down:
                    mid = (mid.float() * token_w.float()).to(x.dtype)
                    out = out + self._eval_expert_linear(mid, e, self.down_proj, self.down_proj_scale_inv, False)
                else:
                    expert_out = self._eval_expert_linear(mid, e, self.down_proj, self.down_proj_scale_inv, False)
                    out = out + expert_out * token_w.to(x.dtype)
            return out
        for e in range(self.num_experts):
            tok_idx, slot_idx = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            w = top_k_weights[tok_idx, slot_idx].unsqueeze(-1)
            gate, up = self._eval_expert_linear(
                x.index_select(0, tok_idx), e, self.gate_up_proj, self.gate_up_proj_scale_inv, split_gu
            ).chunk(2, dim=-1)
            mid = _apply_swiglu(gate, up, self.swiglu_limit)
            if self.weight_before_down:
                mid = (mid.float() * w.float()).to(x.dtype)
                expert_out = self._eval_expert_linear(mid, e, self.down_proj, self.down_proj_scale_inv, False)
                out = out.index_add(0, tok_idx, expert_out)
            else:
                expert_out = self._eval_expert_linear(mid, e, self.down_proj, self.down_proj_scale_inv, False)
                out = out.index_add(0, tok_idx, expert_out * w.to(x.dtype))
        return out

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        use_grouped_train = (
            x.dtype in (torch.bfloat16, torch.float16)
            and torch.is_grad_enabled()
            and (self.gate_up_proj.requires_grad or self.down_proj.requires_grad)
        )
        if not use_grouped_train and x.shape[0] * top_k_index.shape[-1] <= self.num_experts:
            return self._forward_decode(x, top_k_index, top_k_weights)
        if x.dtype in (torch.bfloat16, torch.float16):
            return self._forward_grouped(x, top_k_index, top_k_weights)
        return self._forward_per_expert(x, top_k_index, top_k_weights)
