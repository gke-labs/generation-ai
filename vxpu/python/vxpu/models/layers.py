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
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "dequantize_fp8",
    "fp8_linear",
]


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


class _FP8LinearFunction(torch.autograd.Function):
    """Linear op with frozen FP8 weights that recomputes dequantization during backward."""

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
        w = _dequant_fp8(weight, scale_inv, bn, bk, split_halves, x.dtype)
        return F.linear(x, w, bias)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, torch.Tensor | None, None, None, None]:
        grad_out = grad_outputs[0]
        weight, scale_inv = cast(tuple[torch.Tensor, torch.Tensor], ctx.saved_tensors)
        w = _dequant_fp8(weight, scale_inv, int(ctx.bn), int(ctx.bk), bool(ctx.split_halves), grad_out.dtype)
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
