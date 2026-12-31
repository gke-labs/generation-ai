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

"""Custom op, selection context, fake, and reference implementation for vxpu::csa2_decode_attention."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_csa2_decode_attention_args


def _select_rope_step(
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_i64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolves pre-sliced or table-indexed RoPE cos and sin to [1 or B, 1, D_rope // 2]."""
    if cos.ndim == 1:
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
    if cos.ndim == 2:
        cos_pos = pos_i64.clamp(0, cos.shape[0] - 1)
        return cos.index_select(0, cos_pos).unsqueeze(0), sin.index_select(0, cos_pos).unsqueeze(0)
    cos_pos = pos_i64.clamp(0, cos.shape[1] - 1)
    return cos.index_select(1, cos_pos), sin.index_select(1, cos_pos)


def _apply_tail_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Applies interleaved RoPE (or its inverse) to the trailing D_rope channels of x."""
    rd = cos.shape[-1] * 2
    tail = x[..., -rd:].float().reshape(*x.shape[:-1], rd // 2, 2)
    x0, x1 = tail.unbind(dim=-1)
    c = cos.float().unsqueeze(-2) if x.ndim == 4 else cos.float()
    s_base = -sin.float() if inverse else sin.float()
    s = s_base.unsqueeze(-2) if x.ndim == 4 else s_base
    rotated = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2).to(x.dtype)
    if rd == x.shape[-1]:
        return rotated
    return torch.cat((x[..., :-rd], rotated), dim=-1)


@ops.register_op("vxpu::csa2_decode_attention", mutates_args=("kv_cache",))
def csa2_decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Computes fused b=1 (S == 1) CSA2 sliding-window decode attention with RoPE and KV cache update.

    Applies trailing interleaved RoPE to q [B, 1, H_q, D], applies RMSNorm and trailing
    interleaved RoPE to k [B, 1, D] using either pre-sliced cos/sin or full cos/sin tables
    indexed at cache_pos, updates kv_cache [B, max_cache_len, D] in place at cache_pos,
    computes sink-augmented CSA2 attention over the sliding window
    [max(0, pos - window_size + 1), pos], and applies inverse trailing interleaved RoPE
    to the attention output, returning [B, 1, H_q, D] in q.dtype.
    """
    validate_csa2_decode_attention_args(
        q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
    )
    if q.is_meta:
        return q.new_empty(q.shape)
    return cast(
        torch.Tensor,
        ops.select(
            "vxpu::csa2_decode_attention",
            q,
            k,
            kv_norm_weight,
            cos,
            sin,
            kv_cache,
            cache_pos,
            attn_sink,
            scale,
            window_size,
            eps,
        ).fn(q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps),
    )


@ops.register_context("vxpu::csa2_decode_attention")
def _csa2_decode_attention_context(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and planner context for vxpu::csa2_decode_attention."""
    bsz, num_heads, head_dim, d_rope, max_cache_len = validate_csa2_decode_attention_args(
        q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
    )
    shape = f"{bsz}x1 h={num_heads} d={head_dim} rope={d_rope} w={int(window_size)} kv={max_cache_len}"
    ctx: dict[str, Any] = {
        "head_dim": head_dim,
        "d_rope": d_rope,
        "window_size": int(window_size),
    }
    if type(bsz) is int:
        ctx["rows"] = bsz
    return q.device.type, shape, ctx


@plan.implementation(
    "vxpu::csa2_decode_attention",
    "reference",
    when="exact FP32 sliding-window CSA2 decode attention with K RMSNorm, KV update, and tail RoPE matching DeepSeekV41Attention",
    reference=True,
)
def _csa2_decode_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    bsz, num_heads, head_dim, _d_rope, max_cache_len = validate_csa2_decode_attention_args(
        q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
    )
    win = int(window_size)
    pos_i64 = cache_pos.reshape(1).to(torch.int64)
    cos_step, sin_step = _select_rope_step(cos, sin, pos_i64)

    q_rot = _apply_tail_rope(q, cos_step, sin_step)

    k_f = k.float()
    k_norm = (k_f * torch.rsqrt(k_f.pow(2).mean(-1, keepdim=True) + float(eps)) * kv_norm_weight.float()).to(k.dtype)
    k_rot = _apply_tail_rope(k_norm, cos_step, sin_step)

    in_bounds = (pos_i64 >= 0) & (pos_i64 < max_cache_len)
    safe_pos = pos_i64.clamp(0, max_cache_len - 1)
    old_row = kv_cache.index_select(1, safe_pos)
    new_row = torch.where(in_bounds.view(1, 1, 1), k_rot.to(kv_cache.dtype), old_row)
    kv_cache.index_copy_(1, safe_pos, new_row)

    win_offsets = torch.arange(win, device=q.device, dtype=torch.int64)
    win_pos = pos_i64.unsqueeze(-1) - (win - 1) + win_offsets  # [1, win]
    win_valid = (win_pos >= 0) & (win_pos <= pos_i64.unsqueeze(-1)) & (win_pos < max_cache_len)
    win_rows = kv_cache.index_select(1, win_pos.clamp(0, max_cache_len - 1).reshape(-1)).view(
        bsz, 1, win, head_dim
    )

    rows_f = win_rows.float()
    scores = torch.einsum("bmhd,bmtd->bmht", q_rot.float(), rows_f) * float(scale)
    scores = scores.masked_fill(~win_valid.unsqueeze(0).unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, num_heads, 1)
    smax = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    safe_smax = torch.where(smax == float("-inf"), 0.0, smax)
    p = torch.exp(scores - safe_smax)
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink - safe_smax)
    safe_denom = torch.where(denom > 0.0, denom, 1.0)
    num = torch.einsum("bmht,bmtd->bmhd", p, rows_f)
    o = torch.where(denom > 0.0, num / safe_denom, 0.0).to(q.dtype)
    return _apply_tail_rope(o, cos_step, sin_step, inverse=True)


@ops.register_fake("vxpu::csa2_decode_attention")
def _csa2_decode_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    validate_csa2_decode_attention_args(
        q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
    )
    return q.new_empty(q.shape)
