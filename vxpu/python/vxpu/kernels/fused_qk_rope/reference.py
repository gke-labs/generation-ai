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

"""Custom op, selection context, fake, and reference implementation for vxpu::fused_qk_rope."""

from typing import Any, cast

import torch

from ... import ops, plan
from . import validate_fused_qk_rope_args


@ops.register_op("vxpu::fused_qk_rope", mutates_args=())  # pure tensor work on every device: capturable
def fused_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies rotary position embeddings to Q and K in one op call.

    Rotates both Q and K in [B, H, S, D] (unsqueeze_dim=1) or [B, S, H, D]
    (unsqueeze_dim=2) layout, supporting full-head and partial rotary dimensions
    (leading channels when tail=False, trailing channels when tail=True) in
    rotate-half (interleaved=False) or interleaved-pair (interleaved=True) form.
    """
    validate_fused_qk_rope_args(q, k, cos, sin, unsqueeze_dim, interleaved, tail)
    if q.is_meta:
        return q.new_empty(q.shape), k.new_empty(k.shape)
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        ops.select(
            "vxpu::fused_qk_rope", q, k, cos, sin, unsqueeze_dim, interleaved, tail
        ).fn(q, k, cos, sin, unsqueeze_dim, interleaved, tail),
    )


@ops.register_context("vxpu::fused_qk_rope")
def _fused_qk_rope_context(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, token count, and rotary width for vxpu::fused_qk_rope."""
    hq, hk, d, r = validate_fused_qk_rope_args(q, k, cos, sin, unsqueeze_dim, interleaved, tail)
    b = q.shape[0]
    s = q.shape[2] if unsqueeze_dim == 1 else q.shape[1]
    ctx: dict[str, Any] = {"rope_dim": r}
    if type(b) is int and type(s) is int:
        ctx["rows"] = b * s
    dim_str = f"{d}" if r == d else f"{d}:{r}"
    layout = "bhsd" if unsqueeze_dim == 1 else "bshd"
    shape = f"{b}x{s}x{hq}+{hk}x{dim_str} {layout}"
    return q.device.type, shape, ctx


def _rotate_tensor(
    x: torch.Tensor,
    c: torch.Tensor,
    s: torch.Tensor,
    r: int,
    interleaved: bool,
    tail: bool,
) -> torch.Tensor:
    """Applies full or partial rotate-half or interleaved RoPE to one 4D tensor."""
    d = int(x.shape[-1])
    if r == d:
        x_rope = x
        x_nope: torch.Tensor | None = None
    elif tail:
        x_nope, x_rope = x[..., :-r], x[..., -r:]
    else:
        x_rope, x_nope = x[..., :r], x[..., r:]

    if interleaved:
        x_pairs = x_rope.float().reshape(*x_rope.shape[:-1], r // 2, 2)
        x0, x1 = x_pairs.unbind(dim=-1)
        cf, sf = c.float(), s.float()
        rotated = torch.stack((x0 * cf - x1 * sf, x0 * sf + x1 * cf), dim=-1).flatten(-2).to(x.dtype)
    else:
        x1, x2 = x_rope.chunk(2, dim=-1)
        if c.dtype == x.dtype:
            rotated = x_rope * c + torch.cat((-x2, x1), dim=-1) * s
        else:
            rotated = (
                x_rope.float() * c.float()
                + torch.cat((-x2.float(), x1.float()), dim=-1) * s.float()
            ).to(x.dtype)

    if x_nope is None:
        return rotated
    if tail:
        return torch.cat((x_nope, rotated), dim=-1)
    return torch.cat((rotated, x_nope), dim=-1)


@plan.implementation(
    "vxpu::fused_qk_rope",
    "reference",
    when="PyTorch rotate-half and interleaved RoPE reference matching apply_rotary_pos_emb and DeepSeekV41Attention",
    reference=True,
)
def _fused_qk_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, _, r = validate_fused_qk_rope_args(q, k, cos, sin, unsqueeze_dim, interleaved, tail)
    c3 = cos.unsqueeze(0) if cos.ndim == 2 else cos
    s3 = sin.unsqueeze(0) if sin.ndim == 2 else sin
    c = c3.unsqueeze(unsqueeze_dim)
    s = s3.unsqueeze(unsqueeze_dim)
    q_out = _rotate_tensor(q, c, s, r, interleaved, tail)
    k_out = _rotate_tensor(k, c, s, r, interleaved, tail)
    return q_out, k_out


@ops.register_fake("vxpu::fused_qk_rope")
def _fused_qk_rope_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_fused_qk_rope_args(q, k, cos, sin, unsqueeze_dim, interleaved, tail)
    return q.new_empty(q.shape), k.new_empty(k.shape)
