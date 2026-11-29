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

"""Input builder and argument validation for vxpu::fused_qk_norm_rope."""

import math

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1x32+4x128",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_fused_qk_norm_rope_args(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[int, int, int]:
    """Validates tensor ranks, shapes, dtypes, and epsilon for vxpu::fused_qk_norm_rope.

    Expects q [B, S, Hq, D], k [B, S, Hkv, D], q_weight [D], k_weight [D], and
    cos/sin with shape [S, D], [1, S, D], or [B, S, D]. Returns (Hq, Hkv, D)
    without specializing symbolic batch or sequence dimensions.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"fused_qk_norm_rope: q {tuple(q.shape)} and k {tuple(k.shape)} must be rank-4 [B, S, H, D]"
        )
    if not q.is_floating_point() or not k.is_floating_point() or q.dtype != k.dtype:
        raise ValueError(f"fused_qk_norm_rope: q ({q.dtype}) and k ({k.dtype}) must share a floating dtype")

    b, s = q.shape[0], q.shape[1]
    hq, d = int(q.shape[2]), int(q.shape[3])
    hkv = int(k.shape[2])
    if k.shape[0] != b or k.shape[1] != s or int(k.shape[3]) != d:
        raise ValueError(
            f"fused_qk_norm_rope: k {tuple(k.shape)} must match q [B={b}, S={s}, *, D={d}]"
        )
    if hq <= 0 or hkv <= 0 or d <= 0 or d % 2 != 0:
        raise ValueError(
            f"fused_qk_norm_rope: Hq ({hq}), Hkv ({hkv}) must be positive and D ({d}) must be positive even"
        )
    if q_weight.shape != (d,) or k_weight.shape != (d,):
        raise ValueError(
            f"fused_qk_norm_rope: q_weight {tuple(q_weight.shape)} and k_weight {tuple(k_weight.shape)} "
            f"must have shape ({d},)"
        )
    if q_weight.dtype != q.dtype or k_weight.dtype != q.dtype:
        raise ValueError(
            f"fused_qk_norm_rope: q_weight ({q_weight.dtype}) and k_weight ({k_weight.dtype}) "
            f"must match q dtype ({q.dtype})"
        )
    if cos.shape != sin.shape or cos.dtype != q.dtype or sin.dtype != q.dtype:
        raise ValueError(
            f"fused_qk_norm_rope: cos ({tuple(cos.shape)}, {cos.dtype}) and sin ({tuple(sin.shape)}, {sin.dtype}) "
            f"must share shape and match q dtype ({q.dtype})"
        )
    cos_ok = (
        (cos.ndim == 2 and cos.shape[0] == s and int(cos.shape[1]) == d)
        or (cos.ndim == 3 and (cos.shape[0] == 1 or cos.shape[0] == b) and cos.shape[1] == s and int(cos.shape[2]) == d)
    )
    if not cos_ok:
        raise ValueError(
            f"fused_qk_norm_rope: cos/sin shape {tuple(cos.shape)} must be ({s}, {d}), (1, {s}, {d}), or ({b}, {s}, {d})"
        )
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"fused_qk_norm_rope: eps must be finite and non-negative, got {eps}")
    return hq, hkv, d


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::fused_qk_norm_rope.

    Parses '{B}x{S}x{Hq}+{Hkv}x{D}' with optional dtype ('bfloat16', 'float16',
    'float32', default 'bfloat16') and 'eps=<float>' (default 1e-6).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty fused_qk_norm_rope shapes {shapes!r}")

    parts = tokens[0].split("x")
    if len(parts) != 4 or "+" not in parts[2]:
        raise ValueError(
            f"invalid fused_qk_norm_rope shape {tokens[0]!r}; expected '{{B}}x{{S}}x{{Hq}}+{{Hkv}}x{{D}}'"
        )
    b = int(parts[0])
    s = int(parts[1])
    hq_str, hkv_str = parts[2].split("+", 1)
    hq, hkv = int(hq_str), int(hkv_str)
    d = int(parts[3])

    dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-6
    for tok in tokens[1:]:
        if tok.startswith("eps="):
            eps = float(tok[4:])
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown fused_qk_norm_rope modifier {tok!r} in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((b, s, hq, d), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn((b, s, hkv, d), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    q_w = (1.0 + 0.05 * torch.randn((d,), generator=gen, dtype=torch.float32)).to(device=device, dtype=dtype)
    k_w = (1.0 + 0.05 * torch.randn((d,), generator=gen, dtype=torch.float32)).to(device=device, dtype=dtype)
    angles = torch.randn((1, s, d // 2), generator=gen, dtype=torch.float32)
    emb = torch.cat((angles, angles), dim=-1)
    cos = emb.cos().to(device=device, dtype=dtype)
    sin = emb.sin().to(device=device, dtype=dtype)
    return q, k, q_w, k_w, cos, sin, eps
