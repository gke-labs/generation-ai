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

"""Input builder and argument validation for vxpu::fused_qk_rope."""

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1x16+1x64 bshd",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_fused_qk_rope_args(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
    interleaved: bool = False,
    tail: bool = False,
) -> tuple[int, int, int, int]:
    """Validates tensor ranks, layouts, shapes, dtypes, and devices for vxpu::fused_qk_rope.

    Expects rank-4 q and k in [B, H, S, D] (unsqueeze_dim=1) or [B, S, H, D]
    (unsqueeze_dim=2) layout, and cos/sin with shape [S, C], [1, S, C], or
    [B, S, C]. When interleaved is False, C equals the even rotary dimension R;
    when interleaved is True, C equals R // 2. Returns (H_q, H_k, D, R) without
    specializing symbolic batch or sequence dimensions.
    """
    del tail  # Valid for every valid (D, R) pair.
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"fused_qk_rope: q {tuple(q.shape)} and k {tuple(k.shape)} must be rank-4 tensors"
        )
    if unsqueeze_dim not in (1, 2):
        raise ValueError(f"fused_qk_rope: unsqueeze_dim must be 1 or 2, got {unsqueeze_dim}")
    if not q.is_floating_point() or not k.is_floating_point() or q.dtype != k.dtype:
        raise ValueError(f"fused_qk_rope: q ({q.dtype}) and k ({k.dtype}) must share a floating dtype")
    if not cos.is_floating_point() or not sin.is_floating_point() or cos.dtype != sin.dtype:
        raise ValueError(
            f"fused_qk_rope: cos ({cos.dtype}) and sin ({sin.dtype}) must share a floating dtype"
        )
    if cos.dtype not in (q.dtype, torch.float32):
        raise ValueError(
            f"fused_qk_rope: cos/sin dtype ({cos.dtype}) must match q dtype ({q.dtype}) or float32"
        )
    if k.device != q.device or cos.device != q.device or sin.device != q.device:
        raise ValueError(
            f"fused_qk_rope: k ({k.device}), cos ({cos.device}), and sin ({sin.device}) "
            f"must match q ({q.device})"
        )

    if unsqueeze_dim == 1:
        b, s = q.shape[0], q.shape[2]
        hq, d = int(q.shape[1]), int(q.shape[3])
        hk = int(k.shape[1])
        if k.shape[0] != b or k.shape[2] != s or int(k.shape[3]) != d:
            raise ValueError(
                f"fused_qk_rope: k {tuple(k.shape)} must match q [B={b}, *, S={s}, D={d}]"
            )
    else:
        b, s = q.shape[0], q.shape[1]
        hq, d = int(q.shape[2]), int(q.shape[3])
        hk = int(k.shape[2])
        if k.shape[0] != b or k.shape[1] != s or int(k.shape[3]) != d:
            raise ValueError(
                f"fused_qk_rope: k {tuple(k.shape)} must match q [B={b}, S={s}, *, D={d}]"
            )

    if hq <= 0 or hk <= 0 or d <= 0 or d % 2 != 0:
        raise ValueError(
            f"fused_qk_rope: H_q ({hq}) and H_k ({hk}) must be positive and D ({d}) must be positive even"
        )
    if cos.shape != sin.shape:
        raise ValueError(
            f"fused_qk_rope: cos {tuple(cos.shape)} and sin {tuple(sin.shape)} must share shape"
        )

    cos_dim = int(cos.shape[-1])
    if interleaved:
        r = cos_dim * 2
        if cos_dim <= 0 or r > d:
            raise ValueError(
                f"fused_qk_rope: interleaved cos/sin last dim ({cos_dim}) must satisfy 0 < 2*C <= D ({d})"
            )
    else:
        r = cos_dim
        if r <= 0 or r % 2 != 0 or r > d:
            raise ValueError(
                f"fused_qk_rope: cos/sin last dim ({r}) must be positive even and <= D ({d})"
            )

    cos_ok = (cos.ndim == 2 and cos.shape[0] == s) or (
        cos.ndim == 3 and (cos.shape[0] == 1 or cos.shape[0] == b) and cos.shape[1] == s
    )
    if not cos_ok:
        raise ValueError(
            f"fused_qk_rope: cos/sin shape {tuple(cos.shape)} must be "
            f"({s}, {cos_dim}), (1, {s}, {cos_dim}), or ({b}, {s}, {cos_dim})"
        )
    return hq, hk, d, r


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, bool, bool]:
    """Builds synthetic inputs for vxpu::fused_qk_rope.

    Parses '{B}x{S}x{H_q}+{H_k}x{D}' or '{B}x{S}x{H_q}+{H_k}x{D}:{R}' with
    optional modifiers: dtype ('bfloat16', 'float16', 'float32', default
    'bfloat16'), layout ('bhsd' for unsqueeze_dim=1, 'bshd' for unsqueeze_dim=2,
    default 'bhsd'), 'interleaved', 'tail', 'per_batch', '2d_cos', and 'fp32_cos'.
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty fused_qk_rope shapes {shapes!r}")

    parts = tokens[0].split("x")
    if len(parts) != 4 or "+" not in parts[2]:
        raise ValueError(
            f"invalid fused_qk_rope shape {tokens[0]!r}; "
            "expected '{B}x{S}x{H_q}+{H_k}x{D}' or '{B}x{S}x{H_q}+{H_k}x{D}:{R}'"
        )
    b = int(parts[0])
    s = int(parts[1])
    hq_str, hk_str = parts[2].split("+", 1)
    hq, hk = int(hq_str), int(hk_str)
    if ":" in parts[3]:
        d_str, r_str = parts[3].split(":", 1)
        d, r = int(d_str), int(r_str)
    else:
        d = int(parts[3])
        r = d

    dtype: torch.dtype = torch.bfloat16
    unsqueeze_dim: int = 1
    interleaved: bool = False
    tail: bool = False
    cos_mode: str = "broadcast"
    fp32_cos: bool = False

    for tok in tokens[1:]:
        if tok in _DTYPES:
            dtype = _DTYPES[tok]
        elif tok == "bhsd":
            unsqueeze_dim = 1
        elif tok == "bshd":
            unsqueeze_dim = 2
        elif tok == "interleaved":
            interleaved = True
        elif tok == "tail":
            tail = True
        elif tok in ("per_batch", "2d_cos"):
            cos_mode = tok
        elif tok == "fp32_cos":
            fp32_cos = True
        else:
            raise ValueError(f"unknown fused_qk_rope modifier {tok!r} in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_shape = (b, hq, s, d) if unsqueeze_dim == 1 else (b, s, hq, d)
    k_shape = (b, hk, s, d) if unsqueeze_dim == 1 else (b, s, hk, d)
    q = torch.randn(q_shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn(k_shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)

    if cos_mode == "2d_cos":
        angle_shape: tuple[int, ...] = (s, r // 2)
    elif cos_mode == "per_batch":
        angle_shape = (b, s, r // 2)
    else:
        angle_shape = (1, s, r // 2)

    angles = torch.randn(angle_shape, generator=gen, dtype=torch.float32)
    cos_dtype = torch.float32 if fp32_cos else dtype
    if interleaved:
        cos = angles.cos().to(device=device, dtype=cos_dtype)
        sin = angles.sin().to(device=device, dtype=cos_dtype)
    else:
        emb = torch.cat((angles, angles), dim=-1)
        cos = emb.cos().to(device=device, dtype=cos_dtype)
        sin = emb.sin().to(device=device, dtype=cos_dtype)
    return q, k, cos, sin, unsqueeze_dim, interleaved, tail
