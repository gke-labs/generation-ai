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

"""Input builder, argument validation, and active-bytes accounting for vxpu::gqa_attention."""

import math
from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1 hq=32 hkv=4 d=128 kv=2048",)


def validate_gqa_attention_args(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> tuple[int, int, int, int, int, int]:
    """Validates tensor ranks, dtypes, shapes, and scale for vxpu::gqa_attention.

    Expects q [B, Hq, M, D], k_cache [B, Hkv, S_max, D], v_cache [B, Hkv, S_max, D],
    cache_position [M], and a positive finite float scale. Returns (B, Hq, Hkv, M, S_max, D).
    """
    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(
            f"gqa_attention: q {tuple(q.shape)}, k_cache {tuple(k_cache.shape)}, "
            f"and v_cache {tuple(v_cache.shape)} must be rank-4 tensors"
        )
    if not q.is_floating_point():
        raise ValueError(f"gqa_attention: q must be floating point, got {q.dtype}")
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError(
            f"gqa_attention: k_cache ({k_cache.dtype}) and v_cache ({v_cache.dtype}) must match q ({q.dtype})"
        )
    if cache_position.ndim != 1:
        raise ValueError(f"gqa_attention: cache_position must be rank-1, got {tuple(cache_position.shape)}")
    if cache_position.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gqa_attention: cache_position must be int32 or int64, got {cache_position.dtype}")

    bsz, hq, seq_len, head_dim = q.shape
    k_bsz, hkv, s_max, k_dim = k_cache.shape
    if v_cache.shape != k_cache.shape:
        raise ValueError(
            f"gqa_attention: v_cache shape {tuple(v_cache.shape)} must match k_cache shape {tuple(k_cache.shape)}"
        )
    if k_bsz != bsz or k_dim != head_dim:
        raise ValueError(
            f"gqa_attention: k_cache {tuple(k_cache.shape)} batch/head_dim must match q {tuple(q.shape)}"
        )
    if cache_position.shape[0] != seq_len:
        raise ValueError(
            f"gqa_attention: cache_position length {cache_position.shape[0]} must match q seq_len {seq_len}"
        )
    if bsz <= 0 or hq <= 0 or hkv <= 0 or s_max <= 0 or head_dim <= 0:
        raise ValueError(
            f"gqa_attention: dimensions must be positive (B={bsz}, Hq={hq}, Hkv={hkv}, S_max={s_max}, D={head_dim})"
        )
    if hq % hkv != 0:
        raise ValueError(f"gqa_attention: Hq ({hq}) must be a multiple of Hkv ({hkv})")
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"gqa_attention: scale must be finite and positive, got {scale!r}")

    return bsz, hq, hkv, seq_len, s_max, head_dim


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written by vxpu::gqa_attention.

    Counts Q, output, cache_position, and only the active KV cache entries
    [0, max(cache_position) + 1) rather than unused tail slots of the static cache.
    """
    q, k_cache, _v_cache, cache_position, _ = args
    bsz, hq, hkv, seq_len, s_max, head_dim = (
        int(q.shape[0]),
        int(q.shape[1]),
        int(k_cache.shape[1]),
        int(q.shape[2]),
        int(k_cache.shape[2]),
        int(q.shape[3]),
    )
    if cache_position.numel() > 0:
        max_pos = int(cache_position.max().item())
        kv_len = max(0, min(s_max, max_pos + 1))
    else:
        kv_len = 0

    elem_size = q.element_size()
    q_bytes = bsz * hq * seq_len * head_dim * elem_size
    kv_bytes = 2 * bsz * hkv * kv_len * head_dim * k_cache.element_size()
    pos_bytes = cache_position.numel() * cache_position.element_size()
    out_bytes = out.numel() * out.element_size() if isinstance(out, torch.Tensor) else q_bytes
    return q_bytes + kv_bytes + pos_bytes + out_bytes


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::gqa_attention.

    Parses shapes in '{B}x{M} hq={Hq} hkv={Hkv} d={D} kv={S_max}' format with
    optional modifiers 'pos={kv_len}' (active cache length <= S_max, default S_max)
    and a torch dtype name such as 'bfloat16', 'float16', or 'float32' (default bfloat16).
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty gqa_attention shapes {shapes!r}")

    shape_part = tokens[0]
    if "x" not in shape_part:
        raise ValueError(
            f"invalid gqa_attention shapes {shapes!r}; "
            "expected '{B}x{M} hq={Hq} hkv={Hkv} d={D} kv={S_max}'"
        )
    b_str, m_str = shape_part.split("x", 1)
    bsz, seq_len = int(b_str), int(m_str)

    hq: int | None = None
    hkv: int | None = None
    head_dim: int | None = None
    s_max: int | None = None
    kv_len: int | None = None
    dtype: torch.dtype = torch.bfloat16

    for tok in tokens[1:]:
        if tok.startswith("hq="):
            hq = int(tok[3:])
        elif tok.startswith("hkv="):
            hkv = int(tok[4:])
        elif tok.startswith("d="):
            head_dim = int(tok[2:])
        elif tok.startswith("kv="):
            s_max = int(tok[3:])
        elif tok.startswith("pos="):
            kv_len = int(tok[4:])
        else:
            parsed = getattr(torch, tok, None)
            if not isinstance(parsed, torch.dtype):
                raise ValueError(f"unknown modifier {tok!r} in gqa_attention shapes {shapes!r}")
            dtype = parsed

    if hq is None or hkv is None or head_dim is None or s_max is None:
        raise ValueError(
            f"gqa_attention shapes {shapes!r} must specify hq={{Hq}}, hkv={{Hkv}}, d={{D}}, and kv={{S_max}}"
        )
    active_len = s_max if kv_len is None else kv_len
    if bsz <= 0 or seq_len <= 0 or hq <= 0 or hkv <= 0 or head_dim <= 0 or s_max <= 0:
        raise ValueError(f"gqa_attention dimensions must be positive in {shapes!r}")
    if hq % hkv != 0:
        raise ValueError(f"gqa_attention Hq ({hq}) must be divisible by Hkv ({hkv})")
    if active_len < seq_len or active_len > s_max:
        raise ValueError(f"gqa_attention pos ({active_len}) must be in [{seq_len}, {s_max}]")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((bsz, hq, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    k_cache = (torch.randn((bsz, hkv, s_max, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    v_cache = (torch.randn((bsz, hkv, s_max, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    start_pos = active_len - seq_len
    cache_position = torch.arange(start_pos, active_len, dtype=torch.int64, device=device)
    scale = float(head_dim**-0.5)
    return q, k_cache, v_cache, cache_position, scale
