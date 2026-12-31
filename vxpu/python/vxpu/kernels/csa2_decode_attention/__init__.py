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

"""Input builder, argument validation, and active-bytes accounting for vxpu::csa2_decode_attention."""

import math
from typing import Any

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1 h=16 d=128 rope=64 w=128 kv=256 pos=200",)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def validate_csa2_decode_attention_args(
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
) -> tuple[int, int, int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, shapes, and scalar parameters for vxpu::csa2_decode_attention.

    Expects pre-RoPE q [B, S_q, H_q, D], pre-norm/pre-RoPE k [B, S_q, D], kv_norm_weight [D],
    cos and sin either pre-sliced ([S_q, D_rope // 2] or [1 or B, S_q, D_rope // 2], plus
    [D_rope // 2] when S_q == 1) or full tables ([max_seq_len, D_rope // 2] or
    [1 or B, max_seq_len, D_rope // 2]) indexed at pos + i, kv_cache [B, max_cache_len, D],
    cache_pos as either a scalar/single-element starting position or a length-S_q tensor of
    consecutive positions, attn_sink [H_q], positive finite scale, positive window_size, and
    non-negative finite eps. Returns (B, S_q, H_q, D, D_rope, max_cache_len).
    """
    if (
        q.ndim != 4
        or k.ndim != 3
        or kv_norm_weight.ndim != 1
        or cos.ndim not in (1, 2, 3)
        or sin.ndim != cos.ndim
        or kv_cache.ndim != 3
        or cache_pos.ndim not in (0, 1, 2)
        or attn_sink.ndim != 1
    ):
        raise ValueError(
            "csa2_decode_attention: bad ranks "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, kv_norm_weight={tuple(kv_norm_weight.shape)}, "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}, kv_cache={tuple(kv_cache.shape)}, "
            f"cache_pos={tuple(cache_pos.shape)}, attn_sink={tuple(attn_sink.shape)}"
        )
    if not (
        q.is_floating_point()
        and k.is_floating_point()
        and kv_norm_weight.is_floating_point()
        and cos.is_floating_point()
        and sin.is_floating_point()
        and kv_cache.is_floating_point()
        and attn_sink.is_floating_point()
    ):
        raise ValueError(
            "csa2_decode_attention: floating-point tensors required, got "
            f"q={q.dtype}, k={k.dtype}, kv_norm_weight={kv_norm_weight.dtype}, "
            f"cos={cos.dtype}, sin={sin.dtype}, kv_cache={kv_cache.dtype}, attn_sink={attn_sink.dtype}"
        )
    if cache_pos.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"csa2_decode_attention: cache_pos must be int32 or int64, got {cache_pos.dtype}")
    for name, tensor in (
        ("k", k),
        ("kv_norm_weight", kv_norm_weight),
        ("cos", cos),
        ("sin", sin),
        ("kv_cache", kv_cache),
        ("cache_pos", cache_pos),
        ("attn_sink", attn_sink),
    ):
        if tensor.device != q.device:
            raise ValueError(
                f"csa2_decode_attention: {name} device ({tensor.device}) must match q device ({q.device})"
            )

    bsz, seq_len, num_heads, head_dim = q.shape
    if (type(bsz) is int and bsz <= 0) or (type(seq_len) is int and seq_len <= 0) or num_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"csa2_decode_attention: B, S_q, H_q, and D must be positive, "
            f"got B={bsz}, S_q={seq_len}, H_q={num_heads}, D={head_dim}"
        )
    if k.shape != (bsz, seq_len, head_dim):
        raise ValueError(
            f"csa2_decode_attention: k must have shape ({bsz}, {seq_len}, {head_dim}), got {tuple(k.shape)}"
        )
    if kv_norm_weight.shape != (head_dim,):
        raise ValueError(
            f"csa2_decode_attention: kv_norm_weight must have shape ({head_dim},), got {tuple(kv_norm_weight.shape)}"
        )

    half_rope = cos.shape[-1]
    d_rope = 2 * half_rope
    cos_batch_ok = cos.ndim != 3 or cos.shape[0] in (1, bsz)
    cos_table_len = 1 if cos.ndim == 1 else cos.shape[-2]
    cos_table_ok = (type(cos_table_len) is not int or cos_table_len > 0) and (
        type(cos_table_len) is not int or type(seq_len) is not int or cos_table_len >= seq_len
    )
    if not cos_batch_ok or not cos_table_ok or half_rope <= 0 or d_rope > head_dim:
        raise ValueError(
            f"csa2_decode_attention: cos {tuple(cos.shape)} incompatible with B={bsz}, S_q={seq_len}, D={head_dim}"
        )
    if sin.shape != cos.shape:
        raise ValueError(
            f"csa2_decode_attention: sin shape {tuple(sin.shape)} must match cos shape {tuple(cos.shape)}"
        )

    max_cache_len = kv_cache.shape[1]
    if kv_cache.shape[0] != bsz or (type(max_cache_len) is int and max_cache_len <= 0) or kv_cache.shape[2] != head_dim:
        raise ValueError(
            f"csa2_decode_attention: kv_cache must have shape ({bsz}, max_cache_len > 0, {head_dim}), "
            f"got {tuple(kv_cache.shape)}"
        )
    if cache_pos.ndim == 0:
        pos_shape_ok = True
    elif cache_pos.ndim == 1:
        pos_shape_ok = cache_pos.shape[0] in (1, seq_len)
    else:
        pos_shape_ok = cache_pos.shape in ((1, 1), (1, seq_len), (seq_len, 1))
    if not pos_shape_ok:
        raise ValueError(
            f"csa2_decode_attention: cache_pos must be a scalar, single-element, or length-{seq_len} tensor, "
            f"got {tuple(cache_pos.shape)}"
        )
    if attn_sink.shape != (num_heads,):
        raise ValueError(
            f"csa2_decode_attention: attn_sink must have shape ({num_heads},), got {tuple(attn_sink.shape)}"
        )

    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"csa2_decode_attention: scale must be positive and finite, got {scale!r}")
    if int(window_size) <= 0:
        raise ValueError(f"csa2_decode_attention: window_size must be positive, got {window_size!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"csa2_decode_attention: eps must be finite and non-negative, got {eps!r}")

    return bsz, seq_len, num_heads, head_dim, d_rope, max_cache_len


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written by vxpu::csa2_decode_attention.

    Counts Q, K, kv_norm_weight, the active cos and sin rows, attn_sink, cache_pos,
    output, in-bounds KV cache writes for pos .. pos + S_q - 1, and only the active
    historical sliding-window KV rows rather than unused slots of the static cache.
    """
    q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, _scale, window_size = args[:10]
    bsz, seq_len, num_heads, head_dim = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
    max_cache_len = int(kv_cache.shape[1])
    pos = int(cache_pos.reshape(-1)[0].item())
    win = int(window_size)
    kv_writes = max(0, min(max_cache_len, pos + seq_len) - max(0, pos))
    start_pos = max(0, pos - win + 1)
    hist_end = min(max(0, pos), max_cache_len)
    hist_rows = max(0, hist_end - start_pos)
    kv_rows_touched = hist_rows + kv_writes

    q_bytes = bsz * seq_len * num_heads * head_dim * q.element_size()
    k_bytes = bsz * seq_len * head_dim * k.element_size()
    w_bytes = kv_norm_weight.numel() * kv_norm_weight.element_size()
    rope_rows = (int(cos.shape[0]) if cos.ndim == 3 else 1) * seq_len
    rope_elems = rope_rows * int(cos.shape[-1])
    rope_bytes = rope_elems * (cos.element_size() + sin.element_size())
    sink_bytes = attn_sink.numel() * attn_sink.element_size()
    pos_bytes = cache_pos.numel() * cache_pos.element_size()
    kv_bytes = bsz * kv_rows_touched * head_dim * kv_cache.element_size()
    out_bytes = out.numel() * out.element_size() if isinstance(out, torch.Tensor) else q_bytes
    return q_bytes + k_bytes + w_bytes + rope_bytes + sink_bytes + pos_bytes + kv_bytes + out_bytes


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
    int,
    float,
]:
    """Builds deterministic synthetic inputs for vxpu::csa2_decode_attention.

    Parses '<B>x<S_q> h=<H> d=<D> rope=<D_rope> w=<window> kv=<max_cache_len> [pos=<pos>] [eps=<float>] [dtype]'.
    When pos= is omitted, defaults to min(200, max(0, max_cache_len - S_q)).
    """
    parts = shapes.strip().split()
    if not parts or "x" not in parts[0]:
        raise ValueError(
            f"csa2_decode_attention: invalid shapes {shapes!r}; "
            "expected '<B>x<S_q> h=<H> d=<D> rope=<D_rope> w=<window> kv=<max_cache_len> [pos=<pos>] [dtype]'"
        )
    bsz, seq_len = (int(v) for v in parts[0].split("x", 1))
    if bsz <= 0 or seq_len <= 0:
        raise ValueError(f"csa2_decode_attention: expected positive B and S_q in {shapes!r}, got B={bsz}, S_q={seq_len}")

    kv: dict[str, int] = {"h": 16, "d": 128, "rope": 64, "w": 128, "kv": 256}
    pos_override: int | None = None
    dtype = torch.bfloat16
    eps = 1e-20
    for tok in parts[1:]:
        if tok in _DTYPES:
            dtype = _DTYPES[tok]
        elif tok.startswith("eps="):
            eps = float(tok[4:])
        elif tok.startswith("pos="):
            pos_override = int(tok[4:])
        elif "=" in tok and tok.split("=", 1)[0] in kv:
            key, val = tok.split("=", 1)
            kv[key] = int(val)
        else:
            raise ValueError(f"csa2_decode_attention: unexpected shape token {tok!r} in {shapes!r}")

    num_heads = kv["h"]
    head_dim = kv["d"]
    d_rope = kv["rope"]
    window_size = kv["w"]
    max_cache_len = kv["kv"]
    pos_val = min(200, max(0, max_cache_len - seq_len)) if pos_override is None else pos_override
    if d_rope <= 0 or d_rope % 2 != 0 or d_rope > head_dim:
        raise ValueError(f"csa2_decode_attention: rope ({d_rope}) must be even and in (0, {head_dim}]")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(bsz, seq_len, num_heads, head_dim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    k = (torch.randn(bsz, seq_len, head_dim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    kv_norm_weight = (1.0 + 0.05 * torch.randn(head_dim, generator=gen)).to(device=device, dtype=dtype)
    angles = torch.randn(1, seq_len, d_rope // 2, generator=gen, dtype=torch.float32) * math.pi
    cos = angles.cos().to(device=device)
    sin = angles.sin().to(device=device)
    kv_cache = (torch.randn(bsz, max_cache_len, head_dim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    cache_pos = torch.arange(pos_val, pos_val + seq_len, dtype=torch.int64, device=device)
    attn_sink = (torch.randn(num_heads, generator=gen) * 0.5).to(device=device, dtype=torch.float32)
    scale = float(head_dim**-0.5)
    return q, k, kv_norm_weight, cos, sin, kv_cache, cache_pos, attn_sink, scale, window_size, eps
