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

"""Input builder and argument validation for vxpu::csa2_attention."""

import math

import torch

SCORE_SHAPES: tuple[str, ...] = ("1x1 h=16 t=128 d=128",)
_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float16": torch.float16, "fp16": torch.float16,
    "float32": torch.float32, "fp32": torch.float32,
}


def validate_csa2_attention_args(
    q: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor, attn_sink: torch.Tensor, scale: float,
) -> tuple[int, int, int, int, int]:
    """Validates tensor ranks, dtypes, shapes, and scale for vxpu::csa2_attention."""
    if q.ndim != 4 or rows.ndim != 4 or valid.ndim != 3 or attn_sink.ndim != 1:
        raise ValueError(f"csa2_attention: bad ranks q={tuple(q.shape)}, rows={tuple(rows.shape)}, valid={tuple(valid.shape)}, attn_sink={tuple(attn_sink.shape)}")
    if not (q.is_floating_point() and rows.is_floating_point() and attn_sink.is_floating_point()):
        raise ValueError(f"csa2_attention: q/rows/attn_sink must be floating point, got {q.dtype}/{rows.dtype}/{attn_sink.dtype}")
    if valid.dtype != torch.bool:
        raise ValueError(f"csa2_attention: valid must be bool, got {valid.dtype}")
    bsz, seq_len, num_heads, head_dim = q.shape
    t_len = rows.shape[2]
    if rows.shape != (bsz, seq_len, t_len, head_dim) or valid.shape != (bsz, seq_len, t_len) or attn_sink.shape != (num_heads,):
        raise ValueError(f"csa2_attention: incompatible shapes q={tuple(q.shape)}, rows={tuple(rows.shape)}, valid={tuple(valid.shape)}, attn_sink={tuple(attn_sink.shape)}")
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError(f"csa2_attention: H and D must be positive, got H={num_heads}, D={head_dim}")
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError(f"csa2_attention: scale must be positive and finite, got {scale!r}")
    return bsz, seq_len, num_heads, t_len, head_dim


def inputs(shapes: str, device: str, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds deterministic inputs for '<B>x<S> h=<H> t=<T> d=<D> [dtype]'."""
    parts = shapes.strip().split()
    bsz, seq_len = (int(v) for v in parts[0].split("x"))
    kv = {"h": 16, "t": 128, "d": 128}
    dtype = torch.bfloat16
    for tok in parts[1:]:
        if tok in _DTYPES:
            dtype = _DTYPES[tok]
        elif "=" in tok and tok.split("=", 1)[0] in kv:
            k, v = tok.split("=", 1)
            kv[k] = int(v)
        else:
            raise ValueError(f"csa2_attention: unexpected shape token {tok!r}")
    num_heads, t_len, head_dim = kv["h"], kv["t"], kv["d"]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(bsz, seq_len, num_heads, head_dim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    rows = (torch.randn(bsz, seq_len, t_len, head_dim, generator=gen) * 0.5).to(device=device, dtype=dtype)
    valid = (torch.rand(bsz, seq_len, t_len, generator=gen) > 0.25).to(device=device)
    attn_sink = (torch.randn(num_heads, generator=gen) * 0.5).to(device=device, dtype=torch.float32)
    return q, rows, valid, attn_sink, float(head_dim**-0.5)
