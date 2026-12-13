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

"""Input builder, argument validation, and active-bytes accounting for vxpu::paged_gqa_attention."""

import math
from typing import Any

import torch

from .._paged_kv import validate_paged_kv_pool_args

SCORE_SHAPES: tuple[str, ...] = ("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=2048",)


def validate_paged_gqa_attention_args(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Validates tensor ranks, dtypes, devices, shapes, and scale for vxpu::paged_gqa_attention.

    Expects q [B, Hq, M, D], k_pool and v_pool [num_pages, Hkv, page_size, D],
    block_table [B, max_blocks], cache_position [M] on the same device, and a
    positive finite float scale. Returns (B, Hq, Hkv, M, num_pages, page_size, max_blocks, D).
    """
    if q.ndim != 4:
        raise ValueError(f"paged_gqa_attention: q {tuple(q.shape)} must be a rank-4 tensor")
    if not q.is_floating_point():
        raise ValueError(f"paged_gqa_attention: q must be floating point, got {q.dtype}")

    bsz, hq, seq_len, head_dim = q.shape
    if bsz <= 0 or hq <= 0 or head_dim <= 0:
        raise ValueError(f"paged_gqa_attention: dimensions must be positive (B={bsz}, Hq={hq}, D={head_dim})")

    num_pages, hkv, page_size, max_blocks = validate_paged_kv_pool_args(
        "paged_gqa_attention",
        q.device,
        q.dtype,
        bsz,
        seq_len,
        head_dim,
        k_pool,
        v_pool,
        block_table,
        cache_position,
    )
    if hq % hkv != 0:
        raise ValueError(f"paged_gqa_attention: Hq ({hq}) must be a multiple of Hkv ({hkv})")
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"paged_gqa_attention: scale must be finite and positive, got {scale!r}")

    return bsz, hq, hkv, seq_len, num_pages, page_size, max_blocks, head_dim


def active_bytes(args: tuple[Any, ...], out: Any) -> int:
    """Computes active HBM bytes read and written by vxpu::paged_gqa_attention.

    Counts Q, output, cache_position, active block_table entries, and only active
    KV tokens [0, max(cache_position) + 1) rather than unused pool pages.
    """
    q, k_pool, _v_pool, block_table, cache_position, _ = args
    bsz, hq, seq_len, head_dim = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
    hkv, page_size = int(k_pool.shape[1]), int(k_pool.shape[2])
    s_cap = int(block_table.shape[1]) * page_size
    if cache_position.numel() > 0:
        max_pos = int(cache_position.max().item())
        kv_len = max(0, min(s_cap, max_pos + 1))
    else:
        kv_len = 0
    active_blocks = (kv_len + page_size - 1) // page_size

    q_bytes = bsz * hq * seq_len * head_dim * q.element_size()
    kv_bytes = 2 * bsz * hkv * kv_len * head_dim * k_pool.element_size()
    bt_bytes = bsz * active_blocks * block_table.element_size()
    pos_bytes = cache_position.numel() * cache_position.element_size()
    out_bytes = out.numel() * out.element_size() if isinstance(out, torch.Tensor) else q_bytes
    return q_bytes + kv_bytes + bt_bytes + pos_bytes + out_bytes


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Builds synthetic inputs for vxpu::paged_gqa_attention.

    Parses '{B}x{M} hq={Hq} hkv={Hkv} d={D} pages={P} ps={PS}' with optional
    modifiers 'blocks={NB}', 'pos={kv_len}', and a torch dtype name (default bfloat16).
    Assigns shuffled physical pages in block_table.
    """
    tokens = shapes.strip().split()
    if not tokens or "x" not in tokens[0]:
        raise ValueError(
            f"invalid paged_gqa_attention shapes {shapes!r}; "
            "expected '{B}x{M} hq={Hq} hkv={Hkv} d={D} pages={P} ps={PS}'"
        )
    b_str, m_str = tokens[0].split("x", 1)
    bsz, seq_len = int(b_str), int(m_str)

    hq: int | None = None
    hkv: int | None = None
    head_dim: int | None = None
    num_pages: int | None = None
    page_size: int | None = None
    max_blocks: int | None = None
    kv_len: int | None = None
    dtype: torch.dtype = torch.bfloat16

    for tok in tokens[1:]:
        if tok.startswith("hq="):
            hq = int(tok[3:])
        elif tok.startswith("hkv="):
            hkv = int(tok[4:])
        elif tok.startswith("d="):
            head_dim = int(tok[2:])
        elif tok.startswith("pages="):
            num_pages = int(tok[6:])
        elif tok.startswith("ps="):
            page_size = int(tok[3:])
        elif tok.startswith("blocks="):
            max_blocks = int(tok[7:])
        elif tok.startswith("pos="):
            kv_len = int(tok[4:])
        else:
            parsed = getattr(torch, tok, None)
            if not isinstance(parsed, torch.dtype):
                raise ValueError(f"unknown modifier {tok!r} in paged_gqa_attention shapes {shapes!r}")
            dtype = parsed

    if hq is None or hkv is None or head_dim is None or num_pages is None or page_size is None:
        raise ValueError(
            f"paged_gqa_attention shapes {shapes!r} must specify hq, hkv, d, pages, and ps"
        )
    blocks = max_blocks if max_blocks is not None else max(1, num_pages // bsz)
    s_cap = blocks * page_size
    active_len = s_cap if kv_len is None else kv_len
    if bsz <= 0 or seq_len <= 0 or hq <= 0 or hkv <= 0 or head_dim <= 0 or num_pages <= 0 or page_size <= 0:
        raise ValueError(f"paged_gqa_attention dimensions must be positive in {shapes!r}")
    if hq % hkv != 0:
        raise ValueError(f"paged_gqa_attention Hq ({hq}) must be divisible by Hkv ({hkv})")
    if active_len < seq_len or active_len > s_cap:
        raise ValueError(f"paged_gqa_attention pos ({active_len}) must be in [{seq_len}, {s_cap}]")
    active_blocks = (active_len + page_size - 1) // page_size
    if bsz * active_blocks > num_pages:
        raise ValueError(
            f"paged_gqa_attention requires at least {bsz * active_blocks} pages, got pages={num_pages}"
        )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((bsz, hq, seq_len, head_dim), generator=gen, dtype=torch.float32) * 0.5).to(dtype).to(device)
    k_pool = (
        (torch.randn((num_pages, hkv, page_size, head_dim), generator=gen, dtype=torch.float32) * 0.5)
        .to(dtype)
        .to(device)
    )
    v_pool = (
        (torch.randn((num_pages, hkv, page_size, head_dim), generator=gen, dtype=torch.float32) * 0.5)
        .to(dtype)
        .to(device)
    )
    perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32)
    block_table = torch.zeros((bsz, blocks), dtype=torch.int32)
    for b in range(bsz):
        block_table[b, :active_blocks] = perm[b * active_blocks : (b + 1) * active_blocks]
    block_table = block_table.to(device)
    start_pos = active_len - seq_len
    cache_position = torch.arange(start_pos, active_len, dtype=torch.int64, device=device)
    scale = float(head_dim**-0.5)
    return q, k_pool, v_pool, block_table, cache_position, scale
