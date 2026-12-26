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

"""Custom op, selection context, fake, and reference implementation for vxpu::fp4_grouped_mm."""

from typing import Any, cast

import torch
from torch._subclasses.fake_tensor import is_fake

from ... import ops, plan
from . import validate_fp4_grouped_mm_args


def _decode_e2m1_f32(nibble: torch.Tensor) -> torch.Tensor:
    """Decodes 4-bit E2M1 codes (0..15) into float32 via IEEE-754 bit math without constant LUTs."""
    v = nibble.to(torch.int32)
    u = v & 7
    normal = (126 << 23) + (u << 22)
    sub = (u == 1).to(torch.int32) * (126 << 23)
    mag = torch.where(u >= 2, normal, sub).view(torch.float32)
    return torch.where((v & 8) != 0, -mag, mag)


def _unpack_fp4_f32(packed_w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Unpacks a 2D [N, K // 2] packed E2M1 expert matrix with [N, num_blocks] scales to float32."""
    b = packed_w if packed_w.dtype == torch.uint8 else packed_w.view(torch.uint8)
    lo = _decode_e2m1_f32(b & 0x0F)
    hi = _decode_e2m1_f32((b >> 4) & 0x0F)
    vals = torch.stack((lo, hi), dim=-1).flatten(-2)
    n, k = vals.shape
    num_blocks = scale_inv.shape[-1]
    block_size = k // num_blocks
    sc = scale_inv.to(torch.float32)
    return (vals.reshape(n, num_blocks, block_size) * sc.unsqueeze(-1)).reshape(n, k)


@ops.register_op("vxpu::fp4_grouped_mm", mutates_args=())  # pure tensor work on every device: capturable
def fp4_grouped_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Computes grouped matmul over packed 4-bit E2M1 MoE experts without expanding weights in HBM.

    x is (M, K) bfloat16 or float16, w is (E, N, K // 2) uint8 or int8 (low nibble first),
    scale_inv is (E, N, K // block_size) float8_e8m0fnu, float32, or bfloat16, and offs is
    (E,) int32 exclusive cumulative group end offsets in [0, M]. Returns (M, N) in x.dtype.
    """
    _, n, _, _ = validate_fp4_grouped_mm_args(x, w, scale_inv, offs)
    if type(x.shape[0]) is int and x.shape[0] == 0:
        return x.new_empty((0, n))
    return cast(
        torch.Tensor,
        ops.select("vxpu::fp4_grouped_mm", x, w, scale_inv, offs).fn(x, w, scale_inv, offs),
    )


@ops.register_context("vxpu::fp4_grouped_mm")
def _fp4_grouped_mm_context(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> tuple[str, str, dict[str, Any]]:
    """Extracts device type, shape summary, and row count for vxpu::fp4_grouped_mm."""
    e, n, k, num_blocks = validate_fp4_grouped_mm_args(x, w, scale_inv, offs)
    block_size = k // num_blocks
    m = x.shape[0]
    ctx: dict[str, Any] = {
        "dtype": x.dtype,
        "weight_dtype": w.dtype,
        "scale_dtype": scale_inv.dtype,
        "block_size": block_size,
    }
    if type(m) is int:
        ctx["rows"] = m
    return x.device.type, f"{m}x{k}->{n} e={e} bs={block_size}", ctx


@plan.implementation(
    "vxpu::fp4_grouped_mm",
    "reference",
    devices=("cpu", "cuda", "tpu"),
    numerics="bit-identical",
    reference=True,
    lowerable=True,
    when="pure-PyTorch packed FP4 grouped matmul reference",
)
def _fp4_grouped_mm_reference(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
    *,
    tk: Any = None,
) -> torch.Tensor:
    """Executes grouped matmul over packed FP4 experts without unpacking unused experts."""
    e, n, _, _ = validate_fp4_grouped_mm_args(x, w, scale_inv, offs)
    m = x.shape[0]
    if type(m) is int and m == 0:
        return x.new_empty((0, n))

    # Traced lowering, XLA/TPU, torch.compile, and FakeTensor paths avoid host sync on offs
    # while still unpacking one 2D expert matrix at a time instead of materializing [E, N, K].
    if tk is not None or x.device.type in ("xla", "tpu") or torch.compiler.is_compiling() or is_fake(x):
        x_f32 = x.to(torch.float32)
        row_idx = torch.cumsum(torch.ones_like(x[:, 0], dtype=offs.dtype), dim=0, dtype=offs.dtype) - 1
        out_f32 = torch.zeros_like(x_f32[:, :1]).expand(-1, n)
        prev = torch.zeros((), dtype=offs.dtype, device=x.device)
        for idx in range(e):
            end = torch.maximum(offs[idx], prev)
            w_e = _unpack_fp4_f32(w[idx], scale_inv[idx])
            in_group = (row_idx >= prev) & (row_idx < end)
            out_f32 = torch.where(in_group.unsqueeze(-1), torch.matmul(x_f32, w_e.t()), out_f32)
            prev = end
        return out_f32.to(x.dtype)

    m_int = int(m)
    out = torch.zeros((m_int, n), dtype=x.dtype, device=x.device)
    offs_cpu = offs.to(device="cpu", dtype=torch.int64)
    prev_end = 0
    for idx in range(e):
        raw_end = int(offs_cpu[idx].item())
        end_m = min(max(raw_end, prev_end), m_int)
        if end_m > prev_end:
            w_e = _unpack_fp4_f32(w[idx], scale_inv[idx])
            out[prev_end:end_m] = torch.matmul(x[prev_end:end_m].to(torch.float32), w_e.t()).to(x.dtype)
        prev_end = end_m
    return out


@ops.register_fake("vxpu::fp4_grouped_mm")
def _fp4_grouped_mm_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    _, n, _, _ = validate_fp4_grouped_mm_args(x, w, scale_inv, offs)
    return x.new_empty((x.shape[0], n))
