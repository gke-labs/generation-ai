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

"""Shared constants, validation, and input builder for vxpu::l2_prefetch."""

import torch

SCORE_SHAPES = None

DEFAULT_NUM_CTAS: int = 16
MAX_NUM_CTAS: int = 128
LINE_BYTES: int = 128
BLOCK_SIZE: int = 256
NUM_WARPS: int = 8

_DTYPES: dict[str, torch.dtype] = {
    "float8_e4m3fn": torch.float8_e4m3fn,
    "uint8": torch.uint8,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def validate_l2_prefetch_args(tensor: torch.Tensor, num_ctas: int = DEFAULT_NUM_CTAS) -> int:
    """Validates l2_prefetch inputs and returns num_ctas clamped to [1, MAX_NUM_CTAS]."""
    if not tensor.is_contiguous():
        raise ValueError("l2_prefetch: tensor must be contiguous")
    if isinstance(num_ctas, bool):
        raise ValueError(f"l2_prefetch: num_ctas must be an int, got {num_ctas!r}")
    return max(1, min(int(num_ctas), MAX_NUM_CTAS))


def inputs(shapes: str, device: str, seed: int = 0) -> tuple[torch.Tensor, int]:
    """Builds a contiguous tensor and CTA count for shape strings like '4096x2560 float8_e4m3fn'."""
    parts = shapes.strip().split()
    if not parts or len(parts) > 2:
        raise ValueError(f"l2_prefetch shape must be 'D0xD1... [dtype]', got {shapes!r}")
    dims = tuple(int(d) for d in parts[0].split("x"))
    dtype = _DTYPES.get(parts[1]) if len(parts) == 2 else torch.bfloat16
    if dtype is None:
        raise ValueError(f"unsupported l2_prefetch dtype {parts[1]!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype == torch.uint8:
        t = torch.randint(0, 256, dims, generator=gen, dtype=torch.uint8).to(device)
    else:
        t = torch.randn(dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    return t, DEFAULT_NUM_CTAS
