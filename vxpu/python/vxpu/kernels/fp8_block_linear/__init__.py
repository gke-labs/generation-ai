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

"""Input builder and argument validation for vxpu::fp8_block_linear(_swiglu)."""

import math

import torch
import torch.nn.functional as F

DEFAULT_BLOCK_N: int = 128
DEFAULT_BLOCK_K: int = 128

SCORE_SHAPES: tuple[str, ...] = ("1x4096->14336",)

_INPUT_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_ALLOWED_INPUT_DTYPES: frozenset[torch.dtype] = frozenset(_INPUT_DTYPES.values())


def validate_fp8_block_linear_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    block_n: int,
    block_k: int,
) -> tuple[int, int]:
    """Validates tensor ranks, shapes, dtypes, and block sizes for vxpu::fp8_block_linear.

    Returns (K, N) without specializing symbolic leading dimensions on x.
    """
    if x.ndim < 1:
        raise ValueError(f"fp8_block_linear: x must have rank >= 1, got {tuple(x.shape)}")
    if x.dtype not in _ALLOWED_INPUT_DTYPES:
        raise ValueError(
            f"fp8_block_linear: x dtype must be bfloat16, float16, or float32, got {x.dtype}"
        )
    if block_n <= 0 or block_k <= 0:
        raise ValueError(
            f"fp8_block_linear: block_n ({block_n}) and block_k ({block_k}) must be positive"
        )
    if weight.ndim != 2:
        raise ValueError(f"fp8_block_linear: weight must be rank 2, got {tuple(weight.shape)}")
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"fp8_block_linear: weight must be float8_e4m3fn, got {weight.dtype}"
        )
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if N <= 0 or K <= 0:
        raise ValueError(f"fp8_block_linear: weight dimensions ({N}, {K}) must be positive")
    if int(x.shape[-1]) != K:
        raise ValueError(
            f"fp8_block_linear: x last dimension ({int(x.shape[-1])}) must match weight K ({K})"
        )
    expected_sn = math.ceil(N / block_n)
    expected_sk = math.ceil(K / block_k)
    if weight_scale_inv.ndim != 2:
        raise ValueError(
            f"fp8_block_linear: weight_scale_inv must be rank 2, got {tuple(weight_scale_inv.shape)}"
        )
    if weight_scale_inv.dtype != torch.float32:
        raise ValueError(
            f"fp8_block_linear: weight_scale_inv must be float32, got {weight_scale_inv.dtype}"
        )
    if (
        int(weight_scale_inv.shape[0]) != expected_sn
        or int(weight_scale_inv.shape[1]) != expected_sk
    ):
        raise ValueError(
            f"fp8_block_linear: weight_scale_inv shape {tuple(weight_scale_inv.shape)} "
            f"does not match expected ({expected_sn}, {expected_sk})"
        )
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != N:
            raise ValueError(
                f"fp8_block_linear: bias must have shape ({N},), got {tuple(bias.shape)}"
            )
        if bias.dtype not in _ALLOWED_INPUT_DTYPES:
            raise ValueError(
                f"fp8_block_linear: bias dtype must be bfloat16, float16, or float32, got {bias.dtype}"
            )
    return K, N


def validate_fp8_block_linear_swiglu_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    block_n: int,
    block_k: int,
    swiglu_limit: float = 0.0,
) -> tuple[int, int]:
    """Validates arguments for vxpu::fp8_block_linear_swiglu over [2*N, K] [gate; up] weights.

    Returns (K, N) where N is the post-SwiGLU output width without specializing symbolic leading dims.
    """
    K, n2 = validate_fp8_block_linear_args(x, weight, weight_scale_inv, bias, block_n, block_k)
    if n2 % 2 != 0:
        raise ValueError(
            f"fp8_block_linear_swiglu: weight N ({n2}) must be even for [gate; up] split"
        )
    if not math.isfinite(swiglu_limit) or swiglu_limit < 0.0:
        raise ValueError(
            f"fp8_block_linear_swiglu: swiglu_limit must be finite and non-negative, got {swiglu_limit}"
        )
    return K, n2 // 2


def apply_swiglu_f32(gu_f32: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    """Applies contiguous [gate; up] SwiGLU with optional DeepSeek-V4.1 clamping in float32."""
    gate, up = gu_f32.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate) * up


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Builds synthetic inputs (x, weight, weight_scale_inv, bias, block_n, block_k).

    Parses '{rows}x{K}->{N}' or '{b}x{s}x{K}->{N}' with optional modifiers
    'bn=<int>', 'bk=<int>', 'bias', and a dtype name ('bfloat16', 'float16',
    'float32', default 'bfloat16').
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty fp8_block_linear shapes {shapes!r}")

    shape_part = tokens[0]
    if "->" not in shape_part:
        raise ValueError(
            f"invalid fp8_block_linear shapes {shapes!r}; expected '{{rows}}x{{K}}->{{N}}'"
        )
    left, n_str = shape_part.split("->", 1)
    left_dims = [int(p) for p in left.split("x")]
    if len(left_dims) < 2 or any(d <= 0 for d in left_dims):
        raise ValueError(
            f"invalid fp8_block_linear shapes {shapes!r}; expected '{{rows}}x{{K}}->{{N}}'"
        )
    N = int(n_str)
    K = left_dims[-1]
    if N <= 0:
        raise ValueError(f"N ({N}) must be positive")

    block_n = DEFAULT_BLOCK_N
    block_k = DEFAULT_BLOCK_K
    dtype: torch.dtype = torch.bfloat16
    with_bias = False
    for tok in tokens[1:]:
        if tok.startswith("bn="):
            block_n = int(tok[3:])
        elif tok.startswith("bk="):
            block_k = int(tok[3:])
        elif tok == "bias":
            with_bias = True
        elif tok in _INPUT_DTYPES:
            dtype = _INPUT_DTYPES[tok]
        else:
            raise ValueError(f"unknown fp8_block_linear modifier {tok!r} in {shapes!r}")

    if block_n <= 0 or block_k <= 0:
        raise ValueError(f"block_n ({block_n}) and block_k ({block_k}) must be positive")

    sn = math.ceil(N / block_n)
    sk = math.ceil(K / block_k)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(left_dims, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    weight = torch.randn((N, K), generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn).to(device)
    weight_scale_inv = torch.empty((sn, sk), dtype=torch.float32).uniform_(0.01, 0.2, generator=gen).to(device)
    bias: torch.Tensor | None = None
    if with_bias:
        bias = (0.1 * torch.randn((N,), generator=gen, dtype=torch.float32)).to(device=device, dtype=dtype)
    return x, weight, weight_scale_inv, bias, block_n, block_k
