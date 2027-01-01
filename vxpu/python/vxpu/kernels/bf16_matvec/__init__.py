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

"""Input builder and argument validation for vxpu::bf16_matvec."""

import torch

SCORE_SHAPES: tuple[str, ...] = (
    "1x1536->1536",
    "2x1x1024->2x1536",
    "1x5120->1536",
    "1x2048->256",
)

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
_ALLOWED_DTYPES: frozenset[torch.dtype] = frozenset(_DTYPES.values())


def validate_bf16_matvec_args(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[int, int]:
    """Validates tensor ranks, devices, shapes, and dtypes for vxpu::bf16_matvec.

    Accepts either 2D weight (N, K) with x (..., K) and optional bias (N,), or
    3D batched weight (B, N, K) with x (B, M, K) and optional bias (B, N) or
    (N,). Returns (K, N) without specializing symbolic batch or row dimensions.
    """
    if weight.ndim not in (2, 3):
        raise ValueError(
            f"bf16_matvec: weight must be rank 2 or 3, got {tuple(weight.shape)}"
        )
    if x.dtype not in _ALLOWED_DTYPES:
        raise ValueError(
            f"bf16_matvec: x dtype must be bfloat16 or float16, got {x.dtype}"
        )
    if weight.device != x.device:
        raise ValueError(
            f"bf16_matvec: weight device ({weight.device}) must match x ({x.device})"
        )
    if weight.dtype != x.dtype:
        raise ValueError(
            f"bf16_matvec: weight dtype ({weight.dtype}) must match x ({x.dtype})"
        )

    n, k = int(weight.shape[-2]), int(weight.shape[-1])
    if n <= 0 or k <= 0:
        raise ValueError(
            f"bf16_matvec: weight shape must have positive N and K, got ({n}, {k})"
        )

    if weight.ndim == 3:
        if x.ndim != 3:
            raise ValueError(
                f"bf16_matvec: x must be rank 3 for 3D batched weight, got {tuple(x.shape)}"
            )
        b = weight.shape[0]
        if type(b) is int and b < 0:
            raise ValueError(
                f"bf16_matvec: weight batch size must be non-negative, got {b}"
            )
        if x.shape[0] != b:
            raise ValueError(
                f"bf16_matvec: x batch dim ({x.shape[0]}) does not match weight batch dim ({b})"
            )
    elif x.ndim < 1:
        raise ValueError(f"bf16_matvec: x must have rank >= 1, got {tuple(x.shape)}")

    if x.shape[-1] != k:
        raise ValueError(
            f"bf16_matvec: x last dim ({x.shape[-1]}) does not match weight K ({k})"
        )

    if bias is not None:
        if bias.device != x.device:
            raise ValueError(
                f"bf16_matvec: bias device ({bias.device}) must match x ({x.device})"
            )
        if bias.dtype != x.dtype:
            raise ValueError(
                f"bf16_matvec: bias dtype ({bias.dtype}) must match x ({x.dtype})"
            )
        if weight.ndim == 3:
            valid_1d = bias.ndim == 1 and int(bias.shape[0]) == n
            valid_2d = (
                bias.ndim == 2
                and bias.shape[0] == weight.shape[0]
                and int(bias.shape[1]) == n
            )
            if not (valid_1d or valid_2d):
                raise ValueError(
                    f"bf16_matvec: bias must have shape ({n},) or "
                    f"({weight.shape[0]}, {n}), got {tuple(bias.shape)}"
                )
        elif bias.ndim != 1 or int(bias.shape[0]) != n:
            raise ValueError(
                f"bf16_matvec: bias must have shape ({n},), got {tuple(bias.shape)}"
            )
    return k, n


def inputs(
    shapes: str,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Builds synthetic inputs (x, weight, bias) for vxpu::bf16_matvec.

    Parses 2D-weight specs '{rows}x{K}->{N}' (or '{d0}x{d1}x{K}->{N}') and 3D
    batched specs '{B}x{M}x{K}->{B}x{N}' with optional modifiers 'bias' (2D
    (B, N) for batched specs or 1D (N,) for unbatched specs), 'shared_bias'
    (1D (N,) for batched specs), and a dtype name ('bfloat16' or 'float16',
    default 'bfloat16').
    """
    tokens = shapes.strip().split()
    if not tokens:
        raise ValueError(f"empty bf16_matvec shapes {shapes!r}")

    shape_part = tokens[0]
    if "->" not in shape_part:
        raise ValueError(
            f"invalid bf16_matvec shapes {shapes!r}; "
            "expected '{rows}x{K}->{N}' or '{B}x{M}x{K}->{B}x{N}'"
        )
    left, right = shape_part.split("->", 1)
    left_dims = [int(p) for p in left.split("x")]
    right_dims = [int(p) for p in right.split("x")]
    if len(left_dims) < 2 or any(d <= 0 for d in left_dims):
        raise ValueError(
            f"invalid bf16_matvec shapes {shapes!r}; "
            "expected '{rows}x{K}->{N}' or '{B}x{M}x{K}->{B}x{N}'"
        )
    if len(right_dims) not in (1, 2) or any(d <= 0 for d in right_dims):
        raise ValueError(
            f"invalid bf16_matvec shapes {shapes!r}; "
            "expected '{rows}x{K}->{N}' or '{B}x{M}x{K}->{B}x{N}'"
        )

    is_batched = len(right_dims) == 2
    if is_batched:
        if len(left_dims) != 3 or left_dims[0] != right_dims[0]:
            raise ValueError(
                f"invalid batched bf16_matvec shapes {shapes!r}; "
                "expected '{B}x{M}x{K}->{B}x{N}' with matching B"
            )
        b = right_dims[0]
        n = right_dims[1]
    else:
        b = 0
        n = right_dims[0]
    k = left_dims[-1]

    dtype: torch.dtype = torch.bfloat16
    bias_mode: str | None = None
    for tok in tokens[1:]:
        if tok == "bias":
            bias_mode = "batched" if is_batched else "shared"
        elif tok == "shared_bias":
            bias_mode = "shared"
        elif tok in _DTYPES:
            dtype = _DTYPES[tok]
        else:
            raise ValueError(f"unknown bf16_matvec modifier {tok!r} in {shapes!r}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    scale = k ** -0.5
    x = torch.randn(left_dims, generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    w_shape = (b, n, k) if is_batched else (n, k)
    weight = (scale * torch.randn(w_shape, generator=gen, dtype=torch.float32)).to(
        device=device, dtype=dtype
    )
    bias: torch.Tensor | None = None
    if bias_mode is not None:
        bias_shape = (b, n) if bias_mode == "batched" else (n,)
        bias = (0.1 * torch.randn(bias_shape, generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
    return x, weight, bias
