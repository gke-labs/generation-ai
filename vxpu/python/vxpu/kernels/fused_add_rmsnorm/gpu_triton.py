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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fused_add_rmsnorm."""

import importlib
from typing import Any, cast

import torch

from .. import variant
from . import validate_fused_add_rmsnorm_args

_SINGLE_PASS_MAX_N: int = 8192

_triton: Any = None
_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel = importlib.import_module(f"{__package__}._triton_kernel").fused_add_rmsnorm_kernel
except ImportError:
    _triton = None
    _kernel = None


def _applies(plan: Any, **_: Any) -> bool:
    """Returns True when Triton CUDA is available."""
    return bool(plan["triton"] and _triton is not None and _kernel is not None and torch.cuda.is_available())


def _next_pow2(n: int) -> int:
    """Returns the smallest power of two >= max(16, n)."""
    p = 16
    while p < n:
        p *= 2
    return p


def _launch(
    x2: torch.Tensor,
    res2: torch.Tensor,
    w: torch.Tensor,
    normed: torch.Tensor,
    hidden: torch.Tensor,
    rows: int,
    hidden_size: int,
    eps: float,
    *,
    traced: bool,
) -> None:
    """Launches the fused add+RMSNorm Triton kernel across all rows."""
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    kern: Any = wrap_triton(_kernel) if traced else _kernel
    single_pass = hidden_size <= _SINGLE_PASS_MAX_N
    block_n = _next_pow2(hidden_size) if single_pass else 4096
    num_warps = 4 if block_n <= 2048 else 8
    kern[(rows,)](
        x2,
        res2,
        w,
        normed,
        hidden,
        hidden_size,
        float(eps),
        BLOCK_N=block_n,
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )


def _run_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused add+RMSNorm eagerly or through wrap_triton."""
    if _kernel is None:
        raise RuntimeError("Triton is not available")
    if not x.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {x.device}")

    hidden_size = validate_fused_add_rmsnorm_args(x, residual, weight, eps)
    rows = x.numel() // hidden_size
    x2 = x.reshape(rows, hidden_size)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    res2 = residual.reshape(rows, hidden_size)
    if not res2.is_contiguous():
        res2 = res2.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()

    normed = torch.empty((rows, hidden_size), dtype=x.dtype, device=x.device)
    hidden = torch.empty((rows, hidden_size), dtype=x.dtype, device=x.device)
    if rows > 0:
        if traced or x.device.index == torch.cuda.current_device():
            _launch(x2, res2, w, normed, hidden, rows, hidden_size, eps, traced=traced)
        else:
            with torch.cuda.device(x.device):
                _launch(x2, res2, w, normed, hidden, rows, hidden_size, eps, traced=False)
    return normed.reshape(x.shape), hidden.reshape(x.shape)


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::fused_add_rmsnorm", mutates_args=())
    def _fused_add_rmsnorm_triton_op(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_fused_add_rmsnorm(x, residual, weight, eps, traced=True)


@variant(
    devices=("cuda",),
    numerics="rounding",
    when="fused Triton CUDA residual addition and RMSNorm in one launch",
    applies=_applies,
    lowerable=True,
    prefer=True,
)
def gpu_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused residual addition and RMSNorm on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.fused_add_rmsnorm(x, residual, weight, float(eps)),
        )
    return _run_fused_add_rmsnorm(x, residual, weight, eps, traced=False)
