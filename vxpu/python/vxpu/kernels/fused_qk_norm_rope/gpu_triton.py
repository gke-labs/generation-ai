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

"""Fused Triton CUDA variant (gpu_triton) of vxpu::fused_qk_norm_rope."""

import importlib
from typing import Any, cast

import torch

from .. import variant
from . import validate_fused_qk_norm_rope_args

_triton: Any = None
_kernel: Any = None
try:
    _triton = importlib.import_module("triton")
    _kernel = importlib.import_module(f"{__package__}._triton_kernel").fused_qk_norm_rope_kernel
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
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    qw_c: torch.Tensor,
    kw_c: torch.Tensor,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    rows: int,
    s: int,
    hq: int,
    hkv: int,
    d: int,
    cos_broadcast: bool,
    eps: float,
    *,
    traced: bool,
) -> None:
    """Launches the fused QK-Norm+RoPE Triton kernel across all (row, head) pairs."""
    wrap_triton: Any = getattr(torch.library, "wrap_triton")
    kern: Any = wrap_triton(_kernel) if traced else _kernel
    half_d = d // 2
    block_half = _next_pow2(half_d)
    num_warps = 2 if block_half <= 128 else 4
    kern[(rows, hq + hkv)](
        q_c,
        k_c,
        qw_c,
        kw_c,
        cos_c,
        sin_c,
        q_out,
        k_out,
        s,
        hq,
        hkv,
        float(eps),
        D=d,
        HALF_D=half_d,
        BLOCK_HALF=block_half,
        COS_BROADCAST=cos_broadcast,
        num_warps=num_warps,
    )


def _run_fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    *,
    traced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validates inputs and executes fused QK-Norm+RoPE eagerly or through wrap_triton."""
    if _kernel is None:
        raise RuntimeError("Triton is not available")
    if not q.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {q.device}")

    hq, hkv, d = validate_fused_qk_norm_rope_args(q, k, q_weight, k_weight, cos, sin, eps)
    b, s = int(q.shape[0]), int(q.shape[1])
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    qw_c = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
    kw_c = k_weight if k_weight.is_contiguous() else k_weight.contiguous()
    cos_c = cos if cos.is_contiguous() else cos.contiguous()
    sin_c = sin if sin.is_contiguous() else sin.contiguous()

    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    rows = b * s
    cos_broadcast = cos.ndim == 2 or int(cos.shape[0]) == 1
    if rows > 0:
        if traced or q.device.index == torch.cuda.current_device():
            _launch(
                q_c, k_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out,
                rows, s, hq, hkv, d, cos_broadcast, eps, traced=traced,
            )
        else:
            with torch.cuda.device(q.device):
                _launch(
                    q_c, k_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out,
                    rows, s, hq, hkv, d, cos_broadcast, eps, traced=False,
                )
    return q_out, k_out


if _triton is not None:
    _triton_op: Any = getattr(torch.library, "triton_op")

    @_triton_op("vxpu_triton::fused_qk_norm_rope", mutates_args=())
    def _fused_qk_norm_rope_triton_op(
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps, traced=True)


@variant(
    devices=("cuda",),
    numerics="rounding",
    when="fused Triton CUDA per-head QK RMSNorm and rotate-half RoPE in one launch",
    applies=_applies,
    lowerable=True,
    prefer=True,
)
def gpu_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    *,
    tk: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes fused per-head QK RMSNorm and rotate-half RoPE on CUDA in one Triton kernel launch."""
    if tk is not None:
        op_ns: Any = getattr(torch.ops, "vxpu_triton")
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            op_ns.fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, float(eps)),
        )
    return _run_fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps, traced=False)
