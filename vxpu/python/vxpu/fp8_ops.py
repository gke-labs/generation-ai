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

"""Logical custom ops for HuggingFace FineGrainedFP8 block-scaled matmuls.

Registers three ``torch.ops.vxpu`` operators for dense linear, MoE batched
matmul, and MoE grouped matmul on block-scaled FP8 weights:

- ``vxpu::finegrained_fp8_linear``
- ``vxpu::finegrained_fp8_batched_mm``
- ``vxpu::finegrained_fp8_grouped_mm``

This module imports only PyTorch at load time so GPU-less ``torch_vxpu``
clients can register the schemas and fake implementations without pulling in
CUDA, Triton, or the ``kernels`` package. Local kernels register on
``("cpu", "cuda", "xla")`` at import time and lazily on ``"tpu"`` via
``ensure_registered()`` once TorchTPU owns ``PrivateUse1``. When
``torch_vxpu`` owns ``PrivateUse1``, eager calls fall through to the C++
remote fallback and ``torch.compile`` lowers each call to a single remote op.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import importlib
import logging
import threading
import time
from typing import Protocol, cast

import torch
from torch.library import custom_op
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)

_FINEGRAINED_FP8_REPO = "kernels-community/finegrained-fp8"
_FINEGRAINED_FP8_VERSION = 4
_CUDA_KERNEL_RETRY_COOLDOWN_S = 30.0
_LOCAL_DEVICE_TYPES: tuple[str, ...] = ("cpu", "cuda", "xla")


class _FineGrainedFP8Kernel(Protocol):
    """Entry points exposed by ``kernels-community/finegrained-fp8``."""

    matmul_2d: Callable[..., torch.Tensor]
    matmul_batched: Callable[..., torch.Tensor]
    matmul_grouped: Callable[..., torch.Tensor]


_tpu_register_lock = threading.Lock()
_tpu_registered: bool = False

_cuda_kernel_lock = threading.Lock()
_cuda_kernel: _FineGrainedFP8Kernel | None = None
_cuda_kernel_permanent_unavailable: bool = False
_cuda_kernel_retry_after: float = 0.0

_register_fake: Callable[[str, Callable[..., torch.Tensor]], object] = getattr(
    torch.library, "register_fake"
)
_register_kernel: Callable[[str, str, Callable[..., torch.Tensor]], object] = getattr(
    torch.library, "register_kernel"
)


def _load_cuda_kernel() -> _FineGrainedFP8Kernel | None:
    """Lazily loads ``kernels-community/finegrained-fp8`` on CUDA workers.

    Permanently caches successful loads and ``ImportError`` failures (missing
    ``kernels`` package or missing entry points). Transient fetch/network
    errors fall back to the pure-aten implementation and retry after a short
    cooldown.
    """
    global _cuda_kernel, _cuda_kernel_permanent_unavailable, _cuda_kernel_retry_after
    if _cuda_kernel is not None or _cuda_kernel_permanent_unavailable:
        return _cuda_kernel
    if time.monotonic() < _cuda_kernel_retry_after:
        return None
    with _cuda_kernel_lock:
        if _cuda_kernel is not None or _cuda_kernel_permanent_unavailable:
            return _cuda_kernel
        if time.monotonic() < _cuda_kernel_retry_after:
            return None
        try:
            kernels_mod = importlib.import_module("kernels")
            get_kernel = getattr(kernels_mod, "get_kernel", None)
            if not callable(get_kernel):
                raise ImportError("kernels.get_kernel is unavailable")
            loaded = get_kernel(
                _FINEGRAINED_FP8_REPO,
                version=_FINEGRAINED_FP8_VERSION,
            )
            for symbol in ("matmul_2d", "matmul_batched", "matmul_grouped"):
                if not callable(getattr(loaded, symbol, None)):
                    raise ImportError(
                        f"{_FINEGRAINED_FP8_REPO} is missing callable {symbol!r}"
                    )
            _cuda_kernel = cast(_FineGrainedFP8Kernel, loaded)
            _cuda_kernel_retry_after = 0.0
        except ImportError as exc:
            _LOG.warning(
                "Falling back to pure-aten finegrained FP8 ops; %s is unavailable: %s",
                _FINEGRAINED_FP8_REPO,
                exc,
            )
            _cuda_kernel_permanent_unavailable = True
        except Exception as exc:
            _LOG.warning(
                "Falling back to pure-aten finegrained FP8 ops; transient error loading %s: %s",
                _FINEGRAINED_FP8_REPO,
                exc,
            )
            _cuda_kernel_retry_after = time.monotonic() + _CUDA_KERNEL_RETRY_COOLDOWN_S
        return _cuda_kernel


def _parse_block_size(block_size: Sequence[int]) -> tuple[int, int]:
    """Validates and unpacks a ``[block_n, block_k]`` block size pair."""
    if len(block_size) != 2:
        raise ValueError(f"block_size must have 2 elements, got {list(block_size)}")
    block_n = int(block_size[0])
    block_k = int(block_size[1])
    if block_n <= 0 or block_k <= 0:
        raise ValueError(f"block_size entries must be positive, got {[block_n, block_k]}")
    return block_n, block_k


def _can_use_cuda_kernel(input: torch.Tensor, weight: torch.Tensor) -> bool:
    """Reports whether the CUDA Triton kernel supports these tensor dtypes."""
    return (
        input.device.type == "cuda"
        and input.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == torch.float8_e4m3fn
    )


def _dequantize_fp8_weight(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantizes 2D ``[N, K]`` or 3D ``[E, N, K]`` FP8 weights in float32.

    Supports ``float32``, ``bfloat16``, ``float16``, and ``float8_e8m0fnu``
    scales, per-tensor scaling when ``block_size`` is ``None``, and arbitrary
    divisible or non-divisible ``[block_n, block_k]`` block grids.
    """
    w = weight.to(torch.float32)
    s = weight_scale_inv.to(torch.float32)
    if block_size is None:
        if s.ndim == 1 and w.ndim == 3 and s.shape[0] == w.shape[0]:
            s = s[:, None, None]
        return (w * s).to(out_dtype)

    block_n, block_k = _parse_block_size(block_size)
    rows, cols = w.shape[-2], w.shape[-1]
    full_n, rem_n = divmod(rows, block_n)
    full_k, rem_k = divmod(cols, block_k)
    if rem_n == 0 and rem_k == 0:
        w_blocks = w.reshape(*w.shape[:-2], full_n, block_n, full_k, block_k)
        s_blocks = s[..., :full_n, :full_k].unsqueeze(-1).unsqueeze(-3)
        return (w_blocks * s_blocks).reshape(w.shape).to(out_dtype)

    s_rows = s.repeat_interleave(block_n, dim=-2)[..., :rows, :]
    if full_k > 0:
        w_full = (
            w[..., : full_k * block_k].reshape(*w.shape[:-1], full_k, block_k)
            * s_rows[..., :full_k].unsqueeze(-1)
        ).reshape(*w.shape[:-1], full_k * block_k)
        if rem_k > 0:
            w_rem = w[..., full_k * block_k :] * s_rows[..., full_k : full_k + 1]
            w_dequant = torch.cat((w_full, w_rem), dim=-1)
        else:
            w_dequant = w_full
    else:
        w_dequant = w * s_rows[..., :1]
    return w_dequant.to(out_dtype)


def _scale_has_expert_dim(
    weight_scale_inv: torch.Tensor,
    num_experts: int,
    block_size: Sequence[int] | None,
) -> bool:
    """Reports whether ``weight_scale_inv`` indexes experts along dim 0."""
    if block_size is not None:
        return True
    if weight_scale_inv.ndim == 0:
        return False
    if weight_scale_inv.ndim == 1:
        return weight_scale_inv.shape[0] == num_experts and num_experts > 1
    return weight_scale_inv.shape[0] == num_experts


def _linear_reference(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    if input.numel() == 0 or weight.shape[0] == 0:
        return input.new_zeros((*input.shape[:-1], weight.shape[0]))
    w = _dequantize_fp8_weight(weight, weight_scale_inv, block_size, input.dtype)
    return F.linear(input, w)


def _batched_mm_reference(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    num_tokens = input.shape[0]
    num_experts = weight.shape[0]
    out_features = weight.shape[1]
    if num_tokens == 0 or num_experts == 0:
        return input.new_zeros((num_tokens, out_features))

    ids_long = expert_ids.to(torch.long)
    safe_ids = ids_long.clamp(0, num_experts - 1)
    if num_tokens <= num_experts:
        w_sel_fp8 = weight[safe_ids]
        if _scale_has_expert_dim(weight_scale_inv, num_experts, block_size):
            s_sel = weight_scale_inv[safe_ids]
        else:
            s_sel = weight_scale_inv
        w_sel = _dequantize_fp8_weight(w_sel_fp8, s_sel, block_size, input.dtype)
    else:
        w_dequant = _dequantize_fp8_weight(weight, weight_scale_inv, block_size, input.dtype)
        w_sel = w_dequant[safe_ids]

    out = torch.bmm(input.unsqueeze(1), w_sel.transpose(1, 2)).squeeze(1)
    valid = (ids_long >= 0) & (ids_long < num_experts)
    return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


def _grouped_mm_reference(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offsets: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    del tokens_per_expert
    num_tokens = input.shape[0]
    num_experts = weight.shape[0]
    out_features = weight.shape[1]
    if num_tokens == 0 or num_experts == 0:
        return input.new_zeros((num_tokens, out_features))

    if input.device.type not in ("cpu", "cuda"):
        # Avoid device-to-host syncs on XLA/TPU by mapping sorted rows to experts via searchsorted.
        row_idx = torch.arange(num_tokens, device=input.device, dtype=torch.int64)
        expert_ids = torch.searchsorted(offsets.to(torch.int64), row_idx, right=True)
        return _batched_mm_reference(input, weight, weight_scale_inv, expert_ids, block_size)

    out = input.new_zeros((num_tokens, out_features))
    per_expert_scale = _scale_has_expert_dim(weight_scale_inv, num_experts, block_size)
    offsets_cpu = offsets.to(device="cpu", dtype=torch.int64)
    limit = min(num_experts, offsets_cpu.shape[0])
    start = 0
    for expert_idx in range(limit):
        end = min(int(offsets_cpu[expert_idx].item()), num_tokens)
        if end <= start:
            continue
        s_e = weight_scale_inv[expert_idx] if per_expert_scale else weight_scale_inv
        w_e = _dequantize_fp8_weight(weight[expert_idx], s_e, block_size, input.dtype)
        out[start:end] = F.linear(input[start:end], w_e)
        start = end
    return out


@custom_op(
    "vxpu::finegrained_fp8_linear",
    mutates_args=(),
    device_types=_LOCAL_DEVICE_TYPES,
    schema="(Tensor input, Tensor weight, Tensor weight_scale_inv, int[]? block_size=None) -> Tensor",
)
def finegrained_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    """Computes a block-scaled FP8 linear projection ``input @ weight.T``."""
    if input.numel() == 0 or weight.shape[0] == 0:
        return input.new_zeros((*input.shape[:-1], weight.shape[0]))
    if _can_use_cuda_kernel(input, weight):
        kernel = _load_cuda_kernel()
        if kernel is not None:
            block_arg = [int(v) for v in block_size] if block_size is not None else None
            return kernel.matmul_2d(
                input,
                weight,
                weight_scale_inv,
                block_arg,
                input.dtype,
            )
    return _linear_reference(input, weight, weight_scale_inv, block_size)


def _finegrained_fp8_linear_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    del weight_scale_inv, block_size
    return input.new_empty((*input.shape[:-1], weight.shape[0]))


_register_fake("vxpu::finegrained_fp8_linear", _finegrained_fp8_linear_fake)


@custom_op(
    "vxpu::finegrained_fp8_batched_mm",
    mutates_args=(),
    device_types=_LOCAL_DEVICE_TYPES,
    schema="(Tensor input, Tensor weight, Tensor weight_scale_inv, Tensor expert_ids, int[]? block_size=None) -> Tensor",
)
def finegrained_fp8_batched_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    """Computes a per-token expert-indexed block-scaled FP8 batched matmul."""
    if input.shape[0] == 0 or weight.shape[0] == 0:
        return input.new_zeros((input.shape[0], weight.shape[1]))
    if _can_use_cuda_kernel(input, weight):
        kernel = _load_cuda_kernel()
        if kernel is not None:
            block_arg = [int(v) for v in block_size] if block_size is not None else None
            return kernel.matmul_batched(
                input,
                weight,
                weight_scale_inv,
                block_size=block_arg,
                expert_ids=expert_ids,
            )
    return _batched_mm_reference(input, weight, weight_scale_inv, expert_ids, block_size)


def _finegrained_fp8_batched_mm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    expert_ids: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    del weight_scale_inv, expert_ids, block_size
    return input.new_empty((input.shape[0], weight.shape[1]))


_register_fake("vxpu::finegrained_fp8_batched_mm", _finegrained_fp8_batched_mm_fake)


@custom_op(
    "vxpu::finegrained_fp8_grouped_mm",
    mutates_args=(),
    device_types=_LOCAL_DEVICE_TYPES,
    schema=(
        "(Tensor input, Tensor weight, Tensor weight_scale_inv, "
        "Tensor offsets, Tensor tokens_per_expert, int[]? block_size=None) -> Tensor"
    ),
)
def finegrained_fp8_grouped_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offsets: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    """Computes a block-scaled FP8 grouped matmul for expert-sorted tokens."""
    if input.shape[0] == 0 or weight.shape[0] == 0:
        return input.new_zeros((input.shape[0], weight.shape[1]))
    if _can_use_cuda_kernel(input, weight):
        kernel = _load_cuda_kernel()
        if kernel is not None:
            block_arg = [int(v) for v in block_size] if block_size is not None else None
            offsets_i32 = (
                offsets if offsets.dtype == torch.int32 else offsets.to(torch.int32)
            )
            tpe_i32 = (
                tokens_per_expert
                if tokens_per_expert.dtype == torch.int32
                else tokens_per_expert.to(torch.int32)
            )
            return kernel.matmul_grouped(
                input,
                weight,
                weight_scale_inv,
                offsets=offsets_i32,
                tokens_per_expert=tpe_i32,
                block_size=block_arg,
            )
    return _grouped_mm_reference(
        input,
        weight,
        weight_scale_inv,
        offsets,
        tokens_per_expert,
        block_size,
    )


def _finegrained_fp8_grouped_mm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offsets: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    block_size: Sequence[int] | None = None,
) -> torch.Tensor:
    del weight_scale_inv, offsets, tokens_per_expert, block_size
    return input.new_empty((input.shape[0], weight.shape[1]))


_register_fake("vxpu::finegrained_fp8_grouped_mm", _finegrained_fp8_grouped_mm_fake)


def ensure_registered() -> None:
    """Ensures the finegrained FP8 ops are registered, including late TorchTPU kernels.

    Registers ``"tpu"`` kernels idempotently once TorchTPU owns ``PrivateUse1``.
    Leaves ``PrivateUse1`` unregistered when ``torch_vxpu`` or the default
    ``privateuseone`` backend owns it.
    """
    global _tpu_registered
    if _tpu_registered:
        return
    if torch._C._get_privateuse1_backend_name() != "tpu":  # pyright: ignore[reportPrivateUsage]
        return
    with _tpu_register_lock:
        if _tpu_registered:
            return
        if torch._C._get_privateuse1_backend_name() != "tpu":  # pyright: ignore[reportPrivateUsage]
            return
        _register_kernel("vxpu::finegrained_fp8_linear", "tpu", _linear_reference)
        _register_kernel("vxpu::finegrained_fp8_batched_mm", "tpu", _batched_mm_reference)
        _register_kernel("vxpu::finegrained_fp8_grouped_mm", "tpu", _grouped_mm_reference)
        _tpu_registered = True


ensure_registered()
