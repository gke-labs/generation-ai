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

"""Lazy TorchTPU (torch_tpu) runtime helpers for Cloud TPU execution.

All ``torch_tpu`` imports happen on demand inside helper calls so CPU, CUDA,
and legacy PyTorch/XLA hosts incur zero TorchTPU dependencies at module import
or runtime.
"""

from collections.abc import Callable, Sequence
import importlib
import importlib.util
import logging
import os
import sys
import threading
from typing import Any, TypeGuard

import torch

from . import plan

CACHE_ENV_VAR = "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"

_LOG = logging.getLogger(__name__)
_cache_lock = threading.Lock()
_cache_state: bool | None = None


def is_tpu_device_name(device: str) -> bool:
    """Reports whether device explicitly targets a 'tpu' or 'tpu:N' specifier."""
    prefix = device.strip().lower().split(":", 1)[0]
    return prefix == "tpu"


def is_torch_tpu_available() -> bool:
    """Reports whether torch_tpu is importable without initializing TPU hardware."""
    if "torch_tpu" in sys.modules:
        return sys.modules.get("torch_tpu") is not None
    return importlib.util.find_spec("torch_tpu") is not None


def should_use_torch_tpu(device: str) -> bool:
    """Reports whether device should resolve through TorchTPU rather than PyTorch/XLA."""
    return is_tpu_device_name(device) and is_torch_tpu_available()


def parse_tpu_device_index(device_str: str) -> int | None:
    """Parses and validates the optional numeric index of a tpu device specifier."""
    spec = device_str.strip()
    if ":" not in spec:
        return None
    _, idx_str = spec.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as exc:
        raise ValueError(f"invalid device {device_str!r}: invalid index {idx_str!r}") from exc
    if idx < 0:
        raise ValueError(f"invalid device {device_str!r}: device index must be non-negative")
    return idx


def format_tpu_device_name(device_str: str) -> str:
    """Normalizes a TPU device specifier to 'tpu:N' without initializing TPU hardware."""
    spec = device_str.strip()
    if not spec:
        return "tpu:0"
    idx = parse_tpu_device_index(spec)
    return f"tpu:{0 if idx is None else idx}"


def _import_torch_tpu() -> Any:
    """Lazily imports the optional torch_tpu package."""
    try:
        return importlib.import_module("torch_tpu")
    except ImportError as exc:
        raise RuntimeError(
            "TorchTPU device requested but torch_tpu is not installed"
        ) from exc


def _tpu_device_count() -> int:
    """Returns the number of visible TorchTPU devices using torch.accelerator."""
    accel = torch.accelerator.current_accelerator()
    if accel is None or accel.type != "tpu":
        return 0
    return int(torch.accelerator.device_count())


def _resolve_tpu_device(index: int | None) -> torch.device:
    _import_torch_tpu()
    resolved_idx = 0 if index is None else index
    count = _tpu_device_count()
    if count <= 0:
        raise RuntimeError("TorchTPU device unavailable: no TPU accelerator detected")
    if resolved_idx >= count:
        raise ValueError(
            f"TorchTPU device index {resolved_idx} out of range (available: {count})"
        )
    try:
        return torch.device("tpu", resolved_idx)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"TorchTPU device unavailable: {exc}") from exc


def resolve_device(device_str: str) -> torch.device:
    """Resolves a tpu or tpu:N device specifier into a concrete TorchTPU device."""
    spec = device_str.strip()
    if not is_tpu_device_name(spec):
        return torch.device(spec or "cpu")
    return _resolve_tpu_device(parse_tpu_device_index(spec))


def try_default_tpu_device() -> torch.device | None:
    """Returns tpu:0 when torch_tpu is installed and TPU hardware is usable."""
    try:
        return _resolve_tpu_device(None)
    except (RuntimeError, OSError, ValueError):
        return None


def sync(device: torch.device | None = None) -> None:
    """Waits for queued TorchTPU execution on device to complete."""
    _import_torch_tpu()
    if device is None:
        torch.accelerator.synchronize()
    else:
        torch.accelerator.synchronize(device)


def initialize_cache(path: str) -> bool:
    """Configures TorchTPU's Tier-3 persistent compilation cache once per process.

    Creates path on demand and sets TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT when
    that environment variable is unset. Preserves explicit environment
    overrides, and logs a warning while returning False if path is unwritable
    so execution continues without a persistent cache.

    TorchTPU documentation recommends setting TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT
    before importing torch or torch_tpu. Because worker processes import torch
    before opening a TPU session, this helper configures the variable lazily
    before device resolution and compilation; set it in the process environment
    before startup if live TPU validation shows torch_tpu reads it at import time.
    """
    global _cache_state
    if not path:
        return False
    with _cache_lock:
        if _cache_state is not None:
            return _cache_state
        if plan.env_text(CACHE_ENV_VAR, "")[0]:
            _cache_state = False
            return False
        abs_path = os.path.abspath(path)
        try:
            os.makedirs(abs_path, exist_ok=True)
            if not os.path.isdir(abs_path) or not os.access(abs_path, os.W_OK):
                raise PermissionError(f"directory {abs_path!r} is not writable")
        except OSError as exc:
            _LOG.warning(
                "TorchTPU persistent cache directory is not writable; "
                "continuing without persistent cache path=%s error=%s",
                abs_path,
                exc,
            )
            _cache_state = False
            return False
        plan.set_env_if_unset(CACHE_ENV_VAR, abs_path)
        _cache_state = True
        return True


def compile_module(module: torch.nn.Module) -> Callable[..., Any]:
    """Compiles module for TPU execution using TorchTPU's 'tpu' torch.compile backend."""
    _import_torch_tpu()
    return torch.compile(module, backend="tpu")


def _prepare_nansum_input(tensor: torch.Tensor) -> torch.Tensor:
    """Replaces NaN values with zero for floating-point inputs and rejects complex inputs."""
    if tensor.is_complex():
        raise RuntimeError("nansum does not support complex inputs")
    if tensor.is_floating_point():
        return torch.where(torch.isnan(tensor), torch.zeros_like(tensor), tensor)
    return tensor


def _validate_nansum_keepdim(keepdim: object) -> bool:
    """Validates that keepdim is strictly a bool before delegating to torch.sum."""
    if not isinstance(keepdim, bool):
        raise TypeError("keepdim must be a bool")
    return keepdim


def _is_dim_sequence(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _normalize_nansum_dims(dim: object) -> list[int] | None:
    """Validates and normalizes dim into an axis list, or None for full reduction."""
    if dim is None:
        return None
    if isinstance(dim, bool):
        raise TypeError("dim must be an int or sequence of ints, not bool")
    if isinstance(dim, int):
        return [dim]
    if not _is_dim_sequence(dim):
        raise TypeError("dim must be an int or sequence of ints")
    dims: list[int] = []
    for axis in dim:
        if not isinstance(axis, int) or isinstance(axis, bool):
            raise TypeError("dim must contain ints, not bool or non-int values")
        dims.append(axis)
    return dims or None


def tpu_nansum_default(
    self: torch.Tensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decomposes aten.nansum.default into TorchTPU-supported reduction ops."""
    keepdim_flag = _validate_nansum_keepdim(keepdim)
    src = _prepare_nansum_input(self)
    dims = _normalize_nansum_dims(dim)
    if dims is None:
        if not keepdim_flag:
            return torch.sum(src, dtype=dtype)
        dims = list(range(src.ndim))
    return torch.sum(src, dim=dims, keepdim=keepdim_flag, dtype=dtype)


def tpu_nansum_out(
    self: torch.Tensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Decomposes aten.nansum.out into TorchTPU-supported reduction ops."""
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a torch.Tensor")
    keepdim_flag = _validate_nansum_keepdim(keepdim)
    src = _prepare_nansum_input(self)
    dims = _normalize_nansum_dims(dim)
    if dims is None:
        dims = list(range(src.ndim))
    return torch.sum(src, dim=dims, keepdim=keepdim_flag, dtype=dtype, out=out)


def tpu_nansum(
    self: torch.Tensor,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decomposes aten.nansum into TorchTPU-supported reduction ops."""
    if out is not None:
        return tpu_nansum_out(self, dim=dim, keepdim=keepdim, dtype=dtype, out=out)
    return tpu_nansum_default(self, dim=dim, keepdim=keepdim, dtype=dtype)


_FALLBACK_OPS: dict[str, Callable[..., object]] = {
    "aten.nansum": tpu_nansum,
    "aten.nansum.default": tpu_nansum_default,
    "aten.nansum.out": tpu_nansum_out,
}
_FALLBACK_OP_NAMES: dict[Callable[..., object], str] = {
    fn: name for name, fn in _FALLBACK_OPS.items()
}


def fallback_op(op_name: str) -> Callable[..., object] | None:
    """Returns the TPU decomposition callable for op_name, or None for native dispatch."""
    return _FALLBACK_OPS.get(op_name)


def fallback_op_name(op_fn: Callable[..., object]) -> str | None:
    """Returns the canonical ATen operator name for a TPU fallback callable, or None."""
    return _FALLBACK_OP_NAMES.get(op_fn)
