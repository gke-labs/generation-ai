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

"""Lazy PyTorch/XLA runtime helpers for compiled Cloud TPU model serving.

All ``torch_xla`` imports happen on demand inside helper calls so CPU and CUDA
hosts incur zero XLA dependencies at module import or runtime.
"""

from collections.abc import Callable
import importlib
from typing import Any, Protocol, cast

import torch


class _TorchXLA(Protocol):
    """Minimal protocol for the optional torch_xla module."""

    def device(self, index: int | None = None) -> torch.device: ...

    def sync(self, wait: bool = False) -> None: ...


def is_xla_device_name(device: str) -> bool:
    """Reports whether device targets an XLA or Cloud TPU backend."""
    prefix = device.strip().lower().split(":", 1)[0]
    return prefix in ("xla", "tpu")


def normalize_device_type(device: str) -> str:
    """Maps a device string to its canonical kernel catalog device target."""
    prefix = device.strip().lower().split(":", 1)[0]
    if not prefix:
        return "cpu"
    if prefix == "xla":
        return "tpu"
    return prefix


def _import_torch_xla() -> _TorchXLA:
    """Lazily imports torch_xla, raising RuntimeError when it is unavailable."""
    try:
        mod = importlib.import_module("torch_xla")
    except ImportError as exc:
        raise RuntimeError(
            "XLA/TPU device requested but torch_xla is not installed"
        ) from exc
    return cast(_TorchXLA, mod)


def _parse_xla_index(device_str: str) -> int | None:
    if ":" not in device_str:
        return None
    _, idx_str = device_str.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as exc:
        raise ValueError(f"invalid device {device_str!r}: invalid index {idx_str!r}") from exc
    if idx < 0:
        raise ValueError(f"invalid device {device_str!r}: device index must be non-negative")
    return idx


def _resolve_xla_device(index: int | None) -> torch.device:
    xla = _import_torch_xla()
    try:
        return xla.device() if index is None else xla.device(index)
    except (IndexError, ValueError) as exc:
        raise ValueError(f"XLA device index {index} out of range: {exc}") from exc
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(f"XLA/TPU device unavailable: {exc}") from exc


def resolve_device(device_str: str) -> torch.device:
    """Resolves a tpu/xla device specifier into a concrete PyTorch/XLA device."""
    spec = device_str.strip()
    if not is_xla_device_name(spec):
        return torch.device(spec or "cpu")
    return _resolve_xla_device(_parse_xla_index(spec))


def try_default_xla_device() -> torch.device | None:
    """Returns the default XLA device when torch_xla is installed and usable."""
    try:
        return _resolve_xla_device(None)
    except (RuntimeError, OSError, ValueError):
        return None


def sync(*, wait: bool = True) -> None:
    """Triggers a PyTorch/XLA step barrier to materialize queued TPU ops."""
    xla = _import_torch_xla()
    xla.sync(wait=wait)


def compile_module(module: torch.nn.Module) -> Callable[..., Any]:
    """Compiles module for TPU execution using PyTorch's openxla backend."""
    _import_torch_xla()
    return torch.compile(module, backend="openxla")
