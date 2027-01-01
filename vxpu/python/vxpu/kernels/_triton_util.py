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

"""Shared Triton kernel wrapper utilities for CUDA kernel variants."""

from collections.abc import Callable, Generator
import contextlib
from contextlib import AbstractContextManager
import importlib
import threading
from typing import Any, Protocol

import torch

from ..plan import Applies

_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}
_SIDE_STREAM_LOCK = threading.Lock()


class _TritonPlan(Protocol):
    """Plan interface queried by Triton variant predicates."""

    def __getitem__(self, key: str) -> Any: ...


_triton: Any = None
try:
    _triton = importlib.import_module("triton")
except ImportError:
    _triton = None


def load_triton_kernel(package: str | None, name: str) -> Any:
    """Imports attribute ``name`` from ``<package>._triton_kernel`` when Triton is installed."""
    return load_triton_kernels(package, name)[0]


def load_triton_kernels(package: str | None, *names: str) -> tuple[Any, ...]:
    """Imports named kernels from ``<package>._triton_kernel`` when Triton is installed."""
    if _triton is None or not package:
        return (None,) * len(names)
    try:
        mod: Any = importlib.import_module(f"{package}._triton_kernel")
        return tuple(getattr(mod, name) for name in names)
    except ImportError:
        return (None,) * len(names)


def make_triton_applies(
    *kernels: Any,
    max_rows: int | None = None,
    max_head_dim: int | None = None,
) -> Applies:
    """Builds a variant applies predicate for one or more Triton CUDA kernels."""
    ready = _triton is not None and bool(kernels) and all(k is not None for k in kernels)

    def _applies(plan: _TritonPlan, rows: int = 0, head_dim: int = 0, **_: Any) -> bool:
        if max_rows is not None and rows > max_rows:
            return False
        if max_head_dim is not None and head_dim > max_head_dim:
            return False
        return bool(plan["triton"] and ready and torch.cuda.is_available())

    return _applies


def require_cuda_triton(tensor: torch.Tensor, *kernels: Any) -> None:
    """Verifies that all Triton kernels loaded and tensor resides on a CUDA device."""
    if not kernels or any(k is None for k in kernels):
        raise RuntimeError("Triton is not available")
    if not tensor.is_cuda:
        raise ValueError(f"gpu_triton requires CUDA tensors, got {tensor.device}")


def wrap_triton(kernel: Any, *, traced: bool) -> Any:
    """Wraps kernel with torch.library.wrap_triton when traced, or returns kernel directly.

    Keeping the function name ``wrap_triton`` allows PyTorch's
    ``get_inner_triton_kernels`` AST pass to discover wrapped global kernels.
    """
    if not traced:
        return kernel
    torch_wrap_triton: Any = getattr(torch.library, "wrap_triton")
    return torch_wrap_triton(kernel)


def launch_device_context(device: torch.device, *, traced: bool) -> AbstractContextManager[Any]:
    """Returns a CUDA device context when an eager launch targets a non-current device.

    Skips device switching while tracing and when device already matches the
    current CUDA device so CUDA graph capture does not issue device switches.
    """
    if traced or device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def register_triton_op(
    name: str,
    *,
    mutates_args: tuple[str, ...] = (),
) -> Callable[[Callable[..., Any]], Any]:
    """Registers a function with torch.library.triton_op when Triton is available."""
    def decorator(fn: Callable[..., Any]) -> Any:
        if _triton is None:
            return fn
        triton_op: Any = getattr(torch.library, "triton_op")
        return triton_op(name, mutates_args=mutates_args)(fn)

    return decorator


def next_pow2(n: int, minimum: int = 1) -> int:
    """Returns the smallest power of two >= max(n, minimum)."""
    target = n if n > minimum else minimum
    p = 1
    while p < target:
        p *= 2
    return p


def largest_pow2_divisor(n: int, cap: int) -> int:
    """Returns the largest power of two <= cap that divides n."""
    p = 1
    while p * 2 <= cap and n % (p * 2) == 0:
        p *= 2
    return p


def _cuda_device_index(device: torch.device) -> int | None:
    """Returns the CUDA device index for device, or None when not on CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return device.index if ":" in str(device) else int(torch.cuda.current_device())


def get_side_stream(device: torch.device) -> torch.cuda.Stream | None:
    """Returns the cached priority-0 CUDA side stream for device, creating it lazily."""
    idx = _cuda_device_index(device)
    if idx is None:
        return None
    stream = _SIDE_STREAMS.get(idx)
    if stream is not None:
        return stream
    with _SIDE_STREAM_LOCK:
        stream = _SIDE_STREAMS.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=idx, priority=0)
            _SIDE_STREAMS[idx] = stream
        return stream


@contextlib.contextmanager
def side_stream_context(
    device: torch.device,
    *,
    fork: bool = True,
) -> Generator[torch.cuda.Stream | None]:
    """Runs a block on device's cached CUDA side stream, forking from the current stream.

    When ``fork`` is True, records ``side.wait_stream(main)`` before entering
    ``torch.cuda.stream(side)``. Acts as a no-op yielding None on CPU or when
    CUDA is unavailable.
    """
    side = get_side_stream(device)
    if side is None:
        yield None
        return
    main = torch.cuda.current_stream(device)
    if fork and main != side:
        side.wait_stream(main)
    with torch.cuda.stream(side):
        yield side


def wait_side_stream(device: torch.device) -> None:
    """Records ``main.wait_stream(side)`` on CUDA when a side stream exists for device.

    Acts as a no-op on CPU, when CUDA is unavailable, or when no side stream has
    been created for device yet.
    """
    idx = _cuda_device_index(device)
    if idx is None:
        return
    side = _SIDE_STREAMS.get(idx)
    if side is None:
        return
    main = torch.cuda.current_stream(device)
    if main != side:
        main.wait_stream(side)
