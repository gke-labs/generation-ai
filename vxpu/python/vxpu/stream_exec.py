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

"""Loader for the C++ TensorStream batch executor extension.

load() builds vxpu/csrc/stream_exec.cpp into TORCH_EXTENSIONS_DIR on first use
and caches the loaded module. The executor Dockerfile pre-builds this extension
at image build time so pods never invoke a compiler at runtime. Callers fall
back cleanly to the Python execution path when the extension is unavailable or
disabled via VXPU_STREAM_EXEC_CPP=off.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch

STATUS_OK: int = 0
STATUS_FALLBACK: int = 1
STATUS_ERROR: int = 2

SOURCES: list[str] = [
    os.path.join(os.path.dirname(__file__), "csrc", "stream_exec.cpp"),
]

HandleSeedEntry = tuple[int, torch.Tensor, bool, list[int]]
PendingCreateEntry = tuple[int, torch.Tensor, bool, list[int]]


class ExecResult(Protocol):
    """Structured result returned by C++ TensorStream batch execution."""

    @property
    def status(self) -> int: ...

    @property
    def grpc_code(self) -> int: ...

    @property
    def message(self) -> str: ...

    @property
    def ops_executed(self) -> int: ...


class StreamOpTable(Protocol):
    """Per-stream cache mapping interned op IDs to compiled ATen handles."""

    def intern(self, op_id: int, op_name: str) -> None: ...

    def clear(self) -> None: ...


class SessionHandleTable(Protocol):
    """Per-session C++ tensor handle table with lazy delta sync to Python."""

    def reset_from_python(
        self,
        entries: list[HandleSeedEntry],
        protected_handles: list[int],
    ) -> None: ...

    def put_from_python(
        self,
        handle: int,
        tensor: torch.Tensor,
        read_only: bool,
        shared_ids: list[int],
    ) -> None: ...

    def erase_from_python(self, handles: list[int]) -> None: ...

    def set_protected_handles(self, handles: list[int]) -> None: ...

    def clear(self) -> None: ...

    def has_pending_changes(self) -> bool: ...

    def pending_free_count(self) -> int: ...

    def pending_free_bytes(self) -> int: ...

    def take_pending_changes(
        self,
    ) -> tuple[list[int], list[PendingCreateEntry]]: ...

    def size(self) -> int: ...


class StreamExecModule(Protocol):
    """Native C++ extension module for TensorStream op batch execution."""

    STATUS_OK: int
    STATUS_FALLBACK: int
    STATUS_ERROR: int

    def init_enums(
        self,
        dtypes: dict[str, torch.dtype],
        layouts: dict[str, torch.layout],
        memory_formats: dict[str, torch.memory_format],
    ) -> None: ...

    def resolve_device_arg(
        self,
        spec: str,
        session_device: str,
        cuda_available: bool,
        cuda_device_count: int,
        cuda_current_device: int = 0,
    ) -> str | None: ...

    def StreamOpTable(self) -> StreamOpTable: ...

    def SessionHandleTable(self, device_str: str) -> SessionHandleTable: ...

    def execute_stream_frame(
        self,
        sess: SessionHandleTable,
        op_table: StreamOpTable,
        raw_frame: bytes,
        flush_cb: Callable[[], object] | None = None,
        oom_reclaim_cb: Callable[[], object] | None = None,
        flush_free_count: int = 0,
        flush_free_bytes: int = 0,
    ) -> ExecResult: ...


_lock = threading.Lock()
_module: StreamExecModule | None = None
_error: str | None = None
_enabled: bool = True


def _collect_torch_enums() -> tuple[
    dict[str, torch.dtype],
    dict[str, torch.layout],
    dict[str, torch.memory_format],
]:
    dtypes = {
        name: val for name, val in vars(torch).items() if isinstance(val, torch.dtype)
    }
    layouts = {
        name: val for name, val in vars(torch).items() if isinstance(val, torch.layout)
    }
    memory_formats = {
        name: val
        for name, val in vars(torch).items()
        if isinstance(val, torch.memory_format)
    }
    return dtypes, layouts, memory_formats


def set_enabled(on: bool) -> None:
    """Enables or disables the C++ TensorStream fast path at runtime."""
    global _enabled
    _enabled = bool(on)


def load() -> StreamExecModule | None:
    """Returns the compiled C++ extension module, or None when unavailable or disabled."""
    global _module, _error
    if not _enabled:
        return None
    if _module is not None or _error is not None:
        return _module
    with _lock:
        if _module is not None or _error is not None:
            return _module
        from .plan import env_flag

        if not env_flag("VXPU_STREAM_EXEC_CPP", True)[0]:
            _error = "disabled by VXPU_STREAM_EXEC_CPP"
            return None
        try:
            import torch.utils.cpp_extension as cpp_extension

            cpp_ext: Any = cpp_extension
            loaded: StreamExecModule = cpp_ext.load(
                name="vxpu_stream_exec",
                sources=SOURCES,
                extra_cflags=["-O3"],
                verbose=False,
            )
            dtypes, layouts, memory_formats = _collect_torch_enums()
            loaded.init_enums(dtypes, layouts, memory_formats)
            _module = loaded
        except Exception as e:  # noqa: BLE001
            _error = f"{type(e).__name__}: {e}"
            return None
        return _module


def available() -> bool:
    """Reports whether the C++ TensorStream executor built and loaded cleanly."""
    return load() is not None


def why_not() -> str | None:
    """Returns the load error message when available() is False."""
    load()
    return _error


def seed_entries(
    raw_entries: Sequence[tuple[int, torch.Tensor, bool, tuple[int, ...]]],
) -> list[HandleSeedEntry]:
    """Converts exported resident handle tuples into C++ seed entries."""
    return [
        (handle, tensor, read_only, list(shared_ids))
        for handle, tensor, read_only, shared_ids in raw_entries
    ]
