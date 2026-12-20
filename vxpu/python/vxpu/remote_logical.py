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

# pyright: strict

"""Opt-in PrivateUse1 logical device registration for hardware-agnostic vxpu.remote sessions."""

from __future__ import annotations

from collections.abc import Callable, Generator
import contextlib
import threading
import types
from typing import Any, Protocol

import torch
from torch.utils import backend_registration

LOGICAL_DEVICE_TYPE = "vxpu"

_lock = threading.Lock()
_registered = False
_active_sessions: list[_LogicalSession] = []


class _LogicalSession(Protocol):
    @property
    def closed(self) -> bool: ...
    def sync(self, wait: bool = True) -> None: ...
    def flush_frees(self) -> int: ...


def _current_session() -> _LogicalSession | None:
    with _lock:
        return next((s for s in reversed(_active_sessions) if not s.closed), None)


def _validate_device(device: object) -> None:
    if device is None:
        return
    if isinstance(device, int) and not isinstance(device, bool):
        if device != 0:
            raise ValueError(f"remote VXPU device index {device} out of range (available: 1)")
        return
    dev = torch.device(device) if isinstance(device, str) else device
    if not isinstance(dev, torch.device) or dev.type != LOGICAL_DEVICE_TYPE:
        raise ValueError(f"expected {LOGICAL_DEVICE_TYPE!r} device, got {device!r}")
    if dev.index not in (None, 0):
        raise ValueError(f"remote VXPU device index {dev.index} out of range (available: 1)")


def parse_logical_request(device: str, logical: bool) -> tuple[str, bool]:
    """Resolves enable(device=..., logical=...) into (worker_device, logical_mode)."""
    if device == LOGICAL_DEVICE_TYPE or device.startswith(f"{LOGICAL_DEVICE_TYPE}:"):
        suffix = device[len(LOGICAL_DEVICE_TYPE) + 1 :] if ":" in device else ""
        if suffix and suffix != "0":
            raise ValueError(f"remote VXPU device index {suffix!r} out of range (available: 1)")
        return "", True
    return device, logical


class _LogicalDeviceModule(types.ModuleType):
    """Device module registered at torch.vxpu for the PrivateUse1 logical backend."""

    def __init__(self) -> None:
        super().__init__(f"torch.{LOGICAL_DEVICE_TYPE}")
        self._rng = torch.Generator()

    def is_available(self) -> bool:
        return _current_session() is not None

    def is_initialized(self) -> bool:
        return self.is_available()

    def device_count(self) -> int:
        return 1 if self.is_available() else 0

    def current_device(self) -> int:
        return 0

    def set_device(self, device: object) -> None:
        _validate_device(device)

    def synchronize(self, device: object = None) -> None:
        _validate_device(device)
        if (session := _current_session()) is not None:
            session.sync()

    def empty_cache(self) -> None:
        if (session := _current_session()) is not None:
            session.flush_frees()

    def manual_seed(self, seed: int) -> None:
        self._rng.manual_seed(int(seed))

    manual_seed_all = manual_seed

    def get_rng_state(self, device: object = LOGICAL_DEVICE_TYPE) -> torch.Tensor:
        _validate_device(device)
        return self._rng.get_state()

    def set_rng_state(self, new_state: torch.Tensor, device: object = LOGICAL_DEVICE_TYPE) -> None:
        _validate_device(device)
        self._rng.set_state(new_state)

    def get_amp_supported_dtype(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    def _is_in_bad_fork(self) -> bool:
        return False


def _register_python_privateuse1_hooks() -> None:
    acc: Any = getattr(torch._C, "_acc", None)  # pyright: ignore[reportPrivateUsage]
    if acc is None or not hasattr(acc, "PrivateUse1Hooks") or not hasattr(acc, "DeviceGuard"):
        return

    class _VxpuHooks(acc.PrivateUse1Hooks):
        def is_available(self) -> bool:
            return _current_session() is not None

        def has_primary_context(self, dev_id: int) -> bool:
            return dev_id == 0 and _current_session() is not None

        def is_built(self) -> bool:
            return True

    class _VxpuDeviceGuard(acc.DeviceGuard):
        def type_(self) -> Any:
            return getattr(torch._C, "_autograd").DeviceType.PrivateUse1  # pyright: ignore[reportPrivateUsage]

    acc.register_python_privateuseone_hook(_VxpuHooks())
    acc.register_python_privateuseone_device_guard(_VxpuDeviceGuard())


def ensure_registered() -> None:
    """Registers PyTorch's PrivateUse1 backend as 'vxpu' once per process."""
    global _registered
    with _lock:
        if _registered:
            return
        get_name: Callable[[], str] = getattr(torch._C, "_get_privateuse1_backend_name")  # pyright: ignore[reportPrivateUsage]
        current = get_name()
        if current not in ("privateuseone", LOGICAL_DEVICE_TYPE):
            raise RuntimeError(
                f"PrivateUse1 backend is already registered as {current!r}; cannot register {LOGICAL_DEVICE_TYPE!r}"
            )
        backend_registration.rename_privateuse1_backend(LOGICAL_DEVICE_TYPE)
        if getattr(torch, LOGICAL_DEVICE_TYPE, None) is None:
            register_mod: Callable[[str, types.ModuleType], None] = getattr(torch, "_register_device_module")
            register_mod(LOGICAL_DEVICE_TYPE, _LogicalDeviceModule())
        _register_python_privateuse1_hooks()
        if not hasattr(torch.Tensor, LOGICAL_DEVICE_TYPE):
            backend_registration.generate_methods_for_privateuse1_backend(
                for_tensor=True, for_module=True, for_packed_sequence=True, for_storage=False
            )
        _registered = True


def logical_device() -> torch.device:
    """Registers the PrivateUse1 'vxpu' backend and returns torch.device('vxpu', 0)."""
    ensure_registered()
    return torch.device(LOGICAL_DEVICE_TYPE, 0)


@contextlib.contextmanager
def logical_context(session: _LogicalSession) -> Generator[None, None, None]:
    """Marks session as the active logical 'vxpu' device for the context duration."""
    ensure_registered()
    with _lock:
        _active_sessions.append(session)
    try:
        yield
    finally:
        with _lock:
            with contextlib.suppress(ValueError):
                _active_sessions.remove(session)
