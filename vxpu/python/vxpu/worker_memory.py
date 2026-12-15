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

"""Tiered device, host RAM, and local scratch disk memory manager for TensorWorker."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Generator, Sequence
import contextlib
import ctypes
from dataclasses import dataclass
import enum
import math
from pathlib import Path
import shutil
import tempfile
import threading

import torch

HandleKey = tuple[str, int]
StorageKey = tuple[torch.device, int]


class Tier(enum.Enum):
    """Storage tier where a tensor handle currently resides."""

    DEVICE = "device"
    HOST = "host"
    DISK = "disk"


@dataclass(frozen=True)
class SwapConfig:
    """Budget and scratch-disk settings for tiered tensor swapping."""

    device_budget_bytes: int | None = None
    host_budget_bytes: int | None = None
    spill_dir: str | None = None
    idle_spill_s: float = 0.0

    def __post_init__(self) -> None:
        if self.device_budget_bytes is not None and self.device_budget_bytes < 0:
            raise ValueError(f"device_budget_bytes must be >= 0, got {self.device_budget_bytes}")
        if self.host_budget_bytes is not None and self.host_budget_bytes < 0:
            raise ValueError(f"host_budget_bytes must be >= 0, got {self.host_budget_bytes}")
        if not math.isfinite(self.idle_spill_s) or self.idle_spill_s < 0.0:
            raise ValueError(f"idle_spill_s must be finite and >= 0, got {self.idle_spill_s}")


@dataclass(frozen=True)
class MemoryStats:
    """Snapshot of resident bytes, handle counts, and swap activity across tiers."""

    device_bytes: int
    host_bytes: int
    disk_bytes: int
    device_handles: int
    host_handles: int
    disk_handles: int
    evictions_to_host: int
    evictions_to_disk: int
    faults_from_host: int
    faults_from_disk: int


@dataclass(frozen=True)
class ResidentTensor:
    """A resident device tensor paired with its read-only flag."""

    tensor: torch.Tensor
    read_only: bool = False


@dataclass
class _HandleEntry:
    key: HandleKey
    device: torch.device
    shape: tuple[int, ...]
    dtype: torch.dtype
    nbytes: int
    tier: Tier
    tensor: torch.Tensor | None
    storage_key: StorageKey | None = None
    spill_path: Path | None = None
    pin_count: int = 0
    read_only: bool = False


def _is_swappable_device(device: torch.device) -> bool:
    return device.type in ("cuda", "cpu")


def _storage_key(tensor: torch.Tensor) -> StorageKey | None:
    if not _is_swappable_device(tensor.device) or tensor.numel() == 0:
        return None
    storage = tensor.untyped_storage()
    ptr = storage.data_ptr() if storage.nbytes() > 0 else 0
    return (tensor.device, ptr) if ptr != 0 else None


def _unlink_quietly(path: Path | None) -> None:
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _write_tensor_file(tensor: torch.Tensor, path: Path) -> None:
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
    try:
        with path.open("wb") as f:
            if nbytes > 0:
                f.write((ctypes.c_char * nbytes).from_address(cpu_tensor.data_ptr()))
    except BaseException:
        _unlink_quietly(path)
        raise


def _read_tensor_file(
    path: Path, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int
) -> torch.Tensor:
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")
    buf = bytearray(nbytes)
    with path.open("rb") as f:
        nread = f.readinto(buf)
    if nread != nbytes:
        raise RuntimeError(
            f"short read from spill file {path}: expected {nbytes} bytes, got {nread}"
        )
    return torch.frombuffer(buf, dtype=dtype).reshape(shape)


def _flush_cuda_cache(evicted_cuda: bool) -> None:
    if evicted_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()


class TensorMemoryManager:
    """Tracks tensor residency across device, host RAM, and local scratch disk."""

    def __init__(self, config: SwapConfig | None = None) -> None:
        self._config: SwapConfig = config if config is not None else SwapConfig()
        self._lock = threading.Lock()
        self._entries: OrderedDict[HandleKey, _HandleEntry] = OrderedDict()
        self._device_bytes = self._host_bytes = self._disk_bytes = 0
        self._evictions_to_host = self._evictions_to_disk = 0
        self._faults_from_host = self._faults_from_disk = 0
        # Maps each live swappable device storage to (handle_refcount, tracked_nbytes).
        self._device_storage_refs: dict[StorageKey, tuple[int, int]] = {}
        self._spill_root: Path | None = (
            Path(self._config.spill_dir) if self._config.spill_dir else None
        )
        self._owns_spill_dir = False
        self._next_spill_seq = 1

    @property
    def config(self) -> SwapConfig:
        return self._config

    def stats(self) -> MemoryStats:
        with self._lock:
            tiers = [entry.tier for entry in self._entries.values()]
            return MemoryStats(
                device_bytes=self._device_bytes,
                host_bytes=self._host_bytes,
                disk_bytes=self._disk_bytes,
                device_handles=tiers.count(Tier.DEVICE),
                host_handles=tiers.count(Tier.HOST),
                disk_handles=tiers.count(Tier.DISK),
                evictions_to_host=self._evictions_to_host,
                evictions_to_disk=self._evictions_to_disk,
                faults_from_host=self._faults_from_host,
                faults_from_disk=self._faults_from_disk,
            )

    def handle_tier(self, session_id: str, handle: int) -> Tier | None:
        with self._lock:
            entry = self._entries.get((session_id, int(handle)))
            return entry.tier if entry is not None else None

    def session_handles(self, session_id: str) -> list[int]:
        with self._lock:
            return sorted(key[1] for key in self._entries if key[0] == session_id)

    def prepare_device_allocation(self, nbytes: int) -> None:
        """Evicts cold handles so a new device allocation of nbytes fits within budget."""
        if nbytes <= 0 or self._config.device_budget_bytes is None:
            return
        with self._lock:
            evicted_cuda = self._evict_device_for_locked(nbytes)
        _flush_cuda_cache(evicted_cuda)

    def store(
        self,
        session_id: str,
        handle: int,
        tensor: torch.Tensor,
        *,
        enforce_budget: bool = True,
        read_only: bool = False,
    ) -> None:
        """Registers a new device tensor handle and enforces budgets if requested."""
        evicted_cuda = False
        with self._lock:
            nbytes = tensor.numel() * tensor.element_size()
            skey = _storage_key(tensor)
            key: HandleKey = (session_id, handle)
            self._entries[key] = _HandleEntry(
                key=key,
                device=tensor.device,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                nbytes=nbytes,
                tier=Tier.DEVICE,
                tensor=tensor,
                storage_key=skey,
                read_only=read_only,
            )
            self._entries.move_to_end(key)
            self._acquire_device_bytes_locked(skey, nbytes)
            if enforce_budget:
                evicted_cuda = self._evict_device_for_locked(0)
        _flush_cuda_cache(evicted_cuda)

    @contextlib.contextmanager
    def pin_and_fault(
        self,
        session_id: str,
        handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
    ) -> Generator[None]:
        """Pins handles, faults any swapped inputs into device memory, and unpins on exit."""
        pinned_keys: list[HandleKey] = [
            (session_id, h) for h in dict.fromkeys(int(h) for h in handles)
        ]
        if pinned_keys:
            evicted_cuda = False
            try:
                with self._lock:
                    entries = [self._require_entry_locked(key) for key in pinned_keys]
                    for entry in entries:
                        entry.pin_count += 1
                    try:
                        for entry in entries:
                            if entry.tier == Tier.DEVICE:
                                self._entries.move_to_end(entry.key)
                            else:
                                evicted_cuda = self._fault_to_device_locked(entry) or evicted_cuda
                    except BaseException:
                        for entry in entries:
                            entry.pin_count = max(0, entry.pin_count - 1)
                        raise
            finally:
                _flush_cuda_cache(evicted_cuda)
        try:
            yield
        finally:
            evicted_cuda = False
            try:
                with self._lock:
                    for key in pinned_keys:
                        entry = self._entries.get(key)
                        if entry is not None:
                            entry.pin_count = max(0, entry.pin_count - 1)
                            self._refresh_device_entry_locked(entry)
                    if enforce_on_exit:
                        evicted_cuda = self._evict_device_for_locked(0)
            finally:
                _flush_cuda_cache(evicted_cuda)

    def get_resident_entry(self, session_id: str, handle: int) -> ResidentTensor:
        """Returns a handle's device tensor and read-only flag, faulting it in if swapped out."""
        key: HandleKey = (session_id, int(handle))
        evicted_cuda = False
        try:
            with self._lock:
                entry = self._require_entry_locked(key)
                if entry.tier != Tier.DEVICE:
                    evicted_cuda = self._fault_to_device_locked(entry)
                else:
                    self._entries.move_to_end(key)
                assert entry.tensor is not None
                resident = ResidentTensor(tensor=entry.tensor, read_only=entry.read_only)
        finally:
            _flush_cuda_cache(evicted_cuda)
        return resident

    def get_resident(self, session_id: str, handle: int) -> torch.Tensor:
        """Returns a handle's device tensor, faulting it in if it is currently swapped out."""
        return self.get_resident_entry(session_id, handle).tensor

    def enforce_budgets(self) -> None:
        """Evicts cold unpinned handles until device and host tiers fit within budgets."""
        with self._lock:
            evicted_cuda = self._evict_device_for_locked(0)
            self._evict_host_for_locked(0)
        _flush_cuda_cache(evicted_cuda)

    def spill_session(self, session_id: str, *, to_disk: bool = False) -> int:
        """Evicts all unpinned cold handles in session_id from device to host or disk."""
        evicted_cuda = False
        spilled = 0
        try:
            with self._lock:
                session_entries = [e for k, e in self._entries.items() if k[0] == session_id]
                for entry in session_entries:
                    if entry.pin_count > 0:
                        continue
                    if entry.tier == Tier.DEVICE:
                        if not _is_swappable_device(entry.device) or self._is_aliased_locked(entry):
                            continue
                        dev_type = entry.device.type
                        self._evict_from_device_locked(entry, to_disk=to_disk)
                        evicted_cuda = evicted_cuda or dev_type == "cuda"
                        spilled += 1
                    elif to_disk and entry.tier == Tier.HOST:
                        self._evict_to_disk_locked(entry)
                        spilled += 1
        finally:
            _flush_cuda_cache(evicted_cuda)
        return spilled

    def free_handles(self, session_id: str, handles: Sequence[int]) -> int:
        """Removes the specified handles across all tiers and deletes their spill files."""
        with self._lock:
            return sum(1 for h in handles if self._remove_entry_locked((session_id, int(h))))

    def free_session(self, session_id: str) -> int:
        """Removes all handles belonging to session_id across all tiers and deletes spill files."""
        with self._lock:
            keys = [key for key in self._entries if key[0] == session_id]
            return sum(1 for key in keys if self._remove_entry_locked(key))

    def close(self) -> None:
        """Releases all tracked handles across every tier and cleans up owned spill directories."""
        with self._lock:
            for key in list(self._entries):
                self._remove_entry_locked(key)
            if self._owns_spill_dir and self._spill_root is not None:
                shutil.rmtree(self._spill_root, ignore_errors=True)
                self._spill_root = None
                self._owns_spill_dir = False

    def _require_entry_locked(self, key: HandleKey) -> _HandleEntry:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"tensor handle {key[1]} not found in session {key[0]!r}")
        return entry

    def _acquire_device_bytes_locked(self, skey: StorageKey | None, nbytes: int) -> None:
        if skey is None:
            self._device_bytes += nbytes
            return
        cur = self._device_storage_refs.get(skey)
        if cur is None:
            self._device_storage_refs[skey] = (1, nbytes)
            self._device_bytes += nbytes
        else:
            self._device_storage_refs[skey] = (cur[0] + 1, cur[1])

    def _release_device_bytes_locked(self, skey: StorageKey | None, nbytes: int) -> None:
        if skey is None:
            self._device_bytes -= nbytes
            return
        cur = self._device_storage_refs.get(skey)
        if cur is None:
            return
        if cur[0] <= 1:
            self._device_storage_refs.pop(skey)
            self._device_bytes -= cur[1]
        else:
            self._device_storage_refs[skey] = (cur[0] - 1, cur[1])

    def _is_aliased_locked(self, entry: _HandleEntry) -> bool:
        if entry.storage_key is None:
            return False
        cur = self._device_storage_refs.get(entry.storage_key)
        return cur is not None and cur[0] > 1

    def _refresh_device_entry_locked(self, entry: _HandleEntry) -> None:
        if entry.tier != Tier.DEVICE or entry.tensor is None:
            return
        tensor = entry.tensor
        new_nbytes = tensor.numel() * tensor.element_size()
        new_skey = _storage_key(tensor)
        if new_skey != entry.storage_key:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            self._acquire_device_bytes_locked(new_skey, new_nbytes)
            entry.storage_key = new_skey
            entry.nbytes = new_nbytes
        elif new_nbytes != entry.nbytes:
            if entry.storage_key is None:
                self._device_bytes += new_nbytes - entry.nbytes
            else:
                cur = self._device_storage_refs.get(entry.storage_key)
                if cur is not None and cur[0] == 1:
                    self._device_bytes += new_nbytes - cur[1]
                    self._device_storage_refs[entry.storage_key] = (1, new_nbytes)
            entry.nbytes = new_nbytes
        entry.shape = tuple(tensor.shape)
        entry.dtype = tensor.dtype

    def _remove_entry_locked(self, key: HandleKey) -> bool:
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
        elif entry.tier == Tier.HOST:
            self._host_bytes -= entry.nbytes
        else:
            self._disk_bytes -= entry.nbytes
            _unlink_quietly(entry.spill_path)
            entry.spill_path = None
        entry.tensor = None
        return True

    def _ensure_spill_root_locked(self) -> Path:
        if self._spill_root is None:
            self._spill_root = Path(tempfile.mkdtemp(prefix="vxpu-worker-swap-"))
            self._owns_spill_dir = True
        else:
            self._spill_root.mkdir(parents=True, exist_ok=True)
        return self._spill_root

    def _evict_device_for_locked(self, needed_bytes: int) -> bool:
        budget = self._config.device_budget_bytes
        if budget is None or self._device_bytes + needed_bytes <= budget:
            return False
        evicted_cuda = False
        for entry in list(self._entries.values()):
            if self._device_bytes + needed_bytes <= budget:
                break
            if (
                entry.tier != Tier.DEVICE
                or entry.pin_count > 0
                or entry.nbytes == 0
                or not _is_swappable_device(entry.device)
                or self._is_aliased_locked(entry)
            ):
                continue
            dev_type = entry.device.type
            self._evict_from_device_locked(entry)
            evicted_cuda = evicted_cuda or dev_type == "cuda"
        return evicted_cuda

    def _evict_host_for_locked(self, needed_bytes: int) -> None:
        budget = self._config.host_budget_bytes
        if budget is None or self._host_bytes + needed_bytes <= budget:
            return
        for entry in list(self._entries.values()):
            if self._host_bytes + needed_bytes <= budget:
                break
            if entry.tier != Tier.HOST or entry.pin_count > 0 or entry.nbytes == 0:
                continue
            self._evict_to_disk_locked(entry)

    def _evict_from_device_locked(self, entry: _HandleEntry, *, to_disk: bool = False) -> None:
        assert entry.tier == Tier.DEVICE and entry.tensor is not None
        host_budget = self._config.host_budget_bytes
        if to_disk or (host_budget is not None and entry.nbytes > host_budget):
            self._evict_to_disk_locked(entry)
            return
        self._evict_host_for_locked(entry.nbytes)
        src = entry.tensor.detach()
        host_tensor = src.contiguous() if entry.device.type == "cpu" else src.to("cpu").contiguous()
        self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
        entry.storage_key = None
        entry.tensor = host_tensor
        entry.tier = Tier.HOST
        self._entries.move_to_end(entry.key)
        self._host_bytes += entry.nbytes
        self._evictions_to_host += 1

    def _evict_to_disk_locked(self, entry: _HandleEntry) -> None:
        assert entry.tier in (Tier.DEVICE, Tier.HOST) and entry.tensor is not None
        spill_path = self._ensure_spill_root_locked() / f"swap_{self._next_spill_seq}.bin"
        self._next_spill_seq += 1
        _write_tensor_file(entry.tensor, spill_path)
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            entry.storage_key = None
        else:
            self._host_bytes -= entry.nbytes
        entry.tensor = None
        entry.spill_path = spill_path
        entry.tier = Tier.DISK
        self._disk_bytes += entry.nbytes
        self._evictions_to_disk += 1

    def _fault_to_device_locked(self, entry: _HandleEntry) -> bool:
        evicted_cuda = self._evict_device_for_locked(entry.nbytes)
        if entry.tier == Tier.DISK:
            assert entry.spill_path is not None
            spill_path = entry.spill_path
            src = _read_tensor_file(spill_path, entry.shape, entry.dtype, entry.nbytes)
            dev_tensor = src if entry.device.type == "cpu" else src.to(device=entry.device)
            _unlink_quietly(spill_path)
            entry.spill_path = None
            self._disk_bytes -= entry.nbytes
            self._faults_from_disk += 1
        else:
            assert entry.tier == Tier.HOST and entry.tensor is not None
            src = entry.tensor
            dev_tensor = src if entry.device.type == "cpu" else src.to(device=entry.device)
            self._host_bytes -= entry.nbytes
            self._faults_from_host += 1
        skey = _storage_key(dev_tensor)
        entry.tensor = dev_tensor
        entry.storage_key = skey
        entry.tier = Tier.DEVICE
        self._entries.move_to_end(entry.key)
        self._acquire_device_bytes_locked(skey, entry.nbytes)
        return evicted_cuda
