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

"""Tiered device, host RAM, local disk, shared blob, and rematerialization memory manager."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Sequence
import contextlib
import ctypes
from dataclasses import dataclass, field
import enum
import io
import math
from pathlib import Path
import shutil
import tempfile
import threading

import torch

HandleKey = tuple[str, int]
StorageKey = tuple[torch.device, int]
SharedWeightKey = tuple[torch.device, str, int, tuple[int, ...], torch.dtype]


class Tier(enum.Enum):
    """Storage tier where a tensor handle currently resides."""

    DEVICE = "device"
    HOST = "host"
    DISK = "disk"
    BLOB = "blob"
    DROPPED = "dropped"


@dataclass(frozen=True)
class WeightSource:
    """Immutable content-addressed source for a staged safetensors weight tensor."""

    blob_sha256: str
    blob_path: str
    tensor_name: str
    data_offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class SwapConfig:
    """Budget, scratch-disk, and rematerialization settings for tiered tensor memory."""

    device_budget_bytes: int | None = None
    host_budget_bytes: int | None = None
    spill_dir: str | None = None
    idle_spill_s: float = 0.0
    host_swap_bandwidth_bps: float = 12e9
    disk_swap_bandwidth_bps: float = 2e9
    max_remat_depth: int = 4

    def __post_init__(self) -> None:
        if self.device_budget_bytes is not None and self.device_budget_bytes < 0:
            raise ValueError(f"device_budget_bytes must be >= 0, got {self.device_budget_bytes}")
        if self.host_budget_bytes is not None and self.host_budget_bytes < 0:
            raise ValueError(f"host_budget_bytes must be >= 0, got {self.host_budget_bytes}")
        if not math.isfinite(self.idle_spill_s) or self.idle_spill_s < 0.0:
            raise ValueError(f"idle_spill_s must be finite and >= 0, got {self.idle_spill_s}")
        for name, bw in (
            ("host_swap_bandwidth_bps", self.host_swap_bandwidth_bps),
            ("disk_swap_bandwidth_bps", self.disk_swap_bandwidth_bps),
        ):
            if not math.isfinite(bw) or bw <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {bw}")
        if self.max_remat_depth < 0:
            raise ValueError(f"max_remat_depth must be >= 0, got {self.max_remat_depth}")


@dataclass(frozen=True)
class MemoryStats:
    """Snapshot of resident bytes, handle counts, swap, blob, and rematerialization activity."""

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
    blob_bytes: int = 0
    blob_handles: int = 0
    clean_evictions: int = 0
    faults_from_blob: int = 0
    shared_device_weights: int = 0
    dropped_handles: int = 0
    evictions_by_drop: int = 0
    rematerializations: int = 0


@dataclass
class Lineage:
    """Producer recipe and measured compute cost for a derived tensor handle."""

    producer: str
    inputs: tuple[tuple[int, int], ...]
    recompute: Callable[[Sequence[torch.Tensor]], torch.Tensor]
    compute_s: float | None = None
    compute_timer: Callable[[], float] | None = None

    def measured_compute_s(self) -> float:
        """Returns the producer's measured duration in seconds, resolving a lazy timer once."""
        if self.compute_s is not None:
            return self.compute_s
        if self.compute_timer is not None:
            self.compute_s = max(0.0, float(self.compute_timer()))
            self.compute_timer = None
            return self.compute_s
        return 0.0


def _new_key_set() -> set[HandleKey]:
    return set()


@dataclass(frozen=True)
class ResidentTensor:
    """A resident device tensor paired with its read-only flag."""

    tensor: torch.Tensor
    read_only: bool = False


@dataclass(frozen=True)
class TierOccupancy:
    """Live tensor handle count and byte occupancy for one storage tier in a session."""

    tier: Tier
    handle_count: int
    bytes: int


@dataclass
class _SharedWeight:
    key: SharedWeightKey
    source: WeightSource
    device: torch.device
    nbytes: int
    tensor: torch.Tensor | None
    storage_key: StorageKey | None
    handles: set[HandleKey]
    pin_count: int = 0
    last_used: int = 0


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
    shared: _SharedWeight | None = None
    last_used: int = 0
    version: int = 0
    lineage: Lineage | None = None
    dependents: set[HandleKey] = field(default_factory=_new_key_set)


def _shared_weight_key(device: torch.device, source: WeightSource) -> SharedWeightKey:
    return (device, source.blob_sha256, source.data_offset, source.shape, source.dtype)


def _entry_tier(entry: _HandleEntry) -> Tier:
    if entry.shared is not None:
        return Tier.DEVICE if entry.shared.tensor is not None else Tier.BLOB
    return entry.tier


def is_swappable_device(device: torch.device) -> bool:
    """Reports whether tensors on device support tiered swapping and rematerialization."""
    return device.type in ("cuda", "cpu")


def storage_key(tensor: torch.Tensor) -> StorageKey | None:
    """Returns a stable device-storage identity for aliasing checks, or None if unavailable."""
    if not is_swappable_device(tensor.device) or tensor.numel() == 0:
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


def _read_exact_into(f: io.BufferedReader, buf: bytearray) -> None:
    mv = memoryview(buf)
    pos = 0
    total = len(buf)
    while pos < total:
        n = f.readinto(mv[pos:])
        if not n:
            raise RuntimeError(
                f"unexpected EOF while reading weight bytes ({pos}/{total})"
            )
        pos += n


def _load_weight_tensor(source: WeightSource, device: torch.device) -> torch.Tensor:
    if source.nbytes == 0:
        return torch.empty(source.shape, dtype=source.dtype, device=device)
    buf = bytearray(source.nbytes)
    with open(source.blob_path, "rb") as f:
        f.seek(source.data_offset)
        _read_exact_into(f, buf)
    cpu_tensor = torch.frombuffer(buf, dtype=source.dtype).reshape(source.shape)
    return cpu_tensor if device.type == "cpu" else cpu_tensor.to(device=device)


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
    """Tracks tensor residency across device, host RAM, local disk, staged blobs, and dropped lineage."""

    def __init__(self, config: SwapConfig | None = None) -> None:
        self._config: SwapConfig = config if config is not None else SwapConfig()
        self._lock = threading.Lock()
        self._entries: OrderedDict[HandleKey, _HandleEntry] = OrderedDict()
        self._shared_weights: OrderedDict[SharedWeightKey, _SharedWeight] = OrderedDict()
        self._spilled_sessions: set[str] = set()
        self._device_bytes = self._host_bytes = self._disk_bytes = 0
        self._evictions_to_host = self._evictions_to_disk = self._clean_evictions = 0
        self._evictions_by_drop = 0
        self._faults_from_host = self._faults_from_disk = self._faults_from_blob = 0
        self._rematerializations = 0
        self._lineage_entries = 0
        self._use_seq = 0
        # Maps each live swappable device storage to (refcount, tracked_nbytes).
        # Each resident _SharedWeight holds one ref regardless of how many session
        # handles point to it, so refcount > 1 detects external views aliasing it.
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
            tiers = [_entry_tier(entry) for entry in self._entries.values()]
            blob_bytes = 0
            shared_device_weights = 0
            for shared in self._shared_weights.values():
                if shared.tensor is not None:
                    shared_device_weights += 1
                else:
                    blob_bytes += shared.nbytes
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
                blob_bytes=blob_bytes,
                blob_handles=tiers.count(Tier.BLOB),
                clean_evictions=self._clean_evictions,
                faults_from_blob=self._faults_from_blob,
                shared_device_weights=shared_device_weights,
                dropped_handles=tiers.count(Tier.DROPPED),
                evictions_by_drop=self._evictions_by_drop,
                rematerializations=self._rematerializations,
            )

    def handle_tier(self, session_id: str, handle: int) -> Tier | None:
        with self._lock:
            entry = self._entries.get((session_id, int(handle)))
            return _entry_tier(entry) if entry is not None else None

    def handle_versions(self, session_id: str, handles: Sequence[int]) -> tuple[tuple[int, int], ...]:
        """Snapshots (handle, version) pairs for handles in session_id."""
        with self._lock:
            return tuple(
                (int(h), self._require_entry_locked((session_id, int(h))).version)
                for h in handles
            )

    def session_handles(self, session_id: str) -> list[int]:
        with self._lock:
            return sorted(key[1] for key in self._entries if key[0] == session_id)

    def session_occupancy(self, session_id: str) -> tuple[TierOccupancy, ...]:
        """Returns live tensor handle counts and bytes for every residency tier in session_id."""
        with self._lock:
            counts: dict[Tier, int] = {t: 0 for t in Tier}
            tier_bytes: dict[Tier, int] = {t: 0 for t in Tier}
            seen_device_storages: set[StorageKey] = set()
            seen_shared: set[SharedWeightKey] = set()
            for (sid, _), entry in self._entries.items():
                if sid != session_id:
                    continue
                tier = _entry_tier(entry)
                counts[tier] += 1
                if tier == Tier.DEVICE:
                    skey = entry.shared.storage_key if entry.shared is not None else entry.storage_key
                    nbytes = entry.shared.nbytes if entry.shared is not None else entry.nbytes
                    if skey is not None:
                        if skey not in seen_device_storages:
                            seen_device_storages.add(skey)
                            ref = self._device_storage_refs.get(skey)
                            tier_bytes[Tier.DEVICE] += ref[1] if ref is not None else nbytes
                    elif entry.shared is not None:
                        if entry.shared.key not in seen_shared:
                            seen_shared.add(entry.shared.key)
                            tier_bytes[Tier.DEVICE] += nbytes
                    else:
                        tier_bytes[Tier.DEVICE] += nbytes
                elif tier == Tier.BLOB:
                    assert entry.shared is not None
                    if entry.shared.key not in seen_shared:
                        seen_shared.add(entry.shared.key)
                        tier_bytes[Tier.BLOB] += entry.shared.nbytes
                elif tier in (Tier.HOST, Tier.DISK):
                    tier_bytes[tier] += entry.nbytes
            return tuple(
                TierOccupancy(tier=t, handle_count=counts[t], bytes=tier_bytes[t]) for t in Tier
            )

    def has_lineage(self) -> bool:
        """Returns whether any tracked handle currently carries rematerialization lineage."""
        return self._lineage_entries > 0

    def rebind_tensor(
        self,
        session_id: str,
        handle: int,
        tensor: torch.Tensor,
        *,
        allow_read_only: bool = False,
    ) -> None:
        """Repoints a handle to a live device tensor without copying bytes."""
        key: HandleKey = (session_id, int(handle))
        evicted_cuda = False
        try:
            with self._lock:
                self._spilled_sessions.discard(session_id)
                entry = self._require_entry_locked(key)
                if entry.shared is not None or (entry.read_only and not allow_read_only):
                    raise ValueError(f"cannot rebind read-only or shared tensor handle {handle}")
                evicted_cuda, materialized = self._protect_dependents_locked({key}, {key})
                self._clear_lineage_locked(entry)
                entry.version += 1
                if entry.tier == Tier.DEVICE:
                    self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
                elif entry.tier == Tier.HOST:
                    self._host_bytes -= entry.nbytes
                elif entry.tier == Tier.DISK:
                    self._disk_bytes -= entry.nbytes
                    _unlink_quietly(entry.spill_path)
                    entry.spill_path = None
                nbytes = tensor.numel() * tensor.element_size()
                skey = storage_key(tensor)
                entry.device = tensor.device
                entry.shape = tuple(tensor.shape)
                entry.dtype = tensor.dtype
                entry.nbytes = nbytes
                entry.tier = Tier.DEVICE
                entry.tensor = tensor
                entry.storage_key = skey
                self._touch_entry_locked(entry)
                self._acquire_device_bytes_locked(skey, nbytes)
                if materialized:
                    evicted_cuda = self._evict_device_for_locked(0) or evicted_cuda
        finally:
            _flush_cuda_cache(evicted_cuda)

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
        lineage: Lineage | None = None,
        pin: bool = False,
    ) -> None:
        """Registers a new device tensor handle with optional producer lineage."""
        evicted_cuda = False
        with self._lock:
            self._spilled_sessions.discard(session_id)
            nbytes = tensor.numel() * tensor.element_size()
            skey = storage_key(tensor)
            key: HandleKey = (session_id, handle)
            entry = _HandleEntry(
                key=key,
                device=tensor.device,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                nbytes=nbytes,
                tier=Tier.DEVICE,
                tensor=tensor,
                storage_key=skey,
                pin_count=1 if pin else 0,
                read_only=read_only,
            )
            self._entries[key] = entry
            self._touch_entry_locked(entry)
            self._acquire_device_bytes_locked(skey, nbytes)
            if (
                lineage is not None
                and not read_only
                and nbytes > 0
                and is_swappable_device(tensor.device)
            ):
                self._attach_lineage_locked(entry, lineage)
            if enforce_budget:
                evicted_cuda = self._evict_device_for_locked(0)
        _flush_cuda_cache(evicted_cuda)

    def store_shared_weight(
        self,
        session_id: str,
        handle: int,
        source: WeightSource,
        device: torch.device,
        *,
        enforce_budget: bool = True,
    ) -> tuple[int, ...]:
        """Registers a read-only handle backed by a shared content-addressed weight blob."""
        evicted_cuda = False
        wkey = _shared_weight_key(device, source)
        key: HandleKey = (session_id, handle)
        try:
            with self._lock:
                self._spilled_sessions.discard(session_id)
                shared = self._shared_weights.get(wkey)
                if shared is not None and shared.tensor is not None:
                    stride = tuple(shared.tensor.stride())
                    shared.handles.add(key)
                else:
                    evicted_cuda = self._evict_device_for_locked(source.nbytes)
                    dev_tensor = _load_weight_tensor(source, device)
                    stride = tuple(dev_tensor.stride())
                    skey = storage_key(dev_tensor)
                    if shared is None:
                        shared = _SharedWeight(
                            key=wkey,
                            source=source,
                            device=device,
                            nbytes=source.nbytes,
                            tensor=dev_tensor,
                            storage_key=skey,
                            handles={key},
                        )
                        self._shared_weights[wkey] = shared
                    else:
                        shared.tensor = dev_tensor
                        shared.storage_key = skey
                        shared.handles.add(key)
                    self._acquire_device_bytes_locked(skey, source.nbytes)
                self._entries[key] = _HandleEntry(
                    key=key,
                    device=device,
                    shape=source.shape,
                    dtype=source.dtype,
                    nbytes=source.nbytes,
                    tier=Tier.DEVICE,
                    tensor=None,
                    read_only=True,
                    shared=shared,
                )
                self._touch_shared_locked(shared)
                if enforce_budget:
                    evicted_cuda = self._evict_device_for_locked(0) or evicted_cuda
        finally:
            _flush_cuda_cache(evicted_cuda)
        return stride

    def prepare_mutation(self, session_id: str, handles: Sequence[int]) -> None:
        """Preserves dependent handles and invalidates lineage before mutating handles in place."""
        if not handles:
            return
        evicted_cuda = False
        try:
            with self._lock:
                self._spilled_sessions.discard(session_id)
                mutated = {
                    k for h in handles if (k := (session_id, int(h))) in self._entries
                }
                if not mutated:
                    return
                # In-place writes also mutate any live device handle sharing the same storage.
                skeys = {
                    e.storage_key
                    for k in mutated
                    if (e := self._entries[k]).shared is None
                    and e.tier == Tier.DEVICE
                    and e.storage_key is not None
                }
                if skeys:
                    mutated.update(
                        e.key for e in self._entries.values()
                        if e.shared is None and e.tier == Tier.DEVICE and e.storage_key in skeys
                    )
                evicted_cuda, materialized = self._protect_dependents_locked(mutated, mutated)
                for key in mutated:
                    if (entry := self._entries.get(key)) is not None:
                        self._clear_lineage_locked(entry)
                        entry.version += 1
                if materialized:
                    evicted_cuda = self._evict_device_for_locked(0) or evicted_cuda
        finally:
            _flush_cuda_cache(evicted_cuda)

    @contextlib.contextmanager
    def pin_and_fault(
        self,
        session_id: str,
        handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
    ) -> Generator[None]:
        """Pins handles, faults any swapped or dropped inputs into device memory, and unpins on exit."""
        pinned_keys: list[HandleKey] = [
            (session_id, h) for h in dict.fromkeys(int(h) for h in handles)
        ]
        if not pinned_keys:
            with self._lock:
                self._spilled_sessions.discard(session_id)
        else:
            evicted_cuda = False
            try:
                with self._lock:
                    self._spilled_sessions.discard(session_id)
                    entries = [self._require_entry_locked(key) for key in pinned_keys]
                    for entry in entries:
                        self._pin_entry_locked(entry)
                    try:
                        for entry in entries:
                            if entry.shared is not None:
                                if entry.shared.tensor is not None:
                                    self._touch_shared_locked(entry.shared)
                                else:
                                    evicted_cuda = (
                                        self._fault_shared_weight_locked(entry.shared)
                                        or evicted_cuda
                                    )
                            elif entry.tier == Tier.DEVICE:
                                self._touch_entry_locked(entry)
                            else:
                                evicted_cuda = self._fault_to_device_locked(entry) or evicted_cuda
                    except BaseException:
                        for entry in entries:
                            self._unpin_entry_locked(entry)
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
                            self._unpin_entry_locked(entry)
                            self._refresh_device_entry_locked(entry)
                    if enforce_on_exit:
                        evicted_cuda = self._evict_device_for_locked(0)
            finally:
                _flush_cuda_cache(evicted_cuda)

    def get_resident_entry(self, session_id: str, handle: int) -> ResidentTensor:
        """Returns a handle's device tensor and read-only flag, faulting or rematerializing it if needed."""
        key: HandleKey = (session_id, int(handle))
        evicted_cuda = False
        try:
            with self._lock:
                self._spilled_sessions.discard(session_id)
                entry = self._require_entry_locked(key)
                if entry.shared is not None:
                    shared = entry.shared
                    if shared.tensor is None:
                        evicted_cuda = self._fault_shared_weight_locked(shared)
                    else:
                        self._touch_shared_locked(shared)
                    assert shared.tensor is not None
                    resident = ResidentTensor(tensor=shared.tensor, read_only=entry.read_only)
                else:
                    if entry.tier != Tier.DEVICE:
                        evicted_cuda = self._fault_to_device_locked(entry)
                    else:
                        self._touch_entry_locked(entry)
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
        """Evicts unpinned cold handles in session_id from device to host, disk, blob, or dropped."""
        evicted_cuda = False
        spilled = 0
        try:
            with self._lock:
                session_entries = [e for k, e in self._entries.items() if k[0] == session_id]
                if session_entries and not any(e.pin_count > 0 for e in session_entries):
                    self._spilled_sessions.add(session_id)
                for entry in session_entries:
                    if entry.pin_count > 0:
                        continue
                    if entry.shared is not None:
                        shared = entry.shared
                        if (
                            shared.tensor is not None
                            and shared.pin_count == 0
                            and is_swappable_device(shared.device)
                            and not self._is_storage_aliased_locked(shared.storage_key)
                            and all(k[0] in self._spilled_sessions for k in shared.handles)
                        ):
                            dev_type = shared.device.type
                            self._evict_shared_weight_locked(shared)
                            evicted_cuda = evicted_cuda or dev_type == "cuda"
                            spilled += 1
                        continue
                    if entry.tier == Tier.DEVICE:
                        if not is_swappable_device(entry.device) or self._is_storage_aliased_locked(
                            entry.storage_key
                        ):
                            continue
                        dev_type = entry.device.type
                        self._evict_from_device_locked(entry, to_disk=to_disk)
                        evicted_cuda = evicted_cuda or dev_type == "cuda"
                        spilled += 1
                    elif to_disk and entry.tier == Tier.HOST:
                        if self._should_rematerialize_locked(entry, to_disk=True):
                            self._drop_entry_locked(entry)
                        else:
                            self._evict_to_disk_locked(entry)
                        spilled += 1
        finally:
            _flush_cuda_cache(evicted_cuda)
        return spilled

    def free_handles(self, session_id: str, handles: Sequence[int]) -> int:
        """Removes the specified handles across all tiers after protecting surviving dependents."""
        evicted_cuda = False
        freed = 0
        try:
            with self._lock:
                self._spilled_sessions.discard(session_id)
                free_keys: set[HandleKey] = {
                    (session_id, int(h))
                    for h in handles
                    if (session_id, int(h)) in self._entries
                }
                if not free_keys:
                    return 0
                evicted_cuda, materialized = self._protect_dependents_locked(free_keys, free_keys)
                for key in free_keys:
                    if self._remove_entry_locked(key):
                        freed += 1
                if materialized:
                    evicted_cuda = self._evict_device_for_locked(0) or evicted_cuda
        finally:
            _flush_cuda_cache(evicted_cuda)
        return freed

    def free_session(self, session_id: str) -> int:
        """Removes all handles belonging to session_id across all tiers and deletes spill files."""
        with self._lock:
            self._spilled_sessions.discard(session_id)
            keys = [key for key in self._entries if key[0] == session_id]
            return sum(1 for key in keys if self._remove_entry_locked(key))

    def close(self) -> None:
        """Releases all tracked handles across every tier and cleans up owned spill directories."""
        with self._lock:
            for key in list(self._entries):
                self._remove_entry_locked(key)
            self._spilled_sessions.clear()
            if self._owns_spill_dir and self._spill_root is not None:
                shutil.rmtree(self._spill_root, ignore_errors=True)
                self._spill_root = None
                self._owns_spill_dir = False

    def _next_use_locked(self) -> int:
        self._use_seq += 1
        return self._use_seq

    def _touch_entry_locked(self, entry: _HandleEntry) -> None:
        entry.last_used = self._next_use_locked()
        self._entries.move_to_end(entry.key)

    def _touch_shared_locked(self, shared: _SharedWeight) -> None:
        shared.last_used = self._next_use_locked()
        self._shared_weights.move_to_end(shared.key)

    def _pin_entry_locked(self, entry: _HandleEntry) -> None:
        entry.pin_count += 1
        if entry.shared is not None:
            entry.shared.pin_count += 1

    def _unpin_entry_locked(self, entry: _HandleEntry) -> None:
        if entry.pin_count > 0:
            entry.pin_count -= 1
            if entry.shared is not None:
                entry.shared.pin_count = max(0, entry.shared.pin_count - 1)

    def _require_entry_locked(self, key: HandleKey) -> _HandleEntry:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"tensor handle {key[1]} not found in session {key[0]!r}")
        return entry

    def _attach_lineage_locked(self, entry: _HandleEntry, lineage: Lineage) -> None:
        session_id = entry.key[0]
        inputs: list[_HandleEntry] = []
        for inp_handle, expected_version in lineage.inputs:
            inp = self._entries.get((session_id, inp_handle))
            if inp is None or inp.version != expected_version:
                return
            inputs.append(inp)
        entry.lineage = lineage
        self._lineage_entries += 1
        for inp in inputs:
            inp.dependents.add(entry.key)

    def _clear_lineage_locked(self, entry: _HandleEntry) -> None:
        lineage = entry.lineage
        if lineage is None:
            return
        session_id = entry.key[0]
        for inp_handle, _ in lineage.inputs:
            if (inp := self._entries.get((session_id, inp_handle))) is not None:
                inp.dependents.discard(entry.key)
        entry.lineage = None
        self._lineage_entries -= 1

    def _protect_dependents_locked(
        self,
        source_keys: set[HandleKey],
        skip_keys: set[HandleKey],
    ) -> tuple[bool, bool]:
        """Detaches materialized dependents and rematerializes dropped dependents before mutation or free."""
        dep_keys = {
            d
            for key in source_keys
            if (src := self._entries.get(key)) is not None
            for d in src.dependents
            if d not in skip_keys
        }
        if not dep_keys:
            return False, False
        # Clear lineage on materialized dependents first so later evictions cannot drop them.
        for dep_key in dep_keys:
            if (dep := self._entries.get(dep_key)) is not None and dep.tier != Tier.DROPPED:
                self._clear_lineage_locked(dep)
        evicted_cuda = materialized = False
        # Ascending handle IDs visit parents before children.
        for dep_key in sorted(dep_keys, key=lambda k: k[1]):
            if (dep := self._entries.get(dep_key)) is not None and dep.tier == Tier.DROPPED:
                evicted_cuda = self._fault_to_device_locked(dep) or evicted_cuda
                self._clear_lineage_locked(dep)
                materialized = True
        return evicted_cuda, materialized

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

    def _is_storage_aliased_locked(self, storage_key: StorageKey | None) -> bool:
        if storage_key is None:
            return False
        cur = self._device_storage_refs.get(storage_key)
        return cur is not None and cur[0] > 1

    def _refresh_device_entry_locked(self, entry: _HandleEntry) -> None:
        if entry.shared is not None or entry.tier != Tier.DEVICE or entry.tensor is None:
            return
        tensor = entry.tensor
        new_nbytes = tensor.numel() * tensor.element_size()
        new_skey = storage_key(tensor)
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
        self._clear_lineage_locked(entry)
        if entry.shared is not None:
            shared = entry.shared
            if entry.pin_count > 0:
                shared.pin_count = max(0, shared.pin_count - entry.pin_count)
            shared.handles.discard(key)
            if not shared.handles:
                self._shared_weights.pop(shared.key, None)
                if shared.tensor is not None:
                    self._release_device_bytes_locked(shared.storage_key, shared.nbytes)
                    shared.tensor = None
                    shared.storage_key = None
            return True
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
        elif entry.tier == Tier.HOST:
            self._host_bytes -= entry.nbytes
        elif entry.tier == Tier.DISK:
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

    def _next_evictable_entry_locked(
        self, it: Iterator[_HandleEntry]
    ) -> _HandleEntry | None:
        for entry in it:
            if (
                entry.shared is None
                and entry.tier == Tier.DEVICE
                and entry.pin_count == 0
                and entry.nbytes > 0
                and is_swappable_device(entry.device)
                and not self._is_storage_aliased_locked(entry.storage_key)
            ):
                return entry
        return None

    def _next_evictable_shared_locked(
        self, it: Iterator[_SharedWeight]
    ) -> _SharedWeight | None:
        for shared in it:
            if (
                shared.tensor is not None
                and shared.pin_count == 0
                and shared.nbytes > 0
                and is_swappable_device(shared.device)
                and not self._is_storage_aliased_locked(shared.storage_key)
            ):
                return shared
        return None

    def _should_rematerialize_locked(self, entry: _HandleEntry, *, to_disk: bool) -> bool:
        max_depth = self._config.max_remat_depth
        if max_depth <= 0 or entry.shared is not None or entry.read_only or entry.lineage is None:
            return False
        sid = entry.key[0]
        visited: set[HandleKey] = {entry.key}
        depths: dict[HandleKey, int] = {}

        def visit_inputs(lin: Lineage, cur_depth: int) -> tuple[float, int] | None:
            if cur_depth > max_depth:
                return None
            cost = lin.measured_compute_s()
            max_child = 0
            for inp_h, expected_v in lin.inputs:
                k: HandleKey = (sid, inp_h)
                inp = self._entries.get(k)
                if inp is None or inp.version != expected_v:
                    return None
                if k in visited:
                    d = depths.get(k, 0)
                    if cur_depth + d > max_depth:
                        return None
                    max_child = max(max_child, d)
                    continue
                visited.add(k)
                inp_tier = _entry_tier(inp)
                if inp_tier == Tier.DROPPED:
                    if inp.lineage is None or (sub := visit_inputs(inp.lineage, cur_depth + 1)) is None:
                        return None
                    cost += sub[0]
                    depths[k] = sub[1]
                    max_child = max(max_child, sub[1])
                else:
                    if inp_tier == Tier.HOST:
                        cost += inp.nbytes / self._config.host_swap_bandwidth_bps
                    elif inp_tier in (Tier.DISK, Tier.BLOB):
                        cost += inp.nbytes / self._config.disk_swap_bandwidth_bps
                    depths[k] = 0
            return cost, 1 + max_child

        info = visit_inputs(entry.lineage, 1)
        if info is None:
            return False
        memo: dict[HandleKey, int] = {}

        def desc_height(key: HandleKey) -> int:
            if (cached := memo.get(key)) is not None:
                return cached
            cur = self._entries.get(key)
            best = max(
                (1 + desc_height(d) for d in (cur.dependents if cur else ()) if (de := self._entries.get(d)) and de.tier == Tier.DROPPED),
                default=0,
            )
            memo[key] = best
            return best

        if info[1] + desc_height(entry.key) > max_depth:
            return False
        hb = self._config.host_budget_bytes
        to_disk_eff = to_disk or (
            hb is not None
            and (entry.nbytes > hb or entry.tier == Tier.HOST or self._host_bytes + entry.nbytes > hb)
        )
        bw = self._config.disk_swap_bandwidth_bps if to_disk_eff else self._config.host_swap_bandwidth_bps
        return info[0] < (2.0 * entry.nbytes) / bw

    def _drop_entry_locked(self, entry: _HandleEntry) -> None:
        assert entry.lineage is not None and entry.tier in (Tier.DEVICE, Tier.HOST)
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            entry.storage_key = None
        else:
            self._host_bytes -= entry.nbytes
        entry.tensor = None
        entry.tier = Tier.DROPPED
        self._evictions_by_drop += 1

    def _evict_device_for_locked(self, needed_bytes: int) -> bool:
        budget = self._config.device_budget_bytes
        if budget is None or self._device_bytes + needed_bytes <= budget:
            return False
        evicted_cuda = False
        entry_it = iter(list(self._entries.values()))
        shared_it = iter(list(self._shared_weights.values()))
        next_entry = self._next_evictable_entry_locked(entry_it)
        next_shared = self._next_evictable_shared_locked(shared_it)
        while self._device_bytes + needed_bytes > budget:
            if next_shared is None and next_entry is None:
                break
            if next_shared is not None and (
                next_entry is None or next_shared.last_used <= next_entry.last_used
            ):
                dev_type = next_shared.device.type
                self._evict_shared_weight_locked(next_shared)
                evicted_cuda = evicted_cuda or dev_type == "cuda"
                next_shared = self._next_evictable_shared_locked(shared_it)
            else:
                assert next_entry is not None
                dev_type = next_entry.device.type
                self._evict_from_device_locked(next_entry)
                evicted_cuda = evicted_cuda or dev_type == "cuda"
                next_entry = self._next_evictable_entry_locked(entry_it)
        return evicted_cuda

    def _evict_host_for_locked(self, needed_bytes: int) -> None:
        budget = self._config.host_budget_bytes
        if budget is None or self._host_bytes + needed_bytes <= budget:
            return
        for entry in list(self._entries.values()):
            if self._host_bytes + needed_bytes <= budget:
                break
            if entry.shared is not None or entry.tier != Tier.HOST or entry.pin_count > 0 or entry.nbytes == 0:
                continue
            if self._should_rematerialize_locked(entry, to_disk=True):
                self._drop_entry_locked(entry)
            else:
                self._evict_to_disk_locked(entry)

    def _evict_shared_weight_locked(self, shared: _SharedWeight) -> None:
        assert shared.tensor is not None
        self._release_device_bytes_locked(shared.storage_key, shared.nbytes)
        shared.tensor = None
        shared.storage_key = None
        self._clean_evictions += 1

    def _fault_shared_weight_locked(self, shared: _SharedWeight) -> bool:
        evicted_cuda = self._evict_device_for_locked(shared.nbytes)
        dev_tensor = _load_weight_tensor(shared.source, shared.device)
        skey = storage_key(dev_tensor)
        shared.tensor = dev_tensor
        shared.storage_key = skey
        self._acquire_device_bytes_locked(skey, shared.nbytes)
        self._touch_shared_locked(shared)
        self._faults_from_blob += 1
        return evicted_cuda

    def _evict_from_device_locked(self, entry: _HandleEntry, *, to_disk: bool = False) -> None:
        assert entry.tier == Tier.DEVICE and entry.tensor is not None
        if self._should_rematerialize_locked(entry, to_disk=to_disk):
            self._drop_entry_locked(entry)
            return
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

    def _rematerialize_to_device_locked(self, entry: _HandleEntry) -> bool:
        lineage = entry.lineage
        if lineage is None:
            raise RuntimeError(f"dropped tensor handle {entry.key[1]} has no lineage")
        sid = entry.key[0]
        input_entries: list[_HandleEntry] = []
        for inp_h, expected_v in lineage.inputs:
            inp = self._entries.get((sid, inp_h))
            if inp is None or inp.version != expected_v:
                raise RuntimeError(f"cannot rematerialize handle {entry.key[1]}: stale input {inp_h}")
            input_entries.append(inp)

        evicted_cuda = False
        for inp in input_entries:
            self._pin_entry_locked(inp)
        try:
            for inp in input_entries:
                if inp.shared is not None:
                    if inp.shared.tensor is not None:
                        self._touch_shared_locked(inp.shared)
                    else:
                        evicted_cuda = (
                            self._fault_shared_weight_locked(inp.shared) or evicted_cuda
                        )
                elif inp.tier == Tier.DEVICE:
                    self._touch_entry_locked(inp)
                else:
                    evicted_cuda = self._fault_to_device_locked(inp) or evicted_cuda
            evicted_cuda = self._evict_device_for_locked(entry.nbytes) or evicted_cuda
            input_tensors: list[torch.Tensor] = []
            for inp in input_entries:
                tensor = inp.shared.tensor if inp.shared is not None else inp.tensor
                assert tensor is not None
                input_tensors.append(tensor)
            with torch.no_grad():
                dev_tensor = lineage.recompute(input_tensors)
            input_tensors.clear()
        finally:
            for inp in input_entries:
                self._unpin_entry_locked(inp)

        skey = storage_key(dev_tensor)
        if skey is not None and skey in self._device_storage_refs:
            dev_tensor = dev_tensor.clone()
            skey = storage_key(dev_tensor)
        nbytes = dev_tensor.numel() * dev_tensor.element_size()
        entry.tensor, entry.storage_key = dev_tensor, skey
        entry.shape, entry.dtype, entry.nbytes, entry.tier = (
            tuple(dev_tensor.shape), dev_tensor.dtype, nbytes, Tier.DEVICE
        )
        self._touch_entry_locked(entry)
        self._acquire_device_bytes_locked(skey, nbytes)
        self._rematerializations += 1
        # Keep the target resident while evicting any temporary input pressure.
        self._pin_entry_locked(entry)
        try:
            evicted_cuda = self._evict_device_for_locked(0) or evicted_cuda
        finally:
            self._unpin_entry_locked(entry)
        return evicted_cuda

    def _fault_to_device_locked(self, entry: _HandleEntry) -> bool:
        if entry.tier == Tier.DROPPED:
            return self._rematerialize_to_device_locked(entry)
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
        skey = storage_key(dev_tensor)
        entry.tensor = dev_tensor
        entry.storage_key = skey
        entry.tier = Tier.DEVICE
        self._touch_entry_locked(entry)
        self._acquire_device_bytes_locked(skey, entry.nbytes)
        return evicted_cuda
