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
import concurrent.futures
import contextlib
import ctypes
from dataclasses import dataclass, field
import enum
import io
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading

import torch

from . import plan, torchtpu_runtime, xla_runtime

HandleKey = tuple[str, int]
StorageKey = tuple[torch.device, int]
SharedWeightKey = tuple[torch.device, str, int, tuple[int, ...], torch.dtype]
_HOST_MMAP_MIN_BYTES_ENV = "VXPU_HOST_MMAP_MIN_BYTES"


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
    prefetch_ops: int = 2
    host_mmap_min_bytes: int | None = None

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
        if self.prefetch_ops < 0:
            raise ValueError(f"prefetch_ops must be >= 0, got {self.prefetch_ops}")
        if self.host_mmap_min_bytes is not None and self.host_mmap_min_bytes < 0:
            raise ValueError(f"host_mmap_min_bytes must be >= 0, got {self.host_mmap_min_bytes}")


@dataclass(frozen=True)
class MemoryStats:
    """Snapshot of resident bytes, handle counts, swap, blob, rematerialization, and prefetch activity."""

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
    prefetches: int = 0


def _new_key_set() -> set[HandleKey]:
    return set()


@dataclass(eq=False)
class LineageGroup:
    """Shared producer input dependency group referenced by all outputs of one call."""

    inputs: tuple[tuple[int, int], ...]
    compute_s: float | None = None
    compute_timer: Callable[[], float] | None = None
    session_id: str = field(default="", init=False)
    attached: bool = field(default=False, init=False)
    invalidated: bool = field(default=False, init=False)
    outputs: set[HandleKey] = field(default_factory=_new_key_set, init=False)
    dropped_outputs: set[HandleKey] = field(default_factory=_new_key_set, init=False)

    def measured_compute_s(self) -> float:
        """Returns the producer's measured duration in seconds, resolving a lazy timer once."""
        if self.compute_s is not None:
            return self.compute_s
        if self.compute_timer is not None:
            self.compute_s = max(0.0, float(self.compute_timer()))
            self.compute_timer = None
            return self.compute_s
        return 0.0


def _new_group_set() -> set[LineageGroup]:
    return set()


@dataclass
class Lineage:
    """Producer recipe and measured compute cost for a derived tensor handle."""

    producer: str
    inputs: tuple[tuple[int, int], ...]
    recompute: Callable[[Sequence[torch.Tensor]], torch.Tensor]
    compute_s: float | None = None
    compute_timer: Callable[[], float] | None = None
    group: LineageGroup | None = None

    def measured_compute_s(self) -> float:
        """Returns the producer's measured duration in seconds, resolving a lazy timer once."""
        if self.group is not None:
            return self.group.measured_compute_s()
        if self.compute_s is not None:
            return self.compute_s
        if self.compute_timer is not None:
            self.compute_s = max(0.0, float(self.compute_timer()))
            self.compute_timer = None
            return self.compute_s
        return 0.0


@dataclass(frozen=True)
class ResidentTensor:
    """A resident device tensor paired with its read-only flag and shared-weight provenance."""

    tensor: torch.Tensor
    read_only: bool = False
    shared_weight_ids: tuple[int, ...] = ()


@dataclass(eq=False)
class BoundHandleCache:
    """Per-function cache of resident bound tensors invalidated on bound-handle changes."""

    session_id: str
    handles: tuple[int, ...]
    entries: tuple[ResidentTensor, ...] | None = None
    watched_handles: frozenset[int] = frozenset()
    on_invalidate: Callable[[], None] | None = None
    host_handles: frozenset[int] = frozenset()

    def invalidate(self) -> None:
        """Clears cached resident entries and invokes any registered invalidation hook."""
        self.entries = None
        if self.on_invalidate is not None:
            self.on_invalidate()


class SharedHandleError(RuntimeError):
    """Raised when an operation cannot mutate a shared weight referenced by multiple handles."""


@dataclass(frozen=True)
class TierOccupancy:
    """Live tensor handle count and byte occupancy for one storage tier in a session."""

    tier: Tier
    handle_count: int
    bytes: int


@dataclass
class _SharedWeight:
    shared_id: int
    key: SharedWeightKey
    source: WeightSource
    device: torch.device
    nbytes: int
    tensor: torch.Tensor | None
    storage_key: StorageKey | None
    handles: set[HandleKey]
    alias_handles: set[HandleKey] = field(default_factory=_new_key_set)
    pin_count: int = 0
    last_used: int = 0
    ready_event: torch.cuda.Event | None = None
    host_tensor: torch.Tensor | None = None
    host_mmap: bool = False
    host_spill_path: Path | None = None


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
    host_resident: bool = False
    host_mmap: bool = False
    shared: _SharedWeight | None = None
    shared_aliases: tuple[int, ...] = ()
    created_seq: int = 0
    last_used: int = 0
    version: int = 0
    lineage: Lineage | None = None
    lineage_group: LineageGroup | None = None
    dependent_groups: set[LineageGroup] = field(default_factory=_new_group_set)
    alias_group: set[HandleKey] | None = None
    ready_event: torch.cuda.Event | None = None


def _shared_weight_key(device: torch.device, source: WeightSource) -> SharedWeightKey:
    return (device, source.blob_sha256, source.data_offset, source.shape, source.dtype)


def _entry_tier(entry: _HandleEntry) -> Tier:
    if entry.shared is not None:
        return Tier.DEVICE if entry.shared.tensor is not None else Tier.BLOB
    return entry.tier


def is_swappable_device(device: torch.device) -> bool:
    """Reports whether tensors on device support tiered swapping."""
    return device.type in ("cuda", "cpu", "mps", "xla", "tpu")


def supports_storage_key(device: torch.device) -> bool:
    """Reports whether tensors on device expose raw storage pointers for view checks."""
    return device.type in ("cuda", "cpu")


def storage_key(tensor: torch.Tensor) -> StorageKey | None:
    """Returns a stable device-storage identity for aliasing checks, or None if unavailable."""
    if not supports_storage_key(tensor.device) or tensor.numel() == 0:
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


def _read_weight_cpu(source: WeightSource) -> torch.Tensor:
    if source.nbytes == 0:
        return torch.empty(source.shape, dtype=source.dtype, device="cpu")
    buf = bytearray(source.nbytes)
    with open(source.blob_path, "rb") as f:
        f.seek(source.data_offset)
        _read_exact_into(f, buf)
    return torch.frombuffer(buf, dtype=source.dtype).reshape(source.shape)


def _to_device(cpu_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return cpu_tensor if device.type == "cpu" else cpu_tensor.to(device=device)


def _copy_to_host(tensor: torch.Tensor) -> torch.Tensor:
    src = tensor.detach()
    if src.device.type == "cpu":
        return src.contiguous()
    if src.device.type == "xla":
        xla_runtime.sync(wait=True)
    elif src.device.type == "tpu":
        torchtpu_runtime.sync(src.device)
    return src.to(device="cpu").contiguous()


def _load_weight_tensor(source: WeightSource, device: torch.device) -> torch.Tensor:
    if source.nbytes == 0:
        return _to_device(torch.empty(source.shape, dtype=source.dtype, device="cpu"), device)
    return _to_device(_read_weight_cpu(source), device)


def _transfer_to_device(
    cpu_tensor: torch.Tensor,
    device: torch.device,
    stream: torch.cuda.Stream | None,
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    if device.type == "cuda" and stream is not None:
        host_src = cpu_tensor
        if host_src.numel() > 0 and not host_src.is_pinned():
            host_src = host_src.pin_memory()
        with torch.cuda.stream(stream):
            dev_tensor = host_src.to(device=device, non_blocking=True)
            ready_event = torch.cuda.Event()
            ready_event.record(stream)
        return dev_tensor, ready_event
    return _to_device(cpu_tensor, device), None


def _sync_ready_event(event: torch.cuda.Event | None, tensor: torch.Tensor) -> None:
    if event is None or tensor.device.type != "cuda":
        return
    compute_stream = torch.cuda.current_stream(tensor.device)
    if not event.query():
        compute_stream.wait_event(event)
    tensor.record_stream(compute_stream)


def _sync_evict_event(entry: _HandleEntry) -> None:
    if entry.ready_event is not None:
        if not entry.ready_event.query():
            entry.ready_event.synchronize()
        entry.ready_event = None


_PrefetchResult = tuple[ResidentTensor, torch.cuda.Event | None]


class CallPrefetcher:
    """Overlaps lookahead tensor prefetching with op execution inside CallFunction."""

    def __init__(
        self,
        schedule_batch: Callable[
            [Sequence[int], list[HandleKey]],
            dict[int, concurrent.futures.Future[_PrefetchResult]],
        ],
        fault_handle: Callable[[int, list[HandleKey] | None], _PrefetchResult],
        unpin_handles: Callable[[Sequence[int], list[HandleKey]], None],
        pinned: list[HandleKey],
        futures: dict[int, concurrent.futures.Future[_PrefetchResult]],
        *,
        host_handles: frozenset[int] = frozenset(),
        resolve_host: Callable[[int], ResidentTensor] | None = None,
    ) -> None:
        self._schedule_batch = schedule_batch
        self._fault_handle = fault_handle
        self._unpin_handles = unpin_handles
        self._scheduled: set[int] = set()
        self._pinned = pinned
        self._futures = futures
        self._host_handles = host_handles
        self._resolve_host = resolve_host

    def schedule(self, handles: Sequence[int]) -> None:
        """Pins an unscheduled batch under one lock and submits prefetches for paged-out handles."""
        batch = list(
            dict.fromkeys(
                h
                for raw in handles
                if (h := int(raw)) not in self._scheduled and h not in self._host_handles
            )
        )
        if batch:
            self._scheduled.update(batch)
            self._futures.update(self._schedule_batch(batch, self._pinned))

    def await_handle(self, handle: int) -> ResidentTensor:
        """Waits for a scheduled prefetch (or faults synchronously) and returns the resident tensor."""
        h = int(handle)
        if h in self._host_handles and self._resolve_host is not None:
            return self._resolve_host(h)
        if (fut := self._futures.pop(h, None)) is not None:
            resident, ready_event = fut.result()
        else:
            pin_list = None if h in self._scheduled else self._pinned
            self._scheduled.add(h)
            resident, ready_event = self._fault_handle(h, pin_list)
        _sync_ready_event(ready_event, resident.tensor)
        return resident

    def unpin(self, handles: Sequence[int]) -> None:
        """Releases pins held by this prefetcher for handles so they can be demoted mid-call."""
        targets = [int(h) for h in handles]
        if not targets:
            return
        pending = [f for h in targets if (f := self._futures.pop(h, None)) is not None]
        for f in pending:
            f.cancel()
        if pending:
            concurrent.futures.wait(pending)
        self._scheduled.difference_update(targets)
        self._unpin_handles(targets, self._pinned)


def _write_tensor_file(tensor: torch.Tensor, path: Path) -> None:
    cpu_tensor = _copy_to_host(tensor)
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


def _can_mmap_weight_source(source: WeightSource) -> bool:
    """Reports whether source can be directly read-only mmapped at source.data_offset."""
    elem = source.dtype.itemsize
    if source.nbytes <= 0 or source.data_offset < 0 or elem <= 0 or source.data_offset % elem != 0:
        return False
    try:
        return os.path.getsize(source.blob_path) >= source.data_offset + source.nbytes
    except OSError:
        return False


def _try_mmap_file_tensor(
    path: Path, offset: int, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int
) -> torch.Tensor | None:
    """Maps a read-only private view of [offset, offset + nbytes) from path onto CPU, or None on error."""
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")
    try:
        raw = torch.from_file(str(path), shared=False, size=offset + nbytes, dtype=torch.uint8)
        return raw.narrow(0, offset, nbytes).view(dtype).reshape(shape)
    except (OSError, RuntimeError):
        return None


def _copy_source_bytes(source: WeightSource, dst_path: Path) -> None:
    with open(source.blob_path, "rb") as src, dst_path.open("wb") as dst:
        src.seek(source.data_offset)
        remaining = source.nbytes
        while remaining > 0:
            chunk = src.read(min(remaining, 1 << 20))
            if not chunk:
                raise RuntimeError(f"unexpected EOF reading weight bytes ({source.nbytes - remaining}/{source.nbytes})")
            dst.write(chunk)
            remaining -= len(chunk)


def _try_spill_mmap(
    path: Path, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int, write_fn: Callable[[Path], None]
) -> torch.Tensor | None:
    """Writes bytes via write_fn and maps path read-only, returning None on OSError or mmap failure."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_fn(path)
    except OSError:
        _unlink_quietly(path)
        return None
    except BaseException:
        _unlink_quietly(path)
        raise
    mapped = _try_mmap_file_tensor(path, 0, shape, dtype, nbytes)
    if mapped is None:
        _unlink_quietly(path)
    return mapped


class _FlushMask(enum.IntFlag):
    NONE = 0
    CUDA = 1
    XLA = 2
    MPS = 4


def _flush_for_device(device: torch.device) -> _FlushMask:
    if device.type == "cuda":
        return _FlushMask.CUDA
    if device.type == "xla":
        return _FlushMask.XLA
    if device.type == "mps":
        return _FlushMask.MPS
    return _FlushMask.NONE


def _flush_device_cache(mask: _FlushMask) -> None:
    if mask & _FlushMask.CUDA and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if mask & _FlushMask.MPS:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and bool(getattr(mps_backend, "is_available", lambda: False)()):
            torch.mps.empty_cache()
    if mask & _FlushMask.XLA:
        xla_runtime.sync(wait=False)


class TensorMemoryManager:
    """Tracks tensor residency across device, host RAM, local disk, staged blobs, and dropped lineage."""

    def __init__(self, config: SwapConfig | None = None) -> None:
        self._config: SwapConfig = config if config is not None else SwapConfig()
        self._lock = threading.Lock()
        self._entries: OrderedDict[HandleKey, _HandleEntry] = OrderedDict()
        self._shared_weights: OrderedDict[SharedWeightKey, _SharedWeight] = OrderedDict()
        self._shared_by_id: dict[int, _SharedWeight] = {}
        self._shared_by_storage: dict[StorageKey, set[int]] = {}
        self._shared_by_tensor_id: dict[int, set[int]] = {}
        self._next_shared_id = 1
        self._spilled_sessions: set[str] = set()
        self._device_bytes = self._host_bytes = self._disk_bytes = 0
        self._evictions_to_host = self._evictions_to_disk = self._clean_evictions = 0
        self._evictions_by_drop = 0
        self._faults_from_host = self._faults_from_disk = self._faults_from_blob = 0
        self._rematerializations = self._prefetches = 0
        self._lineage_entries = 0
        self._created_seq = 0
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
        self._closed = False
        self._prefetch_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._cuda_streams: dict[int, torch.cuda.Stream] = {}
        self._pending_flush = _FlushMask.NONE
        self._session_epochs: dict[str, int] = {}
        self._bound_caches: dict[str, set[BoundHandleCache]] = {}
        self._bound_handle_refs: dict[HandleKey, int] = {}

    def _bump_session_epoch_locked(self, session_id: str) -> None:
        self._session_epochs[session_id] = self._session_epochs.get(session_id, 0) + 1

    def _invalidate_bound_caches_locked(
        self, session_id: str, handles: Sequence[int] | None = None, *, content_changed: bool = True
    ) -> None:
        handle_set = None if handles is None else set(handles)
        for cache in self._bound_caches.get(session_id, ()):
            cache.entries = None
            if content_changed and cache.on_invalidate is not None and (
                handle_set is None or not cache.watched_handles.isdisjoint(handle_set)
            ):
                cache.on_invalidate()

    def has_watched_bound_caches(self, session_id: str) -> bool:
        """Reports whether session_id has bound caches watching handles for in-place mutation."""
        with self._lock:
            return any(
                cache.on_invalidate is not None and cache.watched_handles
                for cache in self._bound_caches.get(session_id, ())
            )

    def session_epoch(self, session_id: str) -> int:
        """Returns a monotonic mutation counter for session_id's handle table."""
        return self._session_epochs.get(session_id, 0)

    def missing_handle(self, session_id: str, handles: Sequence[int]) -> int | None:
        """Returns the first handle in handles absent from session_id, or None if all exist."""
        with self._lock:
            for raw in handles:
                h = int(raw)
                if (session_id, h) not in self._entries:
                    return h
            return None

    def register_bound_cache(
        self,
        session_id: str,
        handles: Sequence[int],
        *,
        watched_handles: frozenset[int] = frozenset(),
        on_invalidate: Callable[[], None] | None = None,
        host_handles: frozenset[int] = frozenset(),
    ) -> BoundHandleCache:
        """Registers a bound-handle cache for session_id so bound-handle changes invalidate it."""
        handle_tuple = tuple(int(h) for h in handles)
        cache = BoundHandleCache(
            session_id=session_id,
            handles=handle_tuple,
            watched_handles=watched_handles,
            on_invalidate=on_invalidate,
            host_handles=host_handles,
        )
        with self._lock:
            self._bound_caches.setdefault(session_id, set()).add(cache)
            for h in set(handle_tuple) | watched_handles:
                key: HandleKey = (session_id, h)
                self._bound_handle_refs[key] = self._bound_handle_refs.get(key, 0) + 1
        return cache

    def _host_mmap_min_bytes(self) -> int | None:
        if self._config.host_mmap_min_bytes is not None:
            return self._config.host_mmap_min_bytes or None
        raw = plan.env_text(_HOST_MMAP_MIN_BYTES_ENV, "")[0].strip()
        if not raw:
            return None
        try:
            val = int(raw) if raw.isascii() else -1
        except ValueError:
            val = -1
        if val < 0:
            raise plan.ConfigError(f"{_HOST_MMAP_MIN_BYTES_ENV}={raw!r}: expected a non-negative integer")
        return val or None

    def _alloc_host_mmap_path_locked(self) -> Path | None:
        if not self._config.spill_dir:
            return None
        path = Path(self._config.spill_dir) / f"host_mmap_{self._next_spill_seq}.bin"
        self._next_spill_seq += 1
        return path

    def _load_shared_weight(self, source: WeightSource, device: torch.device) -> torch.Tensor:
        if device.type == "cpu" and (mmap_min := self._host_mmap_min_bytes()) is not None and source.nbytes >= mmap_min and _can_mmap_weight_source(source):
            if (mapped := _try_mmap_file_tensor(Path(source.blob_path), source.data_offset, source.shape, source.dtype, source.nbytes)) is not None:
                return mapped
        return _load_weight_tensor(source, device)

    def _unlink_host_mmap_locked(self, spill_path: Path | None, nbytes: int) -> None:
        if spill_path is not None:
            _unlink_quietly(spill_path)
            self._disk_bytes = max(0, self._disk_bytes - nbytes)

    def _clear_shared_host_locked(self, shared: _SharedWeight) -> None:
        if shared.host_tensor is None:
            return
        shared.host_tensor = None
        if shared.host_mmap:
            self._unlink_host_mmap_locked(shared.host_spill_path, shared.nbytes)
            shared.host_spill_path, shared.host_mmap = None, False
        else:
            self._host_bytes = max(0, self._host_bytes - shared.nbytes)

    def _release_entry_host_locked(self, entry: _HandleEntry) -> None:
        if entry.host_mmap:
            entry.tensor = None
            self._unlink_host_mmap_locked(entry.spill_path, entry.nbytes)
            entry.spill_path, entry.host_mmap = None, False
        else:
            self._host_bytes -= entry.nbytes

    def _can_fit_host_locked(self, nbytes: int) -> bool:
        budget = self._config.host_budget_bytes
        if budget is None:
            return True
        if nbytes > budget:
            return False
        self._evict_host_for_locked(nbytes)
        return self._host_bytes + nbytes <= budget

    def _demote_private_to_host_locked(
        self, entry: _HandleEntry, host_tensor: torch.Tensor, spill_path: Path | None
    ) -> None:
        if entry.tier == Tier.HOST:
            self._host_bytes -= entry.nbytes
        else:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            entry.storage_key = None
            self._pending_flush |= _flush_for_device(entry.device)
            self._entries.move_to_end(entry.key)
        entry.tensor, entry.tier, entry.host_resident, entry.ready_event = host_tensor, Tier.HOST, True, None
        if spill_path is not None:
            entry.host_mmap, entry.spill_path = True, spill_path
            self._disk_bytes += entry.nbytes
        else:
            self._host_bytes += entry.nbytes
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],))

    def _offload_shared_to_host(
        self, key: HandleKey, mmap_min: int | None, force_mmap: bool | None = None
    ) -> None:
        blob_source: WeightSource | None = None
        shared_id, mmap_direct, device_is_cpu, upgrading_to_mmap = -1, False, False, False
        mmap_spill_path: Path | None = None
        with self._locked_flush():
            entry = self._entries.get(key)
            if entry is None or (shared := entry.shared) is None:
                return
            device_is_cpu = entry.device.type == "cpu"
            use_mmap = (
                force_mmap
                if force_mmap is not None
                else (mmap_min is not None and shared.nbytes >= mmap_min)
            )
            if device_is_cpu and not use_mmap:
                return
            upgrading_to_mmap = shared.host_tensor is not None and use_mmap and not shared.host_mmap
            if shared.host_tensor is None or upgrading_to_mmap:
                if use_mmap and _can_mmap_weight_source(shared.source):
                    blob_source, shared_id, mmap_direct = shared.source, shared.shared_id, True
                elif use_mmap and (spill_path := self._alloc_host_mmap_path_locked()) is not None:
                    blob_source, shared_id, mmap_spill_path = shared.source, shared.shared_id, spill_path
                elif upgrading_to_mmap:
                    pass
                elif device_is_cpu or not self._can_fit_host_locked(shared.nbytes):
                    return
                elif shared.tensor is not None:
                    if shared.ready_event is not None:
                        shared.ready_event.synchronize()
                        shared.ready_event = None
                    shared.host_tensor = _copy_to_host(shared.tensor)
                    self._host_bytes += shared.nbytes
                else:
                    blob_source, shared_id = shared.source, shared.shared_id
            if blob_source is None:
                entry.host_resident = True
                if shared.tensor is not None and shared.pin_count == 0 and len(shared.handles) == 1 and not shared.alias_handles:
                    self._evict_shared_weight_locked(shared)
                return
        assert blob_source is not None
        cpu_tensor: torch.Tensor | None = None
        used_spill_path: Path | None = None
        if mmap_direct:
            cpu_tensor = _try_mmap_file_tensor(Path(blob_source.blob_path), blob_source.data_offset, blob_source.shape, blob_source.dtype, blob_source.nbytes)
        elif mmap_spill_path is not None:
            cpu_tensor = _try_spill_mmap(mmap_spill_path, blob_source.shape, blob_source.dtype, blob_source.nbytes, lambda p: _copy_source_bytes(blob_source, p))
            if cpu_tensor is not None:
                used_spill_path = mmap_spill_path
        is_mmap = cpu_tensor is not None
        if cpu_tensor is None:
            if device_is_cpu or upgrading_to_mmap:
                return
            if mmap_direct or mmap_spill_path is not None:
                # Re-check host RAM budget before reading a large blob into anonymous RAM.
                with self._locked_flush():
                    entry = self._entries.get(key)
                    if entry is None or entry.shared is None or entry.shared.shared_id != shared_id or entry.shared.host_tensor is not None or not self._can_fit_host_locked(entry.shared.nbytes):
                        return
            cpu_tensor = _load_weight_tensor(blob_source, torch.device("cpu")).contiguous()
        with self._locked_flush():
            entry = self._entries.get(key)
            if entry is None or entry.shared is None or entry.shared.shared_id != shared_id:
                cpu_tensor = None
                _unlink_quietly(used_spill_path)
                return
            shared = entry.shared
            if shared.host_tensor is not None and not (is_mmap and not shared.host_mmap):
                cpu_tensor = None
                _unlink_quietly(used_spill_path)
            elif is_mmap:
                was_host_ram = shared.host_tensor is not None and not shared.host_mmap
                shared.host_tensor, shared.host_mmap, shared.host_spill_path = cpu_tensor, True, used_spill_path
                if was_host_ram:
                    self._host_bytes -= shared.nbytes
                    for sk in shared.handles:
                        self._bump_session_epoch_locked(sk[0])
                        self._invalidate_bound_caches_locked(sk[0], (sk[1],))
                if used_spill_path is not None:
                    self._disk_bytes += shared.nbytes
            elif self._can_fit_host_locked(shared.nbytes):
                shared.host_tensor = cpu_tensor
                self._host_bytes += shared.nbytes
            else:
                return
            entry.host_resident = True
            if shared.tensor is not None and shared.pin_count == 0 and len(shared.handles) == 1 and not shared.alias_handles:
                self._evict_shared_weight_locked(shared)

    def _offload_private_to_host(
        self, key: HandleKey, mmap_min: int | None, force_mmap: bool | None = None
    ) -> None:
        with self._locked_flush():
            entry = self._entries.get(key)
            if entry is None or entry.shared is not None:
                return
            device_is_cpu = entry.device.type == "cpu"
            use_mmap = entry.read_only and (
                force_mmap
                if force_mmap is not None
                else (mmap_min is not None and entry.nbytes >= mmap_min)
            )
            if device_is_cpu and not use_mmap:
                return
            if entry.tier == Tier.HOST and (entry.host_mmap or not use_mmap):
                entry.host_resident = True
                return
            if entry.tier not in (Tier.DEVICE, Tier.HOST) or entry.tensor is None or entry.pin_count > 0 or (entry.tier == Tier.DEVICE and self._is_handle_aliased_locked(entry, entry.tensor, entry.storage_key)):
                return
            if use_mmap and (spill_path := self._alloc_host_mmap_path_locked()) is not None:
                src_tensor, src_event, expected_tier, expected_version = entry.tensor, entry.ready_event, entry.tier, entry.version
                entry.pin_count += 1
            elif entry.tier == Tier.HOST:
                entry.host_resident = True
                return
            elif not device_is_cpu and self._can_fit_host_locked(entry.nbytes):
                _sync_evict_event(entry)
                self._demote_private_to_host_locked(entry, _copy_to_host(entry.tensor), None)
                return
            else:
                return
        mapped: torch.Tensor | None = None
        try:
            if src_event is not None:
                src_event.synchronize()
            mapped = _try_spill_mmap(spill_path, tuple(src_tensor.shape), src_tensor.dtype, src_tensor.numel() * src_tensor.element_size(), lambda p: _write_tensor_file(src_tensor, p))
        finally:
            with self._locked_flush():
                entry.pin_count -= 1
                still_valid = (
                    self._entries.get(key) is entry and entry.version == expected_version and entry.tier == expected_tier
                    and entry.pin_count == 0 and not entry.host_mmap
                    and (expected_tier != Tier.DEVICE or not self._is_handle_aliased_locked(entry, entry.tensor, entry.storage_key))
                )
                if mapped is not None and still_valid:
                    self._demote_private_to_host_locked(entry, mapped, spill_path)
                else:
                    mapped = None
                    _unlink_quietly(spill_path)
                    if still_valid and expected_tier == Tier.HOST:
                        entry.host_resident = True
                    elif still_valid and not device_is_cpu and self._can_fit_host_locked(entry.nbytes):
                        _sync_evict_event(entry)
                        self._demote_private_to_host_locked(entry, _copy_to_host(entry.tensor), None)

    def offload_to_host(
        self, session_id: str, handle: int, *, use_mmap: bool | None = None
    ) -> None:
        """Moves an unpinned, non-aliased handle into host RAM or read-only file-backed mmap."""
        mmap_min = self._host_mmap_min_bytes() if use_mmap is None else None
        key: HandleKey = (session_id, int(handle))
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            is_shared = entry.shared is not None
        (self._offload_shared_to_host if is_shared else self._offload_private_to_host)(
            key, mmap_min, use_mmap
        )

    def _ready_host_locked(self, entry: _HandleEntry) -> ResidentTensor | None:
        if (shared := entry.shared) is not None:
            if shared.host_tensor is not None:
                return ResidentTensor(tensor=shared.host_tensor, read_only=entry.read_only, shared_weight_ids=(shared.shared_id,))
            return None
        if entry.tensor is not None and entry.ready_event is None and (entry.tier == Tier.HOST or entry.device.type == "cpu"):
            self._touch_entry_locked(entry)
            return ResidentTensor(tensor=entry.tensor, read_only=entry.read_only, shared_weight_ids=entry.shared_aliases)
        return None

    def resolve_host_entry(self, session_id: str, handle: int) -> ResidentTensor:
        """Returns a CPU-resident ResidentTensor for handle without faulting it to device HBM."""
        with self._lock:
            entry = self._require_entry_locked((session_id, int(handle)))
            if (ready := self._ready_host_locked(entry)) is not None:
                return ready
            read_only = entry.read_only
            shared_ids = (entry.shared.shared_id,) if entry.shared is not None else entry.shared_aliases
        return ResidentTensor(
            tensor=self.read_host_tensor(session_id, handle),
            read_only=read_only,
            shared_weight_ids=shared_ids,
        )

    def unregister_bound_cache(self, cache: BoundHandleCache) -> None:
        """Detaches cache from session_id invalidation tracking and drops cached tensor refs."""
        with self._lock:
            cache.invalidate()
            caches = self._bound_caches.get(cache.session_id)
            if caches is None or cache not in caches:
                return
            caches.remove(cache)
            if not caches:
                del self._bound_caches[cache.session_id]
            for h in set(cache.handles) | cache.watched_handles:
                key: HandleKey = (cache.session_id, h)
                ref = self._bound_handle_refs.get(key, 0)
                if ref <= 1:
                    self._bound_handle_refs.pop(key, None)
                else:
                    self._bound_handle_refs[key] = ref - 1

    def resolve_bound_cache(
        self, cache: BoundHandleCache
    ) -> tuple[ResidentTensor, ...] | None:
        """Returns cached resident bound tensors when all are ready on their target tier, or None to fault."""
        if (entries := cache.entries) is not None:
            return entries
        pending_host: list[tuple[int, int]] = []
        resolved: list[ResidentTensor | None] = []
        with self._lock:
            self._spilled_sessions.discard(cache.session_id)
            epoch = self._session_epochs.get(cache.session_id, 0)
            for idx, h in enumerate(cache.handles):
                entry = self._require_entry_locked((cache.session_id, h))
                if h in cache.host_handles:
                    ready = self._ready_host_locked(entry)
                    resolved.append(ready)
                    if ready is None:
                        pending_host.append((idx, h))
                elif (shared := entry.shared) is not None:
                    if shared.tensor is None or shared.ready_event is not None:
                        return None
                    self._touch_shared_locked(shared)
                    resolved.append(ResidentTensor(tensor=shared.tensor, read_only=entry.read_only, shared_weight_ids=(shared.shared_id,)))
                else:
                    if entry.tier != Tier.DEVICE or entry.tensor is None or entry.ready_event is not None:
                        return None
                    self._touch_entry_locked(entry)
                    resolved.append(ResidentTensor(tensor=entry.tensor, read_only=entry.read_only, shared_weight_ids=entry.shared_aliases))
            if not pending_host:
                result = tuple(r for r in resolved if r is not None)
                if cache in self._bound_caches.get(cache.session_id, ()):
                    cache.entries = result
                return result
        for idx, h in pending_host:
            resolved[idx] = self.resolve_host_entry(cache.session_id, h)
        result = tuple(r for r in resolved if r is not None)
        with self._lock:
            if cache in self._bound_caches.get(cache.session_id, ()) and self._session_epochs.get(cache.session_id, 0) == epoch:
                cache.entries = result
        return result

    def export_resident_entries(
        self, session_id: str
    ) -> tuple[int, list[tuple[int, torch.Tensor, bool, tuple[int, ...]]]] | None:
        """Returns (epoch, entries) when every handle in session_id is resident on device.

        Returns None when any handle is swapped, evicted, dropped, or waiting on
        an asynchronous device transfer event.
        """
        with self._lock:
            out: list[tuple[int, torch.Tensor, bool, tuple[int, ...]]] = []
            for key, entry in self._entries.items():
                if key[0] != session_id:
                    continue
                if entry.shared is not None:
                    shared = entry.shared
                    if shared.tensor is None or shared.ready_event is not None:
                        return None
                    out.append((key[1], shared.tensor, True, (shared.shared_id,)))
                else:
                    if (
                        entry.tier != Tier.DEVICE
                        or entry.tensor is None
                        or entry.ready_event is not None
                    ):
                        return None
                    out.append((key[1], entry.tensor, entry.read_only, entry.shared_aliases))
            return self._session_epochs.get(session_id, 0), out

    def resident_sync_info(
        self, session_id: str, handle: int
    ) -> tuple[int, tuple[int, ...]] | None:
        """Returns (epoch, shared_aliases) if (session_id, handle) is resident on device."""
        with self._lock:
            entry = self._entries.get((session_id, int(handle)))
            if entry is None:
                return None
            if entry.shared is not None:
                if entry.shared.tensor is None or entry.shared.ready_event is not None:
                    return None
                return self._session_epochs.get(session_id, 0), (entry.shared.shared_id,)
            if entry.tier != Tier.DEVICE or entry.tensor is None or entry.ready_event is not None:
                return None
            return self._session_epochs.get(session_id, 0), entry.shared_aliases

    @contextlib.contextmanager
    def _locked_flush(self) -> Generator[None]:
        """Holds self._lock, drains pending device flushes before unlocking, and flushes outside the lock."""
        mask = _FlushMask.NONE
        try:
            with self._lock:
                try:
                    yield
                finally:
                    mask = self._pending_flush
                    self._pending_flush = _FlushMask.NONE
        finally:
            if mask:
                _flush_device_cache(mask)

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
                prefetches=self._prefetches,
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
        with self._locked_flush():
            self._spilled_sessions.discard(session_id)
            entry = self._require_entry_locked(key)
            if entry.shared is not None or (entry.read_only and not allow_read_only):
                raise ValueError(f"cannot rebind read-only or shared tensor handle {handle}")
            materialized = self._protect_dependents_locked({key}, {key})
            self._clear_lineage_locked(entry)
            self._unlink_alias_locked(entry)
            for sid in entry.shared_aliases:
                sw = self._shared_by_id.get(sid)
                if sw is not None:
                    sw.alias_handles.discard(key)
            entry.shared_aliases = ()
            entry.version += 1
            if entry.tier == Tier.DEVICE:
                self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            elif entry.tier == Tier.HOST:
                self._release_entry_host_locked(entry)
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
            entry.host_resident = False
            entry.tensor = tensor
            entry.storage_key = skey
            entry.ready_event = None
            self._touch_entry_locked(entry)
            self._acquire_device_bytes_locked(skey, nbytes)
            self._bump_session_epoch_locked(session_id)
            self._invalidate_bound_caches_locked(session_id, (handle,))
            if materialized:
                self._evict_device_for_locked(0)

    def prepare_device_allocation(self, nbytes: int) -> None:
        """Evicts cold handles so a new device allocation of nbytes fits within budget."""
        if nbytes <= 0 or self._config.device_budget_bytes is None:
            return
        with self._locked_flush():
            self._evict_device_for_locked(nbytes)

    def _index_shared_resident_locked(self, shared: _SharedWeight) -> None:
        if shared.tensor is not None:
            self._shared_by_tensor_id.setdefault(id(shared.tensor), set()).add(shared.shared_id)
        if shared.storage_key is not None:
            self._shared_by_storage.setdefault(shared.storage_key, set()).add(shared.shared_id)

    def _unindex_shared_resident_locked(self, shared: _SharedWeight) -> None:
        if shared.tensor is not None:
            tid = id(shared.tensor)
            ids = self._shared_by_tensor_id.get(tid)
            if ids is not None:
                ids.discard(shared.shared_id)
                if not ids:
                    self._shared_by_tensor_id.pop(tid, None)
        if shared.storage_key is not None:
            ids = self._shared_by_storage.get(shared.storage_key)
            if ids is not None:
                ids.discard(shared.shared_id)
                if not ids:
                    self._shared_by_storage.pop(shared.storage_key, None)

    def _store_locked(
        self,
        session_id: str,
        handle: int,
        tensor: torch.Tensor,
        *,
        read_only: bool,
        lineage: Lineage | None,
        pin: bool,
        shared_aliases: Sequence[int],
    ) -> tuple[int, ...]:
        self._spilled_sessions.discard(session_id)
        nbytes = tensor.numel() * tensor.element_size()
        skey = storage_key(tensor)
        key: HandleKey = (session_id, handle)
        alias_list: list[int] = list(dict.fromkeys(shared_aliases))
        if self._shared_by_id:
            if (by_tid := self._shared_by_tensor_id.get(id(tensor))) is not None:
                for sid in by_tid:
                    if sid not in alias_list:
                        alias_list.append(sid)
            if skey is not None and (by_skey := self._shared_by_storage.get(skey)) is not None:
                for sid in by_skey:
                    if sid not in alias_list:
                        alias_list.append(sid)
        aliases = tuple(alias_list)
        for sid in aliases:
            sw = self._shared_by_id.get(sid)
            if sw is not None:
                sw.alias_handles.add(key)
        self._created_seq += 1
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
            shared_aliases=aliases,
            created_seq=self._created_seq,
        )
        self._entries[key] = entry
        self._touch_entry_locked(entry)
        self._acquire_device_bytes_locked(skey, nbytes)
        self._bump_session_epoch_locked(session_id)
        if (
            lineage is not None
            and not read_only
            and nbytes > 0
            and supports_storage_key(tensor.device)
            and not self._is_entry_aliased_locked(entry)
        ):
            self._attach_lineage_locked(entry, lineage)
        return aliases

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
        shared_aliases: Sequence[int] = (),
    ) -> None:
        """Registers a new device tensor handle with optional producer lineage."""
        with self._locked_flush():
            self._store_locked(
                session_id,
                handle,
                tensor,
                read_only=read_only,
                lineage=lineage,
                pin=pin,
                shared_aliases=shared_aliases,
            )
            if enforce_budget:
                self._evict_device_for_locked(0)

    def allocate_handles(
        self,
        session_id: str,
        start: int,
        count: int,
        protected: set[int],
        limit: int,
    ) -> tuple[list[int], int]:
        """Finds count unused handle IDs >= start for session_id under one lock."""
        handles: list[int] = []
        nxt = start
        with self._lock:
            entries = self._entries
            while len(handles) < count:
                while (session_id, nxt) in entries or nxt in protected:
                    nxt += 1
                if nxt >= limit:
                    raise RuntimeError("session tensor handle space exhausted")
                handles.append(nxt)
                nxt += 1
        return handles, nxt

    def store_many(
        self,
        session_id: str,
        entries: Sequence[tuple[int, torch.Tensor, bool, Lineage | None, Sequence[int]]],
        *,
        check_unique: bool = False,
    ) -> tuple[int, list[tuple[int, ...]]]:
        """Registers multiple device tensor handles with optional lineage under one lock."""
        if not entries:
            return self.session_epoch(session_id), []
        stored_aliases: list[tuple[int, ...]] = []
        with self._locked_flush():
            if check_unique:
                for handle, _, _, _, _ in entries:
                    if (session_id, handle) in self._entries:
                        raise ValueError(f"output handle {handle} already exists in session")
            inserted: list[HandleKey] = []
            try:
                for handle, tensor, read_only, lineage, shared_aliases in entries:
                    key: HandleKey = (session_id, handle)
                    if key not in self._entries:
                        inserted.append(key)
                    stored_aliases.append(
                        self._store_locked(
                            session_id,
                            handle,
                            tensor,
                            read_only=read_only,
                            lineage=lineage,
                            pin=False,
                            shared_aliases=shared_aliases,
                        )
                    )
            except BaseException:
                for key in reversed(inserted):
                    self._remove_entry_locked(key)
                raise
            post_epoch = self._session_epochs.get(session_id, 0)
        return post_epoch, stored_aliases

    def store_batch(
        self,
        session_id: str,
        entries: Sequence[tuple[int, torch.Tensor, bool, Sequence[int]]],
    ) -> None:
        """Registers multiple device tensor handles for session_id under one lock."""
        self.store_many(
            session_id,
            [(h, t, ro, None, sa) for h, t, ro, sa in entries],
        )

    def link_aliases(self, session_id: str, handles: Sequence[int]) -> None:
        """Links live handles that may share device storage when raw storage pointers are unavailable."""
        if len(handles) < 2:
            return
        with self._lock:
            self._link_aliases_locked(session_id, handles)

    def store_shared_weight(
        self,
        session_id: str,
        handle: int,
        source: WeightSource,
        device: torch.device,
        *,
        enforce_budget: bool = True,
        pin: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Registers a read-only handle backed by a shared content-addressed weight blob.

        Returns the resident device tensor and the number of bytes read from the
        staged blob (0 when reusing an already-resident shared weight).
        """
        loaded_bytes = 0
        ready_event: torch.cuda.Event | None = None
        wkey = _shared_weight_key(device, source)
        key: HandleKey = (session_id, handle)
        with self._locked_flush():
            self._spilled_sessions.discard(session_id)
            shared = self._shared_weights.get(wkey)
            if shared is not None and shared.tensor is not None:
                dev_tensor = shared.tensor
                ready_event = shared.ready_event
                shared.handles.add(key)
            else:
                self._evict_device_for_locked(source.nbytes)
                dev_tensor = self._load_shared_weight(source, device)
                loaded_bytes = source.nbytes
                skey = storage_key(dev_tensor)
                if shared is None:
                    sid = self._next_shared_id
                    self._next_shared_id += 1
                    shared = _SharedWeight(
                        shared_id=sid,
                        key=wkey,
                        source=source,
                        device=device,
                        nbytes=source.nbytes,
                        tensor=dev_tensor,
                        storage_key=skey,
                        handles={key},
                    )
                    self._shared_weights[wkey] = shared
                    self._shared_by_id[sid] = shared
                else:
                    shared.tensor = dev_tensor
                    shared.storage_key = skey
                    shared.ready_event = None
                    shared.handles.add(key)
                self._index_shared_resident_locked(shared)
                self._acquire_device_bytes_locked(skey, source.nbytes)
            self._created_seq += 1
            self._entries[key] = _HandleEntry(
                key=key,
                device=device,
                shape=source.shape,
                dtype=source.dtype,
                nbytes=source.nbytes,
                tier=Tier.DEVICE,
                tensor=None,
                pin_count=1 if pin else 0,
                read_only=True,
                shared=shared,
                created_seq=self._created_seq,
            )
            if pin:
                shared.pin_count += 1
            self._touch_shared_locked(shared)
            self._bump_session_epoch_locked(session_id)
            if enforce_budget:
                self._evict_device_for_locked(0)
        if ready_event is not None and not ready_event.query():
            ready_event.synchronize()
        return dev_tensor, loaded_bytes

    def prepare_mutation(self, session_id: str, handles: Sequence[int]) -> None:
        """Preserves dependent handles and invalidates lineage before mutating handles in place."""
        if not handles:
            return
        with self._locked_flush():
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
                and self._is_storage_aliased_locked(e.storage_key)
            }
            if skeys:
                mutated.update(
                    e.key for e in self._entries.values()
                    if e.shared is None and e.tier == Tier.DEVICE and e.storage_key in skeys
                )
            for k in list(mutated):
                if (entry := self._entries.get(k)) is not None and entry.alias_group is not None:
                    mutated.update(entry.alias_group)
            materialized = self._protect_dependents_locked(mutated, mutated)
            for key in mutated:
                if (entry := self._entries.get(key)) is not None:
                    self._clear_lineage_locked(entry)
                    entry.version += 1
            mutated_by_session: dict[str, set[int]] = {}
            for sid, h in mutated:
                if sid in self._bound_caches:
                    mutated_by_session.setdefault(sid, set()).add(h)
            for sid, mutated_handles in mutated_by_session.items():
                for cache in self._bound_caches.get(sid, ()):
                    if cache.on_invalidate is not None and not cache.watched_handles.isdisjoint(mutated_handles):
                        cache.on_invalidate()
            if materialized:
                self._evict_device_for_locked(0)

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
            pending_sync: list[tuple[torch.cuda.Event, torch.Tensor]] = []
            with self._locked_flush():
                self._spilled_sessions.discard(session_id)
                entries = [self._require_entry_locked(key) for key in pinned_keys]
                for entry in entries:
                    self._pin_entry_locked(entry)
                try:
                    for entry in entries:
                        resident, event = self._fault_entry_locked(entry)
                        if event is not None:
                            pending_sync.append((event, resident.tensor))
                except BaseException:
                    for entry in entries:
                        self._unpin_entry_locked(entry)
                    raise
            for event, tensor in pending_sync:
                _sync_ready_event(event, tensor)
        try:
            yield
        finally:
            self._unpin_and_enforce(pinned_keys, enforce_on_exit, suppress_enforce_error=False)

    @contextlib.contextmanager
    def call_prefetcher(
        self,
        session_id: str,
        all_handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
        host_handles: frozenset[int] = frozenset(),
    ) -> Generator[CallPrefetcher]:
        """Validates handles and yields a CallPrefetcher that cancels, drains, and unpins on exit."""
        with self._lock:
            self._spilled_sessions.discard(session_id)
            for h in dict.fromkeys(int(h) for h in all_handles):
                self._require_entry_locked((session_id, h))
        pinned: list[HandleKey] = []
        futures: dict[int, concurrent.futures.Future[_PrefetchResult]] = {}
        failed = False
        try:
            yield CallPrefetcher(
                lambda hs, p: self._schedule_prefetch_batch(session_id, hs, p),
                lambda h, p: self._fault_handle(session_id, h, p),
                lambda hs, p: self._unpin_prefetched_handles(session_id, hs, p),
                pinned,
                futures,
                host_handles=host_handles,
                resolve_host=lambda h: self.resolve_host_entry(session_id, h),
            )
        except BaseException:
            failed = True
            raise
        finally:
            if futures:
                for fut in futures.values():
                    fut.cancel()
                concurrent.futures.wait(futures.values())
                futures.clear()
            self._unpin_and_enforce(pinned, enforce_on_exit, suppress_enforce_error=failed)

    def get_resident_entry(self, session_id: str, handle: int) -> ResidentTensor:
        """Returns a handle's device tensor and read-only flag, faulting or rematerializing it if needed."""
        resident, ready_event = self._fault_handle(session_id, int(handle), None, wake_session=True)
        _sync_ready_event(ready_event, resident.tensor)
        return resident

    def get_resident_entries(
        self, session_id: str, handles: Sequence[int]
    ) -> list[ResidentTensor]:
        """Returns resident entries for handles, using one lock pass when all are ready on device."""
        if not handles:
            return []
        missing: list[int] = []
        results: list[ResidentTensor | None] = [None] * len(handles)
        with self._lock:
            self._spilled_sessions.discard(session_id)
            for idx, handle in enumerate(handles):
                entry = self._require_entry_locked((session_id, int(handle)))
                shared = entry.shared
                if shared is not None and shared.tensor is not None and shared.ready_event is None:
                    self._touch_shared_locked(shared)
                    results[idx] = ResidentTensor(tensor=shared.tensor, read_only=entry.read_only)
                elif (
                    shared is None
                    and entry.tier == Tier.DEVICE
                    and entry.ready_event is None
                    and entry.tensor is not None
                ):
                    self._touch_entry_locked(entry)
                    results[idx] = ResidentTensor(tensor=entry.tensor, read_only=entry.read_only)
                else:
                    missing.append(idx)
        for idx in missing:
            results[idx] = self.get_resident_entry(session_id, handles[idx])
        return [entry for entry in results if entry is not None]

    def _schedule_prefetch_batch(
        self,
        session_id: str,
        handles: Sequence[int],
        pinned: list[HandleKey],
    ) -> dict[int, concurrent.futures.Future[_PrefetchResult]]:
        """Pins every handle in handles under one lock, then submits prefetches for paged-out ones."""
        futures: dict[int, concurrent.futures.Future[_PrefetchResult]] = {}
        with self._lock:
            entries = [self._require_entry_locked((session_id, h)) for h in handles]
            to_prefetch: list[tuple[int, HandleKey]] = []
            for h, entry in zip(handles, entries, strict=True):
                self._pin_entry_locked(entry)
                pinned.append(entry.key)
                tier = _entry_tier(entry)
                if tier == Tier.DEVICE:
                    if entry.shared is not None:
                        self._touch_shared_locked(entry.shared)
                    else:
                        self._touch_entry_locked(entry)
                elif tier in (Tier.HOST, Tier.DISK, Tier.BLOB) and entry.device.type not in (
                    "xla",
                    "tpu",
                ):
                    to_prefetch.append((h, entry.key))
            if to_prefetch and self._config.prefetch_ops > 0 and not self._closed:
                if self._prefetch_executor is None:
                    self._prefetch_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="vxpu-prefetch"
                    )
                for h, key in to_prefetch:
                    futures[h] = self._prefetch_executor.submit(self._prefetch_key, key)
        return futures

    def _fault_handle(
        self,
        session_id: str,
        handle: int,
        pinned: list[HandleKey] | None,
        *,
        wake_session: bool = False,
    ) -> _PrefetchResult:
        key: HandleKey = (session_id, int(handle))
        with self._locked_flush():
            if wake_session:
                self._spilled_sessions.discard(session_id)
            entry = self._require_entry_locked(key)
            if pinned is not None:
                self._pin_entry_locked(entry)
                pinned.append(key)
            return self._fault_entry_locked(entry)

    def _unpin_prefetched_handles(self, session_id: str, handles: Sequence[int], pinned: list[HandleKey]) -> None:
        target_keys = {(session_id, int(h)) for h in handles}
        to_unpin = [k for k in pinned if k in target_keys]
        if not to_unpin:
            return
        pinned[:] = [k for k in pinned if k not in target_keys]
        with self._lock:
            for key in to_unpin:
                if (entry := self._entries.get(key)) is not None:
                    self._unpin_entry_locked(entry)

    def _unpin_and_enforce(
        self,
        pinned: Sequence[HandleKey],
        enforce_on_exit: bool,
        suppress_enforce_error: bool,
    ) -> None:
        with self._locked_flush():
            for key in pinned:
                if (entry := self._entries.get(key)) is not None:
                    self._unpin_entry_locked(entry)
                    self._refresh_device_entry_locked(entry)
            if enforce_on_exit:
                try:
                    self._evict_device_for_locked(0)
                except BaseException:
                    if not suppress_enforce_error:
                        raise

    def _get_cuda_transfer_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        dev_idx = device.index if ":" in str(device) else torch.cuda.current_device()
        with self._lock:
            stream = self._cuda_streams.get(dev_idx)
            if stream is None:
                stream = torch.cuda.Stream(device=device)
                self._cuda_streams[dev_idx] = stream
            return stream

    def _prefetch_key(self, key: HandleKey) -> _PrefetchResult:
        """Loads a pinned paged-out handle onto its device on the background transfer worker."""
        is_disk = False
        with self._locked_flush():
            entry = self._require_entry_locked(key)
            if _entry_tier(entry) in (Tier.DEVICE, Tier.DROPPED):
                return self._fault_entry_locked(entry)
            self._evict_device_for_locked(entry.nbytes)
            if entry.shared is not None:
                device, src = entry.shared.device, entry.shared.source
                load_cpu: Callable[[], torch.Tensor] = lambda: self._load_shared_weight(src, device) if device.type == "cpu" else _read_weight_cpu(src)
            elif entry.tier == Tier.DISK:
                assert entry.spill_path is not None
                is_disk = True
                device = entry.device
                path, shape, dtype, nbytes = entry.spill_path, entry.shape, entry.dtype, entry.nbytes
                load_cpu = lambda: _read_tensor_file(path, shape, dtype, nbytes)
            else:
                assert entry.tensor is not None
                device, host_tensor = entry.device, entry.tensor
                clone_for_cpu = entry.host_mmap and device.type == "cpu"
                load_cpu = (lambda: host_tensor.clone()) if clone_for_cpu else (lambda: host_tensor)

        try:
            cpu_tensor = load_cpu()
        except FileNotFoundError:
            if not is_disk:
                raise
            with self._lock:
                entry = self._require_entry_locked(key)
                if _entry_tier(entry) == Tier.DEVICE:
                    self._touch_entry_locked(entry)
                    assert entry.tensor is not None
                    return (
                        ResidentTensor(
                            tensor=entry.tensor,
                            read_only=entry.read_only,
                            shared_weight_ids=entry.shared_aliases,
                        ),
                        entry.ready_event,
                    )
            raise

        dev_tensor, ready_event = _transfer_to_device(
            cpu_tensor, device, self._get_cuda_transfer_stream(device)
        )
        with self._lock:
            return self._commit_device_tensor_locked(
                self._require_entry_locked(key), dev_tensor, ready_event, count_prefetch=True
            )

    def _fault_entry_locked(self, entry: _HandleEntry) -> _PrefetchResult:
        if entry.shared is not None:
            shared = entry.shared
            if shared.tensor is None:
                self._fault_shared_weight_locked(shared)
            else:
                self._touch_shared_locked(shared)
            assert shared.tensor is not None
            return (
                ResidentTensor(
                    tensor=shared.tensor,
                    read_only=entry.read_only,
                    shared_weight_ids=(shared.shared_id,),
                ),
                shared.ready_event,
            )
        if entry.tier != Tier.DEVICE:
            self._fault_to_device_locked(entry)
        else:
            self._touch_entry_locked(entry)
        assert entry.tensor is not None
        return (
            ResidentTensor(
                tensor=entry.tensor,
                read_only=entry.read_only,
                shared_weight_ids=entry.shared_aliases,
            ),
            entry.ready_event,
        )

    def _commit_device_tensor_locked(
        self,
        entry: _HandleEntry,
        dev_tensor: torch.Tensor,
        ready_event: torch.cuda.Event | None,
        *,
        count_prefetch: bool,
    ) -> _PrefetchResult:
        if entry.shared is not None:
            shared = entry.shared
            if shared.tensor is None:
                skey = storage_key(dev_tensor)
                shared.tensor = dev_tensor
                shared.storage_key = skey
                shared.ready_event = ready_event
                self._index_shared_resident_locked(shared)
                self._acquire_device_bytes_locked(skey, shared.nbytes)
                self._faults_from_blob += 1
                if count_prefetch:
                    self._prefetches += 1
                for key in shared.handles:
                    self._bump_session_epoch_locked(key[0])
                    self._invalidate_bound_caches_locked(key[0], (key[1],), content_changed=False)
            self._touch_shared_locked(shared)
            assert shared.tensor is not None
            return (
                ResidentTensor(
                    tensor=shared.tensor,
                    read_only=entry.read_only,
                    shared_weight_ids=(shared.shared_id,),
                ),
                shared.ready_event,
            )
        if entry.tier == Tier.DEVICE:
            self._touch_entry_locked(entry)
            assert entry.tensor is not None
            return (
                ResidentTensor(
                    tensor=entry.tensor,
                    read_only=entry.read_only,
                    shared_weight_ids=entry.shared_aliases,
                ),
                entry.ready_event,
            )
        if entry.tier == Tier.DISK:
            _unlink_quietly(entry.spill_path)
            entry.spill_path = None
            self._disk_bytes -= entry.nbytes
            self._faults_from_disk += 1
        elif entry.tier == Tier.HOST:
            self._release_entry_host_locked(entry)
            self._faults_from_host += 1
        skey = storage_key(dev_tensor)
        entry.tensor = dev_tensor
        entry.storage_key = skey
        entry.ready_event = ready_event
        entry.tier = Tier.DEVICE
        entry.host_resident = False
        self._touch_entry_locked(entry)
        self._acquire_device_bytes_locked(skey, entry.nbytes)
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],), content_changed=False)
        if count_prefetch:
            self._prefetches += 1
        return (
            ResidentTensor(
                tensor=dev_tensor,
                read_only=entry.read_only,
                shared_weight_ids=entry.shared_aliases,
            ),
            ready_event,
        )

    def get_resident(self, session_id: str, handle: int) -> torch.Tensor:
        """Returns a handle's device tensor, faulting it in if it is currently swapped out."""
        return self.get_resident_entry(session_id, handle).tensor

    def tensor_meta(self, session_id: str, handle: int) -> tuple[tuple[int, ...], torch.dtype, int]:
        """Returns (shape, dtype, nbytes) for a handle without faulting swapped tensors onto device."""
        key: HandleKey = (session_id, int(handle))
        with self._lock:
            entry = self._require_entry_locked(key)
            if entry.shared is None and entry.tier == Tier.DEVICE and entry.tensor is not None:
                shape = tuple(entry.tensor.shape)
                dtype = entry.tensor.dtype
                nbytes = entry.tensor.numel() * entry.tensor.element_size()
                return shape, dtype, nbytes
            return entry.shape, entry.dtype, entry.nbytes

    def read_host_tensor(self, session_id: str, handle: int) -> torch.Tensor:
        """Returns a contiguous CPU tensor for a handle from whichever tier currently holds it."""
        key: HandleKey = (session_id, int(handle))
        rematerialized = False
        pinned_entry: _HandleEntry | None = None
        try:
            with self._locked_flush():
                entry = self._require_entry_locked(key)
                self._pin_entry_locked(entry)
                pinned_entry = entry
                shared_source: WeightSource | None = None
                tensor: torch.Tensor | None = None
                ready_event: torch.cuda.Event | None = None
                spill_path: Path | None = None
                if entry.shared is not None:
                    if entry.shared.tensor is not None:
                        tensor = entry.shared.tensor
                        ready_event = entry.shared.ready_event
                    elif entry.shared.host_tensor is not None:
                        tensor = entry.shared.host_tensor
                    else:
                        shared_source = entry.shared.source
                elif entry.tier == Tier.DISK:
                    spill_path = entry.spill_path
                elif entry.tier == Tier.DROPPED:
                    self._spilled_sessions.discard(session_id)
                    self._fault_to_device_locked(entry)
                    rematerialized = True
                    tensor = entry.tensor
                    ready_event = entry.ready_event
                else:
                    tensor = entry.tensor
                    ready_event = entry.ready_event
                shape = entry.shape
                dtype = entry.dtype
                nbytes = entry.nbytes
            if shared_source is not None:
                return _load_weight_tensor(shared_source, torch.device("cpu")).contiguous()
            if spill_path is not None:
                return _read_tensor_file(spill_path, shape, dtype, nbytes)
            assert tensor is not None
            _sync_ready_event(ready_event, tensor)
            return _copy_to_host(tensor)
        finally:
            if pinned_entry is not None:
                with self._locked_flush():
                    if self._entries.get(key) is pinned_entry:
                        self._unpin_entry_locked(pinned_entry)
                        if rematerialized:
                            self._evict_device_for_locked(0)

    def _is_handle_aliased_locked(
        self,
        entry: _HandleEntry,
        target: torch.Tensor,
        target_skey: StorageKey | None,
    ) -> bool:
        if self._is_storage_aliased_locked(target_skey):
            return True
        if entry.alias_group is not None and len(entry.alias_group) > 1:
            return True
        shared = entry.shared
        if shared is not None:
            if len(shared.handles) > 1 or bool(shared.alias_handles):
                return True
        else:
            if any(sid in self._shared_by_id for sid in entry.shared_aliases):
                return True
            if any(sw.tensor is target for sw in self._shared_by_id.values()):
                return True
        alias_set: set[int] = set(entry.shared_aliases) if shared is None else set()
        for other_key, other in self._entries.items():
            if other_key == entry.key:
                continue
            if other.shared is None and other.tier == Tier.DEVICE and other.tensor is target:
                return True
            if alias_set and other.shared_aliases and any(
                sid in alias_set for sid in other.shared_aliases
            ):
                return True
        return False

    def detach_shared_handle(self, session_id: str, handle: int) -> ResidentTensor:
        """Detaches an unaliased sole-reference shared weight into a private resident handle.

        Raises SharedHandleError when the handle's tensor or storage is shared
        with a resident shared weight or another live handle so callers cannot
        mutate other handles in place.
        """
        key: HandleKey = (session_id, int(handle))
        with self._lock:
            entry = self._require_entry_locked(key)
            shared = entry.shared
            target = shared.tensor if shared is not None else entry.tensor
            target_skey = shared.storage_key if shared is not None else entry.storage_key
            assert target is not None
            if self._is_handle_aliased_locked(entry, target, target_skey):
                raise SharedHandleError(
                    f"cannot shard tensor handle {handle} because its storage is "
                    "aliased by another handle or shared weight; clone the tensor first"
                )
            if shared is None:
                return ResidentTensor(
                    tensor=target,
                    read_only=entry.read_only,
                    shared_weight_ids=entry.shared_aliases,
                )
            self._unindex_shared_resident_locked(shared)
            self._shared_weights.pop(shared.key, None)
            self._shared_by_id.pop(shared.shared_id, None)
            shared.handles.discard(key)
            shared.tensor = None
            shared.storage_key = None
            self._clear_shared_host_locked(shared)
            shared.pin_count = 0
            entry.shared = None
            entry.host_resident = False
            entry.tier = Tier.DEVICE
            entry.tensor = target
            entry.storage_key = target_skey
            self._touch_entry_locked(entry)
            self._bump_session_epoch_locked(session_id)
            self._invalidate_bound_caches_locked(session_id, (handle,))
            return ResidentTensor(tensor=target, read_only=entry.read_only)

    def enforce_budgets(self) -> None:
        """Evicts cold unpinned handles until device and host tiers fit within budgets."""
        with self._locked_flush():
            self._evict_device_for_locked(0)
            self._evict_host_for_locked(0)

    def demote_to_host(self, session_id: str, handles: Sequence[int]) -> frozenset[int]:
        """Demotes eligible unpinned, unaliased device handles off device memory."""
        unique = list(dict.fromkeys(int(h) for h in handles))
        if not unique:
            return frozenset()
        demote_keys: set[HandleKey] = {(session_id, h) for h in unique}
        demoted: set[int] = set()
        with self._locked_flush():
            for h in unique:
                entry = self._entries.get((session_id, h))
                if entry is None or entry.pin_count > 0 or entry.nbytes == 0 or not is_swappable_device(entry.device):
                    continue
                if (shared := entry.shared) is not None:
                    if (
                        shared.tensor is not None and shared.pin_count == 0
                        and not self._is_storage_aliased_locked(shared.storage_key)
                        and not shared.alias_handles and shared.handles.issubset(demote_keys)
                    ):
                        self._evict_shared_weight_locked(shared)
                        demoted.update(sh for sid, sh in shared.handles if sid == session_id)
                elif (
                    entry.tier == Tier.DEVICE and entry.tensor is not None
                    and not self._is_entry_aliased_locked(entry) and not entry.shared_aliases
                ):
                    self._evict_from_device_locked(entry)
                    demoted.add(h)
        return frozenset(demoted)

    def spill_session(self, session_id: str, *, to_disk: bool = False) -> int:
        """Evicts unpinned cold handles in session_id from device to host, disk, blob, or dropped."""
        spilled = 0
        with self._locked_flush():
            session_entries = [e for k, e in self._entries.items() if k[0] == session_id]
            if session_entries and not any(e.pin_count > 0 for e in session_entries):
                self._spilled_sessions.add(session_id)
                self._invalidate_bound_caches_locked(session_id)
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
                        self._evict_shared_weight_locked(shared)
                        spilled += 1
                    continue
                if entry.tier == Tier.DEVICE:
                    if not is_swappable_device(entry.device) or self._is_entry_aliased_locked(entry):
                        continue
                    self._evict_from_device_locked(entry, to_disk=to_disk)
                    spilled += 1
                elif to_disk and entry.tier == Tier.HOST and not entry.host_mmap:
                    if self._should_rematerialize_locked(entry, to_disk=True):
                        self._drop_entry_locked(entry)
                    else:
                        self._evict_to_disk_locked(entry)
                    spilled += 1
        return spilled

    def free_handles(self, session_id: str, handles: Sequence[int]) -> int:
        """Removes the specified handles across all tiers after protecting surviving dependents."""
        freed = 0
        with self._locked_flush():
            self._spilled_sessions.discard(session_id)
            free_keys: set[HandleKey] = {
                (session_id, int(h))
                for h in handles
                if (session_id, int(h)) in self._entries
            }
            if not free_keys:
                return 0
            materialized = self._protect_dependents_locked(free_keys, free_keys)
            if any(key in self._bound_handle_refs for key in free_keys):
                self._invalidate_bound_caches_locked(session_id, [k[1] for k in free_keys])
            for key in free_keys:
                if self._remove_entry_locked(key):
                    freed += 1
            if freed:
                self._bump_session_epoch_locked(session_id)
            if materialized:
                self._evict_device_for_locked(0)
        return freed

    def free_session(self, session_id: str) -> int:
        """Removes all handles belonging to session_id across all tiers and deletes spill files."""
        with self._lock:
            self._spilled_sessions.discard(session_id)
            for cache in self._bound_caches.pop(session_id, ()):
                cache.invalidate()
            for key in [k for k in self._bound_handle_refs if k[0] == session_id]:
                del self._bound_handle_refs[key]
            keys = [key for key in self._entries if key[0] == session_id]
            freed = sum(1 for key in keys if self._remove_entry_locked(key))
            self._session_epochs.pop(session_id, None)
            return freed

    def close(self) -> None:
        """Releases all tracked handles across every tier and cleans up owned spill directories."""
        with self._lock:
            self._closed = True
            executor = self._prefetch_executor
            self._prefetch_executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            self._cuda_streams.clear()
            for caches in self._bound_caches.values():
                for cache in caches:
                    cache.invalidate()
            self._bound_caches.clear()
            self._bound_handle_refs.clear()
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
        group = lineage.group
        if group is None:
            group = LineageGroup(inputs=lineage.inputs)
        if group.invalidated:
            return
        if not group.attached:
            inputs: list[_HandleEntry] = []
            for inp_handle, expected_version in group.inputs:
                inp = self._entries.get((session_id, inp_handle))
                if inp is None or inp.version != expected_version:
                    group.invalidated = True
                    return
                inputs.append(inp)
            group.session_id = session_id
            group.attached = True
            for inp in inputs:
                inp.dependent_groups.add(group)
        elif group.session_id != session_id:
            raise ValueError(
                f"lineage group belongs to session {group.session_id!r}, not {session_id!r}"
            )
        entry.lineage = lineage
        entry.lineage_group = group
        group.outputs.add(entry.key)
        self._lineage_entries += 1

    def _detach_lineage_group_locked(self, group: LineageGroup) -> None:
        if not group.attached:
            return
        group.attached = False
        session_id = group.session_id
        for inp_handle, _ in group.inputs:
            if (inp := self._entries.get((session_id, inp_handle))) is not None:
                inp.dependent_groups.discard(group)

    def _clear_lineage_locked(self, entry: _HandleEntry) -> None:
        if entry.lineage is None:
            return
        group = entry.lineage_group
        entry.lineage = None
        entry.lineage_group = None
        self._lineage_entries -= 1
        if group is not None:
            group.outputs.discard(entry.key)
            group.dropped_outputs.discard(entry.key)
            if not group.outputs:
                self._detach_lineage_group_locked(group)

    def _protect_dependents_locked(
        self,
        source_keys: set[HandleKey],
        skip_keys: set[HandleKey],
    ) -> bool:
        """Detaches materialized dependents and rematerializes dropped dependents before mutation or free."""
        affected_groups: set[LineageGroup] = set()
        for key in source_keys:
            if (src := self._entries.get(key)) is not None and src.dependent_groups:
                affected_groups.update(src.dependent_groups)
        if not affected_groups:
            return False
        dep_keys = {
            d
            for group in affected_groups
            for d in group.outputs
            if d not in skip_keys
        }
        if not dep_keys:
            for group in affected_groups:
                group.invalidated = True
            return False
        # Clear lineage on materialized dependents first so later evictions cannot drop them.
        dropped_keys: list[HandleKey] = []
        for dep_key in dep_keys:
            dep = self._entries.get(dep_key)
            if dep is None:
                continue
            if dep.tier != Tier.DROPPED:
                self._clear_lineage_locked(dep)
            else:
                dropped_keys.append(dep_key)
        materialized = False
        if dropped_keys:
            def created_order(key: HandleKey) -> int:
                entry = self._entries.get(key)
                return entry.created_seq if entry is not None else 0

            # Ascending creation sequence visits parents before children regardless of handle IDs.
            for dep_key in sorted(dropped_keys, key=created_order):
                if (dep := self._entries.get(dep_key)) is None:
                    continue
                if dep.tier == Tier.DROPPED:
                    self._fault_to_device_locked(dep)
                    materialized = True
                self._clear_lineage_locked(dep)
        for group in affected_groups:
            group.invalidated = True
        return materialized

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

    def _is_entry_aliased_locked(self, entry: _HandleEntry) -> bool:
        if self._is_storage_aliased_locked(entry.storage_key):
            return True
        return entry.alias_group is not None and len(entry.alias_group) > 1

    def _link_aliases_locked(self, session_id: str, handles: Sequence[int]) -> None:
        entries: list[_HandleEntry] = []
        seen: set[HandleKey] = set()
        for raw_h in handles:
            key: HandleKey = (session_id, int(raw_h))
            if key in seen:
                continue
            seen.add(key)
            entry = self._entries.get(key)
            if (
                entry is not None
                and entry.shared is None
                and entry.tier == Tier.DEVICE
                and entry.storage_key is None
            ):
                entries.append(entry)
        if len(entries) < 2 or all(entry.read_only for entry in entries):
            return
        merged: set[HandleKey] = set()
        for entry in entries:
            if entry.alias_group is not None:
                merged.update(entry.alias_group)
            else:
                merged.add(entry.key)
        for key in merged:
            if (member := self._entries.get(key)) is not None:
                member.alias_group = merged

    def _unlink_alias_locked(self, entry: _HandleEntry) -> None:
        group = entry.alias_group
        if group is None:
            return
        entry.alias_group = None
        group.discard(entry.key)
        if len(group) == 1:
            remaining_key = next(iter(group))
            group.clear()
            if (remaining := self._entries.get(remaining_key)) is not None:
                remaining.alias_group = None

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
            entry.ready_event = None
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
        self._unlink_alias_locked(entry)
        for sid in entry.shared_aliases:
            sw = self._shared_by_id.get(sid)
            if sw is not None:
                sw.alias_handles.discard(key)
        entry.shared_aliases = ()
        if entry.shared is not None:
            shared = entry.shared
            if entry.pin_count > 0:
                shared.pin_count = max(0, shared.pin_count - entry.pin_count)
            shared.handles.discard(key)
            if not shared.handles:
                self._shared_weights.pop(shared.key, None)
                self._shared_by_id.pop(shared.shared_id, None)
                if shared.tensor is not None:
                    self._unindex_shared_resident_locked(shared)
                    self._release_device_bytes_locked(shared.storage_key, shared.nbytes)
                    shared.tensor = None
                    shared.storage_key = None
                self._clear_shared_host_locked(shared)
            return True
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
        elif entry.tier == Tier.HOST:
            self._release_entry_host_locked(entry)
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
                and not self._is_entry_aliased_locked(entry)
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
        if (
            max_depth <= 0
            or entry.shared is not None
            or entry.read_only
            or entry.lineage is None
            or self._is_entry_aliased_locked(entry)
        ):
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
                (
                    1 + desc_height(d)
                    for g in (cur.dependent_groups if cur else ())
                    for d in g.dropped_outputs
                    if (de := self._entries.get(d)) and de.tier == Tier.DROPPED
                ),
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
            self._pending_flush |= _flush_for_device(entry.device)
        else:
            self._host_bytes -= entry.nbytes
        entry.ready_event = None
        entry.tensor = None
        entry.tier = Tier.DROPPED
        if entry.lineage_group is not None:
            entry.lineage_group.dropped_outputs.add(entry.key)
        self._evictions_by_drop += 1
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],), content_changed=False)

    def _evict_device_for_locked(self, needed_bytes: int) -> None:
        budget = self._config.device_budget_bytes
        if budget is None or self._device_bytes + needed_bytes <= budget:
            return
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
                self._evict_shared_weight_locked(next_shared)
                next_shared = self._next_evictable_shared_locked(shared_it)
            else:
                assert next_entry is not None
                self._evict_from_device_locked(next_entry)
                next_entry = self._next_evictable_entry_locked(entry_it)

    def _evict_host_for_locked(self, needed_bytes: int) -> None:
        budget = self._config.host_budget_bytes
        if budget is None or self._host_bytes + needed_bytes <= budget:
            return
        for entry in list(self._entries.values()):
            if self._host_bytes + needed_bytes <= budget:
                break
            if entry.shared is not None or entry.tier != Tier.HOST or entry.pin_count > 0 or entry.nbytes == 0 or entry.host_resident or entry.host_mmap:
                continue
            if self._should_rematerialize_locked(entry, to_disk=True):
                self._drop_entry_locked(entry)
            else:
                self._evict_to_disk_locked(entry)

    def _evict_shared_weight_locked(self, shared: _SharedWeight) -> None:
        assert shared.tensor is not None
        self._unindex_shared_resident_locked(shared)
        self._release_device_bytes_locked(shared.storage_key, shared.nbytes)
        shared.tensor = None
        shared.storage_key = None
        shared.ready_event = None
        self._pending_flush |= _flush_for_device(shared.device)
        self._clean_evictions += 1
        for key in shared.handles:
            self._bump_session_epoch_locked(key[0])
            self._invalidate_bound_caches_locked(key[0], (key[1],), content_changed=False)

    def _fault_shared_weight_locked(self, shared: _SharedWeight) -> None:
        self._evict_device_for_locked(shared.nbytes)
        dev_tensor = self._load_shared_weight(shared.source, shared.device)
        skey = storage_key(dev_tensor)
        shared.tensor = dev_tensor
        shared.storage_key = skey
        shared.ready_event = None
        self._index_shared_resident_locked(shared)
        self._acquire_device_bytes_locked(skey, shared.nbytes)
        self._touch_shared_locked(shared)
        self._faults_from_blob += 1
        for key in shared.handles:
            self._bump_session_epoch_locked(key[0])
            self._invalidate_bound_caches_locked(key[0], (key[1],), content_changed=False)

    def _evict_from_device_locked(self, entry: _HandleEntry, *, to_disk: bool = False) -> None:
        assert entry.tier == Tier.DEVICE and entry.tensor is not None
        if self._should_rematerialize_locked(entry, to_disk=to_disk):
            self._drop_entry_locked(entry)
            return
        _sync_evict_event(entry)
        host_budget = self._config.host_budget_bytes
        if to_disk or (host_budget is not None and entry.nbytes > host_budget):
            self._evict_to_disk_locked(entry)
            return
        self._evict_host_for_locked(entry.nbytes)
        host_tensor = _copy_to_host(entry.tensor)
        self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
        entry.storage_key = None
        entry.tensor = host_tensor
        entry.tier = Tier.HOST
        self._pending_flush |= _flush_for_device(entry.device)
        self._entries.move_to_end(entry.key)
        self._host_bytes += entry.nbytes
        self._evictions_to_host += 1
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],), content_changed=False)

    def _evict_to_disk_locked(self, entry: _HandleEntry) -> None:
        assert entry.tier in (Tier.DEVICE, Tier.HOST) and entry.tensor is not None
        _sync_evict_event(entry)
        spill_path = self._ensure_spill_root_locked() / f"swap_{self._next_spill_seq}.bin"
        self._next_spill_seq += 1
        _write_tensor_file(entry.tensor, spill_path)
        if entry.tier == Tier.DEVICE:
            self._release_device_bytes_locked(entry.storage_key, entry.nbytes)
            entry.storage_key = None
            self._pending_flush |= _flush_for_device(entry.device)
        else:
            self._host_bytes -= entry.nbytes
        entry.tensor = None
        entry.spill_path = spill_path
        entry.tier = Tier.DISK
        self._disk_bytes += entry.nbytes
        self._evictions_to_disk += 1
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],), content_changed=False)

    def _rematerialize_to_device_locked(self, entry: _HandleEntry) -> None:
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

        for inp in input_entries:
            self._pin_entry_locked(inp)
        try:
            input_tensors: list[torch.Tensor] = []
            for inp in input_entries:
                resident, event = self._fault_entry_locked(inp)
                _sync_ready_event(event, resident.tensor)
                input_tensors.append(resident.tensor)
            self._evict_device_for_locked(entry.nbytes)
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
        entry.tensor, entry.storage_key, entry.ready_event = dev_tensor, skey, None
        entry.shape, entry.dtype, entry.nbytes, entry.tier = (
            tuple(dev_tensor.shape), dev_tensor.dtype, nbytes, Tier.DEVICE
        )
        if entry.lineage_group is not None:
            entry.lineage_group.dropped_outputs.discard(entry.key)
        self._touch_entry_locked(entry)
        self._acquire_device_bytes_locked(skey, nbytes)
        self._bump_session_epoch_locked(entry.key[0])
        self._invalidate_bound_caches_locked(entry.key[0], (entry.key[1],), content_changed=False)
        self._rematerializations += 1
        # Keep the target resident while evicting any temporary input pressure.
        self._pin_entry_locked(entry)
        try:
            self._evict_device_for_locked(0)
        finally:
            self._unpin_entry_locked(entry)

    def _fault_to_device_locked(self, entry: _HandleEntry) -> None:
        if entry.tier == Tier.DROPPED:
            self._rematerialize_to_device_locked(entry)
            return
        self._evict_device_for_locked(entry.nbytes)
        if entry.tier == Tier.DISK:
            assert entry.spill_path is not None
            src = _read_tensor_file(entry.spill_path, entry.shape, entry.dtype, entry.nbytes)
        else:
            assert entry.tier == Tier.HOST and entry.tensor is not None
            src = entry.tensor.clone() if (entry.host_mmap and entry.device.type == "cpu") else entry.tensor
        dev_tensor = _to_device(src, entry.device)
        self._commit_device_tensor_locked(entry, dev_tensor, None, count_prefetch=False)
