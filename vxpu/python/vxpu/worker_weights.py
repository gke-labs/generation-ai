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

"""Staged safetensors weight loading and read-only op-aliasing checks for TensorWorker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import functools
import io
import json
import math
import os
import re
import struct
import threading
from typing import Protocol, TypeGuard, cast
import weakref

import torch

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_HEADER_BYTES = 128 * 1024 * 1024

SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


@dataclass(frozen=True)
class ShardSpec:
    """Identifies one locally staged safetensors blob file."""

    sha256: str
    filename: str = ""


@dataclass(frozen=True)
class _TensorEntry:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True)
class OpAliasSpec:
    """Argument positions and keyword names that mutate or alias into returns."""

    write_positions: frozenset[int]
    write_kwargs: frozenset[str]
    view_positions: frozenset[int]
    view_kwargs: frozenset[str]


def validate_sha256(sha256: str) -> None:
    """Validates that sha256 is 64 lowercase hexadecimal characters."""
    if not _SHA256_RE.match(sha256):
        raise ValueError(f"invalid shard sha256 {sha256!r}: must be 64 lowercase hex digits")


def _parse_tensor_entry(name: str, raw: object, data_size: int, label: str) -> _TensorEntry:
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: metadata for tensor {name!r} must be a JSON object")
    meta = cast(dict[str, object], raw)
    dtype_name = meta.get("dtype")
    if not isinstance(dtype_name, str) or dtype_name not in SAFETENSORS_DTYPES:
        raise ValueError(f"{label}: tensor {name!r} has unsupported dtype {dtype_name!r}")
    dtype = SAFETENSORS_DTYPES[dtype_name]

    raw_shape = meta.get("shape")
    if not isinstance(raw_shape, list):
        raise ValueError(f"{label}: tensor {name!r} shape must be a list of non-negative integers")
    dims: list[int] = []
    for dim in cast(list[object], raw_shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"{label}: tensor {name!r} has invalid dimension {dim!r}")
        dims.append(dim)
    shape = tuple(dims)

    raw_offsets = meta.get("data_offsets")
    if not isinstance(raw_offsets, list):
        raise ValueError(f"{label}: tensor {name!r} data_offsets must be a 2-element list")
    offsets = cast(list[object], raw_offsets)
    if len(offsets) != 2:
        raise ValueError(f"{label}: tensor {name!r} data_offsets must have length 2")
    start, end = offsets[0], offsets[1]
    if isinstance(start, bool) or not isinstance(start, int) or isinstance(end, bool) or not isinstance(end, int):
        raise ValueError(f"{label}: tensor {name!r} data_offsets must be integers")
    if start < 0 or end < start or end > data_size:
        raise ValueError(f"{label}: tensor {name!r} data_offsets [{start}, {end}] out of range (0..{data_size})")

    expected_bytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if end - start != expected_bytes:
        raise ValueError(
            f"{label}: tensor {name!r} byte length {end - start} does not match "
            f"shape {list(shape)} and dtype {dtype_name} (expected {expected_bytes})"
        )
    return _TensorEntry(name=name, dtype=dtype, shape=shape, start=start, end=end)


def _parse_safetensors_header(
    f: io.BufferedReader, file_size: int, label: str
) -> tuple[int, list[_TensorEntry]]:
    if file_size < 8:
        raise ValueError(f"{label}: truncated safetensors file ({file_size} bytes)")
    len_bytes = f.read(8)
    if len(len_bytes) != 8:
        raise ValueError(f"{label}: failed to read safetensors header length")
    (header_len,) = struct.unpack("<Q", len_bytes)
    if header_len == 0 or header_len > _MAX_HEADER_BYTES or 8 + header_len > file_size:
        raise ValueError(f"{label}: invalid safetensors header length {header_len} for {file_size}-byte file")
    header_bytes = f.read(header_len)
    if len(header_bytes) != header_len:
        raise ValueError(f"{label}: truncated safetensors header")
    try:
        parsed: object = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{label}: invalid safetensors header JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"{label}: safetensors header must be a JSON object")

    data_start = 8 + header_len
    data_size = file_size - data_start
    entries: list[_TensorEntry] = []
    for key, val in cast(dict[object, object], parsed).items():
        if not isinstance(key, str):
            raise ValueError(f"{label}: safetensors header key must be a string")
        if key == "__metadata__":
            continue
        entries.append(_parse_tensor_entry(key, val, data_size, label))
    return data_start, entries


def _read_tensor_from_file(
    f: io.BufferedReader,
    data_start: int,
    entry: _TensorEntry,
    device: torch.device,
    label: str,
) -> torch.Tensor:
    nbytes = entry.end - entry.start
    if nbytes == 0:
        return torch.empty(entry.shape, dtype=entry.dtype, device=device)
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    f.seek(data_start + entry.start)
    pos = 0
    while pos < nbytes:
        n = f.readinto(mv[pos:])
        if not n:
            raise ValueError(f"{label}: unexpected EOF reading tensor {entry.name!r}")
        pos += n
    cpu_tensor = torch.frombuffer(buf, dtype=entry.dtype).reshape(entry.shape)
    return cpu_tensor.to(device=device)


class WeightCache:
    """Weakly caches immutable loaded weights across sessions sharing a device."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tensors: weakref.WeakValueDictionary[tuple[str, str, str], torch.Tensor] = (
            weakref.WeakValueDictionary()
        )

    def load_shards(
        self,
        blob_dir: str,
        shards: Sequence[ShardSpec],
        names: Sequence[str],
        device: torch.device,
    ) -> list[tuple[str, torch.Tensor]]:
        """Reads requested tensors from staged safetensors shards onto device."""
        if not shards:
            raise ValueError("shards is required")
        deduped: list[ShardSpec] = []
        seen_shas: set[str] = set()
        for shard in shards:
            validate_sha256(shard.sha256)
            if shard.sha256 not in seen_shas:
                seen_shas.add(shard.sha256)
                deduped.append(shard)

        wanted: set[str] | None = None
        if names:
            wanted = set()
            for name in names:
                if not name:
                    raise ValueError("weight tensor name must not be empty")
                wanted.add(name)

        device_key = str(device)
        loaded: dict[str, torch.Tensor] = {}
        seen_names: set[str] = set()
        for shard in deduped:
            path = os.path.join(blob_dir, shard.sha256)
            label = shard.filename or shard.sha256
            if not os.path.isfile(path):
                raise FileNotFoundError(f"staged weight shard {label} ({shard.sha256}) not found in {blob_dir}")
            file_size = os.path.getsize(path)
            with open(path, "rb") as f:
                data_start, entries = _parse_safetensors_header(f, file_size, label)
                for entry in entries:
                    if entry.name in seen_names:
                        raise ValueError(f"duplicate tensor {entry.name!r} across shards")
                    seen_names.add(entry.name)
                    if wanted is not None and entry.name not in wanted:
                        continue
                    cache_key = (device_key, shard.sha256, entry.name)
                    with self._lock:
                        cached = self._tensors.get(cache_key)
                    if cached is not None:
                        loaded[entry.name] = cached
                        continue
                    tensor = _read_tensor_from_file(f, data_start, entry, device, label)
                    with self._lock:
                        loaded[entry.name] = self._tensors.setdefault(cache_key, tensor)

        if wanted is not None:
            missing = sorted(wanted - loaded.keys())
            if missing:
                raise KeyError(f"weight tensor(s) not found in staged shards: {', '.join(missing)}")
        if not loaded:
            raise ValueError("staged shards contain no weight tensors")
        return sorted(loaded.items(), key=lambda item: item[0])


class _AliasInfo(Protocol):
    is_write: bool
    before_set: set[str]
    after_set: set[str]


class _SchemaArg(Protocol):
    name: str
    alias_info: _AliasInfo | None


class _Schema(Protocol):
    arguments: Sequence[_SchemaArg]
    returns: Sequence[_SchemaArg]


class _OverloadProto(Protocol):
    _schema: _Schema


class _PacketProto(Protocol):
    def overloads(self) -> list[str]: ...


def _is_overload(obj: object) -> TypeGuard[_OverloadProto]:
    return isinstance(obj, torch._ops.OpOverload)  # pyright: ignore[reportPrivateUsage]


def _is_packet(obj: object) -> TypeGuard[_PacketProto]:
    return isinstance(obj, torch._ops.OpOverloadPacket)  # pyright: ignore[reportPrivateUsage]


@functools.lru_cache(maxsize=512)
def inspect_op_aliasing(op: Callable[..., object]) -> OpAliasSpec:
    """Extracts writable and view-aliased argument positions and names from a PyTorch op schema."""
    overloads: list[_OverloadProto] = []
    if _is_overload(op):
        overloads.append(op)
    elif _is_packet(op):
        for ov_name in op.overloads():
            ov: object = getattr(op, ov_name, None)
            if _is_overload(ov):
                overloads.append(ov)

    write_pos: set[int] = set()
    write_kw: set[str] = set()
    view_pos: set[int] = set()
    view_kw: set[str] = set()
    for ov in overloads:
        schema = ov._schema  # pyright: ignore[reportPrivateUsage]
        ret_sets: set[str] = set()
        for ret in schema.returns:
            if ret.alias_info is not None:
                ret_sets.update(ret.alias_info.before_set)
                ret_sets.update(ret.alias_info.after_set)
        for idx, arg in enumerate(schema.arguments):
            alias = arg.alias_info
            if alias is None:
                continue
            if alias.is_write:
                write_pos.add(idx)
                write_kw.add(arg.name)
            elif (alias.before_set | alias.after_set) & ret_sets:
                view_pos.add(idx)
                view_kw.add(arg.name)
    return OpAliasSpec(
        write_positions=frozenset(write_pos),
        write_kwargs=frozenset(write_kw),
        view_positions=frozenset(view_pos),
        view_kwargs=frozenset(view_kw),
    )
