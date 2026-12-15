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

"""gRPC remote tensor worker for vXPU passthrough execution.

The worker process runs under vxpu-agent supervision and serves the TensorWorker
gRPC API over the agent-assigned endpoint. Each session owns tables of tensors
and straight-line op-graph functions on its target device (CUDA, XLA/TPU, or
CPU) and executes torch.ops.aten and torch.ops.vxpu operators under
torch.no_grad().
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent import futures
import contextlib
import ctypes
from dataclasses import dataclass, field, replace
import gc
import importlib
import io
import json
import math
import os
import re
import struct
import threading
import time
from typing import Protocol, TypeGuard, TypeVar
import uuid

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
import torch

from . import mtls, worker_memory, worker_pb2, worker_pb2_grpc, xla_runtime

MAX_MESSAGE_BYTES: int = 1024 * 1024 * 1024

_OP_SEGMENT_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_]+$")
_SHA256_RE: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
_MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024
_ALLOWED_OP_NAMESPACES: tuple[str, ...] = ("aten", "vxpu")
_vxpu_ops_loaded: bool = False
_vxpu_ops_lock = threading.Lock()
_T = TypeVar("_T")

_DTYPES: dict[str, torch.dtype] = {
    name: val for name, val in vars(torch).items() if isinstance(val, torch.dtype)
}
_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}
_MEMORY_FORMATS: dict[str, torch.memory_format] = {
    name: val for name, val in vars(torch).items() if isinstance(val, torch.memory_format)
}
_LAYOUTS: dict[str, torch.layout] = {
    name: val for name, val in vars(torch).items() if isinstance(val, torch.layout)
}


def dtype_to_name(dtype: torch.dtype) -> str:
    """Returns the canonical PyTorch dtype name without the 'torch.' prefix."""
    return str(dtype).removeprefix("torch.")


def _lookup(table: dict[str, _T], kind: str, name: str) -> _T:
    val = table.get(name)
    if val is None:
        raise ValueError(f"unknown torch {kind} {name!r}")
    return val


def resolve_dtype(name: str) -> torch.dtype:
    """Resolves a PyTorch dtype name without the 'torch.' prefix."""
    return _lookup(_DTYPES, "dtype", name)


def xla_step_barrier(*, wait: bool = True) -> None:
    """Triggers a PyTorch/XLA step barrier via torch_xla.sync."""
    xla_runtime.sync(wait=wait)


def sync_device(device: torch.device, *, wait: bool = True) -> None:
    """Triggers an execution barrier on device when required by its backend."""
    if device.type == "xla":
        xla_runtime.sync(wait=wait)
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def resolve_device(device_str: str) -> torch.device:
    """Validates and resolves a requested PyTorch device string."""
    if xla_runtime.is_xla_device_name(device_str):
        return xla_runtime.resolve_device(device_str)
    try:
        device = torch.device(device_str)
    except (RuntimeError, ValueError) as e:
        raise ValueError(f"invalid device {device_str!r}: {e}") from e
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is not available")
        idx = device.index if ":" in device_str else torch.cuda.current_device()
        count = torch.cuda.device_count()
        if idx < 0 or idx >= count:
            raise ValueError(f"CUDA device index {idx} out of range (available: {count})")
        return torch.device("cuda", idx)
    raise ValueError(f"unsupported device type {device.type!r}; expected cpu, cuda, xla, or tpu")


class _ReadOnlyTensorError(Exception):
    """Raised when an operator attempts to mutate a read-only tensor handle in place."""


class _AliasInfo(Protocol):
    is_write: bool


class _SchemaType(Protocol):
    def kind(self) -> str: ...


class _SchemaArgument(Protocol):
    name: str
    kwarg_only: bool
    alias_info: _AliasInfo | None
    type: _SchemaType

    def has_default_value(self) -> bool: ...


class _SchemaReturn(Protocol):
    alias_info: _AliasInfo | None


class _FunctionSchema(Protocol):
    arguments: Sequence[_SchemaArgument]
    returns: Sequence[_SchemaReturn]


class _OpOverload(Protocol):
    _schema: _FunctionSchema

    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _OpPacket(Protocol):
    def overloads(self) -> list[str]: ...
    def __call__(self, *args: object, **kwargs: object) -> object: ...


def _is_op_packet(obj: object) -> TypeGuard[_OpPacket]:
    return isinstance(obj, torch._ops.OpOverloadPacket)  # pyright: ignore[reportPrivateUsage]


def _is_op_overload(obj: object) -> TypeGuard[_OpOverload]:
    return isinstance(obj, torch._ops.OpOverload)  # pyright: ignore[reportPrivateUsage]


def _ensure_vxpu_ops_loaded() -> None:
    """Imports vxpu.ops once so torch.ops.vxpu custom operators are registered."""
    global _vxpu_ops_loaded
    if _vxpu_ops_loaded:
        return
    with _vxpu_ops_lock:
        if not _vxpu_ops_loaded:
            importlib.import_module(".ops", __package__)
            _vxpu_ops_loaded = True


def _resolve_op_in_namespaces(
    op_name: str,
    allowed_namespaces: tuple[str, ...],
) -> Callable[..., object]:
    parts = op_name.split(".")
    if len(parts) not in (2, 3) or parts[0] not in allowed_namespaces:
        allowed = " or ".join(f"{ns}.<op>[.<overload>]" for ns in allowed_namespaces)
        raise ValueError(f"unsupported operator {op_name!r}; expected {allowed}")
    for seg in parts[1:]:
        if not seg or not _OP_SEGMENT_RE.match(seg):
            raise ValueError(f"invalid operator segment {seg!r} in {op_name!r}")
    ns_name = parts[0]
    if ns_name == "vxpu":
        _ensure_vxpu_ops_loaded()
    ns_obj: object = getattr(torch.ops, ns_name)
    packet: object = getattr(ns_obj, parts[1], None)
    if not _is_op_packet(packet):
        raise ValueError(f"unknown {ns_name} operator {op_name!r}")
    if len(parts) == 2:
        return packet
    if parts[2] not in packet.overloads():
        raise ValueError(f"unknown {ns_name} overload {op_name!r}")
    overload: object = getattr(packet, parts[2], None)
    if not _is_op_overload(overload):
        raise ValueError(f"unknown {ns_name} overload {op_name!r}")
    return overload


def resolve_aten_op(op_name: str) -> Callable[..., object]:
    """Resolves an operator named 'aten.<op>' or 'aten.<op>.<overload>' under torch.ops.aten."""
    return _resolve_op_in_namespaces(op_name, ("aten",))


def resolve_op(op_name: str) -> Callable[..., object]:
    """Resolves an operator under torch.ops.aten or torch.ops.vxpu."""
    return _resolve_op_in_namespaces(op_name, _ALLOWED_OP_NAMESPACES)


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Copies a tensor to contiguous host memory and returns raw little-endian bytes."""
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
    if nbytes == 0:
        return b""
    return ctypes.string_at(cpu_tensor.data_ptr(), nbytes)


def _validated_tensor_nbytes(
    data: bytes,
    shape: Sequence[int],
    dtype_name: str,
) -> tuple[torch.dtype, tuple[int, ...], int]:
    dtype = resolve_dtype(dtype_name)
    dims = tuple(int(d) for d in shape)
    if any(d < 0 for d in dims):
        raise ValueError(f"tensor shape {list(dims)} must not contain negative dimensions")
    numel = math.prod(dims)
    elem_size = torch.empty((), dtype=dtype).element_size()
    expected_bytes = numel * elem_size
    if len(data) != expected_bytes:
        raise ValueError(
            f"tensor byte length {len(data)} does not match shape {list(dims)} "
            f"and dtype {dtype_name!r} (expected {expected_bytes} bytes)"
        )
    return dtype, dims, expected_bytes


def bytes_to_tensor(
    data: bytes,
    shape: Sequence[int],
    dtype_name: str,
    device: torch.device,
) -> torch.Tensor:
    """Materializes a tensor on device from contiguous raw bytes, shape, and dtype name."""
    dtype, dims, expected_bytes = _validated_tensor_nbytes(data, shape, dtype_name)
    if expected_bytes == 0:
        return torch.empty(dims, dtype=dtype, device=device)
    buf = bytearray(data)
    cpu_tensor = torch.frombuffer(buf, dtype=dtype).reshape(dims)
    return cpu_tensor.to(device=device)


def _new_function_table() -> dict[int, _CompiledFunction]:
    return {}


def _is_object_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_str_object_dict(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _collect_tensors(value: object, out: list[torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif _is_object_tuple(value) or _is_object_list(value):
        for item in value:
            _collect_tensors(item, out)


def _contains_read_only(value: object, ro_ids: set[int]) -> bool:
    if isinstance(value, torch.Tensor):
        return id(value) in ro_ids
    if _is_object_tuple(value) or _is_object_list(value):
        return any(_contains_read_only(item, ro_ids) for item in value)
    return False


def _schema_matches_call(
    schema: _FunctionSchema,
    args: Sequence[object],
    kwargs: Mapping[str, object],
) -> bool:
    pos_params = [a for a in schema.arguments if not a.kwarg_only]
    if len(args) > len(pos_params):
        return False
    by_name = {a.name: a for a in schema.arguments}
    for k in kwargs:
        if k not in by_name:
            return False
    for idx, val in enumerate(args):
        kind = pos_params[idx].type.kind()
        if isinstance(val, torch.Tensor) and kind == "ListType":
            return False
        if (_is_object_list(val) or _is_object_tuple(val)) and kind == "TensorType":
            return False
    provided = {pos_params[i].name for i in range(len(args))} | set(kwargs.keys())
    for param in schema.arguments:
        if param.name not in provided and not param.has_default_value():
            return False
    return True


def _get_op_schema(op: _OpOverload) -> _FunctionSchema:
    return op._schema  # pyright: ignore[reportPrivateUsage]


def _candidate_schemas(
    op_fn: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
) -> list[_FunctionSchema]:
    if _is_op_overload(op_fn):
        return [_get_op_schema(op_fn)]
    if _is_op_packet(op_fn):
        all_schemas: list[_FunctionSchema] = []
        for ov_name in op_fn.overloads():
            ov: object = getattr(op_fn, ov_name, None)
            if _is_op_overload(ov):
                all_schemas.append(_get_op_schema(ov))
        matched = [s for s in all_schemas if _schema_matches_call(s, args, kwargs)]
        return matched if matched else all_schemas
    return []


def _reject_read_only_mutation(
    op_name: str,
    op_fn: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
    ro_tensors: Sequence[torch.Tensor],
) -> bool:
    """Rejects in-place mutations on read-only tensors and reports whether the op may alias inputs."""
    if not ro_tensors:
        return False
    # aten.set_ can repoint a mutable tensor's storage at a read-only source
    # tensor without annotating source as aliasing in its ATen schema.
    if op_name == "aten.set_" or op_name.startswith("aten.set_."):
        raise _ReadOnlyTensorError(f"cannot use {op_name} with a read-only tensor")
    ro_ids = {id(t) for t in ro_tensors}
    op_may_alias = False
    for schema in _candidate_schemas(op_fn, args, kwargs):
        pos_params = [a for a in schema.arguments if not a.kwarg_only]
        for idx, val in enumerate(args):
            if idx < len(pos_params):
                ai = pos_params[idx].alias_info
                if ai is not None and ai.is_write and _contains_read_only(val, ro_ids):
                    raise _ReadOnlyTensorError(
                        f"cannot mutate read-only tensor with {op_name} "
                        f"(arg {pos_params[idx].name!r})"
                    )
        by_name = {a.name: a for a in schema.arguments}
        for k, val in kwargs.items():
            param = by_name.get(k)
            if (
                param is not None
                and param.alias_info is not None
                and param.alias_info.is_write
                and _contains_read_only(val, ro_ids)
            ):
                raise _ReadOnlyTensorError(
                    f"cannot mutate read-only tensor with {op_name} (kwarg {k!r})"
                )
        if any(ret.alias_info is not None for ret in schema.returns):
            op_may_alias = True
    return op_may_alias


def _aliases_read_only(
    tensor: torch.Tensor,
    sources: Sequence[torch.Tensor],
    op_may_alias: bool,
) -> bool:
    """Reports whether tensor shares underlying storage with any read-only source tensor."""
    if not sources:
        return False
    for src in sources:
        if tensor is src:
            return True
    if tensor.device.type in ("cpu", "cuda"):
        t_storage = tensor.untyped_storage()
        t_ptr = t_storage.data_ptr()
        t_end = t_ptr + t_storage.nbytes()
        t_base = tensor._base
        for src in sources:
            if src.device != tensor.device:
                continue
            s_storage = src.untyped_storage()
            s_ptr = s_storage.data_ptr()
            s_end = s_ptr + s_storage.nbytes()
            if t_ptr != 0 and s_ptr != 0 and t_ptr < s_end and s_ptr < t_end:
                return True
            s_base = src._base
            if t_base is src or (t_base is not None and t_base is s_base):
                return True
            if s_storage.nbytes() == 0 and t_storage.nbytes() == 0 and op_may_alias:
                return True
        return False
    return op_may_alias


def _value_aliases_read_only(
    value: object,
    sources: Sequence[torch.Tensor],
    op_may_alias: bool,
) -> bool:
    if not sources:
        return False
    if isinstance(value, torch.Tensor):
        return _aliases_read_only(value, sources, op_may_alias)
    if _is_object_tuple(value) or _is_object_list(value):
        return any(_value_aliases_read_only(item, sources, op_may_alias) for item in value)
    return False


def _read_exact_into(f: io.BufferedReader, buf: bytearray) -> None:
    """Reads len(buf) bytes from a binary file object into buf."""
    mv = memoryview(buf)
    pos = 0
    total = len(buf)
    while pos < total:
        n = f.readinto(mv[pos:])
        if not n:
            raise ValueError(f"unexpected EOF while reading tensor bytes ({pos}/{total})")
        pos += n


def _parse_nonneg_ints(value: object, err_msg: str) -> tuple[int, ...]:
    if not _is_object_list(value):
        raise ValueError(err_msg)
    out: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(err_msg)
        out.append(item)
    return tuple(out)


def _read_safetensors_blob(
    path: str,
    label: str,
    requested: set[str] | None,
    device: torch.device,
    loaded: dict[str, torch.Tensor],
) -> None:
    """Reads tensors from a single staged safetensors file into loaded."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"staged weight blob {label} not found")
    with open(path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        if file_size < 8:
            raise ValueError(f"weight blob {label}: file too short ({file_size} bytes)")
        header_len: int = struct.unpack("<Q", f.read(8))[0]
        if header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"weight blob {label}: invalid safetensors header length {header_len}")
        try:
            raw_header: object = json.loads(f.read(header_len).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"weight blob {label}: invalid safetensors header: {e}") from e
        if not _is_str_object_dict(raw_header):
            raise ValueError(f"weight blob {label}: safetensors header must be a JSON object")
        data_start = 8 + header_len

        for name, entry_obj in raw_header.items():
            if name == "__metadata__" or (requested is not None and name not in requested):
                continue
            if name in loaded:
                raise ValueError(f"duplicate tensor {name!r} across weight blobs")
            if not _is_str_object_dict(entry_obj):
                raise ValueError(f"weight blob {label}: invalid header entry for tensor {name!r}")
            dtype_tag = entry_obj.get("dtype")
            if not isinstance(dtype_tag, str) or dtype_tag not in _SAFETENSORS_DTYPES:
                raise ValueError(
                    f"weight blob {label}: unsupported dtype {dtype_tag!r} for tensor {name!r}"
                )
            dtype = _SAFETENSORS_DTYPES[dtype_tag]
            dims = _parse_nonneg_ints(
                entry_obj.get("shape"), f"weight blob {label}: invalid shape for tensor {name!r}"
            )
            offsets = _parse_nonneg_ints(
                entry_obj.get("data_offsets"),
                f"weight blob {label}: invalid data_offsets for tensor {name!r}",
            )
            if len(offsets) != 2 or offsets[1] < offsets[0] or data_start + offsets[1] > file_size:
                raise ValueError(
                    f"weight blob {label}: invalid data_offsets for tensor {name!r}"
                )
            begin, end = offsets
            numel = math.prod(dims)
            expected_bytes = numel * torch.empty((), dtype=dtype).element_size()
            if end - begin != expected_bytes:
                raise ValueError(
                    f"weight blob {label}: tensor {name!r} byte length {end - begin} "
                    f"does not match shape {list(dims)} and dtype {dtype_tag!r} "
                    f"(expected {expected_bytes})"
                )
            if numel == 0:
                loaded[name] = torch.empty(dims, dtype=dtype, device=device)
                continue
            f.seek(data_start + begin)
            buf = bytearray(end - begin)
            _read_exact_into(f, buf)
            loaded[name] = torch.frombuffer(buf, dtype=dtype).reshape(dims).to(device=device)


def load_safetensors_blobs(
    blob_dir: str,
    blobs: Sequence[worker_pb2.WeightBlob],
    tensor_names: Sequence[str],
    device: torch.device,
) -> list[tuple[str, torch.Tensor]]:
    """Loads tensors from staged safetensors files in blob_dir onto device."""
    if not blobs:
        raise ValueError("blobs is required")
    requested: set[str] | None = None
    if tensor_names:
        if any(not name for name in tensor_names):
            raise ValueError("tensor_names must not contain empty strings")
        requested = set(tensor_names)

    loaded: dict[str, torch.Tensor] = {}
    seen_shas: set[str] = set()
    for blob in blobs:
        sha = blob.sha256
        if not _SHA256_RE.fullmatch(sha):
            raise ValueError(f"invalid blob sha256 {sha!r}")
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        label = f"{blob.filename} ({sha})" if blob.filename else sha
        _read_safetensors_blob(os.path.join(blob_dir, sha), label, requested, device, loaded)

    if requested is not None:
        missing = sorted(requested - loaded.keys())
        if missing:
            raise FileNotFoundError(
                f"requested tensor(s) not found in weight blobs: {', '.join(missing)}"
            )
    return sorted(loaded.items(), key=lambda pair: pair[0])


@dataclass(frozen=True)
class _SlotValue:
    """An op-graph slot value paired with its read-only flag."""

    value: object = None
    read_only: bool = False


_EMPTY_SLOT = _SlotValue()


@dataclass(frozen=True)
class _CompiledArg:
    literal: object = None
    slot: int | None = None
    items: tuple[_CompiledArg, ...] | None = None
    is_tuple: bool = False

    def eval_with_ro(
        self,
        slots: Sequence[_SlotValue],
        ro_out: list[torch.Tensor],
    ) -> object:
        if self.slot is not None:
            entry = slots[self.slot]
            if entry.read_only:
                _collect_tensors(entry.value, ro_out)
            return entry.value
        if self.items is not None:
            vals = [item.eval_with_ro(slots, ro_out) for item in self.items]
            return tuple(vals) if self.is_tuple else vals
        return self.literal


@dataclass(frozen=True)
class _CompiledOp:
    op_name: str
    fn: Callable[..., object]
    args: tuple[_CompiledArg, ...]
    kwargs: tuple[tuple[str, _CompiledArg], ...]
    output_start: int
    unpack_outputs: int
    release_slots: tuple[int, ...] = ()


@dataclass(frozen=True)
class _CompiledFunction:
    name: str
    num_inputs: int
    num_slots: int
    ops: tuple[_CompiledOp, ...]
    output_slots: tuple[int, ...]


@dataclass
class _Session:
    """Per-session tensor and function tables bound to a single target device."""

    session_id: str
    device: torch.device
    memory: worker_memory.TensorMemoryManager = field(
        default_factory=worker_memory.TensorMemoryManager
    )
    next_handle: int = 1
    functions: dict[int, _CompiledFunction] = field(default_factory=_new_function_table)
    next_function_handle: int = 1
    last_used: float = field(default_factory=time.monotonic)
    active_rpcs: int = 0
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def tensor_handles(self) -> list[int]:
        return self.memory.session_handles(self.session_id)

    def prepare_device_allocation(self, nbytes: int) -> None:
        self.memory.prepare_device_allocation(nbytes)

    def pin_handles(
        self,
        handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
    ) -> contextlib.AbstractContextManager[None]:
        return self.memory.pin_and_fault(
            self.session_id,
            handles,
            enforce_on_exit=enforce_on_exit,
        )

    def get_tensor_entry(self, handle: int) -> worker_memory.ResidentTensor:
        return self.memory.get_resident_entry(self.session_id, handle)

    def get_tensor(self, handle: int) -> torch.Tensor:
        return self.memory.get_resident(self.session_id, handle)

    def enforce_budgets(self) -> None:
        self.memory.enforce_budgets()

    def store_tensor(
        self,
        tensor: torch.Tensor,
        *,
        enforce_budget: bool = True,
        read_only: bool = False,
    ) -> worker_pb2.TensorMeta:
        handle = self.next_handle
        self.next_handle += 1
        meta = worker_pb2.TensorMeta(
            handle=handle,
            shape=list(tensor.shape),
            dtype=dtype_to_name(tensor.dtype),
            stride=list(tensor.stride()),
            read_only=read_only,
        )
        self.memory.store(
            self.session_id,
            handle,
            tensor,
            enforce_budget=enforce_budget,
            read_only=read_only,
        )
        return meta

    def free_handles(self, handles: Sequence[int]) -> int:
        return self.memory.free_handles(self.session_id, handles)

    def clear_tensors(self) -> int:
        return self.memory.free_session(self.session_id)

    def store_function(self, fn: _CompiledFunction) -> int:
        handle = self.next_function_handle
        self.next_function_handle += 1
        self.functions[handle] = fn
        return handle

    def free_function_handles(self, handles: Sequence[int]) -> int:
        freed = 0
        for handle in handles:
            if self.functions.pop(int(handle), None) is not None:
                freed += 1
        return freed


def _collect_arg_handles(arg: worker_pb2.OpArg, out: list[int]) -> None:
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        out.append(int(arg.tensor_handle))
    elif kind == "sequence_val":
        for item in arg.sequence_val.items:
            _collect_arg_handles(item, out)


@contextlib.contextmanager
def _rollback_handles(session: _Session) -> Generator[list[int]]:
    """Frees any handles recorded in the yielded list if the block exits with an exception."""
    created: list[int] = []
    try:
        yield created
    except BaseException:
        if created:
            session.free_handles(created)
        raise


def _decode_literal_arg(kind: str | None, arg: worker_pb2.OpArg, device: torch.device) -> object:
    if kind == "bool_val":
        return bool(arg.bool_val)
    if kind == "int_val":
        return int(arg.int_val)
    if kind == "float_val":
        return float(arg.float_val)
    if kind == "string_val":
        return str(arg.string_val)
    if kind == "none_val":
        return None
    if kind == "dtype_val":
        return resolve_dtype(arg.dtype_val)
    if kind == "device_val":
        return device if not arg.device_val else resolve_device(arg.device_val)
    if kind == "memory_format_val":
        return _lookup(_MEMORY_FORMATS, "memory_format", arg.memory_format_val)
    if kind == "layout_val":
        return _lookup(_LAYOUTS, "layout", arg.layout_val)
    raise ValueError("OpArg kind is not set")


def decode_arg(
    arg: worker_pb2.OpArg,
    session: _Session,
    ro_tensors: list[torch.Tensor] | None = None,
) -> object:
    """Decodes a proto OpArg into a Python or PyTorch value within session."""
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        entry = session.get_tensor_entry(int(arg.tensor_handle))
        if entry.read_only and ro_tensors is not None:
            ro_tensors.append(entry.tensor)
        return entry.tensor
    if kind == "value_slot":
        raise ValueError("value_slot is only valid inside DefineFunction")
    if kind == "sequence_val":
        items = [decode_arg(item, session, ro_tensors) for item in arg.sequence_val.items]
        return tuple(items) if arg.sequence_val.is_tuple else items
    return _decode_literal_arg(kind, arg, session.device)


def _compile_arg(
    arg: worker_pb2.OpArg,
    num_slots: int,
    device: torch.device,
    used_slots: list[int],
) -> _CompiledArg:
    kind = arg.WhichOneof("kind")
    if kind == "value_slot":
        slot = int(arg.value_slot)
        if slot < 0 or slot >= num_slots:
            avail = f"0..{num_slots - 1}" if num_slots > 0 else "none"
            raise ValueError(f"value_slot {slot} out of range (available slots: {avail})")
        used_slots.append(slot)
        return _CompiledArg(slot=slot)
    if kind == "tensor_handle":
        raise ValueError(
            "tensor_handle is not allowed in DefineFunction; pass tensors via input_handles and value_slot"
        )
    if kind == "sequence_val":
        items = tuple(
            _compile_arg(item, num_slots, device, used_slots)
            for item in arg.sequence_val.items
        )
        return _CompiledArg(items=items, is_tuple=bool(arg.sequence_val.is_tuple))
    return _CompiledArg(literal=_decode_literal_arg(kind, arg, device))


def _compile_op(
    op_idx: int,
    op_proto: worker_pb2.FunctionOp,
    num_slots: int,
    device: torch.device,
    used_slots: list[int],
) -> _CompiledOp:
    if not op_proto.op:
        raise ValueError(f"op[{op_idx}]: op is required")
    op_fn = resolve_op(op_proto.op)
    try:
        args = tuple(_compile_arg(arg, num_slots, device, used_slots) for arg in op_proto.args)
        kwargs_list: list[tuple[str, _CompiledArg]] = []
        seen_kwargs: set[str] = set()
        for named in op_proto.kwargs:
            if not named.name:
                raise ValueError("kwarg name must not be empty")
            if named.name in seen_kwargs:
                raise ValueError(f"duplicate kwarg {named.name!r}")
            seen_kwargs.add(named.name)
            kwargs_list.append(
                (named.name, _compile_arg(named.value, num_slots, device, used_slots))
            )
    except ValueError as e:
        raise ValueError(f"op[{op_idx}] ({op_proto.op}): {e}") from e
    return _CompiledOp(
        op_name=op_proto.op,
        fn=op_fn,
        args=args,
        kwargs=tuple(kwargs_list),
        output_start=num_slots,
        unpack_outputs=int(op_proto.unpack_outputs),
    )


def compile_function(
    request: worker_pb2.DefineFunctionRequest,
    device: torch.device,
) -> _CompiledFunction:
    """Validates and compiles a DefineFunctionRequest into an executable op graph."""
    num_inputs = int(request.num_inputs)
    num_slots = num_inputs
    defined_at: dict[int, int] = {}
    last_use: dict[int, int] = {}
    ops: list[_CompiledOp] = []

    for op_idx, op_proto in enumerate(request.ops):
        used_slots: list[int] = []
        op = _compile_op(op_idx, op_proto, num_slots, device, used_slots)
        for slot in used_slots:
            last_use[slot] = op_idx
        produced = op.unpack_outputs if op.unpack_outputs > 0 else 1
        for slot in range(op.output_start, op.output_start + produced):
            defined_at[slot] = op_idx
        num_slots += produced
        ops.append(op)

    output_slots = tuple(int(s) for s in request.output_slots)
    for out_idx, slot in enumerate(output_slots):
        if slot < 0 or slot >= num_slots:
            avail = f"0..{num_slots - 1}" if num_slots > 0 else "none"
            raise ValueError(
                f"output_slots[{out_idx}]={slot} out of range (available slots: {avail})"
            )

    # Release each non-output intermediate slot right after its final consumer
    # (or right after its defining op if unused) so dead tensors free early.
    release_after: list[list[int]] = [[] for _ in range(len(ops))]
    output_slot_set = set(output_slots)
    for slot, def_idx in defined_at.items():
        if slot not in output_slot_set:
            release_after[last_use.get(slot, def_idx)].append(slot)

    compiled_ops = tuple(
        replace(op, release_slots=tuple(release_after[idx])) for idx, op in enumerate(ops)
    )
    return _CompiledFunction(
        name=request.name,
        num_inputs=num_inputs,
        num_slots=num_slots,
        ops=compiled_ops,
        output_slots=output_slots,
    )


def execute_function(
    fn: _CompiledFunction,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> list[worker_memory.ResidentTensor]:
    """Executes a compiled straight-line op graph under torch.no_grad()."""
    if len(inputs) != fn.num_inputs:
        raise ValueError(
            f"function {fn.name or '<unnamed>'!r} expects {fn.num_inputs} inputs, got {len(inputs)}"
        )
    slots: list[_SlotValue] = [_EMPTY_SLOT] * fn.num_slots
    for idx, entry in enumerate(inputs):
        slots[idx] = _SlotValue(value=entry.tensor, read_only=entry.read_only)

    with torch.no_grad():
        for op_idx, op in enumerate(fn.ops):
            ro_tensors: list[torch.Tensor] = []
            args = [a.eval_with_ro(slots, ro_tensors) for a in op.args]
            kwargs = {k: v.eval_with_ro(slots, ro_tensors) for k, v in op.kwargs}
            try:
                op_may_alias = _reject_read_only_mutation(
                    op.op_name, op.fn, args, kwargs, ro_tensors
                )
            except _ReadOnlyTensorError as e:
                raise _ReadOnlyTensorError(f"op[{op_idx}] ({op.op_name}): {e}") from e
            try:
                raw_out = op.fn(*args, **kwargs)
            except (TypeError, ValueError, IndexError) as e:
                raise ValueError(f"op[{op_idx}] ({op.op_name}): {e}") from e
            except RuntimeError as e:
                raise RuntimeError(f"op[{op_idx}] ({op.op_name}): {e}") from e

            if op.unpack_outputs > 0:
                if not (_is_object_tuple(raw_out) or _is_object_list(raw_out)):
                    raise ValueError(
                        f"op[{op_idx}] ({op.op_name}): expected tuple or list of length "
                        f"{op.unpack_outputs}, got {type(raw_out).__name__}"
                    )
                if len(raw_out) != op.unpack_outputs:
                    raise ValueError(
                        f"op[{op_idx}] ({op.op_name}): expected {op.unpack_outputs} outputs, "
                        f"got {len(raw_out)}"
                    )
                for offset, item in enumerate(raw_out):
                    slots[op.output_start + offset] = _SlotValue(
                        value=item,
                        read_only=_value_aliases_read_only(item, ro_tensors, op_may_alias),
                    )
                item = None
            else:
                slots[op.output_start] = _SlotValue(
                    value=raw_out,
                    read_only=_value_aliases_read_only(raw_out, ro_tensors, op_may_alias),
                )
            raw_out = None
            ro_tensors.clear()

            for dead_slot in op.release_slots:
                slots[dead_slot] = _EMPTY_SLOT

    outputs: list[worker_memory.ResidentTensor] = []
    for out_idx, out_slot in enumerate(fn.output_slots):
        entry = slots[out_slot]
        if not isinstance(entry.value, torch.Tensor):
            raise TypeError(
                f"output[{out_idx}] (slot {out_slot}) produced {type(entry.value).__name__}, expected torch.Tensor"
            )
        outputs.append(
            worker_memory.ResidentTensor(tensor=entry.value, read_only=entry.read_only)
        )
    return outputs


def encode_result(
    value: object,
    session: _Session,
    *,
    enforce_budget: bool = True,
    created_handles: list[int] | None = None,
    ro_sources: Sequence[torch.Tensor] = (),
    op_may_alias: bool = False,
) -> worker_pb2.OpResult:
    """Encodes a PyTorch operator output into a proto OpResult, storing any tensors."""
    if value is None:
        return worker_pb2.OpResult(none_val=True)
    if isinstance(value, torch.Tensor):
        is_ro = _aliases_read_only(value, ro_sources, op_may_alias)
        meta = session.store_tensor(
            value,
            enforce_budget=enforce_budget,
            read_only=is_ro,
        )
        if created_handles is not None:
            created_handles.append(int(meta.handle))
        return worker_pb2.OpResult(tensor=meta)
    if isinstance(value, bool):
        return worker_pb2.OpResult(bool_val=value)
    if isinstance(value, int):
        return worker_pb2.OpResult(int_val=value)
    if isinstance(value, float):
        return worker_pb2.OpResult(float_val=value)
    if isinstance(value, str):
        return worker_pb2.OpResult(string_val=value)
    if _is_object_tuple(value):
        items = [
            encode_result(
                item,
                session,
                enforce_budget=enforce_budget,
                created_handles=created_handles,
                ro_sources=ro_sources,
                op_may_alias=op_may_alias,
            )
            for item in value
        ]
        return worker_pb2.OpResult(
            sequence_val=worker_pb2.OpResultList(items=items, is_tuple=True)
        )
    if _is_object_list(value):
        items = [
            encode_result(
                item,
                session,
                enforce_budget=enforce_budget,
                created_handles=created_handles,
                ro_sources=ro_sources,
                op_may_alias=op_may_alias,
            )
            for item in value
        ]
        return worker_pb2.OpResult(
            sequence_val=worker_pb2.OpResultList(items=items, is_tuple=False)
        )
    raise TypeError(f"unsupported operator return type {type(value).__name__}")


def _release_device_memory(device: torch.device) -> None:
    """Releases unreachable Python tensors and flushes accelerator memory."""
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "xla":
        xla_step_barrier(wait=False)


class TensorWorkerServicer(worker_pb2_grpc.TensorWorkerServicer):
    """Serves session-scoped remote tensor storage, op execution, and op-graph functions over gRPC."""

    def __init__(
        self,
        default_device: str = "",
        keep_alive_s: int = 3600,
        swap_config: worker_memory.SwapConfig | None = None,
        blob_dir: str = "",
    ) -> None:
        if default_device:
            self._default_device: torch.device = resolve_device(default_device)
        elif torch.cuda.is_available():
            self._default_device = resolve_device("cuda")
        elif (xla_dev := xla_runtime.try_default_xla_device()) is not None:
            self._default_device = xla_dev
        else:
            self._default_device = torch.device("cpu")
        self._keep_alive_s: int = keep_alive_s
        self._memory = worker_memory.TensorMemoryManager(swap_config)
        self._idle_spill_s: float = self._memory.config.idle_spill_s
        self._blob_dir: str = blob_dir
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        self._stop_event = threading.Event()
        if keep_alive_s > 0 or self._idle_spill_s > 0.0:
            threading.Thread(target=self._reap_idle, daemon=True).start()

    @property
    def default_device(self) -> torch.device:
        """Returns the resolved default PyTorch device used for new sessions."""
        return self._default_device

    @property
    def memory(self) -> worker_memory.TensorMemoryManager:
        """Returns the worker-wide tiered tensor memory manager."""
        return self._memory

    def spill_session(self, session_id: str, *, to_disk: bool = False) -> int:
        """Spills unpinned tensors belonging to an idle session out of device memory."""
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return 0
        with session.lock:
            if session.closed:
                return 0
            return self._memory.spill_session(session_id, to_disk=to_disk)

    def close(self) -> None:
        """Stops the idle reaper and releases all live sessions and spill files."""
        self._stop_event.set()
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        freed_devices: dict[str, torch.device] = {}
        for session in sessions:
            with session.lock:
                session.closed = True
                if session.clear_tensors() > 0:
                    freed_devices.setdefault(session.device.type, session.device)
                session.functions.clear()
        self._memory.close()
        if freed_devices:
            for dev in freed_devices.values():
                _release_device_memory(dev)
        elif sessions:
            _release_device_memory(torch.device("cpu"))

    def _reap_idle(self) -> None:
        intervals = [t for t in (float(self._keep_alive_s), self._idle_spill_s) if t > 0.0]
        poll_s = min(5.0, max(0.05, min(intervals) / 2.0))
        while not self._stop_event.wait(timeout=poll_s):
            now = time.monotonic()
            expired: list[_Session] = []
            to_spill: list[_Session] = []
            with self._lock:
                for sid, session in list(self._sessions.items()):
                    if session.active_rpcs != 0:
                        continue
                    idle_s = now - session.last_used
                    if self._keep_alive_s > 0 and idle_s > self._keep_alive_s:
                        expired.append(self._sessions.pop(sid))
                    elif self._idle_spill_s > 0.0 and idle_s > self._idle_spill_s:
                        to_spill.append(session)
            for session in expired:
                with session.lock:
                    session.closed = True
                    session.clear_tensors()
                    session.functions.clear()
                _release_device_memory(session.device)
            for session in to_spill:
                with session.lock:
                    with self._lock:
                        still_idle = (
                            not session.closed
                            and session.active_rpcs == 0
                            and time.monotonic() - session.last_used > self._idle_spill_s
                        )
                    if still_idle:
                        self._memory.spill_session(session.session_id)

    @contextlib.contextmanager
    def _use_session(self, session_id: str, context: grpc.ServicerContext) -> Generator[_Session]:
        if not session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                context.abort(grpc.StatusCode.NOT_FOUND, f"session {session_id!r} not found")
            assert session is not None
            session.active_rpcs += 1
        try:
            yield session
        finally:
            with self._lock:
                session.active_rpcs -= 1
                session.touch()

    def CreateSession(
        self,
        request: worker_pb2.CreateSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CreateSessionResponse:
        """Creates a new tensor session bound to the requested or default device."""
        try:
            device = resolve_device(request.device) if request.device else self._default_device
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except RuntimeError as e:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
        session_id = uuid.uuid4().hex
        session = _Session(session_id=session_id, device=device, memory=self._memory)
        with self._lock:
            self._sessions[session_id] = session
        return worker_pb2.CreateSessionResponse(session_id=session_id, device=str(device))

    def CloseSession(
        self,
        request: worker_pb2.CloseSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CloseSessionResponse:
        """Closes a session, drops all live tensors and functions, and reclaims device memory."""
        if not request.session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            session = self._sessions.pop(request.session_id, None)
        if session is None:
            return worker_pb2.CloseSessionResponse(freed_tensors=0, freed_functions=0)
        with session.lock:
            session.closed = True
            freed_tensors = session.clear_tensors()
            freed_functions = len(session.functions)
            session.functions.clear()
        _release_device_memory(session.device)
        return worker_pb2.CloseSessionResponse(
            freed_tensors=freed_tensors,
            freed_functions=freed_functions,
        )

    def PutTensor(
        self,
        request: worker_pb2.PutTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.PutTensorResponse:
        """Uploads a contiguous tensor into the session's device memory."""
        with self._use_session(request.session_id, context) as session:
            if not request.dtype:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "dtype is required")
            try:
                _, _, nbytes = _validated_tensor_nbytes(
                    request.data, list(request.shape), request.dtype
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                try:
                    with _rollback_handles(session) as created:
                        session.prepare_device_allocation(nbytes)
                        tensor = bytes_to_tensor(
                            request.data, list(request.shape), request.dtype, session.device
                        )
                        meta = session.store_tensor(tensor, enforce_budget=False)
                        created.append(int(meta.handle))
                        del tensor
                        session.enforce_budgets()
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.PutTensorResponse(tensor=meta)

    def GetTensor(
        self,
        request: worker_pb2.GetTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetTensorResponse:
        """Downloads a tensor from the session to host memory as raw bytes."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                handle = int(request.handle)
                try:
                    with session.pin_handles([handle]):
                        entry: worker_memory.ResidentTensor | None = None
                        try:
                            entry = session.get_tensor_entry(handle)
                            meta = worker_pb2.TensorMeta(
                                handle=request.handle,
                                shape=list(entry.tensor.shape),
                                dtype=dtype_to_name(entry.tensor.dtype),
                                stride=list(entry.tensor.stride()),
                                read_only=entry.read_only,
                            )
                            sync_device(session.device, wait=True)
                            data = tensor_to_bytes(entry.tensor)
                        finally:
                            entry = None
                except KeyError as e:
                    context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.GetTensorResponse(tensor=meta, data=data)

    def RunOp(
        self,
        request: worker_pb2.RunOpRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.RunOpResponse:
        """Executes a torch.ops.aten or torch.ops.vxpu operator on session tensors under torch.no_grad()."""
        with self._use_session(request.session_id, context) as session:
            if not request.op:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "op is required")
            try:
                op_fn = resolve_op(request.op)
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if request.free_handles:
                    session.free_handles(list(request.free_handles))
                input_handles: list[int] = []
                for arg in request.args:
                    _collect_arg_handles(arg, input_handles)
                for named in request.kwargs:
                    if not named.name:
                        context.abort(grpc.StatusCode.INVALID_ARGUMENT, "kwarg name must not be empty")
                    _collect_arg_handles(named.value, input_handles)
                try:
                    with _rollback_handles(session) as created, session.pin_handles(input_handles):
                        args: list[object] = []
                        kwargs: dict[str, object] = {}
                        ro_tensors: list[torch.Tensor] = []
                        raw_out: object = None
                        try:
                            try:
                                args = [decode_arg(arg, session, ro_tensors) for arg in request.args]
                                for named in request.kwargs:
                                    kwargs[named.name] = decode_arg(
                                        named.value, session, ro_tensors
                                    )
                            except KeyError as e:
                                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                            except ValueError as e:
                                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                            except RuntimeError as e:
                                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
                            try:
                                op_may_alias = _reject_read_only_mutation(
                                    request.op, op_fn, args, kwargs, ro_tensors
                                )
                            except _ReadOnlyTensorError as e:
                                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
                            try:
                                with torch.no_grad():
                                    raw_out = op_fn(*args, **kwargs)
                                encoded = encode_result(
                                    raw_out,
                                    session,
                                    enforce_budget=False,
                                    created_handles=created,
                                    ro_sources=ro_tensors,
                                    op_may_alias=op_may_alias,
                                )
                            except (TypeError, ValueError, IndexError) as e:
                                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{request.op}: {e}")
                            except (OSError, RuntimeError) as e:
                                context.abort(grpc.StatusCode.INTERNAL, f"{request.op}: {e}")
                        finally:
                            raw_out = None
                            args.clear()
                            kwargs.clear()
                            ro_tensors.clear()
                except KeyError as e:
                    context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, f"{request.op}: {e}")
        return worker_pb2.RunOpResponse(result=encoded)

    def FreeTensors(
        self,
        request: worker_pb2.FreeTensorsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.FreeTensorsResponse:
        """Releases tensor handles from the session."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                freed = session.free_handles(list(request.handles))
        return worker_pb2.FreeTensorsResponse(freed_count=freed)

    def Sync(
        self,
        request: worker_pb2.SyncRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SyncResponse:
        """Flushes queued asynchronous work for the session and waits for completion."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                try:
                    sync_device(session.device, wait=True)
                except RuntimeError as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.SyncResponse()

    def DefineFunction(
        self,
        request: worker_pb2.DefineFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.DefineFunctionResponse:
        """Validates and registers a straight-line op-graph function in the session."""
        with self._use_session(request.session_id, context) as session:
            try:
                fn = compile_function(request, session.device)
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except RuntimeError as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                handle = session.store_function(fn)
        return worker_pb2.DefineFunctionResponse(
            handle=handle,
            name=fn.name,
            num_inputs=fn.num_inputs,
            num_outputs=len(fn.output_slots),
        )

    def CallFunction(
        self,
        request: worker_pb2.CallFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CallFunctionResponse:
        """Executes a defined op-graph function on session tensor handles in one RPC."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                fn = session.functions.get(int(request.handle))
                if fn is None:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"function handle {request.handle} not found in session {request.session_id!r}",
                    )
                assert fn is not None
                label = fn.name or f"handle={request.handle}"
                if len(request.input_handles) != fn.num_inputs:
                    context.abort(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"function {label} expects {fn.num_inputs} inputs, "
                        f"got {len(request.input_handles)}",
                    )
                input_handles = [int(handle) for handle in request.input_handles]
                try:
                    with _rollback_handles(session) as created, session.pin_handles(input_handles):
                        inputs: list[worker_memory.ResidentTensor] = []
                        out_entries: list[worker_memory.ResidentTensor] = []
                        try:
                            inputs = [
                                session.get_tensor_entry(handle) for handle in input_handles
                            ]
                            out_entries = execute_function(fn, inputs)
                            inputs.clear()
                            if request.free_handles:
                                session.free_handles(list(request.free_handles))
                            outputs = [
                                session.store_tensor(
                                    entry.tensor,
                                    enforce_budget=False,
                                    read_only=entry.read_only,
                                )
                                for entry in out_entries
                            ]
                            created.extend(int(meta.handle) for meta in outputs)
                        finally:
                            inputs.clear()
                            out_entries.clear()
                except KeyError as e:
                    context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                except _ReadOnlyTensorError as e:
                    context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"function {label}: {e}")
                except (TypeError, ValueError, IndexError) as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"function {label}: {e}")
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, f"function {label}: {e}")
        return worker_pb2.CallFunctionResponse(outputs=outputs)

    def FreeFunctions(
        self,
        request: worker_pb2.FreeFunctionsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.FreeFunctionsResponse:
        """Releases function handles from the session."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                freed = session.free_function_handles(list(request.handles))
        return worker_pb2.FreeFunctionsResponse(freed_count=freed)

    def LoadModelWeights(
        self,
        request: worker_pb2.LoadModelWeightsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.LoadModelWeightsResponse:
        """Loads staged safetensors weight blobs directly onto the session's device as read-only handles."""
        with self._use_session(request.session_id, context) as session:
            if not self._blob_dir:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "worker has no blob directory configured (--blob-dir)",
                )
            try:
                loaded = load_safetensors_blobs(
                    self._blob_dir,
                    list(request.blobs),
                    list(request.tensor_names),
                    session.device,
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except FileNotFoundError as e:
                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
            except (OSError, RuntimeError) as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))
            with session.lock:
                if session.closed:
                    loaded.clear()
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                    )
                try:
                    with _rollback_handles(session) as created:
                        weights: list[worker_pb2.NamedTensorMeta] = []
                        try:
                            while loaded:
                                name, tensor = loaded.pop(0)
                                meta = session.store_tensor(
                                    tensor,
                                    enforce_budget=False,
                                    read_only=True,
                                )
                                created.append(int(meta.handle))
                                weights.append(
                                    worker_pb2.NamedTensorMeta(name=name, tensor=meta)
                                )
                                del tensor
                        finally:
                            loaded.clear()
                        session.enforce_budgets()
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.LoadModelWeightsResponse(weights=weights)


def create_server(
    max_workers: int = 10,
    device: str = "",
    keep_alive_s: int = 3600,
    server_mtls: mtls.ServerMTLS | None = None,
    swap_config: worker_memory.SwapConfig | None = None,
    blob_dir: str = "",
) -> tuple[grpc.Server, TensorWorkerServicer]:
    """Creates a configured gRPC server with the TensorWorker and Health services."""
    servicer = TensorWorkerServicer(
        default_device=device,
        keep_alive_s=keep_alive_s,
        swap_config=swap_config,
        blob_dir=blob_dir,
    )
    options = [
        ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
        ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.max_pings_without_data", 0),
    ]
    interceptors = [server_mtls.interceptor] if server_mtls is not None else None
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=interceptors,
        options=options,
    )
    worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)

    health_servicer = health.HealthServicer()
    health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)  # pyright: ignore[reportUnknownMemberType]

    return server, servicer


def main() -> None:
    parser = argparse.ArgumentParser(description="vXPU gRPC remote tensor worker")
    parser.add_argument("--host", default="[::]", help="host address to bind")
    parser.add_argument("--port", type=int, default=50052, help="port to listen on")
    parser.add_argument(
        "--device",
        default="",
        help="default PyTorch device (cuda, xla, tpu, or cpu); empty selects cuda, then xla when available, else cpu",
    )
    parser.add_argument(
        "--keep-alive",
        type=int,
        default=3600,
        help="seconds to retain an idle session before evicting its tensors",
    )
    parser.add_argument(
        "--tls-dir",
        default="",
        help="directory containing ca.crt, tls.crt, and tls.key for coordinator mTLS; empty serves plaintext",
    )
    parser.add_argument(
        "--device-budget-bytes",
        type=int,
        default=None,
        help="maximum device memory in bytes across sessions before cold tensors spill to host RAM",
    )
    parser.add_argument(
        "--host-budget-bytes",
        type=int,
        default=None,
        help="maximum host RAM in bytes for swapped tensors before cold host tensors spill to local disk",
    )
    parser.add_argument(
        "--spill-dir",
        default="",
        help="directory for local disk spill files; empty creates a temporary directory on first spill",
    )
    parser.add_argument(
        "--idle-spill",
        type=float,
        default=0.0,
        help="seconds of inactivity before spilling a session's cold tensors out of device memory",
    )
    parser.add_argument(
        "--blob-dir",
        default="",
        help="directory containing sha256-named weight blobs staged by vxpu-agent",
    )
    args = parser.parse_args()

    swap_config = worker_memory.SwapConfig(
        device_budget_bytes=args.device_budget_bytes,
        host_budget_bytes=args.host_budget_bytes,
        spill_dir=args.spill_dir or None,
        idle_spill_s=args.idle_spill,
    )
    server_mtls: mtls.ServerMTLS | None = (
        mtls.load_server_mtls(args.tls_dir) if args.tls_dir else None
    )
    server, servicer = create_server(
        device=args.device,
        keep_alive_s=args.keep_alive,
        server_mtls=server_mtls,
        swap_config=swap_config,
        blob_dir=args.blob_dir,
    )
    bind_addr = f"{args.host}:{args.port}"
    port = mtls.bind_port(server, bind_addr, server_mtls)
    if port == 0:
        raise RuntimeError(f"failed to bind tensor worker on {bind_addr}")
    server.start()
    print(
        f"[vxpu] worker serving on {bind_addr} (device={servicer.default_device}, mtls={server_mtls is not None})",
        flush=True,
    )
    try:
        server.wait_for_termination()
    finally:
        servicer.close()


if __name__ == "__main__":
    main()
