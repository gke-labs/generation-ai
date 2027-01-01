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
gRPC API over the agent-assigned endpoint. Each session owns tables of tensors,
op-graph functions, and compiled .pt2 functions (AOTInductor
packages on CPU and CUDA, OpenXLA-compiled exported programs on XLA/TPU) on its
target device and executes torch.ops.aten and torch.ops.vxpu operators under
torch.no_grad().
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
import contextlib
import ctypes
from dataclasses import dataclass, field, replace
import functools
import gc
import hashlib
import importlib
import itertools
import json
import linecache
import logging
import math
import multiprocessing
from multiprocessing.connection import Connection
import operator
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import time
import types
from typing import Any, Literal, NamedTuple, Protocol, TypeGuard, TypeVar, runtime_checkable
import uuid
import weakref
import zipfile
import zlib

from google.protobuf.message import DecodeError as _ProtoDecodeError
import grpc
import torch
from torch._C._dynamo.eval_frame import reset_code as _dynamo_reset_code
from torch._dynamo.code_context import code_context as _dynamo_code_context
from torch._dynamo.eval_frame import OptimizedModule as _OptimizedModule
import torch._dynamo.exc as _dynamo_exc
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.fx.node import Argument as FxArgument
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from . import (
    aoti,
    modelstore,
    mtls,
    plan,
    rehydrate,
    speculative_loop,
    stream_exec,
    torchtpu_runtime,
    tp_runtime,
    worker_memory,
    worker_pb2,
    worker_pb2_grpc,
    worker_stats,
    xla_runtime,
)

_LOG = logging.getLogger(__name__)
MAX_MESSAGE_BYTES: int = 1024 * 1024 * 1024
DEFAULT_MAX_COMPILED_FUNCTIONS: int = 64
_DEFINE_AOTI_FORMAT: str = "vxpu-define-aoti/1"
_DEFINE_AOTI_REPO: str = modelstore.package_repository("define-aoti")
_BACKEND_CACHE_FORMAT: str = "vxpu-backend-cache/1"
_BACKEND_CACHE_REPO: str = modelstore.package_repository("backend-cache")
_DEFAULT_MAX_AOTI_SPECIALIZATIONS: int = 16
_MAX_PENDING_AOTI_BUILDS: int = 32
DefineAOTIMode = Literal["off", "auto", "sync"]
_define_aoti_compile_lock = threading.Lock()
# Server-allocated tensor handles stay in the lower half of uint64 so clients
# can assign conflict-free handles in the upper half (>= _SERVER_HANDLE_LIMIT).
_SERVER_HANDLE_LIMIT: int = 1 << 63
# Maximum distinct op_id entries allowed in one TensorStream interned op table.
_MAX_STREAM_INTERNED_OPS: int = 4096

_OP_SEGMENT_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_]+$")
SHA256_RE: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
PACKAGE_KEY_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
_MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024
_ALLOWED_OP_NAMESPACES: tuple[str, ...] = ("aten", "vxpu")
_vxpu_ops_loaded: bool = False
_vxpu_ops_lock = threading.Lock()
_T = TypeVar("_T")

_DTYPES: dict[str, torch.dtype] = {
    name: val for name, val in vars(torch).items() if isinstance(val, torch.dtype)
}
_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    dtype: tag for tag, dtype in rehydrate.DTYPES.items()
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


def _mps_is_available() -> bool:
    """Reports whether Apple Metal Performance Shaders (MPS) is available."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    is_available: Callable[[], bool] | None = getattr(mps_backend, "is_available", None)
    return bool(is_available()) if is_available is not None else False


def sync_device(device: torch.device, *, wait: bool = True) -> None:
    """Triggers an execution barrier on device when required by its backend.

    On XLA/TPU sessions, passes wait directly to xla_runtime.sync so wait=False
    issues a non-blocking step barrier. On CUDA, MPS, and TorchTPU sessions,
    synchronizes only when wait is True so non-blocking barriers do not stall
    the caller.
    """
    if device.type == "xla":
        xla_runtime.sync(wait=wait)
    elif wait and device.type == "tpu":
        torchtpu_runtime.sync(device)
    elif wait and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif wait and device.type == "mps" and _mps_is_available():
        torch.mps.synchronize()


def resolve_device(device_str: str) -> torch.device:
    """Validates and resolves a requested PyTorch device string."""
    if torchtpu_runtime.should_use_torch_tpu(device_str):
        return torchtpu_runtime.resolve_device(device_str)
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
    if device.type == "mps":
        if not _mps_is_available():
            raise RuntimeError("MPS device requested but MPS is not available")
        idx = device.index if ":" in device_str else 0
        if idx != 0:
            raise ValueError(f"MPS device index {idx} out of range (available: 1)")
        return torch.device("mps", 0)
    raise ValueError(f"unsupported device type {device.type!r}; expected cpu, cuda, mps, xla, or tpu")


def _non_neg_int(value: object) -> int:
    """Converts an integer attribute to a non-negative int, returning 0 for other types."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return max(0, value)
    return 0


def _cuda_device_properties(device: torch.device) -> worker_pb2.DeviceProperties | None:
    """Queries CUDA hardware properties and free VRAM for a bound CUDA device."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    get_props: Callable[[torch.device], object] = getattr(torch.cuda, "get_device_properties")
    props = get_props(device)
    free_memory = 0
    try:
        free_val, _ = torch.cuda.mem_get_info(device)
        free_memory = max(0, int(free_val))
    except (RuntimeError, AssertionError, AttributeError):
        free_memory = 0
    return worker_pb2.DeviceProperties(
        name=str(getattr(props, "name", "")),
        major=_non_neg_int(getattr(props, "major", 0)),
        minor=_non_neg_int(getattr(props, "minor", 0)),
        total_memory_bytes=_non_neg_int(getattr(props, "total_memory", 0)),
        free_memory_bytes=free_memory,
        multi_processor_count=_non_neg_int(getattr(props, "multi_processor_count", 0)),
        memory_clock_rate_khz=_non_neg_int(getattr(props, "memory_clock_rate", 0)),
        memory_bus_width_bits=_non_neg_int(getattr(props, "memory_bus_width", 0)),
        clock_rate_khz=_non_neg_int(getattr(props, "clock_rate", 0)),
        l2_cache_size_bytes=_non_neg_int(getattr(props, "L2_cache_size", 0)),
        is_integrated=bool(getattr(props, "is_integrated", False)),
        warp_size=_non_neg_int(getattr(props, "warp_size", 0)),
    )


@functools.lru_cache(maxsize=1)
def _mps_device_name() -> str:
    """Returns the Apple Silicon GPU name on macOS, or a generic Apple MPS label."""
    if platform.system() == "Darwin":
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout.strip()
            if brand:
                return brand if brand.lower().endswith("gpu") else f"{brand} GPU"
        except (OSError, subprocess.SubprocessError):
            pass
    return "Apple MPS"


def _mps_device_properties(device: torch.device) -> worker_pb2.DeviceProperties | None:
    """Queries Apple Silicon MPS device name and unified memory bounds."""
    if device.type != "mps" or not _mps_is_available():
        return None
    total_memory = 0
    rec_max: Callable[[], int] | None = getattr(torch.mps, "recommended_max_memory", None)
    if rec_max is not None:
        try:
            total_memory = _non_neg_int(rec_max())
        except (RuntimeError, AssertionError, AttributeError):
            total_memory = 0
    if total_memory == 0:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                total_memory = int(pages) * int(page_size)
        except (ValueError, OSError, AttributeError):
            total_memory = 0
    allocated = 0
    for attr in ("driver_allocated_memory", "current_allocated_memory"):
        alloc_fn: Callable[[], int] | None = getattr(torch.mps, attr, None)
        if alloc_fn is None:
            continue
        try:
            allocated = _non_neg_int(alloc_fn())
            break
        except (RuntimeError, AssertionError, AttributeError):
            continue
    free_memory = max(0, total_memory - allocated) if total_memory > 0 else 0
    return worker_pb2.DeviceProperties(
        name=_mps_device_name(),
        total_memory_bytes=total_memory,
        free_memory_bytes=free_memory,
        is_integrated=True,
    )


def _device_properties(device: torch.device) -> worker_pb2.DeviceProperties | None:
    """Queries hardware DeviceProperties for CUDA or Apple Silicon MPS sessions."""
    if device.type == "cuda":
        return _cuda_device_properties(device)
    if device.type == "mps":
        return _mps_device_properties(device)
    return None


class _ReadOnlyTensorError(Exception):
    """Raised when an operator attempts to mutate a read-only tensor handle in place."""


class _AliasInfo(Protocol):
    is_write: bool
    before_set: set[str]
    after_set: set[str]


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
    type: _SchemaType


class _FunctionSchema(Protocol):
    is_mutable: bool
    overload_name: str
    arguments: Sequence[_SchemaArgument]
    returns: Sequence[_SchemaReturn]


class _OpOverload(Protocol):
    namespace: str
    tags: Sequence[object]
    _schema: _FunctionSchema
    def __call__(self, *args: object, **kwargs: object) -> object: ...


class _OpPacket(Protocol):
    def overloads(self) -> list[str]: ...
    def __call__(self, *args: object, **kwargs: object) -> object: ...


def _is_op_packet(obj: object) -> TypeGuard[_OpPacket]:
    return isinstance(obj, torch._ops.OpOverloadPacket)  # pyright: ignore[reportPrivateUsage]


def _is_op_overload(obj: object) -> TypeGuard[_OpOverload]:
    return isinstance(obj, torch._ops.OpOverload)  # pyright: ignore[reportPrivateUsage]


_NON_REMAT_VXPU_OPS: frozenset[str] = frozenset({
    "allreduce",
    "tp_all_reduce_sum",
    "tp_all_reduce_hc_post_pre_rmsnorm",
    "tp_all_gather",
})
_NONDET_TAGS: frozenset[object] = frozenset({
    torch.Tag.nondeterministic_seeded,
    torch.Tag.nondeterministic_bitwise,
})


@dataclass(frozen=True)
class _OpTraits:
    """Static determinism, mutation, and aliasing properties for a resolved operator."""

    deterministic: bool
    write_arg_indices: frozenset[int]
    write_kwarg_names: frozenset[str]
    mutates_all_inputs: bool
    always_mutating: bool
    may_alias: bool


@functools.lru_cache(maxsize=512)
def _inspect_op(op_name: str, op_fn: Callable[..., object]) -> _OpTraits:
    overloads: list[_OpOverload] = (
        [op_fn]
        if _is_op_overload(op_fn)
        else [ov for n in op_fn.overloads() if _is_op_overload(ov := getattr(op_fn, n, None))]
        if _is_op_packet(op_fn)
        else []
    )
    if not overloads:
        return _OpTraits(False, frozenset(), frozenset(), True, True, True)

    parts = op_name.split(".")
    ns, base = (parts[0], parts[1]) if len(parts) >= 2 else ("", "")
    write_indices: set[int] = set()
    write_names: set[str] = set()
    nondet = mutates_all = may_alias = False
    all_mutable = True
    for ov in overloads:
        nondet = nondet or any(t in _NONDET_TAGS for t in ov.tags)
        if torch.Tag.maybe_aliasing_or_mutating in ov.tags:
            mutates_all = may_alias = True
        schema = ov._schema  # pyright: ignore[reportPrivateUsage]
        all_mutable = all_mutable and schema.is_mutable
        for idx, arg in enumerate(schema.arguments):
            if arg.alias_info is not None and arg.alias_info.is_write:
                if not arg.kwarg_only:
                    write_indices.add(idx)
                write_names.add(arg.name)
        may_alias = may_alias or any(ret.alias_info is not None for ret in schema.returns)

    deterministic = (
        not nondet
        and not base.startswith(("empty", "new_empty", "_empty_"))
        and not (ns == "vxpu" and base in _NON_REMAT_VXPU_OPS)
    )
    return _OpTraits(
        deterministic,
        frozenset(write_indices),
        frozenset(write_names),
        mutates_all,
        all_mutable or base.endswith("_"),
        may_alias,
    )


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
    offset_bytes = int(cpu_tensor.storage_offset()) * cpu_tensor.element_size()
    raw_u8 = torch.empty(0, dtype=torch.uint8).set_(
        cpu_tensor.untyped_storage(), offset_bytes, (nbytes,), (1,)
    )
    return memoryview(raw_u8.numpy()).tobytes()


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


def _new_function_table() -> dict[int, _SessionFunction]:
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


_core_aten_decomps_lock = threading.Lock()
_core_aten_decomps: dict[object, Callable[..., object]] | None = None
_decomposed_ops_lock = threading.Lock()
_decomposed_overloads: dict[tuple[str, object], Callable[..., object]] = {}
_lowered_op_names: set[tuple[str, str]] = set()


class _DecompTable(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


def _is_decomp_table(obj: object) -> TypeGuard[_DecompTable]:
    return isinstance(obj, Mapping)


def _is_decomp_callable(obj: object) -> TypeGuard[Callable[..., object]]:
    return callable(obj)


def _get_core_aten_decompositions() -> dict[object, Callable[..., object]]:
    """Lazily materializes and caches PyTorch's core_aten_decompositions table."""
    global _core_aten_decomps
    table = _core_aten_decomps
    if table is not None:
        return table
    with _core_aten_decomps_lock:
        if _core_aten_decomps is None:
            decomp_mod = importlib.import_module("torch._decomp")
            loader: object = getattr(decomp_mod, "core_aten_decompositions")
            if not _is_decomp_callable(loader):
                raise RuntimeError("torch._decomp.core_aten_decompositions is not callable")
            # core_aten_decompositions() returns CustomDecompTable, which overrides
            # __getitem__ and items() without overriding dict.get().
            raw_table = loader()
            if not _is_decomp_table(raw_table):
                raise RuntimeError(
                    "expected mapping from core_aten_decompositions(), "
                    f"got {type(raw_table).__name__}"
                )
            materialized: dict[object, Callable[..., object]] = {}
            for op, fn in raw_table.items():
                if _is_decomp_callable(fn):
                    materialized[op] = fn
            _core_aten_decomps = materialized
        return _core_aten_decomps


def _is_unimplemented_op_error(exc: Exception, device_type: str) -> bool:
    """Reports whether exc indicates a missing ATen backend kernel for device_type."""
    if not isinstance(exc, RuntimeError):
        return False
    dev = device_type.lower()
    if not dev:
        return False
    msg = str(exc).lower()
    backends = (dev, "privateuse1") if dev == "tpu" else (dev,)
    if "could not run 'aten::" in msg and any(f"'{b}' backend" in msg for b in backends):
        return True
    pattern = (
        r"is not implemented for\s+['\"]?(?:"
        + "|".join(re.escape(b) for b in backends)
        + r")\b"
    )
    return re.search(pattern, msg) is not None


def _has_single_tensor_out_kwarg(schema: _FunctionSchema) -> bool:
    """Reports whether schema has exactly one writable argument, a kwarg-only Tensor named 'out'."""
    write_args = [
        arg for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write
    ]
    return (
        len(write_args) == 1
        and write_args[0].name == "out"
        and write_args[0].kwarg_only
        and write_args[0].type.kind() == "TensorType"
    )


def _schema_param_signature(
    schema: _FunctionSchema,
    *,
    drop_out: bool = False,
) -> tuple[tuple[str, bool, str], ...]:
    """Returns a comparable parameter signature tuple for schema."""
    return tuple(
        (arg.name, arg.kwarg_only, str(arg.type))
        for arg in schema.arguments
        if not (
            drop_out
            and arg.name == "out"
            and arg.kwarg_only
            and arg.alias_info is not None
            and arg.alias_info.is_write
        )
    )


def _wrap_out_decomposition(
    func_decomp: Callable[..., object],
) -> Callable[..., object]:
    """Adapts a functional decomposition for a single-tensor '.out' overload."""

    def _out_decomp(*args: object, **kwargs: object) -> object:
        out = kwargs.get("out")
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
        call_kwargs = {k: v for k, v in kwargs.items() if k != "out"}
        res = func_decomp(*args, **call_kwargs)
        if res is NotImplemented:
            return NotImplemented
        if not isinstance(res, torch.Tensor):
            raise TypeError(
                f"out decomposition expected torch.Tensor result, got {type(res).__name__}"
            )
        if out.shape != res.shape:
            out.resize_(res.shape)
        return out.copy_(res)

    return _out_decomp


def _lookup_overload_decomposition(
    overload: _OpOverload,
) -> Callable[..., object] | None:
    """Returns a core ATen decomposition for overload, adapting '.out' overloads by schema."""
    table = _get_core_aten_decompositions()
    direct = table.get(overload)
    if direct is not None:
        return direct
    schema = _get_op_schema(overload)
    ov_name = schema.overload_name
    if (ov_name != "out" and not ov_name.endswith("_out")) or not _has_single_tensor_out_kwarg(
        schema
    ):
        return None
    packet: object = getattr(overload, "overloadpacket", None)
    if not _is_op_packet(packet):
        return None
    target_sig = _schema_param_signature(schema, drop_out=True)
    for cand_name in packet.overloads():
        cand: object = getattr(packet, cand_name, None)
        if not _is_op_overload(cand):
            continue
        cand_schema = _get_op_schema(cand)
        if cand_schema.is_mutable:
            continue
        if len(cand_schema.returns) != 1 or cand_schema.returns[0].type.kind() != "TensorType":
            continue
        if _schema_param_signature(cand_schema) != target_sig:
            continue
        func_decomp = table.get(cand)
        if func_decomp is not None:
            return _wrap_out_decomposition(func_decomp)
    return None


class _CoreAtenDecompMode(TorchDispatchMode):
    """Fallback-path TorchDispatchMode that lowers unimplemented ATen overloads recursively."""

    def __init__(
        self,
        device_type: str,
        *,
        outer_op_name: str | None = None,
        outer_op_fn: Callable[..., object] | None = None,
        active: set[object] | None = None,
        initial_error: RuntimeError | None = None,
    ) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._device_type = device_type
        self._outer_op_name = outer_op_name
        self._outer_op_fn = outer_op_fn
        self._active: set[object] = active if active is not None else set()
        self._initial_error = initial_error

    def _run_decomp(
        self,
        func: _OpOverload,
        decomp: Callable[..., object],
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
    ) -> object:
        self._active.add(func)
        try:
            with _CoreAtenDecompMode(self._device_type, active=self._active):
                return decomp(*args, **kwargs)
        finally:
            self._active.discard(func)

    def _record_lowered(
        self,
        func: _OpOverload,
        decomp: Callable[..., object] | None = None,
    ) -> None:
        key = (self._device_type, func)
        with _decomposed_ops_lock:
            if decomp is not None and key not in _decomposed_overloads:
                _decomposed_overloads[key] = decomp
                _LOG.info(
                    "Lowering unsupported eager operator via core_aten_decompositions "
                    "op=%s device=%s",
                    func,
                    self._device_type,
                )
            if self._outer_op_name is not None:
                _lowered_op_names.add((self._device_type, self._outer_op_name))

    def _lower_with_error(
        self,
        func: _OpOverload,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        exc: RuntimeError,
    ) -> object:
        if func.namespace != "aten":
            raise exc
        decomp = _lookup_overload_decomposition(func)
        if decomp is None:
            raise exc
        res = self._run_decomp(func, decomp, args, kwargs)
        if res is NotImplemented:
            raise exc
        self._record_lowered(func, decomp)
        return res

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        func: object,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        del types
        kw: Mapping[str, object] = kwargs if kwargs is not None else {}
        if not _is_op_overload(func):
            raise TypeError(f"expected OpOverload in TorchDispatchMode, got {type(func).__name__}")
        initial_error: RuntimeError | None = None
        if self._initial_error is not None and (
            func is self._outer_op_fn or getattr(func, "overloadpacket", None) is self._outer_op_fn
        ):
            initial_error = self._initial_error
            self._initial_error = None
        if func in self._active:
            return func(*args, **kw)
        cached = _decomposed_overloads.get((self._device_type, func))
        if cached is not None:
            res = self._run_decomp(func, cached, args, kw)
            if res is not NotImplemented:
                if self._outer_op_name is not None:
                    self._record_lowered(func)
                return res
            if initial_error is not None:
                raise initial_error
            return func(*args, **kw)
        if initial_error is not None:
            return self._lower_with_error(func, args, kw, initial_error)
        try:
            return func(*args, **kw)
        except RuntimeError as exc:
            if not _is_unimplemented_op_error(exc, self._device_type):
                raise
            return self._lower_with_error(func, args, kw, exc)


_ATEN_TENSOR_OP_NAMES: frozenset[str] = frozenset(("aten.tensor", "aten.tensor.default"))


def _cuda_device_context(device: torch.device) -> contextlib.AbstractContextManager[object]:
    """Returns a CUDA device guard for device, or a no-op context on non-CUDA sessions."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    idx = device.index or 0
    if idx < 0 or idx >= torch.cuda.device_count():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def _call_op(
    device: torch.device,
    op_name: str,
    op_fn: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
) -> object:
    """Executes op_fn eagerly and lowers unimplemented aten.* ops via core_aten_decompositions.

    Native operators run on the zero-overhead fast path. Once an aten.* op
    raises a backend-unimplemented error, execution enters _CoreAtenDecompMode
    to lower recursively and caches decompositions by (device.type, OpOverload).
    """
    if op_name in _ATEN_TENSOR_OP_NAMES:
        tensor_fn: Callable[..., torch.Tensor] = torch.tensor
        return tensor_fn(*args, **kwargs)
    cache_key = (device.type, op_name)
    if _lowered_op_names and cache_key in _lowered_op_names:
        with _CoreAtenDecompMode(device.type):
            return op_fn(*args, **kwargs)
    try:
        return op_fn(*args, **kwargs)
    except RuntimeError as exc:
        if not op_name.startswith("aten.") or not _is_unimplemented_op_error(exc, device.type):
            raise
        with _CoreAtenDecompMode(
            device.type,
            outer_op_name=op_name,
            outer_op_fn=op_fn,
            initial_error=exc,
        ):
            return op_fn(*args, **kwargs)


@dataclass(frozen=True)
class _ReturnAliasing:
    """Per-return read-only aliasing flags inferred from candidate operator schemas."""

    single: bool = False
    by_index: tuple[bool, ...] = ()

    def for_item(self, index: int) -> bool:
        """Reports whether top-level output `index` may alias a read-only input."""
        if self.single:
            return True
        return index < len(self.by_index) and self.by_index[index]

    def any_may_alias(self) -> bool:
        """Reports whether any output of the operator may alias a read-only input."""
        return self.single or any(self.by_index)


_NO_RETURN_ALIASING = _ReturnAliasing()


def _add_alias_sets(ai: _AliasInfo, out: set[str]) -> None:
    sets = ai.before_set | ai.after_set
    if sets:
        out.update(sets)
    else:
        # Container parameters omit element alias sets in the Python binding.
        out.add("*")


def _return_aliases_sets(ret: _SchemaReturn, ro_alias_sets: set[str]) -> bool:
    if not ro_alias_sets or ret.alias_info is None:
        return False
    ret_sets = ret.alias_info.before_set | ret.alias_info.after_set
    if not ret_sets or "*" in ret_sets or "*" in ro_alias_sets:
        return True
    return bool(ret_sets & ro_alias_sets)


def _reject_read_only_mutation(
    op_name: str,
    op_fn: Callable[..., object],
    args: Sequence[object],
    kwargs: Mapping[str, object],
    ro_tensors: Sequence[torch.Tensor],
) -> _ReturnAliasing:
    """Rejects in-place mutations on read-only tensors and reports which outputs may alias them."""
    if not ro_tensors:
        return _NO_RETURN_ALIASING
    # aten.set_ can repoint a mutable tensor's storage at a read-only source
    # tensor without annotating source as aliasing in its ATen schema.
    if op_name == "aten.set_" or op_name.startswith("aten.set_."):
        raise _ReadOnlyTensorError(f"cannot use {op_name} with a read-only tensor")
    ro_ids = {id(t) for t in ro_tensors}
    single = False
    by_index: list[bool] = []
    for schema in _candidate_schemas(op_fn, args, kwargs):
        ro_alias_sets: set[str] = set()
        pos_params = [a for a in schema.arguments if not a.kwarg_only]
        for idx, val in enumerate(args):
            if idx < len(pos_params):
                param = pos_params[idx]
                ai = param.alias_info
                if ai is not None and _contains_read_only(val, ro_ids):
                    if ai.is_write:
                        raise _ReadOnlyTensorError(
                            f"cannot mutate read-only tensor with {op_name} "
                            f"(arg {param.name!r})"
                        )
                    _add_alias_sets(ai, ro_alias_sets)
        by_name = {a.name: a for a in schema.arguments}
        for k, val in kwargs.items():
            param = by_name.get(k)
            if (
                param is not None
                and param.alias_info is not None
                and _contains_read_only(val, ro_ids)
            ):
                if param.alias_info.is_write:
                    raise _ReadOnlyTensorError(
                        f"cannot mutate read-only tensor with {op_name} (kwarg {k!r})"
                    )
                _add_alias_sets(param.alias_info, ro_alias_sets)
        if not ro_alias_sets:
            continue
        if len(schema.returns) == 1:
            if _return_aliases_sets(schema.returns[0], ro_alias_sets):
                single = True
        elif len(schema.returns) > 1:
            for ret_idx, ret in enumerate(schema.returns):
                if _return_aliases_sets(ret, ro_alias_sets):
                    if len(by_index) <= ret_idx:
                        by_index.extend([False] * (ret_idx + 1 - len(by_index)))
                    by_index[ret_idx] = True
    return _ReturnAliasing(single=single, by_index=tuple(by_index))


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


_SharedSource = tuple[torch.Tensor, tuple[int, ...]]


def _aliased_shared_ids(
    tensor: torch.Tensor,
    sources: Sequence[_SharedSource],
    op_may_alias: bool,
) -> tuple[int, ...]:
    """Returns shared-weight provenance IDs for any shared source tensor aliased by tensor."""
    if not sources:
        return ()
    found: list[int] = []
    for src, sids in sources:
        if _aliases_read_only(tensor, (src,), op_may_alias):
            for sid in sids:
                if sid not in found:
                    found.append(sid)
    return tuple(found)


def _value_aliased_shared_ids(
    value: object,
    sources: Sequence[_SharedSource],
    op_may_alias: bool,
) -> tuple[int, ...]:
    if not sources:
        return ()
    if isinstance(value, torch.Tensor):
        return _aliased_shared_ids(value, sources, op_may_alias)
    if _is_object_tuple(value) or _is_object_list(value):
        found: list[int] = []
        for item in value:
            for sid in _value_aliased_shared_ids(item, sources, op_may_alias):
                if sid not in found:
                    found.append(sid)
        return tuple(found)
    return ()


def _parse_nonneg_ints(value: object, err_msg: str) -> tuple[int, ...]:
    if not _is_object_list(value):
        raise ValueError(err_msg)
    out: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(err_msg)
        out.append(item)
    return tuple(out)


def _inspect_safetensors_blob(
    path: str,
    sha: str,
    label: str,
    requested: set[str] | None,
    sources: dict[str, worker_memory.WeightSource],
    *,
    requested_offsets: set[int] | None = None,
) -> None:
    """Validates a staged safetensors header and records WeightSource descriptors."""
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"staged weight blob {label} not found")
    with open(abs_path, "rb") as f:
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
            if requested_offsets is not None:
                if not _is_str_object_dict(entry_obj):
                    continue
                try:
                    raw_offsets = _parse_nonneg_ints(entry_obj.get("data_offsets"), "")
                except ValueError:
                    continue
                if len(raw_offsets) != 2 or data_start + raw_offsets[0] not in requested_offsets:
                    continue
            if name in sources:
                raise ValueError(f"duplicate tensor {name!r} across weight blobs")
            if not _is_str_object_dict(entry_obj):
                raise ValueError(f"weight blob {label}: invalid header entry for tensor {name!r}")
            dtype_tag = entry_obj.get("dtype")
            if not isinstance(dtype_tag, str) or dtype_tag not in rehydrate.DTYPES:
                raise ValueError(
                    f"weight blob {label}: unsupported dtype {dtype_tag!r} for tensor {name!r}"
                )
            dtype = rehydrate.DTYPES[dtype_tag]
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
            sources[name] = worker_memory.WeightSource(
                blob_sha256=sha,
                blob_path=abs_path,
                tensor_name=name,
                data_offset=data_start + begin,
                nbytes=expected_bytes,
                shape=dims,
                dtype=dtype,
            )


def inspect_safetensors_blobs(
    blob_dir: str,
    blobs: Sequence[worker_pb2.WeightBlob],
    tensor_names: Sequence[str],
    *,
    requested_offsets: Sequence[int] | None = None,
) -> list[worker_memory.WeightSource]:
    """Parses safetensors headers in blob_dir and returns sorted WeightSource descriptors."""
    if not blobs:
        raise ValueError("blobs is required")
    requested: set[str] | None = None
    if tensor_names:
        if any(not name for name in tensor_names):
            raise ValueError("tensor_names must not contain empty strings")
        requested = set(tensor_names)
    offset_filter = set(requested_offsets) if requested_offsets is not None else None

    sources: dict[str, worker_memory.WeightSource] = {}
    seen_shas: set[str] = set()
    for blob in blobs:
        sha = blob.sha256
        if not SHA256_RE.fullmatch(sha):
            raise ValueError(f"invalid blob sha256 {sha!r}")
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        label = f"{blob.filename} ({sha})" if blob.filename else sha
        _inspect_safetensors_blob(
            os.path.join(blob_dir, sha),
            sha,
            label,
            requested,
            sources,
            requested_offsets=offset_filter,
        )

    if requested is not None:
        missing = sorted(requested - sources.keys())
        if missing:
            raise FileNotFoundError(
                f"requested tensor(s) not found in weight blobs: {', '.join(missing)}"
            )
    return sorted(sources.values(), key=lambda src: src.tensor_name)


@dataclass(frozen=True)
class _SlotValue:
    """An op-graph slot value paired with its read-only flag and shared-weight provenance."""

    value: object = None
    read_only: bool = False
    shared_keys: tuple[int, ...] = ()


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
        shared_out: list[_SharedSource] | None = None,
    ) -> object:
        if self.slot is not None:
            entry = slots[self.slot]
            if entry.read_only:
                _collect_tensors(entry.value, ro_out)
            if shared_out is not None and entry.shared_keys:
                shared_tensors: list[torch.Tensor] = []
                _collect_tensors(entry.value, shared_tensors)
                for t in shared_tensors:
                    shared_out.append((t, entry.shared_keys))
            return entry.value
        if self.items is not None:
            vals = [item.eval_with_ro(slots, ro_out, shared_out) for item in self.items]
            return tuple(vals) if self.is_tuple else vals
        return self.literal


_VALID_WHILE_LOOP_LOWERINGS: frozenset[int] = frozenset(
    {
        worker_pb2.WHILE_LOOP_LOWERING_UNSPECIFIED,
        worker_pb2.WHILE_LOOP_LOWERING_SUBGRAPHS,
        worker_pb2.WHILE_LOOP_LOWERING_SCAN,
        worker_pb2.WHILE_LOOP_LOWERING_NATIVE,
    }
)


_MAX_CARRY_BUFFERS_PER_SLOT = 8


def _alloc_carry_buffer(tensor: torch.Tensor) -> torch.Tensor | None:
    """Allocates a non-overlapping buffer matching tensor's shape and strides, or None."""
    if tensor.device.type not in ("cpu", "cuda") or tensor.numel() == 0:
        return None
    if tensor.is_contiguous():
        return torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    strides = tensor.stride()
    if any(st < 0 or (sz > 1 and st == 0) for sz, st in zip(tensor.shape, strides, strict=True)):
        return None
    max_off = 0
    for st, sz in sorted((st, sz) for st, sz in zip(strides, tensor.shape, strict=True) if sz > 1):
        if st <= max_off:
            return None
        max_off += (sz - 1) * st
    return torch.empty_strided(tensor.shape, strides, dtype=tensor.dtype, device=tensor.device)


class _WhileLoopCarryBufferPool:
    """Stores persistent static carry buffers per slot across WhileLoopOp iterations and calls."""

    def __init__(self, max_per_slot: int = _MAX_CARRY_BUFFERS_PER_SLOT) -> None:
        self._lock = threading.Lock()
        self._in_use = False
        self._max_per_slot = max_per_slot
        self._buffers: dict[int, OrderedDict[_DynamicLayout, torch.Tensor]] = {}

    def try_acquire(self) -> bool:
        with self._lock:
            if self._in_use:
                return False
            self._in_use = True
            return True

    def release(self) -> None:
        with self._lock:
            self._in_use = False

    def get_or_alloc(self, slot_idx: int, tensor: torch.Tensor) -> torch.Tensor | None:
        layout = _dynamic_layout(tensor)
        with self._lock:
            per_slot = self._buffers.setdefault(slot_idx, OrderedDict())
            if (buf := per_slot.get(layout)) is not None:
                per_slot.move_to_end(layout)
                return buf
            if (buf := _alloc_carry_buffer(tensor)) is None:
                return None
            _mark_unguarded_static(buf)
            per_slot[layout] = buf
            while len(per_slot) > self._max_per_slot:
                per_slot.popitem(last=False)
            return buf

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()


@dataclass(frozen=True)
class _CompiledWhileLoop:
    cond: _CompiledFunction
    body: _CompiledFunction
    carried_slots: tuple[int, ...]
    invariant_slots: tuple[int, ...]
    max_iterations: int
    fixed_iterations: int = 0
    lowering: int = worker_pb2.WHILE_LOOP_LOWERING_UNSPECIFIED
    speculation: speculative_loop.CompiledWhileLoopSpeculation[_DeferredCudagraphSnapshots] | None = None
    static_carry_slots: frozenset[int] = frozenset()
    carry_buffers: _WhileLoopCarryBufferPool = field(
        default_factory=_WhileLoopCarryBufferPool, init=False, repr=False, compare=False
    )

    @property
    def uses_fixed_host_loop(self) -> bool:
        """Reports whether host execution runs fixed_iterations without evaluating cond."""
        return self.fixed_iterations > 0 and self.lowering in (
            worker_pb2.WHILE_LOOP_LOWERING_SUBGRAPHS,
            worker_pb2.WHILE_LOOP_LOWERING_SCAN,
        )

    @property
    def host_subgraphs(self) -> tuple[_CompiledFunction, ...]:
        """Returns the subgraphs executed during host-driven loop execution."""
        base: tuple[_CompiledFunction, ...] = (
            (self.body,) if self.uses_fixed_host_loop else (self.cond, self.body)
        )
        if self.speculation is not None and isinstance(
            self.speculation.verify_body, _CompiledFunction
        ):
            return (*base, self.speculation.verify_body)
        return base

    @property
    def has_cudagraph_host_subgraph(self) -> bool:
        """Reports whether any host-executed subgraph currently runs with CUDA graphs."""
        return any(sub.uses_active_cudagraphs for sub in self.host_subgraphs)


@dataclass(frozen=True)
class _CompiledOp:
    op_name: str
    fn: Callable[..., object] | None
    args: tuple[_CompiledArg, ...]
    kwargs: tuple[tuple[str, _CompiledArg], ...]
    output_start: int
    unpack_outputs: int
    release_slots: tuple[int, ...] = ()
    input_slots: tuple[int, ...] = ()
    provenance_id: int = 0
    while_loop: _CompiledWhileLoop | None = None


class _PackageDeviceError(Exception):
    """Raised when a compiled package cannot run on the session's target device."""


class _SessionFunction(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def num_inputs(self) -> int: ...

    @property
    def bound_input_handles(self) -> tuple[int, ...]: ...

    @property
    def bound_handle_set(self) -> frozenset[int]: ...

    @property
    def bound_cache(self) -> worker_memory.BoundHandleCache | None: ...

    @property
    def num_outputs(self) -> int: ...

    @property
    def deterministic(self) -> bool: ...

    @property
    def mutates_input_slots(self) -> tuple[int, ...]: ...

    @property
    def aliased_output_indices(self) -> frozenset[int]: ...

    @property
    def output_origins(self) -> tuple[frozenset[int], ...]: ...

    @property
    def input_alias_groups(self) -> tuple[frozenset[int], ...]: ...

    @property
    def compile_outcome(self) -> worker_stats.CompileOutcome: ...

    def validate_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> None: ...

    def execute(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> list[worker_memory.ResidentTensor]: ...

    def execute_with_prefetch(
        self,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor] = (),
        *,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]: ...

    def close(self) -> None: ...


def _default_cpu_device() -> torch.device:
    return torch.device("cpu")


def _is_compiler_error(exc: Exception) -> bool:
    """Reports whether exc originated from Dynamo or a compiler backend rather than user op execution."""
    return isinstance(exc, _dynamo_exc.TorchDynamoException) and not isinstance(
        exc, _dynamo_exc.TorchRuntimeError
    )


_COMPILE_MODE_DEFAULT = ""
_COMPILE_MODE_REDUCE_OVERHEAD = "reduce-overhead"
_VALID_COMPILE_MODES = frozenset(
    (_COMPILE_MODE_DEFAULT, "default", _COMPILE_MODE_REDUCE_OVERHEAD)
)
_COMPILE_STATUS_TO_PROTO: dict[worker_stats.CompileStatus, worker_pb2.FunctionCompileStatus] = {
    worker_stats.CompileStatus.UNSPECIFIED: worker_pb2.FUNCTION_COMPILE_STATUS_UNSPECIFIED,
    worker_stats.CompileStatus.DISABLED: worker_pb2.FUNCTION_COMPILE_STATUS_DISABLED,
    worker_stats.CompileStatus.UNCOMPILED: worker_pb2.FUNCTION_COMPILE_STATUS_UNCOMPILED,
    worker_stats.CompileStatus.COMPILED: worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED,
    worker_stats.CompileStatus.EAGER_FALLBACK: worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
}
_CUDAGRAPH_LOCK = threading.Lock()
_InputAddressRef = tuple[weakref.ref[torch.Tensor], int]
_DeferredCudagraphSnapshots = dict[int, tuple["_CompiledFunction", tuple[_InputAddressRef, ...]]]


def _mark_unguarded_static(tensor: torch.Tensor) -> None:
    """Marks tensor with an unguarded static address when not already marked."""
    if getattr(tensor, "_dynamo_static_input_type", None) is None:
        torch._dynamo.mark_static_address(tensor, guard=False)  # pyright: ignore[reportPrivateUsage]


def _snapshot_input_refs(
    inputs: Sequence[worker_memory.ResidentTensor],
) -> tuple[_InputAddressRef, ...]:
    """Captures weak references and device addresses for each CallFunction input."""
    return tuple((weakref.ref(inp.tensor), inp.tensor.data_ptr()) for inp in inputs)


def _normalize_compile_mode(raw: str) -> str:
    """Validates and normalizes DefineFunctionRequest.compile_mode."""
    if raw not in _VALID_COMPILE_MODES:
        raise ValueError(
            f"unsupported compile_mode {raw!r}; expected '', 'default', or 'reduce-overhead'"
        )
    return (
        _COMPILE_MODE_REDUCE_OVERHEAD
        if raw == _COMPILE_MODE_REDUCE_OVERHEAD
        else _COMPILE_MODE_DEFAULT
    )


def _uses_inductor_cudagraphs(device: torch.device, compile_mode: str) -> bool:
    """Reports whether device and compile_mode enable Inductor CUDA graphs."""
    return device.type == "cuda" and compile_mode == _COMPILE_MODE_REDUCE_OVERHEAD


@dataclass(frozen=True)
class _CompiledOpGraph:
    """Result of compiling a DefineFunction op graph."""

    compiled: Callable[..., object]
    backend: str
    forward_code: types.CodeType | None = None
    linecache_keys: tuple[str, ...] = ()
    use_cudagraphs: bool = False


_InputSig = tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, str], ...]
_MAX_SYNCED_SIGNATURES: int = 64


def _new_sig_map() -> OrderedDict[_InputSig, None]:
    return OrderedDict()


def _input_signature(tensors: Sequence[torch.Tensor]) -> _InputSig:
    return tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device.type) for t in tensors)


def _record_synced_signature(sigs: OrderedDict[_InputSig, None], sig: _InputSig) -> None:
    sigs[sig] = None
    sigs.move_to_end(sig)
    if len(sigs) > _MAX_SYNCED_SIGNATURES:
        sigs.popitem(last=False)


def _new_aoti_package_map() -> OrderedDict[str, CompiledPackageFunction]:
    return OrderedDict()


def _new_aoti_package_list() -> list[CompiledPackageFunction]:
    return []


@dataclass
class _CompiledGraphCacheEntry:
    """Shared compiled op-graph callable cached across TensorWorker sessions."""

    key: tuple[str, str]
    compiled: Callable[..., object] | None
    backend: str
    forward_code: types.CodeType | None = None
    linecache_keys: tuple[str, ...] = ()
    use_cudagraphs: bool = False
    define_aoti_dir: str = ""
    define_aoti_mode: DefineAOTIMode = "off"
    define_aoti_cache: modelstore.ArtifactCache | None = None
    define_aoti_builder: _DefineAOTIBuilder | None = None
    backend_cache_dir: str = ""
    backend_cache: modelstore.ArtifactCache | None = None
    synced_signatures: OrderedDict[_InputSig, None] = field(default_factory=_new_sig_map)
    aoti_packages: OrderedDict[str, CompiledPackageFunction] = field(
        default_factory=_new_aoti_package_map
    )
    aoti_retired: list[CompiledPackageFunction] = field(default_factory=_new_aoti_package_list)
    aoti_active: int = 0
    aoti_disabled: bool = False
    aoti_error: str = ""
    aoti_kernel_digest: str = ""
    fallback_outcome: worker_stats.CompileOutcome | None = None
    compile_generation: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    warmed: bool = False
    on_invalidate: Callable[[_CompiledGraphCacheEntry], None] | None = None
    _ref_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _holders: int = 1

    @property
    def is_active(self) -> bool:
        """Reports whether this entry can still execute via AOTInductor or Inductor/OpenXLA."""
        return self.compiled is not None or bool(self.define_aoti_dir)

    def record_fallback(self, backend: str, error: str) -> None:
        """Records the fallback outcome shared across entry holders."""
        self.fallback_outcome = worker_stats.CompileOutcome(
            worker_stats.CompileStatus.EAGER_FALLBACK,
            backend,
            worker_stats.format_compile_error(error) if error else "",
        )

    def acquire_holder(self) -> None:
        """Records an additional cache or _CompiledFunction holder for this entry."""
        with self._ref_lock:
            self._holders += 1

    def release_holder(self) -> None:
        """Drops one holder and releases Dynamo and AOTInductor state when the last holder leaves."""
        code: types.CodeType | None = None
        linecache_keys: tuple[str, ...] = ()
        aoti_packages: list[CompiledPackageFunction] = []
        with self._ref_lock:
            self._holders -= 1
            if self._holders != 0:
                return
            code = self.forward_code
            linecache_keys = self.linecache_keys
            self.forward_code = None
            self.linecache_keys = ()
            self.compiled = None
            self.warmed = False
            self.define_aoti_dir = ""
            self.define_aoti_mode = "off"
            self.define_aoti_cache = None
            self.define_aoti_builder = None
            self.backend_cache = None
            self.synced_signatures.clear()
            self.aoti_disabled = False
            aoti_packages = [*self.aoti_packages.values(), *self.aoti_retired]
            self.aoti_packages.clear()
            self.aoti_retired.clear()
            self.on_invalidate = None
        for pkg in aoti_packages:
            pkg.close()
        if code is not None:
            _release_compiled_code(code, linecache_keys=linecache_keys)

    def invalidate(self) -> None:
        """Clears the compiled callable and evicts this entry from its owning cache.

        Dynamo cache state and loaded AOTInductor packages stay intact until
        release_holder() sees zero active holders so in-flight CallFunction
        executions on other sessions cannot race with cleanup.
        """
        self.define_aoti_dir = ""
        self.define_aoti_mode = "off"
        self.define_aoti_cache = None
        self.define_aoti_builder = None
        self.backend_cache = None
        self.synced_signatures.clear()
        self.compiled = None
        self.warmed = False
        cb = self.on_invalidate
        self.on_invalidate = None
        if cb is not None:
            cb(self)


def _build_compiled_graph_entry(
    fn: _CompiledFunction,
    device: torch.device,
    key: tuple[str, str],
    *,
    inductor_cache_dir: str,
    xla_cache_dir: str = "",
    torchtpu_cache_dir: str = "",
    active_aoti_dir: str,
    define_aoti_mode: DefineAOTIMode = "sync",
    define_aoti_cache: modelstore.ArtifactCache | None = None,
    define_aoti_builder: _DefineAOTIBuilder | None = None,
    backend_cache: modelstore.ArtifactCache | None = None,
    on_invalidate: Callable[[_CompiledGraphCacheEntry], None] | None = None,
    holders: int = 1,
) -> _CompiledGraphCacheEntry | None:
    if active_aoti_dir and define_aoti_mode != "off":
        return _CompiledGraphCacheEntry(
            key=key,
            compiled=None,
            backend="aoti",
            use_cudagraphs=_uses_inductor_cudagraphs(device, fn.compile_mode),
            define_aoti_dir=active_aoti_dir,
            define_aoti_mode=define_aoti_mode,
            define_aoti_cache=define_aoti_cache,
            define_aoti_builder=define_aoti_builder,
            backend_cache_dir=inductor_cache_dir,
            backend_cache=backend_cache,
            on_invalidate=on_invalidate,
            _holders=holders,
        )
    compiled_graph = _compile_op_graph(
        fn,
        device,
        inductor_cache_dir=inductor_cache_dir,
        xla_cache_dir=xla_cache_dir,
        torchtpu_cache_dir=torchtpu_cache_dir,
    )
    if compiled_graph is None:
        return None
    cache_dir = (
        xla_cache_dir
        if compiled_graph.backend == "openxla"
        else (torchtpu_cache_dir if compiled_graph.backend == "tpu" else inductor_cache_dir)
    )
    return _CompiledGraphCacheEntry(
        key=key,
        compiled=compiled_graph.compiled,
        backend=compiled_graph.backend,
        forward_code=compiled_graph.forward_code,
        linecache_keys=compiled_graph.linecache_keys,
        use_cudagraphs=compiled_graph.use_cudagraphs,
        backend_cache_dir=cache_dir,
        backend_cache=backend_cache,
        on_invalidate=on_invalidate,
        _holders=holders,
    )


class _CompiledGraphCache:
    """Bounded thread-safe LRU cache of compiled DefineFunction op graphs."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_COMPILED_FUNCTIONS,
        *,
        inductor_cache_dir: str = "",
        xla_cache_dir: str = "",
        torchtpu_cache_dir: str = "",
        define_aoti_cache: modelstore.ArtifactCache | None = None,
        define_aoti_builder: _DefineAOTIBuilder | None = None,
        backend_cache: modelstore.ArtifactCache | None = None,
    ) -> None:
        if max_entries < 0:
            raise ValueError(f"max_compiled_functions must be >= 0, got {max_entries}")
        self._max_entries: int = max_entries
        self._inductor_cache_dir: str = inductor_cache_dir
        self._xla_cache_dir: str = xla_cache_dir
        self._torchtpu_cache_dir: str = torchtpu_cache_dir
        self._define_aoti_cache: modelstore.ArtifactCache | None = define_aoti_cache
        self._define_aoti_builder: _DefineAOTIBuilder | None = define_aoti_builder
        self._backend_cache: modelstore.ArtifactCache | None = backend_cache
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], _CompiledGraphCacheEntry] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_or_compile(
        self,
        fn: _CompiledFunction,
        device: torch.device,
        *,
        define_aoti_dir: str = "",
        define_aoti_mode: DefineAOTIMode = "sync",
    ) -> _CompiledGraphCacheEntry | None:
        """Returns a cached compiled entry for fn on device, compiling on a miss."""
        backend = _compile_backend_for_device(device)
        if not fn.ops or not backend:
            return None
        active_aoti_dir = define_aoti_dir if backend == "inductor" and define_aoti_mode != "off" else ""
        active_aoti_mode: DefineAOTIMode = define_aoti_mode if active_aoti_dir else "off"
        key = _compiled_graph_cache_key(fn, device)
        if self._max_entries == 0:
            return _build_compiled_graph_entry(
                fn,
                device,
                key,
                inductor_cache_dir=self._inductor_cache_dir,
                xla_cache_dir=self._xla_cache_dir,
                torchtpu_cache_dir=self._torchtpu_cache_dir,
                active_aoti_dir=active_aoti_dir,
                define_aoti_mode=active_aoti_mode,
                define_aoti_cache=self._define_aoti_cache,
                define_aoti_builder=self._define_aoti_builder,
                backend_cache=self._backend_cache,
            )

        evicted: list[_CompiledGraphCacheEntry] = []
        try:
            with self._lock:
                existing = self._entries.get(key)
                if (
                    existing is not None
                    and existing.is_active
                    and existing.define_aoti_dir == active_aoti_dir
                    and existing.define_aoti_mode == active_aoti_mode
                ):
                    existing.acquire_holder()
                    self._entries.move_to_end(key)
                    return existing
                if existing is not None:
                    del self._entries[key]
                    evicted.append(existing)

                entry = _build_compiled_graph_entry(
                    fn,
                    device,
                    key,
                    inductor_cache_dir=self._inductor_cache_dir,
                    xla_cache_dir=self._xla_cache_dir,
                    torchtpu_cache_dir=self._torchtpu_cache_dir,
                    active_aoti_dir=active_aoti_dir,
                    define_aoti_mode=active_aoti_mode,
                    define_aoti_cache=self._define_aoti_cache,
                    define_aoti_builder=self._define_aoti_builder,
                    backend_cache=self._backend_cache,
                    on_invalidate=self.evict,
                    holders=2,
                )
                if entry is None:
                    return None
                self._entries[key] = entry
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    _, dropped = self._entries.popitem(last=False)
                    evicted.append(dropped)
            return entry
        finally:
            for dropped in evicted:
                dropped.release_holder()

    def evict(self, entry: _CompiledGraphCacheEntry) -> None:
        """Removes entry from the cache when it is still the active entry for its key."""
        removed = False
        with self._lock:
            if self._entries.get(entry.key) is entry:
                del self._entries[entry.key]
                removed = True
        if removed:
            entry.release_holder()

    def clear(self) -> None:
        """Removes all cached compiled entries and drops the cache's holder on each."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.release_holder()


@dataclass(frozen=True, slots=True)
class _SlotMeta:
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class _ModuleScope:
    parent_id: int
    path_id: int
    type_id: int


@dataclass(frozen=True, slots=True)
class _OpProvenance:
    module_id: int
    source_id: int


@dataclass(frozen=True, slots=True)
class _FunctionProvenance:
    module_paths: tuple[str, ...]
    module_types: tuple[str, ...]
    source_locations: tuple[str, ...]
    modules: tuple[_ModuleScope, ...]
    entries: tuple[_OpProvenance, ...]


_FOLDABLE_WEIGHT_PACK_OPS: frozenset[str] = frozenset({
    "alias", "cat", "chunk", "clone", "contiguous", "detach", "flatten", "movedim",
    "narrow", "permute", "reshape", "select", "slice", "split", "split_with_sizes",
    "squeeze", "stack", "swapaxes", "swapdims", "t", "to", "_to_copy", "transpose",
    "type_as", "unbind", "unflatten", "unsqueeze", "view", "_unsafe_view",
})
_FOLDABLE_SEQUENCE_OPS: frozenset[str] = frozenset({"chunk", "split", "split_with_sizes", "unbind"})
# Guaranteed zero-copy ATen view ops whose outputs always alias their self tensor's storage.
_PURE_ALIASING_VIEW_OPS: frozenset[str] = frozenset({
    "alias", "as_strided", "broadcast_to", "chunk", "detach", "diagonal",
    "expand", "movedim", "narrow", "permute", "select", "slice", "split",
    "split_with_sizes", "squeeze", "swapaxes", "swapdims", "t", "transpose",
    "unbind", "unflatten", "unsqueeze", "view", "_unsafe_view",
})
_MAX_FOLD_SOURCE_MULTIPLICITY = 2
_FoldSourceRef = tuple[weakref.ref[torch.Tensor], int, int]
_FoldCache = tuple[
    tuple[worker_memory.ResidentTensor, ...],
    tuple[_FoldSourceRef | None, ...],
    frozenset[worker_memory.StorageKey],
    frozenset[int],
]


def _fold_source_ptr(tensor: torch.Tensor) -> int:
    return tensor.data_ptr() if worker_memory.supports_storage_key(tensor.device) else 0


@dataclass
class _ConstantFoldPlan:
    """Splits pure bound-weight packing ops into a version-cached fold step and residual graph."""

    fold_fn: _CompiledFunction
    residual_fn: _CompiledFunction
    source_bound_slots: tuple[int, ...]
    kept_bound_slots: tuple[int, ...]
    source_bound_handles: frozenset[int] = frozenset()
    kept_bound_handles: frozenset[int] = frozenset()
    fold_only_bound_handles: frozenset[int] = frozenset()
    _cache: _FoldCache | None = field(default=None, init=False, repr=False)

    @property
    def cached_folded(self) -> tuple[worker_memory.ResidentTensor, ...] | None:
        entry = self._cache
        return entry[0] if entry is not None else None

    def demoted_slot_mask(self) -> tuple[bool, ...] | None:
        entry = self._cache
        return tuple(r is None for r in entry[1]) if entry is not None else None

    def _cache_matches(self, source_entries: Sequence[worker_memory.ResidentTensor | None]) -> bool:
        entry = self._cache
        return entry is not None and len(entry[1]) == len(source_entries) and all(
            (e is None) if ref is None else (
                e is not None and ref[0]() is e.tensor and _fold_source_ptr(e.tensor) == ref[1] and int(e.tensor._version) == ref[2]  # pyright: ignore[reportPrivateUsage]
            )
            for ref, e in zip(entry[1], source_entries, strict=True)
        )

    def _mutated_conflicts(
        self, skeys: frozenset[worker_memory.StorageKey], tids: frozenset[int],
        mut_entries: Sequence[worker_memory.ResidentTensor], mut_handles: Sequence[int],
    ) -> bool:
        return (bool(self.source_bound_handles) and any(h in self.source_bound_handles for h in mut_handles)) or any(
            id(m.tensor) in tids or ((k := worker_memory.storage_key(m.tensor)) is not None and k in skeys)
            for m in mut_entries
        )

    def resolve_cached_folded(
        self, source_entries: Sequence[worker_memory.ResidentTensor | None], *,
        check_mutated: bool = False, mutated_entries: Sequence[worker_memory.ResidentTensor] = (), mutated_handles: Sequence[int] = (),
    ) -> tuple[bool, tuple[worker_memory.ResidentTensor, ...] | None]:
        """Checks the active fold cache without faulting demoted source slots."""
        entry = self._cache
        if entry is None or not self._cache_matches(source_entries):
            return False, None
        if check_mutated and self._mutated_conflicts(entry[2], entry[3], mutated_entries, mutated_handles):
            self._cache = None
            return True, None
        return True, entry[0]

    def resolve_folded(
        self,
        source_entries: Sequence[worker_memory.ResidentTensor],
        *,
        check_mutated: bool = False,
        mutated_entries: Sequence[worker_memory.ResidentTensor] = (),
        mutated_handles: Sequence[int] = (),
    ) -> tuple[worker_memory.ResidentTensor, ...] | None:
        """Returns folded constants, or None when a mutated input aliases a folded source."""
        entry = self._cache
        cache_hit = self._cache_matches(source_entries)
        source_skeys: frozenset[worker_memory.StorageKey] = frozenset()
        source_ids: frozenset[int] = frozenset()
        if check_mutated:
            if cache_hit and entry is not None:
                source_skeys, source_ids = entry[2], entry[3]
            else:
                source_skeys = frozenset(k for e in source_entries if (k := worker_memory.storage_key(e.tensor)) is not None)
                source_ids = frozenset(id(e.tensor) for e in source_entries)
            if self._mutated_conflicts(source_skeys, source_ids, mutated_entries, mutated_handles):
                self._cache = None
                return None
        if cache_hit and entry is not None:
            return entry[0]
        # Drop stale folded tensors before refolding so memory usage does not double.
        self._cache = None
        folded = tuple(
            worker_memory.ResidentTensor(e.tensor, read_only=True, shared_weight_ids=e.shared_weight_ids)
            for e in execute_function(self.fold_fn, source_entries)
        )
        sig: tuple[_FoldSourceRef | None, ...] = tuple(
            (weakref.ref(e.tensor), _fold_source_ptr(e.tensor), int(e.tensor._version)) for e in source_entries  # pyright: ignore[reportPrivateUsage]
        )
        self._cache = (folded, sig, source_skeys, source_ids)
        return folded

    def mark_demoted(self, demoted_handles: frozenset[int], input_handles: Sequence[int]) -> None:
        """Clears live device-tensor checks for source slots demoted off device."""
        entry = self._cache
        if entry is None or not demoted_handles:
            return
        folded, sig, _, _ = entry
        new_sig = tuple(None if input_handles[s] in demoted_handles else r for s, r in zip(self.source_bound_slots, sig, strict=True))
        live = [t for r in new_sig if r is not None and (t := r[0]()) is not None]
        self._cache = (folded, new_sig, frozenset(k for t in live if (k := worker_memory.storage_key(t)) is not None), frozenset(id(t) for t in live))

    def clear_cache(self) -> None:
        self._cache = None

    def close(self) -> None:
        self._cache = None
        self.fold_fn.close()
        self.residual_fn.close()


@dataclass
class _CompiledFunction:
    name: str
    num_inputs: int
    num_slots: int
    ops: tuple[_CompiledOp, ...]
    output_slots: tuple[int, ...]
    bound_input_handles: tuple[int, ...] = ()
    num_static_inputs: int = 0
    slot_meta: tuple[_SlotMeta | None, ...] = ()
    provenance: _FunctionProvenance | None = None
    deterministic: bool = False
    mutates_input_slots: tuple[int, ...] = ()
    aliased_output_indices: frozenset[int] = frozenset()
    output_origins: tuple[frozenset[int], ...] = ()
    output_input_aliases: tuple[frozenset[int], ...] = ()
    input_alias_groups: tuple[frozenset[int], ...] = ()
    passthrough_input_slots: tuple[int, ...] = ()
    safe_reshape_ops: frozenset[int] = frozenset()
    device: torch.device = field(default_factory=_default_cpu_device)
    compile_mode: str = _COMPILE_MODE_DEFAULT
    has_while_loop: bool = False
    dynamic_input_slots: frozenset[int] = frozenset()
    static_input_slots: frozenset[int] = frozenset()
    host_bound_handles: frozenset[int] = frozenset()
    bound_handle_tiers: dict[int, int] = field(default_factory=dict[int, int])
    fold_plan: _ConstantFoldPlan | None = None
    _compiled_entry: _CompiledGraphCacheEntry | None = None
    _compiled_succeeded: bool = False
    _compiled_while_subgraphs: bool = field(default=False, init=False, repr=False)
    _compile_outcome: worker_stats.CompileOutcome = field(
        default=worker_stats.CompileOutcome(worker_stats.CompileStatus.DISABLED),
        init=False,
        repr=False,
    )
    _bound_handle_set: frozenset[int] = field(default=frozenset(), init=False, repr=False)
    _bound_cache: worker_memory.BoundHandleCache | None = field(
        default=None, init=False, repr=False
    )
    _bound_cache_unregister: Callable[[worker_memory.BoundHandleCache], None] | None = field(
        default=None, init=False, repr=False
    )
    _prev_cudagraph_inputs: tuple[_InputAddressRef, ...] | None = field(
        default=None, init=False, repr=False
    )
    _aoti_cudagraphs: _AOTICudagraphCache = field(
        default_factory=lambda: _AOTICudagraphCache(), init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._bound_handle_set = frozenset(self.bound_input_handles)

    @property
    def total_inputs(self) -> int:
        return self.num_inputs + len(self.bound_input_handles) + self.num_static_inputs

    @property
    def bound_handle_set(self) -> frozenset[int]:
        return self._bound_handle_set

    @property
    def bound_cache(self) -> worker_memory.BoundHandleCache | None:
        return self._bound_cache

    @property
    def num_outputs(self) -> int:
        return len(self.output_slots)

    @property
    def uses_active_cudagraphs(self) -> bool:
        """Reports whether this function has an active compiled entry using CUDA graphs."""
        entry = self._compiled_entry
        return entry is not None and entry.is_active and entry.use_cudagraphs

    @property
    def compile_outcome(self) -> worker_stats.CompileOutcome:
        if self.fold_plan is not None:
            return self.fold_plan.residual_fn.compile_outcome
        entry = self._compiled_entry
        if entry is not None and entry.fallback_outcome is not None:
            return entry.fallback_outcome
        if self._compiled_while_subgraphs:
            return self._while_loop_compile_outcome()
        return self._compile_outcome

    def _while_loop_compile_outcome(self) -> worker_stats.CompileOutcome:
        """Aggregates compile outcomes across host-driven while_loop subgraphs."""
        has_uncompiled = False
        has_compiled = False
        compiled_backend = ""
        uncompiled_backend = ""
        for op in self.ops:
            if op.while_loop is None:
                continue
            for sub in op.while_loop.host_subgraphs:
                outcome = sub.compile_outcome
                if outcome.status == worker_stats.CompileStatus.EAGER_FALLBACK:
                    return outcome
                if outcome.status == worker_stats.CompileStatus.COMPILED:
                    has_compiled = True
                    if outcome.backend and not compiled_backend:
                        compiled_backend = outcome.backend
                elif outcome.status == worker_stats.CompileStatus.UNCOMPILED:
                    has_uncompiled = True
                    if outcome.backend and not uncompiled_backend:
                        uncompiled_backend = outcome.backend
        if has_compiled:
            return worker_stats.CompileOutcome(
                worker_stats.CompileStatus.COMPILED, compiled_backend or uncompiled_backend
            )
        if has_uncompiled:
            return worker_stats.CompileOutcome(
                worker_stats.CompileStatus.UNCOMPILED, uncompiled_backend
            )
        return worker_stats.CompileOutcome(worker_stats.CompileStatus.DISABLED)

    def _record_compiled(self, backend: str) -> None:
        self._compile_outcome = worker_stats.CompileOutcome(
            worker_stats.CompileStatus.COMPILED, backend
        )

    def record_eager_fallback(self, backend: str, error: str) -> None:
        self._compile_outcome = worker_stats.CompileOutcome(
            worker_stats.CompileStatus.EAGER_FALLBACK,
            backend,
            worker_stats.format_compile_error(error) if error else "",
        )

    def attach_bound_cache(
        self,
        cache: worker_memory.BoundHandleCache,
        unregister: Callable[[worker_memory.BoundHandleCache], None],
    ) -> None:
        """Attaches a memory-manager bound-handle cache to this function."""
        self._detach_bound_cache()
        self._bound_cache = cache
        self._bound_cache_unregister = unregister

    def _detach_bound_cache(self) -> None:
        cache = self._bound_cache
        unregister = self._bound_cache_unregister
        self._bound_cache = None
        self._bound_cache_unregister = None
        if cache is not None:
            if unregister is not None:
                unregister(cache)
            else:
                cache.entries = None

    def _detach_compiled_entry(self) -> None:
        self._prev_cudagraph_inputs = None
        self._aoti_cudagraphs.clear()
        entry = self._compiled_entry
        if entry is None:
            return
        fb = entry.fallback_outcome
        if (
            self._compile_outcome.status != worker_stats.CompileStatus.EAGER_FALLBACK
            and fb is not None
        ):
            self._compile_outcome = fb
        self._compiled_entry = None
        entry.release_holder()

    def _has_unclassified_cudagraph_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> bool:
        """Reports whether any dynamic input might be a persistent tensor not yet marked static."""
        mutated = frozenset(self.mutates_input_slots)
        for idx in range(self.num_inputs):
            inp = inputs[idx]
            if (
                not inp.read_only
                and idx not in mutated
                and idx not in self.dynamic_input_slots
                and idx not in self.static_input_slots
                and getattr(inp.tensor, "_dynamo_static_input_type", None) is None
            ):
                return True
        return False

    def _classify_cudagraph_static_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
        mutated_slots: frozenset[int],
        *,
        update_snapshot: bool = True,
    ) -> list[bool]:
        """Classifies each input as static (live address) or dynamic (copied into a buffer)."""
        prev_inputs = self._prev_cudagraph_inputs
        static_mask: list[bool] = []
        for idx, inp in enumerate(inputs):
            tensor = inp.tensor
            if (
                idx in mutated_slots
                or idx >= self.num_inputs
                or idx in self.static_input_slots
            ):
                static_mask.append(True)
            elif idx in self.dynamic_input_slots:
                static_mask.append(False)
            elif inp.read_only or getattr(tensor, "_dynamo_static_input_type", None) is not None:
                static_mask.append(True)
            elif prev_inputs is not None and idx < len(prev_inputs):
                prev_ref, prev_ptr = prev_inputs[idx]
                static_mask.append(prev_ref() is tensor and prev_ptr == tensor.data_ptr())
            else:
                static_mask.append(False)
        if update_snapshot:
            self._prev_cudagraph_inputs = _snapshot_input_refs(inputs[: self.num_inputs])
        return static_mask

    def _mark_cudagraph_static_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_snapshot: bool = True,
    ) -> None:
        """Marks mutated, read-only, bound, and persistent inputs as unguarded static addresses."""
        static_mask = self._classify_cudagraph_static_inputs(
            inputs, frozenset(self.mutates_input_slots), update_snapshot=update_snapshot
        )
        for inp, is_static in zip(inputs, static_mask, strict=True):
            if is_static:
                _mark_unguarded_static(inp.tensor)

    def snapshot_cudagraph_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> tuple[_InputAddressRef, ...] | None:
        """Captures input tensor identities when CUDA graphs are active on this function."""
        entry = self._compiled_entry
        if entry is not None and entry.use_cudagraphs:
            return _snapshot_input_refs(inputs[: self.num_inputs])
        return None

    def commit_cudagraph_snapshot_refs(
        self,
        snapshot: tuple[_InputAddressRef, ...],
    ) -> None:
        """Commits a captured input snapshot when CUDA graphs remain active."""
        entry = self._compiled_entry
        if entry is not None and entry.use_cudagraphs:
            self._prev_cudagraph_inputs = snapshot

    def _should_compile_while_subgraphs(self, backend: str) -> bool:
        """Reports whether while_loop ops in this function should compile per subgraph."""
        if not self.has_while_loop:
            return False
        for op in self.ops:
            wl = op.while_loop
            if wl is None:
                continue
            if wl.lowering == worker_pb2.WHILE_LOOP_LOWERING_SUBGRAPHS:
                return True
            if backend == "inductor" and wl.lowering != worker_pb2.WHILE_LOOP_LOWERING_SCAN:
                return True
        return False

    def compile(
        self,
        compiled_cache: _CompiledGraphCache | None = None,
        *,
        inductor_cache_dir: str = "",
        xla_cache_dir: str = "",
        torchtpu_cache_dir: str = "",
        define_aoti_dir: str = "",
        define_aoti_mode: DefineAOTIMode = "sync",
    ) -> None:
        """Compiles the op graph for self.device, reusing compiled_cache when provided."""
        self._detach_compiled_entry()
        if self.fold_plan is not None:
            self.fold_plan.residual_fn.compile(
                compiled_cache, inductor_cache_dir=inductor_cache_dir,
                xla_cache_dir=xla_cache_dir, torchtpu_cache_dir=torchtpu_cache_dir,
                define_aoti_dir=define_aoti_dir, define_aoti_mode=define_aoti_mode,
            )
            return
        self._compiled_while_subgraphs = False
        self._compile_outcome = worker_stats.CompileOutcome(worker_stats.CompileStatus.DISABLED)
        backend = _compile_backend_for_device(self.device)
        if not self.ops or not backend:
            return
        # Compile active host subgraphs individually when the planner requests
        # WHILE_LOOP_LOWERING_SUBGRAPHS on any backend, or by default on
        # Inductor (CPU/CUDA) for UNSPECIFIED/NATIVE loops. Otherwise compile
        # the whole graph via higher_order.scan (SCAN) or
        # higher_order.while_loop (UNSPECIFIED/NATIVE on TPU/OpenXLA).
        if self._should_compile_while_subgraphs(backend):
            for op in self.ops:
                if op.while_loop is not None:
                    for sub in op.while_loop.host_subgraphs:
                        sub.compile(
                            compiled_cache,
                            inductor_cache_dir=inductor_cache_dir,
                            xla_cache_dir=xla_cache_dir,
                            torchtpu_cache_dir=torchtpu_cache_dir,
                            define_aoti_dir=define_aoti_dir,
                            define_aoti_mode=define_aoti_mode,
                        )
            self._compiled_while_subgraphs = True
            self._compile_outcome = self._while_loop_compile_outcome()
            return
        if compiled_cache is not None:
            entry = compiled_cache.get_or_compile(
                self,
                self.device,
                define_aoti_dir=define_aoti_dir,
                define_aoti_mode=define_aoti_mode,
            )
        else:
            active_aoti_dir = define_aoti_dir if backend == "inductor" and define_aoti_mode != "off" else ""
            entry = _build_compiled_graph_entry(
                self,
                self.device,
                _compiled_graph_cache_key(self, self.device),
                inductor_cache_dir=inductor_cache_dir,
                xla_cache_dir=xla_cache_dir,
                torchtpu_cache_dir=torchtpu_cache_dir,
                active_aoti_dir=active_aoti_dir,
                define_aoti_mode=define_aoti_mode if active_aoti_dir else "off",
            )
        self._compiled_entry = entry
        if entry is None:
            if self._compile_outcome.status != worker_stats.CompileStatus.EAGER_FALLBACK:
                self.record_eager_fallback(backend, "")
            return
        self._compile_outcome = worker_stats.CompileOutcome(
            worker_stats.CompileStatus.COMPILED
            if entry.warmed
            else worker_stats.CompileStatus.UNCOMPILED,
            entry.backend,
        )

    def validate_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> None:
        """Rejects direct and view-mediated mutations of read-only inputs before prepare_mutation runs."""
        if len(inputs) != self.total_inputs:
            raise ValueError(
                f"function {self.name or '<unnamed>'!r} expects {self.total_inputs} inputs, got {len(inputs)}"
            )
        if not any(inputs[s].read_only for s in self.mutates_input_slots):
            return
        slots: list[_SlotValue] = [_EMPTY_SLOT] * self.num_slots
        for idx, entry in enumerate(inputs):
            slots[idx] = _SlotValue(value=entry.tensor, read_only=entry.read_only)
        for op_idx, op in enumerate(self.ops):
            if op.while_loop is not None:
                wl = op.while_loop
                loop_entries = [slots[s] for s in (*wl.carried_slots, *wl.invariant_slots)]
                ro_flags = [e.read_only for e in loop_entries]
                n_carried = len(wl.carried_slots)
                for _ in range(n_carried):
                    changed = False
                    for k in range(n_carried):
                        if not ro_flags[k] and any(ro_flags[src] for src in wl.body.output_input_aliases[k]):
                            ro_flags[k] = True
                            changed = True
                    if not changed:
                        break
                ro_ref = next(
                    (e.value for e in loop_entries if e.read_only and isinstance(e.value, torch.Tensor)),
                    None,
                )
                body_inputs = [
                    worker_memory.ResidentTensor(
                        tensor=(
                            e.value
                            if isinstance(e.value, torch.Tensor)
                            else (ro_ref if is_ro and ro_ref is not None else torch.empty(0))
                        ),
                        read_only=is_ro,
                    )
                    for e, is_ro in zip(loop_entries, ro_flags, strict=True)
                ]
                try:
                    wl.body.validate_inputs(body_inputs)
                except _ReadOnlyTensorError as e:
                    raise _ReadOnlyTensorError(f"op[{op_idx}] (while_loop.body): {e}") from e
                for offset in range(n_carried):
                    if ro_flags[offset]:
                        val = loop_entries[offset].value
                        slots[op.output_start + offset] = _SlotValue(
                            value=val if isinstance(val, torch.Tensor) else ro_ref, read_only=True
                        )
                continue
            op_fn = op.fn
            if op_fn is None:
                continue
            ro_tensors: list[torch.Tensor] = []
            args = [a.eval_with_ro(slots, ro_tensors) for a in op.args]
            kwargs = {k: v.eval_with_ro(slots, ro_tensors) for k, v in op.kwargs}
            if not ro_tensors:
                continue
            try:
                return_aliasing = _reject_read_only_mutation(
                    op.op_name, op_fn, args, kwargs, ro_tensors
                )
            except _ReadOnlyTensorError as e:
                raise _ReadOnlyTensorError(f"op[{op_idx}] ({op.op_name}): {e}") from e
            ro_slot = _SlotValue(value=ro_tensors[0], read_only=True)
            if op.unpack_outputs > 0:
                for offset in range(op.unpack_outputs):
                    if return_aliasing.for_item(offset):
                        slots[op.output_start + offset] = ro_slot
            elif return_aliasing.any_may_alias():
                slots[op.output_start] = ro_slot

    def execute_with_compile_info(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_cudagraph_snapshot: bool = True,
        deferred_snapshots: _DeferredCudagraphSnapshots | None = None,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        if (fold_plan := self.fold_plan) is not None:
            if len(inputs) != self.total_inputs:
                raise ValueError(f"function {self.name or '<unnamed>'!r} expects {self.total_inputs} inputs, got {len(inputs)}")
            check_mutated = bool(self.mutates_input_slots)
            mutated_entries = [inputs[s] for s in self.mutates_input_slots] if check_mutated else ()
            folded = fold_plan.resolve_folded(
                [inputs[s] for s in fold_plan.source_bound_slots],
                check_mutated=check_mutated,
                mutated_entries=mutated_entries,
            )
            if folded is None:
                if self.has_while_loop:
                    return _execute_function_with_compile_info(
                        self,
                        inputs,
                        update_cudagraph_snapshot=update_cudagraph_snapshot,
                        deferred_snapshots=deferred_snapshots,
                        speculation_depth=speculation_depth,
                        speculation_drafter=speculation_drafter,
                        speculation_stats=speculation_stats,
                    )
                return execute_function(self, inputs), False
            residual_inputs = [*inputs[: self.num_inputs], *(inputs[s] for s in fold_plan.kept_bound_slots), *folded]
            return fold_plan.residual_fn.execute_with_compile_info(
                residual_inputs,
                update_cudagraph_snapshot=update_cudagraph_snapshot,
                deferred_snapshots=deferred_snapshots,
                speculation_depth=speculation_depth,
                speculation_drafter=speculation_drafter,
                speculation_stats=speculation_stats,
            )
        entry = self._compiled_entry
        if entry is None or not entry.is_active:
            self._detach_compiled_entry()
            if self.has_while_loop:
                return _execute_function_with_compile_info(
                    self,
                    inputs,
                    update_cudagraph_snapshot=update_cudagraph_snapshot,
                    deferred_snapshots=deferred_snapshots,
                    speculation_depth=speculation_depth,
                    speculation_drafter=speculation_drafter,
                    speculation_stats=speculation_stats,
                )
            return execute_function(self, inputs), False
        self.validate_inputs(inputs)
        return self._execute_compiled(
            entry, inputs, update_cudagraph_snapshot=update_cudagraph_snapshot
        )

    def execute(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> list[worker_memory.ResidentTensor]:
        return self.execute_with_compile_info(inputs)[0]

    def _resolve_auto_aoti_package_locked(
        self,
        entry: _CompiledGraphCacheEntry,
        define_aoti_dir: str,
        package_key: str,
        input_tensors: Sequence[torch.Tensor],
    ) -> tuple[CompiledPackageFunction | None, bool]:
        """Loads a cached .pt2 in auto mode or schedules a background build on miss."""
        builder = entry.define_aoti_builder
        state = builder.state(package_key) if builder is not None else None
        if state in ("pending", "failed"):
            return None, False
        remote_cache = entry.define_aoti_cache if state is None else None
        try:
            pkg, corrupted = _try_load_define_aoti_package(
                self, define_aoti_dir, package_key, remote_cache=remote_cache
            )
        except Exception as exc:
            if builder is not None:
                builder.mark(package_key, "failed")
            else:
                entry.aoti_disabled = True
            entry.aoti_error = worker_stats.format_compile_exception(exc)
            _LOG.warning(
                "DefineFunction AOTInductor load failed; falling back to Inductor "
                "function=%s device=%s key=%s error=%s",
                self.name or "<unnamed>",
                self.device,
                package_key,
                exc,
            )
            return None, False
        if pkg is not None:
            entry.compile_generation += 1
            return pkg, True
        if builder is None:
            return None, False
        if corrupted and state == "built":
            builder.mark(package_key, "failed")
            return None, False
        if state is None:
            builder.mark(package_key, "missed")
        job = _make_define_aoti_build_job(
            self,
            define_aoti_dir,
            package_key,
            input_tensors,
            remote_cache=entry.define_aoti_cache,
        )
        if job is not None:
            builder.enqueue(job)
        return None, False

    def _try_execute_aoti(
        self,
        entry: _CompiledGraphCacheEntry,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_cudagraph_snapshot: bool = True,
    ) -> tuple[list[worker_memory.ResidentTensor] | None, bool]:
        """Executes inputs via a persistent AOTInductor .pt2 package.

        Returns ``(outputs, compiled_or_waited)``. On fallback, ``outputs`` is
        ``None`` while ``compiled_or_waited`` preserves whether this call ran or
        waited on an AOTI compile/load attempt.
        """
        define_aoti_dir = entry.define_aoti_dir
        if not define_aoti_dir or entry.aoti_disabled:
            return None, False
        input_tensors = [e.tensor for e in inputs]
        if self.mutates_input_slots and _has_aliased_mutated_inputs(
            input_tensors, self.mutates_input_slots
        ):
            return None, False
        pkg: CompiledPackageFunction | None = None
        package_key = ""
        compiled_or_waited = False
        evicted_to_close: list[CompiledPackageFunction] = []
        gen_before = entry.compile_generation
        with entry.lock:
            if entry.compile_generation != gen_before:
                compiled_or_waited = True
            if not entry.aoti_disabled:
                if not entry.aoti_kernel_digest:
                    from . import lower

                    entry.aoti_kernel_digest = lower.kernel_digest()
                package_key = _define_aoti_package_key(
                    entry.key[1], self.device, input_tensors, entry.aoti_kernel_digest
                )
                pkg = entry.aoti_packages.get(package_key)
                if pkg is not None:
                    entry.aoti_packages.move_to_end(package_key)
                elif entry.define_aoti_mode == "auto":
                    pkg, loaded = self._resolve_auto_aoti_package_locked(
                        entry, define_aoti_dir, package_key, input_tensors
                    )
                    compiled_or_waited = compiled_or_waited or loaded
                else:
                    compiled_or_waited = True
                    try:
                        pkg = _load_or_compile_define_aoti_package(
                            self,
                            define_aoti_dir,
                            package_key,
                            input_tensors,
                            remote_cache=entry.define_aoti_cache,
                        )
                    except Exception as exc:
                        entry.aoti_disabled = True
                        entry.aoti_error = worker_stats.format_compile_exception(exc)
                        _LOG.warning(
                            "DefineFunction AOTInductor compile/load failed; falling back to Inductor "
                            "function=%s device=%s key=%s error=%s",
                            self.name or "<unnamed>",
                            self.device,
                            package_key,
                            exc,
                        )
                    finally:
                        entry.compile_generation += 1
                if pkg is not None:
                    if package_key not in entry.aoti_packages:
                        entry.aoti_packages[package_key] = pkg
                        entry.aoti_packages.move_to_end(package_key)
                        while len(entry.aoti_packages) > _DEFAULT_MAX_AOTI_SPECIALIZATIONS:
                            _, dropped = entry.aoti_packages.popitem(last=False)
                            if entry.aoti_active == 0:
                                evicted_to_close.append(dropped)
                            else:
                                entry.aoti_retired.append(dropped)
                    entry.aoti_active += 1
        for dropped in evicted_to_close:
            dropped.close()
        if pkg is None:
            return None, compiled_or_waited
        try:
            if entry.use_cudagraphs and isinstance(pkg, _AOTIPackageFunction):
                mutated_slots = (
                    frozenset(self.mutates_input_slots) | pkg.mutated_inputs
                    if pkg.mutated_inputs is not None
                    else frozenset(pkg.mutates_input_slots)
                )
                allow_capture = not (
                    self._prev_cudagraph_inputs is None
                    and self._has_unclassified_cudagraph_inputs(inputs)
                )
                static_mask = tuple(
                    self._classify_cudagraph_static_inputs(
                        inputs, mutated_slots, update_snapshot=False
                    )
                )
                outputs = self._aoti_cudagraphs.execute(
                    package_key,
                    pkg,
                    self.device,
                    inputs,
                    static_mask,
                    allow_capture=allow_capture,
                    address_static_slots=self.static_input_slots,
                )
                if update_cudagraph_snapshot:
                    self._prev_cudagraph_inputs = _snapshot_input_refs(inputs[: self.num_inputs])
            else:
                outputs = pkg.execute(inputs)
        except _ReadOnlyTensorError:
            raise
        except Exception as exc:
            if self.mutates_input_slots and self._compiled_succeeded:
                raise
            with entry.lock:
                entry.aoti_disabled = True
                entry.aoti_error = worker_stats.format_compile_exception(exc)
                if entry.define_aoti_builder is not None:
                    entry.define_aoti_builder.mark(package_key, "failed")
                dropped_pkg = entry.aoti_packages.pop(package_key, None)
                if dropped_pkg is not None:
                    entry.aoti_retired.append(dropped_pkg)
            _LOG.warning(
                "DefineFunction AOTInductor execution failed; falling back to Inductor "
                "function=%s device=%s key=%s error=%s",
                self.name or "<unnamed>",
                self.device,
                package_key,
                exc,
            )
            return None, compiled_or_waited
        finally:
            retired_to_close: list[CompiledPackageFunction] = []
            with entry.lock:
                entry.aoti_active -= 1
                if entry.aoti_active == 0 and entry.aoti_retired:
                    retired_to_close = list(entry.aoti_retired)
                    entry.aoti_retired.clear()
            for retired in retired_to_close:
                retired.close()
        self._compiled_succeeded = True
        self._record_compiled("aoti")
        return outputs, compiled_or_waited

    def _execute_compiled(
        self,
        entry: _CompiledGraphCacheEntry,
        inputs: Sequence[worker_memory.ResidentTensor],
        *,
        update_cudagraph_snapshot: bool = True,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        compiled_or_waited = False
        if entry.define_aoti_dir:
            aoti_outputs, aoti_compiled = self._try_execute_aoti(
                entry, inputs, update_cudagraph_snapshot=update_cudagraph_snapshot
            )
            compiled_or_waited = compiled_or_waited or aoti_compiled
            if aoti_outputs is not None:
                return aoti_outputs, compiled_or_waited
            if entry.compiled is None:
                gen_before = entry.compile_generation
                with entry.lock:
                    if entry.compile_generation != gen_before:
                        compiled_or_waited = True
                    if entry.compiled is None and entry.define_aoti_dir:
                        compiled_or_waited = True
                        try:
                            compiled_graph = _compile_op_graph(
                                self, self.device, inductor_cache_dir=entry.backend_cache_dir
                            )
                        finally:
                            entry.compile_generation += 1
                        if compiled_graph is not None:
                            entry.compiled = compiled_graph.compiled
                            entry.backend = compiled_graph.backend
                            entry.forward_code = compiled_graph.forward_code
                            entry.linecache_keys = compiled_graph.linecache_keys
                            entry.use_cudagraphs = compiled_graph.use_cudagraphs
                        else:
                            fb_backend = (
                                self._compile_outcome.backend
                                if self._compile_outcome.error
                                else entry.backend
                            )
                            fb_error = self._compile_outcome.error or entry.aoti_error
                            entry.record_fallback(fb_backend, fb_error)
                            entry.invalidate()
                            self.record_eager_fallback(fb_backend, fb_error)
                            self._detach_compiled_entry()
                            return execute_function(self, inputs), compiled_or_waited

        def _fallback(exc: Exception, *, already_warmed: bool) -> list[worker_memory.ResidentTensor]:
            if (
                (self._compiled_succeeded or already_warmed)
                and self.mutates_input_slots
                and not _is_compiler_error(exc)
            ):
                raise exc
            outputs = execute_function(self, inputs)
            err_text = worker_stats.format_compile_exception(exc)
            entry.record_fallback(entry.backend, err_text)
            self.record_eager_fallback(entry.backend, err_text)
            _LOG.warning(
                "DefineFunction compiled execution failed; falling back to eager execution "
                "function=%s device=%s backend=%s error=%s",
                self.name or "<unnamed>",
                self.device,
                entry.backend,
                exc,
            )
            self._detach_compiled_entry()
            return outputs

        use_xla_barrier = entry.backend == "openxla"
        use_cudagraphs = entry.use_cudagraphs

        # Dynamo freezes static_input_indices on the first compiled trace. When
        # a CUDA reduce-overhead function receives non-read-only, non-mutated
        # inputs such as LoRA parameters, buffers, or PutTensor weights, run
        # the first call eagerly to snapshot live tensor identities and device
        # addresses. The second call then marks persistent inputs static before
        # Inductor builds cudagraph_trees.
        if (
            use_cudagraphs
            and not entry.warmed
            and self._prev_cudagraph_inputs is None
            and self._has_unclassified_cudagraph_inputs(inputs)
        ):
            outputs = execute_function(self, inputs)
            if update_cudagraph_snapshot:
                self._prev_cudagraph_inputs = _snapshot_input_refs(inputs[: self.num_inputs])
            return outputs, compiled_or_waited

        def _invoke(compiled: Callable[..., object]) -> object:
            # Materialize pending lazy XLA IR inputs before entering OpenXLA and
            # submit the compiled HLO step afterward so surrounding eager ops do
            # not alter the graph signature and trigger recompilation.
            if use_xla_barrier:
                xla_step_barrier(wait=False)
            with torch.no_grad():
                if use_cudagraphs:
                    # Mark mutated buffers such as StaticCache KV tensors,
                    # read-only weights, and persistent non-mutated inputs with
                    # unguarded static addresses. Inductor cudagraph_trees then
                    # captures in-place mutations and skips per-call copies for
                    # persistent weights.
                    self._mark_cudagraph_static_inputs(
                        inputs, update_snapshot=update_cudagraph_snapshot
                    )
                    with _CUDAGRAPH_LOCK:
                        torch.compiler.cudagraph_mark_step_begin()
                        out = compiled(*(e.tensor for e in inputs))
                else:
                    out = compiled(*(e.tensor for e in inputs))
            if use_xla_barrier:
                xla_step_barrier(wait=False)
            return out

        ran_cold = False
        raw_out: object = None
        input_tensors = [e.tensor for e in inputs] if (not entry.warmed or entry.backend_cache is not None) else None
        sig = _input_signature(input_tensors) if (entry.backend_cache is not None and input_tensors is not None) else None
        if not entry.warmed or (sig is not None and sig not in entry.synced_signatures):
            gen_before = entry.compile_generation
            with entry.lock:
                if entry.compile_generation != gen_before:
                    compiled_or_waited = True
                compiled = entry.compiled
                if compiled is None:
                    self._detach_compiled_entry()
                    return execute_function(self, inputs), compiled_or_waited
                if not entry.warmed or (sig is not None and sig not in entry.synced_signatures):
                    was_warmed = entry.warmed
                    compiled_or_waited = True
                    try:
                        try:
                            raw_out = _run_with_backend_cache_sync(
                                entry.backend_cache,
                                entry.backend,
                                entry.backend_cache_dir,
                                self.device,
                                entry.key[1],
                                input_tensors if input_tensors is not None else [e.tensor for e in inputs],
                                functools.partial(_invoke, compiled),
                                compile_mode=self.compile_mode,
                            )
                        finally:
                            entry.compile_generation += 1
                    except Exception as exc:
                        outputs = _fallback(exc, already_warmed=was_warmed)
                        entry.invalidate()
                        return outputs, compiled_or_waited
                    entry.warmed = True
                    if sig is not None:
                        _record_synced_signature(entry.synced_signatures, sig)
                    ran_cold = True
                else:
                    compiled_or_waited = True

        if not ran_cold:
            compiled = entry.compiled
            if compiled is None:
                self._detach_compiled_entry()
                return execute_function(self, inputs), compiled_or_waited
            try:
                raw_out = _invoke(compiled)
            except Exception as exc:
                outputs = _fallback(exc, already_warmed=True)
                with entry.lock:
                    entry.invalidate()
                return outputs, compiled_or_waited

        self._compiled_succeeded = True
        self._record_compiled(entry.backend)
        raw_outputs: Sequence[object] = (
            raw_out if (_is_object_tuple(raw_out) or _is_object_list(raw_out)) else (raw_out,)
        )
        return (
            _wrap_package_outputs(
                self.name or "<unnamed>",
                self.num_outputs,
                raw_outputs,
                inputs,
                self.output_input_aliases,
            ),
            compiled_or_waited,
        )

    def _demote_after_fold(
        self, fold_plan: _ConstantFoldPlan, input_handles: Sequence[int],
        source_entries: list[worker_memory.ResidentTensor], folded: tuple[worker_memory.ResidentTensor, ...],
        prefetcher: worker_memory.CallPrefetcher, demote_sources: Callable[[frozenset[int]], frozenset[int]],
    ) -> None:
        folded_skeys = {k for e in folded if (k := worker_memory.storage_key(e.tensor)) is not None}
        folded_ids = {id(e.tensor) for e in folded}
        aliased = {
            input_handles[s] for s, e in zip(fold_plan.source_bound_slots, source_entries, strict=True)
            if id(e.tensor) in folded_ids or ((k := worker_memory.storage_key(e.tensor)) is not None and k in folded_skeys)
        }
        candidates = fold_plan.fold_only_bound_handles - aliased - set(input_handles[: self.num_inputs])
        source_entries.clear()
        if candidates:
            prefetcher.unpin(list(candidates))
            if demoted := demote_sources(candidates):
                fold_plan.mark_demoted(demoted, input_handles)

    def _resolve_folded_inputs(
        self, fold_plan: _ConstantFoldPlan, input_handles: Sequence[int], prefetcher: worker_memory.CallPrefetcher,
        input_skeys: set[worker_memory.StorageKey] | None, bound_entries: Sequence[worker_memory.ResidentTensor],
        kept_idx: dict[int, int], has_kept: bool, demote_sources: Callable[[frozenset[int]], frozenset[int]] | None,
    ) -> tuple[worker_memory.ResidentTensor, ...] | None:
        def fetch(s: int) -> worker_memory.ResidentTensor:
            return bound_entries[kept_idx[s]] if (has_kept and s in kept_idx) else prefetcher.await_handle(input_handles[s])

        check_mut = bool(self.mutates_input_slots)
        mut_h = [input_handles[s] for s in self.mutates_input_slots] if check_mut else []
        mut_e = [fetch(s) for s in self.mutates_input_slots] if check_mut else []
        if (mask := fold_plan.demoted_slot_mask()) is not None:
            prefetcher.schedule([input_handles[s] for s, d in zip(fold_plan.source_bound_slots, mask, strict=True) if not d and not (has_kept and s in kept_idx)])
            cached_src: list[worker_memory.ResidentTensor | None] = [None if d else fetch(s) for s, d in zip(fold_plan.source_bound_slots, mask, strict=True)]
            hit, folded = fold_plan.resolve_cached_folded(cached_src, check_mutated=check_mut, mutated_entries=mut_e, mutated_handles=mut_h)
            if hit:
                if folded is not None and input_skeys is not None:
                    input_skeys.update(k for e in cached_src if e is not None and (k := worker_memory.storage_key(e.tensor)) is not None)
                return folded
            cached_src.clear()
        prefetcher.schedule([input_handles[s] for s in fold_plan.source_bound_slots if not (has_kept and s in kept_idx)])
        src = [fetch(s) for s in fold_plan.source_bound_slots]
        folded = fold_plan.resolve_folded(src, check_mutated=check_mut, mutated_entries=mut_e, mutated_handles=mut_h)
        if folded is not None:
            if input_skeys is not None:
                input_skeys.update(k for e in src if (k := worker_memory.storage_key(e.tensor)) is not None)
            if demote_sources is not None and fold_plan.fold_only_bound_handles:
                self._demote_after_fold(fold_plan, input_handles, src, folded, prefetcher, demote_sources)
        return folded

    def _execute_folded_with_prefetch(
        self,
        fold_plan: _ConstantFoldPlan,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor],
        *,
        demote_sources: Callable[[frozenset[int]], frozenset[int]] | None = None,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        kept_idx = {s: i for i, s in enumerate(fold_plan.kept_bound_slots)}
        has_kept = bool(bound_entries) and len(bound_entries) == len(fold_plan.kept_bound_slots)
        folded = self._resolve_folded_inputs(
            fold_plan, input_handles, prefetcher, input_skeys, bound_entries, kept_idx, has_kept, demote_sources
        )
        if folded is None:
            def run_eager(xs: Sequence[worker_memory.ResidentTensor]) -> tuple[list[worker_memory.ResidentTensor], bool]:
                if self.has_while_loop:
                    return _execute_function_with_compile_info(
                        self,
                        xs,
                        speculation_depth=speculation_depth,
                        speculation_drafter=speculation_drafter,
                        speculation_stats=speculation_stats,
                    )
                return execute_function(self, xs), False
            return _execute_all_inputs_with_prefetch(run_eager, input_handles, prefetcher, input_skeys)
        res_bound = (*bound_entries, *folded) if has_kept else folded
        res_handles = [*input_handles[: self.num_inputs], *(input_handles[s] for s in fold_plan.kept_bound_slots), *([0] * fold_plan.fold_fn.num_outputs)]
        return fold_plan.residual_fn.execute_with_prefetch(
            res_handles,
            prefetcher,
            lookahead,
            input_skeys,
            res_bound,
            speculation_depth=speculation_depth,
            speculation_drafter=speculation_drafter,
            speculation_stats=speculation_stats,
        )

    def execute_with_prefetch(
        self,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor] = (),
        *,
        demote_sources: Callable[[frozenset[int]], frozenset[int]] | None = None,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        if (fold_plan := self.fold_plan) is not None:
            return self._execute_folded_with_prefetch(
                fold_plan,
                input_handles,
                prefetcher,
                lookahead,
                input_skeys,
                bound_entries,
                demote_sources=demote_sources,
                speculation_depth=speculation_depth,
                speculation_drafter=speculation_drafter,
                speculation_stats=speculation_stats,
            )
        has_bound_cache = bool(bound_entries)
        bound_start = self.total_inputs - len(bound_entries) if has_bound_cache else self.total_inputs
        entry = self._compiled_entry
        if entry is not None:
            if entry.is_active:
                if has_bound_cache:
                    return _execute_with_bound_entries(
                        self.execute_with_compile_info,
                        input_handles[:bound_start],
                        bound_entries,
                        prefetcher,
                        input_skeys,
                    )
                return _execute_all_inputs_with_prefetch(
                    self.execute_with_compile_info, input_handles, prefetcher, input_skeys
                )
            self._detach_compiled_entry()
        slots: list[_SlotValue] = [_EMPTY_SLOT] * self.num_slots
        loaded_inputs: set[int] = set()
        num_ops = len(self.ops)

        def step_handles(step_idx: int) -> list[int]:
            if step_idx < num_ops:
                slot_indices = self.ops[step_idx].input_slots
            elif step_idx == num_ops:
                slot_indices = self.passthrough_input_slots
            else:
                return []
            if has_bound_cache:
                return [input_handles[s] for s in slot_indices if s < bound_start]
            return [input_handles[s] for s in slot_indices]

        def load_input_slots(slot_indices: Sequence[int]) -> None:
            for slot in slot_indices:
                if slot not in loaded_inputs:
                    if has_bound_cache and slot >= bound_start:
                        resident = bound_entries[slot - bound_start]
                    else:
                        resident = prefetcher.await_handle(input_handles[slot])
                    slots[slot] = _SlotValue(
                        value=resident.tensor,
                        read_only=resident.read_only,
                        shared_keys=resident.shared_weight_ids,
                    )
                    loaded_inputs.add(slot)
                    if (
                        input_skeys is not None
                        and (skey := worker_memory.storage_key(resident.tensor)) is not None
                    ):
                        input_skeys.add(skey)

        try:
            if lookahead > 0:
                initial = [
                    h for idx in range(min(num_ops + 1, lookahead)) for h in step_handles(idx)
                ]
                prefetcher.schedule(initial)

            def before_op(op_idx: int) -> None:
                prefetcher.schedule(step_handles(op_idx + lookahead if lookahead > 0 else op_idx))
                load_input_slots(self.ops[op_idx].input_slots)

            def after_ops() -> None:
                prefetcher.schedule(step_handles(num_ops))
                load_input_slots(self.passthrough_input_slots)

            if self.has_while_loop:
                return _run_function_ops_with_compile_info(
                    self,
                    slots,
                    before_op,
                    after_ops,
                    speculation_depth=speculation_depth,
                    speculation_drafter=speculation_drafter,
                    speculation_stats=speculation_stats,
                )
            return _run_function_ops(self, slots, before_op, after_ops), False
        finally:
            slots.clear()

    def close(self) -> None:
        self._detach_bound_cache()
        self._detach_compiled_entry()
        if self.fold_plan is not None:
            self.fold_plan.close()
        for op in self.ops:
            if op.while_loop is not None:
                op.while_loop.carry_buffers.clear()
                op.while_loop.cond.close()
                op.while_loop.body.close()
                if op.while_loop.speculation is not None:
                    op.while_loop.speculation.verify_body.close()
                    if op.while_loop.speculation.sample_guard is not None:
                        op.while_loop.speculation.sample_guard.close()
                    if op.while_loop.speculation.markov is not None:
                        op.while_loop.speculation.markov.clear()


def _abort_if_protected(
    handles: Sequence[int],
    protected: set[int],
    kind: str,
    context: grpc.ServicerContext,
    action: str = "free",
) -> None:
    blocked = [int(h) for h in handles if int(h) in protected]
    if blocked:
        context.abort(
            grpc.StatusCode.FAILED_PRECONDITION,
            f"cannot {action} engine-managed {kind} handles {blocked}",
        )


def _new_int_set() -> set[int]:
    return set()


def _execute_all_inputs_with_prefetch(
    run: Callable[[Sequence[worker_memory.ResidentTensor]], _T],
    input_handles: Sequence[int],
    prefetcher: worker_memory.CallPrefetcher,
    input_skeys: set[worker_memory.StorageKey] | None,
) -> _T:
    prefetcher.schedule(input_handles)
    inputs: list[worker_memory.ResidentTensor] = []
    try:
        for handle in input_handles:
            entry = prefetcher.await_handle(handle)
            inputs.append(entry)
            if (
                input_skeys is not None
                and (skey := worker_memory.storage_key(entry.tensor)) is not None
            ):
                input_skeys.add(skey)
        return run(inputs)
    finally:
        inputs.clear()


def _execute_with_bound_entries(
    run: Callable[[Sequence[worker_memory.ResidentTensor]], _T],
    dynamic_handles: Sequence[int],
    bound_entries: Sequence[worker_memory.ResidentTensor],
    prefetcher: worker_memory.CallPrefetcher,
    input_skeys: set[worker_memory.StorageKey] | None,
) -> _T:
    """Resolves only dynamic handles through prefetcher and appends cached bound entries."""
    prefetcher.schedule(dynamic_handles)
    inputs: list[worker_memory.ResidentTensor] = []
    try:
        for handle in dynamic_handles:
            inputs.append(prefetcher.await_handle(handle))
        inputs.extend(bound_entries)
        if input_skeys is not None:
            for entry in inputs:
                if (skey := worker_memory.storage_key(entry.tensor)) is not None:
                    input_skeys.add(skey)
        return run(inputs)
    finally:
        inputs.clear()


def _check_package_read_only_inputs(
    name: str,
    num_inputs: int,
    mutated_inputs: frozenset[int] | None,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> None:
    """Validates input count and rejects read-only handles in mutated positions."""
    if len(inputs) != num_inputs:
        raise ValueError(f"function {name!r} expects {num_inputs} inputs, got {len(inputs)}")
    if mutated_inputs is None:
        for idx, entry in enumerate(inputs):
            if entry.read_only:
                raise _ReadOnlyTensorError(
                    f"cannot pass read-only tensor as input[{idx}] to compiled function "
                    f"{name!r}: package lacks {aoti.MUTATED_INPUTS_METADATA_KEY} metadata"
                )
        return
    for idx in sorted(mutated_inputs):
        if inputs[idx].read_only:
            raise _ReadOnlyTensorError(
                f"cannot mutate read-only tensor at input[{idx}] of compiled function {name!r}"
            )


def _unflatten_call_args(
    name: str,
    in_spec: pytree.TreeSpec,
    tensors: Sequence[torch.Tensor],
) -> tuple[tuple[object, ...], dict[str, object]]:
    """Unflattens flat tensor inputs into (args, kwargs) matching an ExportedProgram call_spec."""
    unflat = pytree.tree_unflatten(list(tensors), in_spec)
    if not (_is_object_tuple(unflat) and len(unflat) == 2):
        raise RuntimeError(f"compiled function {name!r} has invalid input call_spec")
    args_obj, kwargs_obj = unflat
    if not _is_object_tuple(args_obj) or not _is_str_object_dict(kwargs_obj):
        raise RuntimeError(f"compiled function {name!r} has invalid input call_spec")
    return args_obj, kwargs_obj


@dataclass(slots=True)
class _AliasEntry:
    """Mutable alias metadata aggregated per tensor ID, _base ID, or storage pointer."""

    read_only: bool
    shared_ids: dict[int, None]


def _record_alias(
    table: dict[_T, _AliasEntry],
    key: _T,
    read_only: bool,
    shared_weight_ids: tuple[int, ...],
) -> None:
    entry = table.get(key)
    if entry is None:
        table[key] = _AliasEntry(read_only=read_only, shared_ids=dict.fromkeys(shared_weight_ids))
        return
    if read_only:
        entry.read_only = True
    for sid in shared_weight_ids:
        entry.shared_ids[sid] = None


def _wrap_package_outputs(
    name: str,
    num_outputs: int,
    raw_outputs: Sequence[object],
    inputs: Sequence[worker_memory.ResidentTensor],
    output_input_aliases: tuple[frozenset[int], ...] = (),
) -> list[worker_memory.ResidentTensor]:
    """Validates compiled package tensor outputs and propagates read-only aliasing."""
    if len(raw_outputs) != num_outputs:
        raise RuntimeError(
            f"compiled function {name!r} returned {len(raw_outputs)} outputs, expected {num_outputs}"
        )
    by_id: dict[int, _AliasEntry] = {}
    by_base: dict[int, _AliasEntry] = {}
    by_storage: dict[tuple[torch.device, int], _AliasEntry] = {}
    # Pin referenced _base tensors so Python cannot recycle their IDs during this call.
    pinned_bases: list[torch.Tensor] = []
    for entry in inputs:
        if not entry.read_only and not entry.shared_weight_ids:
            continue
        src = entry.tensor
        _record_alias(by_id, id(src), entry.read_only, entry.shared_weight_ids)
        dev = src.device
        if dev.type not in ("cpu", "cuda"):
            continue
        s_base = src._base
        if s_base is not None:
            pinned_bases.append(s_base)
            _record_alias(by_base, id(s_base), entry.read_only, entry.shared_weight_ids)
        s_storage = src.untyped_storage()
        s_ptr = s_storage.data_ptr()
        if s_ptr != 0 and s_storage.nbytes() > 0:
            _record_alias(by_storage, (dev, s_ptr), entry.read_only, entry.shared_weight_ids)

    outputs: list[worker_memory.ResidentTensor] = []
    for out_idx, value in enumerate(raw_outputs):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"output[{out_idx}] produced {type(value).__name__}, expected torch.Tensor")
        if not by_id:
            outputs.append(worker_memory.ResidentTensor(tensor=value))
            continue
        ro = False
        merged_sids: dict[int, None] | None = None
        alias_indices: frozenset[int] = (
            output_input_aliases[out_idx] if out_idx < len(output_input_aliases) else frozenset()
        )
        if alias_indices:
            for in_idx in sorted(alias_indices):
                in_entry = inputs[in_idx]
                ro = ro or in_entry.read_only
                if in_entry.shared_weight_ids:
                    if merged_sids is None:
                        merged_sids = {}
                    for sid in in_entry.shared_weight_ids:
                        merged_sids[sid] = None
        dev = value.device
        is_host_or_cuda = dev.type in ("cpu", "cuda")
        t_base = value._base if is_host_or_cuda else None
        storage_match: _AliasEntry | None = None
        if is_host_or_cuda and by_storage:
            t_storage = value.untyped_storage()
            t_ptr = t_storage.data_ptr()
            if t_ptr != 0 and t_storage.nbytes() > 0:
                storage_match = by_storage.get((dev, t_ptr))
        for match in (
            by_id.get(id(value)),
            by_id.get(id(t_base)) if t_base is not None else None,
            by_base.get(id(t_base)) if (t_base is not None and by_base) else None,
            storage_match,
        ):
            if match is None:
                continue
            ro = ro or match.read_only
            if match.shared_ids:
                if merged_sids is None:
                    merged_sids = dict(match.shared_ids)
                else:
                    merged_sids.update(match.shared_ids)
        outputs.append(
            worker_memory.ResidentTensor(
                tensor=value,
                read_only=ro,
                shared_weight_ids=tuple(merged_sids) if merged_sids else (),
            )
        )
    pinned_bases.clear()
    return outputs


_StaticLayout = tuple[tuple[int, ...], tuple[int, ...], int, torch.dtype, torch.device]
_DynamicLayout = tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.device]


def _static_layout(t: torch.Tensor) -> _StaticLayout:
    return (tuple(t.shape), t.stride(), int(t.storage_offset()), t.dtype, t.device)


def _dynamic_layout(t: torch.Tensor) -> _DynamicLayout:
    return (tuple(t.shape), t.stride(), t.dtype, t.device)


def _nonempty_storage_key(t: torch.Tensor) -> tuple[torch.device, int] | None:
    if t.device.type not in ("cpu", "cuda"):
        return None
    storage = t.untyped_storage()
    ptr = storage.data_ptr()
    return (t.device, ptr) if ptr != 0 and storage.nbytes() > 0 else None


class _CudagraphStaticInput(NamedTuple):
    slot: int
    ref: weakref.ref[torch.Tensor] | None
    data_ptr: int
    storage_ptr: int
    layout: _StaticLayout


class _CudagraphDynamicBuffer(NamedTuple):
    slot: int
    graph_tensor: torch.Tensor
    copy_dst: torch.Tensor
    copy_slices: tuple[slice, ...] | None
    layout: _DynamicLayout


class _CudagraphStaticOutputAlias(NamedTuple):
    input_index: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    dtype: torch.dtype


class _AOTICudagraphState(NamedTuple):
    pkg_ref: weakref.ref[_AOTIPackageFunction]
    static_mask: tuple[bool, ...]
    graph: torch.cuda.CUDAGraph
    static_inputs: tuple[_CudagraphStaticInput, ...]
    dynamic_buffers: tuple[_CudagraphDynamicBuffer, ...]
    outputs: tuple[torch.Tensor | _CudagraphStaticOutputAlias, ...]


def _alloc_dynamic_input_buffer(idx: int, tensor: torch.Tensor) -> _CudagraphDynamicBuffer | None:
    """Allocates a non-overlapping buffer matching tensor's shape and strides, or None if uncopyable."""
    layout = _dynamic_layout(tensor)
    if tensor.is_contiguous():
        buf = tensor.clone()
        return _CudagraphDynamicBuffer(idx, buf, buf, None, layout)
    strides = tensor.stride()
    if any(st < 0 for st in strides):
        return None
    has_bcast = any(sz > 1 and st == 0 for sz, st in zip(tensor.shape, strides, strict=True))
    slices = (
        tuple(slice(0, 1) if (sz > 1 and st == 0) else slice(None) for sz, st in zip(tensor.shape, strides, strict=True))
        if has_bcast
        else None
    )
    src = tensor[slices] if slices is not None else tensor
    if src.numel() > 0:
        max_off = 0
        for st, sz in sorted((st, sz) for sz, st in zip(src.shape, src.stride(), strict=True) if sz > 1):
            if st <= max_off:
                return None
            max_off += (sz - 1) * st
    base_buf = torch.empty_strided(src.shape, src.stride(), dtype=tensor.dtype, device=tensor.device)
    base_buf.copy_(src)
    return _CudagraphDynamicBuffer(
        idx, base_buf.expand(tensor.shape) if slices is not None else base_buf, base_buf, slices, layout
    )


def _matches_cudagraph(
    state: _AOTICudagraphState,
    pkg: _AOTIPackageFunction,
    inputs: Sequence[worker_memory.ResidentTensor],
    static_mask: tuple[bool, ...],
) -> bool:
    """Reports whether inputs match the captured package, static mask, addresses, and layouts."""
    if state.pkg_ref() is not pkg or state.static_mask != static_mask:
        return False
    for spec in state.static_inputs:
        t = inputs[spec.slot].tensor
        if (
            (spec.ref is not None and spec.ref() is not t)
            or t.data_ptr() != spec.data_ptr
            or t.untyped_storage().data_ptr() != spec.storage_ptr
            or _static_layout(t) != spec.layout
        ):
            return False
    return all(_dynamic_layout(inputs[db.slot].tensor) == db.layout for db in state.dynamic_buffers)


def _classify_cudagraph_outputs(
    name: str,
    expected: int,
    raw_outputs: Sequence[object],
    graph_inputs: Sequence[torch.Tensor],
    static_mask: Sequence[bool],
) -> tuple[torch.Tensor | _CudagraphStaticOutputAlias, ...]:
    """Separates graph-owned outputs from outputs that alias a static input."""
    if len(raw_outputs) != expected:
        raise RuntimeError(f"compiled function {name!r} returned {len(raw_outputs)} outputs, expected {expected}")
    static_by_id: dict[int, int] = {}
    static_by_storage: dict[tuple[torch.device, int], int] = {}
    for idx, is_static in enumerate(static_mask):
        if is_static:
            src = graph_inputs[idx]
            static_by_id[id(src)] = idx
            if (skey := _nonempty_storage_key(src)) is not None:
                static_by_storage.setdefault(skey, idx)

    classified: list[torch.Tensor | _CudagraphStaticOutputAlias] = []
    for out_idx, value in enumerate(raw_outputs):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"output[{out_idx}] produced {type(value).__name__}, expected torch.Tensor")
        alias_idx = static_by_id.get(id(value))
        if alias_idx is None and (skey := _nonempty_storage_key(value)) is not None:
            alias_idx = static_by_storage.get(skey)
        if alias_idx is not None and not value.is_conj() and not value.is_neg():
            classified.append(
                _CudagraphStaticOutputAlias(
                    alias_idx, tuple(value.shape), value.stride(), int(value.storage_offset()), value.dtype
                )
            )
        else:
            classified.append(value)
    return tuple(classified)


def _materialize_cudagraph_outputs(
    state: _AOTICudagraphState,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> list[object]:
    """Clones graph-owned outputs so later replays cannot overwrite retained TensorTable outputs."""
    outputs: list[object] = []
    for out in state.outputs:
        if isinstance(out, _CudagraphStaticOutputAlias):
            src = inputs[out.input_index].tensor
            if (src.dtype, tuple(src.shape), src.stride(), int(src.storage_offset())) == (
                out.dtype, out.shape, out.stride, out.storage_offset
            ):
                outputs.append(src)
            else:
                outputs.append(
                    torch.empty(0, dtype=out.dtype, device=src.device).set_(
                        src.untyped_storage(), out.storage_offset, out.shape, out.stride
                    )
                )
        else:
            outputs.append(out.clone())
    return outputs


def _replay_cudagraph(
    state: _AOTICudagraphState,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> list[object]:
    for db in state.dynamic_buffers:
        src = inputs[db.slot].tensor
        db.copy_dst.copy_(src[db.copy_slices] if db.copy_slices is not None else src)
    state.graph.replay()
    return _materialize_cudagraph_outputs(state, inputs)


class _AOTICudagraphCache:
    """Per-_CompiledFunction cache of captured CUDA graphs for AOTInductor packages."""

    def __init__(self, max_entries: int = _DEFAULT_MAX_AOTI_SPECIALIZATIONS) -> None:
        self._max_entries = max_entries
        self._states: OrderedDict[str, _AOTICudagraphState] = OrderedDict()
        self._disabled_keys: set[str] = set()

    def clear(self) -> None:
        with _CUDAGRAPH_LOCK:
            self._states.clear()
            self._disabled_keys.clear()

    def _put(self, key: str, state: _AOTICudagraphState) -> None:
        self._states[key] = state
        self._states.move_to_end(key)
        while len(self._states) > self._max_entries:
            self._states.popitem(last=False)

    def _capture(
        self,
        package_key: str,
        pkg: _AOTIPackageFunction,
        loader: aoti.PackageLoader,
        cuda_dev: torch.device | None,
        inputs: Sequence[worker_memory.ResidentTensor],
        static_mask: tuple[bool, ...],
        address_static_slots: frozenset[int],
    ) -> _AOTICudagraphState | None:
        try:
            graph_inputs: list[torch.Tensor] = []
            static_specs: list[_CudagraphStaticInput] = []
            dynamic_buffers: list[_CudagraphDynamicBuffer] = []
            for idx, (entry, is_static) in enumerate(zip(inputs, static_mask, strict=True)):
                t = entry.tensor
                if is_static:
                    graph_inputs.append(t)
                    # Slots in address_static_slots have storage pinned by the function's bound
                    # inputs, so fresh pre-loop views match by address and layout without wrapper identity.
                    ref = None if idx in address_static_slots else weakref.ref(t)
                    static_specs.append(
                        _CudagraphStaticInput(
                            idx, ref, t.data_ptr(), t.untyped_storage().data_ptr(), _static_layout(t)
                        )
                    )
                else:
                    db = _alloc_dynamic_input_buffer(idx, t)
                    if db is None:
                        return None
                    graph_inputs.append(db.graph_tensor)
                    dynamic_buffers.append(db)
            torch.cuda.synchronize(cuda_dev) if cuda_dev is not None else torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = loader.run(graph_inputs)
            classified = _classify_cudagraph_outputs(pkg.name, pkg.num_outputs, captured, graph_inputs, static_mask)
            graph_inputs.clear()
            return _AOTICudagraphState(
                weakref.ref(pkg), static_mask, graph, tuple(static_specs), tuple(dynamic_buffers), classified
            )
        except Exception as exc:
            self._disabled_keys.add(package_key)
            _LOG.warning(
                "AOTInductor CUDA graph capture failed; falling back to eager package execution "
                "function=%s error=%s",
                pkg.name,
                exc,
            )
            return None

    def execute(
        self,
        package_key: str,
        pkg: _AOTIPackageFunction,
        device: torch.device,
        inputs: Sequence[worker_memory.ResidentTensor],
        static_mask: tuple[bool, ...],
        *,
        allow_capture: bool = True,
        address_static_slots: frozenset[int] = frozenset(),
    ) -> list[worker_memory.ResidentTensor]:
        """Executes pkg in a per-function CUDA graph, warming eagerly on first call."""
        loader = pkg.require_loader(inputs)
        if len(static_mask) != len(inputs):
            raise ValueError(f"compiled function {pkg.name!r} static_mask length {len(static_mask)} != {len(inputs)}")
        cuda_dev = next((e.tensor.device for e in inputs if e.tensor.is_cuda), None)
        if cuda_dev is None and device.type == "cuda" and torch.cuda.is_available():
            cuda_dev = device
        with torch.no_grad(), _CUDAGRAPH_LOCK:
            dev_ctx = torch.cuda.device(cuda_dev) if cuda_dev is not None else contextlib.nullcontext()
            with dev_ctx:
                if package_key in self._disabled_keys or not allow_capture or not pkg.cg_warmed:
                    raw_outputs = loader.run([e.tensor for e in inputs])
                    pkg.cg_warmed = True
                else:
                    state = self._states.get(package_key)
                    if state is not None and _matches_cudagraph(state, pkg, inputs, static_mask):
                        self._states.move_to_end(package_key)
                        raw_outputs = _replay_cudagraph(state, inputs)
                    else:
                        # Drop both cache and local refs so the old graph pool frees first.
                        self._states.pop(package_key, None)
                        state = None
                        new_state = self._capture(
                            package_key,
                            pkg,
                            loader,
                            cuda_dev,
                            inputs,
                            static_mask,
                            address_static_slots,
                        )
                        if new_state is None:
                            raw_outputs = loader.run([e.tensor for e in inputs])
                        else:
                            new_state.graph.replay()
                            raw_outputs = _materialize_cudagraph_outputs(new_state, inputs)
                            self._put(package_key, new_state)
        return _wrap_package_outputs(pkg.name, pkg.num_outputs, raw_outputs, inputs, pkg.output_input_aliases)


@dataclass
class _AOTIPackageFunction:
    name: str
    num_inputs: int
    num_outputs: int
    mutated_inputs: frozenset[int] | None
    _loader: aoti.PackageLoader | None
    _out_spec: pytree.TreeSpec
    bound_input_handles: tuple[int, ...] = ()
    bound_handle_set: frozenset[int] = frozenset()
    bound_cache: worker_memory.BoundHandleCache | None = None
    deterministic: bool = False
    aliased_output_indices: frozenset[int] = frozenset()
    output_origins: tuple[frozenset[int], ...] = ()
    input_alias_groups: tuple[frozenset[int], ...] = ()
    output_input_aliases: tuple[frozenset[int], ...] = ()
    compile_outcome: worker_stats.CompileOutcome = worker_stats.CompileOutcome(
        worker_stats.CompileStatus.COMPILED, "aoti"
    )
    cg_warmed: bool = field(default=False, init=False, repr=False)

    @property
    def mutates_input_slots(self) -> tuple[int, ...]:
        if self.mutated_inputs is None:
            return tuple(range(self.num_inputs))
        return tuple(sorted(self.mutated_inputs))

    def unflatten_outputs(self, outputs: Sequence[worker_memory.ResidentTensor]) -> object:
        """Unflattens executed output entries back into the compiled graph's return pytree."""
        return pytree.tree_unflatten([entry.tensor for entry in outputs], self._out_spec)

    def validate_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> None:
        """Checks loader liveness, arity, and read-only constraints before prepare_mutation runs."""
        if self._loader is None:
            raise RuntimeError(f"compiled function {self.name!r} has been closed")
        _check_package_read_only_inputs(self.name, self.num_inputs, self.mutated_inputs, inputs)

    def require_loader(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> aoti.PackageLoader:
        """Validates inputs and returns the active native AOTInductor loader."""
        loader = self._loader
        if loader is None:
            raise RuntimeError(f"compiled function {self.name!r} has been closed")
        self.validate_inputs(inputs)
        return loader

    def execute(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> list[worker_memory.ResidentTensor]:
        loader = self.require_loader(inputs)
        with torch.no_grad():
            raw_outputs = loader.run([entry.tensor for entry in inputs])
        return _wrap_package_outputs(
            self.name, self.num_outputs, raw_outputs, inputs, self.output_input_aliases
        )

    def execute_with_prefetch(
        self,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor] = (),
        *,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        del lookahead, bound_entries, speculation_depth, speculation_drafter, speculation_stats
        return (
            _execute_all_inputs_with_prefetch(self.execute, input_handles, prefetcher, input_skeys),
            False,
        )

    def close(self) -> None:
        with _CUDAGRAPH_LOCK:
            self.cg_warmed = False
            self._loader = None


@dataclass
class _XLAPackageFunction:
    name: str
    num_inputs: int
    num_outputs: int
    mutated_inputs: frozenset[int]
    in_spec: pytree.TreeSpec
    _out_spec: pytree.TreeSpec
    output_input_aliases: tuple[frozenset[int], ...]
    _compiled: Callable[..., object] | None
    bound_input_handles: tuple[int, ...] = ()
    bound_handle_set: frozenset[int] = frozenset()
    bound_cache: worker_memory.BoundHandleCache | None = None
    deterministic: bool = False
    input_alias_groups: tuple[frozenset[int], ...] = ()
    compile_backend: str = "openxla"
    cache_dir: str = ""
    cache_digest: str = ""
    device: torch.device | None = None
    backend_cache: modelstore.ArtifactCache | None = None
    _warmed: bool = field(default=False, init=False, repr=False)
    _synced_signatures: OrderedDict[_InputSig, None] = field(default_factory=_new_sig_map, init=False, repr=False)

    @property
    def compile_outcome(self) -> worker_stats.CompileOutcome:
        return worker_stats.CompileOutcome(
            worker_stats.CompileStatus.COMPILED
            if self._warmed
            else worker_stats.CompileStatus.UNCOMPILED,
            self.compile_backend,
        )

    @property
    def mutates_input_slots(self) -> tuple[int, ...]:
        return tuple(sorted(self.mutated_inputs))

    @property
    def aliased_output_indices(self) -> frozenset[int]:
        return frozenset(idx for idx, srcs in enumerate(self.output_input_aliases) if srcs)

    @property
    def output_origins(self) -> tuple[frozenset[int], ...]:
        return self.output_input_aliases

    def unflatten_outputs(self, outputs: Sequence[worker_memory.ResidentTensor]) -> object:
        """Unflattens executed output entries back into the compiled graph's return pytree."""
        return pytree.tree_unflatten([entry.tensor for entry in outputs], self._out_spec)

    def validate_inputs(self, inputs: Sequence[worker_memory.ResidentTensor]) -> None:
        """Checks compiled liveness, arity, and read-only constraints before prepare_mutation runs."""
        if self._compiled is None:
            raise RuntimeError(f"compiled function {self.name!r} has been closed")
        _check_package_read_only_inputs(self.name, self.num_inputs, self.mutated_inputs, inputs)

    def _execute_with_compile_info(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        compiled = self._compiled
        if compiled is None:
            raise RuntimeError(f"compiled function {self.name!r} has been closed")
        self.validate_inputs(inputs)
        args_obj, kwargs_obj = _unflatten_call_args(
            self.name, self.in_spec, [entry.tensor for entry in inputs]
        )
        ran_cold = not self._warmed
        with torch.no_grad():
            if self.backend_cache is not None and self.device is not None:
                input_tensors = [entry.tensor for entry in inputs]
                sig = _input_signature(input_tensors)
                if ran_cold or sig not in self._synced_signatures:
                    raw_out = _run_with_backend_cache_sync(
                        self.backend_cache,
                        self.compile_backend,
                        self.cache_dir,
                        self.device,
                        self.cache_digest or self.name,
                        input_tensors,
                        lambda: compiled(*args_obj, **kwargs_obj),
                    )
                    _record_synced_signature(self._synced_signatures, sig)
                else:
                    raw_out = compiled(*args_obj, **kwargs_obj)
            else:
                raw_out = compiled(*args_obj, **kwargs_obj)
        self._warmed = True
        flat_outputs, _ = pytree.tree_flatten(raw_out)
        return (
            _wrap_package_outputs(
                self.name, self.num_outputs, flat_outputs, inputs, self.output_input_aliases
            ),
            ran_cold,
        )

    def execute(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> list[worker_memory.ResidentTensor]:
        return self._execute_with_compile_info(inputs)[0]

    def execute_with_prefetch(
        self,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor] = (),
        *,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        del lookahead, bound_entries, speculation_depth, speculation_drafter, speculation_stats
        return _execute_all_inputs_with_prefetch(
            self._execute_with_compile_info, input_handles, prefetcher, input_skeys
        )

    def close(self) -> None:
        self._compiled = None
        self.backend_cache = None
        self._synced_signatures.clear()


CompiledPackageFunction = _AOTIPackageFunction | _XLAPackageFunction


@dataclass
class _ServingStepFunction:
    """Wraps a serving step callable (prefill, decode, or verify) as a session function."""

    name: str
    step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
    bound_input_handles: tuple[int, ...] = ()
    bound_handle_set: frozenset[int] = frozenset()
    bound_cache: worker_memory.BoundHandleCache | None = None
    deterministic: bool = False
    mutates_input_slots: tuple[int, ...] = ()
    aliased_output_indices: frozenset[int] = frozenset()
    output_origins: tuple[frozenset[int], ...] = ()
    input_alias_groups: tuple[frozenset[int], ...] = ()
    compile_outcome: worker_stats.CompileOutcome = worker_stats.CompileOutcome()

    @property
    def num_inputs(self) -> int:
        return 2

    @property
    def num_outputs(self) -> int:
        return 1

    def validate_inputs(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> None:
        """Checks step callable liveness and input arity before execution."""
        if self.step_fn is None:
            raise RuntimeError(f"serving step function {self.name!r} has been closed")
        if len(inputs) != 2:
            raise ValueError(
                f"function {self.name!r} expects 2 inputs (input_ids, cache_position), "
                f"got {len(inputs)}"
            )

    def execute(
        self,
        inputs: Sequence[worker_memory.ResidentTensor],
    ) -> list[worker_memory.ResidentTensor]:
        fn = self.step_fn
        if fn is None:
            raise RuntimeError(f"serving step function {self.name!r} has been closed")
        self.validate_inputs(inputs)
        with torch.no_grad():
            logits = fn(inputs[0].tensor, inputs[1].tensor)
        return [worker_memory.ResidentTensor(tensor=logits, read_only=False)]

    def execute_with_prefetch(
        self,
        input_handles: Sequence[int],
        prefetcher: worker_memory.CallPrefetcher,
        lookahead: int,
        input_skeys: set[worker_memory.StorageKey] | None,
        bound_entries: Sequence[worker_memory.ResidentTensor] = (),
        *,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
        speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
    ) -> tuple[list[worker_memory.ResidentTensor], bool]:
        del lookahead, bound_entries, speculation_depth, speculation_drafter, speculation_stats
        return (
            _execute_all_inputs_with_prefetch(self.execute, input_handles, prefetcher, input_skeys),
            False,
        )

    def close(self) -> None:
        self.step_fn = None


_FAST_TABLE_FLUSH_FREE_COUNT = 64
_FAST_TABLE_FLUSH_FREE_BYTES = 64 * 1024 * 1024


def _reclaim_on_oom(session: _Session) -> bool:
    """Flushes deferred fast-table frees and clears CUDA cache; returns True if anything was reclaimed."""
    reclaimed = False
    if session.has_pending_fast_table_frees():
        session.flush_fast_table()
        reclaimed = True
    if session.device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        reclaimed = True
    elif session.device.type == "mps" and _mps_is_available():
        torch.mps.empty_cache()
        reclaimed = True
    return reclaimed


@dataclass
class _Session:
    """Per-session tensor and function tables bound to a single target device."""

    session_id: str
    device: torch.device
    memory: worker_memory.TensorMemoryManager = field(
        default_factory=worker_memory.TensorMemoryManager
    )
    spmd: xla_runtime.SPMDMesh | None = None
    next_handle: int = 1
    functions: dict[int, _SessionFunction] = field(default_factory=_new_function_table)
    next_function_handle: int = 1
    stats: worker_stats.SessionStatsTracker = field(
        default_factory=worker_stats.SessionStatsTracker
    )
    managed: bool = False
    engine_lock: threading.Lock | None = None
    protected_handles: set[int] = field(default_factory=_new_int_set)
    protected_functions: set[int] = field(default_factory=_new_int_set)
    last_used: float = field(default_factory=time.monotonic)
    active_rpcs: int = 0
    closed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)
    _fast_table: stream_exec.SessionHandleTable | None = None
    _fast_table_epoch: int = -1
    _fast_protected_snapshot: tuple[int, ...] = ()

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def can_use_fast_exec(self) -> bool:
        """Reports whether this session's device and swap settings allow C++ stream execution."""
        return (
            self.device.type in ("cpu", "cuda")
            and self.memory.config.device_budget_bytes is None
            and self.memory.config.idle_spill_s == 0.0
        )

    def has_pending_fast_table_frees(self) -> bool:
        """Reports whether the C++ handle table has erased handles still held in memory."""
        return self._fast_table is not None and self._fast_table.pending_free_count() > 0

    def should_flush_fast_table(self) -> bool:
        """Reports whether pending C++ frees exceed the mid-stream flush thresholds."""
        table = self._fast_table
        if table is None:
            return False
        return (
            table.pending_free_count() >= _FAST_TABLE_FLUSH_FREE_COUNT
            or table.pending_free_bytes() >= _FAST_TABLE_FLUSH_FREE_BYTES
        )

    def flush_fast_table(self) -> None:
        """Applies pending C++ handle creates and frees into TensorMemoryManager.

        Must be called with self.lock held.
        """
        table = self._fast_table
        if table is None or not table.has_pending_changes():
            return
        was_synced = self._fast_table_epoch == self.memory.session_epoch(self.session_id)
        pending_frees, pending_creates = table.take_pending_changes()
        try:
            if pending_frees:
                self.memory.free_handles(self.session_id, pending_frees)
            if pending_creates:
                self.memory.store_batch(self.session_id, pending_creates)
        except Exception:
            self._fast_table_epoch = -1
            raise
        if was_synced:
            self._fast_table_epoch = self.memory.session_epoch(self.session_id)
        else:
            self._fast_table_epoch = -1

    def invalidate_fast_table(self) -> None:
        """Drops all cached C++ handle entries and forces a fresh re-seed on next batch."""
        if self._fast_table is not None:
            self._fast_table.clear()
        self._fast_table_epoch = -1
        self._fast_protected_snapshot = ()

    def ensure_fast_table(
        self, ext: stream_exec.StreamExecModule
    ) -> stream_exec.SessionHandleTable | None:
        """Returns an up-to-date C++ handle table for this session, or None when fallback is required."""
        if self.memory.has_lineage() or self.memory.has_watched_bound_caches(self.session_id):
            return None
        current_epoch = self.memory.session_epoch(self.session_id)
        if self._fast_table is None:
            self._fast_table = ext.SessionHandleTable(str(self.device))
            self._fast_table_epoch = -1
        if self._fast_table_epoch != current_epoch:
            if self._fast_table.has_pending_changes():
                self.flush_fast_table()
            exported = self.memory.export_resident_entries(self.session_id)
            if exported is None:
                self.invalidate_fast_table()
                return None
            epoch, entries = exported
            prot = tuple(sorted(self.protected_handles))
            self._fast_table.reset_from_python(stream_exec.seed_entries(entries), list(prot))
            self._fast_table_epoch = epoch
            self._fast_protected_snapshot = prot
        elif self.protected_handles or self._fast_protected_snapshot:
            prot = tuple(sorted(self.protected_handles))
            if prot != self._fast_protected_snapshot:
                self._fast_table.set_protected_handles(list(prot))
                self._fast_protected_snapshot = prot
        return self._fast_table

    def tensor_handles(self) -> list[int]:
        self.flush_fast_table()
        return self.memory.session_handles(self.session_id)

    def can_rematerialize(self) -> bool:
        return (
            worker_memory.supports_storage_key(self.device)
            and self.memory.config.max_remat_depth > 0
        )

    def handle_versions(self, handles: Sequence[int]) -> tuple[tuple[int, int], ...]:
        self.flush_fast_table()
        return self.memory.handle_versions(self.session_id, handles)

    def prepare_mutation(self, handles: Sequence[int]) -> None:
        self.flush_fast_table()
        self.memory.prepare_mutation(self.session_id, handles)

    def prepare_device_allocation(self, nbytes: int) -> None:
        self.memory.prepare_device_allocation(nbytes)

    def pin_handles(
        self,
        handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
    ) -> contextlib.AbstractContextManager[None]:
        self.flush_fast_table()
        return self.memory.pin_and_fault(
            self.session_id,
            handles,
            enforce_on_exit=enforce_on_exit,
        )

    def call_prefetcher(
        self,
        handles: Sequence[int],
        *,
        enforce_on_exit: bool = True,
        host_handles: frozenset[int] = frozenset(),
    ) -> contextlib.AbstractContextManager[worker_memory.CallPrefetcher]:
        self.flush_fast_table()
        return self.memory.call_prefetcher(
            self.session_id,
            handles,
            enforce_on_exit=enforce_on_exit,
            host_handles=host_handles,
        )

    def get_tensor_entry(self, handle: int) -> worker_memory.ResidentTensor:
        self.flush_fast_table()
        return self.memory.get_resident_entry(self.session_id, handle)

    def get_tensor(self, handle: int) -> torch.Tensor:
        self.flush_fast_table()
        return self.memory.get_resident(self.session_id, handle)

    def tensor_meta(self, handle: int) -> tuple[tuple[int, ...], torch.dtype, int]:
        self.flush_fast_table()
        return self.memory.tensor_meta(self.session_id, handle)

    def read_host_tensor(self, handle: int) -> torch.Tensor:
        self.flush_fast_table()
        return self.memory.read_host_tensor(self.session_id, handle)

    def enforce_budgets(self) -> None:
        self.memory.enforce_budgets()

    def has_handle(self, handle: int) -> bool:
        self.flush_fast_table()
        return self.memory.handle_tier(self.session_id, handle) is not None

    def _allocate_handle(self) -> int:
        while self.has_handle(self.next_handle) or self.next_handle in self.protected_handles:
            self.next_handle += 1
        if self.next_handle >= _SERVER_HANDLE_LIMIT:
            raise RuntimeError("session tensor handle space exhausted")
        handle = self.next_handle
        self.next_handle += 1
        return handle

    def _validate_output_handle(self, handle: int, *, require_client_range: bool) -> int:
        assigned = int(handle)
        if require_client_range and assigned < _SERVER_HANDLE_LIMIT:
            raise ValueError(f"client handle {assigned} must be >= {_SERVER_HANDLE_LIMIT}")
        if assigned <= 0:
            raise ValueError(f"output handle must be non-zero, got {assigned}")
        if assigned in self.protected_handles:
            raise ValueError(f"output handle {assigned} already exists in session")
        return assigned

    def _store_tensor_entry(
        self,
        tensor: torch.Tensor,
        *,
        handle: int | None,
        require_client_range: bool,
        enforce_budget: bool,
        read_only: bool,
        lineage: worker_memory.Lineage | None,
        pin: bool,
        shared_aliases: Sequence[int],
    ) -> int:
        self.flush_fast_table()
        if handle is None:
            assigned = self._allocate_handle()
        else:
            assigned = self._validate_output_handle(
                handle, require_client_range=require_client_range
            )
            if self.has_handle(assigned):
                raise ValueError(f"output handle {assigned} already exists in session")
        pre_epoch = self.memory.session_epoch(self.session_id)
        fast_synced = self._fast_table is not None and self._fast_table_epoch == pre_epoch
        self.memory.store(
            self.session_id,
            assigned,
            tensor,
            enforce_budget=enforce_budget,
            read_only=read_only,
            lineage=lineage,
            pin=pin,
            shared_aliases=shared_aliases,
        )
        if fast_synced and self._fast_table is not None:
            sync_info = self.memory.resident_sync_info(self.session_id, assigned)
            if sync_info is not None:
                post_epoch, stored_aliases = sync_info
                if post_epoch == pre_epoch + 1:
                    self._fast_table.put_from_python(
                        assigned, tensor, read_only, [int(sid) for sid in stored_aliases]
                    )
                    self._fast_table_epoch = post_epoch
                else:
                    self._fast_table_epoch = -1
            else:
                self._fast_table_epoch = -1
        return assigned

    def store_tensor(
        self,
        tensor: torch.Tensor,
        *,
        handle: int | None = None,
        enforce_budget: bool = True,
        read_only: bool = False,
        lineage: worker_memory.Lineage | None = None,
        pin: bool = False,
        shared_aliases: Sequence[int] = (),
    ) -> worker_pb2.TensorMeta:
        assigned = self._store_tensor_entry(
            tensor,
            handle=handle,
            require_client_range=False,
            enforce_budget=enforce_budget,
            read_only=read_only,
            lineage=lineage,
            pin=pin,
            shared_aliases=shared_aliases,
        )
        return worker_pb2.TensorMeta(
            handle=assigned,
            shape=list(tensor.shape),
            dtype=dtype_to_name(tensor.dtype),
            stride=list(tensor.stride()),
            read_only=read_only,
        )

    def store_tensor_no_meta(
        self,
        tensor: torch.Tensor,
        *,
        handle: int,
        enforce_budget: bool = True,
        read_only: bool = False,
        lineage: worker_memory.Lineage | None = None,
        pin: bool = False,
        shared_aliases: Sequence[int] = (),
    ) -> int:
        """Stores a tensor under a client-assigned handle (>= 2^63) without building TensorMeta."""
        return self._store_tensor_entry(
            tensor,
            handle=handle,
            require_client_range=True,
            enforce_budget=enforce_budget,
            read_only=read_only,
            lineage=lineage,
            pin=pin,
            shared_aliases=shared_aliases,
        )

    def store_tensors(
        self,
        entries: Sequence[worker_memory.ResidentTensor],
        *,
        handles: Sequence[int] = (),
        require_client_range: bool = False,
        lineages: Sequence[worker_memory.Lineage | None] = (),
    ) -> list[int]:
        """Stores multiple tensors under one memory lock without enforcing budgets."""
        if not entries:
            return []
        if lineages and len(lineages) != len(entries):
            raise ValueError(f"expected {len(entries)} lineage entry(ies), got {len(lineages)}")
        self.flush_fast_table()
        if handles:
            if len(handles) != len(entries):
                raise ValueError(f"expected {len(entries)} output handle(s), got {len(handles)}")
            assigned: list[int] = []
            seen: set[int] = set()
            for raw_h in handles:
                h = self._validate_output_handle(raw_h, require_client_range=require_client_range)
                if h in seen:
                    raise ValueError(f"output handle {h} already exists in session")
                seen.add(h)
                assigned.append(h)
        else:
            assigned, self.next_handle = self.memory.allocate_handles(
                self.session_id,
                self.next_handle,
                len(entries),
                self.protected_handles,
                _SERVER_HANDLE_LIMIT,
            )
        pre_epoch = self.memory.session_epoch(self.session_id)
        fast_synced = self._fast_table is not None and self._fast_table_epoch == pre_epoch
        post_epoch, stored_aliases = self.memory.store_many(
            self.session_id,
            [
                (
                    assigned[i],
                    e.tensor,
                    e.read_only,
                    lineages[i] if lineages else None,
                    e.shared_weight_ids,
                )
                for i, e in enumerate(entries)
            ],
            check_unique=bool(handles),
        )
        if fast_synced and self._fast_table is not None:
            if not self.memory.has_lineage() and post_epoch == pre_epoch + len(assigned):
                for h, entry, aliases in zip(assigned, entries, stored_aliases, strict=True):
                    self._fast_table.put_from_python(
                        h, entry.tensor, entry.read_only, [int(sid) for sid in aliases]
                    )
                self._fast_table_epoch = post_epoch
            else:
                self._fast_table_epoch = -1
        return assigned

    def store_shared_weight(
        self,
        source: worker_memory.WeightSource,
        *,
        enforce_budget: bool = True,
        pin: bool = False,
    ) -> tuple[worker_pb2.TensorMeta, torch.Tensor, int]:
        self.flush_fast_table()
        handle = self._allocate_handle()
        tensor, loaded_bytes = self.memory.store_shared_weight(
            self.session_id,
            handle,
            source,
            self.device,
            enforce_budget=enforce_budget,
            pin=pin,
        )
        meta = worker_pb2.TensorMeta(
            handle=handle,
            shape=list(source.shape),
            dtype=dtype_to_name(source.dtype),
            stride=list(tensor.stride()),
            read_only=True,
        )
        return meta, tensor, loaded_bytes

    def free_handles(self, handles: Sequence[int]) -> int:
        self.flush_fast_table()
        pre_epoch = self.memory.session_epoch(self.session_id)
        fast_synced = self._fast_table is not None and self._fast_table_epoch == pre_epoch
        freed = self.memory.free_handles(self.session_id, handles)
        if fast_synced and self._fast_table is not None:
            post_epoch = self.memory.session_epoch(self.session_id)
            expected_epoch = pre_epoch + (1 if freed else 0)
            if post_epoch == expected_epoch:
                self._fast_table.erase_from_python([int(h) for h in handles])
                self._fast_table_epoch = post_epoch
            else:
                self._fast_table_epoch = -1
        return freed

    def clear_tensors(self) -> int:
        self.flush_fast_table()
        freed = self.memory.free_session(self.session_id)
        self.invalidate_fast_table()
        return freed

    def store_function(self, fn: _SessionFunction) -> int:
        handle = self.next_function_handle
        self.next_function_handle += 1
        self.functions[handle] = fn
        self.stats.register_function(handle, fn.name, fn.compile_outcome)
        return handle

    def free_function_handles(self, handles: Sequence[int]) -> int:
        freed = 0
        for handle in handles:
            h = int(handle)
            fn = self.functions.pop(h, None)
            if fn is not None:
                fn.close()
                self.stats.mark_freed(h)
                freed += 1
        return freed

    def clear_functions(self) -> int:
        freed = len(self.functions)
        for fn in self.functions.values():
            fn.close()
        self.functions.clear()
        return freed


def _collect_compiled_arg_slots(arg: _CompiledArg, out: set[int]) -> None:
    if arg.slot is not None:
        out.add(arg.slot)
    elif arg.items is not None:
        for item in arg.items:
            _collect_compiled_arg_slots(item, out)


def _collect_tensor_storage_keys(
    value: object,
    counts: dict[worker_memory.StorageKey, int],
) -> None:
    if isinstance(value, torch.Tensor):
        if (skey := worker_memory.storage_key(value)) is not None:
            counts[skey] = counts.get(skey, 0) + 1
    elif _is_object_tuple(value) or _is_object_list(value):
        for item in value:
            _collect_tensor_storage_keys(item, counts)


def _compile_run_op_arg(
    arg: worker_pb2.OpArg,
    device: torch.device,
    handle_to_slot: dict[int, int],
    mutated_out: list[int] | None,
) -> _CompiledArg:
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        handle = int(arg.tensor_handle)
        slot = handle_to_slot.setdefault(handle, len(handle_to_slot))
        if mutated_out is not None:
            mutated_out.append(handle)
        return _CompiledArg(slot=slot)
    if kind == "value_slot":
        raise ValueError("value_slot is only valid inside DefineFunction")
    if kind == "sequence_val":
        items = tuple(
            _compile_run_op_arg(item, device, handle_to_slot, mutated_out)
            for item in arg.sequence_val.items
        )
        return _CompiledArg(items=items, is_tuple=bool(arg.sequence_val.is_tuple))
    return _CompiledArg(literal=_decode_literal_arg(kind, arg, device))


def _prepare_run_op_args(
    args: Sequence[worker_pb2.OpArg],
    kwargs: Sequence[worker_pb2.NamedOpArg],
    traits: _OpTraits,
    device: torch.device,
) -> tuple[
    tuple[_CompiledArg, ...],
    tuple[tuple[str, _CompiledArg], ...],
    tuple[int, ...],
    list[int],
    bool,
]:
    """Compiles RunOp args once while collecting input handles and mutated handles."""
    handle_to_slot: dict[int, int] = {}
    mutated: list[int] = []
    compiled_args = tuple(
        _compile_run_op_arg(
            arg, device, handle_to_slot, mutated if idx in traits.write_arg_indices else None
        )
        for idx, arg in enumerate(args)
    )
    compiled_kwargs_list: list[tuple[str, _CompiledArg]] = []
    has_write_kwarg = False
    for named in kwargs:
        if not named.name:
            raise ValueError("kwarg name must not be empty")
        is_write = named.name in traits.write_kwarg_names
        has_write_kwarg = has_write_kwarg or is_write
        compiled_kwargs_list.append(
            (
                named.name,
                _compile_run_op_arg(named.value, device, handle_to_slot, mutated if is_write else None),
            )
        )
    ordered_inputs = tuple(handle_to_slot)
    if traits.mutates_all_inputs:
        mutated = list(ordered_inputs)
    is_mutating = (
        bool(mutated) or traits.always_mutating or traits.mutates_all_inputs or has_write_kwarg
    )
    return compiled_args, tuple(compiled_kwargs_list), ordered_inputs, mutated, is_mutating


@dataclass(frozen=True)
class _PreparedOp:
    op_name: str
    op_fn: Callable[..., object]
    traits: _OpTraits
    compiled_args: tuple[_CompiledArg, ...]
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...]
    ordered_inputs: tuple[int, ...]
    mutated_handles: list[int]
    is_mutating: bool
    free_handles: tuple[int, ...]
    output_handles: tuple[int, ...]


@dataclass(frozen=True)
class _InternedOp:
    """Resolved operator callable and static traits cached for one TensorStream."""

    op_name: str
    op_fn: Callable[..., object]
    traits: _OpTraits


class _RPCError(Exception):
    """Carries a gRPC status code and detail message for unary aborts or stream replies."""

    def __init__(
        self,
        code: grpc.StatusCode,
        message: str,
        *,
        request_id: int = 0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.request_id = request_id


@contextlib.contextmanager
def _abort_on_rpc_error(context: grpc.ServicerContext) -> Generator[None]:
    """Translates _RPCError into a unary gRPC abort."""
    try:
        yield
    except _RPCError as err:
        context.abort(err.code, err.message)


def _check_not_protected(
    handles: Sequence[int],
    protected: set[int],
    kind: str,
    *,
    action: str = "free",
    prefix: str = "",
) -> None:
    blocked = [int(h) for h in handles if int(h) in protected]
    if blocked:
        raise _RPCError(
            grpc.StatusCode.FAILED_PRECONDITION,
            f"{prefix}cannot {action} engine-managed {kind} handles {blocked}",
        )


def _stream_error_response(
    code: grpc.StatusCode,
    message: str,
    *,
    frame_index: int,
    request_id: int = 0,
) -> worker_pb2.StreamResponse:
    return worker_pb2.StreamResponse(
        error_reply=worker_pb2.StreamErrorReply(
            request_id=request_id,
            frame_index=frame_index,
            code=int(code.value[0]),
            message=message,
        )
    )


def _validate_client_handles(
    handles: Sequence[int], *, label: str = "output handle"
) -> tuple[int, ...]:
    """Validates that client-assigned handles are in the upper half of uint64 (>= 2^63) and unique."""
    out = tuple(int(h) for h in handles)
    seen: set[int] = set()
    for h in out:
        if h < _SERVER_HANDLE_LIMIT:
            raise ValueError(f"{label} {h} must be >= {_SERVER_HANDLE_LIMIT}")
        if h in seen:
            raise ValueError(f"duplicate {label} {h}")
        seen.add(h)
    return out


def _prepare_stream_op(
    op_req: worker_pb2.StreamRunOp,
    interned_ops: Mapping[int, _InternedOp],
    device: torch.device,
) -> _PreparedOp:
    """Resolves and validates one StreamRunOp using the stream's interned op table."""
    target_kind = op_req.WhichOneof("target")
    if target_kind == "op_id":
        op_id = int(op_req.op_id)
        interned = interned_ops.get(op_id)
        if interned is None:
            raise ValueError(f"unknown interned op_id {op_id}")
        op_name = interned.op_name
        op_fn = interned.op_fn
        traits = interned.traits
    elif target_kind == "op":
        op_name = op_req.op
        if not op_name:
            raise ValueError("op is required")
        op_fn = resolve_op(op_name)
        traits = _inspect_op(op_name, op_fn)
    else:
        raise ValueError("StreamRunOp requires op_id or op")

    compiled_args, compiled_kwargs, ordered_inputs, mutated_handles, is_mutating = (
        _prepare_run_op_args(op_req.args, op_req.kwargs, traits, device)
    )
    out_handles = _validate_client_handles(op_req.output_handles, label="output handle")
    return _PreparedOp(
        op_name=op_name,
        op_fn=op_fn,
        traits=traits,
        compiled_args=compiled_args,
        compiled_kwargs=compiled_kwargs,
        ordered_inputs=ordered_inputs,
        mutated_handles=mutated_handles,
        is_mutating=is_mutating,
        free_handles=tuple(int(h) for h in op_req.free_handles),
        output_handles=out_handles,
    )


def _prepare_op(
    op_name: str,
    args: Sequence[worker_pb2.OpArg],
    kwargs: Sequence[worker_pb2.NamedOpArg],
    free_handles: Sequence[int],
    output_handles: Sequence[int],
    device: torch.device,
) -> _PreparedOp:
    """Resolves and validates one RunOp or BatchOp outside the session lock."""
    if not op_name:
        raise ValueError("op is required")
    op_fn = resolve_op(op_name)
    traits = _inspect_op(op_name, op_fn)
    compiled_args, compiled_kwargs, ordered_inputs, mutated_handles, is_mutating = (
        _prepare_run_op_args(args, kwargs, traits, device)
    )
    out_handles = tuple(int(h) for h in output_handles)
    seen_out: set[int] = set()
    for h in out_handles:
        if h <= 0:
            raise ValueError(f"output handle must be non-zero, got {h}")
        if h in seen_out:
            raise ValueError(f"duplicate output handle {h}")
        seen_out.add(h)
    return _PreparedOp(
        op_name=op_name,
        op_fn=op_fn,
        traits=traits,
        compiled_args=compiled_args,
        compiled_kwargs=compiled_kwargs,
        ordered_inputs=ordered_inputs,
        mutated_handles=mutated_handles,
        is_mutating=is_mutating,
        free_handles=tuple(int(h) for h in free_handles),
        output_handles=out_handles,
    )


def _prepare_batch_ops(
    ops: Sequence[worker_pb2.BatchOp],
    device: torch.device,
    context: grpc.ServicerContext,
    *,
    label_prefix: str = "op",
) -> list[_PreparedOp]:
    """Resolves and validates an ordered sequence of BatchOps outside session.lock."""
    prepared: list[_PreparedOp] = []
    for op_idx, op_req in enumerate(ops):
        op_label = f"{label_prefix}[{op_idx}] ({op_req.op})" if op_req.op else f"{label_prefix}[{op_idx}]"
        try:
            prepared.append(
                _prepare_op(
                    op_req.op,
                    op_req.args,
                    op_req.kwargs,
                    op_req.free_handles,
                    op_req.output_handles,
                    device,
                )
            )
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{op_label}: {e}")
        except RuntimeError as e:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"{op_label}: {e}")
    return prepared


def _run_prepared_ops(
    session: _Session,
    prepared: Sequence[_PreparedOp],
    context: grpc.ServicerContext,
    *,
    label_prefix: str = "op",
) -> list[worker_pb2.OpResult]:
    """Executes prepared BatchOps in order under session.lock and returns their encoded results."""
    return [
        _run_prepared_op(
            session, op, context, error_prefix=f"{label_prefix}[{op_idx}] ({op.op_name})"
        )
        for op_idx, op in enumerate(prepared)
    ]


def _run_prepared_op_core(
    session: _Session,
    op: _PreparedOp,
    *,
    error_prefix: str = "",
    build_result: bool = True,
) -> worker_pb2.OpResult | None:
    """Executes one prepared op under session.lock with free/collision checks, raising _RPCError."""
    prefix = f"{error_prefix}: " if error_prefix else ""
    op_prefix = prefix or f"{op.op_name}: "
    if op.free_handles:
        _check_not_protected(op.free_handles, session.protected_handles, "tensor", prefix=prefix)
    if op.output_handles:
        free_set = set(op.free_handles)
        for h in op.output_handles:
            if h in session.protected_handles:
                raise _RPCError(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"{prefix}output handle {h} collides with a protected tensor handle",
                )
            if h not in free_set and session.has_handle(h):
                raise _RPCError(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"{prefix}output handle {h} already exists in session",
                )
    if op.free_handles:
        try:
            session.free_handles(op.free_handles)
        except (OSError, RuntimeError) as e:
            raise _RPCError(grpc.StatusCode.INTERNAL, f"{prefix}{e}") from e
    can_record = (
        (build_result or bool(op.output_handles))
        and op.traits.deterministic
        and not op.traits.may_alias
        and not op.is_mutating
        and session.can_rematerialize()
    )
    attempt = 0
    try:
        while True:
            try:
                with _rollback_handles(session) as created, session.pin_handles(op.ordered_inputs):
                    return _execute_run_op(
                        session,
                        op.op_name,
                        op.op_fn,
                        op.traits,
                        op.compiled_args,
                        op.compiled_kwargs,
                        op.ordered_inputs,
                        op.mutated_handles,
                        can_record,
                        created,
                        output_handles=op.output_handles,
                        build_result=build_result,
                    )
            except torch.OutOfMemoryError:
                if attempt == 0 and _reclaim_on_oom(session):
                    attempt += 1
                    continue
                raise
    except KeyError as e:
        raise _RPCError(grpc.StatusCode.NOT_FOUND, f"{prefix}{e}") from e
    except _ReadOnlyTensorError as e:
        raise _RPCError(grpc.StatusCode.FAILED_PRECONDITION, f"{prefix}{e}") from e
    except (TypeError, ValueError, IndexError) as e:
        raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, f"{op_prefix}{e}") from e
    except (OSError, RuntimeError) as e:
        raise _RPCError(grpc.StatusCode.INTERNAL, f"{op_prefix}{e}") from e


def _run_prepared_op(
    session: _Session,
    op: _PreparedOp,
    context: grpc.ServicerContext,
    *,
    error_prefix: str = "",
) -> worker_pb2.OpResult:
    """Executes one prepared op for unary RunOp/RunOps and aborts gRPC context on failure."""
    with _abort_on_rpc_error(context):
        result = _run_prepared_op_core(session, op, error_prefix=error_prefix, build_result=True)
        assert result is not None
        return result


def _count_result_tensors(value: object) -> int:
    """Counts torch.Tensor leaves in an operator return value."""
    if isinstance(value, torch.Tensor):
        return 1
    if _is_object_tuple(value) or _is_object_list(value):
        return sum(_count_result_tensors(item) for item in value)
    return 0


def _make_lineage_builder(
    timer: worker_stats.OpTimer,
    producer: str,
    input_versions: tuple[tuple[int, int], ...],
    input_skeys: set[worker_memory.StorageKey],
    raw_out: object,
    make_recompute: Callable[[tuple[int, ...]], Callable[[Sequence[torch.Tensor]], torch.Tensor]],
    skip_indices: frozenset[int] = frozenset(),
) -> Callable[[torch.Tensor, tuple[int, ...]], worker_memory.Lineage | None]:
    out_skeys: dict[worker_memory.StorageKey, int] = {}
    _collect_tensor_storage_keys(raw_out, out_skeys)
    # OpTimer resolves CPU/XLA durations eagerly and CUDA stream events lazily.
    eager_s = timer.resolved_s
    lazy_timer = None if eager_s is not None else timer.elapsed_s
    group = worker_memory.LineageGroup(
        inputs=input_versions,
        compute_s=eager_s,
        compute_timer=lazy_timer,
    )

    def build(tensor: torch.Tensor, path: tuple[int, ...]) -> worker_memory.Lineage | None:
        if len(path) == 1 and path[0] in skip_indices:
            return None
        skey = worker_memory.storage_key(tensor)
        if skey is None or skey in input_skeys or out_skeys.get(skey, 0) > 1:
            return None
        return worker_memory.Lineage(producer, input_versions, make_recompute(path), group=group)

    return build


def _make_op_recomputer(
    device: torch.device,
    op_name: str,
    op_fn: Callable[..., object],
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
    output_path: tuple[int, ...],
) -> Callable[[Sequence[torch.Tensor]], torch.Tensor]:
    def recompute(input_tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        slots = [_SlotValue(t) for t in input_tensors]
        ro_unused: list[torch.Tensor] = []
        with _cuda_device_context(device):
            raw: object = _call_op(
                device,
                op_name,
                op_fn,
                [a.eval_with_ro(slots, ro_unused) for a in compiled_args],
                {k: v.eval_with_ro(slots, ro_unused) for k, v in compiled_kwargs},
            )
        for idx in output_path:
            if not (_is_object_tuple(raw) or _is_object_list(raw)):
                raise RuntimeError(f"rematerialization expected sequence at index {idx}")
            raw = raw[idx]
        if not isinstance(raw, torch.Tensor):
            raise RuntimeError(f"rematerialization expected torch.Tensor, got {type(raw).__name__}")
        return raw

    return recompute


def _tensor_storage_keys(tensors: Sequence[torch.Tensor]) -> set[worker_memory.StorageKey]:
    return {sk for t in tensors if (sk := worker_memory.storage_key(t)) is not None}


def _collect_result_handles(result: worker_pb2.OpResult, out: list[int]) -> None:
    kind = result.WhichOneof("kind")
    if kind == "tensor":
        out.append(int(result.tensor.handle))
    elif kind == "sequence_val":
        for item in result.sequence_val.items:
            _collect_result_handles(item, out)


def _compiled_candidate_schemas(
    op_fn: Callable[..., object],
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
) -> list[_FunctionSchema]:
    """Returns candidate ATen schemas matching compiled call arity, kwargs, and container shape."""
    if _is_op_overload(op_fn):
        return [_get_op_schema(op_fn)]
    if not _is_op_packet(op_fn):
        return []
    all_schemas = [
        _get_op_schema(ov)
        for ov_name in op_fn.overloads()
        if _is_op_overload(ov := getattr(op_fn, ov_name, None))
    ]
    kw_names = {k for k, _ in compiled_kwargs}
    matched: list[_FunctionSchema] = []
    for schema in all_schemas:
        pos_params = [a for a in schema.arguments if not a.kwarg_only]
        by_name = {a.name: a for a in schema.arguments}
        if len(compiled_args) > len(pos_params) or not kw_names.issubset(by_name):
            continue
        type_ok = True
        for idx, arg in enumerate(compiled_args):
            kind = pos_params[idx].type.kind()
            if arg.slot is not None and kind == "ListType":
                type_ok = False
                break
            if arg.items is not None and kind == "TensorType":
                type_ok = False
                break
        if not type_ok:
            continue
        provided = {pos_params[i].name for i in range(len(compiled_args))} | kw_names
        if all(p.name in provided or p.has_default_value() for p in schema.arguments):
            matched.append(schema)
    return matched if matched else all_schemas


def _schema_aliased_arg_slots(
    schema: _FunctionSchema,
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
) -> list[tuple[set[str], set[int]]]:
    """Pairs each schema parameter with alias_info against the slot indices passed to it."""
    pos_params = [a for a in schema.arguments if not a.kwarg_only]
    by_name = {a.name: a for a in schema.arguments}
    paired_args: list[tuple[_SchemaArgument, _CompiledArg]] = [
        (pos_params[i], arg) for i, arg in enumerate(compiled_args) if i < len(pos_params)
    ]
    paired_args.extend((p, arg) for k, arg in compiled_kwargs if (p := by_name.get(k)) is not None)
    aliased_args: list[tuple[set[str], set[int]]] = []
    for param, compiled_arg in paired_args:
        if param.alias_info is None:
            continue
        arg_slots: set[int] = set()
        _collect_compiled_arg_slots(compiled_arg, arg_slots)
        if arg_slots:
            arg_sets: set[str] = set()
            _add_alias_sets(param.alias_info, arg_sets)
            aliased_args.append((arg_sets, arg_slots))
    return aliased_args


def _link_op_alias_handles(
    session: _Session,
    op_name: str,
    op_fn: Callable[..., object],
    traits: _OpTraits,
    args: Sequence[object],
    kwargs: Mapping[str, object],
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
    ordered_inputs: Sequence[int],
    all_created: list[int],
    return_item_handles: Sequence[list[int]] | None,
) -> None:
    """Links live handles that may share storage after an aliasing op on devices without storage pointers."""
    schemas = _candidate_schemas(op_fn, args, kwargs)
    if (
        traits.mutates_all_inputs
        or op_name == "aten.set_"
        or op_name.startswith("aten.set_.")
        or not schemas
    ):
        session.memory.link_aliases(session.session_id, [*ordered_inputs, *all_created])
        return

    for schema in schemas:
        aliased_args = [
            (arg_sets, [ordered_inputs[s] for s in arg_slots])
            for arg_sets, arg_slots in _schema_aliased_arg_slots(
                schema, compiled_args, compiled_kwargs
            )
        ]

        for i, (sets_i, handles_i) in enumerate(aliased_args):
            for sets_j, handles_j in aliased_args[i + 1 :]:
                if "*" in sets_i or "*" in sets_j or (sets_i & sets_j):
                    session.memory.link_aliases(session.session_id, [*handles_i, *handles_j])

        if not all_created:
            continue
        ret_groups: list[tuple[_SchemaReturn, list[int]]] = []
        if len(schema.returns) == 1:
            ret_groups.append((schema.returns[0], all_created))
        elif len(schema.returns) > 1 and return_item_handles is not None:
            for ret, item_handles in zip(schema.returns, return_item_handles, strict=False):
                if item_handles:
                    ret_groups.append((ret, item_handles))
        for ret, out_handles in ret_groups:
            if ret.alias_info is None:
                continue
            src_handles = [
                h for arg_sets, hs in aliased_args if _return_aliases_sets(ret, arg_sets) for h in hs
            ]
            session.memory.link_aliases(session.session_id, [*src_handles, *out_handles])


def _link_op_aliases(
    session: _Session,
    op_name: str,
    op_fn: Callable[..., object],
    traits: _OpTraits,
    args: Sequence[object],
    kwargs: Mapping[str, object],
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
    ordered_inputs: Sequence[int],
    result: worker_pb2.OpResult,
) -> None:
    """Links live handles from an encoded OpResult on devices without storage pointers."""
    all_created: list[int] = []
    _collect_result_handles(result, all_created)
    return_item_handles: list[list[int]] | None = None
    if result.WhichOneof("kind") == "sequence_val":
        return_item_handles = []
        for item in result.sequence_val.items:
            item_handles: list[int] = []
            _collect_result_handles(item, item_handles)
            return_item_handles.append(item_handles)
    _link_op_alias_handles(
        session,
        op_name,
        op_fn,
        traits,
        args,
        kwargs,
        compiled_args,
        compiled_kwargs,
        ordered_inputs,
        all_created,
        return_item_handles,
    )


def _link_function_aliases(
    session: _Session,
    fn: _SessionFunction,
    input_handles: Sequence[int],
    out_entries: Sequence[worker_memory.ResidentTensor],
    output_handles: Sequence[int],
) -> None:
    """Links live handles that may share storage after a function call on devices without storage pointers."""
    for input_group in fn.input_alias_groups:
        handles = [input_handles[i] for i in input_group if i < len(input_handles)]
        if len(handles) >= 2:
            session.memory.link_aliases(session.session_id, handles)
    origin_groups: dict[int, list[int]] = {}
    output_origins = fn.output_origins
    for idx, out_handle in enumerate(output_handles):
        if idx < len(output_origins):
            for origin in output_origins[idx]:
                group = origin_groups.setdefault(origin, [])
                if origin < len(input_handles) and not group:
                    group.append(input_handles[origin])
                group.append(out_handle)
    by_tensor_id: dict[int, list[int]] = {}
    for entry, out_handle in zip(out_entries, output_handles, strict=True):
        by_tensor_id.setdefault(id(entry.tensor), []).append(out_handle)
    for group in (*origin_groups.values(), *by_tensor_id.values()):
        if len(group) >= 2:
            session.memory.link_aliases(session.session_id, group)


def _store_stream_outputs(
    value: object,
    session: _Session,
    output_handles: Iterator[int],
    *,
    enforce_budget: bool,
    created_handles: list[int],
    ro_sources: Sequence[torch.Tensor] = (),
    shared_sources: Sequence[_SharedSource] = (),
    return_aliasing: _ReturnAliasing = _NO_RETURN_ALIASING,
    lineage_factory: Callable[[torch.Tensor, tuple[int, ...]], worker_memory.Lineage | None]
    | None = None,
    _path: tuple[int, ...] = (),
) -> None:
    """Stores returned tensors under client-assigned handles without allocating TensorMeta."""
    if isinstance(value, torch.Tensor):
        may_alias = return_aliasing.for_item(0)
        is_ro = _aliases_read_only(value, ro_sources, may_alias)
        shared_ids = _aliased_shared_ids(value, shared_sources, may_alias)
        lineage = (
            None
            if is_ro
            else (lineage_factory(value, _path) if lineage_factory is not None else None)
        )
        assigned_handle = next(output_handles)
        session.store_tensor_no_meta(
            value,
            handle=assigned_handle,
            enforce_budget=enforce_budget,
            read_only=is_ro,
            lineage=lineage,
            shared_aliases=shared_ids,
        )
        created_handles.append(assigned_handle)
        return
    if _is_object_tuple(value) or _is_object_list(value):
        for idx, item in enumerate(value):
            _store_stream_outputs(
                item,
                session,
                output_handles,
                enforce_budget=enforce_budget,
                created_handles=created_handles,
                ro_sources=ro_sources,
                shared_sources=shared_sources,
                return_aliasing=_ReturnAliasing(single=return_aliasing.for_item(idx)),
                lineage_factory=lineage_factory,
                _path=(*_path, idx),
            )


def _execute_run_op(
    session: _Session,
    op_name: str,
    op_fn: Callable[..., object],
    traits: _OpTraits,
    compiled_args: tuple[_CompiledArg, ...],
    compiled_kwargs: tuple[tuple[str, _CompiledArg], ...],
    ordered_inputs: tuple[int, ...],
    mutated_handles: list[int],
    can_record: bool,
    created: list[int],
    *,
    output_handles: Sequence[int] = (),
    build_result: bool = True,
) -> worker_pb2.OpResult | None:
    """Runs one resolved operator on pinned inputs, storing outputs with or without OpResult encoding."""
    slots: list[_SlotValue] = []
    args: list[object] = []
    kwargs: dict[str, object] = {}
    ro_tensors: list[torch.Tensor] = []
    shared_sources: list[_SharedSource] = []
    raw_out: object = None
    try:
        input_entries = [session.get_tensor_entry(h) for h in ordered_inputs]
        slots = [
            _SlotValue(e.tensor, e.read_only, e.shared_weight_ids) for e in input_entries
        ]
        args = [a.eval_with_ro(slots, ro_tensors, shared_sources) for a in compiled_args]
        kwargs = {
            k: v.eval_with_ro(slots, ro_tensors, shared_sources) for k, v in compiled_kwargs
        }
        return_aliasing = _reject_read_only_mutation(op_name, op_fn, args, kwargs, ro_tensors)
        if mutated_handles:
            session.prepare_mutation(mutated_handles)
        input_versions = session.handle_versions(ordered_inputs) if can_record else ()
        input_skeys: set[worker_memory.StorageKey] = (
            _tensor_storage_keys([e.tensor for e in input_entries]) if can_record else set()
        )
        input_entries.clear()
        timer = worker_stats.OpTimer(session.device) if can_record else None
        with torch.no_grad(), _cuda_device_context(session.device):
            raw_out = _call_op(session.device, op_name, op_fn, args, kwargs)
        if timer is not None:
            timer.stop()
        output_iter: Iterator[int] | None = None
        if output_handles:
            actual_tensors = _count_result_tensors(raw_out)
            if actual_tensors != len(output_handles):
                raise ValueError(
                    f"expected {len(output_handles)} output tensor(s) for output_handles, "
                    f"got {actual_tensors}"
                )
            output_iter = iter(output_handles)
        lineage_factory = (
            _make_lineage_builder(
                timer, op_name, input_versions, input_skeys, raw_out,
                lambda path: _make_op_recomputer(
                    session.device, op_name, op_fn, compiled_args, compiled_kwargs, path
                ),
            )
            if timer is not None and (build_result or output_iter is not None)
            else None
        )
        if build_result:
            encoded = encode_result(
                raw_out, session, enforce_budget=False, created_handles=created,
                ro_sources=ro_tensors, shared_sources=shared_sources,
                return_aliasing=return_aliasing, lineage_factory=lineage_factory,
                output_handles=output_iter,
            )
            if traits.may_alias and not worker_memory.supports_storage_key(session.device):
                _link_op_aliases(
                    session, op_name, op_fn, traits, args, kwargs,
                    compiled_args, compiled_kwargs, ordered_inputs, encoded,
                )
            return encoded
        return_item_handles: list[list[int]] | None = None
        if output_iter is not None:
            start_idx = len(created)
            _store_stream_outputs(
                raw_out, session, output_iter, enforce_budget=False, created_handles=created,
                ro_sources=ro_tensors, shared_sources=shared_sources,
                return_aliasing=return_aliasing, lineage_factory=lineage_factory,
            )
            if traits.may_alias and not worker_memory.supports_storage_key(session.device):
                if _is_object_tuple(raw_out) or _is_object_list(raw_out):
                    return_item_handles = []
                    cursor = start_idx
                    for item in raw_out:
                        cnt = _count_result_tensors(item)
                        return_item_handles.append(created[cursor : cursor + cnt])
                        cursor += cnt
        if traits.may_alias and not worker_memory.supports_storage_key(session.device):
            _link_op_alias_handles(
                session, op_name, op_fn, traits, args, kwargs,
                compiled_args, compiled_kwargs, ordered_inputs,
                list(created), return_item_handles,
            )
        return None
    finally:
        raw_out = None
        slots.clear()
        args.clear()
        kwargs.clear()
        ro_tensors.clear()
        shared_sources.clear()


def _demote_dead_fold_sources(
    session: _Session, fn: _CompiledFunction, candidates: frozenset[int]
) -> frozenset[int]:
    """Demotes folded-only source handles not needed on device by any other active session function."""
    if not candidates or not worker_memory.is_swappable_device(session.device):
        return frozenset()
    needed = {
        h for other in session.functions.values() if other is not fn
        for h in (other.fold_plan.kept_bound_handles if isinstance(other, _CompiledFunction) and other.fold_plan is not None else other.bound_input_handles)
    }
    eligible = [h for h in candidates if h not in needed]
    if not eligible:
        return frozenset()
    session.invalidate_fast_table()
    return session.memory.demote_to_host(session.session_id, eligible)


def _execute_call_function(
    session: _Session,
    fn: _SessionFunction,
    label: str,
    input_handles: list[int],
    free_handles: Sequence[int],
    prefetcher: worker_memory.CallPrefetcher,
    can_record: bool,
    created: list[int],
    *,
    output_handles: Sequence[int] = (),
    build_meta: bool = True,
    bound_entries: Sequence[worker_memory.ResidentTensor] = (),
    speculation_depth: int | None = None,
    speculation_drafter: int | None = None,
    speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
) -> tuple[list[worker_pb2.TensorMeta], worker_stats.OpTimer, bool]:
    """Runs one session function with lookahead prefetching, returning outputs, timer, and cold-compile flag."""
    input_skeys: set[worker_memory.StorageKey] = set()
    out_entries: list[worker_memory.ResidentTensor] = []
    fold_plan = fn.fold_plan if isinstance(fn, _CompiledFunction) else None
    has_bound_cache = bool(bound_entries) and fold_plan is None

    def resolve_slot(slot: int) -> worker_memory.ResidentTensor:
        if has_bound_cache and slot >= fn.num_inputs:
            return bound_entries[slot - fn.num_inputs]
        return prefetcher.await_handle(input_handles[slot])

    try:
        if fn.mutates_input_slots:
            prefetcher.schedule([input_handles[s] for s in fn.mutates_input_slots])
            mutated_entries = [
                (input_handles[s], prefetcher.await_handle(input_handles[s]))
                for s in fn.mutates_input_slots
            ]
            if any(entry.read_only for _, entry in mutated_entries):
                prefetcher.schedule(
                    input_handles[: fn.num_inputs] if has_bound_cache else input_handles
                )
                fn.validate_inputs([resolve_slot(s) for s in range(len(input_handles))])
            mutated = [h for h, entry in mutated_entries if not entry.read_only]
            if mutated:
                session.prepare_mutation(mutated)
        unique_inputs = list(dict.fromkeys(input_handles)) if can_record else []
        input_pos = {h: i for i, h in enumerate(unique_inputs)}
        slot_map = tuple(input_pos[h] for h in input_handles) if can_record else ()
        input_versions = session.handle_versions(unique_inputs) if can_record else ()

        timer = worker_stats.OpTimer(session.device)
        exec_fn = (
            functools.partial(fn.execute_with_prefetch, demote_sources=functools.partial(_demote_dead_fold_sources, session, fn))
            if isinstance(fn, _CompiledFunction) and fold_plan is not None
            else fn.execute_with_prefetch
        )
        with _cuda_device_context(session.device):
            out_entries, ran_cold = exec_fn(
                input_handles,
                prefetcher,
                session.memory.config.prefetch_ops,
                input_skeys if can_record else None,
                bound_entries,
                speculation_depth=speculation_depth,
                speculation_drafter=speculation_drafter,
                speculation_stats=speculation_stats,
            )
        timer.stop()
        if not build_meta and len(output_handles) != len(out_entries):
            raise ValueError(
                f"function {label} returned {len(out_entries)} outputs, "
                f"expected {len(output_handles)} output_handles"
            )
        def _recompute_fn_output(
            xs: Sequence[torch.Tensor],
            out_idx: int,
        ) -> torch.Tensor:
            with _cuda_device_context(session.device):
                return fn.execute(
                    [worker_memory.ResidentTensor(xs[j]) for j in slot_map]
                )[out_idx].tensor

        build_lineage = (
            _make_lineage_builder(
                timer, f"fn:{label}", input_versions, input_skeys, [e.tensor for e in out_entries],
                lambda path: lambda xs, i=path[0]: _recompute_fn_output(xs, i),
                skip_indices=fn.aliased_output_indices,
            )
            if can_record
            else None
        )
        lineages: list[worker_memory.Lineage | None] = (
            [
                None if entry.read_only else build_lineage(entry.tensor, (idx,))
                for idx, entry in enumerate(out_entries)
            ]
            if build_lineage is not None
            else []
        )
        assigned_handles = session.store_tensors(
            out_entries,
            handles=output_handles,
            require_client_range=not build_meta,
            lineages=lineages,
        )
        created.extend(assigned_handles)
        outputs: list[worker_pb2.TensorMeta] = (
            [
                worker_pb2.TensorMeta(
                    handle=h,
                    shape=list(entry.tensor.shape),
                    dtype=dtype_to_name(entry.tensor.dtype),
                    stride=list(entry.tensor.stride()),
                    read_only=entry.read_only,
                )
                for h, entry in zip(assigned_handles, out_entries, strict=True)
            ]
            if build_meta
            else []
        )
        if not worker_memory.supports_storage_key(session.device):
            _link_function_aliases(session, fn, input_handles, out_entries, assigned_handles)
        if free_handles:
            session.free_handles(list(free_handles))
        return outputs, timer, ran_cold
    finally:
        out_entries.clear()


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
        if not arg.device_val:
            return device
        resolved = resolve_device(arg.device_val)
        return device if resolved.type == device.type else resolved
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
        provenance_id=int(op_proto.provenance_id),
    )


def _merge_slot_origins(slot_origins: list[frozenset[int]], slots: Iterable[int]) -> None:
    merged = frozenset(o for s in slots for o in slot_origins[s])
    if len(merged) < 2:
        return
    for idx, origins in enumerate(slot_origins):
        if origins & merged:
            slot_origins[idx] = origins | merged


_VIEW_TO_RESHAPE_OPS: frozenset[str] = frozenset({"aten.view.default", "aten._unsafe_view.default"})


def _view_self_slot(op: _CompiledOp) -> int | None:
    if op.args:
        return op.args[0].slot
    for name, arg in op.kwargs:
        if name == "self":
            return arg.slot
    return None


def _safe_reshape_op_indices(
    ops: Sequence[_CompiledOp],
    output_slots: Sequence[int],
    total_inputs: int,
    slot_origins: Sequence[frozenset[int]],
    alias_children: Sequence[Sequence[int]],
    written_slots: Iterable[int],
) -> frozenset[int]:
    """Returns view op indices that can safely lower as aten.reshape.default.

    Inductor can assign different internal strides to earlier ops than eager
    CUDA, which causes client-emitted aten.view.default and
    aten._unsafe_view.default nodes to fail compilation. Lowering a view to
    aten.reshape.default stays zero-copy when strides match. It preserves exact
    semantics whenever no in-place mutation or function output can observe
    storage aliasing across the view.
    """
    candidates = [
        (op_idx, op.output_start)
        for op_idx, op in enumerate(ops)
        if op.op_name in _VIEW_TO_RESHAPE_OPS
        and op.unpack_outputs == 0
        and all(k in ("self", "size") for k, _ in op.kwargs)
        and _view_self_slot(op) is not None
    ]
    if not candidates:
        return frozenset()

    mutated_origins = {origin for slot in written_slots for origin in slot_origins[slot]}
    num_slots = len(slot_origins)
    reaches_output = [False] * num_slots
    outputs_by_origin: dict[int, set[int]] = {}
    for out_slot in output_slots:
        reaches_output[out_slot] = True
        for origin in slot_origins[out_slot]:
            outputs_by_origin.setdefault(origin, set()).add(out_slot)
    for slot in range(num_slots - 1, -1, -1):
        if not reaches_output[slot] and any(reaches_output[c] for c in alias_children[slot]):
            reaches_output[slot] = True

    safe: set[int] = set()
    for op_idx, v_slot in candidates:
        origins = slot_origins[v_slot]
        if origins & mutated_origins:
            continue
        if reaches_output[v_slot]:
            if any(o < total_inputs for o in origins):
                continue
            origin_outputs = {s for o in origins for s in outputs_by_origin.get(o, ())}
            if len(origin_outputs) > 1:
                downstream: set[int] = {v_slot}
                stack = [v_slot]
                while stack:
                    for child in alias_children[stack.pop()]:
                        if child not in downstream:
                            downstream.add(child)
                            stack.append(child)
                if not origin_outputs.issubset(downstream):
                    continue
        safe.add(op_idx)
    return frozenset(safe)


def _validate_slot_meta(
    slot_meta_protos: Sequence[worker_pb2.SlotMeta],
    num_slots: int,
) -> tuple[_SlotMeta | None, ...]:
    if not slot_meta_protos:
        return ()
    if len(slot_meta_protos) != num_slots:
        raise ValueError(
            f"slot_meta length {len(slot_meta_protos)} does not match total slot count {num_slots}"
        )
    validated: list[_SlotMeta | None] = []
    for slot_idx, meta in enumerate(slot_meta_protos):
        if not meta.dtype:
            if meta.shape:
                raise ValueError(f"slot_meta[{slot_idx}] sets shape without dtype")
            validated.append(None)
            continue
        try:
            dtype = resolve_dtype(meta.dtype)
        except ValueError as e:
            raise ValueError(f"slot_meta[{slot_idx}]: {e}") from e
        dims = tuple(int(d) for d in meta.shape)
        if any(d < 0 for d in dims):
            raise ValueError(
                f"slot_meta[{slot_idx}] shape {list(dims)} must not contain negative dimensions"
            )
        validated.append(_SlotMeta(shape=dims, dtype=dtype))
    return tuple(validated)


_MAX_SUBGRAPH_DEPTH: int = 16


def _validate_op_provenance_ids(
    ops: Sequence[worker_pb2.FunctionOp],
    num_entries: int,
    prefix: str = "ops",
    depth: int = 0,
) -> None:
    if depth > _MAX_SUBGRAPH_DEPTH:
        return
    for op_idx, op_proto in enumerate(ops):
        prov_id = int(op_proto.provenance_id)
        if prov_id > num_entries:
            raise ValueError(
                f"{prefix}[{op_idx}].provenance_id={prov_id} out of range (max {num_entries})"
            )
        if op_proto.HasField("while_loop"):
            wl = op_proto.while_loop
            if wl.HasField("cond"):
                _validate_op_provenance_ids(
                    wl.cond.ops, num_entries, f"{prefix}[{op_idx}].while_loop.cond.ops", depth + 1
                )
            if wl.HasField("body"):
                _validate_op_provenance_ids(
                    wl.body.ops, num_entries, f"{prefix}[{op_idx}].while_loop.body.ops", depth + 1
                )
            if wl.HasField("speculation"):
                sp = wl.speculation
                if sp.HasField("verify_body"):
                    _validate_op_provenance_ids(
                        sp.verify_body.ops,
                        num_entries,
                        f"{prefix}[{op_idx}].while_loop.speculation.verify_body.ops",
                        depth + 1,
                    )
                if sp.HasField("sample_guard"):
                    _validate_op_provenance_ids(
                        sp.sample_guard.ops,
                        num_entries,
                        f"{prefix}[{op_idx}].while_loop.speculation.sample_guard.ops",
                        depth + 1,
                    )


def _validate_provenance(
    request: worker_pb2.DefineFunctionRequest,
) -> _FunctionProvenance | None:
    has_prov = request.HasField("provenance")
    prov = request.provenance if has_prov else None
    num_paths = len(prov.module_paths) if prov is not None else 0
    num_types = len(prov.module_types) if prov is not None else 0
    num_sources = len(prov.source_locations) if prov is not None else 0
    num_modules = len(prov.modules) if prov is not None else 0
    num_entries = len(prov.entries) if prov is not None else 0

    modules: list[_ModuleScope] = []
    entries: list[_OpProvenance] = []
    if prov is not None:
        for idx, scope in enumerate(prov.modules):
            scope_id = idx + 1
            parent_id = int(scope.parent_id)
            path_id = int(scope.path_id)
            type_id = int(scope.type_id)
            if parent_id >= scope_id:
                raise ValueError(
                    f"provenance.modules[{idx}].parent_id={parent_id} must be < {scope_id}"
                )
            if path_id > num_paths:
                raise ValueError(
                    f"provenance.modules[{idx}].path_id={path_id} out of range (max {num_paths})"
                )
            if type_id > num_types:
                raise ValueError(
                    f"provenance.modules[{idx}].type_id={type_id} out of range (max {num_types})"
                )
            modules.append(_ModuleScope(parent_id=parent_id, path_id=path_id, type_id=type_id))

        for idx, entry in enumerate(prov.entries):
            module_id = int(entry.module_id)
            source_id = int(entry.source_id)
            if module_id > num_modules:
                raise ValueError(
                    f"provenance.entries[{idx}].module_id={module_id} out of range (max {num_modules})"
                )
            if source_id > num_sources:
                raise ValueError(
                    f"provenance.entries[{idx}].source_id={source_id} out of range (max {num_sources})"
                )
            entries.append(_OpProvenance(module_id=module_id, source_id=source_id))

    _validate_op_provenance_ids(request.ops, num_entries)

    if prov is None or not (num_paths or num_types or num_sources or num_modules or num_entries):
        return None
    return _FunctionProvenance(
        module_paths=tuple(prov.module_paths),
        module_types=tuple(prov.module_types),
        source_locations=tuple(prov.source_locations),
        modules=tuple(modules),
        entries=tuple(entries),
    )


def _pure_aliasing_view_source_slot(
    op: _CompiledOp,
    used_slots: Sequence[int],
    has_writes: bool,
    traits: _OpTraits,
) -> int | None:
    """Returns the aliased source slot when op is a guaranteed zero-copy view."""
    if has_writes or op.fn is None:
        return None
    parts = op.op_name.split(".")
    if len(parts) < 2 or parts[0] != "aten" or parts[1] not in _PURE_ALIASING_VIEW_OPS:
        return None
    if parts[1] in _FOLDABLE_SEQUENCE_OPS and op.unpack_outputs == 0:
        return None
    if not traits.deterministic or traits.always_mutating or traits.mutates_all_inputs:
        return None
    src_slot = _view_self_slot(op)
    if src_slot is None or not used_slots or any(s != src_slot for s in used_slots):
        return None
    return src_slot


def _compile_while_loop_op(
    op_idx: int,
    op_proto: worker_pb2.FunctionOp,
    outer_num_inputs: int,
    outer_total_inputs: int,
    num_slots: int,
    device: torch.device,
    compile_mode: str,
    parent_name: str,
    depth: int,
    outer_static_sources: Mapping[int, int],
    outer_slot_origins: Sequence[frozenset[int]],
) -> _CompiledOp:
    if op_proto.op or op_proto.args or op_proto.kwargs:
        raise ValueError(f"op[{op_idx}]: while_loop op must not set op, args, or kwargs")
    wl = op_proto.while_loop
    if not wl.HasField("cond") or not wl.HasField("body"):
        raise ValueError(f"op[{op_idx}] (while_loop): cond and body subgraphs are required")
    lowering = int(wl.lowering)
    if lowering not in _VALID_WHILE_LOOP_LOWERINGS:
        raise ValueError(f"op[{op_idx}] (while_loop): unsupported lowering value {lowering}")
    fixed_iterations = int(wl.fixed_iterations)
    if lowering == worker_pb2.WHILE_LOOP_LOWERING_SCAN and fixed_iterations <= 0:
        raise ValueError(
            f"op[{op_idx}] (while_loop): WHILE_LOOP_LOWERING_SCAN requires fixed_iterations > 0"
        )
    carried_slots = tuple(int(s) for s in wl.carried_slots)
    invariant_slots = tuple(int(s) for s in wl.invariant_slots)
    if not carried_slots:
        raise ValueError(f"op[{op_idx}] (while_loop): carried_slots must be non-empty")
    avail = f"0..{num_slots - 1}" if num_slots > 0 else "none"
    for field_name, slot_list in (("carried_slots", carried_slots), ("invariant_slots", invariant_slots)):
        for idx, slot in enumerate(slot_list):
            if slot < 0 or slot >= num_slots:
                raise ValueError(
                    f"op[{op_idx}] (while_loop): {field_name}[{idx}]={slot} out of range (available slots: {avail})"
                )
    num_carried = len(carried_slots)
    unpack = int(op_proto.unpack_outputs)
    if unpack not in (0, num_carried):
        raise ValueError(
            f"op[{op_idx}] (while_loop): unpack_outputs={unpack} must be 0 or match len(carried_slots)={num_carried}"
        )
    expected_inputs = num_carried + len(invariant_slots)
    label = parent_name or "<unnamed>"

    def _sub_static_inputs(outer_invs: Sequence[int], inv_offset: int) -> frozenset[int]:
        return frozenset(
            inv_offset + idx
            for idx, s in enumerate(outer_invs)
            if (outer_num_inputs <= s < outer_total_inputs) or s in outer_static_sources
        )

    def _assign_cudagraph_slots(
        sub_fn: _CompiledFunction,
        outer_invs: Sequence[int],
        carried_outer: Sequence[int],
        inv_offset: int,
        carried_offset: int,
    ) -> None:
        sub_mutated = frozenset(sub_fn.mutates_input_slots)
        mutated_origins: set[int] = set()
        for slot_idx in sub_mutated:
            if slot_idx >= inv_offset:
                mutated_origins.update(outer_slot_origins[outer_invs[slot_idx - inv_offset]])
            elif slot_idx >= carried_offset:
                mutated_origins.update(outer_slot_origins[carried_outer[slot_idx - carried_offset]])
        dynamic_slots = set(range(inv_offset))
        static_slots: set[int] = set()
        for offset, outer_slot in enumerate(outer_invs):
            sub_slot = inv_offset + offset
            root = outer_static_sources.get(outer_slot)
            if outer_slot >= outer_total_inputs:
                if root is not None and sub_slot not in sub_mutated and root not in mutated_origins:
                    static_slots.add(sub_slot)
                else:
                    dynamic_slots.add(sub_slot)
            elif outer_slot >= outer_num_inputs or (
                root is not None and sub_slot not in sub_mutated and root not in mutated_origins
            ):
                static_slots.add(sub_slot)
        sub_fn.dynamic_input_slots = frozenset(dynamic_slots) - sub_mutated
        sub_fn.static_input_slots = frozenset(static_slots)

    def _compile_part(
        role: str,
        sub: worker_pb2.FunctionSubgraph,
        expected_outputs: int,
        sub_mode: str,
        part_static_inputs: frozenset[int] = frozenset(),
    ) -> _CompiledFunction:
        if int(sub.num_inputs) != expected_inputs:
            raise ValueError(
                f"op[{op_idx}] (while_loop.{role}): num_inputs={sub.num_inputs} does not match "
                f"carried+invariant count {expected_inputs}"
            )
        if len(sub.output_slots) != expected_outputs:
            raise ValueError(
                f"op[{op_idx}] (while_loop.{role}): expected {expected_outputs} output_slots, "
                f"got {len(sub.output_slots)}"
            )
        try:
            return _compile_subgraph(
                name=f"{label}.while_{role}_{op_idx}",
                num_inputs=int(sub.num_inputs),
                op_protos=sub.ops,
                output_slot_protos=sub.output_slots,
                slot_meta_protos=sub.slot_meta,
                device=device,
                compile_mode=sub_mode,
                depth=depth + 1,
                static_inputs=part_static_inputs,
            )
        except ValueError as e:
            raise ValueError(f"op[{op_idx}] (while_loop.{role}): {e}") from e

    cond_fn = _compile_part("cond", wl.cond, 1, _COMPILE_MODE_DEFAULT)
    if cond_fn.mutates_input_slots:
        raise ValueError(f"op[{op_idx}] (while_loop.cond): cond subgraph must not mutate inputs")
    body_fn = _compile_part(
        "body", wl.body, num_carried, compile_mode, _sub_static_inputs(invariant_slots, num_carried)
    )
    # Keep carried slots and non-view pre-loop invariants dynamic unless mutated in place.
    # Bound outer handles and unmutated pure aliasing views of them keep static addresses.
    _assign_cudagraph_slots(body_fn, invariant_slots, carried_slots, num_carried, 0)

    compiled_spec: speculative_loop.CompiledWhileLoopSpeculation[_DeferredCudagraphSnapshots] | None = None
    if wl.HasField("speculation"):
        sp = wl.speculation
        if int(sp.max_draft_depth) < 1:
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation): max_draft_depth must be >= 1"
            )
        if not sp.HasField("verify_body"):
            raise ValueError(f"op[{op_idx}] (while_loop.speculation): verify_body is required")
        verify_carried = tuple(int(i) for i in sp.verify_carried_indices)
        verify_invs = tuple(int(i) for i in sp.verify_invariant_indices)
        for c_idx in verify_carried:
            if c_idx < 0 or c_idx >= num_carried:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation): verify_carried_index {c_idx} out of range"
                )
        for i_idx in verify_invs:
            if i_idx < 0 or i_idx >= len(invariant_slots):
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation): verify_invariant_index {i_idx} out of range"
                )
        for role_name, idx_val in (
            ("step_carried_index", int(sp.step_carried_index)),
            ("token_carried_index", int(sp.token_carried_index)),
            ("output_tokens_carried_index", int(sp.output_tokens_carried_index)),
        ):
            if idx_val < 0 or idx_val >= num_carried:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation): {role_name}={idx_val} out of range"
                )
        if sp.has_done_carried and (
            int(sp.done_carried_index) < 0 or int(sp.done_carried_index) >= num_carried
        ):
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation): done_carried_index={sp.done_carried_index} out of range"
            )
        if sp.has_eos and (
            int(sp.eos_invariant_index) < 0 or int(sp.eos_invariant_index) >= len(invariant_slots)
        ):
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation): eos_invariant_index={sp.eos_invariant_index} out of range"
            )
        prompt_outer_slot: int | None = None
        if sp.has_prompt_slot:
            ps = int(sp.prompt_outer_slot)
            if ps < 0 or ps >= num_slots:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation): prompt_outer_slot={ps} out of range"
                )
            prompt_outer_slot = ps
        vb = sp.verify_body
        expected_verify_inputs = 2 + len(verify_carried) + len(verify_invs)
        expected_verify_outputs = 1 + len(verify_carried)
        if int(vb.num_inputs) != expected_verify_inputs:
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation.verify_body): num_inputs={vb.num_inputs} "
                f"does not match expected {expected_verify_inputs}"
            )
        if len(vb.output_slots) != expected_verify_outputs:
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation.verify_body): expected "
                f"{expected_verify_outputs} output_slots, got {len(vb.output_slots)}"
            )
        verify_outer_slots = tuple(invariant_slots[i] for i in verify_invs)
        verify_carried_outer = tuple(carried_slots[i] for i in verify_carried)
        verify_slot_offset = 2 + len(verify_carried)
        try:
            verify_fn = _compile_subgraph(
                name=f"{label}.while_verify_{op_idx}",
                num_inputs=int(vb.num_inputs),
                op_protos=vb.ops,
                output_slot_protos=vb.output_slots,
                slot_meta_protos=vb.slot_meta,
                device=device,
                compile_mode=compile_mode,
                depth=depth + 1,
                static_inputs=_sub_static_inputs(verify_outer_slots, verify_slot_offset),
            )
        except ValueError as e:
            raise ValueError(f"op[{op_idx}] (while_loop.speculation.verify_body): {e}") from e
        _assign_cudagraph_slots(
            verify_fn, verify_outer_slots, verify_carried_outer, verify_slot_offset, 2
        )

        guard_fn: _CompiledFunction | None = None
        if sp.HasField("sample_guard") and sp.sample_guard.output_slots:
            sg = sp.sample_guard
            if int(sg.num_inputs) != len(invariant_slots) or len(sg.output_slots) != 1:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation.sample_guard): invalid signature"
                )
            try:
                guard_fn = _compile_subgraph(
                    name=f"{label}.while_guard_{op_idx}",
                    num_inputs=int(sg.num_inputs),
                    op_protos=sg.ops,
                    output_slot_protos=sg.output_slots,
                    slot_meta_protos=sg.slot_meta,
                    device=device,
                    compile_mode=_COMPILE_MODE_DEFAULT,
                    depth=depth + 1,
                )
            except ValueError as e:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation.sample_guard): {e}"
                ) from e
            if guard_fn.mutates_input_slots:
                raise ValueError(
                    f"op[{op_idx}] (while_loop.speculation.sample_guard): must not mutate inputs"
                )

        pos_dtype = torch.int64
        if len(vb.slot_meta) > 1 and vb.slot_meta[1].dtype:
            pos_dtype = resolve_dtype(vb.slot_meta[1].dtype)

        drafter = int(sp.drafter)
        if drafter not in speculative_loop.VALID_SPECULATION_DRAFTERS:
            raise ValueError(
                f"op[{op_idx}] (while_loop.speculation): unsupported drafter value {drafter}"
            )
        if drafter == worker_pb2.SPECULATION_DRAFTER_UNSPECIFIED:
            drafter = worker_pb2.SPECULATION_DRAFTER_NGRAM
        markov_order = (
            min(int(sp.max_ngram_order), speculative_loop.DEFAULT_MARKOV_MAX_ORDER)
            if int(sp.max_ngram_order) > 0
            else speculative_loop.DEFAULT_MARKOV_MAX_ORDER
        )
        markov_drafter = (
            speculative_loop.OnlineMarkovDrafter(max_order=markov_order)
            if drafter == worker_pb2.SPECULATION_DRAFTER_MARKOV
            else None
        )

        compiled_spec = speculative_loop.CompiledWhileLoopSpeculation(
            verify_body=verify_fn,
            sample_guard=guard_fn,
            max_draft_depth=int(sp.max_draft_depth),
            initial_draft_depth=int(sp.initial_draft_depth),
            max_ngram_order=max(int(sp.max_ngram_order), 1),
            step_idx=int(sp.step_carried_index),
            tok_idx=int(sp.token_carried_index),
            out_tokens_idx=int(sp.output_tokens_carried_index),
            has_done=bool(sp.has_done_carried),
            done_idx=int(sp.done_carried_index),
            position_offset=int(sp.position_offset),
            max_steps=int(sp.max_steps),
            max_cache_len=int(sp.max_cache_len),
            pad_token_id=int(sp.pad_token_id),
            has_eos=bool(sp.has_eos),
            eos_inv_idx=int(sp.eos_invariant_index),
            prompt_outer_slot=prompt_outer_slot,
            verify_carried_indices=verify_carried,
            verify_invariant_indices=verify_invs,
            output_tokens_inplace=bool(sp.output_tokens_inplace),
            pos_dtype=pos_dtype,
            drafter=drafter,
            markov_max_order=markov_order,
            markov=markov_drafter,
        )

    static_carry_slots = _compute_static_carry_slots(num_carried, body_fn, compiled_spec)
    return _CompiledOp(
        op_name="",
        fn=None,
        args=(),
        kwargs=(),
        output_start=num_slots,
        unpack_outputs=num_carried,
        provenance_id=int(op_proto.provenance_id),
        while_loop=_CompiledWhileLoop(
            cond=cond_fn,
            body=body_fn,
            carried_slots=carried_slots,
            invariant_slots=invariant_slots,
            max_iterations=int(wl.max_iterations),
            fixed_iterations=fixed_iterations,
            lowering=lowering,
            speculation=compiled_spec,
            static_carry_slots=static_carry_slots,
        ),
    )


def _is_isolated_io_slot(fn: _CompiledFunction, in_idx: int, out_idx: int, out_count: int) -> bool:
    if any(in_idx in group for group in fn.input_alias_groups):
        return False
    if any(s != in_idx for s in fn.output_input_aliases[out_idx]):
        return False
    return not any(
        in_idx in fn.output_input_aliases[j] or (fn.output_origins[out_idx] & fn.output_origins[j])
        for j in range(out_count)
        if j != out_idx
    )


def _compute_static_carry_slots(
    num_carried: int,
    body_fn: _CompiledFunction,
    spec: speculative_loop.CompiledWhileLoopSpeculation[_DeferredCudagraphSnapshots] | None,
) -> frozenset[int]:
    """Returns alias-isolated mutated carried slots eligible for persistent static buffers."""
    mutated = {s for s in body_fn.mutates_input_slots if s < num_carried}
    blocked: set[int] = set()
    if spec is not None:
        blocked.update((spec.step_idx, spec.tok_idx))
        if spec.has_done:
            blocked.add(spec.done_idx)
        if spec.output_tokens_inplace:
            mutated.add(spec.out_tokens_idx)
        else:
            blocked.add(spec.out_tokens_idx)
        if isinstance(spec.verify_body, _CompiledFunction):
            vfn = spec.verify_body
            for v_off, c_idx in enumerate(spec.verify_carried_indices):
                v_in, v_out = 2 + v_off, 1 + v_off
                if v_in in vfn.mutates_input_slots:
                    mutated.add(c_idx)
                if (
                    not _is_isolated_io_slot(vfn, v_in, v_out, len(vfn.output_origins))
                    or vfn.output_input_aliases[v_out] != frozenset({v_in})
                ):
                    blocked.add(c_idx)
    return frozenset(
        k
        for k in mutated
        if k not in blocked
        and _is_isolated_io_slot(body_fn, k, k, num_carried)
        and (spec is None or body_fn.output_input_aliases[k] == frozenset({k}))
    )


def _apply_while_loop_dataflow(
    op_idx: int,
    op: _CompiledOp,
    total_inputs: int,
    num_slots: int,
    defined_at: dict[int, int],
    last_use: dict[int, int],
    slot_origins: list[frozenset[int]],
    alias_children: list[list[int]],
    all_written_slots: set[int],
    mutated_inputs: set[int],
) -> tuple[_CompiledOp, int, bool]:
    """Propagates carried-state aliasing, mutations, and liveness for a WhileLoopOp."""
    wl = op.while_loop
    assert wl is not None
    used_slots = [*wl.carried_slots, *wl.invariant_slots]
    if wl.speculation is not None and wl.speculation.prompt_outer_slot is not None:
        used_slots.append(wl.speculation.prompt_outer_slot)
    op = replace(
        op,
        input_slots=tuple(dict.fromkeys(slot for slot in used_slots if slot < total_inputs)),
    )
    for slot in used_slots:
        last_use[slot] = op_idx
    for group in wl.body.input_alias_groups:
        _merge_slot_origins(slot_origins, [used_slots[j] for j in group])
    num_carried = len(wl.carried_slots)
    carried_origins: list[frozenset[int]] = [
        slot_origins[wl.carried_slots[k]] | frozenset({num_slots + k})
        for k in range(num_carried)
    ]
    # Propagate output-to-output aliasing for tensors allocated inside body,
    # such as returning a fresh tensor alongside a view of it. Subsequent
    # iterations and post-loop consumers then share origin and mutation tracking.
    body_out_by_origin: dict[int, list[int]] = {}
    for k, origins in enumerate(wl.body.output_origins):
        for origin in origins:
            if origin >= wl.body.total_inputs:
                body_out_by_origin.setdefault(origin, []).append(k)
    for group in body_out_by_origin.values():
        if len(group) >= 2:
            shared = frozenset(num_slots + j for j in group)
            for j in group:
                carried_origins[j] = carried_origins[j] | shared
    carried_sources: list[set[int]] = [{wl.carried_slots[k]} for k in range(num_carried)]
    for _ in range(num_carried):
        changed = False
        for k in range(num_carried):
            updated = carried_origins[k]
            src_updated = carried_sources[k]
            for local_idx in wl.body.output_input_aliases[k]:
                if local_idx < num_carried:
                    updated = updated | carried_origins[local_idx]
                    src_updated = src_updated | carried_sources[local_idx]
                else:
                    inv_slot = wl.invariant_slots[local_idx - num_carried]
                    updated = updated | slot_origins[inv_slot]
                    src_updated = src_updated | {inv_slot}
            if updated != carried_origins[k] or src_updated != carried_sources[k]:
                carried_origins[k] = updated
                carried_sources[k] = src_updated
                changed = True
        if not changed:
            break
    for local_idx in wl.body.mutates_input_slots:
        if local_idx < num_carried:
            origins = carried_origins[local_idx]
            all_written_slots.update(carried_sources[local_idx])
            all_written_slots.add(num_slots + local_idx)
        else:
            origins = slot_origins[used_slots[local_idx]]
            all_written_slots.add(used_slots[local_idx])
        mutated_inputs.update(i for i in origins if i < total_inputs)
    alias_children.extend([] for _ in range(num_carried))
    for k in range(num_carried):
        out_slot = num_slots + k
        defined_at[out_slot] = op_idx
        for src_slot in carried_sources[k]:
            alias_children[src_slot].append(out_slot)
        slot_origins.append(carried_origins[k])
    loop_det = (
        wl.body.deterministic
        if wl.uses_fixed_host_loop
        else (wl.cond.deterministic and wl.body.deterministic)
    )
    return op, num_slots + num_carried, loop_det


def _remap_compiled_arg(arg: _CompiledArg, slot_map: Mapping[int, int]) -> _CompiledArg:
    if arg.slot is not None:
        return _CompiledArg(slot=slot_map[arg.slot])
    if arg.items is not None:
        return _CompiledArg(
            items=tuple(_remap_compiled_arg(item, slot_map) for item in arg.items),
            is_tuple=arg.is_tuple,
        )
    return arg


def _attach_release_slots(
    ops: Sequence[_CompiledOp],
    output_slots: Sequence[int],
    defined_at: Mapping[int, int],
    last_use: Mapping[int, int],
) -> tuple[_CompiledOp, ...]:
    release_after: list[list[int]] = [[] for _ in range(len(ops))]
    output_slot_set = set(output_slots)
    for slot, def_idx in defined_at.items():
        if slot not in output_slot_set:
            release_after[last_use.get(slot, def_idx)].append(slot)
    return tuple(replace(op, release_slots=tuple(release_after[idx])) for idx, op in enumerate(ops))


def _is_foldable_weight_pack_op(op: _CompiledOp, has_writes: bool) -> tuple[bool, bool]:
    if has_writes or op.fn is None:
        return False, False
    parts = op.op_name.split(".")
    if len(parts) < 2 or parts[0] != "aten" or parts[1] not in _FOLDABLE_WEIGHT_PACK_OPS:
        return False, False
    if parts[1] in _FOLDABLE_SEQUENCE_OPS and op.unpack_outputs == 0:
        return False, False
    traits = _inspect_op(op.op_name, op.fn)
    if not traits.deterministic or traits.always_mutating or traits.mutates_all_inputs:
        return False, False
    return True, parts[1] in ("cat", "stack")


def _build_remapped_subgraph(
    src: _CompiledFunction,
    op_used_slots: Sequence[tuple[int, ...]],
    *,
    name: str,
    num_inputs: int,
    input_slots: Sequence[int],
    selected_indices: Sequence[int],
    orig_output_slots: Sequence[int],
    is_residual: bool,
) -> _CompiledFunction:
    """Remaps a subset of ops from src into a standalone _CompiledFunction."""
    total_inputs = len(input_slots)
    slot_map = {old_s: new_s for new_s, old_s in enumerate(input_slots)}
    next_slot = total_inputs
    defined_at: dict[int, int] = {}
    last_use: dict[int, int] = {}
    new_ops: list[_CompiledOp] = []
    old_to_new: dict[int, int] = {}
    slot_meta: list[_SlotMeta | None] = [src.slot_meta[s] for s in input_slots] if (is_residual and src.slot_meta) else []
    for new_idx, old_idx in enumerate(selected_indices):
        op = src.ops[old_idx]
        old_to_new[old_idx] = new_idx
        used = {slot_map[s] for s in op_used_slots[old_idx]}
        for s in used:
            last_use[s] = new_idx
        produced = op.unpack_outputs or 1
        out_start = next_slot
        for offset in range(produced):
            slot_map[op.output_start + offset] = out_start + offset
            defined_at[out_start + offset] = new_idx
            if slot_meta:
                slot_meta.append(src.slot_meta[op.output_start + offset])
        next_slot += produced
        while_loop: _CompiledWhileLoop | None = None
        if op.while_loop is not None:
            spec = op.while_loop.speculation
            if spec is not None and spec.prompt_outer_slot is not None:
                spec = replace(spec, prompt_outer_slot=slot_map[spec.prompt_outer_slot])
            while_loop = replace(
                op.while_loop,
                carried_slots=tuple(slot_map[s] for s in op.while_loop.carried_slots),
                invariant_slots=tuple(slot_map[s] for s in op.while_loop.invariant_slots),
                speculation=spec,
            )
        new_ops.append(_CompiledOp(
            op_name=op.op_name, fn=op.fn,
            args=tuple(_remap_compiled_arg(a, slot_map) for a in op.args),
            kwargs=tuple((k, _remap_compiled_arg(v, slot_map)) for k, v in op.kwargs),
            output_start=out_start, unpack_outputs=op.unpack_outputs,
            input_slots=tuple(sorted(s for s in used if s < total_inputs)), provenance_id=op.provenance_id,
            while_loop=while_loop,
        ))
    out_slots = tuple(slot_map[s] for s in orig_output_slots)
    compiled_ops = _attach_release_slots(new_ops, out_slots, defined_at, last_use)
    if not is_residual:
        return _CompiledFunction(
            name=name, num_inputs=num_inputs, num_slots=next_slot, ops=compiled_ops,
            output_slots=out_slots, deterministic=True, device=src.device,
        )
    out_aliases = tuple(frozenset(slot_map[s] for s in a if s in slot_map) for a in src.output_input_aliases)
    return _CompiledFunction(
        name=name, num_inputs=num_inputs, num_slots=next_slot, ops=compiled_ops, output_slots=out_slots,
        num_static_inputs=total_inputs - num_inputs, slot_meta=tuple(slot_meta), deterministic=src.deterministic,
        mutates_input_slots=tuple(sorted(slot_map[s] for s in src.mutates_input_slots if s in slot_map)),
        aliased_output_indices=frozenset(i for i, srcs in enumerate(out_aliases) if srcs),
        output_input_aliases=out_aliases,
        passthrough_input_slots=tuple(dict.fromkeys(s for s in out_slots if s < total_inputs)),
        safe_reshape_ops=frozenset(old_to_new[i] for i in src.safe_reshape_ops if i in old_to_new),
        device=src.device, compile_mode=src.compile_mode, has_while_loop=src.has_while_loop,
        dynamic_input_slots=src.dynamic_input_slots,
        static_input_slots=frozenset(slot_map[s] for s in src.static_input_slots if s in slot_map),
    )


def _partition_folded_ops(
    fn: _CompiledFunction,
    candidate_ops: set[int],
    op_used_slots: Sequence[tuple[int, ...]],
    defined_at: Mapping[int, int],
) -> tuple[list[int], list[int], set[int], tuple[int, ...]] | None:
    """Partitions candidate_ops into ops feeding residual ops and their boundary slots."""
    total_inputs = fn.total_inputs
    work = [
        s for i in range(len(fn.ops)) if i not in candidate_ops
        for s in op_used_slots[i] if s >= total_inputs and defined_at[s] in candidate_ops
    ]
    if not work:
        return None
    folded_set: set[int] = set()
    while work:
        def_idx = defined_at.get(work.pop())
        if def_idx is not None and def_idx in candidate_ops and def_idx not in folded_set:
            folded_set.add(def_idx)
            work.extend(s for s in op_used_slots[def_idx] if s >= total_inputs)
    folded_ops = sorted(folded_set)
    residual_ops = [i for i in range(len(fn.ops)) if i not in folded_set]
    residual_used = set(fn.output_slots).union(*(op_used_slots[i] for i in residual_ops))
    boundary_slots = tuple(sorted(s for s in residual_used if s >= total_inputs and defined_at.get(s) in folded_set))
    return folded_ops, residual_ops, residual_used, boundary_slots


def _select_foldable_ops(
    fn: _CompiledFunction,
    op_used_slots: Sequence[tuple[int, ...]],
    op_has_writes: Sequence[bool],
    defined_at: Mapping[int, int],
    alias_children: Sequence[Sequence[int]],
    all_written_slots: set[int],
) -> tuple[list[int], list[int], set[int], tuple[int, ...]] | None:
    """Selects pure bound-weight packing ops while bounding total boundary duplication."""
    total_inputs = fn.total_inputs
    # Keep slots aliasing any mutated slot or function output in the per-step graph so folded
    # tensors are never mutated in place or returned directly to callers.
    alias_parents: list[list[int]] = [[] for _ in range(fn.num_slots)]
    for parent, children in enumerate(alias_children):
        for child in children:
            alias_parents[child].append(parent)
    unsafe_slots: set[int] = set(all_written_slots) | set(fn.output_slots)
    stack = list(unsafe_slots)
    while stack:
        for parent in alias_parents[stack.pop()]:
            if parent not in unsafe_slots:
                unsafe_slots.add(parent)
                stack.append(parent)
    mutated_bound = {fn.bound_input_handles[s - fn.num_inputs] for s in fn.mutates_input_slots if s >= fn.num_inputs}
    slot_mult: dict[int, dict[int, int]] = {
        s: {s: 1} for s in range(fn.num_inputs, total_inputs)
        if fn.bound_input_handles[s - fn.num_inputs] not in mutated_bound
    }
    candidate_ops: set[int] = set()
    for op_idx, op in enumerate(fn.ops):
        foldable, is_concat = _is_foldable_weight_pack_op(op, op_has_writes[op_idx])
        used = op_used_slots[op_idx]
        out_range = range(op.output_start, op.output_start + (op.unpack_outputs or 1))
        if not foldable or not used or any(s not in slot_mult for s in used) or any(s in unsafe_slots for s in out_range):
            continue
        out_mult: dict[int, int] = {}
        for s in used:
            for src, count in slot_mult[s].items():
                out_mult[src] = out_mult.get(src, 0) + count if is_concat else max(out_mult.get(src, 0), count)
        if max(out_mult.values()) > _MAX_FOLD_SOURCE_MULTIPLICITY:
            continue
        candidate_ops.add(op_idx)
        for out_slot in out_range:
            slot_mult[out_slot] = out_mult
    while True:
        part = _partition_folded_ops(fn, candidate_ops, op_used_slots, defined_at)
        if part is None:
            return None
        total_mult: dict[int, int] = {}
        for s in part[3]:
            for src, count in slot_mult[s].items():
                total_mult[src] = total_mult.get(src, 0) + count
        excess = {src for src, count in total_mult.items() if count > _MAX_FOLD_SOURCE_MULTIPLICITY}
        if not excess:
            return part
        candidate_ops = {i for i in candidate_ops if not any(src in excess for src in slot_mult[fn.ops[i].output_start])}


def _promote_static_while_inputs(
    fn: _CompiledFunction, promoted_slots: frozenset[int]
) -> _CompiledFunction:
    """Promotes folded static outer inputs and their pure aliasing views into WhileLoop subgraphs."""
    static_roots: dict[int, int] = {s: s for s in promoted_slots if 0 <= s < fn.total_inputs}
    if not static_roots or not fn.has_while_loop:
        return fn
    written_roots: set[int] = set()
    new_ops: list[_CompiledOp] = []
    changed = False

    def _promote_sub_fn(
        sub_fn: _CompiledFunction,
        outer_invs: Sequence[int],
        carried_outer: Sequence[int],
        inv_offset: int,
        carried_offset: int,
    ) -> tuple[_CompiledFunction, bool, set[int]]:
        sub_mutated = frozenset(sub_fn.mutates_input_slots)
        mutated_roots: set[int] = set()
        for slot_idx in sub_mutated:
            if slot_idx >= inv_offset:
                outer_s = outer_invs[slot_idx - inv_offset]
            elif slot_idx >= carried_offset:
                outer_s = carried_outer[slot_idx - carried_offset]
            else:
                continue
            if (root := static_roots.get(outer_s)) is not None:
                mutated_roots.add(root)
        blocked_roots = written_roots | mutated_roots
        newly_static = frozenset(
            inv_offset + offset
            for offset, outer_slot in enumerate(outer_invs)
            if (root := static_roots.get(outer_slot)) is not None
            and (inv_offset + offset) not in sub_mutated
            and root not in blocked_roots
            and (
                (inv_offset + offset) not in sub_fn.static_input_slots
                or (inv_offset + offset) in sub_fn.dynamic_input_slots
            )
        )
        if not newly_static:
            return sub_fn, False, mutated_roots
        updated = replace(
            sub_fn,
            dynamic_input_slots=sub_fn.dynamic_input_slots - newly_static,
            static_input_slots=sub_fn.static_input_slots | newly_static,
        )
        if updated.has_while_loop:
            updated = _promote_static_while_inputs(updated, newly_static)
        return updated, True, mutated_roots

    for op in fn.ops:
        if op.while_loop is not None:
            wl = op.while_loop
            new_body, body_changed, loop_mutated = _promote_sub_fn(
                wl.body, wl.invariant_slots, wl.carried_slots, len(wl.carried_slots), 0
            )
            new_spec = wl.speculation
            spec_changed = False
            if new_spec is not None and isinstance(new_spec.verify_body, _CompiledFunction):
                verify_invs = tuple(wl.invariant_slots[i] for i in new_spec.verify_invariant_indices)
                verify_carried = tuple(wl.carried_slots[i] for i in new_spec.verify_carried_indices)
                new_verify, spec_changed, verify_mutated = _promote_sub_fn(
                    new_spec.verify_body, verify_invs, verify_carried, 2 + len(verify_carried), 2
                )
                loop_mutated.update(verify_mutated)
                if spec_changed:
                    new_spec = replace(new_spec, verify_body=new_verify)
            written_roots.update(loop_mutated)
            if body_changed or spec_changed:
                op = replace(op, while_loop=replace(wl, body=new_body, speculation=new_spec))
                changed = True
            new_ops.append(op)
            continue

        if op.fn is not None:
            used_slots: set[int] = set()
            for arg in op.args:
                _collect_compiled_arg_slots(arg, used_slots)
            for _, kw_arg in op.kwargs:
                _collect_compiled_arg_slots(kw_arg, used_slots)
            traits = _inspect_op(op.op_name, op.fn)
            written_slots: set[int] = set(used_slots) if traits.mutates_all_inputs else set()
            if not traits.mutates_all_inputs:
                for arg_idx, arg in enumerate(op.args):
                    if arg_idx in traits.write_arg_indices:
                        _collect_compiled_arg_slots(arg, written_slots)
                for kw_name, kw_arg in op.kwargs:
                    if kw_name in traits.write_kwarg_names:
                        _collect_compiled_arg_slots(kw_arg, written_slots)
            written_roots.update(root for s in written_slots if (root := static_roots.get(s)) is not None)
            view_src = _pure_aliasing_view_source_slot(op, tuple(used_slots), bool(written_slots), traits)
            if view_src is not None and (root := static_roots.get(view_src)) is not None and root not in written_roots:
                for slot in range(op.output_start, op.output_start + (op.unpack_outputs or 1)):
                    static_roots[slot] = root
        new_ops.append(op)

    return replace(fn, ops=tuple(new_ops)) if changed else fn


def _build_constant_fold_plan(
    fn: _CompiledFunction,
    op_used_slots: Sequence[tuple[int, ...]],
    op_has_writes: Sequence[bool],
    defined_at: Mapping[int, int],
    alias_children: Sequence[Sequence[int]],
    all_written_slots: set[int],
) -> _ConstantFoldPlan | None:
    """Identifies pure bound-weight packing ops and splits them from the per-step graph."""
    if not fn.bound_input_handles or not fn.ops:
        return None
    part = _select_foldable_ops(fn, op_used_slots, op_has_writes, defined_at, alias_children, all_written_slots)
    if part is None:
        return None
    folded_ops, residual_ops, residual_used, boundary_slots = part
    total_inputs = fn.total_inputs
    source_bound_slots = tuple(
        sorted({s for i in folded_ops for s in op_used_slots[i] if fn.num_inputs <= s < total_inputs})
    )
    kept_bound_slots = tuple(sorted(s for s in residual_used if fn.num_inputs <= s < total_inputs))
    source_bound_handles = frozenset(fn.bound_input_handles[s - fn.num_inputs] for s in source_bound_slots)
    kept_bound_handles = frozenset(fn.bound_input_handles[s - fn.num_inputs] for s in kept_bound_slots)
    fold_only_bound_handles = source_bound_handles - kept_bound_handles
    fold_fn = _build_remapped_subgraph(
        fn, op_used_slots, name=f"{fn.name}$fold" if fn.name else "$fold",
        num_inputs=len(source_bound_slots), input_slots=source_bound_slots,
        selected_indices=folded_ops, orig_output_slots=boundary_slots, is_residual=False,
    )
    residual_fn = _build_remapped_subgraph(
        fn, op_used_slots, name=fn.name, num_inputs=fn.num_inputs,
        input_slots=(*range(fn.num_inputs), *kept_bound_slots, *boundary_slots),
        selected_indices=residual_ops, orig_output_slots=fn.output_slots, is_residual=True,
    )
    if residual_fn.has_while_loop and boundary_slots:
        folded_start = residual_fn.num_inputs + len(kept_bound_slots)
        residual_fn = _promote_static_while_inputs(
            residual_fn, frozenset(range(folded_start, residual_fn.total_inputs))
        )
    return _ConstantFoldPlan(
        fold_fn, residual_fn, source_bound_slots, kept_bound_slots, source_bound_handles, kept_bound_handles, fold_only_bound_handles
    )


def _compile_subgraph(
    *,
    name: str,
    num_inputs: int,
    op_protos: Sequence[worker_pb2.FunctionOp],
    output_slot_protos: Sequence[int],
    slot_meta_protos: Sequence[worker_pb2.SlotMeta],
    device: torch.device,
    compile_mode: str,
    bound_input_handles: tuple[int, ...] = (),
    depth: int = 0,
    static_inputs: frozenset[int] = frozenset(),
) -> _CompiledFunction:
    if depth > _MAX_SUBGRAPH_DEPTH:
        raise ValueError(f"while_loop nesting depth exceeds maximum {_MAX_SUBGRAPH_DEPTH}")
    total_inputs = num_inputs + len(bound_input_handles)
    num_slots = total_inputs
    defined_at: dict[int, int] = {}
    last_use: dict[int, int] = {}
    ops: list[_CompiledOp] = []
    op_used_slots: list[tuple[int, ...]] = []
    op_has_writes: list[bool] = []
    # Track slot origins so writes through views taint inputs and XLA outputs link aliases.
    slot_origins: list[frozenset[int]] = [frozenset({i}) for i in range(total_inputs)]
    alias_children: list[list[int]] = [[] for _ in range(total_inputs)]
    all_written_slots: set[int] = set()
    mutated_inputs: set[int] = set()
    # Maps bound/static inputs and their pure aliasing views back to the root input slot.
    static_view_sources: dict[int, int] = {s: s for s in range(num_inputs, total_inputs)}
    for s in static_inputs:
        if 0 <= s < total_inputs:
            static_view_sources[s] = s
    all_ops_deterministic = True
    has_while_loop = False

    for op_idx, op_proto in enumerate(op_protos):
        if op_proto.HasField("while_loop"):
            has_while_loop = True
            written_origins = {o for s in all_written_slots for o in slot_origins[s]}
            active_static_sources = {
                s: root
                for s, root in static_view_sources.items()
                if root not in written_origins
            }
            op = _compile_while_loop_op(
                op_idx,
                op_proto,
                num_inputs,
                total_inputs,
                num_slots,
                device,
                compile_mode,
                name,
                depth,
                active_static_sources,
                slot_origins,
            )
            op, num_slots, loop_det = _apply_while_loop_dataflow(
                op_idx,
                op,
                total_inputs,
                num_slots,
                defined_at,
                last_use,
                slot_origins,
                alias_children,
                all_written_slots,
                mutated_inputs,
            )
            if not loop_det:
                all_ops_deterministic = False
            wl = op.while_loop
            assert wl is not None
            ops.append(op)
            wl_used = (*wl.carried_slots, *wl.invariant_slots)
            if wl.speculation is not None and wl.speculation.prompt_outer_slot is not None:
                wl_used = (*wl_used, wl.speculation.prompt_outer_slot)
            op_used_slots.append(wl_used)
            op_has_writes.append(bool(wl.body.mutates_input_slots))
            continue

        used_slots: list[int] = []
        op = _compile_op(op_idx, op_proto, num_slots, device, used_slots)
        op_fn = op.fn
        assert op_fn is not None
        op = replace(
            op,
            input_slots=tuple(dict.fromkeys(slot for slot in used_slots if slot < total_inputs)),
        )
        for slot in used_slots:
            last_use[slot] = op_idx
        traits = _inspect_op(op.op_name, op_fn)
        if not traits.deterministic:
            all_ops_deterministic = False
        written_slots: set[int] = set()
        if traits.mutates_all_inputs:
            written_slots.update(used_slots)
        else:
            for arg_idx, arg in enumerate(op.args):
                if arg_idx in traits.write_arg_indices:
                    _collect_compiled_arg_slots(arg, written_slots)
            for kw_name, kw_arg in op.kwargs:
                if kw_name in traits.write_kwarg_names:
                    _collect_compiled_arg_slots(kw_arg, written_slots)
        all_written_slots.update(written_slots)
        op_used_slots.append(tuple(used_slots))
        op_has_writes.append(bool(written_slots))
        produced = op.unpack_outputs if op.unpack_outputs > 0 else 1
        alias_children.extend([] for _ in range(produced))
        if (
            op.op_name in ("aten._unsafe_view", "aten._unsafe_view.default")
            and not written_slots
            and op.unpack_outputs == 0
            and (src_slot := _view_self_slot(op)) is not None
        ):
            # aten._unsafe_view omits alias_info in its schema, so link its alias edge explicitly.
            defined_at[op.output_start] = op_idx
            alias_children[src_slot].append(op.output_start)
            slot_origins.append(slot_origins[src_slot])
        elif not traits.may_alias:
            if written_slots:
                mutated_inputs.update(
                    i for s in written_slots for i in slot_origins[s] if i < total_inputs
                )
            for slot in range(op.output_start, op.output_start + produced):
                defined_at[slot] = op_idx
                slot_origins.append(frozenset({slot}))
        else:
            schemas = _compiled_candidate_schemas(op_fn, op.args, op.kwargs)
            conservative = (
                traits.mutates_all_inputs
                or op.op_name == "aten.set_"
                or op.op_name.startswith("aten.set_.")
                or not schemas
            )
            if conservative:
                if written_slots:
                    all_written_slots.update(used_slots)
                    mutated_inputs.update(
                        i for s in used_slots for i in slot_origins[s] if i < total_inputs
                    )
                    _merge_slot_origins(slot_origins, used_slots)
                out_origin = (
                    frozenset(o for s in used_slots for o in slot_origins[s])
                    if used_slots
                    else frozenset({op.output_start})
                )
                for slot in range(op.output_start, op.output_start + produced):
                    defined_at[slot] = op_idx
                    for src_slot in used_slots:
                        alias_children[src_slot].append(slot)
                    slot_origins.append(out_origin)
            else:
                schema_aliased = [
                    (schema, _schema_aliased_arg_slots(schema, op.args, op.kwargs))
                    for schema in schemas
                ]
                for _, aliased_args in schema_aliased:
                    for i, (sets_i, slots_i) in enumerate(aliased_args):
                        for sets_j, slots_j in aliased_args[i + 1 :]:
                            if "*" in sets_i or "*" in sets_j or (sets_i & sets_j):
                                _merge_slot_origins(slot_origins, slots_i | slots_j)
                if written_slots:
                    mutated_inputs.update(
                        i for s in written_slots for i in slot_origins[s] if i < total_inputs
                    )
                for out_idx in range(produced):
                    slot = op.output_start + out_idx
                    defined_at[slot] = op_idx
                    matched: set[int] = set()
                    for schema, aliased_args in schema_aliased:
                        ret: _SchemaReturn | None = None
                        if len(schema.returns) == 1:
                            ret = schema.returns[0]
                        elif out_idx < len(schema.returns):
                            ret = schema.returns[out_idx]
                        if ret is not None and ret.alias_info is not None:
                            for arg_sets, arg_slots in aliased_args:
                                if _return_aliases_sets(ret, arg_sets):
                                    for src_slot in arg_slots:
                                        alias_children[src_slot].append(slot)
                                        matched.update(slot_origins[src_slot])
                    slot_origins.append(frozenset(matched) if matched else frozenset({slot}))
        view_src = _pure_aliasing_view_source_slot(op, used_slots, bool(written_slots), traits)
        if view_src is not None and (root := static_view_sources.get(view_src)) is not None:
            for slot in range(op.output_start, op.output_start + produced):
                static_view_sources[slot] = root
        num_slots += produced
        ops.append(op)

    output_slots = tuple(int(s) for s in output_slot_protos)
    for out_idx, slot in enumerate(output_slots):
        if slot < 0 or slot >= num_slots:
            avail = f"0..{num_slots - 1}" if num_slots > 0 else "none"
            raise ValueError(
                f"output_slots[{out_idx}]={slot} out of range (available slots: {avail})"
            )
    slot_meta = _validate_slot_meta(slot_meta_protos, num_slots)
    compiled_ops = _attach_release_slots(ops, output_slots, defined_at, last_use)
    output_origins = tuple(slot_origins[slot] for slot in output_slots)
    input_alias_groups = tuple(
        dict.fromkeys(
            group
            for origins in slot_origins[:total_inputs]
            if len(group := frozenset(i for i in origins if i < total_inputs)) >= 2
        )
    )
    aliased_outputs = frozenset(
        idx for idx, origins in enumerate(output_origins) if any(o < total_inputs for o in origins)
    )
    output_input_aliases = tuple(
        frozenset(o for o in origins if o < total_inputs) for origins in output_origins
    )
    passthrough_inputs = tuple(dict.fromkeys(slot for slot in output_slots if slot < total_inputs))
    safe_reshape_ops = _safe_reshape_op_indices(
        compiled_ops, output_slots, total_inputs, slot_origins, alias_children, all_written_slots
    )
    fn = _CompiledFunction(
        name=name,
        num_inputs=num_inputs,
        num_slots=num_slots,
        ops=compiled_ops,
        output_slots=output_slots,
        bound_input_handles=bound_input_handles,
        slot_meta=slot_meta,
        deterministic=all_ops_deterministic and not mutated_inputs,
        mutates_input_slots=tuple(sorted(mutated_inputs)),
        aliased_output_indices=aliased_outputs,
        output_origins=output_origins,
        output_input_aliases=output_input_aliases,
        input_alias_groups=input_alias_groups,
        passthrough_input_slots=passthrough_inputs,
        safe_reshape_ops=safe_reshape_ops,
        device=device,
        compile_mode=compile_mode,
        has_while_loop=has_while_loop,
    )
    fn.host_bound_handles = _collect_host_bound_handles(fn)
    fn.fold_plan = _build_constant_fold_plan(
        fn, op_used_slots, op_has_writes, defined_at, alias_children, all_written_slots
    )
    return fn


_HOST_OFFLOAD_WEIGHT_ARGS: Mapping[str, tuple[tuple[int, str], ...]] = {
    "vxpu.host_embedding.default": ((0, "weight"),),
    "vxpu.host_bf16_indexed_matvec.default": ((1, "weight"),),
    "vxpu.host_fp4_indexed_matvec.default": ((1, "packed_weight"), (2, "scale")),
}

_VALID_BOUND_WEIGHT_TIERS: frozenset[int] = frozenset(
    {
        worker_pb2.BOUND_WEIGHT_TIER_UNSPECIFIED,
        worker_pb2.BOUND_WEIGHT_TIER_DEVICE,
        worker_pb2.BOUND_WEIGHT_TIER_HOST_RAM,
        worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP,
    }
)


def _has_host_offload_op(fn: _CompiledFunction) -> bool:
    """Reports whether fn or any nested while-loop subgraph executes a host-offload op."""
    for op in fn.ops:
        if op.op_name in _HOST_OFFLOAD_WEIGHT_ARGS:
            return True
        if (wl := op.while_loop) is not None and (_has_host_offload_op(wl.cond) or _has_host_offload_op(wl.body)):
            return True
    return False


def _collect_host_bound_handles(fn: _CompiledFunction) -> frozenset[int]:
    """Returns bound handles used exclusively as weights of host-offload ops across fn."""
    if not fn.bound_input_handles:
        return frozenset()
    used_host: set[int] = set()
    disqualified: set[int] = set()

    def scan(sub: _CompiledFunction, slot_to_handle: Mapping[int, int]) -> None:
        if not slot_to_handle:
            return
        disqualified.update(slot_to_handle[s] for s in sub.output_slots if s in slot_to_handle)
        for op in sub.ops:
            if (wl := op.while_loop) is not None:
                disqualified.update(slot_to_handle[s] for s in wl.carried_slots if s in slot_to_handle)
                inner = {len(wl.carried_slots) + j: slot_to_handle[inv] for j, inv in enumerate(wl.invariant_slots) if inv in slot_to_handle}
                scan(wl.cond, inner)
                scan(wl.body, inner)
                if (sp := wl.speculation) is not None:
                    if isinstance(sp.verify_body, _CompiledFunction):
                        v_base = 2 + len(sp.verify_carried_indices)
                        v_map = {
                            v_base + offset: slot_to_handle[wl.invariant_slots[i_idx]]
                            for offset, i_idx in enumerate(sp.verify_invariant_indices)
                            if wl.invariant_slots[i_idx] in slot_to_handle
                        }
                        scan(sp.verify_body, v_map)
                    if isinstance(sp.sample_guard, _CompiledFunction):
                        g_map = {j: slot_to_handle[inv] for j, inv in enumerate(wl.invariant_slots) if inv in slot_to_handle}
                        scan(sp.sample_guard, g_map)
                continue
            w_args: list[_CompiledArg] = []
            for w_pos, kw_name in _HOST_OFFLOAD_WEIGHT_ARGS.get(op.op_name, ()):
                w_arg = (
                    op.args[w_pos]
                    if len(op.args) > w_pos
                    else next((v for k, v in op.kwargs if k == kw_name), None)
                )
                if w_arg is not None:
                    w_args.append(w_arg)
            w_arg_ids = {id(a) for a in w_args}
            other: set[int] = set()
            for a in (*op.args, *(v for _, v in op.kwargs)):
                if id(a) not in w_arg_ids:
                    _collect_compiled_arg_slots(a, other)
            disqualified.update(slot_to_handle[s] for s in other if s in slot_to_handle)
            for w_arg in w_args:
                if w_arg.slot is not None and w_arg.slot in slot_to_handle and w_arg.slot not in other:
                    used_host.add(slot_to_handle[w_arg.slot])

    scan(fn, {fn.num_inputs + i: h for i, h in enumerate(fn.bound_input_handles)})
    return frozenset(used_host - disqualified)


def _validate_bound_input_tiers(
    bound_handles: Sequence[int], raw_tiers: Sequence[int]
) -> dict[int, int]:
    """Validates DefineFunctionRequest.bound_input_tiers and maps handles to explicit tiers."""
    if not raw_tiers:
        return {}
    if len(raw_tiers) != len(bound_handles):
        raise ValueError(
            f"bound_input_tiers length ({len(raw_tiers)}) must equal bound_input_handles length ({len(bound_handles)})"
        )
    tiers: dict[int, int] = {}
    for idx, (h, raw_tier) in enumerate(zip(bound_handles, raw_tiers, strict=True)):
        tier = int(raw_tier)
        if tier not in _VALID_BOUND_WEIGHT_TIERS:
            raise ValueError(f"bound_input_tiers[{idx}] has unknown BoundWeightTier {tier}")
        if tier == worker_pb2.BOUND_WEIGHT_TIER_UNSPECIFIED:
            continue
        prev = tiers.get(h)
        if prev is not None and prev != tier:
            raise ValueError(
                f"bound_input_tiers[{idx}] conflicts on handle {h} ({prev} vs {tier})"
            )
        tiers[h] = tier
    return tiers


def compile_function(
    request: worker_pb2.DefineFunctionRequest,
    device: torch.device,
    *,
    compiled_cache: _CompiledGraphCache | None = None,
    inductor_cache_dir: str = "",
    xla_cache_dir: str = "",
    torchtpu_cache_dir: str = "",
    define_aoti_dir: str = "",
    define_aoti_mode: DefineAOTIMode = "sync",
) -> _CompiledFunction:
    """Validates and compiles a DefineFunctionRequest into an executable op graph."""
    compile_mode = _normalize_compile_mode(request.compile_mode)
    bound_input_handles_list: list[int] = []
    for idx, raw_handle in enumerate(request.bound_input_handles):
        h = int(raw_handle)
        if h == 0:
            raise ValueError(f"bound_input_handles[{idx}] must be non-zero")
        bound_input_handles_list.append(h)
    bound_handle_tiers = _validate_bound_input_tiers(
        bound_input_handles_list, request.bound_input_tiers
    )
    fn = _compile_subgraph(
        name=request.name,
        num_inputs=int(request.num_inputs),
        op_protos=request.ops,
        output_slot_protos=request.output_slots,
        slot_meta_protos=request.slot_meta,
        device=device,
        compile_mode=compile_mode,
        bound_input_handles=tuple(bound_input_handles_list),
    )
    fn.bound_handle_tiers = bound_handle_tiers
    if bound_handle_tiers:
        fn.host_bound_handles = frozenset(
            h
            for h in fn.host_bound_handles
            if bound_handle_tiers.get(h) != worker_pb2.BOUND_WEIGHT_TIER_DEVICE
        )
    fn.provenance = _validate_provenance(request)
    if request.compile:
        fn.compile(
            compiled_cache,
            inductor_cache_dir=inductor_cache_dir,
            xla_cache_dir=xla_cache_dir,
            torchtpu_cache_dir=torchtpu_cache_dir,
            define_aoti_dir=define_aoti_dir,
            define_aoti_mode=define_aoti_mode,
        )
    return fn


def _compile_backend_for_device(device: torch.device) -> str:
    if device.type in ("cpu", "cuda"):
        return "inductor"
    if device.type == "tpu":
        return "tpu"
    if device.type == "xla":
        return "openxla"
    return ""


def _compiled_graph_cache_key(
    fn: _CompiledFunction,
    device: torch.device,
) -> tuple[str, str]:
    """Computes a canonical cache key for fn's op graph on device.

    The key covers the device, backend, effective Inductor prologue_fusion
    setting, input count, operator definitions, and output slots. It excludes
    session_id and function name so sessions running identical graphs share one
    compiled callable.
    """
    hasher = hashlib.sha256()

    def update_str(text: str) -> None:
        encoded = text.encode("utf-8")
        hasher.update(struct.pack("!Q", len(encoded)))
        hasher.update(encoded)

    def update_arg(arg: _CompiledArg) -> None:
        if arg.slot is not None:
            hasher.update(b"S")
            hasher.update(struct.pack("!Q", arg.slot))
            return
        if arg.items is not None:
            hasher.update(b"T" if arg.is_tuple else b"L")
            hasher.update(struct.pack("!Q", len(arg.items)))
            for item in arg.items:
                update_arg(item)
            return
        lit = arg.literal
        if lit is None:
            hasher.update(b"N")
        elif isinstance(lit, bool):
            hasher.update(b"B1" if lit else b"B0")
        elif isinstance(lit, int):
            hasher.update(b"I")
            update_str(str(lit))
        elif isinstance(lit, float):
            hasher.update(b"F")
            hasher.update(struct.pack("!d", lit))
        elif isinstance(lit, str):
            hasher.update(b"U")
            update_str(lit)
        elif isinstance(lit, torch.dtype):
            hasher.update(b"D")
            update_str(str(lit))
        elif isinstance(lit, torch.device):
            hasher.update(b"V")
            update_str(str(lit))
        elif isinstance(lit, torch.memory_format):
            hasher.update(b"M")
            update_str(str(lit))
        elif isinstance(lit, torch.layout):
            hasher.update(b"Y")
            update_str(str(lit))
        else:
            raise TypeError(f"unsupported literal argument type {type(lit).__name__}")

    def update_graph(graph_fn: _CompiledFunction) -> None:
        hasher.update(struct.pack("!QQ", graph_fn.total_inputs, len(graph_fn.ops)))
        for op in graph_fn.ops:
            if op.while_loop is not None:
                wl = op.while_loop
                hasher.update(b"W")
                hasher.update(
                    struct.pack(
                        "!QQQQQ",
                        len(wl.carried_slots),
                        len(wl.invariant_slots),
                        wl.max_iterations,
                        wl.fixed_iterations,
                        wl.lowering,
                    )
                )
                for slot in wl.carried_slots:
                    hasher.update(struct.pack("!Q", slot))
                for slot in wl.invariant_slots:
                    hasher.update(struct.pack("!Q", slot))
                update_graph(wl.cond)
                update_graph(wl.body)
                continue
            hasher.update(b"O")
            update_str(op.op_name)
            hasher.update(struct.pack("!QQ", op.unpack_outputs, len(op.args)))
            for arg in op.args:
                update_arg(arg)
            sorted_kwargs = sorted(op.kwargs, key=lambda kv: kv[0])
            hasher.update(struct.pack("!Q", len(sorted_kwargs)))
            for kw_name, kw_arg in sorted_kwargs:
                update_str(kw_name)
                update_arg(kw_arg)
        hasher.update(struct.pack("!Q", len(graph_fn.output_slots)))
        for slot in graph_fn.output_slots:
            hasher.update(struct.pack("!Q", slot))

    update_str(_compile_backend_for_device(device))
    prologue_fusion = _effective_inductor_prologue_fusion(
        device, _inductor_compile_options(device, fn.compile_mode)
    )
    if prologue_fusion is not None:
        hasher.update(b"P1" if prologue_fusion else b"P0")
    if _uses_inductor_cudagraphs(device, fn.compile_mode):
        hasher.update(b"CG1")
        hasher.update(struct.pack("!Q", fn.num_inputs))
        if fn.dynamic_input_slots:
            hasher.update(b"DY")
            sorted_dynamic = sorted(fn.dynamic_input_slots)
            hasher.update(struct.pack("!Q", len(sorted_dynamic)))
            for slot in sorted_dynamic:
                hasher.update(struct.pack("!Q", slot))
        if fn.static_input_slots:
            hasher.update(b"ST")
            sorted_static = sorted(fn.static_input_slots)
            hasher.update(struct.pack("!Q", len(sorted_static)))
            for slot in sorted_static:
                hasher.update(struct.pack("!Q", slot))
    update_graph(fn)
    return (str(device), hasher.hexdigest())


def _unpack_op_outputs(raw_out: object, expected: int) -> tuple[object, ...]:
    if not (_is_object_tuple(raw_out) or _is_object_list(raw_out)):
        raise ValueError(
            f"expected tuple or list of length {expected}, got {type(raw_out).__name__}"
        )
    if len(raw_out) != expected:
        raise ValueError(f"expected {expected} outputs, got {len(raw_out)}")
    return tuple(raw_out)


def _arg_to_fx(arg: _CompiledArg, nodes: Sequence[torch.fx.Node]) -> FxArgument:
    if arg.slot is not None:
        return nodes[arg.slot]
    if arg.items is not None:
        vals: list[FxArgument] = [_arg_to_fx(item, nodes) for item in arg.items]
        return tuple(vals) if arg.is_tuple else vals
    lit = arg.literal
    if lit is None or isinstance(
        lit,
        (bool, int, float, str, torch.dtype, torch.device, torch.memory_format, torch.layout),
    ):
        return lit
    raise TypeError(f"unsupported FX literal argument type {type(lit).__name__}")


_op_graph_seq = itertools.count()


def _release_compiled_code(
    code: types.CodeType,
    *,
    linecache_keys: Iterable[str] = (),
) -> None:
    """Clears TorchDynamo cache state for a compiled op-graph code object."""
    _dynamo_reset_code(code)
    if _dynamo_code_context.has_context(code):
        _dynamo_code_context.pop_context(code)
    for key in linecache_keys:
        if key:
            linecache.cache.pop(key, None)


class _OpGraphModule(torch.nn.Module):
    """Wraps a generated FX GraphModule in a plain nn.Module with a unique forward code object.

    Wrapping in a plain nn.Module ensures TorchDynamo traces forward even when
    invoked under another active compilation context. Giving each instance a
    distinct forward CodeType prevents distinct DefineFunction graphs from
    sharing TorchDynamo's per-code-object recompile_limit.
    """

    def __init__(self, graph_module: torch.fx.GraphModule) -> None:
        super().__init__()
        self.graph_module = graph_module

        def _forward(*args: torch.Tensor) -> object:
            return graph_module(*args)

        code = _forward.__code__.replace(co_name=f"_op_graph_forward_{next(_op_graph_seq)}")
        fn = types.FunctionType(
            code,
            _forward.__globals__,
            code.co_name,
            _forward.__defaults__,
            _forward.__closure__,
        )
        self.forward_code: types.CodeType = code
        keys: list[str] = []
        for mod in graph_module.modules():
            if isinstance(mod, torch.fx.GraphModule):
                mod_code: object = getattr(mod.forward, "__code__", None)
                if isinstance(mod_code, types.CodeType) and mod_code.co_filename:
                    keys.append(mod_code.co_filename)
        self.graph_linecache_keys: tuple[str, ...] = tuple(dict.fromkeys(keys))
        self.forward = fn


def _build_fx_bounded_cond_module(
    cond_fn: _CompiledFunction,
    max_iterations: int,
) -> torch.fx.GraphModule:
    """Builds a while_loop cond GraphModule that short-circuits at max_iterations."""
    cond_root = torch.nn.Module()
    # higher_order.cond forbids input-to-output aliasing in branch outputs, so
    # clone the scalar cond output when cond_fn can return an input or view.
    cond_root.add_module(
        "cond_true",
        _build_fx_graph_module(cond_fn, clone_output_indices=cond_fn.aliased_output_indices),
    )
    false_graph = torch.fx.Graph()
    false_inputs = [false_graph.placeholder(f"in_{i}") for i in range(cond_fn.total_inputs)]
    false_scalar = false_graph.call_function(
        torch.ops.aten.new_zeros.default,
        args=(false_inputs[0], []),
        kwargs={"dtype": torch.bool},
    )
    false_graph.output((false_scalar,))
    false_graph.lint()
    cond_root.add_module("cond_false", torch.fx.GraphModule(torch.nn.Module(), false_graph))

    graph = torch.fx.Graph()
    step_node = graph.placeholder("loop_step")
    in_nodes = tuple(graph.placeholder(f"in_{i}") for i in range(cond_fn.total_inputs))
    within_limit = graph.call_function(
        torch.ops.aten.lt.Scalar, args=(step_node, max_iterations)
    )
    branch_out = graph.call_function(
        torch.ops.higher_order.cond,
        args=(
            within_limit,
            graph.get_attr("cond_true"),
            graph.get_attr("cond_false"),
            in_nodes,
        ),
    )
    graph.output(graph.call_function(operator.getitem, args=(branch_out, 0)))
    graph.lint()
    return torch.fx.GraphModule(cond_root, graph)


def _scan_clone_output_indices(fn: _CompiledFunction) -> frozenset[int]:
    """Returns output indices in fn that may alias an input or an earlier output."""
    to_clone = set(fn.aliased_output_indices)
    seen_origins: set[int] = set()
    for idx, origins in enumerate(fn.output_origins):
        if seen_origins & origins:
            to_clone.add(idx)
        seen_origins.update(origins)
    return frozenset(to_clone)


def _emit_fx_while_loop(
    root: torch.nn.Module,
    graph: torch.fx.Graph,
    nodes: list[torch.fx.Node],
    wl: _CompiledWhileLoop,
    loop_seq: int,
) -> None:
    """Emits a higher_order.scan or higher_order.while_loop call and appends its outputs."""
    if wl.lowering == worker_pb2.WHILE_LOOP_LOWERING_SUBGRAPHS:
        raise RuntimeError(
            "WHILE_LOOP_LOWERING_SUBGRAPHS cannot be lowered into an outer FX graph"
        )
    carried_nodes = tuple(nodes[s] for s in wl.carried_slots)
    invariant_nodes = tuple(nodes[s] for s in wl.invariant_slots)
    if wl.lowering == worker_pb2.WHILE_LOOP_LOWERING_SCAN:
        combine_name = f"scan_body_{loop_seq}"
        root.add_module(
            combine_name,
            _build_fx_graph_module(
                wl.body,
                single_output=False,
                clone_output_indices=_scan_clone_output_indices(wl.body),
                scan_num_carried=len(wl.carried_slots),
            ),
        )
        combine_attr = graph.get_attr(combine_name)
        xs_node = graph.call_function(
            torch.ops.aten.new_zeros.default,
            args=(carried_nodes[0], [wl.fixed_iterations]),
            kwargs={"dtype": torch.int64},
        )
        scan_node = graph.call_function(
            torch.ops.higher_order.scan,
            args=(combine_attr, carried_nodes, (xs_node,), invariant_nodes),
        )
        for offset in range(len(wl.carried_slots)):
            nodes.append(graph.call_function(operator.getitem, args=(scan_node, offset)))
        return
    cond_name = f"while_cond_{loop_seq}"
    body_name = f"while_body_{loop_seq}"
    root.add_module(
        cond_name,
        _build_fx_bounded_cond_module(wl.cond, wl.max_iterations)
        if wl.max_iterations > 0
        else _build_fx_graph_module(wl.cond, single_output=True),
    )
    root.add_module(
        body_name,
        _build_fx_graph_module(
            wl.body, single_output=False, max_iterations=wl.max_iterations
        ),
    )
    cond_attr = graph.get_attr(cond_name)
    body_attr = graph.get_attr(body_name)
    out_offset = 0
    if wl.max_iterations > 0:
        step_init = graph.call_function(
            torch.ops.aten.new_zeros.default,
            args=(carried_nodes[0], []),
            kwargs={"dtype": torch.int64},
        )
        carried_nodes = (step_init, *carried_nodes)
        out_offset = 1
    loop_node = graph.call_function(
        torch.ops.higher_order.while_loop,
        args=(cond_attr, body_attr, carried_nodes, invariant_nodes),
    )
    for offset in range(len(wl.carried_slots)):
        nodes.append(graph.call_function(operator.getitem, args=(loop_node, out_offset + offset)))


class _CompilerDisable(Protocol):
    def __call__(self, fn: _T, *, reason: str = ...) -> _T: ...


def _host_embedding_eager_impl(
    weight: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int = -1,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> torch.Tensor:
    """Executes vxpu::host_embedding eagerly so TorchDynamo graph-breaks around it."""
    out: torch.Tensor = torch.ops.vxpu.host_embedding.default(
        weight, indices, padding_idx, scale_grad_by_freq, sparse
    )
    return out


def _host_bf16_indexed_matvec_eager_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Executes vxpu::host_bf16_indexed_matvec eagerly so TorchDynamo graph-breaks around it."""
    out: torch.Tensor = torch.ops.vxpu.host_bf16_indexed_matvec.default(x, weight, expert_indices)
    return out


def _host_fp4_indexed_matvec_eager_impl(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Executes vxpu::host_fp4_indexed_matvec eagerly so TorchDynamo graph-breaks around it."""
    out: torch.Tensor = torch.ops.vxpu.host_fp4_indexed_matvec.default(
        x, packed_weight, scale, expert_indices
    )
    return out


_disable_compiler: _CompilerDisable = getattr(torch.compiler, "disable")
_call_host_embedding_eager = _disable_compiler(
    _host_embedding_eager_impl,
    reason="vxpu::host_embedding runs eagerly on host CPU",
)
_call_host_bf16_indexed_matvec_eager = _disable_compiler(
    _host_bf16_indexed_matvec_eager_impl,
    reason="vxpu::host_bf16_indexed_matvec runs eagerly on host CPU",
)
_call_host_fp4_indexed_matvec_eager = _disable_compiler(
    _host_fp4_indexed_matvec_eager_impl,
    reason="vxpu::host_fp4_indexed_matvec runs eagerly on host CPU",
)
_HOST_OFFLOAD_EAGER_CALLERS: Mapping[str, Callable[..., object]] = {
    "vxpu.host_embedding.default": _call_host_embedding_eager,
    "vxpu.host_bf16_indexed_matvec.default": _call_host_bf16_indexed_matvec_eager,
    "vxpu.host_fp4_indexed_matvec.default": _call_host_fp4_indexed_matvec_eager,
}


def _build_fx_graph_module(
    fn: _CompiledFunction,
    *,
    single_output: bool = False,
    max_iterations: int = 0,
    clone_output_indices: frozenset[int] = frozenset(),
    scan_num_carried: int = 0,
) -> torch.fx.GraphModule:
    """Builds an FX GraphModule for fn, lowering while_loop ops to higher_order ops."""
    root = torch.nn.Module()
    reshape_fn = resolve_aten_op("aten.reshape.default") if fn.safe_reshape_ops else None
    graph = torch.fx.Graph()
    step_node = graph.placeholder("loop_step") if max_iterations > 0 else None
    if scan_num_carried > 0:
        # higher_order.scan passes (*carried, *xs_slices, *additional_inputs) to combine_fn.
        nodes: list[torch.fx.Node] = [
            graph.placeholder(f"in_{i}") for i in range(scan_num_carried)
        ]
        scan_x_node: torch.fx.Node | None = graph.placeholder("scan_x")
        nodes.extend(
            graph.placeholder(f"in_{i}") for i in range(scan_num_carried, fn.total_inputs)
        )
    else:
        scan_x_node = None
        nodes = [graph.placeholder(f"in_{i}") for i in range(fn.total_inputs)]
    loop_seq = 0
    for op_idx, op in enumerate(fn.ops):
        if op.while_loop is not None:
            _emit_fx_while_loop(root, graph, nodes, op.while_loop, loop_seq)
            loop_seq += 1
            continue
        op_fn = op.fn
        if op_fn is None:
            raise RuntimeError("compiled op missing callable")
        fx_args = tuple(_arg_to_fx(a, nodes) for a in op.args)
        if reshape_fn is not None and op_idx in fn.safe_reshape_ops:
            fx_fn = reshape_fn
            fx_kwargs = {
                ("shape" if k == "size" else k): _arg_to_fx(v, nodes) for k, v in op.kwargs
            }
        elif (host_fn := _HOST_OFFLOAD_EAGER_CALLERS.get(op.op_name)) is not None:
            fx_fn = host_fn
            fx_kwargs = {k: _arg_to_fx(v, nodes) for k, v in op.kwargs}
        elif op.op_name in _ATEN_TENSOR_OP_NAMES:
            fx_fn = torch.tensor
            fx_kwargs = {k: _arg_to_fx(v, nodes) for k, v in op.kwargs}
        else:
            fx_fn = op_fn
            fx_kwargs = {k: _arg_to_fx(v, nodes) for k, v in op.kwargs}
        node = graph.call_function(fx_fn, args=fx_args, kwargs=fx_kwargs)
        if op.unpack_outputs > 0:
            unpacked = graph.call_function(_unpack_op_outputs, args=(node, op.unpack_outputs))
            for offset in range(op.unpack_outputs):
                nodes.append(graph.call_function(operator.getitem, args=(unpacked, offset)))
        else:
            nodes.append(node)
    if single_output:
        out_node = nodes[fn.output_slots[0]]
        if 0 in clone_output_indices:
            out_node = graph.call_function(torch.ops.aten.clone.default, args=(out_node,))
        graph.output(out_node)
    else:
        out_nodes = tuple(
            graph.call_function(torch.ops.aten.clone.default, args=(nodes[slot],))
            if idx in clone_output_indices
            else nodes[slot]
            for idx, slot in enumerate(fn.output_slots)
        )
        if max_iterations > 0:
            assert step_node is not None
            next_step = graph.call_function(torch.ops.aten.add.Scalar, args=(step_node, 1))
            out_nodes = (next_step, *out_nodes)
        if scan_x_node is not None:
            dummy_y = graph.call_function(
                torch.ops.aten.new_zeros.default,
                args=(scan_x_node, []),
                kwargs={"dtype": torch.bool},
            )
            out_nodes = (*out_nodes, dummy_y)
        graph.output(out_nodes)
    graph.lint()
    return torch.fx.GraphModule(root, graph)


def _build_op_graph_module(fn: _CompiledFunction) -> _OpGraphModule:
    """Builds an nn.Module executing fn's validated operator graph."""
    return _OpGraphModule(_build_fx_graph_module(fn))


_inductor_cache_lock = threading.Lock()


def _resolve_inductor_cache_dir(package_dir: str, inductor_cache_dir: str) -> str:
    """Resolves the worker's persistent Inductor cache directory."""
    if inductor_cache_dir:
        return inductor_cache_dir
    if package_dir and not plan.env_text("TORCHINDUCTOR_CACHE_DIR", "")[0]:
        return os.path.join(package_dir, "inductor")
    return ""


_DefineAOTIState = Literal["missed", "pending", "built", "failed"]


def _resolve_define_aoti_config(package_dir: str) -> tuple[str, DefineAOTIMode, bool]:
    """Resolves (define_aoti_dir, mode, cuda_only) for DefineFunction AOTInductor caching."""
    raw, _src = plan.env_text("VXPU_WORKER_DEFINE_AOTI", "")
    mode: DefineAOTIMode = "auto"
    cuda_only = not raw
    if raw:
        v = raw.strip().lower()
        if v in plan.FALSE:
            mode = "off"
        elif v == "auto" or v in plan.TRUE:
            mode = "auto"
        elif v == "sync":
            mode = "sync"
        else:
            raise plan.ConfigError(
                f"VXPU_WORKER_DEFINE_AOTI={raw!r}: expected auto, sync, "
                f"{sorted(plan.TRUE)}, or {sorted(plan.FALSE)}"
            )
    if not package_dir or mode == "off":
        return "", "off", False
    return os.path.join(os.path.abspath(package_dir), "define_aoti"), mode, cuda_only


class _DefineAOTIOpSpec(NamedTuple):
    op_name: str
    args: tuple[_CompiledArg, ...]
    kwargs: tuple[tuple[str, _CompiledArg], ...]
    unpack_outputs: int


class _DefineAOTIGraphSpec(NamedTuple):
    name: str
    total_inputs: int
    ops: tuple[_DefineAOTIOpSpec, ...]
    output_slots: tuple[int, ...]
    safe_reshape_ops: frozenset[int]


class _DefineAOTIBuildJob(NamedTuple):
    package_key: str
    pt2_path: str
    device_str: str
    graph_spec: _DefineAOTIGraphSpec
    input_specs: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, str], ...]
    numerics: tuple[tuple[str, object], ...]
    remote_cache: modelstore.ArtifactCache | None = None


def _make_define_aoti_build_job(
    fn: _CompiledFunction,
    define_aoti_dir: str,
    package_key: str,
    tensors: Sequence[torch.Tensor],
    *,
    remote_cache: modelstore.ArtifactCache | None = None,
) -> _DefineAOTIBuildJob | None:
    """Snapshots fn's op graph and tensor metadata for an isolated background .pt2 build."""
    if fn.has_while_loop or fn.host_bound_handles or _has_host_offload_op(fn):
        return None
    import torch._inductor.config as inductor_config

    graph_spec = _DefineAOTIGraphSpec(
        fn.name,
        fn.total_inputs,
        tuple(_DefineAOTIOpSpec(op.op_name, op.args, op.kwargs, op.unpack_outputs) for op in fn.ops),
        fn.output_slots,
        fn.safe_reshape_ops,
    )
    input_specs = tuple((tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device)) for t in tensors)
    numerics = tuple(
        (name, getattr(inductor_config, name))
        for name in aoti.NUMERICS_CONFIG
        if hasattr(inductor_config, name)
    )
    return _DefineAOTIBuildJob(
        package_key,
        os.path.join(define_aoti_dir, f"{package_key}.pt2"),
        str(fn.device),
        graph_spec,
        input_specs,
        numerics,
        remote_cache,
    )


def _define_aoti_subprocess_entry(
    graph_spec: _DefineAOTIGraphSpec,
    device_str: str,
    input_specs: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, str], ...],
    numerics: tuple[tuple[str, object], ...],
    pt2_path: str,
    err_conn: Connection,
) -> None:
    """Exports and compiles one DefineFunction .pt2 package inside an isolated subprocess."""
    try:
        import torch._inductor.config as inductor_config
        from torch._subclasses.fake_tensor import FakeTensorMode

        from . import ops as _ops  # pyright: ignore[reportUnusedImport]

        ops = tuple(
            _CompiledOp(
                op_name=spec.op_name,
                fn=resolve_op(spec.op_name),
                args=spec.args,
                kwargs=spec.kwargs,
                output_start=0,
                unpack_outputs=spec.unpack_outputs,
            )
            for spec in graph_spec.ops
        )
        fn = _CompiledFunction(
            name=graph_spec.name,
            num_inputs=graph_spec.total_inputs,
            num_slots=graph_spec.total_inputs,
            ops=ops,
            output_slots=graph_spec.output_slots,
            safe_reshape_ops=graph_spec.safe_reshape_ops,
            device=torch.device(device_str),
        )
        os.makedirs(os.path.dirname(pt2_path), exist_ok=True)
        module = _build_op_graph_module(fn)
        try:
            with FakeTensorMode():
                example_inputs = tuple(
                    torch.empty_strided(shape, stride, dtype=dtype, device=torch.device(t_dev))
                    for shape, stride, dtype, t_dev in input_specs
                )
                with torch.no_grad():
                    ep = torch.export.export(module.graph_module, example_inputs, strict=False)
            for name, val in numerics:
                setattr(inductor_config, name, val)
            aoti.compile_package(ep, pt2_path)
        finally:
            for key in module.graph_linecache_keys:
                linecache.cache.pop(key, None)
        err_conn.send(None)
    except Exception as exc:
        try:
            err_conn.send(worker_stats.format_compile_exception(exc)[:4096])
        except Exception:
            pass
    finally:
        try:
            err_conn.close()
        except Exception:
            pass


def _run_define_aoti_build_subprocess(
    job: _DefineAOTIBuildJob,
    stop_event: threading.Event,
) -> str | None:
    """Compiles job.pt2_path in a spawned subprocess; returns an error string or None."""
    ctx = multiprocessing.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    # Non-daemonic so Inductor's internal compiler pool can spawn workers.
    proc = ctx.Process(
        target=_define_aoti_subprocess_entry,
        args=(job.graph_spec, job.device_str, job.input_specs, job.numerics, job.pt2_path, send_conn),
        daemon=False,
    )
    proc.start()
    send_conn.close()
    try:
        while proc.is_alive():
            if stop_event.is_set():
                return "cancelled"
            proc.join(timeout=0.05)
        if recv_conn.poll():
            raw: object = recv_conn.recv()
            if isinstance(raw, str) and raw:
                return raw
        if proc.exitcode != 0:
            return f"AOTInductor build subprocess exited with code {proc.exitcode}"
        if not os.path.isfile(job.pt2_path):
            return "AOTInductor build subprocess did not produce package file"
        return None
    finally:
        recv_conn.close()
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)


class _DefineAOTIBuilder:
    """Single-worker bounded background builder for DefineFunction .pt2 packages."""

    def __init__(self, *, max_pending: int = _MAX_PENDING_AOTI_BUILDS) -> None:
        self._max_pending: int = max(1, max_pending)
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._queue: deque[_DefineAOTIBuildJob] = deque()
        self._states: dict[str, _DefineAOTIState] = {}
        self._closed: bool = False
        self._worker: threading.Thread | None = None

    def state(self, package_key: str) -> _DefineAOTIState | None:
        with self._cond:
            return self._states.get(package_key)

    def mark(self, package_key: str, state: _DefineAOTIState) -> None:
        with self._cond:
            self._states[package_key] = state

    def enqueue(self, job: _DefineAOTIBuildJob) -> bool:
        """Queues job for deduplicated background compilation if capacity permits."""
        with self._cond:
            if (
                self._closed
                or self._states.get(job.package_key) in ("pending", "failed")
                or len(self._queue) >= self._max_pending
            ):
                return False
            self._states[job.package_key] = "pending"
            self._queue.append(job)
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._run_builds, name="vxpu-define-aoti-build", daemon=True
                )
                self._worker.start()
            self._cond.notify()
            return True

    def _run_builds(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return
                job = self._queue.popleft()
            err: str | None = None
            compiled_locally = False
            try:
                if not self._stop_event.is_set() and not os.path.isfile(job.pt2_path):
                    try:
                        err = _run_define_aoti_build_subprocess(job, self._stop_event)
                    except Exception as exc:
                        err = worker_stats.format_compile_exception(exc)
                    compiled_locally = err is None
                if self._stop_event.is_set():
                    aoti.clean_cache_strays(os.path.dirname(job.pt2_path))
                    return
                if err is not None:
                    _LOG.warning(
                        "DefineFunction background AOTInductor build failed; suppressing retries "
                        "function=%s device=%s key=%s error=%s",
                        job.graph_spec.name or "<unnamed>",
                        job.device_str,
                        job.package_key,
                        err,
                    )
                elif compiled_locally and job.remote_cache is not None:
                    job.remote_cache.enqueue_push(
                        job.package_key,
                        job.pt2_path,
                        remote_path=f"{job.package_key}.pt2",
                        annotations={
                            "vnd.gke-labs.vxpu.package.key": job.package_key,
                            "vnd.gke-labs.vxpu.package.format": _DEFINE_AOTI_FORMAT,
                        },
                    )
            finally:
                with self._cond:
                    if self._stop_event.is_set():
                        if self._states.get(job.package_key) == "pending":
                            self._states.pop(job.package_key, None)
                    elif err is not None:
                        self._states[job.package_key] = "failed"
                    elif compiled_locally:
                        self._states[job.package_key] = "built"
                    else:
                        self._states.pop(job.package_key, None)

    def close(self, timeout: float = 5.0) -> None:
        """Cancels pending and active builds and waits for the background worker to exit."""
        with self._cond:
            self._closed = True
            self._stop_event.set()
            while self._queue:
                job = self._queue.popleft()
                if self._states.get(job.package_key) == "pending":
                    self._states.pop(job.package_key, None)
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)


def _define_aoti_package_key(
    graph_digest: str,
    device: torch.device,
    tensors: Sequence[torch.Tensor],
    kernel_digest: str,
) -> str:
    """Computes a content-addressed .pt2 key from graph hash, inputs, kernels, and runtime."""
    import torch._inductor.config as inductor_config

    numerics: list[object] = [
        getattr(inductor_config, name, None) for name in aoti.NUMERICS_CONFIG
    ]
    payload: list[object] = [
        _DEFINE_AOTI_FORMAT,
        aoti.FORMAT,
        graph_digest,
        kernel_digest,
        torch.__version__,
        numerics,
        aoti.target_device(device),
        [[list(t.shape), list(t.stride()), str(t.dtype), t.device.type] for t in tensors],
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:32]


def _has_aliased_mutated_inputs(
    tensors: Sequence[torch.Tensor],
    mutated_slots: Sequence[int],
) -> bool:
    """Reports whether any mutated input slot shares storage with another input slot."""
    mutated_keys: dict[worker_memory.StorageKey, int] = {}
    for idx in mutated_slots:
        skey = worker_memory.storage_key(tensors[idx])
        if skey is not None:
            prev = mutated_keys.get(skey)
            if prev is not None and prev != idx:
                return True
            mutated_keys[skey] = idx
    if not mutated_keys:
        return False
    for idx, t in enumerate(tensors):
        skey = worker_memory.storage_key(t)
        if skey is not None:
            owner = mutated_keys.get(skey)
            if owner is not None and owner != idx:
                return True
    return False


def _clone_distinct_storage(t: torch.Tensor) -> torch.Tensor:
    """Copies t's backing storage into fresh storage and restores its exact strided view."""
    src = t.untyped_storage()
    dst = torch.UntypedStorage(src.nbytes(), device=t.device)
    dst.copy_(src)
    flat = torch.empty(0, dtype=t.dtype, device=t.device).set_(dst)
    return flat.as_strided(t.shape, t.stride(), t.storage_offset())


def _export_example_inputs(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Returns distinct detached example tensors for torch.export without mutating inputs."""
    seen: set[worker_memory.StorageKey] = set()
    examples: list[torch.Tensor] = []
    for t in tensors:
        detached = t.detach()
        skey = worker_memory.storage_key(detached)
        if skey is not None and skey in seen:
            # Duplicate storage would make torch.export alias distinct input slots permanently.
            examples.append(_clone_distinct_storage(detached))
        else:
            if skey is not None:
                seen.add(skey)
            examples.append(detached)
    return tuple(examples)


def _remove_cached_aoti_package(pt2_path: str) -> None:
    """Removes a corrupt .pt2 archive and its extracted .d directory so it can be rebuilt."""
    shutil.rmtree(pt2_path[: -len(".pt2")] + ".d", ignore_errors=True)
    try:
        os.unlink(pt2_path)
    except OSError:
        pass


def _try_load_define_aoti_package(
    fn: _CompiledFunction,
    define_aoti_dir: str,
    package_key: str,
    *,
    remote_cache: modelstore.ArtifactCache | None = None,
) -> tuple[CompiledPackageFunction | None, bool]:
    """Loads a cached DefineFunction .pt2 package from local disk or modelstore.

    Returns ``(pkg, corrupted)``. When the file is missing locally and remotely,
    returns ``(None, False)``. When a cached or pulled package is corrupt, logs
    a warning, removes the corrupt artifact, and returns ``(None, True)``.
    """
    pt2_name = f"{package_key}.pt2"
    pt2_path = os.path.join(define_aoti_dir, pt2_name)
    pulled_from_remote = False
    if not os.path.isfile(pt2_path) and remote_cache is not None:
        pulled_from_remote = remote_cache.pull(package_key, pt2_name, pt2_path)
    if not os.path.isfile(pt2_path):
        return None, False
    try:
        pkg = load_compiled_function(
            define_aoti_dir, package_key, fn.name or package_key, fn.device
        )
    except (
        ValueError,
        OSError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        _PackageDeviceError,
    ) as exc:
        _LOG.warning(
            "DefineFunction %s AOTInductor package is corrupt; rebuilding "
            "function=%s key=%s error=%s",
            "remote" if pulled_from_remote else "cached",
            fn.name or "<unnamed>",
            package_key,
            exc,
        )
        with _define_aoti_compile_lock:
            _remove_cached_aoti_package(pt2_path)
        return None, True
    if isinstance(pkg, _AOTIPackageFunction):
        pkg.output_input_aliases = fn.output_input_aliases
    return pkg, False


def _load_or_compile_define_aoti_package(
    fn: _CompiledFunction,
    define_aoti_dir: str,
    package_key: str,
    tensors: Sequence[torch.Tensor],
    *,
    remote_cache: modelstore.ArtifactCache | None = None,
) -> CompiledPackageFunction:
    """Loads a cached DefineFunction .pt2 package or exports and compiles it with AOTInductor."""
    pkg, _ = _try_load_define_aoti_package(
        fn, define_aoti_dir, package_key, remote_cache=remote_cache
    )
    if pkg is not None:
        return pkg
    pt2_name = f"{package_key}.pt2"
    pt2_path = os.path.join(define_aoti_dir, pt2_name)

    # Serialize compile_package process-wide because it patches global inductor_config metadata.
    compiled_locally = False
    with _define_aoti_compile_lock:
        if not os.path.isfile(pt2_path):
            os.makedirs(define_aoti_dir, exist_ok=True)
            module = _build_op_graph_module(fn)
            try:
                example_inputs = _export_example_inputs(tensors)
                with torch.no_grad():
                    ep = torch.export.export(module.graph_module, example_inputs, strict=False)
                aoti.compile_package(ep, pt2_path)
                compiled_locally = True
            finally:
                for key in module.graph_linecache_keys:
                    linecache.cache.pop(key, None)
    pkg = load_compiled_function(define_aoti_dir, package_key, fn.name or package_key, fn.device)
    if isinstance(pkg, _AOTIPackageFunction):
        pkg.output_input_aliases = fn.output_input_aliases
    if compiled_locally and remote_cache is not None:
        remote_cache.enqueue_push(
            package_key,
            pt2_path,
            remote_path=pt2_name,
            annotations={
                "vnd.gke-labs.vxpu.package.key": package_key,
                "vnd.gke-labs.vxpu.package.format": _DEFINE_AOTI_FORMAT,
            },
        )
    return pkg


def _configure_inductor_cache(inductor_cache_dir: str) -> None:
    """Enables Inductor's FX graph cache and points it at inductor_cache_dir when unset.

    Preserves explicit TORCHINDUCTOR_FX_GRAPH_CACHE and TORCHINDUCTOR_CACHE_DIR
    overrides, as well as any active keyed directory set by lower.key_cache_dir().
    Creates the resolved directory on demand and falls back to Inductor's default
    cache with a warning if the path is not writable.
    """
    with _inductor_cache_lock:
        import torch._inductor.config as inductor_config

        if not plan.env_text("TORCHINDUCTOR_FX_GRAPH_CACHE", "")[0]:
            inductor_config.fx_graph_cache = True
        if not inductor_cache_dir:
            return
        if plan.env_text("TORCHINDUCTOR_CACHE_DIR", "")[0]:
            return
        abs_dir = os.path.abspath(inductor_cache_dir)
        try:
            os.makedirs(abs_dir, exist_ok=True)
            if not os.path.isdir(abs_dir) or not os.access(abs_dir, os.W_OK):
                raise PermissionError(f"directory {abs_dir!r} is not writable")
        except OSError as exc:
            _LOG.warning(
                "Inductor persistent cache directory is not writable; using Inductor default cache "
                "path=%s error=%s",
                abs_dir,
                exc,
            )
            return
        plan.set_env_if_unset("TORCHINDUCTOR_CACHE_DIR", abs_dir)


def _inductor_compile_options(
    device: torch.device,
    compile_mode: str = _COMPILE_MODE_DEFAULT,
) -> dict[str, str | int | bool | Callable[..., object]] | None:
    """Returns per-compile Inductor config overrides for device and compile_mode, or None.

    On CUDA, enables prologue_fusion unless TORCHINDUCTOR_PROLOGUE_FUSION sets
    an explicit override, matching compiled serving segments. When compile_mode
    is "reduce-overhead" on CUDA, also enables Inductor CUDA graphs with
    user-visible generation cloning so retained TensorTable outputs survive
    subsequent calls. Leaves CPU compilation on Inductor's defaults.
    """
    if device.type != "cuda":
        return None
    options: dict[str, str | int | bool | Callable[..., object]] = {}
    if not plan.env_text("TORCHINDUCTOR_PROLOGUE_FUSION", "")[0]:
        options["prologue_fusion"] = True
    if compile_mode == _COMPILE_MODE_REDUCE_OVERHEAD:
        import torch._inductor.config as inductor_config

        options["triton.cudagraphs"] = True
        if hasattr(inductor_config.triton, "cudagraph_trees_generation_cloning"):
            options["triton.cudagraph_trees_generation_cloning"] = "user_visible"
    return options or None


def _effective_inductor_prologue_fusion(
    device: torch.device,
    options: Mapping[str, object] | None,
) -> bool | None:
    """Returns the effective Inductor prologue_fusion setting for device, or None."""
    if _compile_backend_for_device(device) != "inductor":
        return None
    if options is not None and "prologue_fusion" in options:
        return bool(options["prologue_fusion"])
    import torch._inductor.config as inductor_config

    return bool(inductor_config.prologue_fusion)


def _resolve_xla_cache_dir(package_dir: str, xla_cache_dir: str = "") -> str:
    """Resolves the worker's persistent XLA compilation cache directory."""
    if xla_cache_dir:
        return xla_cache_dir
    if package_dir and not plan.env_text("XLA_PERSISTENT_CACHE_PATH", "")[0]:
        return os.path.join(package_dir, "xla")
    return ""


def _configure_xla_cache(xla_cache_dir: str) -> None:
    """Initializes PyTorch/XLA's persistent compilation cache unless overridden by env."""
    if not xla_cache_dir:
        return
    if plan.env_text("XLA_PERSISTENT_CACHE_PATH", "")[0]:
        return
    xla_runtime.initialize_cache(xla_cache_dir)


def _resolve_torchtpu_cache_dir(package_dir: str, torchtpu_cache_dir: str = "") -> str:
    """Resolves the worker's persistent TorchTPU Tier-3 compilation cache directory."""
    return torchtpu_cache_dir or (os.path.join(package_dir, "torchtpu") if package_dir else "")


_backend_cache_dir_locks_guard = threading.Lock()
_backend_cache_dir_locks: dict[str, threading.Lock] = {}


def _backend_cache_dir_lock(active_dir: str) -> threading.Lock:
    key = os.path.realpath(active_dir)
    with _backend_cache_dir_locks_guard:
        lock = _backend_cache_dir_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _backend_cache_dir_locks[key] = lock
        return lock


def _snapshot_cache_dir(cache_dir: str) -> dict[str, tuple[int, int]]:
    """Snapshots regular cache files under cache_dir as relative path -> (size, mtime_ns)."""
    snapshot: dict[str, tuple[int, int]] = {}
    for root, dirs, files in os.walk(cache_dir):
        dirs[:] = [d for d in dirs if d != "locks"]
        for fname in files:
            if fname.endswith((".lock", ".tmp")) or ".tmp." in fname:
                continue
            full = os.path.join(root, fname)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                snapshot[os.path.relpath(full, cache_dir).replace(os.sep, "/")] = (st.st_size, st.st_mtime_ns)
    return snapshot


def _effective_backend_cache_dir(backend: str, configured_dir: str) -> str:
    """Returns the writable local cache directory active for backend, or empty string."""
    env_var = {"inductor": "TORCHINDUCTOR_CACHE_DIR", "openxla": "XLA_PERSISTENT_CACHE_PATH", "tpu": torchtpu_runtime.CACHE_ENV_VAR}.get(backend)
    if env_var is None:
        return ""
    if backend == "inductor":
        import torch._inductor.config as inductor_config

        raw_fx = (plan.env_text("TORCHINDUCTOR_FX_GRAPH_CACHE", "")[0] or "").strip().lower()
        if not inductor_config.fx_graph_cache or raw_fx in plan.FALSE:
            return ""
    cache_dir = plan.env_text(env_var, "")[0] or configured_dir
    if not cache_dir:
        return ""
    abs_dir = os.path.abspath(cache_dir)
    try:
        os.makedirs(abs_dir, exist_ok=True)
    except OSError:
        return ""
    return abs_dir if os.path.isdir(abs_dir) and os.access(abs_dir, os.W_OK) else ""


def _backend_cache_key(
    backend: str,
    device: torch.device,
    graph_digest: str,
    tensors: Sequence[torch.Tensor],
    *,
    compile_mode: str = _COMPILE_MODE_DEFAULT,
) -> tuple[str, str]:
    """Computes (tag, target_desc) for a persistent backend compilation cache bundle."""
    if backend == "openxla":
        target_desc = xla_runtime.target_identity()
    elif backend == "tpu":
        target_desc = torchtpu_runtime.target_identity()
    else:
        target_desc = aoti.target_device(device)
    payload: list[object] = [
        _BACKEND_CACHE_FORMAT,
        backend,
        target_desc,
        torch.__version__,
        graph_digest,
        [[list(t.shape), list(t.stride()), str(t.dtype), t.device.type] for t in tensors],
    ]
    if backend == "inductor":
        import torch._inductor.config as inductor_config

        from . import lower

        payload.extend([compile_mode, lower.kernel_digest(), [getattr(inductor_config, n, None) for n in aoti.NUMERICS_CONFIG]])
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:32]
    return f"{backend}-{digest}", target_desc


def _run_with_backend_cache_sync(
    remote_cache: modelstore.ArtifactCache | None,
    backend: str,
    configured_dir: str,
    device: torch.device,
    graph_digest: str,
    tensors: Sequence[torch.Tensor],
    compile_fn: Callable[[], _T],
    *,
    compile_mode: str = _COMPILE_MODE_DEFAULT,
) -> _T:
    """Pulls cached backend artifacts before cold compile and pushes new files asynchronously."""
    if remote_cache is None:
        return compile_fn()
    try:
        active_dir = _effective_backend_cache_dir(backend, configured_dir)
    except Exception as exc:
        _LOG.warning("backend cache dir resolution failed; continuing cold backend=%s error=%s", backend, exc)
        return compile_fn()
    if not active_dir:
        return compile_fn()
    with _backend_cache_dir_lock(active_dir):
        tag = ""
        target_desc = ""
        before: dict[str, tuple[int, int]] | None = None
        try:
            tag, target_desc = _backend_cache_key(backend, device, graph_digest, tensors, compile_mode=compile_mode)
            pulled = remote_cache.pull_bundle(tag, active_dir)
            before = None if pulled else _snapshot_cache_dir(active_dir)
        except Exception as exc:
            _LOG.warning("backend cache pre-compile sync failed; continuing cold backend=%s error=%s", backend, exc)
            tag = ""
            before = None
        result = compile_fn()
        if before is not None and tag:
            try:
                if backend in ("openxla", "tpu") or device.type in ("xla", "tpu"):
                    sync_device(device, wait=True)
                new_files = [rel for rel, meta in _snapshot_cache_dir(active_dir).items() if before.get(rel) != meta]
                if new_files:
                    remote_cache.enqueue_push_files(
                        tag,
                        active_dir,
                        new_files,
                        annotations={
                            "vnd.gke-labs.vxpu.cache.backend": backend,
                            "vnd.gke-labs.vxpu.cache.format": _BACKEND_CACHE_FORMAT,
                            "vnd.gke-labs.vxpu.cache.target": target_desc[:256],
                        },
                    )
            except Exception as exc:
                _LOG.warning("backend cache post-compile publish failed backend=%s tag=%s error=%s", backend, tag, exc)
        return result


def _compile_op_graph(
    fn: _CompiledFunction,
    device: torch.device,
    *,
    inductor_cache_dir: str = "",
    xla_cache_dir: str = "",
    torchtpu_cache_dir: str = "",
) -> _CompiledOpGraph | None:
    """Compiles a DefineFunction op graph for CPU/CUDA Inductor, TorchTPU, or OpenXLA.

    On CUDA, enables prologue_fusion via per-compile options unless
    TORCHINDUCTOR_PROLOGUE_FUSION overrides it, and enables Inductor CUDA graphs
    (triton.cudagraphs=True) when fn.compile_mode requests "reduce-overhead".
    Returns None on compilation failure so CallFunction falls back cleanly to
    eager execution.
    """
    if not fn.ops:
        return None
    backend_name = _compile_backend_for_device(device)
    if not backend_name:
        return None
    use_cudagraphs = _uses_inductor_cudagraphs(device, fn.compile_mode)
    module: _OpGraphModule | None = None
    try:
        module = _build_op_graph_module(fn)
        if backend_name == "openxla":
            _configure_xla_cache(xla_cache_dir)
            compiled: Callable[..., object] = xla_runtime.compile_module(module)
        elif backend_name == "tpu":
            torchtpu_runtime.initialize_cache(torchtpu_cache_dir)
            compiled = torchtpu_runtime.compile_module(module)
        else:
            _configure_inductor_cache(inductor_cache_dir)
            compile_options = _inductor_compile_options(device, fn.compile_mode)
            fullgraph = not _has_host_offload_op(fn)
            if compile_options is not None:
                compiled = torch.compile(
                    module, backend="inductor", fullgraph=fullgraph, options=compile_options
                )
            else:
                compiled = torch.compile(module, backend="inductor", fullgraph=fullgraph)
        forward_code: types.CodeType | None = None
        linecache_keys: tuple[str, ...] = ()
        if isinstance(compiled, _OptimizedModule):
            forward_code = module.forward_code
            linecache_keys = module.graph_linecache_keys
            weakref.finalize(
                compiled,
                _release_compiled_code,
                forward_code,
                linecache_keys=linecache_keys,
            )
        return _CompiledOpGraph(
            compiled=compiled,
            backend=backend_name,
            forward_code=forward_code,
            linecache_keys=linecache_keys,
            use_cudagraphs=use_cudagraphs,
        )
    except Exception as exc:
        if module is not None:
            _release_compiled_code(
                module.forward_code,
                linecache_keys=module.graph_linecache_keys,
            )
        fn.record_eager_fallback(backend_name, worker_stats.format_compile_exception(exc))
        _LOG.warning(
            "DefineFunction compilation failed; falling back to eager execution "
            "function=%s device=%s backend=%s error=%s",
            fn.name or "<unnamed>",
            device,
            backend_name,
            exc,
        )
        return None


def _slot_to_resident(slot_idx: int, entry: _SlotValue, role: str) -> worker_memory.ResidentTensor:
    if not isinstance(entry.value, torch.Tensor):
        raise TypeError(
            f"{role} slot {slot_idx} produced {type(entry.value).__name__}, expected torch.Tensor"
        )
    return worker_memory.ResidentTensor(
        tensor=entry.value,
        read_only=entry.read_only,
        shared_weight_ids=entry.shared_keys,
    )


def _validate_cond_output(
    cond_outputs: Sequence[worker_memory.ResidentTensor],
    op_idx: int,
) -> bool:
    if len(cond_outputs) != 1:
        raise ValueError(
            f"op[{op_idx}] (while_loop.cond): expected 1 output, got {len(cond_outputs)}"
        )
    cond_tensor = cond_outputs[0].tensor
    if cond_tensor.dtype != torch.bool or cond_tensor.ndim != 0:
        raise ValueError(
            f"op[{op_idx}] (while_loop.cond): expected 0-D bool scalar tensor, "
            f"got shape={list(cond_tensor.shape)} dtype={cond_tensor.dtype}"
        )
    return bool(cond_tensor.item())


@dataclass
class _BufferedCarrySlot:
    buf: torch.Tensor
    entry: worker_memory.ResidentTensor
    ptr: int
    layout: _DynamicLayout
    orig: worker_memory.ResidentTensor
    tracks_orig: bool = True


class _WhileLoopCarrySession:
    """Stabilizes mutated carried tensor addresses across CUDA-graphed WhileLoopOp steps."""

    def __init__(
        self,
        wl: _CompiledWhileLoop,
        carried: Sequence[worker_memory.ResidentTensor],
        invariants: Sequence[worker_memory.ResidentTensor],
    ) -> None:
        self._wl = wl
        self._carried = carried
        self._invariants = invariants
        self._acquired = bool(
            wl.static_carry_slots and wl.has_cudagraph_host_subgraph and wl.carry_buffers.try_acquire()
        )
        self._prepared = False
        self._slots: dict[int, _BufferedCarrySlot] = {}

    def prepare(self, cur: list[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
        if not self._acquired or self._prepared:
            return cur
        self._prepared = True
        counts: dict[tuple[torch.device, int], int] = {}
        for entry in itertools.chain(self._carried, self._invariants):
            if (skey := _nonempty_storage_key(entry.tensor)) is not None:
                counts[skey] = counts.get(skey, 0) + 1
        out = list(cur)
        with torch.no_grad():
            for k in self._wl.static_carry_slots:
                entry = out[k]
                t = entry.tensor
                skey = _nonempty_storage_key(t)
                if entry.read_only or entry.shared_weight_ids or skey is None or counts.get(skey, 0) > 1:
                    continue
                if (buf := self._wl.carry_buffers.get_or_alloc(k, t)) is None:
                    continue
                buf.copy_(t)
                buf_entry = worker_memory.ResidentTensor(tensor=buf)
                self._slots[k] = _BufferedCarrySlot(buf, buf_entry, buf.data_ptr(), _dynamic_layout(buf), entry)
                out[k] = buf_entry
        return out

    def sync_after_step(self, next_carried: list[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
        if not self._slots:
            return next_carried
        out = list(next_carried)
        with torch.no_grad():
            for k in list(self._slots):
                slot = self._slots[k]
                next_t, next_layout = out[k].tensor, _dynamic_layout(out[k].tensor)
                if next_layout == slot.layout and next_t.data_ptr() == slot.ptr:
                    out[k] = slot.entry
                    continue
                if slot.tracks_orig:
                    slot.orig.tensor.copy_(slot.buf)
                    slot.tracks_orig = False
                buf = slot.buf if next_layout == slot.layout else self._wl.carry_buffers.get_or_alloc(k, next_t)
                if buf is None:
                    del self._slots[k]
                    continue
                buf.copy_(next_t)
                if buf is not slot.buf:
                    slot.buf, slot.entry = buf, worker_memory.ResidentTensor(tensor=buf)
                    slot.ptr, slot.layout = buf.data_ptr(), _dynamic_layout(buf)
                out[k] = slot.entry
        return out

    def finalize(self, final_carried: list[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
        if not self._slots:
            return final_carried
        out = list(final_carried)
        with torch.no_grad():
            for k, slot in self._slots.items():
                t = out[k].tensor
                same_buf = _dynamic_layout(t) == slot.layout and t.data_ptr() == slot.ptr
                if slot.tracks_orig:
                    slot.orig.tensor.copy_(slot.buf)
                    if same_buf:
                        out[k] = slot.orig
                        continue
                if same_buf or (
                    (buf_skey := _nonempty_storage_key(slot.buf)) is not None
                    and _nonempty_storage_key(t) == buf_skey
                ):
                    out[k] = worker_memory.ResidentTensor(tensor=(slot.buf if same_buf else t).clone())
        return out

    def release(self) -> None:
        if self._acquired:
            self._acquired = False
            self._wl.carry_buffers.release()


def _run_while_loop_op(
    wl: _CompiledWhileLoop,
    op_idx: int,
    slots: Sequence[_SlotValue],
    compiled_flag: list[bool] | None,
    *,
    deferred_snapshots: _DeferredCudagraphSnapshots | None = None,
    speculation_depth: int | None = None,
    speculation_drafter: int | None = None,
    speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
) -> list[worker_memory.ResidentTensor]:
    carried = [
        _slot_to_resident(s, slots[s], f"op[{op_idx}] (while_loop) carried")
        for s in wl.carried_slots
    ]
    invariants = [
        _slot_to_resident(s, slots[s], f"op[{op_idx}] (while_loop) invariant")
        for s in wl.invariant_slots
    ]
    carry_session = _WhileLoopCarrySession(wl, carried, invariants)

    def _run_unspeculated() -> list[worker_memory.ResidentTensor]:
        cur_carried = list(carried)
        iterations = 0
        last_body_inputs: list[worker_memory.ResidentTensor] | None = None
        if wl.uses_fixed_host_loop:
            cur_carried = carry_session.prepare(cur_carried)
            for _ in range(wl.fixed_iterations):
                loop_inputs = [*cur_carried, *invariants]
                last_body_inputs = loop_inputs
                next_carried, body_cold = wl.body.execute_with_compile_info(
                    loop_inputs,
                    update_cudagraph_snapshot=False,
                    deferred_snapshots=deferred_snapshots,
                )
                if body_cold and compiled_flag is not None:
                    compiled_flag[0] = True
                cur_carried = carry_session.sync_after_step(next_carried)
        else:
            while True:
                if wl.max_iterations > 0 and iterations >= wl.max_iterations:
                    break
                loop_inputs = [*cur_carried, *invariants]
                cond_out, cond_cold = wl.cond.execute_with_compile_info(
                    loop_inputs,
                    update_cudagraph_snapshot=False,
                    deferred_snapshots=deferred_snapshots,
                )
                if cond_cold and compiled_flag is not None:
                    compiled_flag[0] = True
                if not _validate_cond_output(cond_out, op_idx):
                    break
                if iterations == 0:
                    cur_carried = carry_session.prepare(cur_carried)
                    loop_inputs = [*cur_carried, *invariants]
                last_body_inputs = loop_inputs
                next_carried, body_cold = wl.body.execute_with_compile_info(
                    loop_inputs,
                    update_cudagraph_snapshot=False,
                    deferred_snapshots=deferred_snapshots,
                )
                if body_cold and compiled_flag is not None:
                    compiled_flag[0] = True
                cur_carried = carry_session.sync_after_step(next_carried)
                iterations += 1
        if last_body_inputs is not None and deferred_snapshots is not None:
            snapshot = wl.body.snapshot_cudagraph_inputs(last_body_inputs)
            if snapshot is not None:
                deferred_snapshots[id(wl.body)] = (wl.body, snapshot)
        return cur_carried

    try:
        if wl.speculation is None:
            return carry_session.finalize(_run_unspeculated())
        prompt_tensor: torch.Tensor | None = None
        if wl.speculation.prompt_outer_slot is not None:
            ps = wl.speculation.prompt_outer_slot
            prompt_val = slots[ps].value
            if isinstance(prompt_val, torch.Tensor):
                prompt_tensor = prompt_val
        spec_plan = wl.speculation
        carried = carry_session.prepare(carried)
        final_carried, run_stats = speculative_loop.execute_speculative_while_loop(
            spec_plan,
            wl.body,
            carried,
            invariants,
            prompt_tensor,
            wl.max_iterations,
            speculation_depth,
            compiled_flag,
            deferred_snapshots,
            _run_unspeculated,
            requested_drafter=speculation_drafter,
        )
        if deferred_snapshots is not None:
            # Always register weakref snapshots for body and verify_body from
            # loop-invariant entries so Call 2 classifies persistent invariants
            # static even if Call 1 ran zero steps of one of the two subgraphs.
            if id(wl.body) not in deferred_snapshots:
                body_snap = wl.body.snapshot_cudagraph_inputs([*carried, *invariants])
                if body_snap is not None:
                    deferred_snapshots[id(wl.body)] = (wl.body, body_snap)
            if isinstance(spec_plan.verify_body, _CompiledFunction) and (
                id(spec_plan.verify_body) not in deferred_snapshots
            ):
                verify_sample = [
                    carried[0],
                    carried[0],
                    *(carried[c_idx] for c_idx in spec_plan.verify_carried_indices),
                    *(invariants[i_idx] for i_idx in spec_plan.verify_invariant_indices),
                ]
                verify_snap = spec_plan.verify_body.snapshot_cudagraph_inputs(verify_sample)
                if verify_snap is not None:
                    deferred_snapshots[id(spec_plan.verify_body)] = (
                        spec_plan.verify_body,
                        verify_snap,
                    )
        if speculation_stats is not None:
            speculation_stats.append(run_stats)
        return carry_session.finalize(final_carried)
    finally:
        carry_session.release()


def _run_function_ops_with_compile_info(
    fn: _CompiledFunction,
    slots: list[_SlotValue],
    before_op: Callable[[int], None] | None = None,
    after_ops: Callable[[], None] | None = None,
    *,
    update_cudagraph_snapshot: bool = True,
    deferred_snapshots: _DeferredCudagraphSnapshots | None = None,
    speculation_depth: int | None = None,
    speculation_drafter: int | None = None,
    speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
) -> tuple[list[worker_memory.ResidentTensor], bool]:
    compiled_flag = [False]
    own_deferred: _DeferredCudagraphSnapshots | None = (
        {} if deferred_snapshots is None and update_cudagraph_snapshot else None
    )
    active_deferred = own_deferred if own_deferred is not None else deferred_snapshots
    with torch.no_grad(), _cuda_device_context(fn.device):
        for op_idx, op in enumerate(fn.ops):
            if before_op is not None:
                before_op(op_idx)
            if op.while_loop is not None:
                final_carried = _run_while_loop_op(
                    op.while_loop,
                    op_idx,
                    slots,
                    compiled_flag,
                    deferred_snapshots=active_deferred,
                    speculation_depth=speculation_depth,
                    speculation_drafter=speculation_drafter,
                    speculation_stats=speculation_stats,
                )
                for offset, carried_entry in enumerate(final_carried):
                    slots[op.output_start + offset] = _SlotValue(
                        value=carried_entry.tensor,
                        read_only=carried_entry.read_only,
                        shared_keys=carried_entry.shared_weight_ids,
                    )
                for dead_slot in op.release_slots:
                    slots[dead_slot] = _EMPTY_SLOT
                continue
            op_fn = op.fn
            if op_fn is None:
                raise RuntimeError(f"op[{op_idx}]: missing op callable")
            ro_tensors: list[torch.Tensor] = []
            shared_sources: list[_SharedSource] = []
            args = [a.eval_with_ro(slots, ro_tensors, shared_sources) for a in op.args]
            kwargs = {
                k: v.eval_with_ro(slots, ro_tensors, shared_sources) for k, v in op.kwargs
            }
            try:
                return_aliasing = _reject_read_only_mutation(
                    op.op_name, op_fn, args, kwargs, ro_tensors
                )
            except _ReadOnlyTensorError as e:
                raise _ReadOnlyTensorError(f"op[{op_idx}] ({op.op_name}): {e}") from e
            try:
                raw_out = _call_op(fn.device, op.op_name, op_fn, args, kwargs)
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
                    item_may_alias = return_aliasing.for_item(offset)
                    slots[op.output_start + offset] = _SlotValue(
                        value=item,
                        read_only=_value_aliases_read_only(item, ro_tensors, item_may_alias),
                        shared_keys=_value_aliased_shared_ids(item, shared_sources, item_may_alias),
                    )
                item = None
            else:
                any_may_alias = return_aliasing.any_may_alias()
                slots[op.output_start] = _SlotValue(
                    value=raw_out,
                    read_only=_value_aliases_read_only(raw_out, ro_tensors, any_may_alias),
                    shared_keys=_value_aliased_shared_ids(raw_out, shared_sources, any_may_alias),
                )
            raw_out = None
            ro_tensors.clear()
            shared_sources.clear()

            for dead_slot in op.release_slots:
                slots[dead_slot] = _EMPTY_SLOT

    if after_ops is not None:
        after_ops()
    outputs: list[worker_memory.ResidentTensor] = []
    for out_idx, out_slot in enumerate(fn.output_slots):
        entry = slots[out_slot]
        if not isinstance(entry.value, torch.Tensor):
            raise TypeError(
                f"output[{out_idx}] (slot {out_slot}) produced {type(entry.value).__name__}, expected torch.Tensor"
            )
        outputs.append(
            worker_memory.ResidentTensor(
                tensor=entry.value,
                read_only=entry.read_only,
                shared_weight_ids=entry.shared_keys,
            )
        )
    if own_deferred:
        for sub_fn, snapshot in own_deferred.values():
            sub_fn.commit_cudagraph_snapshot_refs(snapshot)
    return outputs, compiled_flag[0]


def _run_function_ops(
    fn: _CompiledFunction,
    slots: list[_SlotValue],
    before_op: Callable[[int], None] | None = None,
    after_ops: Callable[[], None] | None = None,
) -> list[worker_memory.ResidentTensor]:
    return _run_function_ops_with_compile_info(fn, slots, before_op, after_ops)[0]


def _init_function_slots(
    fn: _CompiledFunction,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> list[_SlotValue]:
    if len(inputs) != fn.total_inputs:
        raise ValueError(
            f"function {fn.name or '<unnamed>'!r} expects {fn.total_inputs} inputs, got {len(inputs)}"
        )
    slots: list[_SlotValue] = [_EMPTY_SLOT] * fn.num_slots
    for idx, entry in enumerate(inputs):
        slots[idx] = _SlotValue(
            value=entry.tensor,
            read_only=entry.read_only,
            shared_keys=entry.shared_weight_ids,
        )
    return slots


def _execute_function_with_compile_info(
    fn: _CompiledFunction,
    inputs: Sequence[worker_memory.ResidentTensor],
    *,
    update_cudagraph_snapshot: bool = True,
    deferred_snapshots: _DeferredCudagraphSnapshots | None = None,
    speculation_depth: int | None = None,
    speculation_drafter: int | None = None,
    speculation_stats: list[worker_pb2.SpeculationRunStats] | None = None,
) -> tuple[list[worker_memory.ResidentTensor], bool]:
    return _run_function_ops_with_compile_info(
        fn,
        _init_function_slots(fn, inputs),
        update_cudagraph_snapshot=update_cudagraph_snapshot,
        deferred_snapshots=deferred_snapshots,
        speculation_depth=speculation_depth,
        speculation_drafter=speculation_drafter,
        speculation_stats=speculation_stats,
    )


def execute_function(
    fn: _CompiledFunction,
    inputs: Sequence[worker_memory.ResidentTensor],
) -> list[worker_memory.ResidentTensor]:
    """Executes a compiled op graph under torch.no_grad()."""
    return _run_function_ops(fn, _init_function_slots(fn, inputs))


def _classify_pt2_archive(pt2_path: str) -> Literal["aoti", "exported", "unknown"]:
    """Inspects zip entry names to classify a .pt2 archive without loading native code."""
    exported_files = ("models/model.json", "serialized_exported_program.json")
    has_exported = False
    with zipfile.ZipFile(pt2_path, "r") as zf:
        for entry in zf.namelist():
            norm = entry.replace("\\", "/")
            rel = norm.split("/", 1)[1] if "/" in norm else norm
            if rel.startswith("data/aotinductor/") or norm.startswith("data/aotinductor/"):
                return "aoti"
            if rel in exported_files or norm in exported_files:
                has_exported = True
    return "exported" if has_exported else "unknown"


def _node_origins(val: object, origins: Mapping[str, frozenset[int]]) -> frozenset[int]:
    return frozenset(
        i
        for leaf in pytree.tree_leaves(val)
        if isinstance(leaf, torch.fx.Node)
        for i in origins.get(leaf.name, frozenset())
    )


def _schema_output_origins(
    schema: _FunctionSchema,
    args: Sequence[object],
    kwargs: Mapping[str, object],
    origins: Mapping[str, frozenset[int]],
) -> tuple[frozenset[int], ...]:
    """Matches per-argument alias sets to each schema return's input origins."""
    aliased_args: list[tuple[set[str], frozenset[int]]] = []
    pos_params = [a for a in schema.arguments if not a.kwarg_only]
    for idx, val in enumerate(args):
        if idx < len(pos_params):
            ai = pos_params[idx].alias_info
            if ai is not None:
                arg_orig = _node_origins(val, origins)
                if arg_orig:
                    arg_sets: set[str] = set()
                    _add_alias_sets(ai, arg_sets)
                    aliased_args.append((arg_sets, arg_orig))
    by_name = {a.name: a for a in schema.arguments}
    for key, val in kwargs.items():
        param = by_name.get(key)
        ai = param.alias_info if param is not None else None
        if ai is not None:
            arg_orig = _node_origins(val, origins)
            if arg_orig:
                arg_sets = set()
                _add_alias_sets(ai, arg_sets)
                aliased_args.append((arg_sets, arg_orig))
    return tuple(
        frozenset(
            i
            for arg_sets, arg_orig in aliased_args
            if _return_aliases_sets(ret, arg_sets)
            for i in arg_orig
        )
        for ret in schema.returns
    )


def _output_input_aliases(ep: torch.export.ExportedProgram) -> tuple[frozenset[int], ...]:
    """Returns, for each tensor user output of ep, the flat user input indices it may alias."""
    sig = ep.graph_signature
    user_in_index: dict[str, int] = {}
    for spec in sig.input_specs:
        if spec.kind == InputKind.USER_INPUT and isinstance(spec.arg, TensorArgument):
            user_in_index[spec.arg.name] = len(user_in_index)

    origins: dict[str, frozenset[int]] = {}
    tuple_origins: dict[str, tuple[frozenset[int], ...]] = {}
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            idx = user_in_index.get(node.name)
            origins[node.name] = frozenset((idx,)) if idx is not None else frozenset()
            continue
        if node.op == "output":
            continue
        if node.op == "call_function":
            target = node.target
            if target is operator.getitem and node.args and isinstance(node.args[0], torch.fx.Node):
                src = node.args[0].name
                per_out = tuple_origins.get(src)
                item_idx = node.args[1] if len(node.args) > 1 else None
                if (
                    per_out is not None
                    and isinstance(item_idx, int)
                    and not isinstance(item_idx, bool)
                    and -len(per_out) <= item_idx < len(per_out)
                ):
                    origins[node.name] = per_out[item_idx]
                else:
                    origins[node.name] = origins.get(src, frozenset())
                continue
            if (
                _is_op_overload(target)
                and torch.Tag.maybe_aliasing_or_mutating not in target.tags
                and not str(target).startswith("aten.set_")
            ):
                per_ret = _schema_output_origins(
                    _get_op_schema(target), node.args, node.kwargs, origins
                )
                if len(per_ret) == 1:
                    origins[node.name] = per_ret[0]
                elif len(per_ret) > 1:
                    tuple_origins[node.name] = per_ret
                    origins[node.name] = frozenset().union(*per_ret)
                else:
                    origins[node.name] = frozenset()
                continue
        origins[node.name] = _node_origins((node.args, node.kwargs), origins)

    return tuple(
        origins.get(spec.arg.name, frozenset())
        for spec in sig.output_specs
        if spec.kind == OutputKind.USER_OUTPUT and isinstance(spec.arg, TensorArgument)
    )


def _validate_xla_exported_program(
    ep: torch.export.ExportedProgram,
    package_key: str,
    extra_files: Mapping[str, object],
) -> tuple[pytree.TreeSpec, pytree.TreeSpec, int, int, frozenset[int], tuple[frozenset[int], ...]]:
    """Validates an ExportedProgram signature and extracts mutation and aliasing metadata."""
    in_spec, out_spec = ep.call_spec.in_spec, ep.call_spec.out_spec
    if in_spec is None or out_spec is None:
        raise ValueError(f"compiled package {package_key!r} has invalid call_spec")
    sig = ep.graph_signature
    user_in = [s for s in sig.input_specs if s.kind == InputKind.USER_INPUT]
    if len(user_in) != in_spec.num_leaves or any(not isinstance(s.arg, TensorArgument) for s in user_in):
        raise ValueError(f"compiled package {package_key!r} has non-tensor user inputs")
    user_out = [s for s in sig.output_specs if s.kind == OutputKind.USER_OUTPUT]
    if len(user_out) != out_spec.num_leaves or any(not isinstance(s.arg, TensorArgument) for s in user_out):
        raise ValueError(f"compiled package {package_key!r} has non-tensor user outputs")
    for table in (ep.state_dict, ep.constants):
        for fqn, val in table.items():
            if isinstance(val, torch.Tensor) and val.is_meta:
                raise ValueError(f"compiled package {package_key!r} contains unmaterialized meta tensor {fqn!r}")

    num_inputs = in_spec.num_leaves
    mutated = frozenset(aoti.mutated_user_input_indices(ep))
    raw_meta = extra_files.get(aoti.MUTATED_INPUTS_METADATA_KEY)
    if raw_meta is not None:
        if isinstance(raw_meta, bytes):
            meta_str = raw_meta.decode("utf-8")
        elif isinstance(raw_meta, str):
            meta_str = raw_meta
        else:
            raise ValueError(f"invalid {aoti.MUTATED_INPUTS_METADATA_KEY} metadata type {type(raw_meta).__name__}")
        parsed = aoti.parse_mutated_inputs({aoti.MUTATED_INPUTS_METADATA_KEY: meta_str}, num_inputs)
        mutated = mutated | (parsed or frozenset())
    return in_spec, out_spec, num_inputs, out_spec.num_leaves, mutated, _output_input_aliases(ep)


def _compile_xla_exported_program(
    ep: torch.export.ExportedProgram,
    device: torch.device,
) -> Callable[..., object]:
    """Moves an ExportedProgram to XLA, lowers vxpu ops if present, and compiles with OpenXLA."""
    from . import lower

    ep = rehydrate.move_exported_program(ep, device)
    if device.type == "xla":
        embedded = [
            val
            for table in (ep.state_dict, ep.constants)
            for val in table.values()
            if isinstance(val, torch.Tensor)
        ]
        if embedded:
            xla_runtime.replicate_if_spmd(embedded)
    gm = ep.module()
    if any(n.op == "call_function" and str(n.target).startswith("vxpu.") for n in gm.graph.nodes):
        tpu_plan = plan.Plan(str(device), triton_available=False, apply_process_knobs=False)
        lower.lower(gm, tpu_plan, reset_sites=False, write_record=False)
    rehydrate.strip_asserts(gm)
    if device.type == "tpu":
        return torchtpu_runtime.compile_module(gm)
    return xla_runtime.compile_module(gm)


def _load_xla_compiled_function(
    pt2_path: str,
    package_key: str,
    name: str,
    device: torch.device,
    *,
    cache_dir: str = "",
    backend_cache: modelstore.ArtifactCache | None = None,
) -> _XLAPackageFunction:
    """Loads an exported .pt2 program and compiles it for an XLA or TorchTPU session."""
    _ensure_vxpu_ops_loaded()
    extra_files: dict[str, object] = {aoti.MUTATED_INPUTS_METADATA_KEY: None}
    ep = torch.export.load(pt2_path, extra_files=extra_files)
    in_spec, out_spec, num_inputs, num_outputs, mutated, output_aliases = _validate_xla_exported_program(
        ep, package_key, extra_files
    )
    return _XLAPackageFunction(
        name=name or package_key,
        num_inputs=num_inputs,
        num_outputs=num_outputs,
        mutated_inputs=mutated,
        in_spec=in_spec,
        _out_spec=out_spec,
        output_input_aliases=output_aliases,
        _compiled=_compile_xla_exported_program(ep, device),
        compile_backend=_compile_backend_for_device(device) or "openxla",
        cache_dir=cache_dir,
        cache_digest=package_key,
        device=device,
        backend_cache=backend_cache,
    )


def load_compiled_function(
    package_dir: str,
    package_key: str,
    name: str,
    device: torch.device,
    *,
    xla_cache_dir: str = "",
    torchtpu_cache_dir: str = "",
    backend_cache: modelstore.ArtifactCache | None = None,
) -> CompiledPackageFunction:
    """Loads a compiled .pt2 package from package_dir for a CPU, CUDA, XLA, or TPU session."""
    if not PACKAGE_KEY_RE.fullmatch(package_key):
        raise ValueError(f"invalid package_key {package_key!r}")
    if device.type not in ("cpu", "cuda", "xla", "tpu"):
        raise _PackageDeviceError(f"compiled packages are not supported on device {device}")
    pt2_path = os.path.join(os.path.abspath(package_dir), f"{package_key}.pt2")
    if not os.path.isfile(pt2_path):
        raise FileNotFoundError(f"compiled package {package_key!r} not found")
    try:
        kind = _classify_pt2_archive(pt2_path)
    except zipfile.BadZipFile as e:
        raise ValueError(f"invalid compiled package {package_key!r}: {e}") from e
    if device.type in ("xla", "tpu"):
        if kind == "aoti":
            raise _PackageDeviceError(
                f"compiled package {package_key!r} is an AOTInductor native package and cannot run on device {device}"
            )
        if kind != "exported":
            raise ValueError(f"invalid compiled package {package_key!r}: archive does not contain an exported program")
        if device.type == "tpu":
            resolved_cache_dir = _resolve_torchtpu_cache_dir(package_dir, torchtpu_cache_dir)
            torchtpu_runtime.initialize_cache(resolved_cache_dir)
        else:
            resolved_cache_dir = _resolve_xla_cache_dir(package_dir, xla_cache_dir)
            _configure_xla_cache(resolved_cache_dir)
        return _load_xla_compiled_function(
            pt2_path,
            package_key,
            name,
            device,
            cache_dir=resolved_cache_dir,
            backend_cache=backend_cache,
        )
    if kind == "exported":
        raise _PackageDeviceError(
            f"compiled package {package_key!r} is an exported program, not an AOTInductor package for device {device}"
        )
    if kind != "aoti":
        raise ValueError(f"invalid compiled package {package_key!r}: archive does not contain an AOTInductor package")
    extracted_dir, _ = aoti.extract(pt2_path)
    metadata = aoti.load_package_metadata(extracted_dir)
    device_key = metadata.get("AOTI_DEVICE_KEY", "")
    if device_key and device_key != device.type:
        raise _PackageDeviceError(
            f"compiled package {package_key!r} targets device {device_key!r}, session uses {device}"
        )
    device_index = device.index if device.type == "cuda" else -1
    loader = aoti.load_package_loader(extracted_dir, device_index=device_index)
    call_spec = loader.get_call_spec()
    if len(call_spec) < 2:
        raise RuntimeError(f"compiled package {package_key!r} has invalid call_spec")
    in_spec = pytree.treespec_loads(call_spec[0])
    out_spec = pytree.treespec_loads(call_spec[1])
    mutated_inputs = aoti.parse_mutated_inputs(metadata, in_spec.num_leaves)
    return _AOTIPackageFunction(
        name=name or package_key,
        num_inputs=in_spec.num_leaves,
        num_outputs=out_spec.num_leaves,
        mutated_inputs=mutated_inputs,
        _loader=loader,
        _out_spec=out_spec,
    )


def encode_result(
    value: object,
    session: _Session,
    *,
    enforce_budget: bool = True,
    created_handles: list[int] | None = None,
    ro_sources: Sequence[torch.Tensor] = (),
    shared_sources: Sequence[_SharedSource] = (),
    return_aliasing: _ReturnAliasing = _NO_RETURN_ALIASING,
    lineage_factory: Callable[[torch.Tensor, tuple[int, ...]], worker_memory.Lineage | None]
    | None = None,
    output_handles: Iterator[int] | None = None,
    _path: tuple[int, ...] = (),
) -> worker_pb2.OpResult:
    """Encodes a PyTorch operator output into a proto OpResult, storing any tensors."""
    if value is None:
        return worker_pb2.OpResult(none_val=True)
    if isinstance(value, torch.Tensor):
        may_alias = return_aliasing.for_item(0)
        is_ro = _aliases_read_only(value, ro_sources, may_alias)
        shared_ids = _aliased_shared_ids(value, shared_sources, may_alias)
        lineage = None if is_ro else (lineage_factory(value, _path) if lineage_factory is not None else None)
        assigned_handle = next(output_handles) if output_handles is not None else None
        meta = session.store_tensor(
            value,
            handle=assigned_handle,
            enforce_budget=enforce_budget,
            read_only=is_ro,
            lineage=lineage,
            shared_aliases=shared_ids,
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
                shared_sources=shared_sources,
                return_aliasing=_ReturnAliasing(single=return_aliasing.for_item(idx)),
                lineage_factory=lineage_factory,
                output_handles=output_handles,
                _path=(*_path, idx),
            )
            for idx, item in enumerate(value)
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
                shared_sources=shared_sources,
                return_aliasing=_ReturnAliasing(single=return_aliasing.for_item(idx)),
                lineage_factory=lineage_factory,
                output_handles=output_handles,
                _path=(*_path, idx),
            )
            for idx, item in enumerate(value)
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
    elif device.type == "mps" and _mps_is_available():
        torch.mps.empty_cache()
    elif device.type == "xla":
        xla_step_barrier(wait=False)


def _normalize_device_label(spec: str) -> str:
    """Normalizes a device specifier to canonical torch.device form without initializing PJRT."""
    trimmed = spec.strip().lower()
    if torchtpu_runtime.should_use_torch_tpu(trimmed):
        try:
            idx = torchtpu_runtime.parse_tpu_device_index(trimmed)
        except ValueError:
            return trimmed
        return f"tpu:{0 if idx is None else idx}"
    if xla_runtime.is_xla_device_name(trimmed):
        try:
            idx = xla_runtime.parse_xla_device_index(trimmed)
        except ValueError:
            return trimmed
        return f"xla:{0 if idx is None else idx}"
    if trimmed == "cuda":
        return "cuda:0"
    if trimmed == "mps":
        return "mps:0"
    return trimmed


_TP_RANK_METADATA_KEY: str = "x-vxpu-tp-rank"
_TP_WORLD_SIZE_METADATA_KEY: str = "x-vxpu-tp-world-size"


def _parse_tp_metadata(context: grpc.ServicerContext) -> tuple[int, int] | None:
    """Extracts and validates optional (rank, world_size) TP metadata from CreateSession."""
    get_metadata: Callable[[], Sequence[tuple[str, str | bytes]] | None] | None = getattr(
        context, "invocation_metadata", None
    )
    vals: dict[str, list[str | bytes]] = {_TP_RANK_METADATA_KEY: [], _TP_WORLD_SIZE_METADATA_KEY: []}
    for key, value in (get_metadata() if get_metadata is not None else None) or ():
        if (lower := key.lower()) in vals:
            vals[lower].append(value)
    if not vals[_TP_RANK_METADATA_KEY] and not vals[_TP_WORLD_SIZE_METADATA_KEY]:
        return None
    if len(vals[_TP_RANK_METADATA_KEY]) != 1 or len(vals[_TP_WORLD_SIZE_METADATA_KEY]) != 1:
        raise ValueError(
            f"metadata {_TP_RANK_METADATA_KEY!r} and {_TP_WORLD_SIZE_METADATA_KEY!r} "
            "must each be provided once together"
        )
    parsed: list[int] = []
    for key in (_TP_RANK_METADATA_KEY, _TP_WORLD_SIZE_METADATA_KEY):
        raw = vals[key][0]
        text = (raw.decode("utf-8") if isinstance(raw, bytes) else raw).strip()
        try:
            parsed.append(int(text))
        except ValueError as exc:
            raise ValueError(f"metadata {key!r} must be an integer, got {text!r}") from exc
    rank, world_size = parsed
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"invalid TP metadata rank={rank} for world_size={world_size}")
    return rank, world_size


class TensorWorkerServicer(worker_pb2_grpc.TensorWorkerServicer):
    """Serves session-scoped remote tensor storage, op execution, and functions over gRPC."""

    def __init__(
        self,
        default_device: str = "",
        keep_alive_s: int = 3600,
        swap_config: worker_memory.SwapConfig | None = None,
        blob_dir: str = "",
        package_dir: str = "",
        modelstore_url: str = "",
        max_compiled_functions: int = DEFAULT_MAX_COMPILED_FUNCTIONS,
        inductor_cache_dir: str = "",
        xla_cache_dir: str = "",
        torchtpu_cache_dir: str = "",
        tp_config: tp_runtime.TPConfig | None = None,
    ) -> None:
        if tp_config is not None:
            tp_runtime.configure(tp_config)
        self._default_device_spec: str = default_device
        self._default_device_resolved: torch.device | None = None
        self._keep_alive_s: int = keep_alive_s
        self._memory = worker_memory.TensorMemoryManager(swap_config)
        self._idle_spill_s: float = self._memory.config.idle_spill_s
        self._blob_dir: str = blob_dir
        self._package_dir: str = package_dir
        self._inductor_cache_dir: str = _resolve_inductor_cache_dir(
            package_dir, inductor_cache_dir
        )
        self._xla_cache_dir: str = _resolve_xla_cache_dir(package_dir, xla_cache_dir)
        self._torchtpu_cache_dir: str = _resolve_torchtpu_cache_dir(
            package_dir, torchtpu_cache_dir
        )
        define_aoti_dir, define_aoti_mode, define_aoti_cuda_only = _resolve_define_aoti_config(
            package_dir
        )
        self._define_aoti_dir: str = define_aoti_dir
        self._define_aoti_mode: DefineAOTIMode = define_aoti_mode
        self._define_aoti_cuda_only: bool = define_aoti_cuda_only
        if self._define_aoti_dir:
            aoti.clean_cache_strays(self._define_aoti_dir)
        self._modelstore_url: str = modelstore_url.strip().rstrip("/")
        self._define_aoti_cache: modelstore.ArtifactCache | None = (
            modelstore.ArtifactCache(self._modelstore_url, _DEFINE_AOTI_REPO)
            if self._define_aoti_dir and self._modelstore_url
            else None
        )
        self._define_aoti_builder: _DefineAOTIBuilder | None = (
            _DefineAOTIBuilder()
            if self._define_aoti_dir and self._define_aoti_mode == "auto"
            else None
        )
        self._backend_cache: modelstore.ArtifactCache | None = (
            modelstore.ArtifactCache(self._modelstore_url, _BACKEND_CACHE_REPO)
            if self._modelstore_url
            else None
        )
        self._compiled_graph_cache = _CompiledGraphCache(
            max_compiled_functions,
            inductor_cache_dir=self._inductor_cache_dir,
            xla_cache_dir=self._xla_cache_dir,
            torchtpu_cache_dir=self._torchtpu_cache_dir,
            define_aoti_cache=self._define_aoti_cache,
            define_aoti_builder=self._define_aoti_builder,
            backend_cache=self._backend_cache,
        )
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        self._last_rpc_activity: float = 0.0
        self._active_spmd: xla_runtime.SPMDMesh | None = None
        self._xla_mode: Literal["spmd", "non_spmd"] | None = None
        self._stop_event = threading.Event()
        if keep_alive_s > 0 or self._idle_spill_s > 0.0:
            threading.Thread(target=self._reap_idle, daemon=True).start()

    def _default_device_spec_locked(self) -> str:
        if self._default_device_resolved is not None:
            return str(self._default_device_resolved)
        if spec := self._default_device_spec.strip():
            return spec
        if torch.cuda.is_available():
            return "cuda"
        if _mps_is_available():
            return "mps"
        if torchtpu_runtime.is_torch_tpu_available() or xla_runtime.is_torch_xla_available():
            return "tpu"
        return "cpu"

    def _target_device_spec_locked(self, requested: str) -> str:
        """Resolves a session device spec, preserving the default index for bare types."""
        default_spec = self._default_device_spec_locked()
        if not requested:
            return default_spec
        req = requested.strip()
        if req and ":" not in req:
            default_type, sep, default_idx = default_spec.strip().partition(":")
            if sep and default_idx:
                if (
                    not torchtpu_runtime.should_use_torch_tpu(req)
                    and not torchtpu_runtime.should_use_torch_tpu(default_spec)
                ):
                    same_type = xla_runtime.normalize_device_type(req) == xla_runtime.normalize_device_type(
                        default_type
                    )
                else:
                    same_type = req.lower() == default_type.lower()
                if same_type:
                    return default_spec
        return requested

    def _resolve_default_device_locked(self) -> torch.device:
        if self._default_device_resolved is not None:
            return self._default_device_resolved
        if spec := self._default_device_spec.strip():
            if torchtpu_runtime.should_use_torch_tpu(spec):
                torchtpu_runtime.initialize_cache(self._torchtpu_cache_dir)
            elif xla_runtime.is_xla_device_name(spec):
                _configure_xla_cache(self._xla_cache_dir)
            dev = resolve_device(spec)
        elif torch.cuda.is_available():
            dev = resolve_device("cuda")
        elif _mps_is_available():
            dev = resolve_device("mps")
        elif torchtpu_runtime.is_torch_tpu_available():
            torchtpu_runtime.initialize_cache(self._torchtpu_cache_dir)
            tpu_dev = torchtpu_runtime.try_default_tpu_device()
            if tpu_dev is not None:
                dev = tpu_dev
            elif xla_runtime.is_torch_xla_available():
                _configure_xla_cache(self._xla_cache_dir)
                xla_dev = xla_runtime.try_default_xla_device()
                dev = xla_dev if xla_dev is not None else torch.device("cpu")
            else:
                dev = torch.device("cpu")
        elif xla_runtime.is_torch_xla_available():
            _configure_xla_cache(self._xla_cache_dir)
            xla_dev = xla_runtime.try_default_xla_device()
            dev = xla_dev if xla_dev is not None else torch.device("cpu")
        else:
            dev = torch.device("cpu")
        self._default_device_resolved = dev
        if dev.type == "xla" and self._xla_mode is None:
            self._xla_mode = "non_spmd"
        return dev

    @property
    def blob_dir(self) -> str:
        """Returns the local content-addressed blob directory configured on this worker."""
        return self._blob_dir

    @property
    def default_device(self) -> torch.device:
        """Returns the resolved default PyTorch device used for new sessions."""
        with self._lock:
            return self._resolve_default_device_locked()

    @property
    def default_device_label(self) -> str:
        """Returns the normalized default device label without initializing PJRT."""
        with self._lock:
            return _normalize_device_label(self._default_device_spec_locked())

    @property
    def memory(self) -> worker_memory.TensorMemoryManager:
        """Returns the worker-wide tiered tensor memory manager."""
        return self._memory

    def rpc_activity(self) -> tuple[float, bool]:
        """Returns (last_rpc_monotonic, any_active_rpc) across all sessions."""
        with self._lock:
            active = any(s.active_rpcs > 0 for s in self._sessions.values())
            return self._last_rpc_activity, active

    def spill_session(self, session_id: str, *, to_disk: bool = False) -> int:
        """Spills unpinned tensors belonging to an idle unmanaged session out of device memory."""
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None or session.managed:
            return 0
        with session.lock:
            if session.closed or session.managed:
                return 0
            session.flush_fast_table()
            session.invalidate_fast_table()
            return self._memory.spill_session(session_id, to_disk=to_disk)

    def close(self) -> None:
        """Stops the idle reaper and releases all live sessions, cached graphs, and spill files."""
        self._stop_event.set()
        if self._define_aoti_builder is not None:
            self._define_aoti_builder.close()
        if self._define_aoti_cache is not None:
            self._define_aoti_cache.close()
        if self._backend_cache is not None:
            self._backend_cache.close()
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        self._compiled_graph_cache.clear()
        freed_devices: dict[str, torch.device] = {}
        for session in sessions:
            with session.lock:
                session.closed = True
                freed_tensors = session.clear_tensors()
                freed_functions = session.clear_functions()
                if freed_tensors > 0 or freed_functions > 0:
                    freed_devices.setdefault(session.device.type, session.device)
                session.stats.clear()
        self._memory.close()
        tp_runtime.destroy()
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
                    if session.managed or session.active_rpcs != 0:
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
                    session.clear_functions()
                    session.stats.clear()
                _release_device_memory(session.device)
            for session in to_spill:
                with session.lock:
                    with self._lock:
                        still_idle = (
                            not session.closed
                            and not session.managed
                            and session.active_rpcs == 0
                            and time.monotonic() - session.last_used > self._idle_spill_s
                        )
                    if still_idle:
                        self._memory.spill_session(session.session_id)

    def _assert_session_open(self, session: _Session, *, request_id: int = 0) -> None:
        with self._lock:
            current = self._sessions.get(session.session_id)
            if current is not session or session.closed:
                raise _RPCError(
                    grpc.StatusCode.NOT_FOUND,
                    f"session {session.session_id!r} not found",
                    request_id=request_id,
                )

    @contextlib.contextmanager
    def _use_session_core(
        self,
        session_id: str,
        *,
        expected_session: _Session | None = None,
        lock_session: bool = False,
        request_id: int = 0,
    ) -> Generator[_Session]:
        if not session_id:
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                "session_id is required",
                request_id=request_id,
            )
        with self._lock:
            session = self._sessions.get(session_id)
            if (
                session is None
                or (expected_session is not None and session is not expected_session)
                or session.closed
            ):
                raise _RPCError(
                    grpc.StatusCode.NOT_FOUND,
                    f"session {session_id!r} not found",
                    request_id=request_id,
                )
            now = time.monotonic()
            session.active_rpcs += 1
            session.last_used = now
            self._last_rpc_activity = now
            engine_lock = session.engine_lock
        lock_cm = engine_lock if engine_lock is not None else contextlib.nullcontext()
        sess_cm = session.lock if lock_session else contextlib.nullcontext()
        try:
            with lock_cm, sess_cm:
                if lock_session and session.closed:
                    raise _RPCError(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                        request_id=request_id,
                    )
                yield session
        finally:
            with self._lock:
                session.active_rpcs -= 1
                now = time.monotonic()
                session.last_used = now
                self._last_rpc_activity = now

    @contextlib.contextmanager
    def _use_session(self, session_id: str, context: grpc.ServicerContext) -> Generator[_Session]:
        with _abort_on_rpc_error(context), self._use_session_core(session_id) as session:
            yield session

    @contextlib.contextmanager
    def _use_session_local(self, session_id: str) -> Generator[_Session]:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"session {session_id!r} not found")
            session.active_rpcs += 1
        try:
            yield session
        finally:
            with self._lock:
                session.active_rpcs -= 1
                session.touch()

    @contextlib.contextmanager
    def _locked_session_local(self, session_id: str) -> Generator[_Session]:
        with self._use_session_local(session_id) as session, session.lock:
            if session.closed:
                raise KeyError(f"session {session_id!r} not found")
            yield session

    def CreateSession(
        self,
        request: worker_pb2.CreateSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CreateSessionResponse:
        """Creates a new tensor session bound to the requested or default device."""
        try:
            tp_meta = _parse_tp_metadata(context)
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        spmd: xla_runtime.SPMDMesh | None = None
        with self._lock:
            target_spec = self._target_device_spec_locked(request.device)
            if request.HasField("mesh"):
                if torchtpu_runtime.should_use_torch_tpu(target_spec):
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "SPMD mesh sessions require PyTorch/XLA (device='xla') and are not supported on TorchTPU",
                    )
                try:
                    xla_runtime.validate_spmd_device(target_spec)
                    shape, axes, _ = xla_runtime.validate_mesh_spec(
                        list(request.mesh.shape),
                        list(request.mesh.axes),
                    )
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                if self._xla_mode == "non_spmd":
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "cannot open an XLA SPMD session after PJRT initialized in non-SPMD mode",
                    )
                for active in self._sessions.values():
                    if active.device.type != "xla" and active.spmd is None:
                        continue
                    if active.spmd is None:
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            "cannot activate or change SPMD mesh while a non-SPMD XLA session is active",
                        )
                    if (active.spmd.mesh_shape, active.spmd.mesh_axes) != (shape, axes):
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"SPMD mesh {list(shape)}/{list(axes)} conflicts with active "
                            f"session mesh {list(active.spmd.mesh_shape)}/{list(active.spmd.mesh_axes)}",
                        )
                    spmd = active.spmd
                if spmd is None:
                    if (
                        self._active_spmd is not None
                        and (self._active_spmd.mesh_shape, self._active_spmd.mesh_axes)
                        == (shape, axes)
                    ):
                        spmd = self._active_spmd
                    else:
                        def _mark_spmd() -> None:
                            self._xla_mode = "spmd"

                        _configure_xla_cache(self._xla_cache_dir)
                        try:
                            spmd = xla_runtime.activate_spmd_mesh(
                                shape, axes, on_spmd_enabled=_mark_spmd
                            )
                        except ValueError as e:
                            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                        except RuntimeError as e:
                            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
                        self._active_spmd = spmd
            elif torchtpu_runtime.should_use_torch_tpu(target_spec):
                try:
                    torchtpu_runtime.parse_tpu_device_index(target_spec)
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                torchtpu_runtime.initialize_cache(self._torchtpu_cache_dir)
            elif xla_runtime.is_xla_device_name(target_spec):
                try:
                    xla_runtime.parse_xla_device_index(target_spec)
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                if self._xla_mode == "spmd":
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "cannot open a non-SPMD XLA session after XLA SPMD mode is enabled",
                    )
                _configure_xla_cache(self._xla_cache_dir)
            try:
                if request.device:
                    device = resolve_device(target_spec)
                elif spmd is not None:
                    device = resolve_device(target_spec)
                    self._default_device_resolved = device
                else:
                    device = self._resolve_default_device_locked()
                device_props = _device_properties(device)
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except RuntimeError as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            if tp_meta is not None:
                try:
                    tp_runtime.configure_from_metadata(tp_meta[0], tp_meta[1])
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                except RuntimeError as e:
                    context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            if device.type == "xla" and spmd is None and self._xla_mode is None:
                self._xla_mode = "non_spmd"
            session_id = uuid.uuid4().hex
            session = _Session(session_id=session_id, device=device, memory=self._memory, spmd=spmd)
            self._sessions[session_id] = session
        resp_mesh = (
            worker_pb2.MeshSpec(shape=list(spmd.mesh_shape), axes=list(spmd.mesh_axes))
            if spmd is not None
            else None
        )
        return worker_pb2.CreateSessionResponse(
            session_id=session_id,
            device=str(device),
            mesh=resp_mesh,
            device_properties=device_props,
        )

    def CloseSession(
        self,
        request: worker_pb2.CloseSessionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CloseSessionResponse:
        """Closes a session, drops all live tensors and functions, and reclaims device memory."""
        if not request.session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            existing = self._sessions.get(request.session_id)
            if existing is None:
                return worker_pb2.CloseSessionResponse(freed_tensors=0, freed_functions=0)
            if existing.managed:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    f"session {request.session_id!r} is managed by the serving engine",
                )
            session = self._sessions.pop(request.session_id)
        with session.lock:
            session.closed = True
            freed_tensors = session.clear_tensors()
            freed_functions = session.clear_functions()
            session.stats.clear()
        _release_device_memory(session.device)
        return worker_pb2.CloseSessionResponse(
            freed_tensors=freed_tensors,
            freed_functions=freed_functions,
        )

    def _put_tensor_core(
        self,
        session: _Session,
        shape: Sequence[int],
        dtype: str,
        data: bytes,
        partition_spec: Sequence[str],
        *,
        handle: int | None = None,
    ) -> worker_pb2.TensorMeta | None:
        if handle is not None and handle < _SERVER_HANDLE_LIMIT:
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"client handle {handle} must be >= {_SERVER_HANDLE_LIMIT}",
            )
        if not dtype:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, "dtype is required")
        spec = list(partition_spec)
        if spec:
            if session.spmd is None:
                raise _RPCError(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "partition_spec requires an XLA SPMD session",
                )
            try:
                session.spmd.validate_partition_spec(spec, len(shape))
            except ValueError as e:
                raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, str(e)) from e
        try:
            _, _, nbytes = _validated_tensor_nbytes(data, list(shape), dtype)
        except ValueError as e:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, str(e)) from e
        with session.lock:
            if session.closed:
                raise _RPCError(
                    grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found"
                )
            if handle is not None:
                if handle in session.protected_handles:
                    raise _RPCError(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"client handle {handle} collides with a protected tensor handle",
                    )
                if session.has_handle(handle):
                    raise _RPCError(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"output handle {handle} already exists in session",
                    )
            try:
                with _rollback_handles(session) as created:
                    session.prepare_device_allocation(nbytes)
                    tensor = bytes_to_tensor(data, list(shape), dtype, session.device)
                    if spec:
                        assert session.spmd is not None
                        session.spmd.mark_sharding(tensor, spec)
                    if handle is None:
                        meta = session.store_tensor(tensor, enforce_budget=False)
                        created.append(int(meta.handle))
                    else:
                        session.store_tensor_no_meta(tensor, handle=handle, enforce_budget=False)
                        created.append(handle)
                        meta = None
                    del tensor
                    session.enforce_budgets()
                    return meta
            except ValueError as e:
                raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, str(e)) from e
            except (OSError, RuntimeError) as e:
                raise _RPCError(grpc.StatusCode.INTERNAL, str(e)) from e

    def _get_tensor_core(
        self,
        session: _Session,
        handle: int,
        *,
        free_handles: Sequence[int] = (),
        request_id: int = 0,
    ) -> tuple[worker_pb2.TensorMeta, bytes]:
        if free_handles:
            _check_not_protected(free_handles, session.protected_handles, "tensor")
        try:
            with session.pin_handles([handle]):
                entry: worker_memory.ResidentTensor | None = None
                try:
                    entry = session.get_tensor_entry(handle)
                    meta = worker_pb2.TensorMeta(
                        handle=handle,
                        shape=list(entry.tensor.shape),
                        dtype=dtype_to_name(entry.tensor.dtype),
                        stride=list(entry.tensor.stride()),
                        read_only=entry.read_only,
                    )
                    sync_device(session.device, wait=True)
                    data = tensor_to_bytes(entry.tensor)
                finally:
                    entry = None
            if free_handles:
                session.free_handles([int(h) for h in free_handles])
            return meta, data
        except KeyError as e:
            raise _RPCError(grpc.StatusCode.NOT_FOUND, str(e), request_id=request_id) from e
        except (OSError, RuntimeError) as e:
            raise _RPCError(grpc.StatusCode.INTERNAL, str(e), request_id=request_id) from e

    def _free_tensors_core(self, session: _Session, handles: Sequence[int]) -> int:
        _check_not_protected(handles, session.protected_handles, "tensor")
        try:
            return session.free_handles([int(h) for h in handles])
        except (OSError, RuntimeError) as e:
            raise _RPCError(grpc.StatusCode.INTERNAL, str(e)) from e

    def _sync_core(self, session: _Session, wait: bool, *, request_id: int = 0) -> None:
        session.flush_fast_table()
        try:
            sync_device(session.device, wait=wait)
            session.stats.drain(wait=False)
        except RuntimeError as e:
            raise _RPCError(grpc.StatusCode.INTERNAL, str(e), request_id=request_id) from e

    def PutTensor(
        self,
        request: worker_pb2.PutTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.PutTensorResponse:
        """Uploads a contiguous tensor into the session's device memory."""
        with self._use_session(request.session_id, context) as session, _abort_on_rpc_error(context):
            meta = self._put_tensor_core(
                session, request.shape, request.dtype, request.data, request.partition_spec
            )
            assert meta is not None
        return worker_pb2.PutTensorResponse(tensor=meta)

    def GetTensor(
        self,
        request: worker_pb2.GetTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetTensorResponse:
        """Downloads a tensor from the session to host memory as raw bytes."""
        with self._use_session(request.session_id, context) as session:
            prepared_prefix = (
                _prepare_batch_ops(
                    request.prefix_ops, session.device, context, label_prefix="prefix_op"
                )
                if request.prefix_ops
                else []
            )
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if prepared_prefix:
                    _run_prepared_ops(session, prepared_prefix, context, label_prefix="prefix_op")
                with _abort_on_rpc_error(context):
                    meta, data = self._get_tensor_core(
                        session, int(request.handle), free_handles=request.free_handles
                    )
        return worker_pb2.GetTensorResponse(tensor=meta, data=data)

    def RunOp(
        self,
        request: worker_pb2.RunOpRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.RunOpResponse:
        """Executes a torch.ops.aten or torch.ops.vxpu operator on session tensors under torch.no_grad()."""
        with self._use_session(request.session_id, context) as session:
            try:
                op = _prepare_op(
                    request.op, request.args, request.kwargs, request.free_handles, (), session.device
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except RuntimeError as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            with session.lock:
                if session.closed:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                    )
                encoded = _run_prepared_op(session, op, context)
        return worker_pb2.RunOpResponse(result=encoded)

    def RunOps(
        self,
        request: worker_pb2.RunOpsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.RunOpsResponse:
        """Executes an ordered batch of aten or vxpu operators under torch.no_grad() in one RPC."""
        with self._use_session(request.session_id, context) as session:
            prepared = _prepare_batch_ops(request.ops, session.device, context)
            with session.lock:
                if session.closed:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                    )
                with _abort_on_rpc_error(context):
                    if request.free_handles:
                        _check_not_protected(
                            request.free_handles, session.protected_handles, "tensor"
                        )
                    results = _run_prepared_ops(session, prepared, context)
                    if request.free_handles:
                        self._free_tensors_core(session, request.free_handles)
        return worker_pb2.RunOpsResponse(results=results)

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
                with _abort_on_rpc_error(context):
                    freed = self._free_tensors_core(session, request.handles)
        return worker_pb2.FreeTensorsResponse(freed_count=freed)

    def Sync(
        self,
        request: worker_pb2.SyncRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SyncResponse:
        """Flushes queued asynchronous work for the session, optionally waiting for completion."""
        wait = request.wait if request.HasField("wait") else True
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                with _abort_on_rpc_error(context):
                    self._sync_core(session, wait)
        return worker_pb2.SyncResponse()

    def DefineFunction(
        self,
        request: worker_pb2.DefineFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.DefineFunctionResponse:
        """Validates and registers an op-graph function in the session."""
        with self._use_session(request.session_id, context) as session:
            define_aoti_dir = (
                ""
                if session.device.type == "mps"
                or (self._define_aoti_cuda_only and session.device.type != "cuda")
                else self._define_aoti_dir
            )
            define_aoti_mode: DefineAOTIMode = (
                self._define_aoti_mode if define_aoti_dir else "off"
            )
            try:
                fn = compile_function(
                    request,
                    session.device,
                    compiled_cache=self._compiled_graph_cache,
                    inductor_cache_dir=self._inductor_cache_dir,
                    xla_cache_dir=self._xla_cache_dir,
                    torchtpu_cache_dir=self._torchtpu_cache_dir,
                    define_aoti_dir=define_aoti_dir,
                    define_aoti_mode=define_aoti_mode,
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except RuntimeError as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            with session.lock:
                if session.closed:
                    fn.close()
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if fn.bound_input_handles:
                    session.flush_fast_table()
                    missing = session.memory.missing_handle(
                        session.session_id, fn.bound_input_handles
                    )
                    if missing is not None:
                        fn.close()
                        context.abort(
                            grpc.StatusCode.NOT_FOUND,
                            f"bound tensor handle {missing} not found in session {session.session_id!r}",
                        )
                    if fn.host_bound_handles:
                        session.invalidate_fast_table()
                        for h in fn.host_bound_handles:
                            tier = fn.bound_handle_tiers.get(
                                h, worker_pb2.BOUND_WEIGHT_TIER_UNSPECIFIED
                            )
                            use_mmap: bool | None = (
                                True
                                if tier == worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP
                                else (
                                    False
                                    if tier == worker_pb2.BOUND_WEIGHT_TIER_HOST_RAM
                                    else None
                                )
                            )
                            session.memory.offload_to_host(
                                session.session_id, h, use_mmap=use_mmap
                            )
                    fold_plan = fn.fold_plan
                    cached_handles = (
                        tuple(fn.bound_input_handles[s - fn.num_inputs] for s in fold_plan.kept_bound_slots)
                        if fold_plan is not None else fn.bound_input_handles
                    )
                    watched: frozenset[int] = (
                        fold_plan.source_bound_handles | (frozenset(fn.bound_input_handles) - fold_plan.kept_bound_handles)
                        if fold_plan is not None else frozenset()
                    )
                    fn.attach_bound_cache(
                        session.memory.register_bound_cache(
                            session.session_id,
                            cached_handles,
                            watched_handles=watched,
                            on_invalidate=fold_plan.clear_cache if fold_plan is not None else None,
                            host_handles=fn.host_bound_handles,
                        ),
                        session.memory.unregister_bound_cache,
                    )
                handle = session.store_function(fn)
        return worker_pb2.DefineFunctionResponse(
            handle=handle,
            name=fn.name,
            num_inputs=fn.num_inputs,
            num_outputs=len(fn.output_slots),
        )

    def LoadCompiledFunction(
        self,
        request: worker_pb2.LoadCompiledFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.LoadCompiledFunctionResponse:
        """Loads a compiled .pt2 graph package as a callable session function."""
        with self._use_session(request.session_id, context) as session:
            if not self._package_dir:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "worker has no package directory configured (--package-dir or VXPU_AOTI_CACHE_DIR)",
                )
            try:
                fn = load_compiled_function(
                    self._package_dir,
                    request.package_key.strip(),
                    request.name,
                    session.device,
                    xla_cache_dir=self._xla_cache_dir,
                    torchtpu_cache_dir=self._torchtpu_cache_dir,
                    backend_cache=self._backend_cache,
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except FileNotFoundError as e:
                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
            except _PackageDeviceError as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            except (OSError, RuntimeError) as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))
            with session.lock:
                if session.closed:
                    fn.close()
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                    )
                handle = session.store_function(fn)
        return worker_pb2.LoadCompiledFunctionResponse(
            handle=handle,
            name=fn.name,
            num_inputs=fn.num_inputs,
            num_outputs=fn.num_outputs,
        )

    def _call_function_core(
        self,
        session: _Session,
        function_handle: int,
        input_handles_raw: Sequence[int],
        free_handles: Sequence[int],
        *,
        output_handles: Sequence[int] = (),
        build_meta: bool = True,
        speculation_depth: int | None = None,
        speculation_drafter: int | None = None,
    ) -> tuple[list[worker_pb2.TensorMeta], worker_pb2.SpeculationRunStats | None]:
        if (
            speculation_drafter is not None
            and speculation_drafter not in speculative_loop.VALID_SPECULATION_DRAFTERS
        ):
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"unsupported speculation_drafter value {speculation_drafter}",
            )
        fn = session.functions.get(function_handle)
        if fn is None:
            raise _RPCError(
                grpc.StatusCode.NOT_FOUND,
                f"function handle {function_handle} not found in session {session.session_id!r}",
            )
        label = fn.name or f"handle={function_handle}"
        if len(input_handles_raw) != fn.num_inputs:
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"function {label} expects {fn.num_inputs} inputs, got {len(input_handles_raw)}",
            )
        if not build_meta:
            if len(output_handles) != fn.num_outputs:
                raise _RPCError(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"function {label} expects {fn.num_outputs} output_handles, got {len(output_handles)}",
                )
            for h in output_handles:
                if h in session.protected_handles:
                    raise _RPCError(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"output handle {h} collides with a protected tensor handle",
                    )
                if session.has_handle(h):
                    raise _RPCError(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"output handle {h} already exists in session",
                    )
        if free_handles:
            _check_not_protected(free_handles, session.protected_handles, "tensor")
        dynamic_handles = [int(h) for h in input_handles_raw]
        bound_handles = fn.bound_input_handles
        all_input_handles = (
            [*dynamic_handles, *bound_handles] if bound_handles else dynamic_handles
        )
        free_overlap = False
        if free_handles:
            dynamic_set = set(dynamic_handles)
            bound_set = fn.bound_handle_set
            free_overlap = any(
                int(h) in dynamic_set or int(h) in bound_set for h in free_handles
            )
        can_record = fn.deterministic and session.can_rematerialize() and not free_overlap
        try:
            bound_entries: tuple[worker_memory.ResidentTensor, ...] = ()
            prefetch_handles = all_input_handles
            if (bound_cache := fn.bound_cache) is not None and session.can_use_fast_exec():
                session.flush_fast_table()
                cached_bound = session.memory.resolve_bound_cache(bound_cache)
                if cached_bound is not None:
                    bound_entries = cached_bound
                if cached_bound is not None and not (
                    isinstance(fn, _CompiledFunction) and fn.fold_plan is not None and fn.fold_plan.cached_folded is None
                ):
                    mutated_bound = [
                        all_input_handles[s]
                        for s in fn.mutates_input_slots
                        if s >= fn.num_inputs
                    ]
                    prefetch_handles = (
                        [*dynamic_handles, *mutated_bound] if mutated_bound else dynamic_handles
                    )
            spec_stats_list: list[worker_pb2.SpeculationRunStats] = []
            host_handles: frozenset[int] = (
                fn.host_bound_handles if isinstance(fn, _CompiledFunction) else frozenset()
            )
            with _rollback_handles(session) as created:
                with session.call_prefetcher(
                    prefetch_handles, host_handles=host_handles
                ) as prefetcher:
                    outputs, timer, ran_cold = _execute_call_function(
                        session,
                        fn,
                        label,
                        all_input_handles,
                        free_handles,
                        prefetcher,
                        can_record,
                        created,
                        output_handles=output_handles,
                        build_meta=build_meta,
                        bound_entries=bound_entries,
                        speculation_depth=speculation_depth,
                        speculation_drafter=speculation_drafter,
                        speculation_stats=spec_stats_list,
                    )
                session.stats.set_compile_outcome(function_handle, fn.compile_outcome)
                session.stats.commit_call(function_handle, fn.name, timer, compiled=ran_cold)
                merged_spec: worker_pb2.SpeculationRunStats | None = None
                if spec_stats_list:
                    merged_spec = worker_pb2.SpeculationRunStats()
                    for part in spec_stats_list:
                        speculative_loop.merge_speculation_stats(merged_spec, part)
                    session.stats.record_speculation(function_handle, fn.name, merged_spec)
        except KeyError as e:
            raise _RPCError(grpc.StatusCode.NOT_FOUND, str(e)) from e
        except _ReadOnlyTensorError as e:
            raise _RPCError(grpc.StatusCode.FAILED_PRECONDITION, f"function {label}: {e}") from e
        except (TypeError, ValueError, IndexError) as e:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, f"function {label}: {e}") from e
        except (OSError, RuntimeError) as e:
            raise _RPCError(grpc.StatusCode.INTERNAL, f"function {label}: {e}") from e
        return outputs, merged_spec

    def CallFunction(
        self,
        request: worker_pb2.CallFunctionRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.CallFunctionResponse:
        """Executes a defined, compiled, or serving step function on session tensor handles in one RPC."""
        with self._use_session(request.session_id, context) as session:
            prepared_prefix = (
                _prepare_batch_ops(
                    request.prefix_ops, session.device, context, label_prefix="prefix_op"
                )
                if request.prefix_ops
                else []
            )
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if prepared_prefix:
                    _run_prepared_ops(session, prepared_prefix, context, label_prefix="prefix_op")
                spec_depth = (
                    int(request.speculation_depth)
                    if request.HasField("speculation_depth")
                    else None
                )
                spec_drafter = (
                    int(request.speculation_drafter)
                    if request.HasField("speculation_drafter")
                    else None
                )
                with _abort_on_rpc_error(context):
                    outputs, spec_stats = self._call_function_core(
                        session,
                        int(request.handle),
                        request.input_handles,
                        request.free_handles,
                        speculation_depth=spec_depth,
                        speculation_drafter=spec_drafter,
                    )
                if spec_stats is not None:
                    return worker_pb2.CallFunctionResponse(outputs=outputs, speculation=spec_stats)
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
                _abort_if_protected(
                    request.handles, session.protected_functions, "function", context
                )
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
                sources = inspect_safetensors_blobs(
                    self._blob_dir,
                    list(request.blobs),
                    list(request.tensor_names),
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except FileNotFoundError as e:
                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
            except (OSError, RuntimeError) as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))
            with session.lock:
                if session.closed:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"session {session.session_id!r} not found",
                    )
                try:
                    with _rollback_handles(session) as created:
                        weights: list[worker_pb2.NamedTensorMeta] = []
                        for source in sources:
                            meta, _, _ = session.store_shared_weight(
                                source,
                                enforce_budget=False,
                            )
                            created.append(int(meta.handle))
                            weights.append(
                                worker_pb2.NamedTensorMeta(name=source.tensor_name, tensor=meta)
                            )
                        session.enforce_budgets()
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.LoadModelWeightsResponse(weights=weights)

    def GetSessionStats(
        self,
        request: worker_pb2.GetSessionStatsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetSessionStatsResponse:
        """Drains pending execution timings and returns per-function stats and handle occupancy."""
        if not request.session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            session = self._sessions.get(request.session_id)
        if session is None:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"session {request.session_id!r} not found",
            )
        assert session is not None
        with session.lock:
            if session.closed:
                context.abort(
                    grpc.StatusCode.NOT_FOUND,
                    f"session {session.session_id!r} not found",
                )
            for handle, fn in session.functions.items():
                session.stats.set_compile_outcome(handle, fn.compile_outcome)
            try:
                fn_stats = session.stats.snapshot()
            except RuntimeError as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))
            session.flush_fast_table()
            tiers = session.memory.session_occupancy(session.session_id)
            live_functions = len(session.functions)
            device_str = str(session.device)
        return worker_pb2.GetSessionStatsResponse(
            session_id=request.session_id,
            device=device_str,
            live_tensors=sum(t.handle_count for t in tiers),
            live_functions=live_functions,
            tiers=[
                worker_pb2.TierOccupancyInfo(
                    tier=t.tier.value, handle_count=t.handle_count, bytes=t.bytes
                )
                for t in tiers
            ],
            functions=[
                worker_pb2.FunctionStatsInfo(
                    handle=entry.handle,
                    name=entry.name,
                    call_count=entry.call_count,
                    total_ms=entry.total_ms,
                    mean_ms=entry.mean_ms,
                    last_ms=entry.last_ms,
                    freed=entry.freed,
                    compile_ms=entry.compile_ms,
                    warm_call_count=entry.warm_call_count,
                    warm_total_ms=entry.warm_total_ms,
                    warm_mean_ms=entry.warm_mean_ms,
                    compile_status=_COMPILE_STATUS_TO_PROTO[entry.compile_status],
                    compile_backend=entry.compile_backend,
                    compile_error=entry.compile_error,
                    speculation=entry.speculation,
                )
                for entry in fn_stats
            ],
        )

    def open_session(
        self,
        device: str = "",
        *,
        managed: bool = False,
        engine_lock: threading.Lock | None = None,
        spmd: xla_runtime.SPMDMesh | None = None,
    ) -> tuple[str, torch.device]:
        """Creates a live worker session in-process and returns (session_id, device)."""
        with self._lock:
            target_spec = self._target_device_spec_locked(device)
            if spmd is not None:
                if torchtpu_runtime.should_use_torch_tpu(target_spec):
                    raise RuntimeError(
                        "SPMD mesh sessions require PyTorch/XLA (device='xla') and are not supported on TorchTPU"
                    )
                if self._xla_mode == "non_spmd":
                    raise RuntimeError(
                        "cannot open an XLA SPMD session after PJRT initialized in non-SPMD mode"
                    )
                for active in self._sessions.values():
                    if active.device.type != "xla" and active.spmd is None:
                        continue
                    if active.spmd is None:
                        raise RuntimeError(
                            "cannot open an XLA SPMD session while a non-SPMD XLA session is active"
                        )
                    if (active.spmd.mesh_shape, active.spmd.mesh_axes) != (
                        spmd.mesh_shape,
                        spmd.mesh_axes,
                    ):
                        raise RuntimeError(
                            f"SPMD mesh {list(spmd.mesh_shape)}/{list(spmd.mesh_axes)} conflicts with "
                            f"active session mesh {list(active.spmd.mesh_shape)}/{list(active.spmd.mesh_axes)}"
                        )
                _configure_xla_cache(self._xla_cache_dir)
                dev = resolve_device(target_spec)
                if not device:
                    self._default_device_resolved = dev
                self._xla_mode = "spmd"
                self._active_spmd = spmd
            else:
                if torchtpu_runtime.should_use_torch_tpu(target_spec):
                    torchtpu_runtime.parse_tpu_device_index(target_spec)
                    torchtpu_runtime.initialize_cache(self._torchtpu_cache_dir)
                elif xla_runtime.is_xla_device_name(target_spec):
                    if self._xla_mode == "spmd":
                        raise RuntimeError(
                            "cannot open a non-SPMD XLA session after XLA SPMD mode is enabled"
                        )
                    _configure_xla_cache(self._xla_cache_dir)
                dev = resolve_device(target_spec) if device else self._resolve_default_device_locked()
                if dev.type == "xla" and self._xla_mode is None:
                    self._xla_mode = "non_spmd"
            session_id = uuid.uuid4().hex
            session = _Session(
                session_id=session_id,
                device=dev,
                memory=self._memory,
                spmd=spmd,
                managed=managed,
                engine_lock=engine_lock,
            )
            self._sessions[session_id] = session
        return session_id, dev

    def close_session_local(self, session_id: str) -> tuple[int, int]:
        """Closes a session in-process and returns (freed_tensors, freed_functions)."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return 0, 0
        with session.lock:
            session.closed = True
            session.protected_handles.clear()
            session.protected_functions.clear()
            freed_tensors = session.clear_tensors()
            freed_functions = session.clear_functions()
            session.stats.clear()
        return freed_tensors, freed_functions

    def register_tensor(
        self,
        session_id: str,
        tensor: torch.Tensor,
        *,
        read_only: bool = False,
        protect: bool = False,
    ) -> int:
        """Registers an existing device tensor as a live handle without copying bytes."""
        with self._locked_session_local(session_id) as session:
            handle = int(
                session.store_tensor(
                    tensor, enforce_budget=False, read_only=read_only, pin=protect
                ).handle
            )
            if protect:
                session.protected_handles.add(handle)
            return handle

    def load_shared_weights_local(
        self,
        session_id: str,
        sources: Sequence[worker_memory.WeightSource],
        *,
        protect: bool = False,
        stop_event: threading.Event | None = None,
        bytes_callback: Callable[[int], object] | None = None,
    ) -> list[tuple[int, torch.Tensor]]:
        """Loads staged weight sources into session_id as shared content-addressed handles.

        When protect is True, pins each handle in TensorMemoryManager and protects it
        from remote FreeTensors calls so active serving weights stay device-resident.
        """
        if not sources:
            return []
        total_loaded_bytes = 0
        with self._locked_session_local(session_id) as session:
            out: list[tuple[int, torch.Tensor]] = []
            with _rollback_handles(session) as created:
                for source in sources:
                    if stop_event is not None and stop_event.is_set():
                        raise RuntimeError("load stopped")
                    meta, tensor, loaded_bytes = session.store_shared_weight(
                        source,
                        enforce_budget=False,
                        pin=protect,
                    )
                    handle = int(meta.handle)
                    created.append(handle)
                    out.append((handle, tensor))
                    total_loaded_bytes += loaded_bytes
                session.enforce_budgets()
            if protect:
                session.protected_handles.update(h for h, _ in out)
        if bytes_callback is not None and total_loaded_bytes > 0:
            bytes_callback(total_loaded_bytes)
        return out

    def rebind_tensor(
        self,
        session_id: str,
        handle: int,
        tensor: torch.Tensor,
        *,
        allow_read_only: bool = False,
    ) -> None:
        """Repoints a live tensor handle to an updated device buffer."""
        with self._locked_session_local(session_id) as session:
            session.flush_fast_table()
            self._memory.rebind_tensor(
                session_id, handle, tensor, allow_read_only=allow_read_only
            )

    def prepare_mutation_local(self, session_id: str, handles: Sequence[int]) -> None:
        """Protects lineage dependents and watched fold caches before in-place engine writes."""
        if not handles or not (
            self._memory.has_lineage() or self._memory.has_watched_bound_caches(session_id)
        ):
            return
        with self._locked_session_local(session_id) as session:
            session.prepare_mutation(handles)

    def load_compiled_function_local(
        self,
        session_id: str,
        package_dir: str,
        package_key: str,
        name: str = "",
        *,
        protect: bool = False,
    ) -> int:
        """Loads a compiled .pt2 package and registers it as a session function handle."""
        with self._use_session_local(session_id) as session:
            fn = load_compiled_function(
                package_dir,
                package_key.strip(),
                name,
                session.device,
                xla_cache_dir=self._xla_cache_dir,
                torchtpu_cache_dir=self._torchtpu_cache_dir,
                backend_cache=self._backend_cache,
            )
            with session.lock:
                if session.closed:
                    fn.close()
                    raise KeyError(f"session {session_id!r} not found")
                handle = session.store_function(fn)
                if protect:
                    session.protected_functions.add(handle)
                return handle

    def call_compiled_function_local(
        self,
        session_id: str,
        handle: int,
        pinned_handles: Sequence[int],
        dynamic_tensors: Sequence[torch.Tensor],
    ) -> object:
        """Executes a compiled .pt2 session function through TensorWorker's function contract.

        Entries greater than 0 in pinned_handles resolve zero-copy from TensorMemoryManager
        with their read-only flags validated against the package's mutated-input metadata.
        Zero entries consume consecutive dynamic_tensors. Avoids CUDA event allocation and
        synchronization so callers can capture the invocation into a CUDA graph.
        """
        with self._locked_session_local(session_id) as session:
            session.flush_fast_table()
            fn = session.functions.get(int(handle))
            if not isinstance(fn, (_AOTIPackageFunction, _XLAPackageFunction)):
                raise KeyError(
                    f"compiled function handle {handle} not found in session {session_id!r}"
                )
            expected_dyn = sum(1 for h in pinned_handles if h == 0)
            if expected_dyn != len(dynamic_tensors):
                raise ValueError(
                    f"function {fn.name!r} expected {expected_dyn} dynamic tensors, "
                    f"got {len(dynamic_tensors)}"
                )
            resolved = iter(
                self._memory.get_resident_entries(
                    session_id, [h for h in pinned_handles if h > 0]
                )
            )
            dyn_iter = iter(dynamic_tensors)
            inputs = [
                next(resolved) if h > 0 else worker_memory.ResidentTensor(next(dyn_iter))
                for h in pinned_handles
            ]
            fn.validate_inputs(inputs)
            if fn.mutates_input_slots and (
                self._memory.has_lineage() or self._memory.has_watched_bound_caches(session_id)
            ):
                mutated = [
                    pinned_handles[slot]
                    for slot in fn.mutates_input_slots
                    if slot < len(pinned_handles)
                    and pinned_handles[slot] > 0
                    and not inputs[slot].read_only
                ]
                if mutated:
                    session.prepare_mutation(mutated)
            return fn.unflatten_outputs(fn.execute(inputs))

    def register_step_function(
        self,
        session_id: str,
        name: str,
        step_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        protect: bool = False,
    ) -> int:
        """Registers a serving step callable (prefill, decode, or verify) as a function handle."""
        with self._locked_session_local(session_id) as session:
            handle = session.store_function(_ServingStepFunction(name=name, step_fn=step_fn))
            if protect:
                session.protected_functions.add(handle)
            return handle

    def describe_session_handles(
        self,
        session_id: str,
        weight_handles: Mapping[str, int],
        kv_handles: Mapping[str, int],
        function_handles: Mapping[str, int],
    ) -> tuple[
        list[worker_pb2.NamedTensorMeta],
        list[worker_pb2.NamedTensorMeta],
        list[worker_pb2.FunctionInfo],
    ]:
        """Returns sorted protobuf handle descriptors for a serving session's weights, KV cache, and step functions."""
        with self._locked_session_local(session_id) as session:
            def _named_metas(handles: Mapping[str, int]) -> list[worker_pb2.NamedTensorMeta]:
                metas: list[worker_pb2.NamedTensorMeta] = []
                for name, handle in sorted(handles.items()):
                    entry = session.get_tensor_entry(handle)
                    metas.append(
                        worker_pb2.NamedTensorMeta(
                            name=name,
                            tensor=worker_pb2.TensorMeta(
                                handle=handle,
                                shape=list(entry.tensor.shape),
                                dtype=dtype_to_name(entry.tensor.dtype),
                                stride=list(entry.tensor.stride()),
                                read_only=entry.read_only,
                            ),
                        )
                    )
                return metas

            functions: list[worker_pb2.FunctionInfo] = []
            for name, handle in sorted(function_handles.items()):
                fn = session.functions.get(int(handle))
                if fn is None:
                    raise KeyError(
                        f"function handle {handle} not found in session {session_id!r}"
                    )
                functions.append(
                    worker_pb2.FunctionInfo(
                        handle=handle,
                        name=name,
                        num_inputs=fn.num_inputs,
                        num_outputs=fn.num_outputs,
                    )
                )
            return _named_metas(weight_handles), _named_metas(kv_handles), functions

    def record_function_call(
        self,
        session_id: str,
        handle: int,
        name: str,
        timer: worker_stats.OpTimer,
        *,
        compiled: bool = False,
    ) -> None:
        """Commits an in-process function execution timer into session stats."""
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return
        with session.lock:
            if not session.closed:
                session.stats.commit_call(int(handle), name, timer, compiled=compiled)

    def _status_device_name(self) -> str:
        """Returns the worker's canonical device string without eagerly initializing XLA/TPU."""
        with self._lock:
            if self._default_device_resolved is not None:
                return str(self._default_device_resolved)
            spec = self._default_device_spec
        if torchtpu_runtime.should_use_torch_tpu(spec) or (
            not spec
            and not torch.cuda.is_available()
            and not _mps_is_available()
            and torchtpu_runtime.is_torch_tpu_available()
        ):
            return torchtpu_runtime.format_tpu_device_name(spec)
        if xla_runtime.is_xla_device_name(spec) or (
            not spec
            and not torch.cuda.is_available()
            and not _mps_is_available()
            and xla_runtime.is_torch_xla_available()
        ):
            return xla_runtime.format_xla_device_name(spec)
        return str(self.default_device)

    def GetWorkerStatus(
        self,
        request: worker_pb2.GetWorkerStatusRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.GetWorkerStatusResponse:
        """Reports the worker's unmanaged session count and live per-tier tensor occupancy."""
        del request, context
        with self._lock:
            sessions = list(self._sessions.values())
            active_sessions = sum(1 for s in sessions if not s.managed)
        for session in sessions:
            with session.lock:
                if not session.closed:
                    session.flush_fast_table()
        stats = self._memory.stats()
        cfg = self._memory.config
        tiers = [
            worker_pb2.MemoryTierInfo(
                tier=worker_pb2.MEMORY_TIER_DEVICE,
                used_bytes=stats.device_bytes,
                budget_bytes=cfg.device_budget_bytes,
                handle_count=stats.device_handles,
                evictions=0,
                faults=0,
            ),
            worker_pb2.MemoryTierInfo(
                tier=worker_pb2.MEMORY_TIER_HOST,
                used_bytes=stats.host_bytes,
                budget_bytes=cfg.host_budget_bytes,
                handle_count=stats.host_handles,
                evictions=stats.evictions_to_host,
                faults=stats.faults_from_host,
            ),
            worker_pb2.MemoryTierInfo(
                tier=worker_pb2.MEMORY_TIER_DISK,
                used_bytes=stats.disk_bytes,
                handle_count=stats.disk_handles,
                evictions=stats.evictions_to_disk,
                faults=stats.faults_from_disk,
            ),
            worker_pb2.MemoryTierInfo(
                tier=worker_pb2.MEMORY_TIER_BLOB,
                used_bytes=stats.blob_bytes,
                handle_count=stats.blob_handles,
                evictions=stats.clean_evictions,
                faults=stats.faults_from_blob,
            ),
            worker_pb2.MemoryTierInfo(
                tier=worker_pb2.MEMORY_TIER_DROPPED,
                used_bytes=0,
                handle_count=stats.dropped_handles,
                evictions=stats.evictions_by_drop,
                faults=stats.rematerializations,
            ),
        ]
        return worker_pb2.GetWorkerStatusResponse(
            device=self._status_device_name(),
            active_sessions=active_sessions,
            shared_device_weights=stats.shared_device_weights,
            tiers=tiers,
        )

    def ShardTensor(
        self,
        request: worker_pb2.ShardTensorRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.ShardTensorResponse:
        """Applies an XLA SPMD partition specification to a session tensor handle."""
        with self._use_session(request.session_id, context) as session:
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if session.spmd is None:
                    context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "ShardTensor requires an XLA SPMD session",
                    )
                assert session.spmd is not None
                handle = int(request.handle)
                _abort_if_protected(
                    [handle], session.protected_handles, "tensor", context, action="shard"
                )
                partition_spec = list(request.partition_spec)
                try:
                    with session.pin_handles([handle]):
                        entry: worker_memory.ResidentTensor | None = None
                        try:
                            entry = session.get_tensor_entry(handle)
                            session.spmd.validate_partition_spec(partition_spec, entry.tensor.ndim)
                            entry = session.memory.detach_shared_handle(session.session_id, handle)
                            session.spmd.mark_sharding(entry.tensor, partition_spec)
                            meta = worker_pb2.TensorMeta(
                                handle=request.handle,
                                shape=list(entry.tensor.shape),
                                dtype=dtype_to_name(entry.tensor.dtype),
                                stride=list(entry.tensor.stride()),
                                read_only=entry.read_only,
                            )
                        finally:
                            entry = None
                except KeyError as e:
                    context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                except worker_memory.SharedHandleError as e:
                    context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))
        return worker_pb2.ShardTensorResponse(tensor=meta)

    def _stream_intern_op(
        self,
        frame: worker_pb2.StreamInternOp,
        interned_ops: dict[int, _InternedOp],
        cpp_op_table: stream_exec.StreamOpTable | None = None,
    ) -> None:
        op_id = int(frame.op_id)
        if op_id <= 0:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, "op_id must be non-zero")
        op_name = frame.op_name
        if not op_name:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, "op_name is required")
        existing = interned_ops.get(op_id)
        if existing is not None:
            if existing.op_name == op_name:
                return
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"op_id {op_id} is already interned as {existing.op_name!r}, cannot rebind to {op_name!r}",
            )
        if len(interned_ops) >= _MAX_STREAM_INTERNED_OPS:
            raise _RPCError(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"interned op limit ({_MAX_STREAM_INTERNED_OPS}) exceeded",
            )
        try:
            op_fn = resolve_op(op_name)
        except ValueError as e:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, str(e)) from e
        except RuntimeError as e:
            raise _RPCError(grpc.StatusCode.FAILED_PRECONDITION, str(e)) from e
        interned_ops[op_id] = _InternedOp(op_name=op_name, op_fn=op_fn, traits=_inspect_op(op_name, op_fn))
        if cpp_op_table is not None:
            cpp_op_table.intern(op_id, op_name)

    def _try_stream_run_frame_cpp(
        self,
        session: _Session,
        raw_frame: bytes,
        interned_ops: Mapping[int, _InternedOp],
        cpp_op_table_box: list[stream_exec.StreamOpTable | None],
    ) -> bool:
        """Attempts to execute a raw StreamRequest run_ops_batch/run_op frame in C++.

        Returns True when C++ executed the frame completely, False when the
        caller must fall back to the Python execution path, and raises _RPCError
        when the frame failed with a structured stream error.
        """
        if not session.can_use_fast_exec():
            return False
        ext = stream_exec.load()
        if ext is None:
            return False
        cpp_op_table = cpp_op_table_box[0]
        if cpp_op_table is None:
            cpp_op_table = ext.StreamOpTable()
            for op_id, entry in interned_ops.items():
                cpp_op_table.intern(op_id, entry.op_name)
            cpp_op_table_box[0] = cpp_op_table

        with self._use_session_core(
            session.session_id, expected_session=session, lock_session=True
        ):
            fast_table = session.ensure_fast_table(ext)
            if fast_table is None:
                return False
            res = ext.execute_stream_frame(
                fast_table,
                cpp_op_table,
                raw_frame,
                session.flush_fast_table,
                functools.partial(_reclaim_on_oom, session),
                _FAST_TABLE_FLUSH_FREE_COUNT,
                _FAST_TABLE_FLUSH_FREE_BYTES,
            )
            if res.status == stream_exec.STATUS_OK:
                if session.should_flush_fast_table():
                    session.flush_fast_table()
                return True
            if res.status == stream_exec.STATUS_FALLBACK:
                session.flush_fast_table()
                return False
            code = _GRPC_STATUS_BY_INT.get(res.grpc_code, grpc.StatusCode.INTERNAL)
            raise _RPCError(code, res.message)

    def _stream_run_ops_batch(
        self,
        session: _Session,
        ops: Sequence[worker_pb2.StreamRunOp],
        free_handles: Sequence[int],
        interned_ops: Mapping[int, _InternedOp],
        *,
        is_batch: bool,
    ) -> None:
        prepared_ops: list[_PreparedOp] = []
        for op_idx, op_req in enumerate(ops):
            prefix = f"batch_op[{op_idx}]: " if is_batch else ""
            try:
                prepared_ops.append(_prepare_stream_op(op_req, interned_ops, session.device))
            except ValueError as e:
                raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, f"{prefix}{e}") from e
            except RuntimeError as e:
                raise _RPCError(grpc.StatusCode.FAILED_PRECONDITION, f"{prefix}{e}") from e
        with self._use_session_core(session.session_id, expected_session=session, lock_session=True):
            if free_handles:
                _check_not_protected(free_handles, session.protected_handles, "tensor")
            for op_idx, prepared in enumerate(prepared_ops):
                err_prefix = f"batch_op[{op_idx}] ({prepared.op_name})" if is_batch else ""
                _run_prepared_op_core(session, prepared, error_prefix=err_prefix, build_result=False)
            if free_handles:
                self._free_tensors_core(session, free_handles)

    def _open_tensor_stream(self, first_req: worker_pb2.StreamRequest) -> tuple[_Session, str]:
        if first_req.WhichOneof("frame") != "open_stream":
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT, "first TensorStream frame must be open_stream"
            )
        session_id = first_req.open_stream.session_id
        if not session_id:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.closed:
                raise _RPCError(grpc.StatusCode.NOT_FOUND, f"session {session_id!r} not found")
            now = time.monotonic()
            session.last_used = now
            self._last_rpc_activity = now
            return session, str(session.device)

    def _stream_call_function(
        self, session: _Session, cf: worker_pb2.StreamCallFunction
    ) -> worker_pb2.SpeculationRunStats | None:
        try:
            output_handles = _validate_client_handles(cf.output_handles, label="output handle")
        except ValueError as e:
            raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, str(e)) from e
        spec_depth = (
            int(cf.speculation_depth) if cf.HasField("speculation_depth") else None
        )
        spec_drafter = (
            int(cf.speculation_drafter) if cf.HasField("speculation_drafter") else None
        )
        with self._use_session_core(session.session_id, expected_session=session, lock_session=True):
            _, spec_stats = self._call_function_core(
                session,
                int(cf.function_handle),
                cf.input_handles,
                cf.free_handles,
                output_handles=output_handles,
                build_meta=False,
                speculation_depth=spec_depth,
                speculation_drafter=spec_drafter,
            )
        return spec_stats

    def _dispatch_stream_frame(
        self,
        session: _Session,
        req: worker_pb2.StreamRequest,
        interned_ops: dict[int, _InternedOp],
        cpp_op_table_box: list[stream_exec.StreamOpTable | None],
        pending_spec_updates: list[worker_pb2.FunctionSpeculationUpdate],
        *,
        try_cpp: bool = True,
    ) -> worker_pb2.StreamResponse | None:
        kind = req.WhichOneof("frame")
        req_id = (
            int(req.get_tensor.request_id)
            if kind == "get_tensor"
            else (int(req.sync.request_id) if kind == "sync" else 0)
        )
        self._assert_session_open(session, request_id=req_id)
        if kind == "open_stream":
            raise _RPCError(
                grpc.StatusCode.INVALID_ARGUMENT,
                "open_stream may only be sent as the first frame",
            )
        if kind == "intern_op":
            self._stream_intern_op(req.intern_op, interned_ops, cpp_op_table_box[0])
            return None
        if kind == "put_tensor":
            f = req.put_tensor
            with self._use_session_core(session.session_id, expected_session=session):
                self._put_tensor_core(
                    session, f.shape, f.dtype, f.data, f.partition_spec, handle=int(f.handle)
                )
            return None
        if kind == "run_op":
            if try_cpp and self._try_stream_run_frame_cpp(
                session, req.SerializeToString(), interned_ops, cpp_op_table_box
            ):
                return None
            self._stream_run_ops_batch(session, [req.run_op], (), interned_ops, is_batch=False)
            return None
        if kind == "run_ops_batch":
            if try_cpp and self._try_stream_run_frame_cpp(
                session, req.SerializeToString(), interned_ops, cpp_op_table_box
            ):
                return None
            b = req.run_ops_batch
            self._stream_run_ops_batch(session, b.ops, b.free_handles, interned_ops, is_batch=True)
            return None
        if kind == "free_handles":
            with self._use_session_core(session.session_id, expected_session=session, lock_session=True):
                self._free_tensors_core(session, req.free_handles.handles)
            return None
        if kind == "call_function":
            spec_stats = self._stream_call_function(session, req.call_function)
            if spec_stats is not None:
                pending_spec_updates.append(
                    worker_pb2.FunctionSpeculationUpdate(
                        function_handle=int(req.call_function.function_handle),
                        stats=spec_stats,
                    )
                )
            return None
        if kind == "get_tensor":
            with self._use_session_core(
                session.session_id, expected_session=session, lock_session=True, request_id=req_id
            ):
                meta, data = self._get_tensor_core(
                    session, int(req.get_tensor.handle), request_id=req_id
                )
            updates = list(pending_spec_updates)
            pending_spec_updates.clear()
            return worker_pb2.StreamResponse(
                get_tensor_reply=worker_pb2.StreamGetTensorReply(
                    request_id=req_id, tensor=meta, data=data, speculation_updates=updates
                )
            )
        if kind == "sync":
            wait = req.sync.wait if req.sync.HasField("wait") else True
            with self._use_session_core(
                session.session_id, expected_session=session, lock_session=True, request_id=req_id
            ):
                self._sync_core(session, wait, request_id=req_id)
            updates = list(pending_spec_updates)
            pending_spec_updates.clear()
            return worker_pb2.StreamResponse(
                sync_reply=worker_pb2.StreamSyncReply(
                    request_id=req_id, speculation_updates=updates
                )
            )
        raise _RPCError(grpc.StatusCode.INVALID_ARGUMENT, "StreamRequest frame is required")

    def _flush_stream_session(self, session: _Session) -> None:
        with session.lock:
            if not session.closed:
                session.flush_fast_table()

    def TensorStream(
        self,
        request_iterator: Iterator[worker_pb2.StreamRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[worker_pb2.StreamResponse]:
        """Executes a pipelined PrivateUse1-aligned bidirectional imperative tensor stream."""
        del context
        first_req = next(request_iterator, None)
        if first_req is None:
            return
        try:
            session, device_str = self._open_tensor_stream(first_req)
        except _RPCError as err:
            yield _stream_error_response(
                err.code, err.message, frame_index=0, request_id=err.request_id
            )
            return
        yield worker_pb2.StreamResponse(
            stream_opened=worker_pb2.StreamOpened(session_id=session.session_id, device=device_str)
        )
        interned_ops: dict[int, _InternedOp] = {}
        cpp_op_table_box: list[stream_exec.StreamOpTable | None] = [None]
        pending_spec_updates: list[worker_pb2.FunctionSpeculationUpdate] = []
        try:
            for frame_index, req in enumerate(request_iterator, start=1):
                try:
                    reply = self._dispatch_stream_frame(
                        session, req, interned_ops, cpp_op_table_box, pending_spec_updates
                    )
                except _RPCError as err:
                    yield _stream_error_response(
                        err.code, err.message, frame_index=frame_index, request_id=err.request_id
                    )
                    return
                if reply is not None:
                    yield reply
        finally:
            self._flush_stream_session(session)

    def TensorStreamRaw(
        self,
        request_iterator: Iterator[bytes],
        context: grpc.ServicerContext,
    ) -> Iterator[worker_pb2.StreamResponse]:
        """Executes TensorStream from raw proto3 bytes so eligible op batches skip Python protobuf."""
        del context
        first_raw = next(request_iterator, None)
        if first_raw is None:
            return
        try:
            first_req = worker_pb2.StreamRequest.FromString(first_raw)
        except _ProtoDecodeError as e:
            yield _stream_error_response(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"invalid StreamRequest wire payload: {e}",
                frame_index=0,
            )
            return
        try:
            session, device_str = self._open_tensor_stream(first_req)
        except _RPCError as err:
            yield _stream_error_response(
                err.code, err.message, frame_index=0, request_id=err.request_id
            )
            return
        yield worker_pb2.StreamResponse(
            stream_opened=worker_pb2.StreamOpened(session_id=session.session_id, device=device_str)
        )
        interned_ops: dict[int, _InternedOp] = {}
        cpp_op_table_box: list[stream_exec.StreamOpTable | None] = [None]
        pending_spec_updates: list[worker_pb2.FunctionSpeculationUpdate] = []
        try:
            for frame_index, raw in enumerate(request_iterator, start=1):
                try:
                    # Proto3 tags 0x2a (field 5, run_ops_batch) and 0x22 (field 4, run_op)
                    # enter C++ directly without constructing Python protobuf wrappers.
                    if raw and raw[0] in (0x2A, 0x22):
                        if self._try_stream_run_frame_cpp(
                            session, raw, interned_ops, cpp_op_table_box
                        ):
                            continue
                    try:
                        req = worker_pb2.StreamRequest.FromString(raw)
                    except _ProtoDecodeError as e:
                        raise _RPCError(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            f"invalid StreamRequest wire payload: {e}",
                        ) from e
                    reply = self._dispatch_stream_frame(
                        session,
                        req,
                        interned_ops,
                        cpp_op_table_box,
                        pending_spec_updates,
                        try_cpp=False,
                    )
                except _RPCError as err:
                    yield _stream_error_response(
                        err.code, err.message, frame_index=frame_index, request_id=err.request_id
                    )
                    return
                if reply is not None:
                    yield reply
        finally:
            self._flush_stream_session(session)

    def _export_scratch_dir(self) -> str | None:
        if self._memory.config.spill_dir:
            os.makedirs(self._memory.config.spill_dir, exist_ok=True)
            return self._memory.config.spill_dir
        if self._blob_dir:
            parent = os.path.dirname(os.path.abspath(self._blob_dir))
            if os.path.isdir(parent):
                return parent
        return None

    def SaveModelWeights(
        self,
        request: worker_pb2.SaveModelWeightsRequest,
        context: grpc.ServicerContext,
    ) -> worker_pb2.SaveModelWeightsResponse:
        """Streams named session handles into a safetensors blob and uploads it to modelstore."""
        with self._use_session(request.session_id, context) as session:
            if not self._modelstore_url:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "worker has no modelstore configured (--modelstore)",
                )
            try:
                repo_name = _target_repository(request.artifact)
                tensor_pairs = _validate_named_tensor_handles(request.tensors)
                st_metadata = _validate_safetensors_metadata(request.safetensors_metadata)
                st_metadata.setdefault("format", "pt")
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))

            with tempfile.TemporaryDirectory(
                prefix="vxpu-worker-export-", dir=self._export_scratch_dir()
            ) as tmpdir:
                weights_path = os.path.join(tmpdir, "weights.safetensors")
                with session.lock:
                    if session.closed:
                        context.abort(
                            grpc.StatusCode.NOT_FOUND,
                            f"session {session.session_id!r} not found",
                        )
                    try:
                        write_safetensors_file(weights_path, session, tensor_pairs, st_metadata)
                    except KeyError as e:
                        context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                    except ValueError as e:
                        context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                    except (OSError, RuntimeError) as e:
                        context.abort(grpc.StatusCode.INTERNAL, str(e))
                try:
                    digest, size = modelstore.upload_blob(
                        self._modelstore_url, repo_name, weights_path
                    )
                except (OSError, RuntimeError) as e:
                    context.abort(grpc.StatusCode.INTERNAL, str(e))

        return worker_pb2.SaveModelWeightsResponse(
            tensor_count=len(tensor_pairs),
            weights_digest=digest,
            weights_bytes=size,
        )


def _target_repository(artifact: str) -> str:
    ref = artifact.strip()
    repo = ref.split(":", 1)[0] if ":" in ref else ref
    name = repo.lower()
    if not name or any(ch in name for ch in " \t\n\r"):
        raise ValueError(f"invalid artifact reference {artifact!r}")
    return name


def _validate_named_tensor_handles(
    entries: Sequence[worker_pb2.NamedTensorHandle],
) -> list[tuple[str, int]]:
    if not entries:
        raise ValueError("tensors is required")
    seen: set[str] = set()
    pairs: list[tuple[str, int]] = []
    for entry in entries:
        if not entry.name or entry.name == "__metadata__":
            raise ValueError(f"invalid tensor name {entry.name!r}")
        if entry.handle == 0:
            raise ValueError(f"tensor {entry.name!r} handle must be non-zero")
        if entry.name in seen:
            raise ValueError(f"duplicate tensor name {entry.name!r}")
        seen.add(entry.name)
        pairs.append((entry.name, int(entry.handle)))
    return pairs


def _validate_safetensors_metadata(
    entries: Sequence[worker_pb2.ArtifactAnnotation],
) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in entries:
        if not entry.key:
            raise ValueError("safetensors_metadata key must not be empty")
        if entry.key in out:
            raise ValueError(f"duplicate safetensors_metadata key {entry.key!r}")
        out[entry.key] = entry.value
    return out


def write_safetensors_file(
    path: str,
    session: _Session,
    tensors: Sequence[tuple[str, int]],
    metadata: Mapping[str, str],
) -> None:
    """Streams session tensors one by one into a safetensors file without materializing all tensors in host RAM."""
    ordered = sorted(tensors, key=lambda item: item[0])
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(sorted(metadata.items()))
    expected_sizes: list[tuple[str, int, int]] = []
    offset = 0
    for name, handle in ordered:
        shape, dtype, nbytes = session.tensor_meta(handle)
        st_dtype = _TORCH_TO_SAFETENSORS_DTYPE.get(dtype)
        if st_dtype is None:
            raise ValueError(
                f"tensor {name!r} has unsupported safetensors dtype {dtype_to_name(dtype)!r}"
            )
        end = offset + nbytes
        header[name] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        expected_sizes.append((name, handle, nbytes))
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(header_bytes) > _MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(
            f"safetensors header length {len(header_bytes)} exceeds limit {_MAX_SAFETENSORS_HEADER_BYTES}"
        )
    sync_device(session.device, wait=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for name, handle, expected_nbytes in expected_sizes:
            cpu_tensor = session.read_host_tensor(handle)
            actual_nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
            if actual_nbytes != expected_nbytes:
                raise RuntimeError(
                    f"tensor {name!r} size changed during export ({actual_nbytes} != {expected_nbytes})"
                )
            if actual_nbytes > 0:
                f.write((ctypes.c_char * actual_nbytes).from_address(cpu_tensor.data_ptr()))
            del cpu_tensor


_GRPC_STATUS_BY_INT: dict[int, grpc.StatusCode] = {
    int(code.value[0]): code for code in grpc.StatusCode
}


@runtime_checkable
class _RegisteredMethodServer(Protocol):
    def add_registered_method_handlers(
        self,
        service_name: str,
        method_handlers: Mapping[str, grpc.RpcMethodHandler[Any, Any]],
    ) -> None: ...


class _RawTensorStreamGenericHandler(grpc.GenericRpcHandler):
    """Routes TensorStream to the raw-bytes handler and delegates all other methods."""

    def __init__(
        self,
        inner: grpc.GenericRpcHandler,
        raw_handler: grpc.RpcMethodHandler[Any, Any],
    ) -> None:
        self._inner = inner
        self._raw_handler = raw_handler

    def service(
        self, handler_call_details: grpc.HandlerCallDetails
    ) -> grpc.RpcMethodHandler[Any, Any] | None:
        if handler_call_details.method == "/vxpu.TensorWorker/TensorStream":
            return self._raw_handler
        return self._inner.service(handler_call_details)


class _RawTensorStreamServerAdapter(grpc.Server):
    """Delegates gRPC server registration while wiring TensorStream to raw-bytes frames."""

    def __init__(
        self,
        server: grpc.Server,
        raw_handler: grpc.RpcMethodHandler[Any, Any],
    ) -> None:
        self._server = server
        self._raw_handler = raw_handler

    def add_generic_rpc_handlers(
        self, generic_rpc_handlers: Iterable[grpc.GenericRpcHandler]
    ) -> None:
        wrapped = tuple(
            _RawTensorStreamGenericHandler(h, self._raw_handler) for h in generic_rpc_handlers
        )
        self._server.add_generic_rpc_handlers(wrapped)

    def add_registered_method_handlers(
        self,
        service_name: str,
        method_handlers: Mapping[str, grpc.RpcMethodHandler[Any, Any]],
    ) -> None:
        updated: dict[str, grpc.RpcMethodHandler[Any, Any]] = dict(method_handlers)
        if "TensorStream" in updated:
            updated["TensorStream"] = self._raw_handler
        if isinstance(self._server, _RegisteredMethodServer):
            self._server.add_registered_method_handlers(service_name, updated)

    def add_insecure_port(self, address: str) -> int:
        return self._server.add_insecure_port(address)

    def add_secure_port(
        self, address: str, server_credentials: grpc.ServerCredentials
    ) -> int:
        return self._server.add_secure_port(address, server_credentials)

    def start(self) -> None:
        self._server.start()

    def stop(self, grace: float | None) -> threading.Event:
        return self._server.stop(grace)

    def wait_for_termination(self, timeout: float | None = None) -> bool:
        return self._server.wait_for_termination(timeout=timeout)


def register_tensor_worker_servicer(
    servicer: TensorWorkerServicer,
    server: grpc.Server,
) -> None:
    """Registers servicer on server using raw-bytes TensorStream deserialization."""
    raw_handler: grpc.RpcMethodHandler[Any, Any] = grpc.stream_stream_rpc_method_handler(
        servicer.TensorStreamRaw,
        request_deserializer=None,
        response_serializer=worker_pb2.StreamResponse.SerializeToString,
    )
    adapter = _RawTensorStreamServerAdapter(server, raw_handler)
    worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, adapter)


def create_server(
    max_workers: int = 10,
    device: str = "",
    keep_alive_s: int = 3600,
    server_mtls: mtls.ServerMTLS | None = None,
    swap_config: worker_memory.SwapConfig | None = None,
    blob_dir: str = "",
    package_dir: str = "",
    modelstore_url: str = "",
    max_compiled_functions: int = DEFAULT_MAX_COMPILED_FUNCTIONS,
    inductor_cache_dir: str = "",
    xla_cache_dir: str = "",
    torchtpu_cache_dir: str = "",
    tp_config: tp_runtime.TPConfig | None = None,
) -> tuple[grpc.Server, TensorWorkerServicer]:
    """Creates a configured gRPC server with the TensorWorker and Health services."""
    servicer = TensorWorkerServicer(
        default_device=device,
        keep_alive_s=keep_alive_s,
        swap_config=swap_config,
        blob_dir=blob_dir,
        package_dir=package_dir,
        modelstore_url=modelstore_url,
        max_compiled_functions=max_compiled_functions,
        inductor_cache_dir=inductor_cache_dir,
        xla_cache_dir=xla_cache_dir,
        torchtpu_cache_dir=torchtpu_cache_dir,
        tp_config=tp_config,
    )
    server = mtls.new_grpc_server(max_workers, MAX_MESSAGE_BYTES, server_mtls)
    register_tensor_worker_servicer(servicer, server)
    return server, servicer


def add_worker_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds TensorWorker memory, staging, and rematerialization flags to parser."""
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
        "--host-mmap-min-bytes",
        type=int,
        default=None,
        help="minimum read-only tensor bytes to back via read-only file mmap on host offload; defaults to VXPU_HOST_MMAP_MIN_BYTES (0 disables)",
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
    parser.add_argument(
        "--package-dir",
        default="",
        help="directory containing compiled <package_key>.pt2 packages staged by vxpu-agent; defaults to VXPU_AOTI_CACHE_DIR",
    )
    parser.add_argument(
        "--host-swap-bandwidth-bps",
        type=float,
        default=12e9,
        help="estimated device-to-host transfer bandwidth in bytes per second for rematerialization cost checks",
    )
    parser.add_argument(
        "--disk-swap-bandwidth-bps",
        type=float,
        default=2e9,
        help="estimated device-to-disk transfer bandwidth in bytes per second for rematerialization cost checks",
    )
    parser.add_argument(
        "--max-remat-depth",
        type=int,
        default=4,
        help="maximum consecutive dropped handles allowed in a rematerialization chain; zero disables rematerialization",
    )
    parser.add_argument(
        "--prefetch-ops",
        type=int,
        default=2,
        help="number of upcoming CallFunction ops to prefetch asynchronously; 0 disables prefetching",
    )


def swap_config_from_args(args: argparse.Namespace) -> worker_memory.SwapConfig:
    """Builds a SwapConfig from parsed worker CLI arguments."""
    return worker_memory.SwapConfig(
        device_budget_bytes=args.device_budget_bytes,
        host_budget_bytes=args.host_budget_bytes,
        spill_dir=args.spill_dir or None,
        idle_spill_s=args.idle_spill,
        host_swap_bandwidth_bps=args.host_swap_bandwidth_bps,
        disk_swap_bandwidth_bps=args.disk_swap_bandwidth_bps,
        max_remat_depth=args.max_remat_depth,
        prefetch_ops=args.prefetch_ops,
        host_mmap_min_bytes=args.host_mmap_min_bytes,
    )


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
    mtls.add_tls_argument(parser)
    parser.add_argument(
        "--modelstore",
        default="",
        help="modelstore base URL for publishing exported session weights and metadata",
    )
    add_worker_arguments(parser)
    args = parser.parse_args()

    swap_config = swap_config_from_args(args)
    server_mtls = mtls.load_server_mtls(args.tls_dir) if args.tls_dir else None
    package_dir: str = args.package_dir or plan.env_text("VXPU_AOTI_CACHE_DIR", "")[0]
    server, servicer = create_server(
        device=args.device,
        keep_alive_s=args.keep_alive,
        server_mtls=server_mtls,
        swap_config=swap_config,
        blob_dir=args.blob_dir,
        package_dir=package_dir,
        modelstore_url=args.modelstore,
    )
    bind_addr = f"{args.host}:{args.port}"
    mtls.serve(
        server, (bind_addr,), server_mtls, "tensor worker",
        f"[vxpu] worker serving on {bind_addr} (device={servicer.default_device_label}, mtls={server_mtls is not None})",
        on_close=servicer.close,
    )


if __name__ == "__main__":
    main()
