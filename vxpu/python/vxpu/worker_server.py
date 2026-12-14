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
from collections.abc import Callable, Generator, Sequence
from concurrent import futures
import contextlib
import ctypes
from dataclasses import dataclass, field, replace
import gc
import importlib
import math
import re
import threading
import time
from typing import Protocol, TypeGuard, TypeVar, cast
import uuid

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
import torch

from . import mtls, worker_pb2, worker_pb2_grpc
from .worker_weights import OpAliasSpec, ShardSpec, WeightCache, inspect_op_aliasing

MAX_MESSAGE_BYTES: int = 1024 * 1024 * 1024

_OP_SEGMENT_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_]+$")
_ALLOWED_OP_NAMESPACES: tuple[str, ...] = ("aten", "vxpu")
_vxpu_ops_loaded: bool = False
_vxpu_ops_lock = threading.Lock()
_T = TypeVar("_T")

_DTYPES: dict[str, torch.dtype] = {
    name: val for name, val in vars(torch).items() if isinstance(val, torch.dtype)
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


class _TorchXLA(Protocol):
    def device(self, index: int | None = None) -> torch.device: ...
    def sync(self, wait: bool = False) -> None: ...


def _import_torch_xla() -> _TorchXLA:
    """Lazily imports torch_xla, raising RuntimeError when unavailable."""
    try:
        return cast(_TorchXLA, importlib.import_module("torch_xla"))
    except ImportError as e:
        raise RuntimeError(
            "XLA/TPU device requested but torch_xla is not installed"
        ) from e


def _parse_xla_index(device_str: str) -> int | None:
    if ":" not in device_str:
        return None
    _, idx_str = device_str.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as e:
        raise ValueError(f"invalid device {device_str!r}: invalid index {idx_str!r}") from e
    if idx < 0:
        raise ValueError(f"invalid device {device_str!r}: device index must be non-negative")
    return idx


def _resolve_xla_device(index: int | None) -> torch.device:
    xla = _import_torch_xla()
    try:
        return xla.device() if index is None else xla.device(index)
    except (IndexError, ValueError) as e:
        raise ValueError(f"XLA device index {index} out of range: {e}") from e
    except (RuntimeError, OSError) as e:
        raise RuntimeError(f"XLA/TPU device unavailable: {e}") from e


def _try_default_xla_device() -> torch.device | None:
    """Returns the default XLA device when torch_xla is installed and usable, else None."""
    try:
        return _resolve_xla_device(None)
    except (RuntimeError, OSError, ValueError):
        return None


def xla_step_barrier(*, wait: bool = True) -> None:
    """Triggers a PyTorch/XLA step barrier via torch_xla.sync."""
    _import_torch_xla().sync(wait=wait)


def sync_device(device: torch.device, *, wait: bool = True) -> None:
    """Triggers an execution barrier on device when required by its backend."""
    if device.type == "xla":
        xla_step_barrier(wait=wait)
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def resolve_device(device_str: str) -> torch.device:
    """Validates and resolves a requested PyTorch device string."""
    if device_str in ("xla", "tpu") or device_str.startswith(("xla:", "tpu:")):
        return _resolve_xla_device(_parse_xla_index(device_str))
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


class _OpPacket(Protocol):
    def overloads(self) -> list[str]: ...
    def __call__(self, *args: object, **kwargs: object) -> object: ...


def _is_op_packet(obj: object) -> TypeGuard[_OpPacket]:
    return isinstance(obj, torch._ops.OpOverloadPacket)  # pyright: ignore[reportPrivateUsage]


def _is_op_overload(obj: object) -> TypeGuard[Callable[..., object]]:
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


def bytes_to_tensor(
    data: bytes,
    shape: Sequence[int],
    dtype_name: str,
    device: torch.device,
) -> torch.Tensor:
    """Materializes a tensor on device from contiguous raw bytes, shape, and dtype name."""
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
    if numel == 0:
        return torch.empty(dims, dtype=dtype, device=device)
    buf = bytearray(data)
    cpu_tensor = torch.frombuffer(buf, dtype=dtype).reshape(dims)
    return cpu_tensor.to(device=device)


def _new_tensor_table() -> dict[int, torch.Tensor]:
    return {}


def _new_function_table() -> dict[int, _CompiledFunction]:
    return {}


def _new_handle_set() -> set[int]:
    return set()


def _is_object_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


@dataclass(frozen=True)
class _CompiledArg:
    literal: object = None
    slot: int | None = None
    items: tuple[_CompiledArg, ...] | None = None
    is_tuple: bool = False

    def eval(self, slots: list[object]) -> object:
        if self.slot is not None:
            return slots[self.slot]
        if self.items is not None:
            vals = [item.eval(slots) for item in self.items]
            return tuple(vals) if self.is_tuple else vals
        return self.literal

    def has_read_only(self, slot_read_only: list[bool]) -> bool:
        if self.slot is not None:
            return slot_read_only[self.slot]
        if self.items is not None:
            return any(item.has_read_only(slot_read_only) for item in self.items)
        return False


@dataclass(frozen=True)
class _CompiledOp:
    op_name: str
    fn: Callable[..., object]
    alias: OpAliasSpec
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
    tensors: dict[int, torch.Tensor] = field(default_factory=_new_tensor_table)
    read_only_handles: set[int] = field(default_factory=_new_handle_set)
    next_handle: int = 1
    functions: dict[int, _CompiledFunction] = field(default_factory=_new_function_table)
    next_function_handle: int = 1
    last_used: float = field(default_factory=time.monotonic)
    active_rpcs: int = 0
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def store_tensor(self, tensor: torch.Tensor, *, read_only: bool = False) -> worker_pb2.TensorMeta:
        handle = self.next_handle
        self.next_handle += 1
        self.tensors[handle] = tensor
        if read_only:
            self.read_only_handles.add(handle)
        return worker_pb2.TensorMeta(
            handle=handle,
            shape=list(tensor.shape),
            dtype=dtype_to_name(tensor.dtype),
            stride=list(tensor.stride()),
            read_only=read_only,
        )

    def free_handles(self, handles: Sequence[int]) -> int:
        freed = 0
        for handle in handles:
            h = int(handle)
            self.read_only_handles.discard(h)
            if self.tensors.pop(h, None) is not None:
                freed += 1
        return freed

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


def decode_arg(arg: worker_pb2.OpArg, session: _Session) -> object:
    """Decodes a proto OpArg into a Python or PyTorch value within session."""
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        handle = int(arg.tensor_handle)
        tensor = session.tensors.get(handle)
        if tensor is None:
            raise KeyError(f"tensor handle {handle} not found in session {session.session_id!r}")
        return tensor
    if kind == "value_slot":
        raise ValueError("value_slot is only valid inside DefineFunction")
    if kind == "sequence_val":
        items = [decode_arg(item, session) for item in arg.sequence_val.items]
        return tuple(items) if arg.sequence_val.is_tuple else items
    return _decode_literal_arg(kind, arg, session.device)


def _arg_has_read_only(arg: worker_pb2.OpArg, read_only_handles: set[int]) -> bool:
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        return int(arg.tensor_handle) in read_only_handles
    if kind == "sequence_val":
        return any(_arg_has_read_only(item, read_only_handles) for item in arg.sequence_val.items)
    return False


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
        alias=inspect_op_aliasing(op_fn),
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


def _check_compiled_op_read_only(
    op_idx: int,
    op: _CompiledOp,
    slot_read_only: list[bool],
) -> bool:
    for arg_idx, arg in enumerate(op.args):
        if arg_idx in op.alias.write_positions and arg.has_read_only(slot_read_only):
            raise PermissionError(f"op[{op_idx}] ({op.op_name}): cannot mutate read-only tensor")
    for kw_name, kw_arg in op.kwargs:
        if kw_name in op.alias.write_kwargs and kw_arg.has_read_only(slot_read_only):
            raise PermissionError(
                f"op[{op_idx}] ({op.op_name}): cannot mutate read-only tensor via {kw_name!r}"
            )
    return any(
        arg_idx in op.alias.view_positions and arg.has_read_only(slot_read_only)
        for arg_idx, arg in enumerate(op.args)
    ) or any(
        kw_name in op.alias.view_kwargs and kw_arg.has_read_only(slot_read_only)
        for kw_name, kw_arg in op.kwargs
    )


def execute_function(
    fn: _CompiledFunction,
    inputs: Sequence[torch.Tensor],
    input_read_only: Sequence[bool] | None = None,
) -> list[tuple[torch.Tensor, bool]]:
    """Executes a compiled straight-line op graph under torch.no_grad()."""
    if len(inputs) != fn.num_inputs:
        raise ValueError(
            f"function {fn.name or '<unnamed>'!r} expects {fn.num_inputs} inputs, got {len(inputs)}"
        )
    slots: list[object] = [None] * fn.num_slots
    slot_read_only: list[bool] = [False] * fn.num_slots
    for idx, tensor in enumerate(inputs):
        slots[idx] = tensor
        if input_read_only is not None and input_read_only[idx]:
            slot_read_only[idx] = True

    with torch.no_grad():
        for op_idx, op in enumerate(fn.ops):
            out_read_only = _check_compiled_op_read_only(op_idx, op, slot_read_only)
            args = [a.eval(slots) for a in op.args]
            kwargs = {k: v.eval(slots) for k, v in op.kwargs}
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
                    slots[op.output_start + offset] = item
                    slot_read_only[op.output_start + offset] = out_read_only
                item = None
            else:
                slots[op.output_start] = raw_out
                slot_read_only[op.output_start] = out_read_only
            raw_out = None

            for dead_slot in op.release_slots:
                slots[dead_slot] = None
                slot_read_only[dead_slot] = False

    outputs: list[tuple[torch.Tensor, bool]] = []
    for out_idx, out_slot in enumerate(fn.output_slots):
        val = slots[out_slot]
        if not isinstance(val, torch.Tensor):
            raise TypeError(
                f"output[{out_idx}] (slot {out_slot}) produced {type(val).__name__}, expected torch.Tensor"
            )
        outputs.append((val, slot_read_only[out_slot]))
    return outputs


def encode_result(
    value: object,
    session: _Session,
    *,
    read_only: bool = False,
) -> worker_pb2.OpResult:
    """Encodes a PyTorch operator output into a proto OpResult, storing any tensors."""
    if value is None:
        return worker_pb2.OpResult(none_val=True)
    if isinstance(value, torch.Tensor):
        return worker_pb2.OpResult(tensor=session.store_tensor(value, read_only=read_only))
    if isinstance(value, bool):
        return worker_pb2.OpResult(bool_val=value)
    if isinstance(value, int):
        return worker_pb2.OpResult(int_val=value)
    if isinstance(value, float):
        return worker_pb2.OpResult(float_val=value)
    if isinstance(value, str):
        return worker_pb2.OpResult(string_val=value)
    if _is_object_tuple(value):
        items = [encode_result(item, session, read_only=read_only) for item in value]
        return worker_pb2.OpResult(
            sequence_val=worker_pb2.OpResultList(items=items, is_tuple=True)
        )
    if _is_object_list(value):
        items = [encode_result(item, session, read_only=read_only) for item in value]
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
        blob_dir: str = "",
    ) -> None:
        if default_device:
            self._default_device: torch.device = resolve_device(default_device)
        elif torch.cuda.is_available():
            self._default_device = resolve_device("cuda")
        elif (xla_dev := _try_default_xla_device()) is not None:
            self._default_device = xla_dev
        else:
            self._default_device = torch.device("cpu")
        self._keep_alive_s: int = keep_alive_s
        self._blob_dir: str = blob_dir
        self._weights = WeightCache()
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        self._stop_event = threading.Event()
        if keep_alive_s > 0:
            threading.Thread(target=self._reap_idle, daemon=True).start()

    @property
    def default_device(self) -> torch.device:
        """Returns the resolved default PyTorch device used for new sessions."""
        return self._default_device

    def close(self) -> None:
        """Stops the idle reaper and releases all live sessions."""
        self._stop_event.set()
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        freed_devices: dict[str, torch.device] = {}
        for session in sessions:
            with session.lock:
                session.closed = True
                if session.tensors:
                    freed_devices.setdefault(session.device.type, session.device)
                session.tensors.clear()
                session.read_only_handles.clear()
                session.functions.clear()
        if freed_devices:
            for dev in freed_devices.values():
                _release_device_memory(dev)
        elif sessions:
            _release_device_memory(torch.device("cpu"))

    def _reap_idle(self) -> None:
        poll_s = min(5.0, max(0.1, self._keep_alive_s / 2.0))
        while not self._stop_event.wait(timeout=poll_s):
            now = time.monotonic()
            expired: list[_Session] = []
            with self._lock:
                for sid, session in list(self._sessions.items()):
                    if session.active_rpcs == 0 and now - session.last_used > self._keep_alive_s:
                        expired.append(self._sessions.pop(sid))
            for session in expired:
                with session.lock:
                    session.closed = True
                    session.tensors.clear()
                    session.read_only_handles.clear()
                    session.functions.clear()
                _release_device_memory(session.device)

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
        session = _Session(session_id=session_id, device=device)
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
            freed_tensors = len(session.tensors)
            freed_functions = len(session.functions)
            session.tensors.clear()
            session.read_only_handles.clear()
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
                tensor = bytes_to_tensor(request.data, list(request.shape), request.dtype, session.device)
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except RuntimeError as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                meta = session.store_tensor(tensor)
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
                tensor = session.tensors.get(int(request.handle))
                if tensor is None:
                    context.abort(
                        grpc.StatusCode.NOT_FOUND,
                        f"tensor handle {request.handle} not found in session {request.session_id!r}",
                    )
                assert tensor is not None
                meta = worker_pb2.TensorMeta(
                    handle=request.handle,
                    shape=list(tensor.shape),
                    dtype=dtype_to_name(tensor.dtype),
                    stride=list(tensor.stride()),
                    read_only=int(request.handle) in session.read_only_handles,
                )
                try:
                    sync_device(session.device, wait=True)
                    data = tensor_to_bytes(tensor)
                except RuntimeError as e:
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
            alias = inspect_op_aliasing(op_fn)
            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                if request.free_handles:
                    session.free_handles(list(request.free_handles))
                try:
                    args = [decode_arg(arg, session) for arg in request.args]
                    kwargs: dict[str, object] = {}
                    for named in request.kwargs:
                        if not named.name:
                            raise ValueError("kwarg name must not be empty")
                        kwargs[named.name] = decode_arg(named.value, session)
                except KeyError as e:
                    context.abort(grpc.StatusCode.NOT_FOUND, str(e))
                except ValueError as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
                except RuntimeError as e:
                    context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
                for idx, arg in enumerate(request.args):
                    if idx in alias.write_positions and _arg_has_read_only(arg, session.read_only_handles):
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"{request.op}: cannot mutate read-only tensor",
                        )
                for named in request.kwargs:
                    if named.name in alias.write_kwargs and _arg_has_read_only(
                        named.value, session.read_only_handles
                    ):
                        context.abort(
                            grpc.StatusCode.FAILED_PRECONDITION,
                            f"{request.op}: cannot mutate read-only tensor via {named.name!r}",
                        )
                out_read_only = any(
                    idx in alias.view_positions and _arg_has_read_only(arg, session.read_only_handles)
                    for idx, arg in enumerate(request.args)
                ) or any(
                    named.name in alias.view_kwargs
                    and _arg_has_read_only(named.value, session.read_only_handles)
                    for named in request.kwargs
                )
                try:
                    with torch.no_grad():
                        raw_out = op_fn(*args, **kwargs)
                    encoded = encode_result(raw_out, session, read_only=out_read_only)
                except (TypeError, ValueError, IndexError) as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{request.op}: {e}")
                except RuntimeError as e:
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
                inputs: list[torch.Tensor] = []
                input_read_only: list[bool] = []
                for handle in request.input_handles:
                    h = int(handle)
                    tensor = session.tensors.get(h)
                    if tensor is None:
                        context.abort(
                            grpc.StatusCode.NOT_FOUND,
                            f"tensor handle {handle} not found in session {request.session_id!r}",
                        )
                    assert tensor is not None
                    inputs.append(tensor)
                    input_read_only.append(h in session.read_only_handles)
                try:
                    out_tensors = execute_function(fn, inputs, input_read_only)
                except PermissionError as e:
                    context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"function {label}: {e}")
                except (TypeError, ValueError, IndexError) as e:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"function {label}: {e}")
                except RuntimeError as e:
                    context.abort(grpc.StatusCode.INTERNAL, f"function {label}: {e}")
                if request.free_handles:
                    session.free_handles(list(request.free_handles))
                outputs = [
                    session.store_tensor(tensor, read_only=ro) for tensor, ro in out_tensors
                ]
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
        """Loads staged safetensors shards from the local blob directory into read-only handles."""
        with self._use_session(request.session_id, context) as session:
            if not self._blob_dir:
                context.abort(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "worker has no --blob-dir configured for loading staged model weights",
                )
            shards = [
                ShardSpec(sha256=shard.sha256, filename=shard.filename)
                for shard in request.shards
            ]
            try:
                loaded = self._weights.load_shards(
                    self._blob_dir,
                    shards,
                    list(request.names),
                    session.device,
                )
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            except (FileNotFoundError, KeyError) as e:
                context.abort(grpc.StatusCode.NOT_FOUND, str(e))
            except (OSError, RuntimeError) as e:
                context.abort(grpc.StatusCode.INTERNAL, str(e))

            with session.lock:
                if session.closed:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"session {session.session_id!r} not found")
                weights = [
                    worker_pb2.LoadedWeight(
                        name=name,
                        tensor=session.store_tensor(tensor, read_only=True),
                    )
                    for name, tensor in loaded
                ]
        return worker_pb2.LoadModelWeightsResponse(weights=weights)


def create_server(
    max_workers: int = 10,
    device: str = "",
    keep_alive_s: int = 3600,
    server_mtls: mtls.ServerMTLS | None = None,
    blob_dir: str = "",
) -> tuple[grpc.Server, TensorWorkerServicer]:
    """Creates a configured gRPC server with the TensorWorker and Health services."""
    servicer = TensorWorkerServicer(
        default_device=device,
        keep_alive_s=keep_alive_s,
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
        "--blob-dir",
        default="",
        help="directory holding content-addressed weight blobs staged by vxpu-agent",
    )
    args = parser.parse_args()

    server_mtls: mtls.ServerMTLS | None = (
        mtls.load_server_mtls(args.tls_dir) if args.tls_dir else None
    )
    server, servicer = create_server(
        device=args.device,
        keep_alive_s=args.keep_alive,
        server_mtls=server_mtls,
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
