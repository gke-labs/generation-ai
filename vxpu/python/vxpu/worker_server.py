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
gRPC API over the agent-assigned endpoint. Each session owns a table of tensors
on its target device (CUDA, XLA/TPU, or CPU) and executes torch.ops.aten
operators on demand under torch.no_grad().
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator, Sequence
from concurrent import futures
import contextlib
import ctypes
from dataclasses import dataclass, field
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

MAX_MESSAGE_BYTES: int = 1024 * 1024 * 1024

_OP_SEGMENT_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_]+$")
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


def resolve_aten_op(op_name: str) -> Callable[..., object]:
    """Resolves an operator named 'aten.<op>' or 'aten.<op>.<overload>' under torch.ops.aten."""
    parts = op_name.split(".")
    if len(parts) not in (2, 3) or parts[0] != "aten":
        raise ValueError(f"unsupported operator {op_name!r}; expected aten.<op> or aten.<op>.<overload>")
    for seg in parts[1:]:
        if not seg or not _OP_SEGMENT_RE.match(seg):
            raise ValueError(f"invalid operator segment {seg!r} in {op_name!r}")
    aten_ns: object = getattr(torch.ops, "aten")
    packet: object = getattr(aten_ns, parts[1], None)
    if not _is_op_packet(packet):
        raise ValueError(f"unknown aten operator {op_name!r}")
    if len(parts) == 2:
        return packet
    if parts[2] not in packet.overloads():
        raise ValueError(f"unknown aten overload {op_name!r}")
    overload: object = getattr(packet, parts[2], None)
    if not _is_op_overload(overload):
        raise ValueError(f"unknown aten overload {op_name!r}")
    return overload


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


def _is_object_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


@dataclass
class _Session:
    """Per-session tensor table bound to a single target device."""

    session_id: str
    device: torch.device
    tensors: dict[int, torch.Tensor] = field(default_factory=_new_tensor_table)
    next_handle: int = 1
    last_used: float = field(default_factory=time.monotonic)
    active_rpcs: int = 0
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def store_tensor(self, tensor: torch.Tensor) -> worker_pb2.TensorMeta:
        handle = self.next_handle
        self.next_handle += 1
        self.tensors[handle] = tensor
        return worker_pb2.TensorMeta(
            handle=handle,
            shape=list(tensor.shape),
            dtype=dtype_to_name(tensor.dtype),
            stride=list(tensor.stride()),
        )

    def free_handles(self, handles: Sequence[int]) -> int:
        freed = 0
        for handle in handles:
            if self.tensors.pop(int(handle), None) is not None:
                freed += 1
        return freed


def decode_arg(arg: worker_pb2.OpArg, session: _Session) -> object:
    """Decodes a proto OpArg into a Python or PyTorch value within session."""
    kind = arg.WhichOneof("kind")
    if kind == "tensor_handle":
        handle = int(arg.tensor_handle)
        tensor = session.tensors.get(handle)
        if tensor is None:
            raise KeyError(f"tensor handle {handle} not found in session {session.session_id!r}")
        return tensor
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
        return session.device if not arg.device_val else resolve_device(arg.device_val)
    if kind == "memory_format_val":
        return _lookup(_MEMORY_FORMATS, "memory_format", arg.memory_format_val)
    if kind == "layout_val":
        return _lookup(_LAYOUTS, "layout", arg.layout_val)
    if kind == "sequence_val":
        items = [decode_arg(item, session) for item in arg.sequence_val.items]
        return tuple(items) if arg.sequence_val.is_tuple else items
    raise ValueError("OpArg kind is not set")


def encode_result(value: object, session: _Session) -> worker_pb2.OpResult:
    """Encodes a PyTorch operator output into a proto OpResult, storing any tensors."""
    if value is None:
        return worker_pb2.OpResult(none_val=True)
    if isinstance(value, torch.Tensor):
        return worker_pb2.OpResult(tensor=session.store_tensor(value))
    if isinstance(value, bool):
        return worker_pb2.OpResult(bool_val=value)
    if isinstance(value, int):
        return worker_pb2.OpResult(int_val=value)
    if isinstance(value, float):
        return worker_pb2.OpResult(float_val=value)
    if isinstance(value, str):
        return worker_pb2.OpResult(string_val=value)
    if _is_object_tuple(value):
        items = [encode_result(item, session) for item in value]
        return worker_pb2.OpResult(
            sequence_val=worker_pb2.OpResultList(items=items, is_tuple=True)
        )
    if _is_object_list(value):
        items = [encode_result(item, session) for item in value]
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
    """Serves session-scoped remote tensor storage and aten execution over gRPC."""

    def __init__(self, default_device: str = "", keep_alive_s: int = 3600) -> None:
        if default_device:
            self._default_device: torch.device = resolve_device(default_device)
        elif torch.cuda.is_available():
            self._default_device = resolve_device("cuda")
        elif (xla_dev := _try_default_xla_device()) is not None:
            self._default_device = xla_dev
        else:
            self._default_device = torch.device("cpu")
        self._keep_alive_s: int = keep_alive_s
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
        """Closes a session, drops all live tensors, and reclaims device memory."""
        if not request.session_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")
        with self._lock:
            session = self._sessions.pop(request.session_id, None)
        if session is None:
            return worker_pb2.CloseSessionResponse(freed_tensors=0)
        with session.lock:
            session.closed = True
            freed = len(session.tensors)
            session.tensors.clear()
        _release_device_memory(session.device)
        return worker_pb2.CloseSessionResponse(freed_tensors=freed)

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
        """Executes a torch.ops.aten operator on session tensors under torch.no_grad()."""
        with self._use_session(request.session_id, context) as session:
            if not request.op:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "op is required")
            try:
                op_fn = resolve_aten_op(request.op)
            except ValueError as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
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
                try:
                    with torch.no_grad():
                        raw_out = op_fn(*args, **kwargs)
                    encoded = encode_result(raw_out, session)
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


def create_server(
    max_workers: int = 10,
    device: str = "",
    keep_alive_s: int = 3600,
    server_mtls: mtls.ServerMTLS | None = None,
) -> tuple[grpc.Server, TensorWorkerServicer]:
    """Creates a configured gRPC server with the TensorWorker and Health services."""
    servicer = TensorWorkerServicer(default_device=device, keep_alive_s=keep_alive_s)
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
    args = parser.parse_args()

    server_mtls: mtls.ServerMTLS | None = (
        mtls.load_server_mtls(args.tls_dir) if args.tls_dir else None
    )
    server, servicer = create_server(
        device=args.device,
        keep_alive_s=args.keep_alive,
        server_mtls=server_mtls,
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
