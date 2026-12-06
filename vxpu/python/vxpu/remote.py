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

"""TorchDispatchMode remote-GPU frontend for vXPU passthrough execution."""

from __future__ import annotations

import atexit
import collections
from collections.abc import Callable, Generator, Mapping
import contextlib
import threading
from typing import Any, TypeGuard

import grpc
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from . import client, plan, server_target, worker_pb2, worker_pb2_grpc, worker_server

_REMOTE_DEVICE = torch.device("cuda", 0)
_FREE_BATCH_LIMIT = 64
_GRPC_OPTIONS = [
    ("grpc.max_send_message_length", worker_server.MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", worker_server.MAX_MESSAGE_BYTES),
    ("grpc.keepalive_time_ms", 60000),
    ("grpc.keepalive_timeout_ms", 20000),
    ("grpc.keepalive_permit_without_calls", 1),
]
_active_lock = threading.Lock()
_active_session: RemoteSession | None = None


def _to_device(value: object) -> torch.device | None:
    if value is None or isinstance(value, torch.device):
        return value
    if isinstance(value, str):
        return torch.device(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return torch.device("cuda", value)
    raise TypeError(f"unsupported device argument {value!r}")


def _check_cuda(value: object) -> bool:
    dev = _to_device(value) if isinstance(value, (torch.device, str)) else None
    if dev is None or dev.type != "cuda":
        return False
    if dev.index not in (None, 0):
        raise ValueError(f"remote CUDA device index {dev.index} out of range (available: 1)")
    return True


def _is_seq(value: object) -> TypeGuard[tuple[object, ...] | list[object]]:
    return isinstance(value, (tuple, list))


def _find_session(value: object) -> RemoteSession | None:
    if isinstance(value, RemoteTensor):
        return value.session
    if _is_seq(value):
        for item in value:
            if (found := _find_session(item)) is not None:
                return found
    return None


def _parse_to_args(
    args: tuple[object, ...], kwargs: Mapping[str, object]
) -> tuple[torch.device | None, torch.dtype | None, bool, torch.memory_format | None]:
    kw, pos = dict(kwargs), list(args)
    copy = bool(kw.pop("copy", False))
    if len(pos) >= 3 and isinstance(pos[0], (torch.dtype, torch.Tensor)):
        copy, pos = copy or bool(pos[2]), pos[:2]
    elif len(pos) >= 4:
        copy, pos = copy or bool(pos[3]), pos[:3]
    parse_to: Callable[..., tuple[torch.device | None, torch.dtype | None, bool, torch.memory_format | None]] = (
        getattr(getattr(torch._C, "_nn"), "_parse_to")  # pyright: ignore[reportPrivateUsage]
    )
    device, dtype, _, mf = parse_to(*pos, **kw)
    return device, dtype, copy, mf


def _transfer(
    session: RemoteSession,
    tensor: torch.Tensor,
    device: torch.device | None,
    dtype: torch.dtype | None,
    copy: bool,
    mf: torch.memory_format | None,
) -> torch.Tensor | None:
    if isinstance(tensor, RemoteTensor) and device is not None and device.type == "cpu":
        cpu_t = tensor.session.get_tensor(tensor)
        if dtype is not None and cpu_t.dtype != dtype:
            cpu_t = cpu_t.to(dtype=dtype)
        return cpu_t.to(memory_format=mf) if mf is not None else cpu_t
    if device is not None and device.type == "cuda":
        _check_cuda(device)
    elif not (isinstance(tensor, RemoteTensor) and device is None):
        return None
    if isinstance(tensor, RemoteTensor):
        remote = tensor if tensor.session is session else session.put_tensor(tensor.session.get_tensor(tensor))
    else:
        remote = session.put_tensor(tensor)
    needs_mf = mf is not None and mf != torch.preserve_format
    if not (copy or (dtype is not None and remote.dtype != dtype) or needs_mf):
        return remote
    op_kw: dict[str, object] = {k: v for k, v in (("dtype", dtype), ("memory_format", mf if needs_mf else None)) if v is not None}
    out = session.run_op("aten._to_copy.default", (remote,), op_kw)
    assert isinstance(out, RemoteTensor)
    return out


def _encode_arg(value: object, session: RemoteSession, temp_tensors: list[RemoteTensor]) -> worker_pb2.OpArg:
    if isinstance(value, RemoteTensor):
        if value.session is not session:
            raise RuntimeError("cannot mix RemoteTensors from different sessions")
        return worker_pb2.OpArg(tensor_handle=value.handle)
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError(f"Expected all tensors on the same device, got {value.device} and {_REMOTE_DEVICE}")
        temp_tensors.append(session.put_tensor(value))
        return worker_pb2.OpArg(tensor_handle=temp_tensors[-1].handle)
    if value is None:
        return worker_pb2.OpArg(none_val=True)
    if isinstance(value, bool):
        return worker_pb2.OpArg(bool_val=value)
    if isinstance(value, int):
        return worker_pb2.OpArg(int_val=value)
    if isinstance(value, float):
        return worker_pb2.OpArg(float_val=value)
    if isinstance(value, str):
        return worker_pb2.OpArg(string_val=value)
    if isinstance(value, torch.dtype):
        return worker_pb2.OpArg(dtype_val=worker_server.dtype_to_name(value))
    if isinstance(value, torch.device):
        return worker_pb2.OpArg(device_val="" if _check_cuda(value) else str(value))
    if isinstance(value, (torch.memory_format, torch.layout)):
        key = "memory_format_val" if isinstance(value, torch.memory_format) else "layout_val"
        return worker_pb2.OpArg(**{key: str(value).removeprefix("torch.")})  # pyright: ignore[reportArgumentType]
    if _is_seq(value):
        items = [_encode_arg(item, session, temp_tensors) for item in value]
        return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=items, is_tuple=isinstance(value, tuple)))
    raise TypeError(f"unsupported remote ATen argument type {type(value).__name__}")


def _decode_result(result: worker_pb2.OpResult, session: RemoteSession) -> object:
    kind = result.WhichOneof("kind")
    if kind == "tensor":
        return RemoteTensor.from_meta(session, result.tensor)
    if kind == "sequence_val":
        items = [_decode_result(item, session) for item in result.sequence_val.items]
        return tuple(items) if result.sequence_val.is_tuple else items
    if kind == "none_val":
        return None
    if kind in ("bool_val", "int_val", "float_val", "string_val"):
        return getattr(result, kind)
    raise ValueError("OpResult kind is not set")


def _mutated_target(func: object, args: tuple[object, ...], kwargs: Mapping[str, object]) -> RemoteTensor | None:
    if isinstance(out_kw := kwargs.get("out"), RemoteTensor):
        return out_kw
    if not (args and isinstance(args[0], RemoteTensor) and isinstance(func, torch._ops.OpOverload)):  # pyright: ignore[reportPrivateUsage]
        return None
    schema = func._schema  # pyright: ignore[reportPrivateUsage]
    alias = schema.arguments[0].alias_info if schema.is_mutable and schema.arguments else None
    return args[0] if alias is not None and alias.is_write else None


def _dispatch_to(
    session: RemoteSession, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> torch.Tensor | None:
    if not (args and isinstance(args[0], torch.Tensor)):
        return None
    dev: object = None
    dt: object = None
    copy = False
    mf: object = None
    if func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype_layout):
        dev, dt, mf = kwargs.get("device"), kwargs.get("dtype"), kwargs.get("memory_format")
        copy = True if func == torch.ops.aten._to_copy.default else bool(kwargs.get("copy", False))
    elif func == torch.ops.aten.to.device and len(args) >= 3:
        dev, dt = args[1], args[2]
        copy = bool(args[4] if len(args) > 4 else kwargs.get("copy", False))
        mf = args[5] if len(args) > 5 else kwargs.get("memory_format")
    elif func == torch.ops.aten.to.dtype and len(args) >= 2:
        dt = args[1]
        copy = bool(args[3] if len(args) > 3 else kwargs.get("copy", False))
        mf = args[4] if len(args) > 4 else kwargs.get("memory_format")
    elif func == torch.ops.aten.to.other and len(args) >= 2 and isinstance(args[1], torch.Tensor):
        dev, dt = args[1].device, args[1].dtype
        copy = bool(args[3] if len(args) > 3 else kwargs.get("copy", False))
        mf = args[4] if len(args) > 4 else kwargs.get("memory_format")
    else:
        return None
    return _transfer(
        session,
        args[0],
        dev if isinstance(dev, torch.device) else None,
        dt if isinstance(dt, torch.dtype) else None,
        copy,
        mf if isinstance(mf, torch.memory_format) else None,
    )


def _dispatch_like_to_cuda(
    session: RemoteSession, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> object | None:
    if not (args and isinstance(args[0], torch.Tensor) and not isinstance(args[0], RemoteTensor)):
        return None
    target_dev = kwargs.get("device")
    if not (isinstance(target_dev, torch.device) and target_dev.type == "cuda"):
        return None
    _check_cuda(target_dev)
    src = args[0]
    dt = kwargs.get("dtype")
    op_kw: dict[str, object] = {"dtype": dt if isinstance(dt, torch.dtype) else src.dtype, "device": target_dev}
    if func == torch.ops.aten.empty_like.default:
        mf = kwargs.get("memory_format")
        if isinstance(mf, torch.memory_format) and mf != torch.preserve_format:
            op_kw["memory_format"] = mf
        return session.run_op("aten.empty.memory_format", (list(src.shape),), op_kw)
    if func == torch.ops.aten.zeros_like.default:
        return session.run_op("aten.zeros.default", (list(src.shape),), op_kw)
    if func == torch.ops.aten.ones_like.default:
        return session.run_op("aten.ones.default", (list(src.shape),), op_kw)
    if func == torch.ops.aten.full_like.default and len(args) >= 2:
        return session.run_op("aten.full.default", (list(src.shape), args[1]), op_kw)
    return None


def _dispatch_aten(session: RemoteSession, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
    if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default) and args and isinstance(args[0], RemoteTensor):
        return RemoteTensor(args[0].handle_ref, tuple(args[0].shape), args[0].dtype)
    if (moved := _dispatch_to(session, func, args, kwargs)) is not None:
        return moved
    if (created := _dispatch_like_to_cuda(session, func, args, kwargs)) is not None:
        return created
    if func == torch.ops.aten.copy_.default and len(args) >= 2:
        dst, src = args[0], args[1]
        if isinstance(dst, torch.Tensor) and not isinstance(dst, RemoteTensor) and isinstance(src, RemoteTensor):
            return func(dst, src.session.get_tensor(src), *args[2:], **dict(kwargs))
        if isinstance(dst, RemoteTensor) and isinstance(src, torch.Tensor) and not isinstance(src, RemoteTensor):
            session.run_op("aten.copy_.default", (dst, session.put_tensor(src), *args[2:]), kwargs, mutated_target=dst)
            return dst
    if isinstance(target_dev := kwargs.get("device"), torch.device) and target_dev.type != "cuda":
        # Factory-like ops targeting CPU/meta execute locally via meta stubs.
        local_args = tuple(torch.empty(a.shape, dtype=a.dtype, device="meta") if isinstance(a, RemoteTensor) else a for a in args)
        return func(*local_args, **dict(kwargs))
    return session.run_op(str(func), args, kwargs, mutated_target=_mutated_target(func, args, kwargs))


class _Handle:
    __slots__ = ("session", "handle")

    def __init__(self, session: RemoteSession, handle: int) -> None:
        self.session, self.handle = session, handle

    def __del__(self) -> None:
        self.session.enqueue_free(self.handle)


class RemoteTensor(torch.Tensor):
    """Tensor subclass holding a remote worker handle, shape, and dtype."""

    handle_ref: _Handle
    handle: int
    session: RemoteSession

    @staticmethod
    def __new__(
        cls: type[RemoteTensor], handle_ref: _Handle, shape: tuple[int, ...], dtype: torch.dtype, requires_grad: bool = False
    ) -> RemoteTensor:
        # Back with "meta" storage so C++ indexing never opens a local CUDA DeviceGuard on CPU-only hosts.
        make_sub: Callable[..., RemoteTensor] = getattr(torch.Tensor, "_make_wrapper_subclass")
        tensor = make_sub(cls, shape, dtype=dtype, device="meta", requires_grad=requires_grad)
        tensor.handle_ref, tensor.handle, tensor.session = handle_ref, handle_ref.handle, handle_ref.session
        return tensor

    @property
    def device(self) -> torch.device:  # pyright: ignore[reportIncompatibleVariableOverride]
        return _REMOTE_DEVICE

    @property
    def is_cuda(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return True

    @property
    def is_meta(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return False

    @classmethod
    def from_meta(cls, session: RemoteSession, meta: worker_pb2.TensorMeta) -> RemoteTensor:
        return cls(_Handle(session, int(meta.handle)), tuple(int(d) for d in meta.shape), worker_server.resolve_dtype(meta.dtype))

    def __repr__(self, *, tensor_contents: object = None) -> str:
        del tensor_contents
        return f"RemoteTensor(shape={list(self.shape)}, dtype={self.dtype}, device='{self.device}', handle={self.handle})"

    @classmethod
    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        session = _find_session(args) or _find_session(tuple(kw.values()))
        return NotImplemented if session is None else _dispatch_aten(session, func, args, kw)


class _RemoteFunctionMode(TorchFunctionMode):
    def __init__(self, session: RemoteSession) -> None:
        super().__init__()
        self._session = session

    def __torch_function__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw, first = dict(kwargs) if kwargs else {}, args[0] if args else None
        if func is torch.Tensor.to and isinstance(first, torch.Tensor):
            dev, dt, copy, mf = _parse_to_args(args[1:], kw)
            if (moved := _transfer(self._session, first, dev, dt, copy, mf)) is not None:
                return moved
        if func is torch.Tensor.cuda and isinstance(first, torch.Tensor):
            dev = _to_device(args[1] if len(args) >= 2 else kw.get("device")) or _REMOTE_DEVICE
            mf = kw.get("memory_format")
            return _transfer(self._session, first, dev, None, False, mf if isinstance(mf, torch.memory_format) else None)
        if func is torch.Tensor.cpu and isinstance(first, RemoteTensor):
            return first.session.get_tensor(first)
        if func is torch.Tensor.numpy and isinstance(first, RemoteTensor):
            return first.session.get_tensor(first).numpy(*args[1:], **kw)
        if func is getattr(torch.Tensor, "tolist") and isinstance(first, RemoteTensor):
            tolist_fn: Callable[[], object] = getattr(first.session.get_tensor(first), "tolist")
            return tolist_fn()
        if func in (torch.tensor, torch.as_tensor) and _check_cuda(kw.get("device")):
            if isinstance(first, RemoteTensor):
                dt = kw.get("dtype")
                return _transfer(self._session, first, _REMOTE_DEVICE, dt if isinstance(dt, torch.dtype) else None, func is torch.tensor, None)
            kw["device"] = "cpu"
            return self._session.put_tensor(func(*args, **kw))
        if func is torch.nn.functional.scaled_dot_product_attention and (_find_session(args) or _find_session(tuple(kw.values()))) is self._session:
            return self._session.run_op("aten.scaled_dot_product_attention.default", args, kw)
        return func(*args, **kw)


class _RemoteDispatchMode(TorchDispatchMode):
    def __init__(self, session: RemoteSession) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._session = session

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        if _find_session(args) is not None or _find_session(tuple(kw.values())) is not None or _check_cuda(kw.get("device")):
            return _dispatch_aten(self._session, func, args, kw)
        return func(*args, **kw)


@contextlib.contextmanager
def _cuda_shim(session: RemoteSession) -> Generator[None, None, None]:
    """Installs a narrowly scoped, reversible torch.cuda shim on GPU-less hosts only."""
    if torch.cuda.is_available():
        yield
        return

    def _set_dev(device: object = None) -> None:
        if device is not None:
            _check_cuda(_to_device(device))

    class _RemoteCudaDevice:
        def __init__(self, device: object = None) -> None:
            _set_dev(device)
            self.idx = 0

        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            del exc

    def _noop_sync(device: object = None) -> None:
        del device

    def _name(device: object = None) -> str:
        _set_dev(device)
        return f"vXPU Remote ({session.remote_device})"

    class _RemoteDeviceProperties:
        def __init__(self, name: str) -> None:
            self.name = name
            self.major = 0
            self.minor = 0
            self.total_memory = 0
            self.multi_processor_count = 0

    def _props(device: object = None) -> _RemoteDeviceProperties:
        return _RemoteDeviceProperties(_name(device))

    overrides: dict[str, object] = {
        "_lazy_init": lambda: None, "is_available": lambda: True, "is_initialized": lambda: True,
        "device_count": lambda: 1, "current_device": lambda: 0, "set_device": _set_dev,
        "device": _RemoteCudaDevice, "synchronize": _noop_sync, "empty_cache": session.flush_frees,
        "get_device_name": _name, "get_device_properties": _props,
    }
    saved = {k: getattr(torch.cuda, k) for k in overrides}
    for k, v in overrides.items():
        setattr(torch.cuda, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(torch.cuda, k, v)


class RemoteSession:
    """Manages a TensorWorker gRPC session and active PyTorch dispatch modes."""

    def __init__(self, router: str, device: str, target: str, namespace: str, timeout: float) -> None:
        self._timeout = timeout
        self._forward: client.PortForward | None = None
        spec = server_target.resolve_server_spec(router)
        if spec:
            address, self._forward = client.open_server_target(
                server_target.parse_server_target(spec)
            )
        else:
            self._forward = client.PortForward(target, namespace=namespace or None)
            try:
                address = self._forward.start()
            except RuntimeError as e:
                raise RuntimeError(
                    "no vxpu-router reachable: pass router='host:port', "
                    "set VXPU_SERVER, or run `vxpu up`"
                ) from e
        self.router_address = address
        self._pending_frees: collections.deque[int] = collections.deque()
        self._closed, self._stack = False, contextlib.ExitStack()
        channel: grpc.Channel | None = None
        try:
            channel = grpc.insecure_channel(address, options=_GRPC_OPTIONS)
            self._channel = channel
            self._stub = worker_pb2_grpc.TensorWorkerStub(channel)
        except BaseException:
            try:
                if channel is not None:
                    channel.close()
            finally:
                if self._forward is not None:
                    forward = self._forward
                    self._forward = None
                    forward.stop()
            raise
        try:
            resp = self._stub.CreateSession(worker_pb2.CreateSessionRequest(device=device), timeout=timeout)
            self.session_id, self.remote_device = resp.session_id, resp.device
            for ctx in (
                plan.override_env("USE_HUB_KERNELS", "0"),
                _cuda_shim(self),
                _RemoteDispatchMode(self),
                _RemoteFunctionMode(self),
            ):
                self._stack.enter_context(ctx)
        except BaseException:
            self.close()
            raise

    def _require_open(self, flush: bool = True) -> None:
        if self._closed:
            raise RuntimeError("remote session is closed")
        if flush and len(self._pending_frees) >= _FREE_BATCH_LIMIT:
            self.flush_frees()

    def enqueue_free(self, handle: int) -> None:
        if not self._closed:
            self._pending_frees.append(handle)

    def _drain_frees(self) -> list[int]:
        handles: list[int] = []
        while True:
            try:
                handles.append(self._pending_frees.popleft())
            except IndexError:
                return handles

    def flush_frees(self) -> int:
        if self._closed or not (handles := self._drain_frees()):
            return 0
        try:
            req = worker_pb2.FreeTensorsRequest(session_id=self.session_id, handles=handles)
            return int(self._stub.FreeTensors(req, timeout=self._timeout).freed_count)
        except BaseException:
            if not self._closed:
                self._pending_frees.extend(handles)
            raise

    def put_tensor(self, tensor: torch.Tensor) -> RemoteTensor:
        self._require_open()
        req = worker_pb2.PutTensorRequest(
            session_id=self.session_id, shape=list(tensor.shape),
            dtype=worker_server.dtype_to_name(tensor.dtype), data=worker_server.tensor_to_bytes(tensor),
        )
        return RemoteTensor.from_meta(self, self._stub.PutTensor(req, timeout=self._timeout).tensor)

    def get_tensor(self, tensor: RemoteTensor) -> torch.Tensor:
        self._require_open()
        resp = self._stub.GetTensor(worker_pb2.GetTensorRequest(session_id=self.session_id, handle=tensor.handle), timeout=self._timeout)
        return worker_server.bytes_to_tensor(resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu"))

    def run_op(
        self, op_name: str, args: tuple[object, ...], kwargs: Mapping[str, object], mutated_target: RemoteTensor | None = None
    ) -> object:
        self._require_open(flush=False)
        temp_tensors: list[RemoteTensor] = []
        enc_args = [_encode_arg(item, self, temp_tensors) for item in args]
        enc_kwargs = [worker_pb2.NamedOpArg(name=k, value=_encode_arg(v, self, temp_tensors)) for k, v in kwargs.items()]
        free_handles = self._drain_frees()
        try:
            req = worker_pb2.RunOpRequest(
                session_id=self.session_id, op=op_name, args=enc_args, kwargs=enc_kwargs, free_handles=free_handles
            )
            resp = self._stub.RunOp(req, timeout=self._timeout)
        except BaseException:
            if free_handles and not self._closed:
                self._pending_frees.extend(free_handles)
            raise
        del temp_tensors
        decoded = _decode_result(resp.result, self)
        if (
            mutated_target is not None and isinstance(decoded, RemoteTensor)
            and tuple(decoded.shape) == tuple(mutated_target.shape) and decoded.dtype == mutated_target.dtype
        ):
            return mutated_target
        return decoded

    def close(self) -> None:
        global _active_session
        self._stack.close()
        if self._closed:
            return
        self._closed = True
        self._pending_frees.clear()
        with _active_lock:
            if _active_session is self:
                _active_session = None
        try:
            if hasattr(self, "session_id"):
                self._stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=self.session_id), timeout=min(self._timeout, 30.0))
        except grpc.RpcError:
            pass
        finally:
            try:
                self._channel.close()
            finally:
                if self._forward is not None:
                    forward = self._forward
                    self._forward = None
                    forward.stop()

    def __enter__(self) -> RemoteSession:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()


def enable(
    router: str = "", device: str = "", target: str = "pod/vxpu-router", namespace: str = "", timeout: float = 300.0
) -> RemoteSession:
    """Opens a remote TensorWorker session and activates PyTorch dispatch."""
    global _active_session
    disable()
    session = RemoteSession(router=router, device=device, target=target, namespace=namespace, timeout=timeout)
    with _active_lock:
        _active_session = session
    return session


def disable() -> None:
    """Deactivates the active remote GPU session and restores local PyTorch."""
    with _active_lock:
        session = _active_session
    if session is not None:
        session.close()


def active_session() -> RemoteSession | None:
    """Returns the active RemoteSession, or None when disabled."""
    with _active_lock:
        return _active_session


atexit.register(disable)
