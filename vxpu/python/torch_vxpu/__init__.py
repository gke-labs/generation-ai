# pyright: strict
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

"""Exploratory C++ PrivateUse1 backend prototype for vxpu.

Registers ``vxpu`` as a native PyTorch ``PrivateUse1`` device backed by remote
``TensorWorker`` handles. Registration is explicit (via ``register()``,
``connect()``, or ``use_session()``) so importing this package does not mutate
process-global PyTorch device state or modify default ``vxpu.remote`` behavior.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import itertools
import math
import os
import queue
import threading
import time
import weakref
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from types import ModuleType, TracebackType
from typing import Any, Protocol, TypeGuard, cast

import grpc
import torch
from torch.utils.backend_registration import (
    generate_methods_for_privateuse1_backend,
    rename_privateuse1_backend,
)

from vxpu import client, plan, remote, server_target, worker_pb2, worker_pb2_grpc, worker_server
from vxpu.remote import SavedArtifact, SessionStats

_CPP_SOURCE: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_C.cpp")

# Disjoint upper-half client handle ranges:
# - RemoteSession uses [2^63, 2^63 + 2^61).
# - _C.cpp uses [2^63, ...) when owned and [2^63 + 2^61, 2^63 + 2^62) when attached.
# - Python stream frames (StreamPutTensor and StreamCallFunction) use
#   [2^63 + 2^62, 2^64) monotonically across attachments.
_DEFAULT_CLIENT_HANDLE_START: int = 1 << 63
_SHARED_SESSION_HANDLE_START: int = (1 << 63) + (1 << 61)
_STREAM_HANDLE_START: int = (1 << 63) + (1 << 62)
_MAX_STREAM_INTERNED_OPS: int = 4096
# _put_tensor and _get_tensor split transfers larger than 512 MiB into
# element-aligned chunks so gRPC payloads stay below
# worker_server.MAX_MESSAGE_BYTES.
_MAX_TENSOR_CHUNK_BYTES: int = 512 * 1024 * 1024
_STATUS_CODE_NAMES: dict[int, str] = {
    int(code.value[0]): code.name for code in grpc.StatusCode
}
_GRPC_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", worker_server.MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", worker_server.MAX_MESSAGE_BYTES),
)

# Maps PyTorch dtype to c10::ScalarType enum integer values for _C.wrap_handle.
_DTYPE_TO_SCALAR_TYPE_INT: dict[torch.dtype, int] = {
    torch.uint8: 0,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float16: 5,
    torch.float32: 6,
    torch.float64: 7,
    torch.complex32: 8,
    torch.complex64: 9,
    torch.complex128: 10,
    torch.bool: 11,
    torch.bfloat16: 15,
    torch.float8_e5m2: 23,
    torch.float8_e4m3fn: 24,
}
_SCALAR_TYPE_INT_TO_DTYPE: dict[int, torch.dtype] = {
    val: dtype for dtype, val in _DTYPE_TO_SCALAR_TYPE_INT.items()
}


StaticTensorMeta = tuple[tuple[int, ...], tuple[int, ...], torch.dtype]
_TaggedArg = tuple[object, ...]
_QueuedOp = tuple[
    str,
    list[_TaggedArg],
    list[tuple[str, _TaggedArg]],
    list[int],
    list[int],
]
_InternalOp = tuple[
    str,
    Sequence[worker_pb2.OpArg],
    Sequence[worker_pb2.NamedOpArg],
    Sequence[int],
]


def _int_list_arg(values: Sequence[int]) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(
        sequence_val=worker_pb2.OpArgList(
            items=[worker_pb2.OpArg(int_val=v) for v in values]
        )
    )


def _slice_1d_op(tensor_handle: int, start: int, end: int, out_handle: int) -> _InternalOp:
    return (
        "aten.slice.Tensor",
        [
            worker_pb2.OpArg(tensor_handle=tensor_handle),
            worker_pb2.OpArg(int_val=0),
            worker_pb2.OpArg(int_val=start),
            worker_pb2.OpArg(int_val=end),
            worker_pb2.OpArg(int_val=1),
        ],
        [],
        [out_handle],
    )


class _NativeExt(Protocol):
    def set_callbacks(
        self,
        put_tensor: Callable[[torch.Tensor], int],
        get_tensor: Callable[[int, int], torch.Tensor],
        flush_ops: Callable[[list[_QueuedOp], list[int]], None],
        run_op_sync: Callable[[str, list[_TaggedArg], list[tuple[str, _TaggedArg]]], object],
        free_tensors: Callable[[list[int]], None],
        sync_fn: Callable[[], None],
        next_handle: int,
        flush_stream_frames: Callable[[list[bytes]], None] | None = None,
        max_stream_interned_ops: int = _MAX_STREAM_INTERNED_OPS,
        get_tensor_async: Callable[[int, torch.Tensor, int, int], bool] | None = None,
        record_event: Callable[[], int] | None = None,
        query_event: Callable[[int], bool] | None = None,
        sync_event: Callable[[int], None] | None = None,
    ) -> None: ...
    def clear_callbacks(self) -> list[int]: ...
    def flush(self) -> None: ...
    def empty_cache(self) -> None: ...
    def sync(self) -> None: ...
    def get_handle(self, tensor: torch.Tensor) -> int: ...
    def wrap_handle(
        self,
        handle: int,
        sizes: list[int],
        strides: list[int],
        dtype_int: int,
    ) -> torch.Tensor: ...
    def stats(self) -> dict[str, int]: ...
    def reset_stats(self) -> None: ...
    def set_batch_limit(self, limit: int) -> None: ...
    def set_stream_max_interned_ops(self, limit: int) -> None: ...
    def stream_interned_op_count(self) -> int: ...
    def encode_stream_frames_for_test(
        self,
        ops: list[_QueuedOp],
        op_ids: list[int],
        batch_frees: list[int],
        interns: list[tuple[int, str]],
    ) -> list[bytes]: ...
    def next_client_handle(self) -> int: ...


_init_lock = threading.Lock()
_ext: _NativeExt | None = None
_registered: bool = False
_active_session: VxpuSession | None = None
_next_shared_handle: int = _SHARED_SESSION_HANDLE_START
_stream_handle_counter: Iterator[int] = itertools.count(_STREAM_HANDLE_START)


def _load_extension() -> _NativeExt:
    global _ext
    if _ext is not None:
        return _ext
    with _init_lock:
        if _ext is not None:
            return _ext
        import torch.utils.cpp_extension as cpp_extension

        loader: Any = cpp_extension
        mod: _NativeExt = loader.load(
            name="_torch_vxpu_C",
            sources=[_CPP_SOURCE],
            extra_cflags=["-O3"],
            verbose=False,
        )
        _ext = mod
        return mod


class _VxpuDeviceModule:
    """Device module registered at torch.vxpu via torch._register_device_module."""

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def is_initialized() -> bool:
        return _registered

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def set_device(device: int | torch.device | str) -> None:
        if isinstance(device, bool):
            raise TypeError(f"expected int, str, or torch.device, got bool: {device!r}")
        if isinstance(device, int):
            d = torch.device("vxpu", device)
        else:
            d = torch.device(device)
        if d.type != "vxpu" or d.index not in (0, None):
            raise ValueError(f"torch_vxpu prototype supports only vxpu:0, got {device!r}")

    @staticmethod
    def synchronize(device: int | torch.device | str | None = None) -> None:
        del device
        synchronize()

    @staticmethod
    def empty_cache() -> None:
        empty_cache()

    @staticmethod
    def manual_seed(seed: int) -> None:
        del seed

    @staticmethod
    def manual_seed_all(seed: int) -> None:
        del seed

    @staticmethod
    def get_rng_state(device: int | torch.device | str = 0) -> torch.Tensor:
        del device
        return torch.zeros(8, dtype=torch.uint8)

    @staticmethod
    def set_rng_state(new_state: torch.Tensor, device: int | torch.device | str = 0) -> None:
        del new_state, device

    @staticmethod
    def _is_in_bad_fork() -> bool:
        return False

    @staticmethod
    def get_amp_supported_dtype() -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]


def _make_device_module() -> ModuleType:
    mod = ModuleType("torch.vxpu")
    for name in (
        "is_available",
        "is_initialized",
        "device_count",
        "current_device",
        "set_device",
        "synchronize",
        "empty_cache",
        "manual_seed",
        "manual_seed_all",
        "get_rng_state",
        "set_rng_state",
        "_is_in_bad_fork",
        "get_amp_supported_dtype",
    ):
        setattr(mod, name, getattr(_VxpuDeviceModule, name))
    return mod


def ensure_registered() -> _NativeExt:
    """Compiles (if needed), loads _C, and registers the vxpu PrivateUse1 device."""
    global _registered
    ext = _load_extension()
    if _registered:
        return ext
    with _init_lock:
        if _registered:
            return ext
        rename_privateuse1_backend("vxpu")
        generate_methods_for_privateuse1_backend(
            for_tensor=True,
            for_module=True,
            for_packed_sequence=False,
            for_storage=False,
        )
        torch._register_device_module("vxpu", _make_device_module())  # pyright: ignore[reportPrivateUsage]
        _registered = True
    return ext


def register() -> None:
    """Explicitly registers the vxpu PrivateUse1 device backend."""
    ensure_registered()


def _as_int(val: object) -> int:
    assert isinstance(val, int)
    return val


def _as_float(val: object) -> float:
    assert isinstance(val, (int, float))
    return float(val)


def _is_object_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_tagged_arg(val: object) -> TypeGuard[_TaggedArg]:
    return isinstance(val, tuple)


def _encode_tagged_arg(item: _TaggedArg) -> worker_pb2.OpArg:
    tag = _as_int(item[0])
    if tag == 0:
        return worker_pb2.OpArg(none_val=True)
    if tag == 1:
        return worker_pb2.OpArg(bool_val=bool(item[1]))
    if tag == 2:
        return worker_pb2.OpArg(int_val=_as_int(item[1]))
    if tag == 3:
        return worker_pb2.OpArg(float_val=_as_float(item[1]))
    if tag == 4:
        return worker_pb2.OpArg(string_val=str(item[1]))
    if tag == 5:
        return worker_pb2.OpArg(dtype_val=str(item[1]))
    if tag == 6:
        return worker_pb2.OpArg(device_val=str(item[1]))
    if tag == 7:
        return worker_pb2.OpArg(memory_format_val=str(item[1]))
    if tag == 8:
        return worker_pb2.OpArg(layout_val=str(item[1]))
    if tag == 9:
        return worker_pb2.OpArg(tensor_handle=_as_int(item[1]))
    if tag == 10:
        is_tuple = bool(item[1])
        raw_items = item[2]
        assert _is_object_list(raw_items)
        seq_items: list[worker_pb2.OpArg] = []
        for sub in raw_items:
            assert _is_tagged_arg(sub)
            seq_items.append(_encode_tagged_arg(sub))
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(
                is_tuple=is_tuple,
                items=seq_items,
            )
        )
    raise ValueError(f"unknown C++ encoded arg tag: {tag}")


def _encode_op_args(
    raw_args: Sequence[_TaggedArg],
    raw_kwargs: Sequence[tuple[str, _TaggedArg]],
) -> tuple[list[worker_pb2.OpArg], list[worker_pb2.NamedOpArg]]:
    return (
        [_encode_tagged_arg(a) for a in raw_args],
        [worker_pb2.NamedOpArg(name=k, value=_encode_tagged_arg(v)) for k, v in raw_kwargs],
    )


def _contiguous_strides(shape: Sequence[int]) -> list[int]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(int(shape[i]), 1)
    return strides


def _resolve_static_output_meta(
    output_meta: Sequence[StaticTensorMeta],
) -> list[tuple[list[int], list[int], int]] | None:
    """Validates static (shape, stride, dtype) entries for StreamCallFunction wrapping."""
    resolved: list[tuple[list[int], list[int], int]] = []
    for shape, strides, dtype in output_meta:
        scalar_type = _DTYPE_TO_SCALAR_TYPE_INT.get(dtype)
        if scalar_type is None or len(shape) != len(strides):
            return None
        dims: list[int] = []
        for dim in shape:
            if isinstance(dim, bool) or dim < 0:
                return None
            dims.append(int(dim))
        stride_vals: list[int] = []
        for stride in strides:
            if isinstance(stride, bool) or stride < 0:
                return None
            stride_vals.append(int(stride))
        resolved.append((dims, stride_vals, scalar_type))
    return resolved


def _decode_op_result_to_tagged(res: worker_pb2.OpResult) -> object:
    kind = res.WhichOneof("kind")
    if kind is None or kind == "none_val":
        return (0, None)
    if kind == "bool_val":
        return (1, bool(res.bool_val))
    if kind == "int_val":
        return (2, int(res.int_val))
    if kind == "float_val":
        return (3, float(res.float_val))
    if kind == "string_val":
        return (4, str(res.string_val))
    if kind == "tensor":
        meta = res.tensor
        shape = [int(d) for d in meta.shape]
        strides = [int(s) for s in meta.stride] if meta.stride else _contiguous_strides(shape)
        dtype = worker_server.resolve_dtype(meta.dtype)
        return (5, int(meta.handle), shape, strides, _DTYPE_TO_SCALAR_TYPE_INT[dtype])
    if kind == "sequence_val":
        items = [_decode_op_result_to_tagged(item) for item in res.sequence_val.items]
        return (6, bool(res.sequence_val.is_tuple), items)
    raise ValueError(f"unsupported OpResult kind: {kind!r}")


class TensorStreamError(RuntimeError):
    """Raised when TensorWorker reports a StreamErrorReply or stream failure."""

    def __init__(
        self,
        message: str,
        *,
        code: int = 0,
        frame_index: int = 0,
        request_id: int = 0,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.frame_index = frame_index
        self.request_id = request_id


class _StreamCall(Iterator[worker_pb2.StreamResponse], Protocol):
    def cancel(self) -> bool: ...


class _PendingRequest:
    __slots__ = ("send_seq", "wants_reply", "dst", "expected_dtype", "response")

    def __init__(
        self,
        send_seq: int,
        *,
        wants_reply: bool = False,
        dst: torch.Tensor | None = None,
        expected_dtype: torch.dtype | None = None,
    ) -> None:
        self.send_seq = send_seq
        self.wants_reply = wants_reply
        self.dst = dst
        self.expected_dtype = expected_dtype
        self.response: worker_pb2.StreamResponse | None = None


def _format_stream_error(err: worker_pb2.StreamErrorReply) -> TensorStreamError:
    code = int(err.code)
    name = _STATUS_CODE_NAMES.get(code, str(code))
    return TensorStreamError(
        f"TensorStream error ({name}, frame={err.frame_index}, request_id={err.request_id}): {err.message}",
        code=code,
        frame_index=int(err.frame_index),
        request_id=int(err.request_id),
    )


_StreamFrame = worker_pb2.StreamRequest | bytes


def _serialize_stream_frame(frame: _StreamFrame) -> bytes:
    if isinstance(frame, bytes):
        return frame
    return frame.SerializeToString()


class _TensorStreamClient:
    """Manages one bidirectional TensorWorker.TensorStream RPC."""

    def __init__(
        self,
        stub: worker_pb2_grpc.TensorWorkerStub,
        session_id: str,
        timeout: float,
        *,
        channel: grpc.Channel | None = None,
    ) -> None:
        self._stub = stub
        self._session_id = session_id
        self._timeout = timeout
        self._supports_raw_frames = channel is not None
        self._raw_stream_rpc: Callable[[Iterator[_StreamFrame]], _StreamCall] | None = (
            cast(
                Callable[[Iterator[_StreamFrame]], _StreamCall],
                channel.stream_stream(
                    "/vxpu.TensorWorker/TensorStream",
                    request_serializer=_serialize_stream_frame,
                    response_deserializer=worker_pb2.StreamResponse.FromString,
                ),
            )
            if channel is not None
            else None
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._req_q: queue.Queue[_StreamFrame | None] = queue.Queue()
        self._open_event = threading.Event()
        self._opened = False
        self._closed = False
        self._sentinel_sent = False
        self._error: BaseException | None = None
        self._error_observed = False
        self._pending: dict[int, _PendingRequest] = {}
        self._async_errors: dict[int, BaseException] = {}
        self._next_req_id: int = 1
        self._send_seq: int = 0
        self._acked_seq: int = 0
        self._work_seq: int = 0
        self._last_reply_req_id: int = 0
        self._last_reply_work_seq: int = 0
        self._last_async_copy_req_id: int = 0
        self._completed_req_id: int = 0
        self._call: _StreamCall | None = None
        self._reader: threading.Thread | None = None

    def open(self) -> bool:
        """Opens the stream; returns False if the server returns UNIMPLEMENTED."""
        self._req_q.put_nowait(
            worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=self._session_id))
        )
        try:
            if self._raw_stream_rpc is not None:
                self._call = self._raw_stream_rpc(iter(self._req_q.get, None))
            else:
                req_iter = cast(
                    Iterator[worker_pb2.StreamRequest], iter(self._req_q.get, None)
                )
                self._call = self._stub.TensorStream(req_iter)
        except grpc.RpcError as err:
            self.close()
            if err.code() == grpc.StatusCode.UNIMPLEMENTED:
                return False
            raise
        except BaseException:
            self.close()
            raise

        self._reader = threading.Thread(
            target=self._reader_loop,
            name=f"vxpu-stream-{self._session_id[:8]}",
            daemon=True,
        )
        self._reader.start()

        if not self._open_event.wait(timeout=self._timeout):
            self.close(cancel=True)
            raise TensorStreamError(f"timed out opening TensorStream for {self._session_id!r}")

        with self._lock:
            opened, err = self._opened, self._error
        if opened and err is None:
            return True
        self.close()
        if isinstance(err, grpc.RpcError) and err.code() == grpc.StatusCode.UNIMPLEMENTED:
            return False
        raise err if err is not None else TensorStreamError("TensorStream closed before StreamOpened")

    def _clear_pending_locked(self, *, send_sentinel: bool) -> None:
        self._pending.clear()
        if send_sentinel and not self._sentinel_sent:
            self._sentinel_sent = True
            self._req_q.put_nowait(None)
        self._cond.notify_all()

    def _fail(self, err: BaseException, *, cancel_call: bool = False) -> None:
        with self._lock:
            if self._error is None:
                self._error = err
            call = self._call
            self._clear_pending_locked(send_sentinel=True)
        self._open_event.set()
        if cancel_call and call is not None:
            call.cancel()

    def _reader_loop(self) -> None:
        call = self._call
        assert call is not None
        try:
            for resp in call:
                kind = resp.WhichOneof("frame")
                if kind == "stream_opened":
                    with self._lock:
                        self._opened = True
                    self._open_event.set()
                elif kind == "get_tensor_reply":
                    self._complete_reply(int(resp.get_tensor_reply.request_id), resp)
                elif kind == "sync_reply":
                    self._complete_reply(int(resp.sync_reply.request_id), resp)
                elif kind == "error_reply":
                    self._fail(_format_stream_error(resp.error_reply), cancel_call=True)
                    return
                else:
                    self._fail(
                        TensorStreamError(f"unexpected TensorStream frame: {kind!r}"),
                        cancel_call=True,
                    )
                    return
            with self._lock:
                unexpected = not self._closed
                if unexpected and self._error is None:
                    self._error = TensorStreamError("TensorStream closed unexpectedly by server")
                self._clear_pending_locked(send_sentinel=unexpected)
            self._open_event.set()
        except BaseException as err:
            self._fail(err, cancel_call=True)

    def _complete_reply(self, req_id: int, resp: worker_pb2.StreamResponse) -> None:
        with self._lock:
            pending = self._pending.get(req_id)
            if pending is None:
                self._completed_req_id = max(self._completed_req_id, req_id)
                self._cond.notify_all()
                return
            dst = pending.dst
            expected_dtype = pending.expected_dtype
            pending.dst = None

        copy_err: BaseException | None = None
        if dst is not None:
            if resp.WhichOneof("frame") != "get_tensor_reply":
                copy_err = TensorStreamError(
                    f"expected get_tensor_reply, got {resp.WhichOneof('frame')!r}",
                    request_id=req_id,
                )
            else:
                reply = resp.get_tensor_reply
                meta = reply.tensor
                try:
                    copy_ctx = (
                        torch.inference_mode()
                        if dst.is_inference()
                        else torch.no_grad()
                    )
                    with copy_ctx:
                        downloaded = worker_server.bytes_to_tensor(
                            reply.data,
                            [int(d) for d in meta.shape],
                            meta.dtype,
                            torch.device("cpu"),
                        )
                        if downloaded.dtype != expected_dtype:
                            raise RuntimeError(
                                f"vxpu worker tensor dtype {downloaded.dtype} does not match "
                                f"client tensor dtype {expected_dtype}"
                            )
                        dst.copy_(downloaded)
                except BaseException as err:
                    copy_err = err

        with self._lock:
            if self._pending.get(req_id) is pending:
                if pending.wants_reply:
                    pending.response = resp
                else:
                    self._pending.pop(req_id, None)
            if copy_err is not None:
                self._async_errors[req_id] = copy_err
            self._acked_seq = max(self._acked_seq, pending.send_seq)
            self._completed_req_id = max(self._completed_req_id, req_id)
            self._cond.notify_all()

    def _check_open_locked(self) -> None:
        if self._error is not None:
            self._error_observed = True
            raise self._error
        if self._closed:
            raise TensorStreamError("TensorStream is closed")

    def _pop_async_error_locked(self, max_req_id: int) -> BaseException | None:
        matching = [rid for rid in self._async_errors if rid <= max_req_id]
        if not matching:
            return None
        return self._async_errors.pop(min(matching))

    def mark_external_work(self) -> None:
        """Records device work submitted via unary RPCs so Event.record() synchronizes it."""
        with self._lock:
            self._work_seq += 1

    def send(self, req: worker_pb2.StreamRequest) -> None:
        is_work = req.WhichOneof("frame") not in ("free_handles", "intern_op")
        with self._lock:
            self._check_open_locked()
            self._send_seq += 1
            if is_work:
                self._work_seq += 1
            self._req_q.put_nowait(req)

    def send_raw_frames(self, frames: Sequence[bytes]) -> None:
        """Atomically enqueues pre-serialized StreamRequest wire frames onto the stream."""
        if not frames:
            return
        with self._lock:
            self._check_open_locked()
            for raw in frames:
                self._send_seq += 1
                self._work_seq += 1
                if self._supports_raw_frames:
                    self._req_q.put_nowait(raw)
                else:
                    self._req_q.put_nowait(worker_pb2.StreamRequest.FromString(raw))

    def _alloc_req_locked(
        self,
        *,
        syncs_device: bool = True,
        wants_reply: bool = False,
        dst: torch.Tensor | None = None,
        expected_dtype: torch.dtype | None = None,
    ) -> int:
        req_id = self._next_req_id
        self._next_req_id += 1
        self._pending[req_id] = _PendingRequest(
            self._send_seq,
            wants_reply=wants_reply,
            dst=dst,
            expected_dtype=expected_dtype,
        )
        if syncs_device:
            self._last_reply_req_id = req_id
            self._last_reply_work_seq = self._work_seq
        return req_id

    def get_tensor_async(
        self,
        handle: int,
        dst: torch.Tensor,
        expected_dtype: torch.dtype,
    ) -> int:
        """Enqueues a non-blocking StreamGetTensor that copies into dst upon reply."""
        with self._lock:
            self._check_open_locked()
            req_id = self._alloc_req_locked(dst=dst, expected_dtype=expected_dtype)
            self._last_async_copy_req_id = req_id
            self._req_q.put_nowait(
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=req_id, handle=handle)
                )
            )
            return req_id

    def record_event(self) -> int:
        """Returns a stream marker covering all work and async copies enqueued so far."""
        with self._lock:
            if self._error is not None:
                return max(self._last_reply_req_id, 1)
            if self._closed:
                return 0
            if self._work_seq == self._last_reply_work_seq:
                return self._last_reply_req_id
            req_id = self._alloc_req_locked()
            self._req_q.put_nowait(
                worker_pb2.StreamRequest(
                    sync=worker_pb2.StreamSync(request_id=req_id, wait=True)
                )
            )
            return req_id

    def query_event(self, req_id: int) -> bool:
        """Reports whether all work up to req_id has completed."""
        if req_id <= 0:
            return True
        with self._lock:
            return (
                self._completed_req_id >= req_id
                or self._error is not None
                or self._closed
            )

    def wait_for(
        self,
        req_id: int,
        *,
        ignore_observed_stream_error: bool = False,
    ) -> None:
        """Blocks until req_id completes and propagates any stream or copy error."""
        if req_id <= 0:
            return
        deadline = time.monotonic() + self._timeout
        timed_out = False
        with self._cond:
            while (
                self._completed_req_id < req_id
                and self._error is None
                and not self._closed
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                self._cond.wait(timeout=remaining)

            if not timed_out:
                if self._error is not None:
                    if ignore_observed_stream_error and self._error_observed:
                        return
                    self._error_observed = True
                    raise self._error
                copy_err = self._pop_async_error_locked(req_id)
                if copy_err is not None:
                    raise copy_err
                if self._completed_req_id < req_id:
                    raise TensorStreamError(
                        f"TensorStream closed while awaiting reply (request_id={req_id})",
                        request_id=req_id,
                    )
                return

        err = TensorStreamError(
            f"timed out waiting for TensorStream reply (request_id={req_id})",
            request_id=req_id,
        )
        self._fail(err, cancel_call=True)
        with self._lock:
            self._error_observed = True
            raise self._error if self._error is not None else err

    def _round_trip(
        self,
        make_req: Callable[[int], worker_pb2.StreamRequest],
        expected_frame: str,
        *,
        syncs_device: bool = True,
    ) -> worker_pb2.StreamResponse:
        with self._lock:
            self._check_open_locked()
            req_id = self._alloc_req_locked(syncs_device=syncs_device, wants_reply=True)
            self._req_q.put_nowait(make_req(req_id))

        resp: worker_pb2.StreamResponse | None = None
        try:
            self.wait_for(req_id)
        finally:
            with self._lock:
                pending = self._pending.pop(req_id, None)
                resp = pending.response if pending is not None else None

        if resp is None:
            raise TensorStreamError(
                f"TensorStream closed while awaiting reply (request_id={req_id})",
                request_id=req_id,
            )
        if resp.WhichOneof("frame") != expected_frame:
            raise TensorStreamError(
                f"expected {expected_frame}, got {resp.WhichOneof('frame')!r}"
            )
        return resp

    def get_tensor(self, handle: int) -> worker_pb2.StreamGetTensorReply:
        return self._round_trip(
            lambda rid: worker_pb2.StreamRequest(
                get_tensor=worker_pb2.StreamGetTensor(request_id=rid, handle=handle)
            ),
            "get_tensor_reply",
        ).get_tensor_reply

    def sync(self, *, wait: bool = True) -> None:
        self._round_trip(
            lambda rid: worker_pb2.StreamRequest(
                sync=worker_pb2.StreamSync(request_id=rid, wait=wait)
            ),
            "sync_reply",
            syncs_device=wait,
        )

    def drain_async_copies(
        self,
        *,
        ignore_observed_stream_error: bool = False,
        clear_remaining_errors: bool = False,
    ) -> None:
        """Waits for all in-flight non-blocking D2H copies and raises any pending error."""
        with self._lock:
            target = max(self._last_async_copy_req_id, max(self._async_errors, default=0))
            if target <= 0:
                return
            wait_target = max(target, self._completed_req_id)
        try:
            self.wait_for(
                wait_target,
                ignore_observed_stream_error=ignore_observed_stream_error,
            )
        finally:
            if clear_remaining_errors:
                with self._lock:
                    self._async_errors.clear()

    def drain(self) -> None:
        """Waits for all prior fire-and-forget frames and async copies to finish on the worker."""
        with self._lock:
            self._check_open_locked()
            needs_drain = self._acked_seq < self._send_seq
            pending_copy = self._last_async_copy_req_id
            has_pending_copy = (
                self._completed_req_id < pending_copy
                or bool(self._async_errors)
            )
        if needs_drain:
            self.sync(wait=False)
        elif has_pending_copy:
            self.wait_for(max(pending_copy, self._completed_req_id))

    def close(self, *, cancel: bool = False) -> None:
        with self._lock:
            was_closed = self._closed
            self._closed = True
            should_cancel = cancel or self._error is not None
            call, reader = self._call, self._reader
            self._clear_pending_locked(send_sentinel=True)
        self._open_event.set()
        if should_cancel and call is not None:
            call.cancel()
        if reader is not None and reader is not threading.current_thread() and not was_closed:
            reader.join(timeout=min(self._timeout, 5.0))
            if reader.is_alive() and call is not None:
                call.cancel()
                reader.join(timeout=1.0)
        with self._lock:
            self._call = None


_hf_compile_hook_lock = threading.Lock()
_hf_compile_hook_refs: int = 0
_hf_compile_hook_cls: type[Any] | None = None
_orig_hf_valid_auto_compile: Callable[..., bool] | None = None
_installed_hf_valid_auto_compile: Callable[..., bool] | None = None


class _AllowAllDevicesCompileConfig:
    """Sentinel enabling GenerationMixin._valid_auto_compile_criteria on vxpu."""

    _compile_all_devices: bool = True
    fullgraph: bool = False


def _wrap_hf_valid_auto_compile(orig: Callable[..., bool]) -> Callable[..., bool]:
    @functools.wraps(orig)
    def _wrapped(model: Any, model_kwargs: dict[str, Any], generation_config: Any) -> bool:
        device: object = getattr(model, "device", None)
        if (
            _active_session is None
            or _active_session.closed
            or _active_session.thread_id != threading.get_ident()
            or not isinstance(device, torch.device)
            or device.type != "vxpu"
            or getattr(generation_config, "disable_compile", False)
        ):
            return orig(model, model_kwargs, generation_config)
        compile_cfg: Any = getattr(generation_config, "compile_config", None)
        if compile_cfg is not None:
            prev: object = getattr(compile_cfg, "_compile_all_devices", None)
            if prev:
                return orig(model, model_kwargs, generation_config)
            compile_cfg._compile_all_devices = True
            try:
                return orig(model, model_kwargs, generation_config)
            finally:
                compile_cfg._compile_all_devices = prev
        cache: object = model_kwargs.get("cache")
        if cache is None:
            cache = model_kwargs.get("past_key_values")
        if cache is None:
            cache = model_kwargs.get("cache_params")
        decoder_cache: object = getattr(cache, "self_attention_cache", cache)
        if cache is None or not getattr(cache, "is_compileable", False) or type(decoder_cache).__name__ == "DynamicCache":
            return orig(model, model_kwargs, generation_config)
        generation_config.compile_config = _AllowAllDevicesCompileConfig()
        try:
            return orig(model, model_kwargs, generation_config)
        finally:
            generation_config.compile_config = None

    return _wrapped


@contextlib.contextmanager
def _hf_auto_compile_hook() -> Generator[None, None, None]:
    """Allows Hugging Face GenerationMixin auto-compilation on device='vxpu' while a session is active."""
    global _hf_compile_hook_refs, _hf_compile_hook_cls
    global _orig_hf_valid_auto_compile, _installed_hf_valid_auto_compile
    try:
        from transformers.generation.utils import GenerationMixin
    except ImportError:
        yield
        return
    if not callable(getattr(GenerationMixin, "_valid_auto_compile_criteria", None)):
        yield
        return
    with _hf_compile_hook_lock:
        if _hf_compile_hook_refs == 0:
            raw_orig: object = getattr(GenerationMixin, "_valid_auto_compile_criteria", None)
            if callable(raw_orig):
                orig = cast(Callable[..., bool], raw_orig)
                wrapped = _wrap_hf_valid_auto_compile(orig)
                setattr(GenerationMixin, "_valid_auto_compile_criteria", wrapped)
                _hf_compile_hook_cls = GenerationMixin
                _orig_hf_valid_auto_compile = orig
                _installed_hf_valid_auto_compile = wrapped
        acquired = _installed_hf_valid_auto_compile is not None
        if acquired:
            _hf_compile_hook_refs += 1
    try:
        yield
    finally:
        if acquired:
            with _hf_compile_hook_lock:
                _hf_compile_hook_refs -= 1
                if _hf_compile_hook_refs == 0 and _hf_compile_hook_cls is not None and _orig_hf_valid_auto_compile is not None:
                    if getattr(_hf_compile_hook_cls, "_valid_auto_compile_criteria", None) is _installed_hf_valid_auto_compile:
                        setattr(_hf_compile_hook_cls, "_valid_auto_compile_criteria", _orig_hf_valid_auto_compile)
                    _hf_compile_hook_cls = None
                    _orig_hf_valid_auto_compile = None
                    _installed_hf_valid_auto_compile = None


class _VxpuFunctionHandle:
    """Owns a DefineFunction handle on TensorWorker and frees it on GC."""

    def __init__(self, session: VxpuSession, handle: int) -> None:
        self.handle = handle
        self._session_ref = weakref.ref(session)

    def __del__(self) -> None:
        session = self._session_ref()
        if session is not None and not session.closed:
            session.enqueue_free_function(self.handle)


class VxpuSession:
    """Connects the C++ PrivateUse1 vxpu backend to a TensorWorker gRPC session."""

    def __init__(
        self,
        stub: worker_pb2_grpc.TensorWorkerStub,
        session_id: str,
        remote_device: str,
        timeout: float,
        *,
        channel: grpc.Channel | None = None,
        stream_channel: grpc.Channel | None = None,
        owns_session: bool = True,
        next_client_handle: int = _DEFAULT_CLIENT_HANDLE_START,
        forward: server_target.PortForwardHandle | None = None,
        router_address: str = "",
    ) -> None:
        self._stub = stub
        self.session_id = session_id
        self.remote_device = remote_device
        self.router_address = router_address
        self._timeout = timeout
        self._channel = channel
        self._forward = forward
        self._owns_session = owns_session
        self._closed = False
        self._unary_event_seq = 0
        self._unary_synced_seq = 0
        self._pending_fn_frees: list[int] = []
        self._stack = contextlib.ExitStack()
        self._ext = ensure_registered()
        self.device = torch.device("vxpu:0")
        self.thread_id = threading.get_ident()
        stream = _TensorStreamClient(
            stub,
            session_id,
            timeout,
            channel=stream_channel if stream_channel is not None else channel,
        )
        self._stream: _TensorStreamClient | None = stream if stream.open() else None
        try:
            self._ext.set_callbacks(
                self._put_tensor,
                self._get_tensor,
                self._flush_ops,
                self._run_op_sync,
                self._free_tensors,
                self._sync_rpc,
                next_client_handle,
                self._flush_stream_frames if self._stream is not None else None,
                _MAX_STREAM_INTERNED_OPS,
                self._get_tensor_async if self._stream is not None else None,
                self._record_event,
                self._query_event,
                self._sync_event,
            )
            self._stack.enter_context(plan.override_env("USE_HUB_KERNELS", "0"))
            self._stack.enter_context(plan.override_env("HF_DEACTIVATE_ASYNC_LOAD", "1"))
            if plan.env_flag("VXPU_REMOTE_PRETRAINED", True)[0]:
                from vxpu import remote_pretrained

                self._stack.enter_context(remote_pretrained.session_hooks(self))
            self._stack.enter_context(remote.compile_shim(self))
            self._stack.enter_context(_hf_auto_compile_hook())
        except BaseException:
            self._stack.close()
            self._ext.clear_callbacks()
            if self._stream is not None:
                self._stream.close(cancel=True)
                self._stream = None
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def using_stream(self) -> bool:
        return self._stream is not None

    @staticmethod
    def supports_dtype(dtype: torch.dtype) -> bool:
        return dtype in _DTYPE_TO_SCALAR_TYPE_INT

    def ensure_dynamo_callbacks(self) -> None:
        return

    def extract_handle(self, tensor: torch.Tensor) -> int:
        return self._ext.get_handle(tensor)

    def enqueue_free_function(self, handle: int) -> None:
        if not self._closed:
            self._pending_fn_frees.append(handle)

    def _drain_stream(self) -> None:
        if self._stream is not None:
            self._stream.drain()

    def _flush_fn_frees(self) -> None:
        if self._closed or not self._pending_fn_frees:
            return
        handles = self._pending_fn_frees
        self._pending_fn_frees = []
        try:
            self._stub.FreeFunctions(
                worker_pb2.FreeFunctionsRequest(session_id=self.session_id, handles=handles),
                timeout=self._timeout,
            )
        except BaseException:
            if not self._closed:
                self._pending_fn_frees.extend(handles)
            raise

    def define_function(
        self,
        *,
        name: str,
        num_inputs: int,
        ops: Sequence[worker_pb2.FunctionOp],
        output_slots: Sequence[int],
        bound_input_handles: Sequence[int] = (),
        compile: bool = False,
        compile_mode: str = "",
        slot_meta: Sequence[worker_pb2.SlotMeta] = (),
        provenance: worker_pb2.FunctionProvenance | None = None,
    ) -> _VxpuFunctionHandle:
        self._ext.flush()
        self._drain_stream()
        self._flush_fn_frees()
        req = worker_pb2.DefineFunctionRequest(
            session_id=self.session_id,
            name=name,
            num_inputs=num_inputs,
            bound_input_handles=list(bound_input_handles),
            ops=list(ops),
            output_slots=list(output_slots),
            compile=compile,
            compile_mode=compile_mode,
            slot_meta=list(slot_meta),
            provenance=provenance,
        )
        resp = self._stub.DefineFunction(req, timeout=self._timeout)
        return _VxpuFunctionHandle(self, int(resp.handle))

    def _wrap_tensor_meta(
        self, meta: worker_pb2.TensorMeta, scalar_type: int | None = None
    ) -> torch.Tensor:
        shape = [int(d) for d in meta.shape]
        strides = [int(s) for s in meta.stride] if meta.stride else _contiguous_strides(shape)
        if scalar_type is None:
            dtype = worker_server.resolve_dtype(meta.dtype)
            scalar_type = _DTYPE_TO_SCALAR_TYPE_INT.get(dtype)
            if scalar_type is None:
                raise ValueError(f"unsupported vxpu tensor dtype {dtype} ({meta.dtype!r})")
        return self._ext.wrap_handle(int(meta.handle), shape, strides, scalar_type)

    def load_model_weights(
        self,
        artifact: str,
        *,
        tensor_names: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Loads safetensors weights from a modelstore artifact into vxpu tensors."""
        if self._closed:
            raise RuntimeError("vxpu session is closed")
        self._ext.flush()
        self._drain_stream()
        req = worker_pb2.LoadModelWeightsRequest(
            session_id=self.session_id,
            artifact=artifact,
            tensor_names=list(tensor_names or ()),
        )
        resp = self._stub.LoadModelWeights(req, timeout=self._timeout)
        all_handles = [int(item.tensor.handle) for item in resp.weights]
        resolved: list[tuple[str, worker_pb2.TensorMeta, int]] = []
        try:
            for item in resp.weights:
                dtype = worker_server.resolve_dtype(item.tensor.dtype)
                scalar_type = _DTYPE_TO_SCALAR_TYPE_INT.get(dtype)
                if scalar_type is None:
                    raise ValueError(
                        f"unsupported vxpu weight dtype {dtype} for {item.name!r} ({item.tensor.dtype!r})"
                    )
                resolved.append((item.name, item.tensor, scalar_type))
        except BaseException:
            if all_handles:
                with contextlib.suppress(grpc.RpcError, TensorStreamError):
                    self._free_tensors(all_handles)
                    self._drain_stream()
            raise
        wrapped: dict[str, torch.Tensor] = {}
        wrapped_handles: set[int] = set()
        try:
            for name, meta, scalar_type in resolved:
                wrapped[name] = self._wrap_tensor_meta(meta, scalar_type)
                wrapped_handles.add(int(meta.handle))
        except BaseException:
            wrapped.clear()
            unwrapped = [h for h in all_handles if h not in wrapped_handles]
            if unwrapped:
                with contextlib.suppress(grpc.RpcError, TensorStreamError):
                    self._free_tensors(unwrapped)
            with contextlib.suppress(grpc.RpcError, TensorStreamError):
                self._ext.flush()
                self._drain_stream()
            raise
        return wrapped

    def save_model_weights(
        self,
        artifact: str,
        tensors: Mapping[str, torch.Tensor] | torch.nn.Module,
        *,
        weights_filename: str = "model.safetensors",
        files: Mapping[str, bytes] | None = None,
        safetensors_metadata: Mapping[str, str] | None = None,
        annotations: Mapping[str, str] | None = None,
        base_artifact: str = "",
    ) -> SavedArtifact:
        """Publishes named vxpu tensors and metadata directly from the worker to modelstore."""
        if self._closed:
            raise RuntimeError("vxpu session is closed")
        tensor_map: Mapping[str, object] = (
            tensors.state_dict() if isinstance(tensors, torch.nn.Module) else tensors
        )
        checked: list[tuple[str, torch.Tensor]] = []
        for name in sorted(tensor_map):
            tensor = tensor_map[name]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"tensor {name!r} must be a vxpu torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.device.type != "vxpu":
                raise ValueError(
                    f"tensor {name!r} must be on device 'vxpu', got {tensor.device}"
                )
            checked.append((name, tensor))
        named_handles = [
            worker_pb2.NamedTensorHandle(name=name, handle=self.extract_handle(tensor))
            for name, tensor in checked
        ]
        self._ext.flush()
        self._drain_stream()
        return remote.save_model_weights_rpc(
            self._stub,
            session_id=self.session_id,
            artifact=artifact,
            named_handles=named_handles,
            timeout=self._timeout,
            weights_filename=weights_filename,
            files=files,
            safetensors_metadata=safetensors_metadata,
            annotations=annotations,
            base_artifact=base_artifact,
        )

    def get_session_stats(self) -> SessionStats:
        """Flushes queued work and returns live handle counts, tier occupancy, and function stats."""
        if self._closed:
            raise RuntimeError("vxpu session is closed")
        self.flush_frees()
        req = worker_pb2.GetSessionStatsRequest(session_id=self.session_id)
        resp = self._stub.GetSessionStats(req, timeout=self._timeout)
        return remote.session_stats_from_proto(resp)

    def call_function(
        self,
        handle: int,
        input_handles: Sequence[int],
        *,
        output_meta: Sequence[StaticTensorMeta] | None = None,
    ) -> list[torch.Tensor]:
        if output_meta is not None and self._stream is not None:
            resolved = _resolve_static_output_meta(output_meta)
            if resolved is not None:
                self._ext.flush()
                output_handles = [next(_stream_handle_counter) for _ in resolved]
                self._stream.send(
                    worker_pb2.StreamRequest(
                        call_function=worker_pb2.StreamCallFunction(
                            function_handle=handle,
                            input_handles=list(input_handles),
                            output_handles=output_handles,
                        )
                    )
                )
                return [
                    self._ext.wrap_handle(out_h, dims, stride_vals, scalar_type)
                    for out_h, (dims, stride_vals, scalar_type) in zip(
                        output_handles, resolved
                    )
                ]
        self._ext.flush()
        self._drain_stream()
        resp = self._stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=self.session_id,
                handle=handle,
                input_handles=list(input_handles),
            ),
            timeout=self._timeout,
        )
        if self._stream is not None:
            self._stream.mark_external_work()
        return [self._wrap_tensor_meta(meta) for meta in resp.outputs]

    def _free_temp_handles(self, handles: Sequence[int]) -> None:
        if not handles or self._closed:
            return
        handle_list = list(handles)
        if self._stream is not None:
            try:
                self._stream.send(
                    worker_pb2.StreamRequest(
                        free_handles=worker_pb2.StreamFreeHandles(handles=handle_list)
                    )
                )
                self._stream.drain()
                return
            except (grpc.RpcError, TensorStreamError):
                pass
        with contextlib.suppress(grpc.RpcError):
            self._free_tensors_unary(handle_list)

    def _run_internal_ops(
        self,
        ops: Sequence[_InternalOp],
        *,
        free_handles: Sequence[int] = (),
    ) -> None:
        if self._stream is not None:
            self._stream.send(
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op=op_name,
                                args=list(args),
                                kwargs=list(kwargs),
                                output_handles=list(output_handles),
                            )
                            for op_name, args, kwargs, output_handles in ops
                        ],
                        free_handles=list(free_handles),
                    )
                )
            )
            return
        self._stub.RunOps(
            worker_pb2.RunOpsRequest(
                session_id=self.session_id,
                ops=[
                    worker_pb2.BatchOp(
                        op=op_name,
                        args=list(args),
                        kwargs=list(kwargs),
                        output_handles=list(output_handles),
                    )
                    for op_name, args, kwargs, output_handles in ops
                ],
                free_handles=list(free_handles),
            ),
            timeout=self._timeout,
        )

    def _put_tensor_single(self, cpu_tensor: torch.Tensor) -> int:
        raw = worker_server.tensor_to_bytes(cpu_tensor)
        shape = [int(d) for d in cpu_tensor.shape]
        dtype_name = worker_server.dtype_to_name(cpu_tensor.dtype)
        if self._stream is not None:
            handle = next(_stream_handle_counter)
            self._stream.send(
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=handle, shape=shape, dtype=dtype_name, data=raw
                    )
                )
            )
            return handle
        req = worker_pb2.PutTensorRequest(
            session_id=self.session_id, shape=shape, dtype=dtype_name, data=raw
        )
        return int(self._stub.PutTensor(req, timeout=self._timeout).tensor.handle)

    def _put_tensor_chunked(self, cpu_contig: torch.Tensor, chunk_elems: int) -> int:
        shape = [int(d) for d in cpu_contig.shape]
        dtype_name = worker_server.dtype_to_name(cpu_contig.dtype)
        flat = cpu_contig.reshape(-1)
        numel = flat.numel()
        flat_out_h = next(_stream_handle_counter)
        active_temps: list[int] = []
        try:
            self._run_internal_ops(
                [
                    (
                        "aten.empty.memory_format",
                        [_int_list_arg([numel])],
                        [
                            worker_pb2.NamedOpArg(
                                name="dtype", value=worker_pb2.OpArg(dtype_val=dtype_name)
                            ),
                            worker_pb2.NamedOpArg(
                                name="device", value=worker_pb2.OpArg(device_val="")
                            ),
                        ],
                        [flat_out_h],
                    )
                ]
            )
            for offset in range(0, numel, chunk_elems):
                end = min(offset + chunk_elems, numel)
                chunk_h = self._put_tensor_single(flat[offset:end])
                slice_h = next(_stream_handle_counter)
                copy_h = next(_stream_handle_counter)
                active_temps = [copy_h, slice_h, chunk_h]
                self._run_internal_ops(
                    [
                        _slice_1d_op(flat_out_h, offset, end, slice_h),
                        (
                            "aten.copy_.default",
                            [
                                worker_pb2.OpArg(tensor_handle=slice_h),
                                worker_pb2.OpArg(tensor_handle=chunk_h),
                            ],
                            [],
                            [copy_h],
                        ),
                    ],
                    free_handles=[copy_h, slice_h, chunk_h],
                )
                if self._stream is not None:
                    # Wait for the worker to copy and free each chunk so peak
                    # client queue memory and worker scratch VRAM stay bounded
                    # to one chunk.
                    self._stream.sync(wait=False)
                active_temps = []
            if len(shape) == 1:
                if self._stream is not None:
                    self._stream.drain()
                return flat_out_h
            out_h = next(_stream_handle_counter)
            active_temps = [out_h]
            self._run_internal_ops(
                [
                    (
                        "aten.view.default",
                        [worker_pb2.OpArg(tensor_handle=flat_out_h), _int_list_arg(shape)],
                        [],
                        [out_h],
                    )
                ],
                free_handles=[flat_out_h],
            )
            if self._stream is not None:
                self._stream.drain()
            return out_h
        except BaseException:
            self._free_temp_handles([*active_temps, flat_out_h])
            raise

    def _put_tensor(self, cpu_tensor: torch.Tensor) -> int:
        chunk_bytes = _MAX_TENSOR_CHUNK_BYTES
        if chunk_bytes <= 0:
            raise ValueError(f"_MAX_TENSOR_CHUNK_BYTES must be positive, got {chunk_bytes}")
        numel = cpu_tensor.numel()
        elem_size = cpu_tensor.element_size()
        nbytes = numel * elem_size
        chunk_elems = max(1, chunk_bytes // elem_size)
        if nbytes <= chunk_bytes or chunk_elems >= numel:
            return self._put_tensor_single(cpu_tensor)
        cpu_contig = cpu_tensor.detach().to(device="cpu").contiguous()
        return self._put_tensor_chunked(cpu_contig, chunk_elems)

    def _get_tensor_single(self, handle: int) -> torch.Tensor:
        if self._stream is not None:
            reply = self._stream.get_tensor(handle)
            meta, data = reply.tensor, reply.data
        else:
            resp = self._stub.GetTensor(
                worker_pb2.GetTensorRequest(session_id=self.session_id, handle=handle),
                timeout=self._timeout,
            )
            meta, data = resp.tensor, resp.data
        return worker_server.bytes_to_tensor(
            data, [int(d) for d in meta.shape], meta.dtype, torch.device("cpu")
        )

    def _probe_tensor_meta(self, handle: int) -> tuple[list[int], torch.dtype]:
        self._drain_stream()
        resp = self._stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=self.session_id,
                op="aten.alias.default",
                args=[worker_pb2.OpArg(tensor_handle=handle)],
            ),
            timeout=self._timeout,
        )
        if resp.result.WhichOneof("kind") != "tensor":
            raise RuntimeError(
                f"expected tensor metadata for handle {handle}, "
                f"got {resp.result.WhichOneof('kind')!r}"
            )
        meta = resp.result.tensor
        alias_handle = int(meta.handle)
        try:
            shape = [int(d) for d in meta.shape]
            dtype = worker_server.resolve_dtype(meta.dtype)
        finally:
            with contextlib.suppress(grpc.RpcError):
                self._free_tensors_unary([alias_handle])
        return shape, dtype

    def _get_tensor_chunked(
        self,
        handle: int,
        shape: list[int],
        dtype: torch.dtype,
        numel: int,
        chunk_elems: int,
    ) -> torch.Tensor:
        flat_h = next(_stream_handle_counter)
        active_slice_h: int | None = None
        try:
            self._run_internal_ops(
                [
                    (
                        "aten.reshape.default",
                        [worker_pb2.OpArg(tensor_handle=handle), _int_list_arg([-1])],
                        [],
                        [flat_h],
                    )
                ]
            )
            out = torch.empty(numel, dtype=dtype, device="cpu")
            for offset in range(0, numel, chunk_elems):
                end = min(offset + chunk_elems, numel)
                slice_h = next(_stream_handle_counter)
                active_slice_h = slice_h
                self._run_internal_ops([_slice_1d_op(flat_h, offset, end, slice_h)])
                chunk_cpu = self._get_tensor_single(slice_h)
                with torch.no_grad():
                    out[offset:end].copy_(chunk_cpu)
                self._free_tensors([slice_h])
                active_slice_h = None
        finally:
            cleanup = [flat_h] if active_slice_h is None else [active_slice_h, flat_h]
            self._free_temp_handles(cleanup)
        return out.reshape(shape)

    def _get_tensor(
        self, handle: int, expected_nbytes: int | None = None
    ) -> torch.Tensor:
        chunk_bytes = _MAX_TENSOR_CHUNK_BYTES
        if chunk_bytes <= 0:
            raise ValueError(f"_MAX_TENSOR_CHUNK_BYTES must be positive, got {chunk_bytes}")
        if expected_nbytes is not None and expected_nbytes <= chunk_bytes:
            return self._get_tensor_single(handle)
        shape, dtype = self._probe_tensor_meta(handle)
        numel = math.prod(shape)
        elem_size = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_size
        chunk_elems = max(1, chunk_bytes // elem_size)
        if nbytes <= chunk_bytes or chunk_elems >= numel:
            return self._get_tensor_single(handle)
        return self._get_tensor_chunked(handle, shape, dtype, numel, chunk_elems)

    def _flush_stream_frames(self, frames: list[bytes]) -> None:
        assert self._stream is not None
        self._stream.send_raw_frames(frames)

    def _flush_ops(self, py_ops: list[_QueuedOp], py_frees: list[int]) -> None:
        del py_frees
        if not py_ops:
            return
        batch_ops: list[worker_pb2.BatchOp] = []
        for op_name, raw_args, raw_kwargs, raw_frees, raw_outs in py_ops:
            args, kwargs = _encode_op_args(raw_args, raw_kwargs)
            batch_ops.append(
                worker_pb2.BatchOp(
                    op=op_name,
                    args=args,
                    kwargs=kwargs,
                    free_handles=raw_frees,
                    output_handles=raw_outs,
                )
            )
        self._stub.RunOps(
            worker_pb2.RunOpsRequest(session_id=self.session_id, ops=batch_ops),
            timeout=self._timeout,
        )

    def _run_op_sync(
        self,
        op_name: str,
        py_args: list[_TaggedArg],
        py_kwargs: list[tuple[str, _TaggedArg]],
    ) -> object:
        self._drain_stream()
        args, kwargs = _encode_op_args(py_args, py_kwargs)
        req = worker_pb2.RunOpRequest(
            session_id=self.session_id, op=op_name, args=args, kwargs=kwargs
        )
        result = _decode_op_result_to_tagged(self._stub.RunOp(req, timeout=self._timeout).result)
        if self._stream is not None:
            self._stream.mark_external_work()
        return result

    def _free_tensors_unary(self, handles: list[int]) -> None:
        self._stub.FreeTensors(
            worker_pb2.FreeTensorsRequest(session_id=self.session_id, handles=handles),
            timeout=self._timeout,
        )

    def _free_tensors(self, handles: list[int]) -> None:
        if not handles or self._closed:
            return
        if self._stream is not None:
            self._stream.send(
                worker_pb2.StreamRequest(
                    free_handles=worker_pb2.StreamFreeHandles(handles=handles)
                )
            )
            return
        self._free_tensors_unary(handles)

    def _sync_rpc(self) -> None:
        if self._closed:
            return
        if self._stream is not None:
            self._stream.sync(wait=True)
            return
        self._stub.Sync(
            worker_pb2.SyncRequest(session_id=self.session_id, wait=True),
            timeout=self._timeout,
        )

    def _get_tensor_async(
        self,
        handle: int,
        dst: torch.Tensor,
        scalar_type: int,
        expected_nbytes: int = 0,
    ) -> bool:
        if self._stream is None:
            return False
        if expected_nbytes > _MAX_TENSOR_CHUNK_BYTES:
            return False
        expected_dtype = _SCALAR_TYPE_INT_TO_DTYPE.get(scalar_type)
        if expected_dtype is None:
            return False
        self._stream.get_tensor_async(handle, dst, expected_dtype)
        return True

    def _record_event(self) -> int:
        if self._closed:
            return 0
        if self._stream is not None:
            return self._stream.record_event()
        self._unary_event_seq += 1
        return self._unary_event_seq

    def _query_event(self, marker: int) -> bool:
        if self._closed or marker <= 0:
            return True
        if self._stream is not None:
            return self._stream.query_event(marker)
        return True

    def _sync_event(self, marker: int) -> None:
        if self._closed or marker <= 0:
            return
        if self._stream is not None:
            self._stream.wait_for(marker)
            return
        if marker > self._unary_synced_seq:
            self._sync_rpc()
            self._unary_synced_seq = marker

    def flush(self) -> None:
        if not self._closed:
            self._ext.flush()

    def flush_frees(self) -> None:
        if not self._closed:
            self._ext.flush()
            self._drain_stream()
            self._flush_fn_frees()

    def synchronize(self) -> None:
        if not self._closed:
            self._ext.sync()

    def close(self) -> None:
        global _active_session, _next_shared_handle
        if self._closed:
            return
        close_err: BaseException | None = None
        try:
            if self._stream is not None:
                try:
                    self._stream.drain_async_copies(
                        ignore_observed_stream_error=True,
                        clear_remaining_errors=True,
                    )
                except BaseException as err:
                    close_err = err
            flush_failed = False
            try:
                self._ext.flush()
                if not self._owns_session:
                    self._drain_stream()
                self._flush_fn_frees()
            except (grpc.RpcError, TensorStreamError):
                flush_failed = True
            except Exception as err:
                flush_failed = True
                if close_err is None:
                    close_err = err
            if not self._owns_session:
                _next_shared_handle = max(_next_shared_handle, self._ext.next_client_handle())
            abandoned_frees: list[int] = []
            if _active_session is self:
                abandoned_frees = self._ext.clear_callbacks()
                _active_session = None
            stream = self._stream
            self._stream = None
            if stream is not None:
                stream.close()
            if flush_failed and not self._owns_session and abandoned_frees:
                try:
                    self._free_tensors_unary(abandoned_frees)
                except grpc.RpcError:
                    pass
            self._closed = True
            if self._owns_session:
                try:
                    self._stub.CloseSession(
                        worker_pb2.CloseSessionRequest(session_id=self.session_id),
                        timeout=self._timeout,
                    )
                except grpc.RpcError:
                    pass
        finally:
            try:
                if _active_session is self:
                    self._ext.clear_callbacks()
                    _active_session = None
                if self._stream is not None:
                    self._stream.close(cancel=True)
                    self._stream = None
            finally:
                try:
                    if self._channel is not None:
                        channel = self._channel
                        self._channel = None
                        channel.close()
                finally:
                    try:
                        if self._forward is not None:
                            forward = self._forward
                            self._forward = None
                            forward.stop()
                    finally:
                        self._closed = True
                        self._stack.close()
        if close_err is not None:
            raise close_err

    def __enter__(self) -> VxpuSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, tb
        if exc is not None:
            with contextlib.suppress(Exception):
                self.close()
            return
        self.close()


def _open_router_target(
    router: str | None,
    *,
    target: str,
    namespace: str,
) -> tuple[str, server_target.PortForwardHandle | None]:
    """Resolves router (or VXPU_SERVER / default k8s target) into a dialable address."""
    spec = server_target.resolve_server_spec(router or "")
    if spec:
        return client.open_server_target(server_target.parse_server_target(spec))
    forward = client.PortForward(target, namespace=namespace or None)
    try:
        return forward.start(), forward
    except RuntimeError as e:
        forward.stop()
        raise RuntimeError(
            "no vxpu-router reachable: pass router='host:port', "
            "set VXPU_SERVER, or run `vxpu up`"
        ) from e
    except BaseException:
        forward.stop()
        raise


def connect(
    router: str | None = None,
    *,
    device: str = "cpu",
    target: str = "pod/vxpu-router",
    namespace: str = "",
    timeout: float = 30.0,
    model: str = "",
) -> VxpuSession:
    """Opens a direct TensorWorker session for the C++ PrivateUse1 vxpu backend.

    Resolves ``router`` (or ``VXPU_SERVER`` / ``VXPU_ROUTER`` when omitted)
    through ``vxpu.server_target`` and opens a Kubernetes ``PortForward`` for
    ``k8s://`` targets or when no router address is configured. Unlike
    ``vxpu.remote.enable()``, this installs no Python TorchDispatchMode or
    TorchFunctionMode hooks, letting eager ops stay entirely in C++ until flush.
    """
    global _active_session
    disconnect()
    ensure_registered()
    address, forward = _open_router_target(router, target=target, namespace=namespace)
    channel: grpc.Channel | None = None
    stub: worker_pb2_grpc.TensorWorkerStub | None = None
    session_id: str | None = None
    try:
        channel = grpc.insecure_channel(address, options=_GRPC_OPTIONS)
        stub = worker_pb2_grpc.TensorWorkerStub(channel)
        resp = stub.CreateSession(
            worker_pb2.CreateSessionRequest(device=device, model=model),
            timeout=timeout,
        )
        session_id = resp.session_id
        session = VxpuSession(
            stub,
            resp.session_id,
            resp.device,
            timeout,
            channel=channel,
            owns_session=True,
            forward=forward,
            router_address=address,
        )
    except BaseException:
        try:
            if session_id is not None and stub is not None:
                with contextlib.suppress(grpc.RpcError):
                    stub.CloseSession(
                        worker_pb2.CloseSessionRequest(session_id=session_id),
                        timeout=timeout,
                    )
        finally:
            try:
                if channel is not None:
                    channel.close()
            finally:
                if forward is not None:
                    forward.stop()
        raise
    _active_session = session
    return session


def use_session(session: remote.RemoteSession) -> VxpuSession:
    """Attaches the C++ PrivateUse1 vxpu backend to an existing vxpu.remote.RemoteSession."""
    global _active_session, _next_shared_handle
    disconnect()
    ensure_registered()
    stub: worker_pb2_grpc.TensorWorkerStub = getattr(session, "_stub")
    stream_channel: grpc.Channel | None = getattr(session, "_channel", None)
    timeout: float = float(getattr(session, "_timeout"))
    attached = VxpuSession(
        stub,
        session.session_id,
        session.remote_device,
        timeout,
        channel=None,
        stream_channel=stream_channel,
        owns_session=False,
        next_client_handle=_next_shared_handle,
        router_address=session.router_address,
    )
    _active_session = attached
    return attached


def active_session() -> VxpuSession | None:
    """Returns the currently attached VxpuSession, if any."""
    return _active_session


def disconnect() -> None:
    """Flushes and detaches the active VxpuSession, closing it if owned."""
    if _active_session is not None:
        _active_session.close()


def flush() -> None:
    """Flushes queued C++ ops and handle frees to TensorWorker."""
    if _ext is not None:
        _ext.flush()


def empty_cache() -> None:
    """Flushes deferred handle frees to TensorWorker when a session is active."""
    if _ext is not None:
        _ext.empty_cache()


def synchronize() -> None:
    """Flushes queued ops and waits for TensorWorker completion."""
    if _ext is not None:
        _ext.sync()


def save_model_weights(
    artifact: str,
    tensors: Mapping[str, torch.Tensor] | torch.nn.Module,
    *,
    weights_filename: str = "model.safetensors",
    files: Mapping[str, bytes] | None = None,
    safetensors_metadata: Mapping[str, str] | None = None,
    annotations: Mapping[str, str] | None = None,
    base_artifact: str = "",
) -> SavedArtifact:
    """Publishes named vxpu tensors and metadata to modelstore from the active session."""
    session = active_session()
    if session is None:
        raise RuntimeError("no active vxpu session")
    return session.save_model_weights(
        artifact,
        tensors,
        weights_filename=weights_filename,
        files=files,
        safetensors_metadata=safetensors_metadata,
        annotations=annotations,
        base_artifact=base_artifact,
    )


def worker_stats() -> SessionStats:
    """Returns live worker tensor, tier, and function stats for the active session."""
    session = active_session()
    if session is None:
        raise RuntimeError("no active vxpu session")
    return session.get_session_stats()


def stats() -> dict[str, int]:
    """Returns C++ dispatch and batching counters."""
    return ensure_registered().stats()


def reset_stats() -> None:
    """Resets C++ dispatch and batching counters."""
    ensure_registered().reset_stats()


def set_batch_limit(limit: int) -> None:
    """Sets the C++ pending-op batch limit before auto-flushing."""
    ensure_registered().set_batch_limit(limit)


atexit.register(disconnect)
