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

"""TorchDispatchMode remote-accelerator frontend for vXPU passthrough execution."""

from __future__ import annotations

import atexit
import collections
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import functools
import math
import threading
import time
import types
from typing import Any, Protocol, TypeGuard, cast, overload
import weakref

import grpc
import torch
from torch._C._dynamo.eval_frame import (
    _FrameAction as _DynamoFrameAction,  # pyright: ignore[reportPrivateUsage]
    _FrameExecStrategy as _DynamoFrameExecStrategy,  # pyright: ignore[reportPrivateUsage]
    set_code_exec_strategy as _set_code_exec_strategy,
)
from torch._dynamo.callback import CallbackArgs, CallbackTrigger, callback_handler
from torch._guards import detect_fake_mode
from torch._ops import HigherOrderOperator
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake_tensor, maybe_get_fake_mode
from torch._subclasses.functional_tensor import FunctionalTensor
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from torch.utils._mode_utils import no_dispatch
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _get_current_dispatch_mode_stack,  # pyright: ignore[reportPrivateUsage]
)

from . import (
    client,
    plan,
    torchtpu_runtime,
    worker_pb2,
    worker_pb2_grpc,
    worker_server,
    xla_runtime,
)

_REMOTE_CUDA_DEVICE = torch.device("cuda", 0)
_REMOTE_XLA_DEVICE = torch.device("xla", 0)
_FREE_BATCH_LIMIT = 64
_OP_BATCH_LIMIT = 256
# Client-assigned handles occupy the upper half of uint64 (>= 2^63) so they
# never collide with server-allocated handles in [1, 2^63).
_CLIENT_HANDLE_START = 1 << 63
_GRPC_OPTIONS = [
    ("grpc.max_send_message_length", worker_server.MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", worker_server.MAX_MESSAGE_BYTES),
    ("grpc.keepalive_time_ms", 60000),
    ("grpc.keepalive_timeout_ms", 20000),
    ("grpc.keepalive_permit_without_calls", 1),
]
_AUTOCAST_LOW_PRECISION: frozenset[object] = frozenset({
    torch.nn.functional.linear, torch.matmul, torch.Tensor.matmul,
    torch.Tensor.__matmul__, torch.Tensor.__rmatmul__,
    torch.mm, torch.Tensor.mm,
    torch.bmm, torch.Tensor.bmm, torch.addmm, torch.Tensor.addmm, torch.baddbmm, torch.Tensor.baddbmm,
    torch.addbmm, torch.Tensor.addbmm, torch.mv, torch.Tensor.mv, torch.addmv, torch.Tensor.addmv,
    torch.nn.functional.conv1d, torch.nn.functional.conv2d, torch.nn.functional.conv3d,
    torch.nn.functional.conv_transpose1d, torch.nn.functional.conv_transpose2d, torch.nn.functional.conv_transpose3d,
    torch.nn.functional.scaled_dot_product_attention,
})
_AUTOCAST_FP32: frozenset[object] = frozenset({
    torch.nn.functional.cross_entropy, torch.nn.functional.nll_loss,
    torch.nn.functional.binary_cross_entropy_with_logits, torch.nn.functional.kl_div,
    torch.nn.functional.mse_loss, torch.nn.functional.l1_loss, torch.nn.functional.smooth_l1_loss,
    torch.nn.functional.softmax, torch.softmax, torch.Tensor.softmax,
    torch.nn.functional.log_softmax, torch.log_softmax, torch.Tensor.log_softmax,
    torch.nn.functional.layer_norm, torch.layer_norm, torch.nn.functional.rms_norm, torch.rms_norm,
    torch.nn.functional.group_norm,
    torch.exp, torch.Tensor.exp, torch.log, torch.Tensor.log, torch.logsumexp, torch.Tensor.logsumexp,
    torch.pow, torch.Tensor.pow, torch.Tensor.__pow__,
    torch.sum, torch.Tensor.sum, torch.prod, torch.Tensor.prod,
    torch.cumsum, torch.Tensor.cumsum, torch.cumprod, torch.Tensor.cumprod,
    torch.reciprocal, torch.Tensor.reciprocal, torch.rsqrt, torch.Tensor.rsqrt,
})
_active_lock = threading.Lock()
_active_session: RemoteSession | None = None
_sessions_by_id: weakref.WeakValueDictionary[str, RemoteSession] = weakref.WeakValueDictionary()
_elem_handles_lock = threading.Lock()
_elem_handles: dict[int, tuple[weakref.ref[torch.Tensor], _Handle]] = {}


def _register_elem_handle(elem: torch.Tensor, handle_ref: _Handle) -> None:
    key = id(elem)

    def _cleanup(ref: weakref.ref[torch.Tensor], k: int = key) -> None:
        with _elem_handles_lock:
            entry = _elem_handles.get(k)
            if entry is not None and entry[0] is ref:
                del _elem_handles[k]

    weak = weakref.ref(elem, _cleanup)
    with _elem_handles_lock:
        _elem_handles[key] = (weak, handle_ref)


def elem_handle_ref(elem: torch.Tensor) -> _Handle | None:
    """Returns the worker handle backing an unwrapped RemoteTensor._elem, if any."""
    with _elem_handles_lock:
        entry = _elem_handles.get(id(elem))
        if entry is not None and entry[0]() is elem:
            return entry[1]
    return None


def _to_device(value: object) -> torch.device | None:
    if value is None or isinstance(value, torch.device):
        return value
    if isinstance(value, str):
        return torch.device(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return torch.device("cuda", value)
    raise TypeError(f"unsupported device argument {value!r}")


def _check_remote_device(session: RemoteSession, value: object) -> bool:
    if not isinstance(value, (torch.device, str, int)) or isinstance(value, bool):
        return False
    value = _normalize_tpu_device_str(session, value)
    dev = _to_device(value)
    if dev is None or dev.type != session.device.type:
        return False
    if dev.index not in (None, 0):
        raise ValueError(
            f"remote {session.device.type.upper()} device index {dev.index} out of range (available: 1)"
        )
    return True


def _is_seq(value: object) -> TypeGuard[tuple[object, ...] | list[object]]:
    return isinstance(value, (tuple, list))


def iter_remote_tensors(value: object) -> Generator[RemoteTensor, None, None]:
    """Yields every RemoteTensor nested inside tuples, lists, or mappings."""
    if isinstance(value, RemoteTensor):
        yield value
    elif _is_seq(value):
        for item in value:
            yield from iter_remote_tensors(item)
    elif isinstance(value, Mapping):
        for item in cast(Mapping[object, object], value).values():
            yield from iter_remote_tensors(item)


def _find_session(value: object) -> RemoteSession | None:
    return next((t.session for t in iter_remote_tensors(value)), None)


def _first_fake_remote(value: object) -> RemoteTensor | None:
    return next((t for t in iter_remote_tensors(value) if t.is_fake), None)


def target_device(func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> torch.device | None:
    """Returns the explicit target device of an ATen op call, or None."""
    if isinstance(dev := kwargs.get("device"), torch.device):
        return dev
    if func == torch.ops.aten.to.device and len(args) >= 2 and isinstance(args[1], torch.device):
        return args[1]
    if func == torch.ops.aten.to.other and len(args) >= 2 and isinstance(args[1], torch.Tensor):
        return args[1].device
    return None


def rewrite_device_arg(
    func: Any,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    new_device: torch.device,
) -> tuple[tuple[object, ...], dict[str, object]]:
    """Replaces an op's explicit device argument (kwarg or aten.to.device arg) with new_device."""
    new_kw = dict(kwargs)
    new_args = args
    if isinstance(new_kw.get("device"), torch.device):
        new_kw["device"] = new_device
    elif func == torch.ops.aten.to.device and len(new_args) >= 2 and isinstance(new_args[1], torch.device):
        new_args = (new_args[0], new_device, *new_args[2:])
    return new_args, new_kw


def _any_requires_grad(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if _is_seq(value):
        return any(_any_requires_grad(item) for item in value)
    if isinstance(value, Mapping):
        return any(_any_requires_grad(item) for item in cast(Mapping[object, object], value).values())
    return False


def _cast_remote_floats(value: object, target_dtype: torch.dtype, from_dtypes: tuple[torch.dtype, ...]) -> object:
    if isinstance(value, RemoteTensor) and value.dtype in from_dtypes:
        return value.to(target_dtype)
    if isinstance(value, tuple):
        return tuple(_cast_remote_floats(item, target_dtype, from_dtypes) for item in cast(tuple[object, ...], value))
    if isinstance(value, list):
        return [_cast_remote_floats(item, target_dtype, from_dtypes) for item in cast(list[object], value)]
    return value


def _autocast_dtype(device_type: str) -> torch.dtype | None:
    try:
        if not torch.is_autocast_enabled(device_type):
            return None
        return torch.get_autocast_dtype(device_type)
    except (RuntimeError, ValueError):
        return None


def _apply_autocast(
    session: RemoteSession, func: object, args: tuple[object, ...], kw: dict[str, object]
) -> tuple[tuple[object, ...], dict[str, object]]:
    if kw.get("out") is not None or (autocast_dtype := _autocast_dtype(session.device.type)) is None:
        return args, kw
    if func in _AUTOCAST_LOW_PRECISION:
        target = autocast_dtype
        from_dtypes: tuple[torch.dtype, ...] = (torch.float32,)
    elif func in _AUTOCAST_FP32 and kw.get("dtype") is None and not any(isinstance(a, torch.dtype) for a in args):
        target = torch.float32
        from_dtypes = (torch.bfloat16, torch.float16)
    else:
        return args, kw
    new_args = cast(tuple[object, ...], _cast_remote_floats(args, target, from_dtypes))
    new_kw = {k: _cast_remote_floats(v, target, from_dtypes) for k, v in kw.items()}
    return new_args, new_kw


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
    if device is not None and device.type == session.device.type:
        _check_remote_device(session, device)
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


class _Transfer(torch.autograd.Function):
    """Differentiable cross-device transfer between local host and remote worker."""

    @staticmethod
    def forward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, tensor: torch.Tensor, session: RemoteSession, device: torch.device | None,
        dtype: torch.dtype | None, copy: bool, mf: torch.memory_format | None,
    ) -> torch.Tensor:
        ctx.session = session
        ctx.src_device = session.device if isinstance(tensor, RemoteTensor) else tensor.device
        ctx.src_dtype = tensor.dtype
        moved = _transfer(session, tensor, device, dtype, copy, mf)
        assert moved is not None
        return moved

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None]:
        return _transfer(ctx.session, grad_output, ctx.src_device, ctx.src_dtype, False, None), None, None, None, None, None


def _move_tensor(
    session: RemoteSession, tensor: torch.Tensor, device: torch.device | None,
    dtype: torch.dtype | None, copy: bool, mf: torch.memory_format | None,
) -> torch.Tensor | None:
    if isinstance(tensor, RemoteTensor) and tensor.session is session and (
        device is None or device.type == "meta" or _check_remote_device(session, device)
    ):
        needs_mf = mf is not None and mf != torch.preserve_format
        if not (copy or (dtype is not None and tensor.dtype != dtype) or needs_mf):
            return tensor
        return torch.Tensor.to(tensor, dtype=dtype or tensor.dtype, copy=copy, memory_format=mf or torch.preserve_format)
    if not ((device is not None and device.type == session.device.type) or (isinstance(tensor, RemoteTensor) and device is not None and device.type == "cpu")):
        return None
    if torch.is_grad_enabled() and tensor.requires_grad and (dtype is None or dtype.is_floating_point or dtype.is_complex):
        return cast(torch.Tensor, _Transfer.apply(tensor, session, device, dtype, copy, mf))
    return _transfer(session, tensor, device, dtype, copy, mf)


def _dispatch_sdpa(session: RemoteSession, func: Any, args: tuple[object, ...], kw: dict[str, object]) -> object:
    if not (torch.is_grad_enabled() and _any_requires_grad((args, kw))):
        return session.run_op("aten.scaled_dot_product_attention.default", args, kw)
    query = args[0] if len(args) > 0 else kw.get("query")
    key = args[1] if len(args) > 1 else kw.get("key")
    value = args[2] if len(args) > 2 else kw.get("value")
    attn_mask = args[3] if len(args) > 3 else kw.get("attn_mask")
    dropout_p = args[4] if len(args) > 4 else kw.get("dropout_p", 0.0)
    is_causal = bool(args[5] if len(args) > 5 else kw.get("is_causal", False))
    scale = args[6] if len(args) > 6 else kw.get("scale")
    enable_gqa = bool(args[7] if len(args) > 7 else kw.get("enable_gqa", False))
    if isinstance(query, torch.Tensor) and isinstance(key, torch.Tensor):
        if is_causal and attn_mask is None:
            q_len, k_len = query.size(-2), key.size(-2)
            causal = torch.ones((q_len, k_len), dtype=torch.bool, device=query.device).tril()
            attn_mask = torch.zeros((q_len, k_len), dtype=query.dtype, device=query.device).masked_fill(~causal, float("-inf"))
            is_causal = False
        elif isinstance(attn_mask, torch.Tensor) and attn_mask.dtype == torch.bool:
            attn_mask = torch.zeros(attn_mask.shape, dtype=query.dtype, device=query.device).masked_fill(~attn_mask, float("-inf"))
    return func(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)


def encode_op_arg(
    value: object,
    session: RemoteSession,
    encode_custom: Callable[[object], worker_pb2.OpArg | None],
) -> worker_pb2.OpArg:
    """Encodes an op argument into worker_pb2.OpArg, delegating custom leaves to encode_custom."""
    if (custom := encode_custom(value)) is not None:
        return custom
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
        return worker_pb2.OpArg(device_val="" if _check_remote_device(session, value) else str(value))
    if isinstance(value, (torch.memory_format, torch.layout)):
        key = "memory_format_val" if isinstance(value, torch.memory_format) else "layout_val"
        return worker_pb2.OpArg(**{key: str(value).removeprefix("torch.")})  # pyright: ignore[reportArgumentType]
    if _is_seq(value):
        items = [encode_op_arg(item, session, encode_custom) for item in value]
        return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=items, is_tuple=isinstance(value, tuple)))
    raise TypeError(f"unsupported remote ATen argument type {type(value).__name__}")


def _encode_arg(value: object, session: RemoteSession, temp_tensors: list[RemoteTensor]) -> worker_pb2.OpArg:
    def _encode_tensor(item: object) -> worker_pb2.OpArg | None:
        if isinstance(item, RemoteTensor):
            if item.session is not session:
                raise RuntimeError("cannot mix RemoteTensors from different sessions")
            return worker_pb2.OpArg(tensor_handle=item.handle)
        if isinstance(item, torch.Tensor):
            if item.ndim != 0:
                raise RuntimeError(f"Expected all tensors on the same device, got {item.device} and {session.device}")
            temp_tensors.append(session.put_tensor(item))
            return worker_pb2.OpArg(tensor_handle=temp_tensors[-1].handle)
        return None

    return encode_op_arg(value, session, _encode_tensor)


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
    if isinstance(args[0], RemoteTensor) and isinstance(dev, torch.device) and dev.type == "meta":
        dev = session.device
    return _transfer(
        session,
        args[0],
        dev if isinstance(dev, torch.device) else None,
        dt if isinstance(dt, torch.dtype) else None,
        copy,
        mf if isinstance(mf, torch.memory_format) else None,
    )


def _dispatch_like_to_remote(
    session: RemoteSession, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> object | None:
    if not (args and isinstance(args[0], torch.Tensor) and not isinstance(args[0], RemoteTensor)):
        return None
    target_dev = kwargs.get("device")
    if not (isinstance(target_dev, torch.device) and target_dev.type == session.device.type):
        return None
    _check_remote_device(session, target_dev)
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
        return RemoteTensor(args[0].handle_ref, tuple(args[0].shape), args[0].dtype, stride=tuple(args[0].stride()))
    if str(func) == "prims.fma.default" and len(args) == 3 and not kwargs:
        a, b, c = args
        if isinstance(a, torch.Tensor) and isinstance(b, (torch.Tensor, int, float)) and isinstance(c, torch.Tensor):
            return torch.add(torch.mul(a, b), c)
    if _find_session(args) is not None and isinstance(target_dev := kwargs.get("device"), torch.device) and target_dev.type == "meta":
        # C++ kernels read self.device() as "meta" on meta-backed RemoteTensors; keep them remote.
        kwargs = {**kwargs, "device": session.device}
    if (moved := _dispatch_to(session, func, args, kwargs)) is not None:
        return moved
    if (created := _dispatch_like_to_remote(session, func, args, kwargs)) is not None:
        return created
    if func == torch.ops.aten.copy_.default and len(args) >= 2:
        dst, src = args[0], args[1]
        if isinstance(dst, torch.Tensor) and not isinstance(dst, RemoteTensor) and isinstance(src, RemoteTensor):
            return func(dst, src.session.get_tensor(src), *args[2:], **dict(kwargs))
        if isinstance(dst, RemoteTensor) and isinstance(src, torch.Tensor) and not isinstance(src, RemoteTensor):
            session.run_op("aten.copy_.default", (dst, session.put_tensor(src), *args[2:]), kwargs, mutated_target=dst)
            return dst
    if isinstance(target_dev := kwargs.get("device"), torch.device) and target_dev.type != session.device.type:
        # Factory-like ops targeting CPU/meta execute locally via meta stubs.
        session.abort_capture(f"local host op {func}")
        local_args = tuple(torch.empty(a.shape, dtype=a.dtype, device="meta") if isinstance(a, RemoteTensor) else a for a in args)
        return func(*local_args, **dict(kwargs))
    return session.run_op(str(func), args, kwargs, mutated_target=_mutated_target(func, args, kwargs))


class _Handle:
    __slots__ = ("session", "handle", "read_only")

    def __init__(self, session: RemoteSession, handle: int, read_only: bool = False) -> None:
        self.session, self.handle, self.read_only = session, handle, read_only

    def __del__(self) -> None:
        if self.handle:
            self.session.enqueue_free(self.handle)


def _active_fake_mode() -> FakeTensorMode | None:
    """Returns the innermost active FakeTensorMode on the dispatch stack, or None."""
    for mode in reversed(_get_current_dispatch_mode_stack()):
        if isinstance(mode, FakeTensorMode):
            return mode
    return None


def _dispatch_fake(
    func: Any,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    first: RemoteTensor,
) -> object:
    session = first.session
    fake_mode = maybe_get_fake_mode(first._elem) or _active_fake_mode() or detect_fake_mode()  # pyright: ignore[reportPrivateUsage]

    def _unwrap(value: object) -> object:
        if isinstance(value, RemoteTensor):
            elem = value._elem  # pyright: ignore[reportPrivateUsage]
            return fake_mode.from_tensor(elem) if type(elem) is torch.Tensor and fake_mode is not None else elem
        if isinstance(value, torch.Tensor) and is_fake_tensor(value) and value.device.type == session.device.type:
            return value.to("meta")
        return value

    u_args = cast(tuple[object, ...], pytree.tree_map(_unwrap, args))
    u_kw = cast(dict[str, object], pytree.tree_map(_unwrap, dict(kwargs)))
    if (dev := target_device(func, u_args, u_kw)) is not None and (
        dev.type == session.device.type
        or (
            dev.type == "cpu"
            and isinstance(first._elem, FunctionalTensor)  # pyright: ignore[reportPrivateUsage]
            and (not torch.is_grad_enabled() or func == torch.ops.aten._to_copy.default)
        )
    ):
        u_args, u_kw = rewrite_device_arg(func, u_args, u_kw, torch.device("meta"))
    out = func(*u_args, **u_kw)
    mutated = _mutated_target(func, args, kwargs)
    if (
        mutated is not None
        and isinstance(out, torch.Tensor)
        and out is mutated._elem  # pyright: ignore[reportPrivateUsage]
        and tuple(out.shape) == tuple(mutated.shape)
        and tuple(out.stride()) == tuple(mutated.stride())
        and out.dtype == mutated.dtype
    ):
        return mutated
    return pytree.tree_map(
        _wrap_fake_meta_fn(session),
        out,
    )


def _wrap_fake_meta_fn(session: RemoteSession) -> Callable[[object], object]:
    def _wrap(value: object) -> object:
        return RemoteTensor.from_fake(session, value) if isinstance(value, torch.Tensor) and value.device.type == "meta" else value

    return _wrap


def _fake_remote_for_dispatch(args: tuple[object, ...], kwargs: Mapping[str, object]) -> RemoteTensor | None:
    if (first := _first_fake_remote((args, kwargs))) is not None:
        return first
    return next(iter_remote_tensors((args, kwargs)), None) if _active_fake_mode() is not None else None


class RemoteTensor(torch.Tensor):
    """Tensor subclass holding a remote worker handle, shape, stride, and dtype."""

    handle_ref: _Handle
    handle: int
    session: RemoteSession
    _elem: torch.Tensor

    @staticmethod
    def __new__(
        cls: type[RemoteTensor],
        handle_ref: _Handle,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        requires_grad: bool = False,
        stride: tuple[int, ...] | None = None,
    ) -> RemoteTensor:
        # Back with "meta" storage so C++ indexing never opens a local CUDA DeviceGuard on CPU-only hosts.
        make_sub: Callable[..., RemoteTensor] = getattr(torch.Tensor, "_make_wrapper_subclass")
        sub_kw: dict[str, object] = {"dtype": dtype, "device": "meta", "requires_grad": requires_grad}
        if stride is not None:
            sub_kw["strides"] = stride
        tensor = make_sub(cls, shape, **sub_kw)
        with no_dispatch():
            elem = (
                torch.empty_strided(shape, stride, dtype=dtype, device="meta")
                if stride is not None
                else torch.empty(shape, dtype=dtype, device="meta")
            )
        _register_elem_handle(elem, handle_ref)
        tensor._elem = elem
        tensor.handle_ref, tensor.handle, tensor.session = handle_ref, handle_ref.handle, handle_ref.session
        return tensor

    def __init__(
        self,
        handle_ref: _Handle,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        requires_grad: bool = False,
        stride: tuple[int, ...] | None = None,
    ) -> None:
        del handle_ref, shape, dtype, requires_grad, stride

    @classmethod
    def from_elem(
        cls,
        elem: torch.Tensor,
        handle_ref: _Handle,
        *,
        outer_size: Sequence[int] | None = None,
        outer_stride: Sequence[int] | None = None,
    ) -> RemoteTensor:
        """Reconstructs a live RemoteTensor from an unwrapped _elem tensor and its worker handle."""
        make_sub: Callable[..., RemoteTensor] = getattr(torch.Tensor, "_make_wrapper_subclass")
        size = tuple(outer_size) if outer_size is not None else tuple(elem.shape)
        stride = tuple(outer_stride) if outer_stride is not None else tuple(elem.stride())
        tensor = make_sub(cls, size, strides=stride, dtype=elem.dtype, device="meta", requires_grad=False)
        tensor._elem = elem
        tensor.handle_ref, tensor.handle, tensor.session = handle_ref, handle_ref.handle, handle_ref.session
        return tensor

    @classmethod
    def from_fake(
        cls,
        session: RemoteSession,
        elem: torch.Tensor,
        *,
        outer_size: Sequence[int | torch.SymInt] | None = None,
        outer_stride: Sequence[int | torch.SymInt] | None = None,
    ) -> RemoteTensor:
        """Creates a trace-only RemoteTensor wrapping a FakeTensor or FunctionalTensor without a worker handle."""
        make_sub: Callable[..., RemoteTensor] = getattr(torch.Tensor, "_make_wrapper_subclass")
        size = tuple(outer_size) if outer_size is not None else tuple(elem.shape)
        stride = tuple(outer_stride) if outer_stride is not None else tuple(elem.stride())
        # Use device="cpu" only for FunctionalTensor wrappers inside AOTAutograd so AutogradCPU
        # decomposes CompositeImplicitAutograd ops such as F.cross_entropy. Keep FakeTensor
        # wrappers on device="meta" so C++ kernels reading self.options() pass device="meta"
        # rather than device="cpu" during Dynamo tracing and FX lowering.
        wrapper_device = "cpu" if isinstance(elem, FunctionalTensor) else "meta"
        tensor = make_sub(
            cls, size, strides=stride, dtype=elem.dtype, device=wrapper_device, requires_grad=elem.requires_grad
        )
        tensor._elem = elem
        tensor.handle_ref, tensor.handle, tensor.session = _Handle(session, 0), 0, session
        return tensor

    @property
    def is_fake(self) -> bool:
        """Returns True when this RemoteTensor is a trace-only wrapper without a worker handle."""
        return self.handle_ref.handle == 0 or is_fake_tensor(self._elem)

    @property
    def fake_elem(self) -> torch.Tensor:
        """Returns the inner meta or FakeTensor backing this RemoteTensor."""
        return self._elem

    def __tensor_flatten__(self) -> tuple[list[str], tuple[str, str]]:
        return ["_elem"], (self.session.session_id, str(self.session.device))

    @classmethod
    def __tensor_unflatten__(
        cls,
        inner_tensors: Mapping[str, object],
        metadata: tuple[str, str],
        outer_size: Sequence[int | torch.SymInt],
        outer_stride: Sequence[int | torch.SymInt],
    ) -> RemoteTensor:
        session_id, _ = metadata
        with _active_lock:
            session = _sessions_by_id.get(session_id)
        if session is None:
            raise RuntimeError(f"remote session {session_id!r} is no longer active")
        elem = inner_tensors["_elem"]
        assert isinstance(elem, torch.Tensor)
        if (handle_ref := elem_handle_ref(elem)) is not None:
            return cls.from_elem(
                elem,
                handle_ref,
                outer_size=tuple(int(d) for d in outer_size),
                outer_stride=tuple(int(s) for s in outer_stride),
            )
        return cls.from_fake(session, elem, outer_size=outer_size, outer_stride=outer_stride)

    @property
    def device(self) -> torch.device:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.session.device

    @property
    def is_cpu(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.session.device.type == "cpu"

    @property
    def is_cuda(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.session.device.type == "cuda"

    @property
    def is_meta(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]
        return False

    @classmethod
    def from_meta(cls, session: RemoteSession, meta: worker_pb2.TensorMeta) -> RemoteTensor:
        shape = tuple(int(d) for d in meta.shape)
        stride = tuple(int(s) for s in meta.stride) if len(meta.stride) == len(shape) else None
        handle_ref = _Handle(session, int(meta.handle), read_only=bool(meta.read_only))
        return cls(handle_ref, shape, worker_server.resolve_dtype(meta.dtype), stride=stride)

    def __repr__(self, *, tensor_contents: object = None) -> str:
        del tensor_contents
        return f"RemoteTensor(shape={list(self.shape)}, dtype={self.dtype}, device='{self.device}', handle={self.handle})"

    @classmethod
    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        if (first_fake := _fake_remote_for_dispatch(args, kw)) is not None:
            return _dispatch_fake(func, args, kw, first_fake)
        session = _find_session((args, kw))
        return NotImplemented if session is None else _dispatch_aten(session, func, args, kw)


def _call_eager_tf(
    mode: _RemoteFunctionMode, func: Any, args: tuple[object, ...], kw: dict[str, object]
) -> object:
    return mode.dispatch_eager(func, args, kw)


_disable_compile: Callable[[Callable[..., object]], Callable[..., object]] = getattr(torch.compiler, "disable")
_call_eager_tf_disabled = _disable_compile(_call_eager_tf)


def _device_type_hint(value: object) -> str | None:
    if isinstance(value, torch.device):
        return value.type
    if isinstance(value, str):
        return value.split(":", 1)[0]
    return None


def is_host_transfer(session: RemoteSession, func: Any, args: tuple[object, ...], kw: Mapping[str, object]) -> bool:
    """Returns True when func transfers a RemoteTensor to a non-remote device."""
    first = args[0] if args else None
    if func is torch.Tensor.cpu and isinstance(first, RemoteTensor) and session.device.type != "cpu":
        return True
    if func is torch.Tensor.to and isinstance(first, RemoteTensor):
        dev_arg = kw.get("device")
        if dev_arg is None and len(args) > 1:
            dev_arg = args[1]
        dev_type = _device_type_hint(_normalize_tpu_device_str(session, dev_arg))
        if dev_type is None and isinstance(dev_arg, torch.Tensor):
            dev_type = dev_arg.device.type
        if dev_type is not None and dev_type != session.device.type and dev_type != "meta":
            return True
    return False


def _resolve_client_device(remote_device: str) -> torch.device:
    """Maps a worker's reported device string to a client-side torch.device.

    When a TorchTPU worker reports 'tpu' or 'tpu:N', uses torch.device('tpu', 0)
    if the client's PyTorch runtime registered the 'tpu' PrivateUse1 backend.
    CPU-only clients without torch_tpu fall back to _REMOTE_XLA_DEVICE so
    RemoteTensor and autocast queries use a valid local torch.device type while
    preserving session.remote_device == 'tpu:N'.
    """
    prefix = remote_device.strip().lower().split(":", 1)[0]
    if prefix == "tpu":
        try:
            return torch.device("tpu", 0)
        except RuntimeError:
            return _REMOTE_XLA_DEVICE
    if prefix == "xla":
        return _REMOTE_XLA_DEVICE
    return _REMOTE_CUDA_DEVICE


def _normalize_tpu_device_str(session: RemoteSession, value: object) -> object:
    """Maps 'tpu' and 'tpu:0' strings to session.device on CPU-only TPU sessions."""
    if (
        not isinstance(value, str)
        or session.device.type != "xla"
        or not torchtpu_runtime.is_tpu_device_name(value)
    ):
        return value
    idx = torchtpu_runtime.parse_tpu_device_index(value)
    if idx not in (None, 0):
        raise ValueError(f"remote TPU device index {idx} out of range (available: 1)")
    return session.device


def _unavailable_remote_indexing(session: RemoteSession, func: object, args: tuple[object, ...]) -> bool:
    """Returns True when indexing a raw remote-device FakeTensor would fail without a local device."""
    if func not in (torch.Tensor.__getitem__, torch.Tensor.__setitem__):
        return False
    if not (args and isinstance(args[0], torch.Tensor) and not isinstance(args[0], RemoteTensor)):
        return False
    dev_type = args[0].device.type
    if dev_type != session.device.type:
        return False
    return (dev_type == "cuda" and session.cuda_shimmed) or dev_type in ("xla", "tpu")


def _skip_top_level_dynamo_frame(code: types.CodeType) -> None:
    """Marks a code object so TorchDynamo skips top-level PEP 523 frame entry.

    TorchDynamo still inlines the function when tracing compiled user code, so
    in-graph host-transfer, factory, indexing, and autocast checks stay active.
    Skipping top-level entry avoids recompiling the mode hook when pre-graph
    bytecode evaluates tensor attributes such as ``param.grad`` while
    ``eval_frame`` is active.
    """
    _set_code_exec_strategy(
        code, _DynamoFrameExecStrategy(_DynamoFrameAction.SKIP, _DynamoFrameAction.SKIP)
    )


class _RemoteFunctionMode(TorchFunctionMode):
    def __init__(self, session: RemoteSession) -> None:
        super().__init__()
        self._session = session

    def __torch_function__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = dict(kwargs) if kwargs else {}
        if "device" in kw:
            kw["device"] = _normalize_tpu_device_str(self._session, kw["device"])
        if func is torch.Tensor.to and len(args) >= 2 and isinstance(args[1], str):
            norm_dev = _normalize_tpu_device_str(self._session, args[1])
            if norm_dev is not args[1]:
                args = (args[0], norm_dev, *args[2:])
        if torch.compiler.is_compiling():
            if (
                (func in (torch.tensor, torch.as_tensor) and kw.get("device") is not None)
                or is_host_transfer(self._session, func, args, kw)
                or _unavailable_remote_indexing(self._session, func, args)
            ):
                return _call_eager_tf_disabled(self, func, args, kw)
            args, kw = _apply_autocast(self._session, func, args, kw)
            return func(*args, **kw)
        if _active_fake_mode() is not None or _first_fake_remote((args, kw)) is not None:
            args, kw = _apply_autocast(self._session, func, args, kw)
            return func(*args, **kw)
        return self.dispatch_eager(func, args, kw)

    def dispatch_eager(self, func: Any, args: tuple[object, ...], kw: dict[str, object]) -> object:
        first = args[0] if args else None
        if self._session.cuda_shimmed:
            if (
                func is torch.Tensor.pin_memory
                and isinstance(first, torch.Tensor)
                and not isinstance(first, RemoteTensor)
                and first.device.type == "cpu"
            ):
                pin_dev = args[1] if len(args) > 1 else kw.get("device")
                if pin_dev is None or _check_remote_device(self._session, pin_dev):
                    return first
            if (
                kw.get("pin_memory")
                and not _check_remote_device(self._session, kw.get("device"))
                and not (kw.get("device") is None and isinstance(first, RemoteTensor))
            ):
                kw["pin_memory"] = False
        if (
            func is torch.Tensor.__setitem__
            and len(args) == 3
            and isinstance(first, RemoteTensor)
            and isinstance(args[2], (bool, int, float))
        ):
            scalar = first.session.run_op(
                "aten.full.default", ((), args[2]), {"dtype": first.dtype, "device": first.session.device}
            )
            return func(first, args[1], scalar, **kw)
        if func is torch.Tensor.to and isinstance(first, torch.Tensor):
            dev, dt, copy, mf = _parse_to_args(args[1:], kw)
            if (moved := _move_tensor(self._session, first, dev, dt, copy, mf)) is not None:
                return moved
        if func is torch.Tensor.cuda and self._session.device.type == "cuda" and isinstance(first, torch.Tensor):
            dev = _to_device(args[1] if len(args) >= 2 else kw.get("device")) or self._session.device
            mf = kw.get("memory_format")
            moved = _move_tensor(self._session, first, dev, None, False, mf if isinstance(mf, torch.memory_format) else None)
            if moved is not None:
                return moved
        if func is torch.Tensor.cpu and isinstance(first, RemoteTensor):
            mf = kw.get("memory_format")
            moved = _move_tensor(
                self._session, first, torch.device("cpu"), None, False, mf if isinstance(mf, torch.memory_format) else None
            )
            if moved is not None:
                return moved
        if func is torch.Tensor.numpy and isinstance(first, RemoteTensor):
            return first.session.get_tensor(first).numpy(*args[1:], **kw)
        if func is getattr(torch.Tensor, "tolist") and isinstance(first, RemoteTensor):
            tolist_fn: Callable[[], object] = getattr(first.session.get_tensor(first), "tolist")
            return tolist_fn()
        if func in (torch.tensor, torch.as_tensor) and _check_remote_device(self._session, kw.get("device")):
            dt = args[1] if func is torch.as_tensor and len(args) > 1 else kw.get("dtype")
            dtype = dt if isinstance(dt, torch.dtype) else None
            if func is torch.as_tensor and isinstance(first, torch.Tensor):
                moved = _move_tensor(self._session, first, self._session.device, dtype, False, None)
                assert moved is not None
                return moved
            if isinstance(first, RemoteTensor):
                copied = _transfer(self._session, first, self._session.device, dtype, True, None)
                assert copied is not None
                if kw.get("requires_grad"):
                    copied.requires_grad_(True)
                return copied
            kw["device"] = "cpu"
            cpu_t = func(*args, **kw)
            assert isinstance(cpu_t, torch.Tensor)
            rem = self._session.put_tensor(cpu_t)
            if cpu_t.requires_grad:
                rem.requires_grad_(True)
            return rem
        if _find_session((args, kw)) is self._session:
            if func is getattr(torch.Tensor, "backward") or func is getattr(torch.autograd, "backward"):
                self._session.record_backward(args, kw)
            args, kw = _apply_autocast(self._session, func, args, kw)
            if func is torch.nn.functional.scaled_dot_product_attention:
                return _dispatch_sdpa(self._session, func, args, kw)
        return func(*args, **kw)


_skip_top_level_dynamo_frame(_RemoteFunctionMode.__torch_function__.__code__)


def _copy_meta_elem(dst: torch.Tensor, src: torch.Tensor, src_ref: _Handle) -> torch.Tensor:
    session = src_ref.session
    src_remote = RemoteTensor.from_elem(src, src_ref)
    if (dst_ref := elem_handle_ref(dst)) is not None:
        if dst_ref.session is not session:
            raise RuntimeError("cannot mix RemoteTensors from different sessions")
        dst_remote = RemoteTensor.from_elem(dst, dst_ref)
        session.run_op("aten.copy_.default", (dst_remote, src_remote), {}, mutated_target=dst_remote)
        return dst
    restrided = session.run_op(
        "aten.empty_strided.default",
        (tuple(dst.shape), tuple(dst.stride())),
        {"dtype": dst.dtype, "device": session.device},
    )
    assert isinstance(restrided, RemoteTensor)
    session.run_op("aten.copy_.default", (restrided, src_remote), {}, mutated_target=restrided)
    _register_elem_handle(dst, restrided.handle_ref)
    return dst


def _wrap_mode_callable(mode: TorchDispatchMode, fn: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped(*args: object, **kwargs: object) -> object:
        with mode:
            return fn(*args, **kwargs)

    return _wrapped


class _RemoteDispatchMode(TorchDispatchMode):
    supports_higher_order_operators = True

    def __init__(self, session: RemoteSession) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._session = session

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        if isinstance(func, HigherOrderOperator):
            if _active_fake_mode() is None and _first_fake_remote((args, kw)) is None:
                kernels = cast(Mapping[object, object], getattr(func, "py_kernels", {}))
                dispatch_key: Any = getattr(torch._C, "DispatchKey")  # pyright: ignore[reportPrivateUsage]
                kernel = kernels.get(dispatch_key.CompositeExplicitAutograd)
                if kernel is None:
                    kernel = kernels.get(dispatch_key.CompositeImplicitAutograd)
                if callable(kernel):
                    self._session.abort_capture(f"higher-order op {func}")
                    if func is torch.ops.higher_order.while_loop:
                        with self:
                            return kernel(*args, **kw)
                    wrapped_args = tuple(_wrap_mode_callable(self, a) if callable(a) else a for a in args)
                    return kernel(*wrapped_args, **kw)
            return cast(object, func(*args, **kw))
        if (first_fake := _fake_remote_for_dispatch(args, kw)) is not None:
            return _dispatch_fake(func, args, kw, first_fake)
        if _find_session((args, kw)) is not None or _check_remote_device(self._session, kw.get("device")):
            return _dispatch_aten(self._session, func, args, kw)
        if (
            func == torch.ops.aten.zeros.default
            and isinstance(dev := kw.get("device"), torch.device)
            and dev.type == "meta"
            and torch._C._current_graph_task_id() != -1  # pyright: ignore[reportPrivateUsage]
        ):
            # C++ autograd materializes zero tangents on self.device() ("meta" for RemoteTensor).
            return _dispatch_aten(self._session, func, args, {**kw, "device": self._session.device})
        if (
            func == torch.ops.aten.copy_.default
            and len(args) >= 2
            and isinstance(dst := args[0], torch.Tensor)
            and isinstance(src := args[1], torch.Tensor)
            and dst.device.type == "meta"
            and src.device.type == "meta"
            and (src_ref := elem_handle_ref(src)) is not None
        ):
            return _copy_meta_elem(dst, src, src_ref)
        if self._session.cuda_shimmed:
            if (
                func == torch.ops.aten._pin_memory.default
                and len(args) >= 1
                and isinstance(args[0], torch.Tensor)
                and args[0].device.type == "cpu"
                and (len(args) < 2 or args[1] is None or _check_remote_device(self._session, args[1]))
            ):
                return args[0]
            if kw.get("pin_memory"):
                kw = {**kw, "pin_memory": False}
        if not str(func).startswith("profiler."):
            self._session.abort_capture(f"local host op {func}")
        return func(*args, **kw)


class _DynamoEagerRemoteMode(TorchDispatchMode):
    """Routes eager remote factory and transfer ops during Dynamo tracing to the session.

    TorchDynamo clears active TorchDispatchModes while tracing frames before it runs
    eager Python helpers such as OptimizerVariable._init_group and move_step_if_cpu.
    This mode intercepts only non-fake ops targeting the remote device while no
    FakeTensorMode is active on the dispatch stack.
    """

    supports_higher_order_operators = True

    def __init__(self, session: RemoteSession) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._session = session

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        return True

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        kw = kwargs or {}
        if (
            isinstance(func, HigherOrderOperator)
            or _active_fake_mode() is not None
            or _first_fake_remote((args, kw)) is not None
            or any(isinstance(t, torch.Tensor) and is_fake_tensor(t) for t in pytree.tree_leaves((args, kw)))
        ):
            return cast(object, func(*args, **kw))
        if _check_remote_device(self._session, target_device(func, args, kw)):
            return _dispatch_aten(self._session, func, args, kw)
        return func(*args, **kw)


class _DynamoFactoryCallbacks:
    """Keeps remote factory dispatch active for eager Dynamo optimizer helpers on the session thread."""

    def __init__(self, session: RemoteSession) -> None:
        self._session = session
        self._thread_id = threading.get_ident()
        self._mode_stacks: list[contextlib.ExitStack] = []

    def _on_start(self, cb_args: CallbackArgs) -> None:
        if (
            threading.get_ident() != self._thread_id
            or cb_args.callback_trigger != CallbackTrigger.DYNAMO
            or self._session.closed
        ):
            return
        if active_session() is not None and active_session() is not self._session:
            return
        stack = contextlib.ExitStack()
        stack.enter_context(_DynamoEagerRemoteMode(self._session))
        self._mode_stacks.append(stack)

    def _on_end(self, cb_args: CallbackArgs) -> None:
        if (
            threading.get_ident() != self._thread_id
            or cb_args.callback_trigger != CallbackTrigger.DYNAMO
            or not self._mode_stacks
        ):
            return
        self._mode_stacks.pop().close()

    def ensure_registered(self) -> None:
        if self._session.closed:
            return
        _skip_top_level_dynamo_frame(_RemoteFunctionMode.__torch_function__.__code__)
        if self._on_start not in callback_handler.start_callbacks:
            callback_handler.register_start_callback(self._on_start)
        if self._on_end not in callback_handler.end_callbacks:
            callback_handler.register_end_callback(self._on_end)

    def __enter__(self) -> _DynamoFactoryCallbacks:
        self.ensure_registered()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._on_start in callback_handler.start_callbacks:
            callback_handler.remove_start_callback(self._on_start)
        if self._on_end in callback_handler.end_callbacks:
            callback_handler.remove_end_callback(self._on_end)
        if threading.get_ident() == self._thread_id:
            while self._mode_stacks:
                self._mode_stacks.pop().close()
        else:
            self._mode_stacks.clear()


@dataclass(frozen=True)
class RemoteDeviceProperties:
    """Physical CUDA device properties reported by TensorWorker for a remote session.

    TensorWorker populates CreateSessionResponse.device_properties for CUDA
    sessions, and interpreted vxpu.remote sessions expose these fields through
    _cuda_shim. Unmodified client libraries such as Hugging Face transformers,
    torchao, and accelerate query torch.cuda.get_device_capability(),
    get_device_properties(), and mem_get_info() before they emit operators. For
    example, choosing BF16 dequantization over native FP8 doubles weight memory
    when capability reads (0, 0). In addition, transformers computes MoE memory
    bandwidth in transformers/integrations/moe.py:_cuda_strategy from memory
    clock rate and bus width.

    The server-side compiled serving path in vxpu/pkg/planner does not depend on
    CreateSessionResponse.device_properties. The long-term goal is a virtualized
    accelerator where interpreted mode expresses and compiles the logical model
    without tying the client to a specific physical GPU. In that model, the
    server owns hardware selection and quantization lowering. Until then,
    interpreted sessions expose the active GPU's real properties so unmodified
    client libraries run.
    """

    name: str
    major: int = 0
    minor: int = 0
    total_memory: int = 0
    free_memory: int = 0
    multi_processor_count: int = 0
    memory_clock_rate: int = 0
    memory_bus_width: int = 0
    clock_rate: int = 0
    L2_cache_size: int = 0
    is_integrated: bool = False
    warp_size: int = 0
    gcnArchName: str = ""


@contextlib.contextmanager
def _cuda_shim(session: RemoteSession) -> Generator[None, None, None]:
    """Installs a narrowly scoped, reversible torch.cuda and torch.accelerator shim on GPU-less hosts only.

    The shim overrides torch.cuda device, stream, and event queries, torch.Event
    for CUDA devices, and torch.accelerator stream and device queries so
    CUDA-built PyTorch wheels do not query a local GPU when none is visible. It
    returns session.remote_device_properties fields from
    get_device_capability(), get_device_properties(), and mem_get_info() so
    unmodified client libraries that branch on physical CUDA properties can run
    in interpreted passthrough sessions. See RemoteDeviceProperties for the
    boundary with server-side compiled serving and the long-term virtualization
    direction. The RNG shims back torch.cuda seed and state calls with a
    client-local torch.Generator for compatibility on GPU-less hosts; they do
    not seed or synchronize random ops executed on the remote TensorWorker.
    """
    if torch.cuda.is_available():
        yield
        return

    rng = torch.Generator()
    props = session.remote_device_properties

    def _set_dev(device: object = None) -> None:
        if device is not None:
            _check_remote_device(session, _to_device(device))

    class _RemoteCudaDevice:
        def __init__(self, device: object = None) -> None:
            _set_dev(device)
            self.idx = 0

        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            del exc

    def _sync(device: object = None) -> None:
        _set_dev(device)
        session.sync()

    def _name(device: object = None) -> str:
        _set_dev(device)
        return props.name

    def _props(device: object = None) -> RemoteDeviceProperties:
        _set_dev(device)
        return props

    def _capability(device: object = None) -> tuple[int, int]:
        _set_dev(device)
        return (props.major, props.minor)

    def _mem_get_info(device: object = None) -> tuple[int, int]:
        _set_dev(device)
        free = props.free_memory if props.free_memory > 0 else props.total_memory
        return (free, props.total_memory)

    def _manual_seed(seed: int) -> None:
        rng.manual_seed(int(seed))

    def _get_rng_state(device: object = "cuda") -> torch.Tensor:
        _set_dev(device)
        return rng.get_state()

    def _set_rng_state(new_state: torch.Tensor, device: object = "cuda") -> None:
        _set_dev(device)
        rng.set_state(new_state)

    def _set_rng_state_all(states: list[torch.Tensor]) -> None:
        if states:
            rng.set_state(states[0])

    def _bf16_supported(including_emulation: bool = True) -> bool:
        del including_emulation
        if props.major > 0:
            return props.major >= 8
        return True

    class _RemoteStream:
        def __init__(self) -> None:
            self.device = _REMOTE_CUDA_DEVICE
            self.device_index = 0
            self.stream_id = 0

        def is_capturing(self) -> bool:
            return False

        def synchronize(self) -> None:
            session.sync()

        def query(self) -> bool:
            return True

    orig_torch_event: Any = torch.Event

    class _RemoteEvent:
        def __init__(
            self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False, external: bool = False
        ) -> None:
            del blocking, interprocess, external
            self.device, self.event_id = _REMOTE_CUDA_DEVICE, 0
            self._enable_timing = bool(enable_timing)
            self._recorded_ns: int | None = None
            self._recorded_work_seq: int | None = None

        def record(self, stream: object = None) -> None:
            del stream
            if self._enable_timing:
                session.sync()
                self._recorded_ns = time.perf_counter_ns()
            self._recorded_work_seq = session.work_seq

        def wait(self, stream: object = None) -> None:
            del stream

        def query(self) -> bool:
            return True

        def synchronize(self) -> None:
            if self._recorded_work_seq is not None:
                session.sync_work_seq(self._recorded_work_seq)

        def elapsed_time(self, end_event: object) -> float:
            if not isinstance(end_event, _RemoteEvent):
                raise TypeError(f"elapsed_time expected a CUDA Event, got {type(end_event).__name__}")
            if not self._enable_timing or not end_event._enable_timing:
                raise RuntimeError("elapsed_time requires both events to be created with enable_timing=True")
            if self._recorded_ns is None or end_event._recorded_ns is None:
                raise RuntimeError("both events must be recorded before calling elapsed_time")
            return (end_event._recorded_ns - self._recorded_ns) / 1e6

    class _RemoteTorchEventMeta(type):
        def __instancecheck__(cls, instance: object) -> bool:
            return super().__instancecheck__(instance) or isinstance(instance, (_RemoteEvent, orig_torch_event))

        def __subclasscheck__(cls, subclass: type) -> bool:
            return super().__subclasscheck__(subclass) or issubclass(subclass, (_RemoteEvent, orig_torch_event))

    class _RemoteTorchEvent(metaclass=_RemoteTorchEventMeta):
        def __new__(
            cls, device: object = None, *, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False
        ) -> Any:
            kw = {"enable_timing": enable_timing, "blocking": blocking, "interprocess": interprocess}
            if device is None or _check_remote_device(session, device):
                return _RemoteEvent(**kw)
            return orig_torch_event(device, **kw)

    def _current_stream(device: object = None, /) -> _RemoteStream:
        _set_dev(device)
        return _RemoteStream()

    def _manual_seed_all(seed: int) -> None:
        _manual_seed(seed)

    def _accel_set_dev(device: object = None) -> None:
        _set_dev(device)

    def _accel_sync(device: object = None) -> None:
        _sync(device)

    # Keep distinct callables across torch.cuda and torch.accelerator so TorchDynamo's
    # function handler registry never sees the same function object twice.
    rng_overrides: dict[str, object] = {
        "manual_seed": _manual_seed, "manual_seed_all": _manual_seed_all,
        "seed": lambda: int(rng.seed()), "seed_all": lambda: int(rng.seed()),
        "initial_seed": lambda: int(rng.initial_seed()),
        "get_rng_state": _get_rng_state, "get_rng_state_all": lambda: [rng.get_state()],
        "set_rng_state": _set_rng_state, "set_rng_state_all": _set_rng_state_all,
    }
    overrides: dict[str, object] = {
        "_lazy_init": lambda: None, "is_available": lambda: True, "is_initialized": lambda: True,
        "is_bf16_supported": _bf16_supported,
        "is_current_stream_capturing": lambda: False,
        "device_count": lambda: 1, "current_device": lambda: 0, "set_device": _set_dev,
        "device": _RemoteCudaDevice, "Event": _RemoteEvent, "synchronize": _sync,
        "empty_cache": lambda: session.flush_frees(),
        "get_device_capability": _capability, "get_device_name": _name,
        "get_device_properties": _props, **rng_overrides,
    }
    if props.total_memory > 0:
        overrides["mem_get_info"] = _mem_get_info
    accel_overrides: dict[str, object] = {
        "current_device_index": lambda: 0,
        "set_device_index": _accel_set_dev,
        "current_stream": _current_stream,
        "synchronize": _accel_sync,
        "empty_cache": lambda: session.flush_frees(),
    }
    saved = {k: getattr(torch.cuda, k) for k in overrides}
    cuda_random = torch.cuda.random
    saved_rng = {k: getattr(cuda_random, k) for k in rng_overrides}
    saved_accel = {k: getattr(torch.accelerator, k) for k in accel_overrides}
    for k, v in overrides.items():
        setattr(torch.cuda, k, v)
    for k in saved_rng:
        setattr(cuda_random, k, rng_overrides[k])
    for k, v in accel_overrides.items():
        setattr(torch.accelerator, k, v)
    setattr(torch, "Event", _RemoteTorchEvent)
    session.cuda_shimmed = True
    try:
        yield
    finally:
        session.cuda_shimmed = False
        setattr(torch, "Event", orig_torch_event)
        for k, v in saved.items():
            setattr(torch.cuda, k, v)
        for k, v in saved_rng.items():
            setattr(cuda_random, k, v)
        for k, v in saved_accel.items():
            setattr(torch.accelerator, k, v)


class CompileShimSession(Protocol):
    """Minimal session surface required by compile_shim and auto-routing backends."""

    device: torch.device

    @property
    def closed(self) -> bool: ...
    def ensure_dynamo_callbacks(self) -> None: ...


_compile_shim_lock = threading.Lock()
_compile_shim_sessions: dict[int, list[CompileShimSession]] = {}
_orig_torch_compile: Callable[..., Any] | None = None
_installed_torch_compile: Callable[..., Any] | None = None


def _active_compile_session() -> CompileShimSession | None:
    with _compile_shim_lock:
        sessions = _compile_shim_sessions.get(threading.get_ident())
        if not sessions:
            return None
        for session in reversed(sessions):
            if not session.closed:
                return session
        return None


def _make_remote_compile(orig_compile: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(orig_compile)
    def _remote_compile(model: Callable[..., Any] | None = None, *args: Any, **kwargs: Any) -> Any:
        session = _active_compile_session()
        backend_arg = kwargs.get("backend")
        if (
            session is None
            or kwargs.get("disable")
            or (backend_arg is not None and backend_arg != "inductor")
        ):
            return orig_compile(model, *args, **kwargs)
        if model is None:
            def _decorator(target: Callable[..., Any]) -> Any:
                if target is None:
                    raise RuntimeError("Model can't be None")
                return _remote_compile(target, *args, **kwargs)
            return _decorator
        from . import remote_compile

        raw_opts = kwargs.get("options")
        opts = cast(dict[str, Any], raw_opts) if isinstance(raw_opts, dict) else None
        forwarded = dict(kwargs)
        if opts is not None:
            forwarded["options"] = dict(opts)
        forwarded["backend"] = remote_compile.make_auto_backend(
            session,
            dynamic=cast(bool | None, kwargs.get("dynamic")),
            name=cast(str | None, kwargs.get("name")),
            use_aoti=bool(opts.get("use_aoti", False)) if opts is not None else False,
        )
        return orig_compile(model, *args, **forwarded)

    return _remote_compile


@contextlib.contextmanager
def compile_shim(session: CompileShimSession) -> Generator[None, None, None]:
    """Routes default torch.compile() calls on the session thread through remote auto-routing."""
    global _orig_torch_compile, _installed_torch_compile
    thread_id = threading.get_ident()
    with _compile_shim_lock:
        if not _compile_shim_sessions:
            orig_compile: Callable[..., Any] = getattr(torch, "compile")
            wrapper = _make_remote_compile(orig_compile)
            _orig_torch_compile = orig_compile
            _installed_torch_compile = wrapper
            setattr(torch, "compile", wrapper)
        _compile_shim_sessions.setdefault(thread_id, []).append(session)
    try:
        yield
    finally:
        with _compile_shim_lock:
            sessions = _compile_shim_sessions.get(thread_id)
            if sessions is not None:
                try:
                    sessions.remove(session)
                except ValueError:
                    pass
                if not sessions:
                    del _compile_shim_sessions[thread_id]
            if not _compile_shim_sessions and _orig_torch_compile is not None:
                if getattr(torch, "compile") is _installed_torch_compile:
                    setattr(torch, "compile", _orig_torch_compile)
                _orig_torch_compile = None
                _installed_torch_compile = None


_compile_shim = compile_shim


_META_UNSUPPORTED = object()
_META_PASS_TYPES = (
    type(None), bool, int, float, str, torch.dtype, torch.memory_format, torch.layout,
)


@dataclass(slots=True)
class _MetaResult:
    output: object
    ro_metas: tuple[torch.Tensor, ...]


def _sync_ops_enabled() -> bool:
    """Returns True when VXPU_SYNC_OPS forces synchronous per-op RunOp execution."""
    return plan.env_flag("VXPU_SYNC_OPS", False)[0]


def _meta_storage_id(tensor: torch.Tensor) -> int:
    return int(tensor.untyped_storage()._cdata)  # pyright: ignore[reportPrivateUsage]


def _aliases_read_only_meta(tensor: torch.Tensor, ro_metas: Sequence[torch.Tensor]) -> bool:
    if not ro_metas:
        return False
    base = tensor._base  # pyright: ignore[reportPrivateUsage]
    storage_id = _meta_storage_id(tensor)
    return any(
        tensor is ro or base is ro or storage_id == _meta_storage_id(ro)
        for ro in ro_metas
    )


def _has_read_only_write(
    op_fn: object,
    op_name: str,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    mutated_target: RemoteTensor | None,
) -> bool:
    """Returns True when op_fn may mutate any read-only RemoteTensor argument."""
    if not any(t.handle_ref.read_only for t in iter_remote_tensors((args, kwargs))):
        return False
    if op_name == "aten.set_" or op_name.startswith("aten.set_."):
        return True
    tags = getattr(op_fn, "tags", ())
    if torch.Tag.maybe_aliasing_or_mutating in tags:
        return True
    mut_values: list[object] = []
    if mutated_target is not None:
        mut_values.append(mutated_target)
    schema = getattr(op_fn, "_schema", None)
    if schema is not None:
        pos_idx = 0
        for param in schema.arguments:
            is_write = param.alias_info is not None and param.alias_info.is_write
            if not param.kwarg_only:
                if pos_idx < len(args):
                    if is_write:
                        mut_values.append(args[pos_idx])
                elif is_write and param.name in kwargs:
                    mut_values.append(kwargs[param.name])
                pos_idx += 1
            elif is_write and param.name in kwargs:
                mut_values.append(kwargs[param.name])
    else:
        parts = op_name.split(".")
        if len(parts) >= 2 and parts[1].endswith("_") and args:
            mut_values.append(args[0])
        if "out" in kwargs:
            mut_values.append(kwargs["out"])
    return any(t.handle_ref.read_only for t in iter_remote_tensors(mut_values))


def _to_meta_arg(
    value: object,
    session: RemoteSession,
    cache: dict[int, torch.Tensor],
    ro_metas: list[torch.Tensor],
) -> object:
    """Converts RemoteTensors, 0-d CPU scalars, and session devices into meta equivalents."""
    if isinstance(value, RemoteTensor):
        if value.session is not session:
            return _META_UNSUPPORTED
        if (cached := cache.get(id(value))) is None:
            cached = torch.empty_strided(tuple(value.shape), tuple(value.stride()), dtype=value.dtype, device="meta")
            cache[id(value)] = cached
            if value.handle_ref.read_only:
                ro_metas.append(cached)
        return cached
    if isinstance(value, torch.Tensor):
        return _META_UNSUPPORTED if value.ndim != 0 else torch.empty((), dtype=value.dtype, device="meta")
    if isinstance(value, torch.device):
        return torch.device("meta") if _check_remote_device(session, value) else _META_UNSUPPORTED
    if _is_seq(value):
        items = [_to_meta_arg(item, session, cache, ro_metas) for item in value]
        if any(item is _META_UNSUPPORTED for item in items):
            return _META_UNSUPPORTED
        return tuple(items) if isinstance(value, tuple) else items
    return value if isinstance(value, _META_PASS_TYPES) else _META_UNSUPPORTED


def _validate_meta_output(value: object) -> bool:
    """Returns True when value holds only concrete strided meta tensors, None, or sequences thereof."""
    if value is None:
        return True
    if isinstance(value, torch.Tensor):
        return (
            value.device.type == "meta"
            and value.layout == torch.strided
            and all(type(d) is int for d in value.shape)
            and all(type(s) is int for s in value.stride())
        )
    if _is_seq(value):
        return all(_validate_meta_output(item) for item in value)
    return False


def _infer_meta_output(
    session: RemoteSession,
    op_name: str,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    mutated_target: RemoteTensor | None,
) -> _MetaResult | None:
    """Runs op_name on meta tensors to infer output metadata, or returns None to run synchronously."""
    # Worker ops execute under float32 default dtype; fall back to RunOp when client differs.
    if torch.get_default_dtype() != torch.float32:
        return None
    try:
        op_fn = worker_server.resolve_op(op_name)
    except ValueError:
        return None
    if _has_read_only_write(op_fn, op_name, args, kwargs, mutated_target):
        return None
    cache: dict[int, torch.Tensor] = {}
    ro_metas: list[torch.Tensor] = []
    with torch.no_grad(), no_dispatch():
        try:
            meta_args = _to_meta_arg(args, session, cache, ro_metas)
            if meta_args is _META_UNSUPPORTED:
                return None
            meta_kwargs = {k: _to_meta_arg(v, session, cache, ro_metas) for k, v in kwargs.items()}
            if any(v is _META_UNSUPPORTED for v in meta_kwargs.values()):
                return None
            meta_out = op_fn(*cast(tuple[object, ...], meta_args), **meta_kwargs)
        except (RuntimeError, TypeError, ValueError, NotImplementedError, IndexError):
            return None
    if not _validate_meta_output(meta_out):
        return None
    if mutated_target is not None and not (
        meta_out is cache.get(id(mutated_target))
        and isinstance(meta_out, torch.Tensor)
        and tuple(meta_out.shape) == tuple(mutated_target.shape)
        and tuple(meta_out.stride()) == tuple(mutated_target.stride())
        and meta_out.dtype == mutated_target.dtype
    ):
        return None
    return _MetaResult(meta_out, tuple(ro_metas))


@contextlib.contextmanager
def _pretrained_hook(session: RemoteSession) -> Generator[None, None, None]:
    """Hooks PreTrainedModel.from_pretrained, hub downloads, and safetensors on the session thread."""
    if not plan.env_flag("VXPU_REMOTE_PRETRAINED", True)[0]:
        yield
        return
    from . import remote_pretrained

    with remote_pretrained.session_hooks(session):
        yield


_fp8_hook_lock = threading.Lock()
_fp8_hook_refs: int = 0
_fp8_hook_module: object | None = None
_orig_fp8_use_reference_path: Callable[[torch.Tensor], bool] | None = None
_installed_fp8_use_reference_path: Callable[[torch.Tensor], bool] | None = None


def _wrap_fp8_use_reference_path(orig: Callable[[torch.Tensor], bool]) -> Callable[[torch.Tensor], bool]:
    @functools.wraps(orig)
    def _wrapped(tensor: torch.Tensor) -> bool:
        if isinstance(tensor, RemoteTensor):
            return True
        return orig(tensor)

    return _wrapped


@contextlib.contextmanager
def _fp8_reference_hook() -> Generator[None, None, None]:
    """Routes finegrained_fp8._use_reference_path to True for RemoteTensor inputs while a session is active."""
    global _fp8_hook_refs, _fp8_hook_module, _orig_fp8_use_reference_path, _installed_fp8_use_reference_path
    try:
        from transformers.integrations import finegrained_fp8
    except ImportError:
        yield
        return
    if not callable(getattr(finegrained_fp8, "_use_reference_path", None)):
        yield
        return
    with _fp8_hook_lock:
        if _fp8_hook_refs == 0:
            raw_orig: object = getattr(finegrained_fp8, "_use_reference_path", None)
            if callable(raw_orig):
                orig = cast(Callable[[torch.Tensor], bool], raw_orig)
                wrapped = _wrap_fp8_use_reference_path(orig)
                setattr(finegrained_fp8, "_use_reference_path", wrapped)
                _fp8_hook_module = finegrained_fp8
                _orig_fp8_use_reference_path = orig
                _installed_fp8_use_reference_path = wrapped
        acquired = _installed_fp8_use_reference_path is not None
        if acquired:
            _fp8_hook_refs += 1
    try:
        yield
    finally:
        if acquired:
            with _fp8_hook_lock:
                _fp8_hook_refs -= 1
                if _fp8_hook_refs == 0 and _fp8_hook_module is not None and _orig_fp8_use_reference_path is not None:
                    if getattr(_fp8_hook_module, "_use_reference_path", None) is _installed_fp8_use_reference_path:
                        setattr(_fp8_hook_module, "_use_reference_path", _orig_fp8_use_reference_path)
                    _fp8_hook_module = None
                    _orig_fp8_use_reference_path = None
                    _installed_fp8_use_reference_path = None


class RemoteSession:
    """Manages a TensorWorker gRPC session and active PyTorch dispatch modes."""

    def __init__(
        self,
        router: str,
        device: str,
        target: str,
        namespace: str,
        timeout: float,
        mesh_shape: Sequence[int] = (),
        mesh_axes: Sequence[str] = (),
        model: str = "",
    ) -> None:
        mesh_proto: worker_pb2.MeshSpec | None = None
        if mesh_shape or mesh_axes:
            shape, axes, _ = xla_runtime.validate_mesh_spec(mesh_shape, mesh_axes)
            mesh_proto = worker_pb2.MeshSpec(shape=list(shape), axes=list(axes))
        self.model: str = model
        self._timeout = timeout
        self._forward: client.PortForward | None = None
        address, self._forward = client.open_router_target(
            router, target=target, namespace=namespace
        )
        self.router_address = address
        self._pending_frees: collections.deque[int] = collections.deque()
        self._pending_fn_frees: collections.deque[int] = collections.deque()
        self._pending_ops: list[worker_pb2.BatchOp] = []
        self._work_seq = 0
        self._synced_work_seq = 0
        self._next_client_handle = _CLIENT_HANDLE_START
        self._recorder: _StepRecorder | None = None
        self.cuda_shimmed: bool = False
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
            req = worker_pb2.CreateSessionRequest(device=device, model=model, mesh=mesh_proto)
            resp = self._stub.CreateSession(req, timeout=timeout)
            self.session_id, self.remote_device = resp.session_id, resp.device
            if resp.HasField("device_properties"):
                dp = resp.device_properties
                self.remote_device_properties: RemoteDeviceProperties = RemoteDeviceProperties(
                    name=dp.name or f"vXPU Remote ({resp.device})",
                    major=int(dp.major),
                    minor=int(dp.minor),
                    total_memory=int(dp.total_memory_bytes),
                    free_memory=int(dp.free_memory_bytes),
                    multi_processor_count=int(dp.multi_processor_count),
                    memory_clock_rate=int(dp.memory_clock_rate_khz),
                    memory_bus_width=int(dp.memory_bus_width_bits),
                    clock_rate=int(dp.clock_rate_khz),
                    L2_cache_size=int(dp.l2_cache_size_bytes),
                    is_integrated=bool(dp.is_integrated),
                    warp_size=int(dp.warp_size),
                )
            else:
                self.remote_device_properties = RemoteDeviceProperties(
                    name=f"vXPU Remote ({resp.device})",
                )
            self.mesh_shape: tuple[int, ...] = (
                tuple(int(d) for d in resp.mesh.shape) if resp.HasField("mesh") else ()
            )
            self.mesh_axes: tuple[str, ...] = (
                tuple(resp.mesh.axes) if resp.HasField("mesh") else ()
            )
            self.device: torch.device = _resolve_client_device(self.remote_device)
            with _active_lock:
                _sessions_by_id[self.session_id] = self
            contexts: list[contextlib.AbstractContextManager[object]] = [
                plan.override_env("USE_HUB_KERNELS", "0"),
                # Keep transformers checkpoint loading on the session thread so
                # thread-local TorchDispatchMode intercepts device_map="cuda".
                plan.override_env("HF_DEACTIVATE_ASYNC_LOAD", "1"),
                # Disable local DeepGEMM so FP8 linear ops dispatch through the
                # plain-ATen reference path on RemoteTensor inputs.
                plan.override_env("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1"),
                _fp8_reference_hook(),
                _pretrained_hook(self),
            ]
            if self.device.type == "cuda":
                contexts.append(_cuda_shim(self))
            self._dynamo_callbacks: _DynamoFactoryCallbacks = _DynamoFactoryCallbacks(self)
            contexts.extend(
                (_RemoteDispatchMode(self), _RemoteFunctionMode(self), self._dynamo_callbacks, _compile_shim(self))
            )
            for ctx in contexts:
                self._stack.enter_context(ctx)
        except BaseException:
            self.close()
            raise

    def ensure_dynamo_callbacks(self) -> None:
        """Re-registers Dynamo factory callbacks if torch.compiler.reset() cleared them."""
        self._dynamo_callbacks.ensure_registered()

    @property
    def closed(self) -> bool:
        """Returns True after this remote session closes."""
        return self._closed

    @property
    def capturing(self) -> bool:
        return self._recorder is not None

    @property
    def work_seq(self) -> int:
        """Returns the sequence number of the latest remote device work."""
        return self._work_seq

    def sync_work_seq(self, seq: int) -> None:
        """Synchronizes the worker if remote device work up to seq has not completed."""
        if seq > self._synced_work_seq:
            self.sync()

    def abort_capture(self, reason: str) -> None:
        if self._recorder is not None:
            self._recorder.abort(reason)

    def record_backward(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> None:
        if self._recorder is not None and not kwargs.get("retain_graph") and args:
            self._recorder.record_backward(args[0])

    @contextlib.contextmanager
    def recording(self, recorder: _StepRecorder) -> Generator[None, None, None]:
        self.flush_ops()
        prev, self._recorder = self._recorder, recorder
        try:
            yield
        finally:
            self._recorder = prev

    def _require_open(self, flush: bool = True) -> None:
        if self._closed:
            raise RuntimeError("remote session is closed")
        if flush:
            if len(self._pending_frees) >= _FREE_BATCH_LIMIT:
                self.flush_frees()
            elif len(self._pending_fn_frees) >= _FREE_BATCH_LIMIT:
                self._flush_fn_frees()

    def _alloc_client_handle(self) -> int:
        handle = self._next_client_handle
        self._next_client_handle += 1
        return handle

    def _wrap_meta_output(
        self,
        value: object,
        output_handles: list[int],
        ro_metas: Sequence[torch.Tensor],
    ) -> object:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            handle = self._alloc_client_handle()
            output_handles.append(handle)
            shape = tuple(int(d) for d in value.shape)
            stride = tuple(int(s) for s in value.stride())
            read_only = _aliases_read_only_meta(value, ro_metas)
            return RemoteTensor(_Handle(self, handle, read_only=read_only), shape, value.dtype, stride=stride)
        if isinstance(value, tuple):
            return tuple(
                self._wrap_meta_output(item, output_handles, ro_metas)
                for item in cast(tuple[object, ...], value)
            )
        if isinstance(value, list):
            return [
                self._wrap_meta_output(item, output_handles, ro_metas)
                for item in cast(list[object], value)
            ]
        raise TypeError(f"unsupported meta output type {type(value).__name__}")

    def _restore_pending_frees(
        self, ops: Sequence[worker_pb2.BatchOp], free_handles: Sequence[int]
    ) -> None:
        if self._closed:
            return
        for op in ops:
            self._pending_frees.extend(int(h) for h in op.free_handles)
        self._pending_frees.extend(free_handles)

    def _take_prefix_ops(self) -> tuple[list[worker_pb2.BatchOp], list[int]]:
        """Drains queued ops and pending frees for inline execution on the next RPC."""
        ops, self._pending_ops = self._pending_ops, []
        return ops, self._drain(self._pending_frees)

    def flush_ops(self) -> None:
        """Executes all queued eager ops on the worker in a single RunOps RPC."""
        if self._closed or not self._pending_ops:
            return
        ops, free_handles = self._take_prefix_ops()
        try:
            req = worker_pb2.RunOpsRequest(session_id=self.session_id, ops=ops, free_handles=free_handles)
            self._stub.RunOps(req, timeout=self._timeout)
        except BaseException:
            self._restore_pending_frees(ops, free_handles)
            raise

    def enqueue_free(self, handle: int) -> None:
        if not self._closed:
            self._pending_frees.append(handle)

    def enqueue_free_function(self, handle: int) -> None:
        if not self._closed:
            self._pending_fn_frees.append(handle)

    @staticmethod
    def _drain(queue: collections.deque[int]) -> list[int]:
        out: list[int] = []
        while True:
            try:
                out.append(queue.popleft())
            except IndexError:
                return out

    def free_functions(self, handles: Sequence[int]) -> int:
        if self._closed or not handles:
            return 0
        req = worker_pb2.FreeFunctionsRequest(session_id=self.session_id, handles=list(handles))
        return int(self._stub.FreeFunctions(req, timeout=self._timeout).freed_count)

    def _flush_fn_frees(self) -> None:
        if self._closed or not (handles := self._drain(self._pending_fn_frees)):
            return
        try:
            self.free_functions(handles)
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
    ) -> _FunctionHandle:
        self._require_open(flush=False)
        self.flush_ops()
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
        return _FunctionHandle(self, int(self._stub.DefineFunction(req, timeout=self._timeout).handle))

    def call_function(self, handle: int, input_handles: Sequence[int]) -> list[RemoteTensor]:
        self._require_open(flush=False)
        prefix_ops, free_handles = self._take_prefix_ops()
        try:
            req = worker_pb2.CallFunctionRequest(
                session_id=self.session_id,
                handle=handle,
                input_handles=list(input_handles),
                free_handles=free_handles,
                prefix_ops=prefix_ops,
            )
            self._work_seq += 1
            resp = self._stub.CallFunction(req, timeout=self._timeout)
        except BaseException:
            self._restore_pending_frees(prefix_ops, free_handles)
            raise
        return [RemoteTensor.from_meta(self, meta) for meta in resp.outputs]

    def capture(self, fn: Callable[..., Any], *, name: str = "", warmup: int = 0) -> CapturedFunction:
        """Wraps a callable so this session traces its ops once and replays via CallFunction."""
        return CapturedFunction(fn, name=name, session=self, warmup=warmup)

    def flush_frees(self) -> int:
        self.flush_ops()
        self._flush_fn_frees()
        if self._closed or not (handles := self._drain(self._pending_frees)):
            return 0
        try:
            req = worker_pb2.FreeTensorsRequest(session_id=self.session_id, handles=handles)
            return int(self._stub.FreeTensors(req, timeout=self._timeout).freed_count)
        except BaseException:
            if not self._closed:
                self._pending_frees.extend(handles)
            raise

    def put_tensor(
        self,
        tensor: torch.Tensor,
        partition_spec: Sequence[str | None] = (),
    ) -> RemoteTensor:
        self._require_open()
        self.abort_capture("host tensor upload via PutTensor")
        req = worker_pb2.PutTensorRequest(
            session_id=self.session_id,
            shape=list(tensor.shape),
            dtype=worker_server.dtype_to_name(tensor.dtype),
            data=worker_server.tensor_to_bytes(tensor),
            partition_spec=[axis or "" for axis in partition_spec],
        )
        self._work_seq += 1
        return RemoteTensor.from_meta(self, self._stub.PutTensor(req, timeout=self._timeout).tensor)

    def shard(
        self,
        tensor: RemoteTensor,
        partition_spec: Sequence[str | None],
    ) -> RemoteTensor:
        """Applies an XLA SPMD partition specification to a remote tensor handle."""
        self._require_open()
        if tensor.session is not self:
            raise ValueError("cannot shard tensor belonging to a different remote session")
        self.flush_ops()
        self.abort_capture("tensor sharding via ShardTensor")
        req = worker_pb2.ShardTensorRequest(
            session_id=self.session_id,
            handle=tensor.handle,
            partition_spec=[axis or "" for axis in partition_spec],
        )
        self._work_seq += 1
        self._stub.ShardTensor(req, timeout=self._timeout)
        return tensor

    def get_tensor(self, tensor: RemoteTensor) -> torch.Tensor:
        self._require_open(flush=False)
        self.abort_capture("host readback via GetTensor")
        prefix_ops, free_handles = self._take_prefix_ops()
        sync_seq = self._work_seq
        try:
            req = worker_pb2.GetTensorRequest(
                session_id=self.session_id,
                handle=tensor.handle,
                prefix_ops=prefix_ops,
                free_handles=free_handles,
            )
            resp = self._stub.GetTensor(req, timeout=self._timeout)
        except BaseException:
            self._restore_pending_frees(prefix_ops, free_handles)
            raise
        if sync_seq > self._synced_work_seq:
            self._synced_work_seq = sync_seq
        return worker_server.bytes_to_tensor(resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu"))

    def sync(self, wait: bool = True) -> None:
        """Flushes pending ops and tensor frees, then triggers an execution barrier on the worker.

        When wait is True, the worker blocks until queued device work completes.
        When wait is False, the worker issues a non-blocking step barrier such
        as torch_xla.sync(wait=False) on XLA/TPU without stalling for
        completion.
        """
        self._require_open(flush=False)
        self.abort_capture("device sync inside captured step")
        self.flush_frees()
        sync_seq = self._work_seq
        req = worker_pb2.SyncRequest(session_id=self.session_id, wait=wait)
        self._stub.Sync(req, timeout=self._timeout)
        if wait and sync_seq > self._synced_work_seq:
            self._synced_work_seq = sync_seq

    def mark_step(self) -> None:
        """Flushes pending ops and tensor frees, then triggers a non-blocking step barrier."""
        self.sync(wait=False)

    def stats(self) -> SessionStats:
        """Returns live handle counts, tier occupancy, and CallFunction stats for this session."""
        self._require_open(flush=False)
        self.flush_frees()
        req = worker_pb2.GetSessionStatsRequest(session_id=self.session_id)
        resp = self._stub.GetSessionStats(req, timeout=self._timeout)
        return session_stats_from_proto(resp)

    def load_model_weights(
        self,
        artifact: str,
        *,
        tensor_names: Sequence[str] | None = None,
    ) -> dict[str, RemoteTensor]:
        """Loads safetensors weights from a modelstore artifact into read-only worker handles."""
        self._require_open()
        self.flush_ops()
        self.abort_capture("load_model_weights inside captured step")
        req = worker_pb2.LoadModelWeightsRequest(
            session_id=self.session_id,
            artifact=artifact,
            tensor_names=list(tensor_names or ()),
        )
        self._work_seq += 1
        resp = self._stub.LoadModelWeights(req, timeout=self._timeout)
        return {
            item.name: RemoteTensor.from_meta(self, item.tensor)
            for item in resp.weights
        }

    def save_model_weights(
        self,
        artifact: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        weights_filename: str = "model.safetensors",
        files: Mapping[str, bytes] | None = None,
        safetensors_metadata: Mapping[str, str] | None = None,
        annotations: Mapping[str, str] | None = None,
        base_artifact: str = "",
    ) -> SavedArtifact:
        """Publishes named session tensors and metadata directly from the worker to modelstore."""
        self._require_open()
        self.flush_ops()
        self.abort_capture("save_model_weights inside captured step")
        named_handles: list[worker_pb2.NamedTensorHandle] = []
        for name in sorted(tensors):
            tensor = tensors[name]
            if not isinstance(tensor, RemoteTensor):
                raise TypeError(
                    f"tensor {name!r} must be a RemoteTensor, got {type(tensor).__name__}"
                )
            if tensor.session is not self:
                raise RuntimeError(f"tensor {name!r} belongs to a different remote session")
            named_handles.append(
                worker_pb2.NamedTensorHandle(name=name, handle=tensor.handle)
            )
        return save_model_weights_rpc(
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

    def run_op(
        self, op_name: str, args: tuple[object, ...], kwargs: Mapping[str, object], mutated_target: RemoteTensor | None = None
    ) -> object:
        self._require_open(flush=False)
        if self._recorder is None and not _sync_ops_enabled():
            if (meta := _infer_meta_output(self, op_name, args, kwargs, mutated_target)) is not None:
                temp_tensors: list[RemoteTensor] = []
                enc_args = [_encode_arg(item, self, temp_tensors) for item in args]
                enc_kwargs = [worker_pb2.NamedOpArg(name=k, value=_encode_arg(v, self, temp_tensors)) for k, v in kwargs.items()]
                op_frees = self._drain(self._pending_frees)
                output_handles: list[int] = []
                discard_handle = 0
                if mutated_target is not None:
                    discard_handle = self._alloc_client_handle()
                    output_handles.append(discard_handle)
                    result: object = mutated_target
                else:
                    result = self._wrap_meta_output(meta.output, output_handles, meta.ro_metas)
                self._pending_ops.append(
                    worker_pb2.BatchOp(
                        op=op_name, args=enc_args, kwargs=enc_kwargs,
                        free_handles=op_frees, output_handles=output_handles,
                    )
                )
                self._work_seq += 1
                if discard_handle:
                    self._pending_frees.append(discard_handle)
                del temp_tensors
                if len(self._pending_ops) >= _OP_BATCH_LIMIT:
                    self.flush_ops()
                return result

        self.flush_ops()
        temp_tensors = []
        enc_args = [_encode_arg(item, self, temp_tensors) for item in args]
        enc_kwargs = [worker_pb2.NamedOpArg(name=k, value=_encode_arg(v, self, temp_tensors)) for k, v in kwargs.items()]
        free_handles = self._drain(self._pending_frees)
        try:
            req = worker_pb2.RunOpRequest(
                session_id=self.session_id, op=op_name, args=enc_args, kwargs=enc_kwargs, free_handles=free_handles
            )
            self._work_seq += 1
            resp = self._stub.RunOp(req, timeout=self._timeout)
        except BaseException:
            if free_handles and not self._closed:
                self._pending_frees.extend(free_handles)
            raise
        del temp_tensors
        decoded = _decode_result(resp.result, self)
        if self._recorder is not None:
            self._recorder.record_op(op_name, args, kwargs, enc_args, enc_kwargs, resp.result)
        if (
            mutated_target is not None
            and isinstance(decoded, RemoteTensor)
            and tuple(decoded.shape) == tuple(mutated_target.shape)
            and tuple(decoded.stride()) == tuple(mutated_target.stride())
            and decoded.dtype == mutated_target.dtype
        ):
            return mutated_target
        return decoded

    def close(self) -> None:
        global _active_session
        self._stack.close()
        if self._closed:
            return
        try:
            if hasattr(self, "session_id"):
                self.flush_ops()
        except grpc.RpcError:
            pass
        self._closed = True
        self._pending_ops.clear()
        self._pending_frees.clear()
        self._pending_fn_frees.clear()
        with _active_lock:
            if _active_session is self:
                _active_session = None
            if hasattr(self, "session_id") and _sessions_by_id.get(self.session_id) is self:
                del _sessions_by_id[self.session_id]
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


class _FunctionHandle:
    __slots__ = ("session", "handle")

    def __init__(self, session: RemoteSession, handle: int) -> None:
        self.session, self.handle = session, handle

    def __del__(self) -> None:
        if self.handle:
            self.session.enqueue_free_function(self.handle)


_STATIC_ARG_TYPES = (
    type(None), bool, int, float, str, bytes, torch.dtype, torch.device, torch.memory_format, torch.layout
)


def _collect_remote(value: object, out: list[RemoteTensor]) -> None:
    if isinstance(value, RemoteTensor):
        out.append(value)
    elif _is_seq(value):
        for item in value:
            _collect_remote(item, out)


_SKIP_SCAN_TYPES = (torch.Tensor, RemoteSession, types.ModuleType, type, *_STATIC_ARG_TYPES)


def _reachable_handles(root: object, session: RemoteSession) -> set[int]:
    handles, seen, stack = set[int](), set[int](), [root]
    while stack and len(seen) < 4096:
        if (oid := id(obj := stack.pop())) in seen:
            continue
        seen.add(oid)
        if isinstance(obj, RemoteTensor):
            if obj.session is session:
                handles.add(obj.handle)
        elif isinstance(obj, _SKIP_SCAN_TYPES) or isinstance(obj, CapturedFunction):
            continue
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(cast(Iterable[object], obj))
        elif isinstance(obj, dict):
            stack.extend(cast(dict[object, object], obj).values())
        elif isinstance(obj, functools.partial):
            stack.extend((obj.func, obj.args, obj.keywords))
        elif isinstance(obj, types.MethodType):
            stack.extend((obj.__func__, obj.__self__))
        elif isinstance(obj, types.FunctionType):
            for cell in obj.__closure__ or ():
                with contextlib.suppress(ValueError):
                    stack.append(cell.cell_contents)
            stack.extend((*((obj.__defaults__) or ()), *(obj.__kwdefaults__ or {}).values()))
            stack.extend(obj.__globals__[n] for n in obj.__code__.co_names if n in obj.__globals__)
        elif hasattr(obj, "__dict__"):
            stack.extend(vars(obj).values())
    return handles


def _rewrite_arg_slots(arg: worker_pb2.OpArg, slot_map: Mapping[int, int]) -> worker_pb2.OpArg | None:
    if (kind := arg.WhichOneof("kind")) == "tensor_handle":
        return None if (slot := slot_map.get(int(arg.tensor_handle))) is None else worker_pb2.OpArg(value_slot=slot)
    if kind == "sequence_val":
        items = [_rewrite_arg_slots(i, slot_map) for i in arg.sequence_val.items]
        if any(i is None for i in items):
            return None
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(
                items=[i for i in items if i is not None], is_tuple=arg.sequence_val.is_tuple
            )
        )
    return arg


def _remote_grad(tensor: RemoteTensor) -> RemoteTensor | None:
    if not (tensor.is_leaf or tensor.retains_grad):
        return None
    return tensor.grad if isinstance(tensor.grad, RemoteTensor) else None


def _call_signature(
    args: tuple[object, ...], kwargs: Mapping[str, object], session: RemoteSession
) -> tuple[object, list[RemoteTensor], str | None]:
    flat_args, spec = pytree.tree_flatten((args, kwargs))
    arg_tensors, seen, aliases, leaves = list[RemoteTensor](), dict[int, int](), list[int](), list[object]()
    for leaf in flat_args:
        if isinstance(leaf, RemoteTensor):
            if leaf.session is not session:
                return None, [], "input tensor belongs to a different session"
            aliases.append(seen.setdefault(leaf.handle, len(arg_tensors)))
            arg_tensors.append(leaf)
            meta = (tuple(leaf.shape), leaf.dtype, tuple(leaf.stride()), leaf.requires_grad, _remote_grad(leaf) is None)
            leaves.append(("remote", meta))
        elif isinstance(leaf, torch.Tensor):
            return None, [], "non-remote tensor input"
        elif isinstance(leaf, _STATIC_ARG_TYPES):
            if isinstance(leaf, float) and math.isnan(leaf):
                return None, [], "NaN scalar argument"
            leaves.append((type(leaf), leaf))
        else:
            return None, [], f"unsupported argument type {type(leaf).__name__}"
    ac_dtype = _autocast_dtype(session.device.type)
    mode = (torch.is_grad_enabled(), ac_dtype is not None, ac_dtype)
    return (spec, mode, tuple(leaves), tuple(aliases)), arg_tensors, None


_OutEntry = None | int | tuple[int] | RemoteTensor


@dataclass
class _CompiledStep:
    session: RemoteSession
    fn_handle: _FunctionHandle
    signature: object
    arg_indices: tuple[int, ...]
    cap_refs: tuple[_Handle, ...]
    out_spec: pytree.TreeSpec
    out_plan: tuple[_OutEntry, ...]
    arg_grads: tuple[tuple[int, int], ...]
    cap_grads: tuple[tuple[RemoteTensor, int, bool], ...]
    exp_grads: tuple[tuple[RemoteTensor, int], ...]


class _StepRecorder:
    """Traces RunOp calls on a RemoteSession into a DefineFunction op DAG."""

    def __init__(self, session: RemoteSession, arg_tensors: list[RemoteTensor]) -> None:
        self.session, self.arg_tensors = session, arg_tensors
        self.arg_handles: dict[int, int] = {}
        for idx, t in enumerate(arg_tensors):
            self.arg_handles.setdefault(t.handle, idx)
        self.captured, self.op_slots = dict[int, RemoteTensor](), dict[int, int]()
        self.mutated, self.backward_handles = set[int](), set[int]()
        self.ops: list[tuple[str, tuple[worker_pb2.OpArg, ...], tuple[worker_pb2.NamedOpArg, ...], int]] = []
        self.next_slot, self.abort_reason = 0, cast(str | None, None)

    def abort(self, reason: str) -> None:
        self.abort_reason = self.abort_reason or reason

    def record_backward(self, target: object) -> None:
        targets: list[RemoteTensor] = []
        _collect_remote(target, targets)
        self.backward_handles.update(t.handle for t in targets)

    def record_op(
        self, op_name: str, args: tuple[object, ...], kwargs: Mapping[str, object],
        enc_args: Sequence[worker_pb2.OpArg], enc_kwargs: Sequence[worker_pb2.NamedOpArg], result: worker_pb2.OpResult,
    ) -> None:
        if self.abort_reason is not None:
            return
        used, muts = list[RemoteTensor](), list[RemoteTensor]()
        _collect_remote((args, tuple(kwargs.values())), used)
        for t in used:
            if t.handle not in self.arg_handles and t.handle not in self.op_slots:
                self.captured.setdefault(t.handle, t)
        if len(parts := op_name.split(".")) >= 2 and parts[1].endswith("_") and args:
            _collect_remote(args[0], muts)
        if "out" in kwargs:
            _collect_remote(kwargs["out"], muts)
        self.mutated.update(t.handle for t in muts)

        if (kind := result.WhichOneof("kind")) == "tensor":
            unpack, self.op_slots[int(result.tensor.handle)], self.next_slot = 0, self.next_slot, self.next_slot + 1
        elif kind == "none_val":
            unpack, self.next_slot = 0, self.next_slot + 1
        elif kind == "sequence_val":
            unpack = len(items := result.sequence_val.items)
            for off, item in enumerate(items):
                if (ikind := item.WhichOneof("kind")) == "tensor":
                    self.op_slots[int(item.tensor.handle)] = self.next_slot + off
                elif ikind != "none_val":
                    what = "nested sequence output" if ikind == "sequence_val" else "host scalar readback"
                    return self.abort(f"{what} from {op_name}")
            self.next_slot += max(unpack, 1)
        else:
            return self.abort(f"host scalar readback from {op_name}")
        self.ops.append((op_name, tuple(enc_args), tuple(enc_kwargs), unpack))

    def compile(self, name: str, signature: object, result: object) -> tuple[_CompiledStep | None, str | None]:
        if self.abort_reason is not None or not self.ops:
            return None, self.abort_reason or "no remote ops recorded"
        if any((g := _remote_grad(t)) is not None and g.handle in self.captured for t in self.arg_tensors):
            return None, "pre-existing grad on input tensor mutated during trace"
        arg_indices, cap_refs = list(self.arg_handles.values()), [t.handle_ref for t in self.captured.values()]
        n_in = len(arg_indices) + len(cap_refs)
        slot_map = {
            **{h: i for i, h in enumerate(self.arg_handles)},
            **{h: len(arg_indices) + i for i, h in enumerate(self.captured)},
            **{h: n_in + off for h, off in self.op_slots.items()},
        }
        fn_ops: list[worker_pb2.FunctionOp] = []
        for op_name, op_args, op_kwargs, unpack in self.ops:
            s_args = [_rewrite_arg_slots(a, slot_map) for a in op_args]
            s_kwargs = [(kw.name, _rewrite_arg_slots(kw.value, slot_map)) for kw in op_kwargs]
            if any(a is None for a in s_args) or any(v is None for _, v in s_kwargs):
                return None, f"unresolved tensor handle in {op_name}"
            fn_ops.append(worker_pb2.FunctionOp(
                op=op_name, args=[a for a in s_args if a is not None], unpack_outputs=unpack,
                kwargs=[worker_pb2.NamedOpArg(name=k, value=v) for k, v in s_kwargs if v is not None],
            ))

        output_slots, slot_to_out = list[int](), dict[int, int]()

        def _add_out(slot: int) -> int:
            if (idx := slot_to_out.get(slot)) is None:
                slot_to_out[slot] = idx = len(output_slots)
                output_slots.append(slot)
            return idx

        flat_out, out_spec = pytree.tree_flatten(result)
        out_plan: list[_OutEntry] = []
        for leaf in flat_out:
            if leaf is None:
                out_plan.append(None)
            elif not isinstance(leaf, RemoteTensor):
                return None, f"unsupported output type {type(leaf).__name__}"
            elif leaf.session is not self.session:
                return None, "output tensor belongs to a different session"
            elif leaf.requires_grad and leaf.grad_fn is not None and leaf.handle not in self.backward_handles:
                return None, "output tensor requires_grad with an active autograd graph"
            elif (
                (g := _remote_grad(leaf)) is not None
                and g.handle in self.op_slots
                and leaf.handle not in self.arg_handles
                and leaf.handle not in self.captured
            ):
                return None, "retained grad on intermediate output tensor"
            elif leaf.handle in self.arg_handles and leaf is self.arg_tensors[self.arg_handles[leaf.handle]]:
                out_plan.append((self.arg_handles[leaf.handle],))
            elif (slot := slot_map.get(leaf.handle)) is not None:
                out_plan.append(_add_out(slot))
            else:
                out_plan.append(leaf)

        arg_grads = tuple(
            (i, _add_out(slot_map[g.handle]))
            for i, t in enumerate(self.arg_tensors)
            if (g := _remote_grad(t)) is not None and g.handle in self.op_slots
        )
        cap_grads = tuple(
            (t, _add_out(slot_map[g.handle]), t.handle not in self.mutated)
            for t in self.captured.values()
            if (g := _remote_grad(t)) is not None and g.handle in self.op_slots
        )
        exp_grads = tuple(
            (t, g.handle)
            for t in self.captured.values()
            if (g := _remote_grad(t)) is not None and g.handle in self.captured
        )
        try:
            fn_handle = self.session.define_function(
                name=name, num_inputs=n_in, ops=fn_ops, output_slots=output_slots
            )
        except (grpc.RpcError, ValueError, RuntimeError) as e:
            return None, f"DefineFunction failed: {e}"
        compiled = _CompiledStep(
            self.session, fn_handle, signature, tuple(arg_indices), tuple(cap_refs),
            out_spec, tuple(out_plan), arg_grads, cap_grads, exp_grads,
        )
        return compiled, None


class CapturedFunction:
    """Captures a repeated PyTorch callable into DefineFunction and replays via CallFunction.

    On the first traced call, CapturedFunction executes eagerly while recording its
    remote ops, registers the resulting DAG with TensorWorker.DefineFunction, and
    replays matching subsequent calls in one CallFunction RPC. Set warmup >= 1 (or
    run one eager step before tracing) for stateful optimizers that lazily allocate
    device state on step 0, such as SGD with momentum or AdamW(capturable=True), so
    capture records steady-state in-place updates rather than zero initialization.
    """

    def __init__(
        self, fn: Callable[..., Any], *, name: str = "", session: RemoteSession | None = None, warmup: int = 0
    ) -> None:
        self._fn, self._name, self._bound_session = fn, name or str(getattr(fn, "__name__", "")), session
        self._warmup = self._warmup_remaining = max(0, int(warmup))
        self._compiled: _CompiledStep | None = None
        self._capture_attempted = False
        self.fallback_reason: str | None = None
        self.replay_count = 0

    @property
    def captured(self) -> bool:
        """Reports whether a compiled remote function is active for replay."""
        return self._compiled is not None and not self._compiled.session.closed

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        session = self._bound_session if self._bound_session is not None else active_session()
        if session is None:
            self.fallback_reason = "no active remote session"
            return self._fn(*args, **kwargs)
        if session.capturing:
            return self._fn(*args, **kwargs)
        if self._compiled is not None and (self._compiled.session is not session or self._compiled.session.closed):
            self.reset()
        if self._compiled is None and self._warmup_remaining > 0:
            self._warmup_remaining -= 1
            return self._fn(*args, **kwargs)
        if self._compiled is None and self._capture_attempted:
            return self._fn(*args, **kwargs)

        sig, arg_tensors, err = _call_signature(args, kwargs, session)
        if (step := self._compiled) is not None:
            grads_ok = all(t.grad is None for t, _, req in step.cap_grads if req) and all(
                isinstance(t.grad, RemoteTensor) and t.grad.handle == h for t, h in step.exp_grads
            )
            if err is None and sig == step.signature and grads_ok:
                self.replay_count += 1
                handles = [arg_tensors[i].handle for i in step.arg_indices] + [r.handle for r in step.cap_refs]
                outputs = step.session.call_function(step.fn_handle.handle, handles)
                for idx, out_idx in step.arg_grads:
                    arg_tensors[idx].grad = outputs[out_idx]
                for tensor, out_idx, _ in step.cap_grads:
                    tensor.grad = outputs[out_idx]
                flat = [
                    outputs[e] if isinstance(e, int) else arg_tensors[e[0]] if isinstance(e, tuple) else e
                    for e in step.out_plan
                ]
                return pytree.tree_unflatten(flat, step.out_spec)
            self.fallback_reason = err or "input shape, dtype, stride, grad, or execution mode changed"
            return self._fn(*args, **kwargs)

        self._capture_attempted = True
        if err is not None:
            self.fallback_reason = err
            return self._fn(*args, **kwargs)
        if arg_tensors and _reachable_handles(self._fn, session).intersection(t.handle for t in arg_tensors):
            self.fallback_reason = "input tensor aliases a closed-over tensor"
            return self._fn(*args, **kwargs)

        recorder = _StepRecorder(session, arg_tensors)
        with session.recording(recorder):
            try:
                result = self._fn(*args, **kwargs)
            except BaseException:
                self._capture_attempted = False
                raise
        self._compiled, self.fallback_reason = recorder.compile(self._name, sig, result)
        return result

    def reset(self) -> None:
        """Frees any registered remote function and resets capture state."""
        self.close()
        self._capture_attempted, self._warmup_remaining = False, self._warmup

    def close(self) -> None:
        """Releases the registered remote function handle on the worker."""
        if (step := self._compiled) is not None:
            self._compiled = None
            if handle := step.fn_handle.handle:
                step.fn_handle.handle = 0
                if not step.session.closed:
                    step.session.free_functions([handle])

    def __enter__(self) -> CapturedFunction:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.close()


@overload
def capture(
    fn: Callable[..., Any], *, name: str = "", session: RemoteSession | None = None, warmup: int = 0
) -> CapturedFunction: ...
@overload
def capture(
    fn: None = None, *, name: str = "", session: RemoteSession | None = None, warmup: int = 0
) -> Callable[[Callable[..., Any]], CapturedFunction]: ...
def capture(
    fn: Callable[..., Any] | None = None, *, name: str = "", session: RemoteSession | None = None, warmup: int = 0
) -> CapturedFunction | Callable[[Callable[..., Any]], CapturedFunction]:
    """Wraps a PyTorch callable to capture its remote op DAG once and replay via CallFunction.

    Pass warmup >= 1 for stateful optimizers that lazily allocate device state on
    step 0 so capture traces steady-state in-place updates instead of initialization.
    """
    if fn is None:
        def _wrap(target: Callable[..., Any]) -> CapturedFunction:
            return CapturedFunction(target, name=name, session=session, warmup=warmup)
        return _wrap
    return CapturedFunction(fn, name=name, session=session, warmup=warmup)


def enable(
    router: str = "",
    device: str = "",
    target: str = "pod/vxpu-router",
    namespace: str = "",
    timeout: float = 300.0,
    mesh_shape: Sequence[int] = (),
    mesh_axes: Sequence[str] = (),
    model: str = "",
) -> RemoteSession:
    """Opens a remote TensorWorker session and activates PyTorch dispatch.

    Pass model as an optional advisory affinity hint naming a model or instance
    key so vxpu-router can co-locate the session onto a ready serving pod
    holding that model's weights.
    """
    global _active_session
    disable()
    session = RemoteSession(
        router=router,
        device=device,
        target=target,
        namespace=namespace,
        timeout=timeout,
        mesh_shape=mesh_shape,
        mesh_axes=mesh_axes,
        model=model,
    )
    with _active_lock:
        _active_session = session
    return session


def disable() -> None:
    """Deactivates the active remote session and restores local PyTorch."""
    with _active_lock:
        session = _active_session
    if session is not None:
        session.close()


def active_session() -> RemoteSession | None:
    """Returns the active RemoteSession, or None when disabled."""
    with _active_lock:
        return _active_session


def sync(wait: bool = True) -> None:
    """Triggers a device synchronization or step barrier on the active remote session.

    When wait is True, the worker blocks until queued device work completes.
    When wait is False, the worker issues a non-blocking step barrier.
    """
    session = active_session()
    if session is None:
        raise RuntimeError("no active remote session")
    session.sync(wait=wait)


def mark_step() -> None:
    """Triggers a non-blocking step barrier on the active remote session."""
    sync(wait=False)


_COMPILE_STATUS_NAMES: dict[int, str] = {
    worker_pb2.FUNCTION_COMPILE_STATUS_UNSPECIFIED: "",
    worker_pb2.FUNCTION_COMPILE_STATUS_DISABLED: "disabled",
    worker_pb2.FUNCTION_COMPILE_STATUS_UNCOMPILED: "uncompiled",
    worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED: "compiled",
    worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK: "eager_fallback",
}


@dataclass(frozen=True)
class FunctionStats:
    """Per-function CallFunction execution statistics for a remote session."""

    handle: int
    name: str
    call_count: int
    total_ms: float
    mean_ms: float
    last_ms: float
    freed: bool
    compile_ms: float = 0.0
    warm_call_count: int = 0
    warm_total_ms: float = 0.0
    warm_mean_ms: float = 0.0
    compile_status: str = ""
    compile_backend: str = ""
    compile_error: str = ""


@dataclass(frozen=True)
class TierOccupancy:
    """Live tensor handle count and byte occupancy for one worker residency tier."""

    tier: str
    handle_count: int
    bytes: int


@dataclass(frozen=True)
class SessionStats:
    """Live handle counts, tier occupancy, and CallFunction stats for a remote session."""

    session_id: str
    device: str
    live_tensors: int
    live_functions: int
    tiers: tuple[TierOccupancy, ...]
    functions: tuple[FunctionStats, ...]


def session_stats_from_proto(resp: worker_pb2.GetSessionStatsResponse) -> SessionStats:
    """Converts a GetSessionStatsResponse protobuf into a SessionStats summary."""
    return SessionStats(
        session_id=resp.session_id,
        device=resp.device,
        live_tensors=int(resp.live_tensors),
        live_functions=int(resp.live_functions),
        tiers=tuple(
            TierOccupancy(
                tier=t.tier,
                handle_count=int(t.handle_count),
                bytes=int(t.bytes),
            )
            for t in resp.tiers
        ),
        functions=tuple(
            FunctionStats(
                handle=int(fn.handle),
                name=fn.name,
                call_count=int(fn.call_count),
                total_ms=float(fn.total_ms),
                mean_ms=float(fn.mean_ms),
                last_ms=float(fn.last_ms),
                freed=bool(fn.freed),
                compile_ms=float(fn.compile_ms),
                warm_call_count=int(fn.warm_call_count),
                warm_total_ms=float(fn.warm_total_ms),
                warm_mean_ms=float(fn.warm_mean_ms),
                compile_status=_COMPILE_STATUS_NAMES.get(int(fn.compile_status), ""),
                compile_backend=fn.compile_backend,
                compile_error=fn.compile_error,
            )
            for fn in resp.functions
        ),
    )


def stats() -> SessionStats:
    """Returns live handle counts, tier occupancy, and CallFunction stats for the active session."""
    session = active_session()
    if session is None:
        raise RuntimeError("no active remote session")
    return session.stats()


def shard(tensor: torch.Tensor, partition_spec: Sequence[str | None]) -> RemoteTensor:
    """Applies an XLA SPMD partition specification to a RemoteTensor."""
    if not isinstance(tensor, RemoteTensor):
        raise TypeError(f"shard requires a RemoteTensor, got {type(tensor).__name__}")
    return tensor.session.shard(tensor, partition_spec)


@dataclass(frozen=True)
class SavedArtifact:
    """Metadata returned after publishing session weights to modelstore."""

    artifact: str
    digest: str
    commit: str
    tensor_count: int
    total_bytes: int
    weights_digest: str
    weights_bytes: int


def save_model_weights_rpc(
    stub: worker_pb2_grpc.TensorWorkerStub,
    *,
    session_id: str,
    artifact: str,
    named_handles: Sequence[worker_pb2.NamedTensorHandle],
    timeout: float,
    weights_filename: str = "model.safetensors",
    files: Mapping[str, bytes] | None = None,
    safetensors_metadata: Mapping[str, str] | None = None,
    annotations: Mapping[str, str] | None = None,
    base_artifact: str = "",
) -> SavedArtifact:
    """Invokes SaveModelWeights on a TensorWorker stub and returns a SavedArtifact."""
    bundled = files or {}
    req = worker_pb2.SaveModelWeightsRequest(
        session_id=session_id,
        artifact=artifact,
        tensors=list(named_handles),
        weights_filename=weights_filename,
        files=[
            worker_pb2.ArtifactFile(path=path, data=bundled[path])
            for path in sorted(bundled)
        ],
        safetensors_metadata=[
            worker_pb2.ArtifactAnnotation(key=k, value=v)
            for k, v in sorted((safetensors_metadata or {}).items())
        ],
        annotations=[
            worker_pb2.ArtifactAnnotation(key=k, value=v)
            for k, v in sorted((annotations or {}).items())
        ],
        base_artifact=base_artifact,
    )
    resp = stub.SaveModelWeights(req, timeout=timeout)
    return SavedArtifact(
        artifact=resp.artifact,
        digest=resp.digest,
        commit=resp.commit,
        tensor_count=int(resp.tensor_count),
        total_bytes=int(resp.total_bytes),
        weights_digest=resp.weights_digest,
        weights_bytes=int(resp.weights_bytes),
    )


def load_model_weights(
    artifact: str,
    *,
    tensor_names: Sequence[str] | None = None,
) -> dict[str, RemoteTensor]:
    """Loads safetensors weights from a modelstore artifact on the active remote session."""
    session = active_session()
    if session is None:
        raise RuntimeError("no active remote session")
    return session.load_model_weights(artifact, tensor_names=tensor_names)


def save_model_weights(
    artifact: str,
    tensors: Mapping[str, torch.Tensor],
    *,
    weights_filename: str = "model.safetensors",
    files: Mapping[str, bytes] | None = None,
    safetensors_metadata: Mapping[str, str] | None = None,
    annotations: Mapping[str, str] | None = None,
    base_artifact: str = "",
) -> SavedArtifact:
    """Publishes named session tensors and metadata to modelstore from the active remote session."""
    session = active_session()
    if session is None:
        raise RuntimeError("no active remote session")
    return session.save_model_weights(
        artifact,
        tensors,
        weights_filename=weights_filename,
        files=files,
        safetensors_metadata=safetensors_metadata,
        annotations=annotations,
        base_artifact=base_artifact,
    )


is_remote_device = _check_remote_device
apply_autocast = _apply_autocast
mutated_target = _mutated_target


def make_backend(
    *,
    compile: bool = False,
) -> Callable[..., Callable[..., Any]]:
    """Returns a TorchDynamo backend that lowers FX graphs into TensorWorker.DefineFunction.

    When compile is True, the backend requests Inductor (CUDA/CPU) or OpenXLA
    (XLA/TPU) compilation on TensorWorker.
    """
    from . import remote_compile

    return remote_compile.make_backend(compile=compile)


def backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    mode: str | None = None,
    options: Mapping[str, object] | None = None,
) -> Callable[..., Any]:
    """TorchDynamo backend that lowers FX graphs into TensorWorker.DefineFunction."""
    from . import remote_compile

    return remote_compile.backend(gm, example_inputs, mode=mode, options=options)


def compiled_backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    mode: str | None = None,
    options: Mapping[str, object] | None = None,
) -> Callable[..., Any]:
    """TorchDynamo backend that lowers FX graphs and compiles them on TensorWorker."""
    from . import remote_compile

    return remote_compile.compiled_backend(gm, example_inputs, mode=mode, options=options)


atexit.register(disable)
