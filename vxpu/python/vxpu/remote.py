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
from collections.abc import Callable, Generator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import threading
from typing import Any, TypeGuard, cast

import grpc
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from . import client, plan, server_target, worker_pb2, worker_pb2_grpc, worker_server

_REMOTE_CUDA_DEVICE = torch.device("cuda", 0)
_REMOTE_XLA_DEVICE = torch.device("xla", 0)
_FREE_BATCH_LIMIT = 64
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


def _find_session(value: object) -> RemoteSession | None:
    if isinstance(value, RemoteTensor):
        return value.session
    if _is_seq(value):
        for item in value:
            if (found := _find_session(item)) is not None:
                return found
    return None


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


def _apply_autocast(
    func: object, args: tuple[object, ...], kw: dict[str, object]
) -> tuple[tuple[object, ...], dict[str, object]]:
    if not torch.is_autocast_enabled("cuda") or kw.get("out") is not None:
        return args, kw
    if func in _AUTOCAST_LOW_PRECISION:
        target = torch.get_autocast_dtype("cuda")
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


def _encode_arg(value: object, session: RemoteSession, temp_tensors: list[RemoteTensor]) -> worker_pb2.OpArg:
    if isinstance(value, RemoteTensor):
        if value.session is not session:
            raise RuntimeError("cannot mix RemoteTensors from different sessions")
        return worker_pb2.OpArg(tensor_handle=value.handle)
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError(f"Expected all tensors on the same device, got {value.device} and {session.device}")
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
        return worker_pb2.OpArg(device_val="" if _check_remote_device(session, value) else str(value))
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
    """Tensor subclass holding a remote worker handle, shape, stride, and dtype."""

    handle_ref: _Handle
    handle: int
    session: RemoteSession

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

    @property
    def device(self) -> torch.device:  # pyright: ignore[reportIncompatibleVariableOverride]
        return self.session.device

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
        return cls(_Handle(session, int(meta.handle)), shape, worker_server.resolve_dtype(meta.dtype), stride=stride)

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
        if (_find_session(args) or _find_session(tuple(kw.values()))) is self._session:
            args, kw = _apply_autocast(func, args, kw)
            if func is torch.nn.functional.scaled_dot_product_attention:
                return _dispatch_sdpa(self._session, func, args, kw)
        return func(*args, **kw)


class _RemoteDispatchMode(TorchDispatchMode):
    def __init__(self, session: RemoteSession) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._session = session

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        if _find_session(args) is not None or _find_session(tuple(kw.values())) is not None or _check_remote_device(self._session, kw.get("device")):
            return _dispatch_aten(self._session, func, args, kw)
        return func(*args, **kw)


@contextlib.contextmanager
def _cuda_shim(session: RemoteSession) -> Generator[None, None, None]:
    """Installs a narrowly scoped, reversible torch.cuda and torch.accelerator shim on GPU-less hosts only.

    The shim overrides torch.cuda device/stream queries and torch.accelerator
    stream/device queries so CUDA-built PyTorch wheels do not query a local GPU
    when none is visible. The RNG shims back torch.cuda seed and state calls
    with a client-local torch.Generator for compatibility on GPU-less hosts;
    they do not seed or synchronize random ops executed on the remote
    TensorWorker.
    """
    if torch.cuda.is_available():
        yield
        return

    rng = torch.Generator()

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

    def _current_stream(device: object = None, /) -> _RemoteStream:
        _set_dev(device)
        return _RemoteStream()

    rng_overrides: dict[str, object] = {
        "manual_seed": _manual_seed, "manual_seed_all": _manual_seed,
        "seed": rng.seed, "seed_all": rng.seed, "initial_seed": lambda: int(rng.initial_seed()),
        "get_rng_state": _get_rng_state, "get_rng_state_all": lambda: [rng.get_state()],
        "set_rng_state": _set_rng_state, "set_rng_state_all": _set_rng_state_all,
    }
    overrides: dict[str, object] = {
        "_lazy_init": lambda: None, "is_available": lambda: True, "is_initialized": lambda: True,
        "is_bf16_supported": _bf16_supported,
        "is_current_stream_capturing": lambda: False,
        "device_count": lambda: 1, "current_device": lambda: 0, "set_device": _set_dev,
        "device": _RemoteCudaDevice, "synchronize": _sync, "empty_cache": session.flush_frees,
        "get_device_name": _name, "get_device_properties": _props, **rng_overrides,
    }
    accel_overrides: dict[str, object] = {
        "current_device_index": lambda: 0,
        "set_device_index": _set_dev,
        "current_stream": _current_stream,
        "synchronize": _sync,
        "empty_cache": session.flush_frees,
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
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(torch.cuda, k, v)
        for k, v in saved_rng.items():
            setattr(cuda_random, k, v)
        for k, v in saved_accel.items():
            setattr(torch.accelerator, k, v)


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
            self.device: torch.device = (
                _REMOTE_XLA_DEVICE if self.remote_device.startswith("xla") else _REMOTE_CUDA_DEVICE
            )
            contexts: list[contextlib.AbstractContextManager[object]] = [
                plan.override_env("USE_HUB_KERNELS", "0"),
                # Keep transformers checkpoint loading on the session thread so
                # thread-local TorchDispatchMode intercepts device_map="cuda".
                plan.override_env("HF_DEACTIVATE_ASYNC_LOAD", "1"),
            ]
            if self.device.type == "cuda":
                contexts.append(_cuda_shim(self))
            contexts.extend((_RemoteDispatchMode(self), _RemoteFunctionMode(self)))
            for ctx in contexts:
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

    def sync(self, wait: bool = True) -> None:
        """Flushes pending tensor frees and triggers an execution barrier on the worker.

        When wait is True, the worker blocks until queued device work completes.
        When wait is False, the worker issues a non-blocking step barrier such
        as torch_xla.sync(wait=False) on XLA/TPU without stalling for
        completion.
        """
        self._require_open(flush=False)
        self.flush_frees()
        req = worker_pb2.SyncRequest(session_id=self.session_id, wait=wait)
        self._stub.Sync(req, timeout=self._timeout)

    def mark_step(self) -> None:
        """Flushes pending tensor frees and triggers a non-blocking step barrier."""
        self.sync(wait=False)

    def load_model_weights(
        self,
        artifact: str,
        *,
        tensor_names: Sequence[str] | None = None,
    ) -> dict[str, RemoteTensor]:
        """Loads safetensors weights from a modelstore artifact into read-only worker handles."""
        self._require_open()
        req = worker_pb2.LoadModelWeightsRequest(
            session_id=self.session_id,
            artifact=artifact,
            tensor_names=list(tensor_names or ()),
        )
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

        bundled = files or {}
        req = worker_pb2.SaveModelWeightsRequest(
            session_id=self.session_id,
            artifact=artifact,
            tensors=named_handles,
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
        resp = self._stub.SaveModelWeights(req, timeout=self._timeout)
        return SavedArtifact(
            artifact=resp.artifact,
            digest=resp.digest,
            commit=resp.commit,
            tensor_count=int(resp.tensor_count),
            total_bytes=int(resp.total_bytes),
            weights_digest=resp.weights_digest,
            weights_bytes=int(resp.weights_bytes),
        )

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


atexit.register(disable)
