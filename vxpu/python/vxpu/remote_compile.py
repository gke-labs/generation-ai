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

"""TorchDynamo backend that lowers FX graphs into TensorWorker.DefineFunction."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import grpc
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, maybe_get_fake_mode
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from . import remote, worker_pb2, worker_server

_ALLOWED_NAMESPACES = ("aten", "vxpu")
_STATIC_OUT_TYPES = (bool, int, float, str, bytes)
_PASSTHROUGH_ARG_TYPES = (bool, int, float, str, torch.dtype, torch.device, torch.memory_format, torch.layout)


class _LoweringAbort(Exception):
    """Signals that an FX graph cannot lower safely to DefineFunction."""


class _HandleLike(Protocol):
    handle: int


@dataclass(frozen=True)
class _SlotRef:
    kind: Literal["input", "capture", "op"]
    index: int


@dataclass(frozen=True)
class _OutSlot:
    kind: Literal["input", "result", "static"]
    value: object


def _resolve_slot(ref: _SlotRef, num_inputs: int, num_captures: int) -> int:
    if ref.kind == "input":
        return ref.index
    return num_inputs + ref.index if ref.kind == "capture" else num_inputs + num_captures + ref.index


def _to_op_arg(
    value: object, session: remote.RemoteSession, num_inputs: int, num_captures: int
) -> worker_pb2.OpArg:
    if isinstance(value, _SlotRef):
        return worker_pb2.OpArg(value_slot=_resolve_slot(value, num_inputs, num_captures))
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
        return worker_pb2.OpArg(device_val="" if remote.is_remote_device(session, value) else str(value))
    if isinstance(value, torch.memory_format):
        return worker_pb2.OpArg(memory_format_val=str(value).removeprefix("torch."))
    if isinstance(value, torch.layout):
        return worker_pb2.OpArg(layout_val=str(value).removeprefix("torch."))
    if isinstance(value, (tuple, list)):
        items = [_to_op_arg(i, session, num_inputs, num_captures) for i in cast(Sequence[object], value)]
        return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=items, is_tuple=isinstance(value, tuple)))
    raise _LoweringAbort(f"unsupported op argument type {type(value).__name__}")


def _target_device(func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> torch.device | None:
    if isinstance(dev := kwargs.get("device"), torch.device):
        return dev
    if func == torch.ops.aten.to.device and len(args) >= 2 and isinstance(args[1], torch.device):
        return args[1]
    if func == torch.ops.aten.to.other and len(args) >= 2 and isinstance(args[1], torch.Tensor):
        return args[1].device
    return None


class _FXLowerer:
    """Traces a Dynamo FX GraphModule with FakeTensors into a DefineFunction op DAG."""

    def __init__(self, session: remote.RemoteSession, fake_mode: FakeTensorMode) -> None:
        self.session, self.fake_mode = session, fake_mode
        self.slot_refs: dict[int, _SlotRef] = {}
        self.cap_refs: list[_HandleLike] = []
        self._cap_fakes: dict[int, remote.RemoteTensor] = {}
        self.ops: list[tuple[str, tuple[object, ...], tuple[tuple[str, object], ...], int]] = []
        self.next_op_slot = 0
        self.bypass_dispatch = False

    def has_remote(self, value: object) -> bool:
        if isinstance(value, remote.RemoteTensor):
            return True
        if isinstance(value, (tuple, list)):
            return any(self.has_remote(i) for i in cast(Sequence[object], value))
        if isinstance(value, Mapping):
            return any(self.has_remote(i) for i in cast(Mapping[object, object], value).values())
        return False

    def _track_remote(self, tensor: remote.RemoteTensor) -> remote.RemoteTensor:
        if tensor.session is not self.session:
            raise _LoweringAbort("cannot mix RemoteTensors from different sessions")
        if tensor.is_fake:
            return tensor
        if (cached := self._cap_fakes.get(tensor.handle)) is not None:
            return cached
        cap_idx = len(self.cap_refs)
        self.cap_refs.append(tensor.handle_ref)
        with self.fake_mode:
            elem = torch.empty_strided(
                tuple(tensor.shape), tuple(tensor.stride()), dtype=tensor.dtype, device="meta"
            )
            fake_t = remote.RemoteTensor.from_fake(self.session, elem)
        self._cap_fakes[tensor.handle] = fake_t
        self.slot_refs[id(fake_t)] = _SlotRef("capture", cap_idx)
        return fake_t

    def _encode_arg(self, value: object) -> object:
        if isinstance(value, remote.RemoteTensor):
            tracked = self._track_remote(value)
            if (ref := self.slot_refs.get(id(tracked))) is None:
                raise _LoweringAbort("untracked RemoteTensor argument")
            return ref
        if isinstance(value, torch.Tensor):
            raise _LoweringAbort(f"non-remote tensor argument on {value.device}")
        if value is None or isinstance(value, _PASSTHROUGH_ARG_TYPES):
            return value
        if isinstance(value, tuple):
            return tuple(self._encode_arg(i) for i in cast(tuple[object, ...], value))
        if isinstance(value, list):
            return [self._encode_arg(i) for i in cast(list[object], value)]
        raise _LoweringAbort(f"unsupported op argument type {type(value).__name__}")

    def _unwrap_fake(self, value: object) -> object:
        if isinstance(value, remote.RemoteTensor):
            return self._track_remote(value).fake_elem
        if isinstance(value, tuple):
            return tuple(self._unwrap_fake(i) for i in cast(tuple[object, ...], value))
        if isinstance(value, list):
            return [self._unwrap_fake(i) for i in cast(list[object], value)]
        return value

    def _record_outputs(
        self,
        op_name: str,
        enc_args: tuple[object, ...],
        enc_kwargs: tuple[tuple[str, object], ...],
        raw_out: object,
        mutated: remote.RemoteTensor | None,
    ) -> object:
        if isinstance(raw_out, torch.Tensor):
            if raw_out.device.type != "meta":
                raise _LoweringAbort(f"op {op_name} produced non-remote tensor on {raw_out.device}")
            ref = _SlotRef("op", self.next_op_slot)
            self.next_op_slot += 1
            self.ops.append((op_name, enc_args, enc_kwargs, 0))
            if mutated is not None:
                if (
                    tuple(raw_out.shape) != tuple(mutated.shape)
                    or tuple(raw_out.stride()) != tuple(mutated.stride())
                    or raw_out.dtype != mutated.dtype
                ):
                    raise _LoweringAbort(f"in-place metadata change in {op_name}")
                self.slot_refs[id(mutated)] = ref
                return mutated
            wrapped = remote.RemoteTensor.from_fake(self.session, raw_out)
            self.slot_refs[id(wrapped)] = ref
            return wrapped
        if raw_out is None:
            self.next_op_slot += 1
            self.ops.append((op_name, enc_args, enc_kwargs, 0))
            return None
        if isinstance(raw_out, (tuple, list)):
            seq = cast(Sequence[object], raw_out)
            unpack, start = len(seq), self.next_op_slot
            self.next_op_slot += max(unpack, 1)
            wrapped_items: list[object] = []
            for offset, item in enumerate(seq):
                if isinstance(item, torch.Tensor):
                    if item.device.type != "meta":
                        raise _LoweringAbort(f"op {op_name} produced non-remote tensor on {item.device}")
                    wrapped_item = remote.RemoteTensor.from_fake(self.session, item)
                    self.slot_refs[id(wrapped_item)] = _SlotRef("op", start + offset)
                    wrapped_items.append(wrapped_item)
                elif item is None:
                    wrapped_items.append(None)
                else:
                    raise _LoweringAbort(f"unsupported sequence output {type(item).__name__} from {op_name}")
            self.ops.append((op_name, enc_args, enc_kwargs, unpack))
            return tuple(wrapped_items) if isinstance(raw_out, tuple) else wrapped_items
        raise _LoweringAbort(f"non-tensor output {type(raw_out).__name__} from {op_name}")

    def dispatch_aten(self, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        op_name = str(func)
        parts = op_name.split(".")
        if len(parts) not in (2, 3) or parts[0] not in _ALLOWED_NAMESPACES:
            raise _LoweringAbort(f"unsupported op {op_name}")

        has_remote = self.has_remote(args) or self.has_remote(kwargs)
        enc_kw, enc_pos = dict(kwargs), list(args)
        target_dev = _target_device(func, args, kwargs)
        if has_remote:
            if target_dev is not None and target_dev.type == "meta":
                if isinstance(enc_kw.get("device"), torch.device):
                    enc_kw["device"] = self.session.device
                elif func == torch.ops.aten.to.device and len(enc_pos) >= 2:
                    enc_pos[1] = self.session.device
            elif target_dev is not None and not remote.is_remote_device(self.session, target_dev):
                raise _LoweringAbort(f"non-remote target device {target_dev} in {op_name}")
        elif target_dev is None or not remote.is_remote_device(self.session, target_dev):
            raise _LoweringAbort(f"local host op {op_name}")

        enc_args = tuple(self._encode_arg(a) for a in enc_pos)
        enc_kwargs = tuple((k, self._encode_arg(v)) for k, v in enc_kw.items())

        u_args = tuple(self._unwrap_fake(a) for a in args)
        u_kw = {k: self._unwrap_fake(v) for k, v in kwargs.items()}
        if isinstance(dev := u_kw.get("device"), torch.device) and remote.is_remote_device(self.session, dev):
            u_kw["device"] = torch.device("meta")
        if func == torch.ops.aten.to.device and len(u_args) >= 2 and isinstance(u_args[1], torch.device):
            if remote.is_remote_device(self.session, u_args[1]):
                u_args = (u_args[0], torch.device("meta"), *u_args[2:])

        raw_out = func(*u_args, **u_kw)
        return self._record_outputs(op_name, enc_args, enc_kwargs, raw_out, remote.mutated_target(func, args, kwargs))

    def dispatch_sdpa(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        enc_args = tuple(self._encode_arg(a) for a in args)
        enc_kwargs = tuple((k, self._encode_arg(v)) for k, v in kwargs.items())
        u_args = tuple(self._unwrap_fake(a) for a in args)
        u_kw = {k: self._unwrap_fake(v) for k, v in kwargs.items()}
        prev = self.bypass_dispatch
        self.bypass_dispatch = True
        try:
            raw_out = torch.nn.functional.scaled_dot_product_attention(*u_args, **u_kw)  # pyright: ignore[reportArgumentType]
        finally:
            self.bypass_dispatch = prev
        return self._record_outputs("aten.scaled_dot_product_attention.default", enc_args, enc_kwargs, raw_out, None)


class _LoweringDispatchMode(TorchDispatchMode):
    def __init__(self, lowerer: _FXLowerer) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._lowerer = lowerer

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        return func(*args, **kw) if self._lowerer.bypass_dispatch else self._lowerer.dispatch_aten(func, args, kw)


class _LoweringFunctionMode(TorchFunctionMode):
    def __init__(self, lowerer: _FXLowerer) -> None:
        super().__init__()
        self._lowerer = lowerer

    def __torch_function__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = dict(kwargs) if kwargs else {}
        if self._lowerer.has_remote(args) or self._lowerer.has_remote(kw):
            args, kw = remote.apply_autocast(func, args, kw)
            if func is torch.nn.functional.scaled_dot_product_attention:
                return self._lowerer.dispatch_sdpa(args, kw)
        return func(*args, **kw)


class _CompiledFXGraph:
    """Replays a lowered FX graph through one TensorWorker.CallFunction RPC."""

    def __init__(
        self,
        session: remote.RemoteSession,
        fn_handle: _HandleLike,
        num_args: int,
        tensor_arg_indices: tuple[int, ...],
        cap_refs: tuple[_HandleLike, ...],
        out_spec: pytree.TreeSpec,
        out_plan: tuple[_OutSlot, ...],
        fallback: Callable[..., Any],
    ) -> None:
        self._session, self._fn_handle = session, fn_handle
        self._num_args, self._tensor_arg_indices, self._cap_refs = num_args, tensor_arg_indices, cap_refs
        self._out_spec, self._out_plan, self._fallback = out_spec, out_plan, fallback

    def __call__(self, *args: object) -> object:
        if self._session.closed or len(args) != self._num_args:
            return self._fallback(*args)
        input_handles: list[int] = []
        for idx in self._tensor_arg_indices:
            arg = args[idx]
            if not isinstance(arg, remote.RemoteTensor) or arg.session is not self._session:
                return self._fallback(*args)
            input_handles.append(arg.handle)
        input_handles.extend(ref.handle for ref in self._cap_refs)
        outputs = self._session.call_function(self._fn_handle.handle, input_handles)
        flat = [
            outputs[cast(int, e.value)]
            if e.kind == "result"
            else args[cast(int, e.value)]
            if e.kind == "input"
            else e.value
            for e in self._out_plan
        ]
        return pytree.tree_unflatten(flat, self._out_spec)


def _resolve_inputs(
    example_inputs: Sequence[object],
) -> tuple[remote.RemoteSession | None, list[tuple[int, remote.RemoteTensor]]]:
    tensor_inputs: list[tuple[int, remote.RemoteTensor]] = []
    session: remote.RemoteSession | None = None
    for idx, item in enumerate(example_inputs):
        if isinstance(item, remote.RemoteTensor):
            if session is None:
                session = item.session
            elif item.session is not session:
                return None, []
            tensor_inputs.append((idx, item))
        elif not isinstance(item, torch.SymInt):
            return None, []
    session = session if session is not None else remote.active_session()
    return (None, []) if session is None or session.closed else (session, tensor_inputs)


def _placeholder_meta(gm: torch.fx.GraphModule, count: int) -> tuple[list[object], FakeTensorMode | None]:
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != count:
        return [None] * count, None
    values: list[object] = []
    fake_mode: FakeTensorMode | None = None
    for node in placeholders:
        ev = node.meta.get("example_value")
        values.append(ev)
        if fake_mode is None and isinstance(ev, remote.RemoteTensor) and ev.is_fake:
            fake_mode = maybe_get_fake_mode(ev.fake_elem)
    return values, fake_mode


def backend(gm: torch.fx.GraphModule, example_inputs: Sequence[object]) -> Callable[..., Any]:
    """Lowers a TorchDynamo FX GraphModule into a TensorWorker.DefineFunction callable.

    Unsupported ops, host transfers, mixed-session or non-remote inputs, and
    grad-enabled inputs fall back cleanly to eager execution via gm.forward.
    """
    session, tensor_inputs = _resolve_inputs(example_inputs)
    if session is None or (torch.is_grad_enabled() and any(t.requires_grad for _, t in tensor_inputs)):
        return gm.forward

    meta_values, graph_fake_mode = _placeholder_meta(gm, len(example_inputs))
    fake_mode = graph_fake_mode if graph_fake_mode is not None else FakeTensorMode(allow_non_fake_inputs=False)
    lowerer = _FXLowerer(session, fake_mode)
    placeholder_arg_by_id: dict[int, int] = {}
    tensor_slot_by_arg = {arg_idx: slot_idx for slot_idx, (arg_idx, _) in enumerate(tensor_inputs)}
    try:
        with torch.no_grad(), fake_mode:
            fake_inputs: list[object] = []
            for arg_idx, item in enumerate(example_inputs):
                if isinstance(item, remote.RemoteTensor):
                    meta_t = meta_values[arg_idx]
                    src = meta_t if isinstance(meta_t, remote.RemoteTensor) else item
                    elem = torch.empty_strided(tuple(src.shape), tuple(src.stride()), dtype=src.dtype, device="meta")
                    fake_t = remote.RemoteTensor.from_fake(session, elem)
                    lowerer.slot_refs[id(fake_t)] = _SlotRef("input", tensor_slot_by_arg[arg_idx])
                    placeholder_arg_by_id[id(fake_t)] = arg_idx
                    fake_inputs.append(fake_t)
                else:
                    fake_inputs.append(item)
            with _LoweringDispatchMode(lowerer), _LoweringFunctionMode(lowerer):
                fake_out = gm(*fake_inputs)
    except (_LoweringAbort, RuntimeError, TypeError, ValueError):
        return gm.forward

    if not lowerer.ops:
        return gm.forward

    num_inputs, num_captures = len(tensor_inputs), len(lowerer.cap_refs)
    try:
        fn_ops = [
            worker_pb2.FunctionOp(
                op=op_name,
                args=[_to_op_arg(a, session, num_inputs, num_captures) for a in op_args],
                kwargs=[
                    worker_pb2.NamedOpArg(name=k, value=_to_op_arg(v, session, num_inputs, num_captures))
                    for k, v in op_kwargs
                ],
                unpack_outputs=unpack,
            )
            for op_name, op_args, op_kwargs, unpack in lowerer.ops
        ]
        flat_out, out_spec = pytree.tree_flatten(fake_out)
        output_slots: list[int] = []
        slot_to_out: dict[int, int] = {}
        out_plan: list[_OutSlot] = []
        for leaf in flat_out:
            if leaf is None or isinstance(leaf, _STATIC_OUT_TYPES):
                out_plan.append(_OutSlot("static", leaf))
            elif isinstance(leaf, remote.RemoteTensor):
                if (arg_idx := placeholder_arg_by_id.get(id(leaf))) is not None:
                    out_plan.append(_OutSlot("input", arg_idx))
                elif (ref := lowerer.slot_refs.get(id(leaf))) is not None:
                    slot = _resolve_slot(ref, num_inputs, num_captures)
                    if (out_idx := slot_to_out.get(slot)) is None:
                        slot_to_out[slot] = out_idx = len(output_slots)
                        output_slots.append(slot)
                    out_plan.append(_OutSlot("result", out_idx))
                else:
                    return gm.forward
            else:
                return gm.forward
        fn_handle = session.define_function(
            name=str(getattr(gm, "_name", "") or "dynamo_graph"),
            num_inputs=num_inputs + num_captures,
            ops=fn_ops,
            output_slots=output_slots,
        )
    except (_LoweringAbort, grpc.RpcError, ValueError, RuntimeError):
        return gm.forward

    return _CompiledFXGraph(
        session=session,
        fn_handle=fn_handle,
        num_args=len(example_inputs),
        tensor_arg_indices=tuple(arg_idx for arg_idx, _ in tensor_inputs),
        cap_refs=tuple(lowerer.cap_refs),
        out_spec=out_spec,
        out_plan=tuple(out_plan),
        fallback=gm.forward,
    )
