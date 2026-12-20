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
import contextlib
from dataclasses import dataclass
import logging
from typing import Any, Literal, Protocol, cast

import grpc
import torch
from torch._dynamo.backends.common import aot_autograd
import torch._functorch.config as functorch_config
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake_tensor, maybe_get_fake_mode
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from . import remote, worker_pb2, worker_server

_LOG = logging.getLogger(__name__)
_ALLOWED_NAMESPACES = ("aten", "vxpu")
_STATIC_OUT_TYPES = (bool, int, float, str, bytes)
_PASSTHROUGH_ARG_TYPES = (bool, int, float, str, torch.dtype, torch.device, torch.memory_format, torch.layout)
_HOST_FUNCS = frozenset((
    torch.tensor,
    torch.as_tensor,
    torch.Tensor.cpu,
    torch.Tensor.numpy,
    getattr(torch.Tensor, "tolist"),
))


def _tensor_slot_meta(tensor: torch.Tensor) -> worker_pb2.SlotMeta:
    """Encodes static non-negative integer shape and dtype, or an empty SlotMeta for dynamic shapes."""
    dims: list[int] = []
    for dim in cast(Sequence[object], tensor.shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return worker_pb2.SlotMeta()
        dims.append(dim)
    return worker_pb2.SlotMeta(shape=dims, dtype=worker_server.dtype_to_name(tensor.dtype))


class _LoweringAbort(Exception):
    """Signals that an FX graph cannot lower safely to DefineFunction."""


class _HandleLike(Protocol):
    handle: int


@dataclass(frozen=True, slots=True)
class _SlotRef:
    kind: Literal["input", "capture", "op"]
    index: int


@dataclass(frozen=True, slots=True)
class _OutSlot:
    kind: Literal["input", "result", "static"]
    value: object


def _resolve_slot(ref: _SlotRef, num_inputs: int, num_captures: int) -> int:
    if ref.kind == "input":
        return ref.index
    return num_inputs + ref.index if ref.kind == "capture" else num_inputs + num_captures + ref.index


def _encode_fn_arg(
    value: object, session: remote.RemoteSession, num_inputs: int, num_captures: int
) -> worker_pb2.OpArg:
    def _encode_ref(item: object) -> worker_pb2.OpArg | None:
        return (
            worker_pb2.OpArg(value_slot=_resolve_slot(item, num_inputs, num_captures))
            if isinstance(item, _SlotRef)
            else None
        )

    try:
        return remote.encode_op_arg(value, session, _encode_ref)
    except TypeError as exc:
        raise _LoweringAbort(str(exc)) from exc


class _FXLowerer:
    """Traces an FX GraphModule with FakeTensors into a DefineFunction op DAG."""

    def __init__(
        self,
        session: remote.RemoteSession,
        fake_mode: FakeTensorMode,
        grad_enabled: bool,
        *,
        meta_as_remote: bool = False,
    ) -> None:
        self.session, self.fake_mode, self.grad_enabled = session, fake_mode, grad_enabled
        self.meta_as_remote = meta_as_remote
        self.slot_refs: dict[int, _SlotRef] = {}
        self.cap_refs: list[_HandleLike] = []
        self.cap_slot_meta: list[worker_pb2.SlotMeta] = []
        self._cap_fakes: dict[int, remote.RemoteTensor] = {}
        self.cap_fake_to_real: dict[int, remote.RemoteTensor] = {}
        self.ops: list[tuple[str, tuple[object, ...], tuple[tuple[str, object], ...], int]] = []
        self.op_slot_meta: list[worker_pb2.SlotMeta] = []
        self.next_op_slot = 0
        self.bypass_dispatch = False

    def _track_remote(self, tensor: remote.RemoteTensor) -> remote.RemoteTensor:
        if tensor.session is not self.session:
            raise _LoweringAbort("cannot mix RemoteTensors from different sessions")
        if self.grad_enabled and tensor.requires_grad:
            raise _LoweringAbort("grad-enabled RemoteTensor requires eager autograd")
        if tensor.is_fake:
            return tensor
        if (cached := self._cap_fakes.get(tensor.handle)) is not None:
            return cached
        cap_idx = len(self.cap_refs)
        self.cap_refs.append(tensor.handle_ref)
        with self.fake_mode:
            elem = torch.empty_strided(tuple(tensor.shape), tuple(tensor.stride()), dtype=tensor.dtype, device="meta")
            fake_t = remote.RemoteTensor.from_fake(self.session, elem)
        self.cap_slot_meta.append(_tensor_slot_meta(elem))
        self._cap_fakes[tensor.handle] = fake_t
        self.cap_fake_to_real[id(fake_t)] = tensor
        self.slot_refs[id(fake_t)] = _SlotRef("capture", cap_idx)
        return fake_t

    def _encode_arg(self, value: object) -> object:
        def _leaf(item: object) -> object:
            if isinstance(item, remote.RemoteTensor):
                tracked = self._track_remote(item)
                if (ref := self.slot_refs.get(id(tracked))) is None:
                    raise _LoweringAbort("untracked RemoteTensor argument")
                return ref
            if isinstance(item, torch.Tensor):
                raise _LoweringAbort(f"non-remote tensor argument on {item.device}")
            if item is None or isinstance(item, _PASSTHROUGH_ARG_TYPES):
                return item
            raise _LoweringAbort(f"unsupported op argument type {type(item).__name__}")

        return pytree.tree_map(_leaf, value)

    def _unwrap_fake(self, value: object) -> object:
        def _leaf(item: object) -> object:
            return self._track_remote(item).fake_elem if isinstance(item, remote.RemoteTensor) else item

        return pytree.tree_map(_leaf, value)

    def _wrap_meta(self, item: torch.Tensor, op_name: str, slot_idx: int) -> remote.RemoteTensor:
        if item.device.type != "meta":
            raise _LoweringAbort(f"op {op_name} produced non-remote tensor on {item.device}")
        wrapped = remote.RemoteTensor.from_fake(self.session, item)
        self.slot_refs[id(wrapped)] = _SlotRef("op", slot_idx)
        return wrapped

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
            slot_idx = self.next_op_slot
            self.next_op_slot += 1
            self.ops.append((op_name, enc_args, enc_kwargs, 0))
            self.op_slot_meta.append(_tensor_slot_meta(raw_out))
            if mutated is not None:
                if (
                    tuple(raw_out.shape) != tuple(mutated.shape)
                    or tuple(raw_out.stride()) != tuple(mutated.stride())
                    or raw_out.dtype != mutated.dtype
                ):
                    raise _LoweringAbort(f"in-place metadata change in {op_name}")
                self.slot_refs[id(mutated)] = _SlotRef("op", slot_idx)
                return mutated
            return self._wrap_meta(raw_out, op_name, slot_idx)
        if raw_out is None:
            self.next_op_slot += 1
            self.ops.append((op_name, enc_args, enc_kwargs, 0))
            self.op_slot_meta.append(worker_pb2.SlotMeta())
            return None
        if isinstance(raw_out, (tuple, list)):
            seq = cast(Sequence[object], raw_out)
            unpack, start = len(seq), self.next_op_slot
            self.next_op_slot += max(unpack, 1)
            items: list[object] = []
            seq_meta: list[worker_pb2.SlotMeta] = []
            for offset, item in enumerate(seq):
                if isinstance(item, torch.Tensor):
                    items.append(self._wrap_meta(item, op_name, start + offset))
                    seq_meta.append(_tensor_slot_meta(item))
                elif item is None:
                    items.append(None)
                    seq_meta.append(worker_pb2.SlotMeta())
                else:
                    raise _LoweringAbort(f"unsupported sequence output {type(item).__name__} from {op_name}")
            if unpack == 0:
                seq_meta.append(worker_pb2.SlotMeta())
            self.ops.append((op_name, enc_args, enc_kwargs, unpack))
            self.op_slot_meta.extend(seq_meta)
            return tuple(items) if isinstance(raw_out, tuple) else items
        raise _LoweringAbort(f"non-tensor output {type(raw_out).__name__} from {op_name}")

    def dispatch_aten(self, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        op_name = str(func)
        if op_name == "prims.fma.default" and len(args) == 3 and not kwargs:
            # TorchDynamo lowers in-place addcmul_, addcdiv_, and tensor-alpha add_ to prims.fma.
            a, b, c = args
            if isinstance(a, torch.Tensor) and isinstance(b, (torch.Tensor, int, float)) and isinstance(c, torch.Tensor):
                with _LoweringDispatchMode(self):
                    return torch.add(torch.mul(a, b), c)
        parts = op_name.split(".")
        if len(parts) not in (2, 3) or parts[0] not in _ALLOWED_NAMESPACES:
            raise _LoweringAbort(f"unsupported op {op_name}")
        if self.grad_enabled and kwargs.get("requires_grad"):
            raise _LoweringAbort(f"grad-enabled op {op_name}")

        has_remote = next(remote.iter_remote_tensors((args, kwargs)), None) is not None
        enc_pos, enc_kw = args, dict(kwargs)
        target_dev = remote.target_device(func, args, kwargs)
        if has_remote:
            if target_dev is not None and target_dev.type == "meta":
                enc_pos, enc_kw = remote.rewrite_device_arg(func, enc_pos, enc_kw, self.session.device)
            elif target_dev is not None and not remote.is_remote_device(self.session, target_dev):
                raise _LoweringAbort(f"non-remote target device {target_dev} in {op_name}")
        elif self.meta_as_remote and target_dev is not None and (
            target_dev.type == "meta"
            or (op_name == "aten.scalar_tensor.default" and target_dev.type == "cpu")
        ):
            enc_pos, enc_kw = remote.rewrite_device_arg(func, enc_pos, enc_kw, self.session.device)
        elif target_dev is None or not remote.is_remote_device(self.session, target_dev):
            raise _LoweringAbort(f"local host op {op_name}")

        enc_args = cast(tuple[object, ...], self._encode_arg(enc_pos))
        enc_kwargs = tuple((k, self._encode_arg(v)) for k, v in enc_kw.items())
        u_args = cast(tuple[object, ...], self._unwrap_fake(args))
        u_kw = cast(dict[str, object], self._unwrap_fake(dict(kwargs)))
        if (dev := remote.target_device(func, u_args, u_kw)) is not None and (
            remote.is_remote_device(self.session, dev)
            or (self.meta_as_remote and op_name == "aten.scalar_tensor.default" and dev.type == "cpu")
        ):
            u_args, u_kw = remote.rewrite_device_arg(func, u_args, u_kw, torch.device("meta"))

        raw_mutated = remote.mutated_target(func, args, kwargs)
        mutated = self._track_remote(raw_mutated) if raw_mutated is not None else None
        return self._record_outputs(op_name, enc_args, enc_kwargs, func(*u_args, **u_kw), mutated)

    def dispatch_sdpa(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        enc_args = cast(tuple[object, ...], self._encode_arg(args))
        enc_kwargs = tuple((k, self._encode_arg(v)) for k, v in kwargs.items())
        u_args = cast(tuple[object, ...], self._unwrap_fake(args))
        u_kw = cast(dict[str, object], self._unwrap_fake(dict(kwargs)))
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
        if (
            func in _HOST_FUNCS
            or (func is torch.Tensor.requires_grad_ and self._lowerer.grad_enabled)
            or remote.is_host_transfer(self._lowerer.session, func, args, kw)
        ):
            raise _LoweringAbort(f"unsupported lowering op {func}")
        if next(remote.iter_remote_tensors((args, kw)), None) is not None:
            args, kw = remote.apply_autocast(self._lowerer.session, func, args, kw)
            if func is torch.nn.functional.scaled_dot_product_attention:
                return self._lowerer.dispatch_sdpa(args, kw)
        return func(*args, **kw)


@dataclass(frozen=True, slots=True)
class _LoweredPlan:
    fn_handle: _HandleLike | None
    tensor_arg_indices: tuple[int, ...]
    cap_refs: tuple[_HandleLike, ...]
    out_spec: pytree.TreeSpec
    out_plan: tuple[_OutSlot, ...]


def _rewrite_meta_device(gm: torch.fx.GraphModule, device: torch.device) -> torch.fx.GraphModule:
    new_graph = torch.fx.Graph()
    val_map: dict[torch.fx.Node, torch.fx.Node] = {}

    def _replace(item: object) -> object:
        return device if isinstance(item, torch.device) and item.type == "meta" else item

    for node in gm.graph.nodes:
        n = new_graph.node_copy(node, lambda orig: val_map[orig])
        n.args = cast(tuple[Any, ...], pytree.tree_map(_replace, n.args))
        n.kwargs = cast(dict[str, Any], pytree.tree_map(_replace, n.kwargs))
        val_map[node] = n
    return torch.fx.GraphModule(gm, new_graph)


def _unwrap_remote_elem(value: object) -> object:
    return value.fake_elem if isinstance(value, remote.RemoteTensor) else value


def _box_callable(fn: Callable[[list[object]], object]) -> Callable[[list[object]], object]:
    def _boxed(args: list[object]) -> object:
        return fn(args)

    setattr(_boxed, "_boxed_call", True)
    return _boxed


def _make_aot_fallback(gm: torch.fx.GraphModule, session: remote.RemoteSession) -> Callable[[list[object]], object]:
    rewritten = _rewrite_meta_device(gm, session.device)

    def _run(args: list[object]) -> object:
        raw = list(args)
        args.clear()
        wrapped = [
            remote.RemoteTensor.from_elem(a, ref)
            if isinstance(a, torch.Tensor)
            and not isinstance(a, remote.RemoteTensor)
            and a.device.type == "meta"
            and (ref := remote.elem_handle_ref(a)) is not None
            else a
            for a in raw
        ]
        return pytree.tree_map(_unwrap_remote_elem, rewritten(*wrapped))

    return _box_callable(_run)


class _CompiledFXGraph:
    """Replays a lowered Dynamo or AOTAutograd FX graph through TensorWorker.CallFunction."""

    def __init__(
        self,
        session: remote.RemoteSession,
        plan: _LoweredPlan,
        num_args: int,
        fallback: Callable[..., Any],
        *,
        aot: bool = False,
    ) -> None:
        self._session, self._fn_handle, self._aot = session, plan.fn_handle, aot
        self._num_args, self._tensor_arg_indices = num_args, plan.tensor_arg_indices
        self._cap_refs, self._out_spec, self._out_plan = plan.cap_refs, plan.out_spec, plan.out_plan
        self._passthrough = tuple(dict.fromkeys(cast(int, e.value) for e in plan.out_plan if e.kind == "input"))
        self._fallback = fallback

    def _replay(self, args: Sequence[object], *, clear_box: list[object] | None = None) -> object:
        if self._session.closed or len(args) != self._num_args:
            return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
        input_refs: list[_HandleLike] = []
        input_handles: list[int] = []
        if self._fn_handle is not None:
            for idx in self._tensor_arg_indices:
                arg = args[idx]
                if isinstance(arg, remote.RemoteTensor):
                    ref = arg.handle_ref
                elif self._aot and isinstance(arg, torch.Tensor):
                    ref = remote.elem_handle_ref(arg)
                else:
                    ref = None
                if ref is None or ref.session is not self._session:
                    return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
                input_refs.append(ref)
                input_handles.append(ref.handle)
            input_handles.extend(ref.handle for ref in self._cap_refs)
        saved_inputs = {idx: args[idx] for idx in self._passthrough}
        if clear_box is not None:
            clear_box.clear()
        outputs = self._session.call_function(self._fn_handle.handle, input_handles) if self._fn_handle is not None else []
        del input_refs
        raw_out = [
            outputs[cast(int, e.value)]
            if e.kind == "result"
            else saved_inputs[cast(int, e.value)]
            if e.kind == "input"
            else e.value
            for e in self._out_plan
        ]
        flat = [_unwrap_remote_elem(v) for v in raw_out] if self._aot else raw_out
        return pytree.tree_unflatten(flat, self._out_spec)

    def __call__(self, *args: object) -> object:
        return self._replay(args)

    def call_boxed(self, args: list[object]) -> object:
        return self._replay(args, clear_box=args)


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


def _resolve_aot_inputs(example_inputs: Sequence[object]) -> list[tuple[int, torch.Tensor]] | None:
    tensor_inputs: list[tuple[int, torch.Tensor]] = []
    for idx, item in enumerate(example_inputs):
        if isinstance(item, torch.Tensor):
            if not is_fake_tensor(item) or item.device.type != "meta":
                return None
            tensor_inputs.append((idx, item))
        elif not isinstance(item, torch.SymInt):
            return None
    return tensor_inputs


def _lower_graph(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: remote.RemoteSession,
    tensor_inputs: Sequence[tuple[int, torch.Tensor]],
    *,
    grad_enabled: bool,
    meta_as_remote: bool,
    allow_empty_ops: bool,
    fn_name: str,
    compile: bool = False,
) -> _LoweredPlan | None:
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    meta_values = [n.meta.get("example_value") for n in placeholders] if len(placeholders) == len(example_inputs) else [None] * len(example_inputs)
    graph_fake_mode = next(
        (
            maybe_get_fake_mode(ev.fake_elem if isinstance(ev, remote.RemoteTensor) else ev)
            for ev in (*meta_values, *(t for _, t in tensor_inputs))
            if (isinstance(ev, remote.RemoteTensor) and ev.is_fake) or (isinstance(ev, torch.Tensor) and is_fake_tensor(ev))
        ),
        None,
    )
    fake_mode = graph_fake_mode if graph_fake_mode is not None else FakeTensorMode(allow_non_fake_inputs=False)
    lowerer = _FXLowerer(session, fake_mode, grad_enabled, meta_as_remote=meta_as_remote)
    placeholder_arg_by_id: dict[int, int] = {}
    tensor_slot_by_arg = {arg_idx: slot_idx for slot_idx, (arg_idx, _) in enumerate(tensor_inputs)}
    input_slot_meta: list[worker_pb2.SlotMeta] = [worker_pb2.SlotMeta() for _ in tensor_inputs]
    try:
        with torch.no_grad(), fake_mode:
            fake_inputs: list[object] = []
            for arg_idx, item in enumerate(example_inputs):
                if arg_idx in tensor_slot_by_arg:
                    assert isinstance(item, torch.Tensor)
                    meta_t = meta_values[arg_idx]
                    src = meta_t if isinstance(meta_t, torch.Tensor) else item
                    elem = torch.empty_strided(tuple(src.shape), tuple(src.stride()), dtype=src.dtype, device="meta")
                    fake_t = remote.RemoteTensor.from_fake(session, elem)
                    slot_idx = tensor_slot_by_arg[arg_idx]
                    lowerer.slot_refs[id(fake_t)] = _SlotRef("input", slot_idx)
                    input_slot_meta[slot_idx] = _tensor_slot_meta(elem)
                    placeholder_arg_by_id[id(fake_t)] = arg_idx
                    fake_inputs.append(fake_t)
                else:
                    fake_inputs.append(item)
            with _LoweringDispatchMode(lowerer), _LoweringFunctionMode(lowerer):
                fake_out = gm(*fake_inputs)
    except (_LoweringAbort, RuntimeError, TypeError, ValueError):
        return None
    if not lowerer.ops and not allow_empty_ops:
        return None

    num_inputs, num_captures = len(tensor_inputs), len(lowerer.cap_refs)
    try:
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
                elif (cap_real := lowerer.cap_fake_to_real.get(id(leaf))) is not None:
                    out_plan.append(_OutSlot("static", cap_real))
                elif not leaf.is_fake:
                    if leaf.session is not session or (grad_enabled and leaf.requires_grad):
                        return None
                    out_plan.append(_OutSlot("static", leaf))
                elif (ref := lowerer.slot_refs.get(id(leaf))) is not None:
                    slot = _resolve_slot(ref, num_inputs, num_captures)
                    if (out_idx := slot_to_out.get(slot)) is None:
                        slot_to_out[slot] = out_idx = len(output_slots)
                        output_slots.append(slot)
                    out_plan.append(_OutSlot("result", out_idx))
                else:
                    return None
            else:
                return None
        fn_handle: _HandleLike | None = None
        if lowerer.ops:
            fn_ops = [
                worker_pb2.FunctionOp(
                    op=op_name,
                    args=[_encode_fn_arg(a, session, num_inputs, num_captures) for a in op_args],
                    kwargs=[
                        worker_pb2.NamedOpArg(name=k, value=_encode_fn_arg(v, session, num_inputs, num_captures))
                        for k, v in op_kwargs
                    ],
                    unpack_outputs=unpack,
                )
                for op_name, op_args, op_kwargs, unpack in lowerer.ops
            ]
            slot_meta = [*input_slot_meta, *lowerer.cap_slot_meta, *lowerer.op_slot_meta]
            fn_handle = session.define_function(
                name=str(getattr(gm, "_name", "") or fn_name),
                num_inputs=num_inputs + num_captures,
                ops=fn_ops,
                output_slots=output_slots,
                compile=compile,
                slot_meta=slot_meta if any(m.dtype for m in slot_meta) else (),
            )
    except (_LoweringAbort, grpc.RpcError, ValueError, RuntimeError):
        return None
    return _LoweredPlan(
        fn_handle=fn_handle,
        tensor_arg_indices=tuple(arg_idx for arg_idx, _ in tensor_inputs),
        cap_refs=tuple(lowerer.cap_refs),
        out_spec=out_spec,
        out_plan=tuple(out_plan),
    )


def _compile_aot_subgraph(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: remote.RemoteSession,
    fn_name: str,
    *,
    compile: bool = False,
) -> Callable[..., Any]:
    fallback = _make_aot_fallback(gm, session)
    tensor_inputs = _resolve_aot_inputs(example_inputs)
    if tensor_inputs is None:
        return fallback
    plan = _lower_graph(
        gm, example_inputs, session, tensor_inputs,
        grad_enabled=False, meta_as_remote=True, allow_empty_ops=True, fn_name=fn_name, compile=compile,
    )
    if plan is None:
        return fallback
    return _box_callable(_CompiledFXGraph(session, plan, len(example_inputs), fallback, aot=True).call_boxed)


def _compile_aot(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: remote.RemoteSession,
    *,
    compile: bool = False,
) -> Callable[..., Any]:
    def _fw(sub_gm: torch.fx.GraphModule, sub_in: Sequence[object]) -> Callable[..., Any]:
        return _compile_aot_subgraph(sub_gm, sub_in, session, "aot_forward", compile=compile)

    def _bw(sub_gm: torch.fx.GraphModule, sub_in: Sequence[object]) -> Callable[..., Any]:
        return _compile_aot_subgraph(sub_gm, sub_in, session, "aot_backward", compile=compile)

    patch_config: Callable[..., contextlib.AbstractContextManager[None]] = getattr(functorch_config, "patch")
    try:
        with (
            patch_config(disable_guess_zero_tangent_for_mutated_input_subclass=True),
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
        ):
            compiled: Callable[..., Any] = aot_autograd(
                fw_compiler=_fw, bw_compiler=_bw, keep_inference_input_mutations=True
            )(gm, list(example_inputs))
    except (RuntimeError, TypeError, ValueError):
        return gm.forward
    return compiled


def _run_backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    compile: bool,
) -> Callable[..., Any]:
    session, tensor_inputs = _resolve_inputs(example_inputs)
    if session is None:
        return gm.forward
    session.ensure_dynamo_callbacks()
    grad_enabled = torch.is_grad_enabled()
    if grad_enabled and any(t.requires_grad for _, t in tensor_inputs):
        return _compile_aot(gm, example_inputs, session, compile=compile)

    plan = _lower_graph(
        gm,
        example_inputs,
        session,
        tensor_inputs,
        grad_enabled=grad_enabled,
        meta_as_remote=False,
        allow_empty_ops=False,
        fn_name="dynamo_graph",
        compile=compile,
    )
    if plan is None:
        return gm.forward
    return _CompiledFXGraph(session=session, plan=plan, num_args=len(example_inputs), fallback=gm.forward)


def make_backend(
    *,
    compile: bool = False,
) -> Callable[[torch.fx.GraphModule, Sequence[object]], Callable[..., Any]]:
    """Returns a TorchDynamo backend that lowers FX graphs into TensorWorker.DefineFunction.

    When compile is True, the backend requests Inductor (CUDA/CPU) or OpenXLA
    (XLA/TPU) compilation on TensorWorker.
    """
    if (session := remote.active_session()) is not None and not session.closed:
        session.ensure_dynamo_callbacks()

    def _backend(gm: torch.fx.GraphModule, example_inputs: Sequence[object]) -> Callable[..., Any]:
        return _run_backend(gm, example_inputs, compile=compile)

    return _backend


def backend(gm: torch.fx.GraphModule, example_inputs: Sequence[object]) -> Callable[..., Any]:
    """Lowers a TorchDynamo FX GraphModule into TensorWorker.DefineFunction callables.

    When autograd is active and at least one remote input requires gradients,
    delegates to PyTorch AOTAutograd to compile both forward and backward
    subgraphs into TensorWorker functions. Unsupported ops, host transfers,
    and mixed-session or non-remote inputs fall back cleanly to eager execution.
    """
    return _run_backend(gm, example_inputs, compile=False)


def compiled_backend(gm: torch.fx.GraphModule, example_inputs: Sequence[object]) -> Callable[..., Any]:
    """Lowers a TorchDynamo FX GraphModule and requests worker-side Inductor or OpenXLA compilation."""
    return _run_backend(gm, example_inputs, compile=True)


def _classify_graph(
    gm: torch.fx.GraphModule, example_inputs: Sequence[object], session: remote.RemoteSession
) -> Literal["remote", "local", "empty"]:
    """Classifies an FX graph as remote, local-tensor, or tensor-free."""
    saw_tensor = False
    check_device, remote_dev = not session.closed, session.device.type

    def _scan(value: object) -> bool:
        nonlocal saw_tensor
        for leaf in pytree.tree_leaves(value):
            if isinstance(leaf, remote.RemoteTensor):
                return True
            if isinstance(leaf, torch.Tensor):
                if check_device and leaf.device.type == remote_dev:
                    return True
                saw_tensor = True
        return False

    if _scan((example_inputs, list(gm.parameters()), list(gm.buffers()))):
        return "remote"
    for node in gm.graph.nodes:
        if node.op == "get_attr" and isinstance(node.target, str):
            obj: object = gm
            for atom in node.target.split("."):
                obj = getattr(obj, atom, None)
            if _scan(obj):
                return "remote"
        if _scan((node.meta.get("example_value"), node.meta.get("val"))):
            return "remote"
    return "local" if saw_tensor else "empty"


class _AutoRemoteBackend:
    """Routes remote FX graphs to compiled_backend and local CPU graphs to Inductor."""

    __name__ = "vxpu_remote_auto"

    def __init__(
        self, session: remote.RemoteSession, dynamic: bool | None, name: str | None, use_aoti: bool
    ) -> None:
        self._session, self._dynamic, self._name, self._use_aoti = session, dynamic, name, use_aoti
        self._local: Callable[[torch.fx.GraphModule, Sequence[object]], Callable[..., Any]] | None = None

    def __call__(
        self,
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[object],
        *,
        mode: str | None = None,
        options: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> Callable[..., Any]:
        kind = _classify_graph(gm, example_inputs, self._session)
        if kind == "remote":
            return _run_backend(gm, example_inputs, compile=True)
        if kind == "empty":
            return gm.forward
        try:
            if self._local is None:
                cls_name = "_TorchCompileAOTInductorWrapper" if self._use_aoti else "_TorchCompileInductorWrapper"
                wrapper_cls: Callable[..., Any] = getattr(torch, cls_name)
                compile_name = name if name is not None else self._name
                self._local = cast(
                    Callable[[torch.fx.GraphModule, Sequence[object]], Callable[..., Any]],
                    wrapper_cls(mode, options, self._dynamic, compile_name),
                )
            return self._local(gm, example_inputs)
        except Exception as exc:
            _LOG.warning("Local Inductor compilation failed under vxpu.remote; falling back to eager: %s", exc)
            return gm.forward

    def reset(self) -> None:
        if self._local is not None and (reset_fn := getattr(self._local, "reset", None)) is not None:
            reset_fn()


def make_auto_backend(
    session: remote.RemoteSession, *, dynamic: bool | None = None, name: str | None = None, use_aoti: bool = False
) -> Callable[..., Callable[..., Any]]:
    """Returns a backend that routes remote graphs to compiled_backend and local CPU graphs to Inductor."""
    if not session.closed:
        session.ensure_dynamo_callbacks()
    return _AutoRemoteBackend(session, dynamic, name, use_aoti)
