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

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import logging
import os
import re
import sys
from typing import Any, Literal, Protocol, cast

import grpc
import torch
from torch._dynamo.backends.common import aot_autograd
import torch._functorch.config as functorch_config
from torch._ops import HigherOrderOperator
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake_tensor, maybe_get_fake_mode
from torch.overrides import TorchFunctionMode
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

from . import remote, worker_pb2, worker_server

_LOG = logging.getLogger(__name__)
_ALLOWED_NAMESPACES = ("aten", "vxpu")
_MAX_SUBGRAPH_DEPTH = 16
_WHILE_LOOP_OP: Any = torch.ops.higher_order.while_loop
_STATIC_OUT_TYPES = (bool, int, float, str, bytes)
_PASSTHROUGH_ARG_TYPES = (bool, int, float, str, torch.dtype, torch.device, torch.memory_format, torch.layout)
_HOST_FUNCS = frozenset((
    torch.as_tensor,
    torch.Tensor.cpu,
    torch.Tensor.numpy,
    getattr(torch.Tensor, "tolist"),
))
_TENSOR_ALLOWED_KWARGS = frozenset(("data", "dtype", "device", "requires_grad", "pin_memory"))
_TORCH_PKG_DIR = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
_REMOTE_PY_FILE = os.path.abspath(remote.__file__)
_STACK_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+)')
_MODULE_ROOT_RE = re.compile(r"^[LG]\['([^']+)'\](?:\.(.*))?$")
_MODULE_INDEX_RE = re.compile(r"\[(?:'([^']+)'|\"([^\"]+)\"|(\d+))\]")


_StaticTensorMeta = tuple[tuple[int, ...], tuple[int, ...], torch.dtype]


def _normalize_module_path(raw: str) -> str:
    """Strips Dynamo local/global root wrappers and normalizes indexed module paths."""
    path = raw.strip()
    if not path:
        return ""
    if (m := _MODULE_ROOT_RE.match(path)) is not None:
        root, rest = m.group(1), m.group(2) or ""
        path = rest if root == "self" else (f"{root}.{rest}" if rest else root)
    return _MODULE_INDEX_RE.sub(
        lambda match: "." + (match.group(1) or match.group(2) or match.group(3)), path
    )


def _module_type_name(raw_cls: object) -> str:
    if isinstance(raw_cls, type):
        return raw_cls.__name__
    if isinstance(raw_cls, str):
        return raw_cls.strip()
    return ""


def _extract_source_location(stack_trace: object) -> str:
    """Extracts the innermost user Python file:line from an FX node stack trace."""
    if not isinstance(stack_trace, str) or not stack_trace:
        return ""
    matches = [(m.group(1), m.group(2)) for m in _STACK_FRAME_RE.finditer(stack_trace)]
    if not matches:
        return ""
    for filepath, lineno in reversed(matches):
        if not filepath.startswith(_TORCH_PKG_DIR) and os.path.abspath(filepath) != _REMOTE_PY_FILE:
            return f"{filepath}:{lineno}"
    filepath, lineno = matches[-1]
    return f"{filepath}:{lineno}"


def _extract_module_frames(
    node: torch.fx.Node,
    submodules: Mapping[str, torch.nn.Module],
) -> list[tuple[str, str]]:
    """Extracts ordered (module_path, module_type) frames from an FX node's metadata."""
    raw_stack: object = node.meta.get("nn_module_stack") or node.meta.get("fwd_nn_module_stack")
    frames: list[tuple[str, str]] = []
    if isinstance(raw_stack, Mapping):
        stack_map = cast(Mapping[object, object], raw_stack)
        for value in stack_map.values():
            if isinstance(value, tuple):
                items = cast(tuple[object, ...], value)
                if len(items) >= 2:
                    path = _normalize_module_path(items[0]) if isinstance(items[0], str) else ""
                    type_name = _module_type_name(items[1])
                    if path or type_name:
                        frames.append((path, type_name))
            elif isinstance(value, str):
                path = _normalize_module_path(value)
                if path:
                    frames.append((path, ""))
    elif node.op == "call_module" and isinstance(node.target, str):
        submod = submodules.get(node.target)
        type_name = type(submod).__name__ if submod is not None else ""
        path = _normalize_module_path(node.target)
        if path or type_name:
            frames.append((path, type_name))
    return frames


class _ProvenanceBuilder:
    """Interns FX nn.Module hierarchies and Python file:line locations into FunctionProvenance."""

    def __init__(self) -> None:
        self._paths: list[str] = []
        self._path_ids: dict[str, int] = {}
        self._types: list[str] = []
        self._type_ids: dict[str, int] = {}
        self._sources: list[str] = []
        self._source_ids: dict[str, int] = {}
        self._modules: list[worker_pb2.ModuleScope] = []
        self._module_ids: dict[tuple[int, int, int], int] = {}
        self._entries: list[worker_pb2.OpProvenance] = []
        self._entry_ids: dict[tuple[int, int], int] = {}

    def _intern_str(self, value: str, table: list[str], index: dict[str, int]) -> int:
        if not value:
            return 0
        if (existing := index.get(value)) is not None:
            return existing
        table.append(value)
        new_id = len(table)
        index[value] = new_id
        return new_id

    def intern(self, frames: Sequence[tuple[str, str]], source: str) -> int:
        module_id = 0
        for path, type_name in frames:
            path_id = self._intern_str(path, self._paths, self._path_ids)
            type_id = self._intern_str(type_name, self._types, self._type_ids)
            if not path_id and not type_id:
                continue
            key = (module_id, path_id, type_id)
            if (existing := self._module_ids.get(key)) is not None:
                module_id = existing
            else:
                self._modules.append(
                    worker_pb2.ModuleScope(parent_id=module_id, path_id=path_id, type_id=type_id)
                )
                module_id = len(self._modules)
                self._module_ids[key] = module_id
        source_id = self._intern_str(source, self._sources, self._source_ids)
        if not module_id and not source_id:
            return 0
        entry_key = (module_id, source_id)
        if (existing := self._entry_ids.get(entry_key)) is not None:
            return existing
        self._entries.append(worker_pb2.OpProvenance(module_id=module_id, source_id=source_id))
        entry_id = len(self._entries)
        self._entry_ids[entry_key] = entry_id
        return entry_id

    def build(self) -> worker_pb2.FunctionProvenance | None:
        if not self._entries:
            return None
        return worker_pb2.FunctionProvenance(
            module_paths=self._paths,
            module_types=self._types,
            source_locations=self._sources,
            modules=self._modules,
            entries=self._entries,
        )


def _tensor_slot_meta(tensor: torch.Tensor) -> worker_pb2.SlotMeta:
    """Encodes static non-negative integer shape and dtype, or an empty SlotMeta for dynamic shapes."""
    dims: list[int] = []
    for dim in cast(Sequence[object], tensor.shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return worker_pb2.SlotMeta()
        dims.append(dim)
    return worker_pb2.SlotMeta(shape=dims, dtype=worker_server.dtype_to_name(tensor.dtype))


def _static_tensor_meta(tensor: torch.Tensor) -> _StaticTensorMeta | None:
    """Returns concrete (shape, stride, dtype) for a tensor, or None when any dim or stride is symbolic."""
    dims: list[int] = []
    for dim in cast(Sequence[object], tensor.shape):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return None
        dims.append(dim)
    strides: list[int] = []
    for stride in cast(Sequence[object], tensor.stride()):
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 0:
            return None
        strides.append(stride)
    if len(dims) != len(strides):
        return None
    return (tuple(dims), tuple(strides), tensor.dtype)


class _LoweringAbort(Exception):
    """Signals that an FX graph cannot lower safely to DefineFunction."""


class _HandleLike(Protocol):
    handle: int


class _VxpuSession(Protocol):
    device: torch.device

    @property
    def closed(self) -> bool: ...
    def supports_dtype(self, dtype: torch.dtype) -> bool: ...
    def ensure_dynamo_callbacks(self) -> None: ...
    def extract_handle(self, tensor: torch.Tensor) -> int: ...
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
    ) -> _HandleLike: ...
    def call_function(
        self,
        handle: int,
        input_handles: Sequence[int],
        *,
        output_meta: Sequence[_StaticTensorMeta] | None = None,
    ) -> list[torch.Tensor]: ...


_CompileSession = remote.RemoteSession | _VxpuSession


@dataclass(slots=True)
class _VxpuCaptureRef:
    handle: int
    tensor: torch.Tensor
    storage: object = None


def _is_bindable_placeholder(placeholder: torch.fx.Node | None, tensor: torch.Tensor) -> bool:
    """Returns True when a placeholder tensor is a model parameter or registered module buffer."""
    if isinstance(tensor, torch.nn.Parameter):
        return True
    if placeholder is None:
        return False
    grapharg: object = placeholder.meta.get("grapharg")
    src: object = getattr(grapharg, "source", None)
    base: object = getattr(src, "base", None)
    return getattr(base, "member", None) in ("_parameters", "_buffers")


def _active_vxpu_session() -> _VxpuSession | None:
    """Returns the active torch_vxpu session without importing torch_vxpu."""
    mod = sys.modules.get("torch_vxpu")
    if mod is None:
        return None
    getter = getattr(mod, "active_session", None)
    if not callable(getter):
        return None
    sess = cast(_VxpuSession | None, getter())
    return sess if sess is not None and not sess.closed else None


def _is_constant_tensor_data(value: object) -> bool:
    if isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_constant_tensor_data(item) for item in cast(Sequence[object], value))
    return False


def _is_vxpu_tensor(value: object) -> bool:
    return isinstance(value, torch.Tensor) and not isinstance(value, remote.RemoteTensor) and value.device.type == "vxpu"


def _has_vxpu_tensor(value: object) -> bool:
    return any(_is_vxpu_tensor(leaf) for leaf in pytree.tree_leaves(value))


def _is_vxpu_host_transfer(func: Any, args: tuple[object, ...], kw: Mapping[str, object]) -> bool:
    first = args[0] if args else None
    if not _is_vxpu_tensor(first):
        return False
    if func is torch.Tensor.cpu:
        return True
    if func is torch.Tensor.to:
        dev: object = kw.get("device")
        if dev is None and len(args) > 1:
            dev = args[1]
        if isinstance(dev, torch.device):
            return dev.type != "vxpu"
        if isinstance(dev, str):
            return dev.split(":", 1)[0] != "vxpu"
        if isinstance(dev, torch.Tensor):
            return dev.device.type != "vxpu"
    return False


def _mutated_vxpu_target(func: object, args: tuple[object, ...], kwargs: Mapping[str, object]) -> torch.Tensor | None:
    out_kw = kwargs.get("out")
    if isinstance(out_kw, torch.Tensor) and _is_vxpu_tensor(out_kw):
        return out_kw
    if not (args and isinstance(args[0], torch.Tensor) and _is_vxpu_tensor(args[0]) and isinstance(func, torch._ops.OpOverload)):  # pyright: ignore[reportPrivateUsage]
        return None
    schema = func._schema  # pyright: ignore[reportPrivateUsage]
    alias = schema.arguments[0].alias_info if schema.is_mutable and schema.arguments else None
    return args[0] if alias is not None and alias.is_write else None


@dataclass(frozen=True, slots=True)
class _SlotRef:
    kind: Literal["input", "capture", "op"]
    index: int


@dataclass(frozen=True, slots=True)
class _RecordedAtenOp:
    op_name: str
    args: tuple[object, ...]
    kwargs: tuple[tuple[str, object], ...]
    unpack_outputs: int
    provenance_id: int


@dataclass(frozen=True, slots=True)
class _RecordedWhileLoopOp:
    cond: worker_pb2.FunctionSubgraph
    body: worker_pb2.FunctionSubgraph
    carried_refs: tuple[_SlotRef, ...]
    invariant_refs: tuple[_SlotRef, ...]
    provenance_id: int


_RecordedOp = _RecordedAtenOp | _RecordedWhileLoopOp


@dataclass(frozen=True, slots=True)
class _OutSlot:
    kind: Literal["input", "result", "static"]
    value: object


@dataclass(slots=True)
class _WhileLoopState:
    carried: list[tuple[torch.Tensor, _SlotRef, worker_pb2.SlotMeta]]
    invariants: list[tuple[_SlotRef, worker_pb2.SlotMeta]]
    inv_slot_by_ref: dict[_SlotRef, int]
    additional_tensors: dict[int, tuple[int, torch.Tensor]]
    additional_scalars: dict[int, object]
    num_additional: int


def _tensor_storage_id(tensor: torch.Tensor) -> int:
    elem = tensor.fake_elem if isinstance(tensor, remote.RemoteTensor) else tensor
    return int(elem.untyped_storage()._cdata)  # pyright: ignore[reportPrivateUsage]


def _resolve_slot(ref: _SlotRef, input_slot_map: Sequence[int], num_captures: int) -> int:
    if ref.kind == "input":
        return input_slot_map[ref.index]
    num_inputs = len(input_slot_map)
    return num_inputs + ref.index if ref.kind == "capture" else num_inputs + num_captures + ref.index


def _build_function_ops(
    ops: Sequence[_RecordedOp], session: _CompileSession, input_slot_map: Sequence[int], num_captures: int
) -> list[worker_pb2.FunctionOp]:
    fn_ops: list[worker_pb2.FunctionOp] = []
    for rec in ops:
        if isinstance(rec, _RecordedWhileLoopOp):
            fn_ops.append(
                worker_pb2.FunctionOp(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=rec.cond,
                        body=rec.body,
                        carried_slots=[_resolve_slot(r, input_slot_map, num_captures) for r in rec.carried_refs],
                        invariant_slots=[_resolve_slot(r, input_slot_map, num_captures) for r in rec.invariant_refs],
                    ),
                    provenance_id=rec.provenance_id,
                )
            )
            continue
        fn_ops.append(
            worker_pb2.FunctionOp(
                op=rec.op_name,
                args=[_encode_fn_arg(a, session, input_slot_map, num_captures) for a in rec.args],
                kwargs=[
                    worker_pb2.NamedOpArg(name=k, value=_encode_fn_arg(v, session, input_slot_map, num_captures))
                    for k, v in rec.kwargs
                ],
                unpack_outputs=rec.unpack_outputs,
                provenance_id=rec.provenance_id,
            )
        )
    return fn_ops


def _encode_vxpu_arg(value: object, input_slot_map: Sequence[int], num_captures: int) -> worker_pb2.OpArg:
    if isinstance(value, _SlotRef):
        return worker_pb2.OpArg(value_slot=_resolve_slot(value, input_slot_map, num_captures))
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
        return worker_pb2.OpArg(device_val="" if value.type == "vxpu" else str(value))
    if isinstance(value, torch.memory_format):
        return worker_pb2.OpArg(memory_format_val=str(value).removeprefix("torch."))
    if isinstance(value, torch.layout):
        return worker_pb2.OpArg(layout_val=str(value).removeprefix("torch."))
    if isinstance(value, (list, tuple)):
        seq = cast(Sequence[object], value)
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(
                items=[_encode_vxpu_arg(item, input_slot_map, num_captures) for item in seq],
                is_tuple=isinstance(value, tuple),
            )
        )
    raise _LoweringAbort(f"unsupported remote ATen argument type {type(value).__name__}")


def _encode_fn_arg(
    value: object, session: _CompileSession, input_slot_map: Sequence[int], num_captures: int
) -> worker_pb2.OpArg:
    if not isinstance(session, remote.RemoteSession):
        return _encode_vxpu_arg(value, input_slot_map, num_captures)

    def _encode_ref(item: object) -> worker_pb2.OpArg | None:
        return (
            worker_pb2.OpArg(value_slot=_resolve_slot(item, input_slot_map, num_captures))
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
        session: _CompileSession,
        fake_mode: FakeTensorMode,
        grad_enabled: bool,
        *,
        meta_as_remote: bool = False,
        provenance: _ProvenanceBuilder | None = None,
        root: _FXLowerer | None = None,
        depth: int = 0,
        capture_promoter: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.session, self.fake_mode, self.grad_enabled = session, fake_mode, grad_enabled
        self.privateuse1 = not isinstance(session, remote.RemoteSession)
        self.meta_as_remote = meta_as_remote
        self.root: _FXLowerer = root if root is not None else self
        self.active_lowerer: _FXLowerer = self
        self._depth = depth
        self._capture_promoter = capture_promoter
        self._protected_storages: set[int] = set()
        self.slot_refs: dict[int, _SlotRef] = {}
        self.slot_input_origins: dict[_SlotRef, frozenset[int]] = {}
        self.mutated_input_slots: set[int] = set()
        self.cap_refs: list[_HandleLike] = []
        self.cap_slot_meta: list[worker_pb2.SlotMeta] = []
        self._cap_fakes: dict[int, torch.Tensor] = {}
        self.cap_fake_to_real: dict[int, torch.Tensor] = {}
        self.ops: list[_RecordedOp] = []
        self.op_slot_meta: list[worker_pb2.SlotMeta] = []
        self.provenance = provenance if provenance is not None else _ProvenanceBuilder()
        self.current_node: torch.fx.Node | None = None
        self.current_submodules: Mapping[str, torch.nn.Module] = {}
        self._cached_prov_node: torch.fx.Node | None = None
        self._cached_prov_id = 0
        self.next_op_slot = 0
        self.bypass_dispatch = False

    def _origins_in(self, value: object) -> frozenset[int]:
        if isinstance(value, _SlotRef):
            return self.slot_input_origins.get(value, frozenset())
        origins: set[int] = set()
        for leaf in pytree.tree_leaves(value):
            if isinstance(leaf, _SlotRef):
                origins.update(self.slot_input_origins.get(leaf, ()))
        return frozenset(origins)

    def _track_op_effects(
        self,
        func: object,
        enc_args: tuple[object, ...],
        enc_kwargs: tuple[tuple[str, object], ...],
        raw_out: object,
        out_start_slot: int,
        mutated: torch.Tensor | None,
    ) -> None:
        if mutated is not None and (prev_ref := self.slot_refs.get(id(mutated))) is not None:
            self.mutated_input_slots.update(self.slot_input_origins.get(prev_ref, ()))
        if not isinstance(func, torch._ops.OpOverload):  # pyright: ignore[reportPrivateUsage]
            return
        schema = func._schema  # pyright: ignore[reportPrivateUsage]
        kw_map = dict(enc_kwargs) if enc_kwargs else {}
        if schema.is_mutable:
            for idx, arg_schema in enumerate(schema.arguments):
                alias = arg_schema.alias_info
                if alias is None or not alias.is_write:
                    continue
                if idx < len(enc_args):
                    self.mutated_input_slots.update(self._origins_in(enc_args[idx]))
                elif arg_schema.name in kw_map:
                    self.mutated_input_slots.update(self._origins_in(kw_map[arg_schema.name]))
        if not any(ret.alias_info is not None for ret in schema.returns):
            return
        alias_origins: set[int] = set()
        for idx, arg_schema in enumerate(schema.arguments):
            if arg_schema.alias_info is None:
                continue
            if idx < len(enc_args):
                alias_origins.update(self._origins_in(enc_args[idx]))
            elif arg_schema.name in kw_map:
                alias_origins.update(self._origins_in(kw_map[arg_schema.name]))
        if not alias_origins:
            return
        frozen_origins = frozenset(alias_origins)
        if isinstance(raw_out, torch.Tensor):
            self.slot_input_origins[_SlotRef("op", out_start_slot)] = frozen_origins
        elif isinstance(raw_out, (tuple, list)):
            single_list_return = len(schema.returns) == 1 and schema.returns[0].alias_info is not None
            for offset, item in enumerate(cast(Sequence[object], raw_out)):
                if isinstance(item, torch.Tensor) and (
                    single_list_return
                    or (offset < len(schema.returns) and schema.returns[offset].alias_info is not None)
                ):
                    self.slot_input_origins[_SlotRef("op", out_start_slot + offset)] = frozen_origins

    def _current_provenance_id(self) -> int:
        node = self.current_node
        if node is None:
            return 0
        if node is self._cached_prov_node:
            return self._cached_prov_id
        frames = _extract_module_frames(node, self.current_submodules)
        source = _extract_source_location(node.meta.get("stack_trace"))
        prov_id = self.provenance.intern(frames, source)
        self._cached_prov_node = node
        self._cached_prov_id = prov_id
        return prov_id

    def _create_fake_tensor(
        self, shape: Sequence[int | torch.SymInt], stride: Sequence[int | torch.SymInt], dtype: torch.dtype
    ) -> tuple[torch.Tensor, worker_pb2.SlotMeta]:
        active = self.root.active_lowerer
        prev = active.bypass_dispatch
        active.bypass_dispatch = True
        try:
            with self.fake_mode:
                if self.privateuse1:
                    fake_t = torch.empty_strided(tuple(shape), tuple(stride), dtype=dtype, device="vxpu")
                    return fake_t, _tensor_slot_meta(fake_t)
                assert isinstance(self.session, remote.RemoteSession)
                elem = torch.empty_strided(tuple(shape), tuple(stride), dtype=dtype, device="meta")
                return remote.RemoteTensor.from_fake(self.session, elem), _tensor_slot_meta(elem)
        finally:
            active.bypass_dispatch = prev

    def _track_remote(self, tensor: remote.RemoteTensor) -> remote.RemoteTensor:
        if tensor.session is not self.session:
            raise _LoweringAbort("cannot mix RemoteTensors from different sessions")
        if self.grad_enabled and tensor.requires_grad:
            raise _LoweringAbort("grad-enabled RemoteTensor requires eager autograd")
        if tensor.is_fake:
            return tensor
        if self._capture_promoter is not None:
            promoted = self._capture_promoter(tensor)
            assert isinstance(promoted, remote.RemoteTensor)
            return promoted
        if (cached := self._cap_fakes.get(tensor.handle)) is not None:
            assert isinstance(cached, remote.RemoteTensor)
            return cached
        assert isinstance(self.session, remote.RemoteSession)
        cap_idx = len(self.cap_refs)
        self.cap_refs.append(tensor.handle_ref)
        fake_t, meta = self._create_fake_tensor(tensor.shape, tensor.stride(), tensor.dtype)
        assert isinstance(fake_t, remote.RemoteTensor)
        self.cap_slot_meta.append(meta)
        self._cap_fakes[tensor.handle] = fake_t
        self.cap_fake_to_real[id(fake_t)] = tensor
        self.slot_refs[id(fake_t)] = _SlotRef("capture", cap_idx)
        return fake_t

    def _track_vxpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if not _is_vxpu_tensor(tensor):
            raise _LoweringAbort(f"expected vxpu tensor, got {tensor.device}")
        if self.grad_enabled and tensor.requires_grad:
            raise _LoweringAbort("grad-enabled vxpu tensor requires eager autograd")
        if is_fake_tensor(tensor):
            return tensor
        if self._capture_promoter is not None:
            return self._capture_promoter(tensor)
        assert not isinstance(self.session, remote.RemoteSession)
        handle = self.session.extract_handle(tensor)
        if (cached := self._cap_fakes.get(handle)) is not None:
            return cached
        cap_idx = len(self.cap_refs)
        self.cap_refs.append(_VxpuCaptureRef(handle=handle, tensor=tensor, storage=tensor.untyped_storage()))
        fake_t, meta = self._create_fake_tensor(tensor.shape, tensor.stride(), tensor.dtype)
        self.cap_slot_meta.append(meta)
        self._cap_fakes[handle] = fake_t
        self.cap_fake_to_real[id(fake_t)] = tensor
        self.slot_refs[id(fake_t)] = _SlotRef("capture", cap_idx)
        return fake_t

    def _encode_arg(self, value: object) -> object:
        def _leaf(item: object) -> object:
            if not self.privateuse1 and isinstance(item, remote.RemoteTensor):
                tracked = self._track_remote(item)
                if (ref := self.slot_refs.get(id(tracked))) is None:
                    raise _LoweringAbort("untracked RemoteTensor argument")
                return ref
            if self.privateuse1 and _is_vxpu_tensor(item):
                assert isinstance(item, torch.Tensor)
                tracked_t = self._track_vxpu(item)
                if (ref := self.slot_refs.get(id(tracked_t))) is None:
                    raise _LoweringAbort("untracked vxpu tensor argument")
                return ref
            if isinstance(item, torch.Tensor):
                raise _LoweringAbort(f"non-remote tensor argument on {item.device}")
            if item is None or isinstance(item, _PASSTHROUGH_ARG_TYPES):
                return item
            raise _LoweringAbort(f"unsupported op argument type {type(item).__name__}")

        return pytree.tree_map(_leaf, value)

    def _unwrap_fake(self, value: object) -> object:
        if self.privateuse1:
            def _vxpu_leaf(item: object) -> object:
                if _is_vxpu_tensor(item):
                    assert isinstance(item, torch.Tensor)
                    return self._track_vxpu(item)
                return item

            return pytree.tree_map(_vxpu_leaf, value)

        def _leaf(item: object) -> object:
            return self._track_remote(item).fake_elem if isinstance(item, remote.RemoteTensor) else item

        return pytree.tree_map(_leaf, value)

    def _wrap_output_tensor(self, item: torch.Tensor, op_name: str, slot_idx: int) -> torch.Tensor:
        if self.privateuse1:
            assert not isinstance(self.session, remote.RemoteSession)
            if item.device.type != "vxpu":
                raise _LoweringAbort(f"op {op_name} produced non-vxpu tensor on {item.device}")
            if not self.session.supports_dtype(item.dtype):
                raise _LoweringAbort(f"op {op_name} produced unsupported vxpu dtype {item.dtype}")
            self.slot_refs[id(item)] = _SlotRef("op", slot_idx)
            return item
        if item.device.type != "meta":
            raise _LoweringAbort(f"op {op_name} produced non-remote tensor on {item.device}")
        assert isinstance(self.session, remote.RemoteSession)
        wrapped = remote.RemoteTensor.from_fake(self.session, item)
        self.slot_refs[id(wrapped)] = _SlotRef("op", slot_idx)
        return wrapped

    def _record_outputs(
        self,
        op_name: str,
        enc_args: tuple[object, ...],
        enc_kwargs: tuple[tuple[str, object], ...],
        raw_out: object,
        mutated: torch.Tensor | None,
        func: object = None,
    ) -> object:
        if isinstance(raw_out, torch.Tensor):
            expected_dev = "vxpu" if self.privateuse1 else "meta"
            if raw_out.device.type != expected_dev:
                raise _LoweringAbort(f"op {op_name} produced non-remote tensor on {raw_out.device}")
            if self.privateuse1:
                assert not isinstance(self.session, remote.RemoteSession)
                if not self.session.supports_dtype(raw_out.dtype):
                    raise _LoweringAbort(f"op {op_name} produced unsupported vxpu dtype {raw_out.dtype}")
            if mutated is not None and _tensor_storage_id(mutated) in self._protected_storages:
                raise _LoweringAbort(f"while_loop cond_fn mutates input in {op_name}")
            slot_idx = self.next_op_slot
            self.next_op_slot += 1
            self._track_op_effects(func, enc_args, enc_kwargs, raw_out, slot_idx, mutated)
            self.ops.append(_RecordedAtenOp(op_name, enc_args, enc_kwargs, 0, self._current_provenance_id()))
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
            return self._wrap_output_tensor(raw_out, op_name, slot_idx)
        if raw_out is None:
            slot_idx = self.next_op_slot
            self.next_op_slot += 1
            self._track_op_effects(func, enc_args, enc_kwargs, raw_out, slot_idx, mutated)
            self.ops.append(_RecordedAtenOp(op_name, enc_args, enc_kwargs, 0, self._current_provenance_id()))
            self.op_slot_meta.append(worker_pb2.SlotMeta())
            return None
        if isinstance(raw_out, (tuple, list)):
            seq = cast(Sequence[object], raw_out)
            unpack, start = len(seq), self.next_op_slot
            self.next_op_slot += max(unpack, 1)
            self._track_op_effects(func, enc_args, enc_kwargs, seq, start, mutated)
            items: list[object] = []
            seq_meta: list[worker_pb2.SlotMeta] = []
            for offset, item in enumerate(seq):
                if isinstance(item, torch.Tensor):
                    items.append(self._wrap_output_tensor(item, op_name, start + offset))
                    seq_meta.append(_tensor_slot_meta(item))
                elif item is None:
                    items.append(None)
                    seq_meta.append(worker_pb2.SlotMeta())
                else:
                    raise _LoweringAbort(f"unsupported sequence output {type(item).__name__} from {op_name}")
            if unpack == 0:
                seq_meta.append(worker_pb2.SlotMeta())
            self.ops.append(_RecordedAtenOp(op_name, enc_args, enc_kwargs, unpack, self._current_provenance_id()))
            self.op_slot_meta.extend(seq_meta)
            return tuple(items) if isinstance(raw_out, tuple) else items
        raise _LoweringAbort(f"non-tensor output {type(raw_out).__name__} from {op_name}")

    def dispatch_aten(self, func: Any, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        op_name = str(func)
        if op_name == "prims.fma.default" and len(args) == 3 and not kwargs:
            # TorchDynamo lowers in-place addcmul_, addcdiv_, and tensor-alpha add_ to prims.fma.
            a, b, c = args
            if isinstance(a, torch.Tensor) and isinstance(b, (torch.Tensor, int, float)) and isinstance(c, torch.Tensor):
                with _LoweringDispatchMode(self.root):
                    return torch.add(torch.mul(a, b), c)
        parts = op_name.split(".")
        if len(parts) not in (2, 3) or parts[0] not in _ALLOWED_NAMESPACES:
            raise _LoweringAbort(f"unsupported op {op_name}")
        if self.grad_enabled and kwargs.get("requires_grad"):
            raise _LoweringAbort(f"grad-enabled op {op_name}")

        enc_pos, enc_kw = args, dict(kwargs)
        target_dev = remote.target_device(func, args, kwargs)
        if self.privateuse1:
            has_vxpu = _has_vxpu_tensor((args, kwargs))
            if has_vxpu:
                if target_dev is not None and target_dev.type != "vxpu":
                    raise _LoweringAbort(f"non-vxpu target device {target_dev} in {op_name}")
            elif target_dev is None or target_dev.type != "vxpu":
                raise _LoweringAbort(f"local host op {op_name}")
            enc_args = cast(tuple[object, ...], self._encode_arg(enc_pos))
            enc_kwargs = tuple((k, self._encode_arg(v)) for k, v in enc_kw.items())
            u_args = cast(tuple[object, ...], self._unwrap_fake(args))
            u_kw = cast(dict[str, object], self._unwrap_fake(dict(kwargs)))
            raw_mutated = _mutated_vxpu_target(func, args, kwargs)
            mutated: torch.Tensor | None = self._track_vxpu(raw_mutated) if raw_mutated is not None else None
            return self._record_outputs(op_name, enc_args, enc_kwargs, func(*u_args, **u_kw), mutated, func)

        assert isinstance(self.session, remote.RemoteSession)
        has_remote = next(remote.iter_remote_tensors((args, kwargs)), None) is not None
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

        raw_mutated_r = remote.mutated_target(func, args, kwargs)
        mutated_r: torch.Tensor | None = self._track_remote(raw_mutated_r) if raw_mutated_r is not None else None
        return self._record_outputs(op_name, enc_args, enc_kwargs, func(*u_args, **u_kw), mutated_r, func)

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

    def _normalize_tensor_device(self, raw_device: object) -> torch.device:
        if raw_device is None:
            raise _LoweringAbort("local host op aten.tensor.default")
        if self.privateuse1:
            if isinstance(raw_device, torch.device):
                dev = raw_device
            elif isinstance(raw_device, str):
                try:
                    dev = torch.device(raw_device)
                except (RuntimeError, ValueError) as exc:
                    raise _LoweringAbort(f"unsupported torch.tensor device {raw_device!r}") from exc
            else:
                raise _LoweringAbort(f"unsupported torch.tensor device {raw_device!r}")
            if dev.type != "vxpu" or dev.index not in (None, self.session.device.index):
                raise _LoweringAbort(f"non-vxpu torch.tensor device {dev}")
            return self.session.device
        assert isinstance(self.session, remote.RemoteSession)
        if self.meta_as_remote and isinstance(raw_device, (torch.device, str)):
            try:
                dev = raw_device if isinstance(raw_device, torch.device) else torch.device(raw_device)
            except (RuntimeError, ValueError) as exc:
                raise _LoweringAbort(f"unsupported torch.tensor device {raw_device!r}") from exc
            if dev.type == "meta":
                return self.session.device
        try:
            is_remote = remote.is_remote_device(self.session, raw_device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise _LoweringAbort(f"unsupported torch.tensor device {raw_device!r}") from exc
        if not is_remote:
            raise _LoweringAbort(f"non-remote torch.tensor device {raw_device!r}")
        return self.session.device

    def dispatch_tensor(self, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        if len(args) > 1 or any(k not in _TENSOR_ALLOWED_KWARGS for k in kwargs):
            raise _LoweringAbort("unsupported torch.tensor signature")
        if len(args) == 1:
            if "data" in kwargs:
                raise _LoweringAbort("duplicate data argument in torch.tensor")
            data = args[0]
        elif "data" in kwargs:
            data = kwargs["data"]
        else:
            raise _LoweringAbort("missing data argument in torch.tensor")
        if not _is_constant_tensor_data(data):
            raise _LoweringAbort(f"non-constant torch.tensor data of type {type(data).__name__}")
        raw_dtype = kwargs.get("dtype")
        if raw_dtype is not None and not isinstance(raw_dtype, torch.dtype):
            raise _LoweringAbort(f"unsupported torch.tensor dtype {raw_dtype!r}")
        requires_grad = kwargs.get("requires_grad", False)
        if not isinstance(requires_grad, bool) or requires_grad:
            raise _LoweringAbort("grad-enabled torch.tensor requires eager execution")
        pin_memory = kwargs.get("pin_memory", False)
        if not isinstance(pin_memory, bool) or pin_memory:
            raise _LoweringAbort("pinned torch.tensor requires eager execution")
        norm_device = self._normalize_tensor_device(kwargs.get("device"))

        prev = self.bypass_dispatch
        self.bypass_dispatch = True
        try:
            meta_t = torch.tensor(data, dtype=raw_dtype, device="meta")
            raw_out = torch.empty_strided(
                tuple(meta_t.shape),
                tuple(meta_t.stride()),
                dtype=meta_t.dtype,
                device="vxpu" if self.privateuse1 else "meta",
            )
        finally:
            self.bypass_dispatch = prev

        enc_args: tuple[object, ...] = (data,)
        enc_kwargs: tuple[tuple[str, object], ...] = (
            ("dtype", meta_t.dtype),
            ("device", norm_device),
        )
        return self._record_outputs("aten.tensor.default", enc_args, enc_kwargs, raw_out, None)

    def _track_loop_tensor(self, item: object, role: str) -> tuple[torch.Tensor, _SlotRef, worker_pb2.SlotMeta]:
        if not self.privateuse1:
            if not isinstance(item, remote.RemoteTensor):
                raise _LoweringAbort(f"{role} must be a RemoteTensor, got {type(item).__name__}")
            tracked_remote = self._track_remote(item)
            tracked: torch.Tensor = tracked_remote
            meta = _tensor_slot_meta(tracked_remote.fake_elem)
        else:
            if not _is_vxpu_tensor(item):
                raise _LoweringAbort(f"{role} must be a vxpu tensor, got {type(item).__name__}")
            assert isinstance(item, torch.Tensor)
            tracked = self._track_vxpu(item)
            assert not isinstance(self.session, remote.RemoteSession)
            if not self.session.supports_dtype(tracked.dtype):
                raise _LoweringAbort(f"{role} has unsupported vxpu dtype {tracked.dtype}")
            meta = _tensor_slot_meta(tracked)
        if (ref := self.slot_refs.get(id(tracked))) is None:
            raise _LoweringAbort(f"untracked tensor in {role}")
        return tracked, ref, meta

    def _collect_while_loop_inputs(
        self, carried_raw: Sequence[object], additional_raw: Sequence[object]
    ) -> _WhileLoopState:
        carried = [self._track_loop_tensor(item, "while_loop carried input") for item in carried_raw]
        invariants: list[tuple[_SlotRef, worker_pb2.SlotMeta]] = []
        inv_slot_by_ref: dict[_SlotRef, int] = {}
        additional_tensors: dict[int, tuple[int, torch.Tensor]] = {}
        additional_scalars: dict[int, object] = {}
        for idx, item in enumerate(additional_raw):
            if isinstance(item, torch.Tensor):
                tensor, ref, meta = self._track_loop_tensor(item, "while_loop additional input")
                local_slot = len(carried) + len(invariants)
                invariants.append((ref, meta))
                inv_slot_by_ref.setdefault(ref, local_slot)
                additional_tensors[idx] = (local_slot, tensor)
            elif isinstance(item, (bool, int, float, torch.SymInt)):
                additional_scalars[idx] = item
            else:
                raise _LoweringAbort(f"unsupported while_loop additional input type {type(item).__name__}")
        return _WhileLoopState(carried, invariants, inv_slot_by_ref, additional_tensors, additional_scalars, len(additional_raw))

    def _trace_while_subgraph(
        self, sub_gm: torch.fx.GraphModule, state: _WhileLoopState, *, protect_all: bool
    ) -> tuple[_FXLowerer, object]:
        sub_cap_fakes: dict[int, torch.Tensor] = {}

        def _bind(parent_t: torch.Tensor, local_slot: int) -> torch.Tensor:
            sub_fake, _ = self._create_fake_tensor(parent_t.shape, parent_t.stride(), parent_t.dtype)
            input_ref = _SlotRef("input", local_slot)
            sub_lowerer.slot_refs[id(sub_fake)] = input_ref
            sub_lowerer.slot_input_origins[input_ref] = frozenset((local_slot,))
            if protect_all or _tensor_storage_id(parent_t) in self._protected_storages:
                sub_lowerer._protected_storages.add(_tensor_storage_id(sub_fake))
            return sub_fake

        def _promote_capture(tensor: torch.Tensor) -> torch.Tensor:
            parent_t, parent_ref, parent_meta = self._track_loop_tensor(tensor, "while_loop captured tensor")
            if (local_slot := state.inv_slot_by_ref.get(parent_ref)) is None:
                local_slot = len(state.carried) + len(state.invariants)
                state.invariants.append((parent_ref, parent_meta))
                state.inv_slot_by_ref[parent_ref] = local_slot
            if (cached := sub_cap_fakes.get(local_slot)) is not None:
                return cached
            sub_cap_fakes[local_slot] = local_fake = _bind(parent_t, local_slot)
            return local_fake

        sub_lowerer = _FXLowerer(
            self.session, self.fake_mode, self.grad_enabled,
            meta_as_remote=self.meta_as_remote, provenance=self.provenance,
            root=self.root, depth=self._depth + 1, capture_promoter=_promote_capture,
        )
        sub_args: list[object] = [_bind(t, idx) for idx, (t, _, _) in enumerate(state.carried)]
        for idx in range(state.num_additional):
            if (tensor_spec := state.additional_tensors.get(idx)) is not None:
                sub_args.append(_bind(tensor_spec[1], tensor_spec[0]))
            else:
                sub_args.append(state.additional_scalars[idx])
        prev_active = self.root.active_lowerer
        self.root.active_lowerer = sub_lowerer
        try:
            sub_out = _ProvenanceInterpreter(sub_gm, sub_lowerer).run(*sub_args)
        finally:
            self.root.active_lowerer = prev_active
        return sub_lowerer, sub_out

    def _build_subgraph(
        self, sub_lowerer: _FXLowerer, input_meta: Sequence[worker_pb2.SlotMeta], output_refs: Sequence[_SlotRef]
    ) -> worker_pb2.FunctionSubgraph:
        total_inputs = len(input_meta)
        identity_map = range(total_inputs)
        slot_meta = [*input_meta, *sub_lowerer.op_slot_meta]
        return worker_pb2.FunctionSubgraph(
            num_inputs=total_inputs,
            ops=_build_function_ops(sub_lowerer.ops, self.session, identity_map, 0),
            output_slots=[_resolve_slot(ref, identity_map, 0) for ref in output_refs],
            slot_meta=slot_meta if any(m.dtype for m in slot_meta) else (),
        )

    def _propagate_while_loop_effects(
        self,
        state: _WhileLoopState,
        body_lowerer: _FXLowerer,
        body_out_refs: Sequence[_SlotRef],
        out_start: int,
    ) -> None:
        num_carried = len(state.carried)
        carried_origins = [set(self.slot_input_origins.get(ref, ())) for _, ref, _ in state.carried]
        inv_origins = [self.slot_input_origins.get(ref, frozenset()) for ref, _ in state.invariants]
        changed = True
        while changed:
            changed = False
            for idx, out_ref in enumerate(body_out_refs):
                for src_slot in body_lowerer.slot_input_origins.get(out_ref, ()):
                    src_origins = (
                        carried_origins[src_slot] if src_slot < num_carried else inv_origins[src_slot - num_carried]
                    )
                    if not src_origins.issubset(carried_origins[idx]):
                        carried_origins[idx].update(src_origins)
                        changed = True
        for mut_local in body_lowerer.mutated_input_slots:
            if mut_local < num_carried:
                self.mutated_input_slots.update(carried_origins[mut_local])
            else:
                self.mutated_input_slots.update(inv_origins[mut_local - num_carried])
        for offset, origins in enumerate(carried_origins):
            if origins:
                self.slot_input_origins[_SlotRef("op", out_start + offset)] = frozenset(origins)

    def lower_while_loop(
        self, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> tuple[torch.Tensor, ...]:
        if self._depth >= _MAX_SUBGRAPH_DEPTH:
            raise _LoweringAbort(f"while_loop nesting depth exceeds {_MAX_SUBGRAPH_DEPTH}")
        if len(args) != 4 or any(k != "mutated_arg_indices" for k in kwargs):
            raise _LoweringAbort("unsupported while_loop signature")
        cond_fn, body_fn, carried_raw, additional_raw = args
        if not isinstance(cond_fn, torch.fx.GraphModule) or not isinstance(body_fn, torch.fx.GraphModule):
            raise _LoweringAbort("while_loop cond_fn and body_fn must be FX GraphModules")
        if not isinstance(carried_raw, (tuple, list)) or not carried_raw or not isinstance(additional_raw, (tuple, list)):
            raise _LoweringAbort("while_loop requires non-empty carried and sequence additional inputs")

        state = self._collect_while_loop_inputs(
            cast(Sequence[object], carried_raw), cast(Sequence[object], additional_raw)
        )
        cond_lowerer, cond_out = self._trace_while_subgraph(cond_fn, state, protect_all=True)
        if cond_lowerer.mutated_input_slots:
            raise _LoweringAbort("while_loop cond_fn mutates input")
        cond_t, cond_out_ref, _ = cond_lowerer._track_loop_tensor(cond_out, "while_loop cond_fn output")
        if cond_t.dtype != torch.bool or cond_t.ndim != 0:
            raise _LoweringAbort(f"while_loop cond_fn must return 0-D bool tensor, got {cond_t.dtype} {tuple(cond_t.shape)}")

        body_lowerer, body_out = self._trace_while_subgraph(body_fn, state, protect_all=False)
        if not isinstance(body_out, (tuple, list)) or len(cast(Sequence[object], body_out)) != len(state.carried):
            raise _LoweringAbort("while_loop body_fn must return one tensor per carried input")
        body_out_refs: list[_SlotRef] = []
        for idx, item in enumerate(cast(Sequence[object], body_out)):
            out_t, out_ref, _ = body_lowerer._track_loop_tensor(item, "while_loop body_fn output")
            expected = state.carried[idx][0]
            if (
                tuple(out_t.shape) != tuple(expected.shape)
                or tuple(out_t.stride()) != tuple(expected.stride())
                or out_t.dtype != expected.dtype
            ):
                raise _LoweringAbort("while_loop body_fn output metadata does not match carried input")
            body_out_refs.append(out_ref)

        sub_input_meta = [*(m for _, _, m in state.carried), *(m for _, m in state.invariants)]
        start = self.next_op_slot
        self.next_op_slot += len(state.carried)
        self._propagate_while_loop_effects(state, body_lowerer, body_out_refs, start)
        self.ops.append(
            _RecordedWhileLoopOp(
                cond=self._build_subgraph(cond_lowerer, sub_input_meta, [cond_out_ref]),
                body=self._build_subgraph(body_lowerer, sub_input_meta, body_out_refs),
                carried_refs=tuple(r for _, r, _ in state.carried),
                invariant_refs=tuple(r for r, _ in state.invariants),
                provenance_id=self._current_provenance_id(),
            )
        )
        out_tensors: list[torch.Tensor] = []
        for offset, (carried_t, _, _) in enumerate(state.carried):
            out_t, meta = self._create_fake_tensor(carried_t.shape, carried_t.stride(), carried_t.dtype)
            self.slot_refs[id(out_t)] = _SlotRef("op", start + offset)
            self.op_slot_meta.append(meta)
            out_tensors.append(out_t)
        return tuple(out_tensors)


class _LoweringDispatchMode(TorchDispatchMode):
    supports_higher_order_operators = True

    def __init__(self, lowerer: _FXLowerer) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self._root = lowerer.root

    @property
    def _lowerer(self) -> _FXLowerer:
        return self._root.active_lowerer

    def __torch_dispatch__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = kwargs or {}
        if self._lowerer.bypass_dispatch or (
            self._lowerer.privateuse1 and func is torch.ops.prim.device.default
        ):
            return func(*args, **kw)
        if isinstance(func, HigherOrderOperator):
            raise _LoweringAbort(f"unsupported higher-order op {func}")
        return self._lowerer.dispatch_aten(func, args, kw)


class _LoweringFunctionMode(TorchFunctionMode):
    def __init__(self, lowerer: _FXLowerer) -> None:
        super().__init__()
        self._root = lowerer.root

    @property
    def _lowerer(self) -> _FXLowerer:
        return self._root.active_lowerer

    def __torch_function__(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, func: Any, types: tuple[type, ...], args: tuple[object, ...] = (), kwargs: Mapping[str, object] | None = None
    ) -> object:
        kw = dict(kwargs) if kwargs else {}
        if self._lowerer.bypass_dispatch:
            return func(*args, **kw)
        if func is torch.tensor:
            return self._lowerer.dispatch_tensor(args, kw)
        if self._lowerer.privateuse1:
            if (
                func in _HOST_FUNCS
                or (func is torch.Tensor.requires_grad_ and self._lowerer.grad_enabled)
                or _is_vxpu_host_transfer(func, args, kw)
            ):
                raise _LoweringAbort(f"unsupported lowering op {func}")
            if func is torch.nn.functional.scaled_dot_product_attention and _has_vxpu_tensor((args, kw)):
                if torch.is_autocast_enabled("vxpu"):
                    target = torch.get_autocast_dtype("vxpu")

                    def _cast_sdpa_arg(item: object) -> object:
                        if (
                            isinstance(item, torch.Tensor)
                            and _is_vxpu_tensor(item)
                            and item.is_floating_point()
                            and item.dtype != torch.float64
                            and item.dtype != target
                        ):
                            return item.to(target)
                        return item

                    args = cast(tuple[object, ...], pytree.tree_map(_cast_sdpa_arg, args))
                    kw = {k: pytree.tree_map(_cast_sdpa_arg, v) for k, v in kw.items()}
                return self._lowerer.dispatch_sdpa(args, kw)
            return func(*args, **kw)
        assert isinstance(self._lowerer.session, remote.RemoteSession)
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
class _BoundInputGuard:
    """Tracks a bound placeholder tensor handle and keeps its session handle alive."""

    arg_idx: int
    handle: int
    tensor: torch.Tensor
    keepalive: object
    data_ptr: int | None
    static_meta: _StaticTensorMeta | None
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class _LoweredPlan:
    fn_handle: _HandleLike | None
    tensor_arg_indices: tuple[int, ...]
    bound_inputs: tuple[_BoundInputGuard, ...]
    cap_refs: tuple[_HandleLike, ...]
    out_spec: pytree.TreeSpec
    out_plan: tuple[_OutSlot, ...]
    input_meta: tuple[_StaticTensorMeta | None, ...] = ()
    input_dtypes: tuple[torch.dtype, ...] = ()
    output_meta: tuple[_StaticTensorMeta, ...] | None = None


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


def _make_aot_fallback(gm: torch.fx.GraphModule, session: _CompileSession) -> Callable[[list[object]], object]:
    if not isinstance(session, remote.RemoteSession):
        def _run_vxpu(args: list[object]) -> object:
            raw = list(args)
            args.clear()
            return gm(*raw)

        return _box_callable(_run_vxpu)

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
        session: _CompileSession,
        plan: _LoweredPlan,
        num_args: int,
        fallback: Callable[..., Any],
        *,
        aot: bool = False,
    ) -> None:
        self._session, self._fn_handle, self._aot = session, plan.fn_handle, aot
        self._privateuse1 = not isinstance(session, remote.RemoteSession)
        self._num_args, self._tensor_arg_indices = num_args, plan.tensor_arg_indices
        self._bound_inputs = plan.bound_inputs
        self._cap_refs, self._out_spec, self._out_plan = plan.cap_refs, plan.out_spec, plan.out_plan
        self._input_meta, self._input_dtypes = plan.input_meta, plan.input_dtypes
        self._output_meta = plan.output_meta
        self._passthrough = tuple(dict.fromkeys(cast(int, e.value) for e in plan.out_plan if e.kind == "input"))
        self._fallback = fallback

    def _replay(self, args: Sequence[object], *, clear_box: list[object] | None = None) -> object:
        if self._session.closed or len(args) != self._num_args:
            return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
        input_refs: list[object] = []
        input_handles: list[int] = []
        static_meta = self._output_meta
        if self._fn_handle is not None:
            if self._privateuse1:
                assert not isinstance(self._session, remote.RemoteSession)
                for guard in self._bound_inputs:
                    arg = args[guard.arg_idx]
                    if not isinstance(arg, torch.Tensor):
                        return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
                    if not (
                        arg is guard.tensor
                        and guard.data_ptr is not None
                        and arg.data_ptr() == guard.data_ptr
                        and arg.storage_offset() == 0
                    ):
                        if not (_is_vxpu_tensor(arg) and self._session.extract_handle(arg) == guard.handle):
                            return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
                    if static_meta is not None:
                        if guard.static_meta is not None:
                            exp_shape, exp_stride, exp_dtype = guard.static_meta
                            if arg.shape != exp_shape or arg.stride() != exp_stride or arg.dtype is not exp_dtype:
                                static_meta = None
                        elif arg.dtype is not guard.dtype:
                            static_meta = None
                for pos, idx in enumerate(self._tensor_arg_indices):
                    arg = args[idx]
                    if not (isinstance(arg, torch.Tensor) and _is_vxpu_tensor(arg)):
                        return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
                    if static_meta is not None:
                        exp_meta = self._input_meta[pos]
                        if exp_meta is not None:
                            if (tuple(arg.shape), tuple(arg.stride()), arg.dtype) != exp_meta:
                                static_meta = None
                        elif arg.dtype != self._input_dtypes[pos]:
                            static_meta = None
                    input_refs.append(arg)
                    input_handles.append(self._session.extract_handle(arg))
            else:
                for guard in self._bound_inputs:
                    arg = args[guard.arg_idx]
                    if arg is guard.tensor:
                        continue
                    if not (
                        isinstance(arg, remote.RemoteTensor)
                        and arg.session is self._session
                        and arg.handle == guard.handle
                    ):
                        return self._fallback(clear_box) if clear_box is not None else self._fallback(*args)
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
        saved_inputs = {idx: args[idx] for idx in self._passthrough}
        if clear_box is not None and not self._privateuse1:
            clear_box.clear()
        outputs: Sequence[object]
        if self._fn_handle is not None:
            if self._privateuse1:
                assert not isinstance(self._session, remote.RemoteSession)
                outputs = self._session.call_function(
                    self._fn_handle.handle, input_handles, output_meta=static_meta
                )
            else:
                assert isinstance(self._session, remote.RemoteSession)
                outputs = self._session.call_function(self._fn_handle.handle, input_handles)
        else:
            outputs = ()
        if clear_box is not None and self._privateuse1:
            clear_box.clear()
        del input_refs
        raw_out = [
            outputs[cast(int, e.value)]
            if e.kind == "result"
            else saved_inputs[cast(int, e.value)]
            if e.kind == "input"
            else e.value
            for e in self._out_plan
        ]
        flat = [_unwrap_remote_elem(v) for v in raw_out] if (self._aot and not self._privateuse1) else raw_out
        return pytree.tree_unflatten(flat, self._out_spec)

    def __call__(self, *args: object) -> object:
        return self._replay(args)

    def call_boxed(self, args: list[object]) -> object:
        return self._replay(args, clear_box=args)


def _resolve_inputs(
    example_inputs: Sequence[object],
    gm: torch.fx.GraphModule | None = None,
) -> tuple[_CompileSession | None, list[tuple[int, torch.Tensor]]]:
    remote_inputs: list[tuple[int, torch.Tensor]] = []
    vxpu_inputs: list[tuple[int, torch.Tensor]] = []
    session: remote.RemoteSession | None = None
    for idx, item in enumerate(example_inputs):
        if isinstance(item, remote.RemoteTensor):
            if vxpu_inputs:
                return None, []
            if session is None:
                session = item.session
            elif item.session is not session:
                return None, []
            remote_inputs.append((idx, item))
        elif _is_vxpu_tensor(item):
            if remote_inputs:
                return None, []
            assert isinstance(item, torch.Tensor)
            vxpu_inputs.append((idx, item))
        elif not isinstance(item, torch.SymInt):
            return None, []
    if vxpu_inputs:
        vxpu_session = _active_vxpu_session()
        return (None, []) if vxpu_session is None else (vxpu_session, vxpu_inputs)
    if remote_inputs:
        return (session, remote_inputs) if session is not None and not session.closed else (None, [])
    active_remote = remote.active_session()
    vxpu_session = _active_vxpu_session()
    if active_remote is not None and not active_remote.closed:
        if vxpu_session is not None and gm is not None and _graph_only_targets_vxpu(gm):
            return vxpu_session, []
        return active_remote, []
    return (vxpu_session, []) if vxpu_session is not None else (None, [])


def _resolve_aot_inputs(
    example_inputs: Sequence[object], *, expected_device_type: str = "meta"
) -> list[tuple[int, torch.Tensor]] | None:
    tensor_inputs: list[tuple[int, torch.Tensor]] = []
    for idx, item in enumerate(example_inputs):
        if isinstance(item, torch.Tensor):
            if not is_fake_tensor(item) or item.device.type != expected_device_type:
                return None
            tensor_inputs.append((idx, item))
        elif not isinstance(item, torch.SymInt):
            return None
    return tensor_inputs


class _ProvenanceInterpreter(torch.fx.Interpreter):
    """Executes an FX GraphModule while exposing each active FX node to _FXLowerer."""

    def __init__(self, module: torch.fx.GraphModule, lowerer: _FXLowerer) -> None:
        super().__init__(module, garbage_collect_values=False)
        self.extra_traceback = False
        self._lowerer = lowerer

    def call_function(
        self,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if target is _WHILE_LOOP_OP:
            return self._lowerer.lower_while_loop(args, kwargs)
        if isinstance(target, HigherOrderOperator):
            raise _LoweringAbort(f"unsupported higher-order op {target}")
        return super().call_function(target, args, kwargs)

    def run_node(self, n: torch.fx.Node) -> Any:
        if n.op not in ("call_function", "call_method", "call_module"):
            return super().run_node(n)
        prev_node = self._lowerer.current_node
        prev_submodules = self._lowerer.current_submodules
        self._lowerer.current_node = n
        self._lowerer.current_submodules = self.submodules
        try:
            return super().run_node(n)
        finally:
            self._lowerer.current_node = prev_node
            self._lowerer.current_submodules = prev_submodules


def _resolve_compile_mode(
    mode: str | None, options: Mapping[str, object] | None
) -> str:
    """Maps torch.compile mode/options to DefineFunctionRequest.compile_mode."""
    if mode == "reduce-overhead":
        return "reduce-overhead"
    if options is not None and bool(options.get("triton.cudagraphs", False)):
        return "reduce-overhead"
    return ""


def _partition_bound_inputs(
    session: _CompileSession,
    *,
    privateuse1: bool,
    placeholders: Sequence[torch.fx.Node],
    example_inputs: Sequence[object],
    tensor_inputs: Sequence[tuple[int, torch.Tensor]],
    mutated_input_slots: set[int],
    input_static_meta: Sequence[_StaticTensorMeta | None],
    input_dtypes: Sequence[torch.dtype],
    bind_placeholders: bool,
) -> tuple[list[int], list[int], list[_BoundInputGuard], list[int]]:
    """Splits placeholder inputs into dynamic and bound slots and builds the slot remap."""
    dynamic_slots: list[int] = []
    bound_slots: list[int] = []
    bound_inputs: list[_BoundInputGuard] = []
    ph_nodes: list[torch.fx.Node | None] = (
        list(placeholders) if len(placeholders) == len(example_inputs) else [None] * len(example_inputs)
    )
    if bind_placeholders:
        for slot_idx, (arg_idx, tensor) in enumerate(tensor_inputs):
            if slot_idx in mutated_input_slots or not _is_bindable_placeholder(ph_nodes[arg_idx], tensor):
                dynamic_slots.append(slot_idx)
                continue
            if privateuse1:
                assert not isinstance(session, remote.RemoteSession)
                if is_fake_tensor(tensor) or not _is_vxpu_tensor(tensor):
                    dynamic_slots.append(slot_idx)
                    continue
                handle = session.extract_handle(tensor)
                if handle == 0:
                    dynamic_slots.append(slot_idx)
                    continue
                data_ptr = tensor.data_ptr() if tensor.storage_offset() == 0 else None
                keepalive: object = tensor.untyped_storage()
            else:
                if (
                    not isinstance(tensor, remote.RemoteTensor)
                    or tensor.is_fake
                    or tensor.session is not session
                    or tensor.handle == 0
                ):
                    dynamic_slots.append(slot_idx)
                    continue
                handle = tensor.handle
                data_ptr = None
                keepalive = tensor.handle_ref
            bound_slots.append(slot_idx)
            bound_inputs.append(
                _BoundInputGuard(
                    arg_idx=arg_idx,
                    handle=handle,
                    tensor=tensor,
                    keepalive=keepalive,
                    data_ptr=data_ptr,
                    static_meta=input_static_meta[slot_idx],
                    dtype=input_dtypes[slot_idx],
                )
            )
    else:
        dynamic_slots = list(range(len(tensor_inputs)))

    input_slot_map = [0] * len(tensor_inputs)
    for new_idx, orig_idx in enumerate(dynamic_slots):
        input_slot_map[orig_idx] = new_idx
    num_dynamic = len(dynamic_slots)
    for offset, orig_idx in enumerate(bound_slots):
        input_slot_map[orig_idx] = num_dynamic + offset
    return dynamic_slots, bound_slots, bound_inputs, input_slot_map


def _lower_graph(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: _CompileSession,
    tensor_inputs: Sequence[tuple[int, torch.Tensor]],
    *,
    grad_enabled: bool,
    meta_as_remote: bool,
    allow_empty_ops: bool,
    fn_name: str,
    compile: bool = False,
    compile_mode: str = "",
) -> _LoweredPlan | None:
    privateuse1 = not isinstance(session, remote.RemoteSession)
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
    input_static_meta: list[_StaticTensorMeta | None] = [None] * len(tensor_inputs)
    input_dtypes: list[torch.dtype] = [torch.float32] * len(tensor_inputs)
    try:
        with torch.no_grad(), fake_mode:
            fake_inputs: list[object] = []
            for arg_idx, item in enumerate(example_inputs):
                if arg_idx in tensor_slot_by_arg:
                    assert isinstance(item, torch.Tensor)
                    meta_t = meta_values[arg_idx]
                    src = meta_t if isinstance(meta_t, torch.Tensor) else item
                    if privateuse1:
                        fake_t: torch.Tensor = torch.empty_strided(
                            tuple(src.shape), tuple(src.stride()), dtype=src.dtype, device="vxpu"
                        )
                        elem_meta = fake_t
                    else:
                        assert isinstance(session, remote.RemoteSession)
                        elem_meta = torch.empty_strided(
                            tuple(src.shape), tuple(src.stride()), dtype=src.dtype, device="meta"
                        )
                        fake_t = remote.RemoteTensor.from_fake(session, elem_meta)
                    slot_idx = tensor_slot_by_arg[arg_idx]
                    input_ref = _SlotRef("input", slot_idx)
                    lowerer.slot_refs[id(fake_t)] = input_ref
                    lowerer.slot_input_origins[input_ref] = frozenset((slot_idx,))
                    input_slot_meta[slot_idx] = _tensor_slot_meta(elem_meta)
                    if privateuse1:
                        input_static_meta[slot_idx] = _static_tensor_meta(elem_meta)
                        input_dtypes[slot_idx] = elem_meta.dtype
                    placeholder_arg_by_id[id(fake_t)] = arg_idx
                    fake_inputs.append(fake_t)
                else:
                    fake_inputs.append(item)
            with _LoweringDispatchMode(lowerer), _LoweringFunctionMode(lowerer):
                fake_out = _ProvenanceInterpreter(gm, lowerer).run(*fake_inputs)
    except (_LoweringAbort, RuntimeError, TypeError, ValueError):
        return None
    if not lowerer.ops and not allow_empty_ops:
        return None

    num_captures = len(lowerer.cap_refs)
    try:
        dynamic_slots, bound_slots, bound_inputs, input_slot_map = _partition_bound_inputs(
            session,
            privateuse1=privateuse1,
            placeholders=placeholders,
            example_inputs=example_inputs,
            tensor_inputs=tensor_inputs,
            mutated_input_slots=lowerer.mutated_input_slots,
            input_static_meta=input_static_meta,
            input_dtypes=input_dtypes,
            bind_placeholders=bool(lowerer.ops),
        )
        num_dynamic = len(dynamic_slots)

        flat_out, out_spec = pytree.tree_flatten(fake_out)
        output_slots: list[int] = []
        slot_to_out: dict[int, int] = {}
        out_plan: list[_OutSlot] = []
        output_meta_list: list[_StaticTensorMeta] = []
        outputs_static = privateuse1
        for leaf in flat_out:
            if leaf is None or isinstance(leaf, _STATIC_OUT_TYPES):
                out_plan.append(_OutSlot("static", leaf))
            elif (not privateuse1 and isinstance(leaf, remote.RemoteTensor)) or (privateuse1 and _is_vxpu_tensor(leaf)):
                assert isinstance(leaf, torch.Tensor)
                if privateuse1:
                    assert not isinstance(session, remote.RemoteSession)
                    if not session.supports_dtype(leaf.dtype):
                        return None
                if (arg_idx := placeholder_arg_by_id.get(id(leaf))) is not None:
                    out_plan.append(_OutSlot("input", arg_idx))
                elif (cap_real := lowerer.cap_fake_to_real.get(id(leaf))) is not None:
                    out_plan.append(_OutSlot("static", cap_real))
                elif isinstance(leaf, remote.RemoteTensor) and not leaf.is_fake:
                    if leaf.session is not session or (grad_enabled and leaf.requires_grad):
                        return None
                    out_plan.append(_OutSlot("static", leaf))
                elif privateuse1 and not is_fake_tensor(leaf):
                    if grad_enabled and leaf.requires_grad:
                        return None
                    out_plan.append(_OutSlot("static", leaf))
                elif (ref := lowerer.slot_refs.get(id(leaf))) is not None:
                    slot = _resolve_slot(ref, input_slot_map, num_captures)
                    if (out_idx := slot_to_out.get(slot)) is None:
                        slot_to_out[slot] = out_idx = len(output_slots)
                        output_slots.append(slot)
                        if outputs_static:
                            static_out = _static_tensor_meta(leaf)
                            if static_out is None:
                                outputs_static = False
                            else:
                                output_meta_list.append(static_out)
                    out_plan.append(_OutSlot("result", out_idx))
                else:
                    return None
            else:
                return None
        fn_handle: _HandleLike | None = None
        if lowerer.ops:
            fn_ops = _build_function_ops(lowerer.ops, session, input_slot_map, num_captures)
            slot_meta = [
                *(input_slot_meta[i] for i in dynamic_slots),
                *(input_slot_meta[i] for i in bound_slots),
                *lowerer.cap_slot_meta,
                *lowerer.op_slot_meta,
            ]
            bound_handles = [*(g.handle for g in bound_inputs), *(ref.handle for ref in lowerer.cap_refs)]
            fn_handle = session.define_function(
                name=str(getattr(gm, "_name", "") or fn_name),
                num_inputs=num_dynamic,
                bound_input_handles=bound_handles,
                ops=fn_ops,
                output_slots=output_slots,
                compile=compile,
                compile_mode=compile_mode,
                slot_meta=slot_meta if any(m.dtype for m in slot_meta) else (),
                provenance=lowerer.provenance.build(),
            )
    except (_LoweringAbort, grpc.RpcError, ValueError, RuntimeError, KeyError):
        return None
    return _LoweredPlan(
        fn_handle=fn_handle,
        tensor_arg_indices=tuple(tensor_inputs[i][0] for i in dynamic_slots),
        bound_inputs=tuple(bound_inputs),
        cap_refs=tuple(lowerer.cap_refs),
        out_spec=out_spec,
        out_plan=tuple(out_plan),
        input_meta=tuple(input_static_meta[i] for i in dynamic_slots),
        input_dtypes=tuple(input_dtypes[i] for i in dynamic_slots),
        output_meta=tuple(output_meta_list) if outputs_static else None,
    )


def _compile_aot_subgraph(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: _CompileSession,
    fn_name: str,
    *,
    compile: bool = False,
    compile_mode: str = "",
) -> Callable[..., Any]:
    fallback = _make_aot_fallback(gm, session)
    expected_dev = "vxpu" if not isinstance(session, remote.RemoteSession) else "meta"
    tensor_inputs = _resolve_aot_inputs(example_inputs, expected_device_type=expected_dev)
    if tensor_inputs is None:
        return fallback
    plan = _lower_graph(
        gm, example_inputs, session, tensor_inputs,
        grad_enabled=False, meta_as_remote=isinstance(session, remote.RemoteSession),
        allow_empty_ops=True, fn_name=fn_name, compile=compile, compile_mode=compile_mode,
    )
    if plan is None:
        return fallback
    return _box_callable(_CompiledFXGraph(session, plan, len(example_inputs), fallback, aot=True).call_boxed)


def _compile_aot(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    session: _CompileSession,
    *,
    compile: bool = False,
    compile_mode: str = "",
) -> Callable[..., Any]:
    def _fw(sub_gm: torch.fx.GraphModule, sub_in: Sequence[object]) -> Callable[..., Any]:
        return _compile_aot_subgraph(
            sub_gm, sub_in, session, "aot_forward", compile=compile, compile_mode=compile_mode
        )

    def _bw(sub_gm: torch.fx.GraphModule, sub_in: Sequence[object]) -> Callable[..., Any]:
        return _compile_aot_subgraph(
            sub_gm, sub_in, session, "aot_backward", compile=compile, compile_mode=compile_mode
        )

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
    compile_mode: str = "",
) -> Callable[..., Any]:
    session, tensor_inputs = _resolve_inputs(example_inputs, gm)
    if session is None:
        return gm.forward
    session.ensure_dynamo_callbacks()
    grad_enabled = torch.is_grad_enabled()
    if grad_enabled and any(t.requires_grad for _, t in tensor_inputs):
        return _compile_aot(gm, example_inputs, session, compile=compile, compile_mode=compile_mode)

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
        compile_mode=compile_mode,
    )
    if plan is None:
        return gm.forward
    return _CompiledFXGraph(session=session, plan=plan, num_args=len(example_inputs), fallback=gm.forward)


def make_backend(
    *,
    compile: bool = False,
) -> Callable[..., Callable[..., Any]]:
    """Returns a TorchDynamo backend that lowers FX graphs into TensorWorker.DefineFunction.

    When compile is True, the backend requests Inductor (CUDA/CPU) or OpenXLA
    (XLA/TPU) compilation on TensorWorker.
    """
    if (session := remote.active_session()) is not None and not session.closed:
        session.ensure_dynamo_callbacks()

    def _backend(
        gm: torch.fx.GraphModule,
        example_inputs: Sequence[object],
        *,
        mode: str | None = None,
        options: Mapping[str, object] | None = None,
    ) -> Callable[..., Any]:
        compile_mode = _resolve_compile_mode(mode, options) if compile else ""
        return _run_backend(gm, example_inputs, compile=compile, compile_mode=compile_mode)

    return _backend


def backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    mode: str | None = None,
    options: Mapping[str, object] | None = None,
) -> Callable[..., Any]:
    """Lowers a TorchDynamo FX GraphModule into TensorWorker.DefineFunction callables.

    When autograd is active and at least one remote input requires gradients,
    delegates to PyTorch AOTAutograd to compile both forward and backward
    subgraphs into TensorWorker functions. Unsupported ops, host transfers,
    and mixed-session or non-remote inputs fall back cleanly to eager execution.
    """
    del mode, options
    return _run_backend(gm, example_inputs, compile=False)


def compiled_backend(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[object],
    *,
    mode: str | None = None,
    options: Mapping[str, object] | None = None,
) -> Callable[..., Any]:
    """Lowers a TorchDynamo FX GraphModule and requests worker-side Inductor or OpenXLA compilation."""
    return _run_backend(
        gm,
        example_inputs,
        compile=True,
        compile_mode=_resolve_compile_mode(mode, options),
    )


def _graph_values(gm: torch.fx.GraphModule, example_inputs: Sequence[object]) -> Iterator[object]:
    yield example_inputs
    yield list(gm.parameters())
    yield list(gm.buffers())
    for node in gm.graph.nodes:
        if node.op == "get_attr" and isinstance(node.target, str):
            obj: object = gm
            for atom in node.target.split("."):
                obj = getattr(obj, atom, None)
            if isinstance(obj, torch.fx.GraphModule):
                yield from _graph_values(obj, ())
            else:
                yield obj
        yield node.meta.get("example_value")
        yield node.meta.get("val")


def _graph_only_targets_vxpu(gm: torch.fx.GraphModule) -> bool:
    saw_vxpu = False
    for value in _graph_values(gm, ()):
        for leaf in pytree.tree_leaves(value):
            if isinstance(leaf, remote.RemoteTensor):
                return False
            if isinstance(leaf, torch.Tensor) and leaf.device.type == "vxpu":
                saw_vxpu = True
    return saw_vxpu


def _classify_graph(
    gm: torch.fx.GraphModule, example_inputs: Sequence[object], session: remote.CompileShimSession
) -> Literal["remote", "local", "empty"]:
    """Classifies an FX graph as remote, local-tensor, or tensor-free."""
    saw_tensor = False
    check_device, remote_dev = not session.closed, session.device.type
    active_remote = remote.active_session()
    active_remote_dev = (
        active_remote.device.type if active_remote is not None and not active_remote.closed else ""
    )
    check_vxpu = _active_vxpu_session() is not None

    for value in _graph_values(gm, example_inputs):
        for leaf in pytree.tree_leaves(value):
            if isinstance(leaf, remote.RemoteTensor):
                return "remote"
            if isinstance(leaf, torch.Tensor):
                if (
                    (check_device and leaf.device.type == remote_dev)
                    or (active_remote_dev and leaf.device.type == active_remote_dev)
                    or (check_vxpu and leaf.device.type == "vxpu")
                ):
                    return "remote"
                saw_tensor = True
    return "local" if saw_tensor else "empty"


class _AutoRemoteBackend:
    """Routes remote FX graphs to compiled_backend and local CPU graphs to Inductor."""

    __name__ = "vxpu_remote_auto"

    def __init__(
        self, session: remote.CompileShimSession, dynamic: bool | None, name: str | None, use_aoti: bool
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
            return _run_backend(
                gm,
                example_inputs,
                compile=True,
                compile_mode=_resolve_compile_mode(mode, options),
            )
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
    session: remote.CompileShimSession,
    *,
    dynamic: bool | None = None,
    name: str | None = None,
    use_aoti: bool = False,
) -> Callable[..., Callable[..., Any]]:
    """Returns a backend that routes remote graphs to compiled_backend and local CPU graphs to Inductor."""
    if not session.closed:
        session.ensure_dynamo_callbacks()
    return _AutoRemoteBackend(session, dynamic, name, use_aoti)
