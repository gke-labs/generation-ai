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

"""Opt-in client-side chunk JIT for torch_vxpu eager op batches.

Analyses flushed op chunks, identifies surviving output handles from per-op and
batch-level free lists, and promotes repeated chunks into compiled TensorWorker
DefineFunction graphs executed via a single StreamCallFunction.
"""

from __future__ import annotations

import collections
import hashlib
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeGuard

import grpc

from vxpu import worker_pb2, worker_server

DEFAULT_BATCH_LIMIT: int = 16384
DEFAULT_MIN_OPS: int = 16
DEFAULT_CACHE_SIZE: int = 64

_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1

TaggedArg = tuple[object, ...]
QueuedOp = tuple[str, list[TaggedArg], list[tuple[str, TaggedArg]], list[int], list[int]]


class _Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...


class FunctionHandle(Protocol):
    """Represents a worker DefineFunction handle with explicit release."""

    handle: int

    def release(self) -> None: ...


DefineFunctionCallback = Callable[
    [str, int, Sequence[worker_pb2.FunctionOp], Sequence[int], str],
    FunctionHandle,
]
CallFunctionCallback = Callable[[int, Sequence[int], Sequence[int], Sequence[int]], None]
RunEagerCallback = Callable[[list[QueuedOp], list[int]], None]


@dataclass(frozen=True)
class _ReturnSpec:
    kind: Literal["void", "single_tensor", "tensor_list", "tuple_fixed"]
    num_returns: int
    tensor_indices: tuple[int, ...]


@dataclass
class _AnalyzedChunk:
    trace_key: bytes
    num_inputs: int
    input_handles: list[int]
    output_slots: list[int]
    output_handles: list[int]
    external_frees: list[int]
    op_unpacks: list[int]
    external_to_idx: dict[int, int]
    produced_to_slot: dict[int, int]


_op_return_cache: dict[str, _ReturnSpec | None] = {}


def _is_tagged_arg(val: object) -> TypeGuard[TaggedArg]:
    return isinstance(val, tuple)


def _is_object_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_object_sequence(val: object) -> TypeGuard[Sequence[object]]:
    return isinstance(val, Sequence)


def _inspect_return_spec(op_name: str) -> _ReturnSpec | None:
    """Inspects and caches how an ATen or vxpu op maps returns to output handles."""
    if op_name in _op_return_cache:
        return _op_return_cache[op_name]
    spec: _ReturnSpec | None = None
    try:
        op_fn = worker_server.resolve_op(op_name)
    except (ValueError, RuntimeError):
        op_fn = None
    schema: object = getattr(op_fn, "_schema", None) if op_fn is not None else None
    returns: object = getattr(schema, "returns", None) if schema is not None else None
    if _is_object_sequence(returns):
        n = len(returns)
        if n == 0:
            spec = _ReturnSpec("void", 0, ())
        elif n == 1:
            rt = str(getattr(returns[0], "type", ""))
            if rt in ("Tensor", "Tensor?"):
                spec = _ReturnSpec("single_tensor", 1, (0,))
            elif rt == "Tensor[]":
                spec = _ReturnSpec("tensor_list", 1, ())
        else:
            tensor_indices: list[int] = []
            valid = True
            for idx, ret in enumerate(returns):
                rt = str(getattr(ret, "type", ""))
                if rt == "Tensor":
                    tensor_indices.append(idx)
                elif "Tensor" in rt:
                    # Optional or list tensor returns inside a tuple have dynamic handle positions.
                    valid = False
                    break
            if valid:
                spec = _ReturnSpec("tuple_fixed", n, tuple(tensor_indices))
    _op_return_cache[op_name] = spec
    return spec


def _resolve_op_outputs(
    spec: _ReturnSpec,
    num_out_handles: int,
) -> tuple[int, int, tuple[int, ...]] | None:
    """Returns (unpack_outputs, produced_slot_count, tensor_slot_offsets) or None."""
    if spec.kind == "void":
        return (0, 1, ()) if num_out_handles == 0 else None
    if spec.kind == "single_tensor":
        if num_out_handles == 1:
            return (0, 1, (0,))
        return (0, 1, ()) if num_out_handles == 0 else None
    if spec.kind == "tensor_list":
        if num_out_handles >= 1:
            return (num_out_handles, num_out_handles, tuple(range(num_out_handles)))
        return (0, 1, ())
    if num_out_handles != len(spec.tensor_indices):
        return None
    return (spec.num_returns, spec.num_returns, spec.tensor_indices)


def _hash_and_map_arg(
    item: TaggedArg,
    hasher: _Hasher,
    freed_so_far: set[int],
    produced_to_slot: dict[int, int],
    external_to_idx: dict[int, int],
    input_handles: list[int],
) -> bool:
    """Hashes one normalized TaggedArg and assigns external tensor input slots."""
    if len(item) < 2:
        return False
    tag = item[0]
    if not isinstance(tag, int) or isinstance(tag, bool):
        return False
    if tag == 0:
        hasher.update(b"\x00")
        return True
    if tag == 1:
        hasher.update(b"\x01\x01" if item[1] else b"\x01\x00")
        return True
    if tag == 2:
        val = item[1]
        if not isinstance(val, int) or isinstance(val, bool) or val < _INT64_MIN or val > _INT64_MAX:
            return False
        hasher.update(struct.pack("!Bq", 2, val))
        return True
    if tag == 3:
        val = item[1]
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return False
        hasher.update(struct.pack("!Bd", 3, float(val)))
        return True
    if tag in (4, 5, 6, 7, 8):
        val = item[1]
        if not isinstance(val, str):
            return False
        encoded = val.encode("utf-8")
        hasher.update(struct.pack("!BI", tag, len(encoded)))
        hasher.update(encoded)
        return True
    if tag == 9:
        handle = item[1]
        if not isinstance(handle, int) or isinstance(handle, bool) or handle in freed_so_far:
            return False
        internal_slot = produced_to_slot.get(handle)
        if internal_slot is not None:
            hasher.update(struct.pack("!BI", 9, internal_slot))
            return True
        ext_idx = external_to_idx.get(handle)
        if ext_idx is None:
            ext_idx = len(input_handles)
            external_to_idx[handle] = ext_idx
            input_handles.append(handle)
        hasher.update(struct.pack("!BI", 11, ext_idx))
        return True
    if tag == 10 and len(item) >= 3:
        raw_items = item[2]
        if not _is_object_list(raw_items):
            return False
        hasher.update(struct.pack("!BBI", 10, 1 if item[1] else 0, len(raw_items)))
        for sub in raw_items:
            if not _is_tagged_arg(sub) or not _hash_and_map_arg(
                sub, hasher, freed_so_far, produced_to_slot, external_to_idx, input_handles
            ):
                return False
        return True
    return False


def _encode_function_arg(
    item: TaggedArg,
    num_inputs: int,
    external_to_idx: dict[int, int],
    produced_to_slot: dict[int, int],
) -> worker_pb2.OpArg:
    """Encodes a validated TaggedArg into a DefineFunction OpArg with value_slot refs."""
    tag = item[0]
    assert isinstance(tag, int)
    if tag == 0:
        return worker_pb2.OpArg(none_val=True)
    if tag == 1:
        return worker_pb2.OpArg(bool_val=bool(item[1]))
    if tag == 2:
        assert isinstance(item[1], int)
        return worker_pb2.OpArg(int_val=item[1])
    if tag == 3:
        assert isinstance(item[1], (int, float))
        return worker_pb2.OpArg(float_val=float(item[1]))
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
        handle = item[1]
        assert isinstance(handle, int)
        internal_slot = produced_to_slot.get(handle)
        slot = num_inputs + internal_slot if internal_slot is not None else external_to_idx[handle]
        return worker_pb2.OpArg(value_slot=slot)
    if tag == 10:
        raw_items = item[2]
        assert _is_object_list(raw_items)
        seq_items: list[worker_pb2.OpArg] = []
        for sub in raw_items:
            assert _is_tagged_arg(sub)
            seq_items.append(_encode_function_arg(sub, num_inputs, external_to_idx, produced_to_slot))
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(is_tuple=bool(item[1]), items=seq_items)
        )
    raise ValueError(f"unsupported tagged arg tag: {tag}")


def analyze_chunk(
    py_ops: Sequence[QueuedOp],
    batch_frees: Sequence[int],
) -> _AnalyzedChunk | None:
    """Normalizes a flushed op batch and computes its structural trace key.

    Returns None when any op has an unsupported schema, invalid arg tag, or
    incompatible handle lifetime.
    """
    all_frees: set[int] = set(batch_frees)
    for _, _, _, op_frees, _ in py_ops:
        if op_frees:
            all_frees.update(op_frees)

    external_to_idx: dict[int, int] = {}
    input_handles: list[int] = []
    produced_to_slot: dict[int, int] = {}
    freed_so_far: set[int] = set()
    external_frees_map: dict[int, None] = {}
    surviving_internal_slots: list[int] = []
    surviving_output_handles: list[int] = []
    op_unpacks: list[int] = []
    next_internal_slot = 0
    hasher = hashlib.blake2b(digest_size=24)

    for op_name, raw_args, raw_kwargs, op_frees, output_handles in py_ops:
        for h in op_frees:
            freed_so_far.add(h)
            if h not in produced_to_slot:
                external_frees_map[h] = None

        spec = _inspect_return_spec(op_name)
        if spec is None:
            return None
        resolved = _resolve_op_outputs(spec, len(output_handles))
        if resolved is None:
            return None
        unpack_outputs, produced_count, tensor_offsets = resolved

        op_bytes = op_name.encode("utf-8")
        hasher.update(
            struct.pack("!BIIII", 0xF0, len(op_bytes), unpack_outputs, len(raw_args), len(raw_kwargs))
        )
        hasher.update(op_bytes)

        for arg in raw_args:
            if not _hash_and_map_arg(
                arg, hasher, freed_so_far, produced_to_slot, external_to_idx, input_handles
            ):
                return None
        for kw_name, kw_val in raw_kwargs:
            kw_bytes = kw_name.encode("utf-8")
            hasher.update(struct.pack("!BI", 0xF1, len(kw_bytes)))
            hasher.update(kw_bytes)
            if not _hash_and_map_arg(
                kw_val, hasher, freed_so_far, produced_to_slot, external_to_idx, input_handles
            ):
                return None

        for out_h, offset in zip(output_handles, tensor_offsets):
            if (
                out_h <= 0
                or out_h in external_to_idx
                or out_h in produced_to_slot
                or out_h in freed_so_far
            ):
                return None
            slot = next_internal_slot + offset
            produced_to_slot[out_h] = slot
            if out_h not in all_frees:
                surviving_internal_slots.append(slot)
                surviving_output_handles.append(out_h)

        next_internal_slot += produced_count
        op_unpacks.append(unpack_outputs)

    for h in batch_frees:
        if h not in produced_to_slot:
            external_frees_map[h] = None

    num_inputs = len(input_handles)
    output_slots = [num_inputs + slot for slot in surviving_internal_slots]
    hasher.update(struct.pack("!BIII", 0xFF, num_inputs, len(py_ops), len(output_slots)))
    for slot in output_slots:
        hasher.update(struct.pack("!I", slot))

    return _AnalyzedChunk(
        trace_key=hasher.digest(),
        num_inputs=num_inputs,
        input_handles=input_handles,
        output_slots=output_slots,
        output_handles=surviving_output_handles,
        external_frees=list(external_frees_map),
        op_unpacks=op_unpacks,
        external_to_idx=external_to_idx,
        produced_to_slot=produced_to_slot,
    )


def build_function_ops(
    py_ops: Sequence[QueuedOp],
    analyzed: _AnalyzedChunk,
) -> list[worker_pb2.FunctionOp]:
    """Builds DefineFunction FunctionOp messages from an analyzed chunk."""
    num_inputs = analyzed.num_inputs
    ext_map = analyzed.external_to_idx
    prod_map = analyzed.produced_to_slot
    return [
        worker_pb2.FunctionOp(
            op=op_name,
            args=[_encode_function_arg(a, num_inputs, ext_map, prod_map) for a in raw_args],
            kwargs=[
                worker_pb2.NamedOpArg(
                    name=k,
                    value=_encode_function_arg(v, num_inputs, ext_map, prod_map),
                )
                for k, v in raw_kwargs
            ],
            unpack_outputs=unpack_outputs,
        )
        for (op_name, raw_args, raw_kwargs, _, _), unpack_outputs in zip(
            py_ops, analyzed.op_unpacks, strict=True
        )
    ]


def _remember_bounded(table: collections.OrderedDict[bytes, None], key: bytes, limit: int) -> None:
    table[key] = None
    table.move_to_end(key)
    while len(table) > limit:
        table.popitem(last=False)


class ChunkJit:
    """Promotes repeated eager op chunks to compiled DefineFunction calls."""

    def __init__(
        self,
        *,
        define_fn: DefineFunctionCallback,
        call_fn: CallFunctionCallback,
        run_eager_fn: RunEagerCallback,
        non_fallback_errors: tuple[type[BaseException], ...] = (),
        enabled: bool = True,
        min_ops: int = DEFAULT_MIN_OPS,
        cache_size: int = DEFAULT_CACHE_SIZE,
        compile_mode: str = "",
    ) -> None:
        if min_ops <= 0:
            raise ValueError(f"chunk_jit min_ops must be positive, got {min_ops}")
        if cache_size <= 0:
            raise ValueError(f"chunk_jit cache_size must be positive, got {cache_size}")
        self._define_fn = define_fn
        self._call_fn = call_fn
        self._run_eager_fn = run_eager_fn
        self._non_fallback_errors = non_fallback_errors
        self._enabled = enabled
        self._min_ops = min_ops
        self._cache_size = cache_size
        self._compile_mode = compile_mode
        self._cache: collections.OrderedDict[bytes, FunctionHandle] = collections.OrderedDict()
        self._seen: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self._failed: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self._compiles = 0
        self._hits = 0
        self._ops_elided = 0
        self._fallbacks = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(
        self,
        *,
        enabled: bool | None = None,
        min_ops: int | None = None,
        cache_size: int | None = None,
    ) -> None:
        """Updates runtime chunk-JIT thresholds and evicts excess cache entries."""
        if min_ops is not None:
            if min_ops <= 0:
                raise ValueError(f"chunk_jit min_ops must be positive, got {min_ops}")
            self._min_ops = min_ops
        if cache_size is not None:
            if cache_size <= 0:
                raise ValueError(f"chunk_jit cache_size must be positive, got {cache_size}")
            self._cache_size = cache_size
            self._evict_overflow()
        if enabled is not None:
            self._enabled = enabled

    def stats(self) -> dict[str, int]:
        """Returns chunk-JIT compile, hit, elided-op, and fallback counters."""
        return {
            "chunk_jit_compiles": self._compiles,
            "chunk_jit_hits": self._hits,
            "chunk_jit_ops_elided": self._ops_elided,
            "chunk_jit_fallbacks": self._fallbacks,
        }

    def reset_stats(self) -> None:
        """Resets chunk-JIT counters without clearing cached functions."""
        self._compiles = 0
        self._hits = 0
        self._ops_elided = 0
        self._fallbacks = 0

    def clear(self) -> None:
        """Releases all cached worker function handles and resets observation tables."""
        while self._cache:
            _, fn_handle = self._cache.popitem(last=False)
            fn_handle.release()
        self._seen.clear()
        self._failed.clear()

    def _evict_overflow(self) -> None:
        while len(self._cache) > self._cache_size:
            _, evicted = self._cache.popitem(last=False)
            evicted.release()

    def flush(self, py_ops: list[QueuedOp], py_frees: list[int]) -> None:
        """Executes a flushed op chunk via cached DefineFunction or eager fallback."""
        num_ops = len(py_ops)
        if not self._enabled or num_ops < self._min_ops:
            self._run_eager_fn(py_ops, py_frees)
            return

        analyzed = analyze_chunk(py_ops, py_frees)
        if analyzed is None:
            self._fallbacks += 1
            self._run_eager_fn(py_ops, py_frees)
            return

        key = analyzed.trace_key
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self._call_fn(
                cached.handle,
                analyzed.input_handles,
                analyzed.output_handles,
                analyzed.external_frees,
            )
            py_frees.clear()
            self._hits += 1
            self._ops_elided += num_ops
            return

        if key in self._failed:
            self._failed.move_to_end(key)
            self._run_eager_fn(py_ops, py_frees)
            return

        if key not in self._seen:
            _remember_bounded(self._seen, key, max(self._cache_size * 16, 1024))
            self._run_eager_fn(py_ops, py_frees)
            return

        # Second observation: compile once via DefineFunction and run one StreamCallFunction.
        fn_ops = build_function_ops(py_ops, analyzed)
        name = f"chunk_jit_{key[:6].hex()}_{num_ops}ops"
        try:
            fn_handle = self._define_fn(
                name,
                analyzed.num_inputs,
                fn_ops,
                analyzed.output_slots,
                self._compile_mode,
            )
        except self._non_fallback_errors:
            raise
        except (grpc.RpcError, ValueError, RuntimeError):
            self._seen.pop(key, None)
            _remember_bounded(self._failed, key, max(self._cache_size * 4, 256))
            self._fallbacks += 1
            self._run_eager_fn(py_ops, py_frees)
            return

        self._seen.pop(key, None)
        self._cache[key] = fn_handle
        self._cache.move_to_end(key)
        self._evict_overflow()
        self._compiles += 1

        self._call_fn(
            fn_handle.handle,
            analyzed.input_handles,
            analyzed.output_handles,
            analyzed.external_frees,
        )
        py_frees.clear()
        self._ops_elided += num_ops
