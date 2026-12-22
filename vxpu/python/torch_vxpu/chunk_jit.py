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

Analyses flushed op chunks, eliminates dead intermediates from per-op and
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
    [str, int, Sequence[worker_pb2.FunctionOp], Sequence[int]], FunctionHandle
]
CallFunctionCallback = Callable[[int, Sequence[int], Sequence[int], Sequence[int]], None]
RunEagerCallback = Callable[[list[QueuedOp], list[int]], None]


def empty_stats() -> dict[str, int]:
    """Returns a zeroed chunk-JIT counter dictionary."""
    return {
        "chunk_jit_compiles": 0,
        "chunk_jit_hits": 0,
        "chunk_jit_ops_elided": 0,
        "chunk_jit_fallbacks": 0,
    }


def validate_options(
    *, batch_limit: int | None = None, min_ops: int | None = None, cache_size: int | None = None
) -> None:
    """Validates optional chunk-JIT integer limits are strictly positive."""
    for name, val in (("batch_limit", batch_limit), ("min_ops", min_ops), ("cache_size", cache_size)):
        if val is not None and val <= 0:
            raise ValueError(f"chunk_jit {name} must be positive, got {val}")


@dataclass(frozen=True)
class _ReturnSpec:
    kind: Literal["single", "list", "fixed"]
    num_returns: int
    tensor_indices: tuple[int, ...]


@dataclass
class _AnalyzedChunk:
    hasher: _Hasher
    trace_key: bytes
    freed_so_far: set[int]
    produced_to_slot: dict[int, int]
    external_to_idx: dict[int, int]
    input_handles: list[int]
    external_frees: dict[int, None]
    output_slots: list[int]
    output_handles: list[int]
    op_unpacks: list[int]


_op_return_cache: dict[str, _ReturnSpec | None] = {}
_SCALAR_BUILDERS: dict[int, Callable[[object], worker_pb2.OpArg]] = {
    0: lambda _: worker_pb2.OpArg(none_val=True),
    1: lambda v: worker_pb2.OpArg(bool_val=bool(v)),
    2: lambda v: worker_pb2.OpArg(int_val=int(v) if isinstance(v, int) else 0),
    3: lambda v: worker_pb2.OpArg(float_val=float(v) if isinstance(v, (int, float)) else 0.0),
    4: lambda v: worker_pb2.OpArg(string_val=str(v)),
    5: lambda v: worker_pb2.OpArg(dtype_val=str(v)),
    6: lambda v: worker_pb2.OpArg(device_val=str(v)),
    7: lambda v: worker_pb2.OpArg(memory_format_val=str(v)),
    8: lambda v: worker_pb2.OpArg(layout_val=str(v)),
}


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
            spec = _ReturnSpec("fixed", 0, ())
        elif n == 1:
            rt = str(getattr(returns[0], "type", ""))
            if rt in ("Tensor", "Tensor?"):
                spec = _ReturnSpec("single", 1, (0,))
            elif rt == "Tensor[]":
                spec = _ReturnSpec("list", 1, ())
        else:
            tensor_indices: list[int] = []
            for idx, ret in enumerate(returns):
                rt = str(getattr(ret, "type", ""))
                if rt == "Tensor":
                    tensor_indices.append(idx)
                elif "Tensor" in rt:
                    # Optional or list tensor returns inside a tuple have dynamic handle positions.
                    break
            else:
                spec = _ReturnSpec("fixed", n, tuple(tensor_indices))
    _op_return_cache[op_name] = spec
    return spec


def _resolve_op_outputs(
    spec: _ReturnSpec, num_out_handles: int
) -> tuple[int, int, tuple[int, ...]] | None:
    """Returns (unpack_outputs, produced_slot_count, tensor_slot_offsets) or None."""
    if spec.kind == "single":
        return (0, 1, (0,) if num_out_handles == 1 else ()) if num_out_handles <= 1 else None
    if spec.kind == "list":
        return (
            (num_out_handles, num_out_handles, tuple(range(num_out_handles)))
            if num_out_handles >= 1
            else (0, 1, ())
        )
    if num_out_handles != len(spec.tensor_indices):
        return None
    return (spec.num_returns, max(spec.num_returns, 1), spec.tensor_indices)


def _hash_tensor_ref(handle: object, chunk: _AnalyzedChunk) -> bool:
    if not isinstance(handle, int) or isinstance(handle, bool) or handle in chunk.freed_so_far:
        return False
    internal_slot = chunk.produced_to_slot.get(handle)
    if internal_slot is not None:
        chunk.hasher.update(struct.pack("!BI", 9, internal_slot))
        return True
    ext_idx = chunk.external_to_idx.get(handle)
    if ext_idx is None:
        ext_idx = len(chunk.input_handles)
        chunk.external_to_idx[handle] = ext_idx
        chunk.input_handles.append(handle)
    chunk.hasher.update(struct.pack("!BI", 11, ext_idx))
    return True


def _hash_arg(item: TaggedArg, chunk: _AnalyzedChunk) -> bool:
    """Hashes one normalized TaggedArg and records external tensor handle slots."""
    if len(item) < 2 or not isinstance(item[0], int) or isinstance(item[0], bool):
        return False
    tag, val = item[0], item[1]
    if tag == 0:
        chunk.hasher.update(b"\x00")
        return True
    if tag == 1:
        chunk.hasher.update(b"\x01\x01" if val else b"\x01\x00")
        return True
    if tag == 2:
        if not isinstance(val, int) or isinstance(val, bool) or not (_INT64_MIN <= val <= _INT64_MAX):
            return False
        chunk.hasher.update(struct.pack("!Bq", 2, val))
        return True
    if tag == 3:
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return False
        chunk.hasher.update(struct.pack("!Bd", 3, float(val)))
        return True
    if 4 <= tag <= 8:
        if not isinstance(val, str):
            return False
        encoded = val.encode("utf-8")
        chunk.hasher.update(struct.pack("!BI", tag, len(encoded)))
        chunk.hasher.update(encoded)
        return True
    if tag == 9:
        return _hash_tensor_ref(val, chunk)
    if tag == 10 and len(item) >= 3 and _is_object_list(item[2]):
        raw_items = item[2]
        chunk.hasher.update(struct.pack("!BBI", 10, 1 if val else 0, len(raw_items)))
        return all(_is_tagged_arg(sub) and _hash_arg(sub, chunk) for sub in raw_items)
    return False


def _encode_arg(item: TaggedArg, num_inputs: int, chunk: _AnalyzedChunk) -> worker_pb2.OpArg:
    """Encodes a validated TaggedArg into a DefineFunction OpArg with value_slot refs."""
    tag = item[0]
    assert isinstance(tag, int)
    builder = _SCALAR_BUILDERS.get(tag)
    if builder is not None:
        return builder(item[1])
    if tag == 9:
        handle = item[1]
        assert isinstance(handle, int)
        internal_slot = chunk.produced_to_slot.get(handle)
        slot = num_inputs + internal_slot if internal_slot is not None else chunk.external_to_idx[handle]
        return worker_pb2.OpArg(value_slot=slot)
    if tag == 10:
        raw_items = item[2]
        assert _is_object_list(raw_items)
        seq_items = [_encode_arg(sub, num_inputs, chunk) for sub in raw_items if _is_tagged_arg(sub)]
        assert len(seq_items) == len(raw_items)
        return worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(is_tuple=bool(item[1]), items=seq_items)
        )
    raise ValueError(f"unsupported tagged arg tag: {tag}")


def _analyze_op(op: QueuedOp, all_frees: set[int], chunk: _AnalyzedChunk, next_slot: int) -> int | None:
    """Validates, hashes, and binds output slots for one op; returns the next internal slot."""
    op_name, raw_args, raw_kwargs, op_frees, output_handles = op
    for h in op_frees:
        chunk.freed_so_far.add(h)
        if h not in chunk.produced_to_slot:
            chunk.external_frees[h] = None
    spec = _inspect_return_spec(op_name)
    resolved = _resolve_op_outputs(spec, len(output_handles)) if spec is not None else None
    if resolved is None:
        return None
    unpack_outputs, produced_count, tensor_offsets = resolved

    op_bytes = op_name.encode("utf-8")
    chunk.hasher.update(
        struct.pack("!BIIII", 0xF0, len(op_bytes), unpack_outputs, len(raw_args), len(raw_kwargs))
    )
    chunk.hasher.update(op_bytes)
    if not all(_hash_arg(arg, chunk) for arg in raw_args):
        return None
    for kw_name, kw_val in raw_kwargs:
        kw_bytes = kw_name.encode("utf-8")
        chunk.hasher.update(struct.pack("!BI", 0xF1, len(kw_bytes)))
        chunk.hasher.update(kw_bytes)
        if not _hash_arg(kw_val, chunk):
            return None

    for out_h, offset in zip(output_handles, tensor_offsets, strict=True):
        if (
            out_h <= 0
            or out_h in chunk.external_to_idx
            or out_h in chunk.produced_to_slot
            or out_h in chunk.freed_so_far
        ):
            return None
        slot = next_slot + offset
        chunk.produced_to_slot[out_h] = slot
        if out_h not in all_frees:
            chunk.output_slots.append(slot)
            chunk.output_handles.append(out_h)
    chunk.op_unpacks.append(unpack_outputs)
    return next_slot + produced_count


def analyze_chunk(py_ops: Sequence[QueuedOp], batch_frees: Sequence[int]) -> _AnalyzedChunk | None:
    """Normalizes a flushed op batch and computes its structural trace key."""
    all_frees: set[int] = set(batch_frees)
    for _, _, _, op_frees, _ in py_ops:
        if op_frees:
            all_frees.update(op_frees)

    hasher = hashlib.blake2b(digest_size=24)
    chunk = _AnalyzedChunk(hasher, b"", set(), {}, {}, [], {}, [], [], [])
    next_slot = 0
    for op in py_ops:
        next_slot_opt = _analyze_op(op, all_frees, chunk, next_slot)
        if next_slot_opt is None:
            return None
        next_slot = next_slot_opt
    for h in batch_frees:
        if h not in chunk.produced_to_slot:
            chunk.external_frees[h] = None

    num_inputs = len(chunk.input_handles)
    chunk.output_slots = [num_inputs + slot for slot in chunk.output_slots]
    hasher.update(struct.pack("!BIII", 0xFF, num_inputs, len(py_ops), len(chunk.output_slots)))
    for slot in chunk.output_slots:
        hasher.update(struct.pack("!I", slot))
    chunk.trace_key = hasher.digest()
    return chunk


def build_function_ops(
    py_ops: Sequence[QueuedOp], chunk: _AnalyzedChunk
) -> list[worker_pb2.FunctionOp]:
    """Builds DefineFunction FunctionOp messages from an analyzed chunk."""
    num_inputs = len(chunk.input_handles)
    return [
        worker_pb2.FunctionOp(
            op=op_name,
            args=[_encode_arg(a, num_inputs, chunk) for a in raw_args],
            kwargs=[
                worker_pb2.NamedOpArg(name=k, value=_encode_arg(v, num_inputs, chunk))
                for k, v in raw_kwargs
            ],
            unpack_outputs=unpack_outputs,
        )
        for (op_name, raw_args, raw_kwargs, _, _), unpack_outputs in zip(
            py_ops, chunk.op_unpacks, strict=True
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
    ) -> None:
        validate_options(min_ops=min_ops, cache_size=cache_size)
        self._define_fn = define_fn
        self._call_fn = call_fn
        self._run_eager_fn = run_eager_fn
        self._non_fallback_errors = non_fallback_errors
        self._enabled = enabled
        self._min_ops = min_ops
        self._cache_size = cache_size
        self._cache: collections.OrderedDict[bytes, FunctionHandle] = collections.OrderedDict()
        self._seen: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self._failed: collections.OrderedDict[bytes, None] = collections.OrderedDict()
        self._stats = empty_stats()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(
        self, *, enabled: bool | None = None, min_ops: int | None = None, cache_size: int | None = None
    ) -> None:
        """Updates runtime chunk-JIT thresholds and evicts excess cache entries."""
        validate_options(min_ops=min_ops, cache_size=cache_size)
        if min_ops is not None:
            self._min_ops = min_ops
        if cache_size is not None:
            self._cache_size = cache_size
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)[1].release()
        if enabled is not None:
            self._enabled = enabled

    def stats(self) -> dict[str, int]:
        """Returns chunk-JIT compile, hit, elided-op, and fallback counters."""
        return dict(self._stats)

    def reset_stats(self) -> None:
        """Resets chunk-JIT counters without clearing cached functions."""
        self._stats = empty_stats()

    def clear(self) -> None:
        """Releases all cached worker function handles and resets observation tables."""
        while self._cache:
            self._cache.popitem(last=False)[1].release()
        self._seen.clear()
        self._failed.clear()

    def _compile_and_cache(
        self, key: bytes, py_ops: list[QueuedOp], chunk: _AnalyzedChunk
    ) -> FunctionHandle | None:
        fn_ops = build_function_ops(py_ops, chunk)
        name = f"chunk_jit_{key[:6].hex()}_{len(py_ops)}ops"
        try:
            fn_handle = self._define_fn(name, len(chunk.input_handles), fn_ops, chunk.output_slots)
        except self._non_fallback_errors:
            raise
        except (grpc.RpcError, ValueError, RuntimeError):
            self._seen.pop(key, None)
            _remember_bounded(self._failed, key, max(self._cache_size * 4, 256))
            self._stats["chunk_jit_fallbacks"] += 1
            return None
        self._seen.pop(key, None)
        self._cache[key] = fn_handle
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)[1].release()
        self._stats["chunk_jit_compiles"] += 1
        return fn_handle

    def _invoke(
        self, fn_handle: FunctionHandle, chunk: _AnalyzedChunk, py_frees: list[int], num_ops: int, *, is_hit: bool
    ) -> None:
        self._call_fn(
            fn_handle.handle, chunk.input_handles, chunk.output_handles, list(chunk.external_frees)
        )
        py_frees.clear()
        if is_hit:
            self._stats["chunk_jit_hits"] += 1
        self._stats["chunk_jit_ops_elided"] += num_ops

    def flush(self, py_ops: list[QueuedOp], py_frees: list[int]) -> None:
        """Executes a flushed op chunk via cached DefineFunction or eager fallback."""
        num_ops = len(py_ops)
        if not self._enabled or num_ops < self._min_ops:
            self._run_eager_fn(py_ops, py_frees)
            return
        chunk = analyze_chunk(py_ops, py_frees)
        if chunk is None:
            self._stats["chunk_jit_fallbacks"] += 1
            self._run_eager_fn(py_ops, py_frees)
            return
        key = chunk.trace_key
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self._invoke(cached, chunk, py_frees, num_ops, is_hit=True)
            return
        if key in self._failed:
            self._failed.move_to_end(key)
            self._run_eager_fn(py_ops, py_frees)
            return
        if key not in self._seen:
            _remember_bounded(self._seen, key, max(self._cache_size * 16, 1024))
            self._run_eager_fn(py_ops, py_frees)
            return
        fn_handle = self._compile_and_cache(key, py_ops, chunk)
        if fn_handle is None:
            self._run_eager_fn(py_ops, py_frees)
            return
        self._invoke(fn_handle, chunk, py_frees, num_ops, is_hit=False)
