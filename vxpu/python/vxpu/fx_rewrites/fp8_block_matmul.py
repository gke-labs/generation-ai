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

"""FX graph rewrite pass fusing pure-ATen block-FP8 dequant+matmul subgraphs.

Matches both pure-ATen block-scaled FP8 dequantization forms (functional
reshape+mul and in-place view mul_) and rewrites three matmul consumers
(dense linear, indexed/batched MoE matvec, and grouped MoE matmul) into
``vxpu_exec::`` custom ops backed by native FP8 Triton kernels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import sys
from typing import Any, Literal, Protocol, cast

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.node import Argument as FxArgument
from torch.fx.passes.shape_prop import ShapeProp

from . import fp8_triton_kernels

BLOCK_SIZE = fp8_triton_kernels.BLOCK_SIZE
SLOT_META_KEY = "vxpu_slot_meta"

_COMPUTE_DTYPES: frozenset[torch.dtype] = frozenset((torch.bfloat16, torch.float16))
_SCALE_DTYPES: frozenset[torch.dtype] = frozenset((torch.float32, torch.bfloat16, torch.float16))
_INDEX_DTYPES: frozenset[torch.dtype] = frozenset((torch.int32, torch.int64))

_ATEN: Any = torch.ops.aten
_EXEC: Any = torch.ops.vxpu_exec

_CAST_OPS: frozenset[object] = frozenset((
    _ATEN._to_copy.default,
    _ATEN.to.dtype,
    _ATEN.to.dtype_layout,
))
_VIEW_OPS: frozenset[object] = frozenset((
    _ATEN.view.default,
    _ATEN.reshape.default,
    _ATEN._unsafe_view.default,
))
_CLONE_OPS: frozenset[object] = frozenset((
    _ATEN.clone.default,
    _ATEN.contiguous.default,
))
_SQUEEZE_OPS: frozenset[object] = frozenset((
    _ATEN.squeeze.dim,
    _ATEN.squeeze.dims,
))


class SlotMetaLike(Protocol):
    """Minimal structural protocol matching worker_server._SlotMeta."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> torch.dtype: ...


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Static shape and dtype metadata for an FX node."""

    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class _DequantMatch:
    w_fp8: torch.fx.Node
    scale_inv: torch.fx.Node
    w_shape: tuple[int, ...]
    compute_dtype: torch.dtype
    read_sites: tuple[torch.fx.Node, ...]
    erase_nodes: tuple[torch.fx.Node, ...] = ()
    expected_n: int = 0
    expected_k: int = 0


def _as_node(value: object) -> torch.fx.Node | None:
    return value if isinstance(value, torch.fx.Node) else None


def _as_int_tuple(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, (list, tuple)):
        return None
    out: list[int] = []
    for item in cast(Sequence[object], value):
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(item)
    return tuple(out)


def _resolve_reshape(
    in_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> tuple[int, ...] | None:
    """Resolves a view/reshape target shape (including a single -1) against in_shape."""
    total = 1
    for d in in_shape:
        if d < 0:
            return None
        total *= d

    neg_idx = -1
    known_prod = 1
    for idx, d in enumerate(target_shape):
        if d == -1:
            if neg_idx != -1:
                return None
            neg_idx = idx
        elif d < 0:
            return None
        else:
            known_prod *= d

    if neg_idx == -1:
        return target_shape if known_prod == total else None
    if known_prod == 0 or total % known_prod != 0:
        return None
    resolved = list(target_shape)
    resolved[neg_idx] = total // known_prod
    return tuple(resolved)


def _resolve_expand(
    in_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> tuple[int, ...] | None:
    """Resolves an expand target shape (with -1 meaning unchanged) against in_shape."""
    if len(target_shape) < len(in_shape):
        return None
    pad = len(target_shape) - len(in_shape)
    padded = (1,) * pad + in_shape
    resolved: list[int] = []
    for src, dst in zip(padded, target_shape, strict=True):
        if dst == -1:
            resolved.append(src)
        elif dst < 0:
            return None
        elif src == dst or src == 1:
            resolved.append(dst)
        else:
            return None
    return tuple(resolved)


def _extract_spec_from_node_meta(node: torch.fx.Node) -> TensorSpec | None:
    raw_slot: object = node.meta.get(SLOT_META_KEY)
    if isinstance(raw_slot, tuple):
        raw_items = cast(tuple[object, ...], raw_slot)
        if len(raw_items) == 2:
            shape = _as_int_tuple(raw_items[0])
            dtype = raw_items[1]
            if shape is not None and isinstance(dtype, torch.dtype):
                return TensorSpec(shape=shape, dtype=dtype)

    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        shape = _as_int_tuple(tuple(val.shape))
        if shape is not None:
            return TensorSpec(shape=shape, dtype=val.dtype)

    tmeta = node.meta.get("tensor_meta")
    if tmeta is not None:
        raw_shape = getattr(tmeta, "shape", None)
        raw_dtype = getattr(tmeta, "dtype", None)
        shape = _as_int_tuple(tuple(raw_shape)) if raw_shape is not None else None
        if shape is not None and isinstance(raw_dtype, torch.dtype):
            return TensorSpec(shape=shape, dtype=raw_dtype)

    return None


def _propagate_example_inputs(
    gm: torch.fx.GraphModule,
    example_inputs: Sequence[torch.Tensor],
) -> dict[torch.fx.Node, TensorSpec]:
    """Propagates shapes and dtypes using FakeTensorMode without allocating real storage."""
    specs: dict[torch.fx.Node, TensorSpec] = {}
    with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
        fake_inputs = tuple(fake_mode.from_tensor(t) for t in example_inputs)
        ShapeProp(gm).propagate(*fake_inputs)
    for node in gm.graph.nodes:
        spec = _extract_spec_from_node_meta(node)
        if spec is not None:
            specs[node] = spec
    return specs


def _collect_node_specs(
    gm: torch.fx.GraphModule,
    slot_meta: Sequence[SlotMetaLike | None] = (),
    example_inputs: Sequence[torch.Tensor] | None = None,
) -> dict[torch.fx.Node, TensorSpec]:
    """Collects static shape/dtype metadata per node from example_inputs, node.meta, and slot_meta."""
    specs: dict[torch.fx.Node, TensorSpec] = {}
    if example_inputs is not None:
        try:
            specs.update(_propagate_example_inputs(gm, example_inputs))
        except Exception:
            pass

    for node in gm.graph.nodes:
        if node not in specs:
            spec = _extract_spec_from_node_meta(node)
            if spec is not None:
                specs[node] = spec

    if slot_meta:
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        for idx, ph in enumerate(placeholders):
            if ph not in specs and idx < len(slot_meta):
                meta = slot_meta[idx]
                if meta is not None:
                    specs[ph] = TensorSpec(shape=tuple(meta.shape), dtype=meta.dtype)

    # Lightweight forward inference for index/cast/view ops when upstream input
    # placeholders have static specs (e.g. weights) even if activations are dynamic.
    for node in gm.graph.nodes:
        if node in specs or node.op != "call_function":
            continue
        inferred = _infer_node_spec(node, specs)
        if inferred is not None:
            specs[node] = inferred

    return specs


def _infer_node_spec(
    node: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> TensorSpec | None:
    target = node.target
    if target in _CAST_OPS:
        src = _as_node(node.args[0]) if node.args else None
        src_spec = specs.get(src) if src is not None else None
        if src_spec is None:
            return None
        if node.kwargs.get("device") is not None:
            return None
        layout = node.kwargs.get("layout")
        if layout is not None and layout != torch.strided:
            return None
        raw_dtype = node.kwargs.get("dtype")
        if raw_dtype is None and len(node.args) >= 2:
            raw_dtype = node.args[1]
        if raw_dtype is None:
            return TensorSpec(shape=src_spec.shape, dtype=src_spec.dtype)
        if not isinstance(raw_dtype, torch.dtype):
            return None
        return TensorSpec(shape=src_spec.shape, dtype=raw_dtype)

    if target in _VIEW_OPS and len(node.args) >= 2:
        src = _as_node(node.args[0])
        src_spec = specs.get(src) if src is not None else None
        shape_arg = _as_int_tuple(node.args[1])
        if src_spec is None or shape_arg is None:
            return None
        resolved = _resolve_reshape(src_spec.shape, shape_arg)
        return TensorSpec(shape=resolved, dtype=src_spec.dtype) if resolved is not None else None

    if target == _ATEN.alias.default or target in _CLONE_OPS:
        src = _as_node(node.args[0]) if node.args else None
        return specs.get(src) if src is not None else None

    if target == _ATEN.slice.Tensor and _is_noop_slice(node, specs):
        src = _as_node(node.args[0]) if node.args else None
        return specs.get(src) if src is not None else None

    if target == _ATEN.unsqueeze.default and len(node.args) >= 2:
        src = _as_node(node.args[0])
        dim = node.args[1]
        src_spec = specs.get(src) if src is not None else None
        if src_spec is None or not isinstance(dim, int) or isinstance(dim, bool):
            return None
        out_rank = len(src_spec.shape) + 1
        if dim < -out_rank or dim >= out_rank:
            return None
        pos = dim % out_rank
        new_shape = (*src_spec.shape[:pos], 1, *src_spec.shape[pos:])
        return TensorSpec(shape=new_shape, dtype=src_spec.dtype)

    if target == _ATEN.expand.default and len(node.args) >= 2:
        src = _as_node(node.args[0])
        src_spec = specs.get(src) if src is not None else None
        shape_arg = _as_int_tuple(node.args[1])
        if src_spec is None or shape_arg is None:
            return None
        resolved = _resolve_expand(src_spec.shape, shape_arg)
        return TensorSpec(shape=resolved, dtype=src_spec.dtype) if resolved is not None else None

    if target == _ATEN.index.Tensor and len(node.args) >= 2:
        bank = _as_node(node.args[0])
        bank_spec = specs.get(bank) if bank is not None else None
        if bank_spec is None or not bank_spec.shape:
            return None
        ids = _extract_single_dim0_index(node, max_indices=len(bank_spec.shape))
        ids_spec = specs.get(ids) if ids is not None else None
        if ids_spec is None or len(ids_spec.shape) != 1 or ids_spec.dtype not in _INDEX_DTYPES:
            return None
        return TensorSpec(shape=(ids_spec.shape[0], *bank_spec.shape[1:]), dtype=bank_spec.dtype)

    if target == _ATEN.index_select.default and len(node.args) >= 3:
        bank = _as_node(node.args[0])
        dim = node.args[1]
        ids = _as_node(node.args[2])
        bank_spec = specs.get(bank) if bank is not None else None
        ids_spec = specs.get(ids) if ids is not None else None
        if (
            bank_spec is None
            or ids_spec is None
            or not isinstance(dim, int)
            or isinstance(dim, bool)
            or dim != 0
            or len(ids_spec.shape) != 1
            or ids_spec.dtype not in _INDEX_DTYPES
            or not bank_spec.shape
        ):
            return None
        return TensorSpec(shape=(ids_spec.shape[0], *bank_spec.shape[1:]), dtype=bank_spec.dtype)

    return None


def _extract_cast_dtype(node: torch.fx.Node) -> torch.dtype | None:
    if node.target not in _CAST_OPS:
        return None
    if node.kwargs.get("device") is not None:
        return None
    layout = node.kwargs.get("layout")
    if layout is not None and layout != torch.strided:
        return None
    dtype = node.kwargs.get("dtype")
    if dtype is None and len(node.args) >= 2 and isinstance(node.args[1], torch.dtype):
        dtype = node.args[1]
    return dtype if isinstance(dtype, torch.dtype) else None


_SliceKind = Literal["unconditional", "pin_n", "pin_k"]


def _classify_noop_slice(
    node: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> _SliceKind | None:
    """Classifies full-extent aten.slice.Tensor nodes.

    Returns ``"unconditional"`` for sentinel-end slices (``None`` or ``>= sys.maxsize``),
    ``"pin_n"`` / ``"pin_k"`` for concrete-end slices on the last two dims (which require
    runtime shape pinning so advisory ``slot_meta`` cannot widen a slice), or ``None`` if
    the slice is invalid or truncating.
    """
    if node.op != "call_function" or node.target != _ATEN.slice.Tensor or not node.args:
        return None
    src = _as_node(node.args[0])
    if src is None:
        return None
    src_spec = specs.get(src)
    if src_spec is None:
        return None

    dim_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", 0)
    start_arg = node.args[2] if len(node.args) > 2 else node.kwargs.get("start", None)
    end_arg = node.args[3] if len(node.args) > 3 else node.kwargs.get("end", None)
    step_arg = node.args[4] if len(node.args) > 4 else node.kwargs.get("step", 1)

    if not isinstance(dim_arg, int) or isinstance(dim_arg, bool):
        return None
    ndim = len(src_spec.shape)
    if dim_arg < -ndim or dim_arg >= ndim:
        return None
    dim = dim_arg % ndim
    dim_size = src_spec.shape[dim]

    if not isinstance(step_arg, int) or isinstance(step_arg, bool) or step_arg != 1:
        return None
    if start_arg is not None and (
        not isinstance(start_arg, int) or isinstance(start_arg, bool) or start_arg != 0
    ):
        return None

    if end_arg is None:
        return "unconditional"
    if not isinstance(end_arg, int) or isinstance(end_arg, bool):
        return None
    if end_arg >= sys.maxsize:
        return "unconditional"
    if end_arg >= dim_size and ndim >= 2:
        if dim == ndim - 2:
            return "pin_n"
        if dim == ndim - 1:
            return "pin_k"
    return None


def _is_noop_slice(node: torch.fx.Node, specs: Mapping[torch.fx.Node, TensorSpec]) -> bool:
    return _classify_noop_slice(node, specs) is not None


def _strip_noop_views(
    node: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> tuple[torch.fx.Node, bool, bool]:
    """Strips leading aten.alias and full-extent no-op aten.slice.Tensor nodes.

    Returns (stripped_node, pin_n, pin_k).
    """
    cur = node
    pin_n = False
    pin_k = False
    while cur.op == "call_function":
        if cur.target == _ATEN.alias.default:
            src = _as_node(cur.args[0]) if cur.args else None
            if src is None:
                break
            cur = src
            continue
        kind = _classify_noop_slice(cur, specs)
        if kind is not None:
            if kind == "pin_n":
                pin_n = True
            elif kind == "pin_k":
                pin_k = True
            src = _as_node(cur.args[0]) if cur.args else None
            if src is None:
                break
            cur = src
            continue
        break
    return cur, pin_n, pin_k


def _unwrap_optional_cast(
    node: torch.fx.Node,
    expected_dtype: torch.dtype,
) -> tuple[torch.fx.Node, bool] | None:
    """Unwraps an optional cast-to-expected_dtype node, returning (source, was_cast)."""
    if node.op == "call_function" and node.target in _CAST_OPS:
        if _extract_cast_dtype(node) != expected_dtype:
            return None
        src = _as_node(node.args[0]) if node.args else None
        return (src, True) if src is not None else None
    return node, False


def _check_fp8_weight_and_scale(
    w_fp8: torch.fx.Node,
    scale_inv: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> tuple[tuple[int, ...], tuple[int, ...], int, int] | None:
    """Validates FP8 weight and 128x128 scale metadata, returning (w_shape, lead, sn, sk)."""
    w_spec = specs.get(w_fp8)
    s_spec = specs.get(scale_inv)
    if w_spec is None or s_spec is None:
        return None
    if w_spec.dtype != torch.float8_e4m3fn or s_spec.dtype not in _SCALE_DTYPES:
        return None
    if len(w_spec.shape) not in (2, 3):
        return None
    *lead_list, n, k = w_spec.shape
    lead = tuple(lead_list)
    if n <= 0 or k <= 0 or n % BLOCK_SIZE != 0 or k % BLOCK_SIZE != 0:
        return None
    sn = n // BLOCK_SIZE
    sk = k // BLOCK_SIZE
    if s_spec.shape != (*lead, sn, sk):
        return None
    return w_spec.shape, lead, sn, sk


def _match_functional_dequant(
    w_deq: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> _DequantMatch | None:
    """Matches functional reshape+mul block-FP8 dequantization (qwen4 / transformers reference)."""
    if w_deq.op != "call_function" or w_deq.target not in _VIEW_OPS or len(w_deq.args) < 2:
        return None
    if len(w_deq.users) != 1:
        return None
    out_shape_arg = _as_int_tuple(w_deq.args[1])
    mul_node = _as_node(w_deq.args[0])
    if (
        out_shape_arg is None
        or mul_node is None
        or mul_node.op != "call_function"
        or mul_node.target != _ATEN.mul.Tensor
        or len(mul_node.args) != 2
        or len(mul_node.users) != 1
    ):
        return None

    lhs = _as_node(mul_node.args[0])
    rhs = _as_node(mul_node.args[1])
    if lhs is None or rhs is None:
        return None

    # Allow either argument order for aten.mul.Tensor(w_blk, s_blk).
    for w_blk, s_blk in ((lhs, rhs), (rhs, lhs)):
        if (
            w_blk.op != "call_function"
            or w_blk.target not in _VIEW_OPS
            or len(w_blk.args) < 2
            or len(w_blk.users) != 1
        ):
            continue
        w_blk_shape_arg = _as_int_tuple(w_blk.args[1])
        w_cast = _as_node(w_blk.args[0])
        if (
            w_blk_shape_arg is None
            or w_cast is None
            or w_cast.op != "call_function"
            or w_cast.target not in _CAST_OPS
            or len(w_cast.users) != 1
        ):
            continue
        compute_dtype = _extract_cast_dtype(w_cast)
        if compute_dtype not in _COMPUTE_DTYPES:
            continue
        w_fp8 = _as_node(w_cast.args[0]) if w_cast.args else None
        if w_fp8 is None:
            continue

        if s_blk.op != "call_function" or s_blk.target not in _VIEW_OPS or len(s_blk.args) < 2:
            continue
        s_blk_shape_arg = _as_int_tuple(s_blk.args[1])
        s_src = _as_node(s_blk.args[0])
        if s_blk_shape_arg is None or s_src is None:
            continue
        unwrapped_scale = _unwrap_optional_cast(s_src, compute_dtype)
        if unwrapped_scale is None:
            continue
        scale_inv, scale_was_cast = unwrapped_scale

        checked = _check_fp8_weight_and_scale(w_fp8, scale_inv, specs)
        if checked is None:
            continue
        # Functional aten.mul promotes bf16/fp16 * fp32 to fp32 (and bf16 * fp16 to fp32),
        # so an uncast scale must already match compute_dtype.
        if not scale_was_cast:
            s_spec = specs.get(scale_inv)
            if s_spec is None or s_spec.dtype != compute_dtype:
                continue
        w_shape, lead, sn, sk = checked

        resolved_w_blk = _resolve_reshape(w_shape, w_blk_shape_arg)
        resolved_s_blk = _resolve_reshape((*lead, sn, sk), s_blk_shape_arg)
        if resolved_w_blk != (*lead, sn, BLOCK_SIZE, sk, BLOCK_SIZE):
            continue
        if resolved_s_blk != (*lead, sn, 1, sk, 1):
            continue
        assert resolved_w_blk is not None
        resolved_out = _resolve_reshape(resolved_w_blk, out_shape_arg)
        if resolved_out != w_shape:
            continue

        s_read_site = s_src if scale_was_cast else s_blk
        return _DequantMatch(
            w_fp8=w_fp8,
            scale_inv=scale_inv,
            w_shape=w_shape,
            compute_dtype=compute_dtype,
            read_sites=(w_cast, s_read_site),
        )

    return None


def _match_expanded_scale_for_inplace_mul(
    s_exp: torch.fx.Node,
    lead: tuple[int, ...],
    n: int,
    sn: int,
    sk: int,
    compute_dtype: torch.dtype,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> tuple[torch.fx.Node, torch.fx.Node, bool, bool] | None:
    """Matches HF transformers' expanded scale chain feeding aten.mul_.Tensor.

    Returns (scale_inv, scale_read_site, pin_n, pin_k) when matched.
    """
    # Pattern:
    #   %s_cast -> unsqueeze(-2) -> expand([*lead, sn, 128, sk]) -> [clone]
    #   -> view([*lead, N, sk]) -> [alias/slice] -> unsqueeze(-1)
    # Also accept view([*lead, N, sk, 1]) directly in place of view + unsqueeze(-1).
    cur = s_exp
    rank = len(lead) + 2
    pin_n = False
    pin_k = False

    if cur.op == "call_function" and cur.target == _ATEN.unsqueeze.default:
        unsq = _unwrap_unsqueeze_dim(cur, expected_out_rank=rank + 1)
        if unsq is None or unsq[1] != rank:
            return None
        cur, pin_n, pin_k = _strip_noop_views(unsq[0], specs)
        if cur.op != "call_function" or cur.target not in _VIEW_OPS or len(cur.args) < 2:
            return None
        view_shape_arg = _as_int_tuple(cur.args[1])
        if view_shape_arg is None:
            return None
        resolved_vw = _resolve_reshape((*lead, sn, BLOCK_SIZE, sk), view_shape_arg)
        if resolved_vw != (*lead, n, sk):
            return None
        cur_next = _as_node(cur.args[0])
        if cur_next is None:
            return None
        cur = cur_next
    elif cur.op == "call_function" and cur.target in _VIEW_OPS and len(cur.args) >= 2:
        view_shape_arg = _as_int_tuple(cur.args[1])
        if view_shape_arg is None:
            return None
        resolved_vw = _resolve_reshape((*lead, sn, BLOCK_SIZE, sk), view_shape_arg)
        if resolved_vw != (*lead, n, sk, 1):
            return None
        cur_next = _as_node(cur.args[0])
        if cur_next is None:
            return None
        cur = cur_next
    else:
        return None

    # Optional clone / contiguous after expand.
    while cur.op == "call_function" and cur.target in _CLONE_OPS:
        prev = _as_node(cur.args[0]) if cur.args else None
        if prev is None:
            return None
        cur = prev

    if cur.op != "call_function" or cur.target != _ATEN.expand.default or len(cur.args) < 2:
        return None
    exp_shape_arg = _as_int_tuple(cur.args[1])
    if exp_shape_arg is None:
        return None
    if _resolve_expand((*lead, sn, 1, sk), exp_shape_arg) != (*lead, sn, BLOCK_SIZE, sk):
        return None

    u1 = _as_node(cur.args[0])
    if u1 is None or u1.op != "call_function":
        return None
    if u1.target == _ATEN.unsqueeze.default:
        u1_unsq = _unwrap_unsqueeze_dim(u1, expected_out_rank=rank + 1)
        if u1_unsq is None or u1_unsq[1] != rank - 1:
            return None
        s_src = u1_unsq[0]
    elif u1.target in _VIEW_OPS and len(u1.args) >= 2:
        u1_shape = _as_int_tuple(u1.args[1])
        if u1_shape is None or _resolve_reshape((*lead, sn, sk), u1_shape) != (*lead, sn, 1, sk):
            return None
        s_src = _as_node(u1.args[0])
    else:
        return None

    if s_src is None:
        return None
    unwrapped = _unwrap_optional_cast(s_src, compute_dtype)
    if unwrapped is None:
        return None
    scale_inv, was_cast = unwrapped
    return scale_inv, (s_src if was_cast else u1), pin_n, pin_k


def _match_inplace_mul_dequant(
    w_deq: torch.fx.Node,
    consumer_user: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
    order: Mapping[torch.fx.Node, int],
) -> _DequantMatch | None:
    """Matches HF transformers' in-place view mul_ block-FP8 dequantization form."""
    # Unwrap any optional alias / no-op slice on the consumer side of w_bf16.
    w_bf16 = w_deq
    consumer_root = consumer_user
    pin_n = False
    pin_k = False
    while w_bf16.op == "call_function":
        if w_bf16.target == _ATEN.alias.default:
            kind: _SliceKind | None = "unconditional"
        else:
            kind = _classify_noop_slice(w_bf16, specs)
        if kind is None:
            break
        if len(w_bf16.users) != 1:
            return None
        if kind == "pin_n":
            pin_n = True
        elif kind == "pin_k":
            pin_k = True
        prev = _as_node(w_bf16.args[0]) if w_bf16.args else None
        if prev is None:
            return None
        consumer_root = w_bf16
        w_bf16 = prev

    if w_bf16.op != "call_function" or w_bf16.target not in _CAST_OPS:
        return None
    compute_dtype = _extract_cast_dtype(w_bf16)
    if compute_dtype not in _COMPUTE_DTYPES:
        return None
    w_fp8 = _as_node(w_bf16.args[0]) if w_bf16.args else None
    if w_fp8 is None:
        return None
    w_spec = specs.get(w_fp8)
    if w_spec is None or w_spec.dtype != torch.float8_e4m3fn or len(w_spec.shape) not in (2, 3):
        return None
    *lead_list, n, k = w_spec.shape
    lead = tuple(lead_list)
    if n <= 0 or k <= 0 or n % BLOCK_SIZE != 0 or k % BLOCK_SIZE != 0:
        return None
    sn, sk = n // BLOCK_SIZE, k // BLOCK_SIZE

    # w_bf16 must have exactly two users: the consumer path and the view chain into mul_.
    users = list(w_bf16.users.keys())
    if len(users) != 2 or consumer_root not in users:
        return None
    other_user = users[0] if users[1] is consumer_root else users[1]

    # Follow optional alias / no-op slice chain to the reshape view before mul_.
    cur = other_user
    while cur.op == "call_function":
        if cur.target == _ATEN.alias.default:
            kind = "unconditional"
        else:
            kind = _classify_noop_slice(cur, specs)
        if kind is None:
            break
        if len(cur.users) != 1:
            return None
        if kind == "pin_n":
            pin_n = True
        elif kind == "pin_k":
            pin_k = True
        cur = next(iter(cur.users.keys()))

    if cur.op != "call_function" or cur.target not in _VIEW_OPS or len(cur.args) < 2:
        return None
    if len(cur.users) != 1:
        return None
    view_shape_arg = _as_int_tuple(cur.args[1])
    if view_shape_arg is None:
        return None
    resolved_view = _resolve_reshape(w_spec.shape, view_shape_arg)
    if resolved_view is None:
        return None

    mul_node = next(iter(cur.users.keys()))
    if (
        mul_node.op != "call_function"
        or mul_node.target != _ATEN.mul_.Tensor
        or len(mul_node.args) != 2
        or mul_node.args[0] is not cur
        or len(mul_node.users) != 0
    ):
        return None
    # The in-place mutation must execute before the consumer reads w_bf16.
    if order[mul_node] >= order[consumer_user]:
        return None

    s_arg = _as_node(mul_node.args[1])
    if s_arg is None:
        return None

    scale_inv: torch.fx.Node | None = None
    s_read_site: torch.fx.Node | None = None
    if resolved_view == (*lead, n, sk, BLOCK_SIZE):
        matched_scale = _match_expanded_scale_for_inplace_mul(
            s_arg, lead, n, sn, sk, compute_dtype, specs
        )
        if matched_scale is not None:
            scale_inv, s_read_site, s_pin_n, s_pin_k = matched_scale
            pin_n = pin_n or s_pin_n
            pin_k = pin_k or s_pin_k
    elif resolved_view == (*lead, sn, BLOCK_SIZE, sk, BLOCK_SIZE):
        if s_arg.op == "call_function" and s_arg.target in _VIEW_OPS and len(s_arg.args) >= 2:
            s_shape_arg = _as_int_tuple(s_arg.args[1])
            s_src = _as_node(s_arg.args[0])
            if (
                s_shape_arg is not None
                and s_src is not None
                and _resolve_reshape((*lead, sn, sk), s_shape_arg) == (*lead, sn, 1, sk, 1)
            ):
                unwrapped = _unwrap_optional_cast(s_src, compute_dtype)
                if unwrapped is not None:
                    scale_inv, was_cast = unwrapped
                    s_read_site = s_src if was_cast else s_arg

    if scale_inv is None or s_read_site is None:
        return None
    if _check_fp8_weight_and_scale(w_fp8, scale_inv, specs) is None:
        return None

    return _DequantMatch(
        w_fp8=w_fp8,
        scale_inv=scale_inv,
        w_shape=w_spec.shape,
        compute_dtype=compute_dtype,
        read_sites=(w_bf16, s_read_site),
        erase_nodes=(mul_node,),
        expected_n=n if pin_n else 0,
        expected_k=k if pin_k else 0,
    )


def _match_dequant(
    w_deq: torch.fx.Node,
    consumer_user: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
    order: Mapping[torch.fx.Node, int],
) -> _DequantMatch | None:
    matched = _match_functional_dequant(w_deq, specs)
    if matched is not None:
        return matched
    return _match_inplace_mul_dequant(w_deq, consumer_user, specs, order)


def _unwrap_transpose_last2(
    node: torch.fx.Node,
    expected_ndim: int,
) -> torch.fx.Node | None:
    """Unwraps a single-use transpose swapping the last two dimensions."""
    if node.op != "call_function" or len(node.users) != 1 or not node.args:
        return None
    if node.target == _ATEN.t.default and expected_ndim == 2:
        return _as_node(node.args[0])
    if node.target == _ATEN.transpose.int and len(node.args) >= 3:
        d0, d1 = node.args[1], node.args[2]
        if (
            isinstance(d0, int)
            and not isinstance(d0, bool)
            and isinstance(d1, int)
            and not isinstance(d1, bool)
            and -expected_ndim <= d0 < expected_ndim
            and -expected_ndim <= d1 < expected_ndim
        ):
            if {d0 % expected_ndim, d1 % expected_ndim} == {expected_ndim - 2, expected_ndim - 1}:
                return _as_node(node.args[0])
    if node.target == _ATEN.permute.default and len(node.args) >= 2:
        dims = _as_int_tuple(node.args[1])
        if (
            dims is not None
            and len(dims) == expected_ndim
            and all(-expected_ndim <= d < expected_ndim for d in dims)
        ):
            norm = tuple(d % expected_ndim for d in dims)
            expected = (*range(expected_ndim - 2), expected_ndim - 1, expected_ndim - 2)
            if norm == expected:
                return _as_node(node.args[0])
    return None


def _extract_single_dim0_index(
    node: torch.fx.Node,
    *,
    max_indices: int | None = None,
) -> torch.fx.Node | None:
    """Returns the 1D index node when node is aten.index.Tensor(bank, [ids]) on dim 0."""
    if node.op != "call_function" or node.target != _ATEN.index.Tensor or len(node.args) < 2:
        return None
    indices = node.args[1]
    if not isinstance(indices, (list, tuple)) or not indices:
        return None
    idx_seq = cast(Sequence[object], indices)
    if max_indices is not None and len(idx_seq) > max_indices:
        return None
    first = _as_node(idx_seq[0])
    if first is None or any(item is not None for item in idx_seq[1:]):
        return None
    return first


def _unwrap_dim0_index(
    node: torch.fx.Node,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """Unwraps aten.index.Tensor(bank, [ids]) or aten.index_select(bank, 0, ids)."""
    if node.op != "call_function" or not node.args:
        return None
    if node.target == _ATEN.index.Tensor:
        bank = _as_node(node.args[0])
        bank_spec = specs.get(bank) if bank is not None else None
        if bank is None or bank_spec is None or not bank_spec.shape:
            return None
        ids = _extract_single_dim0_index(node, max_indices=len(bank_spec.shape))
        if ids is not None:
            return bank, ids
    if node.target == _ATEN.index_select.default and len(node.args) >= 3:
        bank = _as_node(node.args[0])
        dim = node.args[1]
        ids = _as_node(node.args[2])
        if (
            bank is not None
            and ids is not None
            and isinstance(dim, int)
            and not isinstance(dim, bool)
            and dim == 0
        ):
            return bank, ids
    return None


def _unwrap_squeeze_dim(node: torch.fx.Node, expected_rank: int) -> tuple[torch.fx.Node, int] | None:
    """Returns (src, normalized_dim) for aten.squeeze.dim or 1-dim aten.squeeze.dims."""
    if node.op != "call_function" or node.target not in _SQUEEZE_OPS or len(node.args) < 2:
        return None
    src = _as_node(node.args[0])
    if src is None:
        return None
    dim_arg = node.args[1]
    if node.target == _ATEN.squeeze.dim:
        if isinstance(dim_arg, int) and not isinstance(dim_arg, bool):
            if -expected_rank <= dim_arg < expected_rank:
                return src, dim_arg % expected_rank
        return None
    dims = _as_int_tuple(dim_arg)
    if dims is not None and len(dims) == 1 and -expected_rank <= dims[0] < expected_rank:
        return src, dims[0] % expected_rank
    return None


def _unwrap_unsqueeze_dim(node: torch.fx.Node, expected_out_rank: int) -> tuple[torch.fx.Node, int] | None:
    """Returns (src, normalized_dim) for aten.unsqueeze.default."""
    if node.op != "call_function" or node.target != _ATEN.unsqueeze.default or len(node.args) < 2:
        return None
    src = _as_node(node.args[0])
    dim_arg = node.args[1]
    if src is None or not isinstance(dim_arg, int) or isinstance(dim_arg, bool):
        return None
    if -expected_out_rank <= dim_arg < expected_out_rank:
        return src, dim_arg % expected_out_rank
    return None


def _check_activation_spec(
    x: torch.fx.Node,
    expected_k: int,
    expected_dtype: torch.dtype,
    specs: Mapping[torch.fx.Node, TensorSpec],
) -> bool:
    """Checks 2D activation shape/dtype when metadata is available."""
    x_spec = specs.get(x)
    if x_spec is None:
        return True
    if x_spec.dtype != expected_dtype:
        return False
    if len(x_spec.shape) != 2 or x_spec.shape[1] != expected_k:
        return False
    return True


def _is_mutating_node(node: torch.fx.Node) -> bool:
    """Conservatively reports whether an FX node may mutate tensor storage in place."""
    if node.op in ("call_method", "call_module"):
        return True
    if node.op != "call_function":
        return False
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        return bool(getattr(schema, "is_mutable", False))
    name = getattr(node.target, "__name__", "")
    return isinstance(name, str) and name.endswith("_") and not name.endswith("__")


def _has_intervening_mutation(
    graph_nodes: Sequence[torch.fx.Node],
    order: Mapping[torch.fx.Node, int],
    read_sites: Sequence[torch.fx.Node],
    consumer: torch.fx.Node,
    ignore: Sequence[torch.fx.Node],
    erased: set[torch.fx.Node],
) -> bool:
    """Reports whether any mutating op runs between the earliest deferred read and consumer."""
    if not read_sites:
        return False
    earliest = min(order[n] for n in read_sites)
    end = order[consumer]
    ignored = set(ignore)
    for idx in range(earliest + 1, end):
        mid = graph_nodes[idx]
        if mid in ignored or mid in erased:
            continue
        if _is_mutating_node(mid):
            return True
    return False


def _exec_op_kwargs(match: _DequantMatch) -> dict[str, FxArgument]:
    """Builds runtime validation kwargs (out_dtype and optional pinned N/K) for vxpu_exec:: ops."""
    kwargs: dict[str, FxArgument] = {"out_dtype": match.compute_dtype}
    if match.expected_n > 0:
        kwargs["expected_n"] = match.expected_n
    if match.expected_k > 0:
        kwargs["expected_k"] = match.expected_k
    return kwargs


def _try_rewrite_dense_linear(
    node: torch.fx.Node,
    graph: torch.fx.Graph,
    graph_nodes: Sequence[torch.fx.Node],
    specs: dict[torch.fx.Node, TensorSpec],
    order: Mapping[torch.fx.Node, int],
    erased: set[torch.fx.Node],
) -> bool:
    """Rewrites aten.mm / aten.addmm on a dequantized 2D FP8 weight to vxpu_exec::fp8_block_linear."""
    bias: torch.fx.Node | None = None
    if node.target == _ATEN.mm.default and len(node.args) >= 2:
        x = _as_node(node.args[0])
        w_t = _as_node(node.args[1])
    elif node.target == _ATEN.addmm.default and len(node.args) >= 3:
        beta = node.args[3] if len(node.args) > 3 else node.kwargs.get("beta", 1)
        alpha = node.args[4] if len(node.args) > 4 else node.kwargs.get("alpha", 1)
        if beta != 1 or alpha != 1:
            return False
        bias = _as_node(node.args[0])
        x = _as_node(node.args[1])
        w_t = _as_node(node.args[2])
        if bias is None:
            return False
    else:
        return False

    if x is None or w_t is None:
        return False
    w_deq = _unwrap_transpose_last2(w_t, expected_ndim=2)
    if w_deq is None:
        return False

    match = _match_dequant(w_deq, w_t, specs, order)
    if match is None or len(match.w_shape) != 2:
        return False
    n, k = match.w_shape
    if not _check_activation_spec(x, k, match.compute_dtype, specs):
        return False

    if bias is not None:
        bias_spec = specs.get(bias)
        if (
            bias_spec is None
            or bias_spec.shape != (n,)
            or bias_spec.dtype != match.compute_dtype
        ):
            return False

    if _has_intervening_mutation(graph_nodes, order, match.read_sites, node, match.erase_nodes, erased):
        return False

    with graph.inserting_before(node):
        new_node = graph.call_function(
            _EXEC.fp8_block_linear.default,
            args=(x, match.w_fp8, match.scale_inv, bias),
            kwargs=_exec_op_kwargs(match),
        )
    x_spec = specs.get(x)
    if node in specs:
        specs[new_node] = specs[node]
    elif x_spec is not None and len(x_spec.shape) == 2:
        specs[new_node] = TensorSpec(shape=(x_spec.shape[0], n), dtype=match.compute_dtype)
    node.replace_all_uses_with(new_node)
    for dead in match.erase_nodes:
        graph.erase_node(dead)
        erased.add(dead)
    return True


def _try_rewrite_indexed_matvec(
    squeeze_node: torch.fx.Node,
    graph: torch.fx.Graph,
    graph_nodes: Sequence[torch.fx.Node],
    specs: dict[torch.fx.Node, TensorSpec],
    order: Mapping[torch.fx.Node, int],
    erased: set[torch.fx.Node],
) -> bool:
    """Rewrites batched MoE bmm+squeeze (with optional fused aten.index) to fp8_block_indexed_matvec."""
    sq = _unwrap_squeeze_dim(squeeze_node, expected_rank=3)
    if sq is None:
        return False
    bmm_node, sq_dim = sq
    if (
        bmm_node.op != "call_function"
        or bmm_node.target != _ATEN.bmm.default
        or len(bmm_node.args) != 2
        or len(bmm_node.users) != 1
    ):
        return False

    lhs = _as_node(bmm_node.args[0])
    rhs = _as_node(bmm_node.args[1])
    if lhs is None or rhs is None:
        return False

    x: torch.fx.Node | None = None
    x_unsq_node: torch.fx.Node | None = None
    w_deq: torch.fx.Node | None = None
    consumer_user: torch.fx.Node | None = None

    if sq_dim == 2:
        # Form 1 (qwen4 / transformers reference): squeeze(bmm(w_deq, unsqueeze(x, -1)), -1)
        unsq = _unwrap_unsqueeze_dim(rhs, expected_out_rank=3)
        if unsq is None or unsq[1] != 2:
            return False
        x = unsq[0]
        x_unsq_node = rhs
        w_deq = lhs
        consumer_user = bmm_node
    elif sq_dim == 1:
        # Form 2 (transformers alt): squeeze(bmm(unsqueeze(x, 1), transpose(w_deq, -1, -2)), 1)
        unsq = _unwrap_unsqueeze_dim(lhs, expected_out_rank=3)
        if unsq is None or unsq[1] != 1:
            return False
        w_unwrapped = _unwrap_transpose_last2(rhs, expected_ndim=3)
        if w_unwrapped is None:
            return False
        x = unsq[0]
        x_unsq_node = lhs
        w_deq = w_unwrapped
        consumer_user = rhs
    else:
        return False

    match = _match_dequant(w_deq, consumer_user, specs, order)
    if match is None or len(match.w_shape) != 3:
        return False
    s_w, n, k = match.w_shape
    if not _check_activation_spec(x, k, match.compute_dtype, specs):
        return False
    x_spec = specs.get(x)
    if x_spec is not None and x_spec.shape[0] != s_w:
        return False

    base_read_sites = (*match.read_sites, x_unsq_node)
    if _has_intervening_mutation(
        graph_nodes, order, base_read_sites, squeeze_node, match.erase_nodes, erased
    ):
        return False

    # Fuse aten.index.Tensor(%W_bank, [%ids]) and aten.index.Tensor(%S_bank, [%ids])
    # when both come from the same 1D int32/int64 expert_ids tensor so no gathered copy
    # is materialized in HBM.
    w_arg = match.w_fp8
    s_arg = match.scale_inv
    ids_arg: torch.fx.Node | None = None

    w_idx = _unwrap_dim0_index(match.w_fp8, specs) if len(match.w_fp8.users) == 1 else None
    s_idx = _unwrap_dim0_index(match.scale_inv, specs)
    if w_idx is not None and s_idx is not None and w_idx[1] is s_idx[1]:
        w_bank, ids = w_idx
        s_bank, _ = s_idx
        bank_checked = _check_fp8_weight_and_scale(w_bank, s_bank, specs)
        ids_spec = specs.get(ids)
        ids_ok = (
            ids_spec is not None
            and ids_spec.shape == (s_w,)
            and ids_spec.dtype in _INDEX_DTYPES
        )
        fused_read_sites = (*base_read_sites, match.w_fp8, match.scale_inv)
        if (
            bank_checked is not None
            and len(bank_checked[0]) == 3
            and (bank_checked[0][0] > 0 or s_w == 0)
            and bank_checked[0][1] == n
            and bank_checked[0][2] == k
            and ids_ok
            and not _has_intervening_mutation(
                graph_nodes, order, fused_read_sites, squeeze_node, match.erase_nodes, erased
            )
        ):
            w_arg = w_bank
            s_arg = s_bank
            ids_arg = ids

    with graph.inserting_before(squeeze_node):
        new_node = graph.call_function(
            _EXEC.fp8_block_indexed_matvec.default,
            args=(x, w_arg, s_arg, ids_arg),
            kwargs=_exec_op_kwargs(match),
        )
    if squeeze_node in specs:
        specs[new_node] = specs[squeeze_node]
    elif x_spec is not None and len(x_spec.shape) == 2:
        specs[new_node] = TensorSpec(shape=(x_spec.shape[0], n), dtype=match.compute_dtype)
    squeeze_node.replace_all_uses_with(new_node)
    for dead in match.erase_nodes:
        graph.erase_node(dead)
        erased.add(dead)
    return True


def _try_rewrite_grouped_mm(
    node: torch.fx.Node,
    graph: torch.fx.Graph,
    graph_nodes: Sequence[torch.fx.Node],
    specs: dict[torch.fx.Node, TensorSpec],
    order: Mapping[torch.fx.Node, int],
    erased: set[torch.fx.Node],
) -> bool:
    """Rewrites aten._grouped_mm on a dequantized 3D FP8 weight to vxpu_exec::fp8_block_grouped_mm."""
    if node.target != _ATEN._grouped_mm.default or len(node.args) < 2:
        return False
    x = _as_node(node.args[0])
    w_t = _as_node(node.args[1])
    offs_raw = node.args[2] if len(node.args) > 2 else node.kwargs.get("offs")
    offs = _as_node(offs_raw)
    if x is None or w_t is None or offs is None:
        return False

    # Leave variants with bias or explicit differing out_dtype untouched.
    bias_raw = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias")
    if bias_raw is not None:
        return False

    w_deq = _unwrap_transpose_last2(w_t, expected_ndim=3)
    if w_deq is None:
        return False

    match = _match_dequant(w_deq, w_t, specs, order)
    if match is None or len(match.w_shape) != 3:
        return False
    e, n, k = match.w_shape
    if not _check_activation_spec(x, k, match.compute_dtype, specs):
        return False

    out_dtype = node.args[4] if len(node.args) > 4 else node.kwargs.get("out_dtype")
    if out_dtype is not None and out_dtype != match.compute_dtype:
        return False

    offs_spec = specs.get(offs)
    if offs_spec is not None and (offs_spec.shape != (e,) or offs_spec.dtype != torch.int32):
        return False

    if _has_intervening_mutation(graph_nodes, order, match.read_sites, node, match.erase_nodes, erased):
        return False

    with graph.inserting_before(node):
        new_node = graph.call_function(
            _EXEC.fp8_block_grouped_mm.default,
            args=(x, match.w_fp8, match.scale_inv, offs),
            kwargs=_exec_op_kwargs(match),
        )
    x_spec = specs.get(x)
    if node in specs:
        specs[new_node] = specs[node]
    elif x_spec is not None and len(x_spec.shape) == 2:
        specs[new_node] = TensorSpec(shape=(x_spec.shape[0], n), dtype=match.compute_dtype)
    node.replace_all_uses_with(new_node)
    for dead in match.erase_nodes:
        graph.erase_node(dead)
        erased.add(dead)
    return True


def rewrite_fp8_block_matmul(
    gm: torch.fx.GraphModule,
    *,
    slot_meta: Sequence[SlotMetaLike | None] = (),
    example_inputs: Sequence[torch.Tensor] | None = None,
) -> int:
    """Rewrites pure-ATen 128x128 block-FP8 dequant+matmul subgraphs in gm in place.

    Returns the number of fused consumer sites rewritten. Leaves any unmatched
    subgraph untouched as pure ATen.
    """
    graph = gm.graph
    specs = _collect_node_specs(gm, slot_meta=slot_meta, example_inputs=example_inputs)
    graph_nodes = list(graph.nodes)
    order: dict[torch.fx.Node, int] = {node: idx for idx, node in enumerate(graph_nodes)}
    erased: set[torch.fx.Node] = set()

    rewrites = 0
    for node in graph_nodes:
        if node.op != "call_function" or node in erased:
            continue
        if node.target in (_ATEN.mm.default, _ATEN.addmm.default):
            if _try_rewrite_dense_linear(node, graph, graph_nodes, specs, order, erased):
                rewrites += 1
        elif node.target in _SQUEEZE_OPS:
            if _try_rewrite_indexed_matvec(node, graph, graph_nodes, specs, order, erased):
                rewrites += 1
        elif node.target == _ATEN._grouped_mm.default:
            if _try_rewrite_grouped_mm(node, graph, graph_nodes, specs, order, erased):
                rewrites += 1

    if rewrites > 0:
        graph.eliminate_dead_code()
        graph.lint()
        gm.recompile()
    return rewrites
