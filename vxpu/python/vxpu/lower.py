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


"""The plan, lowered into the graph: each vxpu op call replaced by the
implementation the plan selects for it (#316, #277).

Why. In the exported graph (the artifact, the logical plan) a dense op
is one opaque node: vxpu::fp8_linear is a custom op whose body is a
Python function, which asks the plan which implementation to run
(ops.py, Plan.select) and launches its Triton kernels directly. That is
deliberate: the artifact stays portable and the executor chooses. But to
a compiler (inductor, behind torch.compile and AOTInductor) the node is
"call this Python function": it cannot see the kernels, plan their
memory or launch them from its own code, and AOTInductor, which
generates C++ with no Python in it, cannot keep the call at all.

What. In compiler terms, devirtualization and inlining. The custom op is
an indirect call; for the decode graph the plan's choice is known before
running (each call site's shapes are fixed and recorded on the graph's
nodes), so the indirect call is replaced by the selected implementation's
body. For a decode-step fp8 linear on CUDA:

    before   y  = vxpu.fp8_linear(x, w, s)            # opaque; Python picks
                                                       # gpu-fp8-gemv per call
    after    xq = vxpu_triton.act_quant_dequant(x)     # Triton kernel launches
             y0 = vxpu_triton.fp8_gemv(xq.view(1, K), w, s, 0, bf16)  # the
             y  = y0.view(1, 1, N)                     # compiler can see

The same kernels run on the same inputs; what changes is who launches
them (inductor's generated code instead of our Python).

How. The body is the implementation's own function, called with its
kernels as torch ops (tk=triton_ops.lowered: each Triton kernel
registered with torch.library.triton_op, which tells PyTorch's tracer
"this is a Triton kernel launch, with these inputs and outputs" -- the
wrapping is for the tracer, Triton compiles the kernel the same either
way). It is traced once on the node's shapes (make_fx, fake tensors:
nothing is computed) and the resulting ops are inlined in place of the
node, so the graph calls torch ops only and nothing in Python is left
between the kernels (a node pointing at a Python function would be
traced through, and guarded on, at every call).

What stays. Only implementations registered lowerable (pure tensor work:
the fp8 GEMV, the Sinkhorn, head and rotary kernels) are inlined; a call whose
selection is not lowerable (a bf16 weight copy kept in the engine's
cache, say) stays the op it was, and still runs, through its op. Host
ops (the experts, the n-gram rows) are never lowered: they are the
segment boundaries. The report (describe(), kept as a plan note) says
what was lowered and what was kept.

Numerics. A lowered call is bit-identical to the op, but only because
the kernels guard against two ways a compiler's launch differs from
Triton's own (see triton_ops.py), which any new lowerable kernel must
also respect:
  - inductor passes a Python float argument as fp64 where Triton's
    launcher passes fp32: a kernel converts such arguments to fp32
    itself, or its arithmetic silently becomes fp64;
  - a torch-side cast before a kernel (x.float()) is fused into x's
    producer, skipping the rounding to x's dtype the eager path does:
    a kernel loads its inputs' own dtype and widens in registers.
And inductor's on-disk caches did not notice a changed kernel source
(#341), so while lowering the cache directory is keyed on triton_ops.py
and every lowerable kernel module.
"""

import collections
import hashlib
import importlib
import importlib.util
import inspect
import operator
import os
import sys
from typing import Any, Sequence

import torch
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from . import ops, plan, plan_pb2, triton_ops
from .segments import HOST_OPS


class _NoShapes(Exception):
    pass


_ALIASING = frozenset({
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.t.default,
    torch.ops.aten.alias.default,
})
_ALIASING_METHODS = frozenset({
    "permute", "transpose", "view", "reshape", "slice", "squeeze", "unsqueeze", "expand", "t",
})


def _root(node: torch.fx.Node) -> torch.fx.Node:
    """Returns the storage root node behind a chain of view-like nodes."""
    while node.op in ("call_function", "call_method") and (node.target in _ALIASING or node.target in _ALIASING_METHODS):
        if node.args and isinstance(node.args[0], torch.fx.Node):
            node = node.args[0]
        else:
            break
    return node


def site_bytes(gm: Any, node: torch.fx.Node) -> plan_pb2.SiteBytes:
    """Returns memory footprints in bytes for weights, activations, and state at node."""
    weights = 0
    activations = 0
    state = 0

    leaves, _ = pytree.tree_flatten((node.args, node.kwargs))
    for arg in leaves:
        if isinstance(arg, torch.fx.Node):
            try:
                val = _value(gm, arg)
            except _NoShapes:
                continue
            if val is not None:
                t_leaves, _ = pytree.tree_flatten(val)
                t_bytes = sum(
                    t.numel() * t.element_size()
                    for t in t_leaves
                    if isinstance(t, torch.Tensor) and all(isinstance(d, int) for d in t.shape)
                )
                if t_bytes > 0:
                    root = _root(arg)
                    if root.op == "get_attr":
                        weights += t_bytes
                    elif root.op == "placeholder":
                        name = str(root.target)
                        if name.startswith("p_") or name.startswith("c_"):
                            weights += t_bytes
                        elif name.startswith("b_"):
                            state += t_bytes
                        else:
                            activations += t_bytes
                    else:
                        activations += t_bytes
        elif isinstance(arg, torch.Tensor):
            activations += arg.numel() * arg.element_size()

    out_val = node.meta.get("val")
    if out_val is not None:
        out_leaves, _ = pytree.tree_flatten(out_val)
        activations += sum(
            t.numel() * t.element_size()
            for t in out_leaves
            if isinstance(t, torch.Tensor) and all(isinstance(d, int) for d in t.shape)
        )

    return plan_pb2.SiteBytes(weights=weights, activations=activations, state=state)


def _value(gm, arg):
    """A node argument as the op would see it: an attribute's tensor, a
    node's recorded value (a fake tensor with the shape, dtype and
    device), anything else as is."""
    if isinstance(arg, torch.fx.Node):
        if arg.op == "get_attr":
            obj = gm
            for part in arg.target.split("."):
                obj = getattr(obj, part)
            return obj
        if "val" not in arg.meta:
            raise _NoShapes(arg.name)
        return arg.meta["val"]
    if isinstance(arg, (list, tuple)):
        return type(arg)(_value(gm, a) for a in arg)
    return arg


def implementation(op: str, impl: plan.Impl) -> Any:
    """Returns a callable computing op with impl and traced Triton kernels."""
    if "tk" in inspect.signature(impl.fn).parameters:
        def fn(*args: Any) -> Any:
            return ops.call(op, lambda *a: impl.fn(*a, tk=triton_ops.lowered), *args)
        return fn

    def fn_plain(*args: Any) -> Any:
        return ops.call(op, impl.fn, *args)
    return fn_plain


def _site(node):
    """Returns the module path and layer index for a node, as used to identify
    it in the plan."""
    stack = node.meta.get("nn_module_stack") or {}
    path = None
    for value in stack.values():
        path = value[0] if isinstance(value, (tuple, list)) else str(value)
    layer = None
    if path:
        parts = path.split(".")
        for i, part in enumerate(parts[:-1]):
            if part in ("layers", "mtp") and parts[i + 1].isdigit():
                layer = int(parts[i + 1])
                break
    return path, layer


def _inline(gm: torch.fx.GraphModule, node: torch.fx.Node, fn: Any, values: Any) -> list[str]:
    """Replaces node with fn traced to torch ops and returns the inlined kernel names."""
    leaves, spec = pytree.tree_flatten(values)
    arg_leaves, _ = pytree.tree_flatten(node.args)
    at = [i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor)]

    def flat(*tensors: torch.Tensor) -> Any:
        vals = list(leaves)
        for i, t in zip(at, tensors):
            vals[i] = t
        return fn(*pytree.tree_unflatten(vals, spec))

    has_symbolic = any(
        isinstance(d, torch.SymInt) for i in at for d in leaves[i].shape
    )
    if has_symbolic:
        fake_mode = next(
            (leaves[i].fake_mode for i in at if isinstance(leaves[i], FakeTensor)),
            None,
        )
        examples: list[torch.Tensor] = []
        for i in at:
            t = leaves[i]
            if isinstance(t, FakeTensor):
                examples.append(t)
            elif fake_mode is not None:
                with fake_mode:
                    examples.append(
                        torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
                    )
            else:
                examples.append(t)
    else:
        with FakeTensorMode():
            examples = [torch.empty_strided(leaves[i].shape, leaves[i].stride(), dtype=leaves[i].dtype,
                                            device=leaves[i].device) for i in at]
    traced = make_fx(flat, tracing_mode="fake")(*examples)
    kernel_names: list[str] = []
    for n in traced.graph.nodes:
        if n.op == "call_function":
            t_str = str(n.target)
            if "vxpu_triton" in t_str:
                name = t_str.replace("::", ".").split("vxpu_triton.")[-1].split(".")[0]
                kernel_names.append(name)
    placeholders = [n for n in traced.graph.nodes if n.op == "placeholder"]
    with gm.graph.inserting_before(node):
        out = gm.graph.graph_copy(traced.graph, {ph: arg_leaves[i] for ph, i in zip(placeholders, at)})
    if isinstance(out, (tuple, list)):  # a multi-output op: its users take items
        for user in list(node.users):
            if user.op == "call_function" and user.target is operator.getitem:
                idx: Any = user.args[1]
                item: Any = out[idx]
                user.replace_all_uses_with(item)
                gm.graph.erase_node(user)
    elif node.users:
        out_node: Any = out
        node.replace_all_uses_with(out_node)
    if not node.users:
        gm.graph.erase_node(node)
    return kernel_names


def is_compiled_in_knob(knob: str) -> bool:
    """Returns True if the knob's value is built into a compiled package."""
    field = plan_pb2.Knobs.DESCRIPTOR.fields_by_name.get(knob)
    if field is None:
        raise KeyError(f"unknown knob {knob!r}")
    opts = field.GetOptions()
    ext: Any = plan_pb2.compiled_in
    if not opts.HasExtension(ext):
        raise ValueError(f"knob {knob!r} does not declare compiled_in")
    return bool(opts.Extensions[ext])


def _lowerable_kernel_sources() -> list[tuple[str, bytes]]:
    """Returns sorted (module_name, source_bytes) pairs for lowerable kernel modules outside triton_ops.

    Reads sibling ``_triton_kernel`` files through their module spec when not
    already imported so CPU-only hosts without Triton compute the exact same
    digest as CUDA hosts.
    """
    seen: dict[str, bytes] = {}
    for impls in plan.REGISTRY.values():
        for impl in impls:
            if not impl.lowerable:
                continue
            mod_name = getattr(impl.fn, "__module__", "")
            if not mod_name or mod_name in ("vxpu.ops", "vxpu.triton_ops") or mod_name in seen:
                continue
            mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
            seen[mod_name] = inspect.getsource(mod).encode()
            pkg = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
            if not pkg:
                continue
            kern_name = f"{pkg}._triton_kernel"
            if kern_name in seen:
                continue
            kern_mod = sys.modules.get(kern_name)
            if kern_mod is not None:
                seen[kern_name] = inspect.getsource(kern_mod).encode()
            else:
                spec = importlib.util.find_spec(kern_name)
                if spec is not None and spec.origin is not None and os.path.isfile(spec.origin):
                    with open(spec.origin, "rb") as f:
                        seen[kern_name] = f.read()
    util_name = "vxpu.kernels._triton_util"
    if any(name.startswith("vxpu.kernels.") for name in seen):
        util_mod = sys.modules.get(util_name) or importlib.import_module(util_name)
        seen[util_name] = inspect.getsource(util_mod).encode()
    return sorted(seen.items())


def kernel_digest() -> str:
    """Returns a 16-hex-digit SHA256 digest of triton_ops, all lowerable
    kernel implementation, shared Triton utility, and backing _triton_kernel
    modules, and the sorted in-segment knobs from effective_knobs()."""
    h = hashlib.sha256(inspect.getsource(triton_ops).encode())
    for mod_name, src in _lowerable_kernel_sources():
        h.update(f"\n# {mod_name}\n".encode())
        h.update(src)
    for name, value in sorted(plan.effective_knobs().items()):
        if value is not None and is_compiled_in_knob(name):
            h.update(f"{name}={value};".encode())
    return h.hexdigest()[:16]


_base_cache_dir: str | None = None
_memo_digest: str | None = None
_keyed_cache_dir: str | None = None


def key_cache_dir() -> str:
    """Point inductor's on-disk caches at a directory keyed by the Triton
    kernels' source and in-segment knobs. A lowered graph embeds the kernels,
    and inductor's caches did not notice when a kernel's source changed:
    they served the code compiled from the old source (#341). Under the
    directory the caches would have used, so TORCHINDUCTOR_CACHE_DIR still
    chooses where. Idempotent; returns the directory."""
    global _base_cache_dir, _memo_digest, _keyed_cache_dir
    if _base_cache_dir is None:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir
        base = os.path.abspath(os.environ.get("TORCHINDUCTOR_CACHE_DIR") or default_cache_dir())
        parent, name = os.path.split(base)
        if name.startswith("vxpu-kernels-") and len(name) == 29:
            try:
                int(name[13:], 16)
                base = parent
            except ValueError:
                pass
        _base_cache_dir = base
    digest = kernel_digest()
    if digest != _memo_digest:
        _memo_digest = digest
        _keyed_cache_dir = os.path.join(_base_cache_dir, f"vxpu-kernels-{digest}")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = _keyed_cache_dir
    assert _keyed_cache_dir is not None
    return _keyed_cache_dir


def _is_registered(op: str) -> bool:
    """Reports whether op has at least one registered implementation."""
    return bool(plan.REGISTRY.get(op))


def call_sites(
    gm: torch.fx.GraphModule,
) -> list[tuple[torch.fx.Node, plan_pb2.SiteRecord, Any, dict[str, Any]]]:
    """Extracts all vxpu call sites from gm in graph call order with their facts."""
    from . import kernels

    kernels.discover()
    results: list[tuple[torch.fx.Node, plan_pb2.SiteRecord, Any, dict[str, Any]]] = []
    for node in list(gm.graph.nodes):
        target = str(node.target)
        if node.op != "call_function" or not target.startswith("vxpu."):
            continue
        op = "vxpu::" + target.split(".")[1]
        site, layer = _site(node)
        sb = site_bytes(gm, node)
        shapes = None
        ctx: dict[str, Any] = {}
        args: Any = None
        if _is_registered(op) and not node.kwargs:
            try:
                args = _value(gm, node.args)
                _, shapes, ctx = ops.context(op, *args)
            except (_NoShapes, ops.NoTensorContextError):
                pass
        rows = ctx.get("rows")
        dtype_val = ctx.get("dtype")
        dtype_str = str(dtype_val).removeprefix("torch.") if dtype_val is not None else None
        sinkhorn_supp = None
        if "hc_mult" in ctx:
            from . import triton_ops

            sinkhorn_supp = triton_ops.hc_split_sinkhorn_supported(ctx["hc_mult"])
        record = plan_pb2.SiteRecord(
            op=op,
            site=site,
            node=node.name,
            shapes=shapes,
            layer=layer,
            bytes=sb,
            rows=rows,
            dtype=dtype_str,
            sinkhorn_supported=sinkhorn_supp,
        )
        results.append((node, record, args, ctx))
    return results


def _select_5d_layer_view(gm: torch.fx.GraphModule, arg: Any) -> tuple[torch.fx.Node, int, int] | None:
    """Returns (base_pool, layer_idx, num_layers) when arg selects dim 0 of a rank-5 base pool."""
    if not isinstance(arg, torch.fx.Node) or arg.op != "call_function" or arg.kwargs:
        return None
    if arg.target is torch.ops.aten.select.int and len(arg.args) == 3:
        base, dim, idx = arg.args
        if dim != 0:
            return None
    elif arg.target is operator.getitem and len(arg.args) == 2:
        base, idx = arg.args
    else:
        return None
    if not isinstance(base, torch.fx.Node) or base.op not in ("placeholder", "get_attr"):
        return None
    if isinstance(idx, bool) or not isinstance(idx, int):
        return None
    try:
        base_val = _value(gm, base)
    except _NoShapes:
        return None
    if not isinstance(base_val, torch.Tensor) or base_val.ndim != 5:
        return None
    num_layers = base_val.shape[0]
    if not isinstance(num_layers, int) or num_layers <= 0:
        return None
    layer_idx = idx + num_layers if idx < 0 else idx
    if layer_idx < 0 or layer_idx >= num_layers:
        return None
    return base, layer_idx, num_layers


def _rewrite_paged_kv_write_layer_views(gm: torch.fx.GraphModule) -> int:
    """Rewrites lowered paged_kv_write calls on 5D dim-0 select views to mutate the base 5D pools.

    PyTorch functionalization replaces a mutating Triton kernel on a non-zero-offset
    aten.select view with clone_preserve_strides and select_scatter. Inductor then
    lowers the as_strided copy to read past the end of the materialized single-layer
    buffer, which triggers CUDA_ERROR_ILLEGAL_ADDRESS. Rewriting the call to mutate
    the base 5D pool directly avoids view functionalization and keeps KV writes in place.
    """
    op_ns = getattr(torch.ops, "vxpu_triton", None)
    layer_op_packet = getattr(op_ns, "paged_kv_write_layer", None) if op_ns is not None else None
    layer_op = getattr(layer_op_packet, "default", None) if layer_op_packet is not None else None
    if layer_op is None:
        return 0
    rewritten = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or str(node.target) != "vxpu_triton.paged_kv_write.default":
            continue
        if node.kwargs or len(node.args) != 6:
            continue
        k_arg, v_arg, k_view, v_view, bt_arg, pos_arg = node.args
        k_match = _select_5d_layer_view(gm, k_view)
        v_match = _select_5d_layer_view(gm, v_view)
        if k_match is None or v_match is None:
            continue
        k_base, k_layer_idx, k_num_layers = k_match
        v_base, v_layer_idx, v_num_layers = v_match
        if k_layer_idx != v_layer_idx or k_num_layers != v_num_layers:
            continue
        with gm.graph.inserting_before(node):
            replacement = gm.graph.call_function(
                layer_op,
                (k_arg, v_arg, k_base, v_base, bt_arg, pos_arg, k_layer_idx),
            )
        replacement.meta = dict(node.meta)
        gm.graph.erase_node(node)
        for view_node in (k_view, v_view):
            if isinstance(view_node, torch.fx.Node) and not view_node.users:
                gm.graph.erase_node(view_node)
        rewritten += 1
    return rewritten


def lower(
    gm: torch.fx.GraphModule,
    plan: Any,
    *,
    reset_sites: bool = True,
    write_record: bool = True,
) -> dict[str, dict[str, dict[str, int]]]:
    """Rewrites vxpu op calls in gm into their selected lowerable implementations.

    Returns {op: {"lowered": {impl: n}, "kept": {impl: n}}} for the calls seen
    and recompiles gm when any call site is lowered. When reset_sites is true,
    clears plan.sites before recording call sites; when write_record is true,
    writes plan's kernel record after lowering."""
    if plan.device_type != "tpu":
        key_cache_dir()
    if reset_sites:
        plan.sites.clear()
    report = collections.defaultdict(lambda: {"lowered": collections.Counter(), "kept": collections.Counter()})
    target_device = "tpu" if plan.device_type == "tpu" else None
    for node, record, args, ctx in call_sites(gm):
        target = str(node.target)
        op = record.op
        if target in HOST_OPS:
            report[op]["kept"]["(host op)"] += 1
            record.source = "kept"
            record.why = "host op"
            plan.sites.append(record)
            continue
        if not _is_registered(op) or node.kwargs:
            report[op]["kept"]["(not lowerable)"] += 1
            record.source = "kept"
            record.why = "not lowerable"
            plan.sites.append(record)
            continue
        if args is None:
            report[op]["kept"]["(no shapes)"] += 1
            record.source = "kept"
            record.why = "no shapes"
            plan.sites.append(record)
            continue
        impl = ops.select(op, *args, plan=plan, device_type=target_device, lowering=True, site=record.site)
        record.shapes = plan.last_key
        record.source = plan.last_source
        record.chosen = impl.name
        if not impl.lowerable:
            report[op]["kept"][impl.name] += 1
            plan.sites.append(record)
            continue
        kernel_names = _inline(gm, node, implementation(op, impl), args)
        report[op]["lowered"][impl.name] += 1
        record.kernels.extend(kernel_names)
        plan.sites.append(record)
    rewritten_kv = _rewrite_paged_kv_write_layer_views(gm)
    if any(r["lowered"] for r in report.values()) or rewritten_kv:
        gm.graph.lint()
        gm.recompile()
    if write_record:
        plan.write_record()
    return {op: {k: dict(v) for k, v in r.items() if v} for op, r in report.items()}


REPORT_PREFIX = "lowered the dense segments' op calls: "


def describe(report):
    """One line for logs and plan notes."""
    parts = []
    for op, r in report.items():
        done = ", ".join(f"{n} {impl}" for impl, n in sorted(r.get("lowered", {}).items()))
        kept = ", ".join(f"{n} {impl}" for impl, n in sorted(r.get("kept", {}).items()))
        parts.append(f"{op.split('::')[1]}: " + "; ".join(x for x in (done and f"lowered {done}", kept and f"kept {kept}") if x))
    return REPORT_PREFIX + (" | ".join(parts) or "none")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI to emit the kernel catalog."""
    import argparse

    parser = argparse.ArgumentParser(description="Emit catalog of kernel bodies.")
    parser.add_argument("--catalog", default=None, help="output file path for KernelCatalog")
    parser.add_argument("--json", action="store_true", help="output as JSON instead of binary")
    args = parser.parse_args(argv)

    if args.catalog:
        is_json = args.catalog.lower().endswith(".json")
        if args.json and not is_json:
            parser.error(f"--json conflicts with output filename {args.catalog}: filename must end in .json")
        cat = plan.build_catalog()
        plan.write_catalog(args.catalog, cat, as_json=is_json or args.json)


if __name__ == "__main__":
    main()
