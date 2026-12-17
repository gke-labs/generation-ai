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

"""A graph split at its host ops, each dense segment compiled on its own.

A decode step of DeepSeek-V4.1-Flash is 26,000 small nodes with 42
places where the GPU must stop and wait for the host: the experts on
the CPU and the n-gram rows from a file (ops.py). Issued one node at a
time from Python the step is launch-bound; a CUDA graph would replay
the whole sequence at once, but a CUDA graph cannot contain host work,
and inductor's own partitioning did not keep these ops out of capture.

So the split is made here, explicitly: the exported GraphModule is cut
at every host-op node (torch.fx's split_module), the host ops stay
eager, and each dense segment between them is compiled separately (on
CUDA with CUDA graphs, one per segment). The segments are the same
boundaries an ahead-of-time compile (AOTInductor) or a runtime in
another language would use: segment, mailbox, segment.

The split is made from a graph already bound to the engine's caches:
split_module keeps every attribute read in the top-level graph, under
its original name, and passes the tensors to the segments as arguments.
The compiled segments need those addresses fixed, so the engine keeps
that one state bound and copies sessions in and out of it (Engine._bind)
rather than re-pointing the graph.
"""


from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
import os
from typing import TYPE_CHECKING, Any

import torch
from torch.fx.passes.split_module import split_module

if TYPE_CHECKING:
    from .plan import Plan
    from . import worker_server

HOST_OPS = ("vxpu.moe_experts.default", "vxpu.engram_rows.default")

from . import lower, plan_pb2, rehydrate, segment_runner, xla_runtime


def has_host_ops(gm: torch.fx.GraphModule) -> bool:
    """Reports whether gm contains any host-op nodes that force a segment split."""
    return any(
        n.op == "call_function" and str(n.target) in HOST_OPS
        for n in gm.graph.nodes
    )


def _populate_segment_placeholder_meta(
    split: torch.fx.GraphModule,
    host_set: set[str],
) -> None:
    """Copies get_attr tensor values into dense segment placeholders missing val meta."""
    for node in split.graph.nodes:
        if node.op != "call_module" or str(node.target) in host_set:
            continue
        sub = getattr(split, str(node.target))
        placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
        for ph, arg in zip(placeholders, node.args):
            if "val" not in ph.meta and isinstance(arg, torch.fx.Node) and arg.op == "get_attr":
                obj: Any = split
                for part in str(arg.target).split("."):
                    obj = getattr(obj, part)
                ph.meta["val"] = obj


def decode_segments(gm: torch.fx.GraphModule, plan, device="cpu"):
    """Splits a decode module at host ops with lowering applied for package compilation.

    Splitting runs before lowering so each dense segment keeps the exact same
    positional input order as apply_plan's unlowered split, even when a lowered
    op body reads its inputs in a different order than the original custom op.
    """
    rehydrate.strip_asserts(gm)
    if str(device).startswith("cuda"):
        import torch._inductor.config as inductor_config
        inductor_config.prologue_fusion = True
    split, host = split_at_host_ops(gm)
    host_set = set(host)
    _populate_segment_placeholder_meta(split, host_set)

    plan.sites.clear()
    combined: dict[str, dict[str, Any]] = {}
    for name, sub in segments_of(split):
        if name in host_set:
            continue
        report = lower.lower(sub, plan, reset_sites=False, write_record=False)
        for op, counts in report.items():
            entry = combined.setdefault(op, {"lowered": Counter(), "kept": Counter()})
            entry["lowered"].update(counts.get("lowered", {}))
            entry["kept"].update(counts.get("kept", {}))
        rehydrate.strip_asserts(sub)
    plan.write_record()
    msg = lower.describe(combined)
    print(f"[vxpu] {msg}", flush=True)
    plan.note(msg)
    return split, host



def functionalize_host_outputs(gm):
    """Make in-place ops on a host op's output out of place.

    The fork adds the shared expert into the routed experts' result in
    place (y += shared(x)); after a split that result is an input of the
    next segment, and a CUDA graph will not capture a graph that mutates
    its inputs, so every segment after an expert call ran uncaptured.
    The rewrite is exact: the out-of-place op computes the same values,
    and later readers of the original tensor read the new one, as they
    would have read the mutated one. That holds only for readers of the
    tensor itself: a view of it taken before the in-place op would keep
    the old values. So an output with such a view is left as it is (and
    reported): the segment that mutates it then runs uncaptured, which
    costs speed, never correctness. Returns the number of nodes rewritten."""
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    host = {n for n in gm.graph.nodes if n.op == "call_function" and str(n.target) in HOST_OPS}
    rewritten = 0
    for node in list(gm.graph.nodes):
        target = str(node.target)
        if not (node.op == "call_function" and target.startswith("aten.") and node.args
                and isinstance(node.args[0], torch.fx.Node) and node.args[0] in host):
            continue
        packet, overload = target.split(".")[1], target.split(".")[2]
        if not packet.endswith("_") or packet.endswith("__"):
            continue
        functional = getattr(getattr(torch.ops.aten, packet[:-1]), overload)
        base = node.args[0]
        early_views = [u for u in base.users if u is not node and order.get(u, -1) < order[node] and _aliases(u)]
        if early_views:
            print(f"[vxpu] left {node.name} in place: {base.name} has a view taken before it "
                  f"({early_views[0].name}); that segment will not be a CUDA graph", flush=True)
            continue
        with gm.graph.inserting_before(node):
            replacement = gm.graph.call_function(functional, node.args, node.kwargs)
        replacement.meta = dict(node.meta)
        node.replace_all_uses_with(replacement)
        for user in list(base.users):
            if user is not replacement and order.get(user, -1) > order[node]:
                user.replace_input_with(base, replacement)
        gm.graph.erase_node(node)
        rewritten += 1
    if rewritten:
        gm.graph.lint()
        gm.recompile()
    return rewritten


def _aliases(node):
    """Whether node's result aliases an input (a view), per its schema."""
    schema = getattr(node.target, "_schema", None) if node.op == "call_function" else None
    return schema is not None and any(r.alias_info is not None for r in schema.returns)


def split_at_host_ops(gm: torch.fx.GraphModule) -> tuple[torch.fx.GraphModule, list[str]]:
    """Cut gm at every host-op node. Returns (split GraphModule, names of
    the submodules that hold a host op and must stay eager)."""
    functionalize_host_outputs(gm)
    segment = 0
    part: dict[torch.fx.Node, int] = {}
    for node in gm.graph.nodes:
        if node.op == "call_function" and str(node.target) in HOST_OPS:
            part[node] = 2 * segment + 1  # a segment of its own
            segment += 1
        elif node.op in ("call_function", "call_method", "call_module"):
            part[node] = 2 * segment
    # a lifted parameter or buffer goes with its first user
    for node in gm.graph.nodes:
        if node.op == "get_attr":
            users = [u for u in node.users if u in part]
            part[node] = part[users[0]] if users else 0
    split = split_module(
        gm,
        gm,
        lambda n: part.get(n, 0),
        keep_original_order=True,
        keep_original_node_name=True,
    )
    host: list[str] = []
    for name, sub in segments_of(split):
        if isinstance(sub, torch.fx.GraphModule) and any(
            n.op == "call_function" and str(n.target) in HOST_OPS for n in sub.graph.nodes
        ):
            host.append(name)
    return split, host


def segments_of(split: torch.fx.GraphModule) -> list[tuple[str, torch.nn.Module]]:
    """The (name, segment module) children of a split module, in call order
    (its other children are the attribute holders split_module creates)."""
    out: list[tuple[str, torch.nn.Module]] = []
    for name, sub in split.named_children():
        if name.startswith("submod_") and isinstance(getattr(sub, "_orig_mod", sub), torch.fx.GraphModule):
            out.append((name, sub))
    return out


def call_host_ops_directly(sub):
    """In an eager host-op segment, call each host op's Python
    implementation instead of going through the dispatcher: the segment
    is never traced again, and torch.library's custom-op wrapper costs
    tens of microseconds a call, forty-odd calls a decode step (the
    plan's direct_host_ops; VXPU_DIRECT_HOST_OPS=0 keeps the dispatcher)."""
    from . import ops
    direct = {"vxpu.moe_experts.default": ops.moe_experts._init_fn,
              "vxpu.engram_rows.default": ops.engram_rows._init_fn}
    changed = False
    for node in sub.graph.nodes:
        if node.op == "call_function" and str(node.target) in direct:
            node.target = direct[str(node.target)]
            changed = True
    if changed:
        sub.recompile()


def _segment_run_name(run: int) -> str:
    try:
        return plan_pb2.SegmentRun.Name(run)
    except ValueError:
        return str(run)


def check_program(program: plan_pb2.Program, device: str, aoti_cache_dir: str) -> None:
    """Validates one program's segment run modes and verifies every required package is staged."""
    seen: set[str] = set()
    required: list[tuple[str, str]] = []
    is_cuda = str(device).startswith("cuda")
    is_xla = xla_runtime.is_xla_device_name(str(device))
    for seg in program.segments:
        name = seg.name
        if not name or name != name.strip():
            raise ValueError(f"plan segment has invalid name {name!r}")
        if name in seen:
            raise ValueError(f"plan names segment {name!r} more than once")
        seen.add(name)
        run = seg.run
        if run == plan_pb2.SEGMENT_RUN_PLAIN_TORCH:
            if seg.package_key:
                raise ValueError(
                    f"segment {name!r} runs as SEGMENT_RUN_PLAIN_TORCH but sets package_key {seg.package_key!r}"
                )
            continue
        if run == plan_pb2.SEGMENT_RUN_XLA:
            if not is_xla:
                raise ValueError(
                    f"segment {name!r} requires XLA compilation (SEGMENT_RUN_XLA) on non-XLA device {device!r}"
                )
            if seg.package_key:
                raise ValueError(
                    f"segment {name!r} runs as SEGMENT_RUN_XLA and must not set package_key {seg.package_key!r}"
                )
            continue
        if run in (plan_pb2.SEGMENT_RUN_PACKAGE, plan_pb2.SEGMENT_RUN_CAPTURED):
            if run == plan_pb2.SEGMENT_RUN_CAPTURED and not is_cuda:
                raise ValueError(
                    f"segment {name!r} requires CUDA graph capture (SEGMENT_RUN_CAPTURED) on non-CUDA device {device!r}"
                )
            if not (is_cuda or device == "cpu"):
                raise ValueError(
                    f"segment {name!r} requires a CPU or CUDA device for compiled AOTInductor package, got {device!r}"
                )
            from . import worker_server
            key = seg.package_key
            if not key or not worker_server.PACKAGE_KEY_RE.fullmatch(key):
                raise ValueError(f"segment {name!r} requires a valid package_key, got {key!r}")
            required.append((name, key))
            continue
        if run == plan_pb2.SEGMENT_RUN_JIT:
            raise ValueError(f"segment {name!r} requests SEGMENT_RUN_JIT, which the executor refuses")
        raise ValueError(f"segment {name!r} has unsupported run mode {_segment_run_name(run)}")

    if not required:
        return
    cache_dir = os.path.abspath(aoti_cache_dir)
    missing = [
        (name, key)
        for name, key in required
        if not os.path.isfile(os.path.join(cache_dir, f"{key}.pt2"))
    ]
    if missing:
        details = ", ".join(f"{name} ({key}.pt2)" for name, key in missing)
        raise FileNotFoundError(
            f"missing compiled package(s) in {cache_dir}: {details}; "
            "build the plan's packages first (for example, with 'vxpu plan packages --build')"
        )


def check_plan(plan_file: plan_pb2.PlanFile, device: str, aoti_cache_dir: str) -> None:
    """Validates every program in plan_file and verifies all required packages are staged."""
    seen_programs: set[str] = set()
    for prog in plan_file.programs:
        if prog.name:
            if prog.name in seen_programs:
                raise ValueError(f"plan names program {prog.name!r} more than once")
            seen_programs.add(prog.name)
        check_program(prog, device, aoti_cache_dir)


def _extract_host_segment(
    sub: torch.fx.GraphModule,
    seg_name: str,
) -> tuple[segment_runner.HostSegmentCallable, tuple[str, int]]:
    """Builds a recording host callable and external collection key for a host segment."""
    from . import ops

    placeholders = [n for n in sub.graph.nodes if n.op == "placeholder"]
    placeholder_index = {n: i for i, n in enumerate(placeholders)}
    host_nodes = [
        n for n in sub.graph.nodes
        if n.op == "call_function" and str(n.target) in HOST_OPS
    ]
    if len(host_nodes) != 1:
        raise ValueError(f"host segment {seg_name!r}: expected 1 host op node, found {len(host_nodes)}")
    node = host_nodes[0]
    target = str(node.target)
    if target == "vxpu.moe_experts.default":
        if len(node.args) != 4 or not isinstance(node.args[3], int):
            raise ValueError(f"host segment {seg_name!r}: unexpected moe_experts args {node.args!r}")
        arg_indices = [
            placeholder_index[a]
            for a in node.args[:3]
            if isinstance(a, torch.fx.Node) and a in placeholder_index
        ]
        if len(arg_indices) != 3:
            raise ValueError(f"host segment {seg_name!r}: moe_experts tensor args must be placeholders")
        i0, i1, i2 = arg_indices
        layer = node.args[3]

        def _call_moe(*args: torch.Tensor) -> segment_runner.HostCallResult:
            out, body, rows = ops.run_moe_experts(args[i0], args[i1], args[i2], layer)
            return segment_runner.HostCallResult(output=out, body=body, rows=rows)

        return _call_moe, ("experts", layer)

    if target == "vxpu.engram_rows.default":
        if len(node.args) != 2 or not isinstance(node.args[1], int):
            raise ValueError(f"host segment {seg_name!r}: unexpected engram_rows args {node.args!r}")
        arg_node = node.args[0]
        if not isinstance(arg_node, torch.fx.Node) or arg_node not in placeholder_index:
            raise ValueError(f"host segment {seg_name!r}: engram_rows indices arg must be a placeholder")
        i0 = placeholder_index[arg_node]
        table = node.args[1]

        def _call_engram(*args: torch.Tensor) -> segment_runner.HostCallResult:
            out, body, rows = ops.run_engram_rows(args[i0], table)
            return segment_runner.HostCallResult(output=out, body=body, rows=rows)

        return _call_engram, ("engram", table)

    raise ValueError(f"host segment {seg_name!r}: unsupported host op {target!r}")


TensorViewKey = tuple[torch.device, int, int, tuple[int, ...], tuple[int, ...], torch.dtype]


def tensor_view_key(tensor: torch.Tensor) -> TensorViewKey:
    """Returns a tensor view identity key shared across torch.nn.Parameter wrappers and aliases."""
    storage_ptr = tensor.untyped_storage().data_ptr()
    if storage_ptr == 0:
        storage_ptr = -id(tensor)
    return (
        tensor.device,
        storage_ptr,
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _bind_compiled_segment_runner(
    split: torch.fx.GraphModule,
    name: str,
    example_args: tuple[Any, ...],
    worker: worker_server.TensorWorkerServicer,
    worker_session_id: str,
    fn_handle: int,
    handle_by_view: dict[TensorViewKey, int],
    mutable_views: Collection[TensorViewKey],
) -> Callable[..., Any]:
    """Binds a compiled segment's static get_attr inputs to pinned worker handles."""
    call_node = next(
        node for node in split.graph.nodes if node.op == "call_module" and node.target == name
    )
    pinned_slots: list[int] = []
    dynamic_arg_indices: list[int] = []
    for arg_idx, (node_arg, ex) in enumerate(zip(call_node.args, example_args)):
        if not isinstance(ex, torch.Tensor):
            continue
        if isinstance(node_arg, torch.fx.Node) and node_arg.op == "get_attr":
            key = tensor_view_key(ex)
            handle = handle_by_view.get(key)
            if handle is None:
                handle = worker.register_tensor(
                    worker_session_id,
                    ex,
                    read_only=key not in mutable_views,
                    protect=True,
                )
                handle_by_view[key] = handle
            pinned_slots.append(handle)
        else:
            pinned_slots.append(0)
            dynamic_arg_indices.append(arg_idx)
    pinned_tuple = tuple(pinned_slots)
    dyn_tuple = tuple(dynamic_arg_indices)

    def _run(*call_args: Any) -> Any:
        return worker.call_compiled_function_local(
            worker_session_id,
            fn_handle,
            pinned_tuple,
            [call_args[i] for i in dyn_tuple],
        )

    return _run


def apply_plan(
    gm: torch.fx.GraphModule,
    program: plan_pb2.Program,
    device: str,
    aoti_cache_dir: str,
    worker: worker_server.TensorWorkerServicer,
    worker_session_id: str,
    *,
    direct: bool = True,
    plan: Plan | None = None,
    pinned_handles: Sequence[tuple[torch.Tensor, int]] = (),
    mutable_tensors: Sequence[torch.Tensor] = (),
) -> segment_runner.SegmentRunner:
    """Splits gm at host ops and builds a SegmentRunner strictly from program.segments."""
    check_program(program, device, aoti_cache_dir)
    rehydrate.strip_asserts(gm)
    attr_targets = {n.name: str(n.target) for n in gm.graph.nodes if n.op == "get_attr"}
    split, host = split_at_host_ops(gm)
    host_set = set(host)
    submodules: dict[str, torch.fx.GraphModule] = dict(segments_of(split))
    actual_names = set(submodules)
    planned = {seg.name: seg for seg in program.segments}

    omitted = sorted(actual_names - set(planned))
    if omitted:
        raise ValueError(f"plan omits segment(s): {', '.join(omitted)}")
    extra = sorted(set(planned) - actual_names)
    if extra:
        raise ValueError(f"plan names unknown segment(s): {', '.join(extra)}")
    for name in host:
        if planned[name].run != plan_pb2.SEGMENT_RUN_PLAIN_TORCH:
            raise ValueError(
                f"host segment {name!r} must run as SEGMENT_RUN_PLAIN_TORCH, got {_segment_run_name(planned[name].run)}"
            )

    has_captured = any(seg.run == plan_pb2.SEGMENT_RUN_CAPTURED for seg in program.segments)
    has_packaged = any(
        seg.run in (plan_pb2.SEGMENT_RUN_PACKAGE, plan_pb2.SEGMENT_RUN_CAPTURED)
        for seg in program.segments
    )
    has_xla = any(seg.run == plan_pb2.SEGMENT_RUN_XLA for seg in program.segments)
    pool: Any = torch.cuda.graph_pool_handle() if has_captured else None
    loaded = 0
    xla_compiled = 0
    handle_by_view: dict[TensorViewKey, int] = {}
    mutable_views: set[TensorViewKey] = set()

    if has_xla:
        _populate_segment_placeholder_meta(split, host_set)
        if plan is not None:
            plan.sites.clear()

    if has_packaged:
        from . import aoti
        aoti.clean_cache_strays(os.path.abspath(aoti_cache_dir))
        handle_by_view = {tensor_view_key(tensor): handle for tensor, handle in pinned_handles}
        mutable_views = {tensor_view_key(tensor) for tensor in mutable_tensors}

    callables: dict[str, segment_runner.SegmentCallable] = {}
    host_callables: dict[str, segment_runner.HostSegmentCallable] = {}
    host_keys: dict[str, tuple[str, int]] = {}
    for seg in program.segments:
        name = seg.name
        sub = submodules[name]
        if seg.run == plan_pb2.SEGMENT_RUN_PLAIN_TORCH:
            if name in host_set:
                host_callable, host_key = _extract_host_segment(sub, name)
                host_callables[name] = host_callable
                host_keys[name] = host_key
                if direct:
                    call_host_ops_directly(sub)
            callables[name] = sub
            continue

        if seg.run == plan_pb2.SEGMENT_RUN_XLA:
            if plan is not None:
                lower.lower(sub, plan, reset_sites=False, write_record=False)
                rehydrate.strip_asserts(sub)
            compiled: segment_runner.SegmentCallable = xla_runtime.compile_module(sub)
            setattr(split, name, compiled)
            callables[name] = compiled
            xla_compiled += 1
            continue

        from . import aoti
        args = aoti.example_args(split, name, sub, device)
        fn_handle = worker.load_compiled_function_local(
            worker_session_id,
            aoti_cache_dir,
            seg.package_key,
            name=name,
            protect=True,
        )
        runner = _bind_compiled_segment_runner(
            split,
            name,
            args,
            worker,
            worker_session_id,
            fn_handle,
            handle_by_view,
            mutable_views,
        )
        static = aoti.static_arguments(split, name)
        if seg.run == plan_pb2.SEGMENT_RUN_CAPTURED:
            wrapped: torch.nn.Module = aoti.GraphedSegment(name, sub, static, runner, pool, example_args=args)
        else:
            wrapped = aoti.Segment(name, sub, static, runner, example_args=args)
        setattr(split, name, wrapped)
        callables[name] = wrapped
        loaded += 1

    if has_xla and plan is not None:
        plan.write_record()
    if xla_compiled:
        print(
            f"[vxpu] OpenXLA segments: {xla_compiled} compiled",
            flush=True,
        )
    if loaded:
        print(
            f"[vxpu] AOTInductor segments: {loaded} loaded from the cache, 0 built",
            flush=True,
        )
    return segment_runner.build_segment_runner(
        split=split,
        program=program,
        callables=callables,
        submodules=submodules,
        attr_targets=attr_targets,
        loaded=loaded,
        host_callables=host_callables,
        host_keys=host_keys,
    )


def compile_prefill_xla(
    prefill_gm: torch.fx.GraphModule,
    *,
    direct: bool = True,
) -> Callable[..., Any]:
    """Compiles dense prefill segment(s) with OpenXLA without specializing dynamic sequence lengths."""
    rehydrate.strip_asserts(prefill_gm)
    if has_host_ops(prefill_gm):
        split, host = split_at_host_ops(prefill_gm)
        host_set = set(host)
        for name, sub in segments_of(split):
            if name in host_set:
                if direct:
                    call_host_ops_directly(sub)
                continue
            rehydrate.strip_asserts(sub)
            setattr(split, name, xla_runtime.compile_module(sub))
        return split
    return xla_runtime.compile_module(prefill_gm)
