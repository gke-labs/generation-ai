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

"""Compiles native packages for the compiler service apart from serving engines.

The planner determines which compiled packages are needed on a machine kind.
Given a staged artifact, a plan, and the packages named by the planner,
compile_packages compiles those packages and saves each to <out_dir>/<key>.pt2.
"""

from collections.abc import Sequence
import os
import tempfile
from typing import Any, TypedDict

import torch
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from . import aoti, engine, lower, ops, plan as plan_mod, plan_pb2, rehydrate, segments, vxpu_pb2


class CompiledPackage(TypedDict):
    """The outcome of compiling one package."""
    name: str
    key: str
    path: str
    bytes: int


def compile_packages(
    artifact_dir: str,
    out_dir: str,
    packages: Sequence[plan_pb2.Package],
    plan: plan_mod.Plan,
    machine_kind: str,
    software_version: str,
    device: str = "cpu",
    parallel_builds: int | None = None,
    program_name: str = "decode.pt2",
) -> tuple[list[CompiledPackage], list[plan_pb2.CompileFailure]]:
    """Compiles the named packages from artifact_dir into out_dir.

    The task refuses packages it was not given enough to build:
    - unknown segments or host op segments
    - empty package names or keys
    - empty machine_kind or software_version
    """
    if not machine_kind or not machine_kind.strip():
        raise ValueError("machine_kind is required")
    if not software_version or not software_version.strip():
        raise ValueError("software_version is required")
    machine_kind = machine_kind.strip()
    software_version = software_version.strip()

    if not packages:
        raise ValueError("no packages specified to compile")

    pkg_map: dict[str, str] = {}
    for pkg in packages:
        name = pkg.name.strip()
        key = pkg.key.strip()
        if not name:
            raise ValueError("package has empty segment name")
        if not key:
            raise ValueError(f"package for segment {name!r} has empty key")
        pkg_map[name] = key

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    gm = engine.load_dense_decode_artifact(
        artifact_dir, plan, device=device, program_name=program_name, load_weights=False
    )
    split, host = segments.decode_segments(gm, plan, device=device)
    available_segments = dict(segments.segments_of(split))

    tasks: list[tuple[str, torch.fx.GraphModule, tuple[Any, ...]]] = []
    for name in pkg_map:
        if name not in available_segments:
            raise ValueError(f"cannot compile package: unknown segment {name!r}")
        if name in host:
            raise ValueError(f"cannot compile package: segment {name!r} is a host op")
        sub = available_segments[name]
        assert isinstance(sub, torch.fx.GraphModule)
        tasks.append((name, sub, aoti.example_args(split, name, sub, device)))

    pkg_cache = aoti.Packages(out_dir, parallel_builds=parallel_builds, packages=pkg_map)
    pkg_cache.build_all(tasks, allow_failures=True)

    results: list[CompiledPackage] = []
    failures: list[plan_pb2.CompileFailure] = []

    for name, key in pkg_map.items():
        if name in pkg_cache.failures:
            failures.append(
                plan_pb2.CompileFailure(
                    package=plan_pb2.Package(name=name, key=key),
                    machine_kind=machine_kind,
                    software_version=software_version,
                    reason=pkg_cache.failures[name],
                )
            )
            continue
        pt2_path = os.path.join(out_dir, f"{key}.pt2")
        if not os.path.exists(pt2_path):
            raise RuntimeError(f"expected package {pt2_path} was not built")
        size = os.path.getsize(pt2_path)
        results.append(CompiledPackage(name=name, key=key, path=pt2_path, bytes=size))
    return results, failures


def _validate_body_targets(
    targets: Sequence[vxpu_pb2.BodyCompileTarget],
    machine_kind: str,
    software_version: str,
) -> tuple[str, str, list[tuple[str, str, str]]]:
    """Validates compile_bodies inputs and returns trimmed metadata and target tuples."""
    if not machine_kind or not machine_kind.strip():
        raise ValueError("machine_kind is required")
    if not software_version or not software_version.strip():
        raise ValueError("software_version is required")
    if not targets:
        raise ValueError("no body targets specified to compile")

    validated: list[tuple[str, str, str]] = []
    for target in targets:
        op = target.op.strip()
        body = target.body.strip()
        node_name = target.node.strip()
        if not op:
            raise ValueError("body compile target has empty op")
        if not body:
            raise ValueError(f"body compile target for {op!r} has empty body")
        if not node_name:
            raise ValueError(f"body compile target for {op!r}/{body!r} has empty node")
        validated.append((op, body, node_name))
    return machine_kind.strip(), software_version.strip(), validated


def _concrete_dim(dim: Any) -> int:
    if isinstance(dim, torch.SymInt):
        hint = dim.node.hint
        return max(2, int(hint)) if isinstance(hint, int) else 2
    return int(dim)


def _build_body_module(
    fx_node: torch.fx.Node,
    op: str,
    impl: plan_mod.Impl,
    args: Any,
    device: str,
) -> tuple[torch.fx.GraphModule, tuple[torch.Tensor, ...], Any]:
    """Builds a standalone GraphModule, concrete tensor inputs, and unflattened call args for one body."""
    leaves, spec = pytree.tree_flatten(args)
    tensor_positions = [i for i, v in enumerate(leaves) if isinstance(v, torch.Tensor)]
    concrete_args = tuple(
        torch.zeros(
            tuple(_concrete_dim(d) for d in leaves[i].shape),
            dtype=leaves[i].dtype,
            device=device,
        )
        for i in tensor_positions
    )
    concrete_vals = list(leaves)
    for pos, tensor in zip(tensor_positions, concrete_args):
        concrete_vals[pos] = tensor
    concrete_call_args = pytree.tree_unflatten(concrete_vals, spec)

    if impl.lowerable:
        fn = lower.implementation(op, impl)

        def flat(*tensors: torch.Tensor) -> Any:
            vals = list(leaves)
            for pos, tensor in zip(tensor_positions, tensors):
                vals[pos] = tensor
            return fn(*pytree.tree_unflatten(vals, spec))

        with FakeTensorMode():
            fake_examples = [
                torch.empty(t.shape, dtype=t.dtype, device=t.device) for t in concrete_args
            ]
        traced = make_fx(flat, tracing_mode="fake")(*fake_examples)
        return traced, concrete_args, concrete_call_args

    if not callable(fx_node.target):
        raise ValueError(f"call site node {fx_node.name!r} target is not callable")
    graph = torch.fx.Graph()
    placeholders = [graph.placeholder(f"arg_{k}") for k in range(len(tensor_positions))]
    vals = list(leaves)
    for ph, pos in zip(placeholders, tensor_positions):
        vals[pos] = ph
    call_args = pytree.tree_unflatten(vals, spec)
    out = graph.call_function(fx_node.target, args=call_args)
    graph.output(out)
    return torch.fx.GraphModule(torch.nn.Module(), graph), concrete_args, concrete_call_args


def _compile_one_body(
    fx_node: torch.fx.Node,
    op: str,
    body: str,
    impl: plan_mod.Impl,
    args: Any,
    machine_kind: str,
    software_version: str,
    device: str,
    pt2_path: str,
) -> plan_pb2.BodyCompileOutcome:
    """Compiles one operator body in isolation and returns its BodyCompileOutcome.

    For lowerable bodies, this traces lower.implementation(op, impl) and
    compiles the resulting graph with AOTInductor. For non-lowerable bodies,
    AOTInductor only emits an opaque custom-op shim that does not inspect impl,
    so this first invokes impl.fn on the concrete inputs to verify the requested
    body itself loads and runs on device, then compiles the custom-op shim.
    """
    try:
        body_mod, concrete_args, concrete_call_args = _build_body_module(
            fx_node, op, impl, args, device
        )
        if not impl.lowerable:
            with torch.no_grad():
                ops.call(op, impl.fn, *concrete_call_args)
        aoti.build_segment_package(body_mod, concrete_args, pt2_path)
    except Exception as e:
        if aoti.is_toolchain_compile_error(e):
            return plan_pb2.BodyCompileOutcome(
                op=op,
                body=body,
                machine_kind=machine_kind,
                software_version=software_version,
                compiled=False,
                reason=str(e),
            )
        raise RuntimeError(f"compiling body {op}/{body} at {fx_node.name}: {e}") from e

    return plan_pb2.BodyCompileOutcome(
        op=op,
        body=body,
        machine_kind=machine_kind,
        software_version=software_version,
        compiled=True,
    )


def compile_bodies(
    artifact_dir: str,
    targets: Sequence[vxpu_pb2.BodyCompileTarget],
    plan: plan_mod.Plan,
    machine_kind: str,
    software_version: str,
    device: str = "cpu",
    program_name: str = "decode.pt2",
) -> list[plan_pb2.BodyCompileOutcome]:
    """Compiles each requested operator body in isolation on device.

    Returns one BodyCompileOutcome per requested target in request order.
    Reports toolchain compilation errors with compiled=False and the toolchain
    diagnostic in reason; raises ValueError for invalid targets and RuntimeError
    for unexpected non-toolchain errors.
    """
    machine_kind, software_version, validated = _validate_body_targets(
        targets, machine_kind, software_version
    )

    gm = engine.load_dense_decode_artifact(
        artifact_dir, plan, device=device, program_name=program_name, load_weights=False
    )
    rehydrate.strip_asserts(gm)
    lower.key_cache_dir()

    sites_by_node: dict[str, tuple[torch.fx.Node, plan_pb2.SiteRecord, Any]] = {}
    for fx_node, rec, args, _ctx in lower.call_sites(gm):
        sites_by_node[rec.node] = (fx_node, rec, args)

    outcomes: list[plan_pb2.BodyCompileOutcome] = []
    with tempfile.TemporaryDirectory(prefix="vxpu-compile-bodies-") as tmp_dir:
        for idx, (op, body, node_name) in enumerate(validated):
            if node_name not in sites_by_node:
                raise ValueError(f"cannot compile body {op!r}/{body!r}: unknown call site node {node_name!r}")
            fx_node, rec, args = sites_by_node[node_name]
            if str(fx_node.target) in segments.HOST_OPS:
                raise ValueError(f"cannot compile body {op!r}/{body!r}: {op!r} is a host op")
            if rec.op != op:
                raise ValueError(
                    f"cannot compile body {op!r}/{body!r}: node {node_name!r} invokes {rec.op!r}, not {op!r}"
                )
            if args is None:
                raise ValueError(f"cannot compile body {op!r}/{body!r}: node {node_name!r} has no tensor shapes")

            impl = next((cand for cand in plan_mod.REGISTRY.get(op, []) if cand.name == body), None)
            if impl is None:
                raise ValueError(f"cannot compile body {op!r}/{body!r}: unknown body {body!r} for {op!r}")

            pt2_path = os.path.join(tmp_dir, f"body_{idx}.pt2")
            outcomes.append(
                _compile_one_body(
                    fx_node, op, body, impl, args, machine_kind, software_version, device, pt2_path
                )
            )
    return outcomes
