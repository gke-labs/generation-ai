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

"""Unit tests for XLA/TPU lowering and compiled Engine serving."""

import json
import os
import sys
import tempfile
import unittest
from types import ModuleType
from typing import Any, cast
from unittest import mock

import torch

from . import export as export_mod
from . import lower, ops, plan, plan_pb2, segments, xla_runtime
from .engine import Engine, SamplingParams
from .fixtures import tiny_qwen3_moe


class _FakeTorchXLA(ModuleType):
    """Minimal torch_xla stand-in for non-TPU CI."""

    def __init__(
        self,
        events: list[str] | None = None,
        *,
        device_type: str = "cpu",
    ) -> None:
        super().__init__("torch_xla")
        self.sync_calls: list[bool] = []
        self._events = events
        self._device_type = device_type

    def device(self, index: int | None = None) -> torch.device:
        if self._events is not None:
            self._events.append("device")
        if self._device_type == "xla":
            return torch.device("xla", 0 if index is None else index)
        return torch.device(self._device_type)

    def sync(self, wait: bool = False) -> None:
        self.sync_calls.append(wait)


class _FakeTorchXLARuntime(ModuleType):
    """Minimal torch_xla.runtime stand-in for non-TPU SPMD tests."""

    def __init__(self, chip_count: int, events: list[str]) -> None:
        super().__init__("torch_xla.runtime")
        self._chip_count = chip_count
        self._events = events
        self.spmd_enabled = False

    def is_spmd(self) -> bool:
        return self.spmd_enabled

    def use_spmd(self) -> None:
        self.spmd_enabled = True
        self._events.append("use_spmd")

    def global_runtime_device_count(self) -> int:
        return self._chip_count


class _FakeMesh:
    """Records mesh arguments passed to torch_xla.distributed.spmd.Mesh."""

    def __init__(
        self,
        device_ids: Any,
        mesh_shape: tuple[int, ...],
        axis_names: tuple[str, ...],
    ) -> None:
        self.device_ids = list(device_ids)
        self.mesh_shape = mesh_shape
        self.axis_names = axis_names


class _FakeTorchXLASPMD(ModuleType):
    """Minimal torch_xla.distributed.spmd stand-in recording Mesh and sharding calls."""

    def __init__(self) -> None:
        super().__init__("torch_xla.distributed.spmd")
        self.meshes: list[_FakeMesh] = []
        self.global_mesh: _FakeMesh | None = None
        self.marks: list[tuple[int, _FakeMesh, tuple[str | None, ...]]] = []
        self.clears: list[int] = []

    def Mesh(
        self,
        device_ids: Any,
        mesh_shape: tuple[int, ...],
        axis_names: tuple[str, ...],
    ) -> _FakeMesh:
        mesh = _FakeMesh(device_ids, mesh_shape, axis_names)
        self.meshes.append(mesh)
        return mesh

    def set_global_mesh(self, mesh: _FakeMesh) -> None:
        self.global_mesh = mesh

    def get_global_mesh(self) -> _FakeMesh | None:
        return self.global_mesh

    def mark_sharding(
        self,
        tensor: torch.Tensor,
        mesh: _FakeMesh,
        partition_spec: tuple[str | None, ...],
    ) -> torch.Tensor:
        self.marks.append((id(tensor), mesh, partition_spec))
        return tensor

    def clear_sharding(self, tensor: torch.Tensor) -> None:
        self.clears.append(id(tensor))


def make_fake_spmd_modules(
    chip_count: int = 4,
    *,
    events: list[str] | None = None,
    device_type: str = "cpu",
) -> tuple[dict[str, ModuleType], _FakeTorchXLA, _FakeTorchXLARuntime, _FakeTorchXLASPMD]:
    """Builds a coordinated set of fake torch_xla modules for non-TPU SPMD tests."""
    ev = events if events is not None else []
    fake_xla = _FakeTorchXLA(events=ev, device_type=device_type)
    fake_runtime = _FakeTorchXLARuntime(chip_count=chip_count, events=ev)
    fake_spmd = _FakeTorchXLASPMD()
    fake_dist = ModuleType("torch_xla.distributed")
    setattr(fake_dist, "spmd", fake_spmd)
    setattr(fake_xla, "runtime", fake_runtime)
    setattr(fake_xla, "distributed", fake_dist)
    modules: dict[str, ModuleType] = {
        "torch_xla": fake_xla,
        "torch_xla.runtime": fake_runtime,
        "torch_xla.distributed": fake_dist,
        "torch_xla.distributed.spmd": fake_spmd,
    }
    return modules, fake_xla, fake_runtime, fake_spmd


def _tpu_4chip_sharding_plan() -> plan_pb2.ShardingPlan:
    """Returns a 4-chip 2x2 tensor-parallel ShardingPlan with representative rules."""
    return plan_pb2.ShardingPlan(
        strategy=plan_pb2.SHARDING_STRATEGY_TENSOR_PARALLEL,
        chip_count=4,
        topology="2x2",
        mesh_shape=[4],
        mesh_axes=["model"],
        tensor_parallel_degree=4,
        tensor_rules=[
            plan_pb2.TensorShardingRule(pattern="*.q_proj.weight", partition_spec=["model", ""]),
            plan_pb2.TensorShardingRule(pattern="*.o_proj.weight", partition_spec=["", "model"]),
            plan_pb2.TensorShardingRule(pattern="key_cache_*", partition_spec=["", "model", "", ""]),
            plan_pb2.TensorShardingRule(pattern="k_pool", partition_spec=["", "", "model", "", ""]),
        ],
    )


class _FusedAddRMSNormModule(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return ops.fused_add_rmsnorm(x, residual, self.weight, self.eps)


def _single_segment_xla_plan(decode_gm: torch.fx.GraphModule) -> plan_pb2.PlanFile:
    """Builds a single-segment SEGMENT_RUN_XLA PlanFile matching decode_gm's I/O."""
    attr_targets = {n.name: str(n.target) for n in decode_gm.graph.nodes if n.op == "get_attr"}
    segments_mod: Any = segments
    split, _ = cast(tuple[torch.fx.GraphModule, list[str]], segments_mod.split_at_host_ops(decode_gm))
    seg_list = cast(list[tuple[str, torch.fx.GraphModule]], segments_mod.segments_of(split))
    sub_name, sub = seg_list[0]
    reads: list[plan_pb2.Value] = []
    for ph in sub.graph.nodes:
        if ph.op != "placeholder":
            continue
        target = attr_targets.get(ph.name)
        if target is not None:
            reads.append(plan_pb2.Value(name=target, kind=plan_pb2.VALUE_KIND_RESIDENT, resident=target))
        else:
            reads.append(plan_pb2.Value(name=ph.name, kind=plan_pb2.VALUE_KIND_STEP_INPUT))
    out_node = next(n for n in reversed(list(sub.graph.nodes)) if n.op == "output")
    raw_outs: Any = out_node.args[0]
    out_nodes: list[torch.fx.Node] = (
        list(cast(tuple[torch.fx.Node, ...] | list[torch.fx.Node], raw_outs))
        if isinstance(raw_outs, (tuple, list))
        else [cast(torch.fx.Node, raw_outs)]
    )
    writes = [
        plan_pb2.Value(name=n.name, kind=plan_pb2.VALUE_KIND_STEP_OUTPUT)
        for n in out_nodes
    ]
    return plan_pb2.PlanFile(
        programs=[
            plan_pb2.Program(
                name="decode",
                graph="decode.pt2",
                segments=[
                    plan_pb2.Segment(
                        name=sub_name,
                        run=plan_pb2.SEGMENT_RUN_XLA,
                        reads=reads,
                        writes=writes,
                    )
                ],
            )
        ]
    )


class XLAServingTest(unittest.TestCase):
    """Verifies optional torch_xla loading, TPU lowering, and OpenXLA Engine serving."""

    def test_optional_torch_xla_import_and_tpu_lowering(self) -> None:
        with mock.patch.dict(sys.modules, {"torch_xla": None}):
            self.assertEqual(xla_runtime.resolve_device("cpu"), torch.device("cpu"))
            self.assertIsNone(xla_runtime.try_default_xla_device())
            with self.assertRaisesRegex(RuntimeError, "torch_xla is not installed"):
                xla_runtime.resolve_device("tpu")

        # Lowering under a TPU plan inlines core custom ops into pure PyTorch aten ops.
        _ = torch.Generator().manual_seed(0)
        x = torch.randn(1, 32, dtype=torch.bfloat16)
        residual = torch.randn(1, 32, dtype=torch.bfloat16)
        weight = torch.ones(32, dtype=torch.bfloat16)
        mod = _FusedAddRMSNormModule(weight, 1e-5).eval()
        want_y, want_res = mod(x, residual)

        gm = torch.export.export(mod, (x, residual)).module()
        tpu_plan = plan.Plan("tpu", triton_available=False)
        report = lower.lower(gm, tpu_plan)
        self.assertEqual(report["vxpu::fused_add_rmsnorm"]["lowered"]["reference"], 1)
        self.assertFalse(any("vxpu" in str(n.target) for n in gm.graph.nodes if n.op == "call_function"))
        got_y, got_res = cast(tuple[torch.Tensor, torch.Tensor], gm(x, residual))
        torch.testing.assert_close(got_y, want_y)
        torch.testing.assert_close(got_res, want_res)

        # CUDA-only Triton bodies in VXPU_PLAN_TABLE are refused on TPU plans.
        bad_table = json.dumps({"sites": [{"op": "vxpu::fused_add_rmsnorm", "impl": "gpu_triton"}]})
        bad_plan = plan.Plan("tpu", triton_available=False, given={"VXPU_PLAN_TABLE": bad_table})
        with self.assertRaises(plan.ConfigError):
            lower.lower(torch.export.export(mod, (x, residual)).module(), bad_plan)

    def test_engine_prefill_and_decode_on_tpu_with_xla_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = tiny_qwen3_moe.write_draft(os.path.join(td, "model"))
            art_dir = os.path.join(td, "artifact")
            _ = export_mod.export_artifact(model_dir, art_dir, max_cache_len=64)

            prompt = [1, 2, 3, 4, 5, 6]
            params = SamplingParams(do_sample=False)

            ref_eng: Any = Engine(art_dir, device="cpu")
            xla_pf = _single_segment_xla_plan(ref_eng._decode)
            ref_tokens = [
                tok
                for ev in ref_eng.generate(ref_eng.new_session(), prompt, 4, params)
                for tok in ev["token_ids"]
            ]

            if xla_runtime.try_default_xla_device() is not None:
                tpu_eng: Any = Engine(art_dir, device="tpu", plan=xla_pf)
                tpu_tokens = [
                    tok
                    for ev in tpu_eng.generate(tpu_eng.new_session(), prompt, 4, params)
                    for tok in ev["token_ids"]
                ]
                self.assertEqual(tpu_tokens, ref_tokens)
                return

            fake_xla = _FakeTorchXLA()
            compile_backends: list[str] = []

            def _fake_compile(mod: Any, *, backend: str = "inductor", **kwargs: Any) -> Any:
                compile_backends.append(backend)
                return mod

            with (
                mock.patch.dict(sys.modules, {"torch_xla": fake_xla}),
                mock.patch.object(torch, "compile", side_effect=_fake_compile),
            ):
                tpu_eng = Engine(art_dir, device="tpu", plan=xla_pf)
                self.assertEqual(tpu_eng.plan.device_type, "tpu")
                self.assertEqual(compile_backends, ["openxla", "openxla"])

                tpu_tokens = [
                    tok
                    for ev in tpu_eng.generate(tpu_eng.new_session(), prompt, 4, params)
                    for tok in ev["token_ids"]
                ]
                self.assertEqual(tpu_tokens, ref_tokens)
                self.assertGreaterEqual(len(fake_xla.sync_calls), 4)
                self.assertTrue(all(fake_xla.sync_calls))

            # Exercise multi-chip SPMD sharding over the same exported artifact and reference.
            spmd_pf = plan_pb2.PlanFile()
            spmd_pf.CopyFrom(xla_pf)
            spmd_pf.sharding.CopyFrom(_tpu_4chip_sharding_plan())

            events: list[str] = []
            spmd_modules, spmd_xla, _, fake_spmd = make_fake_spmd_modules(
                chip_count=4, events=events
            )
            compile_backends.clear()
            with (
                mock.patch.dict(sys.modules, spmd_modules),
                mock.patch.object(torch, "compile", side_effect=_fake_compile),
            ):
                from . import server as server_mod

                with mock.patch.object(torch.cuda, "is_available", return_value=False):
                    self.assertEqual(server_mod.default_device(), "tpu")
                # Detecting default TPU device must not initialize PJRT before activate_spmd.
                self.assertEqual(events, [])

                spmd_eng: Any = Engine(art_dir, device="tpu", plan=spmd_pf)
                self.assertEqual(events[:2], ["use_spmd", "device"])
                mesh = fake_spmd.meshes[0]
                self.assertEqual(
                    (mesh.device_ids, mesh.mesh_shape, mesh.axis_names),
                    ([0, 1, 2, 3], (4,), ("model",)),
                )
                self.assertIs(fake_spmd.global_mesh, mesh)
                self.assertEqual(compile_backends, ["openxla", "openxla"])

                # Every weight and KV tensor must be marked at most once during load.
                marked_ids = [tid for tid, _, _ in fake_spmd.marks]
                self.assertEqual(len(marked_ids), len(set(marked_ids)))
                specs_seen = {spec for _, _, spec in fake_spmd.marks}
                self.assertTrue(
                    {
                        ("model", None),
                        (None, "model"),
                        (None,),
                        (None, None, "model", None, None),
                        (None, None),
                    }.issubset(specs_seen)
                )
                self.assertEqual(
                    spmd_eng._sharding.shard_tensor("key_cache_0", torch.zeros(1, 4, 64, 16)),
                    (None, "model", None, None),
                )

                spmd_tokens = [
                    tok
                    for ev in spmd_eng.generate(spmd_eng.new_session(), prompt, 4, params)
                    for tok in ev["token_ids"]
                ]
                self.assertEqual(spmd_tokens, ref_tokens)
                self.assertGreaterEqual(len(spmd_xla.sync_calls), 5)

            bad_runtime = _FakeTorchXLARuntime(chip_count=2, events=[])
            with mock.patch.dict(
                sys.modules,
                {**spmd_modules, "torch_xla.runtime": bad_runtime},
            ):
                with self.assertRaisesRegex(RuntimeError, "requires 4 TPU chips"):
                    xla_runtime.activate_spmd(spmd_pf, "tpu")

    def test_spmd_sharding_plan_rules_and_device_guard(self) -> None:
        sp = _tpu_4chip_sharding_plan()
        pf = plan_pb2.PlanFile(sharding=sp)

        with mock.patch.dict(sys.modules, {"torch_xla": None}):
            self.assertIsNone(xla_runtime.check_sharding_plan(plan_pb2.PlanFile(), "cpu"))
            self.assertIsNotNone(xla_runtime.check_sharding_plan(pf, "tpu"))
            self.assertIsNotNone(xla_runtime.check_sharding_plan(pf, "tpu:0"))
            with self.assertRaisesRegex(ValueError, "requires an XLA/TPU device"):
                xla_runtime.check_sharding_plan(pf, "cpu")
            with self.assertRaisesRegex(ValueError, "requires an XLA/TPU device"):
                xla_runtime.check_sharding_plan(pf, "cuda")

        events: list[str] = []
        spmd_modules, _, _, fake_spmd = make_fake_spmd_modules(chip_count=4, events=events)
        with mock.patch.dict(sys.modules, spmd_modules):
            for bad_dev in ("tpu:1", "tpu:-1", "tpu:bad"):
                with self.assertRaises(ValueError):
                    xla_runtime.activate_spmd(pf, bad_dev)
            self.assertEqual(events, [])
            self.assertEqual(fake_spmd.meshes, [])

        self.assertEqual(
            xla_runtime.resolve_partition_spec(sp, "model.layers.0.self_attn.q_proj.weight", 2),
            ("model", None),
        )
        self.assertEqual(
            xla_runtime.resolve_partition_spec(sp, "model.layers.0.self_attn.o_proj.weight", 2),
            (None, "model"),
        )
        self.assertEqual(
            xla_runtime.resolve_partition_spec(sp, "key_cache_0", 4),
            (None, "model", None, None),
        )
        self.assertEqual(
            xla_runtime.resolve_partition_spec(sp, "k_pool", 5),
            (None, None, "model", None, None),
        )
        self.assertEqual(
            xla_runtime.resolve_partition_spec(sp, "model.norm.weight", 1),
            (None,),
        )
        with self.assertRaisesRegex(ValueError, "specifies 2 dimensions"):
            xla_runtime.resolve_partition_spec(sp, "model.layers.0.self_attn.q_proj.weight", 3)


if __name__ == "__main__":
    unittest.main()
