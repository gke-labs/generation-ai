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
    """Minimal torch_xla stand-in backed by CPU tensors for non-TPU CI."""

    def __init__(self) -> None:
        super().__init__("torch_xla")
        self.sync_calls: list[bool] = []

    def device(self, index: int | None = None) -> torch.device:
        del index
        return torch.device("cpu")

    def sync(self, wait: bool = False) -> None:
        self.sync_calls.append(wait)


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


if __name__ == "__main__":
    unittest.main()
