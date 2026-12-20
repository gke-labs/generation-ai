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

"""Unit tests for logical-ATen FineGrainedFP8 routing on RemoteTensors."""

from __future__ import annotations

from collections.abc import Callable
from concurrent import futures
from types import SimpleNamespace
from typing import Any, cast
import unittest
from unittest import mock

import grpc
import torch
import torch.nn.functional as F
from transformers.integrations import finegrained_fp8 as ffp8
from transformers.integrations.moe import use_experts_implementation

from vxpu import remote, remote_fp8, worker_pb2, worker_pb2_grpc, worker_server


def _manual_seed(seed: int) -> None:
    fn: Callable[[int], object] = getattr(torch, "manual_seed")
    fn(seed)


def _experts_global_mapping() -> dict[str, Any]:
    return cast(dict[str, Any], getattr(ffp8.FP8ExpertsInterface, "_global_mapping"))


class _RecordingServicer(worker_server.TensorWorkerServicer):
    def __init__(self) -> None:
        super().__init__(default_device="cpu", keep_alive_s=0)
        self.define_ops: list[list[str]] = []
        self.call_count = 0

    def reset_records(self) -> None:
        if (sess := remote.active_session()) is not None:
            sess.flush_ops()
        self.define_ops.clear()
        self.call_count = 0

    def DefineFunction(
        self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.DefineFunctionResponse:
        self.define_ops.append([op.op for op in request.ops])
        return super().DefineFunction(request, context)

    def CallFunction(
        self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CallFunctionResponse:
        self.call_count += 1
        return super().CallFunction(request, context)


def _ref_dequant(weight: torch.Tensor, scale: torch.Tensor, block_size: tuple[int, int] | None) -> torch.Tensor:
    return remote_fp8._dequantize_fp8_weight(weight, scale, block_size, torch.bfloat16)  # pyright: ignore[reportPrivateUsage]


def _ref_moe(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_up_w: torch.Tensor,
    gate_up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
    block_size: tuple[int, int] | None,
) -> torch.Tensor:
    gu = _ref_dequant(gate_up_w, gate_up_s, block_size)
    dn = _ref_dequant(down_w, down_s, block_size)
    out = torch.zeros_like(hidden_states, dtype=torch.float32)
    for tok in range(hidden_states.size(0)):
        for k in range(top_k_index.size(1)):
            e = int(top_k_index[tok, k].item())
            h = F.linear(hidden_states[tok : tok + 1].to(torch.bfloat16), gu[e])
            gate, up = h.chunk(2, dim=-1)
            h = F.linear(F.silu(gate) * up, dn[e])
            out[tok] += (h.squeeze(0) * top_k_weights[tok, k].to(h.dtype)).float()
    return out.to(hidden_states.dtype)


class RemoteFP8Test(unittest.TestCase):
    servicer: _RecordingServicer
    server: grpc.Server
    router: str

    def setUp(self) -> None:
        self.servicer = _RecordingServicer()
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(self.servicer, self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.router = f"127.0.0.1:{port}"

    def tearDown(self) -> None:
        remote.disable()
        self.server.stop(0)

    def _assert_pure_aten(self) -> None:
        self.assertGreaterEqual(self.servicer.call_count, 1)
        self.assertTrue(self.servicer.define_ops)
        for ops in self.servicer.define_ops:
            self.assertTrue(ops)
            for op in ops:
                self.assertTrue(op.startswith("aten."), f"expected pure aten op, got {op}")

    def test_fp8_linear_block_and_per_tensor_eager_and_compiled(self) -> None:
        _manual_seed(0)
        cases: list[tuple[int, int, tuple[int, int] | None, bool]] = [
            (32, 64, (16, 16), False),
            (32, 64, (16, 16), True),
            (20, 28, (16, 16), True),
            (32, 64, None, False),
            (32, 64, None, True),
        ]
        with (
            mock.patch.object(ffp8, "load_finegrained_fp8_kernel", side_effect=AssertionError("hub kernel loaded")),
            remote.enable(router=self.router),
        ):
            for out_f, in_f, block_size, has_bias in cases:
                with self.subTest(out_f=out_f, in_f=in_f, block_size=block_size, has_bias=has_bias):
                    w_cpu = torch.randn(out_f, in_f).to(torch.float8_e4m3fn)
                    if block_size is None:
                        s_cpu = torch.tensor(0.75, dtype=torch.float32)
                    else:
                        sn = (out_f + block_size[0] - 1) // block_size[0]
                        sk = (in_f + block_size[1] - 1) // block_size[1]
                        s_cpu = torch.rand(sn, sk, dtype=torch.float32) + 0.5
                    b_cpu = torch.randn(out_f, dtype=torch.float32) if has_bias else None
                    x_cpu = torch.randn(3, 5, in_f, dtype=torch.bfloat16)
                    ref = F.linear(x_cpu, _ref_dequant(w_cpu, s_cpu, block_size), b_cpu.to(torch.bfloat16) if b_cpu is not None else None)

                    mod = ffp8.FP8Linear(in_f, out_f, block_size=block_size, has_bias=has_bias)
                    with torch.no_grad():
                        mod.weight = torch.nn.Parameter(w_cpu.to("cuda"), requires_grad=False)
                        mod.weight_scale_inv = torch.nn.Parameter(s_cpu.to("cuda"), requires_grad=False)
                        if b_cpu is not None:
                            mod.bias = torch.nn.Parameter(b_cpu.to("cuda"), requires_grad=False)
                    x = x_cpu.to("cuda")

                    y_eager = mod(x)
                    self.assertIsInstance(y_eager, remote.RemoteTensor)
                    torch.testing.assert_close(y_eager.cpu(), ref, atol=2e-2, rtol=2e-2)

                    torch.compiler.reset()
                    self.servicer.reset_records()
                    compiled = torch.compile(mod, fullgraph=True)
                    y_comp = compiled(x)
                    self.assertIsInstance(y_comp, remote.RemoteTensor)
                    self._assert_pure_aten()
                    torch.testing.assert_close(y_comp.cpu(), ref, atol=2e-1, rtol=2e-2)

    def test_fp8_experts_grouped_batched_and_eager_with_compile(self) -> None:
        _manual_seed(1)
        num_experts, hidden, inter, block_size = 4, 32, 16, (16, 16)
        cfg = SimpleNamespace(
            hidden_size=hidden,
            num_experts=num_experts,
            moe_intermediate_size=inter,
            hidden_act="silu",
            _experts_implementation="grouped_mm",
        )
        gu_w_cpu = (torch.randn(num_experts, 2 * inter, hidden) * 0.25).to(torch.float8_e4m3fn)
        gu_s_cpu = torch.rand(num_experts, (2 * inter) // 16, hidden // 16, dtype=torch.float32) + 0.5
        dn_w_cpu = (torch.randn(num_experts, hidden, inter) * 0.25).to(torch.float8_e4m3fn)
        dn_s_cpu = torch.rand(num_experts, hidden // 16, inter // 16, dtype=torch.float32) + 0.5
        x_cpu = torch.randn(5, hidden, dtype=torch.bfloat16) * 0.5
        # Leave expert 2 unused to exercise zero-token experts in grouped_mm.
        top_k_idx_cpu = torch.tensor([[0, 3], [1, 0], [3, 1], [0, 1], [3, 0]], dtype=torch.long)
        top_k_w_cpu = torch.softmax(torch.randn(5, 2, dtype=torch.float32), dim=-1)
        ref = _ref_moe(x_cpu, top_k_idx_cpu, top_k_w_cpu, gu_w_cpu, gu_s_cpu, dn_w_cpu, dn_s_cpu, block_size)

        with (
            mock.patch.object(ffp8, "load_finegrained_fp8_kernel", side_effect=AssertionError("hub kernel loaded")),
            remote.enable(router=self.router),
        ):
            experts_cls: Any = use_experts_implementation(
                experts_class=ffp8.FP8Experts,
                experts_interface=ffp8.ALL_FP8_EXPERTS_FUNCTIONS,
            )
            mod: Any = experts_cls(cfg, block_size=block_size)
            mod.gate_up_proj = torch.nn.Parameter(gu_w_cpu.to("cuda"), requires_grad=False)
            mod.gate_up_proj_scale_inv = torch.nn.Parameter(gu_s_cpu.to("cuda"), requires_grad=False)
            mod.down_proj = torch.nn.Parameter(dn_w_cpu.to("cuda"), requires_grad=False)
            mod.down_proj_scale_inv = torch.nn.Parameter(dn_s_cpu.to("cuda"), requires_grad=False)
            x = x_cpu.to("cuda")
            idx = top_k_idx_cpu.to("cuda")
            w = top_k_w_cpu.to("cuda")

            impls = ("eager", "grouped_mm", "batched_mm", "auto") if "auto" in _experts_global_mapping() else ("eager", "grouped_mm", "batched_mm")
            for impl in impls:
                with self.subTest(impl=impl):
                    cfg._experts_implementation = impl
                    y_eager = mod(x, idx, w)
                    self.assertIsInstance(y_eager, remote.RemoteTensor)
                    torch.testing.assert_close(y_eager.cpu(), ref, atol=5e-2, rtol=5e-2)

                    if impl in ("grouped_mm", "batched_mm"):
                        torch.compiler.reset()
                        self.servicer.reset_records()
                        compiled = torch.compile(mod, fullgraph=True)
                        y_comp = compiled(x, idx, w)
                        self.assertIsInstance(y_comp, remote.RemoteTensor)
                        self._assert_pure_aten()
                        torch.testing.assert_close(y_comp.cpu(), ref, atol=5e-2, rtol=5e-2)

    def test_fp8_grouped_linear_eager_and_compiled(self) -> None:
        _manual_seed(2)
        n_groups, out_per_group, in_f, block_size = 2, 16, 32, (16, 16)
        w_cpu = torch.randn(n_groups * out_per_group, in_f).to(torch.float8_e4m3fn)
        s_cpu = torch.rand((n_groups * out_per_group) // 16, in_f // 16, dtype=torch.float32) + 0.5
        x_cpu = torch.randn(3, n_groups, in_f, dtype=torch.bfloat16)
        w_ref = _ref_dequant(w_cpu, s_cpu, block_size).view(n_groups, out_per_group, in_f).transpose(1, 2)
        ref = torch.bmm(x_cpu.transpose(0, 1), w_ref).transpose(0, 1)

        with (
            mock.patch.object(ffp8, "load_finegrained_fp8_kernel", side_effect=AssertionError("hub kernel loaded")),
            remote.enable(router=self.router),
        ):
            mod = ffp8.FP8GroupedLinear(in_f, n_groups * out_per_group, n_groups=n_groups, block_size=block_size)
            mod.weight = torch.nn.Parameter(w_cpu.to("cuda"), requires_grad=False)
            mod.weight_scale_inv = torch.nn.Parameter(s_cpu.to("cuda"), requires_grad=False)
            x = x_cpu.to("cuda")

            y_eager = mod(x)
            self.assertIsInstance(y_eager, remote.RemoteTensor)
            torch.testing.assert_close(y_eager.cpu(), ref, atol=2e-1, rtol=5e-2)

            torch.compiler.reset()
            self.servicer.reset_records()
            y_comp = torch.compile(mod, fullgraph=True)(x)
            self._assert_pure_aten()
            torch.testing.assert_close(y_comp.cpu(), ref, atol=2e-1, rtol=5e-2)

    def test_hooks_scoped_to_session_and_local_tensors_passthrough(self) -> None:
        orig_linear = ffp8.fp8_linear
        orig_finegrained = ffp8.finegrained_fp8_linear
        orig_mapping = dict(_experts_global_mapping())
        called_local: list[str] = []

        def fake_kernel_loader() -> Any:
            called_local.append("loaded")
            raise ImportError("no local kernel")

        with mock.patch.object(ffp8, "load_finegrained_fp8_kernel", side_effect=fake_kernel_loader):
            with remote.enable(router=self.router):
                self.assertIsNot(ffp8.fp8_linear, orig_linear)
                self.assertIsNot(ffp8.finegrained_fp8_linear, orig_finegrained)
                self.assertIsNot(_experts_global_mapping()["grouped_mm"], orig_mapping["grouped_mm"])
                # Non-remote local tensors must pass through to stock transformers untouched.
                x_local = torch.randn(2, 16, dtype=torch.bfloat16)
                w_local = torch.randn(16, 16).to(torch.float8_e4m3fn)
                s_local = torch.ones(1, 1, dtype=torch.float32)
                if hasattr(ffp8, "_reference_fp8_linear"):
                    out_local = ffp8.finegrained_fp8_linear(x_local, w_local, s_local, [16, 16])
                    self.assertNotIsInstance(out_local, remote.RemoteTensor)
                else:
                    with self.assertRaises(ImportError):
                        ffp8.finegrained_fp8_linear(x_local, w_local, s_local, [16, 16])
                    self.assertEqual(called_local, ["loaded"])

        self.assertIs(ffp8.fp8_linear, orig_linear)
        self.assertIs(ffp8.finegrained_fp8_linear, orig_finegrained)
        self.assertEqual(_experts_global_mapping(), orig_mapping)

    def test_reuses_fork_reference_linear_when_present(self) -> None:
        calls: list[int] = []

        def fake_ref(
            x: torch.Tensor,
            w: torch.Tensor,
            s: torch.Tensor,
            block_size: object,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            calls.append(1)
            return F.linear(x, remote_fp8._dequantize_fp8_weight(w, s, cast(Any, block_size), x.dtype), bias)  # pyright: ignore[reportPrivateUsage]

        with (
            mock.patch.object(ffp8, "_reference_fp8_linear", fake_ref, create=True),
            remote.enable(router=self.router),
        ):
            x = torch.randn(2, 16, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(16, 16).to(torch.float8_e4m3fn).to("cuda")
            s = torch.ones(1, 1, dtype=torch.float32, device="cuda")
            out = ffp8.fp8_linear(x, w, s, [16, 16])
            self.assertIsInstance(out, remote.RemoteTensor)
            self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
