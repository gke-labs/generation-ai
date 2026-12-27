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

"""Unit tests for torch.compile(..., backend=vxpu.remote.backend)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent import futures
import copy
import gc
import logging
import operator
import subprocess
import sys
import threading
from typing import Any
import unittest
from unittest import mock

import grpc
import torch
from torch import nn
from torch._C._dynamo import eval_frame as _dynamo_eval_frame
from torch._dynamo import convert_frame as _dynamo_convert_frame
from torch._dynamo.utils import counters as _dynamo_counters
import torch._higher_order_ops as _higher_order_ops
import torch.nn.functional as F
from torch.utils._python_dispatch import (
    _get_current_dispatch_mode_stack,  # pyright: ignore[reportPrivateUsage]
)

from vxpu import ops as _vxpu_ops, remote, worker_pb2, worker_pb2_grpc, worker_server

del _vxpu_ops

_while_loop: Callable[..., Any] = getattr(_higher_order_ops, "while_loop")
_cond_op: Callable[..., Any] = getattr(torch, "cond")


def _backward(loss: torch.Tensor, gradient: torch.Tensor | None = None) -> None:
    fn: Callable[..., object] = getattr(loss, "backward")
    if gradient is None:
        fn()
    else:
        fn(gradient)


def _opt_step(opt: torch.optim.Optimizer) -> None:
    fn: Callable[[], object] = getattr(opt, "step")
    fn()


def _manual_seed(seed: int) -> None:
    fn: Callable[[int], object] = getattr(torch, "manual_seed")
    fn(seed)


@torch.library.custom_op("vxpu_test_unsupported::scale", mutates_args=())
def _unsupported_scale(t: torch.Tensor) -> torch.Tensor:
    return t * 4.0


def _unsupported_scale_fake(t: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(t)


_register_fake: Callable[[str, Callable[[torch.Tensor], torch.Tensor]], object] = getattr(
    torch.library, "register_fake"
)
_register_fake("vxpu_test_unsupported::scale", _unsupported_scale_fake)


class _CountingServicer(worker_server.TensorWorkerServicer):
    """Records RPC calls issued against an in-process TensorWorkerServicer."""

    def __init__(self) -> None:
        super().__init__(default_device="cpu", keep_alive_s=0)
        self.reject_define = False
        self.run_ops: list[str] = []
        self.define_ops: list[list[str]] = []
        self.define_compiles: list[bool] = []
        self.define_requests: list[worker_pb2.DefineFunctionRequest] = []
        self.call_handles: list[int] = []
        self.call_input_handles: list[list[int]] = []
        self.stream_call_input_handles: list[list[int]] = []
        self.freed_functions: list[int] = []
        self.put_count = 0
        self.get_count = 0

    def reset_counts(self) -> None:
        if (sess := remote.active_session()) is not None:
            sess.flush_ops()
        self.run_ops.clear()
        self.define_ops.clear()
        self.define_compiles.clear()
        self.define_requests.clear()
        self.call_handles.clear()
        self.call_input_handles.clear()
        self.stream_call_input_handles.clear()
        self.freed_functions.clear()
        self.put_count = 0
        self.get_count = 0

    def PutTensor(
        self, request: worker_pb2.PutTensorRequest, context: grpc.ServicerContext
    ) -> worker_pb2.PutTensorResponse:
        self.put_count += 1
        return super().PutTensor(request, context)

    def GetTensor(
        self, request: worker_pb2.GetTensorRequest, context: grpc.ServicerContext
    ) -> worker_pb2.GetTensorResponse:
        self.get_count += 1
        self.run_ops.extend(op.op for op in request.prefix_ops)
        return super().GetTensor(request, context)

    def RunOp(
        self, request: worker_pb2.RunOpRequest, context: grpc.ServicerContext
    ) -> worker_pb2.RunOpResponse:
        self.run_ops.append(request.op)
        return super().RunOp(request, context)

    def RunOps(
        self, request: worker_pb2.RunOpsRequest, context: grpc.ServicerContext
    ) -> worker_pb2.RunOpsResponse:
        self.run_ops.extend(op.op for op in request.ops)
        return super().RunOps(request, context)

    def DefineFunction(
        self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.DefineFunctionResponse:
        if self.reject_define:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "injected DefineFunction rejection")
        self.define_ops.append([op.op for op in request.ops])
        self.define_compiles.append(bool(request.compile))
        self.define_requests.append(request)
        return super().DefineFunction(request, context)

    def CallFunction(
        self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CallFunctionResponse:
        self.call_handles.append(int(request.handle))
        self.call_input_handles.append([int(h) for h in request.input_handles])
        self.run_ops.extend(op.op for op in request.prefix_ops)
        return super().CallFunction(request, context)

    def TensorStream(
        self,
        request_iterator: Any,
        context: grpc.ServicerContext,
    ) -> Any:
        def _iter() -> Any:
            for req in request_iterator:
                if req.WhichOneof("frame") == "call_function":
                    self.stream_call_input_handles.append([int(h) for h in req.call_function.input_handles])
                yield req

        yield from super().TensorStream(_iter(), context)

    def FreeFunctions(
        self, request: worker_pb2.FreeFunctionsRequest, context: grpc.ServicerContext
    ) -> worker_pb2.FreeFunctionsResponse:
        self.freed_functions.extend(int(h) for h in request.handles)
        return super().FreeFunctions(request, context)


def _make_while_loop_gm(
    cond_gm: torch.fx.GraphModule,
    body_gm: torch.fx.GraphModule,
    num_carried: int,
    num_additional: int = 0,
    *,
    mutated_arg_indices: str = "",
    sum_additional_idx: int | None = None,
) -> torch.fx.GraphModule:
    root_g = torch.fx.Graph()
    carried = tuple(root_g.placeholder(f"c{i}") for i in range(num_carried))
    additional = tuple(root_g.placeholder(f"a{i}") for i in range(num_additional))
    wl_kw: dict[str, Any] = {"mutated_arg_indices": mutated_arg_indices} if mutated_arg_indices else {}
    wl_node = root_g.call_function(
        torch.ops.higher_order.while_loop,
        (root_g.get_attr("cond_fn"), root_g.get_attr("body_fn"), carried, additional),
        wl_kw,
    )
    outs = [root_g.call_function(operator.getitem, (wl_node, i)) for i in range(num_carried)]
    if sum_additional_idx is not None:
        outs.append(root_g.call_method("sum", (additional[sum_additional_idx],), {"dim": 0}))
    root_g.output(tuple(outs))
    root_mod = nn.Module()
    root_mod.add_module("cond_fn", cond_gm)
    root_mod.add_module("body_fn", body_gm)
    return torch.fx.GraphModule(root_mod, root_g)


class TestRemoteCompileBackend(unittest.TestCase):
    """Verifies TorchDynamo lowering and replay through vxpu.remote.backend."""

    server: grpc.Server
    servicer: _CountingServicer
    address: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.servicer = _CountingServicer()
        cls.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(cls.servicer, cls.server)
        port = cls.server.add_insecure_port("127.0.0.1:0")
        cls.server.start()
        cls.address = f"127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop(grace=1)

    def setUp(self) -> None:
        remote.disable()
        torch.compiler.reset()
        self.servicer.reject_define = False
        self.servicer.reset_counts()

    def tearDown(self) -> None:
        remote.disable()
        torch.compiler.reset()

    def test_multi_op_module_vxpu_op_and_gc_cleanup(self) -> None:
        """Compiles functions, nn.Module MLP, SDPA, vxpu.rotary, and frees handles on GC."""
        gen = torch.Generator().manual_seed(0)
        with remote.enable(router=self.address, device="cpu") as sess:
            x = torch.randn(3, 8, generator=gen).to("cuda")
            w = torch.randn(8, 4, generator=gen).to("cuda")
            b = torch.randn(4, generator=gen).to("cuda")

            def multi_op(a: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
                return torch.relu(a @ weight + bias) * 0.5 + 1.0

            with torch.no_grad():
                want_fn = multi_op(x, w, b).cpu()

            self.servicer.reset_counts()
            compiled_fn = torch.compile(multi_op, backend=remote.backend)
            with torch.no_grad():
                got_1 = compiled_fn(x, w, b)
                got_2 = compiled_fn(x, w, b)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.define_ops), 1)
            self.assertEqual(len(self.servicer.call_handles), 2)
            torch.testing.assert_close(got_1.cpu(), want_fn)
            torch.testing.assert_close(got_2.cpu(), want_fn)

            mlp = nn.Sequential(
                nn.LayerNorm(8),
                nn.Linear(8, 16),
                nn.SiLU(),
                nn.Linear(16, 4),
            ).eval().to("cuda")
            with torch.no_grad():
                want_mlp = mlp(x).cpu()

            self.servicer.reset_counts()
            compiled_mlp = torch.compile(mlp, backend=remote.backend)
            with torch.no_grad():
                mlp_1 = compiled_mlp(x)
                mlp_2 = compiled_mlp(x)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.define_ops), 1)
            self.assertEqual(len(self.servicer.call_handles), 2)
            torch.testing.assert_close(mlp_1.cpu(), want_mlp)
            torch.testing.assert_close(mlp_2.cpu(), want_mlp)

            q = torch.randn(1, 2, 6, 8, device="cuda")
            k = torch.randn(1, 2, 6, 8, device="cuda")
            v = torch.randn(1, 2, 6, 8, device="cuda")

            def sdpa_and_factory(
                qq: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor
            ) -> torch.Tensor:
                attn = nn.functional.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
                return attn + torch.zeros((1, 2, 6, 8), device="cuda")

            with torch.no_grad():
                want_sdpa = sdpa_and_factory(q, k, v).cpu()

            self.servicer.reset_counts()
            compiled_sdpa = torch.compile(sdpa_and_factory, backend=remote.backend)
            with torch.no_grad():
                got_sdpa = compiled_sdpa(q, k, v)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertIn("aten.scaled_dot_product_attention.default", self.servicer.define_ops[0])
            torch.testing.assert_close(got_sdpa.cpu(), want_sdpa)

            rx = torch.randn(1, 4, 2, 8, device="cuda")
            angles = torch.randn(1, 4, 4)
            freqs = torch.polar(torch.ones_like(angles), angles).to("cuda")

            def rotary_fn(t: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
                return torch.ops.vxpu.rotary.default(t, f, False) + 1.0

            with torch.no_grad():
                want_rot = rotary_fn(rx, freqs).cpu()

            self.servicer.reset_counts()
            compiled_rot = torch.compile(rotary_fn, backend=remote.backend)
            with torch.no_grad():
                got_rot = compiled_rot(rx, freqs)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertIn("vxpu.rotary.default", self.servicer.define_ops[0])
            torch.testing.assert_close(got_rot.cpu(), want_rot)

            buf = torch.randn(3, 8, device="cuda")
            want_buf = buf.clone()
            with torch.no_grad():
                want_buf.add_(2.5)
                want_buf_cpu = want_buf.cpu()

            def add_inplace(t: torch.Tensor) -> torch.Tensor:
                return t.add_(2.5)

            self.servicer.reset_counts()
            compiled_inp = torch.compile(add_inplace, backend=remote.backend)
            with torch.no_grad():
                out_buf = compiled_inp(buf)
            self.assertIs(out_buf, buf)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 1)
            torch.testing.assert_close(buf.cpu(), want_buf_cpu)

            # Dropping compiled references and resetting Dynamo frees remote function handles.
            self.servicer.reset_counts()
            del compiled_fn, compiled_mlp, compiled_sdpa, compiled_rot, compiled_inp
            torch.compiler.reset()
            gc.collect()
            sess.flush_frees()
            self.assertGreaterEqual(len(self.servicer.freed_functions), 5)

    def test_control_flow_guards_graph_breaks_and_shape_changes(self) -> None:
        """Verifies .item() graph breaks, Python branch guards, and dynamic shape handling."""
        with remote.enable(router=self.address, device="cpu"):
            def item_branch(t: torch.Tensor) -> torch.Tensor:
                h = torch.relu(t + 0.5)
                if h.sum().item() > 5.0:
                    return h * 2.0 - 1.0
                return h * -3.0 + 2.0

            pos = torch.full((2, 4), 2.0, device="cuda")
            neg = torch.full((2, 4), -2.0, device="cuda")
            with torch.no_grad():
                want_pos = item_branch(pos).cpu()
                want_neg = item_branch(neg).cpu()

            self.servicer.reset_counts()
            compiled_item = torch.compile(item_branch, backend=remote.backend)
            with torch.no_grad():
                got_pos = compiled_item(pos)
                got_neg = compiled_item(neg)
            # Only the two .item() host scalar readbacks run via RunOp; tensor subgraphs use CallFunction.
            self.assertEqual(
                self.servicer.run_ops,
                ["aten._local_scalar_dense.default", "aten._local_scalar_dense.default"],
            )
            self.assertEqual(len(self.servicer.call_handles), 4)
            torch.testing.assert_close(got_pos.cpu(), want_pos)
            torch.testing.assert_close(got_neg.cpu(), want_neg)

            def flag_branch(t: torch.Tensor, flag: bool) -> torch.Tensor:
                if flag:
                    return torch.relu(t) + 1.0
                return torch.tanh(t) - 1.0

            x3 = torch.randn(3, 8, device="cuda")
            x5 = torch.randn(5, 8, device="cuda")
            x7 = torch.randn(7, 8, device="cuda")
            with torch.no_grad():
                w_t3 = flag_branch(x3, True).cpu()
                w_f3 = flag_branch(x3, False).cpu()
                w_t5 = flag_branch(x5, True).cpu()
                w_t7 = flag_branch(x7, True).cpu()

            self.servicer.reset_counts()
            compiled_flag = torch.compile(flag_branch, backend=remote.backend)
            with torch.no_grad():
                g_t3 = compiled_flag(x3, True)
                g_f3 = compiled_flag(x3, False)
                g_t5 = compiled_flag(x5, True)
                g_t7 = compiled_flag(x7, True)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 4)
            torch.testing.assert_close(g_t3.cpu(), w_t3)
            torch.testing.assert_close(g_f3.cpu(), w_f3)
            torch.testing.assert_close(g_t5.cpu(), w_t5)
            torch.testing.assert_close(g_t7.cpu(), w_t7)

            # 3D Linear lowers through aten.view with a symbolic batch dimension on shape change;
            # verify lowering falls back cleanly rather than baking a stale batch size.
            lin = nn.Linear(8, 4).eval().to("cuda")
            a2 = torch.randn(2, 3, 8, device="cuda")
            a4 = torch.randn(4, 3, 8, device="cuda")
            a6 = torch.randn(6, 3, 8, device="cuda")
            with torch.no_grad():
                wa2, wa4, wa6 = lin(a2).cpu(), lin(a4).cpu(), lin(a6).cpu()

            compiled_lin = torch.compile(lin, backend=remote.backend)
            with torch.no_grad():
                ga2 = compiled_lin(a2)
                ga4 = compiled_lin(a4)
                ga6 = compiled_lin(a6)
            torch.testing.assert_close(ga2.cpu(), wa2)
            torch.testing.assert_close(ga4.cpu(), wa4)
            torch.testing.assert_close(ga6.cpu(), wa6)

    def test_unsupported_ops_non_remote_mixed_session_fallbacks_and_autograd(self) -> None:
        """Falls back cleanly to eager for unsupported ops, CPU inputs, and mixed sessions, and compiles autograd."""
        with remote.enable(router=self.address, device="cpu"):
            x = torch.randn(2, 4, device="cuda")

            # 1. Worker rejection of DefineFunction falls back cleanly to eager.
            def add_relu(t: torch.Tensor) -> torch.Tensor:
                return torch.relu(t + 1.0)

            with torch.no_grad():
                want = add_relu(x).cpu()

            self.servicer.reject_define = True
            self.servicer.reset_counts()
            compiled_rejected = torch.compile(add_relu, backend=remote.backend)
            with torch.no_grad():
                got_rejected = compiled_rejected(x)
            torch.testing.assert_close(got_rejected.cpu(), want)
            self.assertEqual(self.servicer.call_handles, [])
            self.assertGreater(len(self.servicer.run_ops), 0)
            self.servicer.reject_define = False

            # 2. Unsupported FX op (non-tensor output or non-aten/vxpu namespace) falls back to eager.
            def eq_remote(a: torch.Tensor, b: torch.Tensor) -> bool:
                return torch.equal(a, b)

            self.servicer.reset_counts()
            compiled_eq = torch.compile(eq_remote, backend=remote.backend)
            with torch.no_grad():
                self.assertTrue(compiled_eq(x, x))
                self.assertFalse(compiled_eq(x, x + 1.0))
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            self.assertIn("aten.equal.default", self.servicer.run_ops)

            def use_unsupported(t: torch.Tensor) -> torch.Tensor:
                return _unsupported_scale(t) + 1.0

            self.servicer.reset_counts()
            compiled_unsup = torch.compile(use_unsupported, backend=remote.backend)
            with torch.no_grad(), self.assertRaises(grpc.RpcError):
                compiled_unsup(x)
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])

            # 3. Host transfer inside graph falls back cleanly to eager.
            def to_cpu_add(t: torch.Tensor) -> torch.Tensor:
                return t.cpu() + 2.0

            with torch.no_grad():
                want_cpu = to_cpu_add(x)

            self.servicer.reset_counts()
            compiled_host = torch.compile(to_cpu_add, backend=remote.backend)
            with torch.no_grad():
                got_host = compiled_host(x)
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            torch.testing.assert_close(got_host, want_cpu)

            # 4. Non-remote (CPU) tensors fall back cleanly without RPCs.
            cpu_x = torch.randn(2, 4)
            self.servicer.reset_counts()
            compiled_cpu = torch.compile(add_relu, backend=remote.backend)
            with torch.no_grad():
                got_cpu = compiled_cpu(cpu_x)
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            self.assertEqual(self.servicer.run_ops, [])
            torch.testing.assert_close(got_cpu, torch.relu(cpu_x + 1.0))

            # 5. Grad-enabled inputs compile both forward and backward via AOTAutograd.
            def sum_scaled(t: torch.Tensor) -> torch.Tensor:
                return (t * 3.0).sum()

            gx = torch.randn(2, 4, device="cuda", requires_grad=True)
            self.servicer.reset_counts()
            compiled_grad = torch.compile(sum_scaled, backend=remote.backend)
            loss = compiled_grad(gx)
            _backward(loss)
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            assert gx.grad is not None
            torch.testing.assert_close(gx.grad.cpu(), torch.full((2, 4), 3.0))

            # 6. Mixed-session inputs fall back cleanly instead of mis-executing.
            def add_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return a + b

            other_sess = remote.RemoteSession(self.address, "cpu", "", "", 30.0)
            try:
                other_t = other_sess.put_tensor(torch.ones(2, 4))
                self.servicer.reset_counts()
                compiled_mixed = torch.compile(add_pair, backend=remote.backend)
                with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "different sessions"):
                    compiled_mixed(x, other_t)
                self.assertEqual(self.servicer.define_ops, [])
                self.assertEqual(self.servicer.call_handles, [])
            finally:
                other_sess.close()

    def test_captured_grad_params_inplace_capture_host_rpc_leaks_and_autocast(self) -> None:
        """Covers lifted grad params, unlifted get_attr fallback, in-place captures, RPC leaks, and autocast."""
        with remote.enable(router=self.address, device="cpu"):
            # 1. Module parameters with requires_grad=True under torch.compile compile both
            # forward and backward via AOTAutograd even when input x.requires_grad=False.
            x = torch.randn(2, 4, device="cuda")
            lin = nn.Linear(4, 2).to("cuda")
            self.servicer.reset_counts()
            compiled_lin = torch.compile(lin, backend=remote.backend)
            out_lin = compiled_lin(x)
            self.assertTrue(out_lin.requires_grad)
            _backward(out_lin.sum())
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            assert lin.weight.grad is not None
            torch.testing.assert_close(
                lin.weight.grad.cpu(),
                x.cpu().sum(dim=0, keepdim=True).expand(2, 4),
            )

            # Direct get_attr parameter inside an FX GraphModule also falls back when grad is enabled.
            class _GetAttrParam(nn.Module):
                def __init__(self, weight: torch.Tensor) -> None:
                    super().__init__()
                    self.weight = nn.Parameter(weight, requires_grad=True)

                def forward(self, t: torch.Tensor) -> torch.Tensor:
                    return t + self.weight

            w_param = torch.randn(2, 4, device="cuda")
            gm_param = torch.fx.symbolic_trace(_GetAttrParam(w_param))
            self.servicer.reset_counts()
            lowered_param = remote.backend(gm_param, [x])
            self.assertEqual(self.servicer.define_ops, [])
            out_param = lowered_param(x)
            self.assertTrue(out_param.requires_grad)
            _backward(out_param.sum())
            assert gm_param.weight.grad is not None
            torch.testing.assert_close(gm_param.weight.grad.cpu(), torch.ones(2, 4))

            # 2. In-place mutation of a captured real RemoteTensor (get_attr) preserves identity
            # and updates slot_refs so subsequent get_attr reads in the same graph see the mutated value.
            class _BufHolder(nn.Module):
                buf: torch.Tensor

                def __init__(self, buf: torch.Tensor) -> None:
                    super().__init__()
                    self.register_buffer("buf", buf)

            buf_init = torch.ones(2, 4, device="cuda")
            delta = torch.full((2, 4), 1.5, device="cuda")
            fx_graph = torch.fx.Graph()
            n_delta = fx_graph.placeholder("delta")
            n_buf0 = fx_graph.get_attr("buf")
            n_add = fx_graph.call_method("add_", (n_buf0, n_delta))
            n_buf1 = fx_graph.get_attr("buf")
            n_mul = fx_graph.call_function(operator.mul, (n_buf1, 2.0))
            fx_graph.output((n_add, n_mul))
            gm_buf = torch.fx.GraphModule(_BufHolder(buf_init), fx_graph)

            self.servicer.reset_counts()
            compiled_buf = remote.backend(gm_buf, [delta])
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.define_ops), 1)
            with torch.no_grad():
                out_b1, out_s1 = compiled_buf(delta)
                out_b2, out_s2 = compiled_buf(delta)
            self.assertIs(out_b1, buf_init)
            self.assertIs(out_b2, buf_init)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 2)
            torch.testing.assert_close(out_s1.cpu(), torch.full((2, 4), 5.0))
            torch.testing.assert_close(out_s2.cpu(), torch.full((2, 4), 8.0))
            torch.testing.assert_close(buf_init.cpu(), torch.full((2, 4), 4.0))

            # 3. No live PutTensor or GetTensor RPCs leak during tracing or backend lowering.
            def add_const_tensor(t: torch.Tensor) -> torch.Tensor:
                return t + torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")

            with torch.no_grad():
                want_const = add_const_tensor(x).cpu()

            # Direct lowering of an FX graph containing constant torch.tensor(..., device="cuda")
            # lowers to aten.tensor.default and issues 0 PutTensors.
            const_graph = torch.fx.Graph()
            n_t = const_graph.placeholder("t")
            n_c = const_graph.call_function(torch.tensor, ([1.0, 2.0, 3.0, 4.0],), {"device": "cuda"})
            n_sum = const_graph.call_function(operator.add, (n_t, n_c))
            const_graph.output(n_sum)
            gm_const = torch.fx.GraphModule(nn.Module(), const_graph)
            self.servicer.reset_counts()
            with torch.no_grad():
                lowered_const = remote.backend(gm_const, [x])
            self.assertEqual(self.servicer.define_ops, [["aten.tensor.default", "aten.add.Tensor"]])
            self.assertEqual(self.servicer.put_count, 0)
            self.assertEqual(self.servicer.get_count, 0)
            with torch.no_grad():
                torch.testing.assert_close(lowered_const(x).cpu(), want_const)
            self.assertEqual(self.servicer.put_count, 0)

            # Direct lowering of a non-lowerable host constructor (torch.as_tensor) aborts with 0 PutTensors.
            as_tensor_graph = torch.fx.Graph()
            n_at_t = as_tensor_graph.placeholder("t")
            n_at_c = as_tensor_graph.call_function(torch.as_tensor, ([1.0, 2.0, 3.0, 4.0],), {"device": "cuda"})
            n_at_sum = as_tensor_graph.call_function(operator.add, (n_at_t, n_at_c))
            as_tensor_graph.output(n_at_sum)
            gm_as_tensor = torch.fx.GraphModule(nn.Module(), as_tensor_graph)
            self.servicer.reset_counts()
            with torch.no_grad():
                lowered_as_tensor = remote.backend(gm_as_tensor, [x])
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.put_count, 0)
            self.assertEqual(self.servicer.get_count, 0)
            with torch.no_grad():
                torch.testing.assert_close(lowered_as_tensor(x).cpu(), want_const)

            # Under torch.compile, torch.tensor(..., device="cuda") graph-breaks cleanly:
            # exactly one PutTensor for runtime execution, zero during tracing/lowering.
            self.servicer.reset_counts()
            compiled_const = torch.compile(add_const_tensor, backend=remote.backend)
            with torch.no_grad():
                got_const = compiled_const(x)
            self.assertEqual(self.servicer.put_count, 1)
            self.assertEqual(self.servicer.get_count, 0)
            torch.testing.assert_close(got_const.cpu(), want_const)

            for method_name, method_args in (("cpu", ()), ("to", ("cpu",))):
                cpu_graph = torch.fx.Graph()
                cpu_graph.placeholder("t")
                n_b = cpu_graph.get_attr("buf")
                n_host = cpu_graph.call_method(method_name, (n_b, *method_args))
                n_out = cpu_graph.call_function(operator.add, (n_host, 1.0))
                cpu_graph.output(n_out)
                gm_cpu_read = torch.fx.GraphModule(_BufHolder(buf_init), cpu_graph)
                self.servicer.reset_counts()
                with torch.no_grad():
                    lowered_cpu_read = remote.backend(gm_cpu_read, [x])
                self.assertEqual(self.servicer.define_ops, [])
                self.assertEqual(self.servicer.put_count, 0)
                self.assertEqual(self.servicer.get_count, 0)
                with torch.no_grad():
                    torch.testing.assert_close(lowered_cpu_read(x), buf_init.cpu() + 1.0)

            # 4. CUDA autocast dtype matches between Dynamo tracing (branches on y.dtype) and lowering.
            w_ac = torch.randn(4, 4, device="cuda")
            b_ac = torch.randn(4, device="cuda")
            other_ac = torch.randn(2, 4, device="cuda")

            def autocast_branch(
                a: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, other: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                y = nn.functional.linear(a, weight, bias)
                if y.dtype == torch.bfloat16:
                    combined = y + other.to(y.dtype)
                else:
                    combined = y * 100.0
                probs = nn.functional.softmax(combined, dim=-1)
                return combined, probs

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                want_comb, want_probs = autocast_branch(x, w_ac, b_ac, other_ac)
                want_comb_cpu, want_probs_cpu = want_comb.cpu(), want_probs.cpu()

            self.servicer.reset_counts()
            compiled_ac = torch.compile(autocast_branch, backend=remote.backend, fullgraph=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                got_comb, got_probs = compiled_ac(x, w_ac, b_ac, other_ac)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.define_ops), 1)
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertEqual(got_comb.dtype, torch.bfloat16)
            self.assertEqual(got_probs.dtype, torch.float32)
            torch.testing.assert_close(got_comb.cpu(), want_comb_cpu)
            torch.testing.assert_close(got_probs.cpu(), want_probs_cpu)

    def test_aot_autograd_lora_adamw_training_and_mutations(self) -> None:
        """Verifies AOTAutograd LoRA+MLP AdamW training parity, buffer/param mutations, and CallFunction replay."""

        class _LoRAMLP(nn.Module):
            step_count: torch.Tensor
            running_mean: torch.Tensor

            def __init__(self) -> None:
                super().__init__()
                self.base = nn.Linear(8, 8)
                for p in self.base.parameters():
                    p.requires_grad_(False)
                self.lora_a = nn.Parameter(torch.randn(4, 8) * 0.1)
                self.lora_b = nn.Parameter(torch.randn(8, 4) * 0.05)
                self.norm = nn.LayerNorm(8)
                self.head = nn.Linear(8, 4)
                self.register_buffer("step_count", torch.zeros(1))
                self.register_buffer("running_mean", torch.zeros(8))

            def forward(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                self.step_count.add_(1.0)
                h = self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)
                self.running_mean.mul_(0.9).add_(h.detach().mean(dim=0), alpha=0.1)
                logits = self.head(F.silu(self.norm(h)))
                return F.cross_entropy(logits, targets)

        with remote.enable(router=self.address, device="cpu") as sess:
            _manual_seed(7)
            base_cpu = _LoRAMLP()
            eager_m = copy.deepcopy(base_cpu).to("cuda")
            comp_m = copy.deepcopy(base_cpu).to("cuda")
            compiled = torch.compile(comp_m, backend=remote.backend)
            opt_eager = torch.optim.AdamW([p for p in eager_m.parameters() if p.requires_grad], lr=1e-2)
            opt_comp = torch.optim.AdamW([p for p in comp_m.parameters() if p.requires_grad], lr=1e-2)
            batches = [
                (torch.randn(4, 8, device="cuda"), torch.randint(0, 4, (4,), device="cuda"))
                for _ in range(4)
            ]

            for step, (x, targets) in enumerate(batches):
                opt_eager.zero_grad()
                loss_e = eager_m(x, targets)
                _backward(loss_e)
                eager_grads = {
                    name: p.grad.cpu().clone()
                    for name, p in eager_m.named_parameters()
                    if p.requires_grad and p.grad is not None
                }
                _opt_step(opt_eager)

                opt_comp.zero_grad()
                self.servicer.reset_counts()
                loss_c = compiled(x, targets)
                fw_calls = len(self.servicer.call_handles)
                fw_run_ops = list(self.servicer.run_ops)
                _backward(loss_c)
                bw_calls = len(self.servicer.call_handles) - fw_calls
                bw_run_ops = self.servicer.run_ops[len(fw_run_ops) :]

                self.assertEqual(len(self.servicer.define_ops), 2 if step == 0 else 0)
                self.assertEqual(fw_calls, 1)
                self.assertEqual(bw_calls, 1)
                self.assertEqual(fw_run_ops, [])
                # Only the implicit scalar 1.0 seed from loss.backward() runs outside CallFunction.
                self.assertEqual(bw_run_ops, ["aten.ones_like.default"])
                torch.testing.assert_close(loss_c.cpu(), loss_e.cpu())
                del loss_c
                for name, p in comp_m.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None
                        torch.testing.assert_close(p.grad.cpu(), eager_grads[name])
                torch.testing.assert_close(comp_m.step_count.cpu(), eager_m.step_count.cpu())
                torch.testing.assert_close(comp_m.running_mean.cpu(), eager_m.running_mean.cpu())
                _opt_step(opt_comp)

            for (_, p_e), (_, p_c) in zip(eager_m.named_parameters(), comp_m.named_parameters(), strict=True):
                torch.testing.assert_close(p_c.cpu(), p_e.cpu())

            # In-place detached parameter mutation inside a compiled training forward pass.
            class _ParamMut(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.lin = nn.Linear(4, 2)

                def forward(self, a: torch.Tensor) -> torch.Tensor:
                    self.lin.weight.detach().mul_(0.99)
                    return self.lin(a).sum()

            pm_cpu = _ParamMut()
            pm_e = copy.deepcopy(pm_cpu).to("cuda")
            pm_c = copy.deepcopy(pm_cpu).to("cuda")
            x_pm = torch.randn(3, 4, device="cuda")
            loss_pm_e = pm_e(x_pm)
            _backward(loss_pm_e)
            compiled_pm = torch.compile(pm_c, backend=remote.backend)
            self.servicer.reset_counts()
            loss_pm_c = compiled_pm(x_pm)
            _backward(loss_pm_c)
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            torch.testing.assert_close(loss_pm_c.cpu(), loss_pm_e.cpu())
            torch.testing.assert_close(pm_c.lin.weight.cpu(), pm_e.lin.weight.cpu())
            assert pm_e.lin.weight.grad is not None and pm_c.lin.weight.grad is not None
            torch.testing.assert_close(pm_c.lin.weight.grad.cpu(), pm_e.lin.weight.grad.cpu())

            # Cleanup frees compiled forward and backward handles on the worker.
            self.servicer.reset_counts()
            del compiled, compiled_pm, loss_pm_c
            torch.compiler.reset()
            gc.collect()
            sess.flush_frees()
            self.assertGreaterEqual(len(self.servicer.freed_functions), 2)

    def test_aot_autograd_graph_breaks_autocast_tangents_and_fallbacks(self) -> None:
        """Verifies training graph breaks, guards, autocast bf16, non-contiguous tangents, and fallbacks."""
        with remote.enable(router=self.address, device="cpu"):
            # 1. Data-dependent .item() graph break and Python branch guard with requires_grad=True.
            def branch_train(a: torch.Tensor, w: torch.Tensor, flag: bool) -> torch.Tensor:
                h = torch.relu(a @ w)
                if h.sum().item() > 0.0:
                    h = h * 2.0
                return (h + 1.0).sum() if flag else (h * -0.5).sum()

            compiled_bt = torch.compile(branch_train, backend=remote.backend)
            for flag in (True, False):
                a_e = torch.randn(3, 4, device="cuda", requires_grad=True)
                w_e = torch.randn(4, 2, device="cuda", requires_grad=True)
                a_c = a_e.detach().clone().requires_grad_(True)
                w_c = w_e.detach().clone().requires_grad_(True)
                _backward(branch_train(a_e, w_e, flag))
                self.servicer.reset_counts()
                _backward(compiled_bt(a_c, w_c, flag))
                self.assertGreaterEqual(len(self.servicer.call_handles), 2)
                assert a_e.grad is not None and a_c.grad is not None
                assert w_e.grad is not None and w_c.grad is not None
                torch.testing.assert_close(a_c.grad.cpu(), a_e.grad.cpu())
                torch.testing.assert_close(w_c.grad.cpu(), w_e.grad.cpu())

            # 2. Non-contiguous output with contiguous backward tangent (tests _copy_meta_elem restriding).
            def transpose_scale(a: torch.Tensor) -> torch.Tensor:
                return (a * 2.5 + 1.0).t()

            x_tr_e = torch.randn(3, 5, device="cuda", requires_grad=True)
            x_tr_c = x_tr_e.detach().clone().requires_grad_(True)
            grad_tr = torch.randn(5, 3, device="cuda")
            _backward(transpose_scale(x_tr_e), grad_tr)
            compiled_tr = torch.compile(transpose_scale, backend=remote.backend)
            _backward(compiled_tr(x_tr_c), grad_tr)
            assert x_tr_e.grad is not None and x_tr_c.grad is not None
            torch.testing.assert_close(x_tr_c.grad.cpu(), x_tr_e.grad.cpu())

            # 3. Zero-op backward graph replays with zero backward RPCs.
            def add_one(a: torch.Tensor) -> torch.Tensor:
                return a + 1.0

            x_z = torch.randn(2, 4, device="cuda", requires_grad=True)
            grad_z = torch.randn(2, 4, device="cuda")
            compiled_z = torch.compile(add_one, backend=remote.backend)
            self.servicer.reset_counts()
            y_z = compiled_z(x_z)
            _backward(y_z, grad_z)
            self.assertEqual(len(self.servicer.define_ops), 1)
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertEqual(self.servicer.run_ops, [])
            assert x_z.grad is not None
            torch.testing.assert_close(x_z.grad.cpu(), grad_z.cpu())

            # 4. Autocast bfloat16 forward and backward parity.
            lin_cpu = nn.Linear(4, 4)
            lin_e = copy.deepcopy(lin_cpu).to("cuda")
            lin_c = copy.deepcopy(lin_cpu).to("cuda")
            x_ac_e = torch.randn(2, 4, device="cuda", requires_grad=True)
            x_ac_c = x_ac_e.detach().clone().requires_grad_(True)
            ac_weights = torch.randn(2, 4, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_ac_e = (F.softmax(lin_e(x_ac_e), dim=-1) * ac_weights).sum()
            _backward(loss_ac_e)

            def _autocast_loss(t: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
                return (F.softmax(lin_c(t), dim=-1) * weights).sum()

            compiled_ac = torch.compile(_autocast_loss, backend=remote.backend)
            self.servicer.reset_counts()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_ac_c = compiled_ac(x_ac_c, ac_weights)
            _backward(loss_ac_c)
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            torch.testing.assert_close(loss_ac_c.cpu(), loss_ac_e.cpu())
            assert x_ac_e.grad is not None and x_ac_c.grad is not None
            assert lin_e.weight.grad is not None and lin_c.weight.grad is not None
            self.assertGreater(float(x_ac_c.grad.cpu().abs().sum().item()), 0.0)
            self.assertGreater(float(lin_c.weight.grad.cpu().abs().sum().item()), 0.0)
            torch.testing.assert_close(x_ac_c.grad.cpu(), x_ac_e.grad.cpu())
            torch.testing.assert_close(lin_c.weight.grad.cpu(), lin_e.weight.grad.cpu())

            # 5. Clean fallback when worker rejects DefineFunction during training.
            self.servicer.reject_define = True
            self.servicer.reset_counts()
            fb_cpu = nn.Linear(4, 2)
            fb_e = copy.deepcopy(fb_cpu).to("cuda")
            fb_c = copy.deepcopy(fb_cpu).to("cuda")
            x_fb_e = torch.randn(3, 4, device="cuda", requires_grad=True)
            x_fb_c = x_fb_e.detach().clone().requires_grad_(True)
            _backward(fb_e(x_fb_e).sum())
            compiled_fb = torch.compile(fb_c, backend=remote.backend)
            _backward(compiled_fb(x_fb_c).sum())
            self.assertEqual(self.servicer.call_handles, [])
            assert x_fb_e.grad is not None and x_fb_c.grad is not None
            assert fb_e.weight.grad is not None and fb_c.weight.grad is not None
            torch.testing.assert_close(x_fb_c.grad.cpu(), x_fb_e.grad.cpu())
            torch.testing.assert_close(fb_c.weight.grad.cpu(), fb_e.weight.grad.cpu())
            self.servicer.reject_define = False

            # 6. Host transfer (.cpu()) and unsupported op with requires_grad=True fall back cleanly.
            def to_cpu_grad(t: torch.Tensor) -> torch.Tensor:
                return (t.cpu() * 3.0).sum()

            x_h_e = torch.randn(2, 4, device="cuda", requires_grad=True)
            x_h_c = x_h_e.detach().clone().requires_grad_(True)
            y_h_e = to_cpu_grad(x_h_e)
            _backward(y_h_e)
            compiled_h = torch.compile(to_cpu_grad, backend=remote.backend)
            self.servicer.reset_counts()
            y_h_c = compiled_h(x_h_c)
            self.assertNotIsInstance(y_h_c, remote.RemoteTensor)
            self.assertEqual(y_h_c.device.type, "cpu")
            _backward(y_h_c)
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            torch.testing.assert_close(y_h_c, y_h_e)
            assert x_h_e.grad is not None and x_h_c.grad is not None
            torch.testing.assert_close(x_h_c.grad.cpu(), x_h_e.grad.cpu())

            def unsup_grad(t: torch.Tensor) -> torch.Tensor:
                return (_unsupported_scale(t) + 1.0).sum()

            compiled_ug = torch.compile(unsup_grad, backend=remote.backend)
            self.servicer.reset_counts()
            with self.assertRaises(grpc.RpcError):
                compiled_ug(torch.randn(2, 4, device="cuda", requires_grad=True))
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])

    def test_compiled_backend_inductor_parity_aot_training_and_fallback(self) -> None:
        """Verifies compiled_backend / make_backend(compile=True) parity, AOT training, and fallback."""
        _manual_seed(17)
        real_compile: Callable[..., object] = getattr(torch, "compile")
        inductor_calls = 0

        def _spy_compile(*args: object, **kwargs: object) -> object:
            nonlocal inductor_calls
            if kwargs.get("backend") == "inductor":
                inductor_calls += 1
            return real_compile(*args, **kwargs)

        with remote.enable(router=self.address, device="cpu"):
            # 1. Default backend skips worker compilation; make_backend(compile=True) invokes it.
            def chain(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return F.silu(x @ w + b) * 0.5 + b

            x_cpu = torch.randn(3, 4)
            w_cpu = torch.randn(4, 5)
            b_cpu = torch.randn(5)
            want = chain(x_cpu, w_cpu, b_cpu)

            with (
                mock.patch.object(torch, "compile", side_effect=_spy_compile),
                self.assertNoLogs("vxpu.worker_server", level="WARNING"),
            ):
                eager_remote = torch.compile(chain, backend=remote.backend)
                self.servicer.reset_counts()
                with torch.no_grad():
                    y_eager = eager_remote(x_cpu.to("cuda"), w_cpu.to("cuda"), b_cpu.to("cuda"))
                self.assertEqual(self.servicer.define_compiles, [False])
                self.assertEqual(inductor_calls, 0)
                torch.testing.assert_close(y_eager.cpu(), want)

                compiled_remote = torch.compile(chain, backend=remote.make_backend(compile=True))
                self.servicer.reset_counts()
                with torch.no_grad():
                    y_comp1 = compiled_remote(x_cpu.to("cuda"), w_cpu.to("cuda"), b_cpu.to("cuda"))
                    y_comp2 = compiled_remote(x_cpu.to("cuda"), w_cpu.to("cuda"), b_cpu.to("cuda"))
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual(inductor_calls, 1)
                self.assertEqual(self.servicer.run_ops, [])
                self.assertEqual(len(self.servicer.call_handles), 2)
                torch.testing.assert_close(y_comp1.cpu(), want)
                torch.testing.assert_close(y_comp2.cpu(), want)

                # 2. AOTAutograd forward+backward training with AdamW updates under compiled_backend.
                base_model = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 3))
                ref_model = copy.deepcopy(base_model)
                rem_model = copy.deepcopy(base_model).to("cuda")
                ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
                rem_opt = torch.optim.AdamW(rem_model.parameters(), lr=1e-2)
                compiled_train = torch.compile(rem_model, backend=remote.compiled_backend)

                inductor_before_train = inductor_calls
                self.servicer.reset_counts()
                for step in range(2):
                    bx = torch.randn(4, 4)
                    bt = torch.randn(4, 3)

                    ref_opt.zero_grad()
                    ref_loss = F.mse_loss(ref_model(bx), bt)
                    _backward(ref_loss)
                    _opt_step(ref_opt)

                    rem_opt.zero_grad()
                    rem_loss = F.mse_loss(compiled_train(bx.to("cuda")), bt.to("cuda"))
                    _backward(rem_loss)
                    _opt_step(rem_opt)

                    torch.testing.assert_close(rem_loss.cpu(), ref_loss, atol=1e-5, rtol=1e-4)
                    if step == 0:
                        self.assertEqual(self.servicer.define_compiles, [True, True])
                        self.assertEqual(inductor_calls - inductor_before_train, 2)

                self.assertEqual(len(self.servicer.call_handles), 4)
                for p_rem, p_ref in zip(rem_model.parameters(), ref_model.parameters(), strict=True):
                    torch.testing.assert_close(p_rem.cpu(), p_ref, atol=1e-5, rtol=1e-4)

            # 3. Worker-side Inductor failure falls back cleanly to eager op replay.
            def _fail_inductor(*args: object, **kwargs: object) -> object:
                if kwargs.get("backend") == "inductor":
                    raise RuntimeError("injected inductor toolchain error")
                return real_compile(*args, **kwargs)

            def simple_add(x: torch.Tensor) -> torch.Tensor:
                return (x + 1.0) * 2.0

            with (
                mock.patch.object(torch, "compile", side_effect=_fail_inductor),
                self.assertLogs("vxpu.worker_server", level="WARNING"),
            ):
                fb_remote = torch.compile(simple_add, backend=remote.compiled_backend)
                self.servicer.reset_counts()
                with torch.no_grad():
                    y_fb = fb_remote(x_cpu.to("cuda"))
            self.assertEqual(self.servicer.define_compiles, [True])
            self.assertEqual(len(self.servicer.call_handles), 1)
            torch.testing.assert_close(y_fb.cpu(), simple_add(x_cpu))

        # 4. Indexing a factory tensor created with device="cuda" works without a local GPU,
        # including on CUDA-linked wheels (torch.version.cuda != None) with CUDA_VISIBLE_DEVICES="".
        torch.compiler.reset()
        with (
            mock.patch.object(torch.version, "cuda", "13.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            remote.enable(router=self.address, device="cpu") as sess_no_gpu,
        ):
            self.assertTrue(sess_no_gpu.cuda_shimmed)

            def arange_mask_add(x: torch.Tensor) -> torch.Tensor:
                idx = torch.arange(x.shape[0], device=x.device)[:, None]
                return x + idx.to(x.dtype)

            want_mask = arange_mask_add(x_cpu)
            compiled_mask = torch.compile(arange_mask_add, backend=remote.compiled_backend)
            with torch.no_grad():
                got_mask = compiled_mask(x_cpu.to("cuda"))
            torch.testing.assert_close(got_mask.cpu(), want_mask)

            # 5. Grad-enabled SDPA with a boolean mask compiles both forward and backward
            # with device-agnostic math ops and rewrites AOTAutograd's CPU scalar_tensor.
            _manual_seed(31)
            q_ref = torch.randn(2, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
            k_ref = torch.randn(2, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
            v_ref = torch.randn(2, 4, 8, 8, dtype=torch.bfloat16, requires_grad=True)
            mask_cpu = torch.tril(torch.ones(8, 8, dtype=torch.bool)).view(1, 1, 8, 8).expand(2, 1, 8, 8).clone()

            def sdpa_bool_mask(
                q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
            ) -> torch.Tensor:
                return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.25)

            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                want_out = sdpa_bool_mask(q_ref, k_ref, v_ref, mask_cpu)
                _backward(want_out.sum())
            assert q_ref.grad is not None and k_ref.grad is not None and v_ref.grad is not None

            q_r = q_ref.detach().to("cuda").requires_grad_(True)
            k_r = k_ref.detach().to("cuda").requires_grad_(True)
            v_r = v_ref.detach().to("cuda").requires_grad_(True)
            mask_r = mask_cpu.to("cuda")

            self.servicer.reset_counts()
            compiled_sdpa_grad = torch.compile(sdpa_bool_mask, backend=remote.compiled_backend)
            got_out = compiled_sdpa_grad(q_r, k_r, v_r, mask_r)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(len(self.servicer.call_handles), 1)
            _backward(got_out.sum())
            self.assertEqual(len(self.servicer.call_handles), 2)
            all_ops = [op for ops in self.servicer.define_ops for op in ops]
            self.assertFalse(any("_for_cpu" in op for op in all_ops), f"unexpected CPU-only op in {all_ops}")
            self.assertFalse(
                any("_for_cpu" in op for op in self.servicer.run_ops),
                f"unexpected CPU-only fallback op in {self.servicer.run_ops}",
            )
            torch.testing.assert_close(got_out.cpu(), want_out.detach(), rtol=2e-2, atol=2e-2)
            assert q_r.grad is not None and k_r.grad is not None and v_r.grad is not None
            torch.testing.assert_close(q_r.grad.cpu(), q_ref.grad, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(k_r.grad.cpu(), k_ref.grad, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(v_r.grad.cpu(), v_ref.grad, rtol=2e-2, atol=2e-2)

    def _live_tensors(self, session_id: str) -> int:
        with grpc.insecure_channel(self.address) as channel:
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            resp = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=session_id))
        return int(resp.live_tensors)

    def test_compiled_optimizer_step_and_clip_grad_norm(self) -> None:
        """Verifies compiled model + optimizer.step (AdamW, SGD) and clip_grad_norm_ parity with zero warm RunOps."""
        _manual_seed(23)
        base_model = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 3))
        batches = [(torch.randn(4, 4), torch.randn(4, 3)) for _ in range(4)]
        opt_cases: list[
            tuple[
                str,
                Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer],
                Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer],
                Callable[..., Any],
                bool,
                bool,
            ]
        ] = [
            (
                "adamw_cap_foreach_compiled",
                lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=True),
                lambda p: torch.optim.AdamW(p, lr=1e-2, capturable=True, foreach=True),
                remote.compiled_backend,
                False,
                False,
            ),
            (
                "adamw_cap_single_compiled",
                lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=False),
                lambda p: torch.optim.AdamW(p, lr=1e-2, capturable=True, foreach=False),
                remote.compiled_backend,
                False,
                False,
            ),
            (
                "adamw_default_cold_compiled",
                lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=True),
                lambda p: torch.optim.AdamW(p, lr=1e-2, capturable=False, foreach=True),
                remote.compiled_backend,
                False,
                False,
            ),
            (
                "adamw_default_prewarm_compiled",
                lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=True),
                lambda p: torch.optim.AdamW(p, lr=1e-2, capturable=False, foreach=True),
                remote.compiled_backend,
                True,
                False,
            ),
            (
                "adamw_cap_foreach_eager_backend",
                lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=True),
                lambda p: torch.optim.AdamW(p, lr=1e-2, capturable=True, foreach=True),
                remote.backend,
                False,
                False,
            ),
            (
                "sgd_no_momentum_compiled",
                lambda p: torch.optim.SGD(p, lr=1e-2),
                lambda p: torch.optim.SGD(p, lr=1e-2),
                remote.compiled_backend,
                False,
                False,
            ),
            (
                "sgd_momentum_with_clip_compiled",
                lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9),
                lambda p: torch.optim.SGD(p, lr=1e-2, momentum=0.9),
                remote.compiled_backend,
                False,
                True,
            ),
        ]

        for label, ref_opt_fn, rem_opt_fn, backend_fn, prewarm_eager, use_clip in opt_cases:
            with self.subTest(case=label):
                remote.disable()
                torch.compiler.reset()
                ref_model = copy.deepcopy(base_model)
                ref_opt = ref_opt_fn(ref_model.parameters())
                want_compile = backend_fn is remote.compiled_backend

                with remote.enable(router=self.address, device="cpu") as sess:
                    rem_model = copy.deepcopy(base_model).to("cuda")
                    rem_params = list(rem_model.parameters())
                    rem_opt = rem_opt_fn(rem_params)

                    def rem_loss_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                        return F.mse_loss(rem_model(x), t)

                    compiled_loss = torch.compile(rem_loss_fn, backend=backend_fn)
                    compiled_step: Callable[[], object] = torch.compile(rem_opt.step, backend=backend_fn)
                    compiled_clip: Callable[..., torch.Tensor] | None = (
                        torch.compile(torch.nn.utils.clip_grad_norm_, backend=backend_fn) if use_clip else None
                    )

                    live_counts: list[int] = []
                    for step, (bx, bt) in enumerate(batches):
                        ref_opt.zero_grad()
                        ref_loss = F.mse_loss(ref_model(bx), bt)
                        _backward(ref_loss)
                        ref_norm = (
                            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), max_norm=0.5) if use_clip else None
                        )
                        _opt_step(ref_opt)

                        rem_opt.zero_grad()
                        bx_rem, bt_rem = bx.to("cuda"), bt.to("cuda")
                        self.servicer.reset_counts()
                        rem_loss = compiled_loss(bx_rem, bt_rem)
                        fw_calls = len(self.servicer.call_handles)
                        fw_run_ops = list(self.servicer.run_ops)
                        _backward(rem_loss)
                        bw_calls = len(self.servicer.call_handles) - fw_calls
                        bw_run_ops = self.servicer.run_ops[len(fw_run_ops) :]
                        if step >= 1:
                            self.assertEqual(fw_calls, 1)
                            self.assertEqual(bw_calls, 1)
                            self.assertEqual(fw_run_ops, [])
                            self.assertEqual(bw_run_ops, ["aten.ones_like.default"])

                        if compiled_clip is not None and ref_norm is not None:
                            self.servicer.reset_counts()
                            rem_norm = compiled_clip(rem_params, max_norm=0.5)
                            torch.testing.assert_close(rem_norm.cpu(), ref_norm, atol=1e-5, rtol=1e-4)
                            self.assertEqual(self.servicer.run_ops, [])
                            self.assertEqual(len(self.servicer.call_handles), 1)
                            if step == 0:
                                self.assertEqual(self.servicer.define_compiles, [want_compile])

                        self.servicer.reset_counts()
                        if prewarm_eager and step == 0:
                            _opt_step(rem_opt)
                        else:
                            compiled_step()
                            self.assertEqual(len(self.servicer.call_handles), 1)
                            if step >= 2:
                                self.assertEqual(self.servicer.define_ops, [])
                                self.assertEqual(self.servicer.run_ops, [])
                            elif self.servicer.define_compiles:
                                self.assertEqual(self.servicer.define_compiles, [want_compile])

                        torch.testing.assert_close(rem_loss.cpu(), ref_loss, atol=1e-5, rtol=1e-4)
                        for p_rem, p_ref in zip(rem_model.parameters(), ref_model.parameters(), strict=True):
                            torch.testing.assert_close(p_rem.cpu(), p_ref, atol=1e-5, rtol=1e-4)

                        gc.collect()
                        sess.flush_frees()
                        live_counts.append(self._live_tensors(sess.session_id))

                    self.assertEqual(live_counts[-2], live_counts[-1])
                    for state in rem_opt.state.values():
                        for val in state.values():
                            if isinstance(val, torch.Tensor):
                                self.assertIsInstance(val, remote.RemoteTensor)

    def test_multi_parameter_compile_avoids_torch_function_recompile_limit(self) -> None:
        """Compiles 18-parameter module + clip_grad_norm_ + AdamW.step with zero __torch_function__ recompiles."""
        remote.disable()
        torch.compiler.reset()
        _dynamo_counters.clear()

        _manual_seed(2026)
        base_model = nn.Sequential(*[nn.Linear(4, 4) for _ in range(9)])
        batches = [(torch.randn(3, 4), torch.randn(3, 4)) for _ in range(3)]
        ref_model = copy.deepcopy(base_model)
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2, foreach=True)

        recompile_warnings: list[str] = []

        class _RecompileWarningCollector(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.getMessage()
                if "recompile_limit" in msg:
                    recompile_warnings.append(msg)

        dynamo_logger = logging.getLogger("torch._dynamo")
        handler = _RecompileWarningCollector(level=logging.WARNING)
        dynamo_logger.addHandler(handler)
        try:
            with remote.enable(router=self.address, device="cpu"):
                rem_model = copy.deepcopy(base_model).to("cuda")
                rem_params = list(rem_model.parameters())
                self.assertEqual(len(rem_params), 18)
                for p in rem_params:
                    self.assertIsInstance(p, remote.RemoteTensor)
                rem_opt = torch.optim.AdamW(rem_params, lr=1e-2, capturable=True, foreach=True)

                def rem_loss_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                    return F.mse_loss(rem_model(x), t)

                compiled_loss = torch.compile(rem_loss_fn, backend=remote.compiled_backend)
                compiled_clip: Callable[..., torch.Tensor] = torch.compile(
                    torch.nn.utils.clip_grad_norm_, backend=remote.compiled_backend
                )
                step_fn: Callable[[], object] = getattr(rem_opt, "step")
                compiled_step: Callable[[], object] = torch.compile(
                    step_fn, backend=remote.compiled_backend
                )

                for step, (bx, bt) in enumerate(batches):
                    ref_opt.zero_grad()
                    ref_loss = F.mse_loss(ref_model(bx), bt)
                    _backward(ref_loss)
                    ref_norm = torch.nn.utils.clip_grad_norm_(ref_model.parameters(), max_norm=0.5)
                    _opt_step(ref_opt)

                    rem_opt.zero_grad()
                    bx_rem, bt_rem = bx.to("cuda"), bt.to("cuda")
                    rem_loss = compiled_loss(bx_rem, bt_rem)
                    _backward(rem_loss)

                    self.servicer.reset_counts()
                    rem_norm = compiled_clip(rem_params, max_norm=0.5)
                    self.assertEqual(self.servicer.run_ops, [])
                    self.assertEqual(len(self.servicer.call_handles), 1)

                    self.servicer.reset_counts()
                    compiled_step()
                    self.assertEqual(len(self.servicer.call_handles), 1)
                    if step >= 2:
                        self.assertEqual(self.servicer.define_ops, [])
                        self.assertEqual(self.servicer.run_ops, [])

                    torch.testing.assert_close(rem_loss.cpu(), ref_loss, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(rem_norm.cpu(), ref_norm, atol=1e-5, rtol=1e-4)
                    for p_rem, p_ref in zip(rem_model.parameters(), ref_model.parameters(), strict=True):
                        torch.testing.assert_close(p_rem.cpu(), p_ref, atol=1e-5, rtol=1e-4)
        finally:
            dynamo_logger.removeHandler(handler)

        tf_code = remote._RemoteFunctionMode.__torch_function__.__code__  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(recompile_warnings, [])
        self.assertEqual(_dynamo_eval_frame._get_total_cache_entry_count(tf_code), 0)  # pyright: ignore[reportPrivateUsage]
        self.assertNotIn(tf_code, {ref() for ref in _dynamo_convert_frame.input_codes.seen})
        self.assertEqual(_dynamo_counters["graph_break"].get("Dynamo recompile limit exceeded", 0), 0)
        self.assertEqual(_dynamo_counters["unimplemented"].get("Dynamo recompile limit exceeded", 0), 0)

    def test_zero_output_inplace_foreach_graphs_and_handle_stability(self) -> None:
        """Verifies zero-output _foreach_*_ and mixed in-place graphs preserve values and handles."""
        foreach_add_: Callable[[list[torch.Tensor], float], None] = getattr(torch, "_foreach_add_")
        foreach_mul_: Callable[[list[torch.Tensor], float], None] = getattr(torch, "_foreach_mul_")
        for label, backend_fn in (("eager_backend", remote.backend), ("compiled_backend", remote.compiled_backend)):
            with self.subTest(backend=label):
                remote.disable()
                torch.compiler.reset()
                with remote.enable(router=self.address, device="cpu") as sess:
                    # 1. Zero-output purely mutating _foreach_*_ graph on input tensors.
                    def foreach_update(a: torch.Tensor, b: torch.Tensor) -> None:
                        foreach_add_([a, b], 1.5)
                        foreach_mul_([a, b], 0.5)

                    a_ref = torch.tensor([1.0, 2.0, 3.0])
                    b_ref = torch.tensor([4.0, 5.0, 6.0])
                    a_rem = a_ref.to("cuda")
                    b_rem = b_ref.to("cuda")
                    assert isinstance(a_rem, remote.RemoteTensor) and isinstance(b_rem, remote.RemoteTensor)
                    a_handle, b_handle = a_rem.handle, b_rem.handle
                    compiled_foreach = torch.compile(foreach_update, backend=backend_fn)

                    live_counts: list[int] = []
                    for step in range(4):
                        foreach_update(a_ref, b_ref)
                        self.servicer.reset_counts()
                        with torch.no_grad():
                            out = compiled_foreach(a_rem, b_rem)
                        self.assertIsNone(out)
                        self.assertEqual(self.servicer.run_ops, [])
                        self.assertEqual(len(self.servicer.define_ops), 1 if step == 0 else 0)
                        self.assertEqual(len(self.servicer.call_handles), 1)
                        self.assertEqual(a_rem.handle, a_handle)
                        self.assertEqual(b_rem.handle, b_handle)
                        torch.testing.assert_close(a_rem.cpu(), a_ref)
                        torch.testing.assert_close(b_rem.cpu(), b_ref)
                        gc.collect()
                        sess.flush_frees()
                        live_counts.append(self._live_tensors(sess.session_id))
                    self.assertEqual(live_counts[0], live_counts[-1])

                    # 2. Captured zero-input graph mixing single-tensor in-place ops (prims.fma) and _foreach_*_.
                    c1_ref = torch.tensor([2.0, -1.0, 0.5])
                    c2_ref = torch.tensor([1.5, 3.0, -2.0])
                    g_ref = torch.tensor([0.25, -0.5, 1.0])
                    c1_rem = c1_ref.to("cuda")
                    c2_rem = c2_ref.to("cuda")
                    g_rem = g_ref.to("cuda")
                    assert isinstance(c1_rem, remote.RemoteTensor) and isinstance(c2_rem, remote.RemoteTensor)
                    c1_handle, c2_handle = c1_rem.handle, c2_rem.handle

                    def mixed_captured_update() -> None:
                        c1_rem.mul_(0.9).addcmul_(g_rem, g_rem, value=0.1)
                        foreach_add_([c1_rem, c2_rem], 0.5)
                        foreach_mul_([c1_rem, c2_rem], 2.0)

                    def mixed_ref_update() -> None:
                        c1_ref.mul_(0.9).addcmul_(g_ref, g_ref, value=0.1)
                        foreach_add_([c1_ref, c2_ref], 0.5)
                        foreach_mul_([c1_ref, c2_ref], 2.0)

                    compiled_mixed = torch.compile(mixed_captured_update, backend=backend_fn)
                    cap_live: list[int] = []
                    for step in range(4):
                        mixed_ref_update()
                        self.servicer.reset_counts()
                        with torch.no_grad():
                            out_cap = compiled_mixed()
                        self.assertIsNone(out_cap)
                        self.assertEqual(self.servicer.run_ops, [])
                        self.assertEqual(len(self.servicer.define_ops), 1 if step == 0 else 0)
                        self.assertEqual(len(self.servicer.call_handles), 1)
                        self.assertEqual(c1_rem.handle, c1_handle)
                        self.assertEqual(c2_rem.handle, c2_handle)
                        torch.testing.assert_close(c1_rem.cpu(), c1_ref, atol=1e-5, rtol=1e-4)
                        torch.testing.assert_close(c2_rem.cpu(), c2_ref, atol=1e-5, rtol=1e-4)
                        gc.collect()
                        sess.flush_frees()
                        cap_live.append(self._live_tensors(sess.session_id))
                    self.assertEqual(cap_live[0], cap_live[-1])

    def test_dynamo_factory_callbacks_isolated_to_session_thread(self) -> None:
        """Verifies torch.compile on another thread stays isolated from an active remote session."""
        with remote.enable(router=self.address, device="cpu"):
            self.servicer.reset_counts()
            bg_modes: list[str] = []
            bg_error: list[BaseException] = []
            bg_result: list[torch.Tensor] = []

            def bg_backend(gm: torch.fx.GraphModule, example_inputs: list[object]) -> Callable[..., Any]:
                del example_inputs
                bg_modes.extend(type(m).__name__ for m in _get_current_dispatch_mode_stack())
                return gm.forward

            def bg_worker() -> None:
                try:
                    def add_one(x: torch.Tensor) -> torch.Tensor:
                        return x * 2.0 + 1.0

                    compiled_bg = torch.compile(add_one, backend=bg_backend)
                    bg_result.append(compiled_bg(torch.tensor([1.0, 2.0, 3.0])))
                except BaseException as exc:
                    bg_error.append(exc)

            thread = threading.Thread(target=bg_worker)
            thread.start()
            thread.join()

            self.assertEqual(bg_error, [])
            self.assertEqual(len(bg_result), 1)
            torch.testing.assert_close(bg_result[0], torch.tensor([3.0, 5.0, 7.0]))
            self.assertNotIn("_DynamoEagerRemoteMode", bg_modes)
            self.assertEqual(self.servicer.run_ops, [])
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            self.assertEqual(self.servicer.put_count, 0)
            self.assertEqual(self.servicer.get_count, 0)

            # Session thread compilation still initializes remote AdamW state cleanly afterwards.
            param = nn.Parameter(torch.tensor([1.0, 2.0], device="cuda"))
            opt = torch.optim.AdamW([param], lr=1e-2, capturable=True)
            step_fn: Callable[[], object] = getattr(opt, "step")
            compiled_step = torch.compile(step_fn, backend=remote.compiled_backend)
            for step in range(2):
                opt.zero_grad()
                _backward((param * param).sum())
                self.servicer.reset_counts()
                compiled_step()
                self.assertEqual(len(self.servicer.call_handles), 1)
                if step == 1:
                    self.assertEqual(self.servicer.run_ops, [])

    def test_default_torch_compile_auto_routes_remote_cpu_explicit_and_restores(self) -> None:
        """Verifies plain torch.compile() routes remote graphs to compiled_backend and preserves CPU/explicit backends."""
        orig_compile: Callable[..., Any] = getattr(torch, "compile")
        _manual_seed(1337)
        ref_model = nn.Sequential(nn.Linear(4, 6), nn.GELU(), nn.Linear(6, 2))
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)

        remote.enable(router=self.address, device="cpu")
        try:
            self.assertIsNot(getattr(torch, "compile"), orig_compile)

            # 1. Plain torch.compile(module) and torch.compile(optimizer.step) compile forward,
            # backward, and optimizer graphs with DefineFunction(compile=True) and eager parity.
            rem_model = copy.deepcopy(ref_model).to("cuda")
            rem_opt = torch.optim.AdamW(rem_model.parameters(), lr=1e-2, capturable=True)
            compiled_model = torch.compile(rem_model)
            step_fn: Callable[[], object] = getattr(rem_opt, "step")
            compiled_step = torch.compile(step_fn)

            for step in range(2):
                x_cpu, grad_cpu = torch.randn(3, 4), torch.randn(3, 2)
                ref_opt.zero_grad()
                ref_out = ref_model(x_cpu)
                _backward(ref_out, grad_cpu)
                _opt_step(ref_opt)

                x_rem, grad_rem = x_cpu.to("cuda"), grad_cpu.to("cuda")
                rem_opt.zero_grad()
                self.servicer.reset_counts()
                rem_out = compiled_model(x_rem)
                _backward(rem_out, grad_rem)
                self.assertEqual(self.servicer.define_compiles, [True, True] if step == 0 else [])
                self.assertEqual(len(self.servicer.call_handles), 2)
                if step == 1:
                    self.assertEqual(self.servicer.run_ops, [])
                torch.testing.assert_close(rem_out.cpu(), ref_out, atol=1e-5, rtol=1e-4)

                self.servicer.reset_counts()
                compiled_step()
                self.assertEqual(self.servicer.define_compiles, [True] if step == 0 else [])
                self.assertEqual(len(self.servicer.call_handles), 1)
                if step == 1:
                    self.assertEqual(self.servicer.run_ops, [])
                for p_rem, p_ref in zip(rem_model.parameters(), ref_model.parameters(), strict=True):
                    torch.testing.assert_close(p_rem.cpu(), p_ref, atol=1e-5, rtol=1e-4)

            # 2. Explicit backend="inductor" and decorator mode kwargs route remotely; explicit
            # non-default backends ("eager", remote.backend, custom) stay unchanged.
            def affine(t: torch.Tensor) -> torch.Tensor:
                return torch.relu(t * 2.0 + 1.0)

            @torch.compile(mode="reduce-overhead")
            def decorated(t: torch.Tensor) -> torch.Tensor:
                return torch.tanh(t - 0.5)

            x_val = torch.randn(2, 4, device="cuda")
            with torch.no_grad():
                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, backend="inductor", name="remote_region")(x_val).cpu(),
                    affine(x_val.cpu()),
                )
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual([r.compile_mode for r in self.servicer.define_requests], [""])

                self.servicer.reset_counts()
                torch.testing.assert_close(decorated(x_val).cpu(), torch.tanh(x_val.cpu() - 0.5))
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual(
                    [r.compile_mode for r in self.servicer.define_requests], ["reduce-overhead"]
                )

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, options={"triton.cudagraphs": True})(x_val).cpu(),
                    affine(x_val.cpu()),
                )
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual(
                    [r.compile_mode for r in self.servicer.define_requests], ["reduce-overhead"]
                )

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, options={"triton.cudagraphs": False})(x_val).cpu(),
                    affine(x_val.cpu()),
                )
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual([r.compile_mode for r in self.servicer.define_requests], [""])

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(
                        affine, backend=remote.compiled_backend, mode="reduce-overhead"
                    )(x_val).cpu(),
                    affine(x_val.cpu()),
                )
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual(
                    [r.compile_mode for r in self.servicer.define_requests], ["reduce-overhead"]
                )

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, backend="eager")(x_val).cpu(), affine(x_val.cpu())
                )
                self.assertEqual(self.servicer.define_ops, [])
                self.assertNotEqual(self.servicer.run_ops, [])

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, backend=remote.backend, mode="reduce-overhead")(x_val).cpu(),
                    affine(x_val.cpu()),
                )
                self.assertEqual(self.servicer.define_compiles, [False])
                self.assertEqual([r.compile_mode for r in self.servicer.define_requests], [""])

                custom_calls = 0

                def custom_backend(gm: torch.fx.GraphModule, example_inputs: list[object]) -> Callable[..., Any]:
                    nonlocal custom_calls
                    del example_inputs
                    custom_calls += 1
                    return gm.forward

                self.servicer.reset_counts()
                torch.testing.assert_close(
                    torch.compile(affine, backend=custom_backend)(x_val).cpu(), affine(x_val.cpu())
                )
                self.assertEqual(custom_calls, 1)
                self.assertEqual(self.servicer.define_ops, [])

                # 3. Purely local CPU functions and modules run cleanly with zero remote RPCs.
                cpu_x, cpu_mod = torch.randn(2, 4), nn.Linear(4, 2)
                self.servicer.reset_counts()
                torch.testing.assert_close(torch.compile(affine, name="cpu_region")(cpu_x), affine(cpu_x))
                torch.testing.assert_close(torch.compile(affine, mode="reduce-overhead")(cpu_x), affine(cpu_x))
                torch.testing.assert_close(torch.compile(cpu_mod)(cpu_x), cpu_mod(cpu_x))
                self.assertEqual(self.servicer.define_ops, [])
                self.assertEqual(self.servicer.call_handles, [])
                self.assertEqual(self.servicer.run_ops, [])
                self.assertEqual((self.servicer.put_count, self.servicer.get_count), (0, 0))
        finally:
            remote.disable()

        # 4. disable(), context manager exit, and out-of-order closes restore original torch.compile.
        self.assertIs(getattr(torch, "compile"), orig_compile)
        with remote.enable(router=self.address, device="cpu"):
            self.assertIsNot(getattr(torch, "compile"), orig_compile)
        self.assertIs(getattr(torch, "compile"), orig_compile)

        torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
        s1 = remote.RemoteSession(self.address, "cpu", "", "", 30.0)
        s2 = remote.RemoteSession(self.address, "cpu", "", "", 30.0)
        try:
            self.assertIsNot(getattr(torch, "compile"), orig_compile)
            s1.close()
            self.assertIsNot(getattr(torch, "compile"), orig_compile)
            with torch.no_grad():
                self.servicer.reset_counts()
                x_s2 = s2.put_tensor(torch.randn(2, 4))
                torch.testing.assert_close(torch.compile(affine)(x_s2).cpu(), affine(x_s2.cpu()))
                self.assertEqual(self.servicer.define_compiles, [True])
        finally:
            s2.close()
            s1.close()
        self.assertIs(getattr(torch, "compile"), orig_compile)

    def test_hf_generate_static_cache_greedy_and_sampling(self) -> None:
        """Verifies unmodified AutoModelForCausalLM.generate with static cache compiles and replays decode."""
        try:
            from transformers import AutoModelForCausalLM, Qwen2Config
        except ImportError:
            self.skipTest("requires transformers")

        _manual_seed(0)
        cfg = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, bos_token_id=1, eos_token_id=63, pad_token_id=0,
        )
        auto_cls: Any = AutoModelForCausalLM
        ref_model: Any = auto_cls.from_config(cfg).eval()
        rem_model: Any = auto_cls.from_config(cfg).eval()
        rem_model.load_state_dict(ref_model.state_dict())
        ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
        ref_greedy: torch.Tensor = ref_model.generate(ids, max_new_tokens=4, do_sample=False)

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with remote.enable(router=self.address, device="cpu"):
                rem_model.to("cuda")
                ids_rem = ids.to("cuda")

                self.servicer.reset_counts()
                rem_greedy_1: torch.Tensor = rem_model.generate(
                    ids_rem, max_new_tokens=4, cache_implementation="static", do_sample=False
                )
                self.assertTrue(torch.equal(rem_greedy_1.cpu(), ref_greedy))
                self.assertEqual(self.servicer.define_compiles, [True])
                self.assertEqual(len(self.servicer.call_handles), 3)

                self.servicer.reset_counts()
                _manual_seed(0)
                rem_sample: torch.Tensor = rem_model.generate(
                    ids_rem, max_new_tokens=4, cache_implementation="static", do_sample=True, top_p=0.9, top_k=10
                )
                self.assertEqual(tuple(rem_sample.shape), (1, ids.shape[1] + 4))
                self.assertEqual(self.servicer.define_compiles, [])
                self.assertEqual(len(self.servicer.call_handles), 3)

                self.servicer.reset_counts()
                rem_greedy_2: torch.Tensor = rem_model.generate(
                    ids_rem, max_new_tokens=4, cache_implementation="static", do_sample=False
                )
                self.assertTrue(torch.equal(rem_greedy_2.cpu(), ref_greedy))
                self.assertEqual(self.servicer.define_compiles, [])
                self.assertEqual(len(self.servicer.call_handles), 3)

    def test_define_function_slot_meta_dynamo_aot_and_dynamic(self) -> None:
        """Verifies DefineFunctionRequest.slot_meta on Dynamo, AOTAutograd, and dynamic graphs."""
        _manual_seed(41)

        def _meta_tuples(req: worker_pb2.DefineFunctionRequest) -> list[tuple[tuple[int, ...], str]]:
            return [(tuple(m.shape), m.dtype) for m in req.slot_meta]

        def _total_slots(req: worker_pb2.DefineFunctionRequest) -> int:
            return (
                int(req.num_inputs)
                + len(req.bound_input_handles)
                + sum(max(int(op.unpack_outputs), 1) for op in req.ops)
            )

        with remote.enable(router=self.address, device="cpu"):
            # 1. Dynamo graph with inputs, captured tensors, unpacked custom op, cast, and 0-D scalar output.
            gamma = torch.ones(4, dtype=torch.bfloat16, device="cuda")
            weight = torch.randn(4, 3, dtype=torch.bfloat16, device="cuda")

            def norm_proj_sum(x: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                normed, _ = torch.ops.vxpu.fused_add_rmsnorm.default(x, res, gamma, eps=1e-5)
                out = (normed @ weight).to(torch.float32)
                return out, out.sum()

            x = torch.randn(2, 4, dtype=torch.bfloat16, device="cuda")
            res = torch.randn(2, 4, dtype=torch.bfloat16, device="cuda")
            compiled = torch.compile(norm_proj_sum, backend=remote.backend)
            self.servicer.reset_counts()
            with torch.no_grad():
                out, total = compiled(x, res)
            self.assertEqual(len(self.servicer.define_requests), 1)
            req = self.servicer.define_requests[0]
            metas = _meta_tuples(req)
            self.assertEqual(len(metas), _total_slots(req))
            # Slots 0, 1 are inputs (x, res); slots 2, 3 are captures (gamma, weight).
            self.assertEqual(
                metas[:4],
                [((2, 4), "bfloat16"), ((2, 4), "bfloat16"), ((4,), "bfloat16"), ((4, 3), "bfloat16")],
            )
            # First op is fused_add_rmsnorm with unpack_outputs=2 -> slots 4, 5.
            self.assertEqual(req.ops[0].op, "vxpu.fused_add_rmsnorm.default")
            self.assertEqual(req.ops[0].unpack_outputs, 2)
            self.assertEqual(metas[4:6], [((2, 4), "bfloat16"), ((2, 4), "bfloat16")])
            # Output slots match returned (2, 3) float32 tensor and 0-D () float32 scalar.
            self.assertEqual(
                [metas[s] for s in req.output_slots],
                [((2, 3), "float32"), ((), "float32")],
            )
            self.assertEqual((tuple(out.shape), out.dtype), ((2, 3), torch.float32))
            self.assertEqual((tuple(total.shape), total.dtype), ((), torch.float32))

            # 2. AOTAutograd forward + backward graphs carry accurate slot_meta including None tuple slots.
            model = nn.Sequential(nn.LayerNorm(4, bias=False), nn.Linear(4, 3)).to("cuda")
            x_grad = torch.randn(2, 4, device="cuda", requires_grad=True)

            def train_loss(t: torch.Tensor) -> torch.Tensor:
                out_t: torch.Tensor = model(t)
                return out_t.sum()

            compiled_train = torch.compile(train_loss, backend=remote.backend)
            self.servicer.reset_counts()
            loss = compiled_train(x_grad)
            _backward(loss)
            self.assertEqual(len(self.servicer.define_requests), 2)
            fw_req, bw_req = self.servicer.define_requests
            for sub_req in (fw_req, bw_req):
                self.assertEqual(len(sub_req.slot_meta), _total_slots(sub_req))
            fw_metas = _meta_tuples(fw_req)
            bw_metas = _meta_tuples(bw_req)
            self.assertIn(((2, 4), "float32"), fw_metas[: fw_req.num_inputs])
            self.assertEqual(fw_metas[fw_req.output_slots[0]], ((), "float32"))
            self.assertIn(((2, 4), "float32"), [bw_metas[s] for s in bw_req.output_slots])
            self.assertIn(((), ""), bw_metas)

            # 3. Dynamic shapes leave symbolic slots empty while preserving static slot metadata,
            # and omit slot_meta completely when every slot is dynamic.
            def dyn_sum(t: torch.Tensor) -> torch.Tensor:
                return t.sum()

            compiled_dyn_sum = torch.compile(dyn_sum, backend=remote.backend, dynamic=True)
            self.servicer.reset_counts()
            with torch.no_grad():
                _ = compiled_dyn_sum(torch.randn(2, 4, device="cuda"))
            self.assertEqual(len(self.servicer.define_requests), 1)
            dyn_sum_req = self.servicer.define_requests[0]
            dyn_sum_metas = _meta_tuples(dyn_sum_req)
            self.assertEqual(len(dyn_sum_metas), _total_slots(dyn_sum_req))
            self.assertEqual(dyn_sum_metas[0], ((), ""))
            self.assertEqual(dyn_sum_metas[dyn_sum_req.output_slots[0]], ((), "float32"))

            def dyn_add(t: torch.Tensor) -> torch.Tensor:
                return t + 1.0

            compiled_dyn_add = torch.compile(dyn_add, backend=remote.backend, dynamic=True)
            self.servicer.reset_counts()
            with torch.no_grad():
                _ = compiled_dyn_add(torch.randn(2, 4, device="cuda"))
            self.assertEqual(len(self.servicer.define_requests), 1)
            self.assertEqual(len(self.servicer.define_requests[0].slot_meta), 0)

    def test_softmax_dtype_cast_keeps_remote_device_in_dynamo_and_aot(self) -> None:
        """Verifies C++ dtype-casting softmax ops stay remote during Dynamo tracing and AOTAutograd."""
        _manual_seed(43)

        def softmax_mul(x: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(x, dim=-1, dtype=torch.float32)
            log_probs = F.log_softmax(x, dim=-1, dtype=torch.float32)
            return x * (probs + log_probs).to(x.dtype)

        x_ref = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
        want = softmax_mul(x_ref)
        _backward(want.sum())
        assert x_ref.grad is not None

        with (
            mock.patch.object(torch.version, "cuda", "13.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            remote.enable(router=self.address, device="cpu") as sess,
        ):
            self.assertTrue(sess.cuda_shimmed)
            x_rem = x_ref.detach().to("cuda")

            for fullgraph in (False, True):
                torch.compiler.reset()
                compiled_infer = torch.compile(softmax_mul, backend=remote.backend, fullgraph=fullgraph)
                self.servicer.reset_counts()
                with torch.no_grad():
                    got = compiled_infer(x_rem)
                self.assertEqual(len(self.servicer.define_ops), 1)
                self.assertEqual(len(self.servicer.call_handles), 1)
                self.assertEqual(self.servicer.run_ops, [])
                torch.testing.assert_close(got.cpu(), want.detach(), rtol=1e-2, atol=1e-2)

            torch.compiler.reset()
            x_grad = x_ref.detach().to("cuda").requires_grad_(True)
            grad_out = torch.ones_like(x_rem)
            compiled_train = torch.compile(softmax_mul, backend=remote.backend)
            self.servicer.reset_counts()
            got_grad = compiled_train(x_grad)
            _backward(got_grad, grad_out)
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            self.assertEqual(self.servicer.run_ops, [])
            torch.testing.assert_close(got_grad.cpu(), want.detach(), rtol=1e-2, atol=1e-2)
            assert x_grad.grad is not None
            torch.testing.assert_close(x_grad.grad.cpu(), x_ref.grad, rtol=1e-2, atol=1e-2)

    def test_qwen3_moe_fp8_experts_compile_cuda_shimmed(self) -> None:
        """Verifies compiled Qwen3MoeSparseMoeBlock with FP8Experts lowers cleanly under cuda_shimmed=True."""
        try:
            from transformers.integrations import finegrained_fp8
            from transformers.integrations.moe import use_experts_implementation
            from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
            from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
        except ImportError:
            self.skipTest("requires transformers with qwen3_moe and finegrained_fp8")
        if not hasattr(finegrained_fp8, "_use_reference_path"):
            self.skipTest("requires third_party/transformers with finegrained_fp8._use_reference_path")

        _manual_seed(47)
        cfg: Any = Qwen3MoeConfig(
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            hidden_act="silu",
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        cfg._experts_implementation = "batched_mm"
        block_ref: Any = Qwen3MoeSparseMoeBlock(cfg)
        fp8_experts_cls: Any = getattr(finegrained_fp8, "FP8Experts")
        fp8_experts_if: Any = getattr(finegrained_fp8, "ALL_FP8_EXPERTS_FUNCTIONS")
        experts_wrapped_cls: Any = use_experts_implementation(
            experts_class=fp8_experts_cls,
            experts_interface=fp8_experts_if,
            has_bias=False,
            has_gate=True,
        )
        block_ref.experts = experts_wrapped_cls(cfg, block_size=(128, 128), activation_scheme="dynamic")
        with torch.no_grad():
            block_ref.gate.weight.copy_(torch.randn_like(block_ref.gate.weight))
            block_ref.experts.gate_up_proj.copy_(
                torch.randn_like(block_ref.experts.gate_up_proj.float()).to(torch.float8_e4m3fn)
            )
            block_ref.experts.gate_up_proj_scale_inv.fill_(0.05)
            block_ref.experts.down_proj.copy_(
                torch.randn_like(block_ref.experts.down_proj.float()).to(torch.float8_e4m3fn)
            )
            block_ref.experts.down_proj_scale_inv.fill_(0.05)
        block_ref.gate.to(torch.bfloat16)

        x_cpu = torch.randn(1, 4, 128, dtype=torch.bfloat16)
        with torch.no_grad():
            want: torch.Tensor = block_ref(x_cpu)

        with (
            mock.patch.object(
                finegrained_fp8,
                "load_finegrained_fp8_kernel",
                side_effect=AssertionError("local finegrained_fp8 kernel must not be loaded"),
            ),
            mock.patch.object(torch.version, "cuda", "13.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            remote.enable(router=self.address, device="cpu") as sess,
        ):
            self.assertTrue(sess.cuda_shimmed)
            x_rem = x_cpu.to("cuda")
            orig_use_ref: Callable[[torch.Tensor], bool] = getattr(finegrained_fp8, "_use_reference_path")

            def _use_ref_for_remote(tensor: torch.Tensor) -> bool:
                return True if isinstance(tensor, remote.RemoteTensor) else orig_use_ref(tensor)

            ref_patch: Any = (
                mock.patch.object(finegrained_fp8, "_use_reference_path", _use_ref_for_remote)
                if not orig_use_ref(x_rem)
                else mock.patch.object(finegrained_fp8, "_use_reference_path", orig_use_ref)
            )
            with ref_patch:
                block_rem: Any = copy.deepcopy(block_ref).to("cuda")
                with torch.no_grad():
                    eager_out: torch.Tensor = block_rem(x_rem)
                torch.testing.assert_close(eager_out.cpu(), want, rtol=1e-2, atol=1e-2)

                for fullgraph in (False, True):
                    torch.compiler.reset()
                    compiled_block: Any = torch.compile(block_rem, backend=remote.backend, fullgraph=fullgraph)
                    self.servicer.reset_counts()
                    with torch.no_grad():
                        got: torch.Tensor = compiled_block(x_rem)
                    self.assertEqual(len(self.servicer.define_ops), 1)
                    self.assertEqual(len(self.servicer.call_handles), 1)
                    self.assertEqual(self.servicer.run_ops, [])
                    torch.testing.assert_close(got.cpu(), want, rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(got.cpu(), eager_out.cpu(), rtol=1e-2, atol=1e-2)

    def test_define_function_provenance_dynamo_aot_and_cache_sharing(self) -> None:
        """Verifies interned FX module/source provenance on Dynamo and AOT graphs and cache sharing."""
        _manual_seed(53)

        class AttentionBlock(torch.nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(dim, dim, bias=False)
                self.o_proj = torch.nn.Linear(dim, dim, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                q = self.q_proj(x)
                return self.o_proj(torch.relu(q))

        class LayerBlock(torch.nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.norm = torch.nn.RMSNorm(dim)
                self.self_attn = AttentionBlock(dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.self_attn(self.norm(x))

        class MultiLayerModel(torch.nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([LayerBlock(dim), LayerBlock(dim)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        def _resolve_op_stacks(
            req: worker_pb2.DefineFunctionRequest,
        ) -> list[tuple[str, list[tuple[str, str]], str]]:
            self.assertTrue(req.HasField("provenance"))
            prov = req.provenance
            # Every interned table must deduplicate strings.
            self.assertEqual(len(prov.module_paths), len(set(prov.module_paths)))
            self.assertEqual(len(prov.module_types), len(set(prov.module_types)))
            self.assertEqual(len(prov.source_locations), len(set(prov.source_locations)))
            resolved: list[tuple[str, list[tuple[str, str]], str]] = []
            for op in req.ops:
                if op.provenance_id == 0:
                    resolved.append((op.op, [], ""))
                    continue
                entry = prov.entries[op.provenance_id - 1]
                stack: list[tuple[str, str]] = []
                mid = int(entry.module_id)
                while mid > 0:
                    scope = prov.modules[mid - 1]
                    path = prov.module_paths[scope.path_id - 1] if scope.path_id > 0 else ""
                    typ = prov.module_types[scope.type_id - 1] if scope.type_id > 0 else ""
                    stack.append((path, typ))
                    mid = int(scope.parent_id)
                stack.reverse()
                src = prov.source_locations[entry.source_id - 1] if entry.source_id > 0 else ""
                resolved.append((op.op, stack, src))
            return resolved

        ref = MultiLayerModel(8)
        x_ref = torch.randn(3, 8, requires_grad=True)
        want = ref(x_ref)
        _backward(want.sum())
        assert x_ref.grad is not None

        with remote.enable(router=self.address, device="cpu") as sess:
            model = copy.deepcopy(ref).to("cuda")
            x_rem = x_ref.detach().to("cuda")

            # 1. Direct Dynamo no_grad graph carries interned hierarchy and file:line provenance.
            torch.compiler.reset()
            self.servicer.reset_counts()
            compiled_infer = torch.compile(model, backend=remote.backend)
            with torch.no_grad():
                got_infer = compiled_infer(x_rem)
            torch.testing.assert_close(got_infer.cpu(), want.detach(), atol=1e-5, rtol=1e-5)
            self.assertEqual(len(self.servicer.define_requests), 1)
            infer_req = self.servicer.define_requests[0]
            infer_resolved = _resolve_op_stacks(infer_req)
            self.assertTrue(
                {"LayerBlock", "AttentionBlock", "Linear", "RMSNorm"}.issubset(
                    set(infer_req.provenance.module_types)
                )
            )
            self.assertTrue(
                {
                    "layers.0",
                    "layers.0.norm",
                    "layers.0.self_attn",
                    "layers.0.self_attn.q_proj",
                    "layers.1.self_attn.o_proj",
                }.issubset(set(infer_req.provenance.module_paths))
            )
            self.assertTrue(
                any("remote_compile_test.py:" in loc for loc in infer_req.provenance.source_locations)
            )
            self.assertTrue(
                any(
                    stack == [
                        ("layers.0", "LayerBlock"),
                        ("layers.0.self_attn", "AttentionBlock"),
                        ("layers.0.self_attn.q_proj", "Linear"),
                    ]
                    and "remote_compile_test.py:" in src
                    for _, stack, src in infer_resolved
                )
            )

            # 2. AOTAutograd forward and backward graphs both carry interned module and source provenance.
            torch.compiler.reset()
            self.servicer.reset_counts()
            x_grad = x_ref.detach().to("cuda").requires_grad_(True)
            compiled_train = torch.compile(model, backend=remote.backend)
            got_train = compiled_train(x_grad)
            _backward(got_train.sum())
            assert x_grad.grad is not None
            torch.testing.assert_close(got_train.detach().cpu(), want.detach(), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(x_grad.grad.cpu(), x_ref.grad, atol=1e-5, rtol=1e-5)
            self.assertEqual(len(self.servicer.define_requests), 2)
            for req in self.servicer.define_requests:
                resolved = _resolve_op_stacks(req)
                self.assertIn("AttentionBlock", req.provenance.module_types)
                self.assertIn("layers.0.self_attn.q_proj", req.provenance.module_paths)
                self.assertTrue(
                    any("remote_compile_test.py:" in src for _, _, src in resolved)
                )

            # 3. Identical op graphs from distinct modules/call sites share one compiled-graph cache entry.
            class ScaleA(torch.nn.Module):
                def forward(self, t: torch.Tensor) -> torch.Tensor:
                    return torch.relu(t + 1.0)

            class ScaleB(torch.nn.Module):
                def forward(self, t: torch.Tensor) -> torch.Tensor:
                    return torch.relu(t + 1.0)

            cache = self.servicer._compiled_graph_cache  # pyright: ignore[reportPrivateUsage]
            cache_before = len(cache)
            torch.compiler.reset()
            self.servicer.reset_counts()
            c_a = torch.compile(ScaleA(), backend=remote.compiled_backend)
            c_b = torch.compile(ScaleB(), backend=remote.compiled_backend)
            with torch.no_grad():
                out_a = c_a(x_rem)
                out_b = c_b(x_rem)
            torch.testing.assert_close(out_a.cpu(), out_b.cpu(), atol=1e-5, rtol=1e-5)
            self.assertEqual(len(self.servicer.define_requests), 2)
            self.assertNotEqual(
                list(self.servicer.define_requests[0].provenance.source_locations),
                list(self.servicer.define_requests[1].provenance.source_locations),
            )
            self.assertEqual(len(cache) - cache_before, 1)
            self.assertFalse(sess.closed)

    def test_define_function_binds_invariant_handles_and_guards_swaps(self) -> None:
        """Verifies CallFunction sends only dynamic handles and detects swapped guarded inputs."""
        _manual_seed(51)

        class ScaledLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 3)
                self.register_buffer("scale", torch.tensor([1.5, -0.5, 2.0]))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                scale = self.get_buffer("scale")
                return self.lin(x) * scale

        class ViewMutatedBuffer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 3, bias=False)
                self.register_buffer("state", torch.zeros(2, 3))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = self.lin(x)
                state = self.get_buffer("state")
                state[0].copy_(y[0])
                return y + state

        with remote.enable(router=self.address, device="cpu"):
            ref_mod = ScaledLinear().eval()
            rem_mod = copy.deepcopy(ref_mod).to("cuda")
            x1_cpu, x2_cpu = torch.randn(2, 4), torch.randn(2, 4)
            x1, x2 = x1_cpu.to("cuda"), x2_cpu.to("cuda")
            assert isinstance(x1, remote.RemoteTensor) and isinstance(x2, remote.RemoteTensor)

            # 1. Parameters and read-only module buffers are bound on DefineFunction; CallFunction sends only x.
            self.servicer.reset_counts()
            compiled_mod = torch.compile(rem_mod, backend=remote.backend)
            with torch.no_grad():
                out1 = compiled_mod(x1)
                out2 = compiled_mod(x2)
            torch.testing.assert_close(out1.cpu(), ref_mod(x1_cpu), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out2.cpu(), ref_mod(x2_cpu), atol=1e-5, rtol=1e-5)
            self.assertEqual(len(self.servicer.define_requests), 1)
            def_req = self.servicer.define_requests[0]
            self.assertEqual(def_req.num_inputs, 1)
            self.assertEqual(len(def_req.bound_input_handles), 3)
            self.assertEqual(
                len(def_req.slot_meta),
                int(def_req.num_inputs)
                + len(def_req.bound_input_handles)
                + sum(max(int(op.unpack_outputs), 1) for op in def_req.ops),
            )
            self.assertEqual(self.servicer.call_input_handles, [[x1.handle], [x2.handle]])

            # 2. In-place weight copy_ preserves the bound handle and stays on the bound CallFunction path.
            w_copy_cpu = torch.randn(3, 4)
            with torch.no_grad():
                ref_mod.lin.weight.copy_(w_copy_cpu)
                rem_mod.lin.weight.copy_(w_copy_cpu.to("cuda"))
                self.servicer.reset_counts()
                out_copy = compiled_mod(x1)
            torch.testing.assert_close(out_copy.cpu(), ref_mod(x1_cpu), atol=1e-5, rtol=1e-5)
            self.assertEqual(self.servicer.define_requests, [])
            self.assertEqual(self.servicer.call_input_handles, [[x1.handle]])

            # 3. Replacing a parameter or buffer handle triggers the guard fallback instead of using stale weights.
            w_swap_cpu = torch.randn(3, 4)
            s_swap_cpu = torch.tensor([-2.0, 0.25, 3.0])
            with torch.no_grad():
                ref_mod.lin.weight = nn.Parameter(w_swap_cpu)
                rem_mod.lin.weight = nn.Parameter(w_swap_cpu.to("cuda"))
                self.servicer.reset_counts()
                out_w_swap = compiled_mod(x1)
                torch.testing.assert_close(out_w_swap.cpu(), ref_mod(x1_cpu), atol=1e-5, rtol=1e-5)
                self.assertEqual(self.servicer.call_handles, [])

                ref_mod.register_buffer("scale", s_swap_cpu)
                rem_mod.register_buffer("scale", s_swap_cpu.to("cuda"))
                out_s_swap = compiled_mod(x1)
                torch.testing.assert_close(out_s_swap.cpu(), ref_mod(x1_cpu), atol=1e-5, rtol=1e-5)

            # 4. Compiled function taking an explicit nn.Parameter argument (with passthrough output) guards swaps.
            torch.compiler.reset()
            p1_cpu, p2_cpu = torch.randn(3, 4), torch.randn(3, 4)
            p1 = nn.Parameter(p1_cpu.to("cuda"))
            p2 = nn.Parameter(p2_cpu.to("cuda"))

            def proj_and_return(t: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                return t @ w.T, w

            compiled_proj = torch.compile(proj_and_return, backend=remote.backend)
            with torch.no_grad():
                self.servicer.reset_counts()
                y_p1, ret_p1 = compiled_proj(x1, p1)
                torch.testing.assert_close(y_p1.cpu(), x1_cpu @ p1_cpu.T, atol=1e-5, rtol=1e-5)
                self.assertIs(ret_p1, p1)
                self.assertEqual(self.servicer.define_requests[0].num_inputs, 1)
                self.assertEqual(len(self.servicer.define_requests[0].bound_input_handles), 1)
                self.assertEqual(self.servicer.call_input_handles, [[x1.handle]])

                self.servicer.reset_counts()
                y_p2, ret_p2 = compiled_proj(x1, p2)
                torch.testing.assert_close(y_p2.cpu(), x1_cpu @ p2_cpu.T, atol=1e-5, rtol=1e-5)
                self.assertIs(ret_p2, p2)
                self.assertEqual(self.servicer.call_handles, [])

            # 5. Captured get_attr tensors (cap_refs) in an FX GraphModule are bound on DefineFunction.
            self.servicer.reset_counts()
            cap_mod = copy.deepcopy(ref_mod).to("cuda")
            gm_cap = torch.fx.symbolic_trace(cap_mod)
            with torch.no_grad():
                compiled_cap = remote.backend(gm_cap, [x1])
                out_cap = compiled_cap(x1)
            torch.testing.assert_close(out_cap.cpu(), ref_mod(x1_cpu), atol=1e-5, rtol=1e-5)
            self.assertEqual(len(self.servicer.define_requests), 1)
            self.assertEqual(self.servicer.define_requests[0].num_inputs, 1)
            self.assertEqual(len(self.servicer.define_requests[0].bound_input_handles), 3)
            self.assertEqual(self.servicer.call_input_handles, [[x1.handle]])

            # 6. Zero-dynamic-input graphs send an empty input_handles list on CallFunction.
            torch.compiler.reset()
            self.servicer.reset_counts()
            compiled_zero = torch.compile(lambda: rem_mod.lin.weight.sum() + rem_mod.get_buffer("scale").sum(), backend=remote.backend)
            with torch.no_grad():
                out_zero = compiled_zero()
            want_zero = ref_mod.lin.weight.sum() + ref_mod.get_buffer("scale").sum()
            torch.testing.assert_close(out_zero.cpu(), want_zero, atol=1e-5, rtol=1e-5)
            self.assertEqual(self.servicer.define_requests[0].num_inputs, 0)
            self.assertEqual(len(self.servicer.define_requests[0].bound_input_handles), 2)
            self.assertEqual(self.servicer.call_input_handles, [[]])

            # 7. Buffers mutated through a view stay dynamic while read-only weights stay bound.
            torch.compiler.reset()
            self.servicer.reset_counts()
            mut_ref = ViewMutatedBuffer().eval()
            mut_rem = copy.deepcopy(mut_ref).to("cuda")
            compiled_mut = torch.compile(mut_rem, backend=remote.backend)
            with torch.no_grad():
                want_mut = mut_ref(x1_cpu)
                got_mut = compiled_mut(x1)
            torch.testing.assert_close(got_mut.cpu(), want_mut, atol=1e-5, rtol=1e-5)
            self.assertEqual(self.servicer.define_requests[0].num_inputs, 2)
            self.assertEqual(len(self.servicer.define_requests[0].bound_input_handles), 1)
            self.assertEqual(len(self.servicer.call_input_handles[0]), 2)

    def test_define_function_binds_invariant_handles_stream_call_function(self) -> None:
        """Verifies torch_vxpu StreamCallFunction sends only dynamic handles and detects weight swaps."""
        self.servicer.reset_counts()
        script = """
import copy, sys, torch
from torch import nn
import torch_vxpu
from vxpu import remote

addr = sys.argv[1]
torch.manual_seed(53)

class ScaledLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)
        self.register_buffer("scale", torch.tensor([1.5, -0.5, 2.0]))
    def forward(self, x):
        return self.lin(x) * self.get_buffer("scale")

with torch_vxpu.connect(addr, device="cpu") as sess:
    assert sess.using_stream, "expected TensorStream fast path"
    ref = ScaledLinear().eval()
    vx = copy.deepcopy(ref).to("vxpu")
    x1_cpu, x2_cpu = torch.randn(2, 4), torch.randn(2, 4)
    x1, x2 = x1_cpu.to("vxpu"), x2_cpu.to("vxpu")

    compiled = torch.compile(vx, backend=remote.backend)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x1).cpu(), ref(x1_cpu), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(compiled(x2).cpu(), ref(x2_cpu), atol=1e-5, rtol=1e-5)

        # In-place copy_ keeps the bound handle and stays on StreamCallFunction.
        w_copy = torch.randn(3, 4)
        ref.lin.weight.copy_(w_copy)
        vx.lin.weight.copy_(w_copy.to("vxpu"))
        torch.testing.assert_close(compiled(x1).cpu(), ref(x1_cpu), atol=1e-5, rtol=1e-5)

        # Replacing storage via .data = new_t keeps the Parameter object identity but changes handle/data_ptr.
        w_data = torch.randn(3, 4)
        ref.lin.weight.data = w_data
        vx.lin.weight.data = w_data.to("vxpu")
        torch.testing.assert_close(compiled(x1).cpu(), ref(x1_cpu), atol=1e-5, rtol=1e-5)

        # Replacing the Parameter object itself also triggers the guard fallback cleanly.
        w_param = torch.randn(3, 4)
        ref.lin.weight = nn.Parameter(w_param)
        vx.lin.weight = nn.Parameter(w_param.to("vxpu"))
        torch.testing.assert_close(compiled(x1).cpu(), ref(x1_cpu), atol=1e-5, rtol=1e-5)

        # Direct remote.backend(gm, ...) bypasses Dynamo shape guards; in-place as_strided_ on a
        # bound parameter keeps object identity, storage_offset == 0, and data_ptr unchanged while
        # changing shape/stride, so the guard must drop stale static output_meta.
        fx_graph = torch.fx.Graph()
        n_x = fx_graph.placeholder("x")
        n_w = fx_graph.placeholder("w")
        fx_graph.output(fx_graph.call_function(torch.add, (n_x, n_w)))
        gm = torch.fx.GraphModule(nn.Module(), fx_graph)

        w_ref = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        w_vx = nn.Parameter(w_ref.detach().to("vxpu"))
        x_scalar_cpu = torch.tensor([1.0], dtype=torch.float32)
        x_scalar = x_scalar_cpu.to("vxpu")
        lowered = remote.backend(gm, [x_scalar, w_vx])
        y_init = lowered(x_scalar, w_vx)
        assert tuple(y_init.shape) == (2, 3), f"unexpected initial shape {tuple(y_init.shape)}"
        torch.testing.assert_close(y_init.cpu(), x_scalar_cpu + w_ref, atol=1e-5, rtol=1e-5)

        w_ref.as_strided_((3, 2), (2, 1))
        w_vx.as_strided_((3, 2), (2, 1))
        y_restrided = lowered(x_scalar, w_vx)
        assert tuple(y_restrided.shape) == (3, 2), f"unexpected restrided shape {tuple(y_restrided.shape)}"
        assert tuple(y_restrided.stride()) == (2, 1), f"unexpected restrided stride {tuple(y_restrided.stride())}"
        torch.testing.assert_close(y_restrided.cpu(), x_scalar_cpu + w_ref, atol=1e-5, rtol=1e-5)
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, self.address],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"torch_vxpu StreamCallFunction bound-handle subprocess failed (rc={proc.returncode}):\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )
        self.assertEqual(len(self.servicer.define_requests), 2)
        def_req = self.servicer.define_requests[0]
        self.assertEqual(def_req.num_inputs, 1)
        self.assertEqual(len(def_req.bound_input_handles), 3)
        self.assertEqual(self.servicer.define_requests[1].num_inputs, 1)
        self.assertEqual(len(self.servicer.define_requests[1].bound_input_handles), 1)
        # First 3 invocations on ScaledLinear plus the initial call on gm take StreamCallFunction
        # with 1 dynamic handle each; the restrided bound-parameter call drops static output_meta
        # to unary CallFunction with 1 dynamic handle.
        self.assertEqual([len(hs) for hs in self.servicer.stream_call_input_handles], [1, 1, 1, 1])
        self.assertEqual([len(hs) for hs in self.servicer.call_input_handles], [1])

    def test_while_loop_lowering_autoregressive_eos_zero_iter_and_invariants(self) -> None:
        """Lowers torch._higher_order_ops.while_loop into a single-RPC DefineFunction WhileLoopOp."""

        class MiniDecoder(nn.Module):
            def __init__(self, vocab: int, hidden: int, max_steps: int, eos_token: int) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, hidden)
                self.proj = nn.Linear(hidden, vocab, bias=False)
                self.max_steps = max_steps
                self.eos_token = eos_token

            def forward(
                self, start_token: torch.Tensor, init_done: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                step = torch.zeros((), dtype=torch.int64, device=start_token.device)
                tokens = torch.zeros((self.max_steps,), dtype=torch.int64, device=start_token.device)

                def cond_fn(
                    cur_step: torch.Tensor,
                    cur_tok: torch.Tensor,
                    out_tokens: torch.Tensor,
                    is_done: torch.Tensor,
                ) -> torch.Tensor:
                    del cur_tok, out_tokens
                    return (cur_step < self.max_steps) & (~is_done)

                def body_fn(
                    cur_step: torch.Tensor,
                    cur_tok: torch.Tensor,
                    out_tokens: torch.Tensor,
                    is_done: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    logits = self.proj(self.embed(cur_tok.unsqueeze(0))).squeeze(0)
                    next_tok = torch.argmax(logits, dim=-1)
                    next_tokens = out_tokens.index_copy(0, cur_step.unsqueeze(0), next_tok.unsqueeze(0))
                    next_done = is_done | (next_tok == self.eos_token)
                    return cur_step + 1, next_tok, next_tokens, next_done

                out: Any = _while_loop(cond_fn, body_fn, (step, start_token, tokens, init_done))
                return out

        def _assert_subgraph_slot_meta(sub: worker_pb2.FunctionSubgraph) -> None:
            total_slots = int(sub.num_inputs)
            for op in sub.ops:
                if op.HasField("while_loop"):
                    total_slots += len(op.while_loop.carried_slots)
                else:
                    total_slots += max(int(op.unpack_outputs), 1)
            self.assertEqual(len(sub.slot_meta), total_slots)
            self.assertTrue(all(bool(m.dtype) for m in sub.slot_meta))

        ref = MiniDecoder(vocab=6, hidden=6, max_steps=5, eos_token=3).eval()
        with torch.no_grad():
            ref.embed.weight.copy_(torch.eye(6))
            # Deterministic transitions: 0 -> 1 -> 2 -> 3 (EOS), and 4 -> 5 -> 4 (no EOS).
            w = torch.zeros(6, 6)
            w[1, 0] = 10.0
            w[2, 1] = 10.0
            w[3, 2] = 10.0
            w[3, 3] = 10.0
            w[5, 4] = 10.0
            w[4, 5] = 10.0
            ref.proj.weight.copy_(w)
            want_early = ref(torch.tensor(0, dtype=torch.int64), torch.tensor(False))
            want_full = ref(torch.tensor(4, dtype=torch.int64), torch.tensor(False))
            want_zero = ref(torch.tensor(0, dtype=torch.int64), torch.tensor(True))

        with remote.enable(router=self.address, device="cpu") as sess:
            for backend_fn, expect_compile in (
                (remote.backend, False),
                (remote.compiled_backend, True),
            ):
                torch.compiler.reset()
                self.servicer.reset_counts()
                mod = copy.deepcopy(ref).to("cuda")
                compiled_mod = torch.compile(mod, backend=backend_fn, fullgraph=True)

                with torch.no_grad():
                    tok0 = torch.tensor(0, dtype=torch.int64).to("cuda")
                    tok4 = torch.tensor(4, dtype=torch.int64).to("cuda")
                    f_flag = torch.tensor(False).to("cuda")
                    t_flag = torch.tensor(True).to("cuda")
                    self.servicer.reset_counts()

                    got_early = compiled_mod(tok0, f_flag)
                    self.assertEqual(len(self.servicer.define_requests), 1)
                    self.assertEqual(self.servicer.define_compiles, [expect_compile])
                    self.assertEqual(len(self.servicer.call_handles), 1)
                    self.assertEqual(self.servicer.run_ops, [])

                    got_full = compiled_mod(tok4, f_flag)
                    self.assertEqual(len(self.servicer.define_requests), 1)
                    self.assertEqual(len(self.servicer.call_handles), 2)
                    self.assertEqual(self.servicer.run_ops, [])

                    got_zero = compiled_mod(tok0, t_flag)
                    self.assertEqual(len(self.servicer.define_requests), 1)
                    self.assertEqual(len(self.servicer.call_handles), 3)
                    self.assertEqual(self.servicer.run_ops, [])

                req = self.servicer.define_requests[0]
                self.assertEqual(int(req.num_inputs), 2)
                self.assertEqual(len(req.bound_input_handles), 2)
                self.assertEqual([len(hs) for hs in self.servicer.call_input_handles], [2, 2, 2])
                wl_ops = [op for op in req.ops if op.HasField("while_loop")]
                self.assertEqual(len(wl_ops), 1)
                wl = wl_ops[0].while_loop
                self.assertEqual(len(wl.carried_slots), 4)
                self.assertEqual(list(wl.invariant_slots), [2, 3])
                self.assertEqual(int(wl.cond.num_inputs), 6)
                self.assertEqual(int(wl.body.num_inputs), 6)
                self.assertEqual(len(wl.cond.output_slots), 1)
                self.assertEqual(len(wl.body.output_slots), 4)
                _assert_subgraph_slot_meta(wl.cond)
                _assert_subgraph_slot_meta(wl.body)
                self.assertGreater(len(req.provenance.entries), 0)
                self.assertTrue(any(op.provenance_id > 0 for op in wl.body.ops))

                for got_tuple, want_tuple in (
                    (got_early, want_early),
                    (got_full, want_full),
                    (got_zero, want_zero),
                ):
                    for g, w_t in zip(got_tuple, want_tuple, strict=True):
                        torch.testing.assert_close(g.cpu(), w_t)
                self.assertEqual(int(got_early[0].cpu().item()), 3)
                self.assertEqual(got_early[2].cpu().tolist(), [1, 2, 3, 0, 0])
                self.assertEqual(int(got_full[0].cpu().item()), 5)
                self.assertEqual(got_full[2].cpu().tolist(), [5, 4, 5, 4, 5])
                self.assertEqual(int(got_zero[0].cpu().item()), 0)
                self.assertEqual(got_zero[2].cpu().tolist(), [0, 0, 0, 0, 0])

            # In-place invariant buffer mutation keeps a bindable placeholder dynamic while
            # read-only parameters and captured live tensors bind into bound_input_handles.
            live_bias = torch.tensor([1.5, -0.5, 2.0, 0.25]).to("cuda")
            scale_param = nn.Parameter(torch.tensor([2.0, 2.0, 2.0, 2.0]).to("cuda"), requires_grad=False)
            cache_param = nn.Parameter(torch.zeros(3, 4).to("cuda"), requires_grad=False)
            cond_g = torch.fx.Graph()
            c_step = cond_g.placeholder("step")
            _, _, _ = cond_g.placeholder("state"), cond_g.placeholder("scale"), cond_g.placeholder("cache")
            cond_g.output(cond_g.call_function(operator.lt, (c_step, 3)))
            body_g = torch.fx.Graph()
            b_step, b_state, b_scale, b_cache = (
                body_g.placeholder("step"),
                body_g.placeholder("state"),
                body_g.placeholder("scale"),
                body_g.placeholder("cache"),
            )
            scaled_bias = body_g.call_function(operator.mul, (body_g.get_attr("bias"), b_scale))
            nxt_state = body_g.call_function(operator.add, (b_state, scaled_bias))
            body_g.call_method(
                "index_copy_",
                (b_cache, 0, body_g.call_method("unsqueeze", (b_step, 0)), body_g.call_method("unsqueeze", (nxt_state, 0))),
            )
            body_g.output((body_g.call_function(operator.add, (b_step, 1)), nxt_state))
            body_root = nn.Module()
            body_root.register_buffer("bias", live_bias)
            cap_gm = _make_while_loop_gm(
                torch.fx.GraphModule({}, cond_g),
                torch.fx.GraphModule(body_root, body_g),
                num_carried=2,
                num_additional=2,
                mutated_arg_indices="3",
                sum_additional_idx=1,
            )
            step_in = torch.tensor(0, dtype=torch.int64).to("cuda")
            state_in = torch.zeros(4).to("cuda")
            self.servicer.reset_counts()
            with torch.no_grad():
                lowered_cap = remote.backend(cap_gm, [step_in, state_in, scale_param, cache_param])
                cap_step, cap_state, cap_cache_sum = lowered_cap(step_in, state_in, scale_param, cache_param)
            self.assertEqual(len(self.servicer.define_requests), 1)
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertEqual(self.servicer.run_ops, [])
            cap_req = self.servicer.define_requests[0]
            # Dynamic slots: [0: step, 1: state, 2: cache_param (mutated)]; bound slots: [3: scale_param, 4: live_bias].
            self.assertEqual(int(cap_req.num_inputs), 3)
            self.assertEqual(len(cap_req.bound_input_handles), 2)
            self.assertEqual([len(hs) for hs in self.servicer.call_input_handles], [3])
            cap_wl = cap_req.ops[0].while_loop
            self.assertEqual(list(cap_wl.carried_slots), [0, 1])
            self.assertEqual(list(cap_wl.invariant_slots), [3, 2, 4])
            self.assertEqual(int(cap_step.cpu().item()), 3)
            delta_ref = torch.tensor([1.5, -0.5, 2.0, 0.25]) * 2.0
            torch.testing.assert_close(cap_state.cpu(), delta_ref * 3.0)
            torch.testing.assert_close(cap_cache_sum.cpu(), delta_ref * 6.0)
            torch.testing.assert_close(
                cache_param.cpu(), torch.stack([delta_ref, delta_ref * 2.0, delta_ref * 3.0], dim=0)
            )

            # Nested while_loop + dynamic=True (unused SymInts threaded into additional_inputs).
            def nested_loop(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                outer_i = torch.zeros((), dtype=torch.int64, device=x.device)

                def outer_cond(i: torch.Tensor, _s: torch.Tensor) -> torch.Tensor:
                    return i < 2

                def outer_body(i: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    inner_j = torch.zeros((), dtype=torch.int64, device=s.device)

                    def inner_cond(j: torch.Tensor, _s: torch.Tensor) -> torch.Tensor:
                        return j < 3

                    def inner_body(j: torch.Tensor, inner_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        return j + 1, inner_s + 1.0

                    inner_out: tuple[torch.Tensor, torch.Tensor] = _while_loop(
                        inner_cond, inner_body, (inner_j, s)
                    )
                    return i + 1, inner_out[1]

                out: tuple[torch.Tensor, torch.Tensor] = _while_loop(outer_cond, outer_body, (outer_i, x))
                return out

            torch.compiler.reset()
            x_nested_ref = torch.randn(2, 4)
            compiled_nested = torch.compile(nested_loop, backend=remote.backend, dynamic=True, fullgraph=True)
            self.servicer.reset_counts()
            with torch.no_grad():
                got_iters, got_nested = compiled_nested(x_nested_ref.to("cuda"))
            self.assertEqual(len(self.servicer.define_requests), 1)
            self.assertEqual(len(self.servicer.call_handles), 1)
            self.assertEqual(self.servicer.run_ops, [])
            outer_wl = [op for op in self.servicer.define_requests[0].ops if op.HasField("while_loop")]
            self.assertEqual(len(outer_wl), 1)
            self.assertEqual(len([op for op in outer_wl[0].while_loop.body.ops if op.HasField("while_loop")]), 1)
            self.assertEqual(int(got_iters.cpu().item()), 2)
            torch.testing.assert_close(got_nested.cpu(), x_nested_ref + 6.0, atol=1e-5, rtol=1e-5)
            self.assertFalse(sess.closed)

    def test_while_loop_and_higher_order_op_fallbacks(self) -> None:
        """Falls back cleanly to eager for unsupported higher-order ops and non-remote/mixed subgraphs."""
        x_ref = torch.randn(2, 4)
        w_ref = torch.randn(4, 4)

        def _lt_tensor(limit: int) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
            def _cond(step: torch.Tensor, _s: torch.Tensor) -> torch.Tensor:
                return step < limit

            return _cond

        def _lt_int(limit: int) -> Callable[[int, torch.Tensor], bool]:
            def _cond(step: int, _s: torch.Tensor) -> bool:
                return step < limit

            return _cond

        with remote.enable(router=self.address, device="cpu") as sess:
            x, w = x_ref.to("cuda"), w_ref.to("cuda")

            # 1. Non-tensor carried input (Python int counter) falls back cleanly to eager.
            def int_carry_loop(a: torch.Tensor, weight: torch.Tensor) -> tuple[object, torch.Tensor]:
                def body(step: int, state: torch.Tensor) -> tuple[int, torch.Tensor]:
                    return step + 1, state @ weight

                out: tuple[object, torch.Tensor] = _while_loop(_lt_int(3), body, (0, a))
                return out

            torch.compiler.reset()
            self.servicer.reset_counts()
            with torch.no_grad():
                got_step, got_state = torch.compile(int_carry_loop, backend=remote.backend, fullgraph=True)(x, w)
            self.assertEqual(self.servicer.define_requests, [])
            self.assertEqual(got_step, 3)
            torch.testing.assert_close(got_state.cpu(), x_ref @ w_ref @ w_ref @ w_ref, atol=1e-5, rtol=1e-5)

            # 2. Unsupported op, host transfer, and scalar-only loop with remote factory fall back cleanly.
            def unsupported_body_loop(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                step0 = torch.zeros((), dtype=torch.int64, device=a.device)

                def body(step: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return step + 1, _unsupported_scale(s)

                out: tuple[torch.Tensor, torch.Tensor] = _while_loop(_lt_tensor(2), body, (step0, a))
                return out

            torch.compiler.reset()
            self.servicer.reset_counts()
            with torch.no_grad(), self.assertRaises(grpc.RpcError):
                torch.compile(unsupported_body_loop, backend=remote.backend, fullgraph=True)(x)
            self.assertEqual(self.servicer.define_requests, [])

            def host_transfer_loop(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                step0 = torch.zeros((), dtype=torch.int64, device=a.device)

                def body(step: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return step + 1, (s.cpu() + 1.5).to(s.device)

                out: tuple[torch.Tensor, torch.Tensor] = _while_loop(_lt_tensor(2), body, (step0, a))
                return out

            torch.compiler.reset()
            self.servicer.reset_counts()
            with torch.no_grad():
                h_step, h_state = torch.compile(host_transfer_loop, backend=remote.backend, fullgraph=True)(x)
            self.assertEqual(self.servicer.define_requests, [])
            self.assertEqual(int(h_step.cpu().item()), 2)
            torch.testing.assert_close(h_state.cpu(), x_ref + 3.0, atol=1e-5, rtol=1e-5)

            def scalar_remote_factory_loop() -> tuple[int, torch.Tensor]:
                def body(step: int, acc: torch.Tensor) -> tuple[int, torch.Tensor]:
                    return step + 1, acc + torch.ones(2, device="cuda").cpu()

                out: tuple[int, torch.Tensor] = _while_loop(_lt_int(2), body, (0, torch.zeros(2)))
                return out

            torch.compiler.reset()
            self.servicer.reset_counts()
            with torch.no_grad():
                sf_step, sf_acc = torch.compile(scalar_remote_factory_loop, backend=remote.backend, fullgraph=True)()
            self.assertEqual(self.servicer.define_requests, [])
            self.assertEqual(sf_step, 2)
            torch.testing.assert_close(sf_acc, torch.full((2,), 2.0))

            # 3. Stride-changing body_fn plus view-aliased and nested-loop cond_fn mutations abort locally.
            cond_lt1_g = torch.fx.Graph()
            cl1_s, _ = cond_lt1_g.placeholder("step"), cond_lt1_g.placeholder("state")
            cond_lt1_g.output(cond_lt1_g.call_function(operator.lt, (cl1_s, 1)))
            body_t_g = torch.fx.Graph()
            bt_s, bt_st = body_t_g.placeholder("step"), body_t_g.placeholder("state")
            body_t_g.output(
                (body_t_g.call_function(operator.add, (bt_s, 1)), body_t_g.call_method("t", (bt_st,)))
            )
            sq_ref = torch.randn(3, 3)
            sq_rem = sq_ref.to("cuda")
            step_zero = torch.tensor(0, dtype=torch.int64).to("cuda")
            self.servicer.reset_counts()
            with torch.no_grad():
                st_runner = remote.backend(
                    _make_while_loop_gm(torch.fx.GraphModule({}, cond_lt1_g), torch.fx.GraphModule({}, body_t_g), 2),
                    [step_zero, sq_rem],
                )
                self.assertEqual(self.servicer.define_requests, [])
                st_step, st_out = st_runner(step_zero, sq_rem)
            self.assertEqual(int(st_step.cpu().item()), 1)
            torch.testing.assert_close(st_out.cpu(), sq_ref.t())

            body_noop_g = torch.fx.Graph()
            bs, bst = body_noop_g.placeholder("step"), body_noop_g.placeholder("state")
            body_noop_g.output((body_noop_g.call_function(operator.add, (bs, 1)), bst))
            body_noop_gm = torch.fx.GraphModule({}, body_noop_g)

            view_cond_g = torch.fx.Graph()
            vc_step, vc_state = view_cond_g.placeholder("step"), view_cond_g.placeholder("state")
            view_cond_g.call_method("add_", (view_cond_g.call_method("view", (vc_state, -1)), 0.0))
            view_cond_g.output(view_cond_g.call_function(operator.lt, (vc_step, 2)))

            inner_cond_g = torch.fx.Graph()
            ic_s, _ = inner_cond_g.placeholder("k"), inner_cond_g.placeholder("s")
            inner_cond_g.output(inner_cond_g.call_function(operator.lt, (ic_s, 1)))
            inner_body_g = torch.fx.Graph()
            ib_k, ib_s = inner_body_g.placeholder("k"), inner_body_g.placeholder("s")
            inner_body_g.call_method("add_", (inner_body_g.call_method("view", (ib_s, -1)), 0.0))
            inner_body_g.output((inner_body_g.call_function(operator.add, (ib_k, 1)), ib_s))
            nested_cond_g = torch.fx.Graph()
            nc_step, nc_state = nested_cond_g.placeholder("step"), nested_cond_g.placeholder("state")
            nested_cond_g.call_function(
                torch.ops.higher_order.while_loop,
                (nested_cond_g.get_attr("ic"), nested_cond_g.get_attr("ib"), (nc_step, nc_state), ()),
            )
            nested_cond_g.output(nested_cond_g.call_function(operator.lt, (nc_step, 2)))
            nested_cond_root = nn.Module()
            nested_cond_root.add_module("ic", torch.fx.GraphModule({}, inner_cond_g))
            nested_cond_root.add_module("ib", torch.fx.GraphModule({}, inner_body_g))

            for bad_cond_gm in (
                torch.fx.GraphModule({}, view_cond_g),
                torch.fx.GraphModule(nested_cond_root, nested_cond_g),
            ):
                bad_gm = _make_while_loop_gm(bad_cond_gm, body_noop_gm, num_carried=2)
                self.servicer.reset_counts()
                with torch.no_grad():
                    runner = remote.backend(bad_gm, [step_zero, x])
                    self.assertEqual(self.servicer.define_requests, [])
                    res_step, res_state = runner(step_zero, x)
                self.assertEqual(int(res_step.cpu().item()), 2)
                torch.testing.assert_close(res_state.cpu(), x_ref)

            # 5. Mixed-session RemoteTensor in while_loop aborts lowering without DefineFunction.
            other_sess = remote.RemoteSession(self.address, "cpu", "", "", 30.0)
            try:
                other_t = other_sess.put_tensor(torch.ones(2, 4))

                def mixed_sess_loop(a: torch.Tensor, foreign: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    step0 = torch.zeros((), dtype=torch.int64, device=a.device)

                    def body(step: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        return step + 1, s + foreign

                    out: tuple[torch.Tensor, torch.Tensor] = _while_loop(_lt_tensor(1), body, (step0, a))
                    return out

                torch.compiler.reset()
                self.servicer.reset_counts()
                with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "different sessions"):
                    torch.compile(mixed_sess_loop, backend=remote.backend, fullgraph=True)(x, other_t)
                self.assertEqual(self.servicer.define_requests, [])
            finally:
                other_sess.close()

            # 6. Unsupported HigherOrderOperator (torch.cond) falls back cleanly to eager end-to-end.
            def _add_one(t: torch.Tensor) -> torch.Tensor:
                return t + 1.0

            def _sub_one(t: torch.Tensor) -> torch.Tensor:
                return t - 1.0

            def cond_fallback(a: torch.Tensor) -> torch.Tensor:
                out: torch.Tensor = _cond_op(a.sum() > 0, _add_one, _sub_one, (torch.ones(2, 4),))
                return out

            torch.compiler.reset()
            self.servicer.reset_counts()
            with torch.no_grad():
                got_cond = torch.compile(cond_fallback, backend=remote.backend, fullgraph=True)(x)
            self.assertEqual(self.servicer.define_requests, [])
            want_cond = torch.ones(2, 4) + (1.0 if float(x_ref.sum().item()) > 0 else -1.0)
            torch.testing.assert_close(got_cond, want_cond)
            self.assertFalse(sess.closed)

    def test_constant_torch_tensor_lowering_and_rejections(self) -> None:
        """Verifies constant torch.tensor lowering to aten.tensor.default under compiled_backend and clean rejections."""
        with remote.enable(router=self.address, device="cpu"):
            x_ref = torch.randn(2, 4, dtype=torch.bfloat16)
            x = x_ref.to("cuda")

            # Constant sequence + scalar targeting remote device lower and compile under worker Inductor.
            g = torch.fx.Graph()
            n_x = g.placeholder("x")
            n_vec = g.call_function(
                torch.tensor,
                ((1.0, 2.0, 3.0, 4.0),),
                {"dtype": torch.bfloat16, "device": torch.device("cuda:0")},
            )
            n_sc = g.call_function(
                torch.tensor,
                (0.5,),
                {"dtype": torch.bfloat16, "device": "cuda"},
            )
            n_out = g.call_function(operator.add, (g.call_function(operator.add, (n_x, n_vec)), n_sc))
            g.output(n_out)
            gm = torch.fx.GraphModule(nn.Module(), g)

            self.servicer.reset_counts()
            with (
                torch.no_grad(),
                self.assertNoLogs("vxpu.remote_compile", level="WARNING"),
                self.assertNoLogs("vxpu.worker_server", level="WARNING"),
            ):
                lowered = remote.compiled_backend(gm, [x])
                got = lowered(x).cpu()
            self.assertEqual(len(self.servicer.define_requests), 1)
            req = self.servicer.define_requests[0]
            self.assertEqual([op.op for op in req.ops], [
                "aten.tensor.default", "aten.tensor.default", "aten.add.Tensor", "aten.add.Tensor",
            ])
            vec_kw = {k.name: k.value for k in req.ops[0].kwargs}
            self.assertEqual(vec_kw["dtype"].dtype_val, "bfloat16")
            self.assertEqual(vec_kw["device"].device_val, "")
            self.assertEqual(list(req.slot_meta[1].shape), [4])
            self.assertEqual(req.slot_meta[1].dtype, "bfloat16")
            self.assertEqual(list(req.slot_meta[2].shape), [])
            want = x_ref + torch.tensor((1.0, 2.0, 3.0, 4.0), dtype=torch.bfloat16) + torch.tensor(0.5, dtype=torch.bfloat16)
            self.assertTrue(torch.equal(got, want))

            # Non-constant data, non-remote device, omitted device, and requires_grad=True abort cleanly.
            cpu_data = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
            bad_cases: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
                ((cpu_data,), {"device": "cuda"}),
                (([1.0, 2.0, 3.0, 4.0],), {"device": "cpu"}),
                (([1.0, 2.0, 3.0, 4.0],), {}),
                (([1.0, 2.0, 3.0, 4.0],), {"device": "cuda:1"}),
                (([1.0, 2.0, 3.0, 4.0],), {"device": "cuda", "requires_grad": True}),
            )
            for bad_args, bad_kwargs in bad_cases:
                bad_g = torch.fx.Graph()
                bad_x = bad_g.placeholder("x")
                bad_c = bad_g.call_function(torch.tensor, bad_args, bad_kwargs)
                bad_g.output((bad_x, bad_c))
                bad_gm = torch.fx.GraphModule(nn.Module(), bad_g)
                self.servicer.reset_counts()
                with torch.no_grad():
                    remote.backend(bad_gm, [x])
                self.assertEqual(self.servicer.define_requests, [], f"expected abort for {bad_args!r} {bad_kwargs!r}")


if __name__ == "__main__":
    unittest.main()
