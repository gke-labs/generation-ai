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

from collections.abc import Callable
from concurrent import futures
import copy
import gc
import operator
import unittest

import grpc
import torch
from torch import nn

from vxpu import ops as _vxpu_ops, remote, worker_pb2, worker_pb2_grpc, worker_server

del _vxpu_ops


def _backward(loss: torch.Tensor, grad: torch.Tensor | None = None) -> None:
    fn: Callable[..., object] = getattr(loss, "backward")
    if grad is None:
        fn()
    else:
        fn(grad)


def _manual_seed(seed: int) -> None:
    fn: Callable[[int], object] = getattr(torch, "manual_seed")
    fn(seed)


def _opt_step(opt: torch.optim.Optimizer) -> None:
    fn: Callable[[], object] = getattr(opt, "step")
    fn()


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
        self.reject_define_after: int | None = None
        self._define_attempts = 0
        self.run_ops: list[str] = []
        self.define_ops: list[list[str]] = []
        self.call_handles: list[int] = []
        self.freed_functions: list[int] = []
        self.put_count = 0
        self.get_count = 0

    def reset_counts(self) -> None:
        self._define_attempts = 0
        self.run_ops.clear()
        self.define_ops.clear()
        self.call_handles.clear()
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
        return super().GetTensor(request, context)

    def RunOp(
        self, request: worker_pb2.RunOpRequest, context: grpc.ServicerContext
    ) -> worker_pb2.RunOpResponse:
        self.run_ops.append(request.op)
        return super().RunOp(request, context)

    def DefineFunction(
        self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.DefineFunctionResponse:
        attempt = self._define_attempts
        self._define_attempts += 1
        if self.reject_define or (self.reject_define_after is not None and attempt >= self.reject_define_after):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "injected DefineFunction rejection")
        self.define_ops.append([op.op for op in request.ops])
        return super().DefineFunction(request, context)

    def CallFunction(
        self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CallFunctionResponse:
        self.call_handles.append(int(request.handle))
        return super().CallFunction(request, context)

    def FreeFunctions(
        self, request: worker_pb2.FreeFunctionsRequest, context: grpc.ServicerContext
    ) -> worker_pb2.FreeFunctionsResponse:
        self.freed_functions.extend(int(h) for h in request.handles)
        return super().FreeFunctions(request, context)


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

    def test_unsupported_ops_non_remote_mixed_session_and_grad_fallbacks(self) -> None:
        """Falls back cleanly to eager for unsupported ops, CPU inputs, mixed sessions, and autograd."""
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
            self.assertEqual(self.servicer.call_handles, [])
            self.assertGreater(len(self.servicer.run_ops), 0)
            torch.testing.assert_close(got_rejected.cpu(), want)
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

            # 5. Grad-enabled inputs compile both forward and backward graphs via AOTAutograd.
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
        """Covers captured grad params, in-place captured buffers, zero RPC leaks, and autocast."""
        with remote.enable(router=self.address, device="cpu"):
            # 1. Module parameters with requires_grad=True outside torch.no_grad() compile both
            # forward and backward passes via AOTAutograd even when input x.requires_grad=False.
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

            # Direct lowering of an FX graph containing torch.tensor(..., device="cuda") issues 0 PutTensors.
            const_graph = torch.fx.Graph()
            n_t = const_graph.placeholder("t")
            n_c = const_graph.call_function(torch.tensor, ([1.0, 2.0, 3.0, 4.0],), {"device": "cuda"})
            n_sum = const_graph.call_function(operator.add, (n_t, n_c))
            const_graph.output(n_sum)
            gm_const = torch.fx.GraphModule(nn.Module(), const_graph)
            self.servicer.reset_counts()
            with torch.no_grad():
                lowered_const = remote.backend(gm_const, [x])
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.put_count, 0)
            self.assertEqual(self.servicer.get_count, 0)
            with torch.no_grad():
                torch.testing.assert_close(lowered_const(x).cpu(), want_const)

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

    def test_aot_autograd_lora_mlp_training_and_inplace_buffers(self) -> None:
        """Verifies multi-step LoRA+MLP AdamW parity, in-place buffers, SDPA, and autocast training."""
        class _LoRAMLP(nn.Module):
            step_buf: torch.Tensor
            ema_a: torch.Tensor

            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(8)
                self.base = nn.Linear(8, 16)
                self.base.weight.requires_grad_(False)
                self.base.bias.requires_grad_(False)
                self.lora_a = nn.Parameter(torch.randn(8, 4) * 0.1)
                self.lora_b = nn.Parameter(torch.randn(4, 16) * 0.1)
                self.head = nn.Linear(16, 4)
                self.register_buffer("step_buf", torch.zeros(1))
                self.register_buffer("ema_a", torch.zeros(8, 4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.step_buf.add_(1.0)
                with torch.no_grad():
                    self.ema_a.lerp_(self.lora_a, 0.1)
                h = self.norm(x)
                h = self.base(h) + (h @ self.lora_a) @ self.lora_b * 0.5
                return self.head(nn.functional.silu(h))

        with remote.enable(router=self.address, device="cpu"):
            _manual_seed(0)
            base_model = _LoRAMLP()
            eager_model = copy.deepcopy(base_model).to("cuda")
            comp_model = copy.deepcopy(base_model).to("cuda")
            opt_e = torch.optim.AdamW([p for p in eager_model.parameters() if p.requires_grad], lr=1e-2)
            opt_c = torch.optim.AdamW([p for p in comp_model.parameters() if p.requires_grad], lr=1e-2)
            xs = [torch.randn(3, 8, device="cuda") for _ in range(4)]
            ys = [torch.randn(3, 4, device="cuda") for _ in range(4)]
            grad_one = torch.ones((), device="cuda")

            def train_step(m: nn.Module, inp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return nn.functional.mse_loss(m(inp), target)

            compiled_step = torch.compile(train_step, backend=remote.backend)
            for step in range(4):
                opt_e.zero_grad()
                loss_e = train_step(eager_model, xs[step], ys[step])
                _backward(loss_e, grad_one)
                _opt_step(opt_e)

                opt_c.zero_grad()
                self.servicer.reset_counts()
                loss_c = compiled_step(comp_model, xs[step], ys[step])
                _backward(loss_c, grad_one)
                if step == 0:
                    self.assertEqual(len(self.servicer.define_ops), 2)
                    self.assertEqual(len(self.servicer.call_handles), 2)
                else:
                    self.assertEqual(self.servicer.define_ops, [])
                    self.assertEqual(len(self.servicer.call_handles), 2)
                    self.assertEqual(self.servicer.run_ops, [])
                _opt_step(opt_c)

                torch.testing.assert_close(loss_c.cpu(), loss_e.cpu(), rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(comp_model.step_buf.cpu(), eager_model.step_buf.cpu())
                torch.testing.assert_close(comp_model.ema_a.cpu(), eager_model.ema_a.cpu(), rtol=1e-4, atol=1e-4)
                for p_e, p_c in zip(eager_model.parameters(), comp_model.parameters(), strict=True):
                    torch.testing.assert_close(p_c.cpu(), p_e.cpu(), rtol=1e-4, atol=1e-4)

            # BatchNorm1d updates running_mean, running_var, and num_batches_tracked in place.
            torch.compiler.reset()
            bn_base = nn.BatchNorm1d(4)
            bn_e = copy.deepcopy(bn_base).to("cuda")
            bn_c = copy.deepcopy(bn_base).to("cuda")
            compiled_bn = torch.compile(bn_c, backend=remote.backend)
            for _ in range(2):
                bx_e = torch.randn(5, 4, device="cuda", requires_grad=True)
                bx_c = bx_e.detach().clone().requires_grad_(True)
                bn_e.zero_grad()
                bn_c.zero_grad()
                le = bn_e(bx_e).sum()
                _backward(le)
                lc = compiled_bn(bx_c).sum()
                _backward(lc)
                torch.testing.assert_close(lc.cpu(), le.cpu(), rtol=1e-4, atol=1e-4)
                assert bx_c.grad is not None and bx_e.grad is not None
                torch.testing.assert_close(bx_c.grad.cpu(), bx_e.grad.cpu(), rtol=1e-4, atol=1e-4)
                assert bn_c.running_mean is not None and bn_e.running_mean is not None
                assert bn_c.running_var is not None and bn_e.running_var is not None
                torch.testing.assert_close(bn_c.running_mean.cpu(), bn_e.running_mean.cpu(), rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(bn_c.running_var.cpu(), bn_e.running_var.cpu(), rtol=1e-4, atol=1e-4)

            # CrossEntropy, causal SDPA, and CUDA autocast all compile fw+bw via DefineFunction.
            torch.compiler.reset()
            logits_e = torch.randn(4, 6, device="cuda", requires_grad=True)
            logits_c = logits_e.detach().clone().requires_grad_(True)
            targets = torch.tensor([0, 2, 5, 1], device="cuda")

            def ce_loss(logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
                return nn.functional.cross_entropy(logits, tgt)

            _backward(ce_loss(logits_e, targets))
            self.servicer.reset_counts()
            compiled_ce = torch.compile(ce_loss, backend=remote.backend)
            _backward(compiled_ce(logits_c, targets))
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            assert logits_c.grad is not None and logits_e.grad is not None
            torch.testing.assert_close(logits_c.grad.cpu(), logits_e.grad.cpu())

            torch.compiler.reset()
            qe = torch.randn(1, 2, 6, 8, device="cuda", requires_grad=True)
            ke = torch.randn(1, 2, 6, 8, device="cuda", requires_grad=True)
            ve = torch.randn(1, 2, 6, 8, device="cuda", requires_grad=True)
            qc = qe.detach().clone().requires_grad_(True)
            kc = ke.detach().clone().requires_grad_(True)
            vc = ve.detach().clone().requires_grad_(True)

            def sdpa_ac_loss(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).sum()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                want_sdpa = sdpa_ac_loss(qe, ke, ve)
            _backward(want_sdpa)
            self.servicer.reset_counts()
            compiled_sdpa = torch.compile(sdpa_ac_loss, backend=remote.backend)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                got_sdpa = compiled_sdpa(qc, kc, vc)
            _backward(got_sdpa)
            self.assertEqual(len(self.servicer.define_ops), 2)
            self.assertEqual(len(self.servicer.call_handles), 2)
            for ops in self.servicer.define_ops:
                self.assertFalse(any("for_cpu" in op for op in ops))
            torch.testing.assert_close(got_sdpa.cpu(), want_sdpa.cpu(), rtol=1e-2, atol=1e-2)
            assert qc.grad is not None and qe.grad is not None
            torch.testing.assert_close(qc.grad.cpu(), qe.grad.cpu(), rtol=1e-2, atol=1e-2)

    def test_aot_autograd_graph_breaks_guards_fallbacks_and_gc(self) -> None:
        """Verifies graph breaks, Python guards, backward fallback, host fallback, and GC cleanup."""
        with remote.enable(router=self.address, device="cpu") as sess:
            t_in = torch.ones(2, 4, device="cuda")

            # 1. Graph break (.item()) and Python branch guard during training preserve gradients.
            def guarded_train(t: torch.Tensor, w: torch.Tensor, scale_up: bool) -> torch.Tensor:
                h = torch.relu(t @ w)
                if h.detach().sum().item() > 0.0:
                    return (h * (2.0 if scale_up else 0.5)).sum()
                return (h * -1.0).sum()

            compiled_guarded = torch.compile(guarded_train, backend=remote.backend)
            for flag in (True, False, True):
                w_e = torch.randn(4, 4, device="cuda", requires_grad=True)
                w_c = w_e.detach().clone().requires_grad_(True)
                _backward(guarded_train(t_in, w_e, flag))
                _backward(compiled_guarded(t_in, w_c, flag))
                assert w_c.grad is not None and w_e.grad is not None
                torch.testing.assert_close(w_c.grad.cpu(), w_e.grad.cpu())

            # 2. Backward-only DefineFunction rejection replays forward and falls back backward cleanly.
            torch.compiler.reset()
            lin_base = nn.Linear(4, 2)
            lin_e = copy.deepcopy(lin_base).to("cuda")
            lin_c = copy.deepcopy(lin_base).to("cuda")
            _backward(lin_e(t_in).sum())

            self.servicer.reset_counts()
            self.servicer.reject_define_after = 1
            compiled_lin = torch.compile(lin_c, backend=remote.backend)
            _backward(compiled_lin(t_in).sum())
            self.servicer.reject_define_after = None
            self.assertEqual(len(self.servicer.define_ops), 1)
            self.assertEqual(len(self.servicer.call_handles), 1)
            assert lin_c.weight.grad is not None and lin_e.weight.grad is not None
            assert lin_c.bias.grad is not None and lin_e.bias.grad is not None
            torch.testing.assert_close(lin_c.weight.grad.cpu(), lin_e.weight.grad.cpu())
            torch.testing.assert_close(lin_c.bias.grad.cpu(), lin_e.bias.grad.cpu())

            # 3. Host transfer inside a grad-enabled graph falls back cleanly to eager autograd.
            torch.compiler.reset()
            gx_e = torch.randn(2, 4, device="cuda", requires_grad=True)
            gx_c = gx_e.detach().clone().requires_grad_(True)

            def to_cpu_grad(t: torch.Tensor) -> torch.Tensor:
                return (t.to("cpu") * 3.0).sum()

            _backward(to_cpu_grad(gx_e))
            self.servicer.reset_counts()
            compiled_host_grad = torch.compile(to_cpu_grad, backend=remote.backend)
            _backward(compiled_host_grad(gx_c))
            self.assertEqual(self.servicer.define_ops, [])
            self.assertEqual(self.servicer.call_handles, [])
            assert gx_c.grad is not None and gx_e.grad is not None
            torch.testing.assert_close(gx_c.grad.cpu(), gx_e.grad.cpu())

            # 4. Deleting a compiled training graph frees both forward and backward function handles.
            torch.compiler.reset()
            self.servicer.reset_counts()

            def gc_train(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return torch.relu(a @ b).sum()

            compiled_gc = torch.compile(gc_train, backend=remote.backend)
            ga = torch.randn(2, 4, device="cuda", requires_grad=True)
            gb = torch.randn(4, 3, device="cuda", requires_grad=True)
            _backward(compiled_gc(ga, gb))
            handles = list(dict.fromkeys(self.servicer.call_handles))
            self.assertEqual(len(handles), 2)
            del compiled_gc, ga, gb
            torch.compiler.reset()
            gc.collect()
            sess.flush_frees()
            for handle in handles:
                self.assertIn(handle, self.servicer.freed_functions)


if __name__ == "__main__":
    unittest.main()
