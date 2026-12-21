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

"""End-to-end tests and microbenchmark for the torch_vxpu PrivateUse1 prototype.

All tests execute inside an isolated subprocess because PyTorch PrivateUse1
backend registration is process-global and must not affect other test modules
in the same test runner process.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
import unittest
from concurrent import futures
from typing import Any

import grpc


class TestTorchVxpuPrototype(unittest.TestCase):
    """Runs torch_vxpu tests inside isolated subprocesses."""

    def test_import_has_no_global_privateuse1_side_effect(self) -> None:
        code = "; ".join([
            "import sys, torch",
            "from vxpu import remote, remote_pretrained",
            "assert 'torch_vxpu' not in sys.modules, 'importing vxpu.remote/remote_pretrained imported torch_vxpu'",
            "assert not hasattr(torch, 'vxpu'), 'vxpu.remote_pretrained registered torch.vxpu'",
            "import torch_vxpu",
            "assert not hasattr(torch, 'vxpu'), 'import torch_vxpu registered torch.vxpu'",
            "acc = torch.accelerator.current_accelerator(check_available=False)",
            "assert acc is None or acc.type != 'vxpu', f'unexpected accelerator: {acc}'",
        ])
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"import side-effect check failed (rc={proc.returncode}):\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )

    def test_torch_vxpu_in_isolated_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--run-suite"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"isolated torch_vxpu subprocess failed (rc={proc.returncode}):\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )


def _run_in_subprocess() -> int:
    import torch
    import torch.nn as nn

    import torch_vxpu
    from vxpu import remote, worker_pb2, worker_pb2_grpc, worker_server

    def _seed(val: int) -> None:
        seed_fn: Any = getattr(torch, "manual_seed")
        seed_fn(val)

    def _backward(t: torch.Tensor) -> None:
        bwd_fn: Any = getattr(t, "backward")
        bwd_fn()

    def _step(opt: torch.optim.Optimizer) -> None:
        step_fn: Any = getattr(opt, "step")
        step_fn()

    class _CountingServicer(worker_server.TensorWorkerServicer):
        def __init__(self) -> None:
            super().__init__(default_device="cpu")
            self.define_calls: int = 0
            self.call_calls: int = 0
            self.free_handles_count: int = 0
            self.freed_handles: list[int] = []

        def DefineFunction(
            self,
            request: worker_pb2.DefineFunctionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.DefineFunctionResponse:
            self.define_calls += 1
            return super().DefineFunction(request, context)

        def CallFunction(
            self,
            request: worker_pb2.CallFunctionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.CallFunctionResponse:
            self.call_calls += 1
            return super().CallFunction(request, context)

        def RunOps(
            self,
            request: worker_pb2.RunOpsRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.RunOpsResponse:
            for op in request.ops:
                self.free_handles_count += len(op.free_handles)
                self.freed_handles.extend(int(h) for h in op.free_handles)
            return super().RunOps(request, context)

        def FreeTensors(
            self,
            request: worker_pb2.FreeTensorsRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.FreeTensorsResponse:
            self.free_handles_count += len(request.handles)
            self.freed_handles.extend(int(h) for h in request.handles)
            return super().FreeTensors(request, context)

    class _IsolatedSuite(unittest.TestCase):
        servicer: _CountingServicer
        server: grpc.Server
        addr: str

        def setUp(self) -> None:
            self.servicer = _CountingServicer()
            self.server = grpc.server(
                futures.ThreadPoolExecutor(max_workers=4),
                options=[
                    ("grpc.max_send_message_length", worker_server.MAX_MESSAGE_BYTES),
                    ("grpc.max_receive_message_length", worker_server.MAX_MESSAGE_BYTES),
                ],
            )
            worker_pb2_grpc.add_TensorWorkerServicer_to_server(self.servicer, self.server)
            port = self.server.add_insecure_port("127.0.0.1:0")
            self.server.start()
            self.addr = f"127.0.0.1:{port}"

        def tearDown(self) -> None:
            torch_vxpu.disconnect()
            remote.disable()
            self.server.stop(grace=1)
            self.servicer.close()

        def test_device_and_accelerator_registration(self) -> None:
            torch_vxpu.register()
            self.assertTrue(torch.accelerator.is_available())
            self.assertEqual(torch.accelerator.current_accelerator(), torch.device("vxpu"))
            vxpu_mod: Any = getattr(torch, "vxpu")
            self.assertTrue(vxpu_mod.is_available())
            self.assertEqual(vxpu_mod.device_count(), 1)
            self.assertEqual(torch.device("vxpu"), torch.device("vxpu"))

            # Valid set_device inputs succeed; invalid strings, non-vxpu devices, and bools fail.
            vxpu_mod.set_device(0)
            vxpu_mod.set_device("vxpu")
            vxpu_mod.set_device("vxpu:0")
            vxpu_mod.set_device(torch.device("vxpu:0"))
            for bad_dev in ("vxpu:1", "cuda:0", "cpu", "invalid", torch.device("cuda:0"), torch.device("cpu"), 1, -1):
                with self.assertRaises((ValueError, RuntimeError)):
                    vxpu_mod.set_device(bad_dev)
            with self.assertRaises(TypeError):
                vxpu_mod.set_device(True)

            with torch_vxpu.connect(self.addr, device="cpu"):
                t = torch.ones((2, 3)).to("vxpu")
                self.assertEqual(t.device, torch.device("vxpu:0"))
                self.assertTrue(bool(getattr(t, "is_vxpu")))
                self.assertTrue(torch.allclose(t.cpu(), torch.ones((2, 3))))

        def test_tensor_transfer_ops_views_and_handle_cleanup(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                _seed(7)
                x_cpu = torch.randn(4, 4)
                x = x_cpu.to("vxpu")
                y = (x @ x.T + 1.0).relu().cpu()
                y_ref = (x_cpu @ x_cpu.T + 1.0).relu()
                self.assertTrue(torch.allclose(y, y_ref, atol=1e-5))

                # Views, chained slices, and scalar extraction (.item()).
                v = x[0:4, :][1:3, 1:4].T.contiguous()
                v_ref = x_cpu[0:4, :][1:3, 1:4].T.contiguous()
                self.assertTrue(torch.allclose(v.cpu(), v_ref, atol=1e-5))
                self.assertTrue(torch.allclose(x.view(-1).cpu(), x_cpu.view(-1), atol=1e-5))
                self.assertAlmostEqual(float(x.sum().item()), float(x_cpu.sum().item()), places=4)

                # Verify storage destruction queues handle frees without leaking.
                before_frees = self.servicer.free_handles_count
                tmp = (x + 2.0) * 3.0
                _ = tmp.shape
                del tmp
                gc.collect()
                torch_vxpu.flush()
                self.assertGreater(self.servicer.free_handles_count, before_frees)

        def test_session_epoch_isolation_and_stale_handle_safety(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                stale = (torch.ones((2, 2)).to("vxpu") + 1.0)
                torch_vxpu.flush()

            # Resizing a materialized tensor with no active session fails without changing shape.
            with self.assertRaises(RuntimeError):
                stale.resize_((4, 4))
            self.assertEqual(tuple(stale.shape), (2, 2))

            with torch_vxpu.connect(self.addr, device="cpu"):
                live = (torch.full((2, 2), 5.0).to("vxpu") + 2.0)
                torch_vxpu.flush()

                # Using or resizing a stale tensor from a previous session must fail cleanly.
                with self.assertRaises(RuntimeError):
                    _ = stale.cpu()
                with self.assertRaises(RuntimeError):
                    stale.resize_((3, 3))
                self.assertEqual(tuple(stale.shape), (2, 2))

                # Collecting the stale tensor must not free the live tensor in the new session.
                del stale
                gc.collect()
                torch_vxpu.flush()
                self.assertTrue(torch.allclose(live.cpu(), torch.full((2, 2), 7.0)))

        def test_resize_memory_format_out_resize_and_set_metadata(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                # 1. channels_last resize_ matches CPU strides on both client and worker.
                t = torch.ones((1, 2, 3, 4)).to("vxpu")
                t.resize_((1, 2, 3, 4), memory_format=torch.channels_last)
                ref_cl = torch.ones((1, 2, 3, 4))
                ref_cl.resize_((1, 2, 3, 4), memory_format=torch.channels_last)
                self.assertEqual(tuple(t.stride()), tuple(ref_cl.stride()))
                t.fill_(3.0)
                self.assertTrue(torch.allclose(t.cpu(), torch.full((1, 2, 3, 4), 3.0)))

                # 2. Non-empty out= tensor resized by op updates client metadata to match worker.
                a_cpu = torch.randn(4, 4)
                b_cpu = torch.randn(4, 4)
                out = torch.empty((2, 2), device="vxpu")
                torch.add(a_cpu.to("vxpu"), b_cpu.to("vxpu"), out=out)
                self.assertEqual(tuple(out.shape), (4, 4))
                self.assertTrue(torch.allclose(out.cpu(), a_cpu + b_cpu, atol=1e-5))

                # 3. Positional metadata-mutating op (set_) updates client shape and strides.
                dst = torch.zeros((2, 2)).to("vxpu")
                src_cpu = torch.arange(12, dtype=torch.float32).reshape(3, 4)
                src = src_cpu.to("vxpu")
                torch.ops.aten.set_.source_Tensor(dst, src)
                self.assertEqual(tuple(dst.shape), (3, 4))
                self.assertTrue(torch.allclose(dst.cpu(), src_cpu))

                # 4. Invalid ScalarType integer is rejected by _C.wrap_handle.
                ext = torch_vxpu.ensure_registered()
                with self.assertRaises(RuntimeError):
                    ext.wrap_handle(1, [2], [1], -1)
                with self.assertRaises(RuntimeError):
                    ext.wrap_handle(1, [2], [1], 9999)

        def test_flush_ops_failure_still_frees_drained_handles(self) -> None:
            # 1. Retry path: RunOps failure restores ops and frees without eager freeing;
            #    the retried flush() frees each drained handle exactly once.
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                x = torch.ones((2, 2)).to("vxpu")
                tmp = x + 1.0
                torch_vxpu.flush()
                del tmp
                gc.collect()

                # Queue an op and simulate a RunOps failure on the stub.
                y = x + 2.0
                orig_run_ops: Any = getattr(sess._stub, "RunOps")  # pyright: ignore[reportPrivateUsage]
                before_len = len(self.servicer.freed_handles)

                def _fail_run_ops(*args: object, **kwargs: object) -> object:
                    del args, kwargs
                    raise RuntimeError("injected RunOps failure")

                setattr(sess._stub, "RunOps", _fail_run_ops)  # pyright: ignore[reportPrivateUsage]
                try:
                    with self.assertRaises(RuntimeError):
                        torch_vxpu.flush()
                finally:
                    setattr(sess._stub, "RunOps", orig_run_ops)  # pyright: ignore[reportPrivateUsage]

                # No handles were eagerly freed while RunOps failed.
                self.assertEqual(len(self.servicer.freed_handles), before_len)

                # Retried flush() runs the preserved batch and frees each handle once.
                torch_vxpu.flush()
                freed_after_retry = self.servicer.freed_handles[before_len:]
                self.assertGreater(len(freed_after_retry), 0)
                self.assertEqual(len(freed_after_retry), len(set(freed_after_retry)))
                self.assertTrue(torch.allclose(y.cpu(), torch.full((2, 2), 3.0)))

            # 2. Abandon path: if the caller disconnects instead of retrying flush(),
            #    preserved handles are freed on disconnect().
            with torch_vxpu.connect(self.addr, device="cpu") as sess2:
                x2 = torch.ones((2, 2)).to("vxpu")
                tmp2 = x2 + 1.0
                torch_vxpu.flush()
                del tmp2
                gc.collect()

                _ = x2 + 2.0
                orig_run_ops2: Any = getattr(sess2._stub, "RunOps")  # pyright: ignore[reportPrivateUsage]
                before_disconnect_len = len(self.servicer.freed_handles)

                def _fail_run_ops2(*args: object, **kwargs: object) -> object:
                    del args, kwargs
                    raise RuntimeError("injected RunOps failure")

                setattr(sess2._stub, "RunOps", _fail_run_ops2)  # pyright: ignore[reportPrivateUsage]
                try:
                    with self.assertRaises(RuntimeError):
                        torch_vxpu.flush()
                finally:
                    setattr(sess2._stub, "RunOps", orig_run_ops2)  # pyright: ignore[reportPrivateUsage]

                self.assertEqual(len(self.servicer.freed_handles), before_disconnect_len)
                torch_vxpu.disconnect()
                freed_on_disconnect = self.servicer.freed_handles[before_disconnect_len:]
                self.assertGreater(len(freed_on_disconnect), 0)
                self.assertEqual(len(freed_on_disconnect), len(set(freed_on_disconnect)))

        def test_nn_module_backward_and_adamw(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                torch_vxpu.reset_stats()
                _seed(11)
                m_cpu = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
                m_vxpu = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
                m_vxpu.load_state_dict(m_cpu.state_dict())
                m_vxpu.to("vxpu")

                opt_cpu = torch.optim.AdamW(m_cpu.parameters(), lr=1e-2)
                opt_vxpu = torch.optim.AdamW(m_vxpu.parameters(), lr=1e-2)

                inp_cpu = torch.randn(3, 8)
                tgt_cpu = torch.randn(3, 4)
                inp_vxpu = inp_cpu.to("vxpu")
                tgt_vxpu = tgt_cpu.to("vxpu")

                for _ in range(3):
                    opt_cpu.zero_grad()
                    loss_cpu = nn.functional.mse_loss(m_cpu(inp_cpu), tgt_cpu)
                    _backward(loss_cpu)
                    _step(opt_cpu)

                    opt_vxpu.zero_grad()
                    loss_vxpu = nn.functional.mse_loss(m_vxpu(inp_vxpu), tgt_vxpu)
                    _backward(loss_vxpu)
                    _step(opt_vxpu)

                    self.assertAlmostEqual(
                        float(loss_vxpu.item()), float(loss_cpu.item()), places=5
                    )

                for (_, p_cpu), (_, p_vxpu) in zip(
                    m_cpu.named_parameters(), m_vxpu.named_parameters()
                ):
                    self.assertTrue(
                        torch.allclose(p_vxpu.detach().cpu(), p_cpu.detach(), atol=1e-5)
                    )

                st = torch_vxpu.stats()
                self.assertEqual(st["sync_fallback_calls"], 0)
                self.assertGreater(st["out_fast_path_calls"], 0)
                self.assertGreater(st["meta_fast_path_calls"], 0)

        def test_attach_and_reattach_existing_remote_session(self) -> None:
            with remote.enable(router=self.addr, device="cpu") as rsess:
                a_cpu = torch.randn(4, 4)
                with torch_vxpu.use_session(rsess):
                    # Keep a client-allocated vxpu tensor alive across detach.
                    kept = a_cpu.to("vxpu") + 1.0
                    torch_vxpu.flush()
                self.assertFalse(rsess.closed)

                # Re-attaching must continue allocating monotonic handles without colliding.
                with torch_vxpu.use_session(rsess):
                    a_v = a_cpu.to("vxpu")
                    out_v = (a_v @ a_v.T + 1.0).relu().cpu()
                    self.assertTrue(
                        torch.allclose(out_v, (a_cpu @ a_cpu.T + 1.0).relu(), atol=1e-5)
                    )
                del kept
                self.assertFalse(rsess.closed)

        def test_torch_compile_shared_remote_backend(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                    return (a @ b.T + 1.0).relu()

                _seed(19)
                a_cpu = torch.randn(4, 4)
                b_cpu = torch.randn(4, 4)
                ref = fn(a_cpu, b_cpu)
                a_ref_g = a_cpu.clone().requires_grad_(True)
                b_ref_g = b_cpu.clone().requires_grad_(True)
                _backward(fn(a_ref_g, b_ref_g).sum())
                assert a_ref_g.grad is not None and b_ref_g.grad is not None

                # 1. backend="eager"
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                c_eager = torch.compile(fn, backend="eager")
                self.assertTrue(
                    torch.allclose(c_eager(a_cpu.to("vxpu"), b_cpu.to("vxpu")).cpu(), ref, atol=1e-5)
                )

                # 2. backend="aot_eager" (forward + backward)
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                c_aot = torch.compile(fn, backend="aot_eager")
                a_vg = a_cpu.to("vxpu").requires_grad_(True)
                b_vg = b_cpu.to("vxpu").requires_grad_(True)
                out_aot = c_aot(a_vg, b_vg)
                _backward(out_aot.sum())
                assert a_vg.grad is not None and b_vg.grad is not None
                self.assertTrue(torch.allclose(out_aot.detach().cpu(), ref, atol=1e-5))
                self.assertTrue(torch.allclose(a_vg.grad.cpu(), a_ref_g.grad, atol=1e-5))
                self.assertTrue(torch.allclose(b_vg.grad.cpu(), b_ref_g.grad, atol=1e-5))

                # 3. Shared vxpu.remote.backend lowers PrivateUse1 fwd+bwd to DefineFunction/CallFunction
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                before_define = self.servicer.define_calls
                before_call = self.servicer.call_calls
                c_rem = torch.compile(fn, backend=remote.backend)
                a_vg2 = a_cpu.to("vxpu").requires_grad_(True)
                b_vg2 = b_cpu.to("vxpu").requires_grad_(True)
                out_rem = c_rem(a_vg2, b_vg2)
                _backward(out_rem.sum())
                assert a_vg2.grad is not None and b_vg2.grad is not None
                self.assertTrue(torch.allclose(out_rem.detach().cpu(), ref, atol=1e-5))
                self.assertTrue(torch.allclose(a_vg2.grad.cpu(), a_ref_g.grad, atol=1e-5))
                self.assertTrue(torch.allclose(b_vg2.grad.cpu(), b_ref_g.grad, atol=1e-5))
                self.assertGreaterEqual(self.servicer.define_calls - before_define, 2)
                self.assertGreaterEqual(self.servicer.call_calls - before_call, 2)

                # 4. nn.Sequential with shared vxpu.remote.backend (both no_grad and grad)
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                m_cpu = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
                m_vxpu = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
                m_vxpu.load_state_dict(m_cpu.state_dict())
                m_vxpu.to("vxpu")
                cm = torch.compile(m_vxpu, backend=remote.backend)
                inp = torch.randn(3, 8)
                with torch.no_grad():
                    self.assertTrue(
                        torch.allclose(cm(inp.to("vxpu")).cpu(), m_cpu(inp), atol=1e-5)
                    )

                # 5. Host transfer (.to("cpu")) inside a compiled graph must return a CPU tensor,
                #    falling back cleanly instead of wrapping the output as vxpu.
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                def fn_to_cpu(x: torch.Tensor) -> torch.Tensor:
                    return (x + 1.0).to("cpu")

                c_cpu = torch.compile(fn_to_cpu, backend=remote.backend)
                out_cpu = c_cpu(a_cpu.to("vxpu"))
                self.assertEqual(out_cpu.device.type, "cpu")
                self.assertTrue(torch.allclose(out_cpu, a_cpu + 1.0, atol=1e-5))

        def test_queued_500_op_batch(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                torch_vxpu.set_batch_limit(2000)
                a = torch.ones((16, 16)).to("vxpu")
                b = torch.ones((16, 16)).to("vxpu")
                x = a.clone()
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                for _ in range(500):
                    x.add_(b)
                st = torch_vxpu.stats()
                self.assertEqual(st["flushes"], 0)
                self.assertEqual(st["queued_ops"], 500)
                self.assertEqual(st["sync_fallback_calls"], 0)
                out = x.cpu()
                self.assertAlmostEqual(float(out[0, 0].item()), 501.0, places=4)

        def _pretrained_fixture(self) -> Any:
            import contextlib
            import hashlib
            import shutil
            import tempfile
            from collections.abc import Callable, Generator
            from dataclasses import dataclass
            from unittest import mock

            from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
            from transformers import modeling_utils
            from transformers.utils import hub as tf_hub

            class _PretrainedServicer(worker_server.TensorWorkerServicer):
                def __init__(self, blob_dir: str, sha: str) -> None:
                    super().__init__(default_device="cpu", blob_dir=blob_dir)
                    self._sha = sha
                    self.loaded_artifacts: list[str] = []
                    self.put_bytes: int = 0
                    self.put_shapes: list[tuple[int, ...]] = []
                    self.created_sessions: list[str] = []
                    self.closed_sessions: list[str] = []
                    self.fail_load_code: grpc.StatusCode | None = None
                    self.inject_unsupported_dtype: bool = False

                def reset_counters(self) -> None:
                    self.loaded_artifacts.clear()
                    self.put_bytes = 0
                    self.put_shapes.clear()

                def live_tensors(self, session_id: str) -> int:
                    sessions: dict[str, Any] = getattr(self, "_sessions")
                    sess = sessions.get(session_id)
                    if sess is None:
                        return 0
                    return sum(int(t.handle_count) for t in sess.memory.session_occupancy(session_id))

                def CreateSession(
                    self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
                ) -> worker_pb2.CreateSessionResponse:
                    resp = super().CreateSession(request, context)
                    self.created_sessions.append(resp.session_id)
                    return resp

                def CloseSession(
                    self, request: worker_pb2.CloseSessionRequest, context: grpc.ServicerContext
                ) -> worker_pb2.CloseSessionResponse:
                    resp = super().CloseSession(request, context)
                    self.closed_sessions.append(request.session_id)
                    return resp

                def PutTensor(
                    self, request: worker_pb2.PutTensorRequest, context: grpc.ServicerContext
                ) -> worker_pb2.PutTensorResponse:
                    self.put_bytes += len(request.data)
                    self.put_shapes.append(tuple(int(d) for d in request.shape))
                    return super().PutTensor(request, context)

                def LoadModelWeights(
                    self, request: worker_pb2.LoadModelWeightsRequest, context: grpc.ServicerContext
                ) -> worker_pb2.LoadModelWeightsResponse:
                    self.loaded_artifacts.append(request.artifact)
                    if self.fail_load_code is not None:
                        context.abort(self.fail_load_code, "simulated LoadModelWeights failure")
                    if request.artifact != "org/model:main":
                        context.abort(grpc.StatusCode.NOT_FOUND, f"unknown artifact {request.artifact}")
                    req = worker_pb2.LoadModelWeightsRequest(
                        session_id=request.session_id,
                        artifact=request.artifact,
                        blobs=[worker_pb2.WeightBlob(sha256=self._sha, filename="model.safetensors")],
                        tensor_names=list(request.tensor_names),
                    )
                    resp = super().LoadModelWeights(req, context)
                    if self.inject_unsupported_dtype:
                        sess = getattr(self, "_sessions")[request.session_id]
                        bad_meta = sess.store_tensor(torch.zeros((2,), dtype=torch.uint16))
                        resp.weights.append(
                            worker_pb2.NamedTensorMeta(name="unsupported.scale", tensor=bad_meta)
                        )
                    return resp

            @dataclass
            class _Fixture:
                addr: str
                model_dir: str
                servicer: _PretrainedServicer
                stock_calls: list[tuple[str, list[str]]]
                auto_load: Callable[..., Any]
                ids: torch.Tensor
                ref_logits: torch.Tensor
                pretrained_cls: Any
                tf_hub: Any
                pre_fp: Any
                pre_cf: Any

            @contextlib.contextmanager
            def _open() -> Generator[_Fixture, None, None]:
                auto_load: Callable[..., Any] = getattr(AutoModelForCausalLM, "from_pretrained")
                with tempfile.TemporaryDirectory() as tmp:
                    blob_dir = os.path.join(tmp, "blobs")
                    model_dir = os.path.join(tmp, "model")
                    os.makedirs(blob_dir)
                    _seed(0)
                    cfg = Qwen2Config(
                        vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=64, tie_word_embeddings=True,
                    )
                    getattr(Qwen2ForCausalLM(cfg), "save_pretrained")(model_dir)
                    st_path = os.path.join(model_dir, "model.safetensors")
                    with open(st_path, "rb") as f:
                        sha = hashlib.sha256(f.read()).hexdigest()
                    shutil.copyfile(st_path, os.path.join(blob_dir, sha))

                    ref_model: Any = auto_load(model_dir, dtype=torch.bfloat16).eval()
                    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                    with torch.no_grad():
                        ref_logits: torch.Tensor = ref_model(ids).logits

                    servicer = _PretrainedServicer(blob_dir, sha)
                    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
                    worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
                    port = server.add_insecure_port("127.0.0.1:0")
                    server.start()
                    orig_cached_files: Any = getattr(tf_hub, "cached_files")
                    stock_calls: list[tuple[str, list[str]]] = []

                    def _redirect(path_or_repo_id: str, filenames: list[str], **kwargs: Any) -> Any:
                        if path_or_repo_id == "org/model":
                            stock_calls.append((path_or_repo_id, list(filenames)))
                            return [os.path.join(model_dir, name) for name in filenames]
                        return orig_cached_files(path_or_repo_id, filenames, **kwargs)

                    pretrained_cls: Any = modeling_utils.PreTrainedModel
                    try:
                        setattr(tf_hub, "cached_files", _redirect)
                        pre_fp = pretrained_cls.__dict__["from_pretrained"]
                        pre_cf = tf_hub.__dict__["cached_files"]
                        with mock.patch("transformers.models.auto.auto_factory.resolve_revision", return_value="main"):
                            yield _Fixture(
                                addr=f"127.0.0.1:{port}",
                                model_dir=model_dir,
                                servicer=servicer,
                                stock_calls=stock_calls,
                                auto_load=auto_load,
                                ids=ids,
                                ref_logits=ref_logits,
                                pretrained_cls=pretrained_cls,
                                tf_hub=tf_hub,
                                pre_fp=pre_fp,
                                pre_cf=pre_cf,
                            )
                    finally:
                        torch_vxpu.disconnect()
                        remote.disable()
                        setattr(tf_hub, "cached_files", orig_cached_files)
                        server.stop(grace=1)
                        servicer.close()

            return _open()

        def test_from_pretrained_zero_upload_hydration(self) -> None:
            from vxpu import remote_pretrained

            with self._pretrained_fixture() as fx:
                with torch_vxpu.connect(fx.addr, device="cpu") as vsess:
                    self.assertIsNot(fx.pretrained_cls.__dict__["from_pretrained"], fx.pre_fp)
                    for dm in ({"": "vxpu"}, "vxpu", "vxpu:0", torch.device("vxpu")):
                        fx.servicer.reset_counters()
                        fx.stock_calls.clear()
                        model: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map=dm).eval()
                        self.assertEqual(fx.servicer.loaded_artifacts, ["org/model:main"])
                        self.assertFalse(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))
                        self.assertLess(fx.servicer.put_bytes, 128)
                        param_shapes = {tuple(int(d) for d in p.shape) for p in model.parameters()}
                        self.assertFalse(any(s in param_shapes for s in fx.servicer.put_shapes))
                        self.assertEqual(model.model.embed_tokens.weight.device, torch.device("vxpu:0"))
                        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                        self.assertEqual(len(remote_pretrained._stub_registry), 0)  # pyright: ignore[reportPrivateUsage]
                        with torch.no_grad():
                            out: torch.Tensor = model(fx.ids.to("vxpu")).logits.cpu()
                        torch.testing.assert_close(out, fx.ref_logits, atol=1e-2, rtol=1e-2)
                        del model
                        gc.collect()
                        vsess.flush_frees()
                        self.assertEqual(fx.servicer.live_tensors(vsess.session_id), 0)

                self.assertIs(fx.pretrained_cls.__dict__["from_pretrained"], fx.pre_fp)
                self.assertIs(fx.tf_hub.__dict__["cached_files"], fx.pre_cf)

        def test_from_pretrained_fallbacks_and_unsupported_dtypes(self) -> None:
            from vxpu import remote_pretrained

            with self._pretrained_fixture() as fx:
                with torch_vxpu.connect(fx.addr, device="cpu") as vsess:
                    # Standalone device_map="auto", device_map="cpu", and local paths skip LoadModelWeights.
                    for path, dm in (("org/model", "auto"), ("org/model", "cpu"), (fx.model_dir, {"": "vxpu"})):
                        fx.servicer.reset_counters()
                        fx.stock_calls.clear()
                        m_skip: Any = fx.auto_load(path, dtype=torch.bfloat16, device_map=dm)
                        self.assertEqual(fx.servicer.loaded_artifacts, [])
                        del m_skip

                    # LoadModelWeights RPC failure falls back cleanly to stock download.
                    fx.servicer.fail_load_code = grpc.StatusCode.FAILED_PRECONDITION
                    fx.servicer.reset_counters()
                    fx.stock_calls.clear()
                    fb: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map={"": "vxpu"}).eval()
                    self.assertEqual(fx.servicer.loaded_artifacts, ["org/model:main"])
                    self.assertTrue(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))
                    self.assertEqual(fb.model.embed_tokens.weight.device, torch.device("vxpu:0"))
                    with torch.no_grad():
                        torch.testing.assert_close(fb(fx.ids.to("vxpu")).logits.cpu(), fx.ref_logits, atol=1e-2, rtol=1e-2)
                    del fb
                    gc.collect()
                    vsess.flush_frees()
                    fx.servicer.fail_load_code = None

                    # Unsupported weight dtype frees all worker handles and falls back cleanly.
                    fx.servicer.inject_unsupported_dtype = True
                    with self.assertRaises(ValueError):
                        vsess.load_model_weights("org/model:main")
                    self.assertEqual(fx.servicer.live_tensors(vsess.session_id), 0)

                    fx.servicer.reset_counters()
                    fx.stock_calls.clear()
                    fb2: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map={"": "vxpu"}).eval()
                    self.assertEqual(fx.servicer.loaded_artifacts, ["org/model:main"])
                    self.assertTrue(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))
                    with torch.no_grad():
                        torch.testing.assert_close(fb2(fx.ids.to("vxpu")).logits.cpu(), fx.ref_logits, atol=1e-2, rtol=1e-2)

            # Malformed "tpu:..." strings on an XLA session return False instead of raising ValueError.
            class _FakeXlaSession:
                device = torch.device("xla:0")
                closed = False

                def load_model_weights(self, artifact: str) -> dict[str, torch.Tensor]:
                    del artifact
                    return {}

                def flush_frees(self) -> None:
                    return

            xla_sess = _FakeXlaSession()
            self.assertTrue(remote_pretrained._targets_remote_device(xla_sess, "tpu:0"))  # pyright: ignore[reportPrivateUsage]
            for bad_tpu in ("tpu:abc", "tpu:", "tpu:-1", "tpu:1"):
                self.assertFalse(remote_pretrained._targets_remote_device(xla_sess, bad_tpu))  # pyright: ignore[reportPrivateUsage]

        def test_from_pretrained_env_config_and_coexistence(self) -> None:
            from vxpu import plan

            with self._pretrained_fixture() as fx:
                # VXPU_REMOTE_PRETRAINED=0 skips hook installation and LoadModelWeights.
                with plan.override_env("VXPU_REMOTE_PRETRAINED", "0"):
                    with torch_vxpu.connect(fx.addr, device="cpu"):
                        self.assertIs(fx.pretrained_cls.__dict__["from_pretrained"], fx.pre_fp)
                        fx.servicer.reset_counters()
                        fx.stock_calls.clear()
                        _ = fx.auto_load("org/model", dtype=torch.bfloat16, device_map={"": "vxpu"})
                        self.assertEqual(fx.servicer.loaded_artifacts, [])
                        self.assertTrue(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))

                # Invalid VXPU_REMOTE_PRETRAINED closes the newly created worker session without leaking.
                fx.servicer.created_sessions.clear()
                fx.servicer.closed_sessions.clear()
                with plan.override_env("VXPU_REMOTE_PRETRAINED", "invalid"):
                    with self.assertRaises(plan.ConfigError):
                        torch_vxpu.connect(fx.addr, device="cpu")
                self.assertEqual(len(fx.servicer.created_sessions), 1)
                self.assertEqual(fx.servicer.closed_sessions, fx.servicer.created_sessions)
                self.assertIs(fx.pretrained_cls.__dict__["from_pretrained"], fx.pre_fp)

                # Coexistence via use_session(): vxpu targets hydrate on VxpuSession; cuda/auto stay on RemoteSession.
                with remote.enable(router=fx.addr, device="cpu") as rsess:
                    with torch_vxpu.use_session(rsess):
                        fx.servicer.reset_counters()
                        fx.stock_calls.clear()
                        m_vxpu: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map={"": "vxpu"}).eval()
                        self.assertEqual(m_vxpu.model.embed_tokens.weight.device, torch.device("vxpu:0"))
                        self.assertEqual(fx.servicer.loaded_artifacts, ["org/model:main"])
                        self.assertFalse(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))

                        fx.servicer.reset_counters()
                        fx.stock_calls.clear()
                        m_rem: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map="cuda").eval()
                        self.assertIsInstance(m_rem.model.embed_tokens.weight, remote.RemoteTensor)
                        self.assertEqual(fx.servicer.loaded_artifacts, ["org/model:main"])
                        self.assertFalse(any(f.endswith(".safetensors") for _, fs in fx.stock_calls for f in fs))

                        # device_map="auto" does not get hijacked by VxpuSession.
                        fx.servicer.reset_counters()
                        m_auto: Any = fx.auto_load("org/model", dtype=torch.bfloat16, device_map="auto").eval()
                        self.assertNotEqual(m_auto.model.embed_tokens.weight.device.type, "vxpu")
                self.assertIs(fx.pretrained_cls.__dict__["from_pretrained"], fx.pre_fp)
                self.assertIs(fx.tf_hub.__dict__["cached_files"], fx.pre_cf)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_IsolatedSuite)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def _run_benchmark_case(mode: str, expr: str, iters: int, ops_per_iter: int) -> str:
    total_ops = iters * ops_per_iter
    code = f"""
import time
from concurrent import futures
import grpc, torch
from vxpu import worker_pb2_grpc, worker_server
servicer = worker_server.TensorWorkerServicer(default_device="cpu")
server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
try:
    if {mode!r} == "remote":
        from vxpu import remote
        with remote.enable(router=f"127.0.0.1:{{port}}", device="cpu") as sess:
            remote._OP_BATCH_LIMIT = 2000
            a = torch.ones((16, 16), device="cuda")
            b = torch.ones((16, 16), device="cuda")
            x = a.clone()
            for _ in range(5):
                {expr}
            _ = x.cpu()
            x = a.clone()
            sess.flush_ops()
            t0 = time.perf_counter()
            for _ in range({iters}):
                {expr}
            tq = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            _ = x.cpu()
            tf = (time.perf_counter() - t1) * 1000.0
            print(f"RemoteTensor: queue={{tq:.2f}}ms ({{tq*1000/{total_ops}:.1f}}us/op), flush+get={{tf:.2f}}ms")
    else:
        import torch_vxpu
        with torch_vxpu.connect(f"127.0.0.1:{{port}}", device="cpu"):
            torch_vxpu.set_batch_limit(2000)
            a = torch.ones((16, 16)).to("vxpu")
            b = torch.ones((16, 16)).to("vxpu")
            x = a.clone()
            for _ in range(5):
                {expr}
            _ = x.cpu()
            x = a.clone()
            torch_vxpu.flush()
            torch_vxpu.reset_stats()
            t0 = time.perf_counter()
            for _ in range({iters}):
                {expr}
            tq = (time.perf_counter() - t0) * 1000.0
            st = torch_vxpu.stats()
            t1 = time.perf_counter()
            _ = x.cpu()
            tf = (time.perf_counter() - t1) * 1000.0
            print(f"torch_vxpu  : queue={{tq:.2f}}ms ({{tq*1000/{total_ops}:.1f}}us/op), flush+get={{tf:.2f}}ms, queued_ops={{st['queued_ops']}}")
finally:
    server.stop(grace=1)
    servicer.close()
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _run_benchmarks() -> int:
    cases = [
        ("500x add_ (in-place)", "x.add_(b)", 500, 1),
        ("500x add (out-of-place)", "x = x + b", 500, 1),
        ("500x relu (Python Meta)", "x = x.relu()", 500, 1),
        ("250x (add + relu) = 500 ops", "x = (x + b).relu()", 250, 2),
    ]
    t_start = time.perf_counter()
    for label, expr, iters, ops_per_iter in cases:
        print(f"=== {label} ===")
        print(" ", _run_benchmark_case("remote", expr, iters, ops_per_iter))
        print(" ", _run_benchmark_case("vxpu", expr, iters, ops_per_iter))
    print(f"Total benchmark time: {time.perf_counter() - t_start:.2f}s")
    return 0


if __name__ == "__main__":
    if "--run-suite" in sys.argv:
        sys.exit(_run_in_subprocess())
    if "--benchmark" in sys.argv:
        sys.exit(_run_benchmarks())
    unittest.main()
