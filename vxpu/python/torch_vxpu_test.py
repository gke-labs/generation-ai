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
import math
import os
import subprocess
import sys
import threading
import time
import unittest
from collections.abc import Callable, Iterator, Sequence
from concurrent import futures
from typing import Any, cast

import grpc

from vxpu import testutil


class TestTorchVxpuPrototype(unittest.TestCase):
    """Runs torch_vxpu tests inside isolated subprocesses."""

    def test_import_has_no_global_privateuse1_side_effect(self) -> None:
        code = "; ".join([
            "import sys, torch",
            "from vxpu import remote, remote_compile, remote_pretrained",
            "assert 'torch_vxpu' not in sys.modules, 'importing vxpu.remote/remote_compile/remote_pretrained imported torch_vxpu'",
            "assert not hasattr(torch, 'vxpu'), 'vxpu imports registered torch.vxpu'",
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

    @testutil.requires_cuda
    def test_torch_vxpu_static_cache_reduce_overhead_cuda(self) -> None:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--run-cuda-suite"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"isolated torch_vxpu CUDA subprocess failed (rc={proc.returncode}):\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )


def _run_in_subprocess() -> int:
    from unittest import mock

    import torch
    import torch.nn as nn

    import torch_vxpu
    from vxpu import client, plan, remote, server_target, worker_pb2, worker_pb2_grpc, worker_server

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
            self.define_compiles: list[bool] = []
            self.define_requests: list[worker_pb2.DefineFunctionRequest] = []
            self.call_calls: int = 0
            self.free_handles_count: int = 0
            self.freed_handles: list[int] = []
            self.executed_ops: list[str] = []
            self.stream_opens: int = 0
            self.stream_frame_counts: dict[str, int] = {}
            self.stream_call_output_handles: list[int] = []
            self.interned_op_names: list[str] = []
            self.inline_op_names: list[str] = []
            self.unary_put_calls: int = 0
            self.unary_get_calls: int = 0
            self.unary_run_ops_calls: int = 0
            self.unary_free_calls: int = 0
            self.unary_sync_calls: int = 0
            self.unimplemented_stream: bool = False
            self.drop_on_sync: bool = False
            self.fail_create_session: bool = False
            self.on_stream_frame: Callable[[worker_pb2.StreamRequest], None] | None = None
            self.save_requests: list[worker_pb2.SaveModelWeightsRequest] = []
            self.saved_tensors: list[dict[str, torch.Tensor]] = []

        def _record_frees(self, handles: Sequence[int]) -> None:
            self.free_handles_count += len(handles)
            self.freed_handles.extend(int(h) for h in handles)

        def TensorStream(
            self,
            request_iterator: Iterator[worker_pb2.StreamRequest],
            context: grpc.ServicerContext,
        ) -> Iterator[worker_pb2.StreamResponse]:
            if self.unimplemented_stream:
                context.abort(grpc.StatusCode.UNIMPLEMENTED, "TensorStream disabled in test")
            self.stream_opens += 1

            def _counting_iter() -> Iterator[worker_pb2.StreamRequest]:
                id_to_name: dict[int, str] = {}
                for req in request_iterator:
                    kind = req.WhichOneof("frame")
                    if kind is not None:
                        self.stream_frame_counts[kind] = (
                            self.stream_frame_counts.get(kind, 0) + 1
                        )
                    if kind == "sync" and self.drop_on_sync:
                        return
                    if kind == "intern_op":
                        id_to_name[int(req.intern_op.op_id)] = req.intern_op.op_name
                        self.interned_op_names.append(req.intern_op.op_name)
                    elif kind == "run_op":
                        if req.run_op.WhichOneof("target") == "op":
                            self.inline_op_names.append(req.run_op.op)
                            self.executed_ops.append(req.run_op.op)
                        else:
                            self.executed_ops.append(id_to_name.get(int(req.run_op.op_id), ""))
                        self._record_frees(req.run_op.free_handles)
                    elif kind == "run_ops_batch":
                        for op in req.run_ops_batch.ops:
                            if op.WhichOneof("target") == "op":
                                self.inline_op_names.append(op.op)
                                self.executed_ops.append(op.op)
                            else:
                                self.executed_ops.append(id_to_name.get(int(op.op_id), ""))
                            self._record_frees(op.free_handles)
                        self._record_frees(req.run_ops_batch.free_handles)
                    elif kind == "free_handles":
                        self._record_frees(req.free_handles.handles)
                    elif kind == "call_function":
                        self.stream_call_output_handles.extend(
                            int(h) for h in req.call_function.output_handles
                        )
                        self._record_frees(req.call_function.free_handles)
                    if self.on_stream_frame is not None:
                        self.on_stream_frame(req)
                    yield req

            yield from super().TensorStream(_counting_iter(), context)

        def reset_counts(self) -> None:
            self.define_calls = 0
            self.define_compiles.clear()
            self.define_requests.clear()
            self.call_calls = 0
            self.unary_put_calls = 0
            self.unary_get_calls = 0
            self.unary_run_ops_calls = 0
            self.executed_ops.clear()
            self.stream_frame_counts.clear()

        def total_fn_calls(self) -> int:
            return self.call_calls + self.stream_frame_counts.get("call_function", 0)

        def rpc_summary(self) -> tuple[int, int, int, int, int, dict[str, int], list[str]]:
            return (
                self.define_calls,
                self.call_calls,
                self.unary_put_calls,
                self.unary_get_calls,
                self.unary_run_ops_calls,
                dict(self.stream_frame_counts),
                list(self.executed_ops),
            )

        def DefineFunction(
            self,
            request: worker_pb2.DefineFunctionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.DefineFunctionResponse:
            self.define_calls += 1
            self.define_compiles.append(bool(request.compile))
            self.define_requests.append(request)
            return super().DefineFunction(request, context)

        def CallFunction(
            self,
            request: worker_pb2.CallFunctionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.CallFunctionResponse:
            self.call_calls += 1
            return super().CallFunction(request, context)

        def PutTensor(
            self,
            request: worker_pb2.PutTensorRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.PutTensorResponse:
            self.unary_put_calls += 1
            return super().PutTensor(request, context)

        def GetTensor(
            self,
            request: worker_pb2.GetTensorRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.GetTensorResponse:
            self.unary_get_calls += 1
            return super().GetTensor(request, context)

        def RunOps(
            self,
            request: worker_pb2.RunOpsRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.RunOpsResponse:
            self.unary_run_ops_calls += 1
            for op in request.ops:
                self.executed_ops.append(op.op)
                self._record_frees(op.free_handles)
            return super().RunOps(request, context)

        def CreateSession(
            self,
            request: worker_pb2.CreateSessionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.CreateSessionResponse:
            if self.fail_create_session:
                context.abort(grpc.StatusCode.UNAVAILABLE, "simulated CreateSession failure")
            return super().CreateSession(request, context)

        def SaveModelWeights(
            self,
            request: worker_pb2.SaveModelWeightsRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.SaveModelWeightsResponse:
            self.save_requests.append(request)
            snapshot: dict[str, torch.Tensor] = {}
            weights_bytes = 0
            with self._use_session(request.session_id, context) as session:
                with session.lock:
                    for item in request.tensors:
                        tensor = session.read_host_tensor(int(item.handle)).clone()
                        snapshot[item.name] = tensor
                        weights_bytes += tensor.numel() * tensor.element_size()
            self.saved_tensors.append(snapshot)
            total_bytes = weights_bytes + sum(len(f.data) for f in request.files)
            return worker_pb2.SaveModelWeightsResponse(
                artifact=request.artifact,
                digest="sha256:artifact-digest",
                commit="commit-1234567890",
                tensor_count=len(request.tensors),
                total_bytes=total_bytes,
                weights_digest="sha256:weights-digest",
                weights_bytes=weights_bytes,
            )

        def FreeTensors(
            self,
            request: worker_pb2.FreeTensorsRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.FreeTensorsResponse:
            self.unary_free_calls += 1
            self._record_frees(request.handles)
            return super().FreeTensors(request, context)

        def Sync(
            self,
            request: worker_pb2.SyncRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.SyncResponse:
            self.unary_sync_calls += 1
            return super().Sync(request, context)

        def get_worker_tensor(self, handle: int) -> torch.Tensor:
            for sid, sess in self._sessions.items():
                try:
                    return sess.memory.get_resident(sid, handle)
                except KeyError:
                    continue
            raise KeyError(f"handle {handle} not found in worker sessions")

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

        def test_device_allocator_and_accelerator_memory_apis(self) -> None:
            torch_vxpu.register()
            torch_vxpu.disconnect()
            vxpu_mod: Any = getattr(torch, "vxpu")

            # Without an active session, empty_cache is a safe no-op and memory stats work.
            torch.accelerator.empty_cache()
            vxpu_mod.empty_cache()
            torch.accelerator.reset_peak_memory_stats()
            torch.accelerator.reset_accumulated_memory_stats()
            idle_stats = torch.accelerator.memory_stats()
            self.assertIn("allocated_bytes.all.current", idle_stats)
            self.assertIn("reserved_bytes.all.current", idle_stats)
            self.assertGreaterEqual(torch.accelerator.memory_allocated(), 0)
            self.assertGreaterEqual(torch.accelerator.memory_reserved(), 0)
            self.assertGreaterEqual(torch.accelerator.max_memory_allocated(), 0)
            self.assertGreaterEqual(torch.accelerator.max_memory_reserved(), 0)
            with self.assertRaises(RuntimeError):
                torch.accelerator.memory_stats(1)
            with self.assertRaises(RuntimeError):
                torch.accelerator.reset_peak_memory_stats(1)
            with self.assertRaises(RuntimeError):
                torch.accelerator.reset_accumulated_memory_stats(1)

            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                gc.collect()
                torch.accelerator.reset_peak_memory_stats()
                torch.accelerator.reset_accumulated_memory_stats()
                base_alloc = torch.accelerator.memory_allocated()

                # Local byte accounting tracks allocations, frees, peaks, and resets.
                a = torch.ones((64, 64), dtype=torch.float32, device="vxpu")
                torch_vxpu.synchronize()
                nbytes_a = 64 * 64 * 4
                self.assertGreaterEqual(torch.accelerator.memory_allocated(), base_alloc + nbytes_a)
                self.assertGreaterEqual(torch.accelerator.memory_reserved(), base_alloc + nbytes_a)
                self.assertGreaterEqual(torch.accelerator.max_memory_allocated(), base_alloc + nbytes_a)
                self.assertGreaterEqual(
                    torch.accelerator.memory_stats()["allocated_bytes.all.allocated"],
                    nbytes_a,
                )

                # torch.accelerator.empty_cache() flushes deferred handle frees to the worker.
                h_a = sess.extract_handle(a)
                freed_a = threading.Event()

                def _watch_free(target: int, ev: threading.Event) -> Callable[[worker_pb2.StreamRequest], None]:
                    def _cb(req: worker_pb2.StreamRequest) -> None:
                        if req.WhichOneof("frame") == "free_handles" and target in req.free_handles.handles:
                            ev.set()

                    return _cb

                self.servicer.on_stream_frame = _watch_free(h_a, freed_a)
                del a
                gc.collect()
                self.assertEqual(torch.accelerator.memory_allocated(), base_alloc)
                self.assertGreaterEqual(torch.accelerator.max_memory_allocated(), base_alloc + nbytes_a)
                self.assertFalse(freed_a.is_set())
                torch.accelerator.empty_cache()
                self.assertTrue(freed_a.wait(timeout=5.0))
                self.assertIn(h_a, self.servicer.freed_handles)

                # torch.vxpu.empty_cache() also flushes deferred handle frees.
                b = torch.ones((32, 32), dtype=torch.float32, device="vxpu")
                torch_vxpu.synchronize()
                h_b = sess.extract_handle(b)
                freed_b = threading.Event()
                self.servicer.on_stream_frame = _watch_free(h_b, freed_b)
                del b
                gc.collect()
                self.assertFalse(freed_b.is_set())
                vxpu_mod.empty_cache()
                self.assertTrue(freed_b.wait(timeout=5.0))
                self.assertIn(h_b, self.servicer.freed_handles)
                self.servicer.on_stream_frame = None

                # Peak and accumulated reset helpers update the reported DeviceStats.
                torch.accelerator.reset_peak_memory_stats()
                self.assertEqual(
                    torch.accelerator.max_memory_allocated(),
                    torch.accelerator.memory_allocated(),
                )
                torch.accelerator.reset_accumulated_memory_stats()
                after_reset = torch.accelerator.memory_stats()
                self.assertEqual(after_reset["allocated_bytes.all.allocated"], 0)
                self.assertEqual(after_reset["allocated_bytes.all.freed"], 0)

            # After disconnect, empty_cache is a safe no-op and stats remain readable.
            torch.accelerator.empty_cache()
            vxpu_mod.empty_cache()
            self.assertIn("allocated_bytes.all.current", torch.accelerator.memory_stats())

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
                torch_vxpu.synchronize()
                before_frees = self.servicer.free_handles_count
                tmp = (x + 2.0) * 3.0
                _ = tmp.shape
                del tmp
                gc.collect()
                torch_vxpu.flush()
                torch_vxpu.synchronize()
                self.assertGreater(self.servicer.free_handles_count, before_frees)
                self.assertGreater(self.servicer.stream_opens, 0)
                self.assertEqual(self.servicer.unary_run_ops_calls, 0)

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
            # 1. Retry path: flush failure restores ops and frees without eager freeing;
            #    the retried flush() frees each drained handle exactly once.
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                x = torch.ones((2, 2)).to("vxpu")
                tmp = x + 1.0
                torch_vxpu.synchronize()
                del tmp
                gc.collect()

                # Queue an op and simulate a batch send failure on the stream.
                y = x.sin() + 2.0
                stream = sess._stream  # pyright: ignore[reportPrivateUsage]
                assert stream is not None
                orig_send: Any = getattr(stream, "send_raw_frames")
                before_len = len(self.servicer.freed_handles)

                def _fail_send(*args: object, **kwargs: object) -> object:
                    del args, kwargs
                    raise RuntimeError("injected stream send failure")

                setattr(stream, "send_raw_frames", _fail_send)
                try:
                    with self.assertRaises(RuntimeError):
                        torch_vxpu.flush()
                finally:
                    setattr(stream, "send_raw_frames", orig_send)

                # No handles were eagerly freed while batch flush failed.
                stream.sync(wait=False)
                self.assertEqual(len(self.servicer.freed_handles), before_len)

                # Retried flush() runs the preserved batch (re-emitting uncommitted
                # StreamInternOp frames) and frees each handle once.
                torch_vxpu.flush()
                torch_vxpu.synchronize()
                freed_after_retry = self.servicer.freed_handles[before_len:]
                self.assertGreater(len(freed_after_retry), 0)
                self.assertEqual(len(freed_after_retry), len(set(freed_after_retry)))
                self.assertTrue(
                    torch.allclose(y.cpu(), torch.ones((2, 2)).sin() + 2.0, atol=1e-5)
                )

            # 2. Abandon path: if the caller disconnects instead of retrying flush(),
            #    preserved handles are freed on disconnect().
            with torch_vxpu.connect(self.addr, device="cpu") as sess2:
                x2 = torch.ones((2, 2)).to("vxpu")
                tmp2 = x2 + 1.0
                torch_vxpu.synchronize()
                del tmp2
                gc.collect()

                _ = x2 + 2.0
                stream2 = sess2._stream  # pyright: ignore[reportPrivateUsage]
                assert stream2 is not None
                orig_send2: Any = getattr(stream2, "send_raw_frames")
                before_disconnect_len = len(self.servicer.freed_handles)

                def _fail_send2(*args: object, **kwargs: object) -> object:
                    del args, kwargs
                    raise RuntimeError("injected stream send failure")

                setattr(stream2, "send_raw_frames", _fail_send2)
                try:
                    with self.assertRaises(RuntimeError):
                        torch_vxpu.flush()
                finally:
                    setattr(stream2, "send_raw_frames", orig_send2)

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
                syncs_before = self.servicer.stream_frame_counts.get("sync", 0)
                with torch_vxpu.use_session(rsess):
                    # Keep a client-allocated vxpu tensor alive across detach.
                    kept = a_cpu.to("vxpu") + 1.0
                    torch_vxpu.flush()
                self.assertFalse(rsess.closed)
                self.assertGreater(
                    self.servicer.stream_frame_counts.get("sync", 0), syncs_before
                )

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

                # 3. Shared vxpu.remote.backend lowers PrivateUse1 fwd+bwd to DefineFunction/StreamCallFunction
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                before_define = self.servicer.define_calls
                before_call = self.servicer.call_calls
                before_stream_call = self.servicer.stream_frame_counts.get("call_function", 0)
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
                self.assertEqual(self.servicer.call_calls - before_call, 0)
                self.assertGreaterEqual(
                    self.servicer.stream_frame_counts.get("call_function", 0)
                    - before_stream_call,
                    2,
                )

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

        def test_float8_e8m0fnu_round_trip_and_compile_fp4_moe(self) -> None:
            from vxpu.models import layers

            with torch_vxpu.connect(self.addr, device="cpu") as vsess:
                self.assertTrue(vsess.supports_dtype(torch.float8_e8m0fnu))

                # 1. PutTensor / GetTensor round-trip (sync, non_blocking, and eager indexing).
                raw_u8 = torch.tensor(
                    [[[125, 127], [126, 128]], [[124, 129], [127, 125]]],
                    dtype=torch.uint8,
                )
                scales_cpu = raw_u8.view(torch.float8_e8m0fnu)
                scales_vx = scales_cpu.to("vxpu")
                self.assertEqual(scales_vx.dtype, torch.float8_e8m0fnu)
                self.assertTrue(torch.equal(scales_vx.cpu().view(torch.uint8), raw_u8))

                nb_dst = torch.empty_like(scales_cpu)
                nb_dst.copy_(scales_vx, non_blocking=True)
                torch_vxpu.synchronize()
                self.assertTrue(torch.equal(nb_dst.view(torch.uint8), raw_u8))

                idx_cpu = torch.tensor([1, 0], dtype=torch.int64)
                idx_vx = idx_cpu.to("vxpu")
                self.assertTrue(
                    torch.equal(scales_vx[idx_vx].cpu().view(torch.uint8), raw_u8[idx_cpu])
                )

                # 2. torch.compile lowers returning float8_e8m0fnu through DefineFunction.
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                before_define = self.servicer.define_calls
                before_calls = self.servicer.total_fn_calls()

                def select_scales(s: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
                    return s[i]

                compiled_select = torch.compile(select_scales, backend=remote.backend)
                with self.assertNoLogs("vxpu.remote_compile", level="WARNING"):
                    sel_vx = compiled_select(scales_vx, idx_vx)
                self.assertEqual(sel_vx.dtype, torch.float8_e8m0fnu)
                self.assertTrue(torch.equal(sel_vx.cpu().view(torch.uint8), raw_u8[idx_cpu]))
                self.assertEqual(self.servicer.define_calls - before_define, 1)
                self.assertEqual(self.servicer.total_fn_calls() - before_calls, 1)

                # 3. Eager dequantize_fp4 and compiled packed FP4 MoE indexing with UE8M0 scales.
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                _seed(29)
                num_experts, n_out, k_in, block_size = 4, 8, 64, 32
                w_cpu = torch.randint(
                    0, 256, (num_experts, n_out, k_in // 2), dtype=torch.uint8
                )
                s_cpu = torch.randint(
                    124, 130, (num_experts, n_out, k_in // block_size), dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
                x_cpu = torch.randn(2, 1, k_in, dtype=torch.bfloat16)
                moe_idx_cpu = torch.tensor([2, 0], dtype=torch.int64)
                lut_cpu = torch.tensor(
                    (
                        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
                    ),
                    dtype=torch.bfloat16,
                )

                ref_deq = layers.dequantize_fp4(
                    w_cpu[moe_idx_cpu], s_cpu[moe_idx_cpu], torch.bfloat16
                )
                ref_out = torch.bmm(x_cpu, ref_deq.transpose(1, 2))

                w_vx = w_cpu.to("vxpu")
                s_vx = s_cpu.to("vxpu")
                x_vx = x_cpu.to("vxpu")
                moe_idx_vx = moe_idx_cpu.to("vxpu")
                lut_vx = lut_cpu.to("vxpu")

                eager_deq_vx = layers.dequantize_fp4(
                    w_vx[moe_idx_vx], s_vx[moe_idx_vx], torch.bfloat16
                )
                self.assertTrue(torch.equal(eager_deq_vx.cpu(), ref_deq))

                def fp4_moe_proj(
                    x: torch.Tensor,
                    w_bank: torch.Tensor,
                    s_bank: torch.Tensor,
                    expert_idx: torch.Tensor,
                    lut: torch.Tensor,
                ) -> torch.Tensor:
                    w_sel = w_bank[expert_idx]
                    s_sel = s_bank[expert_idx]
                    low = lut[(w_sel & 0x0F).long()]
                    high = lut[((w_sel >> 4) & 0x0F).long()]
                    vals = torch.stack((low, high), dim=-1).flatten(-2)
                    w_deq = (
                        vals.reshape(*vals.shape[:-1], s_sel.shape[-1], block_size)
                        * s_sel.to(torch.bfloat16).unsqueeze(-1)
                    ).flatten(-2)
                    return torch.bmm(x, w_deq.transpose(1, 2))

                before_define = self.servicer.define_calls
                before_calls = self.servicer.total_fn_calls()
                compiled_moe = torch.compile(fp4_moe_proj, backend=remote.backend)
                with self.assertNoLogs("vxpu.remote_compile", level="WARNING"):
                    got_vx = compiled_moe(x_vx, w_vx, s_vx, moe_idx_vx, lut_vx)
                got_cpu = got_vx.cpu()
                self.assertEqual(self.servicer.define_calls - before_define, 1)
                self.assertEqual(self.servicer.total_fn_calls() - before_calls, 1)
                self.assertTrue(torch.allclose(got_cpu, ref_out, atol=1e-2, rtol=1e-2))

        def test_torch_compile_dequantize_fp4_lowers_constant_tensor(self) -> None:
            from vxpu import remote_compile
            from vxpu.models import layers

            with torch_vxpu.connect(self.addr, device="cpu"):
                _seed(23)
                w_u8_cpu = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
                s_bf16_cpu = torch.randn((4, 1), dtype=torch.bfloat16)
                s_e8m0_cpu = torch.randint(120, 130, (4, 1), dtype=torch.uint8).view(torch.float8_e8m0fnu)

                cases: list[tuple[str, torch.Tensor, torch.Tensor, str]] = [
                    ("u8_bf16_scale", w_u8_cpu, s_bf16_cpu, "float32"),
                    ("i8_e8m0_scale", w_u8_cpu.view(torch.int8), s_e8m0_cpu, "bfloat16"),
                ]
                for label, w_cpu, s_cpu, want_lut_dtype in cases:
                    want = layers.dequantize_fp4(w_cpu, s_cpu, torch.bfloat16)
                    w_v = w_cpu.to("vxpu")
                    s_v = s_cpu.to("vxpu")
                    for be_name, be in (
                        ("eager_worker", remote_compile.backend),
                        ("compiled_worker", remote_compile.compiled_backend),
                    ):
                        torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                        before_reqs = len(self.servicer.define_requests)

                        def _dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
                            return layers.dequantize_fp4(weight, scale, torch.bfloat16)

                        compiled_fn = torch.compile(_dequant, backend=be, fullgraph=True)
                        with (
                            torch.no_grad(),
                            self.assertNoLogs("vxpu.remote_compile", level="WARNING"),
                            self.assertNoLogs("vxpu.worker_server", level="WARNING"),
                        ):
                            got = compiled_fn(w_v, s_v).cpu()
                        self.assertTrue(torch.equal(got, want), f"{label}/{be_name} mismatch")
                        new_reqs = self.servicer.define_requests[before_reqs:]
                        self.assertEqual(len(new_reqs), 1, f"{label}/{be_name} expected 1 DefineFunction")
                        req = new_reqs[0]
                        tensor_ops = [
                            (idx, op) for idx, op in enumerate(req.ops) if op.op == "aten.tensor.default"
                        ]
                        self.assertEqual(len(tensor_ops), 1, f"{label}/{be_name} ops={[op.op for op in req.ops]}")
                        op_idx, lut_op = tensor_ops[0]
                        lut_kw = {k.name: k.value for k in lut_op.kwargs}
                        self.assertEqual(lut_kw["dtype"].dtype_val, want_lut_dtype)
                        self.assertEqual(lut_kw["device"].device_val, "")
                        lut_slot = req.num_inputs + len(req.bound_input_handles) + op_idx
                        self.assertEqual(list(req.slot_meta[lut_slot].shape), [16])
                        self.assertEqual(req.slot_meta[lut_slot].dtype, want_lut_dtype)

                # Non-remote torch.tensor targeting CPU aborts lowering cleanly instead of emitting DefineFunction.
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                before_reqs = len(self.servicer.define_requests)

                def _cpu_const(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    return x + 1.0, torch.tensor([1.0, 2.0], device="cpu")

                compiled_cpu = torch.compile(_cpu_const, backend=remote_compile.backend, fullgraph=True)
                with torch.no_grad():
                    out_v, out_c = compiled_cpu(torch.ones(2, device="vxpu"))
                self.assertEqual(len(self.servicer.define_requests), before_reqs)
                self.assertEqual(out_c.device.type, "cpu")
                torch.testing.assert_close(out_v.cpu(), torch.full((2,), 2.0))
                torch.testing.assert_close(out_c, torch.tensor([1.0, 2.0]))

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
            from collections.abc import Generator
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

                def TensorStream(
                    self,
                    request_iterator: Iterator[worker_pb2.StreamRequest],
                    context: grpc.ServicerContext,
                ) -> Iterator[worker_pb2.StreamResponse]:
                    def _counting_iter() -> Iterator[worker_pb2.StreamRequest]:
                        for req in request_iterator:
                            if req.WhichOneof("frame") == "put_tensor":
                                self.put_bytes += len(req.put_tensor.data)
                                self.put_shapes.append(
                                    tuple(int(d) for d in req.put_tensor.shape)
                                )
                            yield req

                    yield from super().TensorStream(_counting_iter(), context)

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
                        torch_vxpu.synchronize()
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

        def test_lazy_out_fusion_and_cpp_shape_fast_path_op_counts(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                torch_vxpu.set_batch_limit(2000)
                a = torch.ones((16, 16)).to("vxpu")
                b = torch.ones((16, 16)).to("vxpu")

                # 1. 500x out-of-place add queues 500 functional ops (not 1,000).
                x = a.clone()
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()
                for _ in range(500):
                    x = x + b
                st = torch_vxpu.stats()
                self.assertEqual(st["flushes"], 0)
                self.assertEqual(st["queued_ops"], 500)
                self.assertEqual(st["fused_out_calls"], 500)
                self.assertEqual(st["cpp_shape_fast_path_calls"], 500)
                self.assertEqual(st["meta_fast_path_calls"], 0)
                self.assertEqual(st["sync_fallback_calls"], 0)
                out_add = x.cpu()
                self.assertAlmostEqual(float(out_add[0, 0].item()), 501.0, places=4)
                self.assertEqual(self.servicer.executed_ops, ["aten.add.Tensor"] * 500)

                # 2. 500x relu uses pure-C++ shape inference with zero Meta bounces.
                x = a.clone()
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()
                for _ in range(500):
                    x = x.relu()
                st = torch_vxpu.stats()
                self.assertEqual(st["queued_ops"], 500)
                self.assertEqual(st["cpp_shape_fast_path_calls"], 500)
                self.assertEqual(st["meta_fast_path_calls"], 0)
                self.assertEqual(st["sync_fallback_calls"], 0)
                self.assertTrue(torch.allclose(x.cpu(), torch.ones((16, 16))))
                self.assertEqual(self.servicer.executed_ops, ["aten.relu.default"] * 500)

                # 3. 250x (add + relu) queues 500 ops total with zero empty_strided ops.
                x = a.clone()
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()
                for _ in range(250):
                    x = (x + b).relu()
                st = torch_vxpu.stats()
                self.assertEqual(st["queued_ops"], 500)
                self.assertEqual(st["fused_out_calls"], 250)
                self.assertEqual(st["cpp_shape_fast_path_calls"], 500)
                self.assertEqual(st["meta_fast_path_calls"], 0)
                self.assertAlmostEqual(float(x.cpu()[0, 0].item()), 251.0, places=4)
                self.assertNotIn("aten.empty_strided.default", self.servicer.executed_ops)
                self.assertEqual(len(self.servicer.executed_ops), 500)

                # 4. Common unary, binary, and matmul ops fuse without empty_strided.
                pos = torch.full((4, 4), 2.0).to("vxpu")
                pos3 = torch.full((2, 4, 4), 2.0).to("vxpu")
                bias = torch.ones((4,)).to("vxpu")
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()
                _ = (
                    pos - pos,
                    pos * pos,
                    pos / pos,
                    pos @ pos,
                    torch.bmm(pos3, pos3),
                    torch.addmm(bias, pos, pos),
                    nn.functional.silu(pos),
                    nn.functional.gelu(pos),
                    pos.sigmoid(),
                    pos.tanh(),
                    -pos,
                    pos.abs(),
                    pos.exp(),
                    pos.log(),
                    pos.sqrt(),
                    pos.rsqrt(),
                    pos.sin(),
                    pos.cos(),
                    pos == pos,
                    pos < pos,
                    pos > pos,
                )
                torch_vxpu.synchronize()
                st = torch_vxpu.stats()
                self.assertEqual(st["meta_fast_path_calls"], 0)
                self.assertEqual(st["sync_fallback_calls"], 0)
                self.assertNotIn("aten.empty_strided.default", self.servicer.executed_ops)

        def test_cpp_shape_fast_path_parity_and_edge_cases(self) -> None:
            ext = torch_vxpu.ensure_registered()

            def _assert_parity(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
                self.assertEqual(tuple(got.shape), tuple(ref.shape), f"{label}: shape")
                self.assertEqual(tuple(got.stride()), tuple(ref.stride()), f"{label}: stride")
                self.assertEqual(got.dtype, ref.dtype, f"{label}: dtype")
                torch_vxpu.synchronize()
                worker_t = self.servicer.get_worker_tensor(ext.get_handle(got))
                self.assertEqual(worker_t.dtype, ref.dtype, f"{label}: actual worker dtype")
                self.assertEqual(tuple(worker_t.shape), tuple(ref.shape), f"{label}: actual worker shape")
                got_cpu = got.cpu()
                self.assertEqual(got_cpu.dtype, ref.dtype, f"{label}: downloaded dtype")
                if ref.numel() == 0:
                    self.assertEqual(tuple(got_cpu.shape), tuple(ref.shape), f"{label}: empty shape")
                elif ref.dtype == torch.bool or not ref.is_floating_point():
                    self.assertTrue(torch.equal(got_cpu, ref), f"{label}: exact values")
                else:
                    atol = 1e-2 if ref.dtype in (torch.float16, torch.bfloat16) else 1e-5
                    self.assertTrue(torch.allclose(got_cpu, ref, atol=atol, rtol=atol), f"{label}: values")

            with torch_vxpu.connect(self.addr, device="cpu"):
                _seed(29)

                # 1. Unary ops: floats, int/bool promotion, zero-size, 0-D, and non-contiguous.
                def _gelu_none(t: torch.Tensor) -> torch.Tensor:
                    return nn.functional.gelu(t, approximate="none")

                def _gelu_tanh(t: torch.Tensor) -> torch.Tensor:
                    return nn.functional.gelu(t, approximate="tanh")

                unary_specs: list[tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = [
                    ("relu", torch.relu),
                    ("silu", nn.functional.silu),
                    ("gelu_none", _gelu_none),
                    ("gelu_tanh", _gelu_tanh),
                    ("sigmoid", torch.sigmoid),
                    ("tanh", torch.tanh),
                    ("neg", torch.neg),
                    ("abs", torch.abs),
                    ("exp", torch.exp),
                    ("log", torch.log),
                    ("sqrt", torch.sqrt),
                    ("rsqrt", torch.rsqrt),
                    ("sin", torch.sin),
                    ("cos", torch.cos),
                ]
                for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
                    x_cpu = torch.rand((3, 4), dtype=dt) + 0.5
                    x_v = x_cpu.to("vxpu")
                    for name, fn in unary_specs:
                        _assert_parity(fn(x_v), fn(x_cpu), f"{name}[{dt}]")

                # Integer / bool unary promotion and same-dtype checks.
                x_i32 = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
                x_bool = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
                int_unary_specs: list[tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = [
                    ("relu_i32", torch.relu),
                    ("neg_i32", torch.neg),
                    ("abs_i32", torch.abs),
                    ("sigmoid_i32", torch.sigmoid),
                    ("tanh_i32", torch.tanh),
                    ("exp_i32", torch.exp),
                    ("log_i32", torch.log),
                    ("sqrt_i32", torch.sqrt),
                    ("rsqrt_i32", torch.rsqrt),
                    ("sin_i32", torch.sin),
                    ("cos_i32", torch.cos),
                ]
                for name, fn in int_unary_specs:
                    _assert_parity(fn(x_i32.to("vxpu")), fn(x_i32), name)
                _assert_parity(torch.sigmoid(x_bool.to("vxpu")), torch.sigmoid(x_bool), "sigmoid_bool")

                # Zero-size and 0-D tensors.
                for shape in ((), (0,), (0, 4), (2, 0, 3)):
                    z_cpu = torch.full(shape, 1.5, dtype=torch.float32)
                    z_v = z_cpu.to("vxpu")
                    _assert_parity(z_v.relu(), z_cpu.relu(), f"relu{shape}")
                    _assert_parity(z_v + z_v, z_cpu + z_cpu, f"add{shape}")

                # Non-contiguous and ambiguous channels_last inputs fall back to Meta for exact stride parity.
                nc_base = torch.rand((4, 6)) + 0.5
                cl_cpu = (torch.rand((2, 3, 4, 5)) + 0.5).to(memory_format=torch.channels_last)
                for label, inp_cpu in (
                    ("transpose", nc_base.t()),
                    ("slice_step", nc_base[:, ::2]),
                    ("expand_0stride", torch.rand((4, 1)).expand(4, 6) + 0.5),
                    ("channels_last", cl_cpu),
                ):
                    if label == "transpose":
                        inp_v = nc_base.to("vxpu").t()
                    elif label == "slice_step":
                        inp_v = nc_base.to("vxpu")[:, ::2]
                    elif label == "expand_0stride":
                        inp_v = (inp_cpu[:, :1]).contiguous().to("vxpu").expand(4, 6)
                    else:
                        inp_v = inp_cpu.contiguous().to("vxpu").to(memory_format=torch.channels_last)
                    _assert_parity(inp_v.relu(), inp_cpu.relu(), f"relu[{label}]")
                    _assert_parity(inp_v.sigmoid(), inp_cpu.sigmoid(), f"sigmoid[{label}]")

                # Ambiguous channels_last shapes (C=1 or H=W=1) have is_contiguous()==True
                # yet suggest_memory_format()==channels_last; verify they bypass the C++
                # fast path and keep exact stride/value parity.
                for label, shape in (("channels_last_c1", (2, 1, 4, 4)), ("channels_last_hw1", (2, 3, 1, 1))):
                    amb_cpu = (torch.rand(shape) + 0.5).to(memory_format=torch.channels_last)
                    amb_meta = torch.empty(shape, device="meta").to(memory_format=torch.channels_last)
                    amb_v = amb_cpu.contiguous().to("vxpu").to(memory_format=torch.channels_last)
                    torch_vxpu.flush()
                    torch_vxpu.reset_stats()
                    got_relu = amb_v.relu()
                    self.assertEqual(torch_vxpu.stats()["cpp_shape_fast_path_calls"], 0, f"relu[{label}]: bypassed fast path")
                    self.assertEqual(tuple(got_relu.stride()), tuple(amb_meta.relu().stride()), f"relu[{label}]: stride")
                    self.assertTrue(torch.allclose(got_relu.cpu(), amb_cpu.relu(), atol=1e-5), f"relu[{label}]: values")

                    torch_vxpu.reset_stats()
                    got_sig = amb_v.sigmoid()
                    got_add = amb_v + amb_v
                    self.assertEqual(torch_vxpu.stats()["cpp_shape_fast_path_calls"], 0, f"sig/add[{label}]: bypassed fast path")
                    _assert_parity(got_sig, amb_cpu.sigmoid(), f"sigmoid[{label}]")
                    _assert_parity(got_add, amb_cpu + amb_cpu, f"add[{label}]")

                # 2. Binary ops: broadcasting, mixed dtypes, rounding_mode, wrapped scalars, non-contiguous.
                a_bcast = torch.randn((4, 1))
                b_bcast = torch.randn((1, 5))
                _assert_parity(a_bcast.to("vxpu") + b_bcast.to("vxpu"), a_bcast + b_bcast, "add_bcast")
                _assert_parity(
                    torch.add(a_bcast.to("vxpu"), b_bcast.to("vxpu"), alpha=2.5),
                    torch.add(a_bcast, b_bcast, alpha=2.5),
                    "add_alpha_bcast",
                )
                _assert_parity(a_bcast.to("vxpu") - b_bcast.to("vxpu"), a_bcast - b_bcast, "sub_bcast")
                _assert_parity(a_bcast.to("vxpu") * b_bcast.to("vxpu"), a_bcast * b_bcast, "mul_bcast")
                _assert_parity(
                    a_bcast.to("vxpu") / (b_bcast.abs() + 0.5).to("vxpu"),
                    a_bcast / (b_bcast.abs() + 0.5),
                    "div_bcast",
                )
                _assert_parity(a_bcast.to("vxpu") > b_bcast.to("vxpu"), a_bcast > b_bcast, "gt_bcast")

                # Mixed dtypes & division modes.
                ai = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
                bi = torch.tensor([[2, 3], [4, 5]], dtype=torch.int32)
                bf = torch.tensor([[0.5, 1.5], [2.5, 3.5]], dtype=torch.float32)
                _assert_parity(ai.to("vxpu") + bf.to("vxpu"), ai + bf, "add_i32_f32")
                _assert_parity(ai.to("vxpu") / bi.to("vxpu"), ai / bi, "div_i32_true")
                _assert_parity(
                    torch.div(ai.to("vxpu"), bi.to("vxpu"), rounding_mode="trunc"),
                    torch.div(ai, bi, rounding_mode="trunc"),
                    "div_i32_trunc",
                )
                _assert_parity(
                    torch.div(ai.to("vxpu"), bi.to("vxpu"), rounding_mode="floor"),
                    torch.div(ai, bi, rounding_mode="floor"),
                    "div_i32_floor",
                )

                # Wrapped 0-D scalar promotion on float16 (2-D and 0-D) and int32/bool + Python float.
                h2 = torch.ones((2, 2), dtype=torch.float16)
                _assert_parity(h2.to("vxpu") + 1.5, h2 + 1.5, "f16_2d_plus_scalar")
                h0 = torch.tensor(1.0, dtype=torch.float16)
                _assert_parity(h0.to("vxpu") + 1.5, h0 + 1.5, "f16_0d_plus_scalar")
                _assert_parity(ai.to("vxpu") + 1.5, ai + 1.5, "i32_2d_plus_float_scalar")
                _assert_parity(ai.to("vxpu") * 1.5, ai * 1.5, "i32_2d_mul_float_scalar")
                _assert_parity(x_bool.to("vxpu") + 1.5, x_bool + 1.5, "bool_2d_plus_float_scalar")
                _assert_parity(x_bool.to("vxpu") * 1.5, x_bool * 1.5, "bool_2d_mul_float_scalar")
                _assert_parity(
                    torch.div(ai.to("vxpu"), 1.5, rounding_mode="trunc"),
                    torch.div(ai, 1.5, rounding_mode="trunc"),
                    "div_i32_float_scalar_trunc",
                )
                _assert_parity(
                    torch.div(ai.to("vxpu"), 1.5, rounding_mode="floor"),
                    torch.div(ai, 1.5, rounding_mode="floor"),
                    "div_i32_float_scalar_floor",
                )

                # Direct functional ATen binary/scalar ops also preserve exact client and worker dtypes.
                ai_v = ai.to("vxpu")
                ab_v = x_bool.to("vxpu")
                h0_v = h0.to("vxpu")
                f64_0d = torch.tensor(1.5, dtype=torch.float64)
                _assert_parity(
                    torch.ops.aten.add.Scalar(ai_v, 1.5),
                    torch.ops.aten.add.Scalar(ai, 1.5),
                    "aten_add_scalar_i32_float",
                )
                _assert_parity(
                    torch.ops.aten.mul.Scalar(ai_v, 1.5),
                    torch.ops.aten.mul.Scalar(ai, 1.5),
                    "aten_mul_scalar_i32_float",
                )
                _assert_parity(
                    torch.ops.aten.mul.Scalar(ab_v, 1.5),
                    torch.ops.aten.mul.Scalar(x_bool, 1.5),
                    "aten_mul_scalar_bool_float",
                )
                _assert_parity(
                    torch.ops.aten.add.Scalar(h0_v, 1.5),
                    torch.ops.aten.add.Scalar(h0, 1.5),
                    "aten_add_scalar_f16_0d_float",
                )
                _assert_parity(
                    torch.ops.aten.add.Tensor(ai_v, f64_0d),
                    torch.ops.aten.add.Tensor(ai, f64_0d),
                    "aten_add_tensor_i32_f64_0d",
                )
                _assert_parity(
                    torch.ops.aten.mul.Tensor(ai_v, f64_0d),
                    torch.ops.aten.mul.Tensor(ai, f64_0d),
                    "aten_mul_tensor_i32_f64_0d",
                )

                # 4. _unsafe_view preserves strided layout, storage_offset, and rejects invalid views synchronously.
                uv_base_cpu = torch.arange(24, dtype=torch.float32).reshape(4, 6)
                uv_base_v = uv_base_cpu.to("vxpu")
                unsafe_view_op: Any = torch.ops.aten._unsafe_view.default
                uv_strided_cpu = unsafe_view_op(uv_base_cpu[:, :4], [4, 2, 2])
                uv_strided_v = unsafe_view_op(uv_base_v[:, :4], [4, 2, 2])
                self.assertEqual(uv_strided_v.storage_offset(), uv_strided_cpu.storage_offset())
                _assert_parity(uv_strided_v, uv_strided_cpu, "unsafe_view_strided")
                _assert_parity(
                    uv_strided_v.as_strided((4, 2), (6, 1), uv_strided_v.storage_offset()),
                    uv_strided_cpu.as_strided((4, 2), (6, 1), uv_strided_cpu.storage_offset()),
                    "unsafe_view_strided_as_strided",
                )

                uv_off_cpu = unsafe_view_op(uv_base_cpu[1:, :4], [3, 2, 2])
                uv_off_v = unsafe_view_op(uv_base_v[1:, :4], [3, 2, 2])
                self.assertEqual(uv_off_v.storage_offset(), uv_off_cpu.storage_offset())
                self.assertGreater(uv_off_v.storage_offset(), 0)
                _assert_parity(uv_off_v, uv_off_cpu, "unsafe_view_offset")
                _assert_parity(
                    uv_off_v.as_strided((3, 2), (6, 1), uv_off_v.storage_offset()),
                    uv_off_cpu.as_strided((3, 2), (6, 1), uv_off_cpu.storage_offset()),
                    "unsafe_view_offset_as_strided",
                )

                uv_bad_v = torch.randn((4, 4)).to("vxpu").t()
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                with self.assertRaises(RuntimeError):
                    unsafe_view_op(uv_bad_v, [16])
                self.assertEqual(torch_vxpu.stats()["queued_ops"], 0)

                # Non-contiguous binary inputs.
                t1 = torch.randn((4, 4))
                t2 = torch.randn((4, 4))
                _assert_parity(t1.to("vxpu").t() + t2.to("vxpu").t(), t1.t() + t2.t(), "add_t_t")
                _assert_parity(t1.to("vxpu").t() + t2.to("vxpu"), t1.t() + t2, "add_t_c")

                # 3. Matmul / bmm / addmm / linear (including non-contiguous & zero-size).
                m1 = torch.randn((4, 3))
                m2 = torch.randn((5, 4))
                _assert_parity(torch.mm(m1.to("vxpu").t(), m2.to("vxpu").t()), torch.mm(m1.t(), m2.t()), "mm_t_t")
                _assert_parity(
                    torch.mm(torch.empty((0, 4)).to("vxpu"), torch.empty((4, 5)).to("vxpu")),
                    torch.mm(torch.empty((0, 4)), torch.empty((4, 5))),
                    "mm_0x4",
                )
                _assert_parity(
                    torch.mm(torch.empty((3, 0)).to("vxpu"), torch.empty((0, 5)).to("vxpu")),
                    torch.mm(torch.empty((3, 0)), torch.empty((0, 5))),
                    "mm_3x0",
                )
                bm1 = torch.randn((2, 4, 3))
                bm2 = torch.randn((2, 5, 4))
                _assert_parity(
                    torch.bmm(bm1.to("vxpu").transpose(1, 2), bm2.to("vxpu").transpose(1, 2)),
                    torch.bmm(bm1.transpose(1, 2), bm2.transpose(1, 2)),
                    "bmm_t",
                )
                for bshape in ((5,), (1, 5), (3, 1), (), (3, 5)):
                    bias_cpu = torch.randn(bshape)
                    _assert_parity(
                        torch.addmm(bias_cpu.to("vxpu"), m1.to("vxpu").t(), m2.to("vxpu").t(), beta=0.5, alpha=2.0),
                        torch.addmm(bias_cpu, m1.t(), m2.t(), beta=0.5, alpha=2.0),
                        f"addmm_bias{bshape}",
                    )
                w_lin = torch.randn((5, 4))
                b_lin = torch.randn((5,))
                for in_shape in ((4,), (3, 4), (2, 3, 4), (0, 4)):
                    lin_in = torch.randn(in_shape)
                    _assert_parity(
                        nn.functional.linear(lin_in.to("vxpu"), w_lin.to("vxpu"), b_lin.to("vxpu")),
                        nn.functional.linear(lin_in, w_lin, b_lin),
                        f"linear_bias{in_shape}",
                    )
                    _assert_parity(
                        nn.functional.linear(lin_in.to("vxpu"), w_lin.to("vxpu"), None),
                        nn.functional.linear(lin_in, w_lin, None),
                        f"linear_nobias{in_shape}",
                    )

        def test_lazy_out_fusion_fallback_soundness(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):
                ext = torch_vxpu.ensure_registered()
                _seed(37)
                a_cpu = torch.randn((4, 4))
                b_cpu = torch.randn((4, 4))
                a_v = a_cpu.to("vxpu")
                b_v = b_cpu.to("vxpu")

                # 1. Pre-existing materialized out= tensor mutates in-place without fusing.
                out_mat = torch.zeros((4, 4), device="vxpu")
                mat_h = ext.get_handle(out_mat)
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(a_v, b_v, out=out_mat)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(ext.get_handle(out_mat), mat_h)
                self.assertTrue(torch.allclose(out_mat.cpu(), a_cpu + b_cpu, atol=1e-5))

                # 2. Slice/view out= updates the backing tensor without fusing.
                base_cpu = torch.zeros((4, 4))
                base_v = base_cpu.to("vxpu")
                sub_a = torch.randn((2, 2))
                sub_b = torch.randn((2, 2))
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(sub_a.to("vxpu"), sub_b.to("vxpu"), out=base_v[1:3, 1:3])
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                base_cpu[1:3, 1:3] = sub_a + sub_b
                self.assertTrue(torch.allclose(base_v.cpu(), base_cpu, atol=1e-5))

                # 3. Lazy out= also passed as an input materializes cleanly and does not fuse.
                z = torch.empty((4, 4), device="vxpu")
                zeros_v = torch.zeros((4, 4)).to("vxpu")
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.mul(z, zeros_v, out=z)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(tuple(z.cpu().shape), (4, 4))

                # 4. Lazy out= with different dtype does not fuse and preserves out.dtype on worker.
                out_f64 = torch.empty((4, 4), dtype=torch.float64, device="vxpu")
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(a_v, b_v, out=out_f64)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(out_f64.dtype, torch.float64)
                torch_vxpu.synchronize()
                self.assertEqual(self.servicer.get_worker_tensor(ext.get_handle(out_f64)).dtype, torch.float64)
                out_f64_cpu = out_f64.cpu()
                self.assertEqual(out_f64_cpu.dtype, torch.float64)
                self.assertTrue(torch.allclose(out_f64_cpu, (a_cpu + b_cpu).to(torch.float64), atol=1e-5))

                # 5. Lazy channels_last out= with contiguous inputs does not fuse and preserves strides.
                c1 = torch.randn((1, 2, 3, 4))
                c2 = torch.randn((1, 2, 3, 4))
                out_cl = torch.empty((1, 2, 3, 4), device="vxpu", memory_format=torch.channels_last)
                ref_cl = torch.empty((1, 2, 3, 4), memory_format=torch.channels_last)
                torch.add(c1, c2, out=ref_cl)
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(c1.to("vxpu"), c2.to("vxpu"), out=out_cl)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(tuple(out_cl.stride()), tuple(ref_cl.stride()))
                self.assertTrue(torch.allclose(out_cl.cpu(), ref_cl, atol=1e-5))

                # 6. Lazy contiguous out= with transposed inputs does not fuse and stays contiguous.
                out_c = torch.empty((4, 4), device="vxpu")
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(a_v.t(), b_v.t(), out=out_c)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(tuple(out_c.stride()), (4, 1))
                self.assertTrue(torch.allclose(out_c.cpu(), a_cpu.t() + b_cpu.t(), atol=1e-5))

                # 7. Lazy out= resized smaller than its initial storage does not fuse and keeps worker storage capacity.
                out_shrink = torch.empty((4, 4), device="vxpu")
                torch_vxpu.flush()
                torch_vxpu.reset_stats()
                torch.add(sub_a.to("vxpu"), sub_b.to("vxpu"), out=out_shrink)
                self.assertEqual(torch_vxpu.stats()["fused_out_calls"], 0)
                self.assertEqual(tuple(out_shrink.shape), (2, 2))
                self.assertEqual(out_shrink.untyped_storage().nbytes(), 64)
                self.assertTrue(torch.allclose(out_shrink.cpu(), sub_a + sub_b, atol=1e-5))
                self.assertEqual(tuple(out_shrink.as_strided((4, 4), (4, 1), 0).cpu().shape), (4, 4))

        def test_wrapped_cpu_scalar_precision_and_promotion(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu"):

                def _assert_bit_equal(got_v: torch.Tensor, ref: torch.Tensor, label: str) -> None:
                    got_cpu = got_v.cpu()
                    self.assertEqual(got_v.dtype, ref.dtype, f"{label}: client dtype")
                    self.assertEqual(got_cpu.dtype, ref.dtype, f"{label}: worker dtype")
                    self.assertEqual(tuple(got_cpu.shape), tuple(ref.shape), f"{label}: shape")
                    self.assertTrue(
                        torch.equal(got_cpu, ref),
                        f"{label}: got={got_cpu!r} ref={ref!r}",
                    )

                scale = math.sqrt(2048)
                x_bf16 = torch.tensor([-105.0], dtype=torch.bfloat16)
                x_bf16_v = x_bf16.to("vxpu")
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()
                div_res = x_bf16_v / scale
                _assert_bit_equal(div_res, x_bf16 / scale, "bf16_div_sqrt2048")
                self.assertEqual(float(div_res.cpu().item()), -2.3125)
                self.assertEqual(self.servicer.executed_ops, ["aten.div.Scalar"])
                self.assertEqual(torch_vxpu.stats()["sync_fallback_calls"], 0)

                vals = [-105.0, -3.5, 0.25, 1.0, 7.0, 123.0]
                scalars: tuple[float | int, ...] = (scale, math.pi, 1.0 / 3.0, 0.7071067811865475, 2, 3)
                for dt in (torch.bfloat16, torch.float16):
                    t_cpu = torch.tensor(vals, dtype=dt)
                    t_v = t_cpu.to("vxpu")
                    t2_cpu = t_cpu.reshape(2, 3).t()
                    t2_v = t_v.reshape(2, 3).t()
                    t0_cpu = torch.tensor(-105.0, dtype=dt)
                    t0_v = t0_cpu.to("vxpu")
                    pos_cpu = torch.tensor([0.5, 1.5, 2.0, 7.0], dtype=dt)
                    pos_v = pos_cpu.to("vxpu")

                    torch_vxpu.synchronize()
                    self.servicer.executed_ops.clear()
                    torch_vxpu.reset_stats()

                    for s in scalars:
                        tag = f"{dt}_{s}"
                        _assert_bit_equal(t_v / s, t_cpu / s, f"div_{tag}")
                        _assert_bit_equal(s / t_v, s / t_cpu, f"rdiv_{tag}")
                        _assert_bit_equal(t_v * s, t_cpu * s, f"mul_{tag}")
                        _assert_bit_equal(s * t_v, s * t_cpu, f"rmul_{tag}")
                        _assert_bit_equal(t_v + s, t_cpu + s, f"add_{tag}")
                        _assert_bit_equal(s + t_v, s + t_cpu, f"radd_{tag}")
                        _assert_bit_equal(t_v - s, t_cpu - s, f"sub_{tag}")
                        _assert_bit_equal(s - t_v, s - t_cpu, f"rsub_{tag}")
                        _assert_bit_equal(
                            torch.add(t_v, s, alpha=2.5),
                            torch.add(t_cpu, s, alpha=2.5),
                            f"add_alpha_{tag}",
                        )
                        _assert_bit_equal(
                            torch.sub(t_v, s, alpha=2.5),
                            torch.sub(t_cpu, s, alpha=2.5),
                            f"sub_alpha_{tag}",
                        )
                        _assert_bit_equal(
                            torch.sub(s, t_v, alpha=2.5),
                            torch.sub(s, t_cpu, alpha=2.5),
                            f"rsub_alpha_{tag}",
                        )
                        _assert_bit_equal(
                            torch.div(t_v, s, rounding_mode="trunc"),
                            torch.div(t_cpu, s, rounding_mode="trunc"),
                            f"div_trunc_{tag}",
                        )
                        _assert_bit_equal(
                            torch.div(t_v, s, rounding_mode="floor"),
                            torch.div(t_cpu, s, rounding_mode="floor"),
                            f"div_floor_{tag}",
                        )
                        _assert_bit_equal(t0_v / s, t0_cpu / s, f"0d_div_{tag}")
                        _assert_bit_equal(t2_v / s, t2_cpu / s, f"noncontig_div_{tag}")

                        # In-place and out= variants (same dtype, different dtype, resized empty out).
                        _assert_bit_equal(t_v.clone().div_(s), t_cpu.clone().div_(s), f"div_ip_{tag}")
                        _assert_bit_equal(t_v.clone().mul_(s), t_cpu.clone().mul_(s), f"mul_ip_{tag}")
                        _assert_bit_equal(t_v.clone().add_(s), t_cpu.clone().add_(s), f"add_ip_{tag}")
                        _assert_bit_equal(t_v.clone().sub_(s), t_cpu.clone().sub_(s), f"sub_ip_{tag}")
                        _assert_bit_equal(t2_v.clone().div_(s), t2_cpu.clone().div_(s), f"nc_div_ip_{tag}")

                        out_same_v = torch.zeros_like(t_v)
                        out_same_c = torch.zeros_like(t_cpu)
                        torch.div(t_v, s, out=out_same_v)
                        torch.div(t_cpu, s, out=out_same_c)
                        _assert_bit_equal(out_same_v, out_same_c, f"div_out_same_{tag}")

                        out_f32_v = torch.zeros(t_cpu.shape, dtype=torch.float32, device="vxpu")
                        out_f32_c = torch.zeros(t_cpu.shape, dtype=torch.float32)
                        torch.div(t_v, s, out=out_f32_v)
                        torch.div(t_cpu, s, out=out_f32_c)
                        _assert_bit_equal(out_f32_v, out_f32_c, f"div_out_f32_{tag}")

                        out_empty_v = torch.zeros(0, dtype=torch.float32, device="vxpu")
                        out_empty_c = torch.zeros(0, dtype=torch.float32)
                        torch.div(t_v, s, out=out_empty_v)
                        torch.div(t_cpu, s, out=out_empty_c)
                        _assert_bit_equal(out_empty_v, out_empty_c, f"div_out_resize_{tag}")

                    # Pow with Python float/int scalars (out-of-place, reversed, in-place, out=).
                    for exp in (2.5, 2):
                        _assert_bit_equal(pos_v**exp, pos_cpu**exp, f"pow_{dt}_{exp}")
                        _assert_bit_equal(exp**pos_v, exp**pos_cpu, f"rpow_{dt}_{exp}")
                        _assert_bit_equal(
                            pos_v.clone().pow_(exp), pos_cpu.clone().pow_(exp), f"pow_ip_{dt}_{exp}"
                        )
                        pow_out_v = torch.zeros_like(pos_v)
                        pow_out_c = torch.zeros_like(pos_cpu)
                        torch.pow(pos_v, exp, out=pow_out_v)
                        torch.pow(pos_cpu, exp, out=pow_out_c)
                        _assert_bit_equal(pow_out_v, pow_out_c, f"pow_out_{dt}_{exp}")

                    # None of the wrapped-scalar ops above should materialize an unwrapped
                    # device scalar_tensor or bounce through synchronous fallback.
                    self.assertNotIn("aten.scalar_tensor.default", self.servicer.executed_ops)
                    self.assertEqual(torch_vxpu.stats()["sync_fallback_calls"], 0)

                # Unwrapped 0-D tensors preserve native 0-D tensor type promotion.
                unwrapped_f32 = torch.tensor(2.0, dtype=torch.float32)
                unwrapped_f64 = torch.tensor(1.5, dtype=torch.float64)
                bf0_cpu = torch.tensor(-105.0, dtype=torch.bfloat16)
                bf0_v = bf0_cpu.to("vxpu")
                i32_cpu = torch.tensor([1, 2, 3], dtype=torch.int32)
                i32_v = i32_cpu.to("vxpu")
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                _assert_bit_equal(bf0_v / unwrapped_f32, bf0_cpu / unwrapped_f32, "bf0_div_unwrapped_f32")
                _assert_bit_equal(i32_v + unwrapped_f64, i32_cpu + unwrapped_f64, "i32_add_unwrapped_f64")
                self.assertIn("aten.scalar_tensor.default", self.servicer.executed_ops)

                # Cross-category wrapped scalars preserve promotion.
                _assert_bit_equal(i32_v + 1.5, i32_cpu + 1.5, "i32_plus_float")
                _assert_bit_equal(i32_v / 2, i32_cpu / 2, "i32_div_int")
                _assert_bit_equal(
                    torch.tensor([True, False], device="vxpu") * 1.5,
                    torch.tensor([True, False]) * 1.5,
                    "bool_mul_float",
                )

                # Non-rewritten ops with wrapped CPU 0-D scalars must keep client and
                # worker metadata consistent (Fast path 2b ambiguity guard).
                cond_cpu = torch.tensor([True, False, True])
                cond_v = cond_cpu.to("vxpu")
                _assert_bit_equal(
                    torch.where(cond_v, i32_v, 1.5),
                    torch.where(cond_cpu, i32_cpu, 1.5),
                    "where_i32_float_scalar",
                )
                for label, res_v in (
                    ("floor_divide_scalar_i32", torch.floor_divide(1.5, i32_v)),
                    ("floor_divide_scalar_bf0", torch.floor_divide(1.5, bf0_v)),
                ):
                    res_cpu = res_v.cpu()
                    self.assertEqual(res_v.dtype, res_cpu.dtype, f"{label}: client/worker dtype")

                # Lazy wider-dtype out= buffers shrunk or reshaped without growing storage
                # must still resize on the worker before copy_.
                x4_cpu = torch.tensor([-105.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
                x4_v = x4_cpu.to("vxpu")
                for label, src_v, src_c, out_shape in (
                    ("lazy_out_shrink", x4_v, x4_cpu, (10,)),
                    ("lazy_out_same_nbytes_reshape", x4_v, x4_cpu, (2, 2)),
                    ("lazy_out_shrink_to_1", x_bf16_v, x_bf16, (10,)),
                ):
                    out_v = torch.empty(out_shape, dtype=torch.float32, device="vxpu")
                    out_c = torch.empty(out_shape, dtype=torch.float32)
                    torch.div(src_v, scale, out=out_v)
                    torch.div(src_c, scale, out=out_c)
                    _assert_bit_equal(out_v, out_c, label)

                # Non-default client floating dtype still rewrites floating tensors and
                # preserves client default dtype for int + float scalar.
                prev_default = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.bfloat16)
                    torch_vxpu.synchronize()
                    self.servicer.executed_ops.clear()
                    _assert_bit_equal(x_bf16_v / scale, x_bf16 / scale, "default_bf16_div")
                    self.assertEqual(self.servicer.executed_ops, ["aten.div.Scalar"])
                    _assert_bit_equal(i32_v + 1.5, i32_cpu + 1.5, "default_bf16_i32_plus_float")
                finally:
                    torch.set_default_dtype(prev_default)

                # Illegal in-place float-into-int cast still fails on worker.
                bad_i32 = torch.tensor([1, 2], dtype=torch.int32, device="vxpu")
                with self.assertRaises(RuntimeError):
                    bad_i32.add_(1.5)
                    torch_vxpu.synchronize()

        def test_stream_op_interning_and_cap(self) -> None:
            ext = torch_vxpu.ensure_registered()
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)
                x = torch.ones((4, 4)).to("vxpu")
                for _ in range(4):
                    x.add_(1.0)
                    x.mul_(1.0)
                    torch_vxpu.flush()
                torch_vxpu.synchronize()
                self.assertEqual(
                    len(self.servicer.interned_op_names),
                    len(set(self.servicer.interned_op_names)),
                )
                self.assertIn("aten.add.Scalar_out", self.servicer.interned_op_names)
                self.assertEqual(self.servicer.inline_op_names, [])
                self.assertEqual(self.servicer.unary_put_calls, 0)
                self.assertEqual(self.servicer.unary_run_ops_calls, 0)
                self.assertEqual(self.servicer.unary_get_calls, 0)
                self.assertEqual(self.servicer.unary_free_calls, 0)
                self.assertEqual(self.servicer.unary_sync_calls, 0)

                # Once the C++ intern cap is reached, new ops fall back to inline names.
                before_interned = len(self.servicer.interned_op_names)
                self.assertEqual(ext.stream_interned_op_count(), before_interned)
                ext.set_stream_max_interned_ops(before_interned)
                y = x.sin().cpu()
                self.assertTrue(torch.allclose(y, torch.full((4, 4), 5.0).sin(), atol=1e-5))
                self.assertEqual(len(self.servicer.interned_op_names), before_interned)
                self.assertEqual(ext.stream_interned_op_count(), before_interned)
                self.assertIn("aten.sin.default", self.servicer.inline_op_names)

            # Disconnecting resets the C++ intern table cleanly for the next session.
            self.assertEqual(ext.stream_interned_op_count(), 0)
            self.servicer.interned_op_names.clear()
            with torch_vxpu.connect(self.addr, device="cpu") as sess2:
                self.assertTrue(sess2.using_stream)
                z = torch.ones((2, 2)).to("vxpu")
                z.add_(2.0)
                self.assertTrue(torch.allclose(z.cpu(), torch.full((2, 2), 3.0), atol=1e-5))
                self.assertIn("aten.add.Scalar_out", self.servicer.interned_op_names)
            self.assertEqual(ext.stream_interned_op_count(), 0)

        def test_cpp_stream_wire_encoding_round_trip_and_e2e(self) -> None:
            ext = torch_vxpu.ensure_registered()
            h1 = (1 << 63) + 1
            h2 = (1 << 63) + 999_999
            h3 = (1 << 63) + 123_456
            long_str = "x" * 160
            raw_args: list[tuple[object, ...]] = [
                (0, None),
                (1, False),
                (1, True),
                (2, 0),
                (2, 1),
                (2, -1),
                (2, -(1 << 63)),
                (2, (1 << 63) - 1),
                (3, 0.0),
                (3, -0.0),
                (3, 1.5),
                (3, -3.25),
                (3, float("inf")),
                (3, float("-inf")),
                (4, ""),
                (4, "tanh"),
                (4, long_str),
                (5, "bfloat16"),
                (6, ""),
                (6, "cpu"),
                (7, "contiguous_format"),
                (8, "strided"),
                (9, h1),
                (10, False, []),
                (10, True, []),
                (
                    10,
                    False,
                    [
                        (2, -7),
                        (10, True, [(1, False), (3, -0.5), (4, "nested"), (0, None)]),
                        (9, h2),
                    ],
                ),
            ]
            raw_kwargs: list[tuple[str, tuple[object, ...]]] = [
                ("dtype", (5, "float32")),
                ("device", (6, "")),
                ("layout", (8, "strided")),
                ("memory_format", (7, "preserve_format")),
                ("nested", (10, True, [(2, 4), (2, -2)])),
            ]
            # Op 0 uses interned op_id=130 (multi-byte varint); Op 1 uses inline name.
            py_ops: list[
                tuple[
                    str,
                    list[tuple[object, ...]],
                    list[tuple[str, tuple[object, ...]]],
                    list[int],
                    list[int],
                ]
            ] = [
                ("aten.test_interned.default", raw_args, raw_kwargs, [h2], [h1, h3]),
                ("aten.test_inline.default", [(9, h1), (2, -5)], [], [], [h2]),
            ]
            interns = [(1, "aten.first.default"), (130, "aten.test_interned.default")]
            batch_frees = [h1, h2, h3]
            cpp_frames = ext.encode_stream_frames_for_test(
                py_ops, [130, 0], batch_frees, interns
            )

            expected_frames = [
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=op_id, op_name=op_name)
                )
                for op_id, op_name in interns
            ]
            pb_args0, pb_kwargs0 = torch_vxpu._encode_op_args(  # pyright: ignore[reportPrivateUsage]
                raw_args, raw_kwargs
            )
            pb_args1, pb_kwargs1 = torch_vxpu._encode_op_args(  # pyright: ignore[reportPrivateUsage]
                [(9, h1), (2, -5)], []
            )
            expected_frames.append(
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op_id=130,
                                args=pb_args0,
                                kwargs=pb_kwargs0,
                                output_handles=[h1, h3],
                                free_handles=[h2],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.test_inline.default",
                                args=pb_args1,
                                kwargs=pb_kwargs1,
                                output_handles=[h2],
                            ),
                        ],
                        free_handles=batch_frees,
                    )
                )
            )
            self.assertEqual(len(cpp_frames), len(expected_frames))
            for raw, expected in zip(cpp_frames, expected_frames):
                self.assertIsInstance(raw, bytes)
                self.assertEqual(raw, expected.SerializeToString())
                parsed = worker_pb2.StreamRequest.FromString(raw)
                self.assertEqual(parsed, expected)

            # NaN double round-trip (checked separately because NaN != NaN).
            nan_frames = ext.encode_stream_frames_for_test(
                [("aten.nan_check.default", [(3, float("nan"))], [], [], [])], [1], [], []
            )
            parsed_nan = worker_pb2.StreamRequest.FromString(nan_frames[0])
            self.assertTrue(
                math.isnan(parsed_nan.run_ops_batch.ops[0].args[0].float_val)
            )

            # Live end-to-end execution: verify raw bytes frames flow through TensorStream
            # across diverse PyTorch ops (kwargs, negative ints, floats, strings, dtypes,
            # devices, layouts, memory formats, sequences, and frees).
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                stream = sess._stream  # pyright: ignore[reportPrivateUsage]
                assert stream is not None
                self.assertTrue(stream._supports_raw_frames)  # pyright: ignore[reportPrivateUsage]
                captured: list[object] = []
                orig_put: Any = stream._req_q.put_nowait  # pyright: ignore[reportPrivateUsage]

                def _spy_put(item: object) -> None:
                    captured.append(item)
                    orig_put(item)

                setattr(stream._req_q, "put_nowait", _spy_put)  # pyright: ignore[reportPrivateUsage]
                try:
                    x_cpu = torch.tensor([[1.0, -2.0, 3.0], [0.5, -0.5, 2.0]])
                    x = x_cpu.to("vxpu")
                    tmp = torch.empty(
                        (2, 3), dtype=torch.float32, layout=torch.strided, device="vxpu"
                    )
                    tmp.fill_(-2.5)
                    y = x + tmp
                    del tmp
                    gc.collect()
                    y = torch.nn.functional.gelu(y + 1.5, approximate="tanh")
                    y_bf16 = y.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
                    y_sum = y_bf16.float().sum(dim=-1, keepdim=True)
                    idx = torch.tensor([1, 0], dtype=torch.int64).to("vxpu")
                    y_idx = y_sum[idx, None]
                    out = y_idx.cpu()
                finally:
                    setattr(stream._req_q, "put_nowait", orig_put)  # pyright: ignore[reportPrivateUsage]

                ref_tmp = torch.full((2, 3), -2.5, dtype=torch.float32)
                ref = torch.nn.functional.gelu(x_cpu + ref_tmp + 1.5, approximate="tanh")
                ref = ref.to(dtype=torch.bfloat16).float().sum(dim=-1, keepdim=True)
                ref = ref[torch.tensor([1, 0], dtype=torch.int64), None]
                self.assertTrue(torch.allclose(out, ref, atol=1e-2))

                raw_wire = [f for f in captured if isinstance(f, bytes)]
                self.assertGreaterEqual(len(raw_wire), 2)
                parsed_kinds = {
                    worker_pb2.StreamRequest.FromString(f).WhichOneof("frame")
                    for f in raw_wire
                }
                self.assertEqual(parsed_kinds, {"intern_op", "run_ops_batch"})

            # Attached RemoteSession also uses raw bytes frames and resets interning on detach.
            self.assertEqual(ext.stream_interned_op_count(), 0)
            with remote.enable(router=self.addr, device="cpu") as rsess:
                with torch_vxpu.use_session(rsess) as attached:
                    attached_stream = attached._stream  # pyright: ignore[reportPrivateUsage]
                    assert attached_stream is not None
                    self.assertTrue(attached_stream._supports_raw_frames)  # pyright: ignore[reportPrivateUsage]
                    a = torch.ones((2, 2)).to("vxpu")
                    self.assertTrue(torch.allclose((a * 3.0).cpu(), torch.full((2, 2), 3.0)))
                    self.assertGreater(ext.stream_interned_op_count(), 0)
            self.assertEqual(ext.stream_interned_op_count(), 0)

        def test_stream_pipelined_multi_batch_without_round_trips(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)
                torch_vxpu.set_batch_limit(64)
                try:
                    a = torch.ones((8, 8)).to("vxpu")
                    b = torch.ones((8, 8)).to("vxpu")
                    x = a.clone()
                    torch_vxpu.synchronize()
                    self.servicer.stream_frame_counts.clear()
                    torch_vxpu.reset_stats()
                    for _ in range(600):
                        x.add_(b)
                    st = torch_vxpu.stats()
                    self.assertGreaterEqual(st["flushes"], 9)
                    self.assertEqual(self.servicer.stream_frame_counts.get("get_tensor", 0), 0)
                    self.assertEqual(self.servicer.stream_frame_counts.get("sync", 0), 0)
                    self.assertEqual(self.servicer.unary_run_ops_calls, 0)
                    out = x.cpu()
                    self.assertAlmostEqual(float(out[0, 0].item()), 601.0, places=4)
                    self.assertGreaterEqual(
                        self.servicer.stream_frame_counts.get("run_ops_batch", 0), 9
                    )
                    self.assertEqual(self.servicer.stream_frame_counts.get("get_tensor", 0), 1)
                    self.assertEqual(
                        self.servicer.interned_op_names.count("aten.add.out"), 1
                    )
                finally:
                    torch_vxpu.set_batch_limit(256)

        def test_stream_error_reply_propagation_and_clean_close(self) -> None:
            def _stream_threads() -> list[str]:
                return [t.name for t in threading.enumerate() if t.name.startswith("vxpu-stream-")]

            self.assertEqual(_stream_threads(), [])
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)
                x = torch.ones((2, 2)).to("vxpu")
                torch_vxpu.synchronize()
                # Force a server-side StreamErrorReply (NOT_FOUND) on a fire-and-forget op.
                handle = sess.extract_handle(x)
                worker_sess = self.servicer._sessions[sess.session_id]  # pyright: ignore[reportPrivateUsage]
                worker_sess.free_handles([handle])
                x.add_(1.0)
                torch_vxpu.flush()
                with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                    torch_vxpu.synchronize()
                self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            self.assertEqual(_stream_threads(), [])

        def test_stream_unexpected_eof_wakes_waiter_promptly(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu", timeout=10.0) as sess:
                self.assertTrue(sess.using_stream)
                self.servicer.drop_on_sync = True
                t0 = time.perf_counter()
                with self.assertRaisesRegex(
                    torch_vxpu.TensorStreamError, "closed unexpectedly"
                ):
                    torch_vxpu.synchronize()
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 2.0)
            leaked = [t.name for t in threading.enumerate() if t.name.startswith("vxpu-stream-")]
            self.assertEqual(leaked, [])

        def test_stream_unimplemented_fallback_to_unary(self) -> None:
            self.servicer.unimplemented_stream = True
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertFalse(sess.using_stream)
                x = torch.ones((2, 3)).to("vxpu")
                y = (x + 2.0).relu()
                torch_vxpu.synchronize()
                self.assertTrue(torch.allclose(y.cpu(), torch.full((2, 3), 3.0)))
            self.assertEqual(self.servicer.stream_opens, 0)
            self.assertGreater(self.servicer.unary_put_calls, 0)
            self.assertGreater(self.servicer.unary_run_ops_calls, 0)
            self.assertGreater(self.servicer.unary_get_calls, 0)
            self.assertGreater(self.servicer.unary_sync_calls, 0)

            with remote.enable(router=self.addr, device="cpu") as rsess:
                with torch_vxpu.use_session(rsess) as attached:
                    self.assertFalse(attached.using_stream)
                    z = (torch.ones((2, 2)).to("vxpu") * 4.0).cpu()
                    self.assertTrue(torch.allclose(z, torch.full((2, 2), 4.0)))
            leaked = [t.name for t in threading.enumerate() if t.name.startswith("vxpu-stream-")]
            self.assertEqual(leaked, [])

        def test_stream_call_function_pipelined_multi_step(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)
                _seed(23)
                block_cpu = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8)).eval()
                block_vxpu = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8)).eval()
                block_vxpu.load_state_dict(block_cpu.state_dict())
                block_vxpu.to("vxpu")

                def step_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    y = block_vxpu(x)
                    return y, y.T

                def ref_step_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    y = block_cpu(x)
                    return y, y.T

                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                compiled_step = torch.compile(step_fn, backend=remote.backend)
                x0_cpu = torch.randn(4, 8)
                bias_cpu = torch.randn(4, 8) * 0.1
                x_v = x0_cpu.to("vxpu")
                bias_v = bias_cpu.to("vxpu")

                with torch.no_grad():
                    # Warm up compilation and drain setup frames before measuring.
                    warm_y, warm_yt = compiled_step(x_v + bias_v)
                    self.assertEqual(tuple(warm_yt.stride()), (1, 8))
                    _ = warm_y.cpu()
                    torch_vxpu.synchronize()
                    self.servicer.stream_frame_counts.clear()
                    self.servicer.stream_call_output_handles.clear()
                    self.servicer.call_calls = 0
                    self.servicer.define_calls = 0

                    x_ref = x0_cpu.clone()
                    x_cur = x_v.clone()
                    for _ in range(5):
                        x_ref = x_ref + bias_cpu
                        y_ref, yt_ref = ref_step_fn(x_ref)
                        x_ref = (y_ref * 0.5 + yt_ref.T * 0.5).relu()
                        y_ref2, _ = ref_step_fn(x_ref)
                        x_ref = y_ref2 + bias_cpu

                        x_cur = x_cur + bias_v
                        y_v, yt_v = compiled_step(x_cur)
                        x_cur = (y_v * 0.5 + yt_v.T * 0.5).relu()
                        y_v2, _ = compiled_step(x_cur)
                        x_cur = y_v2 + bias_v

                    self.assertEqual(self.servicer.define_calls, 0)
                    self.assertEqual(self.servicer.call_calls, 0)
                    self.assertEqual(self.servicer.stream_frame_counts.get("sync", 0), 0)
                    self.assertEqual(self.servicer.stream_frame_counts.get("get_tensor", 0), 0)

                    got = x_cur.cpu()

                self.assertTrue(torch.allclose(got, x_ref, atol=1e-5))
                self.assertEqual(self.servicer.call_calls, 0)
                self.assertEqual(self.servicer.stream_frame_counts.get("sync", 0), 0)
                self.assertEqual(self.servicer.stream_frame_counts.get("call_function", 0), 10)
                self.assertEqual(self.servicer.stream_frame_counts.get("get_tensor", 0), 1)
                out_handles = self.servicer.stream_call_output_handles
                self.assertEqual(len(out_handles), 20)
                self.assertEqual(len(set(out_handles)), 20)
                self.assertTrue(all(h >= (1 << 63) for h in out_handles))

        def test_stream_call_function_fallback_and_errors(self) -> None:
            # 1. Dynamic output shapes fall back to unary CallFunction while static outputs
            #    under dynamic=True still pipeline over StreamCallFunction.
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)

                def dyn_add(t: torch.Tensor) -> torch.Tensor:
                    return t + 1.0

                def dyn_sum(t: torch.Tensor) -> torch.Tensor:
                    return t.sum()

                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                c_add = torch.compile(dyn_add, backend=remote.backend, dynamic=True)
                c_sum = torch.compile(dyn_sum, backend=remote.backend, dynamic=True)
                a_cpu = torch.randn(2, 4)
                b_cpu = torch.randn(3, 5)
                with torch.no_grad():
                    self.servicer.stream_frame_counts.clear()
                    self.servicer.call_calls = 0
                    self.assertTrue(torch.allclose(c_add(a_cpu.to("vxpu")).cpu(), a_cpu + 1.0))
                    self.assertTrue(torch.allclose(c_add(b_cpu.to("vxpu")).cpu(), b_cpu + 1.0))
                    self.assertEqual(self.servicer.call_calls, 2)
                    self.assertEqual(self.servicer.stream_frame_counts.get("call_function", 0), 0)

                    self.servicer.stream_frame_counts.clear()
                    self.servicer.call_calls = 0
                    self.assertTrue(torch.allclose(c_sum(a_cpu.to("vxpu")).cpu(), a_cpu.sum()))
                    self.assertTrue(torch.allclose(c_sum(b_cpu.to("vxpu")).cpu(), b_cpu.sum()))
                    self.assertEqual(self.servicer.call_calls, 0)
                    self.assertEqual(self.servicer.stream_frame_counts.get("call_function", 0), 2)

                # 2. StreamErrorReply from a failing StreamCallFunction propagates cleanly.
                x = torch.ones((2, 2)).to("vxpu")
                h = sess.extract_handle(x)
                bad_outs = sess.call_function(
                    999999, [h], output_meta=[((2, 2), (2, 1), torch.float32)]
                )
                with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                    _ = bad_outs[0].cpu()
                self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            leaked = [t.name for t in threading.enumerate() if t.name.startswith("vxpu-stream-")]
            self.assertEqual(leaked, [])

            # 3. UNIMPLEMENTED TensorStream falls back cleanly to unary CallFunction.
            self.servicer.unimplemented_stream = True
            self.servicer.call_calls = 0
            self.servicer.stream_opens = 0
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertFalse(sess.using_stream)

                def static_fn(t: torch.Tensor) -> torch.Tensor:
                    return (t * 2.0 + 1.0).relu()

                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                c_static = torch.compile(static_fn, backend=remote.backend)
                inp = torch.randn(3, 4)
                with torch.no_grad():
                    got = c_static(inp.to("vxpu")).cpu()
                self.assertTrue(torch.allclose(got, (inp * 2.0 + 1.0).relu(), atol=1e-5))
            self.assertEqual(self.servicer.stream_opens, 0)
            self.assertGreaterEqual(self.servicer.call_calls, 1)

        def _tiny_llama_pair(self, dtype: torch.dtype = torch.float32) -> tuple[Any, Any, Any]:
            from transformers import LlamaConfig, LlamaForCausalLM

            cfg: Any = LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            )
            _seed(41)
            llama_cls: Any = LlamaForCausalLM
            ref: Any = llama_cls(cfg).to(dtype=dtype).eval()
            vx: Any = llama_cls(cfg).to(dtype=dtype).eval()
            vx.load_state_dict(ref.state_dict())
            return cfg, ref, vx

        def test_hf_llama_eager_forward_and_static_cache_decode(self) -> None:
            from transformers import CompileConfig, StaticCache
            from vxpu import remote_compile

            with torch_vxpu.connect(self.addr, device="cpu"):
                # 1. Eager forward logits parity (fp32 and bfloat16).
                ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
                for dtype in (torch.float32, torch.bfloat16):
                    _, ref, vx = self._tiny_llama_pair(dtype=dtype)
                    vx.to("vxpu")
                    torch_vxpu.flush()
                    torch_vxpu.reset_stats()
                    with torch.no_grad():
                        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                            ref_logits: torch.Tensor = ref(input_ids=ids, use_cache=False).logits
                        vx_logits: torch.Tensor = vx(input_ids=ids.to("vxpu"), use_cache=False).logits.cpu()
                    self.assertEqual(vx_logits.dtype, dtype)
                    self.assertEqual(torch_vxpu.stats()["sync_fallback_calls"], 0)
                    atol = 1e-5 if dtype == torch.float32 else 1e-2
                    self.assertTrue(torch.allclose(vx_logits, ref_logits, atol=atol, rtol=atol))

                # 2. StaticCache prefill + compiled multi-step decode (index_copy_ + remote_compile).
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                cfg, ref, vx = self._tiny_llama_pair(dtype=torch.float32)
                vx.to("vxpu")
                ref_cache: Any = StaticCache(config=cfg, max_cache_len=16)
                vx_cache: Any = StaticCache(config=cfg, max_cache_len=16)

                def _decode_step(token_ids: torch.Tensor, cache_pos: torch.Tensor) -> torch.Tensor:
                    return vx(
                        input_ids=token_ids,
                        cache=vx_cache,
                        cache_position=cache_pos,
                        use_cache=True,
                    ).logits

                compiled_decode: Any = torch.compile(_decode_step, backend=remote_compile.compiled_backend)
                with torch.no_grad():
                    prefill_pos = torch.arange(ids.shape[1], dtype=torch.long)
                    ref_prefill: torch.Tensor = ref(
                        input_ids=ids, cache=ref_cache, cache_position=prefill_pos, use_cache=True
                    ).logits
                    vx_prefill: torch.Tensor = vx(
                        input_ids=ids.to("vxpu"),
                        cache=vx_cache,
                        cache_position=prefill_pos.to("vxpu"),
                        use_cache=True,
                    ).logits
                    self.assertTrue(torch.allclose(vx_prefill.cpu(), ref_prefill, atol=1e-4, rtol=1e-4))
                    tok = int(ref_prefill[:, -1].argmax(dim=-1).item())
                    self.servicer.define_calls = 0
                    self.servicer.call_calls = 0
                    before_stream_call = self.servicer.stream_frame_counts.get("call_function", 0)
                    for step in range(4):
                        cpos = torch.tensor([ids.shape[1] + step], dtype=torch.long)
                        nxt = torch.tensor([[tok]], dtype=torch.long)
                        ref_step: torch.Tensor = ref(
                            input_ids=nxt, cache=ref_cache, cache_position=cpos, use_cache=True
                        ).logits
                        vx_step: torch.Tensor = compiled_decode(nxt.to("vxpu"), cpos.to("vxpu"))
                        self.assertTrue(torch.allclose(vx_step.cpu(), ref_step, atol=1e-4, rtol=1e-4))
                        tok = int(ref_step[:, -1].argmax(dim=-1).item())
                self.assertEqual(self.servicer.define_calls, 1)
                self.assertEqual(self.servicer.call_calls, 0)
                self.assertEqual(
                    self.servicer.stream_frame_counts.get("call_function", 0) - before_stream_call,
                    4,
                )

                # 3. Batched left-padded HF model.generate with static cache and CompileConfig.
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                _, ref, vx = self._tiny_llama_pair(dtype=torch.float32)
                vx.to("vxpu")
                batch_ids = torch.tensor([[0, 0, 1, 5, 9], [1, 7, 11, 13, 17]], dtype=torch.long)
                batch_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
                ref_gen: torch.Tensor = ref.generate(
                    batch_ids, attention_mask=batch_mask, max_new_tokens=4, do_sample=False
                )
                compile_cfg: Any = CompileConfig(backend=remote_compile.compiled_backend)
                compile_cfg._compile_all_devices = True
                self.servicer.define_calls = 0
                self.servicer.call_calls = 0
                before_stream_call = self.servicer.stream_frame_counts.get("call_function", 0)
                vx_gen: torch.Tensor = vx.generate(
                    batch_ids.to("vxpu"),
                    attention_mask=batch_mask.to("vxpu"),
                    max_new_tokens=4,
                    cache_implementation="static",
                    do_sample=False,
                    compile_config=compile_cfg,
                )
                self.assertTrue(torch.equal(vx_gen.cpu(), ref_gen))
                self.assertEqual(self.servicer.define_calls, 1)
                self.assertEqual(self.servicer.call_calls, 0)
                self.assertEqual(
                    self.servicer.stream_frame_counts.get("call_function", 0) - before_stream_call,
                    3,
                )

        def test_hf_llama_cpp_fast_path_and_lazy_fusion_counts(self) -> None:
            def _assert_parity(
                got_v: torch.Tensor,
                ref: torch.Tensor,
                label: str,
                *,
                atol: float = 1e-5,
            ) -> None:
                got_cpu = got_v.cpu()
                self.assertEqual(got_v.dtype, ref.dtype, f"{label}: client dtype")
                self.assertEqual(got_cpu.dtype, ref.dtype, f"{label}: worker dtype")
                self.assertEqual(tuple(got_v.shape), tuple(ref.shape), f"{label}: shape")
                self.assertEqual(tuple(got_v.stride()), tuple(ref.stride()), f"{label}: stride")
                if ref.dtype.is_floating_point:
                    self.assertTrue(
                        torch.allclose(got_cpu, ref, atol=atol, rtol=atol, equal_nan=True),
                        f"{label}: values mismatch",
                    )
                else:
                    self.assertTrue(torch.equal(got_cpu, ref), f"{label}: values mismatch")

            with torch_vxpu.connect(self.addr, device="cpu"):
                # 1. Tiny-Llama eager prefill (fp32 and bfloat16): zero Meta bounces,
                #    sharp empty_strided drop, and exact numerical + worker-dtype parity.
                ids_cpu = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
                for dtype, max_empty, max_ops in (
                    (torch.float32, 0, 260),
                    (torch.bfloat16, 6, 290),
                ):
                    _, ref, vx = self._tiny_llama_pair(dtype=dtype)
                    vx.to("vxpu")
                    ids_v = ids_cpu.to("vxpu")
                    torch_vxpu.synchronize()
                    self.servicer.executed_ops.clear()
                    torch_vxpu.reset_stats()
                    with torch.no_grad():
                        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                            ref_logits: torch.Tensor = ref(input_ids=ids_cpu, use_cache=False).logits
                        vx_logits: torch.Tensor = vx(input_ids=ids_v, use_cache=False).logits
                    torch_vxpu.synchronize()
                    st = torch_vxpu.stats()
                    empty_cnt = self.servicer.executed_ops.count("aten.empty_strided.default")
                    self.assertEqual(st["meta_fast_path_calls"], 0, f"prefill {dtype}: meta_fast_path_calls")
                    self.assertEqual(st["sync_fallback_calls"], 0, f"prefill {dtype}: sync_fallback_calls")
                    self.assertGreaterEqual(st["cpp_shape_fast_path_calls"], 120, f"prefill {dtype}: cpp_fast")
                    self.assertLessEqual(empty_cnt, max_empty, f"prefill {dtype}: empty_strided={empty_cnt}")
                    self.assertLessEqual(st["queued_ops"], max_ops, f"prefill {dtype}: queued_ops={st['queued_ops']}")
                    _assert_parity(
                        vx_logits,
                        ref_logits,
                        f"prefill_{dtype}",
                        atol=1e-5 if dtype == torch.float32 else 1e-2,
                    )

                # 2. Tiny-Llama model.generate(..., cache_implementation="static"):
                #    both compiled decode (fp32, bfloat16) and eager decode (disable_compile=True).
                batch_ids = torch.tensor([[0, 0, 1, 5, 9], [1, 7, 11, 13, 17]], dtype=torch.long)
                batch_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
                for dtype, disable_compile, max_empty, max_ops, min_cpp in (
                    (torch.float32, False, 0, 700, 290),
                    (torch.bfloat16, False, 2, 720, 290),
                    (torch.float32, True, 20, 1880, 900),
                ):
                    torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                    _, ref, vx = self._tiny_llama_pair(dtype=dtype)
                    vx.to("vxpu")
                    ids_v = batch_ids.to("vxpu")
                    mask_v = batch_mask.to("vxpu")
                    with torch.no_grad():
                        ref_gen: torch.Tensor = ref.generate(
                            batch_ids, attention_mask=batch_mask, max_new_tokens=6, do_sample=False
                        )
                        torch_vxpu.synchronize()
                        self.servicer.executed_ops.clear()
                        torch_vxpu.reset_stats()
                        vx_gen: torch.Tensor = vx.generate(
                            ids_v,
                            attention_mask=mask_v,
                            max_new_tokens=6,
                            cache_implementation="static",
                            do_sample=False,
                            disable_compile=disable_compile,
                        )
                    torch_vxpu.synchronize()
                    st = torch_vxpu.stats()
                    empty_cnt = self.servicer.executed_ops.count("aten.empty_strided.default")
                    tag = f"gen_{dtype}_eager={disable_compile}"
                    self.assertEqual(st["meta_fast_path_calls"], 0, f"{tag}: meta_fast_path_calls")
                    self.assertEqual(st["sync_fallback_calls"], 0, f"{tag}: sync_fallback_calls")
                    self.assertGreaterEqual(st["cpp_shape_fast_path_calls"], min_cpp, f"{tag}: cpp_fast")
                    self.assertLessEqual(empty_cnt, max_empty, f"{tag}: empty_strided={empty_cnt}")
                    self.assertLessEqual(st["queued_ops"], max_ops, f"{tag}: queued_ops={st['queued_ops']}")
                    _assert_parity(vx_gen, ref_gen, tag)

                # 3. Direct C++ fast-path & lazy-fusion edge cases and fallback soundness.
                base_c = torch.arange(24, dtype=torch.float32).reshape(4, 6)
                base_v = base_c.to("vxpu")
                torch_vxpu.synchronize()
                self.servicer.executed_ops.clear()
                torch_vxpu.reset_stats()

                # view / _reshape_alias with non-zero storage_offset and -1 dim.
                sl_c, sl_v = base_c[1:, :4], base_v[1:, :4]
                _assert_parity(sl_v.reshape(3, 2, 2), sl_c.reshape(3, 2, 2), "reshape_offset")
                _assert_parity(base_v.view(2, -1, 3), base_c.view(2, -1, 3), "view_neg1")
                with self.assertRaises(RuntimeError):
                    _ = sl_v.view(12)

                # Lazy copy_ (clone / _to_copy), fill_, zero_, arange fusion.
                nc_c = base_c.t()
                nc_v = base_v.t()
                _assert_parity(nc_v.contiguous(), nc_c.contiguous(), "clone_noncontig")
                _assert_parity(base_v.to(torch.bfloat16), base_c.to(torch.bfloat16), "to_copy_bf16", atol=1e-2)
                _assert_parity(
                    torch.full((2, 3), -float("inf"), dtype=torch.float32, device="vxpu"),
                    torch.full((2, 3), -float("inf"), dtype=torch.float32),
                    "full_neginf",
                )
                _assert_parity(
                    torch.zeros((2, 3), dtype=torch.bfloat16, device="vxpu"),
                    torch.zeros((2, 3), dtype=torch.bfloat16),
                    "zeros_bf16",
                )
                _assert_parity(
                    torch.arange(10, 0, -3, dtype=torch.long, device="vxpu"),
                    torch.arange(10, 0, -3, dtype=torch.long),
                    "arange_neg_step",
                )
                _assert_parity(
                    torch.arange(5, 5, 1, dtype=torch.float32, device="vxpu"),
                    torch.arange(5, 5, 1, dtype=torch.float32),
                    "arange_empty",
                )

                # HF glue ops: cat, where, index_select, mean, all/any (incl. uint8), argmax, bitwise, pow.
                a_c = torch.randn(2, 3, dtype=torch.bfloat16)
                b_c = torch.randn(2, 5, dtype=torch.float32)
                a_v, b_v = a_c.to("vxpu"), b_c.to("vxpu")
                _assert_parity(torch.cat([a_v, b_v], dim=-1), torch.cat([a_c, b_c], dim=-1), "cat_mixed", atol=1e-2)
                cond_c = torch.tensor([[True], [False]])
                _assert_parity(
                    torch.where(cond_c.to("vxpu"), a_v, torch.ones((1, 3), dtype=torch.float32, device="vxpu")),
                    torch.where(cond_c, a_c, torch.ones((1, 3), dtype=torch.float32)),
                    "where_bcast",
                    atol=1e-2,
                )
                idx_c = torch.tensor(1, dtype=torch.long)
                _assert_parity(
                    torch.index_select(a_v, 0, idx_c.to("vxpu")),
                    torch.index_select(a_c, 0, idx_c),
                    "index_select_0d",
                )
                _assert_parity(
                    a_v.mean(dim=-1, keepdim=True, dtype=torch.float32),
                    a_c.mean(dim=-1, keepdim=True, dtype=torch.float32),
                    "mean_dim_dtype",
                    atol=1e-2,
                )
                u8_c = torch.tensor([[1, 0], [1, 1]], dtype=torch.uint8)
                u8_v = u8_c.to("vxpu")
                _assert_parity(u8_v.all(dim=1), u8_c.all(dim=1), "all_uint8_dim")
                _assert_parity(u8_v.any(), u8_c.any(), "any_uint8_all")
                _assert_parity(base_v.argmax(dim=None, keepdim=True), base_c.argmax(dim=None, keepdim=True), "argmax_keepdim")
                _assert_parity(a_v.pow(2), a_c.pow(2), "pow_bf16", atol=1e-2)
                _assert_parity(u8_v & torch.tensor([1, 1], dtype=torch.uint8, device="vxpu"), u8_c & torch.tensor([1, 1], dtype=torch.uint8), "bitwise_and")
                _assert_parity(~(u8_v == 0), ~(u8_c == 0), "bitwise_not_bool")

                st_fast = torch_vxpu.stats()
                self.assertEqual(st_fast["meta_fast_path_calls"], 0)
                self.assertEqual(st_fast["sync_fallback_calls"], 0)
                self.assertEqual(self.servicer.executed_ops.count("aten.empty_strided.default"), 0)

                # Soundness fallbacks: preserve_format non-contiguous cast, float arange,
                # oversized out= arange, empty 1-D cat, and broadcasting copy_.
                _assert_parity(
                    nc_v.to(torch.bfloat16),
                    nc_c.to(torch.bfloat16),
                    "to_copy_noncontig_preserve_fallback",
                    atol=1e-2,
                )
                _assert_parity(
                    torch.arange(0.0, 2.5, 0.5, dtype=torch.float32, device="vxpu"),
                    torch.arange(0.0, 2.5, 0.5, dtype=torch.float32),
                    "arange_float_fallback",
                )
                big_out_v = torch.empty((10,), dtype=torch.long, device="vxpu")
                big_out_c = torch.empty((10,), dtype=torch.long)
                torch.arange(0, 4, 1, out=big_out_v)
                torch.arange(0, 4, 1, out=big_out_c)
                _assert_parity(big_out_v, big_out_c, "arange_oversized_out_fallback")
                _assert_parity(
                    torch.cat([torch.empty((0,), dtype=torch.float32, device="vxpu"), b_v], dim=0),
                    torch.cat([torch.empty((0,), dtype=torch.float32), b_c], dim=0),
                    "cat_empty_1d_fallback",
                )
                bcast_dst_v = torch.empty((2, 3), dtype=torch.float32, device="vxpu")
                bcast_dst_v.copy_(torch.tensor(7.0, device="vxpu"))
                _assert_parity(bcast_dst_v, torch.full((2, 3), 7.0), "copy_broadcast_fallback")

                # Pre-enqueue validation: negative stride in _reshape_alias fails before queuing.
                torch_vxpu.synchronize()
                torch_vxpu.reset_stats()
                with self.assertRaises(RuntimeError):
                    _ = torch.ops.aten._reshape_alias.default(base_v, [4, 6], [6, -1])
                self.assertEqual(torch_vxpu.stats()["queued_ops"], 0)

                # Non-contiguous >=2D reductions fall back to Meta and preserve exact worker strides
                # (including downstream .reshape() / .contiguous() and lazy torch.mean(..., out=...)).
                t3_c = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(0, 1)
                t3_v = torch.arange(24, dtype=torch.float32, device="vxpu").reshape(2, 3, 4).transpose(0, 1)
                b3_c = (torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) > 5).transpose(0, 1)
                b3_v = (torch.arange(24, dtype=torch.float32, device="vxpu").reshape(2, 3, 4) > 5).transpose(0, 1)
                self.assertEqual(tuple(t3_v.stride()), (4, 12, 1))
                self.assertEqual(tuple(b3_v.stride()), (4, 12, 1))

                torch_vxpu.synchronize()
                torch_vxpu.reset_stats()
                m_v = t3_v.mean(dim=-1)
                am_v = t3_v.argmax(dim=-1)
                al_v = b3_v.all(dim=-1)
                an_v = b3_v.any(dim=-1)
                self.assertEqual(torch_vxpu.stats()["cpp_shape_fast_path_calls"], 0)
                _assert_parity(m_v, t3_c.mean(dim=-1), "noncontig_3d_mean")
                _assert_parity(am_v, t3_c.argmax(dim=-1), "noncontig_3d_argmax")
                _assert_parity(al_v, b3_c.all(dim=-1), "noncontig_3d_all")
                _assert_parity(an_v, b3_c.any(dim=-1), "noncontig_3d_any")
                _assert_parity(m_v.reshape(-1), t3_c.mean(dim=-1).reshape(-1), "noncontig_3d_mean_reshape")
                _assert_parity(m_v.contiguous(), t3_c.mean(dim=-1).contiguous(), "noncontig_3d_mean_contig")

                lazy_mean_out_v = torch.empty((3, 2), dtype=torch.float32, device="vxpu")
                lazy_mean_out_c = torch.empty((3, 2), dtype=torch.float32)
                torch.mean(t3_v, dim=-1, out=lazy_mean_out_v)
                torch.mean(t3_c, dim=-1, out=lazy_mean_out_c)
                _assert_parity(lazy_mean_out_v, lazy_mean_out_c, "noncontig_3d_mean_out")
                _assert_parity(lazy_mean_out_v.reshape(-1), lazy_mean_out_c.reshape(-1), "noncontig_3d_mean_out_reshape")
                _assert_parity(lazy_mean_out_v.contiguous(), lazy_mean_out_c.contiguous(), "noncontig_3d_mean_out_contig")

                # Non-contiguous 1-D reduction output still uses the C++ fast path.
                s2_c = t3_c[0]
                s2_v = t3_v[0]
                torch_vxpu.synchronize()
                torch_vxpu.reset_stats()
                am1_v = s2_v.argmax(dim=-1)
                self.assertEqual(torch_vxpu.stats()["cpp_shape_fast_path_calls"], 1)
                _assert_parity(am1_v, s2_c.argmax(dim=-1), "noncontig_1d_argmax_fast")

        def test_hf_llama_lora_training_and_autocast(self) -> None:
            from vxpu import remote_compile

            class _LoRALinear(nn.Module):
                def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
                    super().__init__()  # pyright: ignore[reportUnknownMemberType]
                    self.base = base
                    self.scale = alpha / rank
                    self.lora_a = nn.Parameter(torch.randn(rank, base.in_features, dtype=torch.float32) * 0.05)
                    self.lora_b = nn.Parameter(torch.randn(base.out_features, rank, dtype=torch.float32) * 0.05)
                    for param in self.base.parameters():
                        param.requires_grad_(False)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = self.base(x)
                    delta = nn.functional.linear(nn.functional.linear(x.float(), self.lora_a), self.lora_b) * self.scale
                    return out + delta.to(out.dtype)

            def _make_lora_pair() -> tuple[Any, Any]:
                _, ref, vx = self._tiny_llama_pair(dtype=torch.float32)
                for model in (ref, vx):
                    for p in model.parameters():
                        p.requires_grad_(False)
                    _seed(53)
                    for name, child in list(model.named_modules()):
                        if isinstance(child, nn.Linear) and name.split(".")[-1] in ("q_proj", "v_proj"):
                            parent_name, _, attr = name.rpartition(".")
                            parent = model.get_submodule(parent_name) if parent_name else model
                            setattr(parent, attr, _LoRALinear(child))
                vx.load_state_dict(ref.state_dict())
                ref.train()
                vx.train()
                return ref, vx

            ids = torch.tensor([[1, 5, 9, 13, 17]], dtype=torch.long)

            with torch_vxpu.connect(self.addr, device="cpu"):
                # 1. Eager fp32 LoRA forward + backward + AdamW parity against CPU.
                ref, vx = _make_lora_pair()
                vx.to("vxpu")
                base_before = vx.model.layers[0].self_attn.k_proj.weight.detach().cpu().clone()
                ref_params = [p for p in ref.parameters() if p.requires_grad]
                vx_params = [p for p in vx.parameters() if p.requires_grad]
                opt_ref = torch.optim.AdamW(ref_params, lr=1e-2)
                opt_vx = torch.optim.AdamW(vx_params, lr=1e-2)
                ids_v = ids.to("vxpu")
                losses_vx: list[float] = []
                for _ in range(2):
                    opt_ref.zero_grad()
                    loss_ref: torch.Tensor = ref(input_ids=ids, labels=ids, use_cache=False).loss
                    _backward(loss_ref)
                    _step(opt_ref)

                    opt_vx.zero_grad()
                    loss_vx: torch.Tensor = vx(input_ids=ids_v, labels=ids_v, use_cache=False).loss
                    _backward(loss_vx)
                    _step(opt_vx)
                    self.assertAlmostEqual(float(loss_vx.item()), float(loss_ref.item()), places=5)
                    losses_vx.append(float(loss_vx.item()))
                self.assertLess(losses_vx[-1], losses_vx[0])
                for p_ref, p_vx in zip(ref_params, vx_params):
                    self.assertTrue(torch.allclose(p_vx.detach().cpu(), p_ref.detach(), atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.equal(vx.model.layers[0].self_attn.k_proj.weight.detach().cpu(), base_before))

                # 2. Eager bfloat16 autocast("vxpu") forward, gradients, and AdamW step parity.
                ref_ac, vx_ac = _make_lora_pair()
                vx_ac.to("vxpu")
                ref_ac_params = [p for p in ref_ac.parameters() if p.requires_grad]
                vx_ac_params = [p for p in vx_ac.parameters() if p.requires_grad]
                opt_ac = torch.optim.AdamW(vx_ac_params, lr=1e-2)
                with (
                    torch.amp.autocast("cpu", dtype=torch.bfloat16),
                    torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
                ):
                    out_ref_ac = ref_ac(input_ids=ids, labels=ids, use_cache=False)
                _backward(out_ref_ac.loss)

                with torch.amp.autocast("vxpu", dtype=torch.bfloat16):
                    out_vx_ac = vx_ac(input_ids=ids_v, labels=ids_v, use_cache=False)
                self.assertEqual(out_vx_ac.logits.dtype, torch.bfloat16)
                self.assertEqual(out_vx_ac.loss.dtype, torch.float32)
                self.assertTrue(torch.allclose(out_vx_ac.logits.detach().cpu(), out_ref_ac.logits.detach(), atol=1e-2))
                self.assertAlmostEqual(float(out_vx_ac.loss.item()), float(out_ref_ac.loss.item()), places=4)
                _backward(out_vx_ac.loss)
                for p_ref, p_vx in zip(ref_ac_params, vx_ac_params):
                    assert p_ref.grad is not None and p_vx.grad is not None
                    self.assertTrue(torch.allclose(p_vx.grad.cpu(), p_ref.grad, atol=2e-3, rtol=2e-2))
                _step(opt_ac)
                for p_vx in vx_ac_params:
                    self.assertTrue(torch.isfinite(p_vx.detach().cpu()).all().item())

                # 3. Compiled SDPA and compiled LoRA training under autocast("vxpu", bfloat16).
                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                q = torch.randn((1, 4, 5, 8), dtype=torch.float32)
                k = torch.randn((1, 4, 5, 8), dtype=torch.float32)
                v = torch.randn((1, 4, 5, 8), dtype=torch.float32)

                def _sdpa(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("vxpu", dtype=torch.bfloat16):
                        return nn.functional.scaled_dot_product_attention(qt, kt, vt, is_causal=True)

                c_sdpa: Any = torch.compile(_sdpa, backend=remote_compile.compiled_backend, mode="reduce-overhead")
                self.servicer.define_calls = 0
                self.servicer.call_calls = 0
                before_stream_call = self.servicer.stream_frame_counts.get("call_function", 0)
                with torch.no_grad():
                    sdpa_v: torch.Tensor = c_sdpa(q.to("vxpu"), k.to("vxpu"), v.to("vxpu"))
                self.assertEqual(sdpa_v.dtype, torch.bfloat16)
                self.assertEqual(sdpa_v.cpu().dtype, torch.bfloat16)
                self.assertEqual(self.servicer.define_calls, 1)
                self.assertEqual(self.servicer.call_calls, 0)
                self.assertEqual(
                    self.servicer.stream_frame_counts.get("call_function", 0) - before_stream_call,
                    1,
                )

                torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                ref_c, vx_c = _make_lora_pair()
                vx_c.to("vxpu")
                vx_c_params = [p for p in vx_c.parameters() if p.requires_grad]
                opt_vx_c = torch.optim.AdamW(vx_c_params, lr=1e-2, capturable=True)

                def _compiled_loss(x: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("vxpu", dtype=torch.bfloat16):
                        return vx_c(input_ids=x, labels=x, use_cache=False).loss

                c_loss: Any = torch.compile(_compiled_loss, backend=remote_compile.compiled_backend)
                self.servicer.define_calls = 0
                self.servicer.call_calls = 0
                before_stream_call = self.servicer.stream_frame_counts.get("call_function", 0)
                c_losses: list[float] = []
                for _ in range(2):
                    opt_vx_c.zero_grad()
                    loss_c: torch.Tensor = c_loss(ids_v)
                    self.assertEqual(loss_c.dtype, torch.float32)
                    _backward(loss_c)
                    _step(opt_vx_c)
                    c_losses.append(float(loss_c.item()))
                self.assertEqual(self.servicer.define_calls, 2)
                self.assertEqual(self.servicer.call_calls, 0)
                self.assertEqual(
                    self.servicer.stream_frame_counts.get("call_function", 0) - before_stream_call,
                    4,
                )
                self.assertLess(c_losses[-1], c_losses[0])
                with (
                    torch.no_grad(),
                    torch.amp.autocast("cpu", dtype=torch.bfloat16),
                    torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
                ):
                    ref_init_loss = float(ref_c(input_ids=ids, labels=ids, use_cache=False).loss.item())
                self.assertAlmostEqual(c_losses[0], ref_init_loss, places=3)

        def test_default_torch_compile_auto_routing_and_hook_restoration(self) -> None:
            from transformers.generation.utils import GenerationMixin
            from vxpu import remote_compile

            orig_compile: Callable[..., Any] = getattr(torch, "compile")
            orig_hf_gate: Callable[..., Any] = getattr(GenerationMixin, "_valid_auto_compile_criteria")
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]

            def affine(t: torch.Tensor) -> torch.Tensor:
                return torch.relu(t * 2.0 + 1.0)

            torch_vxpu.connect(self.addr, device="cpu")
            try:
                self.assertIsNot(getattr(torch, "compile"), orig_compile)
                self.assertIsNot(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)

                x_cpu = torch.randn(3, 4)
                x_vx = x_cpu.to("vxpu")
                want = affine(x_cpu)
                torch_vxpu.synchronize()

                # Single default torch.compile(fn) routes vxpu remotely and CPU locally.
                compiled_affine: Any = torch.compile(affine)
                with torch.no_grad():
                    self.servicer.reset_counts()
                    y_vx: torch.Tensor = compiled_affine(x_vx)
                    self.assertTrue(torch.allclose(y_vx.cpu(), want, atol=1e-5, rtol=1e-5))
                    self.assertEqual((self.servicer.define_compiles, self.servicer.total_fn_calls()), ([True], 1))

                    self.servicer.reset_counts()
                    with self.assertNoLogs("vxpu.remote_compile", level="WARNING"):
                        y_cpu: torch.Tensor = compiled_affine(x_cpu)
                    self.assertEqual(y_cpu.device.type, "cpu")
                    self.assertTrue(torch.allclose(y_cpu, want, atol=1e-5, rtol=1e-5))
                    self.assertEqual(self.servicer.rpc_summary(), (0, 0, 0, 0, 0, {}, []))

                    # backend="inductor" with mode/options and decorator route remotely; explicit backends stay unchanged.
                    @torch.compile(mode="reduce-overhead")
                    def decorated(t: torch.Tensor) -> torch.Tensor:
                        return torch.tanh(t - 0.5)

                    for fn_call, expected_compiles, expected_modes, target in (
                        (
                            torch.compile(affine, backend="inductor", mode="reduce-overhead"),
                            [True],
                            ["reduce-overhead"],
                            want,
                        ),
                        (
                            torch.compile(affine, backend="inductor", options={"triton.cudagraphs": True}),
                            [True],
                            ["reduce-overhead"],
                            want,
                        ),
                        (
                            torch.compile(affine, backend="inductor", options={"fallback_random": True}),
                            [True],
                            [""],
                            want,
                        ),
                        (decorated, [True], ["reduce-overhead"], torch.tanh(x_cpu - 0.5)),
                        (torch.compile(affine, backend="eager"), [], [], want),
                        (torch.compile(affine, backend=remote_compile.backend), [False], [""], want),
                    ):
                        self.servicer.reset_counts()
                        out: torch.Tensor = cast(Any, fn_call)(x_vx)
                        self.assertEqual(self.servicer.define_compiles, expected_compiles)
                        self.assertEqual(
                            [r.compile_mode for r in self.servicer.define_requests], expected_modes
                        )
                        self.assertTrue(torch.allclose(out.cpu(), target, atol=1e-5, rtol=1e-5))
            finally:
                torch_vxpu.disconnect()

            self.assertIs(getattr(torch, "compile"), orig_compile)
            self.assertIs(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)

            # Nesting torch_vxpu.use_session() inside remote.enable() preserves both sessions and restores cleanly.
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
            with remote.enable(router=self.addr, device="cpu") as rsess:
                shim_compile: Callable[..., Any] = getattr(torch, "compile")
                self.assertIsNot(shim_compile, orig_compile)
                self.assertIs(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)
                with torch_vxpu.use_session(rsess):
                    self.assertIs(getattr(torch, "compile"), shim_compile)
                    self.assertIsNot(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)
                    x_ref = torch.randn(2, 4)
                    with torch.no_grad():
                        for dev in ("vxpu", "cuda"):
                            self.servicer.reset_counts()
                            out_dev: torch.Tensor = torch.compile(affine)(x_ref.to(dev))
                            self.assertEqual(self.servicer.define_compiles, [True])
                            self.assertTrue(torch.allclose(out_dev.cpu(), affine(x_ref), atol=1e-5, rtol=1e-5))
                self.assertIs(getattr(torch, "compile"), shim_compile)
                self.assertIs(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)
                with torch.no_grad():
                    x_after = torch.randn(2, 4)
                    self.servicer.reset_counts()
                    out_after: torch.Tensor = torch.compile(affine)(x_after.to("cuda"))
                    self.assertEqual(self.servicer.define_compiles, [True])
                    self.assertTrue(torch.allclose(out_after.cpu(), affine(x_after), atol=1e-5, rtol=1e-5))
            self.assertIs(getattr(torch, "compile"), orig_compile)
            self.assertIs(getattr(GenerationMixin, "_valid_auto_compile_criteria"), orig_hf_gate)

        def test_hf_generate_static_cache_auto_compile(self) -> None:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
            _, ref, vx = self._tiny_llama_pair(dtype=torch.float32)
            batch_ids = torch.tensor([[0, 0, 1, 5, 9], [1, 7, 11, 13, 17]], dtype=torch.long)
            batch_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
            ref_out: Any = ref.generate(
                batch_ids, attention_mask=batch_mask, max_new_tokens=4, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )

            with torch_vxpu.connect(self.addr, device="cpu"):
                vx.to("vxpu")
                vx_ids, vx_mask = batch_ids.to("vxpu"), batch_mask.to("vxpu")
                torch_vxpu.synchronize()

                # Unmodified HF generate(cache_implementation="static") compiles decode via DefineFunction.
                self.servicer.reset_counts()
                vx_out: Any = vx.generate(
                    vx_ids, attention_mask=vx_mask, max_new_tokens=4, cache_implementation="static",
                    do_sample=False, output_scores=True, return_dict_in_generate=True,
                )
                self.assertTrue(torch.equal(vx_out.sequences.cpu(), ref_out.sequences))
                self.assertEqual((self.servicer.define_compiles, self.servicer.total_fn_calls()), ([True], 3))
                self.assertEqual(len(self.servicer.define_requests), 1)
                def_req = self.servicer.define_requests[0]
                self.assertEqual(def_req.compile_mode, "reduce-overhead")
                self.assertTrue(def_req.HasField("provenance"))
                self.assertTrue(
                    {"LlamaAttention", "LlamaMLP", "Linear"}.issubset(
                        set(def_req.provenance.module_types)
                    )
                )
                self.assertTrue(
                    any("self_attn" in p for p in def_req.provenance.module_paths)
                )
                self.assertTrue(any(":" in loc for loc in def_req.provenance.source_locations))
                self.assertTrue(any(op.provenance_id > 0 for op in def_req.ops))
                self.assertEqual(len(vx_out.scores), len(ref_out.scores))
                for vx_score, ref_score in zip(vx_out.scores, ref_out.scores, strict=True):
                    self.assertTrue(torch.allclose(vx_score.cpu(), ref_score, atol=1e-4, rtol=1e-4))

                # Second generate() reuses compiled graph; disable_compile=True skips compilation.
                self.servicer.reset_counts()
                vx_out_2: torch.Tensor = vx.generate(
                    vx_ids, attention_mask=vx_mask, max_new_tokens=4, cache_implementation="static", do_sample=False
                )
                self.assertTrue(torch.equal(vx_out_2.cpu(), ref_out.sequences))
                self.assertEqual((self.servicer.define_compiles, self.servicer.total_fn_calls()), ([], 3))

                self.servicer.reset_counts()
                vx_eager: torch.Tensor = vx.generate(
                    vx_ids, attention_mask=vx_mask, max_new_tokens=4, cache_implementation="static",
                    do_sample=False, disable_compile=True,
                )
                self.assertTrue(torch.equal(vx_eager.cpu(), ref_out.sequences))
                self.assertEqual((self.servicer.define_compiles, self.servicer.total_fn_calls()), ([], 0))

                # Local CPU model.generate(..., cache_implementation="static") incurs zero remote RPCs.
                torch_vxpu.synchronize()
                self.servicer.reset_counts()
                cpu_static: torch.Tensor = ref.generate(
                    batch_ids, attention_mask=batch_mask, max_new_tokens=4,
                    cache_implementation="static", do_sample=False,
                )
                self.assertTrue(torch.equal(cpu_static, ref_out.sequences))
                self.assertEqual(self.servicer.rpc_summary(), (0, 0, 0, 0, 0, {}, []))

        def test_hf_valid_auto_compile_criteria_cache_keys(self) -> None:
            from transformers import DynamicCache, GenerationConfig, StaticCache
            from transformers.generation import utils as gen_utils

            _, _, vx = self._tiny_llama_pair(dtype=torch.float32)
            static_cache = StaticCache(config=vx.config, max_cache_len=16)
            dynamic_cache = DynamicCache(config=vx.config)

            def _criteria_for(key: str) -> Callable[..., bool]:
                def _orig(model: Any, model_kwargs: dict[str, Any], gen_cfg: Any) -> bool:
                    cache = model_kwargs.get(key)
                    valid_hw = model.device.type in ("cuda", "xpu", "neuron", "tpu", "mps") or bool(
                        gen_cfg.compile_config is not None and gen_cfg.compile_config._compile_all_devices
                    )
                    can_compile = (
                        valid_hw and cache is not None and cache.is_compileable and type(cache) is not DynamicCache
                    )
                    if gen_cfg.compile_config is not None and not can_compile:
                        gen_utils.logger.warning("unable to meet the criteria for compilation")
                    return can_compile

                return torch_vxpu._wrap_hf_valid_auto_compile(_orig)  # pyright: ignore[reportPrivateUsage]

            with torch_vxpu.connect(self.addr, device="cpu"):
                vx.to("vxpu")
                for key in ("cache", "past_key_values", "cache_params"):
                    criteria = _criteria_for(key)
                    gen_cfg: Any = GenerationConfig()
                    with self.assertNoLogs("transformers.generation.utils", level="WARNING"):
                        self.assertTrue(criteria(vx, {key: static_cache}, gen_cfg))
                        self.assertIsNone(gen_cfg.compile_config)
                        self.assertFalse(criteria(vx, {key: dynamic_cache}, gen_cfg))
                        self.assertIsNone(gen_cfg.compile_config)
                        self.assertFalse(vx._valid_auto_compile_criteria({key: dynamic_cache}, gen_cfg))

        def test_connect_k8s_target_and_port_forward_lifecycle(self) -> None:
            class _FakeForward:
                def __init__(self, address: str) -> None:
                    self._address = address
                    self.stop_calls = 0

                def start(self) -> str:
                    return self._address

                def stop(self) -> None:
                    self.stop_calls += 1

            calls: list[tuple[server_target.ServerTarget, object, _FakeForward]] = []

            def _fake_start(
                target: server_target.ServerTarget,
                factory: object,
            ) -> tuple[str, _FakeForward]:
                pf = _FakeForward(self.addr)
                calls.append((target, factory, pf))
                return self.addr, pf

            with (
                plan.override_env("KUBERNETES_SERVICE_HOST", ""),
                mock.patch.object(server_target, "start_k8s_port_forward", side_effect=_fake_start),
            ):
                # Explicit k8s:// URI starts a PortForward and stops it once on close().
                with torch_vxpu.connect("k8s://ml/svc/router:50055?context=prod", device="cpu") as sess:
                    self.assertEqual(len(calls), 1)
                    target, factory, pf = calls[0]
                    self.assertEqual(
                        (target.kind, target.namespace, target.resource_kind, target.name, target.port, target.context),
                        ("k8s", "ml", "svc", "router", 50055, "prod"),
                    )
                    self.assertIs(factory, client.PortForward)
                    self.assertEqual(sess.router_address, self.addr)
                    self.assertEqual(pf.stop_calls, 0)
                    out = torch.tensor([1.0, 2.0], device="vxpu") + 3.0
                    self.assertTrue(torch.equal(out.cpu(), torch.tensor([4.0, 5.0])))
                self.assertEqual(calls[0][2].stop_calls, 1)
                sess.close()
                self.assertEqual(calls[0][2].stop_calls, 1)

                # Omitting router resolves VXPU_SERVER and stops the PortForward on disconnect().
                with plan.override_env("VXPU_SERVER", "k8s://staging/vxpu-router"):
                    sess2 = torch_vxpu.connect(device="cpu")
                    try:
                        self.assertEqual(len(calls), 2)
                        target2, _, pf2 = calls[1]
                        self.assertEqual((target2.namespace, target2.name), ("staging", "vxpu-router"))
                        self.assertEqual(sess2.router_address, self.addr)
                        self.assertEqual(pf2.stop_calls, 0)
                    finally:
                        torch_vxpu.disconnect()
                    self.assertEqual(calls[1][2].stop_calls, 1)

                # CreateSession failure still closes the PortForward and leaves no active session.
                self.servicer.fail_create_session = True
                try:
                    with self.assertRaises(grpc.RpcError):
                        torch_vxpu.connect("k8s://ml/vxpu-router", device="cpu")
                finally:
                    self.servicer.fail_create_session = False
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[2][2].stop_calls, 1)
                self.assertIsNone(torch_vxpu.active_session())

            # In-cluster default and k8s://svc targets dial Service DNS directly without PortForward.
            dialed: list[str] = []
            orig_channel = grpc.insecure_channel

            def _dial_stub(addr: str, options: Sequence[tuple[str, object]] | None = None) -> grpc.Channel:
                dialed.append(addr)
                return orig_channel(self.addr, options=options)

            with (
                plan.override_env("KUBERNETES_SERVICE_HOST", "10.0.0.1"),
                plan.override_env("KUBECONFIG", ""),
                plan.override_env("VXPU_SERVER", ""),
                plan.override_env("VXPU_ROUTER", ""),
                mock.patch.object(server_target, "in_cluster_namespace", return_value="team-a"),
                mock.patch.object(server_target, "start_k8s_port_forward", side_effect=_fake_start),
                mock.patch.object(client, "PortForward", side_effect=AssertionError("unexpected PortForward")),
                mock.patch.object(grpc, "insecure_channel", side_effect=_dial_stub),
            ):
                with torch_vxpu.connect(device="cpu") as sess:
                    self.assertEqual(sess.router_address, "vxpu-router.team-a.svc:50051")
                with torch_vxpu.connect("k8s://ml/svc/router:50052", device="cpu") as sess:
                    self.assertEqual(sess.router_address, "router.ml.svc:50052")
                self.assertEqual(
                    dialed,
                    ["vxpu-router.team-a.svc:50051", "router.ml.svc:50052"],
                )
                self.assertEqual(len(calls), 3)
                # Explicit pod/ and ?context= still use PortForward in-cluster.
                with torch_vxpu.connect("k8s://ml/pod/router-0", device="cpu"):
                    pass
                with torch_vxpu.connect("k8s://ml/svc/router?context=prod", device="cpu"):
                    pass
                self.assertEqual(len(calls), 5)

        def test_save_model_weights_flushes_ops_and_rejects_non_vxpu(self) -> None:
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                torch_vxpu.set_batch_limit(2000)
                w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="vxpu")
                w_updated = (w * 3.0) + 1.0
                b = torch.empty((2,), device="vxpu")
                b.fill_(5.0)
                self.assertGreater(torch_vxpu.stats()["queued_ops"], 0)

                saved = torch_vxpu.save_model_weights(
                    "org/demo:main",
                    {"weight": w_updated, "bias": b},
                    files={"config.json": b'{"layers":1}'},
                    safetensors_metadata={"format": "pt", "algorithm": "grpo"},
                    annotations={"source": "unit-test"},
                    base_artifact="org/base:main",
                )
                self.assertEqual(saved.artifact, "org/demo:main")
                self.assertEqual(saved.digest, "sha256:artifact-digest")
                self.assertEqual(saved.commit, "commit-1234567890")
                self.assertEqual(saved.tensor_count, 2)
                self.assertEqual(saved.weights_digest, "sha256:weights-digest")
                self.assertEqual(saved.weights_bytes, 6 * 4)

                self.assertEqual(len(self.servicer.save_requests), 1)
                req = self.servicer.save_requests[0]
                self.assertEqual(req.session_id, sess.session_id)
                self.assertEqual(req.base_artifact, "org/base:main")
                self.assertEqual(
                    [(t.name, int(t.handle)) for t in req.tensors],
                    [("bias", sess.extract_handle(b)), ("weight", sess.extract_handle(w_updated))],
                )
                self.assertEqual([(f.path, f.data) for f in req.files], [("config.json", b'{"layers":1}')])
                self.assertEqual(
                    [(m.key, m.value) for m in req.safetensors_metadata],
                    [("algorithm", "grpo"), ("format", "pt")],
                )
                self.assertEqual([(a.key, a.value) for a in req.annotations], [("source", "unit-test")])
                self.assertTrue(torch.equal(self.servicer.saved_tensors[0]["bias"], torch.tensor([5.0, 5.0])))
                self.assertTrue(
                    torch.equal(
                        self.servicer.saved_tensors[0]["weight"],
                        torch.tensor([[4.0, 7.0], [10.0, 13.0]]),
                    )
                )

                # Accepts nn.Module directly by reading its state_dict().
                linear = nn.Linear(3, 2).to("vxpu")
                saved_mod = sess.save_model_weights("org/mod:main", linear)
                self.assertEqual(saved_mod.tensor_count, 2)
                self.assertEqual([t.name for t in self.servicer.save_requests[1].tensors], ["bias", "weight"])

                # Rejects non-vxpu tensors clearly before making an RPC.
                with self.assertRaisesRegex(ValueError, "must be on device 'vxpu'"):
                    torch_vxpu.save_model_weights("org/bad:main", {"cpu_w": torch.zeros(2)})
                self.assertEqual(len(self.servicer.save_requests), 2)

            with self.assertRaisesRegex(RuntimeError, "no active vxpu session"):
                torch_vxpu.save_model_weights("org/none:main", {})

        def test_get_session_stats_and_worker_stats(self) -> None:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                torch_vxpu.set_batch_limit(2000)
                x = torch.arange(8, dtype=torch.float32, device="vxpu")
                y = (x * 2.0) + 1.0

                def _scale_shift(t: torch.Tensor) -> torch.Tensor:
                    return (t * 0.5) - 1.0

                compiled: Any = torch.compile(_scale_shift)
                out = compiled(y)
                out2 = compiled(y)

                st = sess.get_session_stats()
                self.assertEqual(st.session_id, sess.session_id)
                self.assertEqual(st.device, "cpu")
                self.assertGreaterEqual(st.live_tensors, 3)
                self.assertGreaterEqual(st.live_functions, 1)
                self.assertTrue(any(tier.handle_count >= 3 and tier.bytes > 0 for tier in st.tiers))
                called = [fn for fn in st.functions if fn.call_count >= 2]
                self.assertTrue(called)
                for fn in called:
                    self.assertGreaterEqual(fn.total_ms, 0.0)
                    self.assertGreaterEqual(fn.compile_ms, 0.0)
                    self.assertGreaterEqual(fn.warm_call_count, 1)
                    self.assertAlmostEqual(fn.compile_ms + fn.warm_total_ms, fn.total_ms, places=6)
                    self.assertAlmostEqual(
                        fn.warm_mean_ms, fn.warm_total_ms / fn.warm_call_count, places=6
                    )
                self.assertEqual(torch_vxpu.worker_stats(), st)
                del out, out2

            with self.assertRaisesRegex(RuntimeError, "vxpu session is closed"):
                sess.get_session_stats()
            with self.assertRaisesRegex(RuntimeError, "no active vxpu session"):
                torch_vxpu.worker_stats()

        def test_torch_event_lifecycle(self) -> None:
            # Events work with blocking=True and blocking=False even without an active session.
            for blocking in (True, False):
                ev = torch.Event(device="vxpu", blocking=blocking)
                self.assertTrue(ev.query())
                ev.synchronize()
                ev.wait()
                ev.record()
                self.assertTrue(ev.query())
                ev.synchronize()
                ev.wait()
                del ev

            # On a streaming session, Event.record() after pure vxpu ops waits for those
            # ops without blocking on work enqueued after record().
            sync_arrived = threading.Event()
            sync_release = threading.Event()

            def _gate_sync(req: worker_pb2.StreamRequest) -> None:
                if req.WhichOneof("frame") == "sync":
                    sync_arrived.set()
                    sync_release.wait(timeout=5.0)

            self.servicer.on_stream_frame = _gate_sync
            stale_ev = torch.Event(device="vxpu", blocking=True)
            with torch_vxpu.connect(self.addr, device="cpu"):
                x = torch.ones((2, 2), device="vxpu")
                y = x + 3.0
                ev = torch.Event(device="vxpu", blocking=True)
                ev.record()
                self.assertTrue(sync_arrived.wait(timeout=5.0))
                self.assertFalse(ev.query())
                # Enqueue more work and wait() on the default stream while ev is in flight.
                ev.wait()
                z = y * 2.0
                self.assertFalse(ev.query())
                sync_release.set()
                ev.synchronize()
                self.assertTrue(ev.query())
                self.assertTrue(torch.allclose(z.cpu(), torch.full((2, 2), 8.0)))
                stale_ev.record()

            # Stale event from a closed session remains safe after disconnect and reconnect.
            self.assertTrue(stale_ev.query())
            stale_ev.synchronize()
            self.servicer.on_stream_frame = None
            with torch_vxpu.connect(self.addr, device="cpu"):
                self.assertTrue(stale_ev.query())
                stale_ev.synchronize()
                # Re-recording an existing event in a new session works cleanly.
                a = torch.ones((2,), device="vxpu") + 1.0
                stale_ev.record()
                stale_ev.synchronize()
                self.assertTrue(torch.allclose(a.cpu(), torch.full((2,), 2.0)))

            # Non-streaming (unary) sessions also support torch.Event cleanly.
            self.servicer.unimplemented_stream = True
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertFalse(sess.using_stream)
                ev_unary = torch.Event(device="vxpu", blocking=True)
                u = torch.ones((2,), device="vxpu") + 4.0
                ev_unary.record()
                self.assertTrue(ev_unary.query())
                ev_unary.wait()
                ev_unary.synchronize()
                self.assertGreaterEqual(self.servicer.unary_sync_calls, 1)
                self.assertTrue(torch.allclose(u.cpu(), torch.full((2,), 5.0)))

        def test_non_blocking_d2h_pipelined_two_slot_events(self) -> None:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
            get_arrived = [threading.Event(), threading.Event(), threading.Event(), threading.Event()]
            get_release = [threading.Event(), threading.Event(), threading.Event(), threading.Event()]
            get_idx = 0
            gate_lock = threading.Lock()

            def _gate_gets(req: worker_pb2.StreamRequest) -> None:
                nonlocal get_idx
                if req.WhichOneof("frame") == "get_tensor":
                    with gate_lock:
                        idx = get_idx
                        get_idx += 1
                    if idx < len(get_arrived):
                        get_arrived[idx].set()
                        get_release[idx].wait(timeout=5.0)

            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                self.assertTrue(sess.using_stream)

                def _step_fn(state: torch.Tensor) -> torch.Tensor:
                    return state + 1

                compiled_step: Any = torch.compile(_step_fn)
                # Warm up compilation so decode steps use StreamCallFunction.
                state = torch.tensor([0, 1], dtype=torch.int64, device="vxpu")
                state = compiled_step(state)
                torch_vxpu.synchronize()
                self.servicer.reset_counts()
                self.servicer.on_stream_frame = _gate_gets

                slots = [
                    (
                        torch.zeros((), dtype=torch.bool),
                        torch.zeros((2,), dtype=torch.int64),
                        torch.Event(device="vxpu", blocking=True),
                    ),
                    (
                        torch.zeros((), dtype=torch.bool),
                        torch.zeros((2,), dtype=torch.int64),
                        torch.Event(device="vxpu", blocking=True),
                    ),
                ]

                # Step 0: run compiled step + non-blocking D2H copies into slot 0.
                state = compiled_step(state)  # [1, 2] -> [2, 3]
                stop0 = (state.max() >= 4)
                slots[0][0].copy_(stop0, non_blocking=True)
                slots[0][1].copy_(state, non_blocking=True)
                slots[0][2].record()

                # Slot 0's first get_tensor arrived on the server and is held by the gate.
                self.assertTrue(get_arrived[0].wait(timeout=5.0))
                self.assertFalse(slots[0][2].query())
                # Event.record() right after non-blocking copy_() sends zero StreamSync frames.
                self.assertEqual(self.servicer.stream_frame_counts.get("sync", 0), 0)

                # While slot 0 is still in flight, dispatch step 1 (compiled call + ops + slot 1 copies).
                state = compiled_step(state)  # [2, 3] -> [3, 4]
                stop1 = (state.max() >= 4)
                slots[1][0].copy_(stop1, non_blocking=True)
                slots[1][1].copy_(state, non_blocking=True)
                slots[1][2].record()
                self.assertFalse(slots[0][2].query())
                self.assertFalse(slots[1][2].query())

                # Release slot 0 copies while holding slot 1's first copy gate.
                get_release[0].set()
                get_release[1].set()
                self.assertTrue(get_arrived[2].wait(timeout=5.0))

                # Synchronizing slot 0 completes without waiting on slot 1!
                slots[0][2].synchronize()
                self.assertTrue(slots[0][2].query())
                self.assertFalse(slots[1][2].query())
                self.assertFalse(bool(slots[0][0].item()))
                self.assertTrue(torch.equal(slots[0][1], torch.tensor([2, 3], dtype=torch.int64)))

                # Now release slot 1 copies and synchronize slot 1.
                get_release[2].set()
                get_release[3].set()
                slots[1][2].synchronize()
                self.assertTrue(slots[1][2].query())
                self.assertTrue(bool(slots[1][0].item()))
                self.assertTrue(torch.equal(slots[1][1], torch.tensor([3, 4], dtype=torch.int64)))

                # Non-contiguous view, dtype cast, and broadcast non-blocking D2H copies.
                self.servicer.on_stream_frame = None
                buf = torch.zeros((4,), dtype=torch.float32)
                src_bf16 = torch.tensor([1.5, 2.5], dtype=torch.bfloat16, device="vxpu")
                buf[::2].copy_(src_bf16, non_blocking=True)
                bcast_dst = torch.zeros((2, 3), dtype=torch.float32)
                bcast_src = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device="vxpu")
                bcast_dst.copy_(bcast_src, non_blocking=True)
                ev = torch.Event(device="vxpu")
                ev.record()
                ev.synchronize()
                self.assertTrue(torch.allclose(buf, torch.tensor([1.5, 0.0, 2.5, 0.0])))
                self.assertTrue(
                    torch.allclose(bcast_dst, torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))
                )

                # Incompatible shape raises immediately on non_blocking=True.
                with self.assertRaises(RuntimeError):
                    torch.zeros((2, 3)).copy_(torch.ones((4, 5), device="vxpu"), non_blocking=True)

                # Non-blocking D2H copies into torch.inference_mode() tensors succeed on the reader thread.
                with torch.inference_mode():
                    inf_src = torch.tensor([3.0, 5.0, 7.0], device="vxpu")
                    inf_dst = torch.zeros((3,))
                    self.assertTrue(inf_dst.is_inference())
                    inf_dst.copy_(inf_src, non_blocking=True)
                    inf_to_cpu = inf_src.to("cpu", non_blocking=True)
                    self.assertTrue(inf_to_cpu.is_inference())
                    inf_ev = torch.Event(device="vxpu", blocking=True)
                    inf_ev.record()
                    inf_ev.synchronize()
                    self.assertTrue(torch.allclose(inf_dst, torch.tensor([3.0, 5.0, 7.0])))
                    self.assertTrue(torch.allclose(inf_to_cpu, torch.tensor([3.0, 5.0, 7.0])))

                # Event.record() after drain() (sync wait=False) and after unary fallback work
                # emits a StreamSync(wait=True) instead of reusing an earlier non-waiting marker.
                sync_waits: list[bool] = []

                def _record_sync_waits(req: worker_pb2.StreamRequest) -> None:
                    if req.WhichOneof("frame") == "sync":
                        sync_waits.append(bool(req.sync.wait))

                self.servicer.on_stream_frame = _record_sync_waits
                # 1. After drain(): flush_frees() sends sync(wait=False); record() must send sync(wait=True).
                x = torch.ones((2, 2), device="vxpu")
                y = x + 1.0
                sess.flush_frees()
                self.assertIn(False, sync_waits)
                sync_waits.clear()
                ev_drain = torch.Event(device="vxpu", blocking=True)
                ev_drain.record()
                ev_drain.synchronize()
                self.assertEqual(sync_waits, [True])

                # 2. After unary CallFunction fallback (no output_meta): record() must send sync(wait=True).
                fn_h = sess.define_function(
                    name="unary_add_one",
                    num_inputs=1,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(value_slot=0),
                                worker_pb2.OpArg(float_val=1.0),
                            ],
                        )
                    ],
                    output_slots=[1],
                )
                sync_waits.clear()
                _ = sess.call_function(fn_h.handle, [sess.extract_handle(y)])
                sync_waits.clear()
                ev_call = torch.Event(device="vxpu", blocking=True)
                ev_call.record()
                ev_call.synchronize()
                self.assertEqual(sync_waits, [True])

                # 3. After unary RunOp fallback (_run_op_sync): record() must send sync(wait=True).
                _ = torch.nonzero(y)
                sync_waits.clear()
                ev_op = torch.Event(device="vxpu", blocking=True)
                ev_op.record()
                ev_op.synchronize()
                self.assertEqual(sync_waits, [True])
                self.servicer.on_stream_frame = None

        def test_non_blocking_d2h_drain_on_sync_blocking_copy_and_close(self) -> None:
            # 1. torch_vxpu.synchronize() and torch.vxpu.synchronize() drain pending async copies.
            gate_arrived = threading.Event()
            gate_release = threading.Event()

            def _gate_once(req: worker_pb2.StreamRequest) -> None:
                if req.WhichOneof("frame") == "get_tensor" and not gate_arrived.is_set():
                    gate_arrived.set()
                    gate_release.wait(timeout=5.0)

            with torch_vxpu.connect(self.addr, device="cpu"):
                self.servicer.on_stream_frame = _gate_once
                src1 = torch.full((2, 2), 7.0, device="vxpu")
                dst1 = torch.zeros((2, 2))
                dst1.copy_(src1, non_blocking=True)
                self.assertTrue(gate_arrived.wait(timeout=5.0))
                self.assertTrue(torch.equal(dst1, torch.zeros((2, 2))))
                t = threading.Timer(0.05, gate_release.set)
                t.start()
                try:
                    torch_vxpu.synchronize()
                finally:
                    t.join(timeout=5.0)
                self.assertTrue(torch.allclose(dst1, torch.full((2, 2), 7.0)))

                # torch.vxpu.synchronize() drains pending async copies too.
                self.servicer.on_stream_frame = None
                src2 = torch.full((2, 2), 11.0, device="vxpu")
                dst2 = torch.zeros((2, 2))
                dst2.copy_(src2, non_blocking=True)
                torch.vxpu.synchronize()  # type: ignore[attr-defined]
                self.assertTrue(torch.allclose(dst2, torch.full((2, 2), 11.0)))

                # 2. Blocking D2H copy (non_blocking=False) drains prior async copies.
                gate_arrived.clear()
                gate_release.clear()
                self.servicer.on_stream_frame = _gate_once
                src3 = torch.full((2, 2), 13.0, device="vxpu")
                src4 = torch.full((2, 2), 17.0, device="vxpu")
                dst3 = torch.zeros((2, 2))
                dst3.copy_(src3, non_blocking=True)
                self.assertTrue(gate_arrived.wait(timeout=5.0))
                t2 = threading.Timer(0.05, gate_release.set)
                t2.start()
                try:
                    out4 = src4.cpu()
                finally:
                    t2.join(timeout=5.0)
                self.assertTrue(torch.allclose(dst3, torch.full((2, 2), 13.0)))
                self.assertTrue(torch.allclose(out4, torch.full((2, 2), 17.0)))

            # 3. Closing/disconnecting the session drains pending async copies before CloseSession.
            gate_arrived.clear()
            gate_release.clear()
            dst_close = torch.zeros((2, 2))
            self.servicer.on_stream_frame = _gate_once
            sess_close = torch_vxpu.connect(self.addr, device="cpu")
            src_close = torch.full((2, 2), 23.0, device="vxpu")
            dst_close.copy_(src_close, non_blocking=True)
            self.assertTrue(gate_arrived.wait(timeout=5.0))
            t3 = threading.Timer(0.05, gate_release.set)
            t3.start()
            try:
                torch_vxpu.disconnect()
            finally:
                t3.join(timeout=5.0)
            self.assertTrue(sess_close.closed)
            self.assertTrue(torch.allclose(dst_close, torch.full((2, 2), 23.0)))

            # 4. Unary fallback (no TensorStream) completes copy_(..., non_blocking=True) safely.
            self.servicer.on_stream_frame = None
            self.servicer.unimplemented_stream = True
            with torch_vxpu.connect(self.addr, device="cpu") as unary_sess:
                self.assertFalse(unary_sess.using_stream)
                u_src = torch.full((2, 2), 29.0, device="vxpu")
                u_dst = torch.zeros((2, 2))
                u_dst.copy_(u_src, non_blocking=True)
                self.assertTrue(torch.allclose(u_dst, torch.full((2, 2), 29.0)))
                self.assertGreaterEqual(self.servicer.unary_get_calls, 1)

        def test_non_blocking_d2h_error_propagation(self) -> None:
            def _stream_threads() -> list[str]:
                return [t.name for t in threading.enumerate() if t.name.startswith("vxpu-stream-")]

            # 1. Worker StreamErrorReply surfaces on Event.synchronize(); closing does not double-raise.
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                x = torch.ones((2, 2), device="vxpu")
                torch_vxpu.synchronize()
                h = sess.extract_handle(x)
                self.servicer._sessions[sess.session_id].free_handles([h])  # pyright: ignore[reportPrivateUsage]
                dst = torch.zeros((2, 2))
                dst.copy_(x, non_blocking=True)
                ev = torch.Event(device="vxpu", blocking=True)
                ev.record()
                with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                    ev.synchronize()
                self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            self.assertEqual(_stream_threads(), [])

            # 2. Unobserved worker error surfaces on torch_vxpu.synchronize().
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                x = torch.ones((2, 2), device="vxpu")
                torch_vxpu.synchronize()
                h = sess.extract_handle(x)
                self.servicer._sessions[sess.session_id].free_handles([h])  # pyright: ignore[reportPrivateUsage]
                torch.zeros((2, 2)).copy_(x, non_blocking=True)
                with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                    torch_vxpu.synchronize()
                self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            self.assertEqual(_stream_threads(), [])

            # 3. Unobserved worker error surfaces on blocking D2H copy (non_blocking=False).
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                bad = torch.ones((2, 2), device="vxpu")
                good = torch.full((2, 2), 2.0, device="vxpu")
                torch_vxpu.synchronize()
                h_bad = sess.extract_handle(bad)
                self.servicer._sessions[sess.session_id].free_handles([h_bad])  # pyright: ignore[reportPrivateUsage]
                torch.zeros((2, 2)).copy_(bad, non_blocking=True)
                with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                    _ = good.cpu()
                self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            self.assertEqual(_stream_threads(), [])

            # 4. Unobserved worker error surfaces on close()/disconnect() while still cleaning up.
            sess_err = torch_vxpu.connect(self.addr, device="cpu")
            x = torch.ones((2, 2), device="vxpu")
            torch_vxpu.synchronize()
            h = sess_err.extract_handle(x)
            self.servicer._sessions[sess_err.session_id].free_handles([h])  # pyright: ignore[reportPrivateUsage]
            torch.zeros((2, 2)).copy_(x, non_blocking=True)
            with self.assertRaises(torch_vxpu.TensorStreamError) as ctx:
                torch_vxpu.disconnect()
            self.assertEqual(ctx.exception.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
            self.assertTrue(sess_err.closed)
            self.assertIsNone(torch_vxpu.active_session())
            self.assertEqual(_stream_threads(), [])

            # 5. Local async copy error (worker dtype mismatch) surfaces on synchronize().
            with torch_vxpu.connect(self.addr, device="cpu") as sess:
                x = torch.ones((2, 2), dtype=torch.float32, device="vxpu")
                torch_vxpu.synchronize()
                h = sess.extract_handle(x)
                worker_sess = self.servicer._sessions[sess.session_id]  # pyright: ignore[reportPrivateUsage]
                worker_sess.free_handles([h])
                worker_sess.store_tensor(torch.ones((2, 2), dtype=torch.int64), handle=h)
                torch.zeros((2, 2), dtype=torch.float32).copy_(x, non_blocking=True)
                with self.assertRaisesRegex(RuntimeError, "does not match client tensor dtype"):
                    torch_vxpu.synchronize()
            self.assertEqual(_stream_threads(), [])

            # 6. Shared session close with two failing local async copies still detaches
            #    callbacks, clears _active_session, and advances handle allocation.
            with remote.enable(router=self.addr, device="cpu") as rsess:
                shared_sess: torch_vxpu.VxpuSession | None = None
                with self.assertRaisesRegex(RuntimeError, "does not match client tensor dtype"):
                    with torch_vxpu.use_session(rsess) as shared_sess:
                        a = torch.ones((2, 2), dtype=torch.float32, device="vxpu")
                        b = torch.ones((2, 2), dtype=torch.float32, device="vxpu")
                        torch_vxpu.synchronize()
                        worker_sess = self.servicer._sessions[shared_sess.session_id]  # pyright: ignore[reportPrivateUsage]
                        for t in (a, b):
                            h = shared_sess.extract_handle(t)
                            worker_sess.free_handles([h])
                            worker_sess.store_tensor(torch.ones((2, 2), dtype=torch.int64), handle=h)
                        torch.zeros((2, 2), dtype=torch.float32).copy_(a, non_blocking=True)
                        torch.zeros((2, 2), dtype=torch.float32).copy_(b, non_blocking=True)
                assert shared_sess is not None
                self.assertTrue(shared_sess.closed)
                self.assertIsNone(torch_vxpu.active_session())
                self.assertEqual(_stream_threads(), [])
                # Re-attaching works cleanly without stale callbacks or handle collisions.
                with torch_vxpu.use_session(rsess):
                    c = torch.full((2, 2), 9.0, device="vxpu")
                    self.assertTrue(torch.allclose(c.cpu(), torch.full((2, 2), 9.0)))

        def test_remote_slice_device(self) -> None:
            from vxpu import remote_pretrained

            cpu_t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            with torch_vxpu.connect(self.addr, device="cpu"):
                vxpu_t = cpu_t.to("vxpu")
                with remote_pretrained._RemoteSafeOpen(  # pyright: ignore[reportPrivateUsage]
                    {"cpu_w": cpu_t, "vxpu_w": vxpu_t}
                ) as sf:
                    cpu_slice = sf.get_slice("cpu_w")
                    vxpu_slice = sf.get_slice("vxpu_w")
                    self.assertEqual(cpu_slice.device, torch.device("cpu"))
                    self.assertEqual(vxpu_slice.device, torch.device("vxpu:0"))
                    self.assertEqual(vxpu_slice.get_shape(), [2, 3])
                    self.assertEqual(vxpu_slice.get_dtype(), "F32")

        def test_chunked_put_and_get_roundtrip_and_cleanup(self) -> None:
            chunk_bytes = 64
            samples: list[torch.Tensor] = [
                torch.arange(35, dtype=torch.float32).reshape(5, 7),
                torch.arange(65, dtype=torch.bfloat16),
                torch.arange(15, dtype=torch.int64).reshape(3, 5),
                (torch.arange(81) % 2 == 0).reshape(9, 9),
            ]
            if hasattr(torch, "float8_e4m3fn"):
                samples.append(
                    torch.arange(143, dtype=torch.uint8)
                    .view(torch.float8_e4m3fn)
                    .reshape(11, 13)
                )

            def _assert_tensor_bytes_equal(got: torch.Tensor, want: torch.Tensor) -> None:
                self.assertEqual(list(got.shape), list(want.shape))
                self.assertEqual(got.dtype, want.dtype)
                self.assertEqual(
                    worker_server.tensor_to_bytes(got),
                    worker_server.tensor_to_bytes(want),
                )

            for unary_mode in (False, True):
                self.servicer.unimplemented_stream = unary_mode
                with (
                    mock.patch.object(torch_vxpu, "_MAX_TENSOR_CHUNK_BYTES", chunk_bytes),
                    torch_vxpu.connect(self.addr, device="cpu") as sess,
                ):
                    self.assertEqual(sess.using_stream, not unary_mode)

                    for orig in samples:
                        self.servicer.reset_counts()
                        remote_t = orig.to("vxpu")
                        torch_vxpu.synchronize()
                        self.assertEqual(sess.get_session_stats().live_tensors, 1)
                        if unary_mode:
                            self.assertGreater(self.servicer.unary_put_calls, 1)
                        else:
                            self.assertGreater(
                                self.servicer.stream_frame_counts.get("put_tensor", 0), 1
                            )

                        got = remote_t.cpu()
                        _assert_tensor_bytes_equal(got, orig)
                        self.assertEqual(sess.get_session_stats().live_tensors, 1)
                        if unary_mode:
                            self.assertGreater(self.servicer.unary_get_calls, 1)
                        else:
                            self.assertGreater(
                                self.servicer.stream_frame_counts.get("get_tensor", 0), 1
                            )

                        # Non-blocking D2H on a >chunk_bytes tensor falls back cleanly to chunked sync.
                        nb_dst = torch.empty_like(orig)
                        nb_dst.copy_(remote_t, non_blocking=True)
                        torch_vxpu.synchronize()
                        _assert_tensor_bytes_equal(nb_dst, orig)
                        self.assertEqual(sess.get_session_stats().live_tensors, 1)

                        # Non-contiguous remote view also round-trips cleanly.
                        if orig.ndim == 2:
                            _assert_tensor_bytes_equal(remote_t.t().cpu(), orig.t().contiguous())
                            gc.collect()
                            self.assertEqual(sess.get_session_stats().live_tensors, 1)

                        del remote_t
                        gc.collect()
                        self.assertEqual(sess.get_session_stats().live_tensors, 0)

                    # Direct _put_tensor / _get_tensor (expected_nbytes=None) round-trips cleanly.
                    direct_src = samples[0]
                    h = sess._put_tensor(direct_src)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 1)
                    _assert_tensor_bytes_equal(
                        sess._get_tensor(h),  # pyright: ignore[reportPrivateUsage]
                        direct_src,
                    )
                    self.assertEqual(sess.get_session_stats().live_tensors, 1)
                    sess._free_tensors([h])  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 0)

                    # Mid-upload failure frees flat destination and in-flight chunk handles.
                    orig_put_single = sess._put_tensor_single  # pyright: ignore[reportPrivateUsage]
                    put_calls = 0

                    def _fail_second_put(t: torch.Tensor) -> int:
                        nonlocal put_calls
                        put_calls += 1
                        if put_calls == 2:
                            raise RuntimeError("injected put failure")
                        return orig_put_single(t)

                    with mock.patch.object(sess, "_put_tensor_single", side_effect=_fail_second_put):
                        with self.assertRaisesRegex(RuntimeError, "injected put failure"):
                            sess._put_tensor(direct_src)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 0)

                    # Mid-download failure frees flat and slice temporary handles while keeping source.
                    keep_h = sess._put_tensor(direct_src)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 1)
                    orig_get_single = sess._get_tensor_single  # pyright: ignore[reportPrivateUsage]
                    get_calls = 0

                    def _fail_second_get(handle: int) -> torch.Tensor:
                        nonlocal get_calls
                        get_calls += 1
                        if get_calls == 2:
                            raise RuntimeError("injected get failure")
                        return orig_get_single(handle)

                    with mock.patch.object(sess, "_get_tensor_single", side_effect=_fail_second_get):
                        with self.assertRaisesRegex(RuntimeError, "injected get failure"):
                            sess._get_tensor(keep_h)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 1)
                    sess._free_tensors([keep_h])  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(sess.get_session_stats().live_tensors, 0)

        def test_convolution_forward_and_backward_eager_and_compiled(self) -> None:
            def _check_conv(
                fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor],
                x_init: torch.Tensor,
                w_init: torch.Tensor,
                b_init: torch.Tensor | None,
                *,
                compiled: bool,
            ) -> None:
                x_ref = x_init.detach().clone().requires_grad_(True)
                w_ref = w_init.detach().clone().requires_grad_(True)
                b_ref = b_init.detach().clone().requires_grad_(True) if b_init is not None else None
                out_ref = fn(x_ref, w_ref, b_ref)
                grad_out = torch.randn_like(out_ref)
                _backward((out_ref * grad_out).sum())
                assert x_ref.grad is not None and w_ref.grad is not None

                x_vx = x_init.detach().to("vxpu").requires_grad_(True)
                w_vx = w_init.detach().to("vxpu").requires_grad_(True)
                b_vx = (
                    b_init.detach().to("vxpu").requires_grad_(True)
                    if b_init is not None
                    else None
                )
                grad_out_vx = grad_out.to("vxpu")
                torch_vxpu.synchronize()
                torch_vxpu.reset_stats()
                self.servicer.reset_counts()

                if compiled:
                    torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                    run_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor] = (
                        torch.compile(fn)
                    )
                else:
                    run_fn = fn

                out_vx = run_fn(x_vx, w_vx, b_vx)
                _backward((out_vx * grad_out_vx).sum())
                torch_vxpu.synchronize()

                assert x_vx.grad is not None and w_vx.grad is not None
                self.assertTrue(torch.allclose(out_vx.detach().cpu(), out_ref.detach(), atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(x_vx.grad.cpu(), x_ref.grad, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(w_vx.grad.cpu(), w_ref.grad, atol=1e-5, rtol=1e-5))
                if b_ref is not None:
                    assert b_vx is not None and b_vx.grad is not None and b_ref.grad is not None
                    self.assertTrue(torch.allclose(b_vx.grad.cpu(), b_ref.grad, atol=1e-5, rtol=1e-5))

                self.assertEqual(torch_vxpu.stats()["sync_fallback_calls"], 0)
                if compiled:
                    self.assertGreaterEqual(self.servicer.define_calls, 2)
                    self.assertGreaterEqual(self.servicer.total_fn_calls(), 2)
                else:
                    self.assertIn("aten.convolution.default", self.servicer.executed_ops)
                    self.assertIn("aten.convolution_backward.default", self.servicer.executed_ops)

            with torch_vxpu.connect(self.addr, device="cpu"):
                _seed(67)
                # Verify depthwise causal conv1d with groups equal to channels, padding 3, and optional bias.
                channels = 8
                seq_len = 12
                x1d = torch.randn(2, channels, seq_len)
                w1d = torch.randn(channels, 1, 4)
                b1d = torch.randn(channels)

                def _depthwise_causal_conv1d(
                    x: torch.Tensor,
                    w: torch.Tensor,
                    b: torch.Tensor | None,
                ) -> torch.Tensor:
                    return nn.functional.conv1d(x, w, b, padding=3, groups=channels)[..., :seq_len]

                for bias in (None, b1d):
                    for compiled in (False, True):
                        _check_conv(_depthwise_causal_conv1d, x1d, w1d, bias, compiled=compiled)

                # Verify standard conv2d with stride, padding, dilation, and bias.
                x2d = torch.randn(2, 4, 10, 12)
                w2d = torch.randn(6, 4, 3, 3)
                b2d = torch.randn(6)

                def _standard_conv2d(
                    x: torch.Tensor,
                    w: torch.Tensor,
                    b: torch.Tensor | None,
                ) -> torch.Tensor:
                    return nn.functional.conv2d(
                        x, w, b, stride=(2, 1), padding=(1, 2), dilation=(2, 1)
                    )

                for compiled in (False, True):
                    _check_conv(_standard_conv2d, x2d, w2d, b2d, compiled=compiled)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_IsolatedSuite)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def _run_cuda_in_subprocess() -> int:
    import torch
    from torch._dynamo.utils import counters
    import torch._inductor.utils as inductor_utils
    from transformers import LlamaConfig, LlamaForCausalLM

    import torch_vxpu
    from vxpu import worker_pb2, worker_pb2_grpc, worker_server

    class _CudaDefineServicer(worker_server.TensorWorkerServicer):
        def __init__(self) -> None:
            super().__init__(default_device="cuda", keep_alive_s=0)
            self.define_requests: list[worker_pb2.DefineFunctionRequest] = []

        def DefineFunction(
            self,
            request: worker_pb2.DefineFunctionRequest,
            context: grpc.ServicerContext,
        ) -> worker_pb2.DefineFunctionResponse:
            self.define_requests.append(request)
            return super().DefineFunction(request, context)

    class _IsolatedCudaSuite(unittest.TestCase):
        def test_hf_generate_static_cache_reduce_overhead_cuda_parity(self) -> None:
            torch.compiler.reset()
            inductor_utils.clear_caches()
            counters.clear()

            servicer = _CudaDefineServicer()
            server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
            worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                seed_fn: Any = getattr(torch, "manual_seed")
                seed_fn(0)
                cfg: Any = LlamaConfig(
                    vocab_size=32,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=32,
                    pad_token_id=0,
                    eos_token_id=31,
                )
                ref_mod: Any = LlamaForCausalLM(cfg)
                ref: Any = ref_mod.to(dtype=torch.float32, device="cuda").eval()
                vx_mod: Any = LlamaForCausalLM(cfg)
                vx: Any = vx_mod.to(dtype=torch.float32).eval()
                vx.load_state_dict({k: v.cpu() for k, v in ref.state_dict().items()})

                batch_ids = torch.tensor([[0, 0, 1, 5, 9], [1, 7, 11, 13, 17]], dtype=torch.long)
                batch_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
                ref_out: Any = ref.generate(
                    batch_ids.cuda(),
                    attention_mask=batch_mask.cuda(),
                    max_new_tokens=6,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )

                with torch_vxpu.connect(f"127.0.0.1:{port}", device="cuda", timeout=120.0):
                    vx.to("vxpu")
                    vx_ids, vx_mask = batch_ids.to("vxpu"), batch_mask.to("vxpu")
                    torch_vxpu.synchronize()
                    vx_out: Any = vx.generate(
                        vx_ids,
                        attention_mask=vx_mask,
                        max_new_tokens=6,
                        cache_implementation="static",
                        do_sample=False,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                    vx_seq: torch.Tensor = vx_out.sequences.cpu()
                    ref_seq: torch.Tensor = ref_out.sequences.cpu()
                    self.assertTrue(torch.equal(vx_seq, ref_seq))
                    self.assertEqual(len(servicer.define_requests), 1)
                    self.assertTrue(servicer.define_requests[0].compile)
                    self.assertEqual(servicer.define_requests[0].compile_mode, "reduce-overhead")
                    vx_scores: Sequence[torch.Tensor] = vx_out.scores
                    ref_scores: Sequence[torch.Tensor] = ref_out.scores
                    self.assertEqual(len(vx_scores), len(ref_scores))
                    for vx_score, ref_score in zip(vx_scores, ref_scores, strict=True):
                        torch.testing.assert_close(vx_score.cpu(), ref_score.cpu(), atol=1e-4, rtol=1e-4)
                    self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                    num_model_params = sum(1 for _ in vx.parameters())
                    recorded_non_static = counters["inductor"]["cudagraph_recorded_non_static_inputs"]
                    self.assertGreater(recorded_non_static, 0)
                    self.assertLess(recorded_non_static, num_model_params)

                    # A second generate() call allocates a fresh StaticCache (new KV data_ptr()s);
                    # verify cudagraph_trees re-records cleanly with exact parity.
                    vx_out2: Any = vx.generate(
                        vx_ids,
                        attention_mask=vx_mask,
                        max_new_tokens=6,
                        cache_implementation="static",
                        do_sample=False,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                    self.assertTrue(torch.equal(vx_out2.sequences.cpu(), ref_seq))
                    for vx_score, ref_score in zip(vx_out2.scores, ref_scores, strict=True):
                        torch.testing.assert_close(vx_score.cpu(), ref_score.cpu(), atol=1e-4, rtol=1e-4)
                    self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            finally:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                server.stop(grace=1)
                servicer.close()

        def test_wrapped_cpu_scalar_precision_cuda_parity(self) -> None:
            servicer = _CudaDefineServicer()
            server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
            worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                scale = math.sqrt(2048)
                vals = [-105.0, -3.5, 0.25, 1.0, 7.0, 123.0]
                scalars: tuple[float | int, ...] = (scale, math.pi, 1.0 / 3.0, 2)
                with torch_vxpu.connect(f"127.0.0.1:{port}", device="cuda", timeout=120.0):
                    x_bf = torch.tensor([-105.0], dtype=torch.bfloat16, device="vxpu")
                    ref_bf = torch.tensor([-105.0], dtype=torch.bfloat16, device="cuda")
                    got_div = (x_bf / scale).cpu()
                    ref_div = (ref_bf / scale).cpu()
                    self.assertTrue(torch.equal(got_div, ref_div))
                    self.assertEqual(float(got_div.item()), -2.3125)

                    for dt in (torch.bfloat16, torch.float16):
                        t_ref = torch.tensor(vals, dtype=dt, device="cuda")
                        t_v = t_ref.cpu().to("vxpu")
                        pos_ref = torch.tensor([0.5, 1.5, 2.0, 7.0], dtype=dt, device="cuda")
                        pos_v = pos_ref.cpu().to("vxpu")
                        for s in scalars:
                            self.assertTrue(torch.equal((t_v / s).cpu(), (t_ref / s).cpu()))
                            self.assertTrue(torch.equal((s / t_v).cpu(), (s / t_ref).cpu()))
                            self.assertTrue(torch.equal((t_v * s).cpu(), (t_ref * s).cpu()))
                            self.assertTrue(torch.equal((t_v + s).cpu(), (t_ref + s).cpu()))
                            self.assertTrue(torch.equal((t_v - s).cpu(), (t_ref - s).cpu()))
                            self.assertTrue(torch.equal((s - t_v).cpu(), (s - t_ref).cpu()))
                            self.assertTrue(
                                torch.equal(t_v.clone().div_(s).cpu(), t_ref.clone().div_(s).cpu())
                            )
                            out_v = torch.zeros_like(t_v)
                            out_ref = torch.zeros_like(t_ref)
                            torch.div(t_v, s, out=out_v)
                            torch.div(t_ref, s, out=out_ref)
                            self.assertTrue(torch.equal(out_v.cpu(), out_ref.cpu()))
                        self.assertTrue(torch.equal((pos_v**2.5).cpu(), (pos_ref**2.5).cpu()))
            finally:
                server.stop(grace=1)
                servicer.close()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_IsolatedCudaSuite)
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
    if "--run-cuda-suite" in sys.argv:
        sys.exit(_run_cuda_in_subprocess())
    if "--benchmark" in sys.argv:
        sys.exit(_run_benchmarks())
    unittest.main()
