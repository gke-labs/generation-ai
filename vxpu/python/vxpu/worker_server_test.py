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

"""Unit tests for vxpu.worker_server codec and TensorWorker gRPC servicer."""

from __future__ import annotations

from collections.abc import Sequence
import gc
import struct
import sys
import threading
import time
import types
from typing import TYPE_CHECKING
import unittest
from unittest import mock

if TYPE_CHECKING:
    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    import torch
    from . import testutil, worker_pb2, worker_pb2_grpc, worker_server

try:
    import torch

    _has_torch = True
except ImportError:
    _has_torch = False

if _has_torch:
    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    from . import testutil, worker_pb2, worker_pb2_grpc, worker_server


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerCodec(unittest.TestCase):
    """Tests tensor byte serialization, operator resolution, and arg/result codecs."""

    def test_tensor_bytes_roundtrip_dtypes_and_edge_cases(self) -> None:
        cpu = torch.device("cpu")
        samples: list[torch.Tensor] = [
            torch.tensor([[1.5, -2.25], [3.0, 0.5]], dtype=torch.float32),
            torch.tensor([1.0, -0.5, 4.0], dtype=torch.float16),
            torch.tensor([1.5, -2.0, 3.25], dtype=torch.bfloat16),
            torch.tensor([-128, 0, 127], dtype=torch.int8),
            torch.tensor([0, 42, 255], dtype=torch.uint8),
            torch.tensor([-(2**40), 0, 2**40], dtype=torch.int64),
            torch.tensor([True, False, True], dtype=torch.bool),
            torch.tensor(7.5, dtype=torch.float32),
            torch.empty((0, 4), dtype=torch.float32),
            torch.arange(12, dtype=torch.float32).reshape(4, 3)[1:3],
        ]
        if hasattr(torch, "float8_e4m3fn"):
            samples.append(torch.tensor([1.0, -0.5, 2.0], dtype=torch.float8_e4m3fn))

        for orig in samples:
            raw = worker_server.tensor_to_bytes(orig)
            dtype_name = worker_server.dtype_to_name(orig.dtype)
            restored = worker_server.bytes_to_tensor(raw, list(orig.shape), dtype_name, cpu)
            self.assertEqual(list(restored.shape), list(orig.shape))
            self.assertEqual(restored.dtype, orig.dtype)
            self.assertEqual(worker_server.tensor_to_bytes(restored), raw)

    def test_bytes_to_tensor_validation(self) -> None:
        cpu = torch.device("cpu")
        with self.assertRaises(ValueError):
            worker_server.bytes_to_tensor(b"\x00\x00", [2, 2], "float32", cpu)
        with self.assertRaises(ValueError):
            worker_server.bytes_to_tensor(b"", [-1, 2], "float32", cpu)
        with self.assertRaises(ValueError):
            worker_server.bytes_to_tensor(b"", [0], "not_a_dtype", cpu)

    def test_resolve_aten_op(self) -> None:
        self.assertTrue(callable(worker_server.resolve_aten_op("aten.mm")))
        self.assertTrue(callable(worker_server.resolve_aten_op("aten.mm.default")))
        self.assertTrue(callable(worker_server.resolve_aten_op("aten.add.Tensor")))
        self.assertTrue(callable(worker_server.resolve_aten_op("aten._to_copy.default")))
        self.assertTrue(callable(worker_server.resolve_aten_op("aten.__lshift__.Scalar")))

        for bad in (
            "",
            "mm",
            "torch.mm",
            "os.system",
            "aten.__class__",
            "aten.mm.bad_overload",
            "aten.mm.overloads",
            "aten.mm.py_impl",
            "aten.mm.decompose",
            "aten.a.b.c",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                worker_server.resolve_aten_op(bad)

    def test_decode_arg_and_encode_result(self) -> None:
        session = worker_server._Session(session_id="s1", device=torch.device("cpu"))  # pyright: ignore[reportPrivateUsage]
        t = torch.tensor([1.0, 2.0], dtype=torch.float32)
        meta = session.store_tensor(t)

        self.assertIs(worker_server.decode_arg(worker_pb2.OpArg(tensor_handle=meta.handle), session), t)
        self.assertIs(worker_server.decode_arg(worker_pb2.OpArg(bool_val=True), session), True)
        self.assertEqual(worker_server.decode_arg(worker_pb2.OpArg(int_val=-7), session), -7)
        self.assertEqual(worker_server.decode_arg(worker_pb2.OpArg(float_val=1.25), session), 1.25)
        self.assertEqual(worker_server.decode_arg(worker_pb2.OpArg(string_val="abc"), session), "abc")
        self.assertIsNone(worker_server.decode_arg(worker_pb2.OpArg(none_val=True), session))
        self.assertEqual(worker_server.decode_arg(worker_pb2.OpArg(dtype_val="bfloat16"), session), torch.bfloat16)
        self.assertEqual(worker_server.decode_arg(worker_pb2.OpArg(device_val=""), session), torch.device("cpu"))
        self.assertEqual(
            worker_server.decode_arg(worker_pb2.OpArg(memory_format_val="contiguous_format"), session),
            torch.contiguous_format,
        )
        self.assertEqual(
            worker_server.decode_arg(worker_pb2.OpArg(layout_val="strided"), session),
            torch.strided,
        )

        seq = worker_pb2.OpArg(
            sequence_val=worker_pb2.OpArgList(
                items=[worker_pb2.OpArg(int_val=2), worker_pb2.OpArg(int_val=3)],
                is_tuple=True,
            )
        )
        self.assertEqual(worker_server.decode_arg(seq, session), (2, 3))

        with self.assertRaises(ValueError):
            worker_server.decode_arg(worker_pb2.OpArg(), session)
        with self.assertRaises(KeyError):
            worker_server.decode_arg(worker_pb2.OpArg(tensor_handle=999), session)

        # bool must encode as bool_val rather than int_val.
        res_bool = worker_server.encode_result(True, session)
        self.assertEqual(res_bool.WhichOneof("kind"), "bool_val")
        self.assertTrue(res_bool.bool_val)

        res_int = worker_server.encode_result(42, session)
        self.assertEqual(res_int.WhichOneof("kind"), "int_val")
        self.assertEqual(res_int.int_val, 42)

        res_none = worker_server.encode_result(None, session)
        self.assertEqual(res_none.WhichOneof("kind"), "none_val")

        res_tuple = worker_server.encode_result((torch.zeros(2), 3.5), session)
        self.assertEqual(res_tuple.WhichOneof("kind"), "sequence_val")
        self.assertTrue(res_tuple.sequence_val.is_tuple)
        self.assertEqual(len(res_tuple.sequence_val.items), 2)
        self.assertEqual(res_tuple.sequence_val.items[0].WhichOneof("kind"), "tensor")
        self.assertEqual(res_tuple.sequence_val.items[1].float_val, 3.5)


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerServicerGRPC(unittest.TestCase):
    """Tests TensorWorkerServicer over a loopback gRPC channel."""

    server: grpc.Server
    servicer: worker_server.TensorWorkerServicer
    channel: grpc.Channel
    stub: worker_pb2_grpc.TensorWorkerStub
    health_stub: health_pb2_grpc.HealthStub

    def setUp(self) -> None:
        self.server, self.servicer = worker_server.create_server(device="cpu", keep_alive_s=0)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.assertGreater(port, 0)
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.stub = worker_pb2_grpc.TensorWorkerStub(self.channel)
        self.health_stub = health_pb2_grpc.HealthStub(self.channel)  # pyright: ignore[reportUnknownMemberType]

    def tearDown(self) -> None:
        self.channel.close()
        self.server.stop(grace=1)
        self.servicer.close()

    def test_health_and_end_to_end_ops(self) -> None:
        check_fn = getattr(self.health_stub, "Check")
        health_resp: health_pb2.HealthCheckResponse = check_fn(health_pb2.HealthCheckRequest(service=""))
        self.assertEqual(health_resp.status, health_pb2.HealthCheckResponse.SERVING)

        sess = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"))
        self.assertTrue(sess.session_id)
        self.assertEqual(sess.device, "cpu")
        sid = sess.session_id

        a_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        w_vals = [1.0, 0.5, -1.0, 2.0, 0.5, -0.5]
        b_vals = [0.25, -0.25, 1.0, 2.0]
        put_a = self.stub.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=sid, shape=[2, 3], dtype="float32", data=struct.pack("<6f", *a_vals)
            )
        )
        put_w = self.stub.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=sid, shape=[3, 2], dtype="float32", data=struct.pack("<6f", *w_vals)
            )
        )
        put_b = self.stub.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=sid, shape=[2, 2], dtype="float32", data=struct.pack("<4f", *b_vals)
            )
        )

        mm_resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.mm.default",
                args=[
                    worker_pb2.OpArg(tensor_handle=put_a.tensor.handle),
                    worker_pb2.OpArg(tensor_handle=put_w.tensor.handle),
                ],
            )
        )
        self.assertEqual(mm_resp.result.WhichOneof("kind"), "tensor")
        mm_handle = mm_resp.result.tensor.handle
        self.assertEqual(list(mm_resp.result.tensor.shape), [2, 2])
        self.assertEqual(mm_resp.result.tensor.dtype, "float32")

        add_resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.add.Tensor",
                args=[
                    worker_pb2.OpArg(tensor_handle=mm_handle),
                    worker_pb2.OpArg(tensor_handle=put_b.tensor.handle),
                ],
                free_handles=[put_a.tensor.handle],
            )
        )
        out_handle = add_resp.result.tensor.handle
        got = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=out_handle))
        got_vals = list(struct.unpack("<4f", got.data))
        expected_t = (
            torch.tensor(a_vals).reshape(2, 3) @ torch.tensor(w_vals).reshape(3, 2)
            + torch.tensor(b_vals).reshape(2, 2)
        ).reshape(-1)
        for i, actual in enumerate(got_vals):
            self.assertAlmostEqual(actual, float(expected_t[i].item()), places=5)

        with self.assertRaises(grpc.RpcError) as ctx:
            self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=put_a.tensor.handle))
        self.assertEqual(ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

        max_resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.max.dim",
                args=[worker_pb2.OpArg(tensor_handle=out_handle), worker_pb2.OpArg(int_val=1)],
            )
        )
        self.assertEqual(max_resp.result.WhichOneof("kind"), "sequence_val")
        self.assertTrue(max_resp.result.sequence_val.is_tuple)
        self.assertEqual(len(max_resp.result.sequence_val.items), 2)
        self.assertEqual(max_resp.result.sequence_val.items[1].tensor.dtype, "int64")

        eq_resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.equal.default",
                args=[
                    worker_pb2.OpArg(tensor_handle=out_handle),
                    worker_pb2.OpArg(tensor_handle=out_handle),
                ],
            )
        )
        self.assertTrue(eq_resp.result.bool_val)

        cast_resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten._to_copy.default",
                args=[worker_pb2.OpArg(tensor_handle=out_handle)],
                kwargs=[
                    worker_pb2.NamedOpArg(name="dtype", value=worker_pb2.OpArg(dtype_val="int8")),
                ],
            )
        )
        self.assertEqual(cast_resp.result.tensor.dtype, "int8")

        free_resp = self.stub.FreeTensors(
            worker_pb2.FreeTensorsRequest(
                session_id=sid,
                handles=[mm_handle, put_b.tensor.handle, 99999],
            )
        )
        self.assertEqual(free_resp.freed_count, 2)

        close_resp = self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        self.assertGreater(close_resp.freed_tensors, 0)
        close_again = self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        self.assertEqual(close_again.freed_tensors, 0)

        with self.assertRaises(grpc.RpcError) as ctx_closed:
            self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=out_handle))
        self.assertEqual(ctx_closed.exception.code(), grpc.StatusCode.NOT_FOUND)

    def test_idle_session_reaper(self) -> None:
        srv, svc = worker_server.create_server(device="cpu", keep_alive_s=1)
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(ch)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            # Wait past keep_alive_s + reaper poll interval without touching the session.
            time.sleep(2.0)
            with self.assertRaises(grpc.RpcError) as err_ctx:
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid))
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)
        finally:
            ch.close()
            srv.stop(grace=1)
            svc.close()

    def test_run_op_index_error_returns_invalid_argument(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        put = self.stub.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=sid,
                shape=[2, 2],
                dtype="float32",
                data=struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            )
        )
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=sid,
                    op="aten.max.dim",
                    args=[
                        worker_pb2.OpArg(tensor_handle=put.tensor.handle),
                        worker_pb2.OpArg(int_val=5),
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

    def test_reaper_skips_session_with_active_rpc(self) -> None:
        srv, svc = worker_server.create_server(device="cpu", keep_alive_s=1)
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(ch)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            session = svc._sessions[sid]  # pyright: ignore[reportPrivateUsage]

            put_result: list[int] = []
            put_errors: list[BaseException] = []

            def run_put() -> None:
                try:
                    resp = stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=sid,
                            shape=[1],
                            dtype="float32",
                            data=struct.pack("<f", 3.0),
                        )
                    )
                    put_result.append(resp.tensor.handle)
                except BaseException as exc:  # noqa: BLE001
                    put_errors.append(exc)

            # Hold session.lock across keep_alive_s while PutTensor is in flight (active_rpcs > 0).
            with session.lock:
                t = threading.Thread(target=run_put)
                t.start()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    with svc._lock:  # pyright: ignore[reportPrivateUsage]
                        if session.active_rpcs > 0:
                            break
                    time.sleep(0.02)
                self.assertGreater(session.active_rpcs, 0)
                time.sleep(1.6)
            t.join(timeout=5.0)
            self.assertEqual(put_errors, [])
            self.assertEqual(len(put_result), 1)

            # The session must remain alive and still hold the uploaded tensor.
            got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=put_result[0]))
            self.assertEqual(struct.unpack("<f", got.data), (3.0,))
        finally:
            ch.close()
            srv.stop(grace=1)
            svc.close()

    def test_close_session_aborts_blocked_put_with_not_found(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        put_codes: list[grpc.StatusCode] = []

        def run_put() -> None:
            try:
                self.stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=[1],
                        dtype="float32",
                        data=struct.pack("<f", 1.0),
                    )
                )
            except grpc.RpcError as err:
                put_codes.append(err.code())

        with session.lock:
            t_put = threading.Thread(target=run_put)
            t_put.start()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with self.servicer._lock:  # pyright: ignore[reportPrivateUsage]
                    if session.active_rpcs > 0:
                        break
                time.sleep(0.02)
            self.assertGreater(session.active_rpcs, 0)

            # Remove and mark closed while holding session.lock to simulate CloseSession winning the lock.
            with self.servicer._lock:  # pyright: ignore[reportPrivateUsage]
                self.servicer._sessions.pop(sid, None)  # pyright: ignore[reportPrivateUsage]
            session.closed = True
            session.tensors.clear()

        t_put.join(timeout=5.0)
        self.assertEqual(put_codes, [grpc.StatusCode.NOT_FOUND])
        self.assertEqual(len(session.tensors), 0)


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerServicerXLA(unittest.TestCase):
    """Verifies optional torch_xla device selection, fallback, and step barriers."""

    def _make_xla_stub(self, sync_calls: list[bool]) -> types.ModuleType:
        mod = types.ModuleType("torch_xla")

        def _device(index: int | None = None) -> torch.device:
            idx = 0 if index is None else index
            if idx >= 4:
                raise ValueError(f"device index {idx} exceeds 4 chips")
            return torch.device("xla", idx)

        def _sync(wait: bool = False) -> None:
            sync_calls.append(wait)

        setattr(mod, "device", _device)
        setattr(mod, "sync", _sync)
        return mod

    def test_xla_unavailable_errors_and_default_fallback(self) -> None:
        with mock.patch.dict(sys.modules, {"torch_xla": None}):
            for dev in ("xla", "tpu", "xla:0", "tpu:0"):
                with self.assertRaisesRegex(RuntimeError, "torch_xla"):
                    worker_server.resolve_device(dev)
            with self.assertRaises(ValueError):
                worker_server.resolve_device("tpu:-1")
            with self.assertRaises(ValueError):
                worker_server.resolve_device("xla:abc")

            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
                try:
                    self.assertEqual(servicer.default_device, torch.device("cpu"))
                finally:
                    servicer.close()

            server, servicer = worker_server.create_server(max_workers=2, device="cpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                for dev in ("tpu", "xla:0"):
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub.CreateSession(worker_pb2.CreateSessionRequest(device=dev))
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                    self.assertIn("torch_xla", ctx.exception.details() or "")
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

        # When torch_xla is installed but TPU init fails, default device falls back to CPU
        # while an explicit TPU request reports an unavailable error.
        failing_mod = types.ModuleType("torch_xla")

        def _fail_device(index: int | None = None) -> torch.device:
            del index
            raise RuntimeError("no TPU chips attached")

        setattr(failing_mod, "device", _fail_device)
        with (
            mock.patch.dict(sys.modules, {"torch_xla": failing_mod}),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
            try:
                self.assertEqual(servicer.default_device, torch.device("cpu"))
            finally:
                servicer.close()
            with self.assertRaisesRegex(RuntimeError, "XLA/TPU device unavailable"):
                worker_server.resolve_device("tpu")

    def test_xla_device_selection(self) -> None:
        sync_calls: list[bool] = []
        stub_mod = self._make_xla_stub(sync_calls)
        with (
            mock.patch.dict(sys.modules, {"torch_xla": stub_mod}),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            self.assertEqual(worker_server.resolve_device("xla"), torch.device("xla", 0))
            self.assertEqual(worker_server.resolve_device("tpu"), torch.device("xla", 0))
            self.assertEqual(worker_server.resolve_device("xla:2"), torch.device("xla", 2))
            self.assertEqual(worker_server.resolve_device("tpu:3"), torch.device("xla", 3))
            with self.assertRaises(ValueError):
                worker_server.resolve_device("tpu:4")

            servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
            try:
                self.assertEqual(servicer.default_device, torch.device("xla", 0))
            finally:
                servicer.close()

    def test_xla_session_step_barriers_over_grpc(self) -> None:
        sync_calls: list[bool] = []
        stub_mod = self._make_xla_stub(sync_calls)
        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _cpu_backed_bytes_to_tensor(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            target = torch.device("cpu") if device.type == "xla" else device
            return orig_bytes_to_tensor(data, shape, dtype_name, target)

        with (
            mock.patch.dict(sys.modules, {"torch_xla": stub_mod}),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_backed_bytes_to_tensor),
        ):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            self.assertEqual(servicer.default_device, torch.device("xla", 0))
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sess = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu"))
                self.assertEqual(sess.device, "xla:0")
                sid = sess.session_id

                a_bytes = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
                b_bytes = struct.pack("<4f", 5.0, 6.0, 7.0, 8.0)
                h_a = stub.PutTensor(
                    worker_pb2.PutTensorRequest(session_id=sid, shape=[2, 2], dtype="float32", data=a_bytes)
                ).tensor.handle
                h_b = stub.PutTensor(
                    worker_pb2.PutTensorRequest(session_id=sid, shape=[2, 2], dtype="float32", data=b_bytes)
                ).tensor.handle
                self.assertEqual(sync_calls, [])

                # RunOp builds the lazy XLA graph without triggering per-op barriers.
                mm = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.mm.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_a),
                            worker_pb2.OpArg(tensor_handle=h_b),
                        ],
                    )
                )
                self.assertEqual(sync_calls, [])

                # Explicit Sync triggers a blocking XLA step barrier.
                stub.Sync(worker_pb2.SyncRequest(session_id=sid))
                self.assertEqual(sync_calls, [True])

                # GetTensor triggers a blocking XLA step barrier before copying bytes to host.
                got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=mm.result.tensor.handle))
                self.assertEqual(sync_calls, [True, True])
                vals = list(struct.unpack("<4f", got.data))
                self.assertEqual(vals, [19.0, 22.0, 43.0, 50.0])

                # CloseSession flushes freed XLA buffers via a non-blocking step barrier.
                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 3)
                self.assertEqual(sync_calls, [True, True, False])

                with self.assertRaises(grpc.RpcError) as closed_ctx:
                    stub.Sync(worker_pb2.SyncRequest(session_id=sid))
                self.assertEqual(closed_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

                with self.assertRaises(grpc.RpcError) as empty_ctx:
                    stub.Sync(worker_pb2.SyncRequest(session_id=""))
                self.assertEqual(empty_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


if _has_torch:

    @testutil.requires_cuda
    class TestWorkerServicerCUDA(unittest.TestCase):
        """Verifies CUDA tensor execution and GPU memory cleanup on TensorWorker."""

        def test_cuda_ops_and_memory_cleanup(self) -> None:
            server, servicer = worker_server.create_server(max_workers=1, device="cuda", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                gc.collect()
                torch.cuda.empty_cache()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sess = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda"))
                self.assertTrue(sess.device.startswith("cuda:"))
                sid = sess.session_id

                a = torch.randn((512, 512), dtype=torch.float32)
                b = torch.randn((512, 512), dtype=torch.float32)
                tensor_bytes = a.numel() * a.element_size()

                alloc_before_put = torch.cuda.memory_allocated()
                h_a = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=list(a.shape),
                        dtype="float32",
                        data=worker_server.tensor_to_bytes(a),
                    )
                ).tensor.handle
                h_b = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=list(b.shape),
                        dtype="float32",
                        data=worker_server.tensor_to_bytes(b),
                    )
                ).tensor.handle

                self.assertEqual(torch.cuda.memory_allocated() - alloc_before_put, 2 * tensor_bytes)

                mm = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.mm.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_a),
                            worker_pb2.OpArg(tensor_handle=h_b),
                        ],
                    )
                )
                h_c = mm.result.tensor.handle
                got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_c))
                out = worker_server.bytes_to_tensor(
                    got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                )
                torch.testing.assert_close(out, a @ b, rtol=1e-3, atol=1e-3)

                # FreeTensors drops one tensor directly without gc.collect(), so the delta is exact.
                alloc_before_free = torch.cuda.memory_allocated()
                free_resp = stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_a])
                )
                self.assertEqual(free_resp.freed_count, 1)
                self.assertEqual(alloc_before_free - torch.cuda.memory_allocated(), tensor_bytes)

                # CloseSession frees the remaining two tensors and runs gc.collect(); collect any
                # unreachable tensors first and assert at least both remaining tensors are reclaimed.
                gc.collect()
                alloc_before_close = torch.cuda.memory_allocated()
                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 2)
                self.assertGreaterEqual(alloc_before_close - torch.cuda.memory_allocated(), 2 * tensor_bytes)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


if __name__ == "__main__":
    unittest.main()
