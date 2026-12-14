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

from collections.abc import Callable, Sequence
import gc
import hashlib
import json
import os
import struct
import sys
import tempfile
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

    def test_resolve_op_aten_and_vxpu(self) -> None:
        self.assertTrue(callable(worker_server.resolve_op("aten.mm.default")))
        self.assertTrue(callable(worker_server.resolve_op("vxpu.fused_add_rmsnorm")))
        self.assertTrue(callable(worker_server.resolve_op("vxpu.fused_add_rmsnorm.default")))
        self.assertTrue(callable(worker_server.resolve_op("vxpu.allreduce.default")))

        for bad in (
            "",
            "torch.mm",
            "vxpu.nonexistent_op",
            "vxpu.fused_add_rmsnorm.bad_overload",
            "vxpu.__class__",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                worker_server.resolve_op(bad)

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
        with self.assertRaises(ValueError):
            worker_server.decode_arg(worker_pb2.OpArg(value_slot=0), session)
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

    def _put_tensor(self, sid: str, tensor: torch.Tensor) -> worker_pb2.TensorMeta:
        resp = self.stub.PutTensor(
            worker_pb2.PutTensorRequest(
                session_id=sid,
                shape=list(tensor.shape),
                dtype=worker_server.dtype_to_name(tensor.dtype),
                data=worker_server.tensor_to_bytes(tensor),
            )
        )
        return resp.tensor

    def _get_tensor(self, sid: str, handle: int) -> torch.Tensor:
        got = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
        return worker_server.bytes_to_tensor(
            got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
        )

    def test_op_graph_function_parity_reuse_and_intermediate_cleanup(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        # 4-op graph: inputs 0=A, 1=W -> 2=mm(0, 1) [reused], 3=mul(2, 0.5),
        # 4=add(3, 2), 5=_to_copy(4, dtype=float16); outputs=[4, 5].
        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def th(handle: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(tensor_handle=handle)

        dtype_kwarg = [
            worker_pb2.NamedOpArg(name="dtype", value=worker_pb2.OpArg(dtype_val="float16"))
        ]
        def_resp = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="scaled_mm_cast",
                num_inputs=2,
                ops=[
                    worker_pb2.FunctionOp(op="aten.mm.default", args=[slot(0), slot(1)]),
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar", args=[slot(2), worker_pb2.OpArg(float_val=0.5)]
                    ),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[slot(3), slot(2)]),
                    worker_pb2.FunctionOp(
                        op="aten._to_copy.default", args=[slot(4)], kwargs=dtype_kwarg
                    ),
                ],
                output_slots=[4, 5],
            )
        )
        self.assertGreater(def_resp.handle, 0)
        self.assertEqual(
            (def_resp.name, def_resp.num_inputs, def_resp.num_outputs),
            ("scaled_mm_cast", 2, 2),
        )

        def run_op(
            op: str,
            args: list[worker_pb2.OpArg],
            kwargs: list[worker_pb2.NamedOpArg] | None = None,
        ) -> int:
            return self.stub.RunOp(
                worker_pb2.RunOpRequest(session_id=sid, op=op, args=args, kwargs=kwargs or [])
            ).result.tensor.handle

        gen = torch.Generator().manual_seed(7)
        for call_idx in range(2):
            a = torch.randn((3, 4), generator=gen, dtype=torch.float32)
            w = torch.randn((4, 2), generator=gen, dtype=torch.float32)
            h_a = self._put_tensor(sid, a).handle
            h_w = self._put_tensor(sid, w).handle

            r_mm = run_op("aten.mm.default", [th(h_a), th(h_w)])
            r_scaled = run_op("aten.mul.Scalar", [th(r_mm), worker_pb2.OpArg(float_val=0.5)])
            r_sum = run_op("aten.add.Tensor", [th(r_scaled), th(r_mm)])
            r_cast = run_op("aten._to_copy.default", [th(r_sum)], dtype_kwarg)
            refs = [self._get_tensor(sid, r_sum), self._get_tensor(sid, r_cast)]
            self.stub.FreeTensors(
                worker_pb2.FreeTensorsRequest(session_id=sid, handles=[r_mm, r_scaled, r_sum, r_cast])
            )

            tensors_before = len(session.tensors)
            call_resp = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=def_resp.handle, input_handles=[h_a, h_w]
                )
            )
            self.assertEqual(len(call_resp.outputs), 2)
            # Only the 2 declared outputs enter session.tensors; intermediates do not leak.
            self.assertEqual(len(session.tensors), tensors_before + 2)
            for out_idx, (out_meta, ref) in enumerate(zip(call_resp.outputs, refs, strict=True)):
                self.assertTrue(
                    torch.equal(self._get_tensor(sid, out_meta.handle), ref),
                    msg=f"call {call_idx} output {out_idx} mismatch",
                )

            self.stub.FreeTensors(
                worker_pb2.FreeTensorsRequest(
                    session_id=sid, handles=[h_a, h_w] + [o.handle for o in call_resp.outputs]
                )
            )

        self.assertEqual(len(session.tensors), 0)

        free_fn = self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[def_resp.handle, 99999])
        )
        self.assertEqual(free_fn.freed_count, 1)
        with self.assertRaises(grpc.RpcError) as after_free:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=def_resp.handle)
            )
        self.assertEqual(after_free.exception.code(), grpc.StatusCode.NOT_FOUND)

    def test_op_graph_function_unpack_sequences_vxpu_ops_and_close_cleanup(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        # Test vxpu.fused_add_rmsnorm (unpack_outputs=2) followed by aten.cat over a
        # sequence_val containing value_slot references, plus aten.max.dim with an unused
        # unpacked slot (indices) to verify unused slots clean up cleanly.
        # inputs: 0=x, 1=residual, 2=weight
        # op 0: vxpu.fused_add_rmsnorm.default(0, 1, 2, eps=1e-5) -> slots 3 (normed), 4 (hidden)
        # op 1: aten.cat.default([3, 4], 0) -> slot 5
        # op 2: aten.max.dim(5, 1) -> slots 6 (values), 7 (indices, unused)
        def_resp = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="vxpu_norm_cat_max",
                num_inputs=3,
                ops=[
                    worker_pb2.FunctionOp(
                        op="vxpu.fused_add_rmsnorm.default",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(value_slot=1),
                            worker_pb2.OpArg(value_slot=2),
                        ],
                        kwargs=[
                            worker_pb2.NamedOpArg(name="eps", value=worker_pb2.OpArg(float_val=1e-5))
                        ],
                        unpack_outputs=2,
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.cat.default",
                        args=[
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[
                                        worker_pb2.OpArg(value_slot=3),
                                        worker_pb2.OpArg(value_slot=4),
                                    ],
                                    is_tuple=False,
                                )
                            ),
                            worker_pb2.OpArg(int_val=0),
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.max.dim",
                        args=[worker_pb2.OpArg(value_slot=5), worker_pb2.OpArg(int_val=1)],
                        unpack_outputs=2,
                    ),
                ],
                output_slots=[6, 3],
            )
        )

        x = torch.tensor([[1.0, -2.0, 3.0, 4.0], [0.5, 1.5, -0.5, 2.5]], dtype=torch.float32)
        res = torch.tensor([[0.25, 0.5, -1.0, 0.0], [1.0, -0.5, 2.0, -1.0]], dtype=torch.float32)
        w = torch.tensor([1.0, 0.5, 2.0, 1.5], dtype=torch.float32)
        h_x = self._put_tensor(sid, x).handle
        h_res = self._put_tensor(sid, res).handle
        h_w = self._put_tensor(sid, w).handle
        h_stale = self._put_tensor(sid, torch.zeros((1,))).handle

        # Call with piggybacked free_handles=[h_stale].
        call_resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=def_resp.handle,
                input_handles=[h_x, h_res, h_w],
                free_handles=[h_stale],
            )
        )
        self.assertEqual(len(call_resp.outputs), 2)
        # 3 inputs + 2 outputs; h_stale was freed and no intermediates entered session.tensors.
        self.assertEqual(len(session.tensors), 5)
        self.assertNotIn(h_stale, session.tensors)

        ref_normed, ref_hidden = torch.ops.vxpu.fused_add_rmsnorm.default(x, res, w, eps=1e-5)
        ref_max = torch.cat([ref_normed, ref_hidden], dim=0).max(dim=1).values
        self.assertTrue(torch.equal(self._get_tensor(sid, call_resp.outputs[0].handle), ref_max))
        self.assertTrue(torch.equal(self._get_tensor(sid, call_resp.outputs[1].handle), ref_normed))

        # Define a second function (identity) and verify CloseSession frees both functions and all tensors.
        self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="identity",
                num_inputs=1,
                ops=[],
                output_slots=[0],
            )
        )
        close_resp = self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        self.assertEqual(close_resp.freed_tensors, 5)
        self.assertEqual(close_resp.freed_functions, 2)
        self.assertEqual(len(session.functions), 0)
        self.assertEqual(len(session.tensors), 0)

    def test_op_graph_function_errors_preserve_session_state(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        h_a = self._put_tensor(sid, torch.ones((2, 3), dtype=torch.float32)).handle
        h_bad_shape = self._put_tensor(sid, torch.ones((5, 2), dtype=torch.float32)).handle

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def define(
            num_inputs: int, ops: list[worker_pb2.FunctionOp], output_slots: list[int]
        ) -> int:
            return self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid, num_inputs=num_inputs, ops=ops, output_slots=output_slots
                )
            ).handle

        bad_defs: list[tuple[str, list[worker_pb2.FunctionOp], list[int]]] = [
            ("empty op", [worker_pb2.FunctionOp(op="")], [1]),
            ("disallowed namespace", [worker_pb2.FunctionOp(op="torch.mm", args=[slot(0)])], [1]),
            (
                "tensor_handle arg",
                [worker_pb2.FunctionOp(op="aten.abs.default", args=[worker_pb2.OpArg(tensor_handle=h_a)])],
                [1],
            ),
            ("forward slot ref", [worker_pb2.FunctionOp(op="aten.abs.default", args=[slot(1)])], [1]),
            ("out-of-range output", [worker_pb2.FunctionOp(op="aten.abs.default", args=[slot(0)])], [2]),
            (
                "duplicate kwarg",
                [
                    worker_pb2.FunctionOp(
                        op="aten._to_copy.default",
                        args=[slot(0)],
                        kwargs=[
                            worker_pb2.NamedOpArg(name="dtype", value=worker_pb2.OpArg(dtype_val="float32")),
                            worker_pb2.NamedOpArg(name="dtype", value=worker_pb2.OpArg(dtype_val="float16")),
                        ],
                    )
                ],
                [1],
            ),
        ]
        for case, ops, output_slots in bad_defs:
            with self.assertRaises(grpc.RpcError, msg=case) as ctx:
                define(1, ops, output_slots)
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT, msg=case)
        self.assertEqual(len(session.functions), 0)
        self.assertEqual(session.next_function_handle, 1)

        mm_fn = define(
            2,
            [
                worker_pb2.FunctionOp(op="aten.abs.default", args=[slot(0)]),
                worker_pb2.FunctionOp(op="aten.mm.default", args=[slot(2), slot(1)]),
            ],
            [3],
        )
        bad_unpack_fn = define(
            1, [worker_pb2.FunctionOp(op="aten.abs.default", args=[slot(0)], unpack_outputs=2)], [1]
        )
        non_tensor_out_fn = define(
            2, [worker_pb2.FunctionOp(op="aten.equal.default", args=[slot(0), slot(1)])], [2]
        )

        tensors_before = set(session.tensors.keys())
        next_handle_before = session.next_handle

        def call_fn(handle: int, inputs: list[int]) -> object:
            return self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=handle, input_handles=inputs, free_handles=[h_a]
                )
            )

        error_cases: list[tuple[str, Callable[[], object], grpc.StatusCode]] = [
            ("unknown function", lambda: call_fn(9999, [h_a]), grpc.StatusCode.NOT_FOUND),
            ("wrong input count", lambda: call_fn(mm_fn, [h_a]), grpc.StatusCode.INVALID_ARGUMENT),
            ("unknown input tensor", lambda: call_fn(mm_fn, [h_a, 9999]), grpc.StatusCode.NOT_FOUND),
            ("runtime shape error", lambda: call_fn(mm_fn, [h_a, h_bad_shape]), grpc.StatusCode.INTERNAL),
            ("unpack mismatch", lambda: call_fn(bad_unpack_fn, [h_a]), grpc.StatusCode.INVALID_ARGUMENT),
            ("non-tensor output", lambda: call_fn(non_tensor_out_fn, [h_a, h_a]), grpc.StatusCode.INVALID_ARGUMENT),
            (
                "RunOp rejects value_slot",
                lambda: self.stub.RunOp(
                    worker_pb2.RunOpRequest(session_id=sid, op="aten.abs.default", args=[slot(0)])
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            ),
        ]
        for case, call, expected_code in error_cases:
            with self.assertRaises(grpc.RpcError, msg=case) as ctx:
                call()
            self.assertEqual(ctx.exception.code(), expected_code, msg=case)

        self.assertEqual(set(session.tensors.keys()), tensors_before)
        self.assertEqual(session.next_handle, next_handle_before)


def _write_safetensors_blob(blob_dir: str, tensors: dict[str, torch.Tensor]) -> str:
    dtype_tags: dict[torch.dtype, str] = {
        torch.float32: "F32",
        torch.bfloat16: "BF16",
        torch.int8: "I8",
    }
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        raw = worker_server.tensor_to_bytes(tensor)
        header[name] = {
            "dtype": dtype_tags[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    sha = hashlib.sha256(payload).hexdigest()
    with open(os.path.join(blob_dir, sha), "wb") as f:
        f.write(payload)
    return sha


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerLoadModelWeights(unittest.TestCase):
    """Tests loading staged safetensors shards into read-only TensorWorker handles."""

    def test_load_weights_ops_readonly_sharing_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as blob_dir:
            w = torch.tensor([[1.0, 2.0, -1.0], [0.5, -1.5, 3.0]], dtype=torch.float32)
            b = torch.tensor([0.25, -0.5], dtype=torch.bfloat16)
            q = torch.tensor([-4, 7], dtype=torch.int8)
            empty = torch.empty((0, 2), dtype=torch.float32)
            sha1 = _write_safetensors_blob(blob_dir, {"layer.weight": w, "layer.empty": empty})
            sha2 = _write_safetensors_blob(blob_dir, {"layer.bias": b, "layer.q": q})
            shards = [
                worker_pb2.WeightShard(sha256=sha1, filename="shard-1.safetensors"),
                worker_pb2.WeightShard(sha256=sha2, filename="shard-2.safetensors"),
            ]

            server, servicer = worker_server.create_server(
                max_workers=2, device="cpu", keep_alive_s=0, blob_dir=blob_dir
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid1 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                sid2 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                # Selective load returns only requested tensors sorted by name.
                sel = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(
                        session_id=sid1,
                        names=["layer.bias", "layer.weight"],
                        shards=shards,
                    )
                )
                self.assertEqual([item.name for item in sel.weights], ["layer.bias", "layer.weight"])
                by_name = {item.name: item.tensor for item in sel.weights}
                self.assertTrue(by_name["layer.weight"].read_only)
                self.assertEqual(list(by_name["layer.weight"].shape), [2, 3])
                self.assertEqual(by_name["layer.weight"].dtype, "float32")
                self.assertEqual(by_name["layer.bias"].dtype, "bfloat16")

                # Full load in session 2 shares immutable tensors with session 1.
                full = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(session_id=sid2, shards=shards)
                )
                self.assertEqual(
                    [item.name for item in full.weights],
                    ["layer.bias", "layer.empty", "layer.q", "layer.weight"],
                )
                h_w1 = by_name["layer.weight"].handle
                h_b1 = by_name["layer.bias"].handle
                full_map = {item.name: item.tensor for item in full.weights}
                self.assertIs(
                    servicer._sessions[sid1].tensors[h_w1],  # pyright: ignore[reportPrivateUsage]
                    servicer._sessions[sid2].tensors[full_map["layer.weight"].handle],  # pyright: ignore[reportPrivateUsage]
                )

                # RunOp and DefineFunction/CallFunction work seamlessly against loaded weights.
                x = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float32)
                h_x = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid1,
                        shape=list(x.shape),
                        dtype="float32",
                        data=worker_server.tensor_to_bytes(x),
                    )
                ).tensor.handle
                wt_view = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid1,
                        op="aten.t.default",
                        args=[worker_pb2.OpArg(tensor_handle=h_w1)],
                    )
                ).result.tensor
                self.assertTrue(wt_view.read_only)

                fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid1,
                        name="linear_bf16_bias",
                        num_inputs=3,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.t.default", args=[worker_pb2.OpArg(value_slot=1)]
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.mm.default",
                                args=[
                                    worker_pb2.OpArg(value_slot=0),
                                    worker_pb2.OpArg(value_slot=3),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten._to_copy.default",
                                args=[worker_pb2.OpArg(value_slot=2)],
                                kwargs=[
                                    worker_pb2.NamedOpArg(
                                        name="dtype", value=worker_pb2.OpArg(dtype_val="float32")
                                    )
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.add.Tensor",
                                args=[
                                    worker_pb2.OpArg(value_slot=4),
                                    worker_pb2.OpArg(value_slot=5),
                                ],
                            ),
                        ],
                        output_slots=[6],
                    )
                )
                call_out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid1, handle=fn.handle, input_handles=[h_x, h_w1, h_b1]
                    )
                ).outputs[0]
                self.assertFalse(call_out.read_only)
                got = stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=sid1, handle=call_out.handle)
                )
                out_t = worker_server.bytes_to_tensor(
                    got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                )
                torch.testing.assert_close(out_t, x @ w.t() + b.to(torch.float32))

                # Read-only protection blocks direct and view-based mutations in RunOp and CallFunction.
                mut_fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid1,
                        num_inputs=1,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.t.default", args=[worker_pb2.OpArg(value_slot=0)]
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.zero_.default", args=[worker_pb2.OpArg(value_slot=1)]
                            ),
                        ],
                        output_slots=[2],
                    )
                )
                for label, call in [
                    (
                        "RunOp in-place on weight",
                        lambda: stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=sid1,
                                op="aten.zero_.default",
                                args=[worker_pb2.OpArg(tensor_handle=h_w1)],
                            )
                        ),
                    ),
                    (
                        "RunOp in-place on view",
                        lambda: stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=sid1,
                                op="aten.zero_.default",
                                args=[worker_pb2.OpArg(tensor_handle=wt_view.handle)],
                            )
                        ),
                    ),
                    (
                        "CallFunction in-place via view",
                        lambda: stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid1, handle=mut_fn.handle, input_handles=[h_w1]
                            )
                        ),
                    ),
                ]:
                    with self.assertRaises(grpc.RpcError, msg=label) as ctx:
                        call()
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION, msg=label)

                # Cloning a read-only weight yields a writable handle.
                cloned = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid1,
                        op="aten.clone.default",
                        args=[worker_pb2.OpArg(tensor_handle=h_w1)],
                    )
                ).result.tensor
                self.assertFalse(cloned.read_only)
                stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid1,
                        op="aten.zero_.default",
                        args=[worker_pb2.OpArg(tensor_handle=cloned.handle)],
                    )
                )

                # Original weight values remain untouched after failed mutations and clone mutation.
                got_w = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid1, handle=h_w1))
                self.assertTrue(got_w.tensor.read_only)
                torch.testing.assert_close(
                    worker_server.bytes_to_tensor(
                        got_w.data, list(got_w.tensor.shape), got_w.tensor.dtype, torch.device("cpu")
                    ),
                    w,
                )

                # FreeTensors and CloseSession release weight handles cleanly.
                self.assertEqual(
                    stub.FreeTensors(
                        worker_pb2.FreeTensorsRequest(session_id=sid1, handles=[h_w1, wt_view.handle])
                    ).freed_count,
                    2,
                )
                self.assertEqual(
                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid2)).freed_tensors,
                    4,
                )
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_load_weights_errors(self) -> None:
        with tempfile.TemporaryDirectory() as blob_dir:
            sha1 = _write_safetensors_blob(blob_dir, {"dup": torch.zeros(2, dtype=torch.float32)})
            sha2 = _write_safetensors_blob(blob_dir, {"dup": torch.ones(2, dtype=torch.float32)})
            missing_sha = "0" * 64

            # Server without --blob-dir rejects LoadModelWeights with FAILED_PRECONDITION.
            no_dir_srv, no_dir_servicer = worker_server.create_server(max_workers=1, device="cpu", keep_alive_s=0)
            no_dir_port = no_dir_srv.add_insecure_port("127.0.0.1:0")
            no_dir_srv.start()
            no_dir_ch = grpc.insecure_channel(f"127.0.0.1:{no_dir_port}")
            try:
                no_dir_stub = worker_pb2_grpc.TensorWorkerStub(no_dir_ch)
                sid0 = no_dir_stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                with self.assertRaises(grpc.RpcError) as ctx:
                    no_dir_stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid0, shards=[worker_pb2.WeightShard(sha256=sha1)]
                        )
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
            finally:
                no_dir_ch.close()
                no_dir_srv.stop(grace=1)
                no_dir_servicer.close()

            server, servicer = worker_server.create_server(
                max_workers=1, device="cpu", keep_alive_s=0, blob_dir=blob_dir
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                cases: list[tuple[str, worker_pb2.LoadModelWeightsRequest, grpc.StatusCode]] = [
                    ("empty shards", worker_pb2.LoadModelWeightsRequest(session_id=sid), grpc.StatusCode.INVALID_ARGUMENT),
                    (
                        "invalid sha256",
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid, shards=[worker_pb2.WeightShard(sha256="../escape")]
                        ),
                        grpc.StatusCode.INVALID_ARGUMENT,
                    ),
                    (
                        "missing blob file",
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid, shards=[worker_pb2.WeightShard(sha256=missing_sha)]
                        ),
                        grpc.StatusCode.NOT_FOUND,
                    ),
                    (
                        "missing requested name",
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid,
                            names=["absent"],
                            shards=[worker_pb2.WeightShard(sha256=sha1)],
                        ),
                        grpc.StatusCode.NOT_FOUND,
                    ),
                    (
                        "duplicate tensor across shards",
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid,
                            shards=[
                                worker_pb2.WeightShard(sha256=sha1),
                                worker_pb2.WeightShard(sha256=sha2),
                            ],
                        ),
                        grpc.StatusCode.INVALID_ARGUMENT,
                    ),
                ]
                for label, req, want_code in cases:
                    with self.assertRaises(grpc.RpcError, msg=label) as ctx:
                        stub.LoadModelWeights(req)
                    self.assertEqual(ctx.exception.code(), want_code, msg=label)
                # Failed loads leave no partial handles in the session.
                self.assertEqual(
                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid)).freed_tensors,
                    0,
                )
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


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

        def test_cuda_function_releases_intermediates(self) -> None:
            server, servicer = worker_server.create_server(max_workers=1, device="cuda", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                gc.collect()
                torch.cuda.empty_cache()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda")).session_id

                a = torch.randn((512, 512), dtype=torch.float32)
                b = torch.randn((512, 512), dtype=torch.float32)
                tensor_bytes = a.numel() * a.element_size()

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

                # 3-op chain: (A @ B + A) * 2.0 produces 2 intermediates and 1 output.
                fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="cuda_chain",
                        num_inputs=2,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.mm.default",
                                args=[
                                    worker_pb2.OpArg(value_slot=0),
                                    worker_pb2.OpArg(value_slot=1),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.add.Tensor",
                                args=[
                                    worker_pb2.OpArg(value_slot=2),
                                    worker_pb2.OpArg(value_slot=0),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.mul.Scalar",
                                args=[
                                    worker_pb2.OpArg(value_slot=3),
                                    worker_pb2.OpArg(float_val=2.0),
                                ],
                            ),
                        ],
                        output_slots=[4],
                    )
                )

                alloc_before = torch.cuda.memory_allocated()
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn.handle, input_handles=[h_a, h_b]
                    )
                )
                self.assertEqual(len(call_resp.outputs), 1)
                # Only the single output tensor stays allocated; both intermediates were released.
                self.assertEqual(torch.cuda.memory_allocated() - alloc_before, tensor_bytes)

                got = stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=sid, handle=call_resp.outputs[0].handle)
                )
                out = worker_server.bytes_to_tensor(
                    got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                )
                torch.testing.assert_close(out, (a @ b + a) * 2.0, rtol=1e-3, atol=1e-3)

                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 3)
                self.assertEqual(close_resp.freed_functions, 1)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


if __name__ == "__main__":
    unittest.main()
