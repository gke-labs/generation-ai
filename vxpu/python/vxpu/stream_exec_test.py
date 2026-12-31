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

"""Unit and gRPC integration tests for the C++ TensorStream batch executor."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
import tempfile
import unittest
from collections.abc import Generator, Iterator
from unittest import mock

import grpc
import torch

from vxpu import stream_exec, testutil, worker_memory, worker_pb2, worker_pb2_grpc, worker_server

_CLIENT_H0 = 1 << 63


def _tensor_bytes(t: torch.Tensor) -> bytes:
    cpu = t.detach().cpu().contiguous()
    return bytes(cpu.view(torch.uint8).numpy().tobytes())


def _decode_tensor_reply(reply: worker_pb2.StreamGetTensorReply) -> torch.Tensor:
    dtype = worker_server.resolve_dtype(reply.tensor.dtype)
    shape = tuple(int(s) for s in reply.tensor.shape)
    if not reply.data:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(bytearray(reply.data), dtype=torch.uint8)
    return raw.view(dtype).reshape(shape).clone()


def _write_safetensors_blob(blob_dir: str, name: str, tensor: torch.Tensor) -> str:
    data = _tensor_bytes(tensor)
    header = json.dumps(
        {
            name: {
                "dtype": "F32",
                "shape": list(tensor.shape),
                "data_offsets": [0, len(data)],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    raw = struct.pack("<Q", len(header)) + header + data
    sha = hashlib.sha256(raw).hexdigest()
    with open(os.path.join(blob_dir, sha), "wb") as f:
        f.write(raw)
    return sha


def _arg_h(h: int) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(tensor_handle=h)


def _arg_int(v: int) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(int_val=v)


def _arg_float(v: float) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(float_val=v)


def _arg_bool(v: bool) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(bool_val=v)


def _arg_none() -> worker_pb2.OpArg:
    return worker_pb2.OpArg(none_val=True)


def _arg_str(v: str) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(string_val=v)


def _arg_dtype(v: str) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(dtype_val=v)


def _arg_device(v: str) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(device_val=v)


def _arg_layout(v: str) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(layout_val=v)


def _arg_mf(v: str) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(memory_format_val=v)


def _arg_seq(items: list[worker_pb2.OpArg], *, is_tuple: bool = False) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=items, is_tuple=is_tuple))


def _kw(name: str, value: worker_pb2.OpArg) -> worker_pb2.NamedOpArg:
    return worker_pb2.NamedOpArg(name=name, value=value)


class TestStreamExecCPP(unittest.TestCase):
    """Tests proto3 decoding, callBoxed parity, read-only safety, rollback, and Python interop."""

    def setUp(self) -> None:
        self.assertTrue(stream_exec.available(), f"C++ stream_exec unavailable: {stream_exec.why_not()}")
        stream_exec.set_enabled(True)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="vxpu-stream-exec-test-")
        self.server, self.servicer = worker_server.create_server(
            max_workers=4,
            device="cpu",
            keep_alive_s=0,
            blob_dir=self._tmpdir.name,
        )
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.stub = worker_pb2_grpc.TensorWorkerStub(self.channel)

    def tearDown(self) -> None:
        stream_exec.set_enabled(True)
        self.channel.close()
        self.server.stop(grace=0)
        self.servicer.close()
        self._tmpdir.cleanup()

    def _create_session(self) -> str:
        resp = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"))
        return resp.session_id

    def _run_stream(
        self, frames: list[worker_pb2.StreamRequest]
    ) -> list[worker_pb2.StreamResponse]:
        def _iter() -> Iterator[worker_pb2.StreamRequest]:
            yield from frames

        return list(self.stub.TensorStream(_iter()))

    def test_wire_format_parity_all_op_arg_types(self) -> None:
        """Verifies C++ and Python paths produce identical tensors across every OpArg kind."""
        x = torch.tensor([[1.5, -2.5, 3.0], [4.0, 5.5, -6.0]], dtype=torch.float32)
        y = torch.tensor([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]], dtype=torch.float32)
        idx = torch.tensor([1, 0], dtype=torch.int64)

        def _execute_suite(cpp_enabled: bool) -> dict[int, torch.Tensor]:
            stream_exec.set_enabled(cpp_enabled)
            sid = self._create_session()
            h_x = _CLIENT_H0 + 1
            h_y = _CLIENT_H0 + 2
            h_idx = _CLIENT_H0 + 3
            h_empty = _CLIENT_H0 + 10
            h_filled = _CLIENT_H0 + 11
            h_strided = _CLIENT_H0 + 12
            h_div_trunc = _CLIENT_H0 + 13
            h_cat = _CLIENT_H0 + 14
            h_idx_out = _CLIENT_H0 + 15
            h_slice = _CLIENT_H0 + 16
            h_max_v = _CLIENT_H0 + 17
            h_max_i = _CLIENT_H0 + 18
            h_to = _CLIENT_H0 + 19
            h_sum = _CLIENT_H0 + 20
            h_scalar = _CLIENT_H0 + 21
            h_add_s = _CLIENT_H0 + 22

            frames: list[worker_pb2.StreamRequest] = [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=1, op_name="aten.empty_strided.default")
                ),
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=2, op_name="aten.fill_.Scalar")
                ),
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=3, op_name="aten.copy_.default")
                ),
                worker_pb2.StreamRequest(
                    intern_op=worker_pb2.StreamInternOp(op_id=4, op_name="aten.as_strided.default")
                ),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=list(x.shape), dtype="float32", data=_tensor_bytes(x)
                    )
                ),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_y, shape=list(y.shape), dtype="float32", data=_tensor_bytes(y)
                    )
                ),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_idx, shape=list(idx.shape), dtype="int64", data=_tensor_bytes(idx)
                    )
                ),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            # dtype, layout, device ("" -> session device), none_val, sequence(int)
                            worker_pb2.StreamRunOp(
                                op_id=1,
                                args=[
                                    _arg_seq([_arg_int(2), _arg_int(3)]),
                                    _arg_seq([_arg_int(3), _arg_int(1)], is_tuple=True),
                                ],
                                kwargs=[
                                    _kw("dtype", _arg_dtype("float32")),
                                    _kw("layout", _arg_layout("strided")),
                                    _kw("device", _arg_device("")),
                                    _kw("pin_memory", _arg_none()),
                                ],
                                output_handles=[h_empty],
                            ),
                            # float_val in-place fill_
                            worker_pb2.StreamRunOp(
                                op_id=2,
                                args=[_arg_h(h_empty), _arg_float(-3.25)],
                                output_handles=[h_filled],
                            ),
                            # bool_val in copy_
                            worker_pb2.StreamRunOp(
                                op_id=3,
                                args=[_arg_h(h_filled), _arg_h(h_x), _arg_bool(False)],
                                output_handles=[],
                            ),
                            # as_strided with explicit int storage_offset
                            worker_pb2.StreamRunOp(
                                op_id=4,
                                args=[
                                    _arg_h(h_empty),
                                    _arg_seq([_arg_int(3), _arg_int(2)]),
                                    _arg_seq([_arg_int(1), _arg_int(3)]),
                                    _arg_int(0),
                                ],
                                output_handles=[h_strided],
                            ),
                            # string_val kwarg (rounding_mode="trunc")
                            worker_pb2.StreamRunOp(
                                op="aten.div.Tensor_mode",
                                args=[_arg_h(h_x), _arg_h(h_y)],
                                kwargs=[_kw("rounding_mode", _arg_str("trunc"))],
                                output_handles=[h_div_trunc],
                            ),
                            # List[Tensor] + negative int64 dim=-1
                            worker_pb2.StreamRunOp(
                                op="aten.cat.default",
                                args=[_arg_seq([_arg_h(h_x), _arg_h(h_y)]), _arg_int(-1)],
                                output_handles=[h_cat],
                            ),
                            # List[Optional[Tensor]] with None and tensor handle
                            worker_pb2.StreamRunOp(
                                op="aten.index.Tensor",
                                args=[_arg_h(h_x), _arg_seq([_arg_none(), _arg_h(h_idx)])],
                                output_handles=[h_idx_out],
                            ),
                            # slice with None start/end and int step
                            worker_pb2.StreamRunOp(
                                op="aten.slice.Tensor",
                                args=[_arg_h(h_x), _arg_int(1), _arg_none(), _arg_int(2), _arg_int(1)],
                                output_handles=[h_slice],
                            ),
                            # Multi-output tuple (values, indices) + bool keepdim=True
                            worker_pb2.StreamRunOp(
                                op="aten.max.dim",
                                args=[_arg_h(h_x), _arg_int(-1), _arg_bool(True)],
                                output_handles=[h_max_v, h_max_i],
                            ),
                            # memory_format_val + explicit device="cpu" + dtype="float64"
                            worker_pb2.StreamRunOp(
                                op="aten.to.dtype_layout",
                                args=[_arg_h(h_x)],
                                kwargs=[
                                    _kw("dtype", _arg_dtype("float64")),
                                    _kw("device", _arg_device("cpu")),
                                    _kw("memory_format", _arg_mf("contiguous_format")),
                                ],
                                output_handles=[h_to],
                            ),
                            # Fixed-length List[int] broadcast from single negative int
                            worker_pb2.StreamRunOp(
                                op="aten.sum.dim_IntList",
                                args=[_arg_h(h_x), _arg_int(-1), _arg_bool(False)],
                                output_handles=[h_sum],
                            ),
                            # scalar_tensor with float_val
                            worker_pb2.StreamRunOp(
                                op="aten.scalar_tensor.default",
                                args=[_arg_float(2.5)],
                                kwargs=[_kw("dtype", _arg_dtype("float32")), _kw("device", _arg_device(""))],
                                output_handles=[h_scalar],
                            ),
                            # add.Scalar with alpha kwarg
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.5), _arg_int(2)],
                                output_handles=[h_add_s],
                            ),
                        ],
                    )
                ),
            ]
            target_handles = [
                h_strided,
                h_div_trunc,
                h_cat,
                h_idx_out,
                h_slice,
                h_max_v,
                h_max_i,
                h_to,
                h_sum,
                h_scalar,
                h_add_s,
            ]
            for req_id, h in enumerate(target_handles, start=100):
                frames.append(
                    worker_pb2.StreamRequest(
                        get_tensor=worker_pb2.StreamGetTensor(request_id=req_id, handle=h)
                    )
                )
            replies = self._run_stream(frames)
            self.assertEqual(replies[0].WhichOneof("frame"), "stream_opened")
            out: dict[int, torch.Tensor] = {}
            for h, rep in zip(target_handles, replies[1:], strict=True):
                self.assertEqual(rep.WhichOneof("frame"), "get_tensor_reply", msg=str(rep))
                out[h] = _decode_tensor_reply(rep.get_tensor_reply)
            self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
            return out

        cpp_out = _execute_suite(True)
        py_out = _execute_suite(False)
        self.assertEqual(set(cpp_out.keys()), set(py_out.keys()))
        for h in cpp_out:
            self.assertEqual(cpp_out[h].dtype, py_out[h].dtype, msg=f"handle {h}")
            self.assertEqual(cpp_out[h].shape, py_out[h].shape, msg=f"handle {h}")
            self.assertTrue(torch.equal(cpp_out[h], py_out[h]), msg=f"handle {h}")

    def test_read_only_shared_weight_views_and_mutation_rejection(self) -> None:
        """Verifies C++ reads/views shared weights, propagates read-only, and rejects mutations."""
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        sha = _write_safetensors_blob(self._tmpdir.name, "w", weight)
        sid = self._create_session()
        load_resp = self.stub.LoadModelWeights(
            worker_pb2.LoadModelWeightsRequest(
                session_id=sid,
                blobs=[worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")],
            )
        )
        h_w = int(load_resp.weights[0].tensor.handle)
        h_view = _CLIENT_H0 + 1
        h_copy = _CLIENT_H0 + 2

        # Create a view of the read-only weight AND a non-aliasing copy in one C++ batch.
        replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.view.default",
                                args=[_arg_h(h_w), _arg_seq([_arg_int(4)])],
                                output_handles=[h_view],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_w), _arg_float(10.0)],
                                output_handles=[h_copy],
                            ),
                            # Mutating the non-aliasing copy succeeds.
                            worker_pb2.StreamRunOp(
                                op="aten.fill_.Scalar",
                                args=[_arg_h(h_copy), _arg_float(7.0)],
                                output_handles=[],
                            ),
                        ]
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_copy)
                ),
            ]
        )
        self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply")
        self.assertTrue(
            torch.equal(
                _decode_tensor_reply(replies[1].get_tensor_reply),
                torch.full((2, 2), 7.0, dtype=torch.float32),
            )
        )

        # Mutating the C++-created view in a subsequent C++ batch must be rejected.
        bad_view = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.fill_.Scalar",
                                args=[_arg_h(h_view), _arg_float(99.0)],
                                output_handles=[],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(bad_view[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(bad_view[1].error_reply.code, int(grpc.StatusCode.FAILED_PRECONDITION.value[0]))
        self.assertIn("read-only", bad_view[1].error_reply.message)

        # aten.set_ with a read-only source tensor must also be rejected in C++.
        bad_set = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.set_.source_Tensor",
                                args=[_arg_h(h_copy), _arg_h(h_w)],
                                output_handles=[],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(bad_set[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(bad_set[1].error_reply.code, int(grpc.StatusCode.FAILED_PRECONDITION.value[0]))
        self.assertIn("read-only", bad_set[1].error_reply.message)

        # Unary Python RunOp must also see h_view as read-only after C++ flush.
        with self.assertRaises(grpc.RpcError) as ctx:
            self.stub.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=sid,
                    op="aten.fill_.Scalar",
                    args=[_arg_h(h_view), _arg_float(5.0)],
                )
            )
        self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # Original shared weight remains bit-for-bit untouched.
        get_w = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_w))
        got_w = torch.frombuffer(bytearray(get_w.data), dtype=torch.float32).reshape(2, 2)
        self.assertTrue(torch.equal(got_w, weight))

    def test_read_only_foreach_container_mutation_and_copy_or_view_ops(self) -> None:
        """Verifies container Tensor(a!)[] mutation rejection and writable copies from to/reshape."""
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        sha = _write_safetensors_blob(self._tmpdir.name, "w", weight)
        sid = self._create_session()
        load_resp = self.stub.LoadModelWeights(
            worker_pb2.LoadModelWeightsRequest(
                session_id=sid,
                blobs=[worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")],
            )
        )
        h_w = int(load_resp.weights[0].tensor.handle)
        h_cast = _CLIENT_H0 + 1
        h_t = _CLIENT_H0 + 2
        h_reshaped = _CLIENT_H0 + 3

        # 1. Container in-place op (aten._foreach_add_.Scalar) on a read-only weight must fail.
        bad_foreach = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten._foreach_add_.Scalar",
                                args=[_arg_seq([_arg_h(h_w)]), _arg_float(1.0)],
                                output_handles=[],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(bad_foreach[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            bad_foreach[1].error_reply.code,
            int(grpc.StatusCode.FAILED_PRECONDITION.value[0]),
        )
        self.assertIn("read-only", bad_foreach[1].error_reply.message)

        # 2. Freshly allocated outputs from may-alias ops (to.dtype_layout casting dtype and
        # reshape on a non-contiguous transpose) must be writable, not over-tainted read_only.
        replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.to.dtype_layout",
                                args=[_arg_h(h_w)],
                                kwargs=[_kw("dtype", _arg_dtype("float64"))],
                                output_handles=[h_cast],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.fill_.Scalar",
                                args=[_arg_h(h_cast), _arg_float(9.0)],
                                output_handles=[],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.transpose.int",
                                args=[_arg_h(h_w), _arg_int(0), _arg_int(1)],
                                output_handles=[h_t],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.reshape.default",
                                args=[_arg_h(h_t), _arg_seq([_arg_int(4)])],
                                output_handles=[h_reshaped],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.fill_.Scalar",
                                args=[_arg_h(h_reshaped), _arg_float(11.0)],
                                output_handles=[],
                            ),
                        ]
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_cast)
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=2, handle=h_reshaped)
                ),
            ]
        )
        self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply", msg=str(replies[1]))
        self.assertEqual(replies[2].WhichOneof("frame"), "get_tensor_reply", msg=str(replies[2]))
        self.assertTrue(
            torch.equal(
                _decode_tensor_reply(replies[1].get_tensor_reply),
                torch.full((2, 2), 9.0, dtype=torch.float64),
            )
        )
        self.assertTrue(
            torch.equal(
                _decode_tensor_reply(replies[2].get_tensor_reply),
                torch.full((4,), 11.0, dtype=torch.float32),
            )
        )
        # Original shared weight remains untouched.
        get_w = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_w))
        got_w = torch.frombuffer(bytearray(get_w.data), dtype=torch.float32).reshape(2, 2)
        self.assertTrue(torch.equal(got_w, weight))

    def test_backward_undefined_output_mask_parity(self) -> None:
        """Verifies backward ops with disabled output_mask slots skip undefined tensors like Python."""
        grad_out = torch.tensor([[0.5, -0.25, 1.0, 0.75]], dtype=torch.float32)
        inp = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        weight = torch.tensor([1.0, 1.5, 0.5, 2.0], dtype=torch.float32)
        bias = torch.zeros(4, dtype=torch.float32)
        _, mean, rstd = torch.ops.aten.native_layer_norm.default(inp, [4], weight, bias, 1e-5)

        def _run_ln_bwd(cpp_enabled: bool) -> tuple[torch.Tensor, torch.Tensor]:
            stream_exec.set_enabled(cpp_enabled)
            sid = self._create_session()
            # Use a read-only shared weight so step 7 exercises aliasing checks too.
            sha = _write_safetensors_blob(self._tmpdir.name, "ln_w", weight)
            load_resp = self.stub.LoadModelWeights(
                worker_pb2.LoadModelWeightsRequest(
                    session_id=sid,
                    blobs=[worker_pb2.WeightBlob(sha256=sha, filename="ln.safetensors")],
                )
            )
            h_w = int(load_resp.weights[0].tensor.handle)
            h_go = _CLIENT_H0 + 1
            h_in = _CLIENT_H0 + 2
            h_mean = _CLIENT_H0 + 3
            h_rstd = _CLIENT_H0 + 4
            h_b = _CLIENT_H0 + 5
            h_dx = _CLIENT_H0 + 10
            h_db = _CLIENT_H0 + 11
            replies = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_go, shape=list(grad_out.shape), dtype="float32", data=_tensor_bytes(grad_out)
                        )
                    ),
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_in, shape=list(inp.shape), dtype="float32", data=_tensor_bytes(inp)
                        )
                    ),
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_mean, shape=list(mean.shape), dtype="float32", data=_tensor_bytes(mean)
                        )
                    ),
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_rstd, shape=list(rstd.shape), dtype="float32", data=_tensor_bytes(rstd)
                        )
                    ),
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_b, shape=list(bias.shape), dtype="float32", data=_tensor_bytes(bias)
                        )
                    ),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.native_layer_norm_backward.default",
                                    args=[
                                        _arg_h(h_go),
                                        _arg_h(h_in),
                                        _arg_seq([_arg_int(4)]),
                                        _arg_h(h_mean),
                                        _arg_h(h_rstd),
                                        _arg_h(h_w),
                                        _arg_h(h_b),
                                        _arg_seq([_arg_bool(True), _arg_bool(False), _arg_bool(True)]),
                                    ],
                                    output_handles=[h_dx, h_db],
                                )
                            ]
                        )
                    ),
                    worker_pb2.StreamRequest(
                        get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_dx)
                    ),
                    worker_pb2.StreamRequest(
                        get_tensor=worker_pb2.StreamGetTensor(request_id=2, handle=h_db)
                    ),
                ]
            )
            self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply", msg=str(replies[1]))
            self.assertEqual(replies[2].WhichOneof("frame"), "get_tensor_reply", msg=str(replies[2]))
            dx = _decode_tensor_reply(replies[1].get_tensor_reply)
            db = _decode_tensor_reply(replies[2].get_tensor_reply)
            self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
            return dx, db

        cpp_dx, cpp_db = _run_ln_bwd(True)
        py_dx, py_db = _run_ln_bwd(False)
        self.assertTrue(torch.equal(cpp_dx, py_dx))
        self.assertTrue(torch.equal(cpp_db, py_db))

    def test_invalid_utf8_rebind_sync_and_resize_fallback(self) -> None:
        """Verifies invalid UTF-8 proto3 strings, stale flush after rebind, and resize_ fallback."""
        sid = self._create_session()
        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        h_x = _CLIENT_H0 + 1
        h_y = _CLIENT_H0 + 2
        h_z = _CLIENT_H0 + 3

        # 1. Invalid UTF-8 inside a proto3 string field must return INVALID_ARGUMENT StreamErrorReply,
        # never an uncaught UnicodeDecodeError across pybind11.
        open_raw = worker_pb2.StreamRequest(
            open_stream=worker_pb2.StreamOpen(session_id=sid)
        ).SerializeToString()
        # StreamRequest.run_ops_batch (tag 0x2a) -> StreamRunOpsBatch.ops (tag 0x0a) ->
        # StreamRunOp.op (tag 0x12) with 2 invalid UTF-8 bytes (0xff, 0xfe).
        bad_op = b"\x12\x02\xff\xfe"
        bad_batch = b"\x0a" + bytes([len(bad_op)]) + bad_op
        bad_frame = b"\x2a" + bytes([len(bad_batch)]) + bad_batch
        raw_stream = self.channel.stream_stream(
            "/vxpu.TensorWorker/TensorStream",
            request_serializer=bytes,
            response_deserializer=worker_pb2.StreamResponse.FromString,
        )
        raw_replies = list(raw_stream(iter([open_raw, bad_frame])))
        self.assertEqual(raw_replies[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            raw_replies[1].error_reply.code,
            int(grpc.StatusCode.INVALID_ARGUMENT.value[0]),
        )

        # 2. Stale fast-table flush after out-of-band rebind_tensor must force re-seed.
        self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=[2], dtype="float32", data=_tensor_bytes(x)
                    )
                ),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[h_y],
                            )
                        ]
                    )
                ),
            ]
        )
        # Rebind h_x to [10.0, 20.0] and verify next C++ batch observes the rebound tensor.
        self.servicer.rebind_tensor(sid, h_x, torch.tensor([10.0, 20.0], dtype=torch.float32))
        # Also test direct memory.rebind_tensor while fast_table has pending C++ creates.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        ext = stream_exec.load()
        assert ext is not None
        with session.lock:
            fast_tbl = session.ensure_fast_table(ext)
            assert fast_tbl is not None
            op_tbl = ext.StreamOpTable()
            frame_z = worker_pb2.StreamRequest(
                run_ops_batch=worker_pb2.StreamRunOpsBatch(
                    ops=[
                        worker_pb2.StreamRunOp(
                            op="aten.add.Scalar",
                            args=[_arg_h(h_x), _arg_float(5.0)],
                            output_handles=[h_z],
                        )
                    ]
                )
            ).SerializeToString()
            res = ext.execute_stream_frame(fast_tbl, op_tbl, frame_z)
            self.assertEqual(res.status, stream_exec.STATUS_OK)
            # Mutate memory out-of-band while h_z is pending, then flush_fast_table().
            session.memory.rebind_tensor(sid, h_x, torch.tensor([100.0, 200.0], dtype=torch.float32))
            session.flush_fast_table()
        # Next C++ batch must see h_x == [100.0, 200.0], NOT stale [10.0, 20.0].
        rebound_replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[_CLIENT_H0 + 4],
                            ),
                            # 3. aten.resize_.default falls back to Python and refreshes memory stats.
                            worker_pb2.StreamRunOp(
                                op="aten.resize_.default",
                                args=[_arg_h(h_y), _arg_seq([_arg_int(8)])],
                                output_handles=[],
                            ),
                        ]
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=_CLIENT_H0 + 4)
                ),
            ]
        )
        self.assertEqual(rebound_replies[1].WhichOneof("frame"), "get_tensor_reply")
        self.assertTrue(
            torch.equal(
                _decode_tensor_reply(rebound_replies[1].get_tensor_reply),
                torch.tensor([101.0, 201.0], dtype=torch.float32),
            )
        )
        shape, _, nbytes = session.tensor_meta(h_y)
        self.assertEqual(shape, (8,))
        self.assertEqual(nbytes, 32)

    def test_handle_frees_collisions_and_batch_rollback(self) -> None:
        """Verifies handle reuse via free_handles, collision rejection, and rollback on failure."""
        sid = self._create_session()
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        h_x = _CLIENT_H0 + 1
        h_a = _CLIENT_H0 + 2
        h_b = _CLIENT_H0 + 3
        h_missing = _CLIENT_H0 + 999

        # Put h_x, create h_a, then reuse h_a via per-op free_handles.
        replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=[3], dtype="float32", data=_tensor_bytes(x)
                    )
                ),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[h_a],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(5.0)],
                                output_handles=[h_a],
                                free_handles=[h_a],
                            ),
                        ]
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_a)
                ),
            ]
        )
        self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply")
        self.assertTrue(
            torch.equal(_decode_tensor_reply(replies[1].get_tensor_reply), x + 5.0)
        )

        # Failing op 1 in a batch must roll back op 0's output creation (h_b) and free (h_a).
        fail_replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(2.0)],
                                output_handles=[h_b],
                                free_handles=[h_a],
                            ),
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_missing), _arg_float(1.0)],
                                output_handles=[_CLIENT_H0 + 4],
                            ),
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(fail_replies[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(fail_replies[1].error_reply.frame_index, 1)
        self.assertEqual(
            fail_replies[1].error_reply.code, int(grpc.StatusCode.NOT_FOUND.value[0])
        )
        self.assertIn("batch_op[1]", fail_replies[1].error_reply.message)

        # Verify rollback: h_a is still alive with x + 5.0, and h_b was rolled back.
        got_a = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_a))
        self.assertTrue(
            torch.equal(
                torch.frombuffer(bytearray(got_a.data), dtype=torch.float32),
                x + 5.0,
            )
        )
        with self.assertRaises(grpc.RpcError) as ctx:
            self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_b))
        self.assertEqual(ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

    def test_validation_errors_and_protected_handles(self) -> None:
        """Verifies C++ rejects invalid handles, bad args, arity mismatches, and protected handles."""
        sid = self._create_session()
        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        h_x = _CLIENT_H0 + 1
        self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=[2], dtype="float32", data=_tensor_bytes(x)
                    )
                ),
            ]
        )

        # Output handle < 2^63 rejected with INVALID_ARGUMENT.
        bad_range = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[42],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(bad_range[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(bad_range[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0]))

        # Duplicate output handles within an op rejected with INVALID_ARGUMENT.
        dup_out = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.max.dim",
                                args=[_arg_h(h_x), _arg_int(0), _arg_bool(False)],
                                output_handles=[_CLIENT_H0 + 20, _CLIENT_H0 + 20],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(dup_out[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(dup_out[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0]))

        # Output arity mismatch rejected with INVALID_ARGUMENT.
        bad_arity = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[_CLIENT_H0 + 21, _CLIENT_H0 + 22],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(bad_arity[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(bad_arity[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0]))

        # value_slot, unknown op_id, invalid dtype rejected with INVALID_ARGUMENT.
        for bad_op in [
            worker_pb2.StreamRunOp(op_id=999, args=[_arg_h(h_x)]),
            worker_pb2.StreamRunOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), _arg_float(1.0)],
            ),
            worker_pb2.StreamRunOp(
                op="aten.scalar_tensor.default",
                args=[_arg_float(1.0)],
                kwargs=[_kw("dtype", _arg_dtype("not_a_dtype"))],
            ),
        ]:
            rep = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(ops=[bad_op])
                    ),
                ]
            )
            self.assertEqual(rep[1].WhichOneof("frame"), "error_reply")
            self.assertEqual(rep[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0]))

        # Protected handle cannot be freed or overwritten in C++ batches.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        with session.lock:
            session.protected_handles.add(h_x)
        prot_free = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(ops=[], free_handles=[h_x])
                ),
            ]
        )
        self.assertEqual(prot_free[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            prot_free[1].error_reply.code, int(grpc.StatusCode.FAILED_PRECONDITION.value[0])
        )
        prot_out = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[h_x],
                            )
                        ]
                    )
                ),
            ]
        )
        self.assertEqual(prot_out[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            prot_out[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0])
        )

    def test_mixed_cpp_and_python_fallback_interop(self) -> None:
        """Verifies C++ batches interop cleanly with vxpu::* fallback, CallFunction, and stats."""
        sid = self._create_session()
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        res = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
        w = torch.ones(4, dtype=torch.float32)

        # Define a compiled function (y = t * 2) via unary DefineFunction.
        fn_resp = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="double",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(float_val=2.0),
                        ],
                    )
                ],
                output_slots=[1],
            )
        )
        fn_handle = int(fn_resp.handle)

        h_x = _CLIENT_H0 + 1
        h_res = _CLIENT_H0 + 2
        h_w = _CLIENT_H0 + 3
        h_cpp1 = _CLIENT_H0 + 10
        h_norm = _CLIENT_H0 + 11
        h_norm_res = _CLIENT_H0 + 12
        h_fn = _CLIENT_H0 + 13
        h_final = _CLIENT_H0 + 14

        replies = self._run_stream(
            [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=[1, 4], dtype="float32", data=_tensor_bytes(x)
                    )
                ),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_res, shape=[1, 4], dtype="float32", data=_tensor_bytes(res)
                    )
                ),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_w, shape=[4], dtype="float32", data=_tensor_bytes(w)
                    )
                ),
                # Batch 1: pure ATen -> runs in C++.
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[_arg_h(h_x), _arg_float(1.0)],
                                output_handles=[h_cpp1],
                            )
                        ]
                    )
                ),
                # Batch 2: contains vxpu.fused_add_rmsnorm -> falls back cleanly to Python!
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="vxpu.fused_add_rmsnorm.default",
                                args=[_arg_h(h_cpp1), _arg_h(h_res), _arg_h(h_w), _arg_float(1e-6)],
                                output_handles=[h_norm, h_norm_res],
                            )
                        ]
                    )
                ),
                # StreamCallFunction consumes Python-produced handle h_norm.
                worker_pb2.StreamRequest(
                    call_function=worker_pb2.StreamCallFunction(
                        function_handle=fn_handle,
                        input_handles=[h_norm],
                        output_handles=[h_fn],
                    )
                ),
                # Batch 3: pure ATen in C++ consumes h_fn and h_norm_res, frees temporaries.
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Tensor",
                                args=[_arg_h(h_fn), _arg_h(h_norm_res)],
                                output_handles=[h_final],
                            )
                        ],
                        free_handles=[h_cpp1, h_norm, h_norm_res, h_fn],
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=7, handle=h_final)
                ),
                worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=8, wait=True)),
            ]
        )
        self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply")
        self.assertEqual(replies[2].WhichOneof("frame"), "sync_reply")

        expected_sum = (x + 1.0) + res
        rms = torch.rsqrt(expected_sum.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        expected_final = (expected_sum * rms * w) * 2.0 + expected_sum
        got_final = _decode_tensor_reply(replies[1].get_tensor_reply)
        self.assertTrue(torch.allclose(got_final, expected_final, atol=1e-5))

        # Session stats & worker status reflect exact live handle count (h_x, h_res, h_w, h_final = 4).
        stats = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual(stats.live_tensors, 4)
        status = self.stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
        device_tier = next(t for t in status.tiers if t.tier == worker_pb2.MEMORY_TIER_DEVICE)
        self.assertEqual(device_tier.handle_count, 4)

    def test_memory_budget_session_falls_back_cleanly(self) -> None:
        """Verifies a session with device_budget_bytes falls back to Python execution cleanly."""
        budget_server, budget_servicer = worker_server.create_server(
            max_workers=2,
            device="cpu",
            keep_alive_s=0,
            swap_config=worker_memory.SwapConfig(device_budget_bytes=4096),
        )
        port = budget_server.add_insecure_port("127.0.0.1:0")
        budget_server.start()
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(ch)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            x = torch.arange(8, dtype=torch.float32)
            h_x = _CLIENT_H0 + 1
            h_y = _CLIENT_H0 + 2
            frames = [
                worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                worker_pb2.StreamRequest(
                    put_tensor=worker_pb2.StreamPutTensor(
                        handle=h_x, shape=[8], dtype="float32", data=_tensor_bytes(x)
                    )
                ),
                worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.mul.Scalar",
                                args=[_arg_h(h_x), _arg_float(3.0)],
                                output_handles=[h_y],
                            )
                        ]
                    )
                ),
                worker_pb2.StreamRequest(
                    get_tensor=worker_pb2.StreamGetTensor(request_id=1, handle=h_y)
                ),
            ]
            replies = list(stub.TensorStream(iter(frames)))
            self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply")
            self.assertTrue(torch.equal(_decode_tensor_reply(replies[1].get_tensor_reply), x * 3.0))
        finally:
            ch.close()
            budget_server.stop(grace=0)
            budget_servicer.close()

    def test_direct_cpp_module_status_codes(self) -> None:
        """Verifies direct C++ execute_stream_frame status codes for OK, FALLBACK, and ERROR."""
        ext = stream_exec.load()
        assert ext is not None
        tbl = ext.SessionHandleTable("cpu")
        ops = ext.StreamOpTable()
        ops.intern(1, "aten.add.Scalar")
        ops.intern(2, "vxpu.fused_add_rmsnorm.default")
        tbl.put_from_python(_CLIENT_H0 + 1, torch.ones(4, dtype=torch.float32), False, [])

        # Non-batch frame -> STATUS_FALLBACK.
        sync_bytes = worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=1)).SerializeToString()
        self.assertEqual(ext.execute_stream_frame(tbl, ops, sync_bytes).status, stream_exec.STATUS_FALLBACK)

        # vxpu::* interned op -> STATUS_FALLBACK.
        vxpu_bytes = worker_pb2.StreamRequest(
            run_ops_batch=worker_pb2.StreamRunOpsBatch(
                ops=[worker_pb2.StreamRunOp(op_id=2, args=[_arg_h(_CLIENT_H0 + 1)])]
            )
        ).SerializeToString()
        self.assertEqual(ext.execute_stream_frame(tbl, ops, vxpu_bytes).status, stream_exec.STATUS_FALLBACK)

        # Corrupt wire bytes -> STATUS_FALLBACK (so Python reports DecodeError).
        self.assertEqual(
            ext.execute_stream_frame(tbl, ops, b"\x2a\xff\xff\xff").status,
            stream_exec.STATUS_FALLBACK,
        )

        # Valid batch -> STATUS_OK and pending create recorded.
        ok_bytes = worker_pb2.StreamRequest(
            run_ops_batch=worker_pb2.StreamRunOpsBatch(
                ops=[
                    worker_pb2.StreamRunOp(
                        op_id=1,
                        args=[_arg_h(_CLIENT_H0 + 1), _arg_float(2.0)],
                        output_handles=[_CLIENT_H0 + 2],
                    )
                ]
            )
        ).SerializeToString()
        res = ext.execute_stream_frame(tbl, ops, ok_bytes)
        self.assertEqual(res.status, stream_exec.STATUS_OK)
        self.assertEqual(res.ops_executed, 1)
        self.assertTrue(tbl.has_pending_changes())
        frees, creates = tbl.take_pending_changes()
        self.assertEqual(frees, [])
        self.assertEqual(len(creates), 1)
        self.assertEqual(creates[0][0], _CLIENT_H0 + 2)
        self.assertTrue(torch.equal(creates[0][1], torch.full((4,), 3.0)))

    def test_resolve_device_arg_remaps_matching_type_to_session_device(self) -> None:
        """Verifies C++ device resolution remaps matching-type specs to session_device."""
        ext = stream_exec.load()
        assert ext is not None

        # Multi-GPU TP rank 1 (session_device="cuda:1", thread current device=0, 4 GPUs).
        self.assertEqual(ext.resolve_device_arg("", "cuda:1", True, 4, 0), "cuda:1")
        self.assertEqual(ext.resolve_device_arg("cuda", "cuda:1", True, 4, 0), "cuda:1")
        self.assertEqual(ext.resolve_device_arg("cuda:0", "cuda:1", True, 4, 0), "cuda:1")
        self.assertEqual(ext.resolve_device_arg("cuda:2", "cuda:1", True, 4, 0), "cuda:1")
        self.assertEqual(ext.resolve_device_arg("cpu", "cuda:1", True, 4, 0), "cpu")
        self.assertEqual(ext.resolve_device_arg("cpu:0", "cuda:1", True, 4, 0), "cpu")
        self.assertIsNone(ext.resolve_device_arg("cuda:4", "cuda:1", True, 4, 0))
        self.assertIsNone(ext.resolve_device_arg("cuda:-1", "cuda:1", True, 4, 0))
        self.assertIsNone(ext.resolve_device_arg("xla:0", "cuda:1", True, 4, 0))

        # CPU session preserves explicit CUDA targets and remaps CPU specs to cpu.
        self.assertEqual(ext.resolve_device_arg("", "cpu", True, 4, 2), "cpu")
        self.assertEqual(ext.resolve_device_arg("cpu", "cpu", True, 4, 2), "cpu")
        self.assertEqual(ext.resolve_device_arg("cpu:0", "cpu", True, 4, 2), "cpu")
        self.assertEqual(ext.resolve_device_arg("cuda", "cpu", True, 4, 2), "cuda:2")
        self.assertEqual(ext.resolve_device_arg("cuda:1", "cpu", True, 4, 2), "cuda:1")
        self.assertIsNone(ext.resolve_device_arg("cuda:4", "cpu", True, 4, 2))

        # Without CUDA available, CUDA specs return None so Python raises the exact error.
        self.assertIsNone(ext.resolve_device_arg("cuda", "cpu", False, 0, -1))
        self.assertIsNone(ext.resolve_device_arg("cuda:0", "cpu", False, 0, -1))
        self.assertEqual(ext.resolve_device_arg("cpu", "cpu", False, 0, -1), "cpu")

    def test_cuda_device_context_guards_session_device(self) -> None:
        """Verifies worker_server._cuda_device_context guards CUDA sessions and no-ops on CPU."""
        events: list[tuple[str, torch.device]] = []

        @contextlib.contextmanager
        def _fake_cuda_device(dev: torch.device) -> Generator[None]:
            events.append(("enter", dev))
            try:
                yield
            finally:
                events.append(("exit", dev))

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device_count", return_value=4),
            mock.patch.object(torch.cuda, "device", side_effect=_fake_cuda_device),
        ):
            with worker_server._cuda_device_context(torch.device("cpu")):  # pyright: ignore[reportPrivateUsage]
                pass
            self.assertEqual(events, [])

            target = torch.device("cuda", 1)
            with worker_server._cuda_device_context(target):  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(events, [("enter", target)])
            self.assertEqual(events, [("enter", target), ("exit", target)])

            # Out-of-range index returns a no-op context.
            events.clear()
            with worker_server._cuda_device_context(torch.device("cuda", 4)):  # pyright: ignore[reportPrivateUsage]
                pass
            self.assertEqual(events, [])

    @testutil.requires_cuda
    def test_cuda_stream_remaps_device_args_to_session_device(self) -> None:
        """Verifies CUDA TensorStreamRaw remaps cuda and cuda:0 args to session_device."""
        target_idx = 1 if torch.cuda.device_count() >= 2 else 0
        target_dev = torch.device("cuda", target_idx)
        orig_device = torch.cuda.current_device()
        torch.cuda.set_device(0)
        try:
            sid = self.stub.CreateSession(
                worker_pb2.CreateSessionRequest(device=f"cuda:{target_idx}")
            ).session_id
            h_cuda = _CLIENT_H0 + 1
            h_cuda0 = _CLIENT_H0 + 2
            h_default = _CLIENT_H0 + 3
            h_cpu = _CLIENT_H0 + 4
            h_copy = _CLIENT_H0 + 5

            replies = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.empty.memory_format",
                                    args=[_arg_seq([_arg_int(4)])],
                                    kwargs=[
                                        _kw("dtype", _arg_dtype("float32")),
                                        _kw("device", _arg_device("cuda")),
                                    ],
                                    output_handles=[h_cuda],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten.empty.memory_format",
                                    args=[_arg_seq([_arg_int(4)])],
                                    kwargs=[
                                        _kw("dtype", _arg_dtype("float32")),
                                        _kw("device", _arg_device("cuda:0")),
                                    ],
                                    output_handles=[h_cuda0],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten.empty.memory_format",
                                    args=[_arg_seq([_arg_int(4)])],
                                    kwargs=[
                                        _kw("dtype", _arg_dtype("float32")),
                                        _kw("device", _arg_device("")),
                                    ],
                                    output_handles=[h_default],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten.empty.memory_format",
                                    args=[_arg_seq([_arg_int(4)])],
                                    kwargs=[
                                        _kw("dtype", _arg_dtype("float32")),
                                        _kw("device", _arg_device("cpu")),
                                    ],
                                    output_handles=[h_cpu],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten._to_copy.default",
                                    args=[_arg_h(h_cpu)],
                                    kwargs=[_kw("device", _arg_device("cuda:0"))],
                                    output_handles=[h_copy],
                                ),
                            ]
                        )
                    ),
                    worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=1)),
                ]
            )
            self.assertEqual(replies[0].WhichOneof("frame"), "stream_opened", msg=str(replies[0]))
            self.assertEqual(replies[1].WhichOneof("frame"), "sync_reply", msg=str(replies[1]))

            session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
            with session.lock:
                session.flush_fast_table()
                for h in (h_cuda, h_cuda0, h_default, h_copy):
                    self.assertEqual(session.get_tensor_entry(h).tensor.device, target_dev)
                self.assertEqual(
                    session.get_tensor_entry(h_cpu).tensor.device, torch.device("cpu")
                )

            # Verify direct C++ execution guards and restores the calling thread's CUDA device.
            ext = stream_exec.load()
            assert ext is not None
            tbl = ext.SessionHandleTable(f"cuda:{target_idx}")
            ops = ext.StreamOpTable()
            ops.intern(1, "aten.empty.memory_format")
            frame = worker_pb2.StreamRequest(
                run_ops_batch=worker_pb2.StreamRunOpsBatch(
                    ops=[
                        worker_pb2.StreamRunOp(
                            op_id=1,
                            args=[_arg_seq([_arg_int(4)])],
                            kwargs=[
                                _kw("dtype", _arg_dtype("float32")),
                                _kw("device", _arg_device("cuda:0")),
                            ],
                            output_handles=[_CLIENT_H0 + 10],
                        )
                    ]
                )
            ).SerializeToString()
            res = ext.execute_stream_frame(tbl, ops, frame)
            self.assertEqual(res.status, stream_exec.STATUS_OK)
            self.assertEqual(torch.cuda.current_device(), 0)
            _, creates = tbl.take_pending_changes()
            self.assertEqual(len(creates), 1)
            self.assertEqual(creates[0][1].device, target_dev)
        finally:
            torch.cuda.set_device(orig_device)


if __name__ == "__main__":
    unittest.main()
