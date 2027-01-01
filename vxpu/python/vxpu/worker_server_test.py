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

from collections.abc import Callable, Generator, Sequence
import contextlib
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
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
from urllib.parse import parse_qs, urlparse
import weakref
import zipfile

if TYPE_CHECKING:
    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    import torch
    from . import (
        aoti,
        modelstore,
        ops,
        rehydrate,
        speculative_loop,
        stream_exec,
        testutil,
        worker_memory,
        worker_pb2,
        worker_pb2_grpc,
        worker_server,
        worker_stats,
        xla_runtime,
    )

try:
    import torch

    _has_torch = True
except ImportError:
    _has_torch = False

if _has_torch:
    import grpc
    from grpc_health.v1 import health_pb2, health_pb2_grpc
    from . import (
        aoti,
        modelstore,
        ops,
        rehydrate,
        speculative_loop,
        stream_exec,
        testutil,
        worker_memory,
        worker_pb2,
        worker_pb2_grpc,
        worker_server,
        worker_stats,
        xla_runtime,
    )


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
            torch.tensor([1.5 - 2.0j, -0.25 + 4.5j], dtype=torch.complex64),
            torch.tensor([1.5 - 2.0j, -0.25 + 4.5j], dtype=torch.complex128),
            torch.tensor(7.5, dtype=torch.float32),
            torch.empty((0, 4), dtype=torch.float32),
            torch.arange(12, dtype=torch.float32).reshape(4, 3)[1:3],
            torch.arange(12, dtype=torch.float32).reshape(4, 3).t(),
        ]
        if hasattr(torch, "float8_e4m3fn"):
            samples.append(torch.tensor([1.0, -0.5, 2.0], dtype=torch.float8_e4m3fn))
        if hasattr(torch, "float8_e8m0fnu"):
            samples.append(torch.tensor([1, 2, 3, 4], dtype=torch.uint8).view(torch.float8_e8m0fnu))

        with mock.patch(
            "ctypes.string_at",
            side_effect=AssertionError("ctypes.string_at must not be called"),
        ):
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

    def test_decode_arg_remaps_same_type_device_val(self) -> None:
        session = worker_server._Session(session_id="s-cuda", device=torch.device("cuda", 2))  # pyright: ignore[reportPrivateUsage]
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "device_count", return_value=4),
        ):
            for raw_dev, want_dev in (
                ("", torch.device("cuda", 2)),
                ("cuda", torch.device("cuda", 2)),
                ("cuda:0", torch.device("cuda", 2)),
                ("cpu", torch.device("cpu")),
            ):
                self.assertEqual(
                    worker_server.decode_arg(worker_pb2.OpArg(device_val=raw_dev), session),
                    want_dev,
                )
            with self.assertRaises(ValueError):
                worker_server.decode_arg(worker_pb2.OpArg(device_val="cuda:9"), session)

    def test_non_cpu_cuda_read_only_aliasing(self) -> None:
        meta = torch.device("meta")
        session = worker_server._Session(session_id="s-meta", device=meta)  # pyright: ignore[reportPrivateUsage]
        ro = torch.empty((2, 4), dtype=torch.float32, device=meta)
        mut = torch.empty((2, 4), dtype=torch.float32, device=meta)
        other = torch.empty((2, 4), dtype=torch.float32, device=meta)
        mut_i = torch.empty((2, 4), dtype=torch.int64, device=meta)

        cases: list[tuple[str, list[object], dict[str, object], list[bool]]] = [
            ("aten.add_.Tensor", [mut, ro], {}, [False]),
            ("aten.add", [ro, other], {"out": mut}, [False]),
            ("aten.sort.values", [ro], {"values": mut, "indices": mut_i}, [False, False]),
            ("aten.view.default", [ro, [4, 2]], {}, [True]),
            ("aten.split.Tensor", [ro, 2, 1], {}, [True, True]),
        ]
        for op_name, args, kwargs, want in cases:
            op_fn = worker_server.resolve_op(op_name)
            aliasing = worker_server._reject_read_only_mutation(  # pyright: ignore[reportPrivateUsage]
                op_name, op_fn, args, kwargs, [ro]
            )
            res = worker_server.encode_result(
                op_fn(*args, **kwargs), session, enforce_budget=False, ro_sources=[ro], return_aliasing=aliasing
            )
            got = (
                [item.tensor.read_only for item in res.sequence_val.items]
                if res.WhichOneof("kind") == "sequence_val"
                else [res.tensor.read_only]
            )
            self.assertEqual(got, want, msg=op_name)

        # Mixed multi-output op where only output 0 shares an alias set with the read-only input.
        dual_aliasing = worker_server._reject_read_only_mutation(  # pyright: ignore[reportPrivateUsage]
            "aten._unpack_dual.default", worker_server.resolve_op("aten._unpack_dual.default"), [ro, 0], {}, [ro]
        )
        dual_res = worker_server.encode_result(
            (torch.empty((2, 4), dtype=torch.float32, device=meta), other),
            session,
            enforce_budget=False,
            ro_sources=[ro],
            return_aliasing=dual_aliasing,
        )
        self.assertEqual([item.tensor.read_only for item in dual_res.sequence_val.items], [True, False])

        for op_name, args in [("aten.add_.Tensor", [ro, mut]), ("aten._foreach_add_.Scalar", [[mut, ro], 1.0])]:
            with self.assertRaises(worker_server._ReadOnlyTensorError, msg=op_name):  # pyright: ignore[reportPrivateUsage]
                worker_server._reject_read_only_mutation(  # pyright: ignore[reportPrivateUsage]
                    op_name, worker_server.resolve_op(op_name), args, {}, [ro]
                )

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def run_fn(
            ops: list[worker_pb2.FunctionOp],
            inputs: list[tuple[torch.Tensor, bool]],
            output_slots: list[int],
        ) -> list[bool]:
            compiled = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="fn", num_inputs=len(inputs), ops=ops, output_slots=output_slots
                ),
                meta,
            )
            resident = [worker_memory.ResidentTensor(tensor=t, read_only=r) for t, r in inputs]
            return [e.read_only for e in worker_server.execute_function(compiled, resident)]

        add_ops = [
            worker_pb2.FunctionOp(op="aten.add_.Tensor", args=[slot(0), slot(1)]),
            worker_pb2.FunctionOp(op="aten.add_.Tensor", args=[slot(2), slot(1)]),
        ]
        split_op = worker_pb2.FunctionOp(
            op="aten.split.Tensor",
            args=[slot(0), worker_pb2.OpArg(int_val=2), worker_pb2.OpArg(int_val=1)],
            unpack_outputs=2,
        )
        sort_op = worker_pb2.FunctionOp(
            op="aten.sort.values",
            args=[slot(0)],
            kwargs=[
                worker_pb2.NamedOpArg(name="values", value=slot(1)),
                worker_pb2.NamedOpArg(name="indices", value=slot(2)),
            ],
            unpack_outputs=2,
        )
        self.assertEqual(run_fn(add_ops, [(mut, False), (ro, True)], [3]), [False])
        self.assertEqual(run_fn([split_op], [(ro, True)], [1, 2]), [True, True])
        self.assertEqual(run_fn([sort_op], [(ro, True), (mut, False), (mut_i, False)], [3, 4]), [False, False])

    def test_wrap_package_outputs_alias_index_parity_and_scaling(self) -> None:
        w_base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        sib_base = torch.arange(16, dtype=torch.float32)
        sib_in_ro = sib_base[:8]
        sib_in_shared = sib_base[2:6]
        sib_out = sib_base[8:]

        zero_base = torch.empty(0, dtype=torch.float32)
        zero_sib_base = torch.empty(0, dtype=torch.float32)
        zero_sib_in = zero_sib_base.view(0, 1)
        zero_sib_out = zero_sib_base.view(1, 0)

        meta_ro = torch.empty((2, 4), dtype=torch.float32, device="meta")
        meta_mut = torch.empty((2, 4), dtype=torch.float32, device="meta")
        disjoint_in = torch.ones(4, dtype=torch.float32)

        inputs = [
            worker_memory.ResidentTensor(tensor=w_base, read_only=True, shared_weight_ids=(10,)),
            worker_memory.ResidentTensor(tensor=sib_in_ro, read_only=True, shared_weight_ids=(20,)),
            worker_memory.ResidentTensor(tensor=sib_in_shared, read_only=False, shared_weight_ids=(21,)),
            worker_memory.ResidentTensor(tensor=zero_base, read_only=True, shared_weight_ids=(30,)),
            worker_memory.ResidentTensor(tensor=zero_sib_in, read_only=True, shared_weight_ids=(40,)),
            worker_memory.ResidentTensor(tensor=meta_ro, read_only=True, shared_weight_ids=(50,)),
            worker_memory.ResidentTensor(tensor=disjoint_in, read_only=False, shared_weight_ids=()),
        ]
        raw_outputs = [
            torch.zeros(4, dtype=torch.float32),  # disjoint fresh tensor
            w_base,  # direct identity passthrough
            w_base.t(),  # transpose view sharing storage and _base
            w_base.as_strided((2, 2), (2, 1), storage_offset=4),  # strided offset view
            w_base[1:1],  # zero-numel slice with non-zero backing storage
            sib_out,  # sibling view merging multiple inputs on the same backing storage
            zero_base,  # zero-byte identity passthrough
            zero_base.view(0, 1),  # zero-byte view of input base
            zero_sib_out,  # zero-byte sibling view sharing _base
            torch.empty(0, dtype=torch.float32),  # unrelated zero-byte tensor
            meta_ro,  # non-CPU/CUDA identity passthrough
            meta_ro.view(4, 2),  # non-CPU/CUDA view with static alias hint
            meta_ro.view(8),  # non-CPU/CUDA view without static alias hint
            meta_mut,  # non-CPU/CUDA disjoint tensor
        ]
        output_input_aliases: tuple[frozenset[int], ...] = tuple(
            frozenset({5}) if i == 11 else frozenset() for i in range(len(raw_outputs))
        )

        got = worker_server._wrap_package_outputs(  # pyright: ignore[reportPrivateUsage]
            "parity_fn", len(raw_outputs), raw_outputs, inputs, output_input_aliases
        )
        ro_tensors = [entry.tensor for entry in inputs if entry.read_only]
        shared_sources = [(entry.tensor, entry.shared_weight_ids) for entry in inputs if entry.shared_weight_ids]
        for out_idx, (res, out_t) in enumerate(zip(got, raw_outputs, strict=True)):
            alias_indices = output_input_aliases[out_idx]
            ref_ro = any(inputs[in_idx].read_only for in_idx in alias_indices) or (
                worker_server._aliases_read_only(  # pyright: ignore[reportPrivateUsage]
                    out_t, ro_tensors, op_may_alias=False
                )
            )
            ref_sids: list[int] = []
            for in_idx in sorted(alias_indices):
                for sid in inputs[in_idx].shared_weight_ids:
                    if sid not in ref_sids:
                        ref_sids.append(sid)
            for sid in worker_server._aliased_shared_ids(  # pyright: ignore[reportPrivateUsage]
                out_t, shared_sources, op_may_alias=False
            ):
                if sid not in ref_sids:
                    ref_sids.append(sid)
            self.assertEqual(res.read_only, ref_ro, msg=f"read_only mismatch at output[{out_idx}]")
            self.assertEqual(res.shared_weight_ids, tuple(ref_sids), msg=f"shared_weight_ids mismatch at output[{out_idx}]")

        # Verify key semantics explicitly, including the all-mutable fast path.
        self.assertEqual((got[0].read_only, got[0].shared_weight_ids), (False, ()))
        self.assertEqual((got[3].read_only, got[3].shared_weight_ids), (True, (10,)))
        self.assertEqual((got[4].read_only, got[4].shared_weight_ids), (True, (10,)))
        self.assertEqual((got[5].read_only, got[5].shared_weight_ids), (True, (20, 21)))
        self.assertEqual((got[8].read_only, got[8].shared_weight_ids), (True, (40,)))
        self.assertEqual((got[9].read_only, got[9].shared_weight_ids), (False, ()))
        self.assertEqual((got[10].read_only, got[10].shared_weight_ids), (True, (50,)))
        self.assertEqual((got[11].read_only, got[11].shared_weight_ids), (True, (50,)))
        self.assertEqual((got[12].read_only, got[12].shared_weight_ids), (False, ()))

        mut_only = worker_server._wrap_package_outputs(  # pyright: ignore[reportPrivateUsage]
            "mut_only", 1, [disjoint_in], [worker_memory.ResidentTensor(tensor=disjoint_in)]
        )
        self.assertEqual((mut_only[0].read_only, mut_only[0].shared_weight_ids), (False, ()))

        # Exercise a 7B-scale LoRA forward shape with 350 read-only shared inputs and 300 outputs.
        scale_inputs = [
            worker_memory.ResidentTensor(
                tensor=torch.empty(64, dtype=torch.float32),
                read_only=True,
                shared_weight_ids=(i + 1,),
            )
            for i in range(350)
        ]
        scale_outputs: list[torch.Tensor] = [torch.empty(64, dtype=torch.float32) for _ in range(280)]
        scale_outputs.extend(scale_inputs[i].tensor for i in range(10))
        scale_outputs.extend(scale_inputs[10 + i].tensor[4:20] for i in range(10))

        # Warm up and verify wrapped outputs, then assert O(N+M) latency well below quadratic cost.
        wrapped = worker_server._wrap_package_outputs(  # pyright: ignore[reportPrivateUsage]
            "aot_forward_scale", len(scale_outputs), scale_outputs, scale_inputs
        )
        self.assertTrue(all(not e.read_only and not e.shared_weight_ids for e in wrapped[:280]))
        for i in range(20):
            self.assertTrue(wrapped[280 + i].read_only)
            self.assertEqual(wrapped[280 + i].shared_weight_ids, (i + 1,))

        best_ms = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            worker_server._wrap_package_outputs(  # pyright: ignore[reportPrivateUsage]
                "aot_forward_scale", len(scale_outputs), scale_outputs, scale_inputs
            )
            best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
        self.assertLess(best_ms, 50.0, msg=f"_wrap_package_outputs took {best_ms:.2f} ms for 350x300")

        # Verify many distinct shared-weight IDs on one backing storage merge in linear time.
        shared_buf = torch.empty(1024, dtype=torch.float32)
        shared_views = [
            worker_memory.ResidentTensor(
                tensor=shared_buf[i : i + 2],
                read_only=True,
                shared_weight_ids=(i + 1,),
            )
            for i in range(500)
        ]
        merged_res = worker_server._wrap_package_outputs(  # pyright: ignore[reportPrivateUsage]
            "shared_storage_merge", 1, [shared_buf[500:504]], shared_views
        )
        self.assertTrue(merged_res[0].read_only)
        self.assertEqual(merged_res[0].shared_weight_ids, tuple(range(1, 501)))


def _mutated_carry_while_loop_req(
    name: str, *, session_id: str = "", bound_limit_handle: int = 1
) -> worker_pb2.DefineFunctionRequest:
    arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
    cond = worker_pb2.FunctionSubgraph(
        num_inputs=5,
        ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=4)])],
        output_slots=[5],
    )
    body = worker_pb2.FunctionSubgraph(
        num_inputs=5,
        ops=[
            op(op="aten.unsqueeze.default", args=[arg(value_slot=0), arg(int_val=0)]),
            op(op="aten.unsqueeze.default", args=[arg(value_slot=1), arg(int_val=1)]),
            op(
                op="aten.index_copy_.default",
                args=[arg(value_slot=2), arg(int_val=1), arg(value_slot=5), arg(value_slot=6)],
            ),
            op(
                op="aten.index_copy_.default",
                args=[arg(value_slot=3), arg(int_val=1), arg(value_slot=5), arg(value_slot=6)],
            ),
            op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
        ],
        output_slots=[9, 10, 7],
    )
    return worker_pb2.DefineFunctionRequest(
        session_id=session_id,
        name=name,
        num_inputs=4,
        bound_input_handles=[bound_limit_handle],
        ops=[
            op(
                while_loop=worker_pb2.WhileLoopOp(
                    cond=cond, body=body, carried_slots=[0, 1, 2], invariant_slots=[3, 4]
                )
            )
        ],
        output_slots=[5, 6, 7],
        compile=True,
        compile_mode="reduce-overhead",
    )


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerServicerGRPC(unittest.TestCase):
    """Tests TensorWorkerServicer over a loopback gRPC channel."""

    _pkg_tmp: tempfile.TemporaryDirectory[str]
    package_dir: str
    server: grpc.Server
    servicer: worker_server.TensorWorkerServicer
    channel: grpc.Channel
    stub: worker_pb2_grpc.TensorWorkerStub
    health_stub: health_pb2_grpc.HealthStub

    def setUp(self) -> None:
        self._pkg_tmp = tempfile.TemporaryDirectory()
        self.package_dir = self._pkg_tmp.name
        self.server, self.servicer = worker_server.create_server(
            device="cpu",
            keep_alive_s=0,
            package_dir=self.package_dir,
        )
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
        self._pkg_tmp.cleanup()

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

    def test_create_session_device_properties(self) -> None:
        cpu_sess = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"))
        self.assertFalse(cpu_sess.HasField("device_properties"))

        l4_total = 24 * 1024**3
        l4_free = 18 * 1024**3
        l4_l2 = 48 * 1024**2
        fake_props = types.SimpleNamespace(
            name="NVIDIA L4",
            major=8,
            minor=9,
            total_memory=l4_total,
            multi_processor_count=58,
            memory_clock_rate=6251000,
            memory_bus_width=192,
            clock_rate=2040000,
            L2_cache_size=l4_l2,
            is_integrated=False,
            warp_size=32,
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "device_count", return_value=1),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props) as mock_props,
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(l4_free, l4_total)) as mock_mem,
        ):
            cuda_sess = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda"))
        mock_props.assert_called_once_with(torch.device("cuda", 0))
        mock_mem.assert_called_once_with(torch.device("cuda", 0))
        self.assertEqual(cuda_sess.device, "cuda:0")
        self.assertTrue(cuda_sess.HasField("device_properties"))
        dp = cuda_sess.device_properties
        self.assertEqual(dp.name, "NVIDIA L4")
        self.assertEqual((dp.major, dp.minor), (8, 9))
        self.assertEqual(dp.total_memory_bytes, l4_total)
        self.assertEqual(dp.free_memory_bytes, l4_free)
        self.assertEqual(dp.multi_processor_count, 58)
        self.assertEqual(dp.memory_clock_rate_khz, 6251000)
        self.assertEqual(dp.memory_bus_width_bits, 192)
        self.assertEqual(dp.clock_rate_khz, 2040000)
        self.assertEqual(dp.l2_cache_size_bytes, l4_l2)
        self.assertFalse(dp.is_integrated)
        self.assertEqual(dp.warp_size, 32)

        # Missing version-dependent attributes and mem_get_info errors fall back to 0/False.
        minimal_props = types.SimpleNamespace(name="Minimal GPU", major=9, minor=0, total_memory=l4_total)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "device_count", return_value=1),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=minimal_props),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError("no driver")),
        ):
            min_sess = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda"))
        mdp = min_sess.device_properties
        self.assertEqual(mdp.name, "Minimal GPU")
        self.assertEqual(mdp.free_memory_bytes, 0)
        self.assertEqual(mdp.memory_clock_rate_khz, 0)
        self.assertEqual(mdp.memory_bus_width_bits, 0)
        self.assertEqual(mdp.clock_rate_khz, 0)
        self.assertEqual(mdp.l2_cache_size_bytes, 0)
        self.assertFalse(mdp.is_integrated)
        self.assertEqual(mdp.warp_size, 0)

        # A failing get_device_properties call must abort without leaking a session.
        active_before = self.stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest()).active_sessions
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "device_count", return_value=1),
            mock.patch.object(
                torch.cuda, "get_device_properties", side_effect=RuntimeError("cuda query failed")
            ),
        ):
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda"))
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        active_after = self.stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest()).active_sessions
        self.assertEqual(active_after, active_before)

        self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=min_sess.session_id))
        self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=cuda_sess.session_id))
        self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=cpu_sess.session_id))

    def test_create_session_preserves_default_device_index(self) -> None:
        fake_props = types.SimpleNamespace(name="NVIDIA L4", major=8, minor=9, total_memory=24 * 1024**3)
        srv, svc = worker_server.create_server(max_workers=2, device="cuda:2", keep_alive_s=0)
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        ch = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(ch)
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_device", return_value=0),
                mock.patch.object(torch.cuda, "device_count", return_value=4),
                mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
                mock.patch.object(torch.cuda, "mem_get_info", return_value=(16 * 1024**3, 24 * 1024**3)),
                mock.patch.object(torch.cuda, "empty_cache"),
            ):
                for req_dev, want_dev in (
                    ("cuda", "cuda:2"),
                    ("CUDA", "cuda:2"),
                    ("cpu", "cpu"),
                    ("cuda:0", "cuda:0"),
                ):
                    resp = stub.CreateSession(worker_pb2.CreateSessionRequest(device=req_dev))
                    self.assertEqual(resp.device, want_dev)
                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=resp.session_id))
                local_sid, local_dev = svc.open_session("cuda")
                self.assertEqual(local_dev, torch.device("cuda", 2))
                svc.close_session_local(local_sid)
        finally:
            ch.close()
            srv.stop(grace=1)
            svc.close()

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
            session.clear_tensors()

        t_put.join(timeout=5.0)
        self.assertEqual(put_codes, [grpc.StatusCode.NOT_FOUND])
        self.assertEqual(len(session.tensor_handles()), 0)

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

            tensors_before = len(session.tensor_handles())
            call_resp = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=def_resp.handle, input_handles=[h_a, h_w]
                )
            )
            self.assertEqual(len(call_resp.outputs), 2)
            # Only the 2 declared outputs enter the session; intermediates do not leak.
            self.assertEqual(len(session.tensor_handles()), tensors_before + 2)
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

        self.assertEqual(len(session.tensor_handles()), 0)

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
        # 3 inputs + 2 outputs; h_stale was freed and no intermediates entered the session.
        self.assertEqual(len(session.tensor_handles()), 5)
        self.assertNotIn(h_stale, session.tensor_handles())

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
        self.assertEqual(len(session.tensor_handles()), 0)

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

        tensors_before = set(session.tensor_handles())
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

        self.assertEqual(set(session.tensor_handles()), tensors_before)
        self.assertEqual(session.next_handle, next_handle_before)

    def test_op_graph_function_slot_meta_validation(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        ops = [
            worker_pb2.FunctionOp(
                op="aten.max.dim", args=[slot(0), worker_pb2.OpArg(int_val=1)], unpack_outputs=2
            ),
            worker_pb2.FunctionOp(op="aten.sum.default", args=[slot(1)]),
        ]

        # Omitting slot_meta remains accepted.
        omitted_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid, name="omitted_meta", num_inputs=1, ops=ops, output_slots=[3]
            )
        ).handle
        omitted_fn = session.functions[omitted_h]
        self.assertIsInstance(omitted_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert isinstance(omitted_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(omitted_fn.slot_meta, ())

        # Valid slot_meta covers tensor, 0-D scalar, 0-size dim, unpacked outputs, and untyped slot.
        valid_meta = [
            worker_pb2.SlotMeta(shape=[0, 4], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[0], dtype="bfloat16"),
            worker_pb2.SlotMeta(),
            worker_pb2.SlotMeta(shape=[], dtype="bfloat16"),
        ]
        typed_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="typed_meta",
                num_inputs=1,
                ops=ops,
                output_slots=[3],
                slot_meta=valid_meta,
            )
        ).handle
        typed_fn = session.functions[typed_h]
        self.assertIsInstance(typed_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert isinstance(typed_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(
            typed_fn.slot_meta,
            (
                worker_server._SlotMeta(shape=(0, 4), dtype=torch.bfloat16),  # pyright: ignore[reportPrivateUsage]
                worker_server._SlotMeta(shape=(0,), dtype=torch.bfloat16),  # pyright: ignore[reportPrivateUsage]
                None,
                worker_server._SlotMeta(shape=(), dtype=torch.bfloat16),  # pyright: ignore[reportPrivateUsage]
            ),
        )
        # CallFunction runs with runtime shapes independent of advisory slot_meta.
        h_in = self._put_tensor(sid, torch.tensor([[1.0, 3.0], [2.0, 4.0]], dtype=torch.bfloat16)).handle
        call_resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=typed_h, input_handles=[h_in])
        )
        self.assertEqual(float(self._get_tensor(sid, call_resp.outputs[0].handle).item()), 7.0)

        fn_count_before = len(session.functions)
        next_fn_before = session.next_function_handle
        bad_cases: list[tuple[str, list[worker_pb2.SlotMeta]]] = [
            ("wrong length", valid_meta[:-1]),
            ("unknown dtype", [worker_pb2.SlotMeta(shape=[2, 4], dtype="float99"), *valid_meta[1:]]),
            ("negative dim", [worker_pb2.SlotMeta(shape=[2, -1], dtype="float32"), *valid_meta[1:]]),
            ("shape without dtype", [worker_pb2.SlotMeta(shape=[2, 4]), *valid_meta[1:]]),
        ]
        for case, bad_meta in bad_cases:
            with self.assertRaises(grpc.RpcError, msg=case) as ctx:
                self.stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid, num_inputs=1, ops=ops, output_slots=[3], slot_meta=bad_meta
                    )
                )
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT, msg=case)
        self.assertEqual(len(session.functions), fn_count_before)
        self.assertEqual(session.next_function_handle, next_fn_before)

    def test_op_graph_function_provenance_validation_and_cache_sharing(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        base_ops = [
            worker_pb2.FunctionOp(op="aten.add.Scalar", args=[slot(0), worker_pb2.OpArg(float_val=1.0)]),
            worker_pb2.FunctionOp(op="aten.relu.default", args=[slot(1)]),
        ]

        # Existing callers omitting provenance remain accepted and share cache keys.
        h_plain = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid, name="plain", num_inputs=1, ops=base_ops, output_slots=[2], compile=True
            )
        ).handle
        fn_plain = session.functions[h_plain]
        assert isinstance(fn_plain, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(fn_plain.provenance)
        self.assertEqual([op.provenance_id for op in fn_plain.ops], [0, 0])

        prov_a = worker_pb2.FunctionProvenance(
            module_paths=["layers.0", "layers.0.mlp"],
            module_types=["DecoderLayer", "MLP"],
            source_locations=["model.py:42", "model.py:43"],
            modules=[
                worker_pb2.ModuleScope(parent_id=0, path_id=1, type_id=1),
                worker_pb2.ModuleScope(parent_id=1, path_id=2, type_id=2),
            ],
            entries=[
                worker_pb2.OpProvenance(module_id=1, source_id=1),
                worker_pb2.OpProvenance(module_id=2, source_id=2),
            ],
        )
        ops_a = [
            worker_pb2.FunctionOp(
                op="aten.add.Scalar", args=[slot(0), worker_pb2.OpArg(float_val=1.0)], provenance_id=1
            ),
            worker_pb2.FunctionOp(op="aten.relu.default", args=[slot(1)], provenance_id=2),
        ]
        prov_b = worker_pb2.FunctionProvenance(
            module_paths=["other.block"],
            module_types=["OtherBlock"],
            source_locations=["other.py:99"],
            modules=[worker_pb2.ModuleScope(parent_id=0, path_id=1, type_id=1)],
            entries=[worker_pb2.OpProvenance(module_id=1, source_id=1)],
        )
        ops_b = [
            worker_pb2.FunctionOp(
                op="aten.add.Scalar", args=[slot(0), worker_pb2.OpArg(float_val=1.0)], provenance_id=1
            ),
            worker_pb2.FunctionOp(op="aten.relu.default", args=[slot(1)], provenance_id=1),
        ]

        cache = self.servicer._compiled_graph_cache  # pyright: ignore[reportPrivateUsage]
        cache_size_after_plain = len(cache)
        h_a = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="prov_a",
                num_inputs=1,
                ops=ops_a,
                output_slots=[2],
                compile=True,
                provenance=prov_a,
            )
        ).handle
        h_b = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="prov_b",
                num_inputs=1,
                ops=ops_b,
                output_slots=[2],
                compile=True,
                provenance=prov_b,
            )
        ).handle
        fn_a = session.functions[h_a]
        fn_b = session.functions[h_b]
        assert isinstance(fn_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn_b, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert fn_a.provenance is not None
        self.assertEqual(fn_a.provenance.module_paths, ("layers.0", "layers.0.mlp"))
        self.assertEqual(fn_a.provenance.module_types, ("DecoderLayer", "MLP"))
        self.assertEqual(fn_a.provenance.source_locations, ("model.py:42", "model.py:43"))
        self.assertEqual([op.provenance_id for op in fn_a.ops], [1, 2])
        # Provenance must not affect compiled-graph cache keys or shareability.
        self.assertEqual(
            worker_server._compiled_graph_cache_key(fn_plain, torch.device("cpu")),  # pyright: ignore[reportPrivateUsage]
            worker_server._compiled_graph_cache_key(fn_a, torch.device("cpu")),  # pyright: ignore[reportPrivateUsage]
        )
        self.assertEqual(
            worker_server._compiled_graph_cache_key(fn_a, torch.device("cpu")),  # pyright: ignore[reportPrivateUsage]
            worker_server._compiled_graph_cache_key(fn_b, torch.device("cpu")),  # pyright: ignore[reportPrivateUsage]
        )
        self.assertEqual(len(cache), cache_size_after_plain)

        h_in = self._put_tensor(sid, torch.tensor([-2.0, 0.5, 3.0])).handle
        out_plain = self._get_tensor(
            sid,
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=h_plain, input_handles=[h_in])
            ).outputs[0].handle,
        )
        out_a = self._get_tensor(
            sid,
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=h_a, input_handles=[h_in])
            ).outputs[0].handle,
        )
        torch.testing.assert_close(out_a, out_plain)

        fn_count_before = len(session.functions)
        next_fn_before = session.next_function_handle
        bad_reqs: list[tuple[str, worker_pb2.DefineFunctionRequest]] = [
            (
                "op provenance_id without table",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid, num_inputs=1, ops=ops_a, output_slots=[2]
                ),
            ),
            (
                "op provenance_id out of range",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Scalar",
                            args=[slot(0), worker_pb2.OpArg(float_val=1.0)],
                            provenance_id=3,
                        ),
                        base_ops[1],
                    ],
                    output_slots=[2],
                    provenance=prov_a,
                ),
            ),
            (
                "module parent_id self-cycle",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=base_ops,
                    output_slots=[2],
                    provenance=worker_pb2.FunctionProvenance(
                        modules=[worker_pb2.ModuleScope(parent_id=1)]
                    ),
                ),
            ),
            (
                "module path_id out of range",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=base_ops,
                    output_slots=[2],
                    provenance=worker_pb2.FunctionProvenance(
                        modules=[worker_pb2.ModuleScope(path_id=1)]
                    ),
                ),
            ),
            (
                "module type_id out of range",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=base_ops,
                    output_slots=[2],
                    provenance=worker_pb2.FunctionProvenance(
                        modules=[worker_pb2.ModuleScope(type_id=1)]
                    ),
                ),
            ),
            (
                "entry module_id out of range",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=base_ops,
                    output_slots=[2],
                    provenance=worker_pb2.FunctionProvenance(
                        entries=[worker_pb2.OpProvenance(module_id=1)]
                    ),
                ),
            ),
            (
                "entry source_id out of range",
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    ops=base_ops,
                    output_slots=[2],
                    provenance=worker_pb2.FunctionProvenance(
                        entries=[worker_pb2.OpProvenance(source_id=1)]
                    ),
                ),
            ),
        ]
        for case, bad_req in bad_reqs:
            with self.assertRaises(grpc.RpcError, msg=case) as ctx:
                self.stub.DefineFunction(bad_req)
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT, msg=case)

        self.assertEqual(len(session.functions), fn_count_before)
        self.assertEqual(session.next_function_handle, next_fn_before)

    @testutil.gpu_test
    def test_define_function_fused_add_rmsnorm_equivalence(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        server, servicer = worker_server.create_server(max_workers=1, device=device, keep_alive_s=0)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device=device)).session_id

            def slot(idx: int) -> worker_pb2.OpArg:
                return worker_pb2.OpArg(value_slot=idx)

            def put(t: torch.Tensor) -> int:
                return int(
                    stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=sid,
                            shape=list(t.shape),
                            dtype=worker_server.dtype_to_name(t.dtype),
                            data=worker_server.tensor_to_bytes(t),
                        )
                    ).tensor.handle
                )

            def get(handle: int) -> torch.Tensor:
                resp = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
                return worker_server.bytes_to_tensor(
                    resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu")
                )

            gen = torch.Generator(device="cpu").manual_seed(17)
            for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
                dtype_name = worker_server.dtype_to_name(dtype)
                x = torch.randn((4, 32), generator=gen, dtype=torch.float32).to(dtype)
                res = torch.randn((4, 32), generator=gen, dtype=torch.float32).to(dtype)
                w = (1.0 + 0.1 * torch.randn((32,), generator=gen, dtype=torch.float32)).to(dtype)
                handles = [put(x), put(res), put(w)]
                t_meta = worker_pb2.SlotMeta(shape=[4, 32], dtype=dtype_name)
                w_meta = worker_pb2.SlotMeta(shape=[32], dtype=dtype_name)
                slot_meta = [t_meta, t_meta, w_meta, t_meta, t_meta, t_meta]

                aten_fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name=f"aten_add_rmsnorm_{dtype_name}",
                        num_inputs=3,
                        ops=[
                            worker_pb2.FunctionOp(op="aten.add.Tensor", args=[slot(0), slot(1)]),
                            worker_pb2.FunctionOp(
                                op="aten.rms_norm.default",
                                args=[
                                    slot(3),
                                    worker_pb2.OpArg(
                                        sequence_val=worker_pb2.OpArgList(
                                            items=[worker_pb2.OpArg(int_val=32)]
                                        )
                                    ),
                                    slot(2),
                                    worker_pb2.OpArg(float_val=1e-6),
                                ],
                            ),
                            worker_pb2.FunctionOp(op="aten.mul.Tensor", args=[slot(4), slot(3)]),
                        ],
                        output_slots=[4, 3, 5],
                        slot_meta=slot_meta,
                    )
                )
                fused_fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name=f"fused_add_rmsnorm_{dtype_name}",
                        num_inputs=3,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="vxpu.fused_add_rmsnorm.default",
                                args=[slot(0), slot(1), slot(2), worker_pb2.OpArg(float_val=1e-6)],
                                unpack_outputs=2,
                            ),
                            worker_pb2.FunctionOp(op="aten.mul.Tensor", args=[slot(3), slot(4)]),
                        ],
                        output_slots=[3, 4, 5],
                        slot_meta=slot_meta,
                    )
                )
                aten_outs = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=aten_fn.handle, input_handles=handles
                    )
                ).outputs
                fused_outs = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fused_fn.handle, input_handles=handles
                    )
                ).outputs
                self.assertEqual(len(aten_outs), 3)
                self.assertEqual(len(fused_outs), 3)
                for idx in range(3):
                    torch.testing.assert_close(
                        get(fused_outs[idx].handle), get(aten_outs[idx].handle), atol=atol, rtol=rtol
                    )
            stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_read_only_spill_aliasing_and_function_enforcement(self) -> None:
        w = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        with session.lock:
            h_w = session.store_tensor(w.clone(), read_only=True).handle
        h_mut = self._put_tensor(sid, torch.zeros((2, 4), dtype=torch.float32)).handle

        # Read-only protection must survive a disk spill and fault-in cycle.
        self.assertGreaterEqual(self.servicer.spill_session(sid, to_disk=True), 1)
        self.assertEqual(self.servicer.memory.handle_tier(sid, h_w), worker_memory.Tier.DISK)

        def th(handle: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(tensor_handle=handle)

        def run_op(
            op: str,
            args: list[worker_pb2.OpArg],
            kwargs: list[worker_pb2.NamedOpArg] | None = None,
        ) -> worker_pb2.OpResult:
            return self.stub.RunOp(
                worker_pb2.RunOpRequest(session_id=sid, op=op, args=args, kwargs=kwargs or [])
            ).result

        def assert_rejected(label: str, call: Callable[[], object]) -> None:
            with self.assertRaises(grpc.RpcError, msg=label) as ctx:
                call()
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION, msg=label)

        # Reject mutation bypasses through the out keyword argument and aten.set_.
        assert_rejected(
            "aten.add.out kwarg",
            lambda: run_op(
                "aten.add.out",
                [th(h_mut), th(h_mut)],
                [worker_pb2.NamedOpArg(name="out", value=th(h_w))],
            ),
        )
        assert_rejected(
            "aten.set_",
            lambda: run_op("aten.set_.source_Tensor", [th(h_mut), th(h_w)]),
        )

        # Aliased views inherit read-only protection and reject in-place mutation.
        slice_meta = run_op(
            "aten.slice.Tensor",
            [th(h_w), worker_pb2.OpArg(int_val=1), worker_pb2.OpArg(int_val=0), worker_pb2.OpArg(int_val=2)],
        ).tensor
        self.assertTrue(slice_meta.read_only)
        assert_rejected("mutate slice view", lambda: run_op("aten.zero_.default", [th(slice_meta.handle)]))

        # CallFunction rejects mutating a view slot and marks returned views read-only.
        transpose_op = worker_pb2.FunctionOp(
            op="aten.transpose.int",
            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(int_val=0), worker_pb2.OpArg(int_val=1)],
        )
        mutate_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="mutate_view",
                num_inputs=1,
                ops=[
                    transpose_op,
                    worker_pb2.FunctionOp(op="aten.zero_.default", args=[worker_pb2.OpArg(value_slot=1)]),
                ],
                output_slots=[2],
            )
        ).handle
        assert_rejected(
            "CallFunction mutate view",
            lambda: self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=mutate_fn, input_handles=[h_w])
            ),
        )

        # CallFunction rejects direct and view-mediated read-only writes without altering mutable inputs.
        h_mut_derived = run_op("aten.add.Scalar", [th(h_mut), worker_pb2.OpArg(float_val=0.0)]).tensor.handle
        mut_ver_before = self.servicer.memory.handle_versions(sid, [h_mut_derived])
        self.assertIsNotNone(
            self.servicer.memory._entries[(sid, h_mut_derived)].lineage  # pyright: ignore[reportPrivateUsage]
        )
        add_mut_op = worker_pb2.FunctionOp(
            op="aten.add_.Scalar",
            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
        )
        ro_mutation_graphs = [
            (
                "mutate_two",
                [
                    add_mut_op,
                    worker_pb2.FunctionOp(op="aten.zero_.default", args=[worker_pb2.OpArg(value_slot=1)]),
                ],
            ),
            (
                "mutate_two_via_view",
                [
                    add_mut_op,
                    worker_pb2.FunctionOp(
                        op="aten.transpose.int",
                        args=[
                            worker_pb2.OpArg(value_slot=1),
                            worker_pb2.OpArg(int_val=0),
                            worker_pb2.OpArg(int_val=1),
                        ],
                    ),
                    worker_pb2.FunctionOp(op="aten.zero_.default", args=[worker_pb2.OpArg(value_slot=3)]),
                ],
            ),
            (
                "mutate_two_via_split",
                [
                    add_mut_op,
                    worker_pb2.FunctionOp(
                        op="aten.split.Tensor",
                        args=[
                            worker_pb2.OpArg(value_slot=1),
                            worker_pb2.OpArg(int_val=2),
                            worker_pb2.OpArg(int_val=1),
                        ],
                        unpack_outputs=2,
                    ),
                    worker_pb2.FunctionOp(op="aten.zero_.default", args=[worker_pb2.OpArg(value_slot=4)]),
                ],
            ),
        ]
        for fn_name, ops in ro_mutation_graphs:
            bad_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid, name=fn_name, num_inputs=2, ops=ops, output_slots=[2]
                )
            ).handle
            assert_rejected(
                f"CallFunction {fn_name}",
                lambda: self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=bad_fn, input_handles=[h_mut_derived, h_w]
                    )
                ),
            )
            self.assertEqual(self.servicer.memory.handle_versions(sid, [h_mut_derived]), mut_ver_before)
            self.assertIsNotNone(
                self.servicer.memory._entries[(sid, h_mut_derived)].lineage  # pyright: ignore[reportPrivateUsage]
            )
            self.assertTrue(torch.equal(self._get_tensor(sid, h_mut_derived), torch.zeros_like(w)))

        view_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid, name="return_view", num_inputs=1, ops=[transpose_op], output_slots=[1]
            )
        ).handle
        fn_view = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=view_fn, input_handles=[h_w])
        ).outputs[0]
        self.assertTrue(fn_view.read_only)
        assert_rejected("mutate CallFunction view", lambda: run_op("aten.zero_.default", [th(fn_view.handle)]))

        # Cloning produces a mutable copy without disturbing the read-only source.
        clone_meta = run_op("aten.clone.default", [th(h_w)]).tensor
        self.assertFalse(clone_meta.read_only)
        run_op("aten.zero_.default", [th(clone_meta.handle)])
        self.assertTrue(torch.equal(self._get_tensor(sid, clone_meta.handle), torch.zeros_like(w)))
        self.assertTrue(torch.equal(self._get_tensor(sid, h_w), w))

    def test_get_session_stats_functions_occupancy_and_errors(self) -> None:
        with self.assertRaises(grpc.RpcError) as missing_ctx:
            self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id="unknown"))
        self.assertEqual(missing_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        other_sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        self._put_tensor(other_sid, torch.ones((8,), dtype=torch.float32))

        h_a = self._put_tensor(sid, torch.ones((4,), dtype=torch.float32)).handle
        h_b = self._put_tensor(sid, torch.full((4,), 2.0, dtype=torch.float32)).handle
        # An aliased slice view adds a live handle without double-counting device bytes.
        h_view = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.slice.Tensor",
                args=[
                    worker_pb2.OpArg(tensor_handle=h_a),
                    worker_pb2.OpArg(int_val=0),
                    worker_pb2.OpArg(int_val=0),
                    worker_pb2.OpArg(int_val=2),
                ],
            )
        ).result.tensor.handle

        def tier_map(resp: worker_pb2.GetSessionStatsResponse) -> dict[str, tuple[int, int]]:
            return {t.tier: (t.handle_count, t.bytes) for t in resp.tiers}

        occ = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual([t.tier for t in occ.tiers], ["device", "host", "disk", "blob", "dropped"])
        self.assertEqual(occ.live_tensors, 3)
        self.assertEqual(tier_map(occ)["device"], (3, 32))

        self.assertEqual(self.servicer.spill_session(sid, to_disk=False), 1)
        self.assertEqual(
            tier_map(self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid)))["host"],
            (1, 16),
        )
        self.assertEqual(self.servicer.spill_session(sid, to_disk=True), 1)
        self.assertEqual(
            tier_map(self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid)))["disk"],
            (1, 16),
        )

        f_add = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="add_pair",
                num_inputs=2,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add.Tensor",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                    )
                ],
                output_slots=[2],
            )
        ).handle
        f_unused = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid, name="unused_id", num_inputs=1, ops=[], output_slots=[0]
            )
        ).handle

        for _ in range(2):
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=f_add, input_handles=[h_a, h_b])
            )
        # Execution-time shape mismatch fails after OpTimer starts and must not count.
        with self.assertRaises(grpc.RpcError) as bad_call:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=f_add, input_handles=[h_a, h_view]
                )
            )
        self.assertEqual(bad_call.exception.code(), grpc.StatusCode.INTERNAL)

        after_calls = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual(after_calls.live_functions, 2)
        self.assertEqual(after_calls.live_tensors, 5)
        self.assertEqual([f.handle for f in after_calls.functions], [f_add, f_unused])
        add_info = after_calls.functions[0]
        self.assertEqual((add_info.name, add_info.call_count, add_info.freed), ("add_pair", 2, False))
        self.assertGreaterEqual(add_info.total_ms, 0.0)
        self.assertAlmostEqual(add_info.mean_ms, add_info.total_ms / 2.0, places=9)
        self.assertEqual(after_calls.functions[1].call_count, 0)

        # Repeated reads without intervening calls must not double-count.
        repeat = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual((repeat.functions[0].call_count, repeat.functions[0].total_ms), (2, add_info.total_ms))

        # A RuntimeError while draining in commit_call rolls back newly created output handles.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        with mock.patch.object(session.stats, "commit_call", side_effect=RuntimeError("cuda fault")):
            with self.assertRaises(grpc.RpcError) as drain_err:
                self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(session_id=sid, handle=f_add, input_handles=[h_a, h_b])
                )
        self.assertEqual(drain_err.exception.code(), grpc.StatusCode.INTERNAL)
        after_err = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual((after_err.live_tensors, after_err.functions[0].call_count), (5, 2))

        # Freeing functions keeps called stats (marked freed) and drops uncalled entries cleanly.
        self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[f_add, f_unused, 9999])
        )
        after_free = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual(after_free.live_functions, 0)
        self.assertEqual([(f.handle, f.call_count, f.freed) for f in after_free.functions], [(f_add, 2, True)])

        self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        with self.assertRaises(grpc.RpcError) as closed_ctx:
            self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        self.assertEqual(closed_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

    def test_get_session_stats_separates_compile_ms_from_warm_latency(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        ops = [
            worker_pb2.FunctionOp(
                op="aten.add.Tensor",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
            ),
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=2), worker_pb2.OpArg(float_val=0.5)],
            ),
        ]
        h_a = self._put_tensor(sid, torch.ones((4,), dtype=torch.float32)).handle
        h_b = self._put_tensor(sid, torch.full((4,), 2.0, dtype=torch.float32)).handle

        # 1. Eager (uncompiled) function: compile_ms == 0, warm stats match total stats.
        eager_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="eager_add_scale",
                num_inputs=2,
                ops=ops,
                output_slots=[3],
            )
        ).handle
        for _ in range(3):
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=eager_fn, input_handles=[h_a, h_b]
                )
            )
        eager_stats = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid)
            ).functions
        }[eager_fn]
        self.assertEqual(eager_stats.call_count, 3)
        self.assertEqual(eager_stats.compile_ms, 0.0)
        self.assertEqual(eager_stats.warm_call_count, 3)
        self.assertAlmostEqual(eager_stats.warm_total_ms, eager_stats.total_ms, places=9)
        self.assertAlmostEqual(eager_stats.warm_mean_ms, eager_stats.mean_ms, places=9)

        # 2. Compiled function invoked multiple times: cold first call goes into
        #    compile_ms, subsequent warm calls populate warm_* unpolluted by cold latency.
        compiled_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="compiled_add_scale",
                num_inputs=2,
                ops=ops,
                output_slots=[3],
                compile=True,
            )
        ).handle

        # Cold compiling call (1st invocation).
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid, handle=compiled_fn, input_handles=[h_a, h_b]
            )
        )
        after_cold = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid)
            ).functions
        }[compiled_fn]
        self.assertEqual(after_cold.call_count, 1)
        self.assertGreater(after_cold.compile_ms, 0.0)
        self.assertAlmostEqual(after_cold.compile_ms, after_cold.total_ms, places=9)
        self.assertEqual(after_cold.warm_call_count, 0)
        self.assertEqual(after_cold.warm_total_ms, 0.0)
        self.assertEqual(after_cold.warm_mean_ms, 0.0)

        # Two warm steady-state invocations.
        for _ in range(2):
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=compiled_fn, input_handles=[h_a, h_b]
                )
            )
        after_warm = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid)
            ).functions
        }[compiled_fn]
        self.assertEqual(after_warm.call_count, 3)
        self.assertAlmostEqual(after_warm.compile_ms, after_cold.compile_ms, places=9)
        self.assertEqual(after_warm.warm_call_count, 2)
        self.assertGreaterEqual(after_warm.warm_total_ms, 0.0)
        self.assertAlmostEqual(
            after_warm.warm_mean_ms, after_warm.warm_total_ms / 2.0, places=9
        )
        self.assertAlmostEqual(
            after_warm.compile_ms + after_warm.warm_total_ms, after_warm.total_ms, places=9
        )
        self.assertAlmostEqual(after_warm.mean_ms, after_warm.total_ms / 3.0, places=9)

        # 3. Second session hitting the already-warmed shared compiled cache entry
        #    reports compile_ms == 0 and counts all calls as warm.
        sid2 = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_a2 = self._put_tensor(sid2, torch.ones((4,), dtype=torch.float32)).handle
        h_b2 = self._put_tensor(sid2, torch.full((4,), 2.0, dtype=torch.float32)).handle
        shared_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid2,
                name="shared_warm_add_scale",
                num_inputs=2,
                ops=ops,
                output_slots=[3],
                compile=True,
            )
        ).handle
        for _ in range(2):
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid2, handle=shared_fn, input_handles=[h_a2, h_b2]
                )
            )
        shared_stats = self.stub.GetSessionStats(
            worker_pb2.GetSessionStatsRequest(session_id=sid2)
        ).functions[0]
        self.assertEqual(shared_stats.call_count, 2)
        self.assertEqual(shared_stats.compile_ms, 0.0)
        self.assertEqual(shared_stats.warm_call_count, 2)
        self.assertAlmostEqual(shared_stats.warm_total_ms, shared_stats.total_ms, places=9)
        self.assertAlmostEqual(shared_stats.warm_mean_ms, shared_stats.mean_ms, places=9)

        # 4. Deterministic latency check: a 100s cold compile does not pollute 5ms warm_mean_ms.
        clock_s = 0.0

        def fake_perf_counter() -> float:
            return clock_s

        def fake_compile(module: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            compiled_once = False

            def _run(*args: torch.Tensor) -> object:
                nonlocal clock_s, compiled_once
                if not compiled_once:
                    compiled_once = True
                    clock_s += 100.0
                else:
                    clock_s += 0.005
                return module(*args)

            return _run

        det_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=3.0)],
            )
        ]
        with (
            mock.patch.object(torch, "compile", side_effect=fake_compile),
            mock.patch.object(worker_stats.time, "perf_counter", side_effect=fake_perf_counter),
        ):
            det_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="det_compiled",
                    num_inputs=1,
                    ops=det_ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            for _ in range(4):
                self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=det_fn, input_handles=[h_a]
                    )
                )
        det_stats = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid)
            ).functions
        }[det_fn]
        self.assertEqual(det_stats.call_count, 4)
        self.assertAlmostEqual(det_stats.compile_ms, 100_000.0, places=6)
        self.assertEqual(det_stats.warm_call_count, 3)
        self.assertAlmostEqual(det_stats.warm_total_ms, 15.0, places=6)
        self.assertAlmostEqual(det_stats.warm_mean_ms, 5.0, places=6)
        self.assertAlmostEqual(det_stats.total_ms, 100_015.0, places=6)
        self.assertAlmostEqual(det_stats.mean_ms, 100_015.0 / 4.0, places=6)
        self.assertAlmostEqual(det_stats.last_ms, 5.0, places=6)

    def test_get_session_stats_reports_compile_status_backend_and_fallback_errors(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_x = self._put_tensor(sid, torch.ones((4,), dtype=torch.float32)).handle

        def make_ops(scale: float) -> list[worker_pb2.FunctionOp]:
            return [
                worker_pb2.FunctionOp(
                    op="aten.mul.Scalar",
                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=scale)],
                )
            ]

        def stats_by_handle(session_id: str) -> dict[int, worker_pb2.FunctionStatsInfo]:
            resp = self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=session_id)
            )
            return {fn.handle: fn for fn in resp.functions}

        # 1. Disabled compilation (compile=False).
        disabled_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="disabled_fn",
                num_inputs=1,
                ops=make_ops(2.0),
                output_slots=[1],
                compile=False,
            )
        ).handle
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid, handle=disabled_fn, input_handles=[h_x]
            )
        )
        st_disabled = stats_by_handle(sid)[disabled_fn]
        self.assertEqual(st_disabled.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_DISABLED)
        self.assertEqual(st_disabled.compile_backend, "")
        self.assertEqual(st_disabled.compile_error, "")

        # 2. Successful compilation: uncompiled before first call, compiled after execution.
        compiled_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="compiled_ok",
                num_inputs=1,
                ops=make_ops(3.0),
                output_slots=[1],
                compile=True,
            )
        ).handle
        before_call = stats_by_handle(sid)[compiled_fn]
        self.assertEqual(before_call.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_UNCOMPILED)
        self.assertEqual(before_call.compile_backend, "inductor")
        self.assertEqual(before_call.compile_error, "")

        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid, handle=compiled_fn, input_handles=[h_x]
            )
        )
        resp_after = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        st_compiled = {fn.handle: fn for fn in resp_after.functions}[compiled_fn]
        self.assertEqual(st_compiled.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED)
        self.assertEqual(st_compiled.compile_backend, "inductor")
        self.assertEqual(st_compiled.compile_error, "")

        # Verify remote.session_stats_from_proto maps the new fields cleanly.
        from vxpu import remote

        decoded = remote.session_stats_from_proto(resp_after)
        decoded_compiled = {fn.handle: fn for fn in decoded.functions}[compiled_fn]
        self.assertEqual(decoded_compiled.compile_status, "compiled")
        self.assertEqual(decoded_compiled.compile_backend, "inductor")
        self.assertEqual(decoded_compiled.compile_error, "")

        # 3. Compile-time fallback during DefineFunction with long multiline error.
        noisy_compile_err = "inductor lowering failed\n" + ("trace_frame " * 40)
        with (
            mock.patch.object(torch, "compile", side_effect=RuntimeError(noisy_compile_err)),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            ct_fb_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="compile_time_fb",
                    num_inputs=1,
                    ops=make_ops(4.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
        st_ct_before = stats_by_handle(sid)[ct_fb_fn]
        self.assertEqual(
            st_ct_before.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
        )
        self.assertEqual(st_ct_before.compile_backend, "inductor")
        self.assertIn("RuntimeError: inductor lowering failed", st_ct_before.compile_error)
        self.assertNotIn("\n", st_ct_before.compile_error)
        self.assertTrue(st_ct_before.compile_error.endswith("..."))
        self.assertLessEqual(len(st_ct_before.compile_error), worker_stats.MAX_COMPILE_ERROR_LEN)

        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=ct_fb_fn, input_handles=[h_x])
        )
        st_ct_after = stats_by_handle(sid)[ct_fb_fn]
        self.assertEqual(
            st_ct_after.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
        )
        self.assertEqual(st_ct_after.compile_backend, "inductor")
        self.assertEqual(st_ct_after.compile_error, st_ct_before.compile_error)

        # 4. Runtime cold compiled-execution fallback shared across two sessions.
        sid_b = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_xb = self._put_tensor(sid_b, torch.ones((4,), dtype=torch.float32)).handle
        runtime_err = "inductor stride mismatch\n" + ("detail " * 60)

        def fail_on_call(_mod: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            def _run(*_args: torch.Tensor) -> object:
                raise RuntimeError(runtime_err)

            return _run

        with (
            mock.patch.object(torch, "compile", side_effect=fail_on_call),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            rt_fb_a = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="runtime_fb_a",
                    num_inputs=1,
                    ops=make_ops(5.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            rt_fb_b = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_b,
                    name="runtime_fb_b",
                    num_inputs=1,
                    ops=make_ops(5.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=rt_fb_a, input_handles=[h_x]
                )
            )
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=rt_fb_a, input_handles=[h_x]
                )
            )
        for sess_id, handle in ((sid, rt_fb_a), (sid_b, rt_fb_b)):
            st_rt = stats_by_handle(sess_id)[handle]
            self.assertEqual(
                st_rt.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
            )
            self.assertEqual(st_rt.compile_backend, "inductor")
            self.assertIn("RuntimeError: inductor stride mismatch", st_rt.compile_error)
            self.assertNotIn("\n", st_rt.compile_error)
            self.assertLessEqual(len(st_rt.compile_error), worker_stats.MAX_COMPILE_ERROR_LEN)

        # Calling session B after invalidation executes eagerly and retains fallback details.
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid_b, handle=rt_fb_b, input_handles=[h_xb])
        )
        self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[rt_fb_a])
        )
        st_freed = stats_by_handle(sid)[rt_fb_a]
        self.assertTrue(st_freed.freed)
        self.assertEqual(
            st_freed.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
        )
        self.assertIn("inductor stride mismatch", st_freed.compile_error)

        # 5. Runtime warm fallback: first call succeeds (COMPILED), second fails (EAGER_FALLBACK).
        warm_calls = 0

        def fail_on_second_call(mod: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            def _run(*args: torch.Tensor) -> object:
                nonlocal warm_calls
                warm_calls += 1
                if warm_calls >= 2:
                    raise RuntimeError("warm backend fault")
                return mod(*args)

            return _run

        with (
            mock.patch.object(torch, "compile", side_effect=fail_on_second_call),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            warm_fb_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="warm_runtime_fb",
                    num_inputs=1,
                    ops=make_ops(6.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=warm_fb_fn, input_handles=[h_x]
                )
            )
            self.assertEqual(
                stats_by_handle(sid)[warm_fb_fn].compile_status,
                worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED,
            )
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=warm_fb_fn, input_handles=[h_x]
                )
            )
        st_warm_fb = stats_by_handle(sid)[warm_fb_fn]
        self.assertEqual(
            st_warm_fb.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
        )
        self.assertEqual(st_warm_fb.compile_backend, "inductor")
        self.assertEqual(st_warm_fb.compile_error, "RuntimeError: warm backend fault")

        # 6. Non-positive error length bounds return empty strings without negative slicing.
        self.assertEqual(worker_stats.format_compile_error("err", 0), "")
        self.assertEqual(worker_stats.format_compile_error("err", -3), "")

        # 7. Concurrent AOTI->Inductor mid-invalidation: a second session detaching while
        #    define_aoti_dir is still set must adopt fallback_outcome instead of keeping
        #    stale COMPILED status.
        def passthrough_compile(
            mod: torch.nn.Module, **_kwargs: object
        ) -> Callable[..., object]:
            def _run(*args: torch.Tensor) -> object:
                return mod(*args)

            return _run

        with mock.patch.object(torch, "compile", side_effect=passthrough_compile):
            race_a = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="race_a",
                    num_inputs=1,
                    ops=make_ops(7.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            race_b = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_b,
                    name="race_b",
                    num_inputs=1,
                    ops=make_ops(7.0),
                    output_slots=[1],
                    compile=True,
                )
            ).handle
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid_b, handle=race_b, input_handles=[h_xb])
        )
        self.assertEqual(
            stats_by_handle(sid_b)[race_b].compile_status,
            worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED,
        )
        fn_obj_b = self.servicer._sessions[sid_b].functions[race_b]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn_obj_b, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        shared_entry = fn_obj_b._compiled_entry  # pyright: ignore[reportPrivateUsage]
        assert shared_entry is not None
        shared_entry.define_aoti_dir = "/tmp/aoti"
        shared_entry.aoti_disabled = True
        shared_entry.record_fallback("inductor", "RuntimeError: warm inductor fault")
        shared_entry.compiled = None
        self.assertEqual(
            stats_by_handle(sid_b)[race_b].compile_status,
            worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
        )
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid_b, handle=race_b, input_handles=[h_xb])
        )
        st_race_b = stats_by_handle(sid_b)[race_b]
        self.assertEqual(
            st_race_b.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
        )
        self.assertEqual(st_race_b.compile_backend, "inductor")
        self.assertEqual(st_race_b.compile_error, "RuntimeError: warm inductor fault")
        shared_entry.invalidate()
        self.assertFalse(shared_entry.is_active)
        self.assertEqual(
            stats_by_handle(sid)[race_a].compile_status,
            worker_pb2.FUNCTION_COMPILE_STATUS_EAGER_FALLBACK,
        )

        # 8. Non-Inductor WhileLoop outer-graph fallback (e.g. openxla) must report
        #    EAGER_FALLBACK with its backend and error rather than DISABLED from
        #    uncompiled host subgraphs.
        wl_arg, wl_op = worker_pb2.OpArg, worker_pb2.FunctionOp
        wl_req = worker_pb2.DefineFunctionRequest(
            name="xla_while_fallback",
            num_inputs=2,
            ops=[
                wl_op(
                    while_loop=worker_pb2.WhileLoopOp(
                        carried_slots=[0],
                        invariant_slots=[1],
                        cond=worker_pb2.FunctionSubgraph(
                            num_inputs=2,
                            ops=[
                                wl_op(
                                    op="aten.lt.Tensor",
                                    args=[wl_arg(value_slot=0), wl_arg(value_slot=1)],
                                )
                            ],
                            output_slots=[2],
                        ),
                        body=worker_pb2.FunctionSubgraph(
                            num_inputs=2,
                            ops=[
                                wl_op(
                                    op="aten.add.Scalar",
                                    args=[wl_arg(value_slot=0), wl_arg(int_val=1)],
                                )
                            ],
                            output_slots=[2],
                        ),
                    )
                )
            ],
            output_slots=[2],
            compile=True,
        )
        with (
            mock.patch.object(
                worker_server, "_compile_backend_for_device", return_value="openxla"
            ),
            mock.patch.object(
                worker_server.xla_runtime,
                "compile_module",
                side_effect=RuntimeError("openxla while lowering failed"),
            ),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            wl_fn = worker_server.compile_function(wl_req, device=torch.device("cpu"))
        self.assertTrue(wl_fn.has_while_loop)
        self.assertEqual(
            wl_fn.compile_outcome,
            worker_stats.CompileOutcome(
                worker_stats.CompileStatus.EAGER_FALLBACK,
                "openxla",
                "RuntimeError: openxla while lowering failed",
            ),
        )

    def test_concurrent_cold_compile_wait_counts_under_compile_ms(self) -> None:
        class _SignalingLock:
            def __init__(self, inner: threading.Lock, on_contended: threading.Event) -> None:
                self._inner = inner
                self._on_contended = on_contended

            def __enter__(self) -> bool:
                if self._inner.acquire(blocking=False):
                    return True
                self._on_contended.set()
                return self._inner.acquire()

            def __exit__(self, *_exc: object) -> None:
                self._inner.release()

        clock_lock = threading.Lock()
        clock_s = 0.0

        def fake_perf_counter() -> float:
            with clock_lock:
                return clock_s

        def advance_clock(delta_s: float) -> None:
            nonlocal clock_s
            with clock_lock:
                clock_s += delta_s

        # 1. Standard compiled graph path (_execute_compiled): Session B waits on
        #    entry.lock while Session A runs the cold compile.
        sid_a = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sid_b = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sid_c = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_a = self._put_tensor(sid_a, torch.ones((4,), dtype=torch.float32)).handle
        h_b = self._put_tensor(sid_b, torch.ones((4,), dtype=torch.float32)).handle
        h_c = self._put_tensor(sid_c, torch.ones((4,), dtype=torch.float32)).handle

        ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=4.0)],
            )
        ]
        a_in_compile = threading.Event()
        b_waiting = threading.Event()
        compiled_once = False

        def fake_compile(module: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            def _run(*args: torch.Tensor) -> object:
                nonlocal compiled_once
                if not compiled_once:
                    compiled_once = True
                    a_in_compile.set()
                    if not b_waiting.wait(timeout=5.0):
                        raise AssertionError("Session B did not reach entry.lock")
                    advance_clock(100.0)
                else:
                    advance_clock(0.005)
                return module(*args)

            return _run

        with (
            mock.patch.object(torch, "compile", side_effect=fake_compile),
            mock.patch.object(worker_stats.time, "perf_counter", side_effect=fake_perf_counter),
        ):
            fn_a = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_a,
                    name="concurrent_compiled",
                    num_inputs=1,
                    ops=ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            fn_b = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_b,
                    name="concurrent_compiled",
                    num_inputs=1,
                    ops=ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            fn_c = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_c,
                    name="concurrent_compiled",
                    num_inputs=1,
                    ops=ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle

            # Wrap the shared cache entry lock to signal deterministically when B blocks.
            sess_a = self.servicer._sessions[sid_a]  # pyright: ignore[reportPrivateUsage]
            fn_obj_a = sess_a.functions[fn_a]
            self.assertIsInstance(fn_obj_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            assert isinstance(fn_obj_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            shared_entry = fn_obj_a._compiled_entry  # pyright: ignore[reportPrivateUsage]
            assert shared_entry is not None
            orig_lock = shared_entry.lock
            setattr(shared_entry, "lock", _SignalingLock(orig_lock, b_waiting))

            errors: list[Exception] = []

            def _call(sid: str, handle: int, inp: int) -> None:
                try:
                    self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=handle, input_handles=[inp]
                        )
                    )
                except Exception as exc:
                    errors.append(exc)

            try:
                t_a = threading.Thread(target=_call, args=(sid_a, fn_a, h_a))
                t_b = threading.Thread(target=_call, args=(sid_b, fn_b, h_b))
                t_a.start()
                self.assertTrue(a_in_compile.wait(timeout=5.0))
                t_b.start()
                t_a.join(timeout=10.0)
                t_b.join(timeout=10.0)
                self.assertFalse(t_a.is_alive())
                self.assertFalse(t_b.is_alive())
                self.assertEqual(errors, [])

                # Subsequent warm calls on B and post-warmup calls on C remain warm.
                for _ in range(2):
                    self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid_b, handle=fn_b, input_handles=[h_b]
                        )
                    )
                    self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid_c, handle=fn_c, input_handles=[h_c]
                        )
                    )
            finally:
                setattr(shared_entry, "lock", orig_lock)

        stats_a = self.stub.GetSessionStats(
            worker_pb2.GetSessionStatsRequest(session_id=sid_a)
        ).functions[0]
        stats_b = self.stub.GetSessionStats(
            worker_pb2.GetSessionStatsRequest(session_id=sid_b)
        ).functions[0]
        stats_c = self.stub.GetSessionStats(
            worker_pb2.GetSessionStatsRequest(session_id=sid_c)
        ).functions[0]

        self.assertEqual(stats_a.call_count, 1)
        self.assertGreaterEqual(stats_a.compile_ms, 100_000.0)
        self.assertAlmostEqual(stats_a.compile_ms, stats_a.total_ms, places=6)
        self.assertEqual(stats_a.warm_call_count, 0)
        self.assertEqual(stats_a.warm_mean_ms, 0.0)

        self.assertEqual(stats_b.call_count, 3)
        self.assertGreaterEqual(stats_b.compile_ms, 100_000.0)
        self.assertEqual(stats_b.warm_call_count, 2)
        self.assertAlmostEqual(stats_b.warm_total_ms, 10.0, places=6)
        self.assertAlmostEqual(stats_b.warm_mean_ms, 5.0, places=6)
        self.assertAlmostEqual(
            stats_b.compile_ms + stats_b.warm_total_ms, stats_b.total_ms, places=6
        )

        self.assertEqual(stats_c.call_count, 2)
        self.assertEqual(stats_c.compile_ms, 0.0)
        self.assertEqual(stats_c.warm_call_count, 2)
        self.assertAlmostEqual(stats_c.warm_total_ms, 10.0, places=6)
        self.assertAlmostEqual(stats_c.warm_mean_ms, 5.0, places=6)

        # 2. Persistent AOTI package path (_try_execute_aoti): Session B waits on
        #    entry.lock while Session A compiles/loads the AOTI package.
        aoti_in_compile = threading.Event()
        aoti_b_waiting = threading.Event()

        class _FakeAOTIPackage:
            def execute(
                self, inputs: Sequence[worker_memory.ResidentTensor]
            ) -> list[worker_memory.ResidentTensor]:
                advance_clock(0.005)
                return [worker_memory.ResidentTensor(inputs[0].tensor * 5.0)]

            def close(self) -> None:
                pass

        def fake_load_or_compile_aoti(
            _fn: object,
            _aoti_dir: str,
            _pkg_key: str,
            _input_tensors: Sequence[torch.Tensor],
            **_kwargs: object,
        ) -> _FakeAOTIPackage:
            aoti_in_compile.set()
            if not aoti_b_waiting.wait(timeout=5.0):
                raise AssertionError("Session B did not reach AOTI entry.lock")
            advance_clock(80.0)
            return _FakeAOTIPackage()

        aoti_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=5.0)],
            )
        ]
        with (
            tempfile.TemporaryDirectory() as aoti_dir,
            mock.patch.dict(os.environ, {"VXPU_WORKER_DEFINE_AOTI": "sync"}),
        ):
            aoti_server, aoti_servicer = worker_server.create_server(
                package_dir=aoti_dir,
            )
            aoti_port = aoti_server.add_insecure_port("127.0.0.1:0")
            aoti_server.start()
            aoti_channel = grpc.insecure_channel(f"127.0.0.1:{aoti_port}")
            aoti_stub = worker_pb2_grpc.TensorWorkerStub(aoti_channel)
            try:
                asid_a = aoti_stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cpu")
                ).session_id
                asid_b = aoti_stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cpu")
                ).session_id
                asid_c = aoti_stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cpu")
                ).session_id
                t_bytes = torch.ones((4,), dtype=torch.float32).numpy().tobytes()
                put_req_a = worker_pb2.PutTensorRequest(
                    session_id=asid_a, shape=[4], dtype="float32", data=t_bytes
                )
                put_req_b = worker_pb2.PutTensorRequest(
                    session_id=asid_b, shape=[4], dtype="float32", data=t_bytes
                )
                put_req_c = worker_pb2.PutTensorRequest(
                    session_id=asid_c, shape=[4], dtype="float32", data=t_bytes
                )
                ah_a = aoti_stub.PutTensor(put_req_a).tensor.handle
                ah_b = aoti_stub.PutTensor(put_req_b).tensor.handle
                ah_c = aoti_stub.PutTensor(put_req_c).tensor.handle

                with (
                    mock.patch.object(
                        worker_server,
                        "_load_or_compile_define_aoti_package",
                        side_effect=fake_load_or_compile_aoti,
                    ),
                    mock.patch.object(
                        worker_stats.time, "perf_counter", side_effect=fake_perf_counter
                    ),
                ):
                    afn_a = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_a,
                            name="concurrent_aoti",
                            num_inputs=1,
                            ops=aoti_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle
                    afn_b = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_b,
                            name="concurrent_aoti",
                            num_inputs=1,
                            ops=aoti_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle
                    afn_c = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_c,
                            name="concurrent_aoti",
                            num_inputs=1,
                            ops=aoti_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle

                    asess_a = aoti_servicer._sessions[asid_a]  # pyright: ignore[reportPrivateUsage]
                    afn_obj_a = asess_a.functions[afn_a]
                    assert isinstance(afn_obj_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                    aoti_entry = afn_obj_a._compiled_entry  # pyright: ignore[reportPrivateUsage]
                    assert aoti_entry is not None
                    orig_aoti_lock = aoti_entry.lock
                    setattr(aoti_entry, "lock", _SignalingLock(orig_aoti_lock, aoti_b_waiting))

                    aoti_errors: list[Exception] = []

                    def _call_aoti(sid: str, handle: int, inp: int) -> None:
                        try:
                            aoti_stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=sid, handle=handle, input_handles=[inp]
                                )
                            )
                        except Exception as exc:
                            aoti_errors.append(exc)

                    try:
                        ta = threading.Thread(target=_call_aoti, args=(asid_a, afn_a, ah_a))
                        tb = threading.Thread(target=_call_aoti, args=(asid_b, afn_b, ah_b))
                        ta.start()
                        self.assertTrue(aoti_in_compile.wait(timeout=5.0))
                        tb.start()
                        ta.join(timeout=10.0)
                        tb.join(timeout=10.0)
                        self.assertFalse(ta.is_alive())
                        self.assertFalse(tb.is_alive())
                        self.assertEqual(aoti_errors, [])

                        for _ in range(2):
                            aoti_stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=asid_b, handle=afn_b, input_handles=[ah_b]
                                )
                            )
                            aoti_stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=asid_c, handle=afn_c, input_handles=[ah_c]
                                )
                            )
                    finally:
                        setattr(aoti_entry, "lock", orig_aoti_lock)

                astats_a = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_a)
                ).functions[0]
                astats_b = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_b)
                ).functions[0]
                astats_c = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_c)
                ).functions[0]

                self.assertEqual(astats_a.call_count, 1)
                self.assertGreaterEqual(astats_a.compile_ms, 80_000.0)
                self.assertAlmostEqual(astats_a.compile_ms, astats_a.total_ms, places=6)
                self.assertEqual(astats_a.warm_call_count, 0)
                self.assertEqual(astats_a.warm_mean_ms, 0.0)

                self.assertEqual(astats_b.call_count, 3)
                self.assertGreaterEqual(astats_b.compile_ms, 80_000.0)
                self.assertEqual(astats_b.warm_call_count, 2)
                self.assertAlmostEqual(astats_b.warm_total_ms, 10.0, places=6)
                self.assertAlmostEqual(astats_b.warm_mean_ms, 5.0, places=6)
                self.assertAlmostEqual(
                    astats_b.compile_ms + astats_b.warm_total_ms, astats_b.total_ms, places=6
                )

                self.assertEqual(astats_c.call_count, 2)
                self.assertEqual(astats_c.compile_ms, 0.0)
                self.assertEqual(astats_c.warm_call_count, 2)
                self.assertAlmostEqual(astats_c.warm_total_ms, 10.0, places=6)
                self.assertAlmostEqual(astats_c.warm_mean_ms, 5.0, places=6)
            finally:
                aoti_channel.close()
                aoti_server.stop(grace=1).wait()

    def test_failed_cold_compile_and_aoti_fallback_count_under_compile_ms(self) -> None:
        class _SignalingLock:
            def __init__(self, inner: threading.Lock, on_contended: threading.Event) -> None:
                self._inner = inner
                self._on_contended = on_contended

            def __enter__(self) -> bool:
                if self._inner.acquire(blocking=False):
                    return True
                self._on_contended.set()
                return self._inner.acquire()

            def __exit__(self, *_exc: object) -> None:
                self._inner.release()

        clock_lock = threading.Lock()
        clock_s = 0.0

        def fake_perf_counter() -> float:
            with clock_lock:
                return clock_s

        def advance_clock(delta_s: float) -> None:
            nonlocal clock_s
            with clock_lock:
                clock_s += delta_s

        orig_run_ops = worker_server._run_function_ops  # pyright: ignore[reportPrivateUsage]

        def timed_run_ops(
            fn: worker_server._CompiledFunction,  # pyright: ignore[reportPrivateUsage]
            slots: list[worker_server._SlotValue],  # pyright: ignore[reportPrivateUsage]
            before_op: Callable[[int], None] | None = None,
            after_ops: Callable[[], None] | None = None,
        ) -> list[worker_memory.ResidentTensor]:
            advance_clock(0.005)
            return orig_run_ops(fn, slots, before_op, after_ops)

        def run_concurrent_pair(
            stub: worker_pb2_grpc.TensorWorkerStub,
            a_args: tuple[str, int, int],
            b_args: tuple[str, int, int],
            a_started: threading.Event,
        ) -> None:
            errors: list[Exception] = []

            def _call(sid: str, handle: int, inp: int) -> None:
                try:
                    stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=handle, input_handles=[inp]
                        )
                    )
                except Exception as exc:
                    errors.append(exc)

            ta = threading.Thread(target=_call, args=a_args)
            tb = threading.Thread(target=_call, args=b_args)
            ta.start()
            self.assertTrue(a_started.wait(timeout=5.0))
            tb.start()
            ta.join(timeout=10.0)
            tb.join(timeout=10.0)
            self.assertFalse(ta.is_alive())
            self.assertFalse(tb.is_alive())
            self.assertEqual(errors, [])

        # 1. Failed cold Inductor compile + concurrent waiter: both the failing caller
        #    and the waiter record their compile/wait time in compile_ms, while subsequent
        #    eager calls remain warm.
        sid_a = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sid_b = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_a = self._put_tensor(sid_a, torch.ones((4,), dtype=torch.float32)).handle
        h_b = self._put_tensor(sid_b, torch.ones((4,), dtype=torch.float32)).handle

        fail_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=6.0)],
            )
        ]
        fail_in_compile = threading.Event()
        fail_b_waiting = threading.Event()

        def failing_compile(_module: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            def _run(*_args: torch.Tensor) -> object:
                fail_in_compile.set()
                if not fail_b_waiting.wait(timeout=5.0):
                    raise AssertionError("Session B did not reach entry.lock")
                advance_clock(100.0)
                raise RuntimeError("simulated cold compile failure")

            return _run

        with (
            mock.patch.object(torch, "compile", side_effect=failing_compile),
            mock.patch.object(worker_server, "_run_function_ops", side_effect=timed_run_ops),
            mock.patch.object(worker_stats.time, "perf_counter", side_effect=fake_perf_counter),
        ):
            fn_a = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_a,
                    name="fail_cold_compiled",
                    num_inputs=1,
                    ops=fail_ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
            fn_b = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_b,
                    name="fail_cold_compiled",
                    num_inputs=1,
                    ops=fail_ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle

            sess_a = self.servicer._sessions[sid_a]  # pyright: ignore[reportPrivateUsage]
            fn_obj_a = sess_a.functions[fn_a]
            assert isinstance(fn_obj_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            shared_entry = fn_obj_a._compiled_entry  # pyright: ignore[reportPrivateUsage]
            assert shared_entry is not None
            orig_lock = shared_entry.lock
            setattr(shared_entry, "lock", _SignalingLock(orig_lock, fail_b_waiting))
            try:
                run_concurrent_pair(
                    self.stub,
                    (sid_a, fn_a, h_a),
                    (sid_b, fn_b, h_b),
                    fail_in_compile,
                )
                for _ in range(2):
                    self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid_a, handle=fn_a, input_handles=[h_a]
                        )
                    )
                    self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid_b, handle=fn_b, input_handles=[h_b]
                        )
                    )
            finally:
                setattr(shared_entry, "lock", orig_lock)

        for sid in (sid_a, sid_b):
            st = self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid)
            ).functions[0]
            self.assertEqual(st.call_count, 3)
            self.assertGreaterEqual(st.compile_ms, 100_000.0)
            self.assertEqual(st.warm_call_count, 2)
            self.assertAlmostEqual(st.warm_total_ms, 10.0, places=6)
            self.assertAlmostEqual(st.warm_mean_ms, 5.0, places=6)
            self.assertAlmostEqual(st.compile_ms + st.warm_total_ms, st.total_ms, places=6)

        # 2. Failed AOTI compile fallback:
        #    (a) AOTI compile fails and _compile_op_graph returns None -> eager fallback
        #        still charges the failed AOTI compile to compile_ms.
        #    (b) Concurrent waiter on failing AOTI compile that falls back to Inductor
        #        keeps its wait in compile_ms while subsequent warm calls stay warm.
        with (
            tempfile.TemporaryDirectory() as aoti_dir,
            mock.patch.dict(os.environ, {"VXPU_WORKER_DEFINE_AOTI": "sync"}),
        ):
            aoti_server, aoti_servicer = worker_server.create_server(package_dir=aoti_dir)
            aoti_port = aoti_server.add_insecure_port("127.0.0.1:0")
            aoti_server.start()
            aoti_channel = grpc.insecure_channel(f"127.0.0.1:{aoti_port}")
            aoti_stub = worker_pb2_grpc.TensorWorkerStub(aoti_channel)
            try:
                t_bytes = torch.ones((4,), dtype=torch.float32).numpy().tobytes()

                def new_session_with_input() -> tuple[str, int]:
                    s = aoti_stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cpu")
                    ).session_id
                    h = aoti_stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=s, shape=[4], dtype="float32", data=t_bytes
                        )
                    ).tensor.handle
                    return s, h

                # 2a: Failed AOTI compile + _compile_op_graph returns None (eager fallback).
                esid, eh = new_session_with_input()
                e_ops = [
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=7.0)],
                    )
                ]

                def fail_aoti_eager(
                    _fn: object,
                    _dir: str,
                    _key: str,
                    _tensors: Sequence[torch.Tensor],
                    **_kwargs: object,
                ) -> worker_server.CompiledPackageFunction:
                    advance_clock(80.0)
                    raise RuntimeError("simulated AOTI export failure")

                with (
                    mock.patch.object(
                        worker_server,
                        "_load_or_compile_define_aoti_package",
                        side_effect=fail_aoti_eager,
                    ),
                    mock.patch.object(worker_server, "_compile_op_graph", return_value=None),
                    mock.patch.object(
                        worker_server, "_run_function_ops", side_effect=timed_run_ops
                    ),
                    mock.patch.object(
                        worker_stats.time, "perf_counter", side_effect=fake_perf_counter
                    ),
                ):
                    efn = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=esid,
                            name="aoti_fail_eager",
                            num_inputs=1,
                            ops=e_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle
                    for _ in range(3):
                        aoti_stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=esid, handle=efn, input_handles=[eh]
                            )
                        )
                estats = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=esid)
                ).functions[0]
                self.assertEqual(estats.call_count, 3)
                self.assertGreaterEqual(estats.compile_ms, 80_000.0)
                self.assertEqual(estats.warm_call_count, 2)
                self.assertAlmostEqual(estats.warm_total_ms, 10.0, places=6)
                self.assertAlmostEqual(estats.warm_mean_ms, 5.0, places=6)
                self.assertAlmostEqual(
                    estats.compile_ms + estats.warm_total_ms, estats.total_ms, places=6
                )

                # 2b: Concurrent waiter on failing AOTI compile falling back to Inductor.
                asid_a, ah_a = new_session_with_input()
                asid_b, ah_b = new_session_with_input()
                asid_c, ah_c = new_session_with_input()
                fb_ops = [
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=8.0)],
                    )
                ]
                aoti_fail_in = threading.Event()
                aoti_fail_b_wait = threading.Event()

                def fail_aoti_concurrent(
                    _fn: object,
                    _dir: str,
                    _key: str,
                    _tensors: Sequence[torch.Tensor],
                    **_kwargs: object,
                ) -> worker_server.CompiledPackageFunction:
                    aoti_fail_in.set()
                    if not aoti_fail_b_wait.wait(timeout=5.0):
                        raise AssertionError("Session B did not reach AOTI entry.lock")
                    advance_clock(80.0)
                    raise RuntimeError("simulated AOTI failure with Inductor fallback")

                def fast_inductor_compile(
                    module: torch.nn.Module, **_kwargs: object
                ) -> Callable[..., object]:
                    def _run(*args: torch.Tensor) -> object:
                        advance_clock(0.005)
                        return module(*args)

                    return _run

                with (
                    mock.patch.object(
                        worker_server,
                        "_load_or_compile_define_aoti_package",
                        side_effect=fail_aoti_concurrent,
                    ),
                    mock.patch.object(torch, "compile", side_effect=fast_inductor_compile),
                    mock.patch.object(
                        worker_stats.time, "perf_counter", side_effect=fake_perf_counter
                    ),
                ):
                    afn_a = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_a,
                            name="aoti_fail_inductor",
                            num_inputs=1,
                            ops=fb_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle
                    afn_b = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_b,
                            name="aoti_fail_inductor",
                            num_inputs=1,
                            ops=fb_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle
                    afn_c = aoti_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=asid_c,
                            name="aoti_fail_inductor",
                            num_inputs=1,
                            ops=fb_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    ).handle

                    asess_a = aoti_servicer._sessions[asid_a]  # pyright: ignore[reportPrivateUsage]
                    afn_obj_a = asess_a.functions[afn_a]
                    assert isinstance(afn_obj_a, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                    aoti_entry = afn_obj_a._compiled_entry  # pyright: ignore[reportPrivateUsage]
                    assert aoti_entry is not None
                    orig_aoti_lock = aoti_entry.lock
                    setattr(aoti_entry, "lock", _SignalingLock(orig_aoti_lock, aoti_fail_b_wait))
                    try:
                        run_concurrent_pair(
                            aoti_stub,
                            (asid_a, afn_a, ah_a),
                            (asid_b, afn_b, ah_b),
                            aoti_fail_in,
                        )
                        for _ in range(2):
                            aoti_stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=asid_b, handle=afn_b, input_handles=[ah_b]
                                )
                            )
                            aoti_stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=asid_c, handle=afn_c, input_handles=[ah_c]
                                )
                            )
                    finally:
                        setattr(aoti_entry, "lock", orig_aoti_lock)

                fb_a = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_a)
                ).functions[0]
                fb_b = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_b)
                ).functions[0]
                fb_c = aoti_stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=asid_c)
                ).functions[0]

                self.assertEqual(fb_a.call_count, 1)
                self.assertGreaterEqual(fb_a.compile_ms, 80_000.0)
                self.assertAlmostEqual(fb_a.compile_ms, fb_a.total_ms, places=6)
                self.assertEqual(fb_a.warm_call_count, 0)

                self.assertEqual(fb_b.call_count, 3)
                self.assertGreaterEqual(fb_b.compile_ms, 80_000.0)
                self.assertEqual(fb_b.warm_call_count, 2)
                self.assertAlmostEqual(fb_b.warm_total_ms, 10.0, places=6)
                self.assertAlmostEqual(fb_b.warm_mean_ms, 5.0, places=6)
                self.assertAlmostEqual(
                    fb_b.compile_ms + fb_b.warm_total_ms, fb_b.total_ms, places=6
                )

                self.assertEqual(fb_c.call_count, 2)
                self.assertEqual(fb_c.compile_ms, 0.0)
                self.assertEqual(fb_c.warm_call_count, 2)
                self.assertAlmostEqual(fb_c.warm_total_ms, 10.0, places=6)
                self.assertAlmostEqual(fb_c.warm_mean_ms, 5.0, places=6)
            finally:
                aoti_channel.close()
                aoti_server.stop(grace=1).wait()

    def test_define_function_compile_inductor_parity_fallback_readonly_and_stats(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        chain_ops = [
            worker_pb2.FunctionOp(op="aten.mm.default", args=[slot(0), slot(1)]),
            worker_pb2.FunctionOp(op="aten.add.Tensor", args=[slot(3), slot(2)]),
            worker_pb2.FunctionOp(op="aten.relu.default", args=[slot(4)]),
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar", args=[slot(5), worker_pb2.OpArg(float_val=0.5)]
            ),
        ]

        # 1. Compilation is skipped by default and invoked with Inductor when compile=True.
        with mock.patch.object(torch, "compile", wraps=torch.compile) as compile_spy:
            eager_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="mlp_eager",
                    num_inputs=3,
                    ops=chain_ops,
                    output_slots=[6],
                )
            ).handle
            self.assertEqual(compile_spy.call_count, 0)

            compiled_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="mlp_compiled",
                    num_inputs=3,
                    ops=chain_ops,
                    output_slots=[6],
                    compile=True,
                )
            ).handle
            self.assertEqual(compile_spy.call_count, 1)
            self.assertEqual(compile_spy.call_args.kwargs.get("backend"), "inductor")

        # 2. Numerical parity across dynamic batch sizes and spilled-input prefetch, plus stats.
        w = torch.tensor([[1.0, -0.5], [0.25, 2.0], [-1.5, 0.75]], dtype=torch.float32)
        b = torch.tensor([0.2, -0.3], dtype=torch.float32)
        h_w = self._put_tensor(sid, w).handle
        h_b = self._put_tensor(sid, b).handle
        with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
            for rows in (2, 4):
                x = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3) * 0.25 - 0.5
                h_x = self._put_tensor(sid, x).handle
                if rows == 4:
                    self.servicer.spill_session(sid)
                out_eager = self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=eager_fn, input_handles=[h_x, h_w, h_b]
                    )
                ).outputs[0]
                out_compiled = self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=compiled_fn, input_handles=[h_x, h_w, h_b]
                    )
                ).outputs[0]
                torch.testing.assert_close(
                    self._get_tensor(sid, out_compiled.handle),
                    self._get_tensor(sid, out_eager.handle),
                )

        stats = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        by_handle = {f.handle: f for f in stats.functions}
        self.assertEqual(by_handle[compiled_fn].name, "mlp_compiled")
        self.assertEqual(by_handle[compiled_fn].call_count, 2)
        self.assertGreaterEqual(by_handle[compiled_fn].total_ms, 0.0)
        self.assertAlmostEqual(
            by_handle[compiled_fn].mean_ms, by_handle[compiled_fn].total_ms / 2.0, places=9
        )

        # 3. Legitimate runtime shape mismatch still fails with INTERNAL (not masked by fallback).
        h_bad = self._put_tensor(sid, torch.ones((2, 5), dtype=torch.float32)).handle
        with self.assertRaises(grpc.RpcError) as bad_ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=compiled_fn, input_handles=[h_bad, h_w, h_b]
                )
            )
        self.assertEqual(bad_ctx.exception.code(), grpc.StatusCode.INTERNAL)

        # 4. Read-only input protection and aliased view propagation remain intact.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        ro_src = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        h_ro = int(session.store_tensor(ro_src.clone(), read_only=True).handle)
        view_and_mul = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="compiled_view_and_mul",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.transpose.int",
                        args=[slot(0), worker_pb2.OpArg(int_val=0), worker_pb2.OpArg(int_val=1)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[slot(0), worker_pb2.OpArg(float_val=2.0)],
                    ),
                ],
                output_slots=[1, 2],
                compile=True,
            )
        ).handle
        vm_outs = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=view_and_mul, input_handles=[h_ro])
        ).outputs
        self.assertTrue(vm_outs[0].read_only)
        self.assertFalse(vm_outs[1].read_only)
        torch.testing.assert_close(self._get_tensor(sid, vm_outs[0].handle), ro_src.t())
        torch.testing.assert_close(self._get_tensor(sid, vm_outs[1].handle), ro_src * 2.0)

        mutate_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="compiled_mutate",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add_.Scalar",
                        args=[slot(0), worker_pb2.OpArg(float_val=1.0)],
                    )
                ],
                output_slots=[1],
                compile=True,
            )
        ).handle
        with self.assertRaises(grpc.RpcError) as ro_ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=mutate_fn, input_handles=[h_ro])
            )
        self.assertEqual(ro_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        torch.testing.assert_close(self._get_tensor(sid, h_ro), ro_src)
        stats_after_ro = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        by_handle_after = {f.handle: f for f in stats_after_ro.functions}
        self.assertEqual(by_handle_after[mutate_fn].call_count, 0)

        # 5. Clean fallback to eager execution when compilation fails at define time or call time.
        add_ops = [
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[slot(0), worker_pb2.OpArg(float_val=3.0)],
            )
        ]
        with (
            mock.patch.object(torch, "compile", side_effect=RuntimeError("inductor unavailable")),
            self.assertLogs("vxpu.worker_server", level="WARNING") as def_logs,
        ):
            def_fallback_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="define_fallback",
                    num_inputs=1,
                    ops=add_ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
        self.assertTrue(any("falling back to eager" in msg for msg in def_logs.output))
        fb_out = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=def_fallback_fn, input_handles=[h_ro])
        ).outputs[0]
        torch.testing.assert_close(self._get_tensor(sid, fb_out.handle), ro_src + 3.0)

        wrapper_calls = 0

        def _failing_compiled(*_args: object) -> object:
            nonlocal wrapper_calls
            wrapper_calls += 1
            raise RuntimeError("injected backend codegen error")

        with mock.patch.object(torch, "compile", return_value=_failing_compiled):
            call_fallback_fn = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="call_fallback",
                    num_inputs=1,
                    ops=add_ops,
                    output_slots=[1],
                    compile=True,
                )
            ).handle
        with self.assertLogs("vxpu.worker_server", level="WARNING") as call_logs:
            fb1 = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=call_fallback_fn, input_handles=[h_ro])
            ).outputs[0]
        self.assertTrue(any("falling back to eager" in msg for msg in call_logs.output))
        fb2 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=call_fallback_fn, input_handles=[h_ro])
        ).outputs[0]
        # Subsequent call runs eagerly directly without re-invoking the failed compiled wrapper.
        self.assertEqual(wrapper_calls, 1)
        torch.testing.assert_close(self._get_tensor(sid, fb1.handle), ro_src + 3.0)
        torch.testing.assert_close(self._get_tensor(sid, fb2.handle), ro_src + 3.0)

        # 6. XLA sessions dispatch to xla_runtime.compile_module and fall back cleanly on failure.
        xla_req_eager = worker_pb2.DefineFunctionRequest(
            session_id=sid, name="xla_eager", num_inputs=1, ops=add_ops, output_slots=[1], compile=False
        )
        xla_req_compiled = worker_pb2.DefineFunctionRequest(
            session_id=sid, name="xla_compiled", num_inputs=1, ops=add_ops, output_slots=[1], compile=True
        )
        def _identity_module(mod: torch.nn.Module) -> torch.nn.Module:
            return mod

        with (
            mock.patch.object(
                worker_server.xla_runtime, "compile_module", side_effect=_identity_module
            ) as xla_compile,
            mock.patch.object(worker_server.xla_runtime, "sync") as xla_sync,
        ):
            worker_server.compile_function(xla_req_eager, torch.device("xla:0"))
            self.assertEqual(xla_compile.call_count, 0)
            compiled_xla_fn = worker_server.compile_function(xla_req_compiled, torch.device("xla:0"))
            self.assertEqual(xla_compile.call_count, 1)
            self.assertIsInstance(xla_compile.call_args.args[0], torch.nn.Module)
            xla_out = compiled_xla_fn.execute([worker_memory.ResidentTensor(ro_src)])
            torch.testing.assert_close(xla_out[0].tensor, ro_src + 3.0)
            self.assertEqual(xla_sync.call_args_list, [mock.call(wait=False), mock.call(wait=False)])

        with (
            mock.patch.object(
                worker_server.xla_runtime, "compile_module", side_effect=RuntimeError("openxla failed")
            ),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            xla_fb_fn = worker_server.compile_function(xla_req_compiled, torch.device("xla:0"))
        xla_fb_out = xla_fb_fn.execute([worker_memory.ResidentTensor(ro_src)])
        torch.testing.assert_close(xla_fb_out[0].tensor, ro_src + 3.0)

    def test_define_function_inductor_view_stride_mismatch_and_alias_preservation(self) -> None:
        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def int_list(vals: Sequence[int]) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(
                sequence_val=worker_pb2.OpArgList(items=[worker_pb2.OpArg(int_val=v) for v in vals])
            )

        def fn_op(
            op: str, *args: worker_pb2.OpArg, kwargs: Sequence[worker_pb2.NamedOpArg] = ()
        ) -> worker_pb2.FunctionOp:
            return worker_pb2.FunctionOp(op=op, args=list(args), kwargs=list(kwargs))

        device = torch.device("cpu")
        view_fn = worker_server.resolve_aten_op("aten.view.default")
        unsafe_view_fn = worker_server.resolve_aten_op("aten._unsafe_view.default")
        reshape_fn = worker_server.resolve_aten_op("aten.reshape.default")

        def compile_fn(
            name: str, num_inputs: int, ops: Sequence[worker_pb2.FunctionOp], outs: Sequence[int]
        ) -> tuple[worker_server._CompiledFunction, list[object]]:  # pyright: ignore[reportPrivateUsage]
            fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    session_id="view-stride",
                    name=name,
                    num_inputs=num_inputs,
                    ops=list(ops),
                    output_slots=list(outs),
                    compile=True,
                ),
                device,
            )
            mod = worker_server._build_op_graph_module(fn)  # pyright: ignore[reportPrivateUsage]
            return fn, [n.target for n in mod.graph_module.graph.nodes if n.op == "call_function"]

        # 1. cat([non_contig, empty], -1) -> view / _unsafe_view compiles cleanly with Inductor.
        x = torch.randn(8, 131, 4, 64, dtype=torch.float32).transpose(1, 2)
        empty = x[..., 64:]
        self.assertEqual((tuple(x.shape), x.stride()), ((8, 4, 131, 64), (33536, 64, 256, 1)))
        expected = torch.ops.aten.cat.default([x, empty], -1).view(32, 131, 64)
        cat_op = fn_op(
            "aten.cat.default",
            worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[slot(0), slot(1)])),
            worker_pb2.OpArg(int_val=-1),
        )
        size_kw = [worker_pb2.NamedOpArg(name="size", value=int_list([32, 131, 64]))]
        for name, view_op in (
            ("cat_view", fn_op("aten.view.default", slot(2), int_list([32, 131, 64]))),
            ("cat_unsafe", fn_op("aten._unsafe_view.default", slot(2), int_list([32, 131, 64]))),
            ("cat_view_kw", fn_op("aten.view.default", slot(2), kwargs=size_kw)),
        ):
            fn, targets = compile_fn(name, 2, [cat_op, view_op], [3])
            self.assertEqual(targets, [worker_server.resolve_aten_op("aten.cat.default"), reshape_fn])
            with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                out = fn.execute(
                    [worker_memory.ResidentTensor(x), worker_memory.ResidentTensor(empty)]
                )[0].tensor
            torch.testing.assert_close(out, expected)
            entry = fn._compiled_entry  # pyright: ignore[reportPrivateUsage]
            assert entry is not None
            self.assertTrue(entry.warmed and entry.compiled is not None)

        # Returning cat alongside a dead view used only by a read-only op still lowers the view.
        saved_fn, saved_targets = compile_fn(
            "cat_saved_and_viewed",
            2,
            [
                cat_op,
                fn_op("aten.view.default", slot(2), int_list([32, 131, 64])),
                fn_op("aten.mul.Scalar", slot(3), worker_pb2.OpArg(float_val=2.0)),
            ],
            [2, 4],
        )
        self.assertIn(reshape_fn, saved_targets)
        with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
            saved_cat, scaled = saved_fn.execute(
                [worker_memory.ResidentTensor(x), worker_memory.ResidentTensor(empty)]
            )
        torch.testing.assert_close(saved_cat.tensor, torch.ops.aten.cat.default([x, empty], -1))
        torch.testing.assert_close(scaled.tensor, expected * 2.0)

        # 2. Mutated views and observably aliased outputs keep their original view op.
        base = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        s1, s2 = worker_pb2.OpArg(float_val=1.0), worker_pb2.OpArg(float_val=2.0)
        v42 = fn_op("aten.view.default", slot(0), int_list([4, 2]))
        add_in = fn_op("aten.add.Scalar", slot(0), s1)

        preserved: list[tuple[str, list[worker_pb2.FunctionOp], list[int], object]] = [
            ("mut_in", [v42, fn_op("aten.add_.Scalar", slot(1), s1)], [0], view_fn),
            ("mut_inter", [add_in, fn_op("aten.view.default", slot(1), int_list([8])), fn_op("aten.add_.Scalar", slot(2), s2)], [1], view_fn),
            ("mut_after", [fn_op("aten.view.default", slot(0), int_list([8])), fn_op("aten.add_.Scalar", slot(0), s1), fn_op("aten.mul.Scalar", slot(1), s2)], [3], view_fn),
            ("alias_out", [v42], [1], view_fn),
            ("co_alias", [add_in, fn_op("aten.view.default", slot(1), int_list([8]))], [1, 2], view_fn),
            ("mut_unsafe", [fn_op("aten._unsafe_view.default", slot(0), int_list([4, 2])), fn_op("aten.add_.Scalar", slot(1), s1)], [0], unsafe_view_fn),
            (
                "mut_chain_unsafe",
                [
                    add_in,
                    fn_op("aten.view.default", slot(1), int_list([4, 2])),
                    fn_op("aten._unsafe_view.default", slot(2), int_list([8])),
                    fn_op("aten.add_.Scalar", slot(3), s2),
                ],
                [1],
                view_fn,
            ),
            (
                "alias_chain_unsafe",
                [
                    fn_op("aten._unsafe_view.default", slot(0), int_list([4, 2])),
                    fn_op("aten._unsafe_view.default", slot(1), int_list([8])),
                ],
                [2],
                unsafe_view_fn,
            ),
        ]
        compiled_preserved: dict[str, worker_server._CompiledFunction] = {}  # pyright: ignore[reportPrivateUsage]
        for name, ops, outs, want_op in preserved:
            fn, targets = compile_fn(name, 1, ops, outs)
            self.assertIn(want_op, targets, msg=name)
            self.assertNotIn(reshape_fn, targets, msg=name)
            compiled_preserved[name] = fn

        inp_mut = base.clone()
        compiled_preserved["mut_in"].execute([worker_memory.ResidentTensor(inp_mut)])
        torch.testing.assert_close(inp_mut, base + 1.0)
        torch.testing.assert_close(
            compiled_preserved["mut_inter"].execute([worker_memory.ResidentTensor(base.clone())])[0].tensor,
            base + 3.0,
        )
        torch.testing.assert_close(
            compiled_preserved["mut_after"].execute([worker_memory.ResidentTensor(base.clone())])[0].tensor,
            (base.reshape(8) + 1.0) * 2.0,
        )
        ro_src = base.clone()
        alias_res = compiled_preserved["alias_out"].execute(
            [worker_memory.ResidentTensor(ro_src, read_only=True)]
        )[0]
        self.assertTrue(alias_res.read_only)
        self.assertEqual(alias_res.tensor.untyped_storage().data_ptr(), ro_src.untyped_storage().data_ptr())
        co_a, co_b = compiled_preserved["co_alias"].execute([worker_memory.ResidentTensor(base.clone())])
        self.assertEqual(co_a.tensor.untyped_storage().data_ptr(), co_b.tensor.untyped_storage().data_ptr())

        self.assertEqual(compiled_preserved["mut_unsafe"].mutates_input_slots, (0,))
        unsafe_mut = base.clone()
        compiled_preserved["mut_unsafe"].execute([worker_memory.ResidentTensor(unsafe_mut)])
        torch.testing.assert_close(unsafe_mut, base + 1.0)
        torch.testing.assert_close(
            compiled_preserved["mut_chain_unsafe"].execute([worker_memory.ResidentTensor(base.clone())])[0].tensor,
            base + 3.0,
        )
        chain_src = base.clone()
        chain_fn = compiled_preserved["alias_chain_unsafe"]
        self.assertEqual(chain_fn.aliased_output_indices, frozenset({0}))
        chain_res = chain_fn.execute([worker_memory.ResidentTensor(chain_src, read_only=True)])[0]
        self.assertTrue(chain_res.read_only)
        self.assertEqual(chain_res.tensor.untyped_storage().data_ptr(), chain_src.untyped_storage().data_ptr())

    def test_define_function_horizontal_mm_split_contiguous_and_views(self) -> None:
        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def int_list(vals: Sequence[int]) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(
                sequence_val=worker_pb2.OpArgList(items=[worker_pb2.OpArg(int_val=v) for v in vals])
            )

        def slot_list(vals: Sequence[int]) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[slot(v) for v in vals]))

        def fn_op(
            op: str, *args: worker_pb2.OpArg, unpack_outputs: int = 0
        ) -> worker_pb2.FunctionOp:
            return worker_pb2.FunctionOp(op=op, args=list(args), unpack_outputs=unpack_outputs)

        device = torch.device("cpu")
        gen = torch.Generator().manual_seed(0)
        wq = torch.randn((8, 6), generator=gen, dtype=torch.float32)
        wk = torch.randn((4, 6), generator=gen, dtype=torch.float32)
        wv = torch.randn((5, 6), generator=gen, dtype=torch.float32)

        # 1. M = 8 (B = 2, S = 4): cat -> t -> mm -> split_with_sizes -> contiguous
        # supports normal (2, 4, N) and boundary-crossing views in both eager and compiled modes.
        x8 = torch.randn((2, 4, 6), generator=gen, dtype=torch.float32)
        x8_2d = x8.view(8, 6)
        want_q8 = torch.mm(x8_2d, wq.t()).view(2, 4, 8)
        want_k8 = torch.mm(x8_2d, wk.t()).view(4, 8)
        want_v8 = torch.mm(x8_2d, wv.t()).view(-1)
        m8_ops = [
            fn_op("aten.view.default", slot(0), int_list([8, 6])),  # 4
            fn_op("aten.cat.default", slot_list([1, 2, 3]), worker_pb2.OpArg(int_val=0)),  # 5
            fn_op("aten.t.default", slot(5)),  # 6
            fn_op("aten.mm.default", slot(4), slot(6)),  # 7
            fn_op(
                "aten.split_with_sizes.default",
                slot(7),
                int_list([8, 4, 5]),
                worker_pb2.OpArg(int_val=1),
                unpack_outputs=3,
            ),  # 8, 9, 10
            fn_op("aten.contiguous.default", slot(8)),  # 11
            fn_op("aten.contiguous.default", slot(9)),  # 12
            fn_op("aten.contiguous.default", slot(10)),  # 13
            fn_op("aten.view.default", slot(11), int_list([2, 4, 8])),  # 14
            fn_op("aten.view.default", slot(12), int_list([4, 8])),  # 15
            fn_op("aten.view.default", slot(13), int_list([-1])),  # 16
        ]
        m8_inputs = [
            worker_memory.ResidentTensor(x8),
            worker_memory.ResidentTensor(wq, read_only=True),
            worker_memory.ResidentTensor(wk, read_only=True),
            worker_memory.ResidentTensor(wv, read_only=True),
        ]
        for do_compile in (False, True):
            fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    session_id="hmm-test",
                    name=f"hmm_m8_{int(do_compile)}",
                    num_inputs=1,
                    bound_input_handles=[101, 102, 103],
                    ops=m8_ops,
                    output_slots=[14, 15, 16],
                    compile=do_compile,
                ),
                device,
            )
            with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                outs = fn.execute(m8_inputs)
            for out, want in zip(outs, (want_q8, want_k8, want_v8), strict=True):
                self.assertTrue(out.tensor.is_contiguous())
                self.assertEqual(list(out.tensor.shape), list(want.shape))
                torch.testing.assert_close(out.tensor, want)

        # Without aten.contiguous.default, boundary-crossing view on M = 8 split fails eagerly.
        fn_uncontig = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                session_id="hmm-test",
                name="hmm_m8_uncontig",
                num_inputs=1,
                bound_input_handles=[101, 102, 103],
                ops=[*m8_ops[:5], fn_op("aten.view.default", slot(9), int_list([4, 8]))],
                output_slots=[11],
                compile=False,
            ),
            device,
        )
        with self.assertRaises(RuntimeError):
            fn_uncontig.execute(m8_inputs)

        # 2. M = 1 (single-token decode): split_with_sizes outputs are contiguous without
        # aten.contiguous.default and feed downstream views and activations directly.
        x1 = torch.randn((1, 1, 6), generator=gen, dtype=torch.float32)
        x1_2d = x1.view(1, 6)
        want_q1 = torch.nn.functional.silu(torch.mm(x1_2d, wq.t()).view(1, 1, 8))
        want_k1 = torch.relu(torch.mm(x1_2d, wk.t()).view(-1))
        m1_ops = [
            fn_op("aten.view.default", slot(0), int_list([1, 6])),  # 3
            fn_op("aten.cat.default", slot_list([1, 2]), worker_pb2.OpArg(int_val=0)),  # 4
            fn_op("aten.t.default", slot(4)),  # 5
            fn_op("aten.mm.default", slot(3), slot(5)),  # 6
            fn_op(
                "aten.split_with_sizes.default",
                slot(6),
                int_list([8, 4]),
                worker_pb2.OpArg(int_val=1),
                unpack_outputs=2,
            ),  # 7, 8
            fn_op("aten.view.default", slot(7), int_list([1, 1, 8])),  # 9
            fn_op("aten.silu.default", slot(9)),  # 10
            fn_op("aten.view.default", slot(8), int_list([-1])),  # 11
            fn_op("aten.relu.default", slot(11)),  # 12
        ]
        m1_inputs = [
            worker_memory.ResidentTensor(x1),
            worker_memory.ResidentTensor(wq, read_only=True),
            worker_memory.ResidentTensor(wk, read_only=True),
        ]
        for do_compile in (False, True):
            fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    session_id="hmm-test",
                    name=f"hmm_m1_{int(do_compile)}",
                    num_inputs=1,
                    bound_input_handles=[101, 102],
                    ops=m1_ops,
                    output_slots=[10, 12],
                    compile=do_compile,
                ),
                device,
            )
            with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                outs = fn.execute(m1_inputs)
            for out, want in zip(outs, (want_q1, want_k1), strict=True):
                self.assertTrue(out.tensor.is_contiguous())
                self.assertEqual(list(out.tensor.shape), list(want.shape))
                torch.testing.assert_close(out.tensor, want)

    def test_define_function_compiled_graph_cache_cross_session_lru_and_fallback(self) -> None:
        def define_scale(
            stub: worker_pb2_grpc.TensorWorkerStub,
            sid: str,
            name: str,
            scale: float,
            *,
            compile_fn: bool = True,
        ) -> int:
            return int(
                stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name=name,
                        num_inputs=1,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.mul.Scalar",
                                args=[
                                    worker_pb2.OpArg(value_slot=0),
                                    worker_pb2.OpArg(float_val=scale),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.add.Scalar",
                                args=[
                                    worker_pb2.OpArg(value_slot=1),
                                    worker_pb2.OpArg(float_val=1.0),
                                ],
                            ),
                        ],
                        output_slots=[2],
                        compile=compile_fn,
                    )
                ).handle
            )

        def call_one(sid: str, fn_handle: int, inp_handle: int) -> torch.Tensor:
            out = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=fn_handle, input_handles=[inp_handle]
                )
            ).outputs[0]
            return self._get_tensor(sid, out.handle)

        s1 = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        s2 = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

        # 1. Identical op DAG across sessions with different names compiles once;
        # compile=False bypasses cache, and a distinct DAG compiles separately.
        with mock.patch.object(
            worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph  # pyright: ignore[reportPrivateUsage]
        ) as compile_spy:
            f1 = define_scale(self.stub, s1, "alpha", 2.0)
            f2 = define_scale(self.stub, s2, "beta", 2.0)
            self.assertEqual(compile_spy.call_count, 1)

            f_eager = define_scale(self.stub, s2, "eager_same_ops", 2.0, compile_fn=False)
            self.assertEqual(compile_spy.call_count, 1)

            f_other = define_scale(self.stub, s2, "different_scale", 3.0)
            self.assertEqual(compile_spy.call_count, 2)

        # Both sessions execute cleanly, including concurrent cold first-time calls.
        x1 = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
        x2 = torch.tensor([0.5, 3.0, -1.5], dtype=torch.float32)
        h1 = self._put_tensor(s1, x1).handle
        h2 = self._put_tensor(s2, x2).handle

        barrier = threading.Barrier(2)
        results: dict[str, torch.Tensor] = {}
        errors: list[BaseException] = []

        def _invoke(tag: str, sid: str, fn_handle: int, inp_handle: int) -> None:
            try:
                barrier.wait(timeout=10.0)
                results[tag] = call_one(sid, fn_handle, inp_handle)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_invoke, args=("s1", s1, f1, h1))
        t2 = threading.Thread(target=_invoke, args=("s2", s2, f2, h2))
        t1.start()
        t2.start()
        t1.join(timeout=60.0)
        t2.join(timeout=60.0)
        self.assertEqual(errors, [])
        torch.testing.assert_close(results["s1"], x1 * 2.0 + 1.0)
        torch.testing.assert_close(results["s2"], x2 * 2.0 + 1.0)
        torch.testing.assert_close(call_one(s2, f_eager, h2), x2 * 2.0 + 1.0)
        torch.testing.assert_close(call_one(s2, f_other, h2), x2 * 3.0 + 1.0)

        # Per-session function names stay isolated, and closing s1 keeps the cache warm for s3.
        s1_stats = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=s1)
            ).functions
        }
        s2_stats = {
            f.handle: f
            for f in self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=s2)
            ).functions
        }
        self.assertEqual(s1_stats[f1].name, "alpha")
        self.assertEqual(s2_stats[f2].name, "beta")
        self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=s1))
        s3 = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        with mock.patch.object(
            worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph  # pyright: ignore[reportPrivateUsage]
        ) as compile_spy:
            f3 = define_scale(self.stub, s3, "gamma", 2.0)
            self.assertEqual(compile_spy.call_count, 0)
        h3 = self._put_tensor(s3, x1).handle
        torch.testing.assert_close(call_one(s3, f3, h3), x1 * 2.0 + 1.0)

        # 2. Concurrent cold calls serialize under the per-entry lock without overlapping.
        active_cold = 0
        max_concurrent_cold = 0
        cold_entered = threading.Event()
        cold_release = threading.Event()
        cold_calls = 0

        def _slow_cold_compiled(t: torch.Tensor) -> tuple[torch.Tensor]:
            nonlocal active_cold, max_concurrent_cold, cold_calls
            cold_calls += 1
            if cold_calls == 1:
                active_cold += 1
                max_concurrent_cold = max(max_concurrent_cold, active_cold)
                cold_entered.set()
                cold_release.wait(timeout=5.0)
                active_cold -= 1
            return (t * 4.0 + 1.0,)

        with mock.patch.object(
            worker_server,
            "_compile_op_graph",
            return_value=worker_server._CompiledOpGraph(_slow_cold_compiled, "inductor"),  # pyright: ignore[reportPrivateUsage]
        ):
            c2 = define_scale(self.stub, s2, "cold_lock_a", 4.0)
            c3 = define_scale(self.stub, s3, "cold_lock_b", 4.0)

        lock_results: dict[str, torch.Tensor] = {}
        lock_errors: list[BaseException] = []

        def _call_cold(tag: str, sid: str, fn_handle: int, inp_handle: int) -> None:
            try:
                lock_results[tag] = call_one(sid, fn_handle, inp_handle)
            except BaseException as exc:
                lock_errors.append(exc)

        tc1 = threading.Thread(target=_call_cold, args=("s2", s2, c2, h2))
        tc1.start()
        self.assertTrue(cold_entered.wait(timeout=5.0))
        tc2 = threading.Thread(target=_call_cold, args=("s3", s3, c3, h3))
        tc2.start()
        time.sleep(0.05)
        self.assertEqual(cold_calls, 1)
        cold_release.set()
        tc1.join(timeout=10.0)
        tc2.join(timeout=10.0)
        self.assertEqual(lock_errors, [])
        self.assertEqual(max_concurrent_cold, 1)
        self.assertEqual(cold_calls, 2)
        torch.testing.assert_close(lock_results["s2"], x2 * 4.0 + 1.0)
        torch.testing.assert_close(lock_results["s3"], x1 * 4.0 + 1.0)

        # 3. Define-time and call-time failures evict and do not poison the cache.
        with (
            mock.patch.object(torch, "compile", side_effect=RuntimeError("define boom")),
            self.assertLogs("vxpu.worker_server", level="WARNING"),
        ):
            define_scale(self.stub, s2, "define_fail", 5.0)

        bad_calls = 0

        def _failing_compiled(*_args: object) -> object:
            nonlocal bad_calls
            bad_calls += 1
            raise RuntimeError("cold backend boom")

        with mock.patch.object(torch, "compile", return_value=_failing_compiled) as bad_compile:
            fb_s2 = define_scale(self.stub, s2, "call_fail_s2", 5.0)
            fb_s3 = define_scale(self.stub, s3, "call_fail_s3", 5.0)
            self.assertEqual(bad_compile.call_count, 1)

        with self.assertLogs("vxpu.worker_server", level="WARNING"):
            out_fb_s2 = call_one(s2, fb_s2, h2)
        # Session 3 shares the invalidated entry and runs eagerly without calling it again.
        out_fb_s3 = call_one(s3, fb_s3, h3)
        self.assertEqual(bad_calls, 1)
        torch.testing.assert_close(out_fb_s2, x2 * 5.0 + 1.0)
        torch.testing.assert_close(out_fb_s3, x1 * 5.0 + 1.0)

        # Because the failed entry was evicted, a subsequent DefineFunction compiles fresh.
        with mock.patch.object(
            worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph  # pyright: ignore[reportPrivateUsage]
        ) as recover_spy:
            recovered = define_scale(self.stub, s3, "recovered", 5.0)
            self.assertEqual(recover_spy.call_count, 1)
        torch.testing.assert_close(call_one(s3, recovered, h3), x1 * 5.0 + 1.0)

        # 4. Bounded LRU eviction and servicer.close() cache cleanup.
        lru_server, lru_servicer = worker_server.create_server(
            device="cpu", keep_alive_s=0, max_compiled_functions=2
        )
        lru_port = lru_server.add_insecure_port("127.0.0.1:0")
        lru_server.start()
        lru_channel = grpc.insecure_channel(f"127.0.0.1:{lru_port}")
        try:
            lru_stub = worker_pb2_grpc.TensorWorkerStub(lru_channel)
            lsid = lru_stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

            def _fake_compile(
                _fn: object,
                _dev: torch.device,
                *,
                inductor_cache_dir: str = "",
                xla_cache_dir: str = "",
                torchtpu_cache_dir: str = "",
            ) -> worker_server._CompiledOpGraph:  # pyright: ignore[reportPrivateUsage]
                del inductor_cache_dir, xla_cache_dir, torchtpu_cache_dir

                def _run(x: torch.Tensor) -> tuple[torch.Tensor]:
                    return (x,)

                return worker_server._CompiledOpGraph(_run, "inductor")  # pyright: ignore[reportPrivateUsage]

            with mock.patch.object(
                worker_server,
                "_compile_op_graph",
                side_effect=_fake_compile,
            ) as lru_compile:
                for name, scale in (
                    ("g1", 1.0),
                    ("g2", 2.0),
                    ("g1_hit", 1.0),
                    ("g3", 3.0),
                    ("g1_still_hit", 1.0),
                    ("g2_evicted", 2.0),
                ):
                    define_scale(lru_stub, lsid, name, scale)
                self.assertEqual(lru_compile.call_count, 4)
            self.assertEqual(len(lru_servicer._compiled_graph_cache), 2)  # pyright: ignore[reportPrivateUsage]
        finally:
            lru_channel.close()
            lru_server.stop(grace=1)
            lru_servicer.close()
        self.assertEqual(len(lru_servicer._compiled_graph_cache), 0)  # pyright: ignore[reportPrivateUsage]

    def test_define_function_persistent_inductor_fx_graph_cache(self) -> None:
        from torch._dynamo.utils import counters
        from torch._inductor import config as inductor_config, utils as inductor_utils

        def run_once(
            *,
            package_dir: str = "",
            inductor_cache_dir: str = "",
            x: torch.Tensor,
        ) -> torch.Tensor:
            srv, servicer = worker_server.create_server(
                device="cpu",
                keep_alive_s=0,
                package_dir=package_dir,
                inductor_cache_dir=inductor_cache_dir,
            )
            port = srv.add_insecure_port("127.0.0.1:0")
            srv.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                put_resp = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=list(x.shape),
                        dtype=worker_server.dtype_to_name(x.dtype),
                        data=worker_server.tensor_to_bytes(x),
                    )
                )
                fn_resp = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="persist_scale",
                        num_inputs=1,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.mul.Scalar",
                                args=[
                                    worker_pb2.OpArg(value_slot=0),
                                    worker_pb2.OpArg(float_val=3.5),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.add.Scalar",
                                args=[
                                    worker_pb2.OpArg(value_slot=1),
                                    worker_pb2.OpArg(float_val=2.0),
                                ],
                            ),
                        ],
                        output_slots=[2],
                        compile=True,
                    )
                )
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid,
                        handle=fn_resp.handle,
                        input_handles=[put_resp.tensor.handle],
                    )
                )
                got = stub.GetTensor(
                    worker_pb2.GetTensorRequest(
                        session_id=sid, handle=call_resp.outputs[0].handle
                    )
                )
                return worker_server.bytes_to_tensor(
                    got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                )
            finally:
                channel.close()
                srv.stop(grace=1)
                servicer.close()

        prev_fx_graph_cache = inductor_config.fx_graph_cache
        with tempfile.TemporaryDirectory(prefix="vxpu-inductor-cache-") as td:
            pkg_dir = os.path.join(td, "packages")
            expected_cache_dir = os.path.abspath(os.path.join(pkg_dir, "inductor"))
            explicit_dir = os.path.abspath(os.path.join(td, "explicit-inductor"))
            other_pkg_dir = os.path.join(td, "other-packages")
            blocked_path = os.path.join(td, "not-a-dir")
            with open(blocked_path, "w", encoding="utf-8") as f:
                f.write("blocked")

            base_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE")
            }
            define_req = worker_pb2.DefineFunctionRequest(
                session_id="fx-cache-check",
                name="persist_scale",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(float_val=3.5),
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.add.Scalar",
                        args=[
                            worker_pb2.OpArg(value_slot=1),
                            worker_pb2.OpArg(float_val=2.0),
                        ],
                    ),
                ],
                output_slots=[2],
                compile=True,
            )
            x1 = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
            x2 = torch.tensor([0.5, 3.0, -1.5], dtype=torch.float32)
            try:
                # 1. Cold worker populates <package_dir>/inductor and restarted worker hits it.
                with mock.patch.dict(os.environ, base_env, clear=True):
                    torch.compiler.reset()
                    inductor_utils.clear_caches()
                    counters.clear()

                    out1 = run_once(package_dir=pkg_dir, x=x1)
                    torch.testing.assert_close(out1, x1 * 3.5 + 2.0)
                    self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), expected_cache_dir)
                    fxgraph_dir = os.path.join(expected_cache_dir, "fxgraph")
                    self.assertTrue(os.path.isdir(fxgraph_dir))
                    cached_files = [
                        os.path.join(root, fname)
                        for root, _dirs, files in os.walk(fxgraph_dir)
                        for fname in files
                    ]
                    self.assertGreater(len(cached_files), 0)
                    self.assertGreaterEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

                    # Simulate a fresh worker restart against the same package_dir.
                    os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
                    torch.compiler.reset()
                    inductor_utils.clear_caches()
                    counters.clear()

                    out2 = run_once(package_dir=pkg_dir, x=x2)
                    torch.testing.assert_close(out2, x2 * 3.5 + 2.0)
                    self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), expected_cache_dir)
                    self.assertGreaterEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
                    self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)

                # 2. Explicit TORCHINDUCTOR_CACHE_DIR override is preserved and never clobbered.
                override_env = dict(base_env, TORCHINDUCTOR_CACHE_DIR=explicit_dir)
                with mock.patch.dict(os.environ, override_env, clear=True):
                    torch.compiler.reset()
                    inductor_utils.clear_caches()
                    out3 = run_once(package_dir=other_pkg_dir, x=x1)
                    torch.testing.assert_close(out3, x1 * 3.5 + 2.0)
                    self.assertEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), explicit_dir)
                    self.assertFalse(os.path.exists(os.path.join(other_pkg_dir, "inductor")))

                # 3. Explicit TORCHINDUCTOR_FX_GRAPH_CACHE=0 keeps fx_graph_cache disabled,
                # whereas unsetting it re-enables fx_graph_cache on the compiling thread.
                disabled_env = dict(base_env, TORCHINDUCTOR_FX_GRAPH_CACHE="0")
                with mock.patch.dict(os.environ, disabled_env, clear=True):
                    inductor_config.fx_graph_cache = False
                    worker_server.compile_function(
                        define_req, torch.device("cpu"), inductor_cache_dir=expected_cache_dir
                    )
                    self.assertFalse(inductor_config.fx_graph_cache)
                with mock.patch.dict(os.environ, base_env, clear=True):
                    inductor_config.fx_graph_cache = False
                    worker_server.compile_function(
                        define_req, torch.device("cpu"), inductor_cache_dir=expected_cache_dir
                    )
                    self.assertTrue(inductor_config.fx_graph_cache)

                # 4. Unwritable cache path logs a warning and degrades cleanly.
                with mock.patch.dict(os.environ, base_env, clear=True):
                    torch.compiler.reset()
                    inductor_utils.clear_caches()
                    with self.assertLogs("vxpu.worker_server", level="WARNING") as cm:
                        out4 = run_once(inductor_cache_dir=blocked_path, x=x2)
                    torch.testing.assert_close(out4, x2 * 3.5 + 2.0)
                    self.assertNotEqual(os.environ.get("TORCHINDUCTOR_CACHE_DIR"), blocked_path)
                    self.assertTrue(
                        any("not writable" in msg for msg in cm.output),
                        f"expected unwritable cache warning, got: {cm.output}",
                    )
            finally:
                inductor_config.fx_graph_cache = prev_fx_graph_cache
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

    def test_define_function_cuda_inductor_prologue_fusion(self) -> None:
        from torch._dynamo.utils import counters
        from torch._inductor import (
            config as inductor_config,
            graph as inductor_graph,
            utils as inductor_utils,
        )

        req = worker_pb2.DefineFunctionRequest(
            session_id="prologue-fusion-check",
            name="scale_add",
            num_inputs=1,
            ops=[
                worker_pb2.FunctionOp(
                    op="aten.mul.Scalar",
                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.5)],
                ),
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=1.25)],
                ),
            ],
            output_slots=[2],
            compile=True,
        )
        x = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
        expected = x * 2.5 + 1.25
        prev_prologue = inductor_config.prologue_fusion
        prev_fx_cache = inductor_config.fx_graph_cache
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_PROLOGUE_FUSION")
        }
        observed: list[bool] = []
        orig_run = inductor_graph.GraphLowering.run

        def spy_run(self_graph: inductor_graph.GraphLowering, *args: object, **kwargs: object) -> object:
            observed.append(bool(inductor_config.prologue_fusion))
            return orig_run(self_graph, *args, **kwargs)  # pyright: ignore[reportArgumentType]

        def reset_inductor() -> None:
            torch.compiler.reset()
            inductor_utils.clear_caches()
            counters.clear()
            observed.clear()
            inductor_config.prologue_fusion = False

        def run_on_worker_thread(
            fn: worker_server._CompiledFunction,  # pyright: ignore[reportPrivateUsage]
        ) -> torch.Tensor:
            out_holder: list[torch.Tensor] = []
            err_holder: list[BaseException] = []

            def _target() -> None:
                try:
                    inductor_config.prologue_fusion = False
                    out_holder.append(fn.execute([worker_memory.ResidentTensor(x)])[0].tensor)
                except BaseException as exc:
                    err_holder.append(exc)

            t = threading.Thread(target=_target)
            t.start()
            t.join(timeout=60.0)
            self.assertEqual(err_holder, [])
            return out_holder[0]

        with tempfile.TemporaryDirectory(prefix="vxpu-prologue-cache-") as td:
            try:
                # 1. CUDA enables prologue_fusion via per-compile options without mutating global config.
                with (
                    mock.patch.dict(os.environ, base_env, clear=True),
                    mock.patch.object(inductor_graph.GraphLowering, "run", spy_run),
                    mock.patch.object(torch, "compile", wraps=torch.compile) as compile_spy,
                ):
                    reset_inductor()
                    cuda_fn = worker_server.compile_function(req, torch.device("cuda:0"), inductor_cache_dir=td)
                    self.assertEqual(compile_spy.call_args.kwargs.get("options"), {"prologue_fusion": True})
                    self.assertFalse(inductor_config.prologue_fusion)
                    cuda_key_on = cuda_fn._compiled_entry.key  # pyright: ignore[reportOptionalMemberAccess, reportPrivateUsage]

                    torch.testing.assert_close(run_on_worker_thread(cuda_fn), expected)
                    self.assertEqual(observed, [True])
                    self.assertGreaterEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

                    # Warm persistent cache hit with prologue_fusion active.
                    reset_inductor()
                    cuda_fn_warm = worker_server.compile_function(req, torch.device("cuda:0"), inductor_cache_dir=td)
                    self.assertEqual(
                        cuda_fn_warm._compiled_entry.key,  # pyright: ignore[reportOptionalMemberAccess, reportPrivateUsage]
                        cuda_key_on,
                    )
                    torch.testing.assert_close(run_on_worker_thread(cuda_fn_warm), expected)
                    self.assertGreaterEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
                    self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)

                # 2. Explicit TORCHINDUCTOR_PROLOGUE_FUSION=0 is preserved and gets distinct cache keys.
                with (
                    mock.patch.dict(os.environ, dict(base_env, TORCHINDUCTOR_PROLOGUE_FUSION="0"), clear=True),
                    mock.patch.object(inductor_graph.GraphLowering, "run", spy_run),
                    mock.patch.object(torch, "compile", wraps=torch.compile) as compile_spy,
                ):
                    reset_inductor()
                    cuda_fn_off = worker_server.compile_function(req, torch.device("cuda:0"), inductor_cache_dir=td)
                    self.assertIsNone(compile_spy.call_args.kwargs.get("options"))
                    self.assertFalse(inductor_config.prologue_fusion)
                    self.assertNotEqual(
                        cuda_fn_off._compiled_entry.key,  # pyright: ignore[reportOptionalMemberAccess, reportPrivateUsage]
                        cuda_key_on,
                    )
                    torch.testing.assert_close(run_on_worker_thread(cuda_fn_off), expected)
                    self.assertEqual(observed, [False])
                    self.assertGreaterEqual(counters["inductor"]["fxgraph_cache_miss"], 1)

                # 3. CPU compilation leaves prologue_fusion untouched.
                with (
                    mock.patch.dict(os.environ, base_env, clear=True),
                    mock.patch.object(inductor_graph.GraphLowering, "run", spy_run),
                    mock.patch.object(torch, "compile", wraps=torch.compile) as compile_spy,
                ):
                    reset_inductor()
                    cpu_fn = worker_server.compile_function(
                        req, torch.device("cpu"), inductor_cache_dir=os.path.join(td, "cpu")
                    )
                    self.assertIsNone(compile_spy.call_args.kwargs.get("options"))
                    self.assertFalse(inductor_config.prologue_fusion)
                    torch.testing.assert_close(run_on_worker_thread(cpu_fn), expected)
                    self.assertEqual(observed, [False])

                # 4. XLA compilation dispatches to OpenXLA and never touches Inductor prologue_fusion.
                def _identity_module(mod: torch.nn.Module) -> torch.nn.Module:
                    return mod

                with (
                    mock.patch.dict(os.environ, base_env, clear=True),
                    mock.patch.object(worker_server.xla_runtime, "compile_module", side_effect=_identity_module) as xla_compile,
                    mock.patch.object(torch, "compile", wraps=torch.compile) as compile_spy,
                ):
                    inductor_config.prologue_fusion = False
                    worker_server.compile_function(req, torch.device("xla:0"))
                    self.assertEqual(xla_compile.call_count, 1)
                    self.assertEqual(compile_spy.call_count, 0)
                    self.assertFalse(inductor_config.prologue_fusion)
            finally:
                inductor_config.prologue_fusion = prev_prologue
                inductor_config.fx_graph_cache = prev_fx_cache
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

    def test_define_function_compile_mode_validation_options_and_cache_key(self) -> None:
        server, servicer = worker_server.create_server(max_workers=1, device="cpu", keep_alive_s=0)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            ops = [
                worker_pb2.FunctionOp(
                    op="aten.mul.Scalar",
                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
                ),
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=1.0)],
                ),
            ]
            # Unknown compile_mode fails with INVALID_ARGUMENT regardless of compile flag.
            for bad_mode, compile_flag in (("max-autotune", True), ("bogus", False)):
                with self.assertRaises(grpc.RpcError) as cm:
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="bad_mode",
                            num_inputs=1,
                            ops=ops,
                            output_slots=[2],
                            compile=compile_flag,
                            compile_mode=bad_mode,
                        )
                    )
                self.assertEqual(cm.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

            # Non-CUDA (CPU) accepts "", "default", and "reduce-overhead" and shares one cache key.
            x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
            hx = stub.PutTensor(
                worker_pb2.PutTensorRequest(
                    session_id=sid,
                    shape=list(x.shape),
                    dtype=worker_server.dtype_to_name(x.dtype),
                    data=worker_server.tensor_to_bytes(x),
                )
            ).tensor.handle
            for mode in ("", "default", "reduce-overhead"):
                fn_resp = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name=f"cpu_{mode or 'empty'}",
                        num_inputs=1,
                        ops=ops,
                        output_slots=[2],
                        compile=True,
                        compile_mode=mode,
                    )
                )
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_resp.handle, input_handles=[hx])
                )
                got_resp = stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=sid, handle=call_resp.outputs[0].handle)
                )
                got = worker_server.bytes_to_tensor(
                    got_resp.data, list(got_resp.tensor.shape), got_resp.tensor.dtype, torch.device("cpu")
                )
                torch.testing.assert_close(got, x * 2.0 + 1.0)
            self.assertEqual(len(servicer._compiled_graph_cache), 1)  # pyright: ignore[reportPrivateUsage]
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

        # On CUDA, cache keys separate default from reduce-overhead, AOTI stays enabled
        # when define_aoti_dir is set, and without AOTI per-compile options enable
        # triton.cudagraphs alongside prologue_fusion + cudagraph_mark_step_begin().
        req_empty = worker_pb2.DefineFunctionRequest(
            name="f", num_inputs=1, ops=ops, output_slots=[2], compile=True, compile_mode=""
        )
        req_default = worker_pb2.DefineFunctionRequest(
            name="f", num_inputs=1, ops=ops, output_slots=[2], compile=True, compile_mode="default"
        )
        req_ro = worker_pb2.DefineFunctionRequest(
            name="f", num_inputs=1, ops=ops, output_slots=[2], compile=True, compile_mode="reduce-overhead"
        )
        base_env = {k: v for k, v in os.environ.items() if k != "TORCHINDUCTOR_PROLOGUE_FUSION"}
        with tempfile.TemporaryDirectory(prefix="vxpu-compile-mode-") as td:
            cache = worker_server._CompiledGraphCache()  # pyright: ignore[reportPrivateUsage]

            def _identity_compile(mod: torch.nn.Module, **_kw: object) -> torch.nn.Module:
                return mod

            with (
                mock.patch.dict(os.environ, base_env, clear=True),
                mock.patch.object(torch, "compile", side_effect=_identity_compile) as compile_spy,
            ):
                fn_empty = worker_server.compile_function(
                    req_empty, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=td
                )
                fn_default = worker_server.compile_function(
                    req_default, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=td
                )
                fn_ro = worker_server.compile_function(
                    req_ro, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=td
                )
                self.assertIsNotNone(fn_empty._compiled_entry)  # pyright: ignore[reportPrivateUsage]
                self.assertIsNotNone(fn_default._compiled_entry)  # pyright: ignore[reportPrivateUsage]
                self.assertIsNotNone(fn_ro._compiled_entry)  # pyright: ignore[reportPrivateUsage]
                assert fn_empty._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                assert fn_default._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                assert fn_ro._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fn_empty._compiled_entry.key, fn_default._compiled_entry.key)  # pyright: ignore[reportPrivateUsage]
                self.assertNotEqual(fn_empty._compiled_entry.key, fn_ro._compiled_entry.key)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fn_empty._compiled_entry.define_aoti_dir, td)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fn_ro._compiled_entry.define_aoti_dir, td)  # pyright: ignore[reportPrivateUsage]
                self.assertTrue(fn_ro._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]

                # Without define_aoti_dir, reduce-overhead compiles through Inductor CUDA graphs.
                fn_ro_ind = worker_server.compile_function(
                    req_ro, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=""
                )
                assert fn_ro_ind._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fn_ro_ind._compiled_entry.define_aoti_dir, "")  # pyright: ignore[reportPrivateUsage]
                self.assertTrue(fn_ro_ind._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]
                import torch._inductor.config as inductor_config

                want_opts: dict[str, object] = {"prologue_fusion": True, "triton.cudagraphs": True}
                if hasattr(inductor_config.triton, "cudagraph_trees_generation_cloning"):
                    want_opts["triton.cudagraph_trees_generation_cloning"] = "user_visible"
                self.assertEqual(compile_spy.call_args.kwargs.get("options"), want_opts)

                x_ro = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
                with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark_spy:
                    out = fn_ro_ind.execute([worker_memory.ResidentTensor(x_ro, read_only=True)])
                    self.assertEqual(mark_spy.call_count, 1)
                    self.assertEqual(getattr(x_ro, "_dynamo_static_input_type", None), "unguarded")
                    torch.testing.assert_close(out[0].tensor, x_ro * 2.0 + 1.0)

            # Compilation failure under reduce-overhead falls back cleanly to eager execution.
            with (
                mock.patch.dict(os.environ, base_env, clear=True),
                mock.patch.object(torch, "compile", side_effect=RuntimeError("cudagraph unsupported")),
            ):
                fn_fail = worker_server.compile_function(req_ro, torch.device("cuda:0"))
                self.assertIsNone(fn_fail._compiled_entry)  # pyright: ignore[reportPrivateUsage]
                x_fb = torch.tensor([4.0, 5.0], dtype=torch.float32)
                out_fb = fn_fail.execute([worker_memory.ResidentTensor(x_fb)])
                torch.testing.assert_close(out_fb[0].tensor, x_fb * 2.0 + 1.0)

    def test_define_function_aoti_cudagraph_execution(self) -> None:
        """Verifies per-function AOTI CUDA graphs: capture, replay, sharing, broadcast, promotion, fallback."""
        import gc
        import weakref

        from torch.utils import _pytree as pytree

        op_arg, fn_op, res = worker_pb2.OpArg, worker_pb2.FunctionOp, worker_memory.ResidentTensor
        # Inputs: 0=kv (mutated), 1=delta (dynamic), 2=w_ro (read_only), 3=w_persist, 4=w_bound.
        ops = [
            fn_op(op="aten.add_.Tensor", args=[op_arg(value_slot=0), op_arg(value_slot=1)]),
            fn_op(op="aten.add.Tensor", args=[op_arg(value_slot=5), op_arg(value_slot=2)]),
            fn_op(op="aten.mul.Tensor", args=[op_arg(value_slot=6), op_arg(value_slot=3)]),
            fn_op(op="aten.add.Tensor", args=[op_arg(value_slot=7), op_arg(value_slot=4)]),
        ]
        req = worker_pb2.DefineFunctionRequest(
            name="aoti_cg_step", num_inputs=4, ops=ops, output_slots=[8, 5],
            compile=True, compile_mode="reduce-overhead", bound_input_handles=[101],
        )
        wl_req = worker_pb2.DefineFunctionRequest(
            name="aoti_wl", num_inputs=2, output_slots=[2], compile=True, compile_mode="reduce-overhead",
            ops=[fn_op(while_loop=worker_pb2.WhileLoopOp(
                carried_slots=[0], invariant_slots=[1], max_iterations=4,
                cond=worker_pb2.FunctionSubgraph(
                    num_inputs=2, output_slots=[2],
                    ops=[fn_op(op="aten.lt.Scalar", args=[op_arg(value_slot=0), op_arg(int_val=2)])],
                ),
                body=worker_pb2.FunctionSubgraph(
                    num_inputs=2, output_slots=[2],
                    ops=[fn_op(op="aten.add.Scalar", args=[op_arg(value_slot=0), op_arg(int_val=1)])],
                ),
            ))],
        )

        capturing: list[_FakeCUDAGraph | None] = [None]
        counts = [0, 0]  # [captures, replays]
        on_capture: list[Callable[[], None]] = []

        class _FakeCUDAGraph:
            def __init__(self) -> None:
                self.fn: Callable[[], None] | None = None

            def replay(self) -> None:
                counts[1] += 1
                assert self.fn is not None
                self.fn()

        @contextlib.contextmanager
        def _fake_graph(g: _FakeCUDAGraph) -> Generator[None, None, None]:
            if on_capture:
                on_capture[0]()
            counts[0] += 1
            capturing[0] = g
            try:
                yield
            finally:
                capturing[0] = None

        def _noop_sync(*_a: object, **_kw: object) -> None:
            return None

        class _FakeLoader:
            def __init__(self) -> None:
                self.eager_calls = 0

            def get_call_spec(self) -> Sequence[str]:
                return ()

            def run(self, inputs: list[torch.Tensor]) -> list[object]:
                kv_t, delta_t, w_ro_t, w_p_t, w_b_t = inputs
                if (g := capturing[0]) is not None:
                    out_buf = torch.empty_like(kv_t)
                    refs = tuple(weakref.ref(t) for t in (kv_t, w_ro_t, w_p_t, w_b_t))

                    def _replay() -> None:
                        kv_l, ro_l, p_l, b_l = (r() for r in refs)
                        assert kv_l is not None and ro_l is not None and p_l is not None and b_l is not None
                        kv_l.add_(delta_t)
                        out_buf.copy_((kv_l + ro_l) * p_l + b_l)

                    g.fn = _replay
                    return [out_buf, kv_t]
                self.eager_calls += 1
                kv_t.add_(delta_t)
                return [(kv_t + w_ro_t) * w_p_t + w_b_t, kv_t]

        out_spec = pytree.tree_flatten((torch.empty(0), torch.empty(0)))[1]
        w_ro = torch.tensor([1.0, 2.0, 3.0])
        w_p1 = torch.tensor([2.0, 2.0, 2.0])
        w_p2 = torch.tensor([3.0, 3.0, 3.0])
        w_b = torch.tensor([0.5, 0.5, 0.5])

        def _mk(kv_t: torch.Tensor, delta_t: torch.Tensor, wp: torch.Tensor = w_p1) -> list[worker_memory.ResidentTensor]:
            return [res(kv_t), res(delta_t), res(w_ro, read_only=True), res(wp), res(w_b)]

        with tempfile.TemporaryDirectory(prefix="vxpu-aoti-cg-") as td:
            # while_loop.cond and body both keep define_aoti_dir; only body enables CUDA graphs.
            wl_fn = worker_server.compile_function(wl_req, torch.device("cuda:0"), define_aoti_dir=td)
            wl_op = wl_fn.ops[0].while_loop
            assert wl_op is not None and wl_op.cond._compiled_entry and wl_op.body._compiled_entry  # pyright: ignore[reportPrivateUsage]
            self.assertEqual((wl_op.cond._compiled_entry.define_aoti_dir, wl_op.cond._compiled_entry.use_cudagraphs), (td, False))  # pyright: ignore[reportPrivateUsage]
            self.assertEqual((wl_op.body._compiled_entry.define_aoti_dir, wl_op.body._compiled_entry.use_cudagraphs), (td, True))  # pyright: ignore[reportPrivateUsage]

            # Two _CompiledFunctions sharing one cache entry & package keep independent CUDA graphs.
            cache = worker_server._CompiledGraphCache()  # pyright: ignore[reportPrivateUsage]
            fn_a = worker_server.compile_function(req, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=td)
            fn_b = worker_server.compile_function(req, torch.device("cuda:0"), compiled_cache=cache, define_aoti_dir=td)
            assert fn_a._compiled_entry is fn_b._compiled_entry and fn_a._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]

            loader = _FakeLoader()
            pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
                name="aoti_cg_step", num_inputs=5, num_outputs=2, mutated_inputs=frozenset({0}),
                _loader=loader, _out_spec=out_spec, output_input_aliases=(frozenset(), frozenset({0})),
            )
            kv_a, kv_b = torch.zeros(3), torch.ones(3) * 5.0

            with (
                mock.patch.object(aoti, "target_device", return_value="cuda:mock"),
                mock.patch.object(worker_server, "_load_or_compile_define_aoti_package", return_value=pkg),
                mock.patch.object(torch.cuda, "CUDAGraph", _FakeCUDAGraph),
                mock.patch.object(torch.cuda, "graph", _fake_graph),
                mock.patch.object(torch.cuda, "synchronize", _noop_sync),
            ):
                # Warm + capture fn_a; verify output isolation and static=(0,2,3,4), dynamic=(1).
                fn_a.execute(_mk(kv_a, torch.tensor([1.0, 1.0, 1.0])))
                out_a2 = fn_a.execute(_mk(kv_a, torch.tensor([2.0, 0.0, -1.0])))
                want_a2 = (torch.tensor([3.0, 1.0, 0.0]) + w_ro) * w_p1 + w_b
                self.assertEqual((loader.eager_calls, counts[0], counts[1]), (1, 1, 1))
                st_a = next(iter(fn_a._aoti_cudagraphs._states.values()))  # pyright: ignore[reportPrivateUsage]
                self.assertEqual([s.slot for s in st_a.static_inputs], [0, 2, 3, 4])
                self.assertEqual([d.slot for d in st_a.dynamic_buffers], [1])
                self.assertIs(out_a2[1].tensor, kv_a)

                out_a3 = fn_a.execute(_mk(kv_a, torch.tensor([0.5, 1.5, 2.5])))
                torch.testing.assert_close(out_a2[0].tensor, want_a2)  # Call 2 output not overwritten
                torch.testing.assert_close(out_a3[0].tensor, (kv_a + w_ro) * w_p1 + w_b)

                # Warm + capture fn_b with distinct static kv_b; alternating fn_a/fn_b does not thrash.
                fn_b.execute(_mk(kv_b, torch.tensor([1.0, 1.0, 1.0])))
                fn_b.execute(_mk(kv_b, torch.tensor([2.0, 2.0, 2.0])))
                self.assertEqual(counts[0], 2)
                fn_a.execute(_mk(kv_a, torch.tensor([1.0, 0.0, 0.0])))
                fn_b.execute(_mk(kv_b, torch.tensor([0.0, 1.0, 0.0])))
                self.assertEqual(counts[0], 2)  # Zero extra captures on alternating calls

                # Closing fn_b frees its graph while shared pkg and fn_a's graph stay live.
                fn_b.close()
                self.assertEqual(len(fn_b._aoti_cudagraphs._states), 0)  # pyright: ignore[reportPrivateUsage]
                self.assertIsNotNone(pkg._loader)  # pyright: ignore[reportPrivateUsage]
                fn_a.execute(_mk(kv_a, torch.tensor([0.0, 0.0, 1.0])))
                self.assertEqual(counts[0], 2)

                # Stale graph is freed before re-capture when static KV address changes, and not pinned.
                old_g_ref = weakref.ref(st_a.graph)
                del st_a
                seen_old_dead: list[bool] = []
                on_capture.append(lambda: (gc.collect(), seen_old_dead.append(old_g_ref() is None))[1])
                kv_a2 = torch.ones(3) * 10.0
                kv_a2_ref = weakref.ref(kv_a2)
                out_a4 = fn_a.execute(_mk(kv_a2, torch.tensor([1.0, 2.0, 3.0])))
                on_capture.clear()
                self.assertEqual(seen_old_dead, [True])
                self.assertEqual(counts[0], 3)
                torch.testing.assert_close(out_a4[0].tensor, (kv_a2 + w_ro) * w_p1 + w_b)

                # Persistent input swap (w_p1 -> w_p2 -> w_p2) re-captures dynamic, then promotes back to static.
                fn_a.execute(_mk(kv_a2, torch.tensor([0.0, 0.0, 0.0]), wp=w_p2))
                st_swap = next(iter(fn_a._aoti_cudagraphs._states.values()))  # pyright: ignore[reportPrivateUsage]
                self.assertFalse(st_swap.static_mask[3])
                out_prom = fn_a.execute(_mk(kv_a2, torch.tensor([1.0, 1.0, 1.0]), wp=w_p2))
                st_prom = next(iter(fn_a._aoti_cudagraphs._states.values()))  # pyright: ignore[reportPrivateUsage]
                self.assertTrue(st_prom.static_mask[3])
                torch.testing.assert_close(out_prom[0].tensor, (kv_a2 + w_ro) * w_p2 + w_b)
                del st_swap, st_prom, out_a4, out_prom, kv_a2
                gc.collect()
                self.assertIsNone(kv_a2_ref())

                # Stride-0 expanded dynamic input captures and replays cleanly; overlapping view runs eager
                # without permanently disabling CUDA graphs.
                cg_bcast = worker_server._AOTICudagraphCache()  # pyright: ignore[reportPrivateUsage]
                b_loader = _FakeLoader()
                b_pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
                    name="bcast", num_inputs=5, num_outputs=2, mutated_inputs=frozenset({0}),
                    _loader=b_loader, _out_spec=out_spec,
                )
                kv_bc = torch.zeros((2, 3))
                w_bc = torch.ones((2, 3))
                mask = (True, False, True, True, True)
                def _mk_bc(d: torch.Tensor) -> list[worker_memory.ResidentTensor]:
                    return [res(kv_bc), res(d), res(w_bc, read_only=True), res(w_bc), res(w_bc)]

                cg_bcast.execute("k_b", b_pkg, torch.device("cuda:0"), _mk_bc(torch.tensor([1.0, 2.0, 3.0]).expand(2, 3)), mask)
                cg_bcast.execute("k_b", b_pkg, torch.device("cuda:0"), _mk_bc(torch.tensor([2.0, 1.0, 0.0]).expand(2, 3)), mask)
                cg_bcast.execute("k_b", b_pkg, torch.device("cuda:0"), _mk_bc(torch.tensor([0.5, 0.5, 0.5]).expand(2, 3)), mask)
                torch.testing.assert_close(kv_bc, torch.tensor([[3.5, 3.5, 3.5], [3.5, 3.5, 3.5]]))
                self.assertIn("k_b", cg_bcast._states)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(cg_bcast._states["k_b"].dynamic_buffers[0].graph_tensor.stride(), (0, 1))  # pyright: ignore[reportPrivateUsage]
                # Genuinely overlapping view falls back eagerly without disabling CUDA graphs.
                ov = torch.arange(5, dtype=torch.float32).as_strided((2, 3), (1, 1))
                cg_bcast.execute("k_ov", b_pkg, torch.device("cuda:0"), _mk_bc(ov), mask)
                self.assertNotIn("k_ov", cg_bcast._disabled_keys)  # pyright: ignore[reportPrivateUsage]

                # Static input storage_offset shift triggers re-capture rather than stale replay.
                base_kv = torch.zeros(6)
                kv_off = base_kv[:3]
                cg_bcast.execute("k_off", b_pkg, torch.device("cuda:0"), _mk(kv_off, torch.ones(3)), mask)
                cg_bcast.execute("k_off", b_pkg, torch.device("cuda:0"), _mk(kv_off, torch.ones(3)), mask)
                caps_before = counts[0]
                kv_off.set_(base_kv.untyped_storage(), 3, (3,), (1,))
                cg_bcast.execute("k_off", b_pkg, torch.device("cuda:0"), _mk(kv_off, torch.ones(3)), mask)
                self.assertEqual(counts[0], caps_before + 1)

            # Initial replay failure must not publish broken graph state.
            class _FailReplayGraph(_FakeCUDAGraph):
                def replay(self) -> None:
                    raise RuntimeError("replay failed")

            bad_cache = worker_server._AOTICudagraphCache()  # pyright: ignore[reportPrivateUsage]
            bad_pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
                name="bad_replay", num_inputs=5, num_outputs=2, mutated_inputs=frozenset({0}),
                _loader=_FakeLoader(), _out_spec=out_spec,
            )
            bad_pkg.cg_warmed = True
            with (
                mock.patch.object(torch.cuda, "CUDAGraph", _FailReplayGraph),
                mock.patch.object(torch.cuda, "graph", _fake_graph),
                mock.patch.object(torch.cuda, "synchronize", _noop_sync),
            ):
                with self.assertRaisesRegex(RuntimeError, "replay failed"):
                    bad_cache.execute("k", bad_pkg, torch.device("cuda:0"), _mk(torch.zeros(3), torch.ones(3)), (True, False, True, True, True))
                self.assertEqual(len(bad_cache._states), 0)  # pyright: ignore[reportPrivateUsage]

            # Capture failure falls back cleanly to eager execution without double mutation or cross-caller impact.
            fb_loader = _FakeLoader()
            fb_pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
                name="aoti_cg_fail", num_inputs=5, num_outputs=2, mutated_inputs=frozenset({0}),
                _loader=fb_loader, _out_spec=out_spec,
            )
            fb_cache = worker_server._AOTICudagraphCache()  # pyright: ignore[reportPrivateUsage]
            kv_fb = torch.zeros(3)

            @contextlib.contextmanager
            def _failing_graph(_g: _FakeCUDAGraph) -> Generator[None, None, None]:
                raise RuntimeError("capture unsupported")
                yield  # pragma: no cover

            with (
                mock.patch.object(torch.cuda, "CUDAGraph", _FakeCUDAGraph),
                mock.patch.object(torch.cuda, "graph", _failing_graph),
                mock.patch.object(torch.cuda, "synchronize", _noop_sync),
            ):
                mask = (True, False, True, True, True)
                fb_cache.execute("k", fb_pkg, torch.device("cuda:0"), _mk(kv_fb, torch.tensor([1.0, 1.0, 1.0])), mask)
                out_fb2 = fb_cache.execute("k", fb_pkg, torch.device("cuda:0"), _mk(kv_fb, torch.tensor([2.0, 2.0, 2.0])), mask)
                out_fb3 = fb_cache.execute("k", fb_pkg, torch.device("cuda:0"), _mk(kv_fb, torch.tensor([3.0, 3.0, 3.0])), mask)
                self.assertEqual(fb_loader.eager_calls, 3)
                self.assertIn("k", fb_cache._disabled_keys)  # pyright: ignore[reportPrivateUsage]
                torch.testing.assert_close(kv_fb, torch.tensor([6.0, 6.0, 6.0]))
                torch.testing.assert_close(out_fb2[0].tensor, (torch.tensor([3.0, 3.0, 3.0]) + w_ro) * w_p1 + w_b)
                torch.testing.assert_close(out_fb3[0].tensor, (torch.tensor([6.0, 6.0, 6.0]) + w_ro) * w_p1 + w_b)
            fn_a.close()
            cache.clear()

    def test_define_function_reduce_overhead_marks_persistent_inputs_static(self) -> None:
        # slot 0: mutated buffer, slot 1: read_only weight,
        # slots 2..3: persistent non-read_only weights, slot 4: transient activation.
        arg, op, res = worker_pb2.OpArg, worker_pb2.FunctionOp, worker_memory.ResidentTensor
        req = worker_pb2.DefineFunctionRequest(
            name="lora_step",
            num_inputs=5,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=0), arg(value_slot=4)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=5), arg(value_slot=1)]),
                op(op="aten.mul.Tensor", args=[arg(value_slot=6), arg(value_slot=2)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=7), arg(value_slot=3)]),
            ],
            output_slots=[8],
            compile=True,
            compile_mode="reduce-overhead",
        )
        observed: list[list[object]] = []

        def _spy_compile(mod: torch.nn.Module, **_kw: object) -> Callable[..., object]:
            def _wrapped(*args: torch.Tensor) -> object:
                observed.append([getattr(t, "_dynamo_static_input_type", None) for t in args])
                return mod(*args)

            return _wrapped

        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            fn = worker_server.compile_function(req, torch.device("cuda:0"))
            buf = torch.zeros(3, dtype=torch.float32)
            w_ro = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            w_a = torch.tensor([2.0, 0.5, -1.0], dtype=torch.float32)
            w_b = torch.tensor([0.25, -0.5, 1.0], dtype=torch.float32)

            def _call(x: torch.Tensor, wb: torch.Tensor = w_b) -> None:
                out = fn.execute([res(buf), res(w_ro, read_only=True), res(w_a), res(wb), res(x)])
                torch.testing.assert_close(out[0].tensor, (buf + w_ro) * w_a + wb)

            with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark_spy:
                # Call #1 runs eagerly to snapshot live tensor identities/addresses before tracing.
                x1 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
                _call(x1)
                self.assertEqual((mark_spy.call_count, len(observed)), (0, 0))
                self.assertIsNone(getattr(x1, "_dynamo_static_input_type", None))
                del x1
                gc.collect()

                # Call #2 marks mutated, read-only, and persistent inputs static before tracing.
                x2 = torch.tensor([2.0, 0.5, -1.0], dtype=torch.float32)
                _call(x2)
                self.assertEqual(mark_spy.call_count, 1)
                self.assertEqual(observed[-1], ["unguarded"] * 4 + [None])
                self.assertIsNone(getattr(x2, "_dynamo_static_input_type", None))

                # Replacing a persistent weight leaves it unmarked on call #3 and marks it on call #4.
                w_b_new = torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32)
                _call(torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32), wb=w_b_new)
                self.assertEqual(observed[-1], ["unguarded"] * 3 + [None, None])
                _call(torch.tensor([1.5, -0.5, 0.25], dtype=torch.float32), wb=w_b_new)
                self.assertEqual(observed[-1], ["unguarded"] * 4 + [None])

    def _build_counter_while_loop_req(
        self,
        sid: str,
        *,
        name: str = "counter_loop",
        compile_fn: bool = False,
        max_iterations: int = 0,
    ) -> worker_pb2.DefineFunctionRequest:
        """Builds a DefineFunctionRequest with multi-tensor carried state (step, acc) and invariants (limit, delta)."""
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        # Outer inputs: 0=step (scalar int64), 1=acc (float32 [3]), 2=limit (scalar int64), 3=delta (float32 [3])
        # Subgraph inputs: 0=step, 1=acc, 2=limit, 3=delta
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=2)])],
            output_slots=[4],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=3)]),
            ],
            output_slots=[4, 5],
        )
        # Op 0: while_loop -> slots 4 (final_step), 5 (final_acc)
        # Op 1: post-loop scaling on final_acc -> slot 6
        return worker_pb2.DefineFunctionRequest(
            session_id=sid,
            name=name,
            num_inputs=4,
            ops=[
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[2, 3],
                        max_iterations=max_iterations,
                    )
                ),
                op(op="aten.mul.Scalar", args=[arg(value_slot=5), arg(float_val=2.0)]),
            ],
            output_slots=[4, 6],
            compile=compile_fn,
        )

    def test_define_function_while_loop_eager_compiled_stream_and_bounds(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

        eager_fn = self.stub.DefineFunction(
            self._build_counter_while_loop_req(sid, name="eager_loop", compile_fn=False)
        ).handle
        compiled_fn = self.stub.DefineFunction(
            self._build_counter_while_loop_req(sid, name="compiled_loop", compile_fn=True)
        ).handle
        bounded_fn = self.stub.DefineFunction(
            self._build_counter_while_loop_req(
                sid, name="bounded_loop", compile_fn=True, max_iterations=3
            )
        ).handle

        # On CPU, compiled while_loop compiles cond and body individually and drives loop on host.
        sess = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        c_fn = sess.functions[compiled_fn]
        assert isinstance(c_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(c_fn._compiled_entry)  # pyright: ignore[reportPrivateUsage]
        wl = c_fn.ops[0].while_loop
        assert wl is not None
        self.assertIsNotNone(wl.cond._compiled_entry)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNotNone(wl.body._compiled_entry)  # pyright: ignore[reportPrivateUsage]

        init_acc = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        delta = torch.tensor([0.5, 1.5, -1.0], dtype=torch.float32)
        h_acc = int(self._put_tensor(sid, init_acc).handle)
        h_delta = int(self._put_tensor(sid, delta).handle)

        def _run_case(fn_handle: int, start: int, limit: int) -> tuple[torch.Tensor, torch.Tensor]:
            h_step = int(self._put_tensor(sid, torch.tensor(start, dtype=torch.int64)).handle)
            h_lim = int(self._put_tensor(sid, torch.tensor(limit, dtype=torch.int64)).handle)
            resp = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=fn_handle,
                    input_handles=[h_step, h_acc, h_lim, h_delta],
                    free_handles=[h_step, h_lim],
                )
            )
            return (
                self._get_tensor(sid, int(resp.outputs[0].handle)),
                self._get_tensor(sid, int(resp.outputs[1].handle)),
            )

        # Early exit (4 iterations) and zero-iteration (cond initially false) parity across eager & compiled.
        for fn_handle in (eager_fn, compiled_fn):
            step_out, acc_out = _run_case(fn_handle, start=0, limit=4)
            torch.testing.assert_close(step_out, torch.tensor(4, dtype=torch.int64))
            torch.testing.assert_close(acc_out, (init_acc + 4.0 * delta) * 2.0)

            step_zero, acc_zero = _run_case(fn_handle, start=5, limit=5)
            torch.testing.assert_close(step_zero, torch.tensor(5, dtype=torch.int64))
            torch.testing.assert_close(acc_zero, init_acc * 2.0)

        # max_iterations caps execution cleanly when cond stays true, and allows earlier cond exit.
        step_cap, acc_cap = _run_case(bounded_fn, start=0, limit=10)
        torch.testing.assert_close(step_cap, torch.tensor(3, dtype=torch.int64))
        torch.testing.assert_close(acc_cap, (init_acc + 3.0 * delta) * 2.0)

        step_early, acc_early = _run_case(bounded_fn, start=0, limit=2)
        torch.testing.assert_close(step_early, torch.tensor(2, dtype=torch.int64))
        torch.testing.assert_close(acc_early, (init_acc + 2.0 * delta) * 2.0)

        # Verify GetSessionStats separates cold compile from warm calls on host-driven compiled loops.
        stats = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
        by_name = {f.name: f for f in stats.functions}
        self.assertEqual(by_name["compiled_loop"].call_count, 2)
        self.assertGreater(by_name["compiled_loop"].compile_ms, 0.0)
        self.assertEqual(by_name["compiled_loop"].warm_call_count, 1)

        # StreamCallFunction also executes while_loop functions cleanly.
        h_step_s = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
        h_lim_s = int(self._put_tensor(sid, torch.tensor(3, dtype=torch.int64)).handle)
        out_step_h = (1 << 63) | 1
        out_acc_h = (1 << 63) | 2
        stream_replies = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(
                            open_stream=worker_pb2.StreamOpen(session_id=sid)
                        ),
                        worker_pb2.StreamRequest(
                            call_function=worker_pb2.StreamCallFunction(
                                function_handle=compiled_fn,
                                input_handles=[h_step_s, h_acc, h_lim_s, h_delta],
                                output_handles=[out_step_h, out_acc_h],
                                free_handles=[h_step_s, h_lim_s],
                            )
                        ),
                        worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=1)),
                    ]
                )
            )
        )
        self.assertEqual(len(stream_replies), 2)
        self.assertEqual(stream_replies[0].WhichOneof("frame"), "stream_opened")
        self.assertEqual(stream_replies[1].WhichOneof("frame"), "sync_reply")
        torch.testing.assert_close(self._get_tensor(sid, out_step_h), torch.tensor(3, dtype=torch.int64))
        torch.testing.assert_close(self._get_tensor(sid, out_acc_h), (init_acc + 3.0 * delta) * 2.0)

        # FreeFunctions closes child cond/body compiled entries without error.
        freed = self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(
                session_id=sid, handles=[eager_fn, compiled_fn, bounded_fn]
            )
        )
        self.assertEqual(freed.freed_count, 3)

    def test_define_function_while_loop_validation_and_readonly_protection(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        valid_cond = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=1)])],
            output_slots=[2],
        )
        valid_body = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)])],
            output_slots=[2],
        )

        def _loop_req(
            *,
            num_inputs: int = 2,
            output_slots: Sequence[int] = (2,),
            op_name: str = "",
            unpack_outputs: int = 0,
            cond: worker_pb2.FunctionSubgraph | None = valid_cond,
            body: worker_pb2.FunctionSubgraph | None = valid_body,
            carried_slots: Sequence[int] = (0,),
            invariant_slots: Sequence[int] = (1,),
            fixed_iterations: int = 0,
            lowering: int = worker_pb2.WHILE_LOOP_LOWERING_UNSPECIFIED,
        ) -> worker_pb2.DefineFunctionRequest:
            wl = worker_pb2.WhileLoopOp(
                carried_slots=list(carried_slots),
                invariant_slots=list(invariant_slots),
                fixed_iterations=fixed_iterations,
                lowering=lowering,  # pyright: ignore[reportArgumentType]
            )
            if cond is not None:
                wl.cond.CopyFrom(cond)
            if body is not None:
                wl.body.CopyFrom(body)
            return worker_pb2.DefineFunctionRequest(
                session_id=sid,
                num_inputs=num_inputs,
                ops=[op(op=op_name, unpack_outputs=unpack_outputs, while_loop=wl)],
                output_slots=list(output_slots),
            )

        invalid_reqs: list[tuple[str, worker_pb2.DefineFunctionRequest]] = [
            ("missing cond", _loop_req(cond=None)),
            ("missing body", _loop_req(body=None)),
            (
                "empty carried_slots",
                _loop_req(
                    num_inputs=1,
                    output_slots=(0,),
                    cond=worker_pb2.FunctionSubgraph(num_inputs=1, output_slots=[0]),
                    body=worker_pb2.FunctionSubgraph(num_inputs=1),
                    carried_slots=(),
                    invariant_slots=(0,),
                ),
            ),
            ("op combined with while_loop", _loop_req(op_name="aten.add.Scalar")),
            ("out-of-range carried_slot", _loop_req(carried_slots=(5,))),
            ("out-of-range invariant_slot", _loop_req(invariant_slots=(5,))),
            ("unpack_outputs mismatch", _loop_req(unpack_outputs=2)),
            (
                "cond num_inputs mismatch",
                _loop_req(cond=worker_pb2.FunctionSubgraph(num_inputs=1, output_slots=[0])),
            ),
            (
                "cond output_slots length != 1",
                _loop_req(cond=worker_pb2.FunctionSubgraph(num_inputs=2, output_slots=[0, 1])),
            ),
            (
                "body output_slots length != carried",
                _loop_req(body=worker_pb2.FunctionSubgraph(num_inputs=2, output_slots=[0, 1])),
            ),
            (
                "cond mutates input",
                _loop_req(
                    cond=worker_pb2.FunctionSubgraph(
                        num_inputs=2,
                        ops=[
                            op(op="aten.add_.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                            op(op="aten.lt.Tensor", args=[arg(value_slot=2), arg(value_slot=1)]),
                        ],
                        output_slots=[3],
                    )
                ),
            ),
            (
                "nested provenance_id out of range",
                _loop_req(
                    body=worker_pb2.FunctionSubgraph(
                        num_inputs=2,
                        ops=[
                            op(
                                op="aten.add.Scalar",
                                args=[arg(value_slot=0), arg(int_val=1)],
                                provenance_id=9,
                            )
                        ],
                        output_slots=[2],
                    )
                ),
            ),
            (
                "scan lowering requires fixed_iterations > 0",
                _loop_req(lowering=worker_pb2.WHILE_LOOP_LOWERING_SCAN, fixed_iterations=0),
            ),
            (
                "unknown while_loop lowering",
                _loop_req(lowering=99),
            ),
        ]
        for label, bad_req in invalid_reqs:
            with self.subTest(case=label):
                with self.assertRaises(grpc.RpcError) as ctx:
                    self.stub.DefineFunction(bad_req)
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

        # Runtime rejection when cond returns a non-scalar or non-bool tensor.
        bad_cond_fn = self.stub.DefineFunction(
            _loop_req(
                num_inputs=1,
                output_slots=(1,),
                cond=worker_pb2.FunctionSubgraph(num_inputs=1, output_slots=[0]),
                body=worker_pb2.FunctionSubgraph(num_inputs=1, output_slots=[0]),
                carried_slots=(0,),
                invariant_slots=(),
            )
        ).handle
        h_vec_bool = int(self._put_tensor(sid, torch.tensor([True], dtype=torch.bool)).handle)
        with self.assertRaises(grpc.RpcError) as ctx_shape:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=bad_cond_fn, input_handles=[h_vec_bool]
                )
            )
        self.assertEqual(ctx_shape.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

        # Read-only tensor passed into a mutated loop body invariant fails with FAILED_PRECONDITION.
        mut_loop_fn = self.stub.DefineFunction(
            _loop_req(
                cond=worker_pb2.FunctionSubgraph(
                    num_inputs=2,
                    ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
                    output_slots=[2],
                ),
                body=worker_pb2.FunctionSubgraph(
                    num_inputs=2,
                    ops=[
                        op(op="aten.add_.Scalar", args=[arg(value_slot=1), arg(float_val=1.0)]),
                        op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                    ],
                    output_slots=[3],
                ),
            )
        ).handle
        sess = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        ro_handle = sess.store_tensor(torch.zeros(3, dtype=torch.float32), read_only=True).handle
        h_step = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
        with self.assertRaises(grpc.RpcError) as ctx_ro:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=mut_loop_fn, input_handles=[h_step, int(ro_handle)]
                )
            )
        self.assertEqual(ctx_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # Cross-iteration carried-state aliasing: body mutates carried slot 0 (buf) and
        # returns an alias to invariant slot 2 (ro_buf) in position 0. Both buf and ro_buf
        # must appear in fn.mutates_input_slots so read-only checks and prepare_mutation run.
        swap_loop_fn = self.stub.DefineFunction(
            _loop_req(
                num_inputs=3,
                output_slots=(3, 4),
                cond=worker_pb2.FunctionSubgraph(
                    num_inputs=3,
                    ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=1), arg(int_val=2)])],
                    output_slots=[3],
                ),
                body=worker_pb2.FunctionSubgraph(
                    num_inputs=3,
                    ops=[
                        op(op="aten.add_.Scalar", args=[arg(value_slot=0), arg(float_val=1.0)]),
                        op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
                    ],
                    output_slots=[2, 4],
                ),
                carried_slots=(0, 1),
                invariant_slots=(2,),
            )
        ).handle
        compiled_swap = sess.functions[swap_loop_fn]
        assert isinstance(compiled_swap, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(compiled_swap.mutates_input_slots, (0, 2))
        h_mut_buf = int(self._put_tensor(sid, torch.zeros(3, dtype=torch.float32)).handle)
        with self.assertRaises(grpc.RpcError) as ctx_swap_ro:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=swap_loop_fn,
                    input_handles=[h_mut_buf, h_step, int(ro_handle)],
                )
            )
        self.assertEqual(ctx_swap_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # Mutable pre-loop intermediate mutated inside body alongside a read-only invariant
        # must not trigger a false _ReadOnlyTensorError in validate_inputs when another op
        # causes validate_inputs to walk the graph.
        pre_mut_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                num_inputs=3,
                ops=[
                    # slot 3: mutable pre-loop clone of read-only input 1 (_EMPTY_SLOT in validate_inputs)
                    op(op="aten.clone.default", args=[arg(value_slot=1)]),
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=worker_pb2.FunctionSubgraph(
                                num_inputs=3,
                                ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
                                output_slots=[3],
                            ),
                            body=worker_pb2.FunctionSubgraph(
                                num_inputs=3,
                                ops=[
                                    op(op="aten.add_.Tensor", args=[arg(value_slot=1), arg(value_slot=2)]),
                                    op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                                ],
                                output_slots=[4, 3],
                            ),
                            carried_slots=[0, 3],
                            invariant_slots=[1],
                        )
                    ),
                    # slot 6: mutates input 2 (forces validate_inputs to walk ops[0..2] when input 2 is read-only)
                    op(op="aten.add_.Scalar", args=[arg(value_slot=2), arg(float_val=1.0)]),
                ],
                output_slots=[4, 5, 6],
            )
        ).handle
        ro_ones = sess.store_tensor(torch.ones(3, dtype=torch.float32), read_only=True).handle
        h_step0 = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
        h_mut_tail = int(self._put_tensor(sid, torch.zeros(3, dtype=torch.float32)).handle)
        resp_pre = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=pre_mut_fn,
                input_handles=[h_step0, int(ro_ones), h_mut_tail],
                free_handles=[h_mut_tail],
            )
        )
        torch.testing.assert_close(
            self._get_tensor(sid, int(resp_pre.outputs[1].handle)),
            torch.full((3,), 3.0, dtype=torch.float32),
        )
        with self.assertRaises(grpc.RpcError) as ctx_tail_ro:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=pre_mut_fn,
                    input_handles=[h_step0, int(ro_ones), int(ro_handle)],
                    free_handles=[h_step0],
                )
            )
        self.assertEqual(ctx_tail_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn("op[2] (aten.add_.Scalar)", ctx_tail_ro.exception.details() or "")

    def test_define_function_while_loop_cuda_reduce_overhead_wiring_and_cache_key(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        # Outer inputs: 0=step, 1=acc, 2=limit (per-call), 3=buf (mutated), 4=w (persistent), 5=ro_w (read-only).
        # Pre-loop op 0 -> slot 6 = clone(acc) passed as an invariant (must be marked dynamic at compile time).
        # Loop subgraph inputs: 0=step, 1=acc, 2=limit, 3=buf, 4=w, 5=ro_w, 6=pre_inv.
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=7,
            ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=2)])],
            output_slots=[7],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=7,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=3), arg(value_slot=4)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=7)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=8), arg(value_slot=5)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=9), arg(value_slot=6)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[11, 10],
        )
        req_ro = worker_pb2.DefineFunctionRequest(
            name="cuda_decode_loop",
            num_inputs=6,
            ops=[
                op(op="aten.clone.default", args=[arg(value_slot=1)]),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[2, 3, 4, 5, 6],
                        max_iterations=8,
                    )
                ),
            ],
            output_slots=[7, 8],
            compile=True,
            compile_mode="reduce-overhead",
        )
        req_other_bound = worker_pb2.DefineFunctionRequest()
        req_other_bound.CopyFrom(req_ro)
        req_other_bound.ops[1].while_loop.max_iterations = 4

        compile_options: list[dict[str, object]] = []
        observed_body_static: list[list[object]] = []

        def _spy_compile(
            mod: torch.nn.Module,
            *,
            options: dict[str, object] | None = None,
            **_kwargs: object,
        ) -> Callable[..., object]:
            opts = dict(options) if options is not None else {}
            compile_options.append(opts)
            is_cg = bool(opts.get("triton.cudagraphs"))

            def _wrapped(*args: torch.Tensor) -> object:
                if is_cg:
                    observed_body_static.append(
                        [getattr(t, "_dynamo_static_input_type", None) for t in args]
                    )
                return mod(*args)

            return _wrapped

        cuda_dev = torch.device("cuda:0")
        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            fn = worker_server.compile_function(req_ro, cuda_dev)
            fn_other = worker_server.compile_function(req_other_bound, cuda_dev)

        # Outer function stays host-driven; cond compiles without CUDA graphs; body enables CUDA graphs.
        self.assertIsNone(fn._compiled_entry)  # pyright: ignore[reportPrivateUsage]
        wl = fn.ops[1].while_loop
        assert wl is not None
        assert wl.cond._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
        assert wl.body._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
        self.assertFalse(wl.cond._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]
        self.assertTrue(wl.body._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]
        # Carried slots (0, 1) and pre-loop op invariant slot (6) stay dynamic; mutated slot (3) is static.
        self.assertEqual(wl.body.dynamic_input_slots, frozenset({0, 1, 6}))
        self.assertEqual(wl.body.mutates_input_slots, (3,))
        self.assertEqual(fn.mutates_input_slots, (3,))
        self.assertNotIn("triton.cudagraphs", compile_options[0])
        self.assertIs(compile_options[1].get("triton.cudagraphs"), True)
        self.assertNotEqual(
            worker_server._compiled_graph_cache_key(fn, cuda_dev),  # pyright: ignore[reportPrivateUsage]
            worker_server._compiled_graph_cache_key(fn_other, cuda_dev),  # pyright: ignore[reportPrivateUsage]
        )

        # Verify cross-call invariant classification: across multi-iteration Call #1, Call #2, Call #3,
        # per-call changing limit (idx 2) and pre-loop invariant (idx 6) must stay dynamic (None),
        # while mutated buf (idx 3), persistent w (idx 4), and read-only ro_w (idx 5) are marked static.
        buf = torch.zeros(3, dtype=torch.float32)
        w = torch.ones(3, dtype=torch.float32)
        ro_w = torch.full((3,), 0.5, dtype=torch.float32)

        def _call_outer(limit_val: int) -> None:
            fn.execute(
                [
                    worker_memory.ResidentTensor(torch.tensor(0, dtype=torch.int64)),
                    worker_memory.ResidentTensor(torch.zeros(3, dtype=torch.float32)),
                    worker_memory.ResidentTensor(torch.tensor(limit_val, dtype=torch.int64)),
                    worker_memory.ResidentTensor(buf),
                    worker_memory.ResidentTensor(w),
                    worker_memory.ResidentTensor(ro_w, read_only=True),
                ]
            )

        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"):
            # Call #1 (3 iters): runs eagerly without marking per-call limit static mid-loop.
            _call_outer(3)
            self.assertEqual(observed_body_static, [])
            # Call #2 (3 iters) and Call #3 (2 iters) with fresh per-call limit tensors:
            # limit (idx 2) and pre_inv (idx 6) stay None on every iteration; buf/w/ro_w are unguarded.
            _call_outer(3)
            _call_outer(2)
        self.assertEqual(len(observed_body_static), 5)
        for snap in observed_body_static:
            self.assertEqual(snap, [None, None, None, "unguarded", "unguarded", "unguarded", None])
        fn.close()
        fn_other.close()

    def test_define_function_nested_while_loop_cudagraph_snapshots(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        # Outer inputs: 0=outer_step, 1=acc, 2=per_call_inv (changes each call),
        #               3=persistent_w (same across calls), 4=buf (mutated in inner body).
        # Outer body creates inner_step = new_zeros(outer_step) at slot 5 and runs inner_wl
        # with carried=[5, 1] and invariants=[2, 3, 4].
        # Inner subgraph inputs: 0=inner_step, 1=acc, 2=per_call_inv, 3=persistent_w, 4=buf.
        inner_cond = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[5],
        )
        inner_body = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=4), arg(value_slot=3)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=5)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=6), arg(value_slot=2)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[8, 7],
        )
        outer_cond = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[5],
        )
        outer_body = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[
                op(
                    op="aten.new_zeros.default",
                    args=[arg(value_slot=0), arg(sequence_val=worker_pb2.OpArgList())],
                ),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=inner_cond,
                        body=inner_body,
                        carried_slots=[5, 1],
                        invariant_slots=[2, 3, 4],
                    )
                ),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[8, 7],
        )
        req = worker_pb2.DefineFunctionRequest(
            name="nested_cuda_while",
            num_inputs=5,
            ops=[
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=outer_cond,
                        body=outer_body,
                        carried_slots=[0, 1],
                        invariant_slots=[2, 3, 4],
                    )
                )
            ],
            output_slots=[5, 6],
            compile=True,
            compile_mode="reduce-overhead",
        )

        observed_inner_static: list[list[object]] = []

        def _spy_compile(
            mod: torch.nn.Module,
            *,
            options: dict[str, object] | None = None,
            **_kwargs: object,
        ) -> Callable[..., object]:
            is_cg = bool(options and options.get("triton.cudagraphs"))

            def _wrapped(*args: torch.Tensor) -> object:
                if is_cg:
                    observed_inner_static.append(
                        [getattr(t, "_dynamo_static_input_type", None) for t in args]
                    )
                return mod(*args)

            return _wrapped

        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            fn = worker_server.compile_function(req, torch.device("cuda:0"))

        outer_wl = fn.ops[0].while_loop
        assert outer_wl is not None
        inner_wl = outer_wl.body.ops[1].while_loop
        assert inner_wl is not None
        assert inner_wl.body._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
        self.assertTrue(inner_wl.body._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]

        persistent_w = torch.ones(3, dtype=torch.float32)
        buf = torch.zeros(3, dtype=torch.float32)

        def _call_outer(inv_val: float) -> torch.Tensor:
            outs = fn.execute(
                [
                    worker_memory.ResidentTensor(torch.tensor(0, dtype=torch.int64)),
                    worker_memory.ResidentTensor(torch.zeros(3, dtype=torch.float32)),
                    worker_memory.ResidentTensor(torch.full((3,), inv_val, dtype=torch.float32)),
                    worker_memory.ResidentTensor(persistent_w),
                    worker_memory.ResidentTensor(buf),
                ]
            )
            return outs[1].tensor

        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"):
            # Call #1 (2 outer x 2 inner iters): inner snapshot commits defer to the outer
            # CallFunction boundary, so outer iter 1 must stay eager instead of freezing
            # per_call_inv as static.
            out1 = _call_outer(0.5)
            self.assertEqual(observed_inner_static, [])
            self.assertIsNotNone(inner_wl.body._prev_cudagraph_inputs)  # pyright: ignore[reportPrivateUsage]

            # Call #2 and Call #3 with fresh per_call_inv tensors: per_call_inv (idx 2) must
            # stay dynamic (None) across every inner and outer iteration, while persistent_w
            # (idx 3) and mutated buf (idx 4) are marked unguarded static.
            out2 = _call_outer(1.5)
            out3 = _call_outer(2.5)

        self.assertEqual(len(observed_inner_static), 8)
        for snap in observed_inner_static:
            self.assertEqual(snap, [None, None, None, "unguarded", "unguarded"])
        # buf increments by 1 on each of the 4 inner iterations per call:
        # Call #1: sum(1..4) + 4*0.5 = 12.0; Call #2: sum(5..8) + 4*1.5 = 32.0;
        # Call #3: sum(9..12) + 4*2.5 = 52.0.
        torch.testing.assert_close(out1, torch.full((3,), 12.0, dtype=torch.float32))
        torch.testing.assert_close(out2, torch.full((3,), 32.0, dtype=torch.float32))
        torch.testing.assert_close(out3, torch.full((3,), 52.0, dtype=torch.float32))
        fn.close()

    def test_define_function_while_loop_body_output_aliasing_dataflow(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        shape_2x2 = arg(sequence_val=worker_pb2.OpArgList(items=[arg(int_val=2), arg(int_val=2)]))
        shape_4 = arg(sequence_val=worker_pb2.OpArgList(items=[arg(int_val=4)]))

        # Case 1: body mutates carried c0 (slot 1) in place, allocates fresh tensor t and
        # view v = t.view(2, 2), and returns (step + 1, t, v). On iteration 2, mutating c0
        # also mutates sibling carried output c1, so post-loop view(out1) must not lower to
        # reshape and (out0, out1) must share output_origins without tainting unmutated in2.
        cond_3 = worker_pb2.FunctionSubgraph(
            num_inputs=3,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[3],
        )
        body_mut = worker_pb2.FunctionSubgraph(
            num_inputs=3,
            ops=[
                op(op="aten.add_.Scalar", args=[arg(value_slot=1), arg(float_val=1.0)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=3), arg(float_val=2.0)]),
                op(op="aten.view.default", args=[arg(value_slot=4), shape_2x2]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[6, 4, 5],
        )
        fn_mut = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="body_alloc_alias_mut",
                num_inputs=3,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond_3,
                            body=body_mut,
                            carried_slots=[0, 1, 2],
                            invariant_slots=[],
                        )
                    ),
                    # op 1 -> slot 6: view of sibling carried output out1 (slot 5)
                    op(op="aten.view.default", args=[arg(value_slot=5), shape_4]),
                    # op 2 -> slot 7: non-aliasing consumer so op 1 does not reach output directly
                    op(op="aten.add.Scalar", args=[arg(value_slot=6), arg(float_val=1.0)]),
                ],
                output_slots=[4, 5, 7],
            ),
            torch.device("cpu"),
        )
        self.assertEqual(fn_mut.mutates_input_slots, (1,))
        self.assertTrue(fn_mut.output_origins[0] & fn_mut.output_origins[1])
        self.assertNotIn(1, fn_mut.safe_reshape_ops)

        # Case 2: transitive propagation across carried slots. Body mutates c0 (slot 1),
        # returns (step + 1, t, t.view(2, 2), c1) so c2 receives the sibling view on iter 2.
        cond_4 = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=3)])],
            output_slots=[4],
        )
        body_trans = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[
                op(op="aten.add_.Scalar", args=[arg(value_slot=1), arg(float_val=1.0)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=4), arg(float_val=2.0)]),
                op(op="aten.view.default", args=[arg(value_slot=5), shape_2x2]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[7, 5, 6, 2],
        )
        fn_trans = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="body_alloc_alias_transitive",
                num_inputs=4,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond_4,
                            body=body_trans,
                            carried_slots=[0, 1, 2, 3],
                            invariant_slots=[],
                        )
                    ),
                    # op 1 -> slot 8: view of carried output out2 (slot 7)
                    op(op="aten.view.default", args=[arg(value_slot=7), shape_4]),
                    op(op="aten.add.Scalar", args=[arg(value_slot=8), arg(float_val=1.0)]),
                ],
                output_slots=[5, 7, 9],
            ),
            torch.device("cpu"),
        )
        self.assertEqual(fn_trans.mutates_input_slots, (1,))
        self.assertTrue(fn_trans.output_origins[0] & fn_trans.output_origins[1])
        self.assertNotIn(1, fn_trans.safe_reshape_ops)

        # Case 3: post-loop mutation on out0 must protect a post-loop view of sibling out1
        # even when body itself performs no in-place mutation.
        body_pure = worker_pb2.FunctionSubgraph(
            num_inputs=3,
            ops=[
                op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(float_val=2.0)]),
                op(op="aten.view.default", args=[arg(value_slot=3), shape_2x2]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[5, 3, 4],
        )
        fn_post = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="body_alloc_alias_post_mut",
                num_inputs=3,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond_3,
                            body=body_pure,
                            carried_slots=[0, 1, 2],
                            invariant_slots=[],
                        )
                    ),
                    op(op="aten.view.default", args=[arg(value_slot=5), shape_4]),
                    op(op="aten.add_.Scalar", args=[arg(value_slot=4), arg(float_val=10.0)]),
                    op(op="aten.add.Scalar", args=[arg(value_slot=6), arg(float_val=1.0)]),
                ],
                output_slots=[8],
            ),
            torch.device("cpu"),
        )
        self.assertNotIn(1, fn_post.safe_reshape_ops)
        outs = fn_post.execute(
            [
                worker_memory.ResidentTensor(torch.tensor(0, dtype=torch.int64)),
                worker_memory.ResidentTensor(torch.zeros(4, dtype=torch.float32)),
                worker_memory.ResidentTensor(torch.zeros((2, 2), dtype=torch.float32)),
            ]
        )
        # 2 iters -> t = 4.0, post-loop add_(10.0) mutates shared storage -> view + 1.0 == 15.0.
        torch.testing.assert_close(outs[0].tensor, torch.full((4,), 15.0, dtype=torch.float32))

    def test_define_function_while_loop_with_bound_input_handles(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sess = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp

        h_buf = int(self._put_tensor(sid, torch.zeros(3, dtype=torch.float32)).handle)
        h_delta = int(self._put_tensor(sid, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)).handle)
        h_ro = int(sess.store_tensor(torch.ones(3, dtype=torch.float32), read_only=True).handle)

        # Dynamic inputs: 0=step, 1=acc. Bound inputs: 2=buf (mutated), 3=delta (read).
        # Pre-loop op 0 -> slot 4 = clone(acc) (dynamic invariant).
        # Loop inputs: 0=step, 1=acc, 2=buf, 3=delta, 4=pre_inv.
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=3)])],
            output_slots=[5],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=5,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=2), arg(value_slot=3)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=4)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[7, 6],
        )
        req = worker_pb2.DefineFunctionRequest(
            session_id=sid,
            name="bound_while",
            num_inputs=2,
            bound_input_handles=[h_buf, h_delta],
            ops=[
                op(op="aten.clone.default", args=[arg(value_slot=1)]),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[2, 3, 4],
                    )
                ),
            ],
            output_slots=[5, 6],
        )
        fn_handle = self.stub.DefineFunction(req).handle
        fn_obj = sess.functions[fn_handle]
        assert isinstance(fn_obj, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(fn_obj.mutates_input_slots, (2,))
        h_step = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
        h_acc = int(self._put_tensor(sid, torch.full((3,), 2.0, dtype=torch.float32)).handle)
        resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=fn_handle,
                input_handles=[h_step, h_acc],
                free_handles=[h_step, h_acc],
            )
        )
        torch.testing.assert_close(self._get_tensor(sid, int(resp.outputs[0].handle)), torch.tensor(3))
        torch.testing.assert_close(
            self._get_tensor(sid, int(resp.outputs[1].handle)),
            torch.full((3,), 8.0, dtype=torch.float32),
        )
        torch.testing.assert_close(
            self._get_tensor(sid, h_buf), torch.tensor([3.0, 6.0, 9.0], dtype=torch.float32)
        )

        # Read-only bound handle aliased into a mutated carried slot fails with FAILED_PRECONDITION.
        ro_swap_req = worker_pb2.DefineFunctionRequest(
            session_id=sid,
            name="bound_ro_swap",
            num_inputs=2,
            bound_input_handles=[h_ro],
            ops=[
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=worker_pb2.FunctionSubgraph(
                            num_inputs=3,
                            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=1), arg(int_val=2)])],
                            output_slots=[3],
                        ),
                        body=worker_pb2.FunctionSubgraph(
                            num_inputs=3,
                            ops=[
                                op(op="aten.add_.Scalar", args=[arg(value_slot=0), arg(float_val=1.0)]),
                                op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
                            ],
                            output_slots=[2, 4],
                        ),
                        carried_slots=[0, 1],
                        invariant_slots=[2],
                    )
                )
            ],
            output_slots=[3, 4],
        )
        ro_swap_h = self.stub.DefineFunction(ro_swap_req).handle
        ro_swap_fn = sess.functions[ro_swap_h]
        assert isinstance(ro_swap_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(ro_swap_fn.mutates_input_slots, (0, 2))
        h_s0 = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
        h_m0 = int(self._put_tensor(sid, torch.zeros(3, dtype=torch.float32)).handle)
        with self.assertRaises(grpc.RpcError) as ctx_ro:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=ro_swap_h, input_handles=[h_m0, h_s0]
                )
            )
        self.assertEqual(ctx_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # Under CUDA reduce-overhead, bound invariants are marked static immediately on Call #1
        # while carried slots and pre-loop op invariants stay dynamic.
        cuda_req = worker_pb2.DefineFunctionRequest()
        cuda_req.CopyFrom(req)
        cuda_req.compile = True
        cuda_req.compile_mode = "reduce-overhead"
        observed_static: list[list[object]] = []

        def _spy_compile(
            mod: torch.nn.Module,
            *,
            options: dict[str, object] | None = None,
            **_kwargs: object,
        ) -> Callable[..., object]:
            is_cg = bool(options and options.get("triton.cudagraphs"))

            def _wrapped(*args: torch.Tensor) -> object:
                if is_cg:
                    observed_static.append(
                        [getattr(t, "_dynamo_static_input_type", None) for t in args]
                    )
                return mod(*args)

            return _wrapped

        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            cuda_fn = worker_server.compile_function(cuda_req, torch.device("cuda:0"))
        wl = cuda_fn.ops[1].while_loop
        assert wl is not None
        self.assertEqual(wl.body.dynamic_input_slots, frozenset({0, 1, 4}))
        self.assertEqual(wl.body.static_input_slots, frozenset({2, 3}))
        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"):
            cuda_fn.execute(
                [
                    worker_memory.ResidentTensor(torch.tensor(0, dtype=torch.int64)),
                    worker_memory.ResidentTensor(torch.ones(3, dtype=torch.float32)),
                    worker_memory.ResidentTensor(torch.zeros(3, dtype=torch.float32)),
                    worker_memory.ResidentTensor(torch.ones(3, dtype=torch.float32)),
                ]
            )
        # No eager warmup call needed: all 3 iterations compile immediately with bound slots 2 & 3 static.
        self.assertEqual(len(observed_static), 3)
        for snap in observed_static:
            self.assertEqual(snap, [None, None, "unguarded", "unguarded", None])
        cuda_fn.close()

    def test_define_function_while_loop_reduce_overhead_carry_address_stability(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        observed_ptrs: list[int] = []
        observed_static: list[list[object]] = []
        watch_idx = 2

        def _spy_compile(
            mod: torch.nn.Module, *, options: dict[str, object] | None = None, **_kwargs: object
        ) -> Callable[..., object]:
            is_cg = bool(options and options.get("triton.cudagraphs"))

            def _wrapped(*args: torch.Tensor) -> object:
                if is_cg:
                    observed_ptrs.append(args[watch_idx].data_ptr())
                    observed_static.append([getattr(t, "_dynamo_static_input_type", None) for t in args])
                return mod(*args)

            return _wrapped

        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            fn = worker_server.compile_function(
                _mutated_carry_while_loop_req("carry_stable_index_copy"), torch.device("cuda:0")
            )
        wl = fn.ops[0].while_loop
        assert wl is not None
        self.assertEqual(wl.static_carry_slots, frozenset({2}))
        kv, limit = torch.zeros((1, 6), dtype=torch.int64), torch.tensor(4, dtype=torch.int64)

        def _run_call(start: int, tok0: int) -> tuple[torch.Tensor, torch.Tensor]:
            tokens_in = torch.zeros((1, 6), dtype=torch.int64)
            outs = fn.execute([
                worker_memory.ResidentTensor(torch.tensor(start, dtype=torch.int64)),
                worker_memory.ResidentTensor(torch.tensor([tok0], dtype=torch.int64)),
                worker_memory.ResidentTensor(tokens_in),
                worker_memory.ResidentTensor(kv),
                worker_memory.ResidentTensor(limit, read_only=True),
            ])
            return tokens_in, outs[2].tensor

        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"):
            in1, out1 = _run_call(1, 10)
            in2, out2 = _run_call(1, 20)
            in0, out0 = _run_call(4, 99)

        self.assertEqual((len(observed_ptrs), len(set(observed_ptrs))), (6, 1))
        for snap in observed_static:
            self.assertEqual(snap, [None, None, "unguarded", "unguarded", "unguarded"])
        torch.testing.assert_close(out1, torch.tensor([[0, 10, 11, 12, 0, 0]], dtype=torch.int64))
        torch.testing.assert_close(out2, torch.tensor([[0, 20, 21, 22, 0, 0]], dtype=torch.int64))
        torch.testing.assert_close(in1, out1)
        torch.testing.assert_close(in2, out2)
        torch.testing.assert_close(kv, out2)
        torch.testing.assert_close(out0, torch.zeros((1, 6), dtype=torch.int64))
        self.assertNotEqual(out1.data_ptr(), out2.data_ptr())
        self.assertEqual(in0.data_ptr(), out0.data_ptr())
        fn.close()

        # Mutated carry returning a fresh tensor keeps stable input address, applies iter-0
        # mutation to orig, and returns an unaliased final output.
        observed_ptrs.clear()
        watch_idx = 1
        req_div = worker_pb2.DefineFunctionRequest(
            name="carry_mut_fresh_return",
            num_inputs=2,
            ops=[
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=worker_pb2.FunctionSubgraph(
                            num_inputs=2,
                            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=3)])],
                            output_slots=[2],
                        ),
                        body=worker_pb2.FunctionSubgraph(
                            num_inputs=2,
                            ops=[
                                op(op="aten.add_.Scalar", args=[arg(value_slot=1), arg(float_val=1.0)]),
                                op(op="aten.mul.Scalar", args=[arg(value_slot=2), arg(float_val=2.0)]),
                                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                            ],
                            output_slots=[4, 3],
                        ),
                        carried_slots=[0, 1],
                    )
                )
            ],
            output_slots=[2, 3],
            compile=True,
            compile_mode="reduce-overhead",
        )
        with mock.patch.object(torch, "compile", side_effect=_spy_compile):
            fn_div = worker_server.compile_function(req_div, torch.device("cuda:0"))
        x_in1, x_in2 = torch.tensor([1.0, 2.0]), torch.tensor([5.0, 6.0])
        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"):
            o1 = fn_div.execute([worker_memory.ResidentTensor(torch.tensor(0)), worker_memory.ResidentTensor(x_in1)])[1].tensor
            o2 = fn_div.execute([worker_memory.ResidentTensor(torch.tensor(0)), worker_memory.ResidentTensor(x_in2)])[1].tensor
        self.assertEqual((len(observed_ptrs), len(set(observed_ptrs))), (6, 1))
        torch.testing.assert_close(x_in1, torch.tensor([2.0, 3.0]))
        torch.testing.assert_close(x_in2, torch.tensor([6.0, 7.0]))
        torch.testing.assert_close(o1, torch.tensor([22.0, 30.0]))
        torch.testing.assert_close(o2, torch.tensor([54.0, 62.0]))
        self.assertNotEqual(o1.data_ptr(), o2.data_ptr())
        fn_div.close()

        # Verify >64 mutated carries hit the per-slot carry pool across calls without eviction.
        pool = worker_server._WhileLoopCarryBufferPool()  # pyright: ignore[reportPrivateUsage]
        ptrs1 = [b.data_ptr() for i in range(70) if (b := pool.get_or_alloc(i, torch.zeros(2))) is not None]
        ptrs2 = [b.data_ptr() for i in range(70) if (b := pool.get_or_alloc(i, torch.zeros(2))) is not None]
        self.assertEqual(len(ptrs1), 70)
        self.assertEqual(ptrs1, ptrs2)

        # Verify speculative loops exclude mutated carries that do not return the buffer in place.
        spec_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="spec_non_inplace_mut_carry",
                num_inputs=4,
                ops=[
                    op(
                        unpack_outputs=4,
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=worker_pb2.FunctionSubgraph(
                                num_inputs=4,
                                ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
                                output_slots=[4],
                            ),
                            body=worker_pb2.FunctionSubgraph(
                                num_inputs=4,
                                ops=[
                                    op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                                    op(op="aten.add_.Scalar", args=[arg(value_slot=3), arg(float_val=1.0)]),
                                    op(op="aten.mul.Scalar", args=[arg(value_slot=5), arg(float_val=2.0)]),
                                ],
                                output_slots=[4, 1, 2, 6],
                            ),
                            carried_slots=[0, 1, 2, 3],
                            speculation=worker_pb2.WhileLoopSpeculationPlan(
                                verify_body=worker_pb2.FunctionSubgraph(
                                    num_inputs=2,
                                    ops=[op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)])],
                                    output_slots=[2],
                                ),
                                max_draft_depth=1,
                                step_carried_index=0,
                                token_carried_index=1,
                                output_tokens_carried_index=2,
                                max_steps=4,
                                max_cache_len=8,
                                output_tokens_inplace=True,
                            ),
                        ),
                    )
                ],
                output_slots=[4, 5, 6, 7],
            ),
            torch.device("cpu"),
        )
        spec_wl = spec_fn.ops[0].while_loop
        assert spec_wl is not None
        self.assertEqual(spec_wl.static_carry_slots, frozenset({2}))
        spec_fn.close()

    def test_define_function_while_loop_bound_weight_views_static_cudagraph_inputs(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sess = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp

        w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        mut_w = torch.zeros((2, 2), dtype=torch.float32)
        ro_w = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
        h_w = int(self._put_tensor(sid, w).handle)
        h_mut = int(self._put_tensor(sid, mut_w).handle)
        h_ro = int(sess.store_tensor(ro_w, read_only=True).handle)

        # Dynamic: 0=step, 1=acc, 2=ro_w. Bound: 3=w, 4=mut_w.
        # Pre-loop: 5=t(w), 6=transpose(w), 7=slice(6), 8=expand(5),
        # 9=clone(w), 10=t(acc), 11=t(mut_w), 12=t(ro_w).
        # Body: 0=step, 1=acc, 2=t(w), 3=slice(transpose(w)), 4=expand(t(w)),
        # 5=clone(w), 6=t(acc), 7=t(mut_w), 8=t(ro_w), 9=mut_w (mutated).
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=10,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[10],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=10,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=9), arg(value_slot=2)]),
                *(
                    op(op="aten.add.Tensor", args=[arg(value_slot=1 if i == 2 else 8 + i), arg(value_slot=i)])
                    for i in range(2, 9)
                ),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[18, 17],
        )
        shape_2x2 = arg(sequence_val=worker_pb2.OpArgList(items=[arg(int_val=2), arg(int_val=2)]))
        req = worker_pb2.DefineFunctionRequest(
            session_id=sid,
            name="licm_bound_views_while",
            num_inputs=3,
            bound_input_handles=[h_w, h_mut],
            compile=True,
            compile_mode="reduce-overhead",
            ops=[
                op(op="aten.t.default", args=[arg(value_slot=3)]),
                op(op="aten.transpose.int", args=[arg(value_slot=3), arg(int_val=0), arg(int_val=1)]),
                op(op="aten.slice.Tensor", args=[arg(value_slot=6), arg(int_val=0), arg(int_val=0), arg(int_val=2), arg(int_val=1)]),
                op(op="aten.expand.default", args=[arg(value_slot=5), shape_2x2]),
                op(op="aten.clone.default", args=[arg(value_slot=3)]),
                op(op="aten.t.default", args=[arg(value_slot=1)]),
                op(op="aten.t.default", args=[arg(value_slot=4)]),
                op(op="aten.t.default", args=[arg(value_slot=2)]),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[5, 7, 8, 9, 10, 11, 12, 4],
                    ),
                    unpack_outputs=2,
                ),
            ],
            output_slots=[13, 14],
        )

        # w feeds > _MAX_FOLD_SOURCE_MULTIPLICITY boundary ops, so pre-loop ops stay
        # unfolded and each CallFunction creates fresh aten.t views sharing w's storage.
        observed_static: list[list[object]] = []
        observed_w_views: list[tuple[int, int]] = []
        compile_count = 0

        def _spy_compile(mod: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            nonlocal compile_count
            is_body = compile_count == 1
            compile_count += 1

            def _wrapped(*args: torch.Tensor) -> object:
                if is_body:
                    snap: list[object] = [
                        getattr(t, "_dynamo_static_input_type", None) for t in args
                    ]
                    observed_static.append(snap)
                    observed_w_views.append((id(args[2]), args[2].data_ptr()))
                return mod(*args)

            return _wrapped

        def _use_cg(_dev: torch.device, mode: str) -> bool:
            return mode == "reduce-overhead"

        with (
            mock.patch.object(worker_server, "_uses_inductor_cudagraphs", side_effect=_use_cg),
            mock.patch.object(torch, "compile", side_effect=_spy_compile),
            mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"),
        ):
            fn_h = int(self.stub.DefineFunction(req).handle)
            fn = sess.functions[fn_h]
            assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            self.assertIsNone(fn.fold_plan)
            wl = fn.ops[-1].while_loop
            assert wl is not None
            self.assertEqual(wl.body.static_input_slots, frozenset({2, 3, 4, 9}))
            self.assertEqual(wl.body.dynamic_input_slots, frozenset({0, 1, 5, 6, 7, 8}))
            for _ in range(2):
                h_step = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
                h_acc = int(self._put_tensor(sid, torch.ones((2, 2), dtype=torch.float32)).handle)
                self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn_h, input_handles=[h_step, h_acc, h_ro]
                    )
                )

        # Slot 8 (t(ro_w)) is a pre-loop view of a non-bound input, so it remains in
        # dynamic_input_slots, which takes precedence over read_only in _classify_cudagraph_static_inputs.
        want_static = [
            None, None, "unguarded", "unguarded", "unguarded",
            None, None, None, None, "unguarded",
        ]
        self.assertEqual(observed_static, [want_static] * 4)
        self.assertNotEqual(observed_w_views[0][0], observed_w_views[2][0])
        self.assertEqual(observed_w_views[0][1], observed_w_views[2][1])
        self.assertEqual(observed_w_views[0][1], sess.get_tensor(h_w).data_ptr())
        torch.testing.assert_close(sess.get_tensor(h_mut), 4.0 * w.t())

    def test_define_function_while_loop_aoti_cudagraph_reuses_fresh_bound_weight_views(self) -> None:
        from torch.utils import _pytree as pytree

        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        res = worker_memory.ResidentTensor
        # Dynamic: 0=step, 1=acc, 2=ro_w. Bound: 3=w.
        # Pre-loop: 4=t(w), 5=transpose(w), 6=clone(w) -> > _MAX_FOLD_SOURCE_MULTIPLICITY so unfolded.
        # Body inputs: 0=step, 1=acc, 2=t(w), 3=transpose(w), 4=clone(w), 5=ro_w.
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=6,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[6],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=6,
            ops=[
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=2)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=6), arg(value_slot=3)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=7), arg(value_slot=4)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=8), arg(value_slot=5)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[10, 9],
        )
        req = worker_pb2.DefineFunctionRequest(
            name="aoti_licm_views_while",
            num_inputs=3,
            bound_input_handles=[101],
            compile=True,
            compile_mode="reduce-overhead",
            ops=[
                op(op="aten.t.default", args=[arg(value_slot=3)]),
                op(op="aten.transpose.int", args=[arg(value_slot=3), arg(int_val=0), arg(int_val=1)]),
                op(op="aten.clone.default", args=[arg(value_slot=3)]),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[4, 5, 6, 2],
                    ),
                    unpack_outputs=2,
                ),
            ],
            output_slots=[7, 8],
        )

        captures, replays, syncs = 0, 0, 0
        capturing: list[object | None] = [None]

        class _FakeCUDAGraph:
            def __init__(self) -> None:
                self.fn: Callable[[], None] | None = None

            def replay(self) -> None:
                nonlocal replays
                replays += 1
                assert self.fn is not None
                self.fn()

        @contextlib.contextmanager
        def _fake_graph(g: _FakeCUDAGraph) -> Generator[None, None, None]:
            nonlocal captures
            captures += 1
            capturing[0] = g
            try:
                yield
            finally:
                capturing[0] = None

        def _count_sync(*_a: object, **_kw: object) -> None:
            nonlocal syncs
            syncs += 1

        class _FakeBodyLoader:
            def get_call_spec(self) -> Sequence[str]:
                return ()

            def run(self, inputs: list[torch.Tensor]) -> list[object]:
                step_t, acc_t, wt_t, tr_t, cl_t, ro_t = inputs
                if isinstance(g := capturing[0], _FakeCUDAGraph):
                    step_buf, acc_buf = torch.empty_like(step_t), torch.empty_like(acc_t)
                    # Capture views' underlying addresses via storage + layout (as real CUDA graphs do).
                    wt_snap = wt_t.clone()
                    tr_snap = tr_t.clone()
                    ro_ref = weakref.ref(ro_t)

                    def _replay() -> None:
                        ro_live = ro_ref()
                        assert ro_live is not None
                        step_buf.copy_(step_t + 1)
                        acc_buf.copy_(acc_t + wt_snap + tr_snap + cl_t + ro_live)

                    g.fn = _replay
                    return [step_buf, acc_buf]
                return [step_t + 1, acc_t + wt_t + tr_t + cl_t + ro_t]

        class _FakeCondLoader:
            def get_call_spec(self) -> Sequence[str]:
                return ()

            def run(self, inputs: list[torch.Tensor]) -> list[object]:
                return [inputs[0] < 2]

        body_pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
            name="aoti_licm_body",
            num_inputs=6,
            num_outputs=2,
            mutated_inputs=frozenset(),
            _loader=_FakeBodyLoader(),
            _out_spec=pytree.tree_flatten((torch.empty(0), torch.empty(0)))[1],
        )
        cond_pkg = worker_server._AOTIPackageFunction(  # pyright: ignore[reportPrivateUsage]
            name="aoti_licm_cond",
            num_inputs=6,
            num_outputs=1,
            mutated_inputs=frozenset(),
            _loader=_FakeCondLoader(),
            _out_spec=pytree.tree_flatten((torch.empty(0),))[1],
        )

        def _fake_load(
            sub_fn: worker_server._CompiledFunction,  # pyright: ignore[reportPrivateUsage]
            *_args: object,
            **_kwargs: object,
        ) -> worker_server._AOTIPackageFunction:  # pyright: ignore[reportPrivateUsage]
            return cond_pkg if sub_fn.num_outputs == 1 else body_pkg

        w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        w2 = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        ro = torch.tensor([[0.5, 0.5], [0.5, 0.5]])

        with tempfile.TemporaryDirectory(prefix="vxpu-aoti-wl-views-") as td:
            fn = worker_server.compile_function(req, torch.device("cuda:0"), define_aoti_dir=td)
            self.assertIsNone(fn.fold_plan)
            wl = fn.ops[-1].while_loop
            assert wl is not None
            self.assertEqual(wl.body.static_input_slots, frozenset({2, 3}))

            with (
                mock.patch.object(aoti, "target_device", return_value="cuda:mock"),
                mock.patch.object(worker_server, "_load_or_compile_define_aoti_package", side_effect=_fake_load),
                mock.patch.object(torch.cuda, "CUDAGraph", _FakeCUDAGraph),
                mock.patch.object(torch.cuda, "graph", _fake_graph),
                mock.patch.object(torch.cuda, "synchronize", _count_sync),
            ):
                # Call #1: iter 0 warms eagerly, iter 1 captures once and replays once.
                out1 = fn.execute([res(torch.tensor(0)), res(torch.zeros((2, 2))), res(ro, read_only=True), res(w1)])
                self.assertEqual((captures, replays, syncs), (1, 1, 1))
                torch.testing.assert_close(out1[1].tensor, 2.0 * (2.0 * w1.t() + w1 + ro))
                st = next(iter(wl.body._aoti_cudagraphs._states.values()))  # pyright: ignore[reportPrivateUsage]
                refs_by_slot = {s.slot: s.ref for s in st.static_inputs}
                self.assertEqual(set(refs_by_slot), {2, 3, 5})
                self.assertIsNone(refs_by_slot[2])
                self.assertIsNone(refs_by_slot[3])
                self.assertIsNotNone(refs_by_slot[5])  # Non-bound read_only keeps ABA weakref guard.
                del st, refs_by_slot
                gc.collect()

                # Call #2: fresh aten.t/transpose views of w1 hit the cached graph with zero recaptures.
                out2 = fn.execute([res(torch.tensor(0)), res(torch.ones((2, 2))), res(ro, read_only=True), res(w1)])
                self.assertEqual((captures, replays, syncs), (1, 3, 1))
                torch.testing.assert_close(out2[1].tensor, torch.ones((2, 2)) + 2.0 * (2.0 * w1.t() + w1 + ro))

                # Call #3: swapping bound weight to a different address misses and recaptures cleanly.
                out3 = fn.execute([res(torch.tensor(0)), res(torch.zeros((2, 2))), res(ro, read_only=True), res(w2)])
                self.assertEqual((captures, replays, syncs), (2, 5, 2))
                torch.testing.assert_close(out3[1].tensor, 2.0 * (2.0 * w2.t() + w2 + ro))
            fn.close()

    def test_define_function_while_loop_folded_bound_cat_static_cudagraph_inputs(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sess = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp

        def seq(*slots: int) -> worker_pb2.OpArg:
            return arg(sequence_val=worker_pb2.OpArgList(items=[arg(value_slot=s) for s in slots]))

        w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        w2 = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
        s1 = torch.tensor([[0.5, 0.5], [1.0, 1.0]], dtype=torch.float32)
        s2 = torch.tensor([[1.5, 1.5], [2.0, 2.0]], dtype=torch.float32)
        mut_w = torch.ones((2, 2), dtype=torch.float32)
        handles = [int(self._put_tensor(sid, t).handle) for t in (w1, w2, s1, s2, mut_w)]

        # Dynamic: 0=step, 1=acc, 2=dyn_x. Bound: 3=w1, 4=w2, 5=s1, 6=s2, 7=mut_w.
        # Pre-loop: 8=cat(w1,w2), 9=cat(s1,s2), 10=expand(8), 11=cat(dyn_x,w1),
        # 12=cat(mut_w,w2), 13=cat(w1,w2) [mutated in body].
        # Body: 0=step, 1=acc, 2=w_cat, 3=s_cat, 4=w_exp, 5=dyn_cat, 6=mut_src_cat,
        # 7=mut_cat (mutated), 8=mut_w (mutated).
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=9,
            ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
            output_slots=[9],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=9,
            ops=[
                op(op="aten.add_.Tensor", args=[arg(value_slot=7), arg(value_slot=2)]),
                op(op="aten.add_.Scalar", args=[arg(value_slot=8), arg(float_val=1.0)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=2)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=11), arg(value_slot=3)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=12), arg(value_slot=4)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=13), arg(value_slot=5)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=14), arg(value_slot=6)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=15), arg(value_slot=9)]),
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
            ],
            output_slots=[17, 16],
        )
        shape_4x2 = arg(sequence_val=worker_pb2.OpArgList(items=[arg(int_val=4), arg(int_val=2)]))
        req = worker_pb2.DefineFunctionRequest(
            session_id=sid,
            name="folded_bound_cat_while",
            num_inputs=3,
            bound_input_handles=handles,
            compile=True,
            compile_mode="reduce-overhead",
            ops=[
                op(op="aten.cat.default", args=[seq(3, 4), arg(int_val=0)]),
                op(op="aten.cat.default", args=[seq(5, 6), arg(int_val=0)]),
                op(op="aten.expand.default", args=[arg(value_slot=8), shape_4x2]),
                op(op="aten.cat.default", args=[seq(2, 3), arg(int_val=0)]),
                op(op="aten.cat.default", args=[seq(7, 4), arg(int_val=0)]),
                op(op="aten.cat.default", args=[seq(3, 4), arg(int_val=0)]),
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=cond,
                        body=body,
                        carried_slots=[0, 1],
                        invariant_slots=[8, 9, 10, 11, 12, 13, 7],
                    ),
                    unpack_outputs=2,
                ),
            ],
            output_slots=[14, 15],
        )

        observed_static: list[list[object]] = []
        observed_ptrs: list[tuple[int, int, int, int]] = []
        compile_count = 0

        def _spy_compile(mod: torch.nn.Module, **_kwargs: object) -> Callable[..., object]:
            nonlocal compile_count
            is_body = compile_count == 1
            compile_count += 1

            def _wrapped(*args: torch.Tensor) -> object:
                if is_body:
                    observed_static.append([getattr(t, "_dynamo_static_input_type", None) for t in args])
                    observed_ptrs.append((id(args[2]), args[2].data_ptr(), args[3].data_ptr(), args[4].data_ptr()))
                return mod(*args)

            return _wrapped

        def _use_cg(_dev: torch.device, mode: str) -> bool:
            return mode == "reduce-overhead"

        with (
            mock.patch.object(worker_server, "_uses_inductor_cudagraphs", side_effect=_use_cg),
            mock.patch.object(torch, "compile", side_effect=_spy_compile),
            mock.patch.object(torch.compiler, "cudagraph_mark_step_begin"),
        ):
            fn_h = int(self.stub.DefineFunction(req).handle)
            fn = sess.functions[fn_h]
            assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            assert fn.fold_plan is not None
            self.assertEqual([o.op_name for o in fn.fold_plan.fold_fn.ops], ["aten.cat.default", "aten.cat.default"])
            res_wl = fn.fold_plan.residual_fn.ops[-1].while_loop
            assert res_wl is not None
            self.assertEqual(res_wl.body.static_input_slots, frozenset({2, 3, 4, 8}))
            self.assertEqual(res_wl.body.dynamic_input_slots, frozenset({0, 1, 5, 6}))
            # Fallback (unfolded) graph keeps pre-loop cat/expand outputs out of static_input_slots.
            orig_wl = fn.ops[-1].while_loop
            assert orig_wl is not None
            self.assertEqual(orig_wl.body.static_input_slots, frozenset({8}))

            dyn_x = torch.full((2, 2), 2.0, dtype=torch.float32)
            outs: list[torch.Tensor] = []
            for _ in range(2):
                h_step = int(self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle)
                h_acc = int(self._put_tensor(sid, torch.zeros((4, 2), dtype=torch.float32)).handle)
                h_dyn = int(self._put_tensor(sid, dyn_x.clone()).handle)
                resp = self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn_h, input_handles=[h_step, h_acc, h_dyn]
                    )
                )
                outs.append(self._get_tensor(sid, resp.outputs[1].handle))

        # Slots 2, 3, 4 are folded static invariants, 7 and 8 are mutated in-place, and
        # 0, 1 (carried), 5 (dynamic-input cat), 6 (mutated-bound-source cat) stay dynamic.
        want_static = [None, None, "unguarded", "unguarded", "unguarded", None, None, "unguarded", "unguarded"]
        self.assertEqual(observed_static, [want_static] * 4)
        # Constant-folded cat tensors keep identical objects and device addresses across calls.
        self.assertEqual(len(set(observed_ptrs)), 1)
        self.assertEqual(observed_ptrs[0][1], observed_ptrs[0][3])
        w_cat, s_cat, dyn_cat = torch.cat([w1, w2], 0), torch.cat([s1, s2], 0), torch.cat([dyn_x, w1], 0)
        for call_idx, got in enumerate(outs):
            mut_src = torch.cat([mut_w + 2.0 * call_idx, w2], 0)
            want = 2.0 * (w_cat + s_cat + w_cat + dyn_cat + mut_src) + (2.0 * w_cat + 3.0 * w_cat)
            torch.testing.assert_close(got, want)

    def test_persistent_xla_hlo_cache(self) -> None:
        events: list[tuple[object, ...]] = []
        init_calls: list[tuple[str, bool]] = []
        init_error: list[Exception | None] = [None]

        stub_xla = types.ModuleType("torch_xla")

        def _fake_device(index: int | None = None) -> torch.device:
            events.append(("device", index))
            return torch.device(f"xla:{0 if index is None else index}")

        def _fake_sync(wait: bool = False) -> None:
            del wait

        setattr(stub_xla, "device", _fake_device)
        setattr(stub_xla, "sync", _fake_sync)

        runtime_mod = types.ModuleType("torch_xla.runtime")

        def _fake_init_cache(path: str, readonly: bool = False) -> None:
            events.append(("init_cache", path, readonly))
            init_calls.append((path, readonly))
            if init_error[0] is not None:
                raise init_error[0]

        setattr(runtime_mod, "initialize_cache", _fake_init_cache)
        setattr(stub_xla, "runtime", runtime_mod)

        def _fake_compile(
            mod: torch.nn.Module, *, backend: str = "inductor", **kwargs: object
        ) -> torch.nn.Module:
            del kwargs
            events.append(("compile", backend))
            return mod

        define_ops = [
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
            )
        ]

        def open_and_compile(
            *,
            device: str,
            package_dir: str = "",
            xla_cache_dir: str = "",
            sessions: int = 1,
        ) -> None:
            srv, servicer = worker_server.create_server(
                device=device,
                keep_alive_s=0,
                package_dir=package_dir,
                xla_cache_dir=xla_cache_dir,
            )
            port = srv.add_insecure_port("127.0.0.1:0")
            srv.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                for idx in range(sessions):
                    sid = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device=device)
                    ).session_id
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name=f"xla_fn_{idx}",
                            num_inputs=1,
                            ops=define_ops,
                            output_slots=[1],
                            compile=True,
                        )
                    )
            finally:
                channel.close()
                srv.stop(grace=1)
                servicer.close()

        base_env = {
            k: v for k, v in os.environ.items() if k != "XLA_PERSISTENT_CACHE_PATH"
        }
        mods = {"torch_xla": stub_xla, "torch_xla.runtime": runtime_mod}

        with (
            tempfile.TemporaryDirectory(prefix="vxpu-xla-cache-") as td,
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(torch, "compile", side_effect=_fake_compile),
            mock.patch.object(xla_runtime, "_cache_state", None),
        ):
            pkg_dir = os.path.join(td, "packages")
            expected_cache = os.path.abspath(os.path.join(pkg_dir, "xla"))
            explicit_dir = os.path.abspath(os.path.join(td, "explicit-xla"))
            other_pkg_dir = os.path.join(td, "other-packages")
            fail_pkg_dir = os.path.join(td, "fail-packages")
            cpu_pkg_dir = os.path.join(td, "cpu-packages")
            blocked_path = os.path.join(td, "not-a-dir")
            with open(blocked_path, "w", encoding="utf-8") as f:
                f.write("blocked")

            # 1. Default <package_dir>/xla initializes once before XLA device/compile.
            with mock.patch.dict(os.environ, base_env, clear=True):
                open_and_compile(device="tpu", package_dir=pkg_dir, sessions=2)
                self.assertEqual(init_calls, [(expected_cache, False)])
                self.assertTrue(os.path.isdir(expected_cache))
                self.assertEqual(events[0], ("init_cache", expected_cache, False))
                self.assertEqual(events[1], ("device", None))
                self.assertIn(("compile", "openxla"), events)

                # Idempotent across subsequent workers and direct calls in the same process.
                self.assertTrue(xla_runtime.initialize_cache(os.path.join(td, "second")))
                self.assertEqual(len(init_calls), 1)

            # 2. Explicit XLA_PERSISTENT_CACHE_PATH override is preserved.
            init_calls.clear()
            override_env = dict(base_env, XLA_PERSISTENT_CACHE_PATH=explicit_dir)
            with (
                mock.patch.object(xla_runtime, "_cache_state", None),
                mock.patch.dict(os.environ, override_env, clear=True),
            ):
                open_and_compile(device="tpu", package_dir=other_pkg_dir)
                self.assertEqual(init_calls, [])
                self.assertEqual(os.environ.get("XLA_PERSISTENT_CACHE_PATH"), explicit_dir)
                self.assertFalse(os.path.exists(os.path.join(other_pkg_dir, "xla")))

            # 3. Unwritable cache path logs a warning and degrades cleanly.
            with (
                mock.patch.object(xla_runtime, "_cache_state", None),
                mock.patch.dict(os.environ, base_env, clear=True),
                self.assertLogs("vxpu.xla_runtime", level="WARNING") as cm_unwritable,
            ):
                open_and_compile(device="tpu", xla_cache_dir=blocked_path)
            self.assertEqual(init_calls, [])
            self.assertTrue(any("not writable" in msg for msg in cm_unwritable.output))

            # 4. initialize_cache exception logs a warning and degrades cleanly.
            init_error[0] = RuntimeError("cache init boom")
            with (
                mock.patch.object(xla_runtime, "_cache_state", None),
                mock.patch.dict(os.environ, base_env, clear=True),
                self.assertLogs("vxpu.xla_runtime", level="WARNING") as cm_err,
            ):
                open_and_compile(device="tpu", package_dir=fail_pkg_dir)
            self.assertEqual(len(init_calls), 1)
            self.assertTrue(any("initialization failed" in msg for msg in cm_err.output))
            init_error[0] = None

            # 5. CPU workers never invoke XLA cache initialization.
            init_calls.clear()
            with (
                mock.patch.object(xla_runtime, "_cache_state", None),
                mock.patch.dict(os.environ, base_env, clear=True),
            ):
                open_and_compile(device="cpu", package_dir=cpu_pkg_dir)
            self.assertEqual(init_calls, [])
            self.assertFalse(os.path.exists(os.path.join(cpu_pkg_dir, "xla")))

    @staticmethod
    def _run_define_aoti_calls(
        package_dir: str,
        ops_list: list[worker_pb2.FunctionOp],
        output_slots: list[int],
        inputs_seq: list[torch.Tensor],
        *,
        name: str = "aoti_scale",
        device_str: str = "cpu",
        modelstore_url: str = "",
        before_close: Callable[[worker_server.TensorWorkerServicer], None] | None = None,
    ) -> list[torch.Tensor]:
        srv, servicer = worker_server.create_server(
            device=device_str,
            keep_alive_s=0,
            package_dir=package_dir,
            modelstore_url=modelstore_url,
        )
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            sid = stub.CreateSession(
                worker_pb2.CreateSessionRequest(device=device_str)
            ).session_id
            fn_h = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name=name,
                    num_inputs=1,
                    ops=ops_list,
                    output_slots=output_slots,
                    compile=True,
                )
            ).handle
            results: list[torch.Tensor] = []
            for x in inputs_seq:
                in_h = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=list(x.shape),
                        dtype=worker_server.dtype_to_name(x.dtype),
                        data=worker_server.tensor_to_bytes(x),
                    )
                ).tensor.handle
                out_h = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn_h, input_handles=[in_h]
                    )
                ).outputs[0].handle
                got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=out_h))
                results.append(
                    worker_server.bytes_to_tensor(
                        got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                    )
                )
            if before_close is not None:
                before_close(servicer)
            return results
        finally:
            channel.close()
            srv.stop(grace=1)
            servicer.close()

    def test_define_function_persistent_aoti_package_cache_and_fallback(self) -> None:
        scale_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=3.5)],
            ),
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=2.0)],
            ),
        ]

        with tempfile.TemporaryDirectory(prefix="vxpu-define-aoti-") as td:
            pkg_dir = os.path.join(td, "packages")
            aoti_dir = os.path.join(pkg_dir, "define_aoti")
            x1 = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
            x2 = torch.tensor([0.5, 3.0, -1.5], dtype=torch.float32)
            x_other = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
            base_env = {k: v for k, v in os.environ.items() if k != "VXPU_WORKER_DEFINE_AOTI"}
            aoti_env = dict(base_env, VXPU_WORKER_DEFINE_AOTI="sync")

            # 1. Invalid VXPU_WORKER_DEFINE_AOTI fails at servicer startup, not per RPC;
            # default off keeps Inductor behavior and writes no define_aoti files.
            with (
                mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI="maybe"), clear=True),
                self.assertRaises(worker_server.plan.ConfigError),
            ):
                worker_server.TensorWorkerServicer(
                    default_device="cpu", keep_alive_s=0, package_dir=pkg_dir
                )
            with (
                mock.patch.dict(os.environ, base_env, clear=True),
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
            ):
                torch.testing.assert_close(
                    self._run_define_aoti_calls(pkg_dir, scale_ops, [2], [x1])[0], x1 * 3.5 + 2.0
                )
                self.assertEqual(comp_spy.call_count, 0)
                self.assertFalse(os.path.exists(aoti_dir))

            # 2. Cold opt-in compile writes one .pt2 under define_aoti and reuses it in memory.
            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                mock.patch.object(worker_server, "load_compiled_function", wraps=worker_server.load_compiled_function) as load_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
            ):
                outs = self._run_define_aoti_calls(pkg_dir, scale_ops, [2], [x1, x2], name="cold_scale")
                torch.testing.assert_close(outs[0], x1 * 3.5 + 2.0)
                torch.testing.assert_close(outs[1], x2 * 3.5 + 2.0)
                self.assertEqual((comp_spy.call_count, load_spy.call_count, ind_spy.call_count), (1, 1, 0))
                pt2_files = sorted(f for f in os.listdir(aoti_dir) if f.endswith(".pt2"))
                self.assertEqual(len(pt2_files), 1)

            # 3. Warm reload in a brand-new worker hits the cached .pt2 with zero recompile;
            # corrupting the cached .pt2 triggers clean rebuild; a new shape compiles a second package.
            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(torch.export, "export", wraps=torch.export.export) as exp_spy,
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                mock.patch.object(worker_server, "load_compiled_function", wraps=worker_server.load_compiled_function) as load_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
            ):
                torch.testing.assert_close(
                    self._run_define_aoti_calls(pkg_dir, scale_ops, [2], [x2], name="warm_scale")[0],
                    x2 * 3.5 + 2.0,
                )
                self.assertEqual((exp_spy.call_count, comp_spy.call_count, load_spy.call_count, ind_spy.call_count), (0, 0, 1, 0))
                torch.testing.assert_close(
                    self._run_define_aoti_calls(pkg_dir, scale_ops, [2], [x_other])[0],
                    x_other * 3.5 + 2.0,
                )
                self.assertEqual(comp_spy.call_count, 1)
                self.assertEqual(len([f for f in os.listdir(aoti_dir) if f.endswith(".pt2")]), 2)

            corrupt_pt2 = os.path.join(aoti_dir, pt2_files[0])
            with open(corrupt_pt2, "wb") as f:
                f.write(b"not-a-valid-pt2")
            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                self.assertLogs("vxpu.worker_server", level="WARNING") as cm,
            ):
                torch.testing.assert_close(
                    self._run_define_aoti_calls(pkg_dir, scale_ops, [2], [x2], name="rebuild_scale")[0],
                    x2 * 3.5 + 2.0,
                )
                self.assertEqual(comp_spy.call_count, 1)
                self.assertTrue(any("corrupt; rebuilding" in msg for msg in cm.output))

            # 4. Non-AOTI-compatible op logs a warning, falls back cleanly to Inductor, and stays
            # disabled even when called with a new unseen shape (no repeated export retries).
            resize_ops = [
                worker_pb2.FunctionOp(
                    op="aten.resize_.default",
                    args=[
                        worker_pb2.OpArg(value_slot=0),
                        worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[worker_pb2.OpArg(int_val=6)])),
                    ],
                )
            ]
            r1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            r2 = torch.arange(6, 12, dtype=torch.float32).reshape(3, 2)
            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(torch.export, "export", wraps=torch.export.export) as exp_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
                self.assertLogs("vxpu.worker_server", level="WARNING") as cm,
            ):
                outs_fb = self._run_define_aoti_calls(pkg_dir, resize_ops, [1], [r1, r2], name="resize_fb")
                torch.testing.assert_close(outs_fb[0], r1.reshape(6))
                torch.testing.assert_close(outs_fb[1], r2.reshape(6))
                self.assertEqual((exp_spy.call_count, ind_spy.call_count), (1, 1))
                self.assertTrue(any("falling back to Inductor" in msg for msg in cm.output))

            # 5. Aliased inputs with overlapping stride-0 views export cleanly without RuntimeError.
            add_fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="add_alias_stride0",
                    num_inputs=2,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                        )
                    ],
                    output_slots=[2],
                    compile=True,
                ),
                torch.device("cpu"),
                define_aoti_dir=aoti_dir,
            )
            base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            expanded = base.expand(4, 3)
            with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                out_exp = add_fn.execute(
                    [worker_memory.ResidentTensor(base), worker_memory.ResidentTensor(expanded)]
                )
            torch.testing.assert_close(out_exp[0].tensor, base + expanded)
            add_fn.close()

            # 6. Concurrent compiles of distinct graphs serialize aoti.compile_package so global
            # inductor_config.aot_inductor.metadata (VXPU_MUTATED_INPUTS) cannot be poisoned.
            conc_dir = os.path.join(td, "conc_aoti")
            mut_fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="conc_mut",
                    num_inputs=1,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add_.Scalar",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
                        )
                    ],
                    output_slots=[1],
                    compile=True,
                ),
                torch.device("cpu"),
                define_aoti_dir=conc_dir,
            )
            pure_fn = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="conc_pure",
                    num_inputs=1,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.mul.Scalar",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
                        )
                    ],
                    output_slots=[1],
                    compile=True,
                ),
                torch.device("cpu"),
                define_aoti_dir=conc_dir,
            )
            orig_compile = aoti.compile_package
            in_compile = 0
            max_concurrent = 0
            probe_lock = threading.Lock()
            errors: list[Exception] = []

            def tracking_compile(
                ep: torch.export.ExportedProgram,
                pt2_path: str,
                max_compile_threads: int | None = None,
            ) -> None:
                nonlocal in_compile, max_concurrent
                with probe_lock:
                    in_compile += 1
                    max_concurrent = max(max_concurrent, in_compile)
                try:
                    time.sleep(0.05)
                    orig_compile(ep, pt2_path, max_compile_threads)
                finally:
                    with probe_lock:
                        in_compile -= 1

            def run_fn(fn_obj: worker_server._CompiledFunction, val: float) -> None:  # pyright: ignore[reportPrivateUsage]
                try:
                    fn_obj.execute([worker_memory.ResidentTensor(torch.full((4,), val))])
                except Exception as exc:
                    errors.append(exc)

            with mock.patch.object(aoti, "compile_package", side_effect=tracking_compile):
                t1 = threading.Thread(target=run_fn, args=(mut_fn, 1.0))
                t2 = threading.Thread(target=run_fn, args=(pure_fn, 3.0))
                t1.start()
                t2.start()
                t1.join()
                t2.join()
            self.assertEqual(errors, [])
            self.assertEqual(max_concurrent, 1)
            ro_out = pure_fn.execute([worker_memory.ResidentTensor(torch.ones(4), read_only=True)])
            torch.testing.assert_close(ro_out[0].tensor, torch.full((4,), 2.0))
            with self.assertRaises(worker_server._ReadOnlyTensorError):  # pyright: ignore[reportPrivateUsage]
                mut_fn.execute([worker_memory.ResidentTensor(torch.ones(4), read_only=True)])
            mut_fn.close()
            pure_fn.close()

            # 7. XLA/TPU devices bypass AOTInductor and stay on OpenXLA even when opted in.
            def fake_xla_run(t: torch.Tensor) -> tuple[torch.Tensor]:
                return (t * 3.5 + 2.0,)

            with mock.patch.object(
                worker_server.xla_runtime, "compile_module", return_value=fake_xla_run
            ) as xla_compile:
                xla_fn = worker_server.compile_function(
                    worker_pb2.DefineFunctionRequest(
                        name="xla_scale", num_inputs=1, ops=scale_ops, output_slots=[2], compile=True
                    ),
                    torch.device("xla:0"),
                    define_aoti_dir=aoti_dir,
                )
                self.assertEqual(xla_compile.call_count, 1)
                self.assertIsNotNone(xla_fn._compiled_entry)  # pyright: ignore[reportPrivateUsage]
                assert xla_fn._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(xla_fn._compiled_entry.backend, "openxla")  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(xla_fn._compiled_entry.define_aoti_dir, "")  # pyright: ignore[reportPrivateUsage]

    def test_define_function_aoti_aliasing_guard(self) -> None:
        mut_ops = [
            worker_pb2.FunctionOp(
                op="aten.add_.Tensor",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
            ),
            worker_pb2.FunctionOp(
                op="aten.add.Tensor",
                args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=2)],
            ),
        ]
        dual_mut_ops = [
            worker_pb2.FunctionOp(
                op="aten.add_.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
            ),
            worker_pb2.FunctionOp(
                op="aten.mul_.Scalar",
                args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=2.0)],
            ),
        ]
        with tempfile.TemporaryDirectory(prefix="vxpu-aoti-alias-") as aoti_dir:
            # 1. Read-only input aliasing proceeds via AOTI when another slot mutates in-place.
            fn_ro = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="mut_ro_alias", num_inputs=3, ops=mut_ops, output_slots=[4], compile=True
                ),
                torch.device("cpu"),
                define_aoti_dir=aoti_dir,
            )
            self.assertEqual(fn_ro.mutates_input_slots, (0,))
            with (
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
            ):
                cache_tied = torch.tensor([1.0, 2.0, 3.0, 4.0])
                w_tied = torch.tensor([0.5, -1.0, 2.0, 0.25])
                out_tied = fn_ro.execute([
                    worker_memory.ResidentTensor(cache_tied),
                    worker_memory.ResidentTensor(w_tied, read_only=True),
                    worker_memory.ResidentTensor(w_tied, read_only=True),
                ])
                torch.testing.assert_close(cache_tied, torch.tensor([1.5, 1.0, 5.0, 4.25]))
                torch.testing.assert_close(out_tied[0].tensor, torch.tensor([2.0, 0.0, 7.0, 4.5]))

                cache_views = torch.tensor([10.0, 20.0, 30.0, 40.0])
                w_buf = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
                out_views = fn_ro.execute([
                    worker_memory.ResidentTensor(cache_views),
                    worker_memory.ResidentTensor(w_buf[:4], read_only=True),
                    worker_memory.ResidentTensor(w_buf[4:], read_only=True),
                ])
                torch.testing.assert_close(cache_views, torch.tensor([11.0, 22.0, 33.0, 44.0]))
                torch.testing.assert_close(out_views[0].tensor, torch.tensor([16.0, 28.0, 40.0, 52.0]))
                self.assertEqual((comp_spy.call_count, ind_spy.call_count), (1, 0))
                self.assertEqual(fn_ro.compile_outcome.backend, "aoti")
            fn_ro.close()

            # 2. Mutated input aliasing a non-mutated input skips AOTI and falls back to Inductor.
            fn_mut_ro = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="mut_dyn_alias", num_inputs=3, ops=mut_ops, output_slots=[4], compile=True
                ),
                torch.device("cpu"),
                define_aoti_dir=aoti_dir,
            )
            with (
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
            ):
                shared_mut = torch.tensor([1.0, 2.0, 3.0, 4.0])
                w_other = torch.tensor([10.0, 10.0, 10.0, 10.0])
                out_mut = fn_mut_ro.execute([
                    worker_memory.ResidentTensor(shared_mut),
                    worker_memory.ResidentTensor(shared_mut.view(4)),
                    worker_memory.ResidentTensor(w_other, read_only=True),
                ])
                torch.testing.assert_close(shared_mut, torch.tensor([2.0, 4.0, 6.0, 8.0]))
                torch.testing.assert_close(out_mut[0].tensor, torch.tensor([12.0, 14.0, 16.0, 18.0]))
                self.assertEqual((comp_spy.call_count, ind_spy.call_count), (0, 1))
            fn_mut_ro.close()

            # 3. Two mutated inputs sharing storage skip AOTI and fall back to Inductor.
            fn_dual = worker_server.compile_function(
                worker_pb2.DefineFunctionRequest(
                    name="dual_mut_alias", num_inputs=2, ops=dual_mut_ops, output_slots=[2, 3], compile=True
                ),
                torch.device("cpu"),
                define_aoti_dir=aoti_dir,
            )
            self.assertEqual(fn_dual.mutates_input_slots, (0, 1))
            with (
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                mock.patch.object(worker_server, "_compile_op_graph", wraps=worker_server._compile_op_graph) as ind_spy,  # pyright: ignore[reportPrivateUsage]
            ):
                dual_buf = torch.tensor([1.0, 2.0, 3.0, 4.0])
                out_dual = fn_dual.execute([
                    worker_memory.ResidentTensor(dual_buf[:2]),
                    worker_memory.ResidentTensor(dual_buf[2:]),
                ])
                torch.testing.assert_close(dual_buf, torch.tensor([2.0, 3.0, 6.0, 8.0]))
                torch.testing.assert_close(out_dual[0].tensor, torch.tensor([2.0, 3.0]))
                torch.testing.assert_close(out_dual[1].tensor, torch.tensor([6.0, 8.0]))
                self.assertEqual((comp_spy.call_count, ind_spy.call_count), (0, 1))
            fn_dual.close()

    class _LocalModelstoreStub:
        """Minimal local OCI/resolve HTTP stub for modelstore artifact cache tests."""

        def __init__(self) -> None:
            self.blobs: dict[str, bytes] = {}
            self.resolved: dict[tuple[str, str, str], str] = {}
            self.manifest_types: dict[tuple[str, str], str] = {}
            self.pushed_tags: list[tuple[str, str]] = []
            self.get_count: int = 0
            self.lock = threading.Lock()
            self.upload_gate = threading.Event()
            self.upload_done = threading.Event()
            self._fault_mode: str = ""
            self._fault_body: bytes = b""
            stub = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    del format, args

                def do_HEAD(self) -> None:
                    path = urlparse(self.path).path
                    digest = path.split("/blobs/", 1)[1] if "/blobs/" in path else ""
                    with stub.lock:
                        exists = bool(digest) and digest in stub.blobs
                    self.send_response(200 if exists else 404)
                    self.end_headers()

                def do_POST(self) -> None:
                    parsed = urlparse(self.path)
                    body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    stub.upload_gate.wait(timeout=5.0)
                    digest = parse_qs(parsed.query).get("digest", [""])[0]
                    with stub.lock:
                        stub.blobs[digest] = body
                    self.send_response(201)
                    self.send_header("Docker-Content-Digest", digest)
                    self.end_headers()

                def do_PUT(self) -> None:
                    body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    repo, tag = urlparse(self.path).path.removeprefix("/v2/").split("/manifests/", 1)
                    doc = json.loads(body.decode("utf-8"))
                    with stub.lock:
                        stub.manifest_types[(repo, tag)] = str(doc.get("artifactType", ""))
                        for layer in doc.get("layers", []):
                            title = layer.get("annotations", {}).get(modelstore.ANNOTATION_TITLE, "")
                            if title:
                                stub.resolved[(repo, tag, title)] = str(layer["digest"])
                        stub.pushed_tags.append((repo, tag))
                    stub.upload_done.set()
                    self.send_response(201)
                    self.send_header("Docker-Content-Digest", "sha256:" + hashlib.sha256(body).hexdigest())
                    self.end_headers()

                def do_GET(self) -> None:
                    path = urlparse(self.path).path
                    with stub.lock:
                        stub.get_count += 1
                        mode, custom = stub._fault_mode, stub._fault_body
                    if mode == "500":
                        self.send_response(500)
                        self.end_headers()
                        self.wfile.write(b"upstream error")
                        return
                    if mode in ("corrupt_body", "bad_etag"):
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(custom)))
                        etag = "0" * 64 if mode == "bad_etag" else hashlib.sha256(custom).hexdigest()
                        self.send_header("ETag", f'"{etag}"')
                        self.end_headers()
                        self.wfile.write(custom)
                        return
                    if "/resolve/" not in path:
                        self.send_response(404)
                        self.end_headers()
                        return
                    repo, rest = path.lstrip("/").split("/resolve/", 1)
                    tag, rel = rest.split("/", 1)
                    with stub.lock:
                        digest = stub.resolved.get((repo, tag, rel))
                        data = stub.blobs.get(digest) if digest is not None else None
                    if data is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("ETag", f'"{hashlib.sha256(data).hexdigest()}"')
                    self.end_headers()
                    self.wfile.write(data)

            self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self.url = f"http://127.0.0.1:{self._httpd.server_port}"
            self._running = True
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

        def set_fault(self, mode: str = "", body: bytes = b"") -> None:
            with self.lock:
                self._fault_mode = mode
                self._fault_body = body

        def stop(self) -> None:
            if self._running:
                self._running = False
                self._httpd.shutdown()
                self._httpd.server_close()

        def __enter__(self) -> TestWorkerServicerGRPC._LocalModelstoreStub:
            return self

        def __exit__(self, *_: object) -> None:
            self.stop()

    def test_define_function_aoti_modelstore_sharing_and_fault_tolerance(self) -> None:
        scale_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.5)],
            ),
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=1.5)],
            ),
        ]

        def _make_zip(member_name: str, data: bytes) -> bytes:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr(member_name, data)
            return buf.getvalue()

        with self._LocalModelstoreStub() as stub, tempfile.TemporaryDirectory(prefix="vxpu-aoti-ms-") as td:
            x = torch.tensor([1.0, -2.0, 4.0, 0.5], dtype=torch.float32)
            expected = x * 2.5 + 1.5
            aoti_env = dict(os.environ, VXPU_WORKER_DEFINE_AOTI="sync")

            # Path traversal and empty repository names are rejected upfront.
            for bad_repo, bad_path in (("", "k.pt2"), ("vxpu-packages/define-aoti", "../escape.pt2")):
                with self.assertRaises(ValueError):
                    modelstore.pull_file(stub.url, bad_repo, "tag1", bad_path, os.path.join(td, "x"))
                with self.assertRaises(ValueError):
                    modelstore.push_file(stub.url, bad_repo, "tag1", os.path.join(td, "x"), remote_path=bad_path)

            # 1. Cold local + cold modelstore (404): CallFunction returns before upload finishes,
            # in-flight duplicate pushes are skipped, and async upload populates modelstore.
            pkg_dir_1 = os.path.join(td, "worker1")

            def verify_async_upload(servicer: worker_server.TensorWorkerServicer) -> None:
                self.assertFalse(stub.upload_done.is_set())
                cache = servicer._define_aoti_cache  # pyright: ignore[reportPrivateUsage]
                assert cache is not None
                aoti_dir_1 = os.path.join(pkg_dir_1, "define_aoti")
                pt2_file = next(f for f in os.listdir(aoti_dir_1) if f.endswith(".pt2"))
                self.assertFalse(
                    cache.enqueue_push(pt2_file.removesuffix(".pt2"), os.path.join(aoti_dir_1, pt2_file))
                )
                stub.upload_gate.set()
                self.assertTrue(stub.upload_done.wait(timeout=5.0))

            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
            ):
                out1 = self._run_define_aoti_calls(
                    pkg_dir_1, scale_ops, [2], [x], name="cold_ms",
                    modelstore_url=stub.url, before_close=verify_async_upload,
                )[0]
                torch.testing.assert_close(out1, expected)
                self.assertEqual(comp_spy.call_count, 1)
            self.assertEqual(len(stub.pushed_tags), 1)
            (repo, _tag), artifact_type = next(iter(stub.manifest_types.items()))
            self.assertEqual(repo, "vxpu-packages/define-aoti")
            self.assertEqual(artifact_type, modelstore.PACKAGE_ARTIFACT_TYPE)

            # 2. Cold local + warm modelstore: pulls atomically (with ETag check) and loads with zero compile.
            pkg_dir_2 = os.path.join(td, "worker2")
            with (
                mock.patch.dict(os.environ, aoti_env, clear=True),
                mock.patch.object(torch.export, "export", wraps=torch.export.export) as exp_spy,
                mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
            ):
                out2 = self._run_define_aoti_calls(
                    pkg_dir_2, scale_ops, [2], [x], name="warm_ms", modelstore_url=stub.url
                )[0]
                torch.testing.assert_close(out2, expected)
                self.assertEqual((exp_spy.call_count, comp_spy.call_count), (0, 0))
            self.assertFalse(any(".tmp" in name for name in os.listdir(os.path.join(pkg_dir_2, "define_aoti"))))

            # 3. Fault tolerance: HTTP 500, ETag digest mismatch, corrupt zip member CRC,
            # wrong-device archive (_PackageDeviceError), and unreachable modelstore all rebuild cleanly.
            aoti_dir_1 = os.path.join(pkg_dir_1, "define_aoti")
            real_pt2 = os.path.join(aoti_dir_1, next(f for f in os.listdir(aoti_dir_1) if f.endswith(".pt2")))

            def fast_compile(_ep: torch.export.ExportedProgram, pt2_path: str, _threads: int | None = None) -> None:
                with open(real_pt2, "rb") as src, open(pt2_path, "wb") as dst:
                    dst.write(src.read())

            corrupt_crc_zip = _make_zip("data/aotinductor/model/model.so", b"A" * 32).replace(b"A" * 32, b"B" * 32, 1)
            wrong_device_zip = _make_zip("serialized_exported_program.json", b"{}")
            fault_cases: list[tuple[str, bytes, str, str, str, bool]] = [
                ("500", b"", "worker_500", "vxpu.modelstore", "pull failed", False),
                ("bad_etag", b"payload", "worker_etag", "vxpu.modelstore", "digest mismatch", False),
                ("corrupt_body", corrupt_crc_zip, "worker_crc", "vxpu.worker_server", "remote AOTInductor package is corrupt; rebuilding", False),
                ("corrupt_body", wrong_device_zip, "worker_dev", "vxpu.worker_server", "remote AOTInductor package is corrupt; rebuilding", False),
                ("", b"", "worker_down", "vxpu.modelstore", "pull failed", True),
            ]
            for mode, payload, subdir, log_name, expected_log, stop_server in fault_cases:
                if stop_server:
                    stub.stop()
                else:
                    stub.set_fault(mode, payload)
                pkg_dir_fb = os.path.join(td, subdir)
                with (
                    mock.patch.dict(os.environ, aoti_env, clear=True),
                    mock.patch.object(aoti, "compile_package", side_effect=fast_compile) as comp_spy,
                    self.assertLogs(log_name, level="WARNING") as cm,
                ):
                    out_fb = self._run_define_aoti_calls(
                        pkg_dir_fb, scale_ops, [2], [x], name=subdir, modelstore_url=stub.url
                    )[0]
                    torch.testing.assert_close(out_fb, expected)
                    self.assertEqual(comp_spy.call_count, 1)
                    self.assertTrue(any(expected_log in msg for msg in cm.output))
                self.assertFalse(any(".tmp" in name for name in os.listdir(os.path.join(pkg_dir_fb, "define_aoti"))))

    def test_inductor_backend_cache_modelstore_sync_and_fault_tolerance(self) -> None:
        from torch._dynamo.utils import counters
        from torch._inductor import config as inductor_config, utils as inductor_utils

        scale_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.75)],
            ),
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=0.5)],
            ),
        ]
        prev_fx_cache = inductor_config.fx_graph_cache
        base_env = {
            k: v for k, v in os.environ.items()
            if k not in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE", "VXPU_WORKER_DEFINE_AOTI")
        }

        def run_pod(
            pkg_dir: str,
            inputs: list[torch.Tensor],
            ms_url: str,
            *,
            extra_env: dict[str, str] | None = None,
            before_close: Callable[[worker_server.TensorWorkerServicer], None] | None = None,
        ) -> tuple[list[torch.Tensor], int, int]:
            torch.compiler.reset()
            inductor_utils.clear_caches()
            counters.clear()
            env = dict(base_env, **(extra_env or {}))
            with mock.patch.dict(os.environ, env, clear=True):
                outs = self._run_define_aoti_calls(
                    pkg_dir, scale_ops, [2], inputs, name="ind_sync", modelstore_url=ms_url, before_close=before_close
                )
                return outs, int(counters["inductor"]["fxgraph_cache_hit"]), int(counters["inductor"]["fxgraph_cache_miss"])

        try:
            with self._LocalModelstoreStub() as stub, tempfile.TemporaryDirectory(prefix="vxpu-ind-ms-") as td:
                x1 = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float32)
                x2 = torch.tensor([2.0, -1.0, 0.5, 4.0, -3.0, 1.5], dtype=torch.float32)

                # 1. Cold pod: CallFunction completes before upload finishes, then async upload publishes both shapes.
                def release_upload(_servicer: worker_server.TensorWorkerServicer) -> None:
                    self.assertFalse(stub.upload_done.is_set())
                    stub.upload_gate.set()
                    self.assertTrue(stub.upload_done.wait(timeout=5.0))

                outs1, hits1, misses1 = run_pod(os.path.join(td, "ind1"), [x1], stub.url, before_close=release_upload)
                torch.testing.assert_close(outs1[0], x1 * 1.75 + 0.5)
                self.assertEqual((hits1, misses1), (0, 1))
                self.assertEqual(stub.pushed_tags[0][0], "vxpu-packages/backend-cache")
                self.assertTrue(stub.pushed_tags[0][1].startswith("inductor-"))

                # Multi-shape DefineFunction on one pod syncs the second shape and publishes a second bundle tag.
                stub.upload_done.clear()

                def wait_second(_servicer: worker_server.TensorWorkerServicer) -> None:
                    self.assertTrue(stub.upload_done.wait(timeout=5.0))

                outs_multi, hits_m, misses_m = run_pod(
                    os.path.join(td, "ind_multi"), [x1, x2], stub.url, before_close=wait_second
                )
                torch.testing.assert_close(outs_multi[0], x1 * 1.75 + 0.5)
                torch.testing.assert_close(outs_multi[1], x2 * 1.75 + 0.5)
                self.assertEqual((hits_m, misses_m), (1, 1))
                self.assertEqual(len(stub.pushed_tags), 2)
                self.assertNotEqual(stub.pushed_tags[0][1], stub.pushed_tags[1][1])

                # 2. Fresh second pod hits FX graph cache for both shapes with zero re-upload.
                outs2, hits2, misses2 = run_pod(os.path.join(td, "ind2"), [x1, x2], stub.url)
                torch.testing.assert_close(outs2[0], x1 * 1.75 + 0.5)
                torch.testing.assert_close(outs2[1], x2 * 1.75 + 0.5)
                self.assertEqual((hits2, misses2), (2, 0))
                self.assertEqual(len(stub.pushed_tags), 2)

                # 3. Opt-outs (empty modelstore_url and TORCHINDUCTOR_FX_GRAPH_CACHE=0/false) make zero HTTP requests.
                gets_before = stub.get_count
                outs3, _, _ = run_pod(os.path.join(td, "ind_optout_url"), [x1], "")
                torch.testing.assert_close(outs3[0], x1 * 1.75 + 0.5)
                outs4, _, _ = run_pod(
                    os.path.join(td, "ind_optout_fx"), [x1], stub.url, extra_env={"TORCHINDUCTOR_FX_GRAPH_CACHE": "false"}
                )
                torch.testing.assert_close(outs4[0], x1 * 1.75 + 0.5)
                self.assertEqual(stub.get_count, gets_before)

                # 4. Fault tolerance: HTTP 500, corrupt zip, encrypted zip, and mkstemp OSError degrade cleanly.
                enc_buf = io.BytesIO()
                with zipfile.ZipFile(enc_buf, "w") as zf:
                    zf.writestr("a.bin", b"secret")
                enc_bytes = bytearray(enc_buf.getvalue())
                enc_bytes[6] |= 0x01
                enc_bytes[enc_bytes.index(b"PK\x01\x02") + 8] |= 0x01  # encrypted flag -> RuntimeError on zf.open()
                for subdir, mode, body in (
                    ("ind_500", "500", b""),
                    ("ind_corrupt", "corrupt_body", b"not-a-zip"),
                    ("ind_enc", "corrupt_body", bytes(enc_bytes)),
                ):
                    stub.set_fault(mode, body)
                    pkg_fb = os.path.join(td, subdir)
                    with self.assertLogs("vxpu.modelstore", level="WARNING"):
                        out_fb, _, _ = run_pod(pkg_fb, [x1], stub.url)
                    torch.testing.assert_close(out_fb[0], x1 * 1.75 + 0.5)
                    for _, _, files in os.walk(os.path.join(pkg_fb, "inductor")):
                        self.assertFalse(any(".tmp" in name for name in files))
                stub.set_fault()
                with (
                    mock.patch.object(tempfile, "mkstemp", side_effect=OSError("read-only fs")),
                    self.assertLogs("vxpu.modelstore", level="WARNING"),
                ):
                    out_ro, _, _ = run_pod(os.path.join(td, "ind_ro"), [x1], stub.url)
                torch.testing.assert_close(out_ro[0], x1 * 1.75 + 0.5)

                # 5. Size cap, traversal, and pre-existing symlink directory escapes are rejected safely.
                outside = os.path.join(td, "outside")
                os.makedirs(outside)
                with open(os.path.join(outside, "secret.bin"), "wb") as f:
                    f.write(b"secret")
                cap_src, cap_dst = os.path.join(td, "cap_src"), os.path.join(td, "cap_dst")
                os.makedirs(cap_src)
                os.makedirs(cap_dst)
                os.symlink(outside, os.path.join(cap_src, "linkdir"))
                os.symlink(outside, os.path.join(cap_dst, "linkdir"))
                with open(os.path.join(cap_src, "big.bin"), "wb") as f:
                    f.write(b"x" * 2048)
                small_cap = modelstore.ArtifactCache(stub.url, "vxpu-packages/backend-cache", max_entry_bytes=256)
                trav_buf = io.BytesIO()
                with zipfile.ZipFile(trav_buf, "w") as zf:
                    zf.writestr("../escape.bin", b"bad")
                sym_buf = io.BytesIO()
                with zipfile.ZipFile(sym_buf, "w") as zf:
                    zf.writestr("linkdir/pwned.bin", b"bad")
                try:
                    with self.assertLogs("vxpu.modelstore", level="WARNING"):
                        self.assertFalse(small_cap.enqueue_push_files("oversized", cap_src, ["big.bin"]))
                    with self.assertLogs("vxpu.modelstore", level="WARNING"):
                        self.assertFalse(small_cap.enqueue_push_files("sympush", cap_src, ["linkdir/secret.bin"]))
                    with self.assertLogs("vxpu.modelstore", level="WARNING"):
                        self.assertFalse(small_cap.pull_bundle(stub.pushed_tags[0][1], cap_dst))
                    for tag, payload in (("trav-tag", trav_buf.getvalue()), ("sym-tag", sym_buf.getvalue())):
                        stub.set_fault("corrupt_body", payload)
                        with self.assertLogs("vxpu.modelstore", level="WARNING"):
                            self.assertFalse(small_cap.pull_bundle(tag, cap_dst))
                    self.assertFalse(os.path.exists(os.path.join(outside, "pwned.bin")))
                finally:
                    small_cap.close()
        finally:
            inductor_config.fx_graph_cache = prev_fx_cache
            torch.compiler.reset()
            inductor_utils.clear_caches()
            counters.clear()

    def test_xla_and_torchtpu_backend_cache_modelstore_sync(self) -> None:
        base_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "XLA_PERSISTENT_CACHE_PATH",
                worker_server.torchtpu_runtime.CACHE_ENV_VAR,
                "TPU_ACCELERATOR_TYPE",
                "PJRT_DEVICE",
            )
        }
        scale_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
            ),
        ]

        # 1. Lazy target_identity() does not import torch_xla/torch_tpu, omits tpu=None, and encodes SPMD mesh_shape.
        with mock.patch.dict(os.environ, base_env, clear=True):
            with mock.patch.dict(sys.modules, {}, clear=False):
                sys.modules.pop("torch_xla", None)
                sys.modules.pop("torch_xla.runtime", None)
                sys.modules.pop("torch_xla.distributed.spmd", None)
                sys.modules.pop("torch_tpu", None)
                self.assertTrue(xla_runtime.target_identity().startswith("openxla"))
                self.assertTrue(worker_server.torchtpu_runtime.target_identity().startswith("torchtpu"))
                self.assertNotIn("torch_xla", sys.modules)
                self.assertNotIn("torch_tpu", sys.modules)

            fake_xla = types.ModuleType("torch_xla")
            fake_xla.__dict__["__version__"] = "2.9.0"
            fake_xla.__dict__["tpu"] = types.SimpleNamespace(version=lambda: None)
            fake_xr = types.ModuleType("torch_xla.runtime")
            fake_xr.__dict__["device_type"] = lambda: "TPU"
            fake_xr.__dict__["global_runtime_device_count"] = lambda: 4
            fake_xr.__dict__["is_spmd"] = lambda: True
            mesh_shape: list[tuple[int, ...]] = [(4,)]
            fake_xs = types.ModuleType("torch_xla.distributed.spmd")
            fake_xs.__dict__["get_global_mesh"] = lambda: types.SimpleNamespace(mesh_shape=mesh_shape[0])
            with mock.patch.dict(
                sys.modules,
                {"torch_xla": fake_xla, "torch_xla.runtime": fake_xr, "torch_xla.distributed.spmd": fake_xs},
            ):
                id_4 = xla_runtime.target_identity()
                self.assertNotIn("tpu=None", id_4)
                self.assertIn("spmd=4", id_4)
                mesh_shape[0] = (2, 2)
                id_2x2 = xla_runtime.target_identity()
                self.assertIn("spmd=2x2", id_2x2)
                self.assertNotEqual(id_4, id_2x2)

        # 2. End-to-end OpenXLA & TorchTPU sync through _CompiledFunction and _XLAPackageFunction:
        # verifies cold sync_device(wait=True) before snapshot, second-pod hit, and pull_bundle deduplication.
        with (
            self._LocalModelstoreStub() as stub,
            tempfile.TemporaryDirectory(prefix="vxpu-tpu-ms-") as td,
            mock.patch.dict(os.environ, base_env, clear=True),
        ):
            stub.upload_gate.set()
            x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            x_other = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32)

            for backend, dev_str, runtime_mod in (
                ("openxla", "xla:0", xla_runtime),
                ("tpu", "tpu:0", worker_server.torchtpu_runtime),
            ):
                dir1, dir2 = os.path.join(td, f"{backend}_1"), os.path.join(td, f"{backend}_2")
                os.makedirs(dir1)
                os.makedirs(dir2)
                pending_hlo: list[tuple[str, str]] = []
                cold_compiles = 0
                warm_hits = 0
                wait_syncs = 0

                def fake_sync(dev: torch.device, *, wait: bool = True) -> None:
                    nonlocal wait_syncs
                    del dev
                    if wait:
                        wait_syncs += 1
                        while pending_hlo:
                            path, payload = pending_hlo.pop(0)
                            with open(path, "wb") as f:
                                f.write(payload.encode("utf-8"))

                def make_fake_compiled(cdir: str) -> Callable[[torch.Tensor], torch.Tensor]:
                    def _run(t: torch.Tensor) -> torch.Tensor:
                        nonlocal cold_compiles, warm_hits
                        hlo_path = os.path.join(cdir, f"hlo_{t.numel()}.bin")
                        if os.path.isfile(hlo_path):
                            warm_hits += 1
                        else:
                            cold_compiles += 1
                            # Defer writing until sync_device(..., wait=True) proves post-compile sync runs before snapshot.
                            pending_hlo.append((hlo_path, f"{backend}-hlo-{t.numel()}"))
                        return t * 2.0
                    return _run

                # Exercise _CompiledFunction via TensorWorkerServicer (cold pod 1 -> warm pod 2).
                stub.upload_done.clear()
                active_dir = [dir1]

                def fake_compile_op_graph(
                    _fn: worker_server._CompiledFunction,  # pyright: ignore[reportPrivateUsage]
                    _dev: torch.device,
                    **_kwargs: object,
                ) -> worker_server._CompiledOpGraph:  # pyright: ignore[reportPrivateUsage]
                    return worker_server._CompiledOpGraph(compiled=make_fake_compiled(active_dir[0]), backend=backend)  # pyright: ignore[reportPrivateUsage]

                def run_tpu_worker_pod(cdir: str, wait_upload: bool) -> None:
                    active_dir[0] = cdir
                    srv, servicer = worker_server.create_server(
                        max_workers=2,
                        device="cpu",
                        keep_alive_s=0,
                        xla_cache_dir=cdir if backend == "openxla" else "",
                        torchtpu_cache_dir=cdir if backend == "tpu" else "",
                        modelstore_url=stub.url,
                    )
                    port = srv.add_insecure_port("127.0.0.1:0")
                    srv.start()
                    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                    try:
                        rpc = worker_pb2_grpc.TensorWorkerStub(channel)
                        sid = rpc.CreateSession(worker_pb2.CreateSessionRequest()).session_id
                        fn_h = rpc.DefineFunction(
                            worker_pb2.DefineFunctionRequest(
                                session_id=sid, name=f"{backend}_fn", num_inputs=1, ops=scale_ops, output_slots=[1], compile=True
                            )
                        ).handle
                        in_h = rpc.PutTensor(
                            worker_pb2.PutTensorRequest(
                                session_id=sid,
                                shape=list(x.shape),
                                dtype=worker_server.dtype_to_name(x.dtype),
                                data=worker_server.tensor_to_bytes(x),
                            )
                        ).tensor.handle
                        out_h = rpc.CallFunction(
                            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[in_h])
                        ).outputs[0].handle
                        syncs_after_call = wait_syncs
                        got = rpc.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=out_h))
                        torch.testing.assert_close(
                            worker_server.bytes_to_tensor(got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")),
                            x * 2.0,
                        )
                        if wait_upload:
                            self.assertEqual(syncs_after_call, 1)
                            self.assertTrue(stub.upload_done.wait(timeout=5.0))
                    finally:
                        channel.close()
                        srv.stop(grace=1)
                        servicer.close()

                with (
                    mock.patch.object(worker_server, "_compile_backend_for_device", return_value=backend),
                    mock.patch.object(worker_server, "_compile_op_graph", side_effect=fake_compile_op_graph),
                    mock.patch.object(worker_server, "sync_device", side_effect=fake_sync),
                    mock.patch.object(worker_server, "xla_step_barrier", return_value=None),
                    mock.patch.object(runtime_mod, "target_identity", return_value=f"{backend} chip=v6e"),
                ):
                    run_tpu_worker_pod(dir1, wait_upload=True)
                    self.assertEqual((cold_compiles, warm_hits), (1, 0))
                    run_tpu_worker_pod(dir2, wait_upload=False)
                    self.assertEqual((cold_compiles, warm_hits), (1, 1))
                    self.assertTrue(os.path.isfile(os.path.join(dir2, f"hlo_{x.numel()}.bin")))

                    # Verify modelstore sync resolves pre-populated agent env vars and explicit
                    # overrides even when _resolve_xla_cache_dir returns an empty string.
                    env_var = (
                        "XLA_PERSISTENT_CACHE_PATH"
                        if backend == "openxla"
                        else worker_server.torchtpu_runtime.CACHE_ENV_VAR
                    )
                    subdir = "xla" if backend == "openxla" else "torchtpu"
                    pkg_agent_dir = os.path.join(td, f"{backend}_agent_pkg")
                    agent_cache_dir = os.path.join(pkg_agent_dir, subdir)
                    pkg_override_dir = os.path.join(td, f"{backend}_override_pkg")
                    override_cache_dir = os.path.join(td, f"{backend}_env_override")
                    for pkg_dir_case, target_cache_dir, check_default_unused in (
                        (pkg_agent_dir, agent_cache_dir, False),
                        (pkg_override_dir, override_cache_dir, True),
                    ):
                        active_dir[0] = target_cache_dir
                        with mock.patch.dict(os.environ, {env_var: target_cache_dir}):
                            srv, servicer = worker_server.create_server(
                                max_workers=2,
                                device="cpu",
                                keep_alive_s=0,
                                package_dir=pkg_dir_case,
                                modelstore_url=stub.url,
                            )
                            if backend == "openxla":
                                self.assertEqual(servicer._xla_cache_dir, "")  # pyright: ignore[reportPrivateUsage]
                            port = srv.add_insecure_port("127.0.0.1:0")
                            srv.start()
                            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                            try:
                                rpc = worker_pb2_grpc.TensorWorkerStub(channel)
                                sid = rpc.CreateSession(worker_pb2.CreateSessionRequest()).session_id
                                fn_h = rpc.DefineFunction(
                                    worker_pb2.DefineFunctionRequest(
                                        session_id=sid,
                                        name=f"{backend}_env_fn",
                                        num_inputs=1,
                                        ops=scale_ops,
                                        output_slots=[1],
                                        compile=True,
                                    )
                                ).handle
                                in_h = rpc.PutTensor(
                                    worker_pb2.PutTensorRequest(
                                        session_id=sid,
                                        shape=list(x.shape),
                                        dtype=worker_server.dtype_to_name(x.dtype),
                                        data=worker_server.tensor_to_bytes(x),
                                    )
                                ).tensor.handle
                                rpc.CallFunction(
                                    worker_pb2.CallFunctionRequest(
                                        session_id=sid, handle=fn_h, input_handles=[in_h]
                                    )
                                )
                            finally:
                                channel.close()
                                srv.stop(grace=1)
                                servicer.close()
                        self.assertTrue(os.path.isfile(os.path.join(target_cache_dir, f"hlo_{x.numel()}.bin")))
                        if check_default_unused:
                            self.assertFalse(os.path.exists(os.path.join(pkg_dir_case, subdir)))
                    self.assertEqual((cold_compiles, warm_hits), (1, 3))

                    # Exercise _XLAPackageFunction multi-shape sync + pull_bundle deduplication on second load.
                    from torch.utils import _pytree as pytree

                    pkg_dir1, pkg_dir2 = os.path.join(td, f"{backend}_pkg1"), os.path.join(td, f"{backend}_pkg2")
                    os.makedirs(pkg_dir1)
                    os.makedirs(pkg_dir2)
                    in_spec = pytree.tree_flatten(((x,), {}))[1]
                    out_spec = pytree.tree_flatten(x)[1]
                    c_pkg1 = modelstore.ArtifactCache(stub.url, worker_server._BACKEND_CACHE_REPO)  # pyright: ignore[reportPrivateUsage]
                    c_pkg2 = modelstore.ArtifactCache(stub.url, worker_server._BACKEND_CACHE_REPO)  # pyright: ignore[reportPrivateUsage]
                    try:
                        def _make_pkg_fn(cdir: str, cache: modelstore.ArtifactCache) -> worker_server._XLAPackageFunction:  # pyright: ignore[reportPrivateUsage]
                            return worker_server._XLAPackageFunction(  # pyright: ignore[reportPrivateUsage]
                                name="pkg_fn",
                                num_inputs=1,
                                num_outputs=1,
                                mutated_inputs=frozenset(),
                                in_spec=in_spec,
                                _out_spec=out_spec,
                                output_input_aliases=(frozenset(),),
                                _compiled=make_fake_compiled(cdir),
                                compile_backend=backend,
                                cache_dir=cdir,
                                cache_digest=f"{dev_str}-pkg-key",
                                device=torch.device("cpu"),
                                backend_cache=cache,
                            )

                        fn1 = _make_pkg_fn(pkg_dir1, c_pkg1)
                        stub.upload_done.clear()
                        fn1.execute([worker_memory.ResidentTensor(tensor=x)])
                        self.assertTrue(stub.upload_done.wait(timeout=5.0))
                        stub.upload_done.clear()
                        fn1.execute([worker_memory.ResidentTensor(tensor=x_other)])
                        self.assertTrue(stub.upload_done.wait(timeout=5.0))

                        fn2 = _make_pkg_fn(pkg_dir2, c_pkg2)
                        fn2.execute([worker_memory.ResidentTensor(tensor=x)])
                        fn2.execute([worker_memory.ResidentTensor(tensor=x_other)])
                        self.assertTrue(os.path.isfile(os.path.join(pkg_dir2, f"hlo_{x.numel()}.bin")))
                        self.assertTrue(os.path.isfile(os.path.join(pkg_dir2, f"hlo_{x_other.numel()}.bin")))

                        # Second _XLAPackageFunction sharing c_pkg2 and pkg_dir2 deduplicates pull_bundle (0 HTTP GETs).
                        gets_before = stub.get_count
                        _make_pkg_fn(pkg_dir2, c_pkg2).execute([worker_memory.ResidentTensor(tensor=x)])
                        self.assertEqual(stub.get_count, gets_before)
                    finally:
                        c_pkg1.close()
                        c_pkg2.close()

    @staticmethod
    @contextlib.contextmanager
    def _open_define_aoti_worker(
        package_dir: str,
        *,
        modelstore_url: str = "",
        device_str: str = "cpu",
    ) -> Generator[
        tuple[worker_pb2_grpc.TensorWorkerStub, worker_server.TensorWorkerServicer, str],
        None,
        None,
    ]:
        srv, servicer = worker_server.create_server(
            device=device_str,
            keep_alive_s=0,
            package_dir=package_dir,
            modelstore_url=modelstore_url,
        )
        port = srv.add_insecure_port("127.0.0.1:0")
        srv.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        try:
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device=device_str)).session_id
            yield stub, servicer, sid
        finally:
            channel.close()
            srv.stop(grace=1)
            servicer.close()

    @staticmethod
    def _call_define_fn(
        stub: worker_pb2_grpc.TensorWorkerStub,
        sid: str,
        fn_handle: int,
        inputs: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        in_handles = [
            stub.PutTensor(
                worker_pb2.PutTensorRequest(
                    session_id=sid,
                    shape=list(t.shape),
                    dtype=worker_server.dtype_to_name(t.dtype),
                    data=worker_server.tensor_to_bytes(t),
                )
            ).tensor.handle
            for t in inputs
        ]
        call_resp = stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid, handle=fn_handle, input_handles=in_handles
            )
        )
        outs: list[torch.Tensor] = []
        for out_meta in call_resp.outputs:
            got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=out_meta.handle))
            outs.append(
                worker_server.bytes_to_tensor(
                    got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                )
            )
        return outs

    def test_define_function_aoti_auto_lifecycle_and_overrides(self) -> None:
        import torch._inductor.config as inductor_config
        from vxpu import lower as vxpu_lower

        # Include a vxpu.* custom op so background subprocess compilation exercises resolve_op.
        norm_ops = [
            worker_pb2.FunctionOp(
                op="vxpu.fused_add_rmsnorm.default",
                args=[
                    worker_pb2.OpArg(value_slot=0),
                    worker_pb2.OpArg(value_slot=1),
                    worker_pb2.OpArg(value_slot=2),
                ],
                kwargs=[worker_pb2.NamedOpArg(name="eps", value=worker_pb2.OpArg(float_val=1e-5))],
                unpack_outputs=2,
            ),
        ]
        scale_ops = [
            worker_pb2.FunctionOp(
                op="aten.mul.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=3.5)],
            ),
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=2.0)],
            ),
        ]
        resize_ops = [
            worker_pb2.FunctionOp(
                op="aten.resize_.default",
                args=[
                    worker_pb2.OpArg(value_slot=0),
                    worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[worker_pb2.OpArg(int_val=6)])),
                ],
            ),
        ]

        def wait_settled(
            builder: worker_server._DefineAOTIBuilder,  # pyright: ignore[reportPrivateUsage]
            key: str,
            timeout: float = 60.0,
        ) -> str | None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                st = builder.state(key)
                if st != "pending":
                    return st
                time.sleep(0.05)
            return builder.state(key)

        with self._LocalModelstoreStub() as store, tempfile.TemporaryDirectory(
            prefix="vxpu-aoti-auto-"
        ) as td:
            store.upload_gate.set()
            base_env = {k: v for k, v in os.environ.items() if k != "VXPU_WORKER_DEFINE_AOTI"}
            pkg_cfg = os.path.join(td, "cfg")
            expected_dir = os.path.join(os.path.abspath(pkg_cfg), "define_aoti")

            # 1. Config overrides and default CUDA-only auto cache hit without Inductor.
            with mock.patch.dict(os.environ, base_env, clear=True):
                self.assertEqual(worker_server._resolve_define_aoti_config(pkg_cfg), (expected_dir, "auto", True))  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(worker_server._resolve_define_aoti_config(""), ("", "off", False))  # pyright: ignore[reportPrivateUsage]
            for val, expected_cfg in (
                ("0", ("", "off", False)),
                ("false", ("", "off", False)),
                ("off", ("", "off", False)),
                ("auto", (expected_dir, "auto", False)),
                ("1", (expected_dir, "auto", False)),
                ("sync", (expected_dir, "sync", False)),
            ):
                with mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI=val), clear=True):
                    self.assertEqual(worker_server._resolve_define_aoti_config(pkg_cfg), expected_cfg)  # pyright: ignore[reportPrivateUsage]

            cuda_pkg_dir = os.path.join(td, "cuda_hit")
            cuda_aoti_dir = os.path.join(cuda_pkg_dir, "define_aoti")
            os.makedirs(cuda_aoti_dir, exist_ok=True)
            with mock.patch.dict(os.environ, base_env, clear=True):
                cuda_servicer = worker_server.TensorWorkerServicer(
                    default_device="cpu", keep_alive_s=0, package_dir=cuda_pkg_dir
                )
            try:
                cuda_fn = worker_server.compile_function(
                    worker_pb2.DefineFunctionRequest(
                        name="cuda_hit", num_inputs=1, ops=scale_ops, output_slots=[2], compile=True
                    ),
                    torch.device("cuda:0"),
                    compiled_cache=cuda_servicer._compiled_graph_cache,  # pyright: ignore[reportPrivateUsage]
                    define_aoti_dir=cuda_servicer._define_aoti_dir,  # pyright: ignore[reportPrivateUsage]
                    define_aoti_mode=cuda_servicer._define_aoti_mode,  # pyright: ignore[reportPrivateUsage]
                )
                cuda_entry = cuda_fn._compiled_entry  # pyright: ignore[reportPrivateUsage]
                assert cuda_entry is not None
                x_cuda = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

                class _FakePkg:
                    output_input_aliases: tuple[frozenset[int], ...] = ()

                    def execute(self, ins: Sequence[worker_memory.ResidentTensor]) -> list[worker_memory.ResidentTensor]:
                        return [worker_memory.ResidentTensor(ins[0].tensor * 3.5 + 2.0)]

                    def close(self) -> None:
                        return

                with (
                    mock.patch.object(aoti, "target_device", return_value="cuda-sm90"),
                    mock.patch.object(worker_server, "load_compiled_function", return_value=_FakePkg()) as load_mock,
                    mock.patch.object(worker_server, "_compile_op_graph", side_effect=AssertionError("Inductor should not run")),
                ):
                    cuda_key = worker_server._define_aoti_package_key(  # pyright: ignore[reportPrivateUsage]
                        cuda_entry.key[1], torch.device("cuda:0"), [x_cuda], vxpu_lower.kernel_digest()
                    )
                    with open(os.path.join(cuda_aoti_dir, f"{cuda_key}.pt2"), "wb") as f:
                        f.write(b"placeholder")
                    out_hit = cuda_fn.execute([worker_memory.ResidentTensor(x_cuda)])
                    torch.testing.assert_close(out_hit[0].tensor, x_cuda * 3.5 + 2.0)
                    self.assertEqual((load_mock.call_count, cuda_fn.compile_outcome.backend), (1, "aoti"))
                cuda_fn.close()
            finally:
                cuda_servicer.close()

            # 2. Auto miss serves immediately via Inductor, builds a vxpu.* graph in an isolated
            # subprocess, pushes to modelstore, hot-swaps to AOTI, and suppresses failed keys.
            w = torch.tensor([1.0, 0.5, 1.5, 2.0], dtype=torch.float32)
            triples = [
                (torch.tensor([[1.0, -2.0, 0.5, 1.5], [0.25, 1.0, -0.5, 2.0]]),
                 torch.tensor([[0.5, 0.25, -1.0, 0.5], [1.0, -0.5, 0.25, -1.0]]), w),
                (torch.tensor([[0.5, 1.5, -1.0, 0.25], [-0.5, 2.0, 1.0, -0.25]]),
                 torch.tensor([[-0.25, 0.5, 0.75, 1.0], [0.5, 0.5, -0.25, 0.25]]), w),
                (torch.tensor([[2.0, -0.5, 1.0, -1.5], [1.5, 0.25, -1.0, 0.5]]),
                 torch.tensor([[0.25, 1.0, -0.5, 0.75], [-0.5, 0.25, 1.0, -0.5]]), w),
            ]
            real_subproc = worker_server._run_define_aoti_build_subprocess  # pyright: ignore[reportPrivateUsage]
            build_started = threading.Event()
            allow_build = threading.Event()
            built_keys: list[str] = []

            def gated_subproc(
                job: worker_server._DefineAOTIBuildJob,  # pyright: ignore[reportPrivateUsage]
                stop_ev: threading.Event,
            ) -> str | None:
                built_keys.append(job.package_key)
                build_started.set()
                allow_build.wait(timeout=30.0)
                return real_subproc(job, stop_ev)

            prev_det = inductor_config.deterministic
            inductor_config.deterministic = False
            try:
                with (
                    mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI="auto"), clear=True),
                    mock.patch.object(worker_server, "_run_define_aoti_build_subprocess", side_effect=gated_subproc),
                    self._open_define_aoti_worker(os.path.join(td, "w1"), modelstore_url=store.url) as (stub1, servicer1, sid1),
                ):
                    fn1 = stub1.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid1, name="auto_norm", num_inputs=3,
                            ops=norm_ops, output_slots=[3, 4], compile=True,
                        )
                    ).handle
                    compiled_fn1 = servicer1._sessions[sid1].functions[fn1]  # pyright: ignore[reportPrivateUsage]
                    builder1 = servicer1._define_aoti_builder  # pyright: ignore[reportPrivateUsage]
                    assert builder1 is not None

                    # Call 1 (miss): serves via Inductor before background build runs.
                    out1 = self._call_define_fn(stub1, sid1, fn1, triples[0])
                    ref1 = torch.ops.vxpu.fused_add_rmsnorm.default(*triples[0], eps=1e-5)
                    for got_t, ref_t in zip(out1, ref1, strict=True):
                        torch.testing.assert_close(got_t, ref_t)
                    self.assertEqual(compiled_fn1.compile_outcome.backend, "inductor")
                    self.assertTrue(build_started.wait(timeout=5.0))
                    self.assertEqual(len(built_keys), 1)
                    gets_after_miss = store.get_count

                    # Call 2 (in flight): stays on Inductor without duplicate builds or modelstore polls.
                    out2 = self._call_define_fn(stub1, sid1, fn1, triples[1])
                    ref2 = torch.ops.vxpu.fused_add_rmsnorm.default(*triples[1], eps=1e-5)
                    for got_t, ref_t in zip(out2, ref2, strict=True):
                        torch.testing.assert_close(got_t, ref_t)
                    self.assertEqual((len(built_keys), store.get_count), (1, gets_after_miss))

                    # Release build, confirm modelstore push + parent inductor_config untouched + hot-swap.
                    allow_build.set()
                    self.assertEqual(wait_settled(builder1, built_keys[0]), "built")
                    expected_tag = ("vxpu-packages/define-aoti", built_keys[0])
                    push_deadline = time.monotonic() + 10.0
                    while time.monotonic() < push_deadline:
                        with store.lock:
                            if expected_tag in store.pushed_tags:
                                break
                        time.sleep(0.02)
                    with store.lock:
                        self.assertIn(expected_tag, store.pushed_tags)
                    self.assertFalse(inductor_config.deterministic)

                    out3 = self._call_define_fn(stub1, sid1, fn1, triples[2])
                    ref3 = torch.ops.vxpu.fused_add_rmsnorm.default(*triples[2], eps=1e-5)
                    for got_t, ref_t in zip(out3, ref3, strict=True):
                        torch.testing.assert_close(got_t, ref_t)
                    self.assertEqual(compiled_fn1.compile_outcome.backend, "aoti")

                    # Failed background build logs once and suppresses retries for process lifetime.
                    fail_fn = stub1.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid1, name="auto_fail_resize", num_inputs=1,
                            ops=resize_ops, output_slots=[1], compile=True,
                        )
                    ).handle
                    r1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
                    r2 = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
                    with self.assertLogs("vxpu.worker_server", level="WARNING") as fail_logs:
                        torch.testing.assert_close(self._call_define_fn(stub1, sid1, fail_fn, [r1])[0], r1.reshape(6))
                        deadline = time.monotonic() + 5.0
                        while len(built_keys) < 2 and time.monotonic() < deadline:
                            time.sleep(0.02)
                        self.assertEqual(len(built_keys), 2)
                        self.assertEqual(wait_settled(builder1, built_keys[1]), "failed")
                    self.assertEqual(
                        len([m for m in fail_logs.output if "background AOTInductor build failed" in m]), 1
                    )
                    with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                        torch.testing.assert_close(self._call_define_fn(stub1, sid1, fail_fn, [r2])[0], r2.reshape(6))
                    self.assertEqual(len(built_keys), 2)
            finally:
                inductor_config.deterministic = prev_det

            # 3. Auto/"1" cache hits (modelstore remote hit, then local disk hit): zero Inductor compile.
            pkg_dir_hit = os.path.join(td, "w_hit")
            for env_val, ms_url in (("1", store.url), ("auto", "")):
                with (
                    mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI=env_val), clear=True),
                    mock.patch.object(worker_server, "_compile_op_graph", side_effect=AssertionError("Inductor should not run")),
                    self._open_define_aoti_worker(pkg_dir_hit, modelstore_url=ms_url) as (stub_h, servicer_h, sid_h),
                ):
                    fn_h = stub_h.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid_h, name="auto_norm", num_inputs=3,
                            ops=norm_ops, output_slots=[3, 4], compile=True,
                        )
                    ).handle
                    out_h = self._call_define_fn(stub_h, sid_h, fn_h, triples[1])
                    ref_h = torch.ops.vxpu.fused_add_rmsnorm.default(*triples[1], eps=1e-5)
                    for got_t, ref_t in zip(out_h, ref_h, strict=True):
                        torch.testing.assert_close(got_t, ref_t)
                    self.assertEqual(servicer_h._sessions[sid_h].functions[fn_h].compile_outcome.backend, "aoti")  # pyright: ignore[reportPrivateUsage]

            # 4. "0" opt-out disables AOTI completely; "sync" builds inline on first call.
            x1 = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
            with (
                mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI="0"), clear=True),
                mock.patch.object(worker_server, "load_compiled_function", side_effect=AssertionError("AOTI should be disabled")),
            ):
                torch.testing.assert_close(
                    self._run_define_aoti_calls(pkg_dir_hit, scale_ops, [2], [x1], name="opt_out")[0],
                    x1 * 3.5 + 2.0,
                )
            with (
                mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI="sync"), clear=True),
                self._open_define_aoti_worker(os.path.join(td, "w_sync")) as (stub_s, servicer_s, sid_s),
            ):
                fn_s = stub_s.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid_s, name="sync_scale", num_inputs=1,
                        ops=scale_ops, output_slots=[2], compile=True,
                    )
                ).handle
                torch.testing.assert_close(self._call_define_fn(stub_s, sid_s, fn_s, [x1])[0], x1 * 3.5 + 2.0)
                self.assertEqual(servicer_s._sessions[sid_s].functions[fn_s].compile_outcome.backend, "aoti")  # pyright: ignore[reportPrivateUsage]

            # 5. Bounded concurrency (max 1 active build) and clean cancellation on close().
            active_lock = threading.Lock()
            active = [0, 0]  # [current, max]
            cancel_started, cancel_seen = threading.Event(), threading.Event()

            def blocking_subproc(
                _job: worker_server._DefineAOTIBuildJob,  # pyright: ignore[reportPrivateUsage]
                stop_ev: threading.Event,
            ) -> str | None:
                with active_lock:
                    active[0] += 1
                    active[1] = max(active[1], active[0])
                cancel_started.set()
                if stop_ev.wait(timeout=30.0):
                    cancel_seen.set()
                with active_lock:
                    active[0] -= 1
                return "cancelled"

            with (
                mock.patch.dict(os.environ, dict(base_env, VXPU_WORKER_DEFINE_AOTI="auto"), clear=True),
                mock.patch.object(worker_server, "_run_define_aoti_build_subprocess", side_effect=blocking_subproc),
            ):
                t_close_start = 0.0
                with self._open_define_aoti_worker(os.path.join(td, "w_cancel")) as (stub_c, servicer_c, sid_c):
                    fn_c = stub_c.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid_c, name="cancel_scale", num_inputs=1,
                            ops=scale_ops, output_slots=[2], compile=True,
                        )
                    ).handle
                    self._call_define_fn(stub_c, sid_c, fn_c, [torch.tensor([1.0, 2.0, 3.0])])
                    self._call_define_fn(stub_c, sid_c, fn_c, [torch.tensor([1.0, 2.0, 3.0, 4.0])])
                    self.assertTrue(cancel_started.wait(timeout=5.0))
                    self.assertEqual(active[1], 1)
                    builder_c = servicer_c._define_aoti_builder  # pyright: ignore[reportPrivateUsage]
                    t_close_start = time.monotonic()
                self.assertLess(time.monotonic() - t_close_start, 5.0)
                self.assertTrue(cancel_seen.is_set())
                assert builder_c is not None and builder_c._worker is not None  # pyright: ignore[reportPrivateUsage]
                self.assertFalse(builder_c._worker.is_alive())  # pyright: ignore[reportPrivateUsage]

    def test_define_function_many_distinct_compiled_graphs_and_dynamo_cleanup(self) -> None:
        from torch._dynamo import config as dynamo_config, eval_frame as dynamo_eval_frame
        from torch._dynamo.utils import counters

        def slot(idx: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=idx)

        def build_distinct_graph(
            idx: int,
        ) -> tuple[int, list[worker_pb2.FunctionOp], int, Callable[[list[torch.Tensor]], torch.Tensor]]:
            arity = (idx % 3) + 1
            scale = float(idx + 2) * 0.5
            bias = float(idx + 1) * 0.25
            ops_list: list[worker_pb2.FunctionOp] = []
            cur_slot = 0
            next_slot = arity
            for inp_idx in range(1, arity):
                ops_list.append(
                    worker_pb2.FunctionOp(
                        op="aten.add.Tensor",
                        args=[slot(cur_slot), slot(inp_idx)],
                    )
                )
                cur_slot = next_slot
                next_slot += 1
            ops_list.append(
                worker_pb2.FunctionOp(
                    op="aten.mul.Scalar",
                    args=[slot(cur_slot), worker_pb2.OpArg(float_val=scale)],
                )
            )
            cur_slot = next_slot
            next_slot += 1
            if idx % 2 == 0:
                ops_list.append(
                    worker_pb2.FunctionOp(
                        op="aten.relu.default",
                        args=[slot(cur_slot)],
                    )
                )
                cur_slot = next_slot
                next_slot += 1
            ops_list.append(
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[slot(cur_slot), worker_pb2.OpArg(float_val=bias)],
                )
            )
            out_slot = next_slot

            def reference(xs: list[torch.Tensor]) -> torch.Tensor:
                acc = xs[0]
                for extra in xs[1:]:
                    acc = acc + extra
                acc = acc * scale
                if idx % 2 == 0:
                    acc = torch.relu(acc)
                return acc + bias

            return arity, ops_list, out_slot, reference

        # 1. Compile and invoke > recompile_limit distinct graphs on one servicer with zero fallbacks.
        num_graphs = max(10, int(dynamo_config.recompile_limit) + 2)
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        inputs = [
            torch.tensor([[1.0, -2.0, 0.5], [-0.5, 3.0, -1.0]], dtype=torch.float32),
            torch.tensor([[0.25, 1.5, -0.75], [2.0, -1.0, 0.5]], dtype=torch.float32),
            torch.tensor([[-1.0, 0.5, 2.0], [0.75, 1.25, -0.25]], dtype=torch.float32),
        ]
        input_handles = [self._put_tensor(sid, t).handle for t in inputs]

        torch.compiler.reset()
        counters.clear()
        with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
            for idx in range(num_graphs):
                arity, ops_list, out_slot, ref_fn = build_distinct_graph(idx)
                fn_handle = int(
                    self.stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name=f"distinct_graph_{idx}",
                            num_inputs=arity,
                            ops=ops_list,
                            output_slots=[out_slot],
                            compile=True,
                        )
                    ).handle
                )
                out = self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid,
                        handle=fn_handle,
                        input_handles=input_handles[:arity],
                    )
                ).outputs[0]
                torch.testing.assert_close(
                    self._get_tensor(sid, out.handle),
                    ref_fn(inputs[:arity]),
                )
        self.assertGreaterEqual(counters["stats"]["unique_graphs"], num_graphs)
        self.assertGreaterEqual(counters["aot_autograd"]["ok"], num_graphs)

        # 2. Holder-based deterministic Dynamo cache cleanup across LRU eviction, FreeFunctions, and close.
        bounded_server, bounded_servicer = worker_server.create_server(
            device="cpu", keep_alive_s=0, max_compiled_functions=2
        )
        bounded_port = bounded_server.add_insecure_port("127.0.0.1:0")
        bounded_server.start()
        bounded_channel = grpc.insecure_channel(f"127.0.0.1:{bounded_port}")
        graph_codes: list[types.CodeType] = []
        try:
            bounded_stub = worker_pb2_grpc.TensorWorkerStub(bounded_channel)
            bsid = bounded_stub.CreateSession(
                worker_pb2.CreateSessionRequest(device="cpu")
            ).session_id
            x0 = inputs[0]
            h0 = int(
                bounded_stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=bsid,
                        shape=list(x0.shape),
                        dtype=worker_server.dtype_to_name(x0.dtype),
                        data=worker_server.tensor_to_bytes(x0),
                    )
                ).tensor.handle
            )

            def define_and_call(scale: float, name: str) -> tuple[int, types.CodeType]:
                handle = int(
                    bounded_stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=bsid,
                            name=name,
                            num_inputs=1,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.mul.Scalar",
                                    args=[slot(0), worker_pb2.OpArg(float_val=scale)],
                                ),
                                worker_pb2.FunctionOp(
                                    op="aten.add.Scalar",
                                    args=[slot(1), worker_pb2.OpArg(float_val=1.0)],
                                ),
                            ],
                            output_slots=[2],
                            compile=True,
                        )
                    ).handle
                )
                call_resp = bounded_stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=bsid, handle=handle, input_handles=[h0]
                    )
                )
                got_resp = bounded_stub.GetTensor(
                    worker_pb2.GetTensorRequest(
                        session_id=bsid, handle=call_resp.outputs[0].handle
                    )
                )
                got = worker_server.bytes_to_tensor(
                    got_resp.data,
                    list(got_resp.tensor.shape),
                    got_resp.tensor.dtype,
                    torch.device("cpu"),
                )
                torch.testing.assert_close(got, x0 * scale + 1.0)
                fn_obj = bounded_servicer._sessions[bsid].functions[handle]  # pyright: ignore[reportPrivateUsage]
                self.assertIsInstance(fn_obj, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                assert isinstance(fn_obj, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                entry = fn_obj._compiled_entry  # pyright: ignore[reportPrivateUsage]
                assert entry is not None and entry.forward_code is not None
                return handle, entry.forward_code

            with self.assertNoLogs("vxpu.worker_server", level="WARNING"):
                h_fn0, code0 = define_and_call(2.0, "evict_0")
                h_fn1, code1 = define_and_call(3.0, "evict_1")
                graph_codes.extend([code0, code1])
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code0)), 1  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code1)), 1  # pyright: ignore[reportPrivateUsage]
                )

                # (a) LRU eviction while h_fn0 is still open keeps code0 compiled without recompiling.
                _, code2 = define_and_call(4.0, "evict_2")
                graph_codes.append(code2)
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code0)), 1  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code1)), 1  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code2)), 1  # pyright: ignore[reportPrivateUsage]
                )

                unique_before_replay = counters["stats"]["unique_graphs"]
                replay_resp = bounded_stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=bsid, handle=h_fn0, input_handles=[h0]
                    )
                )
                replay_got = bounded_stub.GetTensor(
                    worker_pb2.GetTensorRequest(
                        session_id=bsid, handle=replay_resp.outputs[0].handle
                    )
                )
                torch.testing.assert_close(
                    worker_server.bytes_to_tensor(
                        replay_got.data,
                        list(replay_got.tensor.shape),
                        replay_got.tensor.dtype,
                        torch.device("cpu"),
                    ),
                    x0 * 2.0 + 1.0,
                )
                self.assertEqual(counters["stats"]["unique_graphs"], unique_before_replay)

                # (b) Freeing the evicted function releases code0's Dynamo cache immediately without gc.collect().
                bounded_stub.FreeFunctions(
                    worker_pb2.FreeFunctionsRequest(session_id=bsid, handles=[h_fn0])
                )
                self.assertEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code0)), 0  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code1)), 1  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code2)), 1  # pyright: ignore[reportPrivateUsage]
                )

                # (c) Freeing h_fn1 leaves code1 cached until LRU evicts it, which releases code1 immediately.
                bounded_stub.FreeFunctions(
                    worker_pb2.FreeFunctionsRequest(session_id=bsid, handles=[h_fn1])
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code1)), 1  # pyright: ignore[reportPrivateUsage]
                )
                _, code3 = define_and_call(5.0, "evict_3")
                graph_codes.append(code3)
                self.assertEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code1)), 0  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code2)), 1  # pyright: ignore[reportPrivateUsage]
                )
                self.assertGreaterEqual(
                    len(dynamo_eval_frame._debug_get_cache_entry_list(code3)), 1  # pyright: ignore[reportPrivateUsage]
                )
        finally:
            bounded_channel.close()
            bounded_server.stop(grace=1)
            bounded_servicer.close()

        # (d) servicer.close() clears all remaining cached entries deterministically without gc.collect().
        for code in graph_codes:
            self.assertEqual(
                len(dynamo_eval_frame._debug_get_cache_entry_list(code)), 0  # pyright: ignore[reportPrivateUsage]
            )

    def test_cuda_event_stats_drain_without_stalls_or_double_count(self) -> None:
        sync_count = query_count = 0
        clock_ms = ready_ms = 0.0

        class _FakeEvent:
            def __init__(self, *, enable_timing: bool = False) -> None:
                del enable_timing
                self.ts_ms = 0.0
                self.synced = False

            def record(self, stream: object = None) -> None:
                del stream
                self.ts_ms = clock_ms

            def query(self) -> bool:
                nonlocal query_count
                query_count += 1
                return self.synced or self.ts_ms <= ready_ms

            def synchronize(self) -> None:
                nonlocal sync_count, ready_ms
                sync_count += 1
                ready_ms = max(ready_ms, self.ts_ms)
                self.synced = True

            def elapsed_time(self, end_event: _FakeEvent) -> float:
                return end_event.ts_ms - self.ts_ms

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_stream", return_value=object()),
            mock.patch.object(torch.cuda, "Event", side_effect=_FakeEvent),
        ):
            dev = torch.device("cuda", 0)
            tracker = worker_stats.SessionStatsTracker()
            tracker.register_function(1, "prefill")
            tracker.register_function(2, "decode")

            def record_call(
                handle: int, name: str, duration_ms: float, *, compiled: bool = False
            ) -> worker_stats.OpTimer:
                nonlocal clock_ms
                timer = worker_stats.OpTimer(dev)
                clock_ms += duration_ms
                timer.stop()
                tracker.commit_call(handle, name, timer, compiled=compiled)
                return timer

            # Uncommitted timer (failed call) must not record an event or count.
            failed_timer = worker_stats.OpTimer(dev)
            clock_ms += 9.0
            del failed_timer

            # Non-blocking drain at DRAIN_EVERY drains completed events without synchronizing.
            record_call(1, "prefill", 2.0, compiled=True)
            for _ in range(3):
                record_call(1, "prefill", 2.0)
            ready_ms = clock_ms
            for _ in range(worker_stats.DRAIN_EVERY - 4):
                record_call(2, "decode", 1.5)
            self.assertEqual(sync_count, 0)

            # mark_freed avoids CUDA queries while keeping pending events for snapshot() to drain.
            queries_before_free = query_count
            tracker.mark_freed(2)
            self.assertEqual(query_count, queries_before_free)

            # A pre-resolved timer queues behind an older pending timer for the same handle
            # so last_ms reflects the newer call, without issuing extra CUDA queries on itself.
            record_call(1, "prefill", 1.0)
            pre_resolved = worker_stats.OpTimer(dev)
            clock_ms += 4.0
            pre_resolved.stop()
            self.assertAlmostEqual(pre_resolved.elapsed_s(), 0.004, places=6)
            queries_before_commit = query_count
            tracker.commit_call(1, "prefill", pre_resolved)
            self.assertEqual(query_count, queries_before_commit)
            # Queue one more unready decode call so snapshot() exercises tail synchronization.
            record_call(2, "decode", 1.5)

            syncs_before_snap = sync_count
            snap1 = tracker.snapshot()
            self.assertEqual(sync_count, syncs_before_snap + 1)
            self.assertEqual((snap1[0].call_count, snap1[0].freed), (6, False))
            self.assertAlmostEqual(snap1[0].total_ms, 13.0, places=6)
            self.assertAlmostEqual(snap1[0].mean_ms, 13.0 / 6.0, places=6)
            self.assertAlmostEqual(snap1[0].last_ms, 4.0, places=6)
            self.assertAlmostEqual(snap1[0].compile_ms, 2.0, places=6)
            self.assertEqual(snap1[0].warm_call_count, 5)
            self.assertAlmostEqual(snap1[0].warm_total_ms, 11.0, places=6)
            self.assertAlmostEqual(snap1[0].warm_mean_ms, 11.0 / 5.0, places=6)
            decode_calls = worker_stats.DRAIN_EVERY - 3
            self.assertEqual((snap1[1].call_count, snap1[1].freed), (decode_calls, True))
            self.assertAlmostEqual(snap1[1].total_ms, 1.5 * decode_calls, places=6)
            self.assertEqual(snap1[1].compile_ms, 0.0)
            self.assertEqual(snap1[1].warm_call_count, decode_calls)
            self.assertAlmostEqual(snap1[1].warm_mean_ms, 1.5, places=6)

            # Repeated snapshot performs no extra sync and does not double-count; clear drops pending.
            self.assertEqual(tracker.snapshot(), snap1)
            self.assertEqual(sync_count, syncs_before_snap + 1)
            record_call(1, "prefill", 3.0)
            tracker.clear()
            self.assertEqual(tracker.snapshot(), [])
            self.assertEqual(sync_count, syncs_before_snap + 1)

    def test_compiled_package_function_lifecycle_and_read_only_protection(self) -> None:
        class _LinearKVStep(torch.nn.Module):
            def forward(
                self,
                x: torch.Tensor,
                w: torch.Tensor,
                b: torch.Tensor,
                cache: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                y = torch.mm(x, w) + b
                cache.add_(y)
                return y, y * 2.0

        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        w = torch.tensor([[1.0, -2.0], [0.5, 1.5], [-1.0, 0.25]], dtype=torch.float32)
        b = torch.tensor([[0.5, -0.5], [1.0, 2.0]], dtype=torch.float32)
        ep = torch.export.export(_LinearKVStep(), (x, w, b, torch.zeros(2, 2)))
        aoti.compile_package(ep, os.path.join(self.package_dir, "mm_kv_step.pt2"))

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        with session.lock:
            h_w = session.store_tensor(w.clone(), read_only=True).handle
            h_b = session.store_tensor(b.clone(), read_only=True).handle
        h_x = self._put_tensor(sid, x).handle
        h_cache = self._put_tensor(sid, torch.zeros(2, 2)).handle

        fn = self.stub.LoadCompiledFunction(
            worker_pb2.LoadCompiledFunctionRequest(
                session_id=sid, name="kv_step", package_key="mm_kv_step"
            )
        )
        self.assertEqual((fn.name, fn.num_inputs, fn.num_outputs), ("kv_step", 4, 2))

        # Reject a read-only weight handle in the mutated cache slot without altering it.
        with self.assertRaises(grpc.RpcError) as ro_err:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_b, h_b]
                )
            )
        self.assertEqual(ro_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        torch.testing.assert_close(self._get_tensor(sid, h_b), b)

        # Accept read-only weights zero-copy in non-mutated positions and mutate cache in place.
        call1 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_b, h_cache]
            )
        )
        expected = torch.mm(x, w) + b
        self.assertFalse(call1.outputs[0].read_only)
        torch.testing.assert_close(self._get_tensor(sid, call1.outputs[0].handle), expected)
        torch.testing.assert_close(self._get_tensor(sid, call1.outputs[1].handle), expected * 2.0)
        torch.testing.assert_close(self._get_tensor(sid, h_cache), expected)

        # In-process call_compiled_function_local reuses pinned handles and enforces read-only inputs.
        with self.assertRaises(worker_server._ReadOnlyTensorError):  # pyright: ignore[reportPrivateUsage]
            self.servicer.call_compiled_function_local(sid, fn.handle, (0, h_w, h_b, h_b), [x])
        local_out = self.servicer.call_compiled_function_local(
            sid, fn.handle, (0, h_w, h_b, h_cache), [x]
        )
        assert isinstance(local_out, tuple)
        torch.testing.assert_close(local_out[0], expected)
        torch.testing.assert_close(local_out[1], expected * 2.0)
        torch.testing.assert_close(self._get_tensor(sid, h_cache), expected * 2.0)

        # Device mismatch and absent VXPU_MUTATED_INPUTS metadata both fail closed.
        with mock.patch.object(
            aoti, "load_package_metadata", return_value={"AOTI_DEVICE_KEY": "cuda"}
        ):
            with self.assertRaises(grpc.RpcError) as dev_err:
                self.stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="mm_kv_step")
                )
        self.assertEqual(dev_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # CallFunction validates read-only inputs before prepare_mutation alters mutable handles.
        h_x_derived = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(float_val=0.0)],
            )
        ).result.tensor.handle
        versions_before = self.servicer.memory.handle_versions(sid, [h_x_derived, h_cache])
        self.assertIsNotNone(
            self.servicer.memory._entries[(sid, h_x_derived)].lineage  # pyright: ignore[reportPrivateUsage]
        )

        with mock.patch.object(
            aoti, "load_package_metadata", return_value={"AOTI_DEVICE_KEY": "cpu"}
        ):
            unmarked = self.stub.LoadCompiledFunction(
                worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="mm_kv_step")
            )
        with self.assertRaises(grpc.RpcError) as unmarked_ro_err:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=unmarked.handle, input_handles=[h_x_derived, h_w, h_b, h_cache]
                )
            )
        self.assertEqual(unmarked_ro_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertEqual(
            self.servicer.memory.handle_versions(sid, [h_x_derived, h_cache]), versions_before
        )
        self.assertIsNotNone(
            self.servicer.memory._entries[(sid, h_x_derived)].lineage  # pyright: ignore[reportPrivateUsage]
        )

        with mock.patch.object(
            aoti,
            "load_package_metadata",
            return_value={"AOTI_DEVICE_KEY": "cpu", aoti.MUTATED_INPUTS_METADATA_KEY: "0,3"},
        ):
            multi_mut = self.stub.LoadCompiledFunction(
                worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="mm_kv_step")
            )
        with self.assertRaises(grpc.RpcError) as multi_mut_ro_err:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=multi_mut.handle, input_handles=[h_x_derived, h_w, h_b, h_b]
                )
            )
        self.assertEqual(multi_mut_ro_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertEqual(
            self.servicer.memory.handle_versions(sid, [h_x_derived, h_cache]), versions_before
        )
        self.assertIsNotNone(
            self.servicer.memory._entries[(sid, h_x_derived)].lineage  # pyright: ignore[reportPrivateUsage]
        )

        # FreeFunctions releases the handle; compiled and op-graph functions share CloseSession cleanup.
        free_resp = self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn.handle, multi_mut.handle, 9999])
        )
        self.assertEqual(free_resp.freed_count, 2)
        with self.assertRaises(grpc.RpcError) as gone_err:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_b, h_cache]
                )
            )
        self.assertEqual(gone_err.exception.code(), grpc.StatusCode.NOT_FOUND)

        op_fn = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="add_one",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
                    )
                ],
                output_slots=[1],
            )
        )
        self.assertNotEqual(unmarked.handle, op_fn.handle)
        close_resp = self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
        self.assertEqual(close_resp.freed_functions, 2)

        # Servicer shutdown clears and closes loaded functions even when live tensors exist.
        s_sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        self._put_tensor(s_sid, torch.ones(2))
        s_fn = self.stub.LoadCompiledFunction(
            worker_pb2.LoadCompiledFunctionRequest(session_id=s_sid, package_key="mm_kv_step")
        )
        session_obj = self.servicer._sessions[s_sid]  # pyright: ignore[reportPrivateUsage]
        fn_obj = session_obj.functions[s_fn.handle]
        self.servicer.close()
        self.assertEqual(len(session_obj.functions), 0)
        assert isinstance(fn_obj, worker_server._AOTIPackageFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(fn_obj._loader)  # pyright: ignore[reportPrivateUsage]

    def test_managed_serving_step_rebind_and_protection(self) -> None:
        # Lazy default_device avoids eager TPU/XLA initialization during __init__.
        with mock.patch.dict(sys.modules, {"torch_xla": None}):
            lazy = worker_server.TensorWorkerServicer(default_device="tpu", keep_alive_s=0)
            try:
                with self.assertRaisesRegex(RuntimeError, "torch_xla"):
                    _ = lazy.default_device
            finally:
                lazy.close()

        engine_lock = threading.Lock()
        sid, _ = self.servicer.open_session("cpu", managed=True, engine_lock=engine_lock)
        weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        kv = torch.zeros((2, 4), dtype=torch.float32)
        h_weight = self.servicer.register_tensor(sid, weight, read_only=True, protect=True)
        h_kv = self.servicer.register_tensor(sid, kv, read_only=True, protect=True)
        rebound_kv = torch.full((2, 4), 5.0, dtype=torch.float32)

        def _step_with_rebind(input_ids: torch.Tensor, cache_pos: torch.Tensor) -> torch.Tensor:
            # Acquires session.lock via rebind_tensor inside the step; must not deadlock.
            self.servicer.rebind_tensor(sid, h_kv, rebound_kv, allow_read_only=True)
            return input_ids.float() + cache_pos.float().unsqueeze(0)

        h_step = self.servicer.register_step_function(sid, "decode", _step_with_rebind, protect=True)

        # gRPC CallFunction re-enters session.lock via rebind_tensor without deadlock and records stats.
        h_ids = self._put_tensor(sid, torch.tensor([[4]], dtype=torch.long)).handle
        h_pos = self._put_tensor(sid, torch.tensor([6], dtype=torch.long)).handle
        rpc_out = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=h_step, input_handles=[h_ids, h_pos])
        )
        torch.testing.assert_close(self._get_tensor(sid, rpc_out.outputs[0].handle), torch.tensor([[10.0]]))
        torch.testing.assert_close(self._get_tensor(sid, h_kv), rebound_kv)

        # Both in-process record_function_call and gRPC CallFunction record into GetSessionStats.
        local_timer = worker_stats.OpTimer(torch.device("cpu"))
        local_timer.stop()
        with engine_lock:
            self.servicer.record_function_call(sid, h_step, "decode", local_timer)

        # GetSessionStats must also stay read-only: it succeeds while engine_lock is
        # held (for example during an active generation turn) and does not advance
        # servicer.rpc_activity() or session.last_used.
        activity_before = self.servicer.rpc_activity()
        session_obj = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        last_used_before = session_obj.last_used
        with engine_lock:
            step_stats = self.stub.GetSessionStats(
                worker_pb2.GetSessionStatsRequest(session_id=sid), timeout=2.0
            )
        self.assertEqual(self.servicer.rpc_activity(), activity_before)
        self.assertEqual(session_obj.last_used, last_used_before)
        fn_by_handle = {f.handle: f for f in step_stats.functions}
        self.assertIn(h_step, fn_by_handle)
        decode_stats = fn_by_handle[h_step]
        self.assertEqual(decode_stats.name, "decode")
        self.assertEqual(decode_stats.call_count, 2)
        self.assertGreaterEqual(decode_stats.total_ms, 0.0)
        self.assertAlmostEqual(decode_stats.mean_ms, decode_stats.total_ms / 2.0, places=6)
        self.assertGreaterEqual(step_stats.live_tensors, 5)

        # Default rebind rejects read-only handles; external teardown and KV mutation fail.
        with self.assertRaises(ValueError):
            self.servicer.rebind_tensor(sid, h_weight, torch.ones((2, 4)))
        for call in (
            lambda: self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid)),
            lambda: self.stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_kv])),
            lambda: self.stub.FreeFunctions(worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[h_step])),
            lambda: self.stub.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=sid,
                    op="aten.add_.Scalar",
                    args=[worker_pb2.OpArg(tensor_handle=h_kv), worker_pb2.OpArg(float_val=1.0)],
                )
            ),
        ):
            with self.assertRaises(grpc.RpcError) as ctx:
                call()
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

        # Managed sessions skip spill_session, and pinned protect=True handles stay on DEVICE
        # under device_budget_bytes while unpinned lineage dependents drop and are protected before KV mutation.
        self.assertEqual(self.servicer.spill_session(sid), 0)
        budget_srv = worker_server.TensorWorkerServicer(
            default_device="cpu",
            keep_alive_s=0,
            swap_config=worker_memory.SwapConfig(
                device_budget_bytes=64,
                host_swap_bandwidth_bps=1.0,
                disk_swap_bandwidth_bps=1.0,
            ),
        )
        try:
            b_sid, _ = budget_srv.open_session("cpu", managed=True)
            live_kv = torch.full((64,), 5.0, dtype=torch.float32)
            b_kv = budget_srv.register_tensor(b_sid, live_kv, read_only=True, protect=True)
            b_sess = budget_srv._sessions[b_sid]  # pyright: ignore[reportPrivateUsage]
            b_derived = int(
                b_sess.store_tensor(
                    live_kv + 1.0,
                    enforce_budget=False,
                    read_only=False,
                    lineage=worker_memory.Lineage(
                        producer="aten.add.Scalar",
                        inputs=((b_kv, 0),),
                        recompute=lambda xs: xs[0] + 1.0,
                        compute_s=0.0,
                    ),
                ).handle
            )
            budget_srv.memory.enforce_budgets()
            self.assertEqual(budget_srv.memory.handle_tier(b_sid, b_kv), worker_memory.Tier.DEVICE)
            self.assertEqual(budget_srv.memory.handle_tier(b_sid, b_derived), worker_memory.Tier.DROPPED)
            expected_derived = live_kv + 1.0
            budget_srv.prepare_mutation_local(b_sid, [b_kv])
            live_kv.zero_()
            torch.testing.assert_close(budget_srv.memory.get_resident(b_sid, b_derived), expected_derived)
        finally:
            budget_srv.close()

        # Closing session while GetTensor or CallFunction waits on engine_lock aborts with NOT_FOUND.
        ran_after_close = False

        def _should_not_run(_ids: torch.Tensor, _pos: torch.Tensor) -> torch.Tensor:
            nonlocal ran_after_close
            ran_after_close = True
            return torch.zeros((1, 1))

        h_race = self.servicer.register_step_function(sid, "race", _should_not_run, protect=True)
        race_errs: list[grpc.StatusCode] = []

        def _invoke_race(call_fn: Callable[[], object]) -> None:
            try:
                call_fn()
            except grpc.RpcError as exc:
                race_errs.append(exc.code())

        with engine_lock:
            t1 = threading.Thread(
                target=_invoke_race,
                args=(
                    lambda: self.stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=h_race, input_handles=[h_ids, h_pos]
                        )
                    ),
                ),
            )
            t2 = threading.Thread(
                target=_invoke_race,
                args=(
                    lambda: self.stub.GetTensor(
                        worker_pb2.GetTensorRequest(session_id=sid, handle=h_kv)
                    ),
                ),
            )
            t1.start()
            t2.start()
            time.sleep(0.05)
            freed_t, freed_f = self.servicer.close_session_local(sid)
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertEqual(race_errs, [grpc.StatusCode.NOT_FOUND, grpc.StatusCode.NOT_FOUND])
        self.assertFalse(ran_after_close)
        self.assertGreaterEqual(freed_t, 2)
        self.assertEqual(freed_f, 2)

        # ExecutorServicer._reap_idle_once treats TensorWorker RPC activity as engine use.
        from vxpu import server as vxpu_server

        exec_srv = vxpu_server.ExecutorServicer(device="cpu", keep_alive_s=1)
        orig_worker = exec_srv.worker
        try:
            stale = time.time() - 10.0
            exec_srv.last_used = stale
            act, _ = self.servicer.rpc_activity()
            self.assertGreater(act, 0.0)
            exec_srv.worker = self.servicer
            with (
                mock.patch.object(exec_srv, "engine", object()),
                mock.patch.object(exec_srv, "_drop_engine") as drop_mock,
            ):
                _, seen_act = exec_srv._reap_idle_once(0, 0.0)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(seen_act, act)
                self.assertGreater(exec_srv.last_used, stale)
                drop_mock.assert_not_called()
        finally:
            orig_worker.close()

    def test_save_model_weights_roundtrip_and_spilled_tensors(self) -> None:
        blobs: dict[str, bytes] = {}

        class _BlobUploadHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_HEAD(self) -> None:
                sha = urlparse(self.path).path.split("/blobs/", 1)[-1].removeprefix("sha256:")
                self.send_response(200 if sha in blobs else 404)
                self.end_headers()

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                digest = parse_qs(parsed.query).get("digest", [""])[0]
                sha = digest.removeprefix("sha256:")
                if hashlib.sha256(body).hexdigest() != sha:
                    self.send_response(400)
                    self.end_headers()
                    return
                blobs[sha] = body
                self.send_response(201)
                self.send_header("Docker-Content-Digest", digest)
                self.end_headers()

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BlobUploadHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            store_url = f"http://127.0.0.1:{httpd.server_port}"
            with tempfile.TemporaryDirectory() as tmpdir:
                blob_dir = os.path.join(tmpdir, "blobs")
                spill_dir = os.path.join(tmpdir, "spill")
                os.makedirs(blob_dir, exist_ok=True)
                server, servicer = worker_server.create_server(
                    device="cpu",
                    keep_alive_s=0,
                    swap_config=worker_memory.SwapConfig(
                        device_budget_bytes=256,
                        host_budget_bytes=0,
                        spill_dir=spill_dir,
                        disk_swap_bandwidth_bps=1.0,
                    ),
                    blob_dir=blob_dir,
                    modelstore_url=store_url,
                )
                port = server.add_insecure_port("127.0.0.1:0")
                server.start()
                channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                try:
                    sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                    def put(t: torch.Tensor) -> int:
                        return int(
                            stub.PutTensor(
                                worker_pb2.PutTensorRequest(
                                    session_id=sid,
                                    shape=list(t.shape),
                                    dtype=worker_server.dtype_to_name(t.dtype),
                                    data=worker_server.tensor_to_bytes(t),
                                )
                            ).tensor.handle
                        )

                    # Large tensor spills to disk once a second tensor arrives under the 256-byte budget.
                    w_spilled = torch.arange(128, dtype=torch.float32).reshape(16, 8)
                    w_bf16 = torch.tensor([[1.25, -2.5], [0.5, 3.75]], dtype=torch.bfloat16)
                    w_i64 = torch.tensor([10, -20, 30], dtype=torch.int64)
                    w_scalar = torch.tensor(42.5, dtype=torch.float32)

                    h_spilled = put(w_spilled)
                    h_bf16 = put(w_bf16)
                    h_i64 = put(w_i64)
                    h_scalar = put(w_scalar)
                    h_dropped = int(
                        stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=sid,
                                op="aten.mul.Scalar",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_bf16),
                                    worker_pb2.OpArg(float_val=2.0),
                                ],
                            )
                        ).result.tensor.handle
                    )
                    h_transposed = int(
                        stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=sid,
                                op="aten.transpose.int",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_bf16),
                                    worker_pb2.OpArg(int_val=0),
                                    worker_pb2.OpArg(int_val=1),
                                ],
                            )
                        ).result.tensor.handle
                    )
                    self.assertGreaterEqual(servicer.spill_session(sid, to_disk=True), 1)
                    self.assertEqual(
                        servicer.memory.handle_tier(sid, h_spilled), worker_memory.Tier.DISK
                    )
                    self.assertEqual(
                        servicer.memory.handle_tier(sid, h_dropped), worker_memory.Tier.DROPPED
                    )
                    faults_before = servicer.memory.stats().faults_from_disk
                    remat_before = servicer.memory.stats().rematerializations

                    resp = stub.SaveModelWeights(
                        worker_pb2.SaveModelWeightsRequest(
                            session_id=sid,
                            artifact="myorg/tiny-lora:v1",
                            tensors=[
                                worker_pb2.NamedTensorHandle(name="lora.spilled", handle=h_spilled),
                                worker_pb2.NamedTensorHandle(name="lora.bf16_t", handle=h_transposed),
                                worker_pb2.NamedTensorHandle(name="lora.dropped", handle=h_dropped),
                                worker_pb2.NamedTensorHandle(name="lora.i64", handle=h_i64),
                                worker_pb2.NamedTensorHandle(name="lora.scalar", handle=h_scalar),
                            ],
                            safetensors_metadata=[
                                worker_pb2.ArtifactAnnotation(key="adapter", value="lora")
                            ],
                        )
                    )
                    self.assertEqual(resp.tensor_count, 5)
                    self.assertTrue(resp.weights_digest.startswith("sha256:"))
                    # Disk-spilled tensors stream from disk without faulting to device,
                    # while dropped tensors rematerialize on demand.
                    self.assertEqual(servicer.memory.stats().faults_from_disk, faults_before)
                    self.assertEqual(servicer.memory.stats().rematerializations, remat_before + 1)

                    st_sha = resp.weights_digest.removeprefix("sha256:")
                    st_bytes = blobs[st_sha]
                    self.assertEqual(resp.weights_bytes, len(st_bytes))
                    hdr_len = struct.unpack("<Q", st_bytes[:8])[0]
                    hdr = json.loads(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
                    self.assertEqual(hdr["__metadata__"], {"adapter": "lora", "format": "pt"})

                    with open(os.path.join(blob_dir, st_sha), "wb") as f:
                        f.write(st_bytes)
                    sid2 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                    loaded = stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid2,
                            blobs=[worker_pb2.WeightBlob(sha256=st_sha, filename="adapter_model.safetensors")],
                        )
                    )
                    loaded_map = {item.name: int(item.tensor.handle) for item in loaded.weights}
                    expected = {
                        "lora.spilled": w_spilled,
                        "lora.bf16_t": w_bf16.transpose(0, 1).contiguous(),
                        "lora.dropped": (w_bf16 * 2.0),
                        "lora.i64": w_i64,
                        "lora.scalar": w_scalar,
                    }
                    self.assertEqual(sorted(loaded_map), sorted(expected))
                    for name, want_t in expected.items():
                        got = stub.GetTensor(
                            worker_pb2.GetTensorRequest(session_id=sid2, handle=loaded_map[name])
                        )
                        self.assertEqual(got.data, worker_server.tensor_to_bytes(want_t))
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_run_ops_chain_client_handles_and_mid_batch_free(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        w = torch.tensor([[1.0, 0.5], [-1.0, 2.0], [0.5, -0.5]], dtype=torch.float32)
        b = torch.tensor([[0.25, -0.25], [1.0, 2.0]], dtype=torch.float32)
        h_a = self._put_tensor(sid, a).handle
        h_w = self._put_tensor(sid, w).handle
        h_b = self._put_tensor(sid, b).handle

        # High-bit client-assigned handles plus one handle matching next_handle to verify
        # subsequent server allocations skip live client handles without colliding.
        h_mm = (1 << 63) | 1
        h_add = (1 << 63) | 2
        h_vals = session.next_handle
        h_idx = (1 << 63) | 3

        resp = self.stub.RunOps(
            worker_pb2.RunOpsRequest(
                session_id=sid,
                ops=[
                    worker_pb2.BatchOp(
                        op="aten.mm.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_a),
                            worker_pb2.OpArg(tensor_handle=h_w),
                        ],
                        output_handles=[h_mm],
                    ),
                    worker_pb2.BatchOp(
                        op="aten.add.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_mm),
                            worker_pb2.OpArg(tensor_handle=h_b),
                        ],
                        free_handles=[h_a],
                        output_handles=[h_add],
                    ),
                    worker_pb2.BatchOp(
                        op="aten.max.dim",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_add),
                            worker_pb2.OpArg(int_val=1),
                        ],
                        free_handles=[h_mm],
                        output_handles=[h_vals, h_idx],
                    ),
                    worker_pb2.BatchOp(
                        op="aten.equal.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_add),
                            worker_pb2.OpArg(tensor_handle=h_add),
                        ],
                    ),
                ],
                free_handles=[h_b],
            )
        )
        self.assertEqual(len(resp.results), 4)
        self.assertEqual(resp.results[0].tensor.handle, h_mm)
        self.assertEqual(resp.results[1].tensor.handle, h_add)
        self.assertEqual(resp.results[2].sequence_val.items[0].tensor.handle, h_vals)
        self.assertEqual(resp.results[2].sequence_val.items[1].tensor.handle, h_idx)
        self.assertTrue(resp.results[3].bool_val)

        # Freed mid-batch and end-of-batch handles are gone.
        for freed in (h_a, h_mm, h_b):
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=freed))
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

        # Final outputs match exact PyTorch numerics.
        expected_add = a @ w + b
        expected_vals, expected_idx = expected_add.max(dim=1)
        torch.testing.assert_close(self._get_tensor(sid, h_add), expected_add)
        torch.testing.assert_close(self._get_tensor(sid, h_vals), expected_vals)
        self.assertTrue(torch.equal(self._get_tensor(sid, h_idx), expected_idx))

        # Subsequent server allocation skips h_vals rather than colliding with it.
        extra = self._put_tensor(sid, torch.tensor([9.0], dtype=torch.float32))
        self.assertNotEqual(extra.handle, h_vals)
        self.assertLess(extra.handle, 1 << 63)
        torch.testing.assert_close(self._get_tensor(sid, h_vals), expected_vals)

    def test_run_ops_errors_collisions_arity_and_read_only(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        h_x = self._put_tensor(sid, x).handle
        with session.lock:
            h_ro = session.store_tensor(x.clone(), read_only=True).handle
            h_prot = session.store_tensor(x.clone(), read_only=True).handle
            session.protected_handles.add(h_prot)

        # 1. Collision with live handle from PutTensor.
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_x),
                                worker_pb2.OpArg(tensor_handle=h_x),
                            ],
                            output_handles=[h_x],
                        )
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
        self.assertIn("op[0] (aten.add.Tensor)", err_ctx.exception.details() or "")

        # 2. Collision with protected handle and zero/duplicate handles.
        for bad_handles in ([h_prot], [0], [(1 << 63) | 9, (1 << 63) | 9]):
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.RunOps(
                    worker_pb2.RunOpsRequest(
                        session_id=sid,
                        ops=[
                            worker_pb2.BatchOp(
                                op="aten.add.Tensor",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_x),
                                    worker_pb2.OpArg(tensor_handle=h_x),
                                ],
                                output_handles=bad_handles,
                            )
                        ],
                    )
                )
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

        # 3. Protected handle in per-op or end-of-batch free_handles is rejected.
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_x),
                                worker_pb2.OpArg(tensor_handle=h_x),
                            ],
                            free_handles=[h_prot],
                        )
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn("op[0] (aten.add.Tensor)", err_ctx.exception.details() or "")

        # 4. Arity mismatches (single-output, multi-output, and non-tensor op) roll back cleanly.
        handles_before = set(session.tensor_handles())
        arity_cases = [
            (
                "aten.add.Tensor",
                [worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(tensor_handle=h_x)],
                [(1 << 63) | 20, (1 << 63) | 21],
            ),
            (
                "aten.max.dim",
                [worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(int_val=0)],
                [(1 << 63) | 22],
            ),
            (
                "aten.equal.default",
                [worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(tensor_handle=h_x)],
                [(1 << 63) | 23],
            ),
        ]
        for op_name, op_args, out_handles in arity_cases:
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.RunOps(
                    worker_pb2.RunOpsRequest(
                        session_id=sid,
                        ops=[
                            worker_pb2.BatchOp(
                                op=op_name, args=op_args, output_handles=out_handles
                            )
                        ],
                    )
                )
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
            self.assertIn(f"op[0] ({op_name})", err_ctx.exception.details() or "")
        self.assertEqual(set(session.tensor_handles()), handles_before)

        # 5. Read-only protection extends through views created earlier in the same batch.
        h_view = (1 << 63) | 30
        h_mut_out = (1 << 63) | 31
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.view.default",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_ro),
                                worker_pb2.OpArg(
                                    sequence_val=worker_pb2.OpArgList(
                                        items=[worker_pb2.OpArg(int_val=4)]
                                    )
                                ),
                            ],
                            output_handles=[h_view],
                        ),
                        worker_pb2.BatchOp(
                            op="aten.add_.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_view),
                                worker_pb2.OpArg(tensor_handle=h_x),
                            ],
                            output_handles=[h_mut_out],
                        ),
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn("op[1] (aten.add_.Tensor)", err_ctx.exception.details() or "")
        # Read-only tensor is unmodified, failing op's handle was not leaked, and session stays usable.
        torch.testing.assert_close(self._get_tensor(sid, h_ro), x)
        self.assertNotIn(h_mut_out, session.tensor_handles())
        h_ok = (1 << 63) | 32
        ok_resp = self.stub.RunOps(
            worker_pb2.RunOpsRequest(
                session_id=sid,
                ops=[
                    worker_pb2.BatchOp(
                        op="aten.add.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_view),
                            worker_pb2.OpArg(tensor_handle=h_x),
                        ],
                        output_handles=[h_ok],
                    )
                ],
            )
        )
        self.assertEqual(ok_resp.results[0].tensor.handle, h_ok)
        torch.testing.assert_close(self._get_tensor(sid, h_ok), x + x)

    def test_call_function_and_get_tensor_prefix_ops(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        h_x = self._put_tensor(sid, x).handle
        h_tmp = self._put_tensor(sid, torch.tensor([10.0, 10.0, 10.0, 10.0], dtype=torch.float32)).handle
        with session.lock:
            h_ro = session.store_tensor(x.clone(), read_only=True).handle
            h_prot = session.store_tensor(x.clone(), read_only=True).handle
            session.protected_handles.add(h_prot)

        # Define f(t) = t * 2.0.
        fn_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="double",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
                    )
                ],
                output_slots=[1],
            )
        ).handle

        # 1. CallFunction runs chained prefix_ops (with client handles + mid-batch free) before resolving inputs.
        h_dead = self._put_tensor(sid, torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)).handle
        h_mid = (1 << 63) | 101
        h_arg = (1 << 63) | 102
        call_resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=fn_h,
                input_handles=[h_arg],
                prefix_ops=[
                    worker_pb2.BatchOp(
                        op="aten.add.Tensor",
                        args=[worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(tensor_handle=h_dead)],
                        output_handles=[h_mid],
                    ),
                    worker_pb2.BatchOp(
                        op="aten.add.Tensor",
                        args=[worker_pb2.OpArg(tensor_handle=h_mid), worker_pb2.OpArg(tensor_handle=h_tmp)],
                        free_handles=[h_dead],
                        output_handles=[h_arg],
                    ),
                ],
                free_handles=[h_tmp, h_mid, h_arg],
            )
        )
        self.assertEqual(len(call_resp.outputs), 1)
        h_fn_out = call_resp.outputs[0].handle
        for freed in (h_dead, h_tmp, h_mid, h_arg):
            self.assertNotIn(freed, session.tensor_handles())

        # 2. GetTensor runs prefix_ops before readback and drops free_handles (including readback handle) after.
        h_final = (1 << 63) | 103
        get_resp = self.stub.GetTensor(
            worker_pb2.GetTensorRequest(
                session_id=sid,
                handle=h_final,
                prefix_ops=[
                    worker_pb2.BatchOp(
                        op="aten.add.Scalar",
                        args=[worker_pb2.OpArg(tensor_handle=h_fn_out), worker_pb2.OpArg(float_val=3.0)],
                        output_handles=[h_final],
                    )
                ],
                free_handles=[h_fn_out, h_final],
            )
        )
        got = worker_server.bytes_to_tensor(
            get_resp.data, list(get_resp.tensor.shape), get_resp.tensor.dtype, torch.device("cpu")
        )
        torch.testing.assert_close(got, ((x + 1.0) + 10.0) * 2.0 + 3.0)
        self.assertNotIn(h_fn_out, session.tensor_handles())
        self.assertNotIn(h_final, session.tensor_handles())

        # 3. Prefix op read-only violation aborts without invoking CallFunction or freeing request.free_handles.
        h_keep = self._put_tensor(sid, x).handle
        h_leak = (1 << 63) | 104
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=fn_h,
                    input_handles=[h_x],
                    prefix_ops=[
                        worker_pb2.BatchOp(
                            op="aten.add_.Tensor",
                            args=[worker_pb2.OpArg(tensor_handle=h_ro), worker_pb2.OpArg(tensor_handle=h_x)],
                            output_handles=[h_leak],
                        )
                    ],
                    free_handles=[h_keep],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn("prefix_op[0] (aten.add_.Tensor)", err_ctx.exception.details() or "")
        self.assertIn(h_keep, session.tensor_handles())
        self.assertNotIn(h_leak, session.tensor_handles())
        torch.testing.assert_close(self._get_tensor(sid, h_ro), x)

        # 4. Prefix ops commit before protected free_handles or CallFunction metadata rejections.
        h_get_ok = (1 << 63) | 105
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.GetTensor(
                worker_pb2.GetTensorRequest(
                    session_id=sid,
                    handle=h_x,
                    prefix_ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Scalar",
                            args=[worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(float_val=1.0)],
                            output_handles=[h_get_ok],
                        )
                    ],
                    free_handles=[h_prot],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
        self.assertIn(h_prot, session.tensor_handles())
        torch.testing.assert_close(self._get_tensor(sid, h_get_ok), x + 1.0)

        h_call_ok = (1 << 63) | 106
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=999999,
                    input_handles=[h_x],
                    prefix_ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Scalar",
                            args=[worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(float_val=2.0)],
                            output_handles=[h_call_ok],
                        )
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)
        torch.testing.assert_close(self._get_tensor(sid, h_call_ok), x + 2.0)

        h_arity_ok = (1 << 63) | 107
        with self.assertRaises(grpc.RpcError) as err_ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid,
                    handle=fn_h,
                    input_handles=[h_x, h_x],
                    prefix_ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Scalar",
                            args=[worker_pb2.OpArg(tensor_handle=h_x), worker_pb2.OpArg(float_val=3.0)],
                            output_handles=[h_arity_ok],
                        )
                    ],
                )
            )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
        torch.testing.assert_close(self._get_tensor(sid, h_arity_ok), x + 3.0)

    def test_tensor_stream_pipeline(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

        # Define fn(x, y) = (x + y) * y for pipelined StreamCallFunction.
        fn_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="add_mul",
                num_inputs=2,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add.Tensor",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(value_slot=1),
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mul.Tensor",
                        args=[
                            worker_pb2.OpArg(value_slot=2),
                            worker_pb2.OpArg(value_slot=1),
                        ],
                    ),
                ],
                output_slots=[3],
            )
        ).handle

        a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        w = torch.tensor([[1.0, 0.5], [-1.0, 2.0], [0.5, -0.5]], dtype=torch.float32)
        b = torch.tensor([[0.25, -0.25], [1.0, 2.0]], dtype=torch.float32)

        base = 1 << 63
        h_a, h_w, h_b = base + 1, base + 2, base + 3
        h_mm, h_add, h_vals, h_idx, h_fn_out = base + 4, base + 5, base + 6, base + 7, base + 8

        requests = [
            worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
            worker_pb2.StreamRequest(
                intern_op=worker_pb2.StreamInternOp(op_id=1, op_name="aten.mm.default")
            ),
            worker_pb2.StreamRequest(
                intern_op=worker_pb2.StreamInternOp(op_id=2, op_name="aten.add.Tensor")
            ),
            worker_pb2.StreamRequest(
                intern_op=worker_pb2.StreamInternOp(op_id=3, op_name="aten.add_.Tensor")
            ),
            # Idempotent re-intern with identical name succeeds.
            worker_pb2.StreamRequest(
                intern_op=worker_pb2.StreamInternOp(op_id=1, op_name="aten.mm.default")
            ),
            worker_pb2.StreamRequest(
                put_tensor=worker_pb2.StreamPutTensor(
                    handle=h_a,
                    shape=list(a.shape),
                    dtype="float32",
                    data=worker_server.tensor_to_bytes(a),
                )
            ),
            worker_pb2.StreamRequest(
                put_tensor=worker_pb2.StreamPutTensor(
                    handle=h_w,
                    shape=list(w.shape),
                    dtype="float32",
                    data=worker_server.tensor_to_bytes(w),
                )
            ),
            worker_pb2.StreamRequest(
                put_tensor=worker_pb2.StreamPutTensor(
                    handle=h_b,
                    shape=list(b.shape),
                    dtype="float32",
                    data=worker_server.tensor_to_bytes(b),
                )
            ),
            worker_pb2.StreamRequest(
                run_op=worker_pb2.StreamRunOp(
                    op_id=1,
                    args=[
                        worker_pb2.OpArg(tensor_handle=h_a),
                        worker_pb2.OpArg(tensor_handle=h_w),
                    ],
                    output_handles=[h_mm],
                )
            ),
            worker_pb2.StreamRequest(
                run_ops_batch=worker_pb2.StreamRunOpsBatch(
                    ops=[
                        worker_pb2.StreamRunOp(
                            op_id=2,
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_mm),
                                worker_pb2.OpArg(tensor_handle=h_b),
                            ],
                            free_handles=[h_a],
                            output_handles=[h_add],
                        ),
                        worker_pb2.StreamRunOp(
                            op="aten.max.dim",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_add),
                                worker_pb2.OpArg(int_val=1),
                            ],
                            output_handles=[h_vals, h_idx],
                        ),
                    ],
                    free_handles=[h_mm],
                )
            ),
            # In-place mutation with empty output_handles mutates h_add without leaking handles.
            worker_pb2.StreamRequest(
                run_op=worker_pb2.StreamRunOp(
                    op_id=3,
                    args=[
                        worker_pb2.OpArg(tensor_handle=h_add),
                        worker_pb2.OpArg(tensor_handle=h_b),
                    ],
                )
            ),
            worker_pb2.StreamRequest(
                call_function=worker_pb2.StreamCallFunction(
                    function_handle=fn_h,
                    input_handles=[h_add, h_b],
                    output_handles=[h_fn_out],
                    free_handles=[h_b],
                )
            ),
            worker_pb2.StreamRequest(
                free_handles=worker_pb2.StreamFreeHandles(handles=[h_w])
            ),
            worker_pb2.StreamRequest(
                sync=worker_pb2.StreamSync(request_id=10, wait=True)
            ),
            worker_pb2.StreamRequest(
                get_tensor=worker_pb2.StreamGetTensor(request_id=11, handle=h_fn_out)
            ),
            worker_pb2.StreamRequest(
                get_tensor=worker_pb2.StreamGetTensor(request_id=12, handle=h_vals)
            ),
        ]

        responses = list(self.stub.TensorStream(iter(requests)))
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0].WhichOneof("frame"), "stream_opened")
        self.assertEqual(responses[0].stream_opened.session_id, sid)
        self.assertEqual(responses[0].stream_opened.device, "cpu")

        self.assertEqual(responses[1].WhichOneof("frame"), "sync_reply")
        self.assertEqual(responses[1].sync_reply.request_id, 10)

        self.assertEqual(responses[2].WhichOneof("frame"), "get_tensor_reply")
        self.assertEqual(responses[2].get_tensor_reply.request_id, 11)
        self.assertEqual(responses[2].get_tensor_reply.tensor.handle, h_fn_out)
        got_fn_out = worker_server.bytes_to_tensor(
            responses[2].get_tensor_reply.data,
            list(responses[2].get_tensor_reply.tensor.shape),
            responses[2].get_tensor_reply.tensor.dtype,
            torch.device("cpu"),
        )

        self.assertEqual(responses[3].WhichOneof("frame"), "get_tensor_reply")
        self.assertEqual(responses[3].get_tensor_reply.request_id, 12)
        got_vals = worker_server.bytes_to_tensor(
            responses[3].get_tensor_reply.data,
            list(responses[3].get_tensor_reply.tensor.shape),
            responses[3].get_tensor_reply.tensor.dtype,
            torch.device("cpu"),
        )

        expected_pre_inplace = a @ w + b
        expected_vals, expected_idx = expected_pre_inplace.max(dim=1)
        expected_post_inplace = expected_pre_inplace + b
        expected_fn_out = (expected_post_inplace + b) * b

        torch.testing.assert_close(got_vals, expected_vals)
        torch.testing.assert_close(got_fn_out, expected_fn_out)
        torch.testing.assert_close(self._get_tensor(sid, h_idx), expected_idx)

        # Freed handles are gone and no stray handles were leaked by empty output_handles.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(set(session.tensor_handles()), {h_add, h_vals, h_idx, h_fn_out})

        # StreamCallFunction committed per-function stats.
        stats_resp = self.stub.GetSessionStats(
            worker_pb2.GetSessionStatsRequest(session_id=sid)
        )
        self.assertEqual(len(stats_resp.functions), 1)
        self.assertEqual(stats_resp.functions[0].handle, fn_h)
        self.assertEqual(stats_resp.functions[0].call_count, 1)

    def test_tensor_stream_errors_handles_and_op_ids(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        fn_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="ident",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.clone.default",
                        args=[worker_pb2.OpArg(value_slot=0)],
                    )
                ],
                output_slots=[1],
            )
        ).handle
        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        base = 1 << 63
        h_live = base + 100
        self.assertEqual(
            list(
                self.stub.TensorStream(
                    iter(
                        [
                            worker_pb2.StreamRequest(
                                open_stream=worker_pb2.StreamOpen(session_id=sid)
                            ),
                            worker_pb2.StreamRequest(
                                put_tensor=worker_pb2.StreamPutTensor(
                                    handle=h_live,
                                    shape=[2],
                                    dtype="float32",
                                    data=worker_server.tensor_to_bytes(x),
                                )
                            ),
                        ]
                    )
                )
            )[0].WhichOneof("frame"),
            "stream_opened",
        )

        # 1. Non-OpenStream first frame.
        resps = list(
            self.stub.TensorStream(
                iter([worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=1))])
            )
        )
        self.assertEqual(len(resps), 1)
        self.assertEqual(resps[0].WhichOneof("frame"), "error_reply")
        self.assertEqual(resps[0].error_reply.frame_index, 0)
        self.assertEqual(
            resps[0].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0])
        )

        # 2. Unknown session on OpenStream.
        resps = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(
                            open_stream=worker_pb2.StreamOpen(session_id="missing")
                        )
                    ]
                )
            )
        )
        self.assertEqual(len(resps), 1)
        self.assertEqual(
            resps[0].error_reply.code, int(grpc.StatusCode.NOT_FOUND.value[0])
        )
        self.assertEqual(resps[0].error_reply.frame_index, 0)

        # 3. Error cases after StreamOpened; trailing Sync must never execute.
        cases: list[tuple[str, list[worker_pb2.StreamRequest], grpc.StatusCode, int, int]] = [
            (
                "duplicate open_stream",
                [
                    worker_pb2.StreamRequest(
                        open_stream=worker_pb2.StreamOpen(session_id=sid)
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "zero op_id",
                [
                    worker_pb2.StreamRequest(
                        intern_op=worker_pb2.StreamInternOp(op_id=0, op_name="aten.add.Tensor")
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "rebind op_id to different op",
                [
                    worker_pb2.StreamRequest(
                        intern_op=worker_pb2.StreamInternOp(op_id=7, op_name="aten.add.Tensor")
                    ),
                    worker_pb2.StreamRequest(
                        intern_op=worker_pb2.StreamInternOp(op_id=7, op_name="aten.mul.Tensor")
                    ),
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                2,
                0,
            ),
            (
                "unknown interned op_id",
                [
                    worker_pb2.StreamRequest(
                        run_op=worker_pb2.StreamRunOp(
                            op_id=99,
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_live),
                                worker_pb2.OpArg(tensor_handle=h_live),
                            ],
                            output_handles=[base + 200],
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "put_tensor handle below 2^63",
                [
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=42,
                            shape=[2],
                            dtype="float32",
                            data=worker_server.tensor_to_bytes(x),
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "put_tensor colliding live handle",
                [
                    worker_pb2.StreamRequest(
                        put_tensor=worker_pb2.StreamPutTensor(
                            handle=h_live,
                            shape=[2],
                            dtype="float32",
                            data=worker_server.tensor_to_bytes(x),
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "run_op output handle below 2^63",
                [
                    worker_pb2.StreamRequest(
                        run_op=worker_pb2.StreamRunOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_live),
                                worker_pb2.OpArg(tensor_handle=h_live),
                            ],
                            output_handles=[123],
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "run_op output arity mismatch",
                [
                    worker_pb2.StreamRequest(
                        run_op=worker_pb2.StreamRunOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_live),
                                worker_pb2.OpArg(tensor_handle=h_live),
                            ],
                            output_handles=[base + 201, base + 202],
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "call_function handle below 2^63",
                [
                    worker_pb2.StreamRequest(
                        call_function=worker_pb2.StreamCallFunction(
                            function_handle=fn_h,
                            input_handles=[h_live],
                            output_handles=[5],
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "call_function output arity mismatch",
                [
                    worker_pb2.StreamRequest(
                        call_function=worker_pb2.StreamCallFunction(
                            function_handle=fn_h,
                            input_handles=[h_live],
                            output_handles=[],
                        )
                    )
                ],
                grpc.StatusCode.INVALID_ARGUMENT,
                1,
                0,
            ),
            (
                "get_tensor missing handle echoes request_id",
                [
                    worker_pb2.StreamRequest(
                        get_tensor=worker_pb2.StreamGetTensor(
                            request_id=77, handle=base + 9999
                        )
                    )
                ],
                grpc.StatusCode.NOT_FOUND,
                1,
                77,
            ),
        ]

        for name, body, want_code, want_frame_idx, want_req_id in cases:
            with self.subTest(name=name):
                stream_reqs = [
                    worker_pb2.StreamRequest(
                        open_stream=worker_pb2.StreamOpen(session_id=sid)
                    ),
                    *body,
                    worker_pb2.StreamRequest(
                        sync=worker_pb2.StreamSync(request_id=999)
                    ),
                ]
                resps = list(self.stub.TensorStream(iter(stream_reqs)))
                self.assertEqual(len(resps), 2)
                self.assertEqual(resps[0].WhichOneof("frame"), "stream_opened")
                self.assertEqual(resps[1].WhichOneof("frame"), "error_reply")
                self.assertEqual(resps[1].error_reply.code, int(want_code.value[0]))
                self.assertEqual(resps[1].error_reply.frame_index, want_frame_idx)
                self.assertEqual(resps[1].error_reply.request_id, want_req_id)

    def test_tensor_stream_read_only_mutation_rejected(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        with session.lock:
            h_ro = session.store_tensor(x.clone(), read_only=True).handle
        h_x = self._put_tensor(sid, x).handle

        base = 1 << 63
        h_view = base + 300
        h_mut = base + 301
        resps = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(
                            open_stream=worker_pb2.StreamOpen(session_id=sid)
                        ),
                        worker_pb2.StreamRequest(
                            run_op=worker_pb2.StreamRunOp(
                                op="aten.view.default",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_ro),
                                    worker_pb2.OpArg(
                                        sequence_val=worker_pb2.OpArgList(
                                            items=[worker_pb2.OpArg(int_val=4)]
                                        )
                                    ),
                                ],
                                output_handles=[h_view],
                            )
                        ),
                        worker_pb2.StreamRequest(
                            run_op=worker_pb2.StreamRunOp(
                                op="aten.add_.Tensor",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_view),
                                    worker_pb2.OpArg(tensor_handle=h_x),
                                ],
                                output_handles=[h_mut],
                            )
                        ),
                        worker_pb2.StreamRequest(
                            sync=worker_pb2.StreamSync(request_id=55)
                        ),
                    ]
                )
            )
        )
        self.assertEqual(len(resps), 2)
        self.assertEqual(resps[0].WhichOneof("frame"), "stream_opened")
        self.assertEqual(resps[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            resps[1].error_reply.code,
            int(grpc.StatusCode.FAILED_PRECONDITION.value[0]),
        )
        self.assertEqual(resps[1].error_reply.frame_index, 2)
        torch.testing.assert_close(self._get_tensor(sid, h_ro), x)
        self.assertNotIn(h_mut, session.tensor_handles())

        # Empty output_handles in-place mutation on read-only view is also rejected.
        resps2 = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(
                            open_stream=worker_pb2.StreamOpen(session_id=sid)
                        ),
                        worker_pb2.StreamRequest(
                            run_op=worker_pb2.StreamRunOp(
                                op="aten.add_.Tensor",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_view),
                                    worker_pb2.OpArg(tensor_handle=h_x),
                                ],
                            )
                        ),
                    ]
                )
            )
        )
        self.assertEqual(len(resps2), 2)
        self.assertEqual(
            resps2[1].error_reply.code,
            int(grpc.StatusCode.FAILED_PRECONDITION.value[0]),
        )
        torch.testing.assert_close(self._get_tensor(sid, h_ro), x)

    def test_tensor_stream_interned_ops_cap_and_closed_session(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

        # Interned op table enforces _MAX_STREAM_INTERNED_OPS with RESOURCE_EXHAUSTED
        # while still permitting idempotent re-interning of an existing op_id at the cap.
        with mock.patch.object(worker_server, "_MAX_STREAM_INTERNED_OPS", 2):
            resps = list(
                self.stub.TensorStream(
                    iter(
                        [
                            worker_pb2.StreamRequest(
                                open_stream=worker_pb2.StreamOpen(session_id=sid)
                            ),
                            worker_pb2.StreamRequest(
                                intern_op=worker_pb2.StreamInternOp(
                                    op_id=1, op_name="aten.add.Tensor"
                                )
                            ),
                            worker_pb2.StreamRequest(
                                intern_op=worker_pb2.StreamInternOp(
                                    op_id=2, op_name="aten.mul.Tensor"
                                )
                            ),
                            worker_pb2.StreamRequest(
                                intern_op=worker_pb2.StreamInternOp(
                                    op_id=1, op_name="aten.add.Tensor"
                                )
                            ),
                            worker_pb2.StreamRequest(
                                intern_op=worker_pb2.StreamInternOp(
                                    op_id=3, op_name="aten.sub.Tensor"
                                )
                            ),
                        ]
                    )
                )
            )
        self.assertEqual(len(resps), 2)
        self.assertEqual(resps[0].WhichOneof("frame"), "stream_opened")
        self.assertEqual(resps[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            resps[1].error_reply.code,
            int(grpc.StatusCode.RESOURCE_EXHAUSTED.value[0]),
        )
        self.assertEqual(resps[1].error_reply.frame_index, 4)

        # Closing the session mid-stream reports NOT_FOUND even when the next frame
        # carries an unknown op_id (session liveness is checked before op preparation).
        def closed_mid_stream() -> Generator[worker_pb2.StreamRequest]:
            yield worker_pb2.StreamRequest(
                open_stream=worker_pb2.StreamOpen(session_id=sid)
            )
            self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
            yield worker_pb2.StreamRequest(
                run_op=worker_pb2.StreamRunOp(op_id=999, output_handles=[(1 << 63) + 1])
            )

        resps_closed = list(self.stub.TensorStream(closed_mid_stream()))
        self.assertEqual(len(resps_closed), 2)
        self.assertEqual(resps_closed[0].WhichOneof("frame"), "stream_opened")
        self.assertEqual(resps_closed[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(
            resps_closed[1].error_reply.code,
            int(grpc.StatusCode.NOT_FOUND.value[0]),
        )
        self.assertEqual(resps_closed[1].error_reply.frame_index, 1)

    def _define_bound_add(
        self, sid: str, bound_handle: int, *, name: str = "bound_add"
    ) -> int:
        return int(
            self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name=name,
                    num_inputs=1,
                    bound_input_handles=[bound_handle],
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[
                                worker_pb2.OpArg(value_slot=0),
                                worker_pb2.OpArg(value_slot=1),
                            ],
                        )
                    ],
                    output_slots=[2],
                )
            ).handle
        )

    def test_define_function_bound_handles_call_stream_and_mutation(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        w = torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]], dtype=torch.float32)
        b = torch.tensor([0.5, -0.5], dtype=torch.float32)
        h_w = int(self._put_tensor(sid, w).handle)
        h_b = int(self._put_tensor(sid, b).handle)

        # Define y = (x @ w) + b with x dynamic (slot 0) and w, b bound (slots 1, 2).
        for do_compile in (False, True):
            fn_resp = self.stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name=f"linear_bound_{do_compile}",
                    num_inputs=1,
                    bound_input_handles=[h_w, h_b],
                    compile=do_compile,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.mm.default",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                        ),
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=2)],
                        ),
                    ],
                    output_slots=[4],
                    slot_meta=[
                        worker_pb2.SlotMeta(shape=[2, 3], dtype="float32"),
                        worker_pb2.SlotMeta(shape=[3, 2], dtype="float32"),
                        worker_pb2.SlotMeta(shape=[2], dtype="float32"),
                        worker_pb2.SlotMeta(shape=[2, 2], dtype="float32"),
                        worker_pb2.SlotMeta(shape=[2, 2], dtype="float32"),
                    ],
                )
            )
            self.assertEqual(fn_resp.num_inputs, 1)
            self.assertEqual(fn_resp.num_outputs, 1)

            for scale in (1.0, 2.5):
                x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.5]], dtype=torch.float32) * scale
                h_x = int(self._put_tensor(sid, x).handle)
                call_resp = self.stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid,
                        handle=fn_resp.handle,
                        input_handles=[h_x],
                        free_handles=[h_x],
                    )
                )
                out_h = int(call_resp.outputs[0].handle)
                torch.testing.assert_close(self._get_tensor(sid, out_h), x @ w + b)
                self.stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid, handles=[out_h])
                )

            x_stream = torch.tensor([[0.5, -1.0, 2.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
            base = (1 << 63) + (100 if do_compile else 1)
            h_in_s, h_out_s = base, base + 1
            replies = list(
                self.stub.TensorStream(
                    iter(
                        [
                            worker_pb2.StreamRequest(
                                open_stream=worker_pb2.StreamOpen(session_id=sid)
                            ),
                            worker_pb2.StreamRequest(
                                put_tensor=worker_pb2.StreamPutTensor(
                                    handle=h_in_s,
                                    shape=list(x_stream.shape),
                                    dtype=worker_server.dtype_to_name(x_stream.dtype),
                                    data=worker_server.tensor_to_bytes(x_stream),
                                )
                            ),
                            worker_pb2.StreamRequest(
                                call_function=worker_pb2.StreamCallFunction(
                                    function_handle=fn_resp.handle,
                                    input_handles=[h_in_s],
                                    output_handles=[h_out_s],
                                    free_handles=[h_in_s],
                                )
                            ),
                            worker_pb2.StreamRequest(
                                get_tensor=worker_pb2.StreamGetTensor(request_id=7, handle=h_out_s)
                            ),
                            worker_pb2.StreamRequest(
                                free_handles=worker_pb2.StreamFreeHandles(handles=[h_out_s])
                            ),
                        ]
                    )
                )
            )
            self.assertEqual(len(replies), 2)
            self.assertEqual(replies[1].WhichOneof("frame"), "get_tensor_reply")
            got_s = worker_server.bytes_to_tensor(
                replies[1].get_tensor_reply.data,
                list(replies[1].get_tensor_reply.tensor.shape),
                replies[1].get_tensor_reply.tensor.dtype,
                torch.device("cpu"),
            )
            torch.testing.assert_close(got_s, x_stream @ w + b)

        # 0 dynamic inputs with an in-place mutated bound buffer (including resize_ refreshing
        # TensorMemoryManager's tracked device_bytes and shape).
        buf = torch.tensor([1.0, 2.0], dtype=torch.float32)
        h_buf = int(self._put_tensor(sid, buf).handle)
        fn_inc = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="inc_bound",
                num_inputs=0,
                bound_input_handles=[h_buf],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add_.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
                    )
                ],
                output_slots=[0],
            )
        )
        self.assertEqual(fn_inc.num_inputs, 0)
        for step in (1, 2):
            out = self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_inc.handle)
            )
            torch.testing.assert_close(self._get_tensor(sid, h_buf), buf + 2.0 * step)
            torch.testing.assert_close(
                self._get_tensor(sid, int(out.outputs[0].handle)), buf + 2.0 * step
            )

        h_resizable = int(
            self.stub.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=sid,
                    op="aten.clone.default",
                    args=[worker_pb2.OpArg(tensor_handle=h_buf)],
                )
            ).result.tensor.handle
        )
        bytes_before = self.servicer.memory.stats().device_bytes
        fn_resize = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="resize_bound",
                num_inputs=0,
                bound_input_handles=[h_resizable],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.resize_.default",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[worker_pb2.OpArg(int_val=8)]
                                )
                            ),
                        ],
                    )
                ],
                output_slots=[0],
            )
        ).handle
        self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_resize))
        self.assertEqual(list(self._get_tensor(sid, h_resizable).shape), [8])
        # Growing float32 [2] -> [8] refreshes device_bytes (+24 bytes) on the fast path.
        self.assertEqual(self.servicer.memory.stats().device_bytes - bytes_before, 24)

    def test_define_function_bound_handles_validation_and_invalidation(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_w = int(self._put_tensor(sid, torch.tensor([2.0, 3.0], dtype=torch.float32)).handle)
        h_x = int(self._put_tensor(sid, torch.tensor([1.0, 4.0], dtype=torch.float32)).handle)

        bad_cases: list[tuple[worker_pb2.DefineFunctionRequest, grpc.StatusCode]] = [
            (
                worker_pb2.DefineFunctionRequest(
                    session_id=sid, num_inputs=1, bound_input_handles=[0], output_slots=[0]
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            ),
            (
                worker_pb2.DefineFunctionRequest(
                    session_id=sid, num_inputs=1, bound_input_handles=[99999], output_slots=[0]
                ),
                grpc.StatusCode.NOT_FOUND,
            ),
            (
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    bound_input_handles=[h_w],
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2)],
                        )
                    ],
                    output_slots=[2],
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            ),
            (
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    num_inputs=1,
                    bound_input_handles=[h_w],
                    output_slots=[1],
                    slot_meta=[worker_pb2.SlotMeta(shape=[2], dtype="float32")],
                ),
                grpc.StatusCode.INVALID_ARGUMENT,
            ),
        ]
        for req, want_code in bad_cases:
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.DefineFunction(req)
            self.assertEqual(err_ctx.exception.code(), want_code)

        # Two functions sharing identical bound_input_handles: freeing fn2 while fn1's cache is
        # empty must not detach fn1's cache (identity equality on BoundHandleCache).
        fn1 = self._define_bound_add(sid, h_w, name="shared_bound_1")
        fn2 = self._define_bound_add(sid, h_w, name="shared_bound_2")
        self.stub.FreeFunctions(worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn2]))

        # Wrong dynamic arity -> INVALID_ARGUMENT.
        with self.assertRaises(grpc.RpcError) as ctx_arity:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=fn1, input_handles=[h_x, h_w]
                )
            )
        self.assertEqual(ctx_arity.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

        # Warm fn1's bound cache, then free h_w; both CallFunction and StreamCallFunction fail NOT_FOUND.
        ok = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn1, input_handles=[h_x])
        )
        torch.testing.assert_close(
            self._get_tensor(sid, int(ok.outputs[0].handle)),
            torch.tensor([3.0, 7.0], dtype=torch.float32),
        )
        self.stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_w]))
        with self.assertRaises(grpc.RpcError) as ctx_freed:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=fn1, input_handles=[h_x])
            )
        self.assertEqual(ctx_freed.exception.code(), grpc.StatusCode.NOT_FOUND)

        err_stream = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                        worker_pb2.StreamRequest(
                            call_function=worker_pb2.StreamCallFunction(
                                function_handle=fn1,
                                input_handles=[h_x],
                                output_handles=[(1 << 63) + 50],
                            )
                        ),
                    ]
                )
            )
        )
        self.assertEqual(err_stream[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(err_stream[1].error_reply.code, grpc.StatusCode.NOT_FOUND.value[0])

        # StreamFreeHandles invalidates bound cache before a subsequent StreamCallFunction.
        h_w2 = int(self._put_tensor(sid, torch.tensor([5.0, 6.0], dtype=torch.float32)).handle)
        fn_h2 = self._define_bound_add(sid, h_w2, name="stream_free_bound")
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h2, input_handles=[h_x])
        )
        stream_free_err = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                        worker_pb2.StreamRequest(
                            free_handles=worker_pb2.StreamFreeHandles(handles=[h_w2])
                        ),
                        worker_pb2.StreamRequest(
                            call_function=worker_pb2.StreamCallFunction(
                                function_handle=fn_h2,
                                input_handles=[h_x],
                                output_handles=[(1 << 63) + 51],
                            )
                        ),
                    ]
                )
            )
        )
        self.assertEqual(stream_free_err[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(stream_free_err[1].error_reply.code, grpc.StatusCode.NOT_FOUND.value[0])

        # Mutating a read-only bound handle fails with FAILED_PRECONDITION.
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        with session.lock:
            h_ro = int(
                session.store_tensor(
                    torch.tensor([1.0, 2.0], dtype=torch.float32), read_only=True
                ).handle
            )
        fn_ro = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                num_inputs=0,
                bound_input_handles=[h_ro],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add_.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
                    )
                ],
                output_slots=[0],
            )
        ).handle
        with self.assertRaises(grpc.RpcError) as ctx_ro:
            self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_ro))
        self.assertEqual(ctx_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

    def test_define_function_bound_handles_spill_swap_and_cudagraphs(self) -> None:
        # 1. Explicit spill_session invalidates bound cache; next CallFunction faults cleanly.
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        w = torch.linspace(1.0, 8.0, 8, dtype=torch.float32)
        x = torch.ones(8, dtype=torch.float32)
        h_w = int(self._put_tensor(sid, w).handle)
        h_x = int(self._put_tensor(sid, x).handle)
        fn_h = self._define_bound_add(sid, h_w, name="spill_bound")
        first = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        torch.testing.assert_close(self._get_tensor(sid, int(first.outputs[0].handle)), x + w)
        self.assertGreaterEqual(self.servicer.spill_session(sid, to_disk=True), 1)
        self.assertEqual(self.servicer.memory.handle_tier(sid, h_w), worker_memory.Tier.DISK)
        second = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        torch.testing.assert_close(self._get_tensor(sid, int(second.outputs[0].handle)), x + w)

        # 2. spill_session marking a session spilled invalidates its BoundHandleCache even when
        # a shared weight stays resident because another session holds it.
        sid_a = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        sid_b = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        blob_path = os.path.join(self.package_dir, "shared_w.bin")
        raw_w = worker_server.tensor_to_bytes(w)
        with open(blob_path, "wb") as f:
            f.write(raw_w)
        shared_src = worker_memory.WeightSource(
            blob_sha256="sha256-shared-w",
            blob_path=blob_path,
            tensor_name="w",
            data_offset=0,
            nbytes=len(raw_w),
            shape=tuple(w.shape),
            dtype=w.dtype,
        )
        h_sa, h_sb = 101, 102
        self.servicer.memory.store_shared_weight(sid_a, h_sa, shared_src, torch.device("cpu"))
        self.servicer.memory.store_shared_weight(sid_b, h_sb, shared_src, torch.device("cpu"))
        h_xa = int(self._put_tensor(sid_a, x).handle)
        fn_sa = self._define_bound_add(sid_a, h_sa, name="shared_spill_bound")
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid_a, handle=fn_sa, input_handles=[h_xa])
        )
        bound_cache_a = self.servicer._sessions[sid_a].functions[fn_sa].bound_cache  # pyright: ignore[reportPrivateUsage]
        self.assertIsNotNone(bound_cache_a)
        assert bound_cache_a is not None
        self.assertIsNotNone(bound_cache_a.entries)
        self.servicer.spill_session(sid_a)
        self.assertIsNone(bound_cache_a.entries)

        # 3. Tight device_budget_bytes exercises CallPrefetcher pinning, faulting, and remat.
        big = torch.linspace(-1.0, 2.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
        nbytes = big.numel() * big.element_size()
        swap_server, swap_servicer = worker_server.create_server(
            device="cpu",
            keep_alive_s=0,
            swap_config=worker_memory.SwapConfig(
                device_budget_bytes=2 * nbytes,
                host_swap_bandwidth_bps=1e6,
                max_remat_depth=4,
            ),
        )
        port = swap_server.add_insecure_port("127.0.0.1:0")
        swap_server.start()
        swap_chan = grpc.insecure_channel(f"127.0.0.1:{port}")
        swap_stub = worker_pb2_grpc.TensorWorkerStub(swap_chan)
        try:
            s_sid = swap_stub.CreateSession(
                worker_pb2.CreateSessionRequest(device="cpu")
            ).session_id

            def _swap_put(t: torch.Tensor) -> int:
                return int(
                    swap_stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=s_sid,
                            shape=list(t.shape),
                            dtype=worker_server.dtype_to_name(t.dtype),
                            data=worker_server.tensor_to_bytes(t),
                        )
                    ).tensor.handle
                )

            h_bw = _swap_put(big)
            h_bx = _swap_put(big + 1.0)
            _swap_put(torch.ones_like(big))
            self.assertEqual(swap_servicer.memory.handle_tier(s_sid, h_bw), worker_memory.Tier.HOST)
            s_fn_h = swap_stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=s_sid,
                    num_inputs=1,
                    bound_input_handles=[h_bw],
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.add.Tensor",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                        )
                    ],
                    output_slots=[2],
                )
            ).handle
            h_out = int(
                swap_stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=s_sid, handle=s_fn_h, input_handles=[h_bx]
                    )
                ).outputs[0].handle
            )
            _swap_put(torch.ones_like(big))
            _swap_put(torch.ones_like(big))
            got_resp = swap_stub.GetTensor(
                worker_pb2.GetTensorRequest(session_id=s_sid, handle=h_out)
            )
            got_out = worker_server.bytes_to_tensor(
                got_resp.data, list(got_resp.tensor.shape), got_resp.tensor.dtype, torch.device("cpu")
            )
            torch.testing.assert_close(got_out, big + (big + 1.0))
        finally:
            swap_chan.close()
            swap_server.stop(grace=1)
            swap_servicer.close()

        # 4. CUDA-graph static-address marking classifies bound inputs static immediately.
        fn_cg = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="cg_bound",
                num_inputs=1,
                bound_input_handles=[10],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add.Tensor",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                    )
                ],
                output_slots=[2],
            ),
            torch.device("cpu"),
        )
        dyn = torch.ones((4,), dtype=torch.float32)
        bound = torch.full((4,), 2.0, dtype=torch.float32)
        inputs = [
            worker_memory.ResidentTensor(dyn, read_only=False),
            worker_memory.ResidentTensor(bound, read_only=False),
        ]
        self.assertTrue(
            fn_cg._has_unclassified_cudagraph_inputs(inputs)  # pyright: ignore[reportPrivateUsage]
        )
        fn_cg._mark_cudagraph_static_inputs(inputs)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(getattr(dyn, "_dynamo_static_input_type", None))
        self.assertIsNotNone(getattr(bound, "_dynamo_static_input_type", None))

        fn_bound_only = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="cg_bound_only",
                num_inputs=0,
                bound_input_handles=[10],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.relu.default",
                        args=[worker_pb2.OpArg(value_slot=0)],
                    )
                ],
                output_slots=[1],
            ),
            torch.device("cpu"),
        )
        self.assertFalse(
            fn_bound_only._has_unclassified_cudagraph_inputs(  # pyright: ignore[reportPrivateUsage]
                [worker_memory.ResidentTensor(torch.full((4,), 3.0), read_only=False)]
            )
        )

    def _define_packed_qkv_mm(
        self,
        sid: str,
        bound_handles: Sequence[int],
        *,
        name: str = "packed_qkv_mm",
        compile_fn: bool = True,
    ) -> int:
        # Slot 0: dynamic x; slots 1..3: bound W_q, W_k, W_v.
        # Slot 4: cat([W_q, W_k, W_v], 0); slot 5: t(slot 4); slot 6: mm(x, slot 5).
        resp = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name=name,
                num_inputs=1,
                bound_input_handles=list(bound_handles),
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.cat.default",
                        args=[
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[
                                        worker_pb2.OpArg(value_slot=1),
                                        worker_pb2.OpArg(value_slot=2),
                                        worker_pb2.OpArg(value_slot=3),
                                    ]
                                )
                            ),
                            worker_pb2.OpArg(int_val=0),
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.t.default",
                        args=[worker_pb2.OpArg(value_slot=4)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mm.default",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=5)],
                    ),
                ],
                output_slots=[6],
                compile=compile_fn,
            )
        )
        return int(resp.handle)

    def test_constant_fold_bound_cat_and_transpose_reuses_folded_and_compiled_graph(self) -> None:
        sid1 = self.stub.CreateSession(
            worker_pb2.CreateSessionRequest(device="cpu")
        ).session_id
        sid2 = self.stub.CreateSession(
            worker_pb2.CreateSessionRequest(device="cpu")
        ).session_id
        w_q = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        w_k = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
        w_v = torch.tensor([[-1.0, 0.5], [2.0, -3.0]], dtype=torch.float32)
        h_q = self._put_tensor(sid1, w_q).handle
        h_k = self._put_tensor(sid1, w_k).handle
        h_v = self._put_tensor(sid1, w_v).handle

        fn_h1 = self._define_packed_qkv_mm(sid1, [h_q, h_k, h_v], name="qkv_s1", compile_fn=True)
        fn1 = self.servicer._sessions[sid1].functions[fn_h1]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn1, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        plan = fn1.fold_plan
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual([op.op_name for op in plan.fold_fn.ops], ["aten.cat.default", "aten.t.default"])
        self.assertEqual([op.op_name for op in plan.residual_fn.ops], ["aten.mm.default"])
        self.assertEqual(plan.kept_bound_slots, ())
        self.assertEqual(plan.residual_fn.num_inputs, 1)
        self.assertEqual(plan.residual_fn.total_inputs, 2)

        x1 = torch.tensor([[1.0, -1.0], [0.5, 2.0]], dtype=torch.float32)
        x2 = torch.tensor([[2.0, 3.0], [-1.5, 0.25]], dtype=torch.float32)
        h_x1 = self._put_tensor(sid1, x1).handle
        h_x2 = self._put_tensor(sid1, x2).handle

        out1_resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid1, handle=fn_h1, input_handles=[h_x1])
        )
        self.assertIsNotNone(plan.cached_folded)
        assert plan.cached_folded is not None
        self.assertEqual(len(plan.cached_folded), 1)
        self.assertTrue(plan.cached_folded[0].read_only)
        folded_first = plan.cached_folded[0].tensor

        out2_resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid1, handle=fn_h1, input_handles=[h_x2])
        )
        assert plan.cached_folded is not None
        self.assertIs(plan.cached_folded[0].tensor, folded_first)

        packed_t = torch.cat([w_q, w_k, w_v], dim=0).t()
        torch.testing.assert_close(self._get_tensor(sid1, out1_resp.outputs[0].handle), x1 @ packed_t)
        torch.testing.assert_close(self._get_tensor(sid1, out2_resp.outputs[0].handle), x2 @ packed_t)

        # A second session with different bound handles shares the compiled residual graph cache entry.
        w_q2 = w_q * 2.0
        w_k2 = w_k * 2.0
        w_v2 = w_v * 2.0
        h_q2 = self._put_tensor(sid2, w_q2).handle
        h_k2 = self._put_tensor(sid2, w_k2).handle
        h_v2 = self._put_tensor(sid2, w_v2).handle
        fn_h2 = self._define_packed_qkv_mm(sid2, [h_q2, h_k2, h_v2], name="qkv_s2", compile_fn=True)
        fn2 = self.servicer._sessions[sid2].functions[fn_h2]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn2, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert fn2.fold_plan is not None
        self.assertIs(
            plan.residual_fn._compiled_entry,  # pyright: ignore[reportPrivateUsage]
            fn2.fold_plan.residual_fn._compiled_entry,  # pyright: ignore[reportPrivateUsage]
        )
        h_x2_s2 = self._put_tensor(sid2, x1).handle
        out_s2 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid2, handle=fn_h2, input_handles=[h_x2_s2])
        )
        torch.testing.assert_close(
            self._get_tensor(sid2, out_s2.outputs[0].handle),
            x1 @ torch.cat([w_q2, w_k2, w_v2], dim=0).t(),
        )

    def test_constant_fold_bound_addmm_folds_1d_bias_cat_and_2d_weight_cat(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        w_q = torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]], dtype=torch.float32)
        w_k = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
        b_q = torch.tensor([0.25, -0.5, 1.5], dtype=torch.float32)
        b_k = torch.tensor([-2.0, 0.75], dtype=torch.float32)
        bound = [self._put_tensor(sid, t).handle for t in (w_q, w_k, b_q, b_k)]

        def slot(i: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=i)

        def seq(items: Sequence[worker_pb2.OpArg]) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=list(items)))

        resp = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid, name="packed_qk_addmm", num_inputs=1, bound_input_handles=bound,
                ops=[
                    worker_pb2.FunctionOp(op="aten.cat.default", args=[seq([slot(1), slot(2)]), worker_pb2.OpArg(int_val=0)]),  # 5
                    worker_pb2.FunctionOp(op="aten.t.default", args=[slot(5)]),  # 6
                    worker_pb2.FunctionOp(op="aten.cat.default", args=[seq([slot(3), slot(4)]), worker_pb2.OpArg(int_val=0)]),  # 7
                    worker_pb2.FunctionOp(op="aten.addmm.default", args=[slot(7), slot(0), slot(6)]),  # 8
                    worker_pb2.FunctionOp(
                        op="aten.split_with_sizes.default", unpack_outputs=2,
                        args=[slot(8), seq([worker_pb2.OpArg(int_val=3), worker_pb2.OpArg(int_val=2)]), worker_pb2.OpArg(int_val=1)],
                    ),  # 9, 10
                ],
                output_slots=[9, 10], compile=True,
            )
        )
        fn = self.servicer._sessions[sid].functions[resp.handle]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        plan = fn.fold_plan
        assert plan is not None
        self.assertEqual([op.op_name for op in plan.fold_fn.ops], ["aten.cat.default", "aten.t.default", "aten.cat.default"])
        self.assertEqual([op.op_name for op in plan.residual_fn.ops], ["aten.addmm.default", "aten.split_with_sizes.default"])
        self.assertEqual(plan.kept_bound_slots, ())
        x1 = torch.tensor([[1.0, -1.0], [0.5, 2.0]], dtype=torch.float32)
        x2 = torch.tensor([[-0.5, 1.5], [2.0, -1.0]], dtype=torch.float32)
        out1 = self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=resp.handle, input_handles=[self._put_tensor(sid, x1).handle]))
        assert plan.cached_folded is not None
        self.assertEqual(len(plan.cached_folded), 2)
        folded_first = tuple(e.tensor for e in plan.cached_folded)
        out2 = self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=resp.handle, input_handles=[self._put_tensor(sid, x2).handle]))
        assert plan.cached_folded is not None
        for cur, prev in zip(plan.cached_folded, folded_first, strict=True):
            self.assertIs(cur.tensor, prev)
        for out, x in ((out1, x1), (out2, x2)):
            torch.testing.assert_close(self._get_tensor(sid, out.outputs[0].handle), torch.addmm(b_q, x, w_q.t()))
            torch.testing.assert_close(self._get_tensor(sid, out.outputs[1].handle), torch.addmm(b_k, x, w_k.t()))

    def test_constant_fold_invalidates_on_out_of_band_weight_mutation_and_spill(self) -> None:
        sid = self.stub.CreateSession(
            worker_pb2.CreateSessionRequest(device="cpu")
        ).session_id
        w_q = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        w_k = torch.tensor([[2.0, 1.0], [-1.0, 3.0]], dtype=torch.float32)
        w_v = torch.tensor([[0.5, -0.5], [1.5, 2.5]], dtype=torch.float32)
        h_q = self._put_tensor(sid, w_q).handle
        h_k = self._put_tensor(sid, w_k).handle
        h_v = self._put_tensor(sid, w_v).handle
        fn_h = self._define_packed_qkv_mm(sid, [h_q, h_k, h_v], name="qkv_mutate", compile_fn=True)
        fn = self.servicer._sessions[sid].functions[fn_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert fn.fold_plan is not None

        x = torch.tensor([[3.0, -2.0]], dtype=torch.float32)
        h_x = self._put_tensor(sid, x).handle
        out_before = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        torch.testing.assert_close(
            self._get_tensor(sid, out_before.outputs[0].handle),
            x @ torch.cat([w_q, w_k, w_v], dim=0).t(),
        )
        assert fn.fold_plan.cached_folded is not None
        folded_before = fn.fold_plan.cached_folded[0].tensor

        # Simulate an optimizer step mutating W_q in place out of band.
        delta = torch.tensor([[10.0, -4.0], [2.0, 5.0]], dtype=torch.float32)
        h_delta = self._put_tensor(sid, delta).handle
        self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.add_.Tensor",
                args=[worker_pb2.OpArg(tensor_handle=h_q), worker_pb2.OpArg(tensor_handle=h_delta)],
            )
        )
        out_after = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        assert fn.fold_plan.cached_folded is not None
        self.assertIsNot(fn.fold_plan.cached_folded[0].tensor, folded_before)
        torch.testing.assert_close(
            self._get_tensor(sid, out_after.outputs[0].handle),
            x @ torch.cat([w_q + delta, w_k, w_v], dim=0).t(),
        )

        # Simulate a compiled optimizer step (DefineFunction compile=True) mutating W_q in place.
        opt_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="compiled_opt_step",
                num_inputs=2,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add_.Tensor",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                    )
                ],
                output_slots=[2],
                compile=True,
            )
        ).handle
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=opt_h, input_handles=[h_q, h_delta])
        )
        self.assertIsNone(fn.fold_plan.cached_folded)
        out_after_compiled = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        torch.testing.assert_close(
            self._get_tensor(sid, out_after_compiled.outputs[0].handle),
            x @ torch.cat([w_q + 2.0 * delta, w_k, w_v], dim=0).t(),
        )

        # Direct memory-manager spill (used by _reap_idle) drops cached folded tensor refs too.
        assert fn.fold_plan.cached_folded is not None
        folded_ref = weakref.ref(fn.fold_plan.cached_folded[0].tensor)
        self.servicer.memory.spill_session(sid)
        self.assertIsNone(fn.fold_plan.cached_folded)
        gc.collect()
        self.assertIsNone(folded_ref())
        out_post_spill = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
        )
        self.assertIsNotNone(fn.fold_plan.cached_folded)
        torch.testing.assert_close(
            self._get_tensor(sid, out_post_spill.outputs[0].handle),
            x @ torch.cat([w_q + 2.0 * delta, w_k, w_v], dim=0).t(),
        )

    def test_constant_fold_freed_source_handle_not_found_and_close_releases_tensors(self) -> None:
        sid = self.stub.CreateSession(
            worker_pb2.CreateSessionRequest(device="cpu")
        ).session_id
        w = torch.ones((2, 2), dtype=torch.float32)
        h_q = self._put_tensor(sid, w).handle
        h_k = self._put_tensor(sid, w * 2.0).handle
        h_v = self._put_tensor(sid, w * 3.0).handle
        h_x = self._put_tensor(sid, torch.ones((1, 2), dtype=torch.float32)).handle

        fn_close_h = self._define_packed_qkv_mm(sid, [h_q, h_k, h_v], name="qkv_close", compile_fn=False)
        fn_close = self.servicer._sessions[sid].functions[fn_close_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn_close, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_close_h, input_handles=[h_x])
        )
        assert fn_close.fold_plan is not None and fn_close.fold_plan.cached_folded is not None
        folded_ref = weakref.ref(fn_close.fold_plan.cached_folded[0].tensor)
        self.stub.FreeFunctions(
            worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn_close_h])
        )
        del fn_close
        gc.collect()
        self.assertIsNone(folded_ref())

        fn_free_h = self._define_packed_qkv_mm(sid, [h_q, h_k, h_v], name="qkv_free", compile_fn=True)
        self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_free_h, input_handles=[h_x])
        )
        self.stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_q]))
        with self.assertRaises(grpc.RpcError) as ctx:
            self.stub.CallFunction(
                worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_free_h, input_handles=[h_x])
            )
        self.assertEqual(ctx.exception.code(), grpc.StatusCode.NOT_FOUND)

    def test_constant_fold_skips_memory_expanding_ops_and_mutated_bound_handles(self) -> None:
        sid = self.stub.CreateSession(
            worker_pb2.CreateSessionRequest(device="cpu")
        ).session_id
        # 1. Memory-expanding op (aten.expand) over a bound handle must not be folded.
        h_vec = self._put_tensor(sid, torch.tensor([[1.0, 2.0]], dtype=torch.float32)).handle
        h_x = self._put_tensor(sid, torch.tensor([[3.0, 4.0]], dtype=torch.float32)).handle
        expand_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="expand_bound",
                num_inputs=1,
                bound_input_handles=[h_vec],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.expand.default",
                        args=[
                            worker_pb2.OpArg(value_slot=1),
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[worker_pb2.OpArg(int_val=2), worker_pb2.OpArg(int_val=2)]
                                )
                            ),
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mm.default",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2)],
                    ),
                ],
                output_slots=[3],
                compile=False,
            )
        ).handle
        expand_fn = self.servicer._sessions[sid].functions[expand_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(expand_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(expand_fn.fold_plan)
        expand_out = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=expand_h, input_handles=[h_x])
        )
        torch.testing.assert_close(
            self._get_tensor(sid, expand_out.outputs[0].handle),
            torch.tensor([[3.0, 4.0]]) @ torch.tensor([[1.0, 2.0]]).expand(2, 2),
        )

        # 2. Mutated bound handle (KV cache) is not folded, while frozen sibling weights still fold.
        kv = torch.zeros((2, 2), dtype=torch.float32)
        w_frozen = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        h_kv = self._put_tensor(sid, kv).handle
        h_w = self._put_tensor(sid, w_frozen).handle
        step = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float32)
        h_step = self._put_tensor(sid, step).handle
        # Slot 0: dynamic step; slot 1: mutated bound kv; slot 2: frozen bound w_frozen.
        # op 0: add_(kv, step) -> 3; op 1: t(kv) -> 4 (must NOT fold);
        # op 2: t(w_frozen) -> 5 (MUST fold); op 3: mm(slot 4, slot 5) -> 6.
        kv_fn_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="kv_and_frozen_weight",
                num_inputs=1,
                bound_input_handles=[h_kv, h_w],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.add_.Tensor",
                        args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(value_slot=0)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.t.default",
                        args=[worker_pb2.OpArg(value_slot=1)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.t.default",
                        args=[worker_pb2.OpArg(value_slot=2)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mm.default",
                        args=[worker_pb2.OpArg(value_slot=4), worker_pb2.OpArg(value_slot=5)],
                    ),
                ],
                output_slots=[6],
                compile=False,
            )
        ).handle
        kv_fn = self.servicer._sessions[sid].functions[kv_fn_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(kv_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert kv_fn.fold_plan is not None
        self.assertEqual(kv_fn.fold_plan.source_bound_slots, (2,))
        self.assertEqual(kv_fn.fold_plan.kept_bound_slots, (1,))
        self.assertEqual([op.op_name for op in kv_fn.fold_plan.fold_fn.ops], ["aten.t.default"])
        self.assertEqual(
            [op.op_name for op in kv_fn.fold_plan.residual_fn.ops],
            ["aten.add_.Tensor", "aten.t.default", "aten.mm.default"],
        )

        r1 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=kv_fn_h, input_handles=[h_step])
        )
        assert kv_fn.fold_plan.cached_folded is not None
        folded_w = kv_fn.fold_plan.cached_folded[0].tensor
        r2 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=kv_fn_h, input_handles=[h_step])
        )
        # Mutating KV cache across calls must update output without invalidating the frozen weight fold.
        assert kv_fn.fold_plan.cached_folded is not None
        self.assertIs(kv_fn.fold_plan.cached_folded[0].tensor, folded_w)
        torch.testing.assert_close(self._get_tensor(sid, r1.outputs[0].handle), step.t() @ w_frozen.t())
        torch.testing.assert_close(self._get_tensor(sid, r2.outputs[0].handle), (2.0 * step).t() @ w_frozen.t())

        # 3. Sequence-returning aten.split with unpack_outputs=0 must not fold into fold_fn.
        split_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="split_unpacked_zero",
                num_inputs=0,
                bound_input_handles=[h_w],
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.split.Tensor",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(int_val=1), worker_pb2.OpArg(int_val=0)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.cat.default",
                        args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(int_val=0)],
                    ),
                ],
                output_slots=[2],
                compile=False,
            )
        ).handle
        split_fn = self.servicer._sessions[sid].functions[split_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(split_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(split_fn.fold_plan)
        split_out = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=split_h, input_handles=[])
        )
        torch.testing.assert_close(self._get_tensor(sid, split_out.outputs[0].handle), w_frozen)

        # 4. Boundary fan-out exceeding _MAX_FOLD_SOURCE_MULTIPLICITY must not materialize N copies.
        fanout_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="clone_fanout",
                num_inputs=1,
                bound_input_handles=[h_w],
                ops=[
                    worker_pb2.FunctionOp(op="aten.clone.default", args=[worker_pb2.OpArg(value_slot=1)]),
                    worker_pb2.FunctionOp(op="aten.clone.default", args=[worker_pb2.OpArg(value_slot=1)]),
                    worker_pb2.FunctionOp(op="aten.clone.default", args=[worker_pb2.OpArg(value_slot=1)]),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2)]),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[worker_pb2.OpArg(value_slot=5), worker_pb2.OpArg(value_slot=3)]),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[worker_pb2.OpArg(value_slot=6), worker_pb2.OpArg(value_slot=4)]),
                ],
                output_slots=[7],
                compile=False,
            )
        ).handle
        fanout_fn = self.servicer._sessions[sid].functions[fanout_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fanout_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(fanout_fn.fold_plan)

        # 5. Dynamic view-aliased mutation before a hoisted fold op falls back to program order.
        w_alias = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        h_wa = self._put_tensor(sid, w_alias).handle
        h_wa_view = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="aten.view.default",
                args=[
                    worker_pb2.OpArg(tensor_handle=h_wa),
                    worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[worker_pb2.OpArg(int_val=2), worker_pb2.OpArg(int_val=2)])),
                ],
            )
        ).result.tensor.handle
        h_inc = self._put_tensor(sid, torch.ones((2, 2), dtype=torch.float32)).handle
        h_other = self._put_tensor(sid, torch.zeros((2, 2), dtype=torch.float32)).handle
        # Slot 0: dynamic target (mutated in op 0); slot 1: bound inc; slot 2: bound w_alias (folded in op 1).
        hoist_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="hoist_alias_guard",
                num_inputs=1,
                bound_input_handles=[h_inc, h_wa],
                ops=[
                    worker_pb2.FunctionOp(op="aten.add_.Tensor", args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)]),
                    worker_pb2.FunctionOp(op="aten.clone.default", args=[worker_pb2.OpArg(value_slot=2)]),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=4)]),
                ],
                output_slots=[5],
                compile=True,
            )
        ).handle
        hoist_fn = self.servicer._sessions[sid].functions[hoist_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(hoist_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert hoist_fn.fold_plan is not None
        # Non-overlapping dynamic input populates the fold cache.
        out_non_alias = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=hoist_h, input_handles=[h_other])
        )
        torch.testing.assert_close(self._get_tensor(sid, out_non_alias.outputs[0].handle), w_alias + 1.0)
        self.assertIsNotNone(hoist_fn.fold_plan.cached_folded)
        # Passing a view aliasing h_wa must see post-add_ values in clone(w_alias) and clear cache.
        out_aliased = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=hoist_h, input_handles=[h_wa_view])
        )
        self.assertIsNone(hoist_fn.fold_plan.cached_folded)
        torch.testing.assert_close(self._get_tensor(sid, out_aliased.outputs[0].handle), 2.0 * (w_alias + 1.0))

        # 6. Compiled fold-before-mutation with an aliased call must not poison cache for the next call.
        # Slot 0: dynamic target (mutated in op 1); slot 1: bound inc; slot 2: bound w_alias (folded in op 0).
        pre_mut_h = self.stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="fold_before_mut_alias_guard",
                num_inputs=1,
                bound_input_handles=[h_inc, h_wa],
                ops=[
                    worker_pb2.FunctionOp(op="aten.clone.default", args=[worker_pb2.OpArg(value_slot=2)]),
                    worker_pb2.FunctionOp(op="aten.add_.Tensor", args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)]),
                    worker_pb2.FunctionOp(op="aten.add.Tensor", args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=4)]),
                ],
                output_slots=[5],
                compile=True,
            )
        ).handle
        pre_mut_fn = self.servicer._sessions[sid].functions[pre_mut_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(pre_mut_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        assert pre_mut_fn.fold_plan is not None
        # Call 1 aliases h_wa (now w_alias + 1.0): clone sees w_alias + 1, add_ mutates h_wa to w_alias + 2.
        out_pre1 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=pre_mut_h, input_handles=[h_wa_view])
        )
        self.assertIsNone(pre_mut_fn.fold_plan.cached_folded)
        torch.testing.assert_close(self._get_tensor(sid, out_pre1.outputs[0].handle), (w_alias + 1.0) + (w_alias + 2.0))
        # Call 2 uses non-aliased input (h_other == 1.0 -> becomes 2.0): must fold updated h_wa (w_alias + 2.0).
        out_pre2 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=pre_mut_h, input_handles=[h_other])
        )
        self.assertIsNotNone(pre_mut_fn.fold_plan.cached_folded)
        torch.testing.assert_close(self._get_tensor(sid, out_pre2.outputs[0].handle), (w_alias + 2.0) + 2.0)

    def test_define_function_speculative_while_loop_compile_outcome_and_snapshots(self) -> None:
        # Verifies that (1) speculative WhileLoopOps report COMPILED once at least one
        # executed subgraph compiles cleanly even when cond and body stay uninvoked,
        # and (2) deferred CUDA-graph snapshots populate both body and verify_body on Call 1
        # even when Call 1 runs zero steps of one of the two subgraphs.
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp

        def make_spec_req(max_steps: int, compile_mode: str = "") -> worker_pb2.DefineFunctionRequest:
            cond = worker_pb2.FunctionSubgraph(
                num_inputs=7,
                ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=max_steps)])],
                output_slots=[7],
            )
            body = worker_pb2.FunctionSubgraph(
                num_inputs=7,
                ops=[
                    op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                    op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
                    op(op="aten.unsqueeze.default", args=[arg(value_slot=0), arg(int_val=0)]),
                    op(op="aten.unsqueeze.default", args=[arg(value_slot=8), arg(int_val=1)]),
                    op(
                        op="aten.index_copy_.default",
                        args=[arg(value_slot=2), arg(int_val=1), arg(value_slot=9), arg(value_slot=10)],
                    ),
                    op(op="aten.add_.Scalar", args=[arg(value_slot=6), arg(float_val=1.0)]),
                ],
                output_slots=[7, 8, 11, 3],
            )
            verify = worker_pb2.FunctionSubgraph(
                num_inputs=5,  # 0=verify_toks, 1=verify_pos, 2=do_sample, 3=kv, 4=eos
                ops=[
                    op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                    op(op="aten.add_.Scalar", args=[arg(value_slot=3), arg(float_val=1.0)]),
                ],
                output_slots=[5],
            )
            return worker_pb2.DefineFunctionRequest(
                name="spec_while_outcome_test",
                num_inputs=7,
                bound_input_handles=[1],
                ops=[
                    op(
                        unpack_outputs=4,
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond,
                            body=body,
                            carried_slots=[1, 2, 3, 4],
                            invariant_slots=[5, 7, 6],
                            speculation=worker_pb2.WhileLoopSpeculationPlan(
                                verify_body=verify,
                                max_draft_depth=2,
                                initial_draft_depth=2,
                                max_ngram_order=3,
                                step_carried_index=0,
                                token_carried_index=1,
                                output_tokens_carried_index=2,
                                has_done_carried=True,
                                done_carried_index=3,
                                position_offset=0,
                                max_steps=max_steps,
                                max_cache_len=32,
                                pad_token_id=0,
                                has_eos=True,
                                eos_invariant_index=1,
                                has_prompt_slot=True,
                                prompt_outer_slot=0,
                                verify_invariant_indices=[0, 2, 1],
                                output_tokens_inplace=True,
                            ),
                        ),
                    )
                ],
                output_slots=[10],
                compile=True,
                compile_mode=compile_mode,
            )

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        h_eos = int(self._put_tensor(sid, torch.tensor([99], dtype=torch.int64)).handle)
        h_sample = int(self._put_tensor(sid, torch.tensor(False, dtype=torch.bool)).handle)
        h_kv = int(self._put_tensor(sid, torch.zeros((1, 4), dtype=torch.float32)).handle)
        req = make_spec_req(max_steps=4)
        req.ops[0].while_loop.speculation.max_ngram_order = 0
        req.session_id = sid
        req.bound_input_handles[0] = h_eos
        fn_handle = int(self.stub.DefineFunction(req).handle)

        def _status(handle: int) -> worker_pb2.FunctionStatsInfo:
            resp = self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
            return {int(f.handle): f for f in resp.functions}[handle]

        self.assertEqual(
            _status(fn_handle).compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_UNCOMPILED
        )

        h_prompt = int(self._put_tensor(sid, torch.tensor([[50, 51, 52, 53]], dtype=torch.int64)).handle)
        h_step = int(self._put_tensor(sid, torch.tensor(1, dtype=torch.int64)).handle)
        h_tok = int(self._put_tensor(sid, torch.tensor([10], dtype=torch.int64)).handle)
        h_out = int(self._put_tensor(sid, torch.zeros((1, 4), dtype=torch.int64)).handle)
        h_done = int(self._put_tensor(sid, torch.tensor([False], dtype=torch.bool)).handle)
        resp = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=fn_handle,
                input_handles=[h_prompt, h_step, h_tok, h_out, h_done, h_sample, h_kv],
            )
        )
        self.assertEqual(resp.speculation.base_step_count, 0)
        self.assertGreater(resp.speculation.verify_step_count, 0)
        self.assertEqual(sum(resp.speculation.drafted_by_position), 0)
        self.assertEqual(resp.speculation.active_drafter, worker_pb2.SPECULATION_DRAFTER_NGRAM)
        st = _status(fn_handle)
        self.assertEqual(st.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED)
        self.assertEqual(st.compile_backend, "inductor")

        # Per-call speculation_drafter override: MARKOV learns on Call 2, drafts via
        # StreamCallFunction on Call 3, NGRAM override bypasses Markov on Call 4, and
        # unknown enum values fail with INVALID_ARGUMENT.
        h_out2 = int(self._put_tensor(sid, torch.zeros((1, 4), dtype=torch.int64)).handle)
        resp_m1 = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=fn_handle,
                input_handles=[h_prompt, h_step, h_tok, h_out2, h_done, h_sample, h_kv],
                speculation_drafter=worker_pb2.SPECULATION_DRAFTER_MARKOV,
            )
        )
        self.assertEqual(resp_m1.speculation.active_drafter, worker_pb2.SPECULATION_DRAFTER_MARKOV)
        rpc_fn = self.servicer._sessions[sid].functions[fn_handle]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(rpc_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        rpc_wl = rpc_fn.ops[0].while_loop
        assert rpc_wl is not None and rpc_wl.speculation is not None and rpc_wl.speculation.markov is not None
        self.assertEqual(rpc_wl.speculation.markov.max_order, speculative_loop.DEFAULT_MARKOV_MAX_ORDER)

        h_out3 = int(self._put_tensor(sid, torch.zeros((1, 4), dtype=torch.int64)).handle)
        stream_replies = list(
            self.stub.TensorStream(
                iter(
                    [
                        worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                        worker_pb2.StreamRequest(
                            call_function=worker_pb2.StreamCallFunction(
                                function_handle=fn_handle,
                                input_handles=[
                                    h_prompt,
                                    h_step,
                                    h_tok,
                                    h_out3,
                                    h_done,
                                    h_sample,
                                    h_kv,
                                ],
                                output_handles=[(1 << 63) | 91],
                                speculation_drafter=worker_pb2.SPECULATION_DRAFTER_MARKOV,
                            )
                        ),
                        worker_pb2.StreamRequest(sync=worker_pb2.StreamSync(request_id=1)),
                    ]
                )
            )
        )
        spec_updates = stream_replies[1].sync_reply.speculation_updates
        self.assertEqual(len(spec_updates), 1)
        self.assertEqual(
            spec_updates[0].stats.active_drafter, worker_pb2.SPECULATION_DRAFTER_MARKOV
        )
        self.assertEqual(spec_updates[0].stats.base_step_count, 0)
        self.assertGreater(sum(spec_updates[0].stats.drafted_by_position), 0)
        self.assertGreater(sum(spec_updates[0].stats.accepted_by_position), 0)

        h_out4 = int(self._put_tensor(sid, torch.zeros((1, 4), dtype=torch.int64)).handle)
        resp_ng = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(
                session_id=sid,
                handle=fn_handle,
                input_handles=[h_prompt, h_step, h_tok, h_out4, h_done, h_sample, h_kv],
                speculation_drafter=worker_pb2.SPECULATION_DRAFTER_NGRAM,
            )
        )
        self.assertEqual(resp_ng.speculation.active_drafter, worker_pb2.SPECULATION_DRAFTER_NGRAM)
        self.assertEqual(sum(resp_ng.speculation.drafted_by_position), 0)
        self.assertEqual(resp_ng.speculation.base_step_count, 0)
        self.assertGreater(resp_ng.speculation.verify_step_count, 0)

        bad_req = worker_pb2.CallFunctionRequest(
            session_id=sid,
            handle=fn_handle,
            input_handles=[h_prompt, h_step, h_tok, h_out4, h_done, h_sample, h_kv],
        )
        bad_req.MergeFromString(b"\x38\x63")  # field 7 (speculation_drafter) = 99
        with self.assertRaises(grpc.RpcError) as bad_ctx:
            self.stub.CallFunction(bad_req)
        self.assertEqual(bad_ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

        # Under reduce-overhead, Call 1 taking 100% verify steps (0 base steps) must still
        # commit wl.body._prev_cudagraph_inputs so Call 2 with depth=0 compiles body immediately.
        req_cg = make_spec_req(max_steps=4, compile_mode="reduce-overhead")
        with mock.patch.object(worker_server, "_uses_inductor_cudagraphs", return_value=True):
            fn_cg = worker_server.compile_function(req_cg, torch.device("cpu"))
            wl = fn_cg.ops[0].while_loop
            assert wl is not None and wl.speculation is not None
            verify_fn = wl.speculation.verify_body
            assert isinstance(verify_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            do_sample_rt = worker_memory.ResidentTensor(
                tensor=torch.tensor(False, dtype=torch.bool), read_only=False
            )
            kv_rt = worker_memory.ResidentTensor(
                tensor=torch.zeros((1, 4), dtype=torch.float32), read_only=False
            )
            eos_rt = worker_memory.ResidentTensor(
                tensor=torch.tensor([99], dtype=torch.int64), read_only=True
            )
            with mock.patch("torch.compiler.cudagraph_mark_step_begin"):
                inputs_c1 = [
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([[1, 2, 3, 4]], dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor(1, dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([1], dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.zeros((1, 4), dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([False], dtype=torch.bool), read_only=False
                    ),
                    do_sample_rt,
                    kv_rt,
                    eos_rt,
                ]
                stats_c1: list[worker_pb2.SpeculationRunStats] = []
                fn_cg.execute_with_compile_info(
                    inputs_c1, speculation_depth=2, speculation_stats=stats_c1
                )
                self.assertEqual(stats_c1[0].base_step_count, 0)
                self.assertGreater(stats_c1[0].verify_step_count, 0)
                self.assertIsNotNone(wl.body._prev_cudagraph_inputs)  # pyright: ignore[reportPrivateUsage]
                self.assertIsNotNone(verify_fn._prev_cudagraph_inputs)  # pyright: ignore[reportPrivateUsage]

                inputs_c2 = [
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([[50, 51, 52, 53]], dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor(1, dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([10], dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.zeros((1, 4), dtype=torch.int64), read_only=False
                    ),
                    worker_memory.ResidentTensor(
                        tensor=torch.tensor([False], dtype=torch.bool), read_only=False
                    ),
                    do_sample_rt,
                    kv_rt,
                    eos_rt,
                ]
                _, cold_c2 = fn_cg.execute_with_compile_info(inputs_c2, speculation_depth=0)
                self.assertTrue(cold_c2)
                self.assertEqual(
                    wl.body.compile_outcome.status, worker_stats.CompileStatus.COMPILED
                )
                self.assertEqual(fn_cg.compile_outcome.status, worker_stats.CompileStatus.COMPILED)

    def test_constant_fold_outer_bound_cat_feeding_while_loop_invariants(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        w1 = torch.tensor([[1.0, -0.5, 0.25, 0.75], [-0.25, 0.5, 1.0, -0.5], [0.5, 0.25, -0.75, 1.0]])
        w2 = torch.tensor([[0.25, -1.0, 0.5, 0.25], [-0.5, 0.75, 0.25, -0.25]])
        h_w1, h_w2 = self._put_tensor(sid, w1).handle, self._put_tensor(sid, w2).handle

        def slot(s: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=s)

        def iv(v: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(int_val=v)

        def op(name: str, *args: worker_pb2.OpArg, unpack: int = 0) -> worker_pb2.FunctionOp:
            return worker_pb2.FunctionOp(op=name, args=list(args), unpack_outputs=unpack)

        def seq_arg(*items: worker_pb2.OpArg) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=list(items)))

        # Outer: 0=step, 1=acc (1x4), 2=limit, 3=w1, 4=w2 -> cat+t -> slot 6 -> WhileLoop invariant_slots.
        cond_g = worker_pb2.FunctionSubgraph(num_inputs=4, ops=[op("aten.lt.Tensor", slot(0), slot(2))], output_slots=[4])
        body_g = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[
                op("aten.add.Scalar", slot(0), iv(1)),
                op("aten.mm.default", slot(1), slot(3)),
                op("aten.sum.default", slot(5)),
                op("aten.add.Tensor", slot(1), slot(6)),
            ],
            output_slots=[4, 7],
        )
        fn_h = self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="while_loop_folded_cat", num_inputs=3, bound_input_handles=[h_w1, h_w2],
            ops=[
                op("aten.cat.default", seq_arg(slot(3), slot(4)), iv(0)),
                op("aten.t.default", slot(5)),
                worker_pb2.FunctionOp(
                    while_loop=worker_pb2.WhileLoopOp(cond=cond_g, body=body_g, carried_slots=[0, 1], invariant_slots=[2, 6]),
                    unpack_outputs=2,
                ),
            ],
            output_slots=[7, 8], compile=True,
        )).handle
        fn = self.servicer._sessions[sid].functions[fn_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        plan = fn.fold_plan
        assert plan is not None
        self.assertEqual([o.op_name for o in plan.fold_fn.ops], ["aten.cat.default", "aten.t.default"])
        self.assertTrue(plan.residual_fn.has_while_loop and len(plan.residual_fn.ops) == 1 and plan.kept_bound_slots == ())

        def expected(acc0: torch.Tensor, steps: int, wa: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
            packed_t, acc = torch.cat([wa, wb], dim=0).t(), acc0.clone()
            for _ in range(steps):
                acc = acc + torch.mm(acc, packed_t).sum()
            return acc

        def call_loop(acc: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
            resp = self.stub.CallFunction(worker_pb2.CallFunctionRequest(
                session_id=sid, handle=fn_h, input_handles=[
                    self._put_tensor(sid, torch.tensor(0, dtype=torch.int64)).handle,
                    self._put_tensor(sid, acc).handle,
                    self._put_tensor(sid, torch.tensor(steps, dtype=torch.int64)).handle,
                ],
            ))
            return self._get_tensor(sid, resp.outputs[0].handle), self._get_tensor(sid, resp.outputs[1].handle)

        fold_calls, orig_exec = 0, worker_server.execute_function

        def counting_exec(
            target: worker_server._CompiledFunction,  # pyright: ignore[reportPrivateUsage]
            inputs: Sequence[worker_memory.ResidentTensor],
        ) -> list[worker_memory.ResidentTensor]:
            nonlocal fold_calls
            if target is plan.fold_fn:
                fold_calls += 1
            return orig_exec(target, inputs)

        with mock.patch.object(worker_server, "execute_function", side_effect=counting_exec):
            acc1, acc2 = torch.tensor([[0.5, -0.25, 1.0, 0.25]]), torch.tensor([[-0.5, 0.75, 0.25, -1.0]])
            s1, o1 = call_loop(acc1, 3)
            assert plan.cached_folded is not None
            folded_t1 = plan.cached_folded[0].tensor
            s2, o2 = call_loop(acc2, 2)
            s0, o0 = call_loop(acc2, 0)
            self.assertEqual(fold_calls, 1)
            self.assertIs(plan.cached_folded[0].tensor, folded_t1)
            torch.testing.assert_close(s1, torch.tensor(3, dtype=torch.int64))
            torch.testing.assert_close(o1, expected(acc1, 3, w1, w2))
            torch.testing.assert_close(s2, torch.tensor(2, dtype=torch.int64))
            torch.testing.assert_close(o2, expected(acc2, 2, w1, w2))
            torch.testing.assert_close(s0, torch.tensor(0, dtype=torch.int64))
            torch.testing.assert_close(o0, acc2)

            # Out-of-band bound weight mutation invalidates cache and re-folds once.
            delta = torch.full_like(w1, 0.5)
            self.stub.RunOp(worker_pb2.RunOpRequest(
                session_id=sid, op="aten.add_.Tensor",
                args=[worker_pb2.OpArg(tensor_handle=h_w1), worker_pb2.OpArg(tensor_handle=self._put_tensor(sid, delta).handle)],
            ))
            self.assertIsNone(plan.cached_folded)
            _, o3 = call_loop(acc1, 2)
            self.assertEqual(fold_calls, 2)
            torch.testing.assert_close(o3, expected(acc1, 2, w1 + delta, w2))

        # Soundness: outer bound-weight pack mutated inside WhileLoopOp.body must not fold.
        mut_h = self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="while_loop_mutates_packed_inv", num_inputs=2, bound_input_handles=[h_w1],
            ops=[
                op("aten.clone.default", slot(2)),
                worker_pb2.FunctionOp(while_loop=worker_pb2.WhileLoopOp(
                    cond=worker_pb2.FunctionSubgraph(num_inputs=3, ops=[op("aten.lt.Tensor", slot(0), slot(1))], output_slots=[3]),
                    body=worker_pb2.FunctionSubgraph(
                        num_inputs=3, ops=[op("aten.add.Scalar", slot(0), iv(1)), op("aten.zero_.default", slot(2))], output_slots=[3],
                    ),
                    carried_slots=[0], invariant_slots=[1, 3],
                )),
            ],
            output_slots=[4], compile=True,
        )).handle
        mut_fn = self.servicer._sessions[sid].functions[mut_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(mut_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertIsNone(mut_fn.fold_plan)

    def test_constant_fold_demotes_dead_source_weights_to_host_tier(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        def sl(i: int) -> worker_pb2.OpArg: return worker_pb2.OpArg(value_slot=i)
        def sq(*xs: worker_pb2.OpArg) -> worker_pb2.OpArg: return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=list(xs)))
        def tbytes(name: str) -> int:
            return next(t.bytes for t in self.stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid)).tiers if t.tier == name)
        def tier(h: int) -> worker_memory.Tier | None: return self.servicer.memory.handle_tier(sid, h)
        def call(fn_id: int, x_h: int) -> worker_pb2.CallFunctionResponse:
            return self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_id, input_handles=[x_h]))

        w_q, w_k, w_sh = (torch.arange(i, i + 16, dtype=torch.float32).reshape(4, 4) for i in (0, 16, 32))
        w_res = torch.linspace(-1.0, 1.0, 12, dtype=torch.float32).reshape(1, 12)
        h_q, h_k, h_sh, h_res = (self._put_tensor(sid, w).handle for w in (w_q, w_k, w_sh, w_res))
        fn_h = self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="fold_prefill", num_inputs=1, bound_input_handles=[h_q, h_k, h_sh, h_res],
            ops=[
                worker_pb2.FunctionOp(op="aten.cat.default", args=[sq(sl(1), sl(2), sl(3)), worker_pb2.OpArg(int_val=0)]),
                worker_pb2.FunctionOp(op="aten.t.default", args=[sl(5)]),
                worker_pb2.FunctionOp(op="aten.mm.default", args=[sl(0), sl(6)]),
                worker_pb2.FunctionOp(op="aten.add.Tensor", args=[sl(7), sl(4)]),
                worker_pb2.FunctionOp(op="aten.mm.default", args=[sl(0), sl(3)]),
            ], output_slots=[8, 9], compile=True,
        )).handle
        fn_dec_h = self._define_packed_qkv_mm(sid, [h_q, h_k, h_sh], name="fold_decode", compile_fn=False)
        fn, fn_dec = self.servicer._sessions[sid].functions[fn_h], self.servicer._sessions[sid].functions[fn_dec_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction) and fn.fold_plan is not None  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn_dec, worker_server._CompiledFunction) and fn_dec.fold_plan is not None  # pyright: ignore[reportPrivateUsage]

        x1, x2 = torch.tensor([[1.0, -0.5, 0.25, 2.0]]), torch.tensor([[-1.0, 0.5, 1.5, -0.25]])
        h_x1, h_x2 = self._put_tensor(sid, x1).handle, self._put_tensor(sid, x2).handle
        dev_before, host_before = tbytes("device"), tbytes("host")
        out1 = call(fn_h, h_x1)
        dead_bytes = w_q.nbytes + w_k.nbytes
        self.assertEqual((tier(h_q), tier(h_k), tier(h_sh), tier(h_res)),
                         (worker_memory.Tier.HOST, worker_memory.Tier.HOST, worker_memory.Tier.DEVICE, worker_memory.Tier.DEVICE))
        self.assertEqual(tbytes("host") - host_before, dead_bytes)
        self.assertEqual(tbytes("device"), dev_before + sum(self.servicer.memory.tensor_meta(sid, o.handle)[2] for o in out1.outputs) - dead_bytes)

        # Two folded functions sharing source weights coexist without ping-pong faulting.
        assert fn.fold_plan.cached_folded is not None
        folded1 = fn.fold_plan.cached_folded[0].tensor
        dec1 = call(fn_dec_h, h_x1)
        assert fn_dec.fold_plan.cached_folded is not None
        folded_dec = fn_dec.fold_plan.cached_folded[0].tensor
        self.assertIs(fn.fold_plan.cached_folded[0].tensor, folded1)
        faults_before = self.servicer.memory.stats().faults_from_host
        out2, dec2 = call(fn_h, h_x2), call(fn_dec_h, h_x2)
        self.assertEqual(self.servicer.memory.stats().faults_from_host, faults_before)
        self.assertEqual((tier(h_q), tier(h_k)), (worker_memory.Tier.HOST, worker_memory.Tier.HOST))
        self.assertIs(fn.fold_plan.cached_folded[0].tensor, folded1)
        self.assertIs(fn_dec.fold_plan.cached_folded[0].tensor, folded_dec)
        want_cat_t = torch.cat([w_q, w_k, w_sh], dim=0).t()
        for out, dec, x in ((out1, dec1, x1), (out2, dec2, x2)):
            torch.testing.assert_close(self._get_tensor(sid, out.outputs[0].handle), x @ want_cat_t + w_res)
            torch.testing.assert_close(self._get_tensor(sid, out.outputs[1].handle), x @ w_sh)
            torch.testing.assert_close(self._get_tensor(sid, dec.outputs[0].handle), x @ want_cat_t)

        # Eager GetTensor and RunOp reads restore demoted weights; FreeFunctions releases folded tensors.
        torch.testing.assert_close(self._get_tensor(sid, h_q), w_q)
        ones_h = self._put_tensor(sid, torch.ones_like(w_k)).handle
        eager_h = self.stub.RunOp(worker_pb2.RunOpRequest(
            session_id=sid, op="aten.add.Tensor", args=[worker_pb2.OpArg(tensor_handle=h_k), worker_pb2.OpArg(tensor_handle=ones_h)],
        )).result.tensor.handle
        torch.testing.assert_close(self._get_tensor(sid, eager_h), w_k + 1.0)
        folded_ref = weakref.ref(folded1)
        del folded1, folded_dec, fn, fn_dec
        self.stub.FreeFunctions(worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn_h, fn_dec_h]))
        gc.collect()
        self.assertIsNone(folded_ref())

        # Aliased weights and weights bound by another active un-folded function stay on device.
        h_dead, h_alias, h_other = (self._put_tensor(sid, torch.full((4, 4), v)).handle for v in (2.0, 3.0, 4.0))
        self.stub.RunOp(worker_pb2.RunOpRequest(session_id=sid, op="aten.view.default", args=[worker_pb2.OpArg(tensor_handle=h_alias), sq(worker_pb2.OpArg(int_val=16))]))
        self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="unfolded_reader", num_inputs=1, bound_input_handles=[h_other],
            ops=[worker_pb2.FunctionOp(op="aten.mm.default", args=[sl(0), sl(1)])], output_slots=[2],
        ))
        call(self._define_packed_qkv_mm(sid, [h_dead, h_alias, h_other], name="qkv_guards", compile_fn=False), h_x1)
        self.assertEqual((tier(h_dead), tier(h_alias), tier(h_other)), (worker_memory.Tier.HOST, worker_memory.Tier.DEVICE, worker_memory.Tier.DEVICE))

    def test_host_embedding_exact_parity_and_bound_execution(self) -> None:
        self.assertIsNotNone(ops.host_embedding)
        gen = torch.Generator().manual_seed(0)
        for dtype in (torch.float32, torch.bfloat16):
            weight = torch.randn(32, 16, generator=gen, dtype=dtype)
            indices = torch.tensor([[0, 5, 31, 3], [7, 0, 12, 19]], dtype=torch.int64)
            expected = torch.ops.aten.embedding.default(weight, indices, 0)
            got = torch.ops.vxpu.host_embedding.default(weight, indices, 0)
            self.assertEqual((got.device, got.dtype), (indices.device, expected.dtype))
            self.assertTrue(torch.equal(got, expected))
            if torch.cuda.is_available():
                got_cuda = torch.ops.vxpu.host_embedding.default(weight, indices.to("cuda"), 0)
                self.assertEqual(got_cuda.device.type, "cuda")
                self.assertTrue(torch.equal(got_cuda.cpu(), expected))

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest()).session_id
        weight = torch.randn(16, 8, generator=gen, dtype=torch.bfloat16)
        indices = torch.tensor([[1, 4, 15]], dtype=torch.int64)
        w_h, i_h = self._put_tensor(sid, weight).handle, self._put_tensor(sid, indices).handle
        fn_h = self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="host_embed", num_inputs=1, bound_input_handles=[w_h],
            ops=[worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(value_slot=0)])],
            output_slots=[2],
        )).handle
        fn = self.servicer._sessions[sid].functions[fn_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(fn.host_bound_handles, frozenset({w_h}))
        out_h = self.stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[i_h])).outputs[0].handle
        self.assertTrue(torch.equal(self._get_tensor(sid, out_h), torch.ops.aten.embedding.default(weight, indices)))
        self.assertIsNone(worker_server._make_define_aoti_build_job(fn, "/tmp", "k", (indices, weight)))  # pyright: ignore[reportPrivateUsage]

        # Dynamo graph-breaks around vxpu::host_embedding while compiling surrounding ops.
        compiled_graphs = 0

        def count_backend(gm: torch.fx.GraphModule, _ex: object) -> Callable[..., object]:
            nonlocal compiled_graphs
            compiled_graphs += 1
            return gm.forward

        def step(w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return torch.ops.vxpu.host_embedding.default(w, idx) + 1.0

        compiled_step = torch.compile(step, backend=count_backend, fullgraph=False)
        self.assertTrue(torch.equal(compiled_step(weight, indices), torch.ops.aten.embedding.default(weight, indices) + 1.0))
        self.assertGreaterEqual(compiled_graphs, 1)

        # Shared weight offloaded once to host RAM: no repeated disk reads, fast-table falls back cleanly, budget respected.
        with tempfile.TemporaryDirectory() as tmp:
            blob_path = os.path.join(tmp, "w.bin")
            raw = worker_server.tensor_to_bytes(weight)
            with open(blob_path, "wb") as f:
                f.write(raw)
            src = worker_memory.WeightSource(
                blob_sha256="sha",
                blob_path=blob_path,
                tensor_name="w",
                data_offset=0,
                nbytes=len(raw),
                shape=tuple(weight.shape),
                dtype=weight.dtype,
            )
            fake_dev = torch.device("cuda", 0)
            mem = worker_memory.TensorMemoryManager(worker_memory.SwapConfig(host_budget_bytes=len(raw)))
            mem.store_shared_weight("s", 1, src, torch.device("cpu"))
            entry1 = mem._entries[("s", 1)]  # pyright: ignore[reportPrivateUsage]
            assert entry1.shared is not None
            entry1.device = fake_dev
            entry1.shared.device = fake_dev
            entry1.shared.tensor = None
            mem._release_device_bytes_locked(entry1.shared.storage_key, entry1.shared.nbytes)  # pyright: ignore[reportPrivateUsage]
            entry1.shared.storage_key = None
            mem.store("s", 2, indices, read_only=False)
            with mock.patch.object(worker_memory, "_load_weight_tensor", wraps=worker_memory._load_weight_tensor) as load_spy:  # pyright: ignore[reportPrivateUsage]
                mem.offload_to_host("s", 1)
                cache = mem.register_bound_cache("s", (1,), host_handles=frozenset({1}))
                resolved = mem.resolve_bound_cache(cache)
                assert resolved is not None
                self.assertTrue(torch.equal(resolved[0].tensor, weight))
                with mem.call_prefetcher("s", (1,), host_handles=frozenset({1})) as pf:
                    pf.schedule((1,))
                    self.assertTrue(torch.equal(pf.await_handle(1).tensor, weight))
                self.assertEqual(load_spy.call_count, 1)
            self.assertEqual((mem.stats().device_bytes, mem.stats().host_bytes), (indices.nbytes, len(raw)))
            self.assertIsNone(mem.export_resident_entries("s"))
            mem_tight = worker_memory.TensorMemoryManager(worker_memory.SwapConfig(host_budget_bytes=len(raw) - 1))
            mem_tight.store_shared_weight("s", 1, src, torch.device("cpu"))
            tight_e = mem_tight._entries[("s", 1)]  # pyright: ignore[reportPrivateUsage]
            assert tight_e.shared is not None
            tight_e.device = fake_dev
            tight_e.shared.device = fake_dev
            tight_e.shared.tensor = None
            mem_tight.offload_to_host("s", 1)
            self.assertEqual(mem_tight.stats().host_bytes, 0)

        # Speculative while-loop verify_body slot map preserves host_bound_handles even when layout differs from body.
        def op(name: str, *args: worker_pb2.OpArg) -> worker_pb2.FunctionOp:
            return worker_pb2.FunctionOp(op=name, args=list(args))

        def slot(s: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=s)

        def iv(v: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(int_val=v)

        spec_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="spec_host_embed",
                num_inputs=2,  # slot 0=step, 1=tok
                bound_input_handles=[10, 11],  # slot 2=ple_w, 3=other_w
                ops=[worker_pb2.FunctionOp(while_loop=worker_pb2.WhileLoopOp(
                    carried_slots=[0, 1], invariant_slots=[2, 3],
                    cond=worker_pb2.FunctionSubgraph(num_inputs=4, ops=[op("aten.lt.Scalar", slot(0), iv(2))], output_slots=[4]),
                    body=worker_pb2.FunctionSubgraph(num_inputs=4, ops=[op("vxpu.host_embedding.default", slot(2), slot(1)), op("aten.add.Scalar", slot(0), iv(1))], output_slots=[5, 1]),
                    speculation=worker_pb2.WhileLoopSpeculationPlan(
                        max_draft_depth=2, initial_draft_depth=2, max_ngram_order=2,
                        step_carried_index=0, token_carried_index=1, output_tokens_carried_index=1,
                        max_steps=2, max_cache_len=4,
                        verify_carried_indices=[0], verify_invariant_indices=[1, 0],
                        verify_body=worker_pb2.FunctionSubgraph(
                            num_inputs=5,  # 0=draft_tok, 1=draft_pos, 2=carried[0], 3=inv[1](other_w), 4=inv[0](ple_w)
                            ops=[op("vxpu.host_embedding.default", slot(4), slot(0)), op("aten.add.Tensor", slot(3), slot(3))],
                            output_slots=[5, 6],
                        ),
                        sample_guard=worker_pb2.FunctionSubgraph(
                            num_inputs=2,  # 0=inv[0](ple_w), 1=inv[1](other_w)
                            ops=[op("aten.gt.Scalar", slot(1), iv(0))],
                            output_slots=[2],
                        ),
                    ),
                ))],
                output_slots=[4, 5],
            ),
            torch.device("cpu"),
        )
        self.assertEqual(spec_fn.host_bound_handles, frozenset({10}))

    def test_op_graph_module_graph_breaks_around_host_embedding(self) -> None:
        self.addCleanup(torch.compiler.reset)
        req = worker_pb2.DefineFunctionRequest(
            name="host_embed_graph_break",
            num_inputs=2,  # slot 0=indices, slot 1=weight
            ops=[
                worker_pb2.FunctionOp(
                    op="aten.unsqueeze.default",
                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(int_val=0)],
                ),
                worker_pb2.FunctionOp(
                    op="vxpu.host_embedding.default",
                    args=[
                        worker_pb2.OpArg(value_slot=1),
                        worker_pb2.OpArg(value_slot=2),
                        worker_pb2.OpArg(int_val=0),
                    ],
                ),
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(float_val=1.0)],
                ),
            ],
            output_slots=[4],
        )
        fn = worker_server.compile_function(req, torch.device("cpu"))
        module = worker_server._build_op_graph_module(fn)  # pyright: ignore[reportPrivateUsage]

        captured: list[torch.fx.GraphModule] = []

        def capturing_backend(gm: torch.fx.GraphModule, _ex: object) -> Callable[..., object]:
            captured.append(gm)
            return gm.forward

        gen = torch.Generator().manual_seed(0)
        weight = torch.randn(16, 8, generator=gen, dtype=torch.float32)
        indices = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
        expected = torch.ops.aten.embedding.default(weight, indices.unsqueeze(0), 0) + 1.0

        compiled = torch.compile(module, backend=capturing_backend)
        got = compiled(indices, weight)
        assert isinstance(got, tuple) and isinstance(got[0], torch.Tensor)
        self.assertTrue(torch.equal(got[0], expected))

        self.assertEqual(len(captured), 2)
        targets = [
            [n.target for n in gm.graph.nodes if n.op == "call_function"]
            for gm in captured
        ]
        self.assertEqual(targets[0], [torch.ops.aten.unsqueeze.default])
        self.assertEqual(targets[1], [torch.ops.aten.add.Scalar])
        for graph_targets in targets:
            self.assertNotIn(torch.ops.vxpu.host_embedding.default, graph_targets)
            self.assertNotIn(
                worker_server._call_host_embedding_eager,  # pyright: ignore[reportPrivateUsage]
                graph_targets,
            )

        compiled_inductor = torch.compile(
            worker_server._build_op_graph_module(fn),  # pyright: ignore[reportPrivateUsage]
            backend="inductor",
            fullgraph=False,
        )
        got_inductor = compiled_inductor(indices, weight)
        assert isinstance(got_inductor, tuple) and isinstance(got_inductor[0], torch.Tensor)
        self.assertTrue(torch.equal(got_inductor[0], expected))

    def test_paged_kv_op_traits_and_run_op_mutation_tracking(self) -> None:
        write_op = worker_server.resolve_op("vxpu.paged_kv_write.default")
        attn_op = worker_server.resolve_op("vxpu.paged_gqa_attention.default")
        write_traits = worker_server._inspect_op("vxpu.paged_kv_write.default", write_op)  # pyright: ignore[reportPrivateUsage]
        attn_traits = worker_server._inspect_op("vxpu.paged_gqa_attention.default", attn_op)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(write_traits.write_arg_indices, frozenset({2, 3}))
        self.assertEqual(write_traits.write_kwarg_names, frozenset({"k_pool", "v_pool"}))
        self.assertTrue(write_traits.always_mutating)
        self.assertFalse(write_traits.mutates_all_inputs)
        self.assertFalse(write_traits.may_alias)
        self.assertEqual(attn_traits.write_arg_indices, frozenset())
        self.assertFalse(attn_traits.always_mutating)
        self.assertFalse(attn_traits.may_alias)

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        gen = torch.Generator(device="cpu").manual_seed(17)
        k = torch.randn((1, 2, 2, 32), generator=gen, dtype=torch.float32)
        v = torch.randn((1, 2, 2, 32), generator=gen, dtype=torch.float32)
        k_pool = torch.zeros((4, 2, 8, 32), dtype=torch.float32)
        v_pool = torch.zeros((4, 2, 8, 32), dtype=torch.float32)
        bt = torch.tensor([[3, 1]], dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int32)

        with session.lock:
            h_k = int(session.store_tensor(k.clone(), read_only=True).handle)
            h_v = int(session.store_tensor(v.clone(), read_only=True).handle)
            h_bt = int(session.store_tensor(bt.clone(), read_only=True).handle)
            h_pos = int(session.store_tensor(pos.clone(), read_only=True).handle)
            h_kp_ro = int(session.store_tensor(k_pool.clone(), read_only=True).handle)
            h_vp_ro = int(session.store_tensor(v_pool.clone(), read_only=True).handle)
        h_kp = int(self._put_tensor(sid, k_pool).handle)
        h_vp = int(self._put_tensor(sid, v_pool).handle)

        # Read-only k/v/block_table/cache_position are allowed; pools mutate in place and return None.
        resp = self.stub.RunOp(
            worker_pb2.RunOpRequest(
                session_id=sid,
                op="vxpu.paged_kv_write.default",
                args=[worker_pb2.OpArg(tensor_handle=h) for h in (h_k, h_v, h_kp, h_vp, h_bt, h_pos)],
            )
        )
        self.assertTrue(resp.result.none_val)
        torch.testing.assert_close(self._get_tensor(sid, h_kp)[3, :, :2, :], k[0])
        torch.testing.assert_close(self._get_tensor(sid, h_vp)[3, :, :2, :], v[0])

        # Mutating either read-only pool handle must fail closed before writing.
        for bad_kp, bad_vp in ((h_kp_ro, h_vp), (h_kp, h_vp_ro)):
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="vxpu.paged_kv_write.default",
                        args=[worker_pb2.OpArg(tensor_handle=h) for h in (h_k, h_v, bad_kp, bad_vp, h_bt, h_pos)],
                    )
                )
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

    def test_paged_kv_define_function_eager_compile_aoti_and_parity(self) -> None:
        bsz, hq, hkv, head_dim, page_size, num_pages, max_blocks = 2, 8, 2, 64, 16, 16, 4
        s_max = max_blocks * page_size
        scale = float(head_dim**-0.5)
        gen = torch.Generator(device="cpu").manual_seed(29)
        block_table = torch.randperm(num_pages, generator=gen, dtype=torch.int32)[: bsz * max_blocks].reshape(
            bsz, max_blocks
        )

        def _make_req(name: str, q_len: int, compile_fn: bool) -> worker_pb2.DefineFunctionRequest:
            return worker_pb2.DefineFunctionRequest(
                name=name,
                num_inputs=7,
                compile=compile_fn,
                ops=[
                    worker_pb2.FunctionOp(
                        op="vxpu.paged_kv_write.default",
                        args=[worker_pb2.OpArg(value_slot=s) for s in (1, 2, 3, 4, 6, 5)],
                    ),
                    worker_pb2.FunctionOp(
                        op="vxpu.paged_gqa_attention.default",
                        args=[
                            worker_pb2.OpArg(value_slot=0),
                            worker_pb2.OpArg(value_slot=3),
                            worker_pb2.OpArg(value_slot=4),
                            worker_pb2.OpArg(value_slot=6),
                            worker_pb2.OpArg(value_slot=5),
                            worker_pb2.OpArg(float_val=scale),
                        ],
                    ),
                ],
                output_slots=[8, 3, 4],
                slot_meta=[
                    worker_pb2.SlotMeta(shape=[bsz, hq, q_len, head_dim], dtype="float32"),
                    worker_pb2.SlotMeta(shape=[bsz, hkv, q_len, head_dim], dtype="float32"),
                    worker_pb2.SlotMeta(shape=[bsz, hkv, q_len, head_dim], dtype="float32"),
                    worker_pb2.SlotMeta(shape=[num_pages, hkv, page_size, head_dim], dtype="float32"),
                    worker_pb2.SlotMeta(shape=[num_pages, hkv, page_size, head_dim], dtype="float32"),
                    worker_pb2.SlotMeta(shape=[q_len], dtype="int32"),
                    worker_pb2.SlotMeta(shape=[bsz, max_blocks], dtype="int32"),
                    worker_pb2.SlotMeta(),
                    worker_pb2.SlotMeta(shape=[bsz, hq, q_len, head_dim], dtype="float32"),
                ],
            )

        steps: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        k_contig = torch.zeros((bsz, hkv, s_max, head_dim), dtype=torch.float32)
        v_contig = torch.zeros_like(k_contig)
        want_outs: list[torch.Tensor] = []
        pos_cursor = 0
        for q_len in (4, 1):
            q = torch.randn((bsz, hq, q_len, head_dim), generator=gen, dtype=torch.float32) * 0.5
            k = torch.randn((bsz, hkv, q_len, head_dim), generator=gen, dtype=torch.float32) * 0.5
            v = torch.randn((bsz, hkv, q_len, head_dim), generator=gen, dtype=torch.float32) * 0.5
            pos = torch.arange(pos_cursor, pos_cursor + q_len, dtype=torch.int32)
            pos_cursor += q_len
            k_contig.index_copy_(2, pos.to(torch.int64), k)
            v_contig.index_copy_(2, pos.to(torch.int64), v)
            want_outs.append(ops.gqa_attention(q, k_contig, v_contig, pos, scale))
            steps.append((q, k, v, pos))

        with tempfile.TemporaryDirectory(prefix="vxpu-paged-aoti-") as td:
            modes: tuple[tuple[str, bool, worker_server.DefineAOTIMode, str], ...] = (
                ("eager", False, "off", ""),
                ("inductor", True, "off", "inductor"),
                ("aoti", True, "sync", "aoti"),
            )
            for mode, compile_fn, aoti_mode, want_backend in modes:
                k_pool = torch.zeros((num_pages, hkv, page_size, head_dim), dtype=torch.float32)
                v_pool = torch.zeros_like(k_pool)
                for step_idx, ((q, k, v, pos), want_out) in enumerate(zip(steps, want_outs, strict=True)):
                    fn = worker_server.compile_function(
                        _make_req(f"paged_{mode}_{step_idx}", int(q.shape[2]), compile_fn),
                        torch.device("cpu"),
                        define_aoti_dir=td if aoti_mode != "off" else "",
                        define_aoti_mode=aoti_mode,
                    )
                    self.assertEqual(fn.mutates_input_slots, (3, 4))
                    self.assertFalse(fn.deterministic)
                    outs = fn.execute(
                        [
                            worker_memory.ResidentTensor(q, read_only=True),
                            worker_memory.ResidentTensor(k, read_only=True),
                            worker_memory.ResidentTensor(v, read_only=True),
                            worker_memory.ResidentTensor(k_pool),
                            worker_memory.ResidentTensor(v_pool),
                            worker_memory.ResidentTensor(pos, read_only=True),
                            worker_memory.ResidentTensor(block_table, read_only=True),
                        ]
                    )
                    self.assertEqual(fn.compile_outcome.backend, want_backend)
                    self.assertEqual(len(outs), 3)
                    torch.testing.assert_close(outs[0].tensor, want_out, rtol=1e-5, atol=1e-5)
                    self.assertEqual(outs[1].tensor.data_ptr(), k_pool.data_ptr())
                    self.assertEqual(outs[2].tensor.data_ptr(), v_pool.data_ptr())

                    with self.assertRaises(worker_server._ReadOnlyTensorError):  # pyright: ignore[reportPrivateUsage]
                        fn.execute(
                            [
                                worker_memory.ResidentTensor(q, read_only=True),
                                worker_memory.ResidentTensor(k, read_only=True),
                                worker_memory.ResidentTensor(v, read_only=True),
                                worker_memory.ResidentTensor(k_pool.clone(), read_only=True),
                                worker_memory.ResidentTensor(v_pool.clone()),
                                worker_memory.ResidentTensor(pos, read_only=True),
                                worker_memory.ResidentTensor(block_table, read_only=True),
                            ]
                        )

                for b in range(bsz):
                    for p in range(pos_cursor):
                        phys = int(block_table[b, p // page_size].item())
                        slot = p % page_size
                        torch.testing.assert_close(k_pool[phys, :, slot, :], k_contig[b, :, p, :])
                        torch.testing.assert_close(v_pool[phys, :, slot, :], v_contig[b, :, p, :])

    def test_host_bf16_indexed_matvec_parity_bound_and_graph_break(self) -> None:
        self.addCleanup(torch.compiler.reset)
        self.assertIsNotNone(ops.host_bf16_indexed_matvec)
        self.assertIs(
            worker_server.resolve_op("vxpu.host_bf16_indexed_matvec.default"),
            torch.ops.vxpu.host_bf16_indexed_matvec.default,
        )
        gen = torch.Generator().manual_seed(7)
        weight = (torch.randn(8, 24, 16, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        indices = torch.tensor([[0, 3, 5], [7, 1, 3]], dtype=torch.int64)
        for x_shape in ((2, 16), (2, 3, 16)):
            x = torch.randn(x_shape, generator=gen, dtype=torch.bfloat16)
            expected = torch.ops.vxpu.bf16_indexed_matvec.default(x, weight, indices)
            got = torch.ops.vxpu.host_bf16_indexed_matvec.default(x, weight, indices)
            self.assertEqual((got.device, got.dtype, tuple(got.shape)), (x.device, torch.bfloat16, (2, 3, 24)))
            self.assertTrue(torch.equal(got, expected))
            if torch.cuda.is_available():
                got_cuda = torch.ops.vxpu.host_bf16_indexed_matvec.default(x.to("cuda"), weight, indices.to("cuda"))
                self.assertEqual(got_cuda.device.type, "cuda")
                self.assertTrue(torch.equal(got_cuda.cpu(), expected))

        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest()).session_id
        x = torch.randn(2, 16, generator=gen, dtype=torch.bfloat16)
        w_h = self._put_tensor(sid, weight).handle
        x_h = self._put_tensor(sid, x).handle
        i_h = self._put_tensor(sid, indices).handle
        fn_h = self.stub.DefineFunction(worker_pb2.DefineFunctionRequest(
            session_id=sid, name="host_moe", num_inputs=2, bound_input_handles=[w_h],
            ops=[worker_pb2.FunctionOp(
                op="vxpu.host_bf16_indexed_matvec.default",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2), worker_pb2.OpArg(value_slot=1)],
            )],
            output_slots=[3],
        )).handle
        fn = self.servicer._sessions[sid].functions[fn_h]  # pyright: ignore[reportPrivateUsage]
        assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(fn.host_bound_handles, frozenset({w_h}))
        self.assertIsNone(worker_server._make_define_aoti_build_job(fn, "/tmp", "k", (x, indices, weight)))  # pyright: ignore[reportPrivateUsage]
        out_h = self.stub.CallFunction(
            worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[x_h, i_h])
        ).outputs[0].handle
        self.assertTrue(torch.equal(self._get_tensor(sid, out_h), torch.ops.vxpu.bf16_indexed_matvec.default(x, weight, indices)))

        # Bound weight also used by a non-host op is disqualified from host_bound_handles.
        mixed_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="mixed_moe", num_inputs=2, bound_input_handles=[w_h],
                ops=[
                    worker_pb2.FunctionOp(
                        op="vxpu.host_bf16_indexed_matvec.default",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2), worker_pb2.OpArg(value_slot=1)],
                    ),
                    worker_pb2.FunctionOp(
                        op="vxpu.bf16_indexed_matvec.default",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=2), worker_pb2.OpArg(value_slot=1)],
                    ),
                ],
                output_slots=[3, 4],
            ),
            torch.device("cpu"),
        )
        self.assertEqual(mixed_fn.host_bound_handles, frozenset())

        # _OpGraphModule routes vxpu.host_bf16_indexed_matvec.default through a
        # torch.compiler.disable helper so Dynamo graph-breaks around it cleanly.
        gb_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="host_moe_graph_break",
                num_inputs=3,  # slot 0=x, slot 1=indices, slot 2=weight
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.mul.Scalar",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
                    ),
                    worker_pb2.FunctionOp(
                        op="vxpu.host_bf16_indexed_matvec.default",
                        args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=2), worker_pb2.OpArg(value_slot=1)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.add.Scalar",
                        args=[worker_pb2.OpArg(value_slot=4), worker_pb2.OpArg(float_val=1.0)],
                    ),
                ],
                output_slots=[5],
            ),
            torch.device("cpu"),
        )
        captured: list[torch.fx.GraphModule] = []

        def capturing_backend(gm: torch.fx.GraphModule, _ex: object) -> Callable[..., object]:
            captured.append(gm)
            return gm.forward

        expected_step = torch.ops.vxpu.bf16_indexed_matvec.default(x * 2.0, weight, indices) + 1.0
        compiled = torch.compile(worker_server._build_op_graph_module(gb_fn), backend=capturing_backend)  # pyright: ignore[reportPrivateUsage]
        got_gb = compiled(x, indices, weight)
        assert isinstance(got_gb, tuple) and isinstance(got_gb[0], torch.Tensor)
        self.assertTrue(torch.equal(got_gb[0], expected_step))
        self.assertEqual(len(captured), 2)
        targets = [[n.target for n in gm.graph.nodes if n.op == "call_function"] for gm in captured]
        self.assertEqual(targets, [[torch.ops.aten.mul.Scalar], [torch.ops.aten.add.Scalar]])
        for graph_targets in targets:
            self.assertNotIn(torch.ops.vxpu.host_bf16_indexed_matvec.default, graph_targets)
            self.assertNotIn(worker_server._call_host_bf16_indexed_matvec_eager, graph_targets)  # pyright: ignore[reportPrivateUsage]

        compiled_inductor = torch.compile(
            worker_server._build_op_graph_module(gb_fn),  # pyright: ignore[reportPrivateUsage]
            backend="inductor",
            fullgraph=False,
        )
        got_ind = compiled_inductor(x, indices, weight)
        assert isinstance(got_ind, tuple) and isinstance(got_ind[0], torch.Tensor)
        self.assertTrue(torch.equal(got_ind[0], expected_step))

    def test_define_function_explicit_bound_input_tiers(self) -> None:
        from . import plan
        from .kernels import fp4_indexed_matvec as fp4_mod

        gen = torch.Generator().manual_seed(29)
        embed_w = torch.randn(32, 16, generator=gen, dtype=torch.bfloat16)
        tok_idx = torch.tensor([[1, 5, 19]], dtype=torch.int64)
        x_fp4, fp4_w, fp4_s, exp_idx = fp4_mod.inputs("2x64->32 e=8 k=3", device="cpu", seed=3)

        with tempfile.TemporaryDirectory() as tmp:
            server, servicer = worker_server.create_server(
                max_workers=2,
                device="cpu",
                keep_alive_s=0,
                swap_config=worker_memory.SwapConfig(spill_dir=tmp),
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest()).session_id
                session = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

                def store_ro(t: torch.Tensor) -> int:
                    return session.store_tensor(t.clone(), read_only=True).handle

                def put(t: torch.Tensor) -> int:
                    return stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=sid,
                            shape=list(t.shape),
                            dtype=worker_server.dtype_to_name(t.dtype),
                            data=worker_server.tensor_to_bytes(t),
                        )
                    ).tensor.handle

                def get(h: int) -> torch.Tensor:
                    resp = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h))
                    return worker_server.bytes_to_tensor(
                        resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu")
                    )

                h_ram = store_ro(embed_w)
                h_mmap = store_ro(embed_w)
                h_dev = store_ro(embed_w)
                h_fp4_w = store_ro(fp4_w)
                h_fp4_s = store_ro(fp4_s)
                h_tok, h_x, h_exp = put(tok_idx), put(x_fp4), put(exp_idx)

                # Explicit HOST_RAM overrides VXPU_HOST_MMAP_MIN_BYTES=1, while explicit HOST_MMAP
                # spills to read-only mmap and DEVICE stays excluded from host_bound_handles.
                with plan.override_env("VXPU_HOST_MMAP_MIN_BYTES", "1"):
                    fn_h = stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="explicit_tiers",
                            num_inputs=3,
                            bound_input_handles=[h_ram, h_mmap, h_dev, h_fp4_w, h_fp4_s],
                            bound_input_tiers=[
                                worker_pb2.BOUND_WEIGHT_TIER_HOST_RAM,
                                worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP,
                                worker_pb2.BOUND_WEIGHT_TIER_DEVICE,
                                worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP,
                                worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP,
                            ],
                            ops=[
                                worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=0)]),
                                worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=4), worker_pb2.OpArg(value_slot=0)]),
                                worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=5), worker_pb2.OpArg(value_slot=0)]),
                                worker_pb2.FunctionOp(
                                    op="vxpu.host_fp4_indexed_matvec.default",
                                    args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(value_slot=6), worker_pb2.OpArg(value_slot=7), worker_pb2.OpArg(value_slot=2)],
                                ),
                            ],
                            output_slots=[8, 9, 10, 11],
                        )
                    ).handle
                fn = session.functions[fn_h]
                assert isinstance(fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                self.assertEqual(fn.host_bound_handles, frozenset({h_ram, h_mmap, h_fp4_w, h_fp4_s}))
                entries = session.memory._entries  # pyright: ignore[reportPrivateUsage]
                self.assertFalse(entries[(sid, h_ram)].host_mmap)
                self.assertTrue(entries[(sid, h_mmap)].host_mmap)
                self.assertFalse(entries[(sid, h_dev)].host_mmap)
                self.assertTrue(entries[(sid, h_fp4_w)].host_mmap)
                self.assertTrue(entries[(sid, h_fp4_s)].host_mmap)
                self.assertEqual(
                    session.memory.stats().disk_bytes,
                    embed_w.nbytes + fp4_w.nbytes + fp4_s.nbytes,
                )

                outs = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn_h, input_handles=[h_tok, h_x, h_exp]
                    )
                ).outputs
                want_embed = torch.ops.aten.embedding.default(embed_w, tok_idx)
                want_fp4 = torch.ops.vxpu.fp4_indexed_matvec.default(x_fp4, fp4_w, fp4_s, exp_idx)
                for idx_out in (0, 1, 2):
                    self.assertTrue(torch.equal(get(outs[idx_out].handle), want_embed))
                self.assertTrue(torch.equal(get(outs[3].handle), want_fp4))

                # Unspecified tier falls back to VXPU_HOST_MMAP_MIN_BYTES.
                h_fb = store_ro(embed_w)
                with plan.override_env("VXPU_HOST_MMAP_MIN_BYTES", "1"):
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="fallback_tier",
                            num_inputs=1,
                            bound_input_handles=[h_fb],
                            bound_input_tiers=[worker_pb2.BOUND_WEIGHT_TIER_UNSPECIFIED],
                            ops=[worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(value_slot=0)])],
                            output_slots=[2],
                        )
                    )
                self.assertTrue(entries[(sid, h_fb)].host_mmap)

                # Validation rejects mismatched lengths, unknown enums, and conflicting duplicate handles.
                for bad_handles, bad_tiers in (
                    ([h_ram], [worker_pb2.BOUND_WEIGHT_TIER_HOST_RAM, worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP]),
                    ([h_ram], [99]),  # type: ignore[list-item]
                    ([h_ram, h_ram], [worker_pb2.BOUND_WEIGHT_TIER_HOST_RAM, worker_pb2.BOUND_WEIGHT_TIER_HOST_MMAP]),
                ):
                    with self.assertRaises(grpc.RpcError) as cm:
                        stub.DefineFunction(
                            worker_pb2.DefineFunctionRequest(
                                session_id=sid,
                                name="bad_tiers",
                                num_inputs=1,
                                bound_input_handles=bad_handles,
                                bound_input_tiers=bad_tiers,  # type: ignore[arg-type]
                                ops=[worker_pb2.FunctionOp(op="vxpu.host_embedding.default", args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(value_slot=0)])],
                                output_slots=[1 + len(bad_handles)],
                            )
                        )
                    self.assertEqual(cm.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
            finally:
                channel.close()
                server.stop(0)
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

            # PyTorch/XLA treats bare tpu/xla as aliases, before and after default resolution.
            with mock.patch.dict(sys.modules, {"torch_tpu": None}):
                tpu_srv = worker_server.TensorWorkerServicer(default_device="tpu:2", keep_alive_s=0)
                try:
                    sid1, dev1 = tpu_srv.open_session("xla")
                    self.assertEqual(dev1, torch.device("xla", 2))
                    tpu_srv.close_session_local(sid1)
                    self.assertEqual(tpu_srv.default_device, torch.device("xla", 2))
                    sid2, dev2 = tpu_srv.open_session("tpu")
                    self.assertEqual(dev2, torch.device("xla", 2))
                    tpu_srv.close_session_local(sid2)
                finally:
                    tpu_srv.close()

            # When TorchTPU is available, tpu and xla remain distinct backends.
            with mock.patch.dict(sys.modules, {"torch_tpu": types.ModuleType("torch_tpu")}):
                tt_srv = worker_server.TensorWorkerServicer(default_device="tpu:2", keep_alive_s=0)
                try:
                    self.assertEqual(tt_srv._target_device_spec_locked("tpu"), "tpu:2")  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(tt_srv._target_device_spec_locked("xla"), "xla")  # pyright: ignore[reportPrivateUsage]
                finally:
                    tt_srv.close()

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

                # Explicit Sync with wait unset defaults to a blocking XLA step barrier.
                stub.Sync(worker_pb2.SyncRequest(session_id=sid))
                self.assertEqual(sync_calls, [True])

                # Explicit Sync with wait=True triggers a blocking XLA step barrier.
                stub.Sync(worker_pb2.SyncRequest(session_id=sid, wait=True))
                self.assertEqual(sync_calls, [True, True])

                # Explicit Sync with wait=False triggers a non-blocking XLA step barrier.
                stub.Sync(worker_pb2.SyncRequest(session_id=sid, wait=False))
                self.assertEqual(sync_calls, [True, True, False])

                # GetTensor triggers a blocking XLA step barrier before copying bytes to host.
                got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=mm.result.tensor.handle))
                self.assertEqual(sync_calls, [True, True, False, True])
                vals = list(struct.unpack("<4f", got.data))
                self.assertEqual(vals, [19.0, 22.0, 43.0, 50.0])

                # CloseSession flushes freed XLA buffers via a non-blocking step barrier.
                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 3)
                self.assertEqual(sync_calls, [True, True, False, True, False])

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

    def test_sync_device_cuda_and_cpu_wait_behavior(self) -> None:
        cuda_sync_devices: list[torch.device] = []
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                torch.cuda,
                "synchronize",
                side_effect=cuda_sync_devices.append,
            ),
        ):
            worker_server.sync_device(torch.device("cuda", 0), wait=True)
            worker_server.sync_device(torch.device("cuda", 0), wait=False)
            worker_server.sync_device(torch.device("cpu"), wait=True)
            worker_server.sync_device(torch.device("cpu"), wait=False)
        self.assertEqual(cuda_sync_devices, [torch.device("cuda", 0)])

    def test_openxla_define_function_step_barriers(self) -> None:
        events: list[str] = []
        compile_backends: list[str] = []
        stub_mod = self._make_xla_stub([])

        def _recording_sync(wait: bool = False) -> None:
            events.append(f"sync:{wait}")

        setattr(stub_mod, "sync", _recording_sync)

        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _cpu_bytes(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            target = torch.device("cpu") if device.type == "xla" else device
            return orig_bytes_to_tensor(data, shape, dtype_name, target)

        def _fake_compile(
            mod: torch.nn.Module, *, backend: str = "inductor", **kwargs: object
        ) -> Callable[..., object]:
            del kwargs
            compile_backends.append(backend)

            def _wrapped(*args: object) -> object:
                events.append(f"compiled:{backend}")
                return mod(*args)

            return _wrapped

        add_ops = [
            worker_pb2.FunctionOp(
                op="aten.add.Scalar",
                args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=2.0)],
            )
        ]
        src = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

        with (
            mock.patch.dict(sys.modules, {"torch_xla": stub_mod}),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_bytes),
            mock.patch.object(torch, "compile", side_effect=_fake_compile),
        ):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)

                def _define_req(sid: str, name: str, *, compile_fn: bool) -> worker_pb2.DefineFunctionRequest:
                    return worker_pb2.DefineFunctionRequest(
                        session_id=sid, name=name, num_inputs=1, ops=add_ops, output_slots=[1], compile=compile_fn
                    )

                xla_sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                h_xla = self._put_tensor(stub, xla_sid, src)
                xla_compiled = stub.DefineFunction(_define_req(xla_sid, "xla_add", compile_fn=True)).handle
                xla_eager = stub.DefineFunction(_define_req(xla_sid, "xla_eager", compile_fn=False)).handle
                self.assertEqual(compile_backends, ["openxla"])
                self.assertEqual(events, [])

                # Cold and warm openxla calls both bracket execution with non-blocking barriers.
                for _ in range(2):
                    events.clear()
                    out = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=xla_sid, handle=xla_compiled, input_handles=[h_xla]
                        )
                    ).outputs[0]
                    self.assertEqual(events, ["sync:False", "compiled:openxla", "sync:False"])
                    torch.testing.assert_close(self._get_tensor(stub, xla_sid, out.handle), src + 2.0)

                # Eager DefineFunction on XLA does not trigger step barriers.
                events.clear()
                eager_out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=xla_sid, handle=xla_eager, input_handles=[h_xla]
                    )
                ).outputs[0]
                self.assertEqual(events, [])
                torch.testing.assert_close(self._get_tensor(stub, xla_sid, eager_out.handle), src + 2.0)

                # CPU compiled DefineFunction never triggers XLA step barriers.
                cpu_sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                h_cpu = self._put_tensor(stub, cpu_sid, src)
                cpu_compiled = stub.DefineFunction(_define_req(cpu_sid, "cpu_add", compile_fn=True)).handle
                events.clear()
                for _ in range(2):
                    cpu_out = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=cpu_sid, handle=cpu_compiled, input_handles=[h_cpu]
                        )
                    ).outputs[0]
                    torch.testing.assert_close(self._get_tensor(stub, cpu_sid, cpu_out.handle), src + 2.0)
                self.assertEqual(events, ["compiled:inductor", "compiled:inductor"])

                # CUDA compiled DefineFunction never triggers XLA step barriers.
                cuda_fn = worker_server.compile_function(
                    _define_req(cpu_sid, "cuda_add", compile_fn=True), torch.device("cuda", 0)
                )
                events.clear()
                for _ in range(2):
                    cuda_out = cuda_fn.execute([worker_memory.ResidentTensor(src)])
                    torch.testing.assert_close(cuda_out[0].tensor, src + 2.0)
                self.assertEqual(events, ["compiled:inductor", "compiled:inductor"])
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_openxla_define_function_while_loop_lowering(self) -> None:
        events: list[str] = []
        captured_graphs: list[str] = []
        stub_mod = self._make_xla_stub([])

        def _recording_sync(wait: bool = False) -> None:
            events.append(f"sync:{wait}")

        setattr(stub_mod, "sync", _recording_sync)
        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _cpu_bytes(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            target = torch.device("cpu") if device.type == "xla" else device
            return orig_bytes_to_tensor(data, shape, dtype_name, target)

        def _fake_compile(
            mod: torch.nn.Module, *, backend: str = "inductor", **kwargs: object
        ) -> Callable[..., object]:
            del kwargs
            assert backend == "openxla"
            gm = getattr(mod, "graph_module", None)
            if isinstance(gm, torch.fx.GraphModule):
                captured_graphs.append(gm.code)

            def _wrapped(*args: object) -> object:
                events.append(f"compiled:{backend}")
                return mod(*args)

            return _wrapped

        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        cond = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=2)])],
            output_slots=[4],
        )
        body = worker_pb2.FunctionSubgraph(
            num_inputs=4,
            ops=[
                op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=3)]),
            ],
            output_slots=[4, 5],
        )

        def _loop_req(sid: str, name: str, *, max_iterations: int) -> worker_pb2.DefineFunctionRequest:
            return worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name=name,
                num_inputs=4,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=cond,
                            body=body,
                            carried_slots=[0, 1],
                            invariant_slots=[2, 3],
                            max_iterations=max_iterations,
                        )
                    )
                ],
                output_slots=[4, 5],
                compile=True,
            )

        with (
            mock.patch.dict(sys.modules, {"torch_xla": stub_mod}),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_bytes),
            mock.patch.object(torch, "compile", side_effect=_fake_compile),
        ):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                unbounded = stub.DefineFunction(_loop_req(sid, "xla_loop", max_iterations=0)).handle
                bounded = stub.DefineFunction(_loop_req(sid, "xla_loop_cap", max_iterations=3)).handle

                # Both OpenXLA graphs lower directly to torch.ops.higher_order.while_loop.
                self.assertEqual(len(captured_graphs), 2)
                self.assertIn("torch.ops.higher_order.while_loop", captured_graphs[0])
                self.assertIn("torch.ops.higher_order.while_loop", captured_graphs[1])
                self.assertIn("new_zeros", captured_graphs[1])

                acc0 = torch.tensor([1.0, -2.0], dtype=torch.float32)
                delta = torch.tensor([0.5, 1.0], dtype=torch.float32)
                h_acc = self._put_tensor(stub, sid, acc0)
                h_delta = self._put_tensor(stub, sid, delta)

                for fn_handle, limit, want_steps in (
                    (unbounded, 4, 4),
                    (unbounded, 0, 0),
                    (bounded, 10, 3),
                    (bounded, 2, 2),
                ):
                    events.clear()
                    h_step = self._put_tensor(stub, sid, torch.tensor(0, dtype=torch.int64))
                    h_lim = self._put_tensor(stub, sid, torch.tensor(limit, dtype=torch.int64))
                    resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_handle,
                            input_handles=[h_step, h_acc, h_lim, h_delta],
                            free_handles=[h_step, h_lim],
                        )
                    )
                    self.assertEqual(events, ["sync:False", "compiled:openxla", "sync:False"])
                    torch.testing.assert_close(
                        self._get_tensor(stub, sid, int(resp.outputs[0].handle)),
                        torch.tensor(want_steps, dtype=torch.int64),
                    )
                    torch.testing.assert_close(
                        self._get_tensor(stub, sid, int(resp.outputs[1].handle)),
                        acc0 + float(want_steps) * delta,
                    )
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_openxla_define_function_while_loop_bounded_cond_semantics(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp

        # 1. Short-circuiting at step == max_iterations: cond indexes a length-3 table by step,
        # which raises IndexError if cond runs when step == 3.
        idx_cond = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[
                op(op="aten.unsqueeze.default", args=[arg(value_slot=0), arg(int_val=0)]),
                op(
                    op="aten.index_select.default",
                    args=[arg(value_slot=1), arg(int_val=0), arg(value_slot=2)],
                ),
                op(op="aten.squeeze.dim", args=[arg(value_slot=3), arg(int_val=0)]),
                op(op="aten.gt.Scalar", args=[arg(value_slot=4), arg(int_val=0)]),
            ],
            output_slots=[5],
        )
        idx_body = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)])],
            output_slots=[2],
        )
        idx_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="bounded_index_cond",
                num_inputs=2,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=idx_cond,
                            body=idx_body,
                            carried_slots=[0],
                            invariant_slots=[1],
                            max_iterations=3,
                        )
                    )
                ],
                output_slots=[2],
            ),
            torch.device("cpu"),
        )
        idx_gm = worker_server._build_fx_graph_module(idx_fn)  # pyright: ignore[reportPrivateUsage]
        cond_sub = idx_gm.get_submodule("while_cond_0")
        assert isinstance(cond_sub, torch.fx.GraphModule)
        self.assertIn("torch.ops.higher_order.cond", cond_sub.code)
        self.assertNotIn("logical_and", cond_sub.code)

        all_ones = torch.tensor([1, 1, 1], dtype=torch.int64)
        early_stop = torch.tensor([1, 0, 1], dtype=torch.int64)
        compiled_idx = torch.compile(idx_gm, backend="aot_eager", fullgraph=True)
        for runner in (idx_gm, compiled_idx):
            torch.testing.assert_close(
                runner(torch.tensor(0, dtype=torch.int64), all_ones)[0],
                torch.tensor(3, dtype=torch.int64),
            )
            torch.testing.assert_close(
                runner(torch.tensor(0, dtype=torch.int64), early_stop)[0],
                torch.tensor(1, dtype=torch.int64),
            )

        # 2. Passthrough bool cond output with max_iterations > 0 must clone the branch output
        # so higher_order.cond traces without input-to-output aliasing errors.
        pass_body = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[
                op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
                op(op="aten.lt.Scalar", args=[arg(value_slot=2), arg(int_val=2)]),
            ],
            output_slots=[3, 2],
        )
        pass_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="bounded_passthrough_cond",
                num_inputs=2,
                ops=[
                    op(
                        while_loop=worker_pb2.WhileLoopOp(
                            cond=worker_pb2.FunctionSubgraph(num_inputs=2, output_slots=[0]),
                            body=pass_body,
                            carried_slots=[0, 1],
                            invariant_slots=[],
                            max_iterations=3,
                        )
                    )
                ],
                output_slots=[2, 3],
            ),
            torch.device("cpu"),
        )
        pass_gm = worker_server._build_fx_graph_module(pass_fn)  # pyright: ignore[reportPrivateUsage]
        compiled_pass = torch.compile(pass_gm, backend="aot_eager", fullgraph=True)
        flag_out, step_out = compiled_pass(
            torch.tensor(True, dtype=torch.bool), torch.tensor(0, dtype=torch.int64)
        )
        torch.testing.assert_close(flag_out, torch.tensor(False, dtype=torch.bool))
        torch.testing.assert_close(step_out, torch.tensor(2, dtype=torch.int64))

        # 3. Non-bool scalar cond output with max_iterations > 0 must be rejected rather than
        # silently coerced to bool in eager FX, torch.compile, and OpenXLA CallFunction.
        int_cond = worker_pb2.FunctionSubgraph(
            num_inputs=2,
            ops=[op(op="aten.sub.Tensor", args=[arg(value_slot=1), arg(value_slot=0)])],
            output_slots=[2],
        )
        int_req = worker_pb2.DefineFunctionRequest(
            name="bounded_int_cond",
            num_inputs=2,
            ops=[
                op(
                    while_loop=worker_pb2.WhileLoopOp(
                        cond=int_cond,
                        body=idx_body,
                        carried_slots=[0],
                        invariant_slots=[1],
                        max_iterations=3,
                    )
                )
            ],
            output_slots=[2],
            compile=True,
        )
        int_fn = worker_server.compile_function(
            worker_pb2.DefineFunctionRequest(
                name="bounded_int_cond_cpu",
                num_inputs=2,
                ops=int_req.ops,
                output_slots=[2],
            ),
            torch.device("cpu"),
        )
        int_gm = worker_server._build_fx_graph_module(int_fn)  # pyright: ignore[reportPrivateUsage]
        with self.assertRaises(RuntimeError):
            int_gm(torch.tensor(0, dtype=torch.int64), torch.tensor(5, dtype=torch.int64))
        compiled_int = torch.compile(int_gm, backend="aot_eager", fullgraph=True)
        with self.assertRaises(Exception):
            compiled_int(torch.tensor(0, dtype=torch.int64), torch.tensor(5, dtype=torch.int64))

        stub_mod = self._make_xla_stub([])
        setattr(stub_mod, "sync", lambda wait=False: None)
        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _cpu_bytes(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            target = torch.device("cpu") if device.type == "xla" else device
            return orig_bytes_to_tensor(data, shape, dtype_name, target)

        def _fake_compile(mod: torch.nn.Module, **_kw: object) -> Callable[..., object]:
            return lambda *a: mod(*a)

        with (
            mock.patch.dict(sys.modules, {"torch_xla": stub_mod}),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_bytes),
            mock.patch.object(torch, "compile", side_effect=_fake_compile),
        ):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                int_req_xla = worker_pb2.DefineFunctionRequest()
                int_req_xla.CopyFrom(int_req)
                int_req_xla.session_id = sid
                h_fn = stub.DefineFunction(int_req_xla).handle
                h_step = self._put_tensor(stub, sid, torch.tensor(0, dtype=torch.int64))
                h_lim = self._put_tensor(stub, sid, torch.tensor(5, dtype=torch.int64))
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=h_fn, input_handles=[h_step, h_lim]
                        )
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    @staticmethod
    def _counter_while_loop_req(
        name: str,
        *,
        fixed_iterations: int = 0,
        lowering: worker_pb2.WhileLoopLowering = worker_pb2.WHILE_LOOP_LOWERING_UNSPECIFIED,
        compile_fn: bool = True,
    ) -> worker_pb2.DefineFunctionRequest:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        return worker_pb2.DefineFunctionRequest(
            name=name,
            num_inputs=4,
            ops=[op(while_loop=worker_pb2.WhileLoopOp(
                cond=worker_pb2.FunctionSubgraph(
                    num_inputs=4,
                    ops=[op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=2)])],
                    output_slots=[4],
                ),
                body=worker_pb2.FunctionSubgraph(
                    num_inputs=4,
                    ops=[
                        op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                        op(op="aten.add.Tensor", args=[arg(value_slot=1), arg(value_slot=3)]),
                    ],
                    output_slots=[4, 5],
                ),
                carried_slots=[0, 1],
                invariant_slots=[2, 3],
                fixed_iterations=fixed_iterations,
                lowering=lowering,
            ))],
            output_slots=[4, 5],
            compile=compile_fn,
        )

    def test_while_loop_fixed_iterations_scan_lowering(self) -> None:
        arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
        dev = torch.device("cpu")
        scan = worker_pb2.WHILE_LOOP_LOWERING_SCAN
        native = worker_pb2.WHILE_LOOP_LOWERING_NATIVE

        fn4 = worker_server.compile_function(
            self._counter_while_loop_req("scan4", fixed_iterations=4, lowering=scan, compile_fn=False), dev
        )
        fn3 = worker_server.compile_function(
            self._counter_while_loop_req("scan3", fixed_iterations=3, lowering=scan, compile_fn=False), dev
        )
        fn_nat = worker_server.compile_function(
            self._counter_while_loop_req("nat4", fixed_iterations=4, lowering=native, compile_fn=False), dev
        )
        fn_unspec = worker_server.compile_function(
            self._counter_while_loop_req("unspec4", fixed_iterations=4, compile_fn=False), dev
        )

        # Cache keys must distinguish fixed_iterations and lowering values.
        keys = {
            worker_server._compiled_graph_cache_key(fn, dev)  # pyright: ignore[reportPrivateUsage]
            for fn in (fn4, fn3, fn_nat, fn_unspec)
        }
        self.assertEqual(len(keys), 4)

        gm = worker_server._build_fx_graph_module(fn4)  # pyright: ignore[reportPrivateUsage]
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertIn(torch.ops.higher_order.scan, targets)
        self.assertNotIn(torch.ops.higher_order.while_loop, targets)

        # NATIVE and UNSPECIFIED emit higher_order.while_loop even when fixed_iterations > 0.
        for fn_wl in (fn_nat, fn_unspec):
            wl_targets = [
                n.target
                for n in worker_server._build_fx_graph_module(fn_wl).graph.nodes  # pyright: ignore[reportPrivateUsage]
                if n.op == "call_function"
            ]
            self.assertIn(torch.ops.higher_order.while_loop, wl_targets)
            self.assertNotIn(torch.ops.higher_order.scan, wl_targets)

        # Pass limit=1 (< fixed_iterations=4) to prove SCAN bypasses cond and runs 4 times.
        acc0 = torch.tensor([1.0, -2.0], dtype=torch.float32)
        delta = torch.tensor([0.5, 1.0], dtype=torch.float32)
        inputs = (torch.tensor(0, dtype=torch.int64), acc0, torch.tensor(1, dtype=torch.int64), delta)
        want_step = torch.tensor(4, dtype=torch.int64)
        want_acc = acc0 + 4.0 * delta

        eager_fx = gm(*inputs)
        compiled_fx = torch.compile(gm, backend="aot_eager", fullgraph=True)(*inputs)
        host_outs = fn4.execute([worker_memory.ResidentTensor(t) for t in inputs])
        for pair in (eager_fx, compiled_fx, tuple(o.tensor for o in host_outs)):
            self.assertEqual(len(pair), 2)
            torch.testing.assert_close(pair[0], want_step)
            torch.testing.assert_close(pair[1], want_acc)

        # Edge cases: no invariants, passthrough carried slot (input-output alias), and
        # duplicate carried output (output-output alias) must compile cleanly under scan.
        alias_req = worker_pb2.DefineFunctionRequest(
            name="scan_alias",
            num_inputs=3,
            ops=[op(while_loop=worker_pb2.WhileLoopOp(
                cond=worker_pb2.FunctionSubgraph(
                    num_inputs=3,
                    ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=0)])],
                    output_slots=[3],
                ),
                body=worker_pb2.FunctionSubgraph(
                    num_inputs=3,
                    ops=[op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=2)])],
                    # out[0]=step+2, out[1]=passthrough carried[1], out[2]=duplicate of out[0]
                    output_slots=[3, 1, 3],
                ),
                carried_slots=[0, 1, 2],
                invariant_slots=[],
                fixed_iterations=3,
                lowering=scan,
            ))],
            output_slots=[3, 4, 5],
            compile=False,
        )
        alias_fn = worker_server.compile_function(alias_req, dev)
        alias_gm = worker_server._build_fx_graph_module(alias_fn)  # pyright: ignore[reportPrivateUsage]
        alias_compiled = torch.compile(alias_gm, backend="aot_eager", fullgraph=True)
        a0, a1, a2 = (
            torch.tensor(1, dtype=torch.int64),
            torch.tensor([3.0, 4.0], dtype=torch.float32),
            torch.tensor(0, dtype=torch.int64),
        )
        out_alias = alias_compiled(a0, a1, a2)
        torch.testing.assert_close(out_alias[0], torch.tensor(7, dtype=torch.int64))
        torch.testing.assert_close(out_alias[1], a1)
        torch.testing.assert_close(out_alias[2], torch.tensor(7, dtype=torch.int64))

    def test_tpu_and_openxla_while_loop_lowering_modes(self) -> None:
        from torch._dynamo import exc as dynamo_exc

        acc0 = torch.tensor([1.0, -2.0], dtype=torch.float32)
        delta = torch.tensor([0.5, 1.0], dtype=torch.float32)
        dev = torch.device("cpu")
        subgraphs = worker_pb2.WHILE_LOOP_LOWERING_SUBGRAPHS
        scan = worker_pb2.WHILE_LOOP_LOWERING_SCAN
        native = worker_pb2.WHILE_LOOP_LOWERING_NATIVE

        def _run_and_assert(fn: worker_server._CompiledFunction, limit: int, want_iters: int) -> None:  # pyright: ignore[reportPrivateUsage]
            outs, _ = fn.execute_with_compile_info([
                worker_memory.ResidentTensor(torch.tensor(0, dtype=torch.int64)),
                worker_memory.ResidentTensor(acc0.clone()),
                worker_memory.ResidentTensor(torch.tensor(limit, dtype=torch.int64)),
                worker_memory.ResidentTensor(delta),
            ])
            torch.testing.assert_close(outs[0].tensor, torch.tensor(want_iters, dtype=torch.int64))
            torch.testing.assert_close(outs[1].tensor, acc0 + float(want_iters) * delta)

        for backend in ("tpu", "openxla"):
            with self.subTest(backend=backend):
                seen_codes: list[str] = []
                mode = ["ok"]
                ok = worker_stats.CompileOutcome(worker_stats.CompileStatus.COMPILED, backend)

                def _fake_compile(
                    mod: torch.nn.Module, *, backend: str = "inductor", **_kw: object
                ) -> Callable[..., object]:
                    gm = getattr(mod, "graph_module", None)
                    code = gm.code if isinstance(gm, torch.fx.GraphModule) else ""
                    seen_codes.append(code)
                    if mode[0] == "compile_fail":
                        raise RuntimeError("whole-graph compile failed")

                    def _wrapped(*args: object) -> object:
                        if mode[0] == "call_fail":
                            raise dynamo_exc.BackendCompilerFailed(
                                backend, RuntimeError("whole-graph first-call failed"), None
                            )
                        return mod(*args)

                    return _wrapped

                stub_mod = (
                    self._make_xla_stub([]) if backend == "openxla" else types.ModuleType("torch_tpu")
                )
                if backend == "openxla":
                    setattr(stub_mod, "sync", lambda wait=False: None)
                mod_key = "torch_xla" if backend == "openxla" else "torch_tpu"
                cache = worker_server._CompiledGraphCache()  # pyright: ignore[reportPrivateUsage]
                with (
                    mock.patch.dict(sys.modules, {mod_key: stub_mod}),
                    mock.patch.object(
                        worker_server, "_compile_backend_for_device", return_value=backend
                    ),
                    mock.patch.object(torch, "compile", side_effect=_fake_compile),
                ):
                    # 1. SUBGRAPHS compiles cond+body (or body-only with fixed_iterations > 0)
                    # individually without emitting higher_order.while_loop or scan.
                    fn_sub = worker_server.compile_function(
                        self._counter_while_loop_req("sub", lowering=subgraphs),
                        dev,
                        compiled_cache=cache,
                    )
                    _run_and_assert(fn_sub, limit=2, want_iters=2)
                    self.assertEqual(len(seen_codes), 2)
                    self.assertTrue(all("higher_order." not in c for c in seen_codes))
                    self.assertEqual(fn_sub.compile_outcome, ok)

                    seen_codes.clear()
                    fn_sub_fixed = worker_server.compile_function(
                        self._counter_while_loop_req(
                            "sub_fixed", fixed_iterations=4, lowering=subgraphs
                        ),
                        dev,
                        compiled_cache=cache,
                    )
                    _run_and_assert(fn_sub_fixed, limit=1, want_iters=4)
                    self.assertEqual(seen_codes, [])  # body reused from cache; cond skipped
                    self.assertEqual(fn_sub_fixed.compile_outcome, ok)

                    # 2. SCAN compiles whole-graph higher_order.scan and reports COMPILED.
                    fn_scan = worker_server.compile_function(
                        self._counter_while_loop_req("scan_ok", fixed_iterations=4, lowering=scan),
                        dev,
                        compiled_cache=cache,
                    )
                    _run_and_assert(fn_scan, limit=1, want_iters=4)
                    self.assertEqual(len(seen_codes), 1)
                    self.assertIn("higher_order.scan", seen_codes[0])
                    self.assertNotIn("higher_order.while_loop", seen_codes[0])
                    self.assertEqual(fn_scan.compile_outcome, ok)

                    # 3. SCAN and NATIVE failures report EAGER_FALLBACK honestly (compile and first-call).
                    created = [fn_sub, fn_sub_fixed, fn_scan]
                    for label, req, want_iters, fail_mode in (
                        ("scan_call_fail", self._counter_while_loop_req("sc_cf", fixed_iterations=5, lowering=scan), 5, "call_fail"),
                        ("scan_compile_fail", self._counter_while_loop_req("sc_ef", fixed_iterations=3, lowering=scan), 3, "compile_fail"),
                        ("native_call_fail", self._counter_while_loop_req("nat_cf", fixed_iterations=5, lowering=native), 1, "call_fail"),
                        ("native_compile_fail", self._counter_while_loop_req("nat_ef", fixed_iterations=3, lowering=native), 1, "compile_fail"),
                    ):
                        seen_codes.clear()
                        mode[0] = fail_mode
                        if fail_mode == "compile_fail":
                            with self.assertLogs("vxpu.worker_server", level="WARNING"):
                                fn_f = worker_server.compile_function(req, dev, compiled_cache=cache)
                            _run_and_assert(fn_f, limit=1, want_iters=want_iters)
                        else:
                            fn_f = worker_server.compile_function(req, dev, compiled_cache=cache)
                            with self.assertLogs("vxpu.worker_server", level="WARNING"):
                                _run_and_assert(fn_f, limit=1, want_iters=want_iters)
                            _run_and_assert(fn_f, limit=1, want_iters=want_iters)
                        created.append(fn_f)
                        want_hop = "higher_order.scan" if label.startswith("scan") else "higher_order.while_loop"
                        self.assertIn(want_hop, seen_codes[0], msg=label)
                        self.assertEqual(
                            fn_f.compile_outcome.status,
                            worker_stats.CompileStatus.EAGER_FALLBACK,
                            msg=label,
                        )
                        self.assertEqual(fn_f.compile_outcome.backend, backend, msg=label)
                        self.assertTrue(fn_f.compile_outcome.error, msg=label)

                    for fn in created:
                        fn.close()

        # Host-driven Inductor SUBGRAPHS with fixed_iterations > 0 skips unused cond and reports COMPILED.
        fn_cpu = worker_server.compile_function(
            self._counter_while_loop_req("cpu_sub_fixed", fixed_iterations=4, lowering=subgraphs), dev
        )
        _run_and_assert(fn_cpu, limit=1, want_iters=4)
        self.assertEqual(
            fn_cpu.compile_outcome,
            worker_stats.CompileOutcome(worker_stats.CompileStatus.COMPILED, "inductor"),
        )
        fn_cpu.close()

    def _put_tensor(
        self, stub: worker_pb2_grpc.TensorWorkerStub, sid: str, tensor: torch.Tensor
    ) -> int:
        return int(
            stub.PutTensor(
                worker_pb2.PutTensorRequest(
                    session_id=sid,
                    shape=list(tensor.shape),
                    dtype=worker_server.dtype_to_name(tensor.dtype),
                    data=worker_server.tensor_to_bytes(tensor),
                )
            ).tensor.handle
        )

    def _get_tensor(
        self, stub: worker_pb2_grpc.TensorWorkerStub, sid: str, handle: int
    ) -> torch.Tensor:
        resp = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
        return worker_server.bytes_to_tensor(
            resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu")
        )

    @contextlib.contextmanager
    def _xla_compiled_server(
        self, pkg_dir: str
    ) -> Generator[
        tuple[
            worker_pb2_grpc.TensorWorkerStub,
            worker_server.TensorWorkerServicer,
            list[bool],
            list[tuple[int, object, tuple[str | None, ...]]],
            list[str],
            object,
        ]
    ]:
        sync_calls: list[bool] = []
        spmd_marks: list[tuple[int, object, tuple[str | None, ...]]] = []
        compile_backends: list[str] = []
        fake_mesh = object()
        stub_xla = self._make_xla_stub(sync_calls)
        runtime_mod = types.ModuleType("torch_xla.runtime")
        setattr(runtime_mod, "is_spmd", lambda: True)
        spmd_mod = types.ModuleType("torch_xla.distributed.spmd")
        setattr(spmd_mod, "get_global_mesh", lambda: fake_mesh)

        def _mark_sharding(
            tensor: torch.Tensor, mesh: object, spec: tuple[str | None, ...]
        ) -> torch.Tensor:
            spmd_marks.append((id(tensor), mesh, spec))
            return tensor

        setattr(spmd_mod, "mark_sharding", _mark_sharding)
        dist_mod = types.ModuleType("torch_xla.distributed")
        setattr(dist_mod, "spmd", spmd_mod)
        setattr(stub_xla, "runtime", runtime_mod)
        setattr(stub_xla, "distributed", dist_mod)

        orig_bytes = worker_server.bytes_to_tensor
        orig_move = rehydrate.move_exported_program

        def _cpu_bytes(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            return orig_bytes(
                data, shape, dtype_name, torch.device("cpu") if device.type == "xla" else device
            )

        def _cpu_move(
            ep: torch.export.ExportedProgram, device: torch.device
        ) -> torch.export.ExportedProgram:
            return orig_move(ep, torch.device("cpu") if device.type == "xla" else device)

        def _fake_compile(
            mod: torch.nn.Module, *, backend: str = "inductor", **kwargs: object
        ) -> torch.nn.Module:
            del kwargs
            compile_backends.append(backend)
            return mod

        mods = {
            "torch_xla": stub_xla,
            "torch_xla.runtime": runtime_mod,
            "torch_xla.distributed": dist_mod,
            "torch_xla.distributed.spmd": spmd_mod,
        }
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_bytes),
            mock.patch.object(rehydrate, "move_exported_program", side_effect=_cpu_move),
            mock.patch.object(torch, "compile", side_effect=_fake_compile),
        ):
            server, servicer = worker_server.create_server(
                max_workers=2, device="tpu", keep_alive_s=0, package_dir=pkg_dir
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                yield (
                    worker_pb2_grpc.TensorWorkerStub(channel),
                    servicer,
                    sync_calls,
                    spmd_marks,
                    compile_backends,
                    fake_mesh,
                )
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_xla_load_compiled_function_mismatch_and_invalid_archives(self) -> None:
        class _Add(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1.0

        class _WithBuf(torch.nn.Module):
            buf: torch.Tensor

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.ones(2, 2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.buf

        with tempfile.TemporaryDirectory() as pkg_dir:
            torch.export.save(
                torch.export.export(_Add().eval(), (torch.zeros(2, 2),)),
                os.path.join(pkg_dir, "xla_add.pt2"),
            )
            meta_ep = torch.export.export(_WithBuf().eval(), (torch.zeros(2, 2),))
            meta_ep.state_dict["buf"] = torch.empty(2, 2, device="meta")
            torch.export.save(meta_ep, os.path.join(pkg_dir, "meta_state.pt2"))
            with zipfile.ZipFile(os.path.join(pkg_dir, "native_aoti.pt2"), "w") as zf:
                zf.writestr("native_aoti/data/aotinductor/model/model.wrapper.so", b"")
            with zipfile.ZipFile(os.path.join(pkg_dir, "bad_pkg.pt2"), "w") as zf:
                zf.writestr("bad_pkg/README.txt", "not a program")

            with self._xla_compiled_server(pkg_dir) as (stub, _, _, _, _, _):
                sids = {
                    dev: stub.CreateSession(worker_pb2.CreateSessionRequest(device=dev)).session_id
                    for dev in ("tpu", "cpu")
                }
                cases = [
                    ("tpu", "native_aoti", grpc.StatusCode.FAILED_PRECONDITION),
                    ("tpu", "bad_pkg", grpc.StatusCode.INVALID_ARGUMENT),
                    ("cpu", "xla_add", grpc.StatusCode.FAILED_PRECONDITION),
                    ("cpu", "bad_pkg", grpc.StatusCode.INVALID_ARGUMENT),
                ]
                with (
                    mock.patch.object(torch.export, "load", side_effect=AssertionError("must not load")),
                    mock.patch.object(
                        aoti, "load_package_loader", side_effect=AssertionError("must not dlopen")
                    ),
                ):
                    for dev, key, want_code in cases:
                        with self.subTest(device=dev, package_key=key):
                            with self.assertRaises(grpc.RpcError) as err:
                                stub.LoadCompiledFunction(
                                    worker_pb2.LoadCompiledFunctionRequest(
                                        session_id=sids[dev], package_key=key
                                    )
                                )
                            self.assertEqual(err.exception.code(), want_code)
                self.assertFalse(os.path.exists(os.path.join(pkg_dir, "bad_pkg.d")))

                # Meta state tensors fail fast with INVALID_ARGUMENT before run_decompositions.
                with mock.patch.object(
                    aoti, "mutated_user_input_indices", side_effect=AssertionError("must fail before decomp")
                ):
                    with self.assertRaises(grpc.RpcError) as meta_err:
                        stub.LoadCompiledFunction(
                            worker_pb2.LoadCompiledFunctionRequest(
                                session_id=sids["tpu"], package_key="meta_state"
                            )
                        )
                self.assertEqual(meta_err.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

    def test_xla_load_compiled_function_execution_and_read_only(self) -> None:
        class _XLAStep(torch.nn.Module):
            scale: torch.Tensor

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("scale", torch.tensor([2.0], dtype=torch.float32))

            def forward(
                self, x: torch.Tensor, w: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                y = torch.mm(x, w) * self.scale
                c1.add_(y)
                c2.add_(y * 0.5)
                return y, w.t()

        class _PureAdd(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x + y

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        w = torch.tensor([[1.0, 0.5], [-1.0, 2.0]], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as pkg_dir:
            torch.export.save(
                torch.export.export(_XLAStep().eval(), (x, w, torch.zeros(2, 2), torch.zeros(2, 2))),
                os.path.join(pkg_dir, "xla_step.pt2"),
            )
            torch.export.save(
                torch.export.export(_PureAdd().eval(), (x, w)),
                os.path.join(pkg_dir, "meta_mut.pt2"),
                extra_files={aoti.MUTATED_INPUTS_METADATA_KEY: "0"},
            )
            with self._xla_compiled_server(pkg_dir) as (
                stub, servicer, _, spmd_marks, compile_backends, fake_mesh
            ):
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                session = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
                with session.lock:
                    h_w = session.store_tensor(w.clone(), read_only=True).handle
                h_x = self._put_tensor(stub, sid, x)
                h_c1 = self._put_tensor(stub, sid, torch.zeros(2, 2))
                h_c2 = self._put_tensor(stub, sid, torch.zeros(2, 2))

                fn = stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(
                        session_id=sid, name="step_fn", package_key="xla_step"
                    )
                )
                self.assertEqual((fn.name, fn.num_inputs, fn.num_outputs), ("step_fn", 4, 2))
                self.assertEqual(compile_backends, ["openxla"])
                self.assertEqual([(m, s) for _, m, s in spmd_marks], [(fake_mesh, (None,))])
                shared_t = torch.ones(2, 2)
                self.assertEqual(xla_runtime.replicate_if_spmd([shared_t, shared_t]), 1)

                # Reject read-only input in mutated position before prepare_mutation runs.
                with mock.patch.object(
                    servicer.memory, "prepare_mutation", wraps=servicer.memory.prepare_mutation
                ) as prep_spy:
                    with self.assertRaises(grpc.RpcError) as ro_err:
                        stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_c1, h_w]
                            )
                        )
                    self.assertEqual(ro_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                    prep_spy.assert_not_called()

                out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_c1, h_c2]
                    )
                )
                self.assertEqual([o.read_only for o in out.outputs], [False, True])
                expected_y = torch.mm(x, w) * 2.0
                torch.testing.assert_close(self._get_tensor(stub, sid, out.outputs[0].handle), expected_y)
                torch.testing.assert_close(self._get_tensor(stub, sid, out.outputs[1].handle), w.t())
                torch.testing.assert_close(self._get_tensor(stub, sid, h_c1), expected_y)
                torch.testing.assert_close(self._get_tensor(stub, sid, h_c2), expected_y * 0.5)

                sum_op = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.add.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=out.outputs[0].handle),
                            worker_pb2.OpArg(tensor_handle=h_c1),
                        ],
                    )
                )
                torch.testing.assert_close(
                    self._get_tensor(stub, sid, sum_op.result.tensor.handle), expected_y * 2.0
                )

                # Local call_compiled_function_local and VXPU_MUTATED_INPUTS extra_file metadata work cleanly.
                local_handle = servicer.load_compiled_function_local(sid, pkg_dir, "meta_mut")
                local_out = servicer.call_compiled_function_local(sid, local_handle, (0, 0), [x, w])
                self.assertIsInstance(local_out, torch.Tensor)
                assert isinstance(local_out, torch.Tensor)
                torch.testing.assert_close(local_out, x + w)
                fn_meta = stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="meta_mut")
                )
                with self.assertRaises(grpc.RpcError) as meta_ro:
                    stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=fn_meta.handle, input_handles=[h_w, h_x]
                        )
                    )
                self.assertEqual(meta_ro.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

    def test_xla_load_compiled_function_vxpu_ops_and_cleanup(self) -> None:
        class _VxpuNorm(torch.nn.Module):
            def forward(
                self, x: torch.Tensor, res: torch.Tensor, w: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return ops.fused_add_rmsnorm(x, res, w, 1e-5)

        nx = torch.randn(1, 32, dtype=torch.bfloat16)
        nres = torch.randn(1, 32, dtype=torch.bfloat16)
        nw = torch.ones(32, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as pkg_dir:
            torch.export.save(
                torch.export.export(_VxpuNorm().eval(), (nx, nres, nw)),
                os.path.join(pkg_dir, "vxpu_norm.pt2"),
            )
            with self._xla_compiled_server(pkg_dir) as (stub, servicer, sync_calls, _, _, _):
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                with mock.patch.object(worker_server, "_vxpu_ops_loaded", False):
                    fn1 = stub.LoadCompiledFunction(
                        worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="vxpu_norm")
                    )
                stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="vxpu_norm")
                )
                h_nx = self._put_tensor(stub, sid, nx)
                h_nres = self._put_tensor(stub, sid, nres)
                h_nw = self._put_tensor(stub, sid, nw)
                out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn1.handle, input_handles=[h_nx, h_nres, h_nw]
                    )
                )
                want_y, want_r = _VxpuNorm()(nx, nres, nw)
                torch.testing.assert_close(self._get_tensor(stub, sid, out.outputs[0].handle), want_y)
                torch.testing.assert_close(self._get_tensor(stub, sid, out.outputs[1].handle), want_r)

                fn1_obj = servicer._sessions[sid].functions[int(fn1.handle)]  # pyright: ignore[reportPrivateUsage]
                freed = stub.FreeFunctions(
                    worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn1.handle])
                )
                self.assertEqual(freed.freed_count, 1)
                with self.assertRaises(RuntimeError):
                    fn1_obj.execute([])

                syncs_before = len(sync_calls)
                closed = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(closed.freed_functions, 1)
                self.assertEqual(sync_calls[syncs_before:], [False])

                sid2 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                fn3 = stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid2, package_key="vxpu_norm")
                )
                fn3_obj = servicer._sessions[sid2].functions[int(fn3.handle)]  # pyright: ignore[reportPrivateUsage]
                servicer.close()
                with self.assertRaises(RuntimeError):
                    fn3_obj.execute([])

    def test_xla_output_aliasing_matches_per_return_alias_sets(self) -> None:
        class _MixedAlias(torch.nn.Module):
            def forward(
                self,
                mut: torch.Tensor,
                ro: torch.Tensor,
                out_v: torch.Tensor,
                out_i: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                viewed = mut.view_as(ro)
                updated = mut.add_(ro)
                vals, idxs = torch.sort(ro, out=(out_v, out_i))
                return viewed, updated, vals, idxs, ro.t()

        ro = torch.tensor([[3.0, 1.0], [4.0, 2.0]], dtype=torch.float32)
        ep = torch.export.export(
            _MixedAlias().eval(),
            (torch.zeros(2, 2), ro, torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.int64)),
        )
        self.assertEqual(
            worker_server._output_input_aliases(ep),  # pyright: ignore[reportPrivateUsage]
            (frozenset({0}), frozenset({0}), frozenset({2}), frozenset({3}), frozenset({1})),
        )
        with tempfile.TemporaryDirectory() as pkg_dir:
            torch.export.save(ep, os.path.join(pkg_dir, "mixed_alias.pt2"))
            with self._xla_compiled_server(pkg_dir) as (stub, servicer, _, _, _, _):
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                session = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
                with session.lock:
                    h_ro = session.store_tensor(ro.clone(), read_only=True).handle
                h_mut = self._put_tensor(stub, sid, torch.zeros(2, 2))
                h_v = self._put_tensor(stub, sid, torch.zeros(2, 2))
                h_i = self._put_tensor(stub, sid, torch.zeros(2, 2, dtype=torch.int64))

                fn = stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="mixed_alias")
                )
                out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn.handle, input_handles=[h_mut, h_ro, h_v, h_i]
                    )
                )
                self.assertEqual([o.read_only for o in out.outputs], [False, False, False, False, True])

                # Mutable outputs written or viewed alongside a read-only operand stay mutable.
                stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.add_.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=out.outputs[1].handle),
                            worker_pb2.OpArg(tensor_handle=h_ro),
                        ],
                    )
                )
                stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.add_.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=out.outputs[2].handle),
                            worker_pb2.OpArg(tensor_handle=h_ro),
                        ],
                    )
                )
                # The view of the read-only operand stays read-only.
                with self.assertRaises(grpc.RpcError) as ro_err:
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.add_.Tensor",
                            args=[
                                worker_pb2.OpArg(tensor_handle=out.outputs[4].handle),
                                worker_pb2.OpArg(tensor_handle=h_ro),
                            ],
                        )
                    )
                self.assertEqual(ro_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

    @unittest.skipUnless(
        _has_torch and xla_runtime.is_torch_xla_available(),
        "requires torch_xla",
    )
    def test_xla_load_compiled_function_real_device(self) -> None:
        if xla_runtime.try_default_xla_device() is None:
            self.skipTest("no attached XLA/TPU device")

        class _AddStep(torch.nn.Module):
            def forward(
                self, x: torch.Tensor, w: torch.Tensor, cache: torch.Tensor
            ) -> torch.Tensor:
                y = torch.mm(x, w)
                cache.add_(y)
                return y

        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        w = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as pkg_dir:
            torch.export.save(
                torch.export.export(_AddStep().eval(), (x, w, torch.zeros(2, 2))),
                os.path.join(pkg_dir, "real_step.pt2"),
            )
            server, servicer = worker_server.create_server(
                max_workers=2, device="tpu", keep_alive_s=0, package_dir=pkg_dir
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu")).session_id
                h_x = self._put_tensor(stub, sid, x)
                h_w = self._put_tensor(stub, sid, w)
                h_c = self._put_tensor(stub, sid, torch.zeros(2, 2))
                fn = stub.LoadCompiledFunction(
                    worker_pb2.LoadCompiledFunctionRequest(session_id=sid, package_key="real_step")
                )
                out = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid, handle=fn.handle, input_handles=[h_x, h_w, h_c]
                    )
                )
                torch.testing.assert_close(self._get_tensor(stub, sid, out.outputs[0].handle), torch.mm(x, w))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_xla_spmd_session_and_handle_sharding(self) -> None:
        from . import xla_serving_test

        events: list[str] = []
        fake_modules, _, _, fake_spmd = xla_serving_test.make_fake_spmd_modules(
            chip_count=4, events=events, device_type="xla"
        )
        orig_bytes_to_tensor = worker_server.bytes_to_tensor

        def _cpu_backed(
            data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
        ) -> torch.Tensor:
            return orig_bytes_to_tensor(
                data, shape, dtype_name, torch.device("cpu") if device.type == "xla" else device
            )

        with (
            tempfile.TemporaryDirectory() as pkg_dir,
            mock.patch.dict(sys.modules, fake_modules),
            mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_cpu_backed),
        ):
            server, servicer = worker_server.create_server(
                max_workers=2, device="tpu", keep_alive_s=0, package_dir=pkg_dir
            )
            # Starting a TPU worker must defer torch_xla.device() and still report normalized xla:N.
            self.assertEqual(events, [])
            self.assertEqual(servicer.default_device_label, "xla:0")
            with mock.patch.object(torch.cuda, "is_available", return_value=False):
                for raw_spec, want_label in (
                    ("", "xla:0"),
                    ("   ", "xla:0"),
                    ("tpu", "xla:0"),
                    ("XLA", "xla:0"),
                    (" tpu:2 ", "xla:2"),
                    ("XLA:3", "xla:3"),
                ):
                    probe = worker_server.TensorWorkerServicer(default_device=raw_spec, keep_alive_s=0)
                    try:
                        self.assertEqual(probe.default_device_label, want_label)
                    finally:
                        probe.close()
            self.assertEqual(events, [])
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                mesh = worker_pb2.MeshSpec(shape=[2, 2], axes=["data", "model"])

                # Status polls before the first session must not initialize PJRT and must match xla:0.
                pre_status = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                self.assertEqual(pre_status.device, "xla:0")
                self.assertEqual(events, [])

                # Invalid or non-zero devices fail before mutating process-global SPMD state.
                for bad_dev in ("cpu", "tpu:abc", "tpu:-1", "tpu:1"):
                    with self.assertRaises(grpc.RpcError) as err:
                        stub.CreateSession(worker_pb2.CreateSessionRequest(device=bad_dev, mesh=mesh))
                    self.assertEqual(err.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
                self.assertEqual(events, [])
                self.assertEqual(fake_spmd.meshes, [])

                # Empty device uses deferred TPU default and activates SPMD before torch_xla.device().
                sess = stub.CreateSession(worker_pb2.CreateSessionRequest(mesh=mesh))
                self.assertEqual(sess.device, "xla:0")
                self.assertEqual((list(sess.mesh.shape), list(sess.mesh.axes)), ([2, 2], ["data", "model"]))
                self.assertEqual(events, ["use_spmd", "device"])
                self.assertEqual(len(fake_spmd.meshes), 1)
                self.assertEqual(
                    stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest()).device, "xla:0"
                )

                # Overlapping session with identical mesh reuses it; conflicting mesh is rejected.
                sess2 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu:0", mesh=mesh))
                self.assertEqual(len(fake_spmd.meshes), 1)
                mesh_1d = worker_pb2.MeshSpec(shape=[4], axes=["model"])
                with self.assertRaises(grpc.RpcError) as conflict:
                    stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu", mesh=mesh_1d))
                self.assertEqual(conflict.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                # PutTensor shards on upload; ShardTensor clears prior sharding before re-sharding.
                w_bytes = struct.pack("<16f", *range(16))
                put = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sess.session_id,
                        shape=[4, 4],
                        dtype="float32",
                        data=w_bytes,
                        partition_spec=["model", ""],
                    )
                )
                self.assertEqual(fake_spmd.marks[-1][2], ("model", None))
                self.assertEqual(fake_spmd.clears, [])

                sh = stub.ShardTensor(
                    worker_pb2.ShardTensorRequest(
                        session_id=sess.session_id,
                        handle=put.tensor.handle,
                        partition_spec=["data", "model"],
                    )
                )
                self.assertEqual(sh.tensor.handle, put.tensor.handle)
                self.assertEqual(len(fake_spmd.clears), 1)
                self.assertEqual(fake_spmd.marks[-1][2], ("data", "model"))

                # Shared read-only weights detach zero-copy when sole-referenced and reject
                # sharding with FAILED_PRECONDITION when referenced by multiple handles.
                with tempfile.TemporaryDirectory() as blob_dir:
                    blob_path = os.path.join(blob_dir, "w.bin")
                    with open(blob_path, "wb") as f:
                        f.write(w_bytes)
                    src = worker_memory.WeightSource(
                        blob_sha256="a" * 64,
                        blob_path=blob_path,
                        tensor_name="w",
                        data_offset=0,
                        nbytes=len(w_bytes),
                        shape=(4, 4),
                        dtype=torch.float32,
                    )
                    servicer.memory.store_shared_weight(sess.session_id, 901, src, torch.device("cpu"))
                    orig_tid = id(servicer.memory.get_resident(sess.session_id, 901))
                    self.assertEqual(servicer.memory.stats().shared_device_weights, 1)

                    # Invalid partition_spec fails before detaching the shared weight.
                    with self.assertRaises(grpc.RpcError) as bad_spec:
                        stub.ShardTensor(
                            worker_pb2.ShardTensorRequest(
                                session_id=sess.session_id,
                                handle=901,
                                partition_spec=["unknown", ""],
                            )
                        )
                    self.assertEqual(bad_spec.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
                    self.assertEqual(servicer.memory.stats().shared_device_weights, 1)

                    # Sole reference detaches zero-copy and removes the weight from the shared table.
                    ro_sh = stub.ShardTensor(
                        worker_pb2.ShardTensorRequest(
                            session_id=sess.session_id,
                            handle=901,
                            partition_spec=["model", ""],
                        )
                    )
                    self.assertTrue(ro_sh.tensor.read_only)
                    self.assertEqual(fake_spmd.marks[-1][0], orig_tid)
                    self.assertEqual(fake_spmd.marks[-1][2], ("model", None))
                    self.assertEqual(servicer.memory.stats().shared_device_weights, 0)

                    # A later load allocates a fresh unsharded shared weight instead of reusing the
                    # detached sharded tensor, and sharding a multi-reference handle is rejected.
                    servicer.memory.store_shared_weight(sess.session_id, 902, src, torch.device("cpu"))
                    servicer.memory.store_shared_weight(sess2.session_id, 903, src, torch.device("cpu"))
                    shared_tid = id(servicer.memory.get_resident(sess.session_id, 902))
                    self.assertNotEqual(shared_tid, orig_tid)
                    self.assertEqual(servicer.memory.stats().shared_device_weights, 1)
                    marks_before = len(fake_spmd.marks)
                    with self.assertRaises(grpc.RpcError) as shared_err:
                        stub.ShardTensor(
                            worker_pb2.ShardTensorRequest(
                                session_id=sess.session_id,
                                handle=902,
                                partition_spec=["model", ""],
                            )
                        )
                    self.assertEqual(shared_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                    self.assertEqual(len(fake_spmd.marks), marks_before)
                    self.assertEqual(servicer.memory.stats().shared_device_weights, 1)

                    # Passthrough CallFunction + free_handles and XLA view aliases (storage_key=None)
                    # must also be blocked while the shared weight or alias remains live.
                    with mock.patch.object(worker_memory, "storage_key", return_value=None):
                        pass_fn = stub.DefineFunction(
                            worker_pb2.DefineFunctionRequest(
                                session_id=sess.session_id,
                                name="id",
                                num_inputs=1,
                                output_slots=[0],
                            )
                        ).handle
                        orig_free_handles = servicer.memory.free_handles
                        checked_after_free = False

                        def _free_and_check_alias(sid: str, handles: Sequence[int]) -> int:
                            nonlocal checked_after_free
                            freed = orig_free_handles(sid, handles)
                            if sid == sess.session_id and 902 in handles:
                                with self.assertRaises(worker_memory.SharedHandleError):
                                    servicer.memory.detach_shared_handle(sess2.session_id, 903)
                                checked_after_free = True
                            return freed

                        with mock.patch.object(
                            servicer.memory, "free_handles", side_effect=_free_and_check_alias
                        ):
                            pass_h = stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=sess.session_id,
                                    handle=pass_fn,
                                    input_handles=[902],
                                    free_handles=[902],
                                )
                            ).outputs[0].handle
                        self.assertTrue(checked_after_free)
                        with self.assertRaises(grpc.RpcError) as alias_err:
                            stub.ShardTensor(
                                worker_pb2.ShardTensorRequest(
                                    session_id=sess.session_id,
                                    handle=pass_h,
                                    partition_spec=["model", ""],
                                )
                            )
                        self.assertEqual(alias_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                        # Free sess's passthrough so sess2's 903 is the sole shared ref, then create
                        # an XLA-like view (distinct Tensor object, storage_key=None) on 903.
                        stub.FreeTensors(
                            worker_pb2.FreeTensorsRequest(session_id=sess.session_id, handles=[pass_h])
                        )
                        view_h = stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=sess2.session_id,
                                op="aten.view.default",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=903),
                                    worker_pb2.OpArg(
                                        sequence_val=worker_pb2.OpArgList(
                                            items=[
                                                worker_pb2.OpArg(int_val=2),
                                                worker_pb2.OpArg(int_val=8),
                                            ]
                                        )
                                    ),
                                ],
                            )
                        ).result.tensor.handle
                        for target_h in (903, view_h):
                            with self.assertRaises(grpc.RpcError) as view_err:
                                stub.ShardTensor(
                                    worker_pb2.ShardTensorRequest(
                                        session_id=sess2.session_id,
                                        handle=target_h,
                                        partition_spec=["model", ""],
                                    )
                                )
                            self.assertEqual(view_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                        # Freeing the view allows detaching and sharding 903, plus re-sharding it.
                        stub.FreeTensors(
                            worker_pb2.FreeTensorsRequest(session_id=sess2.session_id, handles=[view_h])
                        )

                        # Compiled XLA package aliased outputs must also carry shared-weight
                        # provenance when storage_key is None.
                        class _ViewPkg(torch.nn.Module):
                            def forward(self, x: torch.Tensor) -> torch.Tensor:
                                return x.view(2, 8)

                        torch.export.save(
                            torch.export.export(_ViewPkg().eval(), (torch.zeros(4, 4),)),
                            os.path.join(pkg_dir, "view_pkg.pt2"),
                        )
                        orig_move = rehydrate.move_exported_program

                        def _cpu_move(
                            ep: torch.export.ExportedProgram, dev: torch.device
                        ) -> torch.export.ExportedProgram:
                            return orig_move(ep, torch.device("cpu") if dev.type == "xla" else dev)

                        def _noop_compile(mod: torch.nn.Module, **kwargs: object) -> torch.nn.Module:
                            del kwargs
                            return mod

                        with (
                            mock.patch.object(
                                rehydrate, "move_exported_program", side_effect=_cpu_move
                            ),
                            mock.patch.object(torch, "compile", side_effect=_noop_compile),
                        ):
                            pkg_fn_h = stub.LoadCompiledFunction(
                                worker_pb2.LoadCompiledFunctionRequest(
                                    session_id=sess2.session_id, package_key="view_pkg"
                                )
                            ).handle
                            pkg_h = stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=sess2.session_id,
                                    handle=pkg_fn_h,
                                    input_handles=[903],
                                )
                            ).outputs[0].handle
                        for target_h in (903, pkg_h):
                            with self.assertRaises(grpc.RpcError) as pkg_err:
                                stub.ShardTensor(
                                    worker_pb2.ShardTensorRequest(
                                        session_id=sess2.session_id,
                                        handle=target_h,
                                        partition_spec=["model", ""],
                                    )
                                )
                            self.assertEqual(pkg_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                        stub.FreeTensors(
                            worker_pb2.FreeTensorsRequest(session_id=sess2.session_id, handles=[pkg_h])
                        )

                        stub.ShardTensor(
                            worker_pb2.ShardTensorRequest(
                                session_id=sess2.session_id,
                                handle=903,
                                partition_spec=["model", ""],
                            )
                        )
                        stub.ShardTensor(
                            worker_pb2.ShardTensorRequest(
                                session_id=sess2.session_id,
                                handle=903,
                                partition_spec=["data", "model"],
                            )
                        )

                # Protected engine-managed handles cannot be re-sharded via ShardTensor.
                prot_h = servicer.register_tensor(
                    sess.session_id, torch.zeros((4, 4)), read_only=True, protect=True
                )
                with self.assertRaises(grpc.RpcError) as prot_err:
                    stub.ShardTensor(
                        worker_pb2.ShardTensorRequest(
                            session_id=sess.session_id,
                            handle=prot_h,
                            partition_spec=["model", ""],
                        )
                    )
                self.assertEqual(prot_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                self.assertIn("cannot shard engine-managed", prot_err.exception.details() or "")

                # Once active SPMD sessions close, a new session may switch the global mesh.
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sess.session_id))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sess2.session_id))
                sess3 = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu", mesh=mesh_1d))
                self.assertEqual(list(sess3.mesh.shape), [4])
                self.assertEqual(len(fake_spmd.meshes), 2)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_xla_one_way_spmd_mode_enforcement(self) -> None:
        from . import xla_serving_test

        # Case 1: failed chip-count activation still locks the worker into SPMD mode,
        # rejects non-SPMD XLA sessions, allows CPU sessions, and allows retrying a valid mesh.
        fake_modules, _, _, _ = xla_serving_test.make_fake_spmd_modules(
            chip_count=4, device_type="xla"
        )
        with mock.patch.dict(sys.modules, fake_modules):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                with self.assertRaises(grpc.RpcError) as mismatch:
                    stub.CreateSession(
                        worker_pb2.CreateSessionRequest(
                            device="tpu",
                            mesh=worker_pb2.MeshSpec(shape=[8], axes=["model"]),
                        )
                    )
                self.assertEqual(mismatch.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                with self.assertRaises(grpc.RpcError) as non_spmd:
                    stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu"))
                self.assertEqual(non_spmd.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                cpu_sess = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"))
                self.assertEqual(cpu_sess.device, "cpu")

                ok_spmd = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(
                        device="tpu",
                        mesh=worker_pb2.MeshSpec(shape=[4], axes=["model"]),
                    )
                )
                self.assertEqual(list(ok_spmd.mesh.shape), [4])
                with self.assertRaises(RuntimeError):
                    servicer.open_session("tpu", managed=True)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

        # Case 2: once PJRT initializes in non-SPMD mode, SPMD mesh requests are rejected.
        fake_modules2, _, _, fake_spmd2 = xla_serving_test.make_fake_spmd_modules(
            chip_count=4, device_type="xla"
        )
        with mock.patch.dict(sys.modules, fake_modules2):
            server, servicer = worker_server.create_server(max_workers=2, device="tpu", keep_alive_s=0)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                plain = stub.CreateSession(worker_pb2.CreateSessionRequest(device="tpu"))
                self.assertEqual(plain.device, "xla:0")
                with self.assertRaises(grpc.RpcError) as spmd_err:
                    stub.CreateSession(
                        worker_pb2.CreateSessionRequest(
                            device="tpu",
                            mesh=worker_pb2.MeshSpec(shape=[4], axes=["model"]),
                        )
                    )
                self.assertEqual(spmd_err.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                self.assertEqual(fake_spmd2.meshes, [])
                from . import xla_runtime

                dummy_mesh = xla_runtime.SPMDMesh(
                    mesh=None, mesh_shape=(4,), mesh_axes=("model",), _spmd=fake_spmd2
                )
                with self.assertRaises(RuntimeError):
                    servicer.open_session("tpu", managed=True, spmd=dummy_mesh)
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
                self.assertTrue(sess.HasField("device_properties"))
                dev = torch.device(sess.device)
                get_props: Callable[[torch.device], object] = getattr(
                    torch.cuda, "get_device_properties"
                )
                cuda_props = get_props(dev)
                dp = sess.device_properties
                self.assertEqual(dp.name, getattr(cuda_props, "name"))
                self.assertEqual((dp.major, dp.minor), torch.cuda.get_device_capability(dev))
                self.assertEqual(dp.total_memory_bytes, getattr(cuda_props, "total_memory"))
                self.assertGreater(dp.free_memory_bytes, 0)
                self.assertLessEqual(dp.free_memory_bytes, dp.total_memory_bytes)
                self.assertEqual(dp.multi_processor_count, getattr(cuda_props, "multi_processor_count"))
                self.assertEqual(dp.memory_bus_width_bits, getattr(cuda_props, "memory_bus_width", 0))
                self.assertEqual(dp.l2_cache_size_bytes, getattr(cuda_props, "L2_cache_size", 0))
                self.assertEqual(dp.warp_size, getattr(cuda_props, "warp_size", 0))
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

                stats = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
                self.assertEqual(stats.live_tensors, 3)
                self.assertEqual(stats.live_functions, 1)
                self.assertEqual(
                    {t.tier: (t.handle_count, t.bytes) for t in stats.tiers}["device"],
                    (3, 3 * tensor_bytes),
                )
                self.assertEqual(len(stats.functions), 1)
                self.assertEqual((stats.functions[0].name, stats.functions[0].call_count), ("cuda_chain", 1))
                self.assertGreater(stats.functions[0].total_ms, 0.0)
                repeat = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
                self.assertEqual(repeat.functions[0].total_ms, stats.functions[0].total_ms)

                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 3)
                self.assertEqual(close_resp.freed_functions, 1)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

        def test_cuda_define_function_prologue_fusion(self) -> None:
            """Verifies CUDA DefineFunction compiles cast+scale+matmul with prologue_fusion=True."""
            from torch._inductor import (
                config as inductor_config,
                graph as inductor_graph,
                utils as inductor_utils,
            )

            prev_prologue = inductor_config.prologue_fusion
            base_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_PROLOGUE_FUSION")
            }
            observed: list[bool] = []
            orig_run = inductor_graph.GraphLowering.run

            def spy_run(
                self_graph: inductor_graph.GraphLowering, *args: object, **kwargs: object
            ) -> object:
                observed.append(bool(inductor_config.prologue_fusion))
                return orig_run(self_graph, *args, **kwargs)  # pyright: ignore[reportArgumentType]

            with tempfile.TemporaryDirectory(prefix="vxpu-cuda-prologue-") as td:
                server, servicer = worker_server.create_server(
                    max_workers=2, device="cuda", keep_alive_s=0, inductor_cache_dir=td
                )
                port = server.add_insecure_port("127.0.0.1:0")
                server.start()
                channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                try:
                    stub = worker_pb2_grpc.TensorWorkerStub(channel)
                    sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda")).session_id

                    gen = torch.Generator().manual_seed(7)
                    x = torch.randn((16, 128), generator=gen, dtype=torch.bfloat16)
                    w_q = torch.randn((128, 64), generator=gen, dtype=torch.float32).clamp(-4.0, 4.0).to(
                        torch.float8_e4m3fn
                    )
                    scale = (torch.rand((1, 64), generator=gen, dtype=torch.float32) * 0.5 + 0.25).to(
                        torch.bfloat16
                    )

                    def put(t: torch.Tensor) -> int:
                        return stub.PutTensor(
                            worker_pb2.PutTensorRequest(
                                session_id=sid,
                                shape=list(t.shape),
                                dtype=worker_server.dtype_to_name(t.dtype),
                                data=worker_server.tensor_to_bytes(t),
                            )
                        ).tensor.handle

                    h_x, h_w, h_s = put(x), put(w_q), put(scale)
                    ops = [
                        worker_pb2.FunctionOp(
                            op="aten._to_copy.default",
                            args=[worker_pb2.OpArg(value_slot=1)],
                            kwargs=[
                                worker_pb2.NamedOpArg(
                                    name="dtype", value=worker_pb2.OpArg(dtype_val="bfloat16")
                                )
                            ],
                        ),
                        worker_pb2.FunctionOp(
                            op="aten.mul.Tensor",
                            args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(value_slot=2)],
                        ),
                        worker_pb2.FunctionOp(
                            op="aten.mm.default",
                            args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=4)],
                        ),
                    ]

                    eager_fn = stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="fp8_dequant_mm_eager",
                            num_inputs=3,
                            ops=ops,
                            output_slots=[5],
                            compile=False,
                        )
                    ).handle

                    with (
                        mock.patch.dict(os.environ, base_env, clear=True),
                        mock.patch.object(inductor_graph.GraphLowering, "run", spy_run),
                    ):
                        torch.compiler.reset()
                        inductor_utils.clear_caches()
                        inductor_config.prologue_fusion = False

                        compiled_fn = stub.DefineFunction(
                            worker_pb2.DefineFunctionRequest(
                                session_id=sid,
                                name="fp8_dequant_mm_compiled",
                                num_inputs=3,
                                ops=ops,
                                output_slots=[5],
                                compile=True,
                            )
                        ).handle
                        self.assertFalse(inductor_config.prologue_fusion)

                        eager_out_h = stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid, handle=eager_fn, input_handles=[h_x, h_w, h_s]
                            )
                        ).outputs[0].handle
                        compiled_out_h = stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid, handle=compiled_fn, input_handles=[h_x, h_w, h_s]
                            )
                        ).outputs[0].handle

                    self.assertEqual(observed, [True])

                    def fetch(handle: int) -> torch.Tensor:
                        got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
                        return worker_server.bytes_to_tensor(
                            got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
                        )

                    torch.testing.assert_close(
                        fetch(compiled_out_h), fetch(eager_out_h), rtol=1e-2, atol=1e-2
                    )
                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                finally:
                    inductor_config.prologue_fusion = prev_prologue
                    torch.compiler.reset()
                    inductor_utils.clear_caches()
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()

        def test_define_function_persistent_aoti_package_cache_cuda(self) -> None:
            scale_ops = [
                worker_pb2.FunctionOp(
                    op="aten.mul.Scalar",
                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=3.5)],
                ),
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[worker_pb2.OpArg(value_slot=1), worker_pb2.OpArg(float_val=2.0)],
                ),
            ]
            with tempfile.TemporaryDirectory(prefix="vxpu-define-aoti-cuda-") as td:
                pkg_dir = os.path.join(td, "packages")
                aoti_dir = os.path.join(pkg_dir, "define_aoti")
                x1 = torch.tensor([1.0, -2.0, 4.0], dtype=torch.float32)
                x2 = torch.tensor([0.5, 3.0, -1.5], dtype=torch.float32)
                aoti_env = dict(os.environ, VXPU_WORKER_DEFINE_AOTI="sync")

                with (
                    mock.patch.dict(os.environ, aoti_env, clear=True),
                    mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                ):
                    outs1 = TestWorkerServicerGRPC._run_define_aoti_calls(  # pyright: ignore[reportPrivateUsage]
                        pkg_dir, scale_ops, [2], [x1, x2], name="cuda_scale", device_str="cuda"
                    )
                    torch.testing.assert_close(outs1[0], x1 * 3.5 + 2.0)
                    torch.testing.assert_close(outs1[1], x2 * 3.5 + 2.0)
                    self.assertEqual(comp_spy.call_count, 1)
                    self.assertEqual(len([f for f in os.listdir(aoti_dir) if f.endswith(".pt2")]), 1)

                with (
                    mock.patch.dict(os.environ, aoti_env, clear=True),
                    mock.patch.object(torch.export, "export", wraps=torch.export.export) as exp_spy,
                    mock.patch.object(aoti, "compile_package", wraps=aoti.compile_package) as comp_spy,
                ):
                    outs2 = TestWorkerServicerGRPC._run_define_aoti_calls(  # pyright: ignore[reportPrivateUsage]
                        pkg_dir, scale_ops, [2], [x2], name="cuda_scale", device_str="cuda"
                    )
                    torch.testing.assert_close(outs2[0], x2 * 3.5 + 2.0)
                    self.assertEqual((exp_spy.call_count, comp_spy.call_count), (0, 0))

        @staticmethod
        def _put_tensor(
            stub: worker_pb2_grpc.TensorWorkerStub, sid: str, t: torch.Tensor
        ) -> int:
            return int(
                stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=sid,
                        shape=list(t.shape),
                        dtype=worker_server.dtype_to_name(t.dtype),
                        data=worker_server.tensor_to_bytes(t),
                    )
                ).tensor.handle
            )

        @staticmethod
        def _get_tensor(
            stub: worker_pb2_grpc.TensorWorkerStub, sid: str, handle: int
        ) -> torch.Tensor:
            resp = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
            return worker_server.bytes_to_tensor(
                resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu")
            )

        def _run_reduce_overhead_kv_cuda(self, *, use_aoti: bool) -> None:
            from torch._dynamo.utils import counters
            import torch._inductor.utils as inductor_utils

            with tempfile.TemporaryDirectory(prefix="vxpu-reduce-overhead-cuda-") as td:
                env = dict(os.environ)
                if use_aoti:
                    env["VXPU_WORKER_DEFINE_AOTI"] = "sync"
                else:
                    env["VXPU_WORKER_DEFINE_AOTI"] = "0"
                with mock.patch.dict(os.environ, env, clear=True):
                    server, servicer = worker_server.create_server(
                        max_workers=2, device="cuda", keep_alive_s=0, package_dir=td
                    )
                    port = server.add_insecure_port("127.0.0.1:0")
                    server.start()
                    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                    try:
                        torch.compiler.reset()
                        inductor_utils.clear_caches()
                        counters.clear()

                        stub = worker_pb2_grpc.TensorWorkerStub(channel)
                        sid = stub.CreateSession(
                            worker_pb2.CreateSessionRequest(device="cuda")
                        ).session_id

                        # slot 0: kv_cache (mutated), slots 1..2: (pos, new_kv), slot 3: weight.
                        op_arg = worker_pb2.OpArg
                        kv_ops = [
                            worker_pb2.FunctionOp(
                                op="aten.index_copy_.default",
                                args=[
                                    op_arg(value_slot=0),
                                    op_arg(int_val=2),
                                    op_arg(value_slot=1),
                                    op_arg(value_slot=2),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.sum.dim_IntList",
                                args=[
                                    op_arg(value_slot=4),
                                    op_arg(
                                        sequence_val=worker_pb2.OpArgList(items=[op_arg(int_val=2)])
                                    ),
                                ],
                            ),
                            worker_pb2.FunctionOp(
                                op="aten.matmul.default",
                                args=[op_arg(value_slot=5), op_arg(value_slot=3)],
                            ),
                        ]
                        fn_resp = stub.DefineFunction(
                            worker_pb2.DefineFunctionRequest(
                                session_id=sid,
                                name="static_kv_step",
                                num_inputs=4,
                                ops=kv_ops,
                                output_slots=[6],
                                compile=True,
                                compile_mode="reduce-overhead",
                            )
                        )
                        sess = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
                        compiled_fn = sess.functions[fn_resp.handle]
                        assert isinstance(compiled_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                        assert compiled_fn._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                        self.assertTrue(compiled_fn._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]
                        if use_aoti:
                            self.assertNotEqual(compiled_fn._compiled_entry.define_aoti_dir, "")  # pyright: ignore[reportPrivateUsage]
                        else:
                            self.assertEqual(compiled_fn._compiled_entry.define_aoti_dir, "")  # pyright: ignore[reportPrivateUsage]

                        gen = torch.Generator().manual_seed(0)
                        kv_ref = torch.zeros((1, 4, 8, 4), dtype=torch.float32)
                        w_ref = torch.randn((4, 4), dtype=torch.float32, generator=gen)
                        h_kv = self._put_tensor(stub, sid, kv_ref)
                        h_w = self._put_tensor(stub, sid, w_ref)

                        def _run_steps(steps: Sequence[int]) -> None:
                            retained: list[tuple[int, torch.Tensor]] = []
                            for step in steps:
                                pos = torch.tensor([step], dtype=torch.int64)
                                new_kv = torch.randn((1, 4, 1, 4), dtype=torch.float32, generator=gen)
                                kv_ref.index_copy_(2, pos, new_kv)
                                want = kv_ref.sum(dim=2) @ w_ref
                                h_pos = self._put_tensor(stub, sid, pos)
                                h_new = self._put_tensor(stub, sid, new_kv)
                                resp = stub.CallFunction(
                                    worker_pb2.CallFunctionRequest(
                                        session_id=sid,
                                        handle=fn_resp.handle,
                                        input_handles=[h_kv, h_pos, h_new, h_w],
                                        free_handles=[h_pos, h_new],
                                    )
                                )
                                retained.append((int(resp.outputs[0].handle), want))
                            for h_out, want in retained:
                                torch.testing.assert_close(
                                    self._get_tensor(stub, sid, h_out), want, atol=1e-4, rtol=1e-4
                                )

                        _run_steps(range(5))
                        torch.testing.assert_close(
                            self._get_tensor(stub, sid, h_kv), kv_ref, atol=1e-5, rtol=1e-5
                        )
                        if use_aoti:
                            self.assertEqual(compiled_fn.compile_outcome.backend, "aoti")
                            self.assertEqual(len(compiled_fn._compiled_entry.aoti_packages), 1)  # pyright: ignore[reportPrivateUsage]
                            self.assertEqual(len(compiled_fn._aoti_cudagraphs._states), 1)  # pyright: ignore[reportPrivateUsage]
                            # Replacing KV cache triggers clean re-capture without stale pointer reads.
                            kv_ref = torch.zeros((1, 4, 8, 4), dtype=torch.float32)
                            h_kv = self._put_tensor(stub, sid, kv_ref)
                            _run_steps((0, 1))
                            torch.testing.assert_close(
                                self._get_tensor(stub, sid, h_kv), kv_ref, atol=1e-5, rtol=1e-5
                            )
                        else:
                            self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                    finally:
                        torch.compiler.reset()
                        inductor_utils.clear_caches()
                        channel.close()
                        server.stop(grace=1)
                        servicer.close()

        def test_define_function_reduce_overhead_cudagraph_parity_and_liveness(self) -> None:
            self._run_reduce_overhead_kv_cuda(use_aoti=False)

        def test_define_function_reduce_overhead_aoti_cudagraph_cuda(self) -> None:
            self._run_reduce_overhead_kv_cuda(use_aoti=True)

        def test_define_function_reduce_overhead_persistent_inputs_cudagraph_cuda(self) -> None:
            from torch._dynamo.utils import counters
            import torch._inductor.utils as inductor_utils

            server, servicer = worker_server.create_server(
                max_workers=2, device="cuda", keep_alive_s=0
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda")).session_id

                # slot 0: kv_cache (mutated), slots 1..2: transient (pos, new_kv),
                # slots 3..18: 8 persistent non-read_only LoRA (a, b) PutTensor weight pairs.
                num_pairs, op_arg, fn_op = 8, worker_pb2.OpArg, worker_pb2.FunctionOp
                num_weights, num_inputs = num_pairs * 2, 3 + num_pairs * 2
                dim2 = op_arg(sequence_val=worker_pb2.OpArgList(items=[op_arg(int_val=2)]))
                ops: list[worker_pb2.FunctionOp] = [
                    fn_op(
                        op="aten.index_copy_.default",
                        args=[op_arg(value_slot=0), op_arg(int_val=2), op_arg(value_slot=1), op_arg(value_slot=2)],
                    ),
                    fn_op(op="aten.sum.dim_IntList", args=[op_arg(value_slot=num_inputs), dim2]),
                ]
                base_slot = acc_slot = num_inputs + 1
                next_slot = base_slot + 1
                for p in range(num_pairs):
                    a_slot = 3 + p * 2
                    ops.extend([
                        fn_op(op="aten.matmul.default", args=[op_arg(value_slot=base_slot), op_arg(value_slot=a_slot)]),
                        fn_op(op="aten.matmul.default", args=[op_arg(value_slot=next_slot), op_arg(value_slot=a_slot + 1)]),
                        fn_op(op="aten.add.Tensor", args=[op_arg(value_slot=acc_slot), op_arg(value_slot=next_slot + 1)]),
                    ])
                    acc_slot, next_slot = next_slot + 2, next_slot + 3

                fn_handle = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="lora_decode_step",
                        num_inputs=num_inputs,
                        ops=ops,
                        output_slots=[acc_slot],
                        compile=True,
                        compile_mode="reduce-overhead",
                    )
                ).handle

                gen = torch.Generator().manual_seed(7)
                kv_ref = torch.zeros((1, 4, 8, 4), dtype=torch.float32)
                w_refs = [torch.randn((4, 4), dtype=torch.float32, generator=gen) * 0.25 for _ in range(num_weights)]
                h_kv = self._put_tensor(stub, sid, kv_ref)
                h_weights = [self._put_tensor(stub, sid, w) for w in w_refs]

                def _run_steps(steps: Sequence[int]) -> None:
                    retained: list[tuple[int, torch.Tensor]] = []
                    for step in steps:
                        pos = torch.tensor([step], dtype=torch.int64)
                        new_kv = torch.randn((1, 4, 1, 4), dtype=torch.float32, generator=gen)
                        kv_ref.index_copy_(2, pos, new_kv)
                        base = want = kv_ref.sum(dim=2)
                        for p in range(num_pairs):
                            want = want + (base @ w_refs[p * 2]) @ w_refs[p * 2 + 1]
                        h_pos, h_new = self._put_tensor(stub, sid, pos), self._put_tensor(stub, sid, new_kv)
                        resp = stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid,
                                handle=fn_handle,
                                input_handles=[h_kv, h_pos, h_new, *h_weights],
                                free_handles=[h_pos, h_new],
                            )
                        )
                        retained.append((int(resp.outputs[0].handle), want))
                    for h_out, want in retained:
                        torch.testing.assert_close(self._get_tensor(stub, sid, h_out), want, atol=1e-4, rtol=1e-4)

                # Calls #1..6: eager observe, compile+warmup, record, replay.
                _run_steps(range(6))
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                self.assertEqual(counters["inductor"]["cudagraph_recorded_non_static_inputs"], 2)

                # In-place LoRA updates keep data_ptr() and replay without re-recording.
                delta_w = torch.full((4, 4), 0.1, dtype=torch.float32)
                h_delta = self._put_tensor(stub, sid, delta_w)
                for idx in (0, 1, num_weights - 1):
                    w_refs[idx] = w_refs[idx] + delta_w
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.add_.Tensor",
                            args=[op_arg(tensor_handle=h_weights[idx]), op_arg(tensor_handle=h_delta)],
                        )
                    )
                _run_steps((6, 7))
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                self.assertEqual(counters["inductor"]["cudagraph_recorded_non_static_inputs"], 2)

                # Replacing a persistent weight and KV buffer (new data_ptr()s) re-records cleanly.
                w_refs[0] = torch.randn((4, 4), dtype=torch.float32, generator=gen) * 0.25
                h_weights[0] = self._put_tensor(stub, sid, w_refs[0])
                kv_ref = torch.zeros((1, 4, 8, 4), dtype=torch.float32)
                h_kv = self._put_tensor(stub, sid, kv_ref)
                _run_steps((0, 1))
                torch.testing.assert_close(self._get_tensor(stub, sid, h_kv), kv_ref, atol=1e-5, rtol=1e-5)
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            finally:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                channel.close()
                server.stop(grace=1)
                servicer.close()

        def test_define_function_while_loop_reduce_overhead_cudagraph_cuda(self) -> None:
            from torch._dynamo.utils import counters
            import torch._inductor.utils as inductor_utils

            server, servicer = worker_server.create_server(
                max_workers=2, device="cuda", keep_alive_s=0
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda")).session_id

                # Decode-style while_loop with KV-cache in-place update and a per-call changing
                # invariant tensor inside body:
                # inputs: 0=step ([1] int64), 1=acc ([1, 4, 4] float32),
                #         2=limit ([1] int64), 3=kv_cache ([1, 4, 8, 4] float32, mutated),
                #         4=weight ([4, 4] float32, persistent),
                #         5=bias ([1, 4, 4] float32, per-call changing invariant).
                arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
                dim2 = arg(sequence_val=worker_pb2.OpArgList(items=[arg(int_val=2)]))
                cond = worker_pb2.FunctionSubgraph(
                    num_inputs=6,
                    ops=[
                        op(op="aten.lt.Tensor", args=[arg(value_slot=0), arg(value_slot=2)]),
                        op(op="aten.squeeze.dim", args=[arg(value_slot=6), arg(int_val=0)]),
                    ],
                    output_slots=[7],
                )
                body = worker_pb2.FunctionSubgraph(
                    num_inputs=6,
                    ops=[
                        # slot 6: new_kv = unsqueeze(acc, 2) -> [1, 4, 1, 4]
                        op(op="aten.unsqueeze.default", args=[arg(value_slot=1), arg(int_val=2)]),
                        # slot 7: kv_cache.index_copy_(2, step, new_kv)
                        op(
                            op="aten.index_copy_.default",
                            args=[
                                arg(value_slot=3),
                                arg(int_val=2),
                                arg(value_slot=0),
                                arg(value_slot=6),
                            ],
                        ),
                        # slot 8: sum(kv_cache, [2]) -> [1, 4, 4]
                        op(op="aten.sum.dim_IntList", args=[arg(value_slot=7), dim2]),
                        # slot 9: biased = slot8 + bias (reads per-call changing invariant)
                        op(op="aten.add.Tensor", args=[arg(value_slot=8), arg(value_slot=5)]),
                        # slot 10: next_acc = biased @ weight
                        op(op="aten.matmul.default", args=[arg(value_slot=9), arg(value_slot=4)]),
                        # slot 11: next_step = step + 1
                        op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                    ],
                    output_slots=[11, 10],
                )
                fn_resp = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="cuda_while_decode",
                        num_inputs=6,
                        ops=[
                            op(
                                while_loop=worker_pb2.WhileLoopOp(
                                    cond=cond,
                                    body=body,
                                    carried_slots=[0, 1],
                                    invariant_slots=[2, 3, 4, 5],
                                    max_iterations=6,
                                )
                            )
                        ],
                        output_slots=[6, 7],
                        compile=True,
                        compile_mode="reduce-overhead",
                    )
                )
                sess = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
                compiled_fn = sess.functions[fn_resp.handle]
                assert isinstance(compiled_fn, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
                wl = compiled_fn.ops[0].while_loop
                assert wl is not None
                assert wl.cond._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                assert wl.body._compiled_entry is not None  # pyright: ignore[reportPrivateUsage]
                self.assertFalse(wl.cond._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]
                self.assertTrue(wl.body._compiled_entry.use_cudagraphs)  # pyright: ignore[reportPrivateUsage]

                gen = torch.Generator().manual_seed(7)
                w_ref = torch.randn((4, 4), dtype=torch.float32, generator=gen) * 0.2
                kv_ref = torch.zeros((1, 4, 8, 4), dtype=torch.float32)
                acc_ref = torch.randn((1, 4, 4), dtype=torch.float32, generator=gen) * 0.5
                h_w = self._put_tensor(stub, sid, w_ref)
                h_kv = self._put_tensor(stub, sid, kv_ref)

                def _call_loop(
                    start: int, limit: int, h_acc_in: int, bias_t: torch.Tensor, *, free_acc: bool
                ) -> worker_pb2.CallFunctionResponse:
                    h_s = self._put_tensor(stub, sid, torch.tensor([start], dtype=torch.int64))
                    h_l = self._put_tensor(stub, sid, torch.tensor([limit], dtype=torch.int64))
                    h_b = self._put_tensor(stub, sid, bias_t)
                    free = [h_s, h_l, h_b] + ([h_acc_in] if free_acc else [])
                    return stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_resp.handle,
                            input_handles=[h_s, h_acc_in, h_l, h_kv, h_w, h_b],
                            free_handles=free,
                        )
                    )

                # Call 1: 4 iterations (eagerly snapshots cross-call invariant identities).
                bias1 = torch.randn((1, 4, 4), dtype=torch.float32, generator=gen) * 0.1
                h_acc0 = self._put_tensor(stub, sid, acc_ref)
                resp1 = _call_loop(0, 4, h_acc0, bias1, free_acc=True)
                for s in range(4):
                    kv_ref.index_copy_(2, torch.tensor([s], dtype=torch.int64), acc_ref.unsqueeze(2))
                    acc_ref = (kv_ref.sum(dim=2) + bias1) @ w_ref
                want_acc1 = acc_ref.clone()

                # Call 2: zero iterations (cond initially false).
                bias2 = torch.randn((1, 4, 4), dtype=torch.float32, generator=gen) * 0.1
                resp2 = _call_loop(4, 4, int(resp1.outputs[1].handle), bias2, free_acc=False)

                # Call 3: 2 steps (4 -> 6) with fresh per-call bias (traces+records CUDA graph).
                bias3 = torch.randn((1, 4, 4), dtype=torch.float32, generator=gen) * 0.1
                resp3 = _call_loop(4, 6, int(resp1.outputs[1].handle), bias3, free_acc=False)
                for s in (4, 5):
                    kv_ref.index_copy_(2, torch.tensor([s], dtype=torch.int64), acc_ref.unsqueeze(2))
                    acc_ref = (kv_ref.sum(dim=2) + bias3) @ w_ref
                want_acc3 = acc_ref.clone()

                # Call 4: 2 steps (6 -> 8) with another fresh per-call bias (replays CUDA graph).
                bias4 = torch.randn((1, 4, 4), dtype=torch.float32, generator=gen) * 0.1
                resp4 = _call_loop(6, 8, int(resp3.outputs[1].handle), bias4, free_acc=False)
                for s in (6, 7):
                    kv_ref.index_copy_(2, torch.tensor([s], dtype=torch.int64), acc_ref.unsqueeze(2))
                    acc_ref = (kv_ref.sum(dim=2) + bias4) @ w_ref

                for resp, want_step, want_acc in (
                    (resp1, 4, want_acc1),
                    (resp2, 4, want_acc1),
                    (resp3, 6, want_acc3),
                    (resp4, 8, acc_ref),
                ):
                    torch.testing.assert_close(
                        self._get_tensor(stub, sid, int(resp.outputs[0].handle)),
                        torch.tensor([want_step], dtype=torch.int64),
                    )
                    torch.testing.assert_close(
                        self._get_tensor(stub, sid, int(resp.outputs[1].handle)),
                        want_acc,
                        atol=1e-4,
                        rtol=1e-4,
                    )
                torch.testing.assert_close(
                    self._get_tensor(stub, sid, h_kv), kv_ref, atol=1e-4, rtol=1e-4
                )
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            finally:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                channel.close()
                server.stop(grace=1)
                servicer.close()

        def test_define_function_while_loop_mutated_carry_cudagraph_no_rerecord_cuda(
            self,
        ) -> None:
            import logging
            from torch._dynamo.utils import counters
            import torch._inductor.utils as inductor_utils

            server, servicer = worker_server.create_server(
                max_workers=2, device="cuda", keep_alive_s=0
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cuda")).session_id
                h_limit = int(self._put_tensor(stub, sid, torch.tensor(8, dtype=torch.int64)))
                h_kv = int(self._put_tensor(stub, sid, torch.zeros((1, 8), dtype=torch.int64)))
                fn_handle = int(
                    stub.DefineFunction(
                        _mutated_carry_while_loop_req(
                            "cuda_while_mut_carry", session_id=sid, bound_limit_handle=h_limit
                        )
                    ).handle
                )

                cg_log = logging.getLogger("torch._inductor.cudagraph_trees.__cudagraphs")
                prev_level = cg_log.level
                cg_log.setLevel(logging.DEBUG)
                outputs_by_call: list[torch.Tensor] = []
                try:
                    with self.assertLogs(cg_log, level=logging.DEBUG) as cm:
                        for base_tok in (10, 30, 50):
                            h_s = int(self._put_tensor(stub, sid, torch.tensor(1, dtype=torch.int64)))
                            h_t = int(self._put_tensor(stub, sid, torch.tensor([base_tok], dtype=torch.int64)))
                            h_o = int(self._put_tensor(stub, sid, torch.zeros((1, 8), dtype=torch.int64)))
                            resp = stub.CallFunction(
                                worker_pb2.CallFunctionRequest(
                                    session_id=sid,
                                    handle=fn_handle,
                                    input_handles=[h_s, h_t, h_o, h_kv],
                                    free_handles=[h_s, h_t, h_o],
                                )
                            )
                            outputs_by_call.append(
                                self._get_tensor(stub, sid, int(resp.outputs[2].handle))
                            )
                finally:
                    cg_log.setLevel(prev_level)

                for got, base_tok in zip(outputs_by_call, (10, 30, 50), strict=True):
                    want = torch.tensor([[0, *(base_tok + i for i in range(7))]], dtype=torch.int64)
                    self.assertTrue(torch.equal(got, want))
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
                joined = "\n".join(cm.output)
                self.assertIn("cuda_graph_id=0", joined)
                self.assertNotIn("cuda_graph_id=1", joined)
                self.assertNotIn("static input data pointer changed", joined)
                self.assertNotIn("Re-recording", joined)
            finally:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                channel.close()
                server.stop(grace=1)
                servicer.close()

        def test_define_function_speculative_while_loop_reduce_overhead_cudagraph_cuda(
            self,
        ) -> None:
            from torch._dynamo.utils import counters
            import torch._inductor.utils as inductor_utils

            server, servicer = worker_server.create_server(
                max_workers=2, device="cuda", keep_alive_s=0
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            try:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                counters.clear()

                stub = worker_pb2_grpc.TensorWorkerStub(channel)
                sid = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cuda")
                ).session_id
                h_eos = int(self._put_tensor(stub, sid, torch.tensor([99], dtype=torch.int64)))
                h_sample = int(self._put_tensor(stub, sid, torch.tensor(False, dtype=torch.bool)))
                h_kv = int(self._put_tensor(stub, sid, torch.zeros((1, 8), dtype=torch.float32)))
                arg, op = worker_pb2.OpArg, worker_pb2.FunctionOp
                cond = worker_pb2.FunctionSubgraph(
                    num_inputs=7,
                    ops=[op(op="aten.lt.Scalar", args=[arg(value_slot=0), arg(int_val=8)])],
                    output_slots=[7],
                )
                body = worker_pb2.FunctionSubgraph(
                    num_inputs=7,
                    ops=[
                        op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                        op(op="aten.add.Scalar", args=[arg(value_slot=1), arg(int_val=1)]),
                        op(op="aten.unsqueeze.default", args=[arg(value_slot=0), arg(int_val=0)]),
                        op(op="aten.unsqueeze.default", args=[arg(value_slot=8), arg(int_val=1)]),
                        op(
                            op="aten.index_copy_.default",
                            args=[
                                arg(value_slot=2),
                                arg(int_val=1),
                                arg(value_slot=9),
                                arg(value_slot=10),
                            ],
                        ),
                        op(op="aten.add_.Scalar", args=[arg(value_slot=6), arg(float_val=1.0)]),
                    ],
                    output_slots=[7, 8, 11, 3],
                )
                verify = worker_pb2.FunctionSubgraph(
                    num_inputs=4,
                    ops=[
                        op(op="aten.add.Scalar", args=[arg(value_slot=0), arg(int_val=1)]),
                        op(op="aten.add_.Scalar", args=[arg(value_slot=2), arg(float_val=1.0)]),
                    ],
                    output_slots=[4],
                )
                fn_handle = int(
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="spec_while_cg_cuda",
                            num_inputs=7,
                            bound_input_handles=[h_eos],
                            ops=[
                                op(
                                    unpack_outputs=4,
                                    while_loop=worker_pb2.WhileLoopOp(
                                        cond=cond,
                                        body=body,
                                        carried_slots=[1, 2, 3, 4],
                                        invariant_slots=[5, 7, 6],
                                        speculation=worker_pb2.WhileLoopSpeculationPlan(
                                            verify_body=verify,
                                            max_draft_depth=2,
                                            initial_draft_depth=2,
                                            max_ngram_order=3,
                                            step_carried_index=0,
                                            token_carried_index=1,
                                            output_tokens_carried_index=2,
                                            has_done_carried=True,
                                            done_carried_index=3,
                                            position_offset=0,
                                            max_steps=8,
                                            max_cache_len=32,
                                            pad_token_id=0,
                                            has_eos=True,
                                            eos_invariant_index=1,
                                            has_prompt_slot=True,
                                            prompt_outer_slot=0,
                                            verify_invariant_indices=[2, 1],
                                            output_tokens_inplace=True,
                                        ),
                                    ),
                                )
                            ],
                            output_slots=[10],
                            compile=True,
                            compile_mode="reduce-overhead",
                        )
                    ).handle
                )

                for prompt_vals, tok0 in (
                    ([[50, 51, 52, 53]], 10),
                    ([[50, 51, 52, 53]], 10),
                    ([[10, 11, 12, 13]], 10),
                ):
                    h_p = int(
                        self._put_tensor(stub, sid, torch.tensor(prompt_vals, dtype=torch.int64))
                    )
                    h_s = int(self._put_tensor(stub, sid, torch.tensor(1, dtype=torch.int64)))
                    h_t = int(self._put_tensor(stub, sid, torch.tensor([tok0], dtype=torch.int64)))
                    h_o = int(self._put_tensor(stub, sid, torch.zeros((1, 8), dtype=torch.int64)))
                    h_d = int(
                        self._put_tensor(stub, sid, torch.tensor([False], dtype=torch.bool))
                    )
                    resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_handle,
                            input_handles=[h_p, h_s, h_t, h_o, h_d, h_sample, h_kv],
                            free_handles=[h_p, h_s, h_t, h_o, h_d],
                        )
                    )
                    got = self._get_tensor(stub, sid, int(resp.outputs[0].handle))
                    self.assertTrue(
                        torch.equal(
                            got,
                            torch.tensor([[0, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.int64),
                        )
                    )
                stats_resp = stub.GetSessionStats(
                    worker_pb2.GetSessionStatsRequest(session_id=sid)
                )
                fn_st = {int(f.handle): f for f in stats_resp.functions}[fn_handle]
                self.assertEqual(fn_st.compile_status, worker_pb2.FUNCTION_COMPILE_STATUS_COMPILED)
                self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)
            finally:
                torch.compiler.reset()
                inductor_utils.clear_caches()
                channel.close()
                server.stop(grace=1)
                servicer.close()


@unittest.skipUnless(_has_torch, "requires torch")
class TestUnifiedServer(unittest.TestCase):
    """Verifies vxpu.server CLI worker flags, lazy device resolution, and shared services."""

    def test_lazy_device_and_worker_cli_flags(self) -> None:
        from vxpu import server as vxpu_server

        with tempfile.TemporaryDirectory(prefix="vxpu-unified-flags-") as td:
            blob_dir = os.path.join(td, "blobs")
            pkg_dir = os.path.join(td, "packages")
            os.makedirs(blob_dir)
            os.makedirs(pkg_dir)

            args = vxpu_server.build_parser().parse_args(
                ["--blob-dir", blob_dir, "--package-dir", pkg_dir, "--device-budget-bytes", "4096"]
            )
            swap_cfg = worker_server.swap_config_from_args(args)

            # Empty --device stays lazy on startup and does not initialize torch_xla.
            xla_device_called = False
            stub_xla = types.ModuleType("torch_xla")

            def _record_device(index: int | None = None) -> torch.device:
                nonlocal xla_device_called
                del index
                xla_device_called = True
                return torch.device("cpu")

            setattr(stub_xla, "device", _record_device)
            with (
                mock.patch.dict(sys.modules, {"torch_xla": stub_xla}),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
            ):
                _, servicer = vxpu_server.create_server(
                    device=args.device,
                    keep_alive_s=0,
                    work_dir=td,
                    swap_config=swap_cfg,
                    blob_dir=args.blob_dir,
                    package_dir=args.package_dir,
                    max_workers=2,
                )
                try:
                    self.assertEqual(servicer.device, "tpu")
                    self.assertFalse(xla_device_called)
                    self.assertIsNone(servicer.worker._default_device_resolved)  # pyright: ignore[reportPrivateUsage]
                    for spec, want_device in (
                        ("", "xla:0"),
                        ("tpu", "xla:0"),
                        (" TPU ", "xla:0"),
                        ("tpu:2", "xla:2"),
                        (" XLA:2 ", "xla:2"),
                    ):
                        servicer.worker._default_device_spec = spec  # pyright: ignore[reportPrivateUsage]
                        status_resp = servicer.worker.GetWorkerStatus(
                            worker_pb2.GetWorkerStatusRequest(),
                            mock.MagicMock(),
                        )
                        self.assertEqual(status_resp.device, want_device)
                    self.assertFalse(xla_device_called)
                    self.assertIsNone(servicer.worker._default_device_resolved)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(servicer.worker._blob_dir, blob_dir)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(servicer.worker._package_dir, pkg_dir)  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(servicer.worker.memory.config.device_budget_bytes, 4096)
                finally:
                    servicer.close()

    def test_shared_worker_and_memory_across_session_and_load_model(self) -> None:
        from pathlib import Path

        from grpc_health.v1 import health_pb2, health_pb2_grpc

        from vxpu import export as export_mod, nodeserver, plan_pb2, server as vxpu_server, speculation, vxpu_pb2, vxpu_pb2_grpc
        from vxpu.fixtures import tiny_qwen3_moe

        with tempfile.TemporaryDirectory(prefix="vxpu-unified-srv-") as td:
            model_dir = tiny_qwen3_moe.write_draft(os.path.join(td, "model"))
            art_dir = os.path.join(td, "artifact")
            blob_dir = os.path.join(td, "blobs")
            pkg_dir = os.path.join(td, "packages")
            os.makedirs(blob_dir)
            os.makedirs(pkg_dir)
            export_mod.export_artifact(model_dir, art_dir, max_cache_len=32)

            clean_env = {k: v for k, v in os.environ.items() if k not in ("VXPU_BLOB_DIR", "VXPU_AOTI_CACHE_DIR")}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                grpc_server, servicer = vxpu_server.create_server(
                    device="cpu",
                    keep_alive_s=0,
                    work_dir=os.path.join(td, "work"),
                    blob_dir=blob_dir,
                    package_dir=pkg_dir,
                    max_workers=4,
                )
                port = grpc_server.add_insecure_port("127.0.0.1:0")
                grpc_server.start()
                channel = grpc.insecure_channel(f"127.0.0.1:{port}")
                try:
                    health_stub = health_pb2_grpc.HealthStub(channel)  # pyright: ignore[reportUnknownMemberType]
                    check_fn = getattr(health_stub, "Check")
                    h_resp: health_pb2.HealthCheckResponse = check_fn(health_pb2.HealthCheckRequest(service=""))
                    self.assertEqual(h_resp.status, health_pb2.HealthCheckResponse.SERVING)

                    exec_stub = vxpu_pb2_grpc.ExecutorStub(channel)
                    get_load_fn = getattr(exec_stub, "GetLoad")
                    load_model_fn = getattr(exec_stub, "LoadModel")
                    load_resp: vxpu_pb2.GetLoadResponse = get_load_fn(vxpu_pb2.GetLoadRequest())
                    self.assertEqual(load_resp.state, vxpu_pb2.LOAD_STATE_NONE)

                    # Create a TensorWorker session before any LoadModel call.
                    worker_stub = worker_pb2_grpc.TensorWorkerStub(channel)
                    sid = worker_stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                    put_resp = worker_stub.PutTensor(
                        worker_pb2.PutTensorRequest(
                            session_id=sid,
                            shape=[2],
                            dtype="float32",
                            data=worker_server.tensor_to_bytes(torch.tensor([1.0, 2.0], dtype=torch.float32)),
                        )
                    )
                    worker_bytes_before = servicer.worker.memory.stats().device_bytes
                    self.assertGreater(worker_bytes_before, 0)

                    # Load a model onto the same server and verify shared worker, memory, and CLI staging dirs.
                    art_path = Path(art_dir)
                    loaded: vxpu_pb2.LoadModelResponse = load_model_fn(
                        vxpu_pb2.LoadModelRequest(
                            manifest_json=(art_path / "manifest.json").read_text(encoding="utf-8"),
                            binding_json=(art_path / "binding.json").read_text(encoding="utf-8"),
                            prefill_graph=(art_path / "prefill.pt2").read_bytes(),
                            decode_graph=(art_path / "decode.pt2").read_bytes(),
                            plan_file=plan_pb2.PlanFile(plan_hash="unified-server-test"),
                        )
                    )
                    self.assertTrue(loaded.success)
                    deadline = time.monotonic() + 15.0
                    ready_resp: vxpu_pb2.GetLoadResponse = get_load_fn(vxpu_pb2.GetLoadRequest())
                    while ready_resp.state == vxpu_pb2.LOAD_STATE_LOADING and time.monotonic() < deadline:
                        time.sleep(0.05)
                        ready_resp = get_load_fn(vxpu_pb2.GetLoadRequest())
                    self.assertEqual(ready_resp.state, vxpu_pb2.LOAD_STATE_READY, ready_resp.error)
                    assert servicer.engine is not None
                    self.assertIs(servicer.engine.worker, servicer.worker)
                    self.assertIs(servicer.engine.worker.memory, servicer.worker.memory)
                    self.assertEqual(servicer.engine.plan["blob_dir"], blob_dir)
                    self.assertEqual(servicer.engine.plan["aoti_cache_dir"], pkg_dir)
                    self.assertIn(put_resp.tensor.handle, servicer.worker.memory.session_handles(sid))
                    self.assertGreater(servicer.worker.memory.stats().device_bytes, worker_bytes_before)

                    new_sess_fn = getattr(exec_stub, "NewSession")
                    serving_sess: vxpu_pb2.NewSessionResponse = new_sess_fn(vxpu_pb2.NewSessionRequest())
                    self.assertNotEqual(serving_sess.session_id, "")
                    self.assertEqual(
                        worker_stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest()).active_sessions,
                        1,
                    )

                    # Verify ServeNodes and SeparateModelDrafter receive CLI blob_dir and package_dir.
                    fake_node_srv = mock.MagicMock()
                    fake_node_srv.port.return_value = 50099
                    with mock.patch.object(nodeserver, "start", return_value=fake_node_srv) as start_nodes:
                        serve_nodes_fn = getattr(exec_stub, "ServeNodes")
                        sn_resp: vxpu_pb2.ServeNodesResponse = serve_nodes_fn(
                            vxpu_pb2.ServeNodesRequest(
                                manifest_json=(art_path / "manifest.json").read_text(encoding="utf-8"),
                                binding_json=(art_path / "binding.json").read_text(encoding="utf-8"),
                                decode_graph=(art_path / "decode.pt2").read_bytes(),
                                nodes=["experts_0"],
                            )
                        )
                        self.assertEqual(sn_resp.port, 50099)
                        self.assertEqual(start_nodes.call_args.kwargs["cache_dir"], pkg_dir)
                        self.assertEqual(start_nodes.call_args.kwargs["blob_dir"], blob_dir)

                    drafter = speculation.SeparateModelDrafter(
                        art_dir,
                        device="cpu",
                        aoti_cache_dir=pkg_dir,
                        blob_dir=blob_dir,
                    )
                    draft_plan = getattr(drafter._engine, "plan")  # pyright: ignore[reportPrivateUsage]
                    self.assertEqual(draft_plan["blob_dir"], blob_dir)
                    self.assertEqual(draft_plan["aoti_cache_dir"], pkg_dir)

                    worker_stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                    self.assertEqual(servicer.worker.memory.session_handles(sid), [])
                    self.assertEqual(
                        worker_stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest()).active_sessions,
                        0,
                    )
                finally:
                    channel.close()
                    grpc_server.stop(grace=1)
                    servicer.close()


@unittest.skipUnless(_has_torch, "requires torch")
class TestFastTableFlushAndOOMRetry(unittest.TestCase):
    """Tests mid-batch fast-table flushing and OOM reclaim+retry in worker execution."""

    def setUp(self) -> None:
        self.server, self.servicer = worker_server.create_server(
            max_workers=2,
            device="cpu",
            keep_alive_s=0,
        )
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.stub = worker_pb2_grpc.TensorWorkerStub(self.channel)

    def tearDown(self) -> None:
        self.channel.close()
        self.server.stop(grace=0)
        self.servicer.close()

    def _run_stream(
        self, frames: Sequence[worker_pb2.StreamRequest]
    ) -> list[worker_pb2.StreamResponse]:
        return list(self.stub.TensorStream(iter(frames)))

    def test_cpp_stream_batch_flushes_pending_frees_mid_batch(self) -> None:
        if not stream_exec.available():
            self.skipTest(f"C++ stream_exec unavailable: {stream_exec.why_not()}")
        stream_exec.set_enabled(True)
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        client_h0 = 1 << 63
        h_a = client_h0 + 1
        h_b = client_h0 + 2
        h_keep = client_h0 + 3
        h_out0 = client_h0 + 4
        h_out1 = client_h0 + 5

        t_a = torch.full((4, 4), 1.0, dtype=torch.float32)
        t_b = torch.full((4, 4), 2.0, dtype=torch.float32)
        t_keep = torch.full((4, 4), 3.0, dtype=torch.float32)
        wref_a = weakref.ref(t_a)
        wref_b = weakref.ref(t_b)
        with session.lock:
            session.store_tensor_no_meta(t_a, handle=h_a)
            session.store_tensor_no_meta(t_b, handle=h_b)
            session.store_tensor_no_meta(t_keep, handle=h_keep)
        del t_a, t_b, t_keep

        orig_flush = session.flush_fast_table
        flush_calls = 0
        handles_after_flush: list[set[int]] = []

        def _tracking_flush() -> None:
            nonlocal flush_calls
            flush_calls += 1
            orig_flush()
            handles_after_flush.append(set(session.memory.session_handles(sid)))

        # 1. Count-threshold mid-batch flush.
        with (
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_COUNT", 2),
            mock.patch.object(session, "flush_fast_table", side_effect=_tracking_flush),
        ):
            # Single batch where op 0 frees two handles (crossing threshold=2) before op 1 runs.
            replies = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_keep),
                                        worker_pb2.OpArg(float_val=1.0),
                                    ],
                                    output_handles=[h_out0],
                                    free_handles=[h_a, h_b],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_out0),
                                        worker_pb2.OpArg(float_val=2.0),
                                    ],
                                    output_handles=[h_out1],
                                ),
                            ]
                        )
                    ),
                ]
            )
            self.assertEqual(len(replies), 1)
            self.assertEqual(replies[0].WhichOneof("frame"), "stream_opened")
            # Mid-batch flush already ran inside op 0 before op 1 completed (so h_out1 was not
            # in memory yet at the first flush, while h_a and h_b were already freed).
            self.assertGreaterEqual(flush_calls, 1)
            self.assertNotIn(h_a, handles_after_flush[0])
            self.assertNotIn(h_b, handles_after_flush[0])
            self.assertNotIn(h_out1, handles_after_flush[0])

        gc.collect()
        self.assertIsNone(wref_a())
        self.assertIsNone(wref_b())

        got = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_out1))
        out_t = worker_server.bytes_to_tensor(
            got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
        )
        self.assertTrue(torch.equal(out_t, torch.full((4, 4), 6.0, dtype=torch.float32)))

        # 2. Byte-threshold mid-batch flush (single large handle crosses byte limit).
        h_big = client_h0 + 10
        h_out2 = client_h0 + 11
        h_out3 = client_h0 + 12
        t_big = torch.full((16, 16), 5.0, dtype=torch.float32)  # 1024 bytes
        wref_big = weakref.ref(t_big)
        with session.lock:
            session.store_tensor_no_meta(t_big, handle=h_big)
        del t_big

        flush_calls = 0
        handles_after_flush.clear()
        with (
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_COUNT", 1000),
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_BYTES", 512),
            mock.patch.object(session, "flush_fast_table", side_effect=_tracking_flush),
        ):
            replies = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_keep),
                                        worker_pb2.OpArg(float_val=1.0),
                                    ],
                                    output_handles=[h_out2],
                                    free_handles=[h_big],
                                ),
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_out2),
                                        worker_pb2.OpArg(float_val=1.0),
                                    ],
                                    output_handles=[h_out3],
                                ),
                            ]
                        )
                    ),
                ]
            )
            self.assertEqual(len(replies), 1)
            self.assertEqual(replies[0].WhichOneof("frame"), "stream_opened")
            self.assertGreaterEqual(flush_calls, 1)
            self.assertNotIn(h_big, handles_after_flush[0])
            self.assertNotIn(h_out3, handles_after_flush[0])

        gc.collect()
        self.assertIsNone(wref_big())

        # 3. Post-batch batch.free_handles flush after STATUS_OK.
        h_post = client_h0 + 20
        h_out4 = client_h0 + 21
        t_post = torch.full((16, 16), 9.0, dtype=torch.float32)  # 1024 bytes
        wref_post = weakref.ref(t_post)
        with session.lock:
            session.store_tensor_no_meta(t_post, handle=h_post)
        del t_post

        # Keep the stream open while inspecting session.memory right after the batch frame
        # completes (before stream close triggers its final flush_fast_table).
        post_batch_observed = threading.Event()
        release_stream = threading.Event()
        post_handles: list[set[int]] = []

        def _post_batch_frames() -> Generator[worker_pb2.StreamRequest, None, None]:
            yield worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid))
            yield worker_pb2.StreamRequest(
                run_ops_batch=worker_pb2.StreamRunOpsBatch(
                    ops=[
                        worker_pb2.StreamRunOp(
                            op="aten.add.Scalar",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_keep),
                                worker_pb2.OpArg(float_val=1.0),
                            ],
                            output_handles=[h_out4],
                        )
                    ],
                    free_handles=[h_post],
                )
            )
            # Wait until the post-batch flush has run on the worker while stream is still open.
            self.assertTrue(post_batch_observed.wait(timeout=5.0))
            release_stream.set()

        def _post_tracking_flush() -> None:
            orig_flush()
            post_handles.append(set(session.memory.session_handles(sid)))
            post_batch_observed.set()

        with (
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_COUNT", 1000),
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_BYTES", 512),
            mock.patch.object(session, "flush_fast_table", side_effect=_post_tracking_flush),
        ):
            replies = list(self.stub.TensorStream(_post_batch_frames()))
            self.assertTrue(release_stream.is_set())
            self.assertEqual(len(replies), 1)
            self.assertEqual(replies[0].WhichOneof("frame"), "stream_opened")
            self.assertGreaterEqual(len(post_handles), 1)
            self.assertNotIn(h_post, post_handles[0])

        gc.collect()
        self.assertIsNone(wref_post())

        # 4. Validation failure (NOT_FOUND) rolls back op's free_handles even above threshold.
        h_rollback = client_h0 + 30
        h_missing = client_h0 + 31
        h_out5 = client_h0 + 32
        with session.lock:
            session.store_tensor_no_meta(
                torch.full((16, 16), 4.0, dtype=torch.float32), handle=h_rollback
            )
        with (
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_COUNT", 1),
            mock.patch.object(worker_server, "_FAST_TABLE_FLUSH_FREE_BYTES", 64),
        ):
            replies = self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_missing),
                                        worker_pb2.OpArg(float_val=1.0),
                                    ],
                                    output_handles=[h_out5],
                                    free_handles=[h_rollback],
                                )
                            ]
                        )
                    ),
                ]
            )
        self.assertEqual(len(replies), 2)
        self.assertEqual(replies[1].WhichOneof("frame"), "error_reply")
        self.assertEqual(replies[1].error_reply.code, int(grpc.StatusCode.NOT_FOUND.value[0]))
        self.assertIn(h_rollback, session.memory.session_handles(sid))

    def test_python_run_ops_oom_reclaims_and_retries_once(self) -> None:
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        t_in = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        with session.lock:
            h_in = session.store_tensor(t_in).handle

        # 1. On CPU with nothing reclaimable, OOM must propagate immediately without retrying.
        no_reclaim_calls = 0

        def _always_oom_no_reclaim(*_args: object, **_kwargs: object) -> object:
            nonlocal no_reclaim_calls
            no_reclaim_calls += 1
            raise torch.OutOfMemoryError("unreclaimable CPU OOM")

        with mock.patch.object(worker_server, "resolve_op", return_value=_always_oom_no_reclaim):
            with self.assertRaises(grpc.RpcError) as err_ctx:
                self.stub.RunOps(
                    worker_pb2.RunOpsRequest(
                        session_id=sid,
                        ops=[
                            worker_pb2.BatchOp(
                                op="aten.add.Scalar",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_in),
                                    worker_pb2.OpArg(float_val=1.0),
                                ],
                            )
                        ],
                    )
                )
        self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INTERNAL)
        self.assertEqual(no_reclaim_calls, 1)

        # 2. _reclaim_on_oom flushes pending C++ fast-table frees and releases session.memory refs.
        if stream_exec.available():
            ext = stream_exec.load()
            assert ext is not None
            client_h0 = 1 << 63
            h_freed = client_h0 + 101
            h_tmp = client_h0 + 102
            t_freed = torch.full((8, 8), 7.0, dtype=torch.float32)
            wref_freed = weakref.ref(t_freed)
            with session.lock:
                session.store_tensor_no_meta(t_freed, handle=h_freed)
            del t_freed
            with session.lock:
                fast_table = session.ensure_fast_table(ext)
                assert fast_table is not None
                op_table = ext.StreamOpTable()
                frame = worker_pb2.StreamRequest(
                    run_ops_batch=worker_pb2.StreamRunOpsBatch(
                        ops=[
                            worker_pb2.StreamRunOp(
                                op="aten.add.Scalar",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_in),
                                    worker_pb2.OpArg(float_val=1.0),
                                ],
                                output_handles=[h_tmp],
                                free_handles=[h_freed],
                            )
                        ]
                    )
                ).SerializeToString()
                res = ext.execute_stream_frame(fast_table, op_table, frame)
                self.assertEqual(res.status, stream_exec.STATUS_OK)
                self.assertIn(h_freed, session.memory.session_handles(sid))
                self.assertTrue(worker_server._reclaim_on_oom(session))  # pyright: ignore[reportPrivateUsage]
                self.assertNotIn(h_freed, session.memory.session_handles(sid))
                self.assertFalse(worker_server._reclaim_on_oom(session))  # pyright: ignore[reportPrivateUsage]
            gc.collect()
            self.assertIsNone(wref_freed())

        # 3. When CUDA cache is reclaimable, RunOps reclaims and retries once on OOM.
        real_add = worker_server.resolve_op("aten.add.Scalar")
        calls = 0
        empty_cache_calls = 0

        def _oom_once(*args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise torch.OutOfMemoryError("simulated CUDA OOM")
            return real_add(*args, **kwargs)

        def _count_empty_cache() -> None:
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        orig_device = session.device
        session.device = torch.device("cuda", 0)
        try:
            with (
                mock.patch.object(worker_server, "resolve_op", return_value=_oom_once),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=_count_empty_cache),
            ):
                resp = self.stub.RunOps(
                    worker_pb2.RunOpsRequest(
                        session_id=sid,
                        ops=[
                            worker_pb2.BatchOp(
                                op="aten.add.Scalar",
                                args=[
                                    worker_pb2.OpArg(tensor_handle=h_in),
                                    worker_pb2.OpArg(float_val=4.0),
                                ],
                            )
                        ],
                    )
                )

            self.assertEqual(calls, 2)
            self.assertEqual(empty_cache_calls, 1)
            out_handle = resp.results[0].tensor.handle
            got = self.stub.GetTensor(
                worker_pb2.GetTensorRequest(session_id=sid, handle=out_handle)
            )
            out_t = worker_server.bytes_to_tensor(
                got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu")
            )
            self.assertTrue(torch.equal(out_t, torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32)))

            # Persistent OOM fails after one retry without looping.
            persistent_calls = 0
            empty_cache_calls = 0

            def _always_oom(*_args: object, **_kwargs: object) -> object:
                nonlocal persistent_calls
                persistent_calls += 1
                raise torch.OutOfMemoryError("persistent CUDA OOM")

            with (
                mock.patch.object(worker_server, "resolve_op", return_value=_always_oom),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=_count_empty_cache),
            ):
                with self.assertRaises(grpc.RpcError) as err_ctx:
                    self.stub.RunOps(
                        worker_pb2.RunOpsRequest(
                            session_id=sid,
                            ops=[
                                worker_pb2.BatchOp(
                                    op="aten.add.Scalar",
                                    args=[
                                        worker_pb2.OpArg(tensor_handle=h_in),
                                        worker_pb2.OpArg(float_val=1.0),
                                    ],
                                )
                            ],
                        )
                    )
            self.assertEqual(err_ctx.exception.code(), grpc.StatusCode.INTERNAL)
            self.assertEqual(persistent_calls, 2)
            self.assertEqual(empty_cache_calls, 1)
        finally:
            session.device = orig_device

    def test_host_resident_tensor_stream_fallback(self) -> None:
        if not stream_exec.available():
            self.skipTest(f"C++ stream_exec unavailable: {stream_exec.why_not()}")
        stream_exec.set_enabled(True)
        sid = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
        session = self.servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
        ext = stream_exec.load()
        assert ext is not None

        def _run_add(src: int, val: float, out: int, free: Sequence[int] = ()) -> list[worker_pb2.StreamResponse]:
            return self._run_stream(
                [
                    worker_pb2.StreamRequest(open_stream=worker_pb2.StreamOpen(session_id=sid)),
                    worker_pb2.StreamRequest(
                        run_ops_batch=worker_pb2.StreamRunOpsBatch(
                            ops=[
                                worker_pb2.StreamRunOp(
                                    op="aten.add.Scalar",
                                    args=[worker_pb2.OpArg(tensor_handle=src), worker_pb2.OpArg(float_val=val)],
                                    output_handles=[out],
                                    free_handles=list(free),
                                )
                            ]
                        )
                    ),
                ]
            )

        h0 = 1 << 63
        h_other, h_host_read, h_host_free, h_warm, h_read_out, h_free_out = (h0 + i for i in range(1, 7))
        t_read = torch.tensor([3.0, 4.0], dtype=torch.float32)
        with session.lock:
            session.store_tensor_no_meta(torch.tensor([1.0, 2.0], dtype=torch.float32), handle=h_other)
            session.store_tensor_no_meta(t_read, handle=h_host_read)
            session.store_tensor_no_meta(torch.tensor([5.0, 6.0], dtype=torch.float32), handle=h_host_free)

        # Warm the C++ fast-table before offloading handles to host RAM.
        self.assertEqual([r.WhichOneof("frame") for r in _run_add(h_other, 1.0, h_warm)], ["stream_opened"])

        # Offload both handles to Tier.HOST as host_resident, keeping CPU as target device so CPU faulting works.
        with session.lock:
            for h in (h_host_read, h_host_free):
                entry = session.memory._entries[(sid, h)]  # pyright: ignore[reportPrivateUsage]
                entry.device = torch.device("cuda", 0)
                session.memory.offload_to_host(sid, h)
                entry.device = torch.device("cpu")
            self.assertIsNone(session.memory.export_resident_entries(sid))
            self.assertIsNone(session.ensure_fast_table(ext))

        # 1. Overwriting a host_resident handle without freeing it must fail with INVALID_ARGUMENT.
        collide_replies = _run_add(h_other, 2.0, h_host_free)
        self.assertEqual([r.WhichOneof("frame") for r in collide_replies], ["stream_opened", "error_reply"])
        self.assertEqual(collide_replies[1].error_reply.code, int(grpc.StatusCode.INVALID_ARGUMENT.value[0]))
        self.assertEqual(session.memory.handle_tier(sid, h_host_free), worker_memory.Tier.HOST)

        # 2. Freeing a host_resident handle via TensorStream must remove it rather than leaking it.
        self.assertEqual(
            [r.WhichOneof("frame") for r in _run_add(h_other, 3.0, h_free_out, free=(h_host_free,))],
            ["stream_opened"],
        )
        self.assertIsNone(session.memory.handle_tier(sid, h_host_free))

        # 3. Reading a host_resident handle via TensorStream must fault cleanly instead of returning NOT_FOUND.
        self.assertEqual([r.WhichOneof("frame") for r in _run_add(h_host_read, 1.0, h_read_out)], ["stream_opened"])
        got = self.stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=h_read_out))
        out_t = worker_server.bytes_to_tensor(got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu"))
        self.assertTrue(torch.equal(out_t, t_read + 1.0))
        with session.lock:
            self.assertIsNotNone(session.memory.export_resident_entries(sid))

    def test_mps_device_plumbing_validation_sync_properties_and_compile_skip(self) -> None:
        # 1. Unavailable MPS returns FAILED_PRECONDITION on CreateSession and raises RuntimeError.
        with mock.patch.object(torch.backends.mps, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                worker_server.resolve_device("mps")
            with self.assertRaises(grpc.RpcError) as ctx:
                self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="mps:0"))
            self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
            with mock.patch.object(torch.mps, "synchronize") as mock_sync:
                worker_server.sync_device(torch.device("mps", 0), wait=True)
                mock_sync.assert_not_called()

        # 2. Available MPS resolves mps / mps:0, rejects mps:1, syncs via torch.mps.synchronize,
        #    caches sysctl device name lookup across sessions, reports unified-memory DeviceProperties,
        #    prioritizes MPS over TPU/XLA in _status_device_name, and skips CUDA-only AOTI/Inductor paths.
        fake_sysctl = types.SimpleNamespace(stdout="Apple M4 Pro\n")
        worker_server._mps_device_name.cache_clear()  # pyright: ignore[reportPrivateUsage]
        try:
            with (
                mock.patch.object(torch.backends.mps, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
                mock.patch.object(worker_server.torchtpu_runtime, "is_torch_tpu_available", return_value=True),
                mock.patch.object(worker_server.xla_runtime, "is_torch_xla_available", return_value=True),
                mock.patch.object(torch.mps, "synchronize") as mock_sync,
                mock.patch.object(torch.mps, "empty_cache") as mock_empty_cache,
                mock.patch.object(torch.mps, "recommended_max_memory", create=True, return_value=36 * (1 << 30)),
                mock.patch.object(torch.mps, "driver_allocated_memory", create=True, return_value=4 * (1 << 30)),
                mock.patch.object(worker_server.platform, "system", return_value="Darwin"),
                mock.patch.object(worker_server.subprocess, "run", return_value=fake_sysctl) as mock_run,
            ):
                self.assertEqual(worker_server.resolve_device("mps"), torch.device("mps", 0))
                self.assertEqual(worker_server.resolve_device("mps:0"), torch.device("mps", 0))
                with self.assertRaises(ValueError):
                    worker_server.resolve_device("mps:1")

                # Unresolved default servicer must report mps:0 in status even if TPU/XLA packages exist.
                default_servicer = worker_server.TensorWorkerServicer(default_device="", keep_alive_s=0)
                self.assertEqual(default_servicer._status_device_name(), "mps:0")  # pyright: ignore[reportPrivateUsage]

                worker_server.sync_device(torch.device("mps", 0), wait=False)
                mock_sync.assert_not_called()
                worker_server.sync_device(torch.device("mps", 0), wait=True)
                mock_sync.assert_called_once_with()

                sess_resp = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="mps"))
                self.assertEqual(sess_resp.device, "mps:0")
                self.assertTrue(sess_resp.HasField("device_properties"))
                self.assertEqual(sess_resp.device_properties.name, "Apple M4 Pro GPU")
                self.assertEqual(sess_resp.device_properties.total_memory_bytes, 36 * (1 << 30))
                self.assertEqual(sess_resp.device_properties.free_memory_bytes, 32 * (1 << 30))
                self.assertTrue(sess_resp.device_properties.is_integrated)

                # Second MPS session reuses cached sysctl device name without respawning subprocess.
                sess_resp2 = self.stub.CreateSession(worker_pb2.CreateSessionRequest(device="mps:0"))
                self.assertEqual(sess_resp2.device_properties.name, "Apple M4 Pro GPU")
                mock_run.assert_called_once()
                self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sess_resp2.session_id))

                with mock.patch.object(torch, "compile", side_effect=AssertionError("MPS must not invoke torch.compile")):
                    def_resp = self.stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sess_resp.session_id,
                            name="mps_add",
                            num_inputs=1,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.add.Scalar",
                                    args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(float_val=1.0)],
                                )
                            ],
                            output_slots=[1],
                            compile=True,
                            compile_mode="reduce-overhead",
                        )
                    )
                self.assertGreater(def_resp.handle, 0)
                self.assertEqual(worker_server._compile_backend_for_device(torch.device("mps", 0)), "")  # pyright: ignore[reportPrivateUsage]
                self.stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sess_resp.session_id))
                self.assertEqual(mock_empty_cache.call_count, 2)
        finally:
            worker_server._mps_device_name.cache_clear()  # pyright: ignore[reportPrivateUsage]


if __name__ == "__main__":
    unittest.main()
