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

"""Unit tests for vxpu TP collective ops and the lazy TP process-group runtime."""

from __future__ import annotations

from collections.abc import Generator
import contextlib
import multiprocessing as mp
from multiprocessing.queues import Queue
import operator
import socket
import types
from typing import Any, cast
import unittest
from unittest import mock

import grpc
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch._subclasses.fake_tensor import FakeTensorMode

from . import ops, plan, testutil, tp_runtime, worker_pb2, worker_pb2_grpc, worker_server
from .kernel_tools import check
from .kernels import hc_post_pre_rmsnorm as hc_fused_mod


class _FakeCudaStream:
    """Minimal CUDA stream stand-in recording fork/join wait_stream calls."""

    def __init__(self, name: str, device: torch.device, log: list[tuple[Any, ...]]) -> None:
        self.name, self.device, self._log = name, device, log

    def wait_stream(self, other: _FakeCudaStream) -> None:
        self._log.append(("wait", self.name, other.name))


@contextlib.contextmanager
def _fake_cuda_streams(
    log: list[tuple[Any, ...]],
) -> Generator[tuple[list[_FakeCudaStream], list[_FakeCudaStream]], None, None]:
    created: list[_FakeCudaStream] = []
    current: list[_FakeCudaStream] = [_FakeCudaStream("default", torch.device("cpu"), log)]

    def make_stream(*, device: torch.device) -> _FakeCudaStream:
        s = _FakeCudaStream(f"symm{len(created)}", device, log)
        created.append(s)
        return s

    def cur_stream(device: torch.device | int | None = None) -> _FakeCudaStream:
        del device
        return current[0]

    @contextlib.contextmanager
    def use_stream(s: _FakeCudaStream) -> Generator[None, None, None]:
        log.append(("stream", s.name))
        prev, current[0] = current[0], s
        try:
            yield
        finally:
            current[0] = prev

    def record_stream(tensor: torch.Tensor, stream: _FakeCudaStream) -> None:
        log.append(("record", tensor.data_ptr(), stream.name))

    with (
        mock.patch.object(torch.cuda, "Stream", side_effect=make_stream),
        mock.patch.object(torch.cuda, "current_stream", side_effect=cur_stream),
        mock.patch.object(torch.cuda, "stream", side_effect=use_stream),
        mock.patch.object(tp_runtime, "_record_stream", side_effect=record_stream),
    ):
        yield created, current


def _op(name: str, *slots: int) -> worker_pb2.FunctionOp:
    return worker_pb2.FunctionOp(op=name, args=[worker_pb2.OpArg(value_slot=s) for s in slots])


def _swiglu_ops(*, sharded: bool) -> tuple[list[worker_pb2.FunctionOp], int]:
    """Builds SwiGLU MLP FunctionOps over slots (0=x, 1=w_gate, 2=w_up, 3=w_down, 4=b_down)."""
    graph_ops = [
        _op("aten.t.default", 1),
        _op("aten.mm.default", 0, 5),
        _op("aten.silu.default", 6),
        _op("aten.t.default", 2),
        _op("aten.mm.default", 0, 8),
        _op("aten.mul.Tensor", 7, 9),
        _op("aten.t.default", 3),
    ]
    if sharded:
        graph_ops.extend([
            _op("aten.mm.default", 10, 11),
            _op("vxpu.tp_all_reduce_sum.default", 12),
            _op("aten.add.Tensor", 13, 4),
        ])
        return graph_ops, 14
    graph_ops.append(_op("aten.addmm.default", 4, 10, 11))
    return graph_ops, 12


def _tp_meta(rank: int | str, world_size: int | str) -> tuple[tuple[str, str], ...]:
    return (("x-vxpu-tp-rank", str(rank)), ("x-vxpu-tp-world-size", str(world_size)))


@contextlib.contextmanager
def _worker_stub(
    *, tp_config: tp_runtime.TPConfig | None = None
) -> Generator[worker_pb2_grpc.TensorWorkerStub]:
    server, servicer = worker_server.create_server(max_workers=2, device="cpu", keep_alive_s=0, tp_config=tp_config)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield worker_pb2_grpc.TensorWorkerStub(channel)
    finally:
        channel.close()
        server.stop(grace=1)
        servicer.close()


def _run_define_function_worker(
    tensors: list[torch.Tensor],
    graph_ops: list[worker_pb2.FunctionOp],
    out_slot: int,
    *,
    name: str,
    tp_config: tp_runtime.TPConfig | None = None,
    metadata: tuple[tuple[str, str], ...] = (),
) -> tuple[torch.Tensor, bool]:
    """Runs a compiled DefineFunction on TensorWorker and returns (output, pg_alive_after_close)."""
    with _worker_stub(tp_config=tp_config) as stub:
        sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"), metadata=metadata).session_id
        handles = [
            stub.PutTensor(
                worker_pb2.PutTensorRequest(
                    session_id=sid,
                    shape=list(t.shape),
                    dtype=worker_server.dtype_to_name(t.dtype),
                    data=worker_server.tensor_to_bytes(t),
                )
            ).tensor.handle
            for t in tensors
        ]
        fn = stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name=name,
                num_inputs=1,
                bound_input_handles=handles[1:],
                ops=graph_ops,
                output_slots=[out_slot],
                compile=True,
            )
        )
        call = stub.CallFunction(worker_pb2.CallFunctionRequest(session_id=sid, handle=fn.handle, input_handles=[handles[0]]))
        got = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=call.outputs[0].handle))
        out = worker_server.bytes_to_tensor(got.data, list(got.tensor.shape), got.tensor.dtype, torch.device("cpu"))
    return out, dist.is_initialized()


def _gloo_rank_main(
    rank: int, world_size: int, master_port: int, payload: list[tuple[bytes, list[int]]], result_queue: Queue[Any]
) -> None:
    try:
        tensors = [worker_server.bytes_to_tensor(d, s, "float32", torch.device("cpu")) for d, s in payload]
        graph_ops, out_slot = _swiglu_ops(sharded=True)
        with (
            plan.override_env("VXPU_TP_RANK", ""),
            plan.override_env("VXPU_TP_WORLD_SIZE", ""),
            plan.override_env("VXPU_TP_MASTER_ADDR", "127.0.0.1"),
            plan.override_env("VXPU_TP_MASTER_PORT", str(master_port)),
        ):
            out, pg_alive = _run_define_function_worker(
                tensors, graph_ops, out_slot, name="tp_swiglu", metadata=_tp_meta(rank, world_size)
            )
        result_queue.put((rank, worker_server.tensor_to_bytes(out), list(out.shape), pg_alive, ""))
    except Exception as exc:
        result_queue.put((rank, b"", [], True, f"{type(exc).__name__}: {exc}"))


def _gloo_all_gather_rank_main(
    rank: int,
    direct_port: int,
    worker_port: int,
    cases: list[tuple[str, bytes, list[int], int]],
    proj_payload: list[tuple[bytes, list[int]]],
    result_queue: Queue[Any],
) -> None:
    try:
        tp_runtime.configure(tp_runtime.TPConfig(rank=rank, world_size=2, master_addr="127.0.0.1", master_port=direct_port))
        ops_ns: Any = getattr(torch.ops, "vxpu")
        outputs: dict[str, tuple[bytes, list[int]]] = {}
        try:
            for label, raw, shape, dim in cases:
                shard = worker_server.bytes_to_tensor(raw, shape, "float32", torch.device("cpu"))
                got = cast(torch.Tensor, ops_ns.tp_all_gather.default(shard, dim))
                outputs[label] = (worker_server.tensor_to_bytes(got), list(got.shape))

            def _compiled_gather(t: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, ops_ns.tp_all_gather.default(t, -2))

            compiled = torch.compile(_compiled_gather, backend="inductor", fullgraph=True)
            _, raw_3d, shape_3d, _ = cases[-1]
            shard_3d = worker_server.bytes_to_tensor(raw_3d, shape_3d, "float32", torch.device("cpu"))
            with torch.no_grad():
                compiled_out = compiled(shard_3d)
            outputs["compiled_neg2"] = (worker_server.tensor_to_bytes(compiled_out), list(compiled_out.shape))
        finally:
            tp_runtime.destroy()

        worker_cfg = tp_runtime.TPConfig(rank=rank, world_size=2, master_addr="127.0.0.1", master_port=worker_port)
        proj_tensors = [worker_server.bytes_to_tensor(d, s, "float32", torch.device("cpu")) for d, s in proj_payload]
        proj_ops = [
            _op("aten.t.default", 1),
            _op("aten.mm.default", 0, 2),
            worker_pb2.FunctionOp(
                op="vxpu.tp_all_gather.default",
                args=[worker_pb2.OpArg(value_slot=3), worker_pb2.OpArg(int_val=-1)],
            ),
        ]
        proj_out, pg_alive = _run_define_function_worker(proj_tensors, proj_ops, 4, name="tp_lm_head", tp_config=worker_cfg)
        outputs["define_fn_lm_head"] = (worker_server.tensor_to_bytes(proj_out), list(proj_out.shape))
        result_queue.put((rank, outputs, pg_alive, ""))
    except Exception as exc:
        tp_runtime.destroy()
        result_queue.put((rank, {}, True, f"{type(exc).__name__}: {exc}"))


class TPRuntimeTest(unittest.TestCase):
    """Verifies vxpu TP collective ops across single-rank, FakeTensor, Inductor, and 2-rank Gloo."""

    def tearDown(self) -> None:
        tp_runtime.destroy()

    def _assert_create_err(
        self, stub: worker_pb2_grpc.TensorWorkerStub, metadata: tuple[tuple[str, str], ...], code: grpc.StatusCode
    ) -> str:
        with self.assertRaises(grpc.RpcError) as cm:
            stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu"), metadata=metadata)
        self.assertEqual(cm.exception.code(), code)
        return cm.exception.details() or ""

    def test_create_session_metadata_configures_tp_runtime(self) -> None:
        """Verifies CreateSession TP metadata configures tp_runtime and rejects invalid or conflicting values."""
        req = worker_pb2.CreateSessionRequest(device="cpu")
        with (
            plan.override_env("VXPU_TP_RANK", ""),
            plan.override_env("VXPU_TP_WORLD_SIZE", ""),
            plan.override_env("VXPU_TP_MASTER_ADDR", "127.0.0.1"),
            plan.override_env("VXPU_TP_MASTER_PORT", "29611"),
            plan.override_env("VXPU_TP_BACKEND", "gloo"),
            _worker_stub() as stub,
        ):
            for bad in (_tp_meta(2, 2), (("x-vxpu-tp-world-size", "2"),), _tp_meta("bad", 2)):
                self._assert_create_err(stub, bad, grpc.StatusCode.INVALID_ARGUMENT)
            self.assertIsNone(tp_runtime.current_config())

            want = tp_runtime.TPConfig(rank=1, world_size=2, master_addr="127.0.0.1", master_port=29611, backend="gloo")
            stub.CreateSession(req, metadata=_tp_meta(1, 2))
            self.assertEqual(tp_runtime.current_config(), want)
            stub.CreateSession(req, metadata=_tp_meta(1, 2))
            self.assertEqual(tp_runtime.current_config(), want)
            for conflict in (_tp_meta(0, 2), _tp_meta(1, 4)):
                self._assert_create_err(stub, conflict, grpc.StatusCode.FAILED_PRECONDITION)

    def test_create_session_metadata_conflicts_with_env_and_explicit_config(self) -> None:
        """Verifies CreateSession TP metadata fails loudly on env or active TPConfig conflicts."""
        req = worker_pb2.CreateSessionRequest(device="cpu")
        with plan.override_env("VXPU_TP_RANK", "0"), plan.override_env("VXPU_TP_WORLD_SIZE", "2"), _worker_stub() as stub:
            for conflict in (_tp_meta(1, 2), _tp_meta(0, 4)):
                self._assert_create_err(stub, conflict, grpc.StatusCode.FAILED_PRECONDITION)
            self.assertIsNone(tp_runtime.current_config())
            stub.CreateSession(req, metadata=_tp_meta(0, 2))
            self.assertEqual(tp_runtime.current_config(), tp_runtime.TPConfig(rank=0, world_size=2))

        with (
            plan.override_env("VXPU_TP_RANK", ""),
            plan.override_env("RANK", "0"),
            plan.override_env("VXPU_TP_WORLD_SIZE", "2"),
            _worker_stub() as stub,
        ):
            details = self._assert_create_err(stub, _tp_meta(1, 2), grpc.StatusCode.FAILED_PRECONDITION)
            self.assertIn("RANK=0", details)
            self.assertNotIn("VXPU_TP_RANK", details)

        with plan.override_env("VXPU_TP_RANK", ""), plan.override_env("VXPU_TP_WORLD_SIZE", "1"), _worker_stub() as stub:
            self._assert_create_err(stub, _tp_meta(0, 2), grpc.StatusCode.FAILED_PRECONDITION)

        explicit = tp_runtime.TPConfig(rank=0, world_size=2, master_port=29622)
        with _worker_stub(tp_config=explicit) as stub:
            stub.CreateSession(req, metadata=_tp_meta(0, 2))
            self.assertEqual(tp_runtime.current_config(), explicit)
            self._assert_create_err(stub, _tp_meta(1, 2), grpc.StatusCode.FAILED_PRECONDITION)

    def test_single_rank_identity_fake_tensor_and_compile(self) -> None:
        """Verifies world_size == 1 identity, FakeTensor meta propagation, Inductor compile, and config checks."""
        x = torch.randn(3, 8, dtype=torch.float32)
        ops_ns: Any = getattr(torch.ops, "vxpu")
        out = cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(x))
        torch.testing.assert_close(out, x)
        self.assertNotEqual(out.data_ptr(), x.data_ptr())
        torch.testing.assert_close(cast(torch.Tensor, ops.tp_all_reduce_sum(x)), x)

        with FakeTensorMode():
            for shape, dtype in (((2, 4), torch.float32), ((1, 3, 16), torch.bfloat16)):
                fake_in = torch.empty(shape, dtype=dtype)
                fake_out = cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(fake_in))
                self.assertEqual((tuple(fake_out.shape), fake_out.dtype, fake_out.device), (shape, dtype, fake_in.device))

        def _ar(t: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(t))

        compiled = torch.compile(_ar, backend="inductor", fullgraph=True)
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), x)

        with self.assertRaises(ValueError):
            tp_runtime.TPConfig(rank=2, world_size=2)
        with plan.override_env("VXPU_TP_WORLD_SIZE", "2"), plan.override_env("VXPU_TP_RANK", "1"):
            self.assertEqual(tp_runtime.config_from_env(), tp_runtime.TPConfig(rank=1, world_size=2))

    def test_all_gather_single_rank_fake_meta_empty_and_compile(self) -> None:
        """Verifies tp_all_gather single-rank clone, dim normalization, empty/meta/FakeTensor shapes, and compile."""
        x = torch.randn(3, 8, dtype=torch.float32)
        ops_ns: Any = getattr(torch.ops, "vxpu")
        for out in (
            cast(torch.Tensor, ops_ns.tp_all_gather.default(x)),
            cast(torch.Tensor, ops_ns.tp_all_gather.default(x, -2)),
            cast(torch.Tensor, ops.tp_all_gather(x, dim=0)),
        ):
            torch.testing.assert_close(out, x)
            self.assertNotEqual(out.data_ptr(), x.data_ptr())

        with self.assertRaises(IndexError):
            ops_ns.tp_all_gather.default(x, 2)
        with self.assertRaises(IndexError):
            ops_ns.tp_all_gather.default(x, -3)
        with self.assertRaises(ValueError):
            ops_ns.tp_all_gather.default(torch.tensor(1.0), 0)

        self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty(0, 4))).shape), (0, 4))
        meta_out = cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty((1, 8), device="meta")))
        self.assertEqual((tuple(meta_out.shape), meta_out.device.type), ((1, 8), "meta"))

        with FakeTensorMode():
            fake_in = torch.empty((1, 3, 16), dtype=torch.bfloat16)
            fake_out = cast(torch.Tensor, ops_ns.tp_all_gather.default(fake_in))
            self.assertEqual((tuple(fake_out.shape), fake_out.dtype, fake_out.device), ((1, 3, 16), torch.bfloat16, fake_in.device))

        tp_runtime.configure(tp_runtime.TPConfig(rank=0, world_size=4))
        self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty(0, 4), -1)).shape), (0, 16))
        self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty((1, 8), device="meta"), -1)).shape), (1, 32))
        with FakeTensorMode():
            self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty(1, 8))).shape), (1, 32))
            self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty(2, 3, 4), 1)).shape), (2, 12, 4))
            self.assertEqual(tuple(cast(torch.Tensor, ops_ns.tp_all_gather.default(torch.empty(2, 3, 4), -3)).shape), (8, 3, 4))
        tp_runtime.destroy()

        def _ag(t: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, ops_ns.tp_all_gather.default(t, -1))

        compiled = torch.compile(_ag, backend="inductor", fullgraph=True)
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), x)

    def test_two_rank_gloo_swiglu_define_function(self) -> None:
        """Executes a 2-rank sharded SwiGLU MLP DefineFunction over CPU Gloo and matches unsharded output."""
        gen = torch.Generator().manual_seed(2026)
        x = torch.randn(4, 16, generator=gen)
        w_gate, w_up = torch.randn(32, 16, generator=gen), torch.randn(32, 16, generator=gen)
        w_down, b_down = torch.randn(16, 32, generator=gen), torch.randn(16, generator=gen)
        ref_ops, ref_slot = _swiglu_ops(sharded=False)
        ref_out, ref_pg_alive = _run_define_function_worker([x, w_gate, w_up, w_down, b_down], ref_ops, ref_slot, name="ref_swiglu", tp_config=None)
        self.assertFalse(ref_pg_alive)

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            master_port = int(sock.getsockname()[1])

        ctx = mp.get_context("spawn")
        q: Queue[Any] = ctx.Queue()
        procs: list[Any] = []
        for rank in range(2):
            shards = [
                x, w_gate.chunk(2, dim=0)[rank].contiguous(), w_up.chunk(2, dim=0)[rank].contiguous(),
                w_down.chunk(2, dim=1)[rank].contiguous(), b_down,
            ]
            payload = [(worker_server.tensor_to_bytes(t), list(t.shape)) for t in shards]
            proc = ctx.Process(target=_gloo_rank_main, args=(rank, 2, master_port, payload, q))
            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join(timeout=60)
            self.assertEqual(proc.exitcode, 0)
        for rank, raw, shape, pg_alive, err in sorted((q.get(timeout=10) for _ in range(2)), key=lambda r: r[0]):
            self.assertEqual(err, "", f"rank {rank} failed: {err}")
            self.assertFalse(pg_alive, f"rank {rank} leaked distributed process group on close")
            got = worker_server.bytes_to_tensor(raw, shape, "float32", torch.device("cpu"))
            torch.testing.assert_close(got, ref_out, rtol=1e-5, atol=1e-5)

    def test_symm_mem_fast_path_reuse_fallbacks_and_compile(self) -> None:
        """Verifies symm_mem buffer and stream reuse, serialization, destroy cleanup, fallbacks, and compile."""
        allocs: list[torch.Tensor] = []
        rendezvous_calls: list[tuple[int, str]] = []
        one_shot_ptrs: list[int] = []
        c10d_calls: list[tuple[tuple[int, ...], torch.dtype]] = []
        stream_log: list[tuple[Any, ...]] = []

        def fake_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            buf = torch.empty(size, dtype=dtype, device=device)
            allocs.append(buf)
            return buf

        def fake_rendezvous(buf: torch.Tensor, group: str) -> object:
            rendezvous_calls.append((buf.data_ptr(), group))
            return object()

        def fake_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
            self.assertEqual(group_name, "tp0")
            one_shot_ptrs.append(slot.data_ptr())
            stream_log.append(("one_shot", cast(_FakeCudaStream, torch.cuda.current_stream(slot.device)).name))
            return slot * 2

        def fake_c10d(x: torch.Tensor, group_name: str) -> torch.Tensor:
            self.assertEqual(group_name, "tp0")
            c10d_calls.append((tuple(x.shape), x.dtype))
            return x * 3

        with (
            _fake_cuda_streams(stream_log) as (streams, cur_stream),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(tp_runtime, "_group_name", "tp0"),
            mock.patch.object(symm_mem, "empty", side_effect=fake_empty),
            mock.patch.object(symm_mem, "rendezvous", side_effect=fake_rendezvous),
            mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=fake_one_shot),
            mock.patch.object(tp_runtime, "_c10d_all_reduce_sum", side_effect=fake_c10d),
        ):
            # Real CPU tensor bypasses symmetric memory completely.
            cpu_x = torch.randn(1, 16, dtype=torch.bfloat16)
            torch.testing.assert_close(tp_runtime.all_reduce_sum(cpu_x), cpu_x * 3)
            self.assertEqual((len(allocs), len(streams), len(one_shot_ptrs), len(c10d_calls)), (0, 0, 0, 1))

            with mock.patch.object(tp_runtime, "_is_cuda_tensor", return_value=True):
                # VXPU_TP_SYMM_MEM=0 skips allocation, rendezvous, and stream creation.
                with plan.override_env("VXPU_TP_SYMM_MEM", "0"):
                    torch.testing.assert_close(tp_runtime.all_reduce_sum(cpu_x), cpu_x * 3)
                self.assertEqual((len(allocs), len(rendezvous_calls), len(streams), len(c10d_calls)), (0, 0, 0, 2))

                def expected_seq(symm: str, caller: str, out: torch.Tensor) -> list[tuple[Any, ...]]:
                    return [
                        ("wait", symm, caller),
                        ("stream", symm),
                        ("one_shot", symm),
                        ("wait", caller, symm),
                        ("record", out.data_ptr(), caller),
                    ]

                # Eligible eager calls serialize onto one dedicated stream via fork/join and record_stream.
                x_bf16 = torch.randn(1, 5120, dtype=torch.bfloat16)
                out1 = tp_runtime.all_reduce_sum(x_bf16)
                torch.testing.assert_close(out1, x_bf16 * 2)
                self.assertNotIn(out1.data_ptr(), (x_bf16.data_ptr(), allocs[0].data_ptr()))
                self.assertEqual((len(streams), streams[0].device), (1, x_bf16.device))
                self.assertEqual(stream_log, expected_seq("symm0", "default", out1))

                # A different eager caller stream reuses the same buffer and dedicated stream,
                # and overwriting the scratch buffer leaves prior output out1 untouched.
                stream_log.clear()
                cur_stream[0] = _FakeCudaStream("side", x_bf16.device, stream_log)
                x_fp32 = torch.randn(8, 4, dtype=torch.float32).t()
                out2 = tp_runtime.all_reduce_sum(x_fp32)
                torch.testing.assert_close(out2, x_fp32 * 2)
                torch.testing.assert_close(out1, x_bf16 * 2)
                self.assertEqual((len(allocs), len(rendezvous_calls), len(streams)), (1, 1, 1))
                self.assertEqual(one_shot_ptrs, [allocs[0].data_ptr(), allocs[0].data_ptr()])
                self.assertEqual((cur_stream[0].name, stream_log), ("side", expected_seq("symm0", "side", out2)))

                # During CUDA graph capture, run directly on the capture stream without
                # switching to symm_stream, wait_stream, or record_stream.
                stream_log.clear()
                cur_stream[0] = _FakeCudaStream("capture", x_bf16.device, stream_log)
                with mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True):
                    out_cap = tp_runtime.all_reduce_sum(x_bf16)
                torch.testing.assert_close(out_cap, x_bf16 * 2)
                torch.testing.assert_close(out2, x_fp32 * 2)
                self.assertNotIn(out_cap.data_ptr(), (x_bf16.data_ptr(), allocs[0].data_ptr()))
                self.assertEqual((len(allocs), len(rendezvous_calls), len(streams)), (1, 1, 1))
                self.assertEqual((cur_stream[0].name, stream_log), ("capture", [("one_shot", "capture")]))

                # Exceptions during capture propagate without switching streams or disabling symm_mem.
                stream_log.clear()
                with (
                    mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True),
                    mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=RuntimeError("capture boom")),
                    self.assertRaisesRegex(RuntimeError, "capture boom"),
                ):
                    tp_runtime.all_reduce_sum(x_bf16)
                self.assertEqual(stream_log, [])

                # Already executing on the dedicated stream skips redundant stream switch, wait_stream, and record_stream.
                stream_log.clear()
                cur_stream[0] = streams[0]
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x_bf16), x_bf16 * 2)
                self.assertEqual(stream_log, [("one_shot", "symm0")])
                cur_stream[0] = _FakeCudaStream("default", x_bf16.device, stream_log)

                # Oversized, unsupported dtype, and unaligned size fall back to c10d without disabling symm_mem.
                for fallback_x in (
                    torch.randn(1, 256 * 1024 // 2 + 2, dtype=torch.bfloat16),
                    torch.randn(1, 16, dtype=torch.float16),
                    torch.randn(1, 3, dtype=torch.bfloat16),
                ):
                    torch.testing.assert_close(tp_runtime.all_reduce_sum(fallback_x), fallback_x * 3)
                self.assertEqual(len(c10d_calls), 5)

                # torch.compile lowers to a single vxpu.tp_all_reduce_sum node and reuses buffer and stream.
                ops_ns: Any = getattr(torch.ops, "vxpu")
                captured_targets: list[Any] = []

                def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
                    del example_inputs
                    captured_targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
                    return gm.forward

                def fn(t: torch.Tensor) -> torch.Tensor:
                    return cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(t))

                with torch.no_grad():
                    torch.testing.assert_close(torch.compile(fn, backend=inspect_backend, fullgraph=True)(x_bf16), x_bf16 * 2)
                    inductor_fn = torch.compile(fn, backend="inductor", fullgraph=True)
                    torch.testing.assert_close(inductor_fn(x_bf16), x_bf16 * 2)
                    torch.testing.assert_close(inductor_fn(x_bf16), x_bf16 * 2)
                self.assertEqual(captured_targets, [ops_ns.tp_all_reduce_sum.default])
                self.assertEqual((len(allocs), len(rendezvous_calls), len(streams), len(one_shot_ptrs)), (1, 1, 1, 7))

                # destroy() releases buffer and stream so the next active group creates fresh ones.
                stream_log.clear()
                tp_runtime.destroy()
                with mock.patch.object(tp_runtime, "_group_name", "tp0"):
                    out3 = tp_runtime.all_reduce_sum(x_bf16)
                torch.testing.assert_close(out3, x_bf16 * 2)
                self.assertEqual((len(allocs), len(rendezvous_calls), len(streams)), (2, 2, 2))
                self.assertEqual(stream_log, expected_seq("symm1", "default", out3))

    def test_symm_mem_one_shot_dispatch_and_fallbacks(self) -> None:
        """Verifies one_shot_all_reduce threshold, env disable, return-tensor handoff, and missing-op fallback."""
        allocs: list[torch.Tensor] = []
        stream_log: list[tuple[Any, ...]] = []
        calls: list[str] = []
        one_shot_out_ptrs: list[int] = []
        consumed_ptrs: list[int] = []
        clone_calls = 0
        real_clone = torch.Tensor.clone

        def fake_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            buf = torch.empty(size, dtype=dtype, device=device)
            allocs.append(buf)
            return buf

        def fake_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
            self.assertEqual(group_name, "tp0")
            calls.append("one_shot")
            out = slot * 2
            one_shot_out_ptrs.append(out.data_ptr())
            return out

        def fake_two_shot(slot: torch.Tensor, group_name: str) -> None:
            self.assertEqual(group_name, "tp0")
            calls.append("two_shot")
            slot.mul_(3)

        def spy_clone(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal clone_calls
            clone_calls += 1
            return real_clone(self_t, *args, **kwargs)

        def consume(reduced: torch.Tensor) -> tuple[torch.Tensor, ...]:
            consumed_ptrs.append(reduced.data_ptr())
            return (reduced + 1,)

        small = torch.randn(1, 5120, dtype=torch.bfloat16)  # 10 KiB <= 32 KiB
        exact = torch.randn(1, 16384, dtype=torch.bfloat16)  # 32 KiB == default threshold
        large = torch.randn(1, 16386, dtype=torch.bfloat16)  # 32 KiB + 4 B > 32 KiB

        with (
            _fake_cuda_streams(stream_log),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(tp_runtime, "_group_name", "tp0"),
            mock.patch.object(tp_runtime, "_is_cuda_tensor", return_value=True),
            mock.patch.object(symm_mem, "empty", side_effect=fake_empty),
            mock.patch.object(symm_mem, "rendezvous", return_value=object()),
            mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=fake_one_shot),
            mock.patch.object(tp_runtime, "_symm_mem_two_shot_all_reduce_", side_effect=fake_two_shot),
            mock.patch.object(torch.Tensor, "clone", spy_clone),
        ):
            # 1. Small payloads (<= threshold) use one_shot_all_reduce without cloning, and pass its return tensor to consume.
            torch.testing.assert_close(tp_runtime.all_reduce_sum(small), small * 2)
            torch.testing.assert_close(tp_runtime.all_reduce_sum(exact), exact * 2)
            (into_small,) = tp_runtime.all_reduce_sum_into(small, consume)
            torch.testing.assert_close(into_small, small * 2 + 1)
            self.assertEqual(calls, ["one_shot", "one_shot", "one_shot"])
            self.assertEqual(clone_calls, 0)
            self.assertEqual(consumed_ptrs, [one_shot_out_ptrs[-1]])

            # 2. Larger payloads (> threshold), custom threshold, and VXPU_TP_SYMM_MEM_ONE_SHOT_MAX_BYTES=0 use two_shot_all_reduce_.
            calls.clear()
            consumed_ptrs.clear()
            out_large = tp_runtime.all_reduce_sum(large)
            torch.testing.assert_close(out_large, large * 3)
            self.assertNotEqual(out_large.data_ptr(), allocs[0].data_ptr())
            (into_large,) = tp_runtime.all_reduce_sum_into(large, consume)
            torch.testing.assert_close(into_large, large * 3 + 1)
            with plan.override_env("VXPU_TP_SYMM_MEM_ONE_SHOT_MAX_BYTES", "0"):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(small), small * 3)
                (into_off,) = tp_runtime.all_reduce_sum_into(small, consume)
                torch.testing.assert_close(into_off, small * 3 + 1)
            with plan.override_env("VXPU_TP_SYMM_MEM_ONE_SHOT_MAX_BYTES", "1024"):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(small), small * 3)
            self.assertEqual(calls, ["two_shot"] * 5)
            self.assertEqual(clone_calls, 3)  # Only all_reduce_sum clones slot; all_reduce_sum_into consumes slot in place.
            self.assertEqual(consumed_ptrs, [allocs[0].data_ptr(), allocs[0].data_ptr()])

            # 3. Missing torch.ops.symm_mem.one_shot_all_reduce op falls back cleanly to two_shot_all_reduce_.
            calls.clear()
            consumed_ptrs.clear()
            tp_runtime.destroy()
            two_shot_only = types.SimpleNamespace(two_shot_all_reduce_=object())
            with (
                mock.patch.object(tp_runtime, "_group_name", "tp0"),
                mock.patch.object(torch.ops, "symm_mem", two_shot_only),
            ):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(small), small * 3)
                (into_missing,) = tp_runtime.all_reduce_sum_into(small, consume)
                torch.testing.assert_close(into_missing, small * 3 + 1)
            self.assertEqual(calls, ["two_shot", "two_shot"])
            self.assertEqual(consumed_ptrs, [allocs[-1].data_ptr()])

    def test_symm_mem_rendezvous_failure_is_sticky_until_destroy(self) -> None:
        """Verifies rendezvous failure warns once, falls back to c10d, and resets on destroy."""
        rendezvous_attempts = 0
        c10d_calls = 0
        stream_log: list[tuple[Any, ...]] = []

        def fake_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            return torch.empty(size, dtype=dtype, device=device)

        def failing_rendezvous(buf: torch.Tensor, group: str) -> object:
            del buf, group
            nonlocal rendezvous_attempts
            rendezvous_attempts += 1
            raise RuntimeError("detected allocations from overlapping devices from different ranks")

        def fake_c10d(x: torch.Tensor, group_name: str) -> torch.Tensor:
            del group_name
            nonlocal c10d_calls
            c10d_calls += 1
            return x + 1

        x = torch.randn(1, 16, dtype=torch.bfloat16)
        with (
            _fake_cuda_streams(stream_log) as (streams, _),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(tp_runtime, "_group_name", "tp0"),
            mock.patch.object(tp_runtime, "_is_cuda_tensor", return_value=True),
            mock.patch.object(symm_mem, "empty", side_effect=fake_empty),
            mock.patch.object(symm_mem, "rendezvous", side_effect=failing_rendezvous),
            mock.patch.object(tp_runtime, "_c10d_all_reduce_sum", side_effect=fake_c10d),
        ):
            with self.assertLogs(tp_runtime.__name__, level="WARNING") as logs:
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x), x + 1)
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x), x + 1)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("symmetric-memory all-reduce", logs.output[0])
            self.assertIn("overlapping devices from different ranks", logs.output[0])
            self.assertIn("CUDA_VISIBLE_DEVICES", logs.output[0])
            self.assertIn("--device=cuda:<rank>", logs.output[0])
            self.assertIn("_c10d_functional.all_reduce", logs.output[0])
            self.assertEqual((rendezvous_attempts, c10d_calls, len(streams)), (1, 2, 0))
            tp_runtime.destroy()
            with (
                mock.patch.object(tp_runtime, "_group_name", "tp0"),
                self.assertLogs(tp_runtime.__name__, level="WARNING") as after_destroy_logs,
            ):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x), x + 1)
            self.assertEqual(len(after_destroy_logs.output), 1)
            self.assertEqual((rendezvous_attempts, c10d_calls, len(streams)), (2, 3, 0))

            tp_runtime.destroy()
            one_shot_attempts = 0

            def failing_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
                del slot, group_name
                nonlocal one_shot_attempts
                one_shot_attempts += 1
                raise RuntimeError("one_shot unsupported")

            with (
                mock.patch.object(tp_runtime, "_group_name", "tp0"),
                mock.patch.object(symm_mem, "rendezvous", return_value=object()),
                mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=failing_one_shot),
                self.assertLogs(tp_runtime.__name__, level="WARNING") as one_shot_logs,
            ):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x), x + 1)
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x), x + 1)
            self.assertEqual((one_shot_attempts, len(one_shot_logs.output), len(streams)), (1, 1, 1))
            self.assertEqual(stream_log, [("wait", "symm0", "default"), ("stream", "symm0"), ("wait", "default", "symm0")])
            self.assertIn("one_shot unsupported", one_shot_logs.output[0])
            self.assertIn("CUDA_VISIBLE_DEVICES", one_shot_logs.output[0])

    def test_two_rank_gloo_all_gather(self) -> None:
        """Verifies 2-rank CPU Gloo all_gather parity across dims, compile, and DefineFunction projection."""
        gen = torch.Generator().manual_seed(2027)
        expected: dict[str, torch.Tensor] = {
            "decode_neg1": torch.randn(1, 16, generator=gen),
            "multirow_neg1": torch.randn(3, 16, generator=gen),
            "dim0": torch.randn(4, 3, 4, generator=gen),
            "dim1": torch.randn(2, 6, 4, generator=gen),
            "empty_neg1": torch.empty(0, 8, dtype=torch.float32),
            "neg2": torch.randn(2, 6, 4, generator=gen),
        }
        dims = {"decode_neg1": -1, "multirow_neg1": -1, "dim0": 0, "dim1": 1, "empty_neg1": -1, "neg2": -2}
        x_lm, w_lm = torch.randn(2, 12, generator=gen), torch.randn(16, 12, generator=gen)
        expected["compiled_neg2"] = expected["neg2"]
        expected["define_fn_lm_head"] = torch.mm(x_lm, w_lm.t())

        with socket.socket() as s1, socket.socket() as s2:
            s1.bind(("127.0.0.1", 0))
            s2.bind(("127.0.0.1", 0))
            direct_port, worker_port = int(s1.getsockname()[1]), int(s2.getsockname()[1])

        ctx = mp.get_context("spawn")
        q: Queue[Any] = ctx.Queue()
        procs: list[Any] = []
        for rank in range(2):
            rank_cases: list[tuple[str, bytes, list[int], int]] = [
                (label, worker_server.tensor_to_bytes(shard), list(shard.shape), dim)
                for label, dim in dims.items()
                for shard in (expected[label].chunk(2, dim=dim)[rank].contiguous(),)
            ]
            w_shard = w_lm.chunk(2, dim=0)[rank].contiguous()
            proj_payload = [(worker_server.tensor_to_bytes(t), list(t.shape)) for t in (x_lm, w_shard)]
            proc = ctx.Process(target=_gloo_all_gather_rank_main, args=(rank, direct_port, worker_port, rank_cases, proj_payload, q))
            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join(timeout=60)
            self.assertEqual(proc.exitcode, 0)
        for rank, outputs, pg_alive, err in sorted((q.get(timeout=10) for _ in range(2)), key=lambda r: r[0]):
            self.assertEqual(err, "", f"rank {rank} failed: {err}")
            self.assertFalse(pg_alive, f"rank {rank} leaked distributed process group on close")
            for label, want in expected.items():
                raw, shape = outputs[label]
                got = worker_server.bytes_to_tensor(raw, shape, "float32", torch.device("cpu"))
                self.assertEqual(tuple(got.shape), tuple(want.shape), f"rank {rank} {label} shape mismatch")
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    def test_tp_all_reduce_hc_post_pre_rmsnorm_single_rank_meta_fake_and_compile(self) -> None:
        """Verifies single-rank parity, meta/FakeTensor shapes, validation, compile, and registry for fused op."""
        ops_ns: Any = getattr(torch.ops, "vxpu")
        impl_names = [i.name for i in plan.REGISTRY["vxpu::tp_all_reduce_hc_post_pre_rmsnorm"]]
        self.assertEqual(impl_names, ["gpu_symm_mem", "reference"])
        self.assertEqual(
            cast(Any, plan.Plan("cuda")).select("vxpu::tp_all_reduce_hc_post_pre_rmsnorm", "cuda", hc=4, hidden_size=5120).name,
            "gpu_symm_mem",
        )
        traits = worker_server._inspect_op(  # pyright: ignore[reportPrivateUsage]
            "vxpu.tp_all_reduce_hc_post_pre_rmsnorm.default",
            ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default,
        )
        self.assertFalse(traits.deterministic)

        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs(f"1x2x4x64 {dt}", "cpu", seed=11)
            want_next, want_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.hc_post_pre_rmsnorm(ops.tp_all_reduce_sum(y), residual, post, comb, pre_mix, weight, eps),
            )
            got_next, got_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default(y, residual, post, comb, pre_mix, weight, eps),
            )
            torch.testing.assert_close(got_next, want_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_normed, want_normed, atol=0.0, rtol=0.0)
            got_via_ops = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.tp_all_reduce_hc_post_pre_rmsnorm(y, residual, post, comb, pre_mix, weight, eps),
            )
            torch.testing.assert_close(got_via_ops[0], want_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_via_ops[1], want_normed, atol=0.0, rtol=0.0)

        y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs("1x2x4x64 bfloat16", "cpu", seed=12)
        with self.assertRaises(ValueError):
            ops.tp_all_reduce_hc_post_pre_rmsnorm(y[..., :32], residual, post, comb, pre_mix, weight, eps)

        meta_inputs = tuple(t.to("meta") for t in (y, residual, post, comb, pre_mix, weight))
        meta_next, meta_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default(*meta_inputs, eps),
        )
        self.assertEqual((tuple(meta_next.shape), meta_next.dtype, meta_next.device.type), (tuple(residual.shape), residual.dtype, "meta"))
        self.assertEqual((tuple(meta_normed.shape), meta_normed.dtype, meta_normed.device.type), (tuple(y.shape), residual.dtype, "meta"))

        with FakeTensorMode():
            f_next, f_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default(
                    torch.empty(y.shape, dtype=y.dtype),
                    torch.empty(residual.shape, dtype=residual.dtype),
                    torch.empty(post.shape, dtype=post.dtype),
                    torch.empty(comb.shape, dtype=comb.dtype),
                    torch.empty(pre_mix.shape, dtype=pre_mix.dtype),
                    torch.empty(weight.shape, dtype=weight.dtype),
                    eps,
                ),
            )
            self.assertEqual((tuple(f_next.shape), f_next.dtype), (tuple(residual.shape), residual.dtype))
            self.assertEqual((tuple(f_normed.shape), f_normed.dtype), (tuple(y.shape), residual.dtype))

        captured_targets: list[Any] = []

        def _capture(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
            del example_inputs
            captured_targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
            return gm.forward

        def _run_fused(
            y_in: torch.Tensor,
            res_in: torch.Tensor,
            post_in: torch.Tensor,
            comb_in: torch.Tensor,
            pre_in: torch.Tensor,
            w_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default(y_in, res_in, post_in, comb_in, pre_in, w_in, eps),
            )

        compiled = cast(Any, torch.compile(_run_fused, backend=_capture, fullgraph=True))
        comp_next, comp_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            compiled(y, residual, post, comb, pre_mix, weight),
        )
        want_next, want_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(ops.tp_all_reduce_sum(y), residual, post, comb, pre_mix, weight, eps),
        )
        self.assertEqual(
            captured_targets,
            [ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default, operator.getitem, operator.getitem],
        )
        torch.testing.assert_close(comp_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(comp_normed, want_normed, atol=0.0, rtol=0.0)

        r = check.run_check("vxpu::tp_all_reduce_hc_post_pre_rmsnorm", "reference", "1x2x4x64", device="cpu", repeat=1)
        self.assertTrue(r.passed)

    def test_tp_all_reduce_hc_post_pre_rmsnorm_symm_mem_zero_clone_and_fallbacks(self) -> None:
        """Verifies symm_mem feeds the reduced tensor directly to hc_post_pre_rmsnorm with zero clone, plus capture and fallbacks."""
        gpu_impl = next(i for i in plan.REGISTRY["vxpu::tp_all_reduce_hc_post_pre_rmsnorm"] if i.name == "gpu_symm_mem")
        allocs: list[torch.Tensor] = []
        stream_log: list[tuple[Any, ...]] = []
        recorded_streams: list[tuple[int, str]] = []
        one_shot_calls = 0
        one_shot_out_ptrs: list[int] = []
        c10d_calls = 0
        received_y_ptrs: list[int] = []
        clone_calls = 0
        real_hc_op = ops.hc_post_pre_rmsnorm
        real_clone = torch.Tensor.clone

        def fake_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            buf = torch.empty(size, dtype=dtype, device=device)
            allocs.append(buf)
            return buf

        def fake_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
            nonlocal one_shot_calls
            self.assertEqual(group_name, "tp0")
            one_shot_calls += 1
            out = slot * 2.0
            one_shot_out_ptrs.append(out.data_ptr())
            return out

        def fake_c10d(x: torch.Tensor, group_name: str) -> torch.Tensor:
            nonlocal c10d_calls
            self.assertEqual(group_name, "tp0")
            c10d_calls += 1
            return x * 2.0

        def fake_record_stream(tensor: torch.Tensor, stream: Any) -> None:
            recorded_streams.append((tensor.data_ptr(), str(stream.name)))

        def spy_hc(
            y_in: torch.Tensor,
            res_in: torch.Tensor,
            post_in: torch.Tensor,
            comb_in: torch.Tensor,
            pre_in: torch.Tensor,
            w_in: torch.Tensor,
            eps_in: float = 1e-6,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            received_y_ptrs.append(y_in.data_ptr())
            return cast(
                tuple[torch.Tensor, torch.Tensor],
                real_hc_op(y_in, res_in, post_in, comb_in, pre_in, w_in, eps_in),
            )

        def spy_clone(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal clone_calls
            clone_calls += 1
            return real_clone(self_t, *args, **kwargs)

        y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs("1x1x4x5120 bfloat16", "cpu", seed=17)
        want_next, want_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            real_hc_op(y * 2.0, residual, post, comb, pre_mix, weight, eps),
        )

        with (
            _fake_cuda_streams(stream_log) as (streams, _),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(tp_runtime, "_group_name", "tp0"),
            mock.patch.object(tp_runtime, "_is_cuda_tensor", return_value=True),
            mock.patch.object(symm_mem, "empty", side_effect=fake_empty),
            mock.patch.object(symm_mem, "rendezvous", return_value=object()),
            mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=fake_one_shot),
            mock.patch.object(tp_runtime, "_c10d_all_reduce_sum", side_effect=fake_c10d),
            mock.patch.object(tp_runtime, "_record_stream", side_effect=fake_record_stream),
            mock.patch.object(ops, "hc_post_pre_rmsnorm", side_effect=spy_hc),
            mock.patch.object(torch.Tensor, "clone", spy_clone),
        ):
            # Eager symm_mem path: switches to symm_stream, consumes reduced tensor directly (zero clone), records both outputs.
            got_next, got_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps),
            )
            torch.testing.assert_close(got_next, want_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_normed, want_normed, atol=0.0, rtol=0.0)
            self.assertEqual((one_shot_calls, c10d_calls, clone_calls, len(allocs), len(streams)), (1, 0, 0, 1, 1))
            self.assertEqual(received_y_ptrs, [one_shot_out_ptrs[-1]])
            self.assertEqual(stream_log, [("wait", "symm0", "default"), ("stream", "symm0"), ("wait", "default", "symm0")])
            self.assertEqual(
                recorded_streams,
                [(got_next.data_ptr(), "default"), (got_normed.data_ptr(), "default")],
            )

            # CUDA graph capture path: stays on capture stream with zero clone, zero stream sync, and buffer reuse.
            stream_log.clear()
            recorded_streams.clear()
            received_y_ptrs.clear()
            with mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True):
                cap_next, cap_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps),
                )
            torch.testing.assert_close(cap_next, want_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(cap_normed, want_normed, atol=0.0, rtol=0.0)
            self.assertEqual((one_shot_calls, c10d_calls, clone_calls, len(allocs)), (2, 0, 0, 1))
            self.assertEqual(received_y_ptrs, [one_shot_out_ptrs[-1]])
            self.assertEqual((stream_log, recorded_streams), ([], []))

            # Consumer failure after one_shot_all_reduce must propagate without c10d fallback or disabling symm_mem.
            with (
                mock.patch.object(ops, "hc_post_pre_rmsnorm", side_effect=RuntimeError("consumer boom")),
                self.assertRaisesRegex(RuntimeError, "consumer boom"),
            ):
                gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps)
            self.assertEqual((one_shot_calls, c10d_calls, tp_runtime._symm_mem_unavailable), (3, 0, False))  # pyright: ignore[reportPrivateUsage]

            # Fallbacks: VXPU_TP_SYMM_MEM=0 and unsupported float16 use c10d all-reduce + hc_post_pre_rmsnorm.
            with mock.patch.dict("os.environ", {"VXPU_TP_SYMM_MEM": "0"}):
                off_next, off_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps),
                )
            torch.testing.assert_close(off_next, want_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(off_normed, want_normed, atol=0.0, rtol=0.0)
            self.assertEqual((one_shot_calls, c10d_calls), (3, 1))

            y16, res16, post16, comb16, pre16, w16, eps16 = hc_fused_mod.inputs("1x1x4x128 float16", "cpu", seed=18)
            f16_next, f16_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                gpu_impl.fn(y16, res16, post16, comb16, pre16, w16, eps16),
            )
            want16_next, want16_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                real_hc_op(y16 * 2.0, res16, post16, comb16, pre16, w16, eps16),
            )
            torch.testing.assert_close(f16_next, want16_next, atol=0.0, rtol=0.0)
            torch.testing.assert_close(f16_normed, want16_normed, atol=0.0, rtol=0.0)
            self.assertEqual((one_shot_calls, c10d_calls), (3, 2))

        # Single-rank fallback via gpu_symm_mem runs cleanly without touching collectives.
        tp_runtime.destroy()
        sr_next, sr_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps),
        )
        want_sr_next, want_sr_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(ops.tp_all_reduce_sum(y), residual, post, comb, pre_mix, weight, eps),
        )
        torch.testing.assert_close(sr_next, want_sr_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(sr_normed, want_sr_normed, atol=0.0, rtol=0.0)

    @testutil.requires_cuda_triton
    def test_tp_all_reduce_hc_post_pre_rmsnorm_cuda_compile_and_cudagraph(self) -> None:
        """Verifies CUDA parity, torch.compile(mode='reduce-overhead'), and CUDAGraph replay."""
        y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=19)
        want_next, want_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(ops.tp_all_reduce_sum(y), residual, post, comb, pre_mix, weight, eps),
        )

        class _Mod(torch.nn.Module):
            def forward(
                self,
                y_in: torch.Tensor,
                res_in: torch.Tensor,
                post_in: torch.Tensor,
                comb_in: torch.Tensor,
                pre_in: torch.Tensor,
                w_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.tp_all_reduce_hc_post_pre_rmsnorm(y_in, res_in, post_in, comb_in, pre_in, w_in, eps),
                )

        try:
            compiled = cast(Any, torch.compile(_Mod(), mode="reduce-overhead", fullgraph=True))
            for _ in range(3):
                got_next, got_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    compiled(y, residual, post, comb, pre_mix, weight),
                )
                torch.testing.assert_close(got_next, want_next, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(got_normed, want_normed, atol=2e-2, rtol=2e-2)

            graph = torch.cuda.CUDAGraph()
            static_y = y.clone()
            static_res = residual.clone()
            static_post = post.clone()
            static_comb = comb.clone()
            static_pre = pre_mix.clone()
            static_w = weight.clone()
            ops.tp_all_reduce_hc_post_pre_rmsnorm(static_y, static_res, static_post, static_comb, static_pre, static_w, eps)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                cg_next, cg_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.tp_all_reduce_hc_post_pre_rmsnorm(
                        static_y, static_res, static_post, static_comb, static_pre, static_w, eps
                    ),
                )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cg_next, want_next, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(cg_normed, want_normed, atol=2e-2, rtol=2e-2)
        finally:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]

    def test_symm_mem_l2_prefetch_overlap_and_fallbacks(self) -> None:
        """Verifies side-stream l2_prefetch fork/join ordering, parity, compile, and non-CUDA no-ops."""
        ops_ns: Any = getattr(torch.ops, "vxpu")
        gpu_impl = next(i for i in plan.REGISTRY["vxpu::tp_all_reduce_hc_post_pre_rmsnorm"] if i.name == "gpu_symm_mem")
        x = torch.randn(1, 5120, dtype=torch.bfloat16)
        w0 = torch.randn(64, 128, dtype=torch.bfloat16)
        w1 = torch.randn(64, 128, dtype=torch.bfloat16)
        y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs("1x1x4x5120 bfloat16", "cpu", seed=20)
        real_hc_op = ops.hc_post_pre_rmsnorm
        stream_log: list[tuple[Any, ...]] = []
        prefetch_calls: list[tuple[int, int]] = []

        def spy_prefetch(tensor: torch.Tensor, num_ctas: int = 16) -> torch.Tensor:
            cur = cast(_FakeCudaStream, torch.cuda.current_stream(tensor.device))
            prefetch_calls.append((tensor.data_ptr(), num_ctas))
            stream_log.append(("l2_prefetch", tensor.data_ptr(), num_ctas, cur.name))
            return tensor.new_zeros((num_ctas,), dtype=torch.int32)

        def fake_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            return torch.empty(size, dtype=dtype, device=device)

        def fake_is_cuda(t: torch.Tensor) -> bool:
            return t is not weight

        # CPU, single-rank, meta, FakeTensor, and torch.compile accept prefetch_w* cleanly.
        with mock.patch.object(ops, "l2_prefetch", side_effect=spy_prefetch):
            torch.testing.assert_close(cast(torch.Tensor, ops.tp_all_reduce_sum(x, w0, w1)), x)
            want_sr = cast(tuple[torch.Tensor, torch.Tensor], real_hc_op(y, residual, post, comb, pre_mix, weight, eps))
            got_sr = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.tp_all_reduce_hc_post_pre_rmsnorm(
                    y, residual, post, comb, pre_mix, weight, eps, prefetch_w0=w0, prefetch_w1=w1
                ),
            )
            torch.testing.assert_close(got_sr[0], want_sr[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_sr[1], want_sr[1], atol=0.0, rtol=0.0)
            self.assertEqual(prefetch_calls, [])

        meta_ar = cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(x.to("meta"), w0.to("meta"), w1.to("meta")))
        self.assertEqual((tuple(meta_ar.shape), meta_ar.device.type), (tuple(x.shape), "meta"))
        with FakeTensorMode() as fake_mode:
            fa = cast(
                torch.Tensor,
                ops_ns.tp_all_reduce_sum.default(
                    fake_mode.from_tensor(x), fake_mode.from_tensor(w0), fake_mode.from_tensor(w1)
                ),
            )
            fn_next, fn_norm = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_ns.tp_all_reduce_hc_post_pre_rmsnorm.default(
                    fake_mode.from_tensor(y),
                    fake_mode.from_tensor(residual),
                    fake_mode.from_tensor(post),
                    fake_mode.from_tensor(comb),
                    fake_mode.from_tensor(pre_mix),
                    fake_mode.from_tensor(weight),
                    eps,
                    False,
                    fake_mode.from_tensor(w0),
                    fake_mode.from_tensor(w1),
                ),
            )
            self.assertEqual(
                (tuple(fa.shape), tuple(fn_next.shape), tuple(fn_norm.shape)),
                (tuple(x.shape), tuple(residual.shape), tuple(y.shape)),
            )

        captured_targets: list[Any] = []

        def _capture_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Any:
            del example_inputs
            captured_targets.extend(n.target for n in gm.graph.nodes if n.op == "call_function")
            return gm.forward

        def _compiled_ar(t: torch.Tensor, pw0: torch.Tensor, pw1: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, ops_ns.tp_all_reduce_sum.default(t, pw0, pw1))

        torch.testing.assert_close(torch.compile(_compiled_ar, backend=_capture_backend, fullgraph=True)(x, w0, w1), x)
        self.assertEqual(captured_targets, [ops_ns.tp_all_reduce_sum.default])

        def fake_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
            self.assertEqual(group_name, "tp0")
            stream_log.append(("one_shot", cast(_FakeCudaStream, torch.cuda.current_stream(slot.device)).name))
            return slot * 2.0

        def spy_hc(
            y_in: torch.Tensor,
            res_in: torch.Tensor,
            post_in: torch.Tensor,
            comb_in: torch.Tensor,
            pre_in: torch.Tensor,
            w_in: torch.Tensor,
            eps_in: float = 1e-6,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            stream_log.append(("consume", cast(_FakeCudaStream, torch.cuda.current_stream(y_in.device)).name))
            return cast(tuple[torch.Tensor, torch.Tensor], real_hc_op(y_in, res_in, post_in, comb_in, pre_in, w_in, eps_in))

        want_hc = cast(tuple[torch.Tensor, torch.Tensor], real_hc_op(y * 2.0, residual, post, comb, pre_mix, weight, eps))
        with (
            _fake_cuda_streams(stream_log) as (streams, cur_stream),
            mock.patch.object(dist, "is_initialized", return_value=True),
            mock.patch.object(tp_runtime, "_group_name", "tp0"),
            mock.patch.object(tp_runtime, "_is_cuda_tensor", side_effect=fake_is_cuda),
            mock.patch.object(symm_mem, "empty", side_effect=fake_empty),
            mock.patch.object(symm_mem, "rendezvous", return_value=object()),
            mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", side_effect=fake_one_shot),
            mock.patch.object(ops, "l2_prefetch", side_effect=spy_prefetch),
            mock.patch.object(ops, "hc_post_pre_rmsnorm", side_effect=spy_hc),
        ):
            # Eager symm_mem forks side stream before one_shot_all_reduce, launches l2_prefetch on side, and joins.
            out = cast(torch.Tensor, ops.tp_all_reduce_sum(x, w0, w1))
            torch.testing.assert_close(out, x * 2.0)
            self.assertEqual(len(streams), 2)
            self.assertEqual(
                stream_log,
                [
                    ("wait", "symm0", "default"),
                    ("stream", "symm0"),
                    ("wait", "symm1", "symm0"),
                    ("one_shot", "symm0"),
                    ("stream", "symm1"),
                    ("l2_prefetch", w0.data_ptr(), 16, "symm1"),
                    ("l2_prefetch", w1.data_ptr(), 16, "symm1"),
                    ("wait", "symm0", "symm1"),
                    ("wait", "default", "symm0"),
                    ("record", out.data_ptr(), "default"),
                ],
            )

            # Capture path reuses cached side stream, overlaps l2_prefetch with one_shot + hc consumer, and joins cleanly.
            stream_log.clear()
            cur_stream[0] = _FakeCudaStream("capture", y.device, stream_log)
            with mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True):
                got_next, got_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    gpu_impl.fn(y, residual, post, comb, pre_mix, weight, eps, False, w0, w1),
                )
            torch.testing.assert_close(got_next, want_hc[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_normed, want_hc[1], atol=0.0, rtol=0.0)
            self.assertEqual(len(streams), 2)
            self.assertEqual(
                stream_log,
                [
                    ("wait", "symm1", "capture"),
                    ("one_shot", "capture"),
                    ("stream", "symm1"),
                    ("l2_prefetch", w0.data_ptr(), 16, "symm1"),
                    ("l2_prefetch", w1.data_ptr(), 16, "symm1"),
                    ("consume", "capture"),
                    ("wait", "capture", "symm1"),
                ],
            )

            # Non-CUDA and non-contiguous prefetch tensors are ignored; prefetch_w1 alone still prefetches.
            stream_log.clear()
            with mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x, weight, w0.t()), x * 2.0)
            self.assertEqual(stream_log, [("one_shot", "capture")])

            stream_log.clear()
            with mock.patch.object(tp_runtime, "_is_capturing_cuda", return_value=True):
                torch.testing.assert_close(tp_runtime.all_reduce_sum(x, None, w1), x * 2.0)
            self.assertEqual(
                stream_log,
                [
                    ("wait", "symm1", "capture"),
                    ("one_shot", "capture"),
                    ("stream", "symm1"),
                    ("l2_prefetch", w1.data_ptr(), 16, "symm1"),
                    ("wait", "capture", "symm1"),
                ],
            )

            tp_runtime.destroy()
            self.assertEqual(tp_runtime._prefetch_streams, {})  # pyright: ignore[reportPrivateUsage]

    @testutil.requires_cuda_triton
    def test_tp_all_reduce_l2_prefetch_cuda_compile_and_cudagraph(self) -> None:
        """Verifies real CUDA side-stream l2_prefetch overlap under CUDAGraph capture and torch.compile."""
        x = torch.randn(1, 5120, dtype=torch.bfloat16, device="cuda")
        w0 = torch.randn(1024, 512, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
        w1 = torch.randn(1024, 512, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
        w0_before, w1_before = w0.clone(), w1.clone()
        y, residual, post, comb, pre_mix, weight, eps = hc_fused_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=21)
        want_next, want_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(y * 2.0, residual, post, comb, pre_mix, weight, eps),
        )
        real_l2_prefetch = ops.l2_prefetch
        prefetch_calls: list[tuple[int, int, torch.cuda.Stream]] = []

        def spy_l2_prefetch(tensor: torch.Tensor, num_ctas: int = 16) -> torch.Tensor:
            prefetch_calls.append((tensor.data_ptr(), num_ctas, torch.cuda.current_stream(tensor.device)))
            return cast(torch.Tensor, real_l2_prefetch(tensor, num_ctas))

        def fake_cuda_empty(size: tuple[int, ...], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            return torch.empty(size, dtype=dtype, device=device)

        def fake_cuda_rendezvous(buf: torch.Tensor, group_name: str) -> object:
            del buf, group_name
            return object()

        def fake_cuda_one_shot(slot: torch.Tensor, group_name: str) -> torch.Tensor:
            del group_name
            return slot * 2.0

        def fake_cuda_two_shot(slot: torch.Tensor, group_name: str) -> None:
            del group_name
            slot.mul_(2.0)

        def fake_is_initialized() -> bool:
            return True

        try:
            # Use direct replacements instead of MagicMock(side_effect=...) so
            # call_args_list does not retain CUDAGraph pool tensor references.
            with (
                mock.patch.object(dist, "is_initialized", fake_is_initialized),
                mock.patch.object(tp_runtime, "_group_name", "tp0"),
                mock.patch.object(symm_mem, "empty", fake_cuda_empty),
                mock.patch.object(symm_mem, "rendezvous", fake_cuda_rendezvous),
                mock.patch.object(tp_runtime, "_symm_mem_one_shot_all_reduce", fake_cuda_one_shot),
                mock.patch.object(tp_runtime, "_symm_mem_two_shot_all_reduce_", fake_cuda_two_shot),
                mock.patch.object(ops, "l2_prefetch", spy_l2_prefetch),
            ):
                # Warm up symm_mem buffer, side stream, and Triton l2_prefetch kernel before CUDA graph capture.
                _ = ops.tp_all_reduce_sum(x, w0, w1)
                _ = ops.tp_all_reduce_hc_post_pre_rmsnorm(
                    y, residual, post, comb, pre_mix, weight, eps, prefetch_w0=w0, prefetch_w1=w1
                )
                torch.cuda.synchronize()
                prefetch_calls.clear()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    capture_stream = torch.cuda.current_stream(x.device)
                    cg_ar = cast(torch.Tensor, ops.tp_all_reduce_sum(x, w0, w1))
                    cg_next, cg_normed = cast(
                        tuple[torch.Tensor, torch.Tensor],
                        ops.tp_all_reduce_hc_post_pre_rmsnorm(
                            y, residual, post, comb, pre_mix, weight, eps, prefetch_w0=w0, prefetch_w1=w1
                        ),
                    )
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(cg_ar, x * 2.0)
                torch.testing.assert_close(cg_next, want_next, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(cg_normed, want_normed, atol=2e-2, rtol=2e-2)
                self.assertEqual(
                    [(ptr, ctas) for ptr, ctas, _ in prefetch_calls],
                    [(w0.data_ptr(), 16), (w1.data_ptr(), 16), (w0.data_ptr(), 16), (w1.data_ptr(), 16)],
                )
                for _, _, stream in prefetch_calls:
                    self.assertNotEqual(stream, capture_stream)

                class _Mod(torch.nn.Module):
                    def forward(self, t: torch.Tensor, pw0: torch.Tensor, pw1: torch.Tensor) -> torch.Tensor:
                        return cast(torch.Tensor, ops.tp_all_reduce_sum(t, pw0, pw1))

                compiled = cast(Any, torch.compile(_Mod(), mode="reduce-overhead", fullgraph=True))
                for _ in range(3):
                    torch.testing.assert_close(cast(torch.Tensor, compiled(x, w0, w1)), x * 2.0)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(w0, w0_before))
                self.assertTrue(torch.equal(w1, w1_before))
        finally:
            tp_runtime.destroy()
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]


if __name__ == "__main__":
    unittest.main()
