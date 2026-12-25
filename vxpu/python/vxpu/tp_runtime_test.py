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

"""Unit tests for vxpu::tp_all_reduce_sum and the lazy TP process-group runtime."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.queues import Queue
import socket
from typing import Any, cast
import unittest

import grpc
import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode

from . import ops, plan, tp_runtime, worker_pb2, worker_pb2_grpc, worker_server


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


def _run_swiglu_worker(
    tensors: list[torch.Tensor], *, sharded: bool, tp_config: tp_runtime.TPConfig | None
) -> tuple[torch.Tensor, bool]:
    """Runs a compiled SwiGLU DefineFunction on TensorWorker and returns (output, pg_alive_after_close)."""
    server, servicer = worker_server.create_server(max_workers=2, device="cpu", keep_alive_s=0, tp_config=tp_config)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        stub = worker_pb2_grpc.TensorWorkerStub(channel)
        sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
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
        graph_ops, out_slot = _swiglu_ops(sharded=sharded)
        fn = stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name="tp_swiglu" if sharded else "ref_swiglu",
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
    finally:
        channel.close()
        server.stop(grace=1)
        servicer.close()
    return out, dist.is_initialized()


def _gloo_rank_main(
    rank: int, world_size: int, master_port: int, payload: list[tuple[bytes, list[int]]], result_queue: Queue[Any]
) -> None:
    try:
        tensors = [worker_server.bytes_to_tensor(d, s, "float32", torch.device("cpu")) for d, s in payload]
        cfg = tp_runtime.TPConfig(rank=rank, world_size=world_size, master_addr="127.0.0.1", master_port=master_port)
        out, pg_alive = _run_swiglu_worker(tensors, sharded=True, tp_config=cfg)
        result_queue.put((rank, worker_server.tensor_to_bytes(out), list(out.shape), pg_alive, ""))
    except Exception as exc:
        result_queue.put((rank, b"", [], True, f"{type(exc).__name__}: {exc}"))


class TPRuntimeTest(unittest.TestCase):
    """Verifies vxpu::tp_all_reduce_sum single-rank, FakeTensor, Inductor, and 2-rank Gloo execution."""

    def tearDown(self) -> None:
        tp_runtime.destroy()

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

    def test_two_rank_gloo_swiglu_define_function(self) -> None:
        """Executes a 2-rank sharded SwiGLU MLP DefineFunction over CPU Gloo and matches unsharded output."""
        gen = torch.Generator().manual_seed(2026)
        x = torch.randn(4, 16, generator=gen)
        w_gate, w_up = torch.randn(32, 16, generator=gen), torch.randn(32, 16, generator=gen)
        w_down, b_down = torch.randn(16, 32, generator=gen), torch.randn(16, generator=gen)
        ref_out, ref_pg_alive = _run_swiglu_worker([x, w_gate, w_up, w_down, b_down], sharded=False, tp_config=None)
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


if __name__ == "__main__":
    unittest.main()
