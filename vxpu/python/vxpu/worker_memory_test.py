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

"""Tests for tiered TensorWorker memory management and swapping."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
from typing import TYPE_CHECKING, cast
import unittest
from unittest import mock
import weakref

if TYPE_CHECKING:
    import grpc
    import torch
    from . import ops, plan, testutil, worker_memory, worker_pb2, worker_pb2_grpc, worker_server, xla_runtime

try:
    import torch

    _has_torch = True
except ImportError:
    _has_torch = False

if _has_torch:
    import grpc
    from . import ops, plan, testutil, worker_memory, worker_pb2, worker_pb2_grpc, worker_server, xla_runtime


def _start_worker(
    device: str,
    swap_config: worker_memory.SwapConfig,
    *,
    keep_alive_s: int = 0,
    blob_dir: str = "",
) -> tuple[grpc.Server, worker_server.TensorWorkerServicer, grpc.Channel, worker_pb2_grpc.TensorWorkerStub]:
    server, servicer = worker_server.create_server(
        max_workers=2,
        device=device,
        keep_alive_s=keep_alive_s,
        swap_config=swap_config,
        blob_dir=blob_dir,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(
        f"127.0.0.1:{port}",
        options=[
            ("grpc.max_receive_message_length", worker_server.MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", worker_server.MAX_MESSAGE_BYTES),
        ],
    )
    stub = worker_pb2_grpc.TensorWorkerStub(channel)
    return server, servicer, channel, stub


def _write_safetensors(blob_dir: Path, tensors: Mapping[str, torch.Tensor]) -> str:
    dtype_tags: dict[torch.dtype, str] = {
        torch.float32: "F32",
        torch.bfloat16: "BF16",
    }
    header: dict[str, object] = {}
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
    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    sha = hashlib.sha256(payload).hexdigest()
    (blob_dir / sha).write_bytes(payload)
    return sha


def _put(
    stub: worker_pb2_grpc.TensorWorkerStub,
    sid: str,
    tensor: torch.Tensor,
) -> int:
    resp = stub.PutTensor(
        worker_pb2.PutTensorRequest(
            session_id=sid,
            shape=list(tensor.shape),
            dtype=worker_server.dtype_to_name(tensor.dtype),
            data=worker_server.tensor_to_bytes(tensor),
        )
    )
    return int(resp.tensor.handle)


def _get(
    stub: worker_pb2_grpc.TensorWorkerStub,
    sid: str,
    handle: int,
) -> torch.Tensor:
    resp = stub.GetTensor(worker_pb2.GetTensorRequest(session_id=sid, handle=handle))
    return worker_server.bytes_to_tensor(
        resp.data, list(resp.tensor.shape), resp.tensor.dtype, torch.device("cpu")
    )


def _h(handle: int) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(tensor_handle=handle)


def _i(val: int) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(int_val=val)


def _f(val: float) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(float_val=val)


def _b(val: bool) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(bool_val=val)


def _seq(*vals: int) -> worker_pb2.OpArg:
    return worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[_i(v) for v in vals]))


def _run_op(
    stub: worker_pb2_grpc.TensorWorkerStub,
    sid: str,
    op: str,
    *args: worker_pb2.OpArg,
) -> int:
    resp = stub.RunOp(worker_pb2.RunOpRequest(session_id=sid, op=op, args=list(args)))
    return int(resp.result.tensor.handle)


@unittest.skipUnless(_has_torch, "requires torch")
class TestWorkerTieredSwapping(unittest.TestCase):
    """Tests tiered device -> host RAM -> local disk swapping over TensorWorker RPCs."""

    def test_factory_op_budget_and_direct_to_disk_spill(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vxpu-swap-direct-") as tmp_dir:
            # Budget holds 1024B on device and 1024B in host RAM.
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=1024,
                host_budget_bytes=1024,
                spill_dir=tmp_dir,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid_a = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                sid_b = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                # Put a 1024B tensor in session A, then create a 1024B tensor via a factory op
                # (empty input_handles); pin_and_fault must still enforce device_budget_bytes on exit.
                h_small = _put(stub, sid_a, torch.ones((16, 16), dtype=torch.float32))
                zeros_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid_a,
                        op="aten.zeros.default",
                        args=[
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[worker_pb2.OpArg(int_val=16), worker_pb2.OpArg(int_val=16)],
                                    is_tuple=False,
                                )
                            )
                        ],
                    )
                )
                h_factory = int(zeros_resp.result.tensor.handle)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_small), worker_memory.Tier.HOST)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_factory), worker_memory.Tier.DEVICE)
                self.assertLessEqual(servicer.memory.stats().device_bytes, 1024)

                # Spilling session B directly to disk must not disturb session A's host-tier tensor.
                h_b = _put(stub, sid_b, torch.full((16, 16), 3.0, dtype=torch.float32))
                # Putting h_b evicted h_factory to host and h_small to disk; bring h_small back to host
                # by freeing h_factory and checking host occupancy before direct spill.
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid_a, handles=[h_factory]))
                h_host = _put(stub, sid_a, torch.full((16, 16), 2.0, dtype=torch.float32))
                # Now h_b (1024B) is in HOST and h_host (1024B) is on DEVICE.
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.HOST)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_host), worker_memory.Tier.DEVICE)

                # spill_session(..., to_disk=True) moves h_host straight to DISK while h_b stays in HOST.
                self.assertEqual(servicer.spill_session(sid_a, to_disk=True), 1)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_host), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.HOST)

                # Putting an oversized (2048B > host_budget_bytes=1024) tensor spills it straight to DISK
                # without evicting h_b from HOST.
                h_big = _put(stub, sid_a, torch.arange(512, dtype=torch.float32))
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_big), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.HOST)
                self.assertTrue(
                    torch.equal(_get(stub, sid_a, h_big), torch.arange(512, dtype=torch.float32))
                )
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_non_swappable_device_stays_resident_and_alias_bytes_deduplicated(self) -> None:
        cfg = worker_memory.SwapConfig(device_budget_bytes=64, host_budget_bytes=0)
        mgr = worker_memory.TensorMemoryManager(cfg)
        try:
            # Non-swappable devices (such as meta) stay device-resident even with a tight budget.
            meta_t = torch.empty((16, 16), dtype=torch.float32, device="meta")
            mgr.store("s_meta", 1, meta_t)
            self.assertEqual(mgr.handle_tier("s_meta", 1), worker_memory.Tier.DEVICE)
            self.assertEqual(mgr.spill_session("s_meta", to_disk=True), 0)
            self.assertEqual(mgr.handle_tier("s_meta", 1), worker_memory.Tier.DEVICE)
            mgr.free_session("s_meta")

            # Aliased storage is counted once in device_bytes and returns to 0 when all aliases free.
            base = torch.zeros((4, 4), dtype=torch.float32)  # 64 bytes
            view = base[0]  # 16-byte view over the same 64-byte storage
            mgr.store("s_alias", 1, base)
            mgr.store("s_alias", 2, view)
            self.assertEqual(mgr.stats().device_bytes, 64)
            self.assertEqual(mgr.handle_tier("s_alias", 1), worker_memory.Tier.DEVICE)
            self.assertEqual(mgr.handle_tier("s_alias", 2), worker_memory.Tier.DEVICE)

            # Freeing base first and view second must decrement by the tracked 64 bytes back to 0.
            mgr.free_handles("s_alias", [1])
            self.assertEqual(mgr.stats().device_bytes, 64)
            mgr.free_handles("s_alias", [2])
            self.assertEqual(mgr.stats().device_bytes, 0)
        finally:
            mgr.close()

    def test_enforcement_failure_rolls_back_stored_handles(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vxpu-swap-err-") as tmp_dir:
            # Point spill_dir beneath a regular file so spill directory creation raises OSError.
            blocker = Path(tmp_dir) / "blocker"
            blocker.write_text("x", encoding="utf-8")
            bad_spill_dir = str(blocker / "nested")
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=0,
                host_budget_bytes=0,
                spill_dir=bad_spill_dir,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                session = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]

                # PutTensor rolls back its newly stored handle when post-store enforcement fails.
                with self.assertRaises(grpc.RpcError) as put_ctx:
                    _put(stub, sid, torch.ones((4, 4), dtype=torch.float32))
                self.assertEqual(put_ctx.exception.code(), grpc.StatusCode.INTERNAL)
                self.assertEqual(session.tensor_handles(), [])

                # RunOp rolls back output handles when exit budget enforcement fails.
                with self.assertRaises(grpc.RpcError) as op_ctx:
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.zeros.default",
                            args=[
                                worker_pb2.OpArg(
                                    sequence_val=worker_pb2.OpArgList(
                                        items=[worker_pb2.OpArg(int_val=4)],
                                        is_tuple=False,
                                    )
                                )
                            ],
                        )
                    )
                self.assertEqual(op_ctx.exception.code(), grpc.StatusCode.INTERNAL)
                self.assertEqual(session.tensor_handles(), [])

                # CallFunction rolls back output handles and aborts with INTERNAL (not UNKNOWN).
                fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="make_zeros",
                        num_inputs=0,
                        ops=[
                            worker_pb2.FunctionOp(
                                op="aten.zeros.default",
                                args=[
                                    worker_pb2.OpArg(
                                        sequence_val=worker_pb2.OpArgList(
                                            items=[worker_pb2.OpArg(int_val=4)],
                                            is_tuple=False,
                                        )
                                    )
                                ],
                            )
                        ],
                        output_slots=[0],
                    )
                )
                with self.assertRaises(grpc.RpcError) as call_ctx:
                    stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn.handle,
                            input_handles=[],
                        )
                    )
                self.assertEqual(call_ctx.exception.code(), grpc.StatusCode.INTERNAL)
                self.assertEqual(session.tensor_handles(), [])
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_tiered_spill_and_fault_across_run_op_and_call_function(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vxpu-swap-test-") as tmp_dir:
            spill_path = Path(tmp_dir)
            # Each 16x16 float32 tensor is 1024 bytes; budget holds 1 tensor on device and 1 in host RAM.
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=1024,
                host_budget_bytes=1024,
                spill_dir=tmp_dir,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                gen = torch.Generator().manual_seed(7)
                a = torch.randn((16, 16), dtype=torch.float32, generator=gen)
                b = torch.randn((16, 16), dtype=torch.float32, generator=gen)
                c = torch.randn((16, 16), dtype=torch.float32, generator=gen)

                h_a = _put(stub, sid, a)
                h_b = _put(stub, sid, b)
                h_c = _put(stub, sid, c)

                # Oldest tensor (a) spilled to disk, b to host RAM, newest (c) stays on device.
                self.assertEqual(servicer.memory.handle_tier(sid, h_a), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.handle_tier(sid, h_b), worker_memory.Tier.HOST)
                self.assertEqual(servicer.memory.handle_tier(sid, h_c), worker_memory.Tier.DEVICE)
                self.assertEqual(len(list(spill_path.iterdir())), 1)

                # RunOp uses a (on disk) and b (in host RAM) together; both stay pinned during execution.
                mm_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.mm.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_a),
                            worker_pb2.OpArg(tensor_handle=h_b),
                        ],
                    )
                )
                h_mm = int(mm_resp.result.tensor.handle)
                self.assertTrue(torch.equal(_get(stub, sid, h_mm), a @ b))

                # Budgets remain enforced after RunOp and GetTensor complete.
                stats = servicer.memory.stats()
                self.assertLessEqual(stats.device_bytes, 1024)
                self.assertLessEqual(stats.host_bytes, 1024)
                self.assertGreater(stats.evictions_to_disk, 0)
                self.assertGreater(stats.faults_from_disk, 0)
                self.assertGreater(stats.faults_from_host, 0)

                # CallFunction faults handles from disk and host RAM and frees dead handle cleanly.
                fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid,
                        name="affine",
                        num_inputs=3,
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
                                    worker_pb2.OpArg(value_slot=3),
                                    worker_pb2.OpArg(value_slot=2),
                                ],
                            ),
                        ],
                        output_slots=[4],
                    )
                )
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid,
                        handle=fn.handle,
                        input_handles=[h_a, h_b, h_c],
                        free_handles=[h_mm],
                    )
                )
                h_out = int(call_resp.outputs[0].handle)
                self.assertTrue(torch.equal(_get(stub, sid, h_out), a @ b + c))

                # FreeTensors deletes spill files for freed disk handles.
                disk_handles = [
                    h
                    for h in (h_a, h_b, h_c, h_out)
                    if servicer.memory.handle_tier(sid, h) == worker_memory.Tier.DISK
                ]
                self.assertGreater(len(disk_handles), 0)
                files_before = len(list(spill_path.iterdir()))
                free_resp = stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid, handles=[disk_handles[0]])
                )
                self.assertEqual(free_resp.freed_count, 1)
                self.assertEqual(len(list(spill_path.iterdir())), files_before - 1)

                # CloseSession cleans up all remaining handles and removes every spill file.
                close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(close_resp.freed_tensors, 3)
                self.assertEqual(list(spill_path.iterdir()), [])
                end_stats = servicer.memory.stats()
                self.assertEqual(end_stats.device_bytes, 0)
                self.assertEqual(end_stats.host_bytes, 0)
                self.assertEqual(end_stats.disk_bytes, 0)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_cross_session_eviction_and_idle_spilling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vxpu-swap-multi-") as tmp_dir:
            spill_path = Path(tmp_dir)
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=1024,
                host_budget_bytes=0,
                spill_dir=tmp_dir,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid_a = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                sid_b = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                t_a = torch.arange(256, dtype=torch.float32).reshape(16, 16)
                t_b = torch.arange(256, 512, dtype=torch.float32).reshape(16, 16)
                h_a = _put(stub, sid_a, t_a)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DEVICE)

                # Session B allocation evicts Session A's cold handle straight to disk (host budget = 0).
                h_b = _put(stub, sid_b, t_b)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.DEVICE)

                # Explicit spill_session moves Session B out of device memory too.
                spilled = servicer.spill_session(sid_b, to_disk=True)
                self.assertEqual(spilled, 1)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.stats().device_bytes, 0)
                self.assertEqual(len(list(spill_path.iterdir())), 2)

                # Both sessions transparently fault back with exact data.
                self.assertTrue(torch.equal(_get(stub, sid_a, h_a), t_a))
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b), t_b))

                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_a))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_b))
                self.assertEqual(list(spill_path.iterdir()), [])
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_inplace_mutation_and_dtypes_survive_disk_swap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vxpu-swap-mut-") as tmp_dir:
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=0,
                host_budget_bytes=0,
                spill_dir=tmp_dir,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                # Verify varied dtypes round-trip through disk spill.
                samples = [
                    torch.tensor([[1.5, -2.25], [3.0, 0.5]], dtype=torch.bfloat16),
                    torch.tensor([-128, 0, 127], dtype=torch.int8),
                    torch.tensor([True, False, True], dtype=torch.bool),
                    torch.tensor(7.5, dtype=torch.float32),
                ]
                for sample in samples:
                    h = _put(stub, sid, sample)
                    self.assertEqual(servicer.memory.handle_tier(sid, h), worker_memory.Tier.DISK)
                    self.assertTrue(torch.equal(_get(stub, sid, h), sample))

                # In-place mutation on a handle faulted from disk must persist across the next spill.
                x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
                delta = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
                h_x = _put(stub, sid, x)
                h_d = _put(stub, sid, delta)
                self.assertEqual(servicer.memory.handle_tier(sid, h_x), worker_memory.Tier.DISK)

                add_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.add_.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_x),
                            worker_pb2.OpArg(tensor_handle=h_d),
                        ],
                    )
                )
                stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(
                        session_id=sid, handles=[add_resp.result.tensor.handle]
                    )
                )
                servicer.spill_session(sid, to_disk=True)
                self.assertEqual(servicer.memory.handle_tier(sid, h_x), worker_memory.Tier.DISK)
                self.assertTrue(torch.equal(_get(stub, sid, h_x), x + delta))

                # Aliased view handles stay co-resident on device so in-place writes stay visible.
                h_base = _put(stub, sid, torch.zeros((2, 2), dtype=torch.float32))
                view_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.view.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_base),
                            worker_pb2.OpArg(
                                sequence_val=worker_pb2.OpArgList(
                                    items=[worker_pb2.OpArg(int_val=4)],
                                    is_tuple=False,
                                )
                            ),
                        ],
                    )
                )
                h_view = int(view_resp.result.tensor.handle)
                self.assertEqual(servicer.memory.handle_tier(sid, h_base), worker_memory.Tier.DEVICE)
                self.assertEqual(servicer.memory.handle_tier(sid, h_view), worker_memory.Tier.DEVICE)
                stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid,
                        op="aten.add_.Scalar",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_view),
                            worker_pb2.OpArg(float_val=5.0),
                        ],
                    )
                )
                self.assertTrue(
                    torch.equal(_get(stub, sid, h_base), torch.full((2, 2), 5.0, dtype=torch.float32))
                )

                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(list(Path(tmp_dir).iterdir()), [])
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_automatic_idle_session_spilling(self) -> None:
        cfg = worker_memory.SwapConfig(idle_spill_s=0.15)
        server, servicer, channel, stub = _start_worker("cpu", cfg, keep_alive_s=0)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            orig = torch.arange(64, dtype=torch.float32).reshape(8, 8)
            h = _put(stub, sid, orig)
            self.assertEqual(servicer.memory.handle_tier(sid, h), worker_memory.Tier.DEVICE)

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if servicer.memory.handle_tier(sid, h) == worker_memory.Tier.HOST:
                    break
                time.sleep(0.05)
            self.assertEqual(servicer.memory.handle_tier(sid, h), worker_memory.Tier.HOST)
            self.assertTrue(torch.equal(_get(stub, sid, h), orig))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_shared_modelstore_weights_clean_eviction_and_reload(self) -> None:
        with (
            tempfile.TemporaryDirectory(prefix="vxpu-blobs-") as blob_tmp,
            tempfile.TemporaryDirectory(prefix="vxpu-spill-") as spill_tmp,
        ):
            blob_dir = Path(blob_tmp)
            spill_dir = Path(spill_tmp)
            w = torch.arange(256, dtype=torch.float32).reshape(16, 16)
            weight_bytes = w.numel() * w.element_size()
            sha = _write_safetensors(blob_dir, {"layer.weight": w})
            blob = worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")

            cfg = worker_memory.SwapConfig(
                device_budget_bytes=weight_bytes + 64,
                host_budget_bytes=weight_bytes + 64,
                spill_dir=spill_tmp,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg, blob_dir=blob_tmp)
            try:
                sid_a = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                sid_b = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                # Both sessions load the same content-addressed blob and share one resident tensor.
                h_a = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(session_id=sid_a, artifact="org/m:main", blobs=[blob])
                ).weights[0].tensor.handle
                h_b = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(session_id=sid_b, artifact="org/m:main", blobs=[blob])
                ).weights[0].tensor.handle

                t_a = servicer.memory.get_resident(sid_a, h_a)
                t_b = servicer.memory.get_resident(sid_b, h_b)
                self.assertIs(t_a, t_b)
                self.assertEqual(t_a.data_ptr(), t_b.data_ptr())
                del t_a, t_b

                stats = servicer.memory.stats()
                self.assertEqual(stats.device_bytes, weight_bytes)
                self.assertEqual(stats.device_handles, 2)
                self.assertEqual(stats.shared_device_weights, 1)

                # A view aliasing the shared weight shares its storage without double-counting
                # device bytes and keeps the weight resident until the view is freed.
                h_view = int(
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid_a,
                            op="aten.transpose.int",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_a),
                                worker_pb2.OpArg(int_val=0),
                                worker_pb2.OpArg(int_val=1),
                            ],
                        )
                    ).result.tensor.handle
                )
                self.assertEqual(servicer.memory.stats().device_bytes, weight_bytes)
                self.assertEqual(servicer.spill_session(sid_a), 0)
                self.assertEqual(servicer.spill_session(sid_b), 0)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DEVICE)
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid_a, handles=[h_view]))
                self.assertEqual(servicer.memory.stats().device_bytes, weight_bytes)

                # Mutating the shared weight from session A is rejected and leaves session B intact.
                with self.assertRaises(grpc.RpcError) as mut_ctx:
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid_a,
                            op="aten.zero_.default",
                            args=[worker_pb2.OpArg(tensor_handle=h_a)],
                        )
                    )
                self.assertEqual(mut_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                # Allocating a mutable tensor that fills the device budget cleanly evicts the shared
                # weight to Tier.BLOB with zero writeback to host RAM or scratch disk.
                x = torch.eye(16, dtype=torch.float32)
                h_x = _put(stub, sid_a, x)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.BLOB)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.BLOB)
                evict_stats = servicer.memory.stats()
                self.assertEqual(evict_stats.host_bytes, 0)
                self.assertEqual(evict_stats.disk_bytes, 0)
                self.assertEqual(evict_stats.evictions_to_host, 0)
                self.assertEqual(evict_stats.evictions_to_disk, 0)
                self.assertEqual(evict_stats.clean_evictions, 1)
                self.assertEqual(evict_stats.blob_handles, 2)
                self.assertEqual(evict_stats.shared_device_weights, 0)
                self.assertEqual(list(spill_dir.iterdir()), [])
                b_stats = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid_b))
                self.assertEqual(b_stats.live_tensors, 1)
                b_tiers = {t.tier: (t.handle_count, t.bytes) for t in b_stats.tiers}
                self.assertEqual((b_tiers["device"], b_tiers["blob"]), ((0, 0), (1, weight_bytes)))

                # RunOp in session A transparently reloads from the staged blob and restores both handles.
                mm_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid_a,
                        op="aten.mm.default",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_a),
                            worker_pb2.OpArg(tensor_handle=h_x),
                        ],
                    )
                )
                h_mm = int(mm_resp.result.tensor.handle)
                self.assertTrue(torch.equal(_get(stub, sid_a, h_mm), w @ x))
                self.assertGreaterEqual(servicer.memory.stats().faults_from_blob, 1)

                # Idle spill on session A alone keeps the shared weight resident while session B is active.
                # Waking session A via another allocation clears its idle-spilled state so spilling
                # session B does not evict the shared weight out from under session A.
                fn = stub.DefineFunction(
                    worker_pb2.DefineFunctionRequest(
                        session_id=sid_b,
                        name="scale_weight",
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
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b), w))
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DEVICE)
                servicer.spill_session(sid_a)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.DEVICE)
                h_wake = _put(stub, sid_a, torch.ones((4,), dtype=torch.float32))
                servicer.spill_session(sid_b)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DEVICE)
                self.assertGreaterEqual(servicer.spill_session(sid_a), 1)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.BLOB)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.BLOB)
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid_a, handles=[h_wake]))

                faults_before = servicer.memory.stats().faults_from_blob
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_b,
                        handle=fn.handle,
                        input_handles=[h_b],
                    )
                )
                h_scaled = int(call_resp.outputs[0].handle)
                self.assertTrue(torch.equal(_get(stub, sid_b, h_scaled), w * 2.0))
                self.assertEqual(servicer.memory.stats().faults_from_blob, faults_before + 1)

                # Pinning the shared weight in session A blocks budget eviction when session B allocates.
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid_b, handles=[h_scaled]))
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b), w))
                with servicer.memory.pin_and_fault(sid_a, [h_a]):
                    h_b_big = _put(stub, sid_b, x)
                    self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.DEVICE)
                    self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.DEVICE)
                    self.assertEqual(servicer.memory.handle_tier(sid_b, h_b_big), worker_memory.Tier.HOST)
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b_big), x))
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.BLOB)
                stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid_b, handles=[h_b_big]))

                # Closing session A keeps session B's shared weight intact; closing session B frees all.
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b), w))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_a))
                mid_stats = servicer.memory.stats()
                self.assertEqual(mid_stats.device_bytes, weight_bytes)
                self.assertEqual(mid_stats.shared_device_weights, 1)
                self.assertTrue(torch.equal(_get(stub, sid_b, h_b), w))

                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_b))
                end_stats = servicer.memory.stats()
                self.assertEqual(end_stats.device_bytes, 0)
                self.assertEqual(end_stats.device_handles, 0)
                self.assertEqual(end_stats.blob_handles, 0)
                self.assertEqual(end_stats.shared_device_weights, 0)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_store_shared_weight_synchronizes_inflight_prefetch_event(self) -> None:
        from unittest import mock

        w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        with tempfile.TemporaryDirectory(prefix="vxpu-shared-ready-event-") as tmpdir:
            blob_dir = Path(tmpdir) / "blobs"
            blob_dir.mkdir()
            sha = _write_safetensors(blob_dir, {"w": w})
            sources = worker_server.inspect_safetensors_blobs(
                str(blob_dir),
                [worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")],
                ["w"],
            )
            source = sources[0]
            dev = torch.device("cpu")

            mem = worker_memory.TensorMemoryManager(worker_memory.SwapConfig())
            try:
                t1, loaded1 = mem.store_shared_weight("s1", 1, source, dev)
                self.assertEqual(loaded1, source.nbytes)

                # Attach an in-flight prefetch event to the resident _SharedWeight and reuse it.
                wkey = (dev, source.blob_sha256, source.data_offset, source.shape, source.dtype)
                shared = mem._shared_weights[wkey]  # pyright: ignore[reportPrivateUsage]
                inflight = mock.create_autospec(torch.cuda.Event, instance=True)
                inflight.query.return_value = False
                shared.ready_event = inflight

                t2, loaded2 = mem.store_shared_weight("s2", 1, source, dev, pin=True)
                self.assertEqual(loaded2, 0)
                inflight.query.assert_called_once_with()
                inflight.synchronize.assert_called_once_with()
                self.assertEqual(t2.untyped_storage().data_ptr(), t1.untyped_storage().data_ptr())

                # Reloading an evicted _SharedWeight clears any stale ready_event without syncing it.
                mem.free_session("s2")
                mem.spill_session("s1")
                self.assertIsNone(shared.tensor)
                stale = mock.create_autospec(torch.cuda.Event, instance=True)
                stale.query.return_value = False
                shared.ready_event = stale
                t3, loaded3 = mem.store_shared_weight("s3", 1, source, dev, pin=True)
                self.assertEqual(loaded3, source.nbytes)
                self.assertIsNone(shared.ready_event)
                stale.synchronize.assert_not_called()
                self.assertTrue(torch.equal(t3, w))
            finally:
                mem.close()

    def test_rematerialize_run_op_and_call_function(self) -> None:
        x = torch.linspace(-2.0, 2.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
        nbytes = x.numel() * x.element_size()
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=2 * nbytes,
            host_budget_bytes=2 * nbytes,
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            h_x = _put(stub, sid, x)
            h_relu = _run_op(stub, sid, "aten.relu.default", _h(h_x))
            fn_h = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="scale_shift",
                    num_inputs=1,
                    ops=[
                        worker_pb2.FunctionOp(op="aten.mul.Scalar", args=[worker_pb2.OpArg(value_slot=0), _f(2.0)]),
                        worker_pb2.FunctionOp(op="aten.add.Scalar", args=[worker_pb2.OpArg(value_slot=1), _f(1.5)]),
                    ],
                    output_slots=[2],
                )
            ).handle
            h_fn = int(
                stub.CallFunction(
                    worker_pb2.CallFunctionRequest(session_id=sid, handle=fn_h, input_handles=[h_x])
                ).outputs[0].handle
            )
            # Freeing the function handle must not break rematerialization of derived outputs.
            stub.FreeFunctions(worker_pb2.FreeFunctionsRequest(session_id=sid, handles=[fn_h]))

            _put(stub, sid, torch.ones_like(x))
            _put(stub, sid, torch.full_like(x, 2.0))
            self.assertEqual(servicer.memory.handle_tier(sid, h_relu), worker_memory.Tier.DROPPED)
            self.assertEqual(servicer.memory.handle_tier(sid, h_fn), worker_memory.Tier.DROPPED)
            self.assertGreaterEqual(servicer.memory.stats().evictions_by_drop, 2)

            h_sum = _run_op(stub, sid, "aten.add.Tensor", _h(h_relu), _h(h_fn))
            torch.testing.assert_close(_get(stub, sid, h_sum), torch.relu(x) + (x * 2.0 + 1.5))
            torch.testing.assert_close(_get(stub, sid, h_fn), x * 2.0 + 1.5)
            self.assertGreaterEqual(servicer.memory.stats().rematerializations, 2)
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_remat_depth_bounds_chains_and_free_handles_protects_dropped(self) -> None:
        x = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
        nbytes = x.numel() * x.element_size()
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=nbytes,
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
            max_remat_depth=2,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            h0 = _put(stub, sid, x)
            h1 = _run_op(stub, sid, "aten.add.Scalar", _h(h0), _f(1.0))
            h2 = _run_op(stub, sid, "aten.add.Scalar", _h(h1), _f(1.0))
            h3 = _run_op(stub, sid, "aten.add.Scalar", _h(h2), _f(1.0))
            h4 = _run_op(stub, sid, "aten.add.Scalar", _h(h3), _f(1.0))
            # h1 and h2 drop; h3 hits max_remat_depth=2 and checkpoints to HOST.
            self.assertEqual(
                [servicer.memory.handle_tier(sid, h) for h in (h0, h1, h2, h3, h4)],
                [
                    worker_memory.Tier.HOST,
                    worker_memory.Tier.DROPPED,
                    worker_memory.Tier.DROPPED,
                    worker_memory.Tier.HOST,
                    worker_memory.Tier.DEVICE,
                ],
            )
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h0]))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h1), worker_memory.Tier.HOST)
            torch.testing.assert_close(_get(stub, sid, h1), x + 1.0)
            torch.testing.assert_close(_get(stub, sid, h2), x + 2.0)

            # Freeing an input and its dropped dependent together avoids wasteful rematerialization.
            h_base = _put(stub, sid, x)
            h_dep = _run_op(stub, sid, "aten.add.Scalar", _h(h_base), _f(1.0))
            _put(stub, sid, torch.zeros_like(x))
            self.assertEqual(servicer.memory.handle_tier(sid, h_dep), worker_memory.Tier.DROPPED)
            remats_before = servicer.memory.stats().rematerializations
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_base, h_dep]))
            self.assertEqual(servicer.memory.stats().rematerializations, remats_before)
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_protect_dependents_non_monotonic_client_handles_and_reuse(self) -> None:
        a = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
        nbytes = a.numel() * a.element_size()
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=nbytes,
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
            max_remat_depth=2,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            h_a = _put(stub, sid, a)
            h_b = (1 << 63) | 1
            stub.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.add.Scalar",
                            args=[_h(h_a), _f(1.0)],
                            output_handles=[h_b],
                        )
                    ],
                )
            )
            # Server-allocated child handle is smaller than client-assigned parent h_b.
            h_c = _run_op(stub, sid, "aten.add.Tensor", _h(h_a), _h(h_b))
            self.assertLess(h_c, h_b)

            # Drop both dependents, then free their shared source h_a.
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_b), worker_memory.Tier.DROPPED)
            self.assertEqual(servicer.memory.handle_tier(sid, h_c), worker_memory.Tier.DROPPED)
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_a]))
            self.assertFalse(servicer.memory.has_lineage())

            # Reuse freed handle h_a with unrelated values and spill again; h_b must not
            # retain stale lineage pointing at (h_a, 0) or recompute from the new tensor.
            stub.RunOps(
                worker_pb2.RunOpsRequest(
                    session_id=sid,
                    ops=[
                        worker_pb2.BatchOp(
                            op="aten.full.default",
                            args=[_seq(64, 64), _f(100.0)],
                            kwargs=[
                                worker_pb2.NamedOpArg(
                                    name="dtype", value=worker_pb2.OpArg(dtype_val="float32")
                                )
                            ],
                            output_handles=[h_a],
                        )
                    ],
                )
            )
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_b), worker_memory.Tier.HOST)
            self.assertEqual(servicer.memory.handle_tier(sid, h_c), worker_memory.Tier.HOST)
            torch.testing.assert_close(_get(stub, sid, h_b), a + 1.0)
            torch.testing.assert_close(_get(stub, sid, h_c), a + (a + 1.0))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_inplace_mutation_and_view_alias_protect_dependents(self) -> None:
        base = torch.linspace(-4.0, 4.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
        nbytes = base.numel() * base.element_size()
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=3 * nbytes, host_swap_bandwidth_bps=1e6, disk_swap_bandwidth_bps=5e5
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            h_x = _put(stub, sid, base)
            h_derived = _run_op(stub, sid, "aten.relu.default", _h(h_x))
            h_ret = _run_op(stub, sid, "aten.add_.Scalar", _h(h_derived), _f(5.0))
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_ret]))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_derived), worker_memory.Tier.HOST)
            torch.testing.assert_close(_get(stub, sid, h_derived), torch.relu(base) + 5.0)

            # Mutating an input via aten.copy_ protects a DROPPED dependent.
            h_dep = _run_op(stub, sid, "aten.relu.default", _h(h_x))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_dep), worker_memory.Tier.DROPPED)
            h_new = _put(stub, sid, torch.full_like(base, 9.0))
            h_copy_ret = _run_op(stub, sid, "aten.copy_.default", _h(h_x), _h(h_new))
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_copy_ret]))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_dep), worker_memory.Tier.HOST)
            torch.testing.assert_close(_get(stub, sid, h_dep), torch.relu(base))

            # Mutating through a view alias protects a DROPPED dependent of the base handle.
            h_src = _put(stub, sid, base)
            h_view = _run_op(stub, sid, "aten.view.default", _h(h_src), _seq(-1))
            h_from_src = _run_op(stub, sid, "aten.neg.default", _h(h_src))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_from_src), worker_memory.Tier.DROPPED)
            h_mut_view = _run_op(stub, sid, "aten.add_.Scalar", _h(h_view), _f(7.0))
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_mut_view]))
            torch.testing.assert_close(_get(stub, sid, h_from_src), -base)

            # A mutating CallFunction protects dropped dependents and swaps its output.
            mut_fn = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="inplace_inc",
                    num_inputs=1,
                    ops=[worker_pb2.FunctionOp(op="aten.add_.Scalar", args=[worker_pb2.OpArg(value_slot=0), _f(3.0)])],
                    output_slots=[1],
                )
            ).handle
            h_fn_in = _put(stub, sid, base)
            h_fn_dep = _run_op(stub, sid, "aten.relu.default", _h(h_fn_in))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_fn_dep), worker_memory.Tier.DROPPED)
            drop_stats = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sid))
            self.assertEqual(sum(t.handle_count for t in drop_stats.tiers), drop_stats.live_tensors)
            self.assertEqual(
                {t.tier: (t.handle_count, t.bytes) for t in drop_stats.tiers}["dropped"], (1, 0)
            )
            h_mut_out = int(
                stub.CallFunction(
                    worker_pb2.CallFunctionRequest(session_id=sid, handle=mut_fn, input_handles=[h_fn_in])
                ).outputs[0].handle
            )
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_fn_in]))
            servicer.memory.spill_session(sid)
            self.assertEqual(servicer.memory.handle_tier(sid, h_mut_out), worker_memory.Tier.HOST)
            torch.testing.assert_close(_get(stub, sid, h_fn_dep), torch.relu(base))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_multi_output_call_function_linear_lineage_scaling(self) -> None:
        cfg = worker_memory.SwapConfig(
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
            max_remat_depth=4,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

            # Exercise a large multi-output CallFunction (600 inputs x 2400 outputs = 1.44M pairs)
            # over the streaming build_meta=False path and assert O(|inputs| + |outputs|) structure.
            num_inputs = 600
            num_outputs = 2400
            session = servicer._sessions[sid]  # pyright: ignore[reportPrivateUsage]
            input_handles = session.store_tensors(
                [
                    worker_memory.ResidentTensor(torch.full((4,), float(i), dtype=torch.float32))
                    for i in range(num_inputs)
                ]
            )
            ops = [
                worker_pb2.FunctionOp(
                    op="aten.add.Scalar",
                    args=[worker_pb2.OpArg(value_slot=k % num_inputs), _f(float(k + 1))],
                )
                for k in range(num_outputs)
            ]
            large_fn = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="many_outputs",
                    num_inputs=num_inputs,
                    ops=ops,
                    output_slots=list(range(num_inputs, num_inputs + num_outputs)),
                )
            ).handle

            def stream_call(out_handles: list[int]) -> None:
                list(
                    stub.TensorStream(
                        iter(
                            [
                                worker_pb2.StreamRequest(
                                    open_stream=worker_pb2.StreamOpen(session_id=sid)
                                ),
                                worker_pb2.StreamRequest(
                                    call_function=worker_pb2.StreamCallFunction(
                                        function_handle=large_fn,
                                        input_handles=input_handles,
                                        output_handles=out_handles,
                                    )
                                ),
                                worker_pb2.StreamRequest(
                                    sync=worker_pb2.StreamSync(request_id=1, wait=True)
                                ),
                            ]
                        )
                    )
                )

            entries = servicer.memory._entries  # pyright: ignore[reportPrivateUsage]
            client_base = (1 << 63) | 1
            out_handles = [client_base + k for k in range(num_outputs)]
            stream_call(out_handles)
            self.assertTrue(servicer.memory.has_lineage())

            # All inputs share one LineageGroup: total input->group edges == num_inputs, not I * O.
            total_input_edges = sum(len(entries[(sid, h)].dependent_groups) for h in input_handles)
            self.assertEqual(total_input_edges, num_inputs)
            shared_groups = {
                g for h in input_handles for g in entries[(sid, h)].dependent_groups
            }
            self.assertEqual(len(shared_groups), 1)
            group = next(iter(shared_groups))
            self.assertEqual(len(group.outputs), num_outputs)

            # Freeing half the outputs shrinks group.outputs; freeing the rest detaches all inputs.
            half = num_outputs // 2
            stub.FreeTensors(
                worker_pb2.FreeTensorsRequest(session_id=sid, handles=out_handles[:half])
            )
            self.assertTrue(servicer.memory.has_lineage())
            self.assertEqual(len(group.outputs), num_outputs - half)
            self.assertEqual(
                sum(len(entries[(sid, h)].dependent_groups) for h in input_handles), num_inputs
            )
            stub.FreeTensors(
                worker_pb2.FreeTensorsRequest(session_id=sid, handles=out_handles[half:])
            )
            self.assertFalse(servicer.memory.has_lineage())
            self.assertEqual(
                sum(len(entries[(sid, h)].dependent_groups) for h in input_handles), 0
            )

            # Mutating one input detaches all outputs and clears every input edge.
            out_handles_2 = [client_base + num_outputs + k for k in range(num_outputs)]
            stream_call(out_handles_2)
            h_mut_ret = _run_op(stub, sid, "aten.add_.Scalar", _h(input_handles[0]), _f(10.0))
            self.assertFalse(servicer.memory.has_lineage())
            self.assertEqual(
                sum(len(entries[(sid, h)].dependent_groups) for h in input_handles), 0
            )
            torch.testing.assert_close(
                _get(stub, sid, out_handles_2[0]),
                torch.full((4,), 1.0, dtype=torch.float32),
            )
            stub.FreeTensors(
                worker_pb2.FreeTensorsRequest(
                    session_id=sid,
                    handles=[*out_handles_2, h_mut_ret, *input_handles],
                )
            )

            # Time pure memory-manager store_many + free_handles + prepare_mutation without op
            # dispatch or gRPC overhead, and verify lazy timer release and rollback atomicity.
            in_h = session.store_tensors(
                [
                    worker_memory.ResidentTensor(torch.empty((4,), dtype=torch.float32))
                    for _ in range(num_inputs)
                ]
            )
            in_vers = servicer.memory.handle_versions(sid, in_h)
            out_tensors = [torch.empty((4,), dtype=torch.float32) for _ in range(num_outputs)]
            bench_h = [client_base + 2 * num_outputs + k for k in range(num_outputs)]
            timer_calls = 0

            def lazy_timer() -> float:
                nonlocal timer_calls
                timer_calls += 1
                return 0.05

            bench_group = worker_memory.LineageGroup(inputs=in_vers, compute_timer=lazy_timer)
            bench_batch = [
                (
                    bench_h[k],
                    out_tensors[k],
                    False,
                    worker_memory.Lineage(
                        "fn:bench", in_vers, lambda xs, i=k: xs[i % num_inputs], group=bench_group
                    ),
                    (),
                )
                for k in range(num_outputs)
            ]
            t0 = time.perf_counter()
            servicer.memory.store_many(sid, bench_batch, check_unique=True)
            # Resolving the lazy timer once clears it on the group and leaves none pinned on Lineage.
            first_lin = entries[(sid, bench_h[0])].lineage
            assert first_lin is not None
            self.assertEqual(first_lin.measured_compute_s(), 0.05)
            self.assertEqual(timer_calls, 1)
            self.assertIsNone(bench_group.compute_timer)
            self.assertIsNone(first_lin.compute_timer)
            servicer.memory.free_handles(sid, bench_h)

            mut_group = worker_memory.LineageGroup(inputs=in_vers, compute_s=0.05)
            servicer.memory.store_many(
                sid,
                [
                    (
                        bench_h[k],
                        out_tensors[k],
                        False,
                        worker_memory.Lineage(
                            "fn:bench", in_vers, lambda xs, i=k: xs[i % num_inputs], group=mut_group
                        ),
                        (),
                    )
                    for k in range(num_outputs)
                ],
                check_unique=True,
            )
            servicer.memory.prepare_mutation(sid, [in_h[0]])
            servicer.memory.free_handles(sid, bench_h)
            self.assertLess(time.perf_counter() - t0, 2.0)

            # Mid-batch store_many failure rolls back all earlier entries atomically.
            other_sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            other_h = _put(stub, other_sid, torch.ones((4,), dtype=torch.float32))
            foreign_group = worker_memory.LineageGroup(inputs=((other_h, 0),))
            servicer.memory.store(
                other_sid,
                other_h + 1,
                torch.ones((4,), dtype=torch.float32),
                lineage=worker_memory.Lineage(
                    "fn:other", ((other_h, 0),), lambda xs: xs[0], group=foreign_group
                ),
            )
            rollback_h = [client_base + 4 * num_outputs, client_base + 4 * num_outputs + 1]
            with self.assertRaises(ValueError):
                servicer.memory.store_many(
                    sid,
                    [
                        (rollback_h[0], torch.ones((4,), dtype=torch.float32), False, None, ()),
                        (
                            rollback_h[1],
                            torch.ones((4,), dtype=torch.float32),
                            False,
                            worker_memory.Lineage(
                                "fn:bad", ((other_h, 0),), lambda xs: xs[0], group=foreign_group
                            ),
                            (),
                        ),
                    ],
                    check_unique=True,
                )
            self.assertFalse(session.has_handle(rollback_h[0]))
            self.assertFalse(session.has_handle(rollback_h[1]))

            # Ungrouped Lineage does not copy compute_timer onto its internal LineageGroup,
            # and mismatched lineages length in store_tensors is rejected.
            ungrouped_calls = 0

            def ungrouped_timer() -> float:
                nonlocal ungrouped_calls
                ungrouped_calls += 1
                return 0.02

            h_single = client_base + 4 * num_outputs + 2
            servicer.memory.store(
                sid,
                h_single,
                torch.ones((4,), dtype=torch.float32),
                lineage=worker_memory.Lineage(
                    "fn:single", ((in_h[0], 1),), lambda xs: xs[0], compute_timer=ungrouped_timer
                ),
            )
            single_entry = entries[(sid, h_single)]
            assert single_entry.lineage is not None and single_entry.lineage_group is not None
            self.assertIsNone(single_entry.lineage_group.compute_timer)
            self.assertEqual(single_entry.lineage.measured_compute_s(), 0.02)
            self.assertEqual(ungrouped_calls, 1)
            self.assertIsNone(single_entry.lineage.compute_timer)
            with self.assertRaises(ValueError):
                session.store_tensors(
                    [worker_memory.ResidentTensor(torch.ones((4,), dtype=torch.float32))],
                    lineages=[None, None],
                )
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_multi_output_call_function_spill_remat_and_mutation_protection(self) -> None:
        cfg = worker_memory.SwapConfig(
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
            max_remat_depth=4,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            n_in = 16
            n_out = 48
            src_tensors = [
                torch.full((1, 1), float(i + 1), dtype=torch.float32) for i in range(n_in)
            ]
            h_srcs = [_put(stub, sid, t) for t in src_tensors]
            drop_ops: list[worker_pb2.FunctionOp] = []
            out_slots: list[int] = []
            for k in range(n_out):
                expanded_slot = n_in + 2 * k
                drop_ops.append(
                    worker_pb2.FunctionOp(
                        op="aten.expand.default",
                        args=[worker_pb2.OpArg(value_slot=k % n_in), _seq(64, 64)],
                    )
                )
                drop_ops.append(
                    worker_pb2.FunctionOp(
                        op="aten.add.Scalar",
                        args=[worker_pb2.OpArg(value_slot=expanded_slot), _f(float(k + 1))],
                    )
                )
                out_slots.append(expanded_slot + 1)
            drop_fn = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid,
                    name="droppable_many_outputs",
                    num_inputs=n_in,
                    ops=drop_ops,
                    output_slots=out_slots,
                )
            ).handle
            call_resp = stub.CallFunction(
                worker_pb2.CallFunctionRequest(
                    session_id=sid, handle=drop_fn, input_handles=h_srcs
                )
            )
            drop_outs = [int(meta.handle) for meta in call_resp.outputs]
            self.assertEqual(len(drop_outs), n_out)

            servicer.memory.spill_session(sid)
            for h in drop_outs:
                self.assertEqual(servicer.memory.handle_tier(sid, h), worker_memory.Tier.DROPPED)

            # Freeing one dropped output leaves the rest droppable and rematerializable.
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[drop_outs[0]]))
            torch.testing.assert_close(
                _get(stub, sid, drop_outs[1]), src_tensors[1].expand(64, 64) + 2.0
            )
            self.assertEqual(
                servicer.memory.handle_tier(sid, drop_outs[2]), worker_memory.Tier.DROPPED
            )

            # Mutating one input materializes and detaches all surviving dropped outputs.
            h_inc = _run_op(stub, sid, "aten.add_.Scalar", _h(h_srcs[0]), _f(100.0))
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_inc]))
            self.assertFalse(servicer.memory.has_lineage())
            servicer.memory.spill_session(sid)
            for idx in range(1, n_out):
                self.assertEqual(
                    servicer.memory.handle_tier(sid, drop_outs[idx]), worker_memory.Tier.HOST
                )
            torch.testing.assert_close(
                _get(stub, sid, drop_outs[2]), src_tensors[2].expand(64, 64) + 3.0
            )
            torch.testing.assert_close(
                _get(stub, sid, drop_outs[n_in]),
                src_tensors[0].expand(64, 64) + float(n_in + 1),
            )
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

    def test_fallback_to_swap_for_expensive_nondet_and_aliasing_ops(self) -> None:
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=4096, host_swap_bandwidth_bps=1e6, disk_swap_bandwidth_bps=5e5
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            h_rand = _run_op(stub, sid, "aten.randn.default", _seq(32, 32))
            expected_rand = _get(stub, sid, h_rand)
            h_drop = _run_op(stub, sid, "aten.dropout.default", _h(h_rand), _f(0.5), _b(True))
            expected_drop = _get(stub, sid, h_drop)
            h_empty = _run_op(stub, sid, "aten.empty.memory_format", _seq(32, 32))
            h_new_empty = _run_op(stub, sid, "aten.new_empty_strided.default", _h(h_rand), _seq(32, 32), _seq(32, 1))
            # may_alias ops (like reshape on a non-contiguous tensor) swap rather than drop.
            h_t = _run_op(stub, sid, "aten.transpose.int", _h(h_rand), _i(0), _i(1))
            stub.FreeTensors(worker_pb2.FreeTensorsRequest(session_id=sid, handles=[h_rand]))
            h_reshaped = _run_op(stub, sid, "aten.reshape.default", _h(h_t), _seq(-1))
            servicer.memory.spill_session(sid)
            for h in (h_drop, h_empty, h_new_empty, h_reshaped):
                self.assertEqual(servicer.memory.handle_tier(sid, h), worker_memory.Tier.HOST)
            self.assertTrue(torch.equal(_get(stub, sid, h_drop), expected_drop))
            self.assertTrue(torch.equal(_get(stub, sid, h_reshaped), expected_rand.t().reshape(-1)))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

        # Cost model: expensive ops, tiny reductions of swapped inputs, and max_remat_depth=0 swap;
        # rematerializing a view of a live handle clones it so storage never aliases silently.
        big = torch.ones((64, 64), dtype=torch.float32)
        nbytes = big.numel() * big.element_size()
        mgr = worker_memory.TensorMemoryManager(
            worker_memory.SwapConfig(device_budget_bytes=2 * nbytes, host_swap_bandwidth_bps=1e7)
        )
        try:
            mgr.store("s", 1, big)
            mgr.store("s", 2, big + 1.0, lineage=worker_memory.Lineage("expensive", ((1, 0),), lambda xs: xs[0] + 1.0, compute_s=1.0))
            mgr.spill_session("s")
            self.assertEqual(mgr.handle_tier("s", 2), worker_memory.Tier.HOST)
            mgr.store("s", 3, big.sum(), lineage=worker_memory.Lineage("sum", ((1, 0),), lambda xs: xs[0].sum(), compute_s=1e-7))
            mgr.spill_session("s")
            self.assertEqual(mgr.handle_tier("s", 3), worker_memory.Tier.HOST)
            mgr.store("s", 4, big.clone(), lineage=worker_memory.Lineage("alias_view", ((1, 0),), lambda xs: xs[0].view(-1), compute_s=1e-9))
            mgr.spill_session("s")
            self.assertEqual(mgr.handle_tier("s", 4), worker_memory.Tier.DROPPED)
            self.assertNotEqual(
                worker_memory.storage_key(mgr.get_resident("s", 4)),
                worker_memory.storage_key(mgr.get_resident("s", 1)),
            )
        finally:
            mgr.close()

        mgr_off = worker_memory.TensorMemoryManager(
            worker_memory.SwapConfig(device_budget_bytes=nbytes, host_swap_bandwidth_bps=1e5, max_remat_depth=0)
        )
        try:
            mgr_off.store("s", 1, big)
            mgr_off.store("s", 2, big + 1.0, lineage=worker_memory.Lineage("cheap", ((1, 0),), lambda xs: xs[0] + 1.0, compute_s=1e-9))
            mgr_off.spill_session("s")
            self.assertEqual(mgr_off.handle_tier("s", 2), worker_memory.Tier.HOST)
        finally:
            mgr_off.close()

        # Shared modelstore weight evicts to Tier.BLOB while derived activation drops and faults both back.
        with tempfile.TemporaryDirectory(prefix="vxpu-blob-remat-") as blob_tmp:
            w = torch.linspace(-1.0, 1.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
            sha = _write_safetensors(Path(blob_tmp), {"w": w})
            w_bytes = w.numel() * w.element_size()
            blob_cfg = worker_memory.SwapConfig(
                device_budget_bytes=w_bytes,
                host_budget_bytes=0,
                host_swap_bandwidth_bps=1e6,
                disk_swap_bandwidth_bps=5e5,
            )
            server, servicer, channel, stub = _start_worker("cpu", blob_cfg, blob_dir=blob_tmp)
            try:
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                h_w = int(
                    stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid,
                            blobs=[worker_pb2.WeightBlob(sha256=sha, filename="w.safetensors")],
                        )
                    ).weights[0].tensor.handle
                )
                h_act = _run_op(stub, sid, "aten.relu.default", _h(h_w))
                servicer.memory.spill_session(sid)
                self.assertEqual(servicer.memory.handle_tier(sid, h_w), worker_memory.Tier.BLOB)
                self.assertEqual(servicer.memory.handle_tier(sid, h_act), worker_memory.Tier.DROPPED)
                torch.testing.assert_close(_get(stub, sid, h_act), torch.relu(w))
                self.assertGreaterEqual(servicer.memory.stats().faults_from_blob, 1)
                self.assertGreaterEqual(servicer.memory.stats().rematerializations, 1)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_get_worker_status_across_tiers(self) -> None:
        w = torch.linspace(-2.0, 2.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
        tensor_bytes = w.numel() * w.element_size()
        with tempfile.TemporaryDirectory() as blob_tmp, tempfile.TemporaryDirectory() as spill_tmp:
            digest = _write_safetensors(Path(blob_tmp), {"w": w})
            blob = worker_pb2.WeightBlob(sha256=digest, filename="model.safetensors")
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=tensor_bytes,
                host_budget_bytes=tensor_bytes,
                spill_dir=spill_tmp,
                host_swap_bandwidth_bps=1e6,
                disk_swap_bandwidth_bps=5e5,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg, blob_dir=blob_tmp)
            try:
                empty = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                self.assertEqual(empty.device, "cpu")
                self.assertEqual(empty.active_sessions, 0)
                self.assertEqual(empty.shared_device_weights, 0)
                self.assertEqual(
                    [t.tier for t in empty.tiers],
                    [
                        worker_pb2.MEMORY_TIER_DEVICE,
                        worker_pb2.MEMORY_TIER_HOST,
                        worker_pb2.MEMORY_TIER_DISK,
                        worker_pb2.MEMORY_TIER_BLOB,
                        worker_pb2.MEMORY_TIER_DROPPED,
                    ],
                )
                self.assertTrue(empty.tiers[0].HasField("budget_bytes"))
                self.assertEqual(empty.tiers[0].budget_bytes, tensor_bytes)
                self.assertTrue(empty.tiers[1].HasField("budget_bytes"))
                self.assertEqual(empty.tiers[1].budget_bytes, tensor_bytes)
                for idx in (2, 3, 4):
                    self.assertFalse(empty.tiers[idx].HasField("budget_bytes"))

                sid_a = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                sid_b = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

                # Load the same read-only weight into both sessions: 2 device handles, 1 shared weight.
                h_w_a = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(
                        session_id=sid_a, artifact="org/m:main", blobs=[blob]
                    )
                ).weights[0].tensor.handle
                stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(
                        session_id=sid_b, artifact="org/m:main", blobs=[blob]
                    )
                )
                loaded = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                by_tier = {t.tier: t for t in loaded.tiers}
                self.assertEqual(loaded.active_sessions, 2)
                self.assertEqual(loaded.shared_device_weights, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DEVICE].used_bytes, tensor_bytes)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DEVICE].handle_count, 2)

                # Derive a cheap relu tensor from w, then push across all five tiers simultaneously:
                # w -> BLOB, h_relu -> DROPPED, t1 -> DISK, t2 -> HOST, t3 -> DEVICE.
                h_relu = _run_op(stub, sid_a, "aten.relu.default", _h(h_w_a))
                for val in (1.0, 2.0, 3.0):
                    _put(stub, sid_a, torch.full_like(w, val))

                spilled = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                by_tier = {t.tier: t for t in spilled.tiers}
                self.assertEqual(spilled.active_sessions, 2)
                self.assertEqual(spilled.shared_device_weights, 0)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DEVICE].used_bytes, tensor_bytes)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DEVICE].handle_count, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_HOST].used_bytes, tensor_bytes)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_HOST].handle_count, 1)
                self.assertGreaterEqual(by_tier[worker_pb2.MEMORY_TIER_HOST].evictions, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DISK].used_bytes, tensor_bytes)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DISK].handle_count, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DISK].evictions, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].used_bytes, tensor_bytes)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].handle_count, 2)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].evictions, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].used_bytes, 0)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].handle_count, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].evictions, 1)

                # Faulting h_relu reloads w from blob and rematerializes h_relu from lineage.
                torch.testing.assert_close(_get(stub, sid_a, h_relu), torch.relu(w))
                remat = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                by_tier = {t.tier: t for t in remat.tiers}
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].used_bytes, 0)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].handle_count, 0)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_DROPPED].faults, 1)
                self.assertGreaterEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].faults, 1)

                # Faulting the shared weight back onto device restores shared_device_weights.
                self.assertTrue(torch.equal(_get(stub, sid_a, h_w_a), w))
                reloaded = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                by_tier = {t.tier: t for t in reloaded.tiers}
                self.assertEqual(reloaded.shared_device_weights, 1)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].used_bytes, 0)
                self.assertEqual(by_tier[worker_pb2.MEMORY_TIER_BLOB].handle_count, 0)

                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_a))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_b))
                closed = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                self.assertEqual(closed.active_sessions, 0)
                self.assertEqual(closed.shared_device_weights, 0)
                for tier in closed.tiers:
                    self.assertEqual(tier.used_bytes, 0)
                    self.assertEqual(tier.handle_count, 0)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_call_function_prefetches_paged_out_inputs(self) -> None:
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        w0 = torch.eye(4, dtype=torch.float32) * 2.0
        b1 = torch.ones((4, 4), dtype=torch.float32) * 3.0
        s2 = torch.full((4, 4), 0.5, dtype=torch.float32)
        expected = ((x @ w0) + b1) * s2
        tensor_bytes = x.numel() * x.element_size()

        for prefetch_ops in (2, 0):
            with (
                self.subTest(prefetch_ops=prefetch_ops),
                tempfile.TemporaryDirectory(prefix="vxpu-prefetch-blobs-") as blob_tmp,
                tempfile.TemporaryDirectory(prefix="vxpu-prefetch-spill-") as spill_tmp,
            ):
                sha = _write_safetensors(Path(blob_tmp), {"w0": w0})
                blob = worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")
                cfg = worker_memory.SwapConfig(
                    device_budget_bytes=tensor_bytes,
                    host_budget_bytes=tensor_bytes,
                    spill_dir=spill_tmp,
                    max_remat_depth=0,
                    prefetch_ops=prefetch_ops,
                )
                server, servicer, channel, stub = _start_worker("cpu", cfg, blob_dir=blob_tmp)
                try:
                    sid = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cpu")
                    ).session_id
                    h_w0 = int(
                        stub.LoadModelWeights(
                            worker_pb2.LoadModelWeightsRequest(
                                session_id=sid, artifact="org/m:main", blobs=[blob]
                            )
                        ).weights[0].tensor.handle
                    )
                    h_b1 = _put(stub, sid, b1)
                    h_s2 = _put(stub, sid, s2)
                    h_x = _put(stub, sid, x)

                    # Budget fits 1 tensor on device and 1 in host: w0 -> BLOB, b1 -> DISK, s2 -> HOST, x -> DEVICE.
                    self.assertEqual(servicer.memory.handle_tier(sid, h_w0), worker_memory.Tier.BLOB)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_b1), worker_memory.Tier.DISK)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_s2), worker_memory.Tier.HOST)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_x), worker_memory.Tier.DEVICE)

                    fn_handle = _define_prefetch_chain(stub, sid, "prefetch_chain")
                    call_resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_handle,
                            input_handles=[h_x, h_w0, h_b1, h_s2],
                        )
                    )
                    out = _get(stub, sid, int(call_resp.outputs[0].handle))
                    self.assertTrue(torch.equal(out, expected))

                    st = servicer.memory.stats()
                    self.assertGreaterEqual(st.faults_from_blob, 1)
                    self.assertGreaterEqual(st.faults_from_disk, 1)
                    self.assertGreaterEqual(st.faults_from_host, 1)
                    if prefetch_ops > 0:
                        self.assertGreaterEqual(st.prefetches, 3)
                    else:
                        self.assertEqual(st.prefetches, 0)

                    # Co-input pinning: paged-out slot 0 ordered before resident slot 1 must not evict slot 1.
                    h_cold = _put(stub, sid, b1)
                    h_hot = _put(stub, sid, x)
                    self.assertNotEqual(
                        servicer.memory.handle_tier(sid, h_cold), worker_memory.Tier.DEVICE
                    )
                    self.assertEqual(
                        servicer.memory.handle_tier(sid, h_hot), worker_memory.Tier.DEVICE
                    )
                    add_fn = stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="paged_then_resident",
                            num_inputs=2,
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
                    before_faults = (
                        servicer.memory.stats().faults_from_host
                        + servicer.memory.stats().faults_from_disk
                    )
                    add_resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid, handle=add_fn, input_handles=[h_cold, h_hot]
                        )
                    )
                    after_faults = (
                        servicer.memory.stats().faults_from_host
                        + servicer.memory.stats().faults_from_disk
                    )
                    self.assertEqual(after_faults - before_faults, 1)
                    self.assertTrue(
                        torch.equal(_get(stub, sid, int(add_resp.outputs[0].handle)), b1 + x)
                    )

                    # Error cleanup: failing op 0 cancels/drains queued prefetches, unpins, and leaks no handles.
                    handles_before = servicer.memory.session_handles(sid)
                    fail_fn = stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="failing_prefetch",
                            num_inputs=3,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.add_.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=0),
                                        worker_pb2.OpArg(value_slot=0),
                                    ],
                                ),
                                worker_pb2.FunctionOp(
                                    op="aten.add.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=3),
                                        worker_pb2.OpArg(value_slot=1),
                                    ],
                                ),
                                worker_pb2.FunctionOp(
                                    op="aten.mul.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=4),
                                        worker_pb2.OpArg(value_slot=2),
                                    ],
                                ),
                            ],
                            output_slots=[5],
                        )
                    ).handle
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub.CallFunction(
                            worker_pb2.CallFunctionRequest(
                                session_id=sid,
                                handle=fail_fn,
                                input_handles=[h_w0, h_b1, h_s2],
                            )
                        )
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                    self.assertEqual(servicer.memory.session_handles(sid), handles_before)
                    self.assertLessEqual(servicer.memory.stats().device_bytes, tensor_bytes)

                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                    self.assertEqual(list(Path(spill_tmp).iterdir()), [])
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()

    def test_prefetch_recovers_when_rematerialization_unlinks_disk_spill(self) -> None:
        base = torch.linspace(-2.0, 2.0, 64 * 64, dtype=torch.float32).reshape(64, 64)
        tensor_bytes = base.numel() * base.element_size()
        with tempfile.TemporaryDirectory(prefix="vxpu-prefetch-remat-") as spill_tmp:
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=tensor_bytes,
                host_budget_bytes=0,
                spill_dir=spill_tmp,
                host_swap_bandwidth_bps=1e6,
                disk_swap_bandwidth_bps=5e5,
                prefetch_ops=2,
            )
            server, servicer, channel, stub = _start_worker("cpu", cfg)
            try:
                sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                h_base = _put(stub, sid, base)
                h_dropped = _run_op(stub, sid, "aten.relu.default", _h(h_base))
                servicer.memory.spill_session(sid)
                self.assertEqual(servicer.memory.handle_tier(sid, h_base), worker_memory.Tier.DISK)
                self.assertEqual(
                    servicer.memory.handle_tier(sid, h_dropped), worker_memory.Tier.DROPPED
                )

                fn_handle = int(
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid,
                            name="dropped_then_disk_dep",
                            num_inputs=2,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.neg.default",
                                    args=[worker_pb2.OpArg(value_slot=0)],
                                ),
                                worker_pb2.FunctionOp(
                                    op="aten.add.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=2),
                                        worker_pb2.OpArg(value_slot=1),
                                    ],
                                ),
                            ],
                            output_slots=[3],
                        )
                    ).handle
                )

                for _ in range(4):
                    servicer.memory.spill_session(sid)
                    self.assertEqual(
                        servicer.memory.handle_tier(sid, h_base), worker_memory.Tier.DISK
                    )
                    self.assertEqual(
                        servicer.memory.handle_tier(sid, h_dropped), worker_memory.Tier.DROPPED
                    )
                    resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_handle,
                            input_handles=[h_dropped, h_base],
                        )
                    )
                    out_h = int(resp.outputs[0].handle)
                    torch.testing.assert_close(
                        _get(stub, sid, out_h),
                        (-torch.relu(base)) + base,
                    )
                    stub.FreeTensors(
                        worker_pb2.FreeTensorsRequest(session_id=sid, handles=[out_h])
                    )
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertEqual(list(Path(spill_tmp).iterdir()), [])
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_read_host_tensor_syncs_ready_event_for_shared_and_private_entries(self) -> None:
        mgr = worker_memory.TensorMemoryManager(worker_memory.SwapConfig())
        try:
            priv_t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            shared_t = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32)
            with tempfile.TemporaryDirectory(prefix="vxpu-read-host-sync-") as blob_tmp:
                sha = _write_safetensors(Path(blob_tmp), {"w": shared_t})
                src = worker_memory.WeightSource(
                    blob_sha256=sha,
                    blob_path=str(Path(blob_tmp) / sha),
                    tensor_name="w",
                    shape=tuple(shared_t.shape),
                    dtype=shared_t.dtype,
                    data_offset=0,
                    nbytes=shared_t.numel() * shared_t.element_size(),
                )
                mgr.store("s1", 1, priv_t)
                mgr.store_shared_weight("s1", 2, src, torch.device("cpu"))

                priv_event = cast("torch.cuda.Event", object())
                shared_event = cast("torch.cuda.Event", object())
                priv_entry = mgr._entries[("s1", 1)]  # pyright: ignore[reportPrivateUsage]
                shared_entry = mgr._entries[("s1", 2)]  # pyright: ignore[reportPrivateUsage]
                priv_entry.ready_event = priv_event
                assert shared_entry.shared is not None
                shared_entry.shared.tensor = shared_t
                shared_entry.shared.ready_event = shared_event

                synced: list[tuple[object, torch.Tensor, bool]] = []

                def record_sync(event: object, tensor: torch.Tensor) -> None:
                    # Sync must run outside mgr._lock so concurrent memory operations are not blocked.
                    acquired = mgr._lock.acquire(blocking=False)  # pyright: ignore[reportPrivateUsage]
                    if acquired:
                        mgr._lock.release()  # pyright: ignore[reportPrivateUsage]
                    synced.append((event, tensor, acquired))

                with mock.patch.object(worker_memory, "_sync_ready_event", side_effect=record_sync):
                    got_priv = mgr.read_host_tensor("s1", 1)
                    got_shared = mgr.read_host_tensor("s1", 2)

                self.assertTrue(torch.equal(got_priv, priv_t))
                self.assertTrue(torch.equal(got_shared, shared_t))
                self.assertEqual(len(synced), 2)
                self.assertIs(synced[0][0], priv_event)
                self.assertTrue(synced[0][2])
                self.assertIs(synced[1][0], shared_event)
                self.assertTrue(synced[1][2])
        finally:
            mgr.close()

    def test_host_mmap_offload_parity_and_cleanup(self) -> None:
        assert ops is not None
        gen = torch.Generator().manual_seed(7)
        embed_w = torch.randn(32, 16, dtype=torch.bfloat16, generator=gen)
        moe_w = torch.randn(4, 8, 16, dtype=torch.bfloat16, generator=gen)
        small_w = torch.randn(4, 4, dtype=torch.bfloat16, generator=gen)
        indices = torch.tensor([[0, 5, 31], [12, 3, 19]], dtype=torch.int64)
        x = torch.randn(2, 16, dtype=torch.bfloat16, generator=gen)
        eidx = torch.tensor([[0, 2], [3, 1]], dtype=torch.int64)
        with tempfile.TemporaryDirectory() as tmpdir:
            spill_dir = Path(tmpdir) / "spill"
            mem = worker_memory.TensorMemoryManager(
                worker_memory.SwapConfig(spill_dir=str(spill_dir), host_budget_bytes=1)
            )
            try:
                with plan.override_env("VXPU_HOST_MMAP_MIN_BYTES", "++5"):
                    with self.assertRaises(plan.ConfigError):
                        mem.offload_to_host("s1", 1)
                with plan.override_env("VXPU_HOST_MMAP_MIN_BYTES", str(embed_w.nbytes)):
                    for h, t, ro in ((1, embed_w, True), (2, moe_w, True), (3, embed_w, False), (4, small_w, True)):
                        mem.store("s1", h, t.clone(), read_only=ro)
                    lock_free: list[bool] = []
                    real_spill = worker_memory._try_spill_mmap  # pyright: ignore[reportPrivateUsage]

                    def spy_spill(
                        path: Path, shape: tuple[int, ...], dtype: torch.dtype, nbytes: int, write_fn: Callable[[Path], None]
                    ) -> torch.Tensor | None:
                        acquired = mem._lock.acquire(blocking=False)  # pyright: ignore[reportPrivateUsage]
                        if acquired:
                            mem._lock.release()  # pyright: ignore[reportPrivateUsage]
                        lock_free.append(acquired)
                        return real_spill(path, shape, dtype, nbytes, write_fn)

                    with mock.patch.object(worker_memory, "_try_spill_mmap", side_effect=spy_spill):
                        for h in (1, 2, 3, 4):
                            mem.offload_to_host("s1", h)
                    self.assertEqual(lock_free, [True, True])
                    self.assertEqual((mem.stats().host_bytes, mem.stats().disk_bytes), (0, embed_w.nbytes + moe_w.nbytes))
                    self.assertEqual(
                        [mem.handle_tier("s1", h) for h in (1, 2, 3, 4)],
                        [worker_memory.Tier.HOST, worker_memory.Tier.HOST, worker_memory.Tier.DEVICE, worker_memory.Tier.DEVICE],
                    )
                    self.assertEqual(len(list(spill_dir.iterdir())), 2)
                    cache = mem.register_bound_cache("s1", (1, 2), host_handles=frozenset({1, 2}))
                    bound = mem.resolve_bound_cache(cache)
                    assert bound is not None
                    h1, h2 = bound[0].tensor, bound[1].tensor
                    self.assertEqual(h1.data_ptr(), mem.resolve_host_entry("s1", 1).tensor.data_ptr())
                    if sys.platform == "linux":
                        self.assertIn(str(spill_dir), Path("/proc/self/maps").read_text(encoding="utf-8"))
                    self.assertTrue(torch.equal(torch.ops.vxpu.host_embedding.default(h1, indices), torch.ops.aten.embedding.default(embed_w, indices)))
                    self.assertTrue(torch.equal(torch.ops.vxpu.host_bf16_indexed_matvec.default(x, h2, eidx), torch.ops.vxpu.bf16_indexed_matvec.default(x, moe_w, eidx)))
                    del bound, h1, h2
                    mem.free_handles("s1", [1])
                    self.assertEqual((len(list(spill_dir.iterdir())), mem.stats().disk_bytes), (1, moe_w.nbytes))
                    mem.free_session("s1")
                    self.assertEqual((list(spill_dir.iterdir()), mem.stats().disk_bytes), ([], 0))
                    mem.store("s2", 10, embed_w.clone(), read_only=True)
                    mem.offload_to_host("s2", 10)
                    self.assertTrue(torch.equal(mem.get_resident("s2", 10), embed_w))
                    self.assertEqual((list(spill_dir.iterdir()), mem.stats().disk_bytes), ([], 0))
                    mem.free_session("s2")
            finally:
                mem.close()

    def test_host_mmap_staged_blobs_and_fallbacks(self) -> None:
        assert ops is not None
        weight = torch.randn(24, 16, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(11))
        indices = torch.tensor([[1, 7, 23]], dtype=torch.int64)
        want_emb = torch.ops.aten.embedding.default(weight, indices)
        raw_bytes = weight.contiguous().view(torch.uint8).numpy().tobytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            aligned_path = Path(tmpdir) / "aligned.bin"
            aligned_path.write_bytes(b"\x00" * 16 + raw_bytes)
            os.chmod(aligned_path, 0o444)
            aligned_src = worker_memory.WeightSource("sha-a", str(aligned_path), "engram", 16, len(raw_bytes), tuple(weight.shape), weight.dtype)
            mem = worker_memory.TensorMemoryManager(worker_memory.SwapConfig(host_mmap_min_bytes=len(raw_bytes), host_budget_bytes=1))
            try:
                mem.store_shared_weight("s1", 1, aligned_src, torch.device("cpu"))
                mem.offload_to_host("s1", 1)
                self.assertEqual((mem.stats().host_bytes, mem.stats().disk_bytes), (0, 0))
                host_w = mem.resolve_host_entry("s1", 1).tensor
                self.assertTrue(torch.equal(torch.ops.vxpu.host_embedding.default(host_w, indices), want_emb))
                mem.store("s1", 2, weight.clone(), read_only=True)
                mem.offload_to_host("s1", 2)
                self.assertEqual(mem.handle_tier("s1", 2), worker_memory.Tier.DEVICE)
                del host_w
                mem.free_session("s1")
                self.assertTrue(aligned_path.exists())
            finally:
                mem.close()

            unaligned_path = Path(tmpdir) / "unaligned.bin"
            unaligned_path.write_bytes(b"\x00" * 3 + raw_bytes)
            unaligned_src = worker_memory.WeightSource("sha-u", str(unaligned_path), "engram", 3, len(raw_bytes), tuple(weight.shape), weight.dtype)
            spill_dir = Path(tmpdir) / "spill"
            mem_spill = worker_memory.TensorMemoryManager(
                worker_memory.SwapConfig(spill_dir=str(spill_dir), host_mmap_min_bytes=len(raw_bytes), host_budget_bytes=1)
            )
            try:
                mem_spill.store_shared_weight("s2", 1, unaligned_src, torch.device("cpu"))
                mem_spill.offload_to_host("s2", 1)
                self.assertEqual((len(list(spill_dir.iterdir())), mem_spill.stats().disk_bytes), (1, len(raw_bytes)))
                host_u = mem_spill.resolve_host_entry("s2", 1).tensor
                self.assertTrue(torch.equal(torch.ops.vxpu.host_embedding.default(host_u, indices), want_emb))
                del host_u
                mem_spill.free_handles("s2", [1])
                self.assertEqual((list(spill_dir.iterdir()), mem_spill.stats().disk_bytes), ([], 0))
                self.assertTrue(unaligned_path.exists())
                with _fake_xla_runtime():
                    mem_spill.store_shared_weight("s3", 1, unaligned_src, torch.device("xla", 0))
                    with (
                        mock.patch.object(worker_memory, "_try_spill_mmap", return_value=None),
                        mock.patch.object(worker_memory, "_load_weight_tensor") as load_spy,
                    ):
                        mem_spill.offload_to_host("s3", 1)
                    load_spy.assert_not_called()
                    self.assertEqual(mem_spill.stats().host_bytes, 0)
                    mem_spill.free_session("s3")
            finally:
                mem_spill.close()

    def test_host_mmap_shared_weight_upgrade_from_host_ram(self) -> None:
        weight = torch.arange(32 * 16, dtype=torch.bfloat16).reshape(32, 16)
        raw_bytes = bytes(weight.contiguous().view(torch.uint8).numpy().tobytes())
        with tempfile.TemporaryDirectory() as tmpdir:
            aligned_path = Path(tmpdir) / "aligned.bin"
            aligned_path.write_bytes(raw_bytes)
            src = worker_memory.WeightSource(
                "sha-upgrade", str(aligned_path), "engram", 0, len(raw_bytes), tuple(weight.shape), weight.dtype
            )
            mem = worker_memory.TensorMemoryManager(worker_memory.SwapConfig(spill_dir=tmpdir))
            try:
                with _fake_xla_runtime():
                    mem.store_shared_weight("s1", 1, src, torch.device("xla", 0))
                    mem.store_shared_weight("s2", 2, src, torch.device("xla", 0))
                    # First offload explicitly pins the shared weight in anonymous host RAM.
                    mem.offload_to_host("s1", 1, use_mmap=False)
                    self.assertEqual(mem.stats().host_bytes, len(raw_bytes))
                    invalidated: list[str] = []
                    c1 = mem.register_bound_cache(
                        "s1", (1,), watched_handles=frozenset({1}), host_handles=frozenset({1}), on_invalidate=lambda: invalidated.append("s1")
                    )
                    c2 = mem.register_bound_cache(
                        "s2", (2,), watched_handles=frozenset({2}), host_handles=frozenset({2}), on_invalidate=lambda: invalidated.append("s2")
                    )
                    mem.resolve_bound_cache(c1)
                    mem.resolve_bound_cache(c2)
                    self.assertIsNotNone(c1.entries)
                    self.assertIsNotNone(c2.entries)

                    # Subsequent explicit HOST_MMAP upgrades shared.host_tensor to read-only mmap,
                    # reclaims _host_bytes, and invalidates bound caches for every sharing session.
                    mem.offload_to_host("s2", 2, use_mmap=True)
                    self.assertEqual(mem.stats().host_bytes, 0)
                    self.assertIsNone(c1.entries)
                    self.assertIsNone(c2.entries)
                    self.assertEqual(set(invalidated), {"s1", "s2"})
                    shared = mem._entries[("s1", 1)].shared  # pyright: ignore[reportPrivateUsage]
                    assert shared is not None
                    self.assertTrue(shared.host_mmap)
                    self.assertTrue(torch.equal(mem.resolve_host_entry("s1", 1).tensor, weight))
                    self.assertTrue(torch.equal(mem.resolve_host_entry("s2", 2).tensor, weight))
                    mem.free_session("s1")
                    mem.free_session("s2")
            finally:
                mem.close()


def _define_prefetch_chain(
    stub: worker_pb2_grpc.TensorWorkerStub, sid: str, name: str
) -> int:
    return int(
        stub.DefineFunction(
            worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name=name,
                num_inputs=4,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.mm.default",
                        args=[worker_pb2.OpArg(value_slot=0), worker_pb2.OpArg(value_slot=1)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.add.Tensor",
                        args=[worker_pb2.OpArg(value_slot=4), worker_pb2.OpArg(value_slot=2)],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.mul.Tensor",
                        args=[worker_pb2.OpArg(value_slot=5), worker_pb2.OpArg(value_slot=3)],
                    ),
                ],
                output_slots=[6],
            )
        ).handle
    )


if _has_torch:

    def _cuda_allocated_bytes() -> int:
        """Returns allocated CUDA bytes excluding cached cuBLAS workspaces."""
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()  # pyright: ignore[reportPrivateUsage]
        return torch.cuda.memory_allocated()

    @testutil.requires_cuda
    class TestWorkerTieredSwappingCUDA(unittest.TestCase):
        """Verifies CUDA HBM reclamation and transparent fault-in under tiered swapping."""

        def test_cuda_tiered_swap_reclaims_hbm_and_matches_reference(self) -> None:
            with tempfile.TemporaryDirectory(prefix="vxpu-swap-cuda-") as tmp_dir:
                spill_path = Path(tmp_dir)
                a = torch.randn((512, 512), dtype=torch.float32)
                b = torch.randn((512, 512), dtype=torch.float32)
                c = torch.randn((512, 512), dtype=torch.float32)
                tensor_bytes = a.numel() * a.element_size()

                cfg = worker_memory.SwapConfig(
                    device_budget_bytes=tensor_bytes,
                    host_budget_bytes=tensor_bytes,
                    spill_dir=tmp_dir,
                )
                server, servicer, channel, stub = _start_worker("cuda", cfg)
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    base_alloc = _cuda_allocated_bytes()

                    sid = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cuda")
                    ).session_id
                    h_a = _put(stub, sid, a)
                    h_b = _put(stub, sid, b)
                    h_c = _put(stub, sid, c)

                    self.assertEqual(servicer.memory.handle_tier(sid, h_a), worker_memory.Tier.DISK)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_b), worker_memory.Tier.HOST)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_c), worker_memory.Tier.DEVICE)
                    self.assertLessEqual(_cuda_allocated_bytes() - base_alloc, tensor_bytes)
                    self.assertEqual(len(list(spill_path.iterdir())), 1)

                    mm_resp = stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.mm.default",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_a),
                                worker_pb2.OpArg(tensor_handle=h_b),
                            ],
                        )
                    )
                    h_mm = int(mm_resp.result.tensor.handle)
                    torch.testing.assert_close(_get(stub, sid, h_mm), a @ b, rtol=1e-3, atol=1e-3)
                    self.assertLessEqual(_cuda_allocated_bytes() - base_alloc, tensor_bytes)

                    close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                    self.assertEqual(close_resp.freed_tensors, 4)
                    self.assertEqual(list(spill_path.iterdir()), [])
                    self.assertLessEqual(_cuda_allocated_bytes(), base_alloc)
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()

        def test_cuda_shared_weights_dedup_and_clean_eviction(self) -> None:
            with (
                tempfile.TemporaryDirectory(prefix="vxpu-blobs-cuda-") as blob_tmp,
                tempfile.TemporaryDirectory(prefix="vxpu-spill-cuda-") as spill_tmp,
            ):
                blob_dir = Path(blob_tmp)
                spill_dir = Path(spill_tmp)
                w = torch.randn((512, 512), dtype=torch.float32)
                weight_bytes = w.numel() * w.element_size()
                sha = _write_safetensors(blob_dir, {"w": w})
                blob = worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")

                cfg = worker_memory.SwapConfig(
                    device_budget_bytes=weight_bytes,
                    host_budget_bytes=weight_bytes,
                    spill_dir=spill_tmp,
                )
                server, servicer, channel, stub = _start_worker("cuda", cfg, blob_dir=blob_tmp)
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    base_alloc = _cuda_allocated_bytes()

                    sid_a = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cuda")
                    ).session_id
                    sid_b = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cuda")
                    ).session_id

                    h_a = stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid_a, artifact="org/m:main", blobs=[blob]
                        )
                    ).weights[0].tensor.handle
                    alloc_after_first = _cuda_allocated_bytes() - base_alloc
                    self.assertEqual(alloc_after_first, weight_bytes)

                    h_b = stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid_b, artifact="org/m:main", blobs=[blob]
                        )
                    ).weights[0].tensor.handle
                    self.assertEqual(_cuda_allocated_bytes() - base_alloc, weight_bytes)

                    # Pushing a mutable tensor evicts the shared weight cleanly with zero writeback.
                    x = torch.eye(512, dtype=torch.float32)
                    h_x = _put(stub, sid_a, x)
                    self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.BLOB)
                    self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.BLOB)
                    self.assertLessEqual(_cuda_allocated_bytes() - base_alloc, weight_bytes)
                    self.assertEqual(list(spill_dir.iterdir()), [])
                    self.assertEqual(servicer.memory.stats().evictions_to_host, 0)

                    # RunOp transparently reloads the weight on GPU and computes the exact product.
                    mm_resp = stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid_a,
                            op="aten.mm.default",
                            args=[
                                worker_pb2.OpArg(tensor_handle=h_a),
                                worker_pb2.OpArg(tensor_handle=h_x),
                            ],
                        )
                    )
                    torch.testing.assert_close(
                        _get(stub, sid_a, int(mm_resp.result.tensor.handle)), w @ x, rtol=1e-3, atol=1e-3
                    )

                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_a))
                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid_b))
                    self.assertLessEqual(_cuda_allocated_bytes(), base_alloc)
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()

        def test_cuda_rematerialization_reclaims_hbm_and_matches_reference(self) -> None:
            # Warm up the CUDA relu kernel so first-launch JIT overhead does not skew GPU timing.
            _ = torch.relu(torch.zeros((16,), device="cuda", dtype=torch.float32))
            torch.cuda.synchronize()
            a = torch.randn((2048, 2048), dtype=torch.float32)
            tensor_bytes = a.numel() * a.element_size()
            cfg = worker_memory.SwapConfig(device_budget_bytes=2 * tensor_bytes)
            server, servicer, channel, stub = _start_worker("cuda", cfg)
            try:
                gc.collect()
                torch.cuda.empty_cache()
                base_alloc = torch.cuda.memory_allocated()

                sid = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cuda")
                ).session_id
                h_a = _put(stub, sid, a)
                h_relu = _run_op(stub, sid, "aten.relu.default", _h(h_a))
                # Touch h_a so h_relu is LRU, then upload two tensors to force h_relu out.
                _ = _get(stub, sid, h_a)
                _put(stub, sid, torch.ones_like(a))
                _put(stub, sid, torch.full_like(a, 2.0))
                self.assertEqual(
                    servicer.memory.handle_tier(sid, h_relu), worker_memory.Tier.DROPPED
                )
                self.assertLessEqual(torch.cuda.memory_allocated() - base_alloc, 2 * tensor_bytes)

                torch.testing.assert_close(_get(stub, sid, h_relu), torch.relu(a))
                self.assertGreaterEqual(servicer.memory.stats().rematerializations, 1)
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()

        def test_cuda_call_function_async_prefetch_matches_reference(self) -> None:
            with (
                tempfile.TemporaryDirectory(prefix="vxpu-prefetch-blobs-cuda-") as blob_tmp,
                tempfile.TemporaryDirectory(prefix="vxpu-prefetch-spill-cuda-") as spill_tmp,
            ):
                x = torch.randn((256, 256), dtype=torch.float32)
                w0 = torch.randn((256, 256), dtype=torch.float32)
                b1 = torch.randn((256, 256), dtype=torch.float32)
                s2 = torch.randn((256, 256), dtype=torch.float32)
                expected = ((x @ w0) + b1) * s2
                tensor_bytes = x.numel() * x.element_size()

                sha = _write_safetensors(Path(blob_tmp), {"w0": w0})
                blob = worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")
                cfg = worker_memory.SwapConfig(
                    device_budget_bytes=tensor_bytes,
                    host_budget_bytes=tensor_bytes,
                    spill_dir=spill_tmp,
                    max_remat_depth=0,
                    prefetch_ops=2,
                )
                server, servicer, channel, stub = _start_worker("cuda", cfg, blob_dir=blob_tmp)
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                    base_alloc = _cuda_allocated_bytes()

                    sid = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cuda")
                    ).session_id
                    h_w0 = int(
                        stub.LoadModelWeights(
                            worker_pb2.LoadModelWeightsRequest(
                                session_id=sid, artifact="org/m:main", blobs=[blob]
                            )
                        ).weights[0].tensor.handle
                    )
                    h_b1 = _put(stub, sid, b1)
                    h_s2 = _put(stub, sid, s2)
                    h_x = _put(stub, sid, x)

                    fn_handle = _define_prefetch_chain(stub, sid, "cuda_prefetch_chain")
                    call_resp = stub.CallFunction(
                        worker_pb2.CallFunctionRequest(
                            session_id=sid,
                            handle=fn_handle,
                            input_handles=[h_x, h_w0, h_b1, h_s2],
                        )
                    )
                    out = _get(stub, sid, int(call_resp.outputs[0].handle))
                    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
                    self.assertGreaterEqual(servicer.memory.stats().prefetches, 3)

                    stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                    self.assertEqual(list(Path(spill_tmp).iterdir()), [])
                    self.assertLessEqual(_cuda_allocated_bytes(), base_alloc)
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()


if _has_torch:

    class _FakeXLATensor(torch.Tensor):
        """CPU-backed torch.Tensor subclass simulating an xla device without raw storage pointers."""

        _xla_device: torch.device

        @staticmethod
        def __new__(
            cls: type[_FakeXLATensor],
            data: torch.Tensor,
            device: torch.device = torch.device("xla", 0),
        ) -> _FakeXLATensor:
            base = data.as_subclass(torch.Tensor).detach()
            t = torch.Tensor._make_subclass(cls, base, require_grad=False)  # pyright: ignore[reportPrivateUsage]
            t._xla_device = device
            return t

        @property
        def device(self) -> torch.device:  # pyright: ignore[reportIncompatibleVariableOverride]
            return self._xla_device

        def untyped_storage(self) -> torch.UntypedStorage:
            raise AssertionError("untyped_storage() must not be called on xla tensors")

        def detach(self) -> _FakeXLATensor:
            return _FakeXLATensor(self.as_subclass(torch.Tensor).detach(), self._xla_device)

        def to(self, *args: object, **kwargs: object) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
            dev = kwargs.get("device", args[0] if args else None)
            if dev is not None and torch.device(str(dev)).type == "cpu":
                return self.as_subclass(torch.Tensor).clone()
            return self

        @classmethod
        def __torch_function__(
            cls,
            func: Callable[..., object],
            types: tuple[type[object], ...],
            args: tuple[object, ...] = (),
            kwargs: Mapping[str, object] | None = None,
        ) -> object:
            del types
            kw = dict(kwargs) if kwargs is not None else {}
            target_dev = torch.device("xla", 0)

            def _unwrap(val: object) -> object:
                nonlocal target_dev
                if isinstance(val, _FakeXLATensor):
                    target_dev = val._xla_device
                    return val.as_subclass(torch.Tensor)
                if isinstance(val, tuple):
                    return tuple(_unwrap(item) for item in cast(tuple[object, ...], val))
                if isinstance(val, list):
                    return [_unwrap(item) for item in cast(list[object], val)]
                return val

            def _wrap(val: object) -> object:
                if isinstance(val, torch.Tensor) and not isinstance(val, _FakeXLATensor):
                    return _FakeXLATensor(val, target_dev)
                if isinstance(val, tuple):
                    return tuple(_wrap(item) for item in cast(tuple[object, ...], val))
                if isinstance(val, list):
                    return [_wrap(item) for item in cast(list[object], val)]
                return val

            unwrapped_args = cast(tuple[object, ...], _unwrap(args))
            unwrapped_kw = {k: _unwrap(v) for k, v in kw.items()}
            return _wrap(func(*unwrapped_args, **unwrapped_kw))


@contextlib.contextmanager
def _fake_xla_runtime(
    on_sync: Callable[[bool], None] | None = None,
) -> Generator[list[bool]]:
    """Patches XLA runtime sync and device transfer helpers so xla tests run on CPU CI."""
    sync_calls: list[bool] = []
    real_to_device = worker_memory._to_device  # pyright: ignore[reportPrivateUsage]
    real_bytes_to_tensor = worker_server.bytes_to_tensor

    def _sync(wait: bool = True) -> None:
        sync_calls.append(wait)
        if on_sync is not None:
            on_sync(wait)

    def _to_device(cpu_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type == "xla":
            return _FakeXLATensor(cpu_tensor.clone(), device)
        return real_to_device(cpu_tensor, device)

    def _bytes_to_tensor(
        data: bytes, shape: Sequence[int], dtype_name: str, device: torch.device
    ) -> torch.Tensor:
        if device.type == "xla":
            cpu_t = real_bytes_to_tensor(data, shape, dtype_name, torch.device("cpu"))
            return _FakeXLATensor(cpu_t, device)
        return real_bytes_to_tensor(data, shape, dtype_name, device)

    with (
        mock.patch.object(xla_runtime, "sync", side_effect=_sync),
        mock.patch.object(
            xla_runtime, "_resolve_xla_device", return_value=torch.device("xla", 0)
        ),
        mock.patch.object(worker_memory, "_to_device", side_effect=_to_device),
        mock.patch.object(worker_server, "bytes_to_tensor", side_effect=_bytes_to_tensor),
    ):
        yield sync_calls


@unittest.skipUnless(_has_torch, "PyTorch is not installed")
class TestXLASwapping(unittest.TestCase):
    def test_xla_tiered_eviction_host_disk_fault_and_hbm_flush(self) -> None:
        xla_dev = torch.device("xla", 0)
        self.assertTrue(worker_memory.is_swappable_device(xla_dev))
        self.assertFalse(worker_memory.supports_storage_key(xla_dev))

        t1_ref: weakref.ReferenceType[_FakeXLATensor] | None = None
        alive_on_async_flush: list[bool] = []

        def _check_released(wait: bool) -> None:
            if not wait and t1_ref is not None:
                alive_on_async_flush.append(t1_ref() is not None)

        with tempfile.TemporaryDirectory() as tmpdir, _fake_xla_runtime(_check_released) as syncs:
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=64,
                host_budget_bytes=64,
                spill_dir=tmpdir,
                max_remat_depth=0,
            )
            mgr = worker_memory.TensorMemoryManager(cfg)
            try:
                src1 = torch.arange(16, dtype=torch.float32)
                src2 = torch.arange(16, 32, dtype=torch.float32)
                src3 = torch.arange(32, 48, dtype=torch.float32)

                x1 = _FakeXLATensor(src1.clone(), xla_dev)
                t1_ref = weakref.ref(x1)
                self.assertIsNone(worker_memory.storage_key(x1))

                mgr.store("s", 1, x1)
                del x1
                self.assertEqual(mgr.handle_tier("s", 1), worker_memory.Tier.DEVICE)
                self.assertEqual(syncs, [])

                # Storing handle 2 evicts handle 1 to HOST: sync(wait=True) before D2H copy,
                # then sync(wait=False) after releasing the XLA tensor reference.
                mgr.store("s", 2, _FakeXLATensor(src2.clone(), xla_dev))
                self.assertEqual(mgr.handle_tier("s", 1), worker_memory.Tier.HOST)
                self.assertEqual(mgr.handle_tier("s", 2), worker_memory.Tier.DEVICE)
                self.assertEqual(syncs, [True, False])
                self.assertEqual(alive_on_async_flush, [False])

                # Storing handle 3 evicts handle 2 to HOST and spills handle 1 to DISK.
                syncs.clear()
                mgr.store("s", 3, _FakeXLATensor(src3.clone(), xla_dev))
                self.assertEqual(mgr.handle_tier("s", 1), worker_memory.Tier.DISK)
                self.assertEqual(mgr.handle_tier("s", 2), worker_memory.Tier.HOST)
                self.assertEqual(mgr.handle_tier("s", 3), worker_memory.Tier.DEVICE)
                self.assertEqual(syncs, [True, False])
                self.assertEqual(len(list(Path(tmpdir).iterdir())), 1)

                # Reading handle 2 from HOST and handle 1 from DISK skips XLA sync.
                syncs.clear()
                torch.testing.assert_close(mgr.read_host_tensor("s", 2), src2)
                torch.testing.assert_close(mgr.read_host_tensor("s", 1), src1)
                self.assertEqual(syncs, [])

                # Reading handle 3 from DEVICE synchronizes pending lazy XLA work first.
                torch.testing.assert_close(mgr.read_host_tensor("s", 3), src3)
                self.assertEqual(syncs, [True])

                # Faulting handle 1 back from DISK restores it onto xla:0 and deletes its spill file.
                syncs.clear()
                with mgr.pin_and_fault("s", [1]):
                    res1 = mgr.get_resident("s", 1)
                    self.assertEqual(res1.device, xla_dev)
                    self.assertEqual(mgr.handle_tier("s", 1), worker_memory.Tier.DEVICE)
                    torch.testing.assert_close(res1.to(device="cpu"), src1)
                # Evicting handle 3 during fault-in flushed TPU HBM asynchronously.
                self.assertEqual(syncs, [True, False])

                # Idle session spill moves resident XLA handles off HBM and flushes.
                syncs.clear()
                spilled = mgr.spill_session("s", to_disk=True)
                self.assertGreaterEqual(spilled, 1)
                self.assertEqual(mgr.handle_tier("s", 1), worker_memory.Tier.DISK)
                self.assertEqual(mgr.stats().device_bytes, 0)
                self.assertEqual(syncs, [True, False])
            finally:
                mgr.close()
                self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_xla_shared_read_only_weights_clean_evict_to_blob_and_fault(self) -> None:
        xla_dev = torch.device("xla", 0)
        with tempfile.TemporaryDirectory() as tmpdir, _fake_xla_runtime() as syncs:
            w_src = torch.linspace(1.0, 16.0, 16, dtype=torch.float32).reshape(4, 4)
            blob_sha = _write_safetensors(Path(tmpdir), {"w": w_src})
            blob_path = Path(tmpdir) / blob_sha
            source = worker_memory.WeightSource(
                blob_sha256=blob_sha,
                blob_path=str(blob_path),
                tensor_name="w",
                data_offset=8 + struct.unpack("<Q", blob_path.read_bytes()[:8])[0],
                shape=(4, 4),
                dtype=torch.float32,
                nbytes=64,
            )
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=64,
                host_budget_bytes=64,
                spill_dir=tmpdir,
                max_remat_depth=0,
            )
            mgr = worker_memory.TensorMemoryManager(cfg)
            try:
                mgr.store_shared_weight("s1", 1, source, xla_dev)
                mgr.store_shared_weight("s2", 1, source, xla_dev)
                self.assertEqual(mgr.stats().device_bytes, 64)
                self.assertEqual(mgr.stats().shared_device_weights, 1)

                # Mutable XLA tensor pressure cleanly evicts shared weight in O(1) to BLOB
                # with async HBM flush and no D2H sync(wait=True) copy.
                mgr.store("s1", 2, _FakeXLATensor(torch.ones((4, 4)), xla_dev))
                self.assertEqual(mgr.handle_tier("s1", 1), worker_memory.Tier.BLOB)
                self.assertEqual(mgr.handle_tier("s2", 1), worker_memory.Tier.BLOB)
                self.assertEqual(mgr.stats().clean_evictions, 1)
                self.assertEqual(mgr.stats().evictions_to_host, 0)
                self.assertEqual(syncs, [False])

                # Faulting the shared weight back restores it on xla:0 for both sessions.
                syncs.clear()
                with mgr.pin_and_fault("s2", [1]):
                    res = mgr.get_resident("s2", 1)
                    self.assertEqual(res.device, xla_dev)
                    self.assertEqual(mgr.handle_tier("s1", 1), worker_memory.Tier.DEVICE)
                    torch.testing.assert_close(res.to(device="cpu"), w_src)
                self.assertEqual(mgr.stats().faults_from_blob, 1)
                self.assertEqual(mgr.handle_tier("s1", 2), worker_memory.Tier.HOST)
                self.assertEqual(syncs, [True, False])
            finally:
                mgr.close()

    def test_xla_may_alias_handles_stay_resident_until_isolated_over_grpc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, _fake_xla_runtime() as syncs:
            cfg = worker_memory.SwapConfig(
                device_budget_bytes=64,
                host_budget_bytes=64,
                spill_dir=tmpdir,
                max_remat_depth=4,
                prefetch_ops=2,
            )
            server, servicer, channel, stub = _start_worker("xla:0", cfg)
            try:
                sid_a = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="xla:0")
                ).session_id
                sid_b = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="xla:0")
                ).session_id

                base_src = torch.arange(16, dtype=torch.float32).reshape(4, 4)
                h_base = _put(stub, sid_a, base_src)
                # Create an aliased view via a may_alias op on XLA (storage_key is None).
                view_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid_a,
                        op="aten.transpose.int",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_base),
                            worker_pb2.OpArg(int_val=0),
                            worker_pb2.OpArg(int_val=1),
                        ],
                    )
                )
                h_view = int(view_resp.result.tensor.handle)

                # Pressure from session B evicts isolated mutable handles, but keeps aliased
                # XLA handles (h_base and h_view) pinned in DEVICE tier.
                b1_src = torch.full((4, 4), 3.0, dtype=torch.float32)
                b2_src = torch.full((4, 4), 5.0, dtype=torch.float32)
                h_b1 = _put(stub, sid_b, b1_src)
                h_b2 = _put(stub, sid_b, b2_src)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_base), worker_memory.Tier.DEVICE)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_view), worker_memory.Tier.DEVICE)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b1), worker_memory.Tier.DISK)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_b2), worker_memory.Tier.HOST)

                # Mutating h_view in place with a non-aliasing delta keeps h_base synchronized
                # and does not link the non-aliasing delta operand into the alias group.
                h_delta = _put(stub, sid_a, torch.ones((4, 4), dtype=torch.float32))
                add_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid_a,
                        op="aten.add_.Tensor",
                        args=[
                            worker_pb2.OpArg(tensor_handle=h_view),
                            worker_pb2.OpArg(tensor_handle=h_delta),
                        ],
                    )
                )
                h_add_ret = int(add_resp.result.tensor.handle)
                # h_delta was evicted on budget enforcement because aten.add_.Tensor's second
                # argument does not alias self.
                self.assertNotEqual(
                    servicer.memory.handle_tier(sid_a, h_delta), worker_memory.Tier.DEVICE
                )
                torch.testing.assert_close(_get(stub, sid_a, h_base), base_src + 1.0)

                # Freeing h_view and h_add_ret isolates h_base so it can evict cleanly to HOST.
                stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(
                        session_id=sid_a, handles=[h_view, h_add_ret]
                    )
                )
                syncs.clear()
                spilled = servicer.memory.spill_session(sid_a)
                self.assertGreaterEqual(spilled, 1)
                self.assertEqual(servicer.memory.handle_tier(sid_a, h_base), worker_memory.Tier.HOST)
                self.assertIn(False, syncs)

                # CallFunction transparently faults swapped XLA handles (h_b1, h_b2) and links
                # aliased function outputs without calling untyped_storage().
                fn_id = int(
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid_b,
                            name="add_and_view",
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
                                    op="aten.transpose.int",
                                    args=[
                                        worker_pb2.OpArg(value_slot=2),
                                        worker_pb2.OpArg(int_val=0),
                                        worker_pb2.OpArg(int_val=1),
                                    ],
                                ),
                            ],
                            output_slots=[2, 3],
                        )
                    ).handle
                )
                call_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_b, handle=fn_id, input_handles=[h_b1, h_b2]
                    )
                )
                h_sum = int(call_resp.outputs[0].handle)
                h_sum_t = int(call_resp.outputs[1].handle)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_sum), worker_memory.Tier.DEVICE)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_sum_t), worker_memory.Tier.DEVICE)
                # Spill session B: h_sum and h_sum_t alias each other so they stay resident,
                # while isolated h_b1/h_b2 spill.
                servicer.memory.spill_session(sid_b)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_sum), worker_memory.Tier.DEVICE)
                self.assertEqual(servicer.memory.handle_tier(sid_b, h_sum_t), worker_memory.Tier.DEVICE)
                torch.testing.assert_close(_get(stub, sid_b, h_sum), b1_src + b2_src)

                # In-place aten.add_.Tensor inside DefineFunction links only self with the
                # returned handle; non-aliasing operands (delta) stay evictable from TPU HBM.
                stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid_b, handles=[h_sum, h_sum_t])
                )
                inplace_fn_id = int(
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid_b,
                            name="inplace_add",
                            num_inputs=2,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.add_.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=0),
                                        worker_pb2.OpArg(value_slot=1),
                                    ],
                                ),
                            ],
                            output_slots=[2],
                        )
                    ).handle
                )
                inplace_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_b, handle=inplace_fn_id, input_handles=[h_b1, h_b2]
                    )
                )
                h_b1_ret = int(inplace_resp.outputs[0].handle)
                servicer.memory.spill_session(sid_b)
                self.assertNotEqual(
                    servicer.memory.handle_tier(sid_b, h_b2), worker_memory.Tier.DEVICE
                )
                self.assertEqual(
                    servicer.memory.handle_tier(sid_b, h_b1), worker_memory.Tier.DEVICE
                )
                self.assertEqual(
                    servicer.memory.handle_tier(sid_b, h_b1_ret), worker_memory.Tier.DEVICE
                )
                stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid_b, handles=[h_b1_ret])
                )
                servicer.memory.spill_session(sid_b)
                self.assertNotEqual(
                    servicer.memory.handle_tier(sid_b, h_b1), worker_memory.Tier.DEVICE
                )
                torch.testing.assert_close(_get(stub, sid_b, h_b1), b1_src + b2_src)

                # Input-to-input aliasing via aten.set_.source_Tensor inside DefineFunction links
                # both inputs even when the function returns a separate third tensor.
                h_set_dst = _put(stub, sid_b, torch.zeros((4, 4), dtype=torch.float32))
                h_set_src = _put(stub, sid_b, torch.full((4, 4), 7.0, dtype=torch.float32))
                h_set_other = _put(stub, sid_b, torch.full((4, 4), 2.0, dtype=torch.float32))
                set_fn_id = int(
                    stub.DefineFunction(
                        worker_pb2.DefineFunctionRequest(
                            session_id=sid_b,
                            name="set_and_return_third",
                            num_inputs=3,
                            ops=[
                                worker_pb2.FunctionOp(
                                    op="aten.set_.source_Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=0),
                                        worker_pb2.OpArg(value_slot=1),
                                    ],
                                ),
                                worker_pb2.FunctionOp(
                                    op="aten.add.Tensor",
                                    args=[
                                        worker_pb2.OpArg(value_slot=2),
                                        worker_pb2.OpArg(value_slot=2),
                                    ],
                                ),
                            ],
                            output_slots=[4],
                        )
                    ).handle
                )
                set_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_b,
                        handle=set_fn_id,
                        input_handles=[h_set_dst, h_set_src, h_set_other],
                    )
                )
                h_set_out = int(set_resp.outputs[0].handle)
                servicer.memory.spill_session(sid_b)
                self.assertEqual(
                    servicer.memory.handle_tier(sid_b, h_set_dst), worker_memory.Tier.DEVICE
                )
                self.assertEqual(
                    servicer.memory.handle_tier(sid_b, h_set_src), worker_memory.Tier.DEVICE
                )
                self.assertNotEqual(
                    servicer.memory.handle_tier(sid_b, h_set_out), worker_memory.Tier.DEVICE
                )
                stub.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid_b, handles=[h_set_src])
                )
                servicer.memory.spill_session(sid_b)
                self.assertNotEqual(
                    servicer.memory.handle_tier(sid_b, h_set_dst), worker_memory.Tier.DEVICE
                )

                # SaveModelWeights export reads swapped (HOST) and resident (DEVICE) XLA handles.
                export_path = Path(tmpdir) / "export.safetensors"
                with servicer._use_session_local(sid_a) as session_a:  # pyright: ignore[reportPrivateUsage]
                    worker_server.write_safetensors_file(
                        str(export_path),
                        session_a,
                        [("adapter", h_base)],
                        {"format": "pt"},
                    )
                raw = export_path.read_bytes()
                hdr_len = struct.unpack("<Q", raw[:8])[0]
                exported = torch.frombuffer(
                    bytearray(raw[8 + hdr_len :]), dtype=torch.float32
                ).reshape(4, 4)
                torch.testing.assert_close(exported, base_src + 1.0)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


if __name__ == "__main__":
    unittest.main()
