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

from collections.abc import Mapping
import gc
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time
from typing import TYPE_CHECKING
import unittest

if TYPE_CHECKING:
    import grpc
    import torch
    from . import testutil, worker_memory, worker_pb2, worker_pb2_grpc, worker_server

try:
    import torch

    _has_torch = True
except ImportError:
    _has_torch = False

if _has_torch:
    import grpc
    from . import testutil, worker_memory, worker_pb2, worker_pb2_grpc, worker_server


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
            # Non-CUDA/CPU tensors (such as XLA or meta) stay device-resident even with a tight budget.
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

    def test_rematerialize_seeded_rng_ops_and_preserve_live_stream(self) -> None:
        nbytes = 64 * 64 * 4
        cfg = worker_memory.SwapConfig(
            device_budget_bytes=nbytes,
            host_swap_bandwidth_bps=1e6,
            disk_swap_bandwidth_bps=5e5,
        )
        server, servicer, channel, stub = _start_worker("cpu", cfg)
        try:
            sid_a = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
            sid_b = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id

            # Record a reference sequence with direct PyTorch calls under a fixed seed.
            torch.default_generator.manual_seed(1234)
            ref_randn = torch.ops.aten.randn.default([64, 64])
            ref_randn_gen = torch.ops.aten.randn.generator([64, 64], generator=None, device="cpu")
            ref_drop_out, ref_drop_mask = torch.ops.aten.native_dropout.default(ref_randn, 0.5, True)
            ref_fn_out = torch.ops.aten.mul.Scalar(torch.ops.aten.randn.default([64, 64]), 2.5)
            ref_perm = torch.ops.aten.randperm.default(torch.ops.aten.numel.default(ref_randn))
            ref_after = torch.ops.aten.randn.default([64, 64])

            fn_h = stub.DefineFunction(
                worker_pb2.DefineFunctionRequest(
                    session_id=sid_a,
                    name="scaled_randn",
                    num_inputs=0,
                    ops=[
                        worker_pb2.FunctionOp(
                            op="aten.randn.default",
                            args=[_seq(64, 64)],
                            kwargs=[
                                worker_pb2.NamedOpArg(
                                    name="device", value=worker_pb2.OpArg(string_val="cpu")
                                )
                            ],
                        ),
                        worker_pb2.FunctionOp(
                            op="aten.mul.Scalar", args=[worker_pb2.OpArg(value_slot=0), _f(2.5)]
                        ),
                    ],
                    output_slots=[1],
                )
            ).handle
            # Non-tensor value_slot (int from numel) feeding a factory op without a device kwarg.
            perm_fn_req = worker_pb2.DefineFunctionRequest(
                session_id=sid_a,
                name="slot_randperm",
                num_inputs=1,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.numel.default", args=[worker_pb2.OpArg(value_slot=0)]
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.randperm.default", args=[worker_pb2.OpArg(value_slot=1)]
                    ),
                ],
                output_slots=[2],
            )
            perm_compiled = worker_server.compile_function(perm_fn_req, torch.device("cpu"))
            self.assertTrue(perm_compiled.seeded_rng)
            self.assertTrue(perm_compiled.rng_uses_default_device)
            perm_fn_h = stub.DefineFunction(perm_fn_req).handle

            # Unsupported string_val intermediate device opts out of RNG-captured lineage.
            meta_fn_req = worker_pb2.DefineFunctionRequest(
                session_id=sid_a,
                name="meta_to_cpu",
                num_inputs=0,
                ops=[
                    worker_pb2.FunctionOp(
                        op="aten.randn.default",
                        args=[_seq(64, 64)],
                        kwargs=[
                            worker_pb2.NamedOpArg(
                                name="device", value=worker_pb2.OpArg(string_val="meta")
                            )
                        ],
                    ),
                    worker_pb2.FunctionOp(
                        op="aten.zeros_like.default",
                        args=[worker_pb2.OpArg(value_slot=0)],
                        kwargs=[
                            worker_pb2.NamedOpArg(
                                name="device", value=worker_pb2.OpArg(string_val="cpu")
                            )
                        ],
                    ),
                ],
                output_slots=[1],
            )
            self.assertFalse(worker_server.compile_function(meta_fn_req, torch.device("cpu")).seeded_rng)
            meta_fn_h = stub.DefineFunction(meta_fn_req).handle

            torch.default_generator.manual_seed(1234)
            h_randn = _run_op(stub, sid_a, "aten.randn.default", _seq(64, 64))
            h_randn_gen = int(
                stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=sid_a,
                        op="aten.randn.generator",
                        args=[_seq(64, 64)],
                        kwargs=[
                            worker_pb2.NamedOpArg(
                                name="generator", value=worker_pb2.OpArg(none_val=True)
                            ),
                            worker_pb2.NamedOpArg(
                                name="device", value=worker_pb2.OpArg(string_val="cpu")
                            ),
                        ],
                    )
                ).result.tensor.handle
            )
            drop_resp = stub.RunOp(
                worker_pb2.RunOpRequest(
                    session_id=sid_a,
                    op="aten.native_dropout.default",
                    args=[_h(h_randn), _f(0.5), _b(True)],
                )
            )
            h_drop_out = int(drop_resp.result.sequence_val.items[0].tensor.handle)
            h_drop_mask = int(drop_resp.result.sequence_val.items[1].tensor.handle)
            h_fn = int(
                stub.CallFunction(
                    worker_pb2.CallFunctionRequest(session_id=sid_a, handle=fn_h, input_handles=[])
                ).outputs[0].handle
            )
            h_perm = int(
                stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_a, handle=perm_fn_h, input_handles=[h_randn]
                    )
                ).outputs[0].handle
            )
            h_meta = int(
                stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid_a, handle=meta_fn_h, input_handles=[]
                    )
                ).outputs[0].handle
            )

            servicer.memory.spill_session(sid_a)
            for h in (h_randn, h_randn_gen, h_drop_out, h_drop_mask, h_fn, h_perm):
                self.assertEqual(servicer.memory.handle_tier(sid_a, h), worker_memory.Tier.DROPPED)
            self.assertEqual(servicer.memory.handle_tier(sid_a, h_meta), worker_memory.Tier.HOST)

            # Rematerialize every dropped seeded handle and verify exact bit-identity.
            self.assertTrue(torch.equal(_get(stub, sid_a, h_randn), ref_randn))
            self.assertTrue(torch.equal(_get(stub, sid_a, h_randn_gen), ref_randn_gen))
            self.assertTrue(torch.equal(_get(stub, sid_a, h_drop_out), ref_drop_out))
            self.assertTrue(torch.equal(_get(stub, sid_a, h_drop_mask), ref_drop_mask))
            self.assertTrue(torch.equal(_get(stub, sid_a, h_fn), ref_fn_out))
            self.assertTrue(torch.equal(_get(stub, sid_a, h_perm), ref_perm))
            servicer.memory.spill_session(sid_a)
            self.assertEqual(servicer.memory.handle_tier(sid_a, h_randn), worker_memory.Tier.DROPPED)
            self.assertTrue(torch.equal(_get(stub, sid_a, h_randn), ref_randn))
            self.assertGreaterEqual(servicer.memory.stats().rematerializations, 6)

            # Rematerialization in session A must not perturb subsequent random draws in session B.
            h_after = _run_op(stub, sid_b, "aten.randn.default", _seq(64, 64))
            self.assertTrue(torch.equal(_get(stub, sid_b, h_after), ref_after))
        finally:
            channel.close()
            server.stop(grace=1)
            servicer.close()

        # Explicit external generators, invalid/unsupported devices, and bitwise ops opt out.
        self.assertEqual(
            worker_server._op_rng_devices(  # pyright: ignore[reportPrivateUsage]
                torch.ops.aten.randn.generator, [[4, 4]], {"generator": None, "device": "cpu"}, []
            ),
            (torch.device("cpu"),),
        )
        self.assertIsNone(
            worker_server._op_rng_devices(  # pyright: ignore[reportPrivateUsage]
                torch.ops.aten.randn.generator, [[4, 4]], {"generator": torch.Generator()}, []
            )
        )
        self.assertIsNone(
            worker_server._op_rng_devices(  # pyright: ignore[reportPrivateUsage]
                torch.ops.aten.randn.default, [[4, 4]], {"device": "cuda:99"}, []
            )
        )
        self.assertIsNone(
            worker_server._op_rng_devices(  # pyright: ignore[reportPrivateUsage]
                torch.ops.aten.randn.default, [[4, 4]], {"device": "meta"}, []
            )
        )
        if not hasattr(torch.ops, "vxpu_test_rng") or not hasattr(
            torch.ops.vxpu_test_rng, "bitwise_op"
        ):
            @torch.library.custom_op(
                "vxpu_test_rng::bitwise_op",
                mutates_args=(),
                tags=(torch.Tag.nondeterministic_seeded, torch.Tag.nondeterministic_bitwise),
            )
            def _bitwise_op(x: torch.Tensor) -> torch.Tensor:
                return x.clone()

        traits = worker_server._inspect_op(  # pyright: ignore[reportPrivateUsage]
            "vxpu_test_rng.bitwise_op.default", torch.ops.vxpu_test_rng.bitwise_op.default
        )
        self.assertFalse(traits.deterministic)
        self.assertFalse(traits.seeded_rng)
        self.assertTrue(traits.uses_rng)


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
                    base_alloc = torch.cuda.memory_allocated()

                    sid = stub.CreateSession(
                        worker_pb2.CreateSessionRequest(device="cuda")
                    ).session_id
                    h_a = _put(stub, sid, a)
                    h_b = _put(stub, sid, b)
                    h_c = _put(stub, sid, c)

                    self.assertEqual(servicer.memory.handle_tier(sid, h_a), worker_memory.Tier.DISK)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_b), worker_memory.Tier.HOST)
                    self.assertEqual(servicer.memory.handle_tier(sid, h_c), worker_memory.Tier.DEVICE)
                    self.assertLessEqual(torch.cuda.memory_allocated() - base_alloc, tensor_bytes)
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
                    self.assertLessEqual(torch.cuda.memory_allocated() - base_alloc, tensor_bytes)

                    close_resp = stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                    self.assertEqual(close_resp.freed_tensors, 4)
                    self.assertEqual(list(spill_path.iterdir()), [])
                    self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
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
                    base_alloc = torch.cuda.memory_allocated()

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
                    alloc_after_first = torch.cuda.memory_allocated() - base_alloc
                    self.assertEqual(alloc_after_first, weight_bytes)

                    h_b = stub.LoadModelWeights(
                        worker_pb2.LoadModelWeightsRequest(
                            session_id=sid_b, artifact="org/m:main", blobs=[blob]
                        )
                    ).weights[0].tensor.handle
                    self.assertEqual(torch.cuda.memory_allocated() - base_alloc, weight_bytes)

                    # Pushing a mutable tensor evicts the shared weight cleanly with zero writeback.
                    x = torch.eye(512, dtype=torch.float32)
                    h_x = _put(stub, sid_a, x)
                    self.assertEqual(servicer.memory.handle_tier(sid_a, h_a), worker_memory.Tier.BLOB)
                    self.assertEqual(servicer.memory.handle_tier(sid_b, h_b), worker_memory.Tier.BLOB)
                    self.assertLessEqual(torch.cuda.memory_allocated() - base_alloc, weight_bytes)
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
                    self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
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
                    base_alloc = torch.cuda.memory_allocated()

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
                    self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
                finally:
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()

        def test_cuda_rematerialize_seeded_randn_and_preserve_live_stream(self) -> None:
            _ = torch.randn((16,), device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            tensor_bytes = 2048 * 2048 * 4
            cfg = worker_memory.SwapConfig(device_budget_bytes=tensor_bytes)
            server, servicer, channel, stub = _start_worker("cuda", cfg)
            try:
                gc.collect()
                torch.cuda.empty_cache()
                base_alloc = torch.cuda.memory_allocated()

                torch.cuda.manual_seed(42)
                ref_1 = torch.ops.aten.randn.default([2048, 2048], device=torch.device("cuda")).cpu()
                ref_2 = torch.ops.aten.randn.default([2048, 2048], device=torch.device("cuda")).cpu()

                sid = stub.CreateSession(
                    worker_pb2.CreateSessionRequest(device="cuda")
                ).session_id
                cuda_dev_kwarg = [
                    worker_pb2.NamedOpArg(name="device", value=worker_pb2.OpArg(device_val=""))
                ]
                torch.cuda.manual_seed(42)
                h_1 = int(
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.randn.default",
                            args=[_seq(2048, 2048)],
                            kwargs=cuda_dev_kwarg,
                        )
                    ).result.tensor.handle
                )
                servicer.memory.spill_session(sid)
                self.assertEqual(
                    servicer.memory.handle_tier(sid, h_1), worker_memory.Tier.DROPPED
                )
                self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
                self.assertTrue(torch.equal(_get(stub, sid, h_1), ref_1))
                self.assertGreaterEqual(servicer.memory.stats().rematerializations, 1)

                h_2 = int(
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=sid,
                            op="aten.randn.default",
                            args=[_seq(2048, 2048)],
                            kwargs=cuda_dev_kwarg,
                        )
                    ).result.tensor.handle
                )
                self.assertTrue(torch.equal(_get(stub, sid, h_2), ref_2))
                stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid))
                self.assertLessEqual(torch.cuda.memory_allocated(), base_alloc)
            finally:
                channel.close()
                server.stop(grace=1)
                servicer.close()


if __name__ == "__main__":
    unittest.main()
