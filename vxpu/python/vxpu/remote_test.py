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

"""Unit tests for the vxpu.remote TorchDispatchMode frontend."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent import futures
import copy
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import tempfile
import threading
import types
from typing import TYPE_CHECKING, Any, cast
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    import grpc
    import torch
    from vxpu import client, remote, testutil, worker_pb2, worker_pb2_grpc, worker_server

_has_torch = False
try:
    import grpc
    import torch
    from vxpu import client, remote, testutil, worker_pb2, worker_pb2_grpc, worker_server

    _has_torch = True
except ImportError:
    pass


def _to_list(tensor: torch.Tensor) -> object:
    fn: Callable[[], object] = getattr(tensor, "tolist")
    return fn()


def _manual_seed(seed: int) -> None:
    fn: Callable[[int], object] = getattr(torch, "manual_seed")
    fn(seed)


def _backward(loss: torch.Tensor) -> None:
    fn: Callable[[], object] = getattr(loss, "backward")
    fn()


def _step(opt: torch.optim.Optimizer) -> None:
    fn: Callable[[], object] = getattr(opt, "step")
    fn()


def _quantize_int8_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    qweight = torch.clamp(torch.round(weight / scale), -127, 127).to(torch.int8)
    return qweight, scale


def _quantize_int4_packed(weight: torch.Tensor, group_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    grouped = weight.reshape(weight.shape[0], -1, group_size)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q4 = (torch.clamp(torch.round(grouped / scale), -8, 7).to(torch.int16) + 8).to(torch.uint8)
    packed = (q4[..., 0::2] | (q4[..., 1::2] << 4)).reshape(weight.shape[0], -1)
    return packed, scale.squeeze(-1)


if TYPE_CHECKING or _has_torch:

    class _TinyAttentionBlock(torch.nn.Module):
        """Minimal causal multi-head attention block exercising SDPA and view/stride ops."""

        def __init__(self, vocab_size: int = 16, dim: int = 16, num_heads: int = 4) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, dim)
            self.ln = torch.nn.LayerNorm(dim)
            self.qkv = torch.nn.Linear(dim, dim * 3, bias=False)
            self.proj = torch.nn.Linear(dim, dim)
            self.head = torch.nn.Linear(dim, vocab_size)
            self.num_heads = num_heads

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x: torch.Tensor = self.emb(ids)
            h: torch.Tensor = self.ln(x)
            bsz, seqlen, dim = h.shape
            head_dim = dim // self.num_heads
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
            k = k.view(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
            v = v.view(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
            attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
            return self.head(x + self.proj(attn))

    class _LoRALinear(torch.nn.Module):
        """Frozen linear layer with trainable low-rank adapter parameters."""

        def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0) -> None:
            super().__init__()
            self.base = torch.nn.Linear(in_features, out_features)
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.lora_a = torch.nn.Parameter(torch.randn((rank, in_features)) * 0.05)
            self.lora_b = torch.nn.Parameter(torch.randn((out_features, rank)) * 0.05)
            self.scale = alpha / rank

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out: torch.Tensor = self.base(x)
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x, self.lora_a), self.lora_b)
            return base_out + delta * self.scale

    class _CountingServicer(worker_server.TensorWorkerServicer):
        """TensorWorkerServicer subclass that counts RPCs to verify zero round-trips."""

        def __init__(
            self,
            device: str,
            *,
            blob_dir: str = "",
            modelstore_url: str = "",
        ) -> None:
            super().__init__(
                default_device=device,
                keep_alive_s=0,
                blob_dir=blob_dir,
                modelstore_url=modelstore_url,
            )
            self.counts: dict[str, int] = {
                "PutTensor": 0,
                "GetTensor": 0,
                "RunOp": 0,
                "RunOps": 0,
                "FreeTensors": 0,
                "DefineFunction": 0,
                "CallFunction": 0,
                "FreeFunctions": 0,
                "Sync": 0,
                "ShardTensor": 0,
                "CloseSession": 0,
            }
            self.piggybacked_frees: int = 0
            self.piggybacked_prefix_ops: dict[str, int] = {"GetTensor": 0, "CallFunction": 0}
            self.fail_next_free: bool = False
            self.sync_waits: list[bool | None] = []
            self.create_models: list[str] = []
            self.fail_next_define: bool = False
            self.fail_next_free_fn: bool = False
            self.reported_device_props: remote.RemoteDeviceProperties | None = None

        def CreateSession(
            self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CreateSessionResponse:
            self.create_models.append(request.model)
            resp = super().CreateSession(request, context)
            if self.reported_device_props is not None:
                p = self.reported_device_props
                return worker_pb2.CreateSessionResponse(
                    session_id=resp.session_id,
                    device=resp.device,
                    mesh=resp.mesh if resp.HasField("mesh") else None,
                    device_properties=worker_pb2.DeviceProperties(
                        name=p.name,
                        major=p.major,
                        minor=p.minor,
                        total_memory_bytes=p.total_memory,
                        free_memory_bytes=p.free_memory,
                        multi_processor_count=p.multi_processor_count,
                        memory_clock_rate_khz=p.memory_clock_rate,
                        memory_bus_width_bits=p.memory_bus_width,
                        clock_rate_khz=p.clock_rate,
                        l2_cache_size_bytes=p.L2_cache_size,
                        is_integrated=p.is_integrated,
                        warp_size=p.warp_size,
                    ),
                )
            return resp

        def PutTensor(
            self, request: worker_pb2.PutTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.PutTensorResponse:
            self.counts["PutTensor"] += 1
            return super().PutTensor(request, context)

        def GetTensor(
            self, request: worker_pb2.GetTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.GetTensorResponse:
            self.counts["GetTensor"] += 1
            self.piggybacked_prefix_ops["GetTensor"] += len(request.prefix_ops)
            self.piggybacked_frees += (
                sum(len(op.free_handles) for op in request.prefix_ops) + len(request.free_handles)
            )
            return super().GetTensor(request, context)

        def RunOp(
            self, request: worker_pb2.RunOpRequest, context: grpc.ServicerContext
        ) -> worker_pb2.RunOpResponse:
            self.counts["RunOp"] += 1
            self.piggybacked_frees += len(request.free_handles)
            return super().RunOp(request, context)

        def RunOps(
            self, request: worker_pb2.RunOpsRequest, context: grpc.ServicerContext
        ) -> worker_pb2.RunOpsResponse:
            self.counts["RunOps"] += 1
            self.piggybacked_frees += sum(len(op.free_handles) for op in request.ops) + len(request.free_handles)
            return super().RunOps(request, context)

        def put_read_only(self, session_id: str, tensor: torch.Tensor) -> worker_pb2.TensorMeta:
            session = self._sessions[session_id]  # pyright: ignore[reportPrivateUsage]
            with session.lock:
                return session.store_tensor(tensor, read_only=True)

        def FreeTensors(
            self, request: worker_pb2.FreeTensorsRequest, context: grpc.ServicerContext
        ) -> worker_pb2.FreeTensorsResponse:
            self.counts["FreeTensors"] += 1
            if self.fail_next_free:
                self.fail_next_free = False
                context.abort(grpc.StatusCode.UNAVAILABLE, "injected FreeTensors failure")
            return super().FreeTensors(request, context)

        def DefineFunction(
            self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.DefineFunctionResponse:
            self.counts["DefineFunction"] += 1
            if self.fail_next_define:
                self.fail_next_define = False
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "injected DefineFunction rejection")
            return super().DefineFunction(request, context)

        def CallFunction(
            self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CallFunctionResponse:
            self.counts["CallFunction"] += 1
            self.piggybacked_prefix_ops["CallFunction"] += len(request.prefix_ops)
            self.piggybacked_frees += (
                sum(len(op.free_handles) for op in request.prefix_ops) + len(request.free_handles)
            )
            return super().CallFunction(request, context)

        def FreeFunctions(
            self, request: worker_pb2.FreeFunctionsRequest, context: grpc.ServicerContext
        ) -> worker_pb2.FreeFunctionsResponse:
            self.counts["FreeFunctions"] += 1
            if self.fail_next_free_fn:
                self.fail_next_free_fn = False
                context.abort(grpc.StatusCode.UNAVAILABLE, "injected FreeFunctions failure")
            return super().FreeFunctions(request, context)

        def Sync(
            self, request: worker_pb2.SyncRequest, context: grpc.ServicerContext
        ) -> worker_pb2.SyncResponse:
            self.counts["Sync"] += 1
            self.sync_waits.append(request.wait if request.HasField("wait") else None)
            return super().Sync(request, context)

        def CloseSession(
            self, request: worker_pb2.CloseSessionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CloseSessionResponse:
            self.counts["CloseSession"] += 1
            return super().CloseSession(request, context)

    class _StubXLAServicer(_CountingServicer):
        """Simulates a TPU/XLA TensorWorker returning xla:0 sessions backed by CPU tensors."""

        def __init__(self) -> None:
            super().__init__(device="cpu")
            self.requested_devices: list[str] = []
            self.requested_meshes: list[tuple[tuple[int, ...], tuple[str, ...]]] = []
            self.sharded_handles: list[tuple[int, tuple[str, ...]]] = []

        def CreateSession(
            self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CreateSessionResponse:
            self.requested_devices.append(request.device)
            if request.device not in ("", "tpu", "tpu:0", "xla", "xla:0"):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"unexpected device {request.device!r}")
            resp = super().CreateSession(worker_pb2.CreateSessionRequest(device="cpu"), context)
            mesh = request.mesh if request.HasField("mesh") else None
            if mesh is not None:
                self.requested_meshes.append((tuple(mesh.shape), tuple(mesh.axes)))
            return worker_pb2.CreateSessionResponse(session_id=resp.session_id, device="xla:0", mesh=mesh)

        def PutTensor(
            self, request: worker_pb2.PutTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.PutTensorResponse:
            spec = tuple(request.partition_spec)
            plain_req = worker_pb2.PutTensorRequest(
                session_id=request.session_id,
                shape=list(request.shape),
                dtype=request.dtype,
                data=request.data,
            )
            resp = super().PutTensor(plain_req, context)
            if spec:
                self.sharded_handles.append((int(resp.tensor.handle), spec))
            return resp

        def ShardTensor(
            self, request: worker_pb2.ShardTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.ShardTensorResponse:
            del context
            self.counts["ShardTensor"] += 1
            self.sharded_handles.append((int(request.handle), tuple(request.partition_spec)))
            return worker_pb2.ShardTensorResponse(
                tensor=worker_pb2.TensorMeta(handle=request.handle)
            )


@unittest.skipUnless(_has_torch, "requires torch and grpc")
class TestRemoteFrontend(unittest.TestCase):
    server: grpc.Server
    servicer: _CountingServicer
    addr: str

    def setUp(self) -> None:
        self.servicer = _CountingServicer(device="cpu")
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
        remote.disable()
        self.server.stop(grace=1)
        self.servicer.close()

    def test_enable_model_hint_forwarded(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as default_sess:
            self.assertEqual(default_sess.model, "")
            self.assertEqual(self.servicer.create_models, [""])

        with remote.enable(
            router=self.addr, device="cpu", model="Qwen/Qwen2.5-0.5B-Instruct"
        ) as hinted_sess:
            self.assertEqual(hinted_sess.model, "Qwen/Qwen2.5-0.5B-Instruct")
            self.assertEqual(
                self.servicer.create_models,
                ["", "Qwen/Qwen2.5-0.5B-Instruct"],
            )

    def test_lazy_reexport_and_cuda_shim_reversibility(self) -> None:
        import vxpu

        self.assertIs(vxpu.remote, remote)
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            orig_avail = torch.cuda.is_available
            orig_count = torch.cuda.device_count
            orig_lazy = getattr(torch.cuda, "_lazy_init")
            orig_bf16 = torch.cuda.is_bf16_supported
            orig_cap = torch.cuda.get_device_capability
            orig_mem = torch.cuda.mem_get_info
            orig_capturing = torch.cuda.is_current_stream_capturing
            orig_cuda_event = torch.cuda.Event
            orig_torch_event = torch.Event
            orig_seed = torch.cuda.manual_seed
            orig_rand_seed = torch.cuda.random.manual_seed
            orig_accel_idx = torch.accelerator.current_device_index
            orig_accel_set = torch.accelerator.set_device_index
            orig_accel_stream = torch.accelerator.current_stream
            orig_accel_sync = torch.accelerator.synchronize
            orig_accel_empty = torch.accelerator.empty_cache

            with remote.enable(router=self.addr, device="cpu") as sess:
                self.assertIs(remote.active_session(), sess)
                self.assertTrue(torch.cuda.is_available())
                self.assertTrue(torch.cuda.is_bf16_supported())
                self.assertFalse(torch.cuda.is_current_stream_capturing())
                self.assertEqual(torch.cuda.device_count(), 1)
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertEqual(torch.accelerator.current_device_index(), 0)
                torch.accelerator.set_device_index(0)
                stream = torch.accelerator.current_stream()
                self.assertFalse(stream.is_capturing())
                stream.synchronize()
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

                # Pinned-memory host factories and Tensor.pin_memory() degrade cleanly without a local GPU.
                for pinned_t in (
                    torch.zeros((2, 3), dtype=torch.bool, pin_memory=True),
                    torch.empty((2,), pin_memory=True),
                    torch.ones((2,), pin_memory=True),
                    torch.full((2,), 3.0, pin_memory=True),
                    torch.tensor([1, 2], pin_memory=True),
                ):
                    self.assertEqual(pinned_t.device.type, "cpu")
                    self.assertFalse(pinned_t.is_pinned())
                cpu_t = torch.tensor([1.0, 2.0])
                self.assertIs(cpu_t.pin_memory(), cpu_t)
                self.assertIs(cpu_t.pin_memory("cuda"), cpu_t)
                with self.assertRaises((RuntimeError, NotImplementedError)):
                    torch.empty((2,), device="meta").pin_memory()

                # Shimmed torch.Event and torch.cuda.Event handle CUDA/default devices and delegate CPU devices.
                ev_default = torch.Event()
                ev_start = torch.Event(device="cuda", enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True, blocking=True)
                ev_cpu = torch.Event(device="cpu")
                self.assertEqual(ev_default.device, torch.device("cuda", 0))
                self.assertEqual(ev_start.device, torch.device("cuda", 0))
                cuda_event_cls: type = torch.cuda.Event
                torch_event_cls: type = torch.Event
                self.assertTrue(issubclass(torch_event_cls, torch_event_cls))
                self.assertTrue(issubclass(cuda_event_cls, torch_event_cls))
                for ev in (ev_default, ev_start, ev_end, ev_cpu):
                    self.assertIsInstance(ev, torch.Event)
                for ev in (ev_default, ev_start, ev_end):
                    self.assertIsInstance(ev, torch.cuda.Event)
                self.assertIsInstance(ev_cpu, orig_torch_event)
                with self.assertRaises(RuntimeError):
                    ev_start.elapsed_time(ev_end)
                ev_default.record()
                ev_start.record()
                ev_end.record()
                ev_end.wait()
                self.assertTrue(ev_end.query())
                ev_end.synchronize()
                self.assertGreaterEqual(ev_start.elapsed_time(ev_end), 0.0)
                with self.assertRaises(RuntimeError):
                    ev_default.elapsed_time(ev_end)
                with self.assertRaises(TypeError):
                    ev_start.elapsed_time(ev_cpu)
                with self.assertRaises(ValueError):
                    torch.Event(device="cuda:1")

                # Scalar slice and index assignment on RemoteTensor matches local PyTorch.
                mask_ref = torch.ones((2, 4), dtype=torch.bool)
                mask_rem = mask_ref.to("cuda")
                mask_ref[..., -1:], mask_rem[..., -1:] = 0, 0
                self.assertTrue(torch.equal(mask_rem.cpu(), mask_ref))
                flags_ref = torch.zeros((3,), dtype=torch.bool)
                flags_rem = flags_ref.to("cuda")
                flags_ref[0], flags_rem[0] = True, True
                self.assertTrue(torch.equal(flags_rem.cpu(), flags_ref))
                vals_ref = torch.zeros((2, 4), dtype=torch.float32)
                vals_rem = vals_ref.to("cuda")
                vals_ref[:, 1:3], vals_rem[:, 1:3] = 2.5, 2.5
                self.assertTrue(torch.equal(vals_rem.cpu(), vals_ref))

                # Simulate a CUDA-built PyTorch wheel with CUDA_VISIBLE_DEVICES="" where
                # torch.optim runs _accelerator_graph_capture_health_check().
                p = torch.nn.Parameter(torch.ones((2, 2), device="cuda"))
                opt = torch.optim.AdamW([p], lr=1e-3)
                with mock.patch.object(
                    torch.accelerator, "current_accelerator", return_value=torch.device("cuda")
                ):
                    getattr(opt, "_accelerator_graph_capture_health_check")()
                self.assertIn("vXPU Remote", torch.cuda.get_device_name(0))
                props: Any = getattr(torch.cuda, "get_device_properties")(0)
                self.assertEqual(props.major, 0)
                self.assertEqual(props.minor, 0)
                self.assertEqual(props.total_memory, 0)
                self.assertEqual(props.free_memory, 0)
                self.assertEqual(props.multi_processor_count, 0)
                self.assertEqual(props.memory_clock_rate, 0)
                self.assertEqual(props.memory_bus_width, 0)
                self.assertEqual(props.clock_rate, 0)
                self.assertEqual(props.L2_cache_size, 0)
                self.assertFalse(props.is_integrated)
                self.assertEqual(props.warp_size, 0)
                self.assertTrue(torch.cuda.is_bf16_supported(including_emulation=False))
                self.assertEqual(torch.cuda.get_device_capability(0), (0, 0))
                self.assertIs(torch.cuda.mem_get_info, orig_mem)
                torch.cuda.set_device(0)
                torch.cuda.synchronize()
                _manual_seed(42)
                torch.cuda.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                self.assertEqual(torch.cuda.initial_seed(), 42)
                rng_state = torch.cuda.get_rng_state()
                torch.cuda.seed()
                torch.cuda.set_rng_state(rng_state)
                all_states = torch.cuda.get_rng_state_all()
                torch.cuda.set_rng_state_all(all_states)
                torch.cuda.seed_all()
                tmp = torch.zeros((2, 2), device="cuda")
                sess.flush_ops()
                del tmp
                gc.collect()
                torch.cuda.empty_cache()
                self.assertGreaterEqual(self.servicer.counts["FreeTensors"], 1)
                with torch.cuda.device(0):
                    pass
                with self.assertRaises(ValueError):
                    torch.cuda.set_device(1)
                with self.assertRaises(ValueError):
                    with torch.cuda.device(1):
                        pass

            self.assertIsNone(remote.active_session())
            self.assertIs(torch.cuda.is_available, orig_avail)
            self.assertIs(torch.cuda.device_count, orig_count)
            self.assertIs(getattr(torch.cuda, "_lazy_init"), orig_lazy)
            self.assertIs(torch.cuda.is_bf16_supported, orig_bf16)
            self.assertIs(torch.cuda.get_device_capability, orig_cap)
            self.assertIs(torch.cuda.mem_get_info, orig_mem)
            self.assertIs(torch.cuda.is_current_stream_capturing, orig_capturing)
            self.assertIs(torch.cuda.Event, orig_cuda_event)
            self.assertIs(torch.Event, orig_torch_event)
            self.assertIs(torch.cuda.manual_seed, orig_seed)
            self.assertIs(torch.cuda.random.manual_seed, orig_rand_seed)
            self.assertIs(torch.accelerator.current_device_index, orig_accel_idx)
            self.assertIs(torch.accelerator.set_device_index, orig_accel_set)
            self.assertIs(torch.accelerator.current_stream, orig_accel_stream)
            self.assertIs(torch.accelerator.synchronize, orig_accel_sync)
            self.assertIs(torch.accelerator.empty_cache, orig_accel_empty)
        self.assertEqual(self.servicer.counts["CloseSession"], 1)
        remote.disable()

    def test_remote_event_sync_skips_completed_work(self) -> None:
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with remote.enable(router=self.addr, device="cpu") as sess:
                # Unrecorded and idle non-timing events do not trigger Sync or FreeTensors.
                ev = torch.Event()
                ev.synchronize()
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 0)
                self.assertEqual(self.servicer.counts["FreeTensors"], 0)

                # Queued eager work requires Sync once, then repeated synchronize() skips it.
                x = torch.ones((2, 2), device="cuda")
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 1)
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 1)

                # Flushed eager work (RunOps) without GetTensor/Sync still requires Sync.
                y = x + 1.0
                sess.flush_ops()
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 2)

                # Direct RunOp work (VXPU_SYNC_OPS=1) still requires Sync.
                with mock.patch.dict(os.environ, {"VXPU_SYNC_OPS": "1"}):
                    y = y + 1.0
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 3)

                # Non-blocking mark_step (Sync(wait=False)) does not satisfy event synchronization.
                y = y + 1.0
                ev.record()
                sess.mark_step()
                self.assertEqual(self.servicer.counts["Sync"], 4)
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 5)
                self.assertEqual(self.servicer.sync_waits[-2:], [False, True])

                # Blocking Sync(wait=True) satisfies an earlier non-timing event even if newer work follows.
                y = y + 1.0
                ev.record()
                sess.sync(wait=True)
                self.assertEqual(self.servicer.counts["Sync"], 6)
                y = y + 1.0
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 6)
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 7)

                # GetTensor completes all work up through the readback. Earlier events skip Sync even
                # when more work is queued later.
                y = y + 1.0
                ev.record()
                _ = y.cpu()
                y = y + 1.0
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 7)

                # CallFunction work without an intervening GetTensor still requires Sync.
                @remote.capture(name="inc_flag", session=sess)
                def _step(t: torch.Tensor) -> torch.Tensor:
                    return (t + 1.0).sum() > 0

                _ = _step(x)
                _ = _step(x)
                self.assertGreaterEqual(self.servicer.counts["CallFunction"], 1)
                ev.record()
                ev.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], 8)

                # Simulate the 2-slot DeferredStopCheck loop from transformers. Reading the stop flag
                # via copy_ synchronizes the worker, so synchronizing the previous event skips both
                # Sync and standalone FreeTensors RPCs across steps.
                sync_before = self.servicer.counts["Sync"]
                frees_before = self.servicer.counts["FreeTensors"]
                slots = [torch.zeros((), dtype=torch.bool), torch.zeros((), dtype=torch.bool)]
                events = [torch.Event(), torch.Event()]
                for step_idx in range(6):
                    dev_flag = _step(x)
                    tmp = torch.ones((2, 2), device="cuda")
                    del tmp
                    gc.collect()
                    slots[step_idx % 2].copy_(dev_flag, non_blocking=True)
                    events[step_idx % 2].record()
                    events[(step_idx + 1) % 2].synchronize()
                    self.assertTrue(bool(slots[step_idx % 2].item()))
                self.assertEqual(self.servicer.counts["Sync"], sync_before)
                self.assertEqual(self.servicer.counts["FreeTensors"], frees_before)

                # Timing events still synchronize at record() so elapsed_time() reflects device execution.
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                sync_before = self.servicer.counts["Sync"]
                ev_start.record()
                _ = _step(x)
                ev_end.record()
                self.assertEqual(self.servicer.counts["Sync"], sync_before + 2)
                ev_end.synchronize()
                self.assertEqual(self.servicer.counts["Sync"], sync_before + 2)
                self.assertGreaterEqual(ev_start.elapsed_time(ev_end), 0.0)

    def test_cuda_shim_reports_remote_device_properties(self) -> None:
        l4_total = 24 * 1024**3
        l4_free = 18 * 1024**3
        l4_l2 = 48 * 1024**2
        t4_total = 16 * 1024**3
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            orig_cap = torch.cuda.get_device_capability
            orig_name = torch.cuda.get_device_name
            orig_props = getattr(torch.cuda, "get_device_properties")
            orig_bf16 = torch.cuda.is_bf16_supported
            orig_mem = torch.cuda.mem_get_info

            self.servicer.reported_device_props = remote.RemoteDeviceProperties(
                name="NVIDIA L4",
                major=8,
                minor=9,
                total_memory=l4_total,
                free_memory=l4_free,
                multi_processor_count=58,
                memory_clock_rate=6251000,
                memory_bus_width=192,
                clock_rate=2040000,
                L2_cache_size=l4_l2,
                is_integrated=False,
                warp_size=32,
            )
            with remote.enable(router=self.addr, device="cpu") as sess:
                self.assertEqual(sess.remote_device_properties.name, "NVIDIA L4")
                self.assertEqual(torch.cuda.get_device_name(), "NVIDIA L4")
                self.assertEqual(torch.cuda.get_device_name(0), "NVIDIA L4")
                self.assertEqual(torch.cuda.get_device_capability(), (8, 9))
                self.assertEqual(torch.cuda.get_device_capability(0), (8, 9))
                props: Any = getattr(torch.cuda, "get_device_properties")(0)
                self.assertEqual(props.name, "NVIDIA L4")
                self.assertEqual(props.major, 8)
                self.assertEqual(props.minor, 9)
                self.assertEqual(props.total_memory, l4_total)
                self.assertEqual(props.free_memory, l4_free)
                self.assertEqual(props.multi_processor_count, 58)
                self.assertEqual(props.memory_clock_rate, 6251000)
                self.assertEqual(props.memory_bus_width, 192)
                self.assertEqual(props.clock_rate, 2040000)
                self.assertEqual(props.L2_cache_size, l4_l2)
                self.assertFalse(props.is_integrated)
                self.assertEqual(props.warp_size, 32)
                self.assertTrue(torch.cuda.is_bf16_supported())
                self.assertTrue(torch.cuda.is_bf16_supported(including_emulation=False))
                self.assertEqual(torch.cuda.mem_get_info(), (l4_free, l4_total))
                self.assertEqual(torch.cuda.mem_get_info(0), (l4_free, l4_total))
                with self.assertRaises(ValueError):
                    torch.cuda.get_device_capability(1)
                with self.assertRaises(ValueError):
                    torch.cuda.mem_get_info(1)

            # Pre-Ampere GPU with free_memory unset (0) falls back to (total, total).
            self.servicer.reported_device_props = remote.RemoteDeviceProperties(
                name="Tesla T4",
                major=7,
                minor=5,
                total_memory=t4_total,
                free_memory=0,
                multi_processor_count=40,
                warp_size=32,
            )
            with remote.enable(router=self.addr, device="cpu"):
                self.assertEqual(torch.cuda.get_device_name(), "Tesla T4")
                self.assertEqual(torch.cuda.get_device_capability(), (7, 5))
                self.assertFalse(torch.cuda.is_bf16_supported())
                self.assertFalse(torch.cuda.is_bf16_supported(including_emulation=False))
                self.assertEqual(torch.cuda.mem_get_info(), (t4_total, t4_total))

            self.assertIs(torch.cuda.get_device_capability, orig_cap)
            self.assertIs(torch.cuda.get_device_name, orig_name)
            self.assertIs(getattr(torch.cuda, "get_device_properties"), orig_props)
            self.assertIs(torch.cuda.is_bf16_supported, orig_bf16)
            self.assertIs(torch.cuda.mem_get_info, orig_mem)

    def test_factory_ops_compute_no_roundtrip_and_materialization(self) -> None:
        with remote.enable(router=self.addr, device="cpu"):
            z = torch.zeros((2, 3), device="cuda")
            o = torch.ones((2, 3), device="cuda")
            a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device="cuda")
            self.assertIsInstance(z, remote.RemoteTensor)
            self.assertTrue(z.is_cuda)
            self.assertFalse(z.is_meta)
            self.assertEqual(z.device, torch.device("cuda", 0))

            # Consecutive compute ops stay remote with zero GetTensor calls.
            y = (a + o) * 2.0 + z
            y.add_(1.0)
            bf = y.bfloat16().float()
            self.assertEqual(self.servicer.counts["GetTensor"], 0)
            self.assertIn("RemoteTensor(", repr(bf))

            # Scalar .item() runs remotely via aten._local_scalar_dense without GetTensor.
            self.assertAlmostEqual(bf[0, 0].item(), 5.0, places=5)
            self.assertEqual(self.servicer.counts["GetTensor"], 0)

            # Explicit materialization calls download cleanly.
            expected = torch.tensor([[5.0, 7.0, 9.0], [11.0, 13.0, 15.0]])
            self.assertTrue(torch.equal(bf.cpu(), expected))
            self.assertEqual(_to_list(bf), _to_list(expected))
            self.assertEqual(bf.numpy().shape, (2, 3))
            self.assertEqual(self.servicer.counts["GetTensor"], 3)

            # Cross-device copy_ works in both directions.
            cpu_buf = torch.empty((2, 3), dtype=torch.float32)
            cpu_buf.copy_(bf)
            self.assertTrue(torch.equal(cpu_buf, expected))
            bf.copy_(torch.zeros((2, 3)))
            self.assertEqual(bf.sum().item(), 0.0)

    def test_gc_batches_and_piggybacks_free_tensors(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            live = torch.ones((4, 4), device="cuda")
            for _ in range(10):
                tmp = live + 1.0
                del tmp
            gc.collect()
            _ = live * 2.0
            sess.flush_ops()
            self.assertGreater(self.servicer.piggybacked_frees, 0)

            more = [torch.zeros((2, 2), device="cuda") for _ in range(5)]
            sess.flush_ops()
            del more
            gc.collect()
            self.assertGreaterEqual(sess.flush_frees(), 5)
            self.assertGreaterEqual(self.servicer.counts["FreeTensors"], 1)

            self.assertEqual(live.sum().item(), 16.0)
            stale = live

        with self.assertRaises(RuntimeError):
            _ = stale + 1.0
        del sess

    def test_failed_rpc_requeues_frees_and_no_rpc_in_finalizer(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            live = torch.ones((2, 2), device="cuda")
            temps = [live + float(i) for i in range(65)]
            sess.flush_ops()
            del temps
            gc.collect()
            # Finalizers only append to the lock-free deque without issuing RPCs.
            self.assertEqual(self.servicer.counts["FreeTensors"], 0)

            # A failed RunOp (rejected before worker frees run) re-queues handles.
            with self.assertRaises(grpc.RpcError):
                sess.run_op("aten.nonexistent_op.default", (), {})

            # A failed FreeTensors RPC also re-queues handles for the next flush.
            self.servicer.fail_next_free = True
            with self.assertRaises(grpc.RpcError):
                sess.flush_frees()

            # put_tensor flushes automatically once >= _FREE_BATCH_LIMIT are queued.
            _ = torch.tensor([1.0]).to("cuda")
            self.assertGreaterEqual(self.servicer.counts["FreeTensors"], 2)
            self.assertEqual(sess.flush_frees(), 0)

    def test_unreachable_router_fails_fast(self) -> None:
        import socket
        import time

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()

        start = time.monotonic()
        with self.assertRaises(grpc.RpcError):
            remote.enable(router=f"127.0.0.1:{closed_port}", device="cpu", timeout=30.0)
        self.assertLess(time.monotonic() - start, 5.0)

    def test_cpu_factory_like_cuda_index_and_as_tensor_edge_cases(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            r = torch.ones((2, 3), device="cuda")
            assert isinstance(r, remote.RemoteTensor)
            self.assertEqual(self.servicer.counts["GetTensor"], 0)
            puts_before = self.servicer.counts["PutTensor"]

            # Explicit device="cpu" factory-like ops stay on local CPU.
            for cpu_t in (
                torch.zeros_like(r, device="cpu"),
                torch.empty_like(r, device="cpu"),
                torch.ones_like(r, device="cpu"),
                r.new_zeros((2, 2), device="cpu"),
            ):
                self.assertNotIsInstance(cpu_t, remote.RemoteTensor)
                self.assertEqual(cpu_t.device.type, "cpu")
            self.assertEqual(self.servicer.counts["GetTensor"], 0)

            # torch.as_tensor(remote, device="cuda") keeps the tensor remote without round-tripping.
            same = torch.as_tensor(r, device="cuda")
            self.assertIs(same, r)
            cloned = torch.tensor(r, device="cuda")
            self.assertIsInstance(cloned, remote.RemoteTensor)
            assert isinstance(cloned, remote.RemoteTensor)
            self.assertNotEqual(cloned.handle, r.handle)
            self.assertEqual(self.servicer.counts["GetTensor"], 0)
            self.assertEqual(self.servicer.counts["PutTensor"], puts_before)

            # Non-zero CUDA device indices are rejected consistently across dispatch entry points.
            for bad_call in (
                lambda: torch.zeros((2,), device="cuda:1"),
                lambda: torch.tensor([1.0], device="cuda:1"),
                lambda: torch.ones((2,)).to("cuda:1"),
                lambda: torch.ones((2,)).cuda(1),
                lambda: torch.zeros_like(r, device="cuda:1"),
            ):
                with self.assertRaises(ValueError):
                    bad_call()

            stale = r
            del sess

        # Materializing a tensor from a closed session raises rather than hitting a new session.
        with remote.enable(router=self.addr, device="cpu"):
            with self.assertRaises(RuntimeError):
                _ = stale.cpu()
            with self.assertRaises(RuntimeError):
                _ = stale.to("cpu")
            with self.assertRaises(RuntimeError):
                _ = stale.numpy()
            with self.assertRaises(RuntimeError):
                _ = _to_list(stale)

    def test_router_discovery_env_and_port_forward(self) -> None:
        # Legacy VXPU_ROUTER still works when VXPU_SERVER is unset.
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "", "VXPU_ROUTER": self.addr}):
            with mock.patch.object(client, "PortForward") as pf_cls:
                with remote.enable(device="cpu") as sess:
                    self.assertEqual(sess.router_address, self.addr)
                pf_cls.assert_not_called()

        # VXPU_SERVER direct forms (host:port and grpc://host:port) override VXPU_ROUTER
        # and dial directly without invoking kubectl.
        for env_val in (self.addr, f"grpc://{self.addr}"):
            with mock.patch.dict(os.environ, {"VXPU_SERVER": env_val, "VXPU_ROUTER": "127.0.0.1:1"}):
                with mock.patch.object(client, "PortForward") as pf_cls:
                    with remote.enable(device="cpu") as sess:
                        self.assertEqual(sess.router_address, self.addr)
                    pf_cls.assert_not_called()

        # Explicit router= takes precedence over an invalid VXPU_SERVER.
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "http://invalid"}):
            with mock.patch.object(client, "PortForward") as pf_cls:
                with remote.enable(router=f"grpc://{self.addr}", device="cpu") as sess:
                    self.assertEqual(sess.router_address, self.addr)
                pf_cls.assert_not_called()

        # VXPU_SERVER=k8s://... starts and stops PortForward with context, namespace, target, and port.
        fake_pf = mock.MagicMock(spec=client.PortForward)
        fake_pf.start.return_value = self.addr
        with mock.patch.dict(
            os.environ,
            {"VXPU_SERVER": "k8s://ml/svc/my-router:50052?context=prod", "VXPU_ROUTER": ""},
        ):
            with mock.patch.object(client, "PortForward", return_value=fake_pf) as pf_cls:
                with remote.enable(device="cpu") as sess:
                    self.assertEqual(sess.router_address, self.addr)
                    self.assertAlmostEqual(torch.ones((2,), device="cuda").sum().item(), 2.0)
                pf_cls.assert_called_once_with(
                    "svc/my-router",
                    remote_port=50052,
                    namespace="ml",
                    context="prod",
                )
                fake_pf.start.assert_called_once()
                fake_pf.stop.assert_called_once()

        # VXPU_SERVER=k8s:// falls back from Service to Pod when the Service is not found.
        missing_svc_pf = mock.MagicMock(spec=client.PortForward)
        missing_svc_pf.start.side_effect = RuntimeError(
            'Error from server (NotFound): services "vxpu-router" not found'
        )
        pod_pf = mock.MagicMock(spec=client.PortForward)
        pod_pf.start.return_value = self.addr
        with mock.patch.dict(
            os.environ,
            {"KUBERNETES_SERVICE_HOST": "", "VXPU_SERVER": "k8s://", "VXPU_ROUTER": ""},
        ):
            with mock.patch.object(
                client, "PortForward", side_effect=[missing_svc_pf, pod_pf]
            ) as pf_cls:
                with remote.enable(device="cpu") as sess:
                    self.assertEqual(sess.router_address, self.addr)
                self.assertEqual(
                    pf_cls.call_args_list,
                    [
                        mock.call("svc/vxpu-router", remote_port=50051, namespace=None, context=None),
                        mock.call("pod/vxpu-router", remote_port=50051, namespace=None, context=None),
                    ],
                )
                missing_svc_pf.stop.assert_called_once()
                pod_pf.stop.assert_called_once()

        # Malformed VXPU_SERVER raises ValueError.
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "http://bad"}):
            with self.assertRaises(ValueError):
                remote.enable(device="cpu")

        # Default PortForward fallback when neither router, VXPU_SERVER, nor VXPU_ROUTER is set.
        fallback_pf = mock.MagicMock(spec=client.PortForward)
        fallback_pf.start.return_value = self.addr
        with mock.patch.dict(
            os.environ,
            {"KUBERNETES_SERVICE_HOST": "", "VXPU_SERVER": "", "VXPU_ROUTER": ""},
        ):
            with mock.patch.object(client, "PortForward", return_value=fallback_pf) as pf_cls:
                with remote.enable(device="cpu", target="pod/vxpu-router", namespace="demo") as sess:
                    self.assertEqual(sess.router_address, self.addr)
                pf_cls.assert_called_once_with("pod/vxpu-router", namespace="demo")
                fallback_pf.start.assert_called_once()
                fallback_pf.stop.assert_called_once()

    def test_module_and_quantization_parity(self) -> None:
        gen = torch.Generator().manual_seed(0)
        ref_fc0 = torch.nn.Linear(16, 32)
        ref_mlp = torch.nn.Sequential(ref_fc0, torch.nn.SiLU(), torch.nn.Linear(32, 8)).eval()
        rem_fc0 = torch.nn.Linear(16, 32)
        rem_mlp = torch.nn.Sequential(rem_fc0, torch.nn.SiLU(), torch.nn.Linear(32, 8)).eval()
        rem_mlp.load_state_dict(ref_mlp.state_dict())
        x = torch.randn((2, 16), generator=gen, dtype=torch.float32)

        with torch.no_grad():
            ref_out: torch.Tensor = ref_mlp(x)
            ref_q8, ref_s8 = _quantize_int8_per_channel(ref_fc0.weight.detach())
            ref_q4, ref_s4 = _quantize_int4_packed(ref_fc0.weight.detach())

        with remote.enable(router=self.addr, device="cpu"):
            rem_mlp.to("cuda")
            self.assertTrue(all(isinstance(p, remote.RemoteTensor) for p in rem_mlp.parameters()))
            with torch.no_grad():
                rem_out: torch.Tensor = rem_mlp(x.to("cuda"))
                rem_q8, rem_s8 = _quantize_int8_per_channel(rem_fc0.weight.detach())
                rem_q4, rem_s4 = _quantize_int4_packed(rem_fc0.weight.detach())

            self.assertIsInstance(rem_out, remote.RemoteTensor)
            self.assertEqual(self.servicer.counts["GetTensor"], 0)
            torch.testing.assert_close(rem_out.cpu(), ref_out, atol=1e-5, rtol=1e-5)
            self.assertTrue(torch.equal(rem_q8.cpu(), ref_q8))
            torch.testing.assert_close(rem_s8.cpu(), ref_s8, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(rem_q4.cpu(), ref_q4))
            torch.testing.assert_close(rem_s4.cpu(), ref_s4, atol=1e-6, rtol=1e-6)

            rem_mlp.cpu()
            self.assertTrue(all(not isinstance(p, remote.RemoteTensor) for p in rem_mlp.parameters()))

    def test_huggingface_qwen2_forward_parity(self) -> None:
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("requires transformers")

        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        ref_model: Any = Qwen2ForCausalLM(cfg).eval()
        rem_model: Any = Qwen2ForCausalLM(cfg).eval()
        rem_model.load_state_dict(ref_model.state_dict())
        ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)

        with torch.no_grad():
            ref_logits: torch.Tensor = ref_model(ids).logits

        with remote.enable(router=self.addr, device="cpu"):
            rem_model.to("cuda")
            with torch.no_grad():
                rem_logits: torch.Tensor = rem_model(ids.to("cuda")).logits
            self.assertIsInstance(rem_logits, remote.RemoteTensor)
            torch.testing.assert_close(rem_logits.cpu(), ref_logits, atol=1e-5, rtol=1e-5)

    def test_huggingface_torchao_quantize_and_save(self) -> None:
        try:
            from torchao.quantization import Int8Tensor, Int8WeightOnlyConfig  # pyright: ignore[reportMissingTypeStubs]
            from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM, TorchAoConfig
        except ImportError:
            self.skipTest("requires transformers and torchao")

        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        base: Any = Qwen2ForCausalLM(cfg)
        base = base.to(torch.bfloat16).eval()
        auto_cls: Any = AutoModelForCausalLM
        ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
        prev_hub_kernels = os.environ.get("USE_HUB_KERNELS")
        prev_async_load = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")

        with tempfile.TemporaryDirectory() as tmpdir:
            src_dir = os.path.join(tmpdir, "src")
            out_dir = os.path.join(tmpdir, "quantized")
            base.save_pretrained(src_dir)

            qcfg: Any = TorchAoConfig(Int8WeightOnlyConfig())
            ref_model: Any = auto_cls.from_pretrained(
                src_dir, dtype=torch.bfloat16, quantization_config=qcfg, device_map="cpu"
            ).eval()
            with torch.no_grad():
                ref_logits: torch.Tensor = ref_model(ids).logits
                ref_gen: torch.Tensor = ref_model.generate(ids, max_new_tokens=6, do_sample=False)

            with remote.enable(router=self.addr, device="cpu"):
                self.assertEqual(os.environ.get("USE_HUB_KERNELS"), "0")
                self.assertEqual(os.environ.get("HF_DEACTIVATE_ASYNC_LOAD"), "1")
                self.assertIsInstance(torch.cuda.device(0), torch.cuda.device)
                from_meta = torch.empty_like(torch.empty((2, 3), dtype=torch.float32, device="meta"), device="cuda")
                self.assertIsInstance(from_meta, remote.RemoteTensor)

                plain_model: Any = auto_cls.from_pretrained(
                    src_dir, dtype=torch.bfloat16, device_map="cuda"
                ).eval()
                self.assertIsInstance(plain_model.model.layers[0].self_attn.q_proj.weight, remote.RemoteTensor)
                del plain_model

                rem_model: Any = auto_cls.from_pretrained(
                    src_dir, dtype=torch.bfloat16, quantization_config=qcfg, device_map="cuda"
                ).eval()
                q_weight: Any = rem_model.model.layers[0].self_attn.q_proj.weight
                self.assertIsInstance(q_weight, Int8Tensor)
                self.assertIsInstance(q_weight.qdata, remote.RemoteTensor)
                self.assertIsInstance(q_weight.scale, remote.RemoteTensor)
                with torch.no_grad():
                    rem_logits: torch.Tensor = rem_model(ids.to("cuda")).logits.cpu()
                    rem_gen: torch.Tensor = rem_model.generate(
                        ids.to("cuda"), max_new_tokens=6, do_sample=False
                    ).cpu()
                torch.testing.assert_close(rem_logits, ref_logits, atol=1e-4, rtol=1e-4)
                self.assertTrue(torch.equal(rem_gen, ref_gen))

                rem_model.cpu()
                rem_model.save_pretrained(out_dir)

            self.assertEqual(os.environ.get("USE_HUB_KERNELS"), prev_hub_kernels)
            self.assertEqual(os.environ.get("HF_DEACTIVATE_ASYNC_LOAD"), prev_async_load)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.safetensors")))
            reloaded: Any = auto_cls.from_pretrained(
                out_dir, dtype=torch.bfloat16, device_map="cpu"
            ).eval()
            with torch.no_grad():
                rel_gen: torch.Tensor = reloaded.generate(ids, max_new_tokens=6, do_sample=False)
            self.assertTrue(torch.equal(rel_gen, ref_gen))

    def _live_handle_count(self, session_id: str) -> int:
        sessions: dict[str, Any] = getattr(self.servicer, "_sessions")
        return len(sessions[session_id].tensor_handles())

    def test_autograd_transfers_strides_and_adamw_variants(self) -> None:
        _manual_seed(0)
        base_model = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4)
        )
        x = torch.randn((4, 8), dtype=torch.float32)
        target = torch.tensor([0, 2, 1, 3], dtype=torch.long)

        ref_model = copy.deepcopy(base_model)
        ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        for _ in range(3):
            ref_opt.zero_grad(set_to_none=True)
            ref_loss = torch.nn.functional.cross_entropy(ref_model(x), target)
            _backward(ref_loss)
            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), max_norm=1.0)
            _step(ref_opt)

        with remote.enable(router=self.addr, device="cpu") as sess:
            # Cross-device .to / .cpu and same-device dtype casts preserve autograd.
            x_cpu = torch.randn((2, 4), requires_grad=True)
            x_rem = x_cpu.to("cuda")
            self.assertIsInstance(x_rem, remote.RemoteTensor)
            self.assertTrue(x_rem.requires_grad)
            x_back = x_rem.to(torch.bfloat16).to(torch.float32).cpu()
            self.assertNotIsInstance(x_back, remote.RemoteTensor)
            _backward((x_back * 2.0).sum())
            assert x_cpu.grad is not None
            torch.testing.assert_close(x_cpu.grad, torch.full_like(x_cpu, 2.0))

            # torch.tensor(..., device="cuda", requires_grad=True) stays a differentiable leaf.
            leaf = torch.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
            self.assertIsInstance(leaf, remote.RemoteTensor)
            self.assertTrue(leaf.requires_grad and leaf.is_leaf)
            _backward((leaf * leaf).sum())
            assert leaf.grad is not None
            torch.testing.assert_close(leaf.grad.cpu(), torch.tensor([2.0, 4.0, 6.0]))

            # torch.as_tensor(cpu_tensor, device="cuda") preserves the autograd edge back to cpu_tensor.
            as_src = torch.randn((2, 4), requires_grad=True)
            as_rem = torch.as_tensor(as_src, device="cuda")
            self.assertIsInstance(as_rem, remote.RemoteTensor)
            self.assertTrue(as_rem.requires_grad)
            _backward((as_rem * 3.0).sum())
            assert as_src.grad is not None
            torch.testing.assert_close(as_src.grad, torch.full_like(as_src, 3.0))

            # Worker strides propagate so transpose().contiguous().view() and detach() behave like PyTorch.
            t4d = torch.randn((2, 4, 6, 8), device="cuda")
            transposed = t4d.transpose(1, 2)
            self.assertFalse(transposed.is_contiguous())
            self.assertEqual(transposed.detach().stride(), transposed.stride())
            viewed = transposed.contiguous().view(2, 6, 32)
            self.assertEqual(tuple(viewed.shape), (2, 6, 32))
            self.assertTrue(viewed.is_contiguous())

            # Default, foreach, and fused AdamW all match local weights after multiple steps without handle leaks.
            variants: list[dict[str, Any]] = [{}, {"foreach": True}, {"foreach": False}, {"fused": True}]
            for opt_kw in variants:
                rem_model = copy.deepcopy(base_model).to("cuda")
                rem_opt = torch.optim.AdamW(rem_model.parameters(), lr=1e-2, **opt_kw)
                x_dev, target_dev = x.to("cuda"), target.to("cuda")
                live_counts: list[int] = []
                for _ in range(3):
                    rem_opt.zero_grad(set_to_none=True)
                    rem_loss = torch.nn.functional.cross_entropy(rem_model(x_dev), target_dev)
                    _backward(rem_loss)
                    torch.nn.utils.clip_grad_norm_(rem_model.parameters(), max_norm=1.0)
                    _step(rem_opt)
                    del rem_loss
                    gc.collect()
                    sess.flush_frees()
                    live_counts.append(self._live_handle_count(sess.session_id))
                self.assertEqual(live_counts[0], live_counts[-1], f"handle leak for AdamW({opt_kw}): {live_counts}")
                for (name, rem_p), (_, ref_p) in zip(rem_model.named_parameters(), ref_model.named_parameters()):
                    self.assertIsNotNone(rem_p.grad, f"missing grad for {name}")
                    assert rem_p.grad is not None and ref_p.grad is not None
                    torch.testing.assert_close(rem_p.grad.cpu(), ref_p.grad, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(rem_p.detach().cpu(), ref_p.detach(), atol=1e-5, rtol=1e-5)

    def test_attention_block_sdpa_and_autocast_training_parity(self) -> None:
        _manual_seed(7)
        base_model = _TinyAttentionBlock(vocab_size=16, dim=16, num_heads=4)
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
        targets = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.long)

        # Local fp32 reference run.
        ref_fp32 = copy.deepcopy(base_model)
        ref_opt = torch.optim.AdamW(ref_fp32.parameters(), lr=1e-2)
        for _ in range(3):
            ref_opt.zero_grad(set_to_none=True)
            logits = ref_fp32(ids)
            loss = torch.nn.functional.cross_entropy(logits.view(-1, 16), targets.view(-1))
            _backward(loss)
            torch.nn.utils.clip_grad_norm_(ref_fp32.parameters(), max_norm=1.0)
            _step(ref_opt)

        # Local bfloat16 autocast reference run (using math SDPA to match math decomposition).
        ref_amp = copy.deepcopy(base_model)
        ref_amp_opt = torch.optim.AdamW(ref_amp.parameters(), lr=1e-2)
        for _ in range(2):
            ref_amp_opt.zero_grad(set_to_none=True)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    logits_amp = ref_amp(ids)
                    loss_amp = torch.nn.functional.cross_entropy(logits_amp.view(-1, 16), targets.view(-1))
            _backward(loss_amp)
            torch.nn.utils.clip_grad_norm_(ref_amp.parameters(), max_norm=1.0)
            _step(ref_amp_opt)

        with remote.enable(router=self.addr, device="cpu") as sess:
            # 1. FP32 attention block 3-step parity and handle cleanup.
            rem_fp32 = copy.deepcopy(base_model).to("cuda")
            rem_opt = torch.optim.AdamW(rem_fp32.parameters(), lr=1e-2)
            ids_dev, targets_dev = ids.to("cuda"), targets.to("cuda")
            live_counts: list[int] = []
            for _ in range(3):
                rem_opt.zero_grad(set_to_none=True)
                rem_logits = rem_fp32(ids_dev)
                rem_loss = torch.nn.functional.cross_entropy(rem_logits.view(-1, 16), targets_dev.view(-1))
                _backward(rem_loss)
                torch.nn.utils.clip_grad_norm_(rem_fp32.parameters(), max_norm=1.0)
                _step(rem_opt)
                del rem_logits, rem_loss
                gc.collect()
                sess.flush_frees()
                live_counts.append(self._live_handle_count(sess.session_id))
            self.assertEqual(live_counts[0], live_counts[-1], f"handle leak across attention steps: {live_counts}")
            for (_, rem_p), (_, ref_p) in zip(rem_fp32.named_parameters(), ref_fp32.named_parameters()):
                assert rem_p.grad is not None and ref_p.grad is not None
                torch.testing.assert_close(rem_p.grad.cpu(), ref_p.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(rem_p.detach().cpu(), ref_p.detach(), atol=1e-5, rtol=1e-5)

            # 2. Explicit bool mask and GQA SDPA backward parity.
            q0 = torch.randn((2, 4, 6, 8), dtype=torch.float32)
            k0 = torch.randn((2, 2, 6, 8), dtype=torch.float32)
            v0 = torch.randn((2, 2, 6, 8), dtype=torch.float32)
            bmask0 = torch.ones((6, 6), dtype=torch.bool).tril()
            bmask0[0, :] = False
            q_loc, k_loc, v_loc = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            _backward(
                torch.nn.functional.scaled_dot_product_attention(q_loc, k_loc, v_loc, attn_mask=bmask0, enable_gqa=True).sum()
            )
            q_rem, k_rem, v_rem = q0.to("cuda").requires_grad_(True), k0.to("cuda").requires_grad_(True), v0.to("cuda").requires_grad_(True)
            _backward(
                torch.nn.functional.scaled_dot_product_attention(
                    q_rem, k_rem, v_rem, attn_mask=bmask0.to("cuda"), enable_gqa=True
                ).sum()
            )
            assert q_rem.grad is not None and k_rem.grad is not None and v_rem.grad is not None
            assert q_loc.grad is not None and k_loc.grad is not None and v_loc.grad is not None
            torch.testing.assert_close(q_rem.grad.cpu(), q_loc.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(k_rem.grad.cpu(), k_loc.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v_rem.grad.cpu(), v_loc.grad, atol=1e-5, rtol=1e-5)

            # 3. torch.amp.autocast("cuda", dtype=torch.bfloat16) forward + backward + AdamW parity.
            rem_amp = copy.deepcopy(base_model).to("cuda")
            rem_amp_opt = torch.optim.AdamW(rem_amp.parameters(), lr=1e-2)
            for _ in range(2):
                rem_amp_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    rem_logits_amp = rem_amp(ids_dev)
                    self.assertEqual(rem_logits_amp.dtype, torch.bfloat16)
                    rem_loss_amp = torch.nn.functional.cross_entropy(rem_logits_amp.view(-1, 16), targets_dev.view(-1))
                    self.assertEqual(rem_loss_amp.dtype, torch.float32)
                _backward(rem_loss_amp)
                for p in rem_amp.parameters():
                    assert p.grad is not None
                    self.assertEqual(p.grad.dtype, torch.float32)
                torch.nn.utils.clip_grad_norm_(rem_amp.parameters(), max_norm=1.0)
                _step(rem_amp_opt)
            for (_, rem_p), (_, ref_p) in zip(rem_amp.named_parameters(), ref_amp.named_parameters()):
                torch.testing.assert_close(rem_p.detach().cpu(), ref_p.detach(), atol=1e-2, rtol=5e-2)

            # 4. Nested autocast(enabled=False), @ operator, out= updates, positional dtype, and bfloat16 training.
            lin_x = torch.randn((2, 4), device="cuda")
            lin_w = torch.randn((4, 4), device="cuda")
            out_fp32 = torch.zeros((2, 4), device="cuda", dtype=torch.float32)
            bf16_vals = torch.ones((2, 4), device="cuda", dtype=torch.bfloat16)
            out_bf16 = torch.zeros((4,), device="cuda", dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                self.assertEqual(torch.nn.functional.linear(lin_x, lin_w).dtype, torch.bfloat16)
                mm_out = lin_x @ lin_w
                self.assertEqual(mm_out.dtype, torch.bfloat16)
                mixed_mm = mm_out @ lin_w
                self.assertEqual(mixed_mm.dtype, torch.bfloat16)
                torch.testing.assert_close(
                    mm_out.cpu(),
                    lin_x.cpu().to(torch.bfloat16) @ lin_w.cpu().to(torch.bfloat16),
                    atol=1e-2,
                    rtol=1e-2,
                )
                ret_mm = torch.matmul(lin_x, lin_w, out=out_fp32)
                self.assertIs(ret_mm, out_fp32)
                torch.testing.assert_close(out_fp32.cpu(), lin_x.cpu() @ lin_w.cpu(), atol=1e-5, rtol=1e-5)
                ret_sum = torch.sum(bf16_vals, dim=0, out=out_bf16)
                self.assertIs(ret_sum, out_bf16)
                torch.testing.assert_close(out_bf16.cpu(), torch.full((4,), 2.0, dtype=torch.bfloat16))
                self.assertEqual(bf16_vals.softmax(0).dtype, torch.float32)
                self.assertEqual(bf16_vals.softmax(0, torch.bfloat16).dtype, torch.bfloat16)
                with torch.amp.autocast("cuda", enabled=False):
                    self.assertEqual(torch.nn.functional.linear(lin_x, lin_w).dtype, torch.float32)
                self.assertEqual(torch.nn.functional.linear(lin_x, lin_w).dtype, torch.bfloat16)

            bf16_model = copy.deepcopy(base_model).to(device="cuda", dtype=torch.bfloat16)
            bf16_opt = torch.optim.AdamW(bf16_model.parameters(), lr=1e-2)
            bf16_opt.zero_grad(set_to_none=True)
            bf16_loss = torch.nn.functional.cross_entropy(bf16_model(ids_dev).view(-1, 16), targets_dev.view(-1))
            _backward(bf16_loss)
            _step(bf16_opt)

    def test_lora_frozen_base_and_trainable_adapter_parity(self) -> None:
        _manual_seed(11)
        base_model = torch.nn.Sequential(
            _LoRALinear(16, 16, rank=4, alpha=8.0),
            torch.nn.SiLU(),
            _LoRALinear(16, 6, rank=4, alpha=8.0),
        )
        x = torch.randn((4, 16), dtype=torch.float32)
        targets = torch.tensor([0, 2, 4, 1], dtype=torch.long)

        ref_model = copy.deepcopy(base_model)
        frozen_init = [p.detach().clone() for p in ref_model.parameters() if not p.requires_grad]
        ref_opt = torch.optim.AdamW([p for p in ref_model.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(4):
            ref_opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(ref_model(x), targets)
            _backward(loss)
            torch.nn.utils.clip_grad_norm_([p for p in ref_model.parameters() if p.requires_grad], max_norm=1.0)
            _step(ref_opt)

        with remote.enable(router=self.addr, device="cpu") as sess:
            rem_model = copy.deepcopy(base_model).to("cuda")
            trainable = [p for p in rem_model.parameters() if p.requires_grad]
            self.assertEqual(len(trainable), 4)
            rem_opt = torch.optim.AdamW(trainable, lr=1e-2)
            x_dev, targets_dev = x.to("cuda"), targets.to("cuda")
            live_counts: list[int] = []
            for _ in range(4):
                rem_opt.zero_grad(set_to_none=True)
                rem_loss = torch.nn.functional.cross_entropy(rem_model(x_dev), targets_dev)
                _backward(rem_loss)
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                _step(rem_opt)
                del rem_loss
                gc.collect()
                sess.flush_frees()
                live_counts.append(self._live_handle_count(sess.session_id))
            self.assertEqual(live_counts[0], live_counts[-1], f"handle leak in LoRA loop: {live_counts}")

            frozen_idx = 0
            for (_, rem_p), (_, ref_p) in zip(rem_model.named_parameters(), ref_model.named_parameters()):
                if not ref_p.requires_grad:
                    self.assertFalse(rem_p.requires_grad)
                    self.assertIsNone(rem_p.grad)
                    self.assertTrue(torch.equal(rem_p.detach().cpu(), frozen_init[frozen_idx]))
                    frozen_idx += 1
                else:
                    self.assertTrue(rem_p.requires_grad)
                    assert rem_p.grad is not None and ref_p.grad is not None
                    torch.testing.assert_close(rem_p.grad.cpu(), ref_p.grad, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(rem_p.detach().cpu(), ref_p.detach(), atol=1e-5, rtol=1e-5)

    def test_save_and_load_model_weights_zero_get_tensor(self) -> None:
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
                blobs[digest.removeprefix("sha256:")] = body
                self.send_response(201)
                self.send_header("Docker-Content-Digest", digest)
                self.end_headers()

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BlobUploadHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                blob_dir = os.path.join(tmpdir, "blobs")
                os.makedirs(blob_dir, exist_ok=True)
                servicer = _CountingServicer(
                    device="cpu",
                    blob_dir=blob_dir,
                    modelstore_url=f"http://127.0.0.1:{httpd.server_port}",
                )
                server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
                worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
                port = server.add_insecure_port("127.0.0.1:0")
                server.start()
                try:
                    with remote.enable(router=f"127.0.0.1:{port}", device="cpu"):
                        layer = torch.nn.Linear(4, 3)
                        layer.to("cuda")
                        opt = torch.optim.SGD(layer.parameters(), lr=0.1)
                        x = torch.ones((2, 4), device="cuda")
                        loss = layer(x).pow(2).mean()
                        _backward(loss)
                        _step(opt)

                        get_before = servicer.counts["GetTensor"]
                        saved = remote.save_model_weights(
                            "org/linear-ft:main",
                            layer.state_dict(),
                            files={"config.json": b'{"in_features":4,"out_features":3}'},
                        )
                        # Publishing weights must not pull tensor bytes back to the client.
                        self.assertEqual(servicer.counts["GetTensor"], get_before)
                        self.assertEqual(saved.tensor_count, 2)
                        self.assertTrue(saved.weights_digest.startswith("sha256:"))

                        st_sha = saved.weights_digest.removeprefix("sha256:")
                        self.assertEqual(saved.weights_bytes, len(blobs[st_sha]))
                        with open(os.path.join(blob_dir, st_sha), "wb") as f:
                            f.write(blobs[st_sha])
                        sources = worker_server.inspect_safetensors_blobs(
                            blob_dir,
                            [worker_pb2.WeightBlob(sha256=st_sha, filename="model.safetensors")],
                            [],
                        )
                        reloaded = {
                            src.tensor_name: worker_server.bytes_to_tensor(
                                blobs[st_sha][src.data_offset : src.data_offset + src.nbytes],
                                list(src.shape),
                                worker_server.dtype_to_name(src.dtype),
                                torch.device("cpu"),
                            )
                            for src in sources
                        }
                        self.assertTrue(torch.equal(reloaded["weight"], layer.weight.detach().cpu()))
                        self.assertTrue(torch.equal(reloaded["bias"], layer.bias.detach().cpu()))
                finally:
                    remote.disable()
                    server.stop(grace=1)
                    servicer.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_capture_eval_inplace_and_cleanup(self) -> None:
        _manual_seed(42)
        ref_mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4)).eval()
        rem_mlp = copy.deepcopy(ref_mlp).eval()

        with remote.enable(router=self.addr, device="cpu") as sess:
            rem_mlp.to("cuda")
            inputs = [torch.randn((3, 8)) for _ in range(4)]
            rem_inputs = [x.to("cuda") for x in inputs]

            @remote.capture(name="eval_mlp")
            def eval_step(x: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    return rem_mlp(x)

            with eval_step:
                outs = [eval_step(rem_inputs[0])]
                self.assertTrue(eval_step.captured)
                self.assertEqual(self.servicer.counts["DefineFunction"], 1)
                run_after_trace = self.servicer.counts["RunOp"]
                for x in rem_inputs[1:]:
                    outs.append(eval_step(x))
                self.assertEqual(self.servicer.counts["RunOp"], run_after_trace)
                self.assertEqual(self.servicer.counts["CallFunction"], 3)
                self.assertEqual(eval_step.replay_count, 3)
                self.assertEqual(self.servicer.counts["GetTensor"], 0)
                with torch.no_grad():
                    for got, x_cpu in zip(outs, inputs, strict=True):
                        torch.testing.assert_close(got.cpu(), ref_mlp(x_cpu), atol=1e-5, rtol=1e-5)
            self.assertEqual(self.servicer.counts["FreeFunctions"], 1)

            # In-place mutation on an explicit RemoteTensor input preserves identity and semantics.
            def mutate_step(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                a.add_(b)
                return a.mul_(2.0)

            captured_mut = sess.capture(mutate_step, name="mutate_step")

            buf_ref, inc_ref = torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[0.5, -1.0], [2.0, 0.25]])
            buf, inc = buf_ref.to("cuda"), inc_ref.to("cuda")
            for idx in range(3):
                run_before = self.servicer.counts["RunOp"]
                self.assertIs(captured_mut(buf, inc), buf)
                buf_ref.add_(inc_ref).mul_(2.0)
                if idx > 0:
                    self.assertEqual(self.servicer.counts["RunOp"], run_before)
            torch.testing.assert_close(buf.cpu(), buf_ref, atol=1e-6, rtol=1e-6)

            # GC queues function frees without issuing RPCs inside __del__, and RPC errors requeue them.
            frees_before = self.servicer.counts["FreeFunctions"]
            del captured_mut
            gc.collect()
            self.assertEqual(self.servicer.counts["FreeFunctions"], frees_before)
            self.servicer.fail_next_free_fn = True
            with self.assertRaises(grpc.RpcError):
                sess.define_function(name="noop", num_inputs=1, ops=[], output_slots=[0])
            self.assertEqual(self.servicer.counts["FreeFunctions"], frees_before + 1)
            sess.flush_frees()
            self.assertEqual(self.servicer.counts["FreeFunctions"], frees_before + 2)

    def test_capture_training_steps_and_external_optimizer_parity(self) -> None:
        _manual_seed(11)
        batches = [(torch.randn((4, 8)), torch.randint(0, 5, (4,))) for _ in range(5)]
        base = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.SiLU(), torch.nn.Linear(12, 5))

        def _assert_close_params(a: torch.nn.Module, b: torch.nn.Module) -> None:
            for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(pa.detach().cpu(), pb.detach().cpu(), atol=1e-5, rtol=1e-5)

        with remote.enable(router=self.addr, device="cpu") as sess:
            rem_batches = [(x.to("cuda"), y.to("cuda")) for x, y in batches]

            # 1. Full SGD step (warmup=0, clip_grad_norm_) and capturable AdamW + bf16 autocast (warmup=1).
            for use_adam, warmup in ((False, 0), (True, 1)):
                eager_m, cap_m = copy.deepcopy(base).to("cuda"), copy.deepcopy(base).to("cuda")

                def _make_opt(m: torch.nn.Module) -> torch.optim.Optimizer:
                    if use_adam:
                        return torch.optim.AdamW(m.parameters(), lr=1e-2, capturable=True)
                    return torch.optim.SGD(m.parameters(), lr=0.1)

                eager_opt, cap_opt = _make_opt(eager_m), _make_opt(cap_m)

                def _one_step(
                    m: torch.nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor
                ) -> torch.Tensor:
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_adam):
                        loss = torch.nn.functional.cross_entropy(m(x), y)
                    _backward(loss)
                    if not use_adam:
                        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
                    _step(opt)
                    return loss if not use_adam else loss.detach()

                eager_losses = [float(_one_step(eager_m, eager_opt, x, y).cpu().item()) for x, y in rem_batches]

                @remote.capture(name="adamw" if use_adam else "sgd", session=sess, warmup=warmup)
                def cap_step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return _one_step(cap_m, cap_opt, x, y)

                with cap_step:
                    self.servicer.counts["GetTensor"] = 0
                    loss_ts: list[torch.Tensor] = []
                    for idx, (x, y) in enumerate(rem_batches):
                        run_b, call_b = self.servicer.counts["RunOp"], self.servicer.counts["CallFunction"]
                        loss_ts.append(cap_step(x, y))
                        if idx > warmup:
                            self.assertEqual(self.servicer.counts["RunOp"], run_b)
                            self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                    self.assertEqual(self.servicer.counts["GetTensor"], 0)
                    for got_t, want in zip(loss_ts, eager_losses, strict=True):
                        self.assertAlmostEqual(float(got_t.cpu().item()), want, places=5)
                    _assert_close_params(cap_m, eager_m)

            # 2. Captured fwd+bwd with external zero_grad and opt.step(), plus grad accumulation fallback.
            eager_ext, cap_ext = copy.deepcopy(base).to("cuda"), copy.deepcopy(base).to("cuda")
            e_opt = torch.optim.SGD(eager_ext.parameters(), lr=0.1)
            c_opt = torch.optim.SGD(cap_ext.parameters(), lr=0.1)
            for x, y in rem_batches[:3]:
                e_opt.zero_grad(set_to_none=True)
                _backward(torch.nn.functional.cross_entropy(eager_ext(x), y))
                _step(e_opt)

            @remote.capture(name="fwd_bwd", session=sess)
            def fwd_bwd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                loss = torch.nn.functional.cross_entropy(cap_ext(x), y)
                _backward(loss)
                return loss.detach()

            with fwd_bwd:
                for idx, (x, y) in enumerate(rem_batches[:3]):
                    c_opt.zero_grad(set_to_none=True)
                    call_b = self.servicer.counts["CallFunction"]
                    _ = fwd_bwd(x, y)
                    if idx > 0:
                        self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                    self.assertTrue(all(p.grad is not None for p in cap_ext.parameters()))
                    _step(c_opt)
                _assert_close_params(cap_ext, eager_ext)

                # Skipping zero_grad() (gradient accumulation) falls back to eager and accumulates exact grads.
                e_opt.zero_grad(set_to_none=True)
                c_opt.zero_grad(set_to_none=True)
                for x, y in rem_batches[3:5]:
                    _backward(torch.nn.functional.cross_entropy(eager_ext(x), y))
                call_b = self.servicer.counts["CallFunction"]
                _ = fwd_bwd(*rem_batches[3])
                self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                _ = fwd_bwd(*rem_batches[4])
                self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                for pc, pe in zip(cap_ext.parameters(), eager_ext.parameters(), strict=True):
                    assert pc.grad is not None and pe.grad is not None
                    torch.testing.assert_close(pc.grad.cpu(), pe.grad.cpu(), atol=1e-5, rtol=1e-5)

            # 3. Explicit requires_grad=True input rebinds .grad on replay, and pre-existing arg.grad aborts capture.
            w_in = torch.tensor([[2.0, -3.0]], device="cuda")

            @remote.capture(name="input_grad", session=sess)
            def input_grad_step(x: torch.Tensor) -> torch.Tensor:
                loss = (x * w_in).sum()
                _backward(loss)
                return loss.detach()

            with input_grad_step:
                x_a = torch.tensor([[1.0, 2.0]], device="cuda", requires_grad=True)
                x_b = torch.tensor([[4.0, 5.0]], device="cuda", requires_grad=True)
                _ = input_grad_step(x_a)
                call_b = self.servicer.counts["CallFunction"]
                _ = input_grad_step(x_b)
                self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                assert x_b.grad is not None
                torch.testing.assert_close(x_b.grad.cpu(), torch.tensor([[2.0, -3.0]]))

            @remote.capture(name="preexisting_input_grad", session=sess)
            def pre_grad_step(x: torch.Tensor) -> torch.Tensor:
                loss = (x * w_in).sum()
                _backward(loss)
                return loss.detach()

            x_p1 = torch.tensor([[1.0, 2.0]], device="cuda", requires_grad=True)
            x_p2 = torch.tensor([[4.0, 5.0]], device="cuda", requires_grad=True)
            x_p1.grad = torch.tensor([[1.0, 1.0]], device="cuda")
            x_p2.grad = torch.tensor([[10.0, 10.0]], device="cuda")
            _ = pre_grad_step(x_p1)
            self.assertFalse(pre_grad_step.captured)
            self.assertIn("pre-existing grad", pre_grad_step.fallback_reason or "")
            _ = pre_grad_step(x_p2)
            torch.testing.assert_close(x_p1.grad.cpu(), torch.tensor([[3.0, -2.0]]))
            torch.testing.assert_close(x_p2.grad.cpu(), torch.tensor([[12.0, 7.0]]))

    def test_capture_guards_and_fallbacks(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            w = torch.randn((4, 4), device="cuda")
            a, b = torch.tensor([1.0, 2.0], device="cuda"), torch.tensor([10.0, 20.0], device="cuda")

            # 1. Shape, arg-count, and dtype changes fall back cleanly while preserving replay for matching calls.
            @remote.capture(name="guarded")
            def guarded(*xs: torch.Tensor) -> torch.Tensor:
                out = xs[0] @ w
                for extra in xs[1:]:
                    out = out + extra
                return out

            with guarded:
                x1, x2 = torch.randn((2, 4), device="cuda"), torch.randn((2, 4), device="cuda")
                x_big = torch.randn((3, 4), device="cuda")
                with torch.no_grad():
                    _ = guarded(x1)
                    run_traced = self.servicer.counts["RunOp"]
                    torch.testing.assert_close(guarded(x2).cpu(), x2.cpu() @ w.cpu(), atol=1e-5, rtol=1e-5)
                    self.assertEqual(self.servicer.counts["RunOp"], run_traced)
                    torch.testing.assert_close(guarded(x_big).cpu(), x_big.cpu() @ w.cpu(), atol=1e-5, rtol=1e-5)
                    want_two = (x1.cpu() @ w.cpu()) + x2.cpu()
                    torch.testing.assert_close(guarded(x1, x2).cpu(), want_two, atol=1e-5, rtol=1e-5)
                    self.assertEqual(guarded.replay_count, 1)
                    run_resume = self.servicer.counts["RunOp"]
                    torch.testing.assert_close(guarded(x2).cpu(), x2.cpu() @ w.cpu(), atol=1e-5, rtol=1e-5)
                    self.assertEqual(self.servicer.counts["RunOp"], run_resume)
                    self.assertEqual(guarded.replay_count, 2)

            @remote.capture(name="poly")
            def scale_poly(t: torch.Tensor) -> torch.Tensor:
                return t * 2.0 + 1.0

            with scale_poly:
                _ = scale_poly(a)
                calls_b = self.servicer.counts["CallFunction"]
                out_bf16: torch.Tensor = scale_poly(a.to(torch.bfloat16))
                self.assertEqual(self.servicer.counts["CallFunction"], calls_b)
                self.assertEqual(out_bf16.dtype, torch.bfloat16)

            # 2. Host readbacks, local host ops, active autograd outputs, and worker DefineFunction rejection.
            @remote.capture
            def with_item(t: torch.Tensor) -> torch.Tensor:
                return t + float(t.sum().item())

            torch.testing.assert_close(with_item(a).cpu(), torch.tensor([4.0, 5.0]))
            self.assertFalse(with_item.captured)
            self.assertIn("readback", with_item.fallback_reason or "")
            torch.testing.assert_close(with_item(b).cpu(), torch.tensor([40.0, 50.0]))

            @remote.capture
            def with_cpu(t: torch.Tensor) -> torch.Tensor:
                _ = t.cpu()
                return t * 3.0

            _ = with_cpu(a)
            self.assertIn("GetTensor", with_cpu.fallback_reason or "")

            lin = torch.nn.Linear(4, 2).to("cuda")
            opt_nc = torch.optim.AdamW(lin.parameters(), lr=1e-2, capturable=False)
            x_nc = torch.randn((2, 4), device="cuda")

            @remote.capture
            def step_nc(t: torch.Tensor) -> torch.Tensor:
                opt_nc.zero_grad(set_to_none=True)
                loss = lin(t).pow(2).mean()
                _backward(loss)
                _step(opt_nc)
                return loss.detach()

            _ = step_nc(x_nc)
            self.assertIn("local host op", step_nc.fallback_reason or "")

            @remote.capture
            def fwd_with_grad(t: torch.Tensor) -> torch.Tensor:
                return lin(t)

            y_ag: torch.Tensor = fwd_with_grad(x_nc)
            self.assertIn("autograd", fwd_with_grad.fallback_reason or "")
            _backward(y_ag.sum())
            self.assertIsNotNone(lin.weight.grad)

            self.servicer.fail_next_define = True

            @sess.capture
            def worker_reject(t: torch.Tensor) -> torch.Tensor:
                return t + 1.0

            torch.testing.assert_close(worker_reject(a).cpu(), torch.tensor([2.0, 3.0]))
            self.assertIn("DefineFunction failed", worker_reject.fallback_reason or "")

            # 3. Closure tensor aliased to an explicit arg during tracing refuses capture rather than compiling x + x.
            @sess.capture
            def add_closed_over(t: torch.Tensor) -> torch.Tensor:
                return t + a

            torch.testing.assert_close(add_closed_over(a).cpu(), torch.tensor([2.0, 4.0]))
            self.assertFalse(add_closed_over.captured)
            self.assertIn("closed-over", add_closed_over.fallback_reason or "")
            torch.testing.assert_close(add_closed_over(b).cpu(), torch.tensor([11.0, 22.0]))

            # 4. Non-primitive / temporary arguments reject capture rather than matching by id().
            @sess.capture
            def slice_step(t: torch.Tensor, s: slice) -> torch.Tensor:
                return t[s] * 2.0

            vec = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda")
            torch.testing.assert_close(slice_step(vec, slice(0, 2)).cpu(), torch.tensor([2.0, 4.0]))
            self.assertFalse(slice_step.captured)
            self.assertIn("unsupported argument type", slice_step.fallback_reason or "")
            torch.testing.assert_close(slice_step(vec, slice(2, 4)).cpu(), torch.tensor([6.0, 8.0]))

            # 5. Pairwise input aliasing guard and reset() re-capture with dict/duplicate/None outputs.
            @sess.capture
            def pair_add(u: torch.Tensor, v: torch.Tensor) -> dict[str, torch.Tensor | None]:
                s = u + v * 2.0
                return {"sum": s, "dup": s, "none": None}

            with pair_add:
                _ = pair_add(a, a)
                calls_b = self.servicer.counts["CallFunction"]
                out_d: dict[str, torch.Tensor | None] = pair_add(a, b)
                self.assertEqual(self.servicer.counts["CallFunction"], calls_b)
                assert out_d["sum"] is not None
                torch.testing.assert_close(out_d["sum"].cpu(), torch.tensor([21.0, 42.0]))
                pair_add.reset()
                _ = pair_add(a, b)
                out_r: dict[str, torch.Tensor | None] = pair_add(b, a)
                self.assertEqual(self.servicer.counts["CallFunction"], calls_b + 1)
                self.assertIs(out_r["sum"], out_r["dup"])
                self.assertIsNone(out_r["none"])
                assert out_r["sum"] is not None
                torch.testing.assert_close(out_r["sum"].cpu(), torch.tensor([12.0, 24.0]))

    def test_session_stats_reports_tensors_and_functions(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            x = torch.arange(8, dtype=torch.float32).to("cuda")

            @remote.capture(name="double_add")
            def double_add(t: torch.Tensor) -> torch.Tensor:
                return (t * 2.0) + 1.0

            _ = double_add(x)
            y = double_add(x)
            st = sess.stats()
            self.assertEqual(st, remote.stats())
            self.assertEqual(st.session_id, sess.session_id)
            self.assertGreaterEqual(st.live_tensors, 2)
            self.assertEqual(st.live_functions, 1)
            self.assertTrue(any(tier.handle_count >= 2 for tier in st.tiers))
            self.assertEqual(len(st.functions), 1)
            fn_stat = st.functions[0]
            self.assertEqual(fn_stat.name, "double_add")
            self.assertEqual(fn_stat.call_count, 1)
            self.assertGreaterEqual(fn_stat.total_ms, 0.0)
            self.assertEqual(fn_stat.compile_ms, 0.0)
            self.assertEqual(fn_stat.warm_call_count, 1)
            self.assertAlmostEqual(fn_stat.warm_total_ms, fn_stat.total_ms, places=9)
            self.assertAlmostEqual(fn_stat.warm_mean_ms, fn_stat.mean_ms, places=9)
            del y

    def test_async_run_ops_batching_parity_and_sync_boundaries(self) -> None:
        _manual_seed(23)
        base = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4))
        x_cpu = torch.randn((4, 8))
        y_cpu = torch.randint(0, 4, (4,))

        def _run_mlp_step(sync_ops: bool) -> tuple[float, list[torch.Tensor], int, int]:
            env = {"VXPU_SYNC_OPS": "1" if sync_ops else "0"}
            with mock.patch.dict(os.environ, env):
                with remote.enable(router=self.addr, device="cpu"):
                    model = copy.deepcopy(base).to("cuda")
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, capturable=True)
                    x, y = x_cpu.to("cuda"), y_cpu.to("cuda")
                    run_op_before = self.servicer.counts["RunOp"]
                    run_ops_before = self.servicer.counts["RunOps"]

                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(model(x), y)
                    _backward(loss)
                    _step(opt)
                    loss_val = float(loss.item())

                    run_op_delta = self.servicer.counts["RunOp"] - run_op_before
                    run_ops_delta = self.servicer.counts["RunOps"] - run_ops_before
                    params = [p.detach().cpu() for p in model.parameters()]
                    return loss_val, params, run_op_delta, run_ops_delta

        sync_loss, sync_params, sync_run_ops, sync_batches = _run_mlp_step(sync_ops=True)
        async_loss, async_params, async_run_ops, async_batches = _run_mlp_step(sync_ops=False)
        self.assertEqual(sync_batches, 0)
        self.assertGreater(sync_run_ops, 30)
        self.assertEqual(async_batches, 1)
        self.assertEqual(async_run_ops, 1)  # Only loss.item() (_local_scalar_dense) uses RunOp.
        self.assertEqual(async_loss, sync_loss)
        for got_p, want_p in zip(async_params, sync_params, strict=True):
            self.assertTrue(torch.equal(got_p, want_p))

        with remote.enable(router=self.addr, device="cpu") as sess:
            # 1. Data-dependent op (torch.nonzero) flushes queued ops first, then runs via RunOp.
            vals = torch.tensor([0.0, 2.0, 0.0, 4.0], device="cuda")
            batches_before = self.servicer.counts["RunOps"]
            run_op_before = self.servicer.counts["RunOp"]
            mask = vals > 0.0
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            nz = torch.nonzero(mask)
            self.assertEqual(self.servicer.counts["RunOps"], batches_before + 1)
            self.assertEqual(self.servicer.counts["RunOp"], run_op_before + 1)
            self.assertTrue(torch.equal(nz.cpu(), torch.tensor([[1], [3]])))

            # 2. In-place mutations stay queued, preserve identity, and piggyback onto GetTensor.
            buf = torch.ones((2, 2), device="cuda")
            sess.flush_ops()
            batches_before = self.servicer.counts["RunOps"]
            run_op_before = self.servicer.counts["RunOp"]
            get_prefix_before = self.servicer.piggybacked_prefix_ops["GetTensor"]
            self.assertIs(buf.add_(2.0).mul_(3.0), buf)
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertEqual(self.servicer.counts["RunOp"], run_op_before)
            self.assertTrue(torch.equal(buf.cpu(), torch.full((2, 2), 9.0)))
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertEqual(self.servicer.counts["RunOp"], run_op_before)
            self.assertEqual(self.servicer.piggybacked_prefix_ops["GetTensor"], get_prefix_before + 2)

            # 3. GC'd temporaries inside a queued chain are reclaimed on flush without leaking.
            live_before = sess.stats().live_tensors
            piggy_before = self.servicer.piggybacked_frees
            for _ in range(12):
                tmp = buf + 1.0
                del tmp
            gc.collect()
            self.assertEqual(sess.stats().live_tensors, live_before)
            self.assertGreater(self.servicer.piggybacked_frees, piggy_before)

            # 4. CallFunction piggybacks queued producer ops inline without a separate RunOps RPC.
            @remote.capture(name="scale_add")
            def scale_add(t: torch.Tensor) -> torch.Tensor:
                return t * 2.0 + 1.0

            with scale_add:
                _ = scale_add(buf)
                batches_before = self.servicer.counts["RunOps"]
                calls_before = self.servicer.counts["CallFunction"]
                call_prefix_before = self.servicer.piggybacked_prefix_ops["CallFunction"]
                queued_arg = buf + 1.0
                self.assertEqual(self.servicer.counts["RunOps"], batches_before)
                out = scale_add(queued_arg)
                self.assertEqual(self.servicer.counts["RunOps"], batches_before)
                self.assertEqual(self.servicer.counts["CallFunction"], calls_before + 1)
                self.assertEqual(self.servicer.piggybacked_prefix_ops["CallFunction"], call_prefix_before + 1)
                self.assertTrue(torch.equal(out.cpu(), torch.full((2, 2), 21.0)))

            # 5. Queued ops auto-flush when reaching the batch-size ceiling.
            sess.flush_ops()
            batches_before = self.servicer.counts["RunOps"]
            acc = torch.zeros((2,), device="cuda")
            for _ in range(260):
                acc = acc + 1.0
            self.assertEqual(self.servicer.counts["RunOps"], batches_before + 1)
            self.assertTrue(torch.equal(acc.cpu(), torch.full((2,), 260.0)))

            # 6. Worker errors inside a queued batch surface on flush and leave the session healthy.
            bad_idx = torch.tensor([99], dtype=torch.int64, device="cuda")
            bad = acc[bad_idx]
            with self.assertRaises(grpc.RpcError):
                _ = bad.cpu()
            self.assertTrue(torch.equal((torch.ones((2,), device="cuda") + 1.0).cpu(), torch.full((2,), 2.0)))

            # 7. Non-default dtype falls back to RunOp so client and worker dtypes stay aligned.
            prev_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.bfloat16)
                batches_before = self.servicer.counts["RunOps"]
                run_op_before = self.servicer.counts["RunOp"]
                z_bf = torch.zeros((2, 2), device="cuda")
                promoted = torch.tensor([1, 2], device="cuda") + 1.0
                self.assertEqual(self.servicer.counts["RunOps"], batches_before)
                self.assertGreaterEqual(self.servicer.counts["RunOp"], run_op_before + 2)
                self.assertEqual(z_bf.dtype, z_bf.cpu().dtype)
                self.assertEqual(promoted.dtype, promoted.cpu().dtype)
            finally:
                torch.set_default_dtype(prev_dtype)

            # 8. Queued views of read-only weights keep read_only=True and reject writes immediately.
            ro_meta = self.servicer.put_read_only(sess.session_id, torch.ones((4, 4), dtype=torch.float32))
            ro_w = remote.RemoteTensor.from_meta(sess, ro_meta)
            batches_before = self.servicer.counts["RunOps"]
            ro_view = ro_w.t()[:2]
            assert isinstance(ro_view, remote.RemoteTensor)
            self.assertTrue(ro_view.handle_ref.read_only)
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            with self.assertRaises(grpc.RpcError) as exc_view:
                ro_view.add_(1.0)
            self.assertEqual(exc_view.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
            # Non-out write kwargs (aten.sort.values: values=/indices=) also reject immediately.
            idx_out = torch.empty((2, 4), dtype=torch.int64, device="cuda")
            with self.assertRaises(grpc.RpcError) as exc_sort:
                torch.sort(torch.ones((2, 4), device="cuda"), out=(ro_view, idx_out))
            self.assertEqual(exc_sort.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

    def test_prefix_ops_piggybacking_and_error_recovery(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            base = torch.ones((4,), device="cuda")
            sess.flush_ops()

            @remote.capture(name="add_ten")
            def add_ten(t: torch.Tensor) -> torch.Tensor:
                return t + 10.0

            with add_ten:
                _ = add_ten(base)
                sess.flush_frees()

                # 1. Single-RPC piggybacking of queued ops and pending frees onto CallFunction and GetTensor.
                for _ in range(70):
                    dead = base + 1.0
                    del dead
                gc.collect()
                run_ops_before = self.servicer.counts["RunOps"]
                frees_before = self.servicer.counts["FreeTensors"]
                calls_before = self.servicer.counts["CallFunction"]
                gets_before = self.servicer.counts["GetTensor"]

                arg = (base + 2.0) * 3.0
                out = add_ten(arg)
                self.assertEqual(self.servicer.counts["RunOps"], run_ops_before)
                self.assertEqual(self.servicer.counts["FreeTensors"], frees_before)
                self.assertEqual(self.servicer.counts["CallFunction"], calls_before + 1)

                res = (out + 1.0).cpu()
                self.assertEqual(self.servicer.counts["RunOps"], run_ops_before)
                self.assertEqual(self.servicer.counts["FreeTensors"], frees_before)
                self.assertEqual(self.servicer.counts["GetTensor"], gets_before + 1)
                torch.testing.assert_close(res, torch.full((4,), 20.0))

                # 2. Queued eager ops and in-place mutations stay committed on early CallFunction / GetTensor rejects.
                assert isinstance(base, remote.RemoteTensor)
                mut = torch.ones((4,), device="cuda")
                sess.flush_ops()
                queued_val = mut + 2.0
                mut.add_(5.0)
                with self.assertRaises(grpc.RpcError) as err_fn:
                    sess.call_function(999999, [base.handle])
                self.assertEqual(err_fn.exception.code(), grpc.StatusCode.NOT_FOUND)
                torch.testing.assert_close(queued_val.cpu(), torch.full((4,), 3.0))
                torch.testing.assert_close(mut.cpu(), torch.full((4,), 6.0))

                worker_sess = self.servicer._sessions[sess.session_id]  # pyright: ignore[reportPrivateUsage]
                with worker_sess.lock:
                    h_prot = worker_sess.store_tensor(torch.ones((4,)), read_only=True).handle
                    worker_sess.protected_handles.add(h_prot)
                queued_val2 = mut + 4.0
                mut.add_(1.0)
                sess._pending_frees.append(h_prot)  # pyright: ignore[reportPrivateUsage]
                with self.assertRaises(grpc.RpcError) as err_get:
                    _ = base.cpu()
                self.assertEqual(err_get.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                sess._pending_frees.remove(h_prot)  # pyright: ignore[reportPrivateUsage]
                torch.testing.assert_close(queued_val2.cpu(), torch.full((4,), 10.0))
                torch.testing.assert_close(mut.cpu(), torch.full((4,), 7.0))

                # 3. Errors during piggybacked GetTensor and CallFunction restore pending frees cleanly.
                dead1 = base + 5.0
                dead2 = base + 6.0
                assert isinstance(dead1, remote.RemoteTensor) and isinstance(dead2, remote.RemoteTensor)
                dead1_h, dead2_h = dead1.handle, dead2.handle
                sess.flush_ops()
                del dead1
                gc.collect()
                self.assertIn(dead1_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]

                bad_idx = torch.tensor([99, 0, 0, 0], dtype=torch.int64, device="cuda")
                bad = base[bad_idx]
                del dead2
                gc.collect()
                self.assertIn(dead2_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]
                with self.assertRaises(grpc.RpcError):
                    _ = bad.cpu()
                self.assertIn(dead1_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]
                self.assertIn(dead2_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]

                calls_before = self.servicer.counts["CallFunction"]
                bad2 = base[bad_idx]
                with self.assertRaises(grpc.RpcError):
                    _ = add_ten(bad2)
                self.assertEqual(self.servicer.counts["CallFunction"], calls_before + 1)
                self.assertIn(dead1_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]
                self.assertIn(dead2_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]

                # Subsequent healthy call drains the restored frees and succeeds.
                torch.testing.assert_close((base + 1.0).cpu(), torch.full((4,), 2.0))
                self.assertNotIn(dead1_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]
                self.assertNotIn(dead2_h, sess._pending_frees)  # pyright: ignore[reportPrivateUsage]

    def test_put_tensor_skips_flushing_queued_ops(self) -> None:
        with remote.enable(router=self.addr, device="cpu") as sess:
            # 1. PutTensor uploads interleaved with queued ops stay queued without
            #    forcing RunOps flushes and preserve order across in-place mutations and consumers.
            buf = torch.ones((2,), device="cuda")
            sess.flush_ops()
            batches_before = self.servicer.counts["RunOps"]
            puts_before = self.servicer.counts["PutTensor"]
            get_prefix_before = self.servicer.piggybacked_prefix_ops["GetTensor"]

            buf.mul_(3.0)
            direct = sess.put_tensor(torch.tensor([2.0, 4.0]))
            via_to = torch.tensor([10.0, 20.0]).to("cuda")
            via_factory = torch.tensor([1.0, 1.0], device="cuda")
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertEqual(self.servicer.counts["PutTensor"], puts_before + 3)

            buf.add_(direct)
            copied = torch.empty((2,), device="cuda")
            copied.copy_(torch.tensor([100.0, 200.0]))
            out = (buf * 2.0) + via_to + via_factory + copied + torch.tensor(0.5)
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertGreaterEqual(self.servicer.counts["PutTensor"], puts_before + 5)

            torch.testing.assert_close(out.cpu(), torch.tensor([121.5, 235.5]))
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertGreaterEqual(self.servicer.piggybacked_prefix_ops["GetTensor"], get_prefix_before + 9)

            # 2. PutTensor still aborts active capture.
            host_bias = torch.tensor([3.0, 4.0])

            @remote.capture(name="put_inside_capture")
            def put_step(t: torch.Tensor) -> torch.Tensor:
                return t + sess.put_tensor(host_bias)

            torch.testing.assert_close(put_step(buf).cpu(), torch.tensor([8.0, 11.0]))
            self.assertFalse(put_step.captured)
            self.assertIn("PutTensor", put_step.fallback_reason or "")

            # 3. Pending function frees at the batch limit flush without flushing queued ops.
            sess.flush_frees()
            batches_before = self.servicer.counts["RunOps"]
            fn_frees_before = self.servicer.counts["FreeFunctions"]
            get_prefix_before = self.servicer.piggybacked_prefix_ops["GetTensor"]
            queued = buf + 1.0
            for fn_handle in range(1000, 1065):
                sess.enqueue_free_function(fn_handle)
            extra = sess.put_tensor(torch.tensor([2.0, 3.0]))
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertEqual(self.servicer.counts["FreeFunctions"], fn_frees_before + 1)
            torch.testing.assert_close((queued + extra).cpu(), torch.tensor([8.0, 11.0]))
            self.assertEqual(self.servicer.counts["RunOps"], batches_before)
            self.assertEqual(self.servicer.piggybacked_prefix_ops["GetTensor"], get_prefix_before + 2)

            # 4. Pending tensor frees at the batch limit flush cleanly while keeping queued ops intact.
            temps = [buf + float(i) for i in range(65)]
            sess.flush_ops()
            piggy_before = self.servicer.piggybacked_frees
            kept = buf + 5.0
            del temps
            gc.collect()
            uploaded = sess.put_tensor(torch.tensor([1.0, 2.0]))
            self.assertGreater(self.servicer.piggybacked_frees, piggy_before)
            self.assertEqual(sess.flush_frees(), 0)
            torch.testing.assert_close((kept + uploaded).cpu(), torch.tensor([11.0, 14.0]))

        with self.assertRaises(RuntimeError):
            sess.put_tensor(torch.ones((1,)))

    def test_finegrained_fp8_reference_hook_lifecycle(self) -> None:
        try:
            from transformers.integrations import finegrained_fp8
        except ImportError:
            self.skipTest("requires transformers")

        prev_disable_dg = os.environ.get("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR")
        orig_present = hasattr(finegrained_fp8, "_use_reference_path")
        orig_fn: Any = getattr(finegrained_fp8, "_use_reference_path", None)
        if orig_present:
            delattr(finegrained_fp8, "_use_reference_path")
        try:
            with remote.enable(router=self.addr, device="cpu"):
                self.assertFalse(hasattr(finegrained_fp8, "_use_reference_path"))
                self.assertEqual(os.environ.get("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"), "1")
            self.assertEqual(os.environ.get("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"), prev_disable_dg)
        finally:
            if orig_present:
                setattr(finegrained_fp8, "_use_reference_path", orig_fn)

        def fake_use_ref(tensor: torch.Tensor) -> bool:
            return tensor.device.type != "cuda"

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(finegrained_fp8, "_use_reference_path", fake_use_ref, create=True),
        ):
            s1 = remote.RemoteSession(router=self.addr, device="cpu", target="", namespace="", timeout=30.0)
            s2: remote.RemoteSession | None = None
            try:
                wrapped: Any = getattr(finegrained_fp8, "_use_reference_path")
                self.assertIsNot(wrapped, fake_use_ref)
                rem_t = torch.zeros((2, 2), device="cuda")
                self.assertIsInstance(rem_t, remote.RemoteTensor)
                self.assertTrue(wrapped(rem_t))
                self.assertTrue(wrapped(torch.zeros((2, 2))))
                self.assertFalse(wrapped(types.SimpleNamespace(device=torch.device("cuda", 0))))
                s2 = remote.RemoteSession(router=self.addr, device="cpu", target="", namespace="", timeout=30.0)
                self.assertIs(getattr(finegrained_fp8, "_use_reference_path"), wrapped)
                s1.close()
                self.assertIs(getattr(finegrained_fp8, "_use_reference_path"), wrapped)
            finally:
                if s2 is not None:
                    s2.close()
                s1.close()
            self.assertIs(getattr(finegrained_fp8, "_use_reference_path"), fake_use_ref)

    def test_finegrained_fp8_modules_eager_and_compiled(self) -> None:
        try:
            from transformers.integrations import finegrained_fp8
            from transformers.integrations.moe import use_experts_implementation
        except ImportError:
            self.skipTest("requires transformers")
        if not hasattr(finegrained_fp8, "_use_reference_path"):
            self.skipTest("requires third_party/transformers with finegrained_fp8._use_reference_path")

        _manual_seed(0)
        fp8_linear_cls: Any = getattr(finegrained_fp8, "FP8Linear")
        fp8_grouped_cls: Any = getattr(finegrained_fp8, "FP8GroupedLinear")
        fp8_experts_cls: Any = getattr(finegrained_fp8, "FP8Experts")
        fp8_experts_if: Any = getattr(finegrained_fp8, "ALL_FP8_EXPERTS_FUNCTIONS")

        lin_ref: Any = fp8_linear_cls(128, 256, block_size=(128, 128), has_bias=True)
        glin_ref: Any = fp8_grouped_cls(128, 256, n_groups=2, block_size=(128, 128), has_bias=True)
        exp_cfg = types.SimpleNamespace(
            hidden_size=128,
            moe_intermediate_size=128,
            num_experts=4,
            hidden_act="silu",
            _experts_implementation="batched_mm",
        )
        experts_wrapped_cls: Any = use_experts_implementation(
            experts_class=fp8_experts_cls,
            experts_interface=fp8_experts_if,
            has_bias=False,
            has_gate=True,
        )
        exp_ref: Any = experts_wrapped_cls(exp_cfg, block_size=(128, 128))
        with torch.no_grad():
            for mod in (lin_ref, glin_ref):
                mod.weight.copy_(torch.randn(256, 128).to(torch.float8_e4m3fn))
                mod.weight_scale_inv.fill_(0.05)
                mod.bias.copy_(torch.randn(256) * 0.1)
            exp_ref.gate_up_proj.copy_(torch.randn_like(exp_ref.gate_up_proj.float()).to(torch.float8_e4m3fn))
            exp_ref.gate_up_proj_scale_inv.fill_(0.05)
            exp_ref.down_proj.copy_(torch.randn_like(exp_ref.down_proj.float()).to(torch.float8_e4m3fn))
            exp_ref.down_proj_scale_inv.fill_(0.05)

        x_lin = torch.randn(4, 128, dtype=torch.bfloat16)
        x_glin = torch.randn(3, 2, 128, dtype=torch.bfloat16)
        h_exp = torch.randn(4, 128, dtype=torch.bfloat16)
        idx_exp = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
        w_exp = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]], dtype=torch.bfloat16)
        with torch.no_grad():
            want_lin: torch.Tensor = lin_ref(x_lin)
            want_glin: torch.Tensor = glin_ref(x_glin)
            want_exp: torch.Tensor = exp_ref(h_exp, idx_exp, w_exp)

        # Report SM89 capability so FP8GroupedLinear takes aten._grouped_mm rather than transformers' custom fallback op.
        self.servicer.reported_device_props = remote.RemoteDeviceProperties(name="Fake L4", major=8, minor=9)
        torch.compiler.reset()
        with (
            mock.patch.object(
                finegrained_fp8,
                "load_finegrained_fp8_kernel",
                side_effect=AssertionError("local finegrained_fp8 kernel must not be loaded"),
            ),
            remote.enable(router=self.addr, device="cpu"),
        ):
            lin_rem: Any = copy.deepcopy(lin_ref).to("cuda")
            glin_rem: Any = copy.deepcopy(glin_ref).to("cuda")
            exp_rem: Any = copy.deepcopy(exp_ref).to("cuda")
            x_lin_r, x_glin_r = x_lin.to("cuda"), x_glin.to("cuda")
            h_exp_r, idx_exp_r, w_exp_r = h_exp.to("cuda"), idx_exp.to("cuda"), w_exp.to("cuda")

            with torch.no_grad():
                torch.testing.assert_close(lin_rem(x_lin_r).cpu(), want_lin, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(glin_rem(x_glin_r).cpu(), want_glin, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(exp_rem(h_exp_r, idx_exp_r, w_exp_r).cpu(), want_exp, rtol=1e-2, atol=1e-2)

                lin_comp: Any = torch.compile(lin_rem, fullgraph=True)
                glin_comp: Any = torch.compile(glin_rem, fullgraph=True)
                exp_comp: Any = torch.compile(exp_rem, fullgraph=True)
                torch.testing.assert_close(lin_comp(x_lin_r).cpu(), want_lin, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(glin_comp(x_glin_r).cpu(), want_glin, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(exp_comp(h_exp_r, idx_exp_r, w_exp_r).cpu(), want_exp, rtol=1e-2, atol=1e-2)

            self.assertGreaterEqual(self.servicer.counts["DefineFunction"], 3)
            self.assertGreaterEqual(self.servicer.counts["CallFunction"], 3)


@unittest.skipUnless(_has_torch, "requires torch and grpc")
class TestRemoteFrontendXLA(unittest.TestCase):
    """Verifies vxpu.remote targeting a TPU/XLA TensorWorker without CUDA assumptions."""

    server: grpc.Server
    servicer: _StubXLAServicer
    addr: str

    def setUp(self) -> None:
        self.servicer = _StubXLAServicer()
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(self.servicer, self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.addr = f"127.0.0.1:{port}"

    def tearDown(self) -> None:
        remote.disable()
        self.server.stop(grace=1)
        self.servicer.close()

    def test_remote_tpu_xla_session_dispatch_sync_and_parity(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no active remote session"):
            remote.sync()
        with self.assertRaisesRegex(RuntimeError, "no active remote session"):
            remote.mark_step()

        orig_cuda_avail = torch.cuda.is_available
        with remote.enable(router=self.addr, device="tpu") as sess:
            self.assertEqual(self.servicer.requested_devices, ["tpu"])
            self.assertEqual(sess.remote_device, "xla:0")
            self.assertEqual(sess.device, torch.device("xla", 0))
            # XLA sessions must not install the torch.cuda shim.
            self.assertIs(torch.cuda.is_available, orig_cuda_avail)

            z = torch.zeros((2, 3), device="xla")
            self.assertIsInstance(z, remote.RemoteTensor)
            self.assertEqual(z.device, torch.device("xla", 0))
            self.assertFalse(z.is_cuda)
            self.assertFalse(z.is_meta)

            a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=sess.device)
            b = torch.ones((2, 3)).to("xla")
            like_xla = torch.zeros_like(torch.ones((2, 3)), device="xla")
            self.assertIsInstance(like_xla, remote.RemoteTensor)

            like_cpu = torch.zeros_like(a, device="cpu")
            self.assertNotIsInstance(like_cpu, remote.RemoteTensor)
            self.assertEqual(like_cpu.device, torch.device("cpu"))

            with self.assertRaises(ValueError):
                _ = torch.zeros((2,), device="xla:1")

            y = (a + b + like_xla) * 2.0 + z
            self.assertEqual(self.servicer.counts["GetTensor"], 0)

            # Drop a temporary remote tensor and verify sync() flushes frees and calls Sync(wait=True).
            tmp = torch.ones((2, 2), device="xla")
            sess.flush_ops()
            del tmp
            gc.collect()
            sess.sync()
            remote.sync()
            self.assertGreaterEqual(self.servicer.counts["FreeTensors"], 1)

            # Verify non-blocking step barriers flush frees and pass wait=False.
            frees_before = self.servicer.counts["FreeTensors"]
            tmp2 = torch.ones((2, 2), device="xla")
            sess.flush_ops()
            del tmp2
            gc.collect()
            sess.sync(wait=False)
            remote.sync(wait=False)
            sess.mark_step()
            remote.mark_step()
            self.assertGreater(self.servicer.counts["FreeTensors"], frees_before)
            self.assertEqual(self.servicer.counts["Sync"], 6)
            self.assertEqual(
                self.servicer.sync_waits,
                [True, True, False, False, False, False],
            )

            torch.testing.assert_close(
                y.cpu(),
                torch.tensor([[4.0, 6.0, 8.0], [10.0, 12.0, 14.0]]),
            )

            # Verify nn.Module execution targeting "xla" matches local CPU reference.
            gen = torch.Generator().manual_seed(7)
            ref_mlp = torch.nn.Sequential(
                torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4)
            ).eval()
            rem_mlp = torch.nn.Sequential(
                torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 4)
            ).eval()
            rem_mlp.load_state_dict(ref_mlp.state_dict())
            x = torch.randn((3, 8), generator=gen)
            with torch.no_grad():
                ref_out: torch.Tensor = ref_mlp(x)
                rem_mlp.to("xla")
                rem_out: torch.Tensor = rem_mlp(x.to("xla"))
            self.assertIsInstance(rem_out, remote.RemoteTensor)
            self.assertEqual(rem_out.device, torch.device("xla", 0))
            torch.testing.assert_close(rem_out.cpu(), ref_out, atol=1e-5, rtol=1e-5)

            # Verify captured training loop on XLA replays in one CallFunction RPC per step with mark_step().
            ref_train = torch.nn.Sequential(torch.nn.Linear(8, 12), torch.nn.SiLU(), torch.nn.Linear(12, 4))
            xla_train = copy.deepcopy(ref_train).to("xla")
            ref_opt = torch.optim.SGD(ref_train.parameters(), lr=0.05)
            xla_opt = torch.optim.SGD(xla_train.parameters(), lr=0.05)
            train_batches = [
                (torch.randn((3, 8), generator=gen), torch.randint(0, 4, (3,), generator=gen))
                for _ in range(4)
            ]

            ref_losses: list[float] = []
            for bx, by in train_batches:
                ref_opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(ref_train(bx), by)
                _backward(loss)
                _step(ref_opt)
                ref_losses.append(float(loss.item()))

            @remote.capture(name="xla_train_step", session=sess)
            def xla_step(bx: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
                xla_opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(xla_train(bx), by)
                _backward(loss)
                _step(xla_opt)
                return loss.detach()

            with xla_step:
                self.servicer.counts["GetTensor"] = 0
                xla_losses: list[torch.Tensor] = []
                for idx, (bx, by) in enumerate((bx.to("xla"), by.to("xla")) for bx, by in train_batches):
                    run_b, call_b = self.servicer.counts["RunOp"], self.servicer.counts["CallFunction"]
                    xla_losses.append(xla_step(bx, by))
                    sess.mark_step()
                    if idx > 0:
                        self.assertEqual(self.servicer.counts["RunOp"], run_b)
                        self.assertEqual(self.servicer.counts["CallFunction"], call_b + 1)
                sess.sync()
                self.assertEqual(self.servicer.counts["GetTensor"], 0)
                for got_t, want in zip(xla_losses, ref_losses, strict=True):
                    self.assertAlmostEqual(float(got_t.cpu().item()), want, places=5)
                for gp, wp in zip(xla_train.parameters(), ref_train.parameters(), strict=True):
                    torch.testing.assert_close(gp.detach().cpu(), wp.detach(), atol=1e-5, rtol=1e-5)

        self.assertEqual(self.servicer.counts["CloseSession"], 1)

    def test_remote_tpu_spmd_session_and_sharding(self) -> None:
        with self.assertRaises(ValueError):
            remote.enable(router=self.addr, device="tpu", mesh_shape=(1,), mesh_axes=("model",))

        with remote.enable(
            router=self.addr,
            device="tpu",
            mesh_shape=(4,),
            mesh_axes=("model",),
        ) as sess:
            self.assertEqual((sess.mesh_shape, sess.mesh_axes), ((4,), ("model",)))
            self.assertEqual(self.servicer.requested_meshes, [((4,), ("model",))])

            w = sess.put_tensor(torch.ones((4, 8)), partition_spec=("model", None))
            x = torch.ones((2, 4), device="xla")
            sharded_x = remote.shard(x, (None, "model"))
            self.assertEqual(
                self.servicer.sharded_handles,
                [(w.handle, ("model", "")), (sharded_x.handle, ("", "model"))],
            )
            self.assertEqual(self.servicer.counts["ShardTensor"], 1)

            # Calling remote.shard() inside remote.capture() aborts capture and stays eager.
            def _sharded_step(inp: torch.Tensor) -> torch.Tensor:
                out = inp + 1.0
                remote.shard(out, (None, "model"))
                return out

            captured = remote.capture(_sharded_step, name="sharded_step")
            for _ in range(2):
                res = captured(x)
                self.assertTrue(torch.equal(res.cpu(), torch.full((2, 4), 2.0)))
            self.assertEqual(self.servicer.counts["DefineFunction"], 0)
            self.assertEqual(self.servicer.counts["ShardTensor"], 3)

    def test_remote_tpu_xla_autocast_casts_low_precision_and_fp32_ops(self) -> None:
        _manual_seed(13)
        x_cpu = torch.randn((2, 4), dtype=torch.float32)
        w_cpu = torch.randn((4, 4), dtype=torch.float32)
        b_cpu = torch.randn((4,), dtype=torch.float32)
        want_lin = torch.nn.functional.linear(x_cpu.bfloat16(), w_cpu.bfloat16(), b_cpu.bfloat16())
        want_probs = torch.nn.functional.softmax(want_lin.float(), dim=-1)

        def _linear_and_softmax(
            x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            y = torch.nn.functional.linear(x, w, b)
            return y, torch.nn.functional.softmax(y, dim=-1)

        with remote.enable(router=self.addr, device="tpu") as sess:
            x, w, b = x_cpu.to("xla"), w_cpu.to("xla"), b_cpu.to("xla")
            with torch.no_grad(), torch.autocast(device_type="xla", dtype=torch.bfloat16):
                got_lin, got_probs = _linear_and_softmax(x, w, b)
            self.assertEqual(got_lin.dtype, torch.bfloat16)
            self.assertEqual(got_probs.dtype, torch.float32)
            torch.testing.assert_close(got_lin.cpu(), want_lin)
            torch.testing.assert_close(got_probs.cpu(), want_probs)

            with torch.no_grad():
                plain_lin, _ = _linear_and_softmax(x, w, b)
            self.assertEqual(plain_lin.dtype, torch.float32)

            def_before = self.servicer.counts["DefineFunction"]
            call_before = self.servicer.counts["CallFunction"]
            compiled = torch.compile(_linear_and_softmax, backend=remote.backend, fullgraph=True)
            with torch.no_grad(), torch.autocast(device_type="xla", dtype=torch.bfloat16):
                comp_lin, comp_probs = compiled(x, w, b)
            self.assertEqual(self.servicer.counts["DefineFunction"], def_before + 1)
            self.assertEqual(self.servicer.counts["CallFunction"], call_before + 1)
            self.assertEqual(comp_lin.dtype, torch.bfloat16)
            self.assertEqual(comp_probs.dtype, torch.float32)
            torch.testing.assert_close(comp_lin.cpu(), want_lin)
            torch.testing.assert_close(comp_probs.cpu(), want_probs)

            orig_device = sess.device
            try:
                sess.device = torch.device("meta")
                out_args, out_kw = remote.apply_autocast(sess, torch.nn.functional.linear, (x, w, b), {})
                self.assertEqual(out_args, (x, w, b))
                self.assertEqual(out_kw, {})
            finally:
                sess.device = orig_device


@unittest.skipUnless(_has_torch, "requires torch and grpc")
class TestRemotePretrainedHydration(unittest.TestCase):
    @staticmethod
    def _passthrough_revision(_path: object, rev: str | None = None, **_kwargs: object) -> str | None:
        return rev

    def _require_transformers(self) -> tuple[Any, ...]:
        try:
            import huggingface_hub
            import safetensors
            import safetensors.torch
            from transformers import (
                AutoModelForCausalLM,
                Qwen2Config,
                Qwen2ForCausalLM,
                Qwen3MoeConfig,
                Qwen3MoeForCausalLM,
                modeling_utils,
            )
            from transformers.utils import hub as tf_hub
        except ImportError:
            self.skipTest("requires transformers")
        return (
            AutoModelForCausalLM,
            Qwen2Config,
            Qwen2ForCausalLM,
            Qwen3MoeConfig,
            Qwen3MoeForCausalLM,
            modeling_utils,
            tf_hub,
            huggingface_hub,
            safetensors,
            safetensors.torch,
        )

    def _stage_blob(self, blob_dir: str, path: str) -> str:
        with open(path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        with open(os.path.join(blob_dir, sha), "wb") as f:
            f.write(raw)
        return sha

    def _setup_fixtures(
        self, tmp: str
    ) -> tuple[
        dict[str, str], grpc.Server, Any, str, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        (
            AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM,
            Qwen3MoeConfig, Qwen3MoeForCausalLM, _, _, _, safetensors, st_torch,
        ) = self._require_transformers()
        auto_load: Callable[..., Any] = getattr(AutoModelForCausalLM, "from_pretrained")
        blob_dir = os.path.join(tmp, "blobs")
        os.makedirs(blob_dir)

        _manual_seed(0)
        qwen_cfg = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=64, tie_word_embeddings=True,
        )
        single_dir = os.path.join(tmp, "single")
        getattr(Qwen2ForCausalLM(qwen_cfg), "save_pretrained")(single_dir)
        single_sha = self._stage_blob(blob_dir, os.path.join(single_dir, "model.safetensors"))

        stock_qwen: Any = auto_load(single_dir, dtype=torch.bfloat16)
        stock_qwen.eval()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.no_grad():
            qwen_logits: torch.Tensor = stock_qwen(ids).logits
        qwen_inv_freq: torch.Tensor = stock_qwen.model.rotary_emb.inv_freq.clone()

        # Build a 2-shard checkpoint with model.safetensors.index.json and explicit transformers_weights.
        sharded_dir = os.path.join(tmp, "sharded")
        os.makedirs(sharded_dir)
        for cfg_name in ("config.json", "generation_config.json"):
            src = os.path.join(single_dir, cfg_name)
            if os.path.isfile(src):
                with open(src, encoding="utf-8") as f:
                    data = json.load(f)
                if cfg_name == "config.json":
                    data["transformers_weights"] = "model.safetensors.index.json"
                with open(os.path.join(sharded_dir, cfg_name), "w", encoding="utf-8") as f:
                    json.dump(data, f)
        with getattr(safetensors, "safe_open")(os.path.join(single_dir, "model.safetensors"), framework="pt") as sf:
            all_sd = {k: sf.get_tensor(k) for k in sf.keys()}
        keys = sorted(all_sd)
        mid = len(keys) // 2
        shard1, shard2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
        getattr(st_torch, "save_file")({k: all_sd[k] for k in keys[:mid]}, os.path.join(sharded_dir, shard1))
        getattr(st_torch, "save_file")({k: all_sd[k] for k in keys[mid:]}, os.path.join(sharded_dir, shard2))
        weight_map = {k: (shard1 if i < mid else shard2) for i, k in enumerate(keys)}
        with open(os.path.join(sharded_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, f)
        sharded_blobs = [
            (shard1, self._stage_blob(blob_dir, os.path.join(sharded_dir, shard1))),
            (shard2, self._stage_blob(blob_dir, os.path.join(sharded_dir, shard2))),
        ]

        # Build a Qwen3Moe checkpoint with unfused per-expert keys requiring transformers's WeightConverter.
        _manual_seed(1)
        moe_cfg = Qwen3MoeConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            num_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        )
        moe_dir = os.path.join(tmp, "moe")
        getattr(Qwen3MoeForCausalLM(moe_cfg), "save_pretrained")(moe_dir)
        moe_sha = self._stage_blob(blob_dir, os.path.join(moe_dir, "model.safetensors"))
        stock_moe: Any = auto_load(moe_dir, dtype=torch.bfloat16, experts_implementation="eager")
        stock_moe.eval()
        moe_state: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in stock_moe.state_dict().items()}

        artifacts: dict[str, list[tuple[str, str]]] = {
            "org/model:main": [("model.safetensors", single_sha)],
            "org/model:v2": [("model.safetensors", single_sha)],
            "org/sharded:main": sharded_blobs,
            "org/moe:main": [("model.safetensors", moe_sha)],
        }

        class _PretrainedServicer(_CountingServicer):
            def __init__(self) -> None:
                super().__init__(device="cpu", blob_dir=blob_dir)
                self.loaded_artifacts: list[str] = []
                self.put_bytes = 0
                self.put_shapes: list[tuple[int, ...]] = []
                self.fail_load_code: grpc.StatusCode | None = None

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
                    context.abort(self.fail_load_code, "LoadModelWeights unavailable")
                blobs = artifacts.get(request.artifact)
                if blobs is None:
                    context.abort(grpc.StatusCode.NOT_FOUND, f"unknown artifact {request.artifact}")
                staged = worker_pb2.LoadModelWeightsRequest(
                    session_id=request.session_id,
                    artifact=request.artifact,
                    tensor_names=list(request.tensor_names),
                    blobs=[worker_pb2.WeightBlob(sha256=sha, filename=fn) for fn, sha in blobs],
                )
                return super().LoadModelWeights(staged, context)

        servicer = _PretrainedServicer()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        repos = {"org/model": single_dir, "org/sharded": sharded_dir, "org/moe": moe_dir}
        return repos, server, servicer, f"127.0.0.1:{port}", ids, qwen_logits, qwen_inv_freq, moe_state

    def _redirect_hub(
        self, tf_hub: Any, repos: Mapping[str, str]
    ) -> tuple[Callable[..., Any], list[tuple[object, tuple[str, ...]]], Callable[..., Any]]:
        orig_cached_files: Callable[..., Any] = getattr(tf_hub, "cached_files")
        stock_calls: list[tuple[object, tuple[str, ...]]] = []

        def _redirect(path_or_repo_id: object, filenames: object, *args: object, **kwargs: object) -> Any:
            if isinstance(filenames, (list, tuple)):
                stock_calls.append(
                    (path_or_repo_id, tuple(str(f) for f in cast(list[object] | tuple[object, ...], filenames)))
                )
            target: object = (
                repos[path_or_repo_id]
                if isinstance(path_or_repo_id, str) and path_or_repo_id in repos
                else path_or_repo_id
            )
            return orig_cached_files(target, filenames, *args, **kwargs)

        return orig_cached_files, stock_calls, _redirect

    def test_single_shard_multi_shard_and_weight_converter_hydration(self) -> None:
        from vxpu import remote_pretrained

        AutoModelForCausalLM, _, _, _, _, _, tf_hub, _, _, _ = self._require_transformers()
        auto_load: Callable[..., Any] = getattr(AutoModelForCausalLM, "from_pretrained")
        with tempfile.TemporaryDirectory() as tmp:
            repos, server, servicer, addr, ids, qwen_logits, qwen_inv_freq, moe_state = self._setup_fixtures(tmp)
            orig_cached_files, stock_calls, redirect = self._redirect_hub(tf_hub, repos)
            try:
                setattr(tf_hub, "cached_files", redirect)
                with (
                    mock.patch("transformers.models.auto.auto_factory.resolve_revision", side_effect=self._passthrough_revision),
                    remote.enable(router=addr, device="cpu") as sess,
                ):
                    # 1. Single-shard Qwen2ForCausalLM hydrates with zero weight PutTensor uploads.
                    model: Any = auto_load("org/model", dtype=torch.bfloat16, device_map="cuda")
                    self.assertEqual(servicer.loaded_artifacts, ["org/model:main"])
                    self.assertFalse(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))
                    self.assertLess(servicer.put_bytes, 128)
                    param_shapes = {tuple(int(d) for d in p.shape) for p in model.parameters()}
                    self.assertFalse(any(shape in param_shapes for shape in servicer.put_shapes))
                    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                    q_proj = model.model.layers[0].self_attn.q_proj.weight
                    self.assertIsInstance(q_proj, remote.RemoteTensor)
                    self.assertEqual(q_proj.dtype, torch.bfloat16)
                    inv_freq = model.model.rotary_emb.inv_freq
                    self.assertIsInstance(inv_freq, remote.RemoteTensor)
                    self.assertTrue(torch.equal(inv_freq.cpu(), qwen_inv_freq))
                    self.assertEqual(len(remote_pretrained._stub_registry), 0)  # pyright: ignore[reportPrivateUsage]
                    sess.flush_frees()
                    bound_handles = {
                        t.handle for t in (*model.parameters(), *model.buffers()) if isinstance(t, remote.RemoteTensor)
                    }
                    self.assertEqual(sess.stats().live_tensors, len(bound_handles))
                    with torch.no_grad():
                        self.assertTrue(torch.equal(model(ids.to("cuda")).logits.cpu(), qwen_logits))

                    # Explicit revision is forwarded as artifact tag.
                    _ = auto_load("org/model", revision="v2", dtype=torch.bfloat16, device_map="auto")
                    self.assertEqual(servicer.loaded_artifacts, ["org/model:main", "org/model:v2"])

                    # 2. Multi-shard checkpoint downloads index JSON normally and serves both shards from stubs.
                    stock_calls.clear()
                    put_bytes_before = servicer.put_bytes
                    sharded_model: Any = auto_load("org/sharded", dtype=torch.bfloat16, device_map="cuda")
                    self.assertEqual(servicer.loaded_artifacts[-1], "org/sharded:main")
                    self.assertTrue(any(f.endswith(".safetensors.index.json") for _, fs in stock_calls for f in fs))
                    self.assertFalse(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))
                    self.assertLess(servicer.put_bytes - put_bytes_before, 128)
                    with torch.no_grad():
                        self.assertTrue(torch.equal(sharded_model(ids.to("cuda")).logits.cpu(), qwen_logits))

                    # 3. WeightConverter model (Qwen3Moe expert fusion) runs on worker with zero weight uploads.
                    stock_calls.clear()
                    put_bytes_before = servicer.put_bytes
                    moe_model: Any = auto_load(
                        "org/moe", dtype=torch.bfloat16, device_map="cuda", experts_implementation="eager"
                    )
                    self.assertEqual(servicer.loaded_artifacts[-1], "org/moe:main")
                    self.assertFalse(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))
                    self.assertLess(servicer.put_bytes - put_bytes_before, 128)
                    gate_up = moe_model.model.layers[0].mlp.experts.gate_up_proj
                    self.assertIsInstance(gate_up, remote.RemoteTensor)
                    self.assertEqual(gate_up.dtype, torch.bfloat16)
                    for key, want in moe_state.items():
                        got = moe_model.state_dict()[key]
                        self.assertIsInstance(got, remote.RemoteTensor)
                        self.assertTrue(torch.equal(got.cpu(), want), f"mismatch on {key}")

                    # 4. Sequential per-shard hf_hub_download calls after downloading an index file
                    #    must cleanly partition shard keys without duplication and resolve symlinked stubs.
                    idx_file = os.path.join(repos["org/sharded"], "model.safetensors.index.json")
                    with open(idx_file, encoding="utf-8") as f:
                        idx_weight_map: dict[str, str] = json.load(f)["weight_map"]
                    s1_want = {k for k, s in idx_weight_map.items() if s == "model-00001-of-00002.safetensors"}
                    s2_want = {k for k, s in idx_weight_map.items() if s == "model-00002-of-00002.safetensors"}
                    _, _, _, _, _, _, _, _, st_pkg, _ = self._require_transformers()

                    def _fake_download(repo_id: str, filename: str, **_kw: object) -> str:
                        if repo_id == "org/sharded" and filename == "model.safetensors.index.json":
                            return idx_file
                        raise AssertionError(f"unexpected stock download {repo_id}/{filename}")

                    wrapped_dl = remote_pretrained._make_hub_wrapper(  # pyright: ignore[reportPrivateUsage]
                        _fake_download, repo_param="repo_id", files_param="filename", multi=False
                    )
                    with remote_pretrained._hydration_scope(sess, "org/sharded", "main"):  # pyright: ignore[reportPrivateUsage]
                        self.assertEqual(wrapped_dl("org/sharded", "model.safetensors.index.json"), idx_file)
                        stub1: str = wrapped_dl("org/sharded", "model-00001-of-00002.safetensors")
                        stub2: str = wrapped_dl("org/sharded", "model-00002-of-00002.safetensors")
                        link1 = os.path.join(tmp, "symlink-shard1.safetensors")
                        os.symlink(stub1, link1)
                        with getattr(st_pkg, "safe_open")(link1, framework="pt") as sf1:
                            s1_keys = set(sf1.keys())
                        with getattr(st_pkg, "safe_open")(stub2, framework="pt") as sf2:
                            s2_keys = set(sf2.keys())
                        self.assertEqual(s1_keys, s1_want)
                        self.assertEqual(s2_keys, s2_want)
                        self.assertEqual(s1_keys & s2_keys, set())
            finally:
                remote.disable()
                setattr(tf_hub, "cached_files", orig_cached_files)
                server.stop(grace=1)
                servicer.close()

    def test_fallbacks_disable_unhook_and_stub_cleanup(self) -> None:
        from vxpu import remote_pretrained

        (
            AutoModelForCausalLM, _, _, _, _, modeling_utils, tf_hub, hf_hub, safetensors, st_torch
        ) = self._require_transformers()
        auto_load: Callable[..., Any] = getattr(AutoModelForCausalLM, "from_pretrained")
        pretrained_cls = modeling_utils.PreTrainedModel
        _ = getattr(hf_hub, "hf_hub_download")

        with tempfile.TemporaryDirectory() as tmp:
            repos, server, servicer, addr, ids, qwen_logits, _, _ = self._setup_fixtures(tmp)
            orig_cached_files, stock_calls, redirect = self._redirect_hub(tf_hub, repos)
            try:
                setattr(tf_hub, "cached_files", redirect)
                saved_hooks = [
                    (pretrained_cls, "from_pretrained", pretrained_cls.__dict__["from_pretrained"]),
                    (tf_hub, "cached_files", tf_hub.__dict__["cached_files"]),
                    (tf_hub, "hf_hub_download", tf_hub.__dict__["hf_hub_download"]),
                    (modeling_utils, "safe_open", modeling_utils.__dict__["safe_open"]),
                    (safetensors, "safe_open", safetensors.__dict__["safe_open"]),
                    (st_torch, "load_file", st_torch.__dict__["load_file"]),
                ]
                pre_hf_download = getattr(hf_hub, "hf_hub_download")
                with mock.patch("transformers.models.auto.auto_factory.resolve_revision", side_effect=self._passthrough_revision):
                    with remote.enable(router=addr, device="cpu"):
                        for owner, attr, pre in saved_hooks:
                            self.assertIsNot(owner.__dict__[attr], pre)
                        self.assertIsNot(getattr(hf_hub, "hf_hub_download"), pre_hf_download)

                        # Local directory bypasses LoadModelWeights and uploads via PutTensor.
                        local_model: Any = auto_load(repos["org/model"], dtype=torch.bfloat16, device_map="cuda")
                        self.assertEqual(servicer.loaded_artifacts, [])
                        self.assertGreater(servicer.put_bytes, 1024)
                        with torch.no_grad():
                            self.assertTrue(torch.equal(local_model(ids.to("cuda")).logits.cpu(), qwen_logits))

                        # Non-remote device_map ("cpu" and None) bypasses LoadModelWeights.
                        cpu_model: Any = auto_load("org/model", dtype=torch.bfloat16, device_map="cpu")
                        none_model: Any = auto_load("org/model", dtype=torch.bfloat16)
                        self.assertEqual(servicer.loaded_artifacts, [])
                        self.assertNotIsInstance(cpu_model.model.embed_tokens.weight, remote.RemoteTensor)
                        self.assertNotIsInstance(none_model.model.embed_tokens.weight, remote.RemoteTensor)

                        # FAILED_PRECONDITION logs warning and falls straight through to stock download.
                        servicer.fail_load_code = grpc.StatusCode.FAILED_PRECONDITION
                        stock_calls.clear()
                        bytes_before = servicer.put_bytes
                        with self.assertLogs("vxpu.remote_pretrained", level="WARNING") as logs:
                            fb_model: Any = auto_load("org/model", dtype=torch.bfloat16, device_map="cuda")
                        self.assertEqual(servicer.loaded_artifacts, ["org/model:main"])
                        self.assertTrue(any("FAILED_PRECONDITION" in m for m in logs.output))
                        self.assertTrue(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))
                        self.assertGreater(servicer.put_bytes - bytes_before, 1024)
                        self.assertEqual(len(remote_pretrained._stub_registry), 0)  # pyright: ignore[reportPrivateUsage]
                        with torch.no_grad():
                            self.assertTrue(torch.equal(fb_model(ids.to("cuda")).logits.cpu(), qwen_logits))
                        servicer.fail_load_code = None

                    # disable() restores every patched attribute cleanly.
                    for owner, attr, pre in saved_hooks:
                        self.assertIs(owner.__dict__[attr], pre)
                    self.assertIs(getattr(hf_hub, "hf_hub_download"), pre_hf_download)

                    # VXPU_REMOTE_PRETRAINED=0 disables all hooks.
                    servicer.loaded_artifacts.clear()
                    with (
                        mock.patch.dict(os.environ, {"VXPU_REMOTE_PRETRAINED": "0"}),
                        remote.enable(router=addr, device="cpu"),
                    ):
                        for owner, attr, pre in saved_hooks:
                            self.assertIs(owner.__dict__[attr], pre)
                        self.assertIs(getattr(hf_hub, "hf_hub_download"), pre_hf_download)
                        _ = auto_load("org/model", dtype=torch.bfloat16, device_map="cuda")
                        self.assertEqual(servicer.loaded_artifacts, [])
            finally:
                remote.disable()
                setattr(tf_hub, "cached_files", orig_cached_files)
                server.stop(grace=1)
                servicer.close()

    def test_overlapping_sessions_and_thread_isolation(self) -> None:
        AutoModelForCausalLM, _, _, _, _, modeling_utils, tf_hub, _, _, _ = self._require_transformers()
        auto_load: Callable[..., Any] = getattr(AutoModelForCausalLM, "from_pretrained")
        pretrained_cls = modeling_utils.PreTrainedModel

        with tempfile.TemporaryDirectory() as tmp:
            repos, server, servicer, addr, ids, qwen_logits, _, _ = self._setup_fixtures(tmp)
            orig_cached_files, stock_calls, redirect = self._redirect_hub(tf_hub, repos)
            s1: remote.RemoteSession | None = None
            s2: remote.RemoteSession | None = None
            try:
                setattr(tf_hub, "cached_files", redirect)
                pre_from_pretrained = pretrained_cls.__dict__["from_pretrained"]
                pre_cached_files = tf_hub.__dict__["cached_files"]
                with mock.patch("transformers.models.auto.auto_factory.resolve_revision", side_effect=self._passthrough_revision):
                    s1_ready = threading.Event()
                    s1_release = threading.Event()
                    s1_err: list[BaseException] = []

                    def _bg_session() -> None:
                        bg: remote.RemoteSession | None = None
                        try:
                            bg = remote.RemoteSession(router=addr, device="cpu", target="", namespace="", timeout=30.0)
                            s1_ready.set()
                            s1_release.wait(timeout=30.0)
                        except BaseException as exc:
                            s1_err.append(exc)
                            s1_ready.set()
                        finally:
                            if bg is not None:
                                bg.close()

                    bg_thread = threading.Thread(target=_bg_session)
                    bg_thread.start()
                    self.assertTrue(s1_ready.wait(timeout=30.0))
                    self.assertEqual(s1_err, [])
                    self.assertIsNot(pretrained_cls.__dict__["from_pretrained"], pre_from_pretrained)

                    # Main thread has no session yet, so bg_thread must not hijack it.
                    _ = auto_load("org/model", dtype=torch.bfloat16, device_map="cpu")
                    self.assertEqual(servicer.loaded_artifacts, [])
                    self.assertTrue(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))

                    # Open direct RemoteSession s2 on main thread, hydrate while s1 is active,
                    # then close s1 first (out of order) and verify hooks stay installed until s2 closes.
                    s2 = remote.RemoteSession(router=addr, device="cpu", target="", namespace="", timeout=30.0)
                    stock_calls.clear()
                    model: Any = auto_load("org/model", dtype=torch.bfloat16, device_map="cuda")
                    self.assertEqual(servicer.loaded_artifacts, ["org/model:main"])
                    self.assertFalse(any(f.endswith(".safetensors") for _, fs in stock_calls for f in fs))
                    self.assertLess(servicer.put_bytes, 128)
                    with torch.no_grad():
                        self.assertTrue(torch.equal(model(ids.to("cuda")).logits.cpu(), qwen_logits))

                    s1_release.set()
                    bg_thread.join(timeout=30.0)
                    self.assertEqual(s1_err, [])
                    self.assertIsNot(pretrained_cls.__dict__["from_pretrained"], pre_from_pretrained)
                    self.assertIsNot(tf_hub.__dict__["cached_files"], pre_cached_files)

                    s2.close()
                    s2 = None
                    self.assertIs(pretrained_cls.__dict__["from_pretrained"], pre_from_pretrained)
                    self.assertIs(tf_hub.__dict__["cached_files"], pre_cached_files)

                    # Same-thread overlapping sessions closed out of order also restore cleanly.
                    s1 = remote.RemoteSession(router=addr, device="cpu", target="", namespace="", timeout=30.0)
                    s2 = remote.RemoteSession(router=addr, device="cpu", target="", namespace="", timeout=30.0)
                    s1.close()
                    s1 = None
                    self.assertIsNot(pretrained_cls.__dict__["from_pretrained"], pre_from_pretrained)
                    s2.close()
                    s2 = None
                    self.assertIs(pretrained_cls.__dict__["from_pretrained"], pre_from_pretrained)
                    self.assertIs(tf_hub.__dict__["cached_files"], pre_cached_files)
            finally:
                if s1 is not None:
                    s1.close()
                if s2 is not None:
                    s2.close()
                remote.disable()
                setattr(tf_hub, "cached_files", orig_cached_files)
                server.stop(grace=1)
                servicer.close()


def _apply_requires_cuda(cls: type[unittest.TestCase]) -> type[unittest.TestCase]:
    if not _has_torch:
        return unittest.skip("requires torch and grpc")(cls)
    return testutil.requires_cuda(cls)


@_apply_requires_cuda
class TestRemoteFrontendCUDA(unittest.TestCase):
    def test_cuda_worker_matches_local_cuda(self) -> None:
        server, servicer = worker_server.create_server(device="cuda", keep_alive_s=0)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            gen = torch.Generator().manual_seed(0)
            ref_fc0 = torch.nn.Linear(32, 64)
            ref_mlp = torch.nn.Sequential(ref_fc0, torch.nn.SiLU(), torch.nn.Linear(64, 16)).eval()
            rem_fc0 = torch.nn.Linear(32, 64)
            rem_mlp = torch.nn.Sequential(rem_fc0, torch.nn.SiLU(), torch.nn.Linear(64, 16)).eval()
            rem_mlp.load_state_dict(ref_mlp.state_dict())
            x = torch.randn((4, 32), generator=gen, dtype=torch.float32)

            ref_mlp.to("cuda")
            with torch.no_grad():
                ref_out: torch.Tensor = ref_mlp(x.to("cuda")).cpu()
                ref_q8, _ = _quantize_int8_per_channel(ref_fc0.weight.detach())
                ref_q4, _ = _quantize_int4_packed(ref_fc0.weight.detach())
                ref_q8_cpu = ref_q8.cpu()
                ref_q4_cpu = ref_q4.cpu()

            orig_avail = torch.cuda.is_available
            orig_empty_cache = torch.cuda.empty_cache
            with remote.enable(router=f"127.0.0.1:{port}", device="cuda") as sess:
                self.assertIs(torch.cuda.is_available, orig_avail)
                self.assertIs(torch.cuda.empty_cache, orig_empty_cache)
                self.assertTrue(sess.remote_device.startswith("cuda:"))
                dev = torch.device(sess.remote_device)
                cuda_props: Any = getattr(torch.cuda, "get_device_properties")(dev)
                self.assertEqual(sess.remote_device_properties.name, cuda_props.name)
                self.assertEqual(
                    (sess.remote_device_properties.major, sess.remote_device_properties.minor),
                    torch.cuda.get_device_capability(dev),
                )
                self.assertEqual(sess.remote_device_properties.total_memory, cuda_props.total_memory)
                self.assertGreater(sess.remote_device_properties.free_memory, 0)
                self.assertLessEqual(
                    sess.remote_device_properties.free_memory, sess.remote_device_properties.total_memory
                )
                self.assertEqual(
                    sess.remote_device_properties.multi_processor_count, cuda_props.multi_processor_count
                )
                self.assertEqual(
                    sess.remote_device_properties.memory_bus_width, getattr(cuda_props, "memory_bus_width", 0)
                )
                self.assertEqual(
                    sess.remote_device_properties.L2_cache_size, getattr(cuda_props, "L2_cache_size", 0)
                )
                self.assertEqual(
                    sess.remote_device_properties.warp_size, getattr(cuda_props, "warp_size", 0)
                )
                rem_mlp.to("cuda")
                with torch.no_grad():
                    rem_out: torch.Tensor = rem_mlp(x.to("cuda"))
                    rem_q8, _ = _quantize_int8_per_channel(rem_fc0.weight.detach())
                    rem_q4, _ = _quantize_int4_packed(rem_fc0.weight.detach())
                self.assertIsInstance(rem_out, remote.RemoteTensor)
                torch.testing.assert_close(rem_out.cpu(), ref_out, atol=1e-5, rtol=1e-5)
                self.assertTrue(torch.equal(rem_q8.cpu(), ref_q8_cpu))
                self.assertTrue(torch.equal(rem_q4.cpu(), ref_q4_cpu))
        finally:
            remote.disable()
            server.stop(grace=1)
            servicer.close()


if __name__ == "__main__":
    unittest.main()
