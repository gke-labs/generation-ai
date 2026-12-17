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

from collections.abc import Callable
from concurrent import futures
import copy
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import tempfile
import threading
from typing import TYPE_CHECKING, Any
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
                "FreeTensors": 0,
                "Sync": 0,
                "CloseSession": 0,
            }
            self.piggybacked_frees: int = 0
            self.fail_next_free: bool = False
            self.sync_waits: list[bool | None] = []

        def PutTensor(
            self, request: worker_pb2.PutTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.PutTensorResponse:
            self.counts["PutTensor"] += 1
            return super().PutTensor(request, context)

        def GetTensor(
            self, request: worker_pb2.GetTensorRequest, context: grpc.ServicerContext
        ) -> worker_pb2.GetTensorResponse:
            self.counts["GetTensor"] += 1
            return super().GetTensor(request, context)

        def RunOp(
            self, request: worker_pb2.RunOpRequest, context: grpc.ServicerContext
        ) -> worker_pb2.RunOpResponse:
            self.counts["RunOp"] += 1
            self.piggybacked_frees += len(request.free_handles)
            return super().RunOp(request, context)

        def FreeTensors(
            self, request: worker_pb2.FreeTensorsRequest, context: grpc.ServicerContext
        ) -> worker_pb2.FreeTensorsResponse:
            self.counts["FreeTensors"] += 1
            if self.fail_next_free:
                self.fail_next_free = False
                context.abort(grpc.StatusCode.UNAVAILABLE, "injected FreeTensors failure")
            return super().FreeTensors(request, context)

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

        def CreateSession(
            self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CreateSessionResponse:
            self.requested_devices.append(request.device)
            if request.device not in ("", "tpu", "tpu:0", "xla", "xla:0"):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"unexpected device {request.device!r}")
            resp = super().CreateSession(worker_pb2.CreateSessionRequest(device="cpu"), context)
            return worker_pb2.CreateSessionResponse(session_id=resp.session_id, device="xla:0")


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

    def test_lazy_reexport_and_cuda_shim_reversibility(self) -> None:
        import vxpu

        self.assertIs(vxpu.remote, remote)
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            orig_avail = torch.cuda.is_available
            orig_count = torch.cuda.device_count
            orig_lazy = getattr(torch.cuda, "_lazy_init")
            orig_bf16 = torch.cuda.is_bf16_supported
            orig_capturing = torch.cuda.is_current_stream_capturing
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
                self.assertEqual(torch.cuda.get_device_capability(0), (0, 0))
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
            self.assertIs(torch.cuda.is_current_stream_capturing, orig_capturing)
            self.assertIs(torch.cuda.manual_seed, orig_seed)
            self.assertIs(torch.cuda.random.manual_seed, orig_rand_seed)
            self.assertIs(torch.accelerator.current_device_index, orig_accel_idx)
            self.assertIs(torch.accelerator.set_device_index, orig_accel_set)
            self.assertIs(torch.accelerator.current_stream, orig_accel_stream)
            self.assertIs(torch.accelerator.synchronize, orig_accel_sync)
            self.assertIs(torch.accelerator.empty_cache, orig_accel_empty)
        self.assertEqual(self.servicer.counts["CloseSession"], 1)
        remote.disable()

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
            self.assertGreater(self.servicer.piggybacked_frees, 0)

            more = [torch.zeros((2, 2), device="cuda") for _ in range(5)]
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
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "k8s://", "VXPU_ROUTER": ""}):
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
        with mock.patch.dict(os.environ, {"VXPU_SERVER": "", "VXPU_ROUTER": ""}):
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
            del tmp
            gc.collect()
            sess.sync()
            remote.sync()
            self.assertGreaterEqual(self.servicer.counts["FreeTensors"], 1)

            # Verify non-blocking step barriers flush frees and pass wait=False.
            frees_before = self.servicer.counts["FreeTensors"]
            tmp2 = torch.ones((2, 2), device="xla")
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

        self.assertEqual(self.servicer.counts["CloseSession"], 1)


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
