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
import gc
import os
import tempfile
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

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

    class _CountingServicer(worker_server.TensorWorkerServicer):
        """TensorWorkerServicer subclass that counts RPCs to verify zero round-trips."""

        def __init__(self, device: str) -> None:
            super().__init__(default_device=device, keep_alive_s=0)
            self.counts: dict[str, int] = {
                "PutTensor": 0,
                "GetTensor": 0,
                "RunOp": 0,
                "FreeTensors": 0,
                "CloseSession": 0,
            }
            self.piggybacked_frees: int = 0
            self.fail_next_free: bool = False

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

        def CloseSession(
            self, request: worker_pb2.CloseSessionRequest, context: grpc.ServicerContext
        ) -> worker_pb2.CloseSessionResponse:
            self.counts["CloseSession"] += 1
            return super().CloseSession(request, context)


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

            with remote.enable(router=self.addr, device="cpu") as sess:
                self.assertIs(remote.active_session(), sess)
                self.assertTrue(torch.cuda.is_available())
                self.assertEqual(torch.cuda.device_count(), 1)
                self.assertEqual(torch.cuda.current_device(), 0)
                self.assertIn("vXPU Remote", torch.cuda.get_device_name(0))
                props: Any = getattr(torch.cuda, "get_device_properties")(0)
                self.assertEqual(props.major, 0)
                self.assertEqual(torch.cuda.get_device_capability(0), (0, 0))
                torch.cuda.set_device(0)
                torch.cuda.synchronize()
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
                self.assertIsInstance(torch.cuda.device(0), torch.cuda.device)
                from_meta = torch.empty_like(torch.empty((2, 3), dtype=torch.float32, device="meta"), device="cuda")
                self.assertIsInstance(from_meta, remote.RemoteTensor)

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
            self.assertTrue(os.path.exists(os.path.join(out_dir, "model.safetensors")))
            reloaded: Any = auto_cls.from_pretrained(
                out_dir, dtype=torch.bfloat16, device_map="cpu"
            ).eval()
            with torch.no_grad():
                rel_gen: torch.Tensor = reloaded.generate(ids, max_new_tokens=6, do_sample=False)
            self.assertTrue(torch.equal(rel_gen, ref_gen))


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
