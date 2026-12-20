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

"""Tests for opt-in PrivateUse1 hardware-agnostic logical device mode in vxpu.remote."""

from __future__ import annotations

from collections.abc import Callable
from concurrent import futures
import copy
import importlib.util
import tempfile
from typing import Any
import unittest

import grpc
import torch
import torch.nn as nn

from vxpu import remote, remote_pretrained, worker_pb2, worker_pb2_grpc, worker_server

_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


def _call(obj: object, attr: str, *args: object) -> Any:
    fn: Callable[..., Any] = getattr(obj, attr)
    return fn(*args)


class _CountingWorkerServicer(worker_server.TensorWorkerServicer):
    def __init__(self) -> None:
        super().__init__(default_device="cpu", keep_alive_s=0)
        self.report_cuda_gpu = False
        self.define_count = self.call_count = self.sync_count = 0

    def CreateSession(
        self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CreateSessionResponse:
        resp = super().CreateSession(request, context)
        if self.report_cuda_gpu:
            resp.device = "cuda:0"
            resp.device_properties.name = "NVIDIA H100 80GB"
            resp.device_properties.major, resp.device_properties.minor = 9, 0
            resp.device_properties.total_memory_bytes = 80 * 1024**3
        return resp

    def DefineFunction(
        self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.DefineFunctionResponse:
        self.define_count += 1
        return super().DefineFunction(request, context)

    def CallFunction(
        self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CallFunctionResponse:
        self.call_count += 1
        return super().CallFunction(request, context)

    def Sync(self, request: worker_pb2.SyncRequest, context: grpc.ServicerContext) -> worker_pb2.SyncResponse:
        self.sync_count += 1
        return super().Sync(request, context)


class RemoteLogicalDeviceTest(unittest.TestCase):
    servicer: _CountingWorkerServicer
    server: grpc.Server
    address: str

    def setUp(self) -> None:
        self.servicer = _CountingWorkerServicer()
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        worker_pb2_grpc.add_TensorWorkerServicer_to_server(self.servicer, self.server)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.address = f"127.0.0.1:{port}"

    def tearDown(self) -> None:
        remote.disable()
        torch.compiler.reset()
        self.server.stop(0).wait()

    def test_eager_training_and_cuda_isolation(self) -> None:
        """Verifies eager ops, autograd, AdamW, autocast, and no CUDA leakage on a CUDA-reporting worker."""
        had_local_cuda = torch.cuda.is_available()
        self.servicer.report_cuda_gpu = True
        with self.assertRaises(ValueError):
            remote.enable(router=self.address, device="vxpu:1")

        with remote.enable(router=self.address, logical=True) as sess:
            vxpu_mod: Any = getattr(torch, "vxpu")
            self.assertTrue(sess.logical and not sess.cuda_shimmed)
            self.assertEqual(sess.device, torch.device("vxpu", 0))
            self.assertEqual(torch.cuda.is_available(), had_local_cuda)
            self.assertTrue(vxpu_mod.is_available() and torch.accelerator.is_available())

            zeros = torch.zeros((2, 3), device="vxpu")
            self.assertIsInstance(zeros, remote.RemoteTensor)
            self.assertEqual(zeros.device, torch.device("vxpu", 0))
            self.assertTrue(bool(getattr(zeros, "is_vxpu")))
            vxpu_mod.synchronize()
            self.assertGreaterEqual(self.servicer.sync_count, 1)

            _call(torch, "manual_seed", 0)
            ref = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 2))
            rem = copy.deepcopy(ref).to("vxpu")
            ref_opt, rem_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2), torch.optim.AdamW(rem.parameters(), lr=1e-2)
            x = torch.randn(3, 4)
            for _ in range(2):
                ref_opt.zero_grad()
                _call(ref(x).pow(2).mean(), "backward")
                _call(ref_opt, "step")
                rem_opt.zero_grad()
                _call(rem(_call(x, "vxpu")).pow(2).mean(), "backward")
                _call(rem_opt, "step")
            for rp, mp in zip(ref.parameters(), rem.parameters(), strict=True):
                torch.testing.assert_close(mp.cpu(), rp, atol=1e-5, rtol=1e-4)
            with torch.amp.autocast("vxpu", dtype=torch.bfloat16):
                self.assertEqual(rem(x.to("vxpu")).dtype, torch.bfloat16)

        self.assertFalse(bool(getattr(torch, "vxpu").is_available()))
        self.assertEqual(torch.cuda.is_available(), had_local_cuda)

    def test_torch_compile_inference_training_and_optimizer(self) -> None:
        """Verifies default torch.compile lowers inference, AOTAutograd, and optimizer.step on 'vxpu'."""
        with remote.enable(router=self.address, device="vxpu"):
            def infer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return torch.relu(a @ b) + a[:, :2]

            compiled_infer: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.compile(infer)
            a, b = torch.randn(4, 4), torch.randn(4, 2)
            self.servicer.define_count = self.servicer.call_count = 0
            got, got2 = compiled_infer(a.to("vxpu"), b.to("vxpu")), compiled_infer(a.to("vxpu"), b.to("vxpu"))
            torch.testing.assert_close(got.cpu(), infer(a, b), atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(got2.cpu(), infer(a, b), atol=1e-5, rtol=1e-4)
            self.assertEqual((self.servicer.define_count, self.servicer.call_count), (1, 2))

            _call(torch, "manual_seed", 1)
            ref = nn.Sequential(nn.Linear(4, 6), nn.GELU(), nn.Linear(6, 2))
            rem = copy.deepcopy(ref).to("vxpu")
            ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2)
            rem_opt = torch.optim.AdamW(rem.parameters(), lr=1e-2, capturable=True)
            compiled_model: Callable[[torch.Tensor], torch.Tensor] = torch.compile(rem)
            step_fn: Callable[[], object] = getattr(rem_opt, "step")
            compiled_step: Callable[[], object] = torch.compile(step_fn)
            self.servicer.define_count = self.servicer.call_count = 0
            for _ in range(2):
                x = torch.randn(3, 4)
                ref_opt.zero_grad()
                _call(ref(x).pow(2).mean(), "backward")
                _call(ref_opt, "step")
                rem_opt.zero_grad()
                _call(compiled_model(x.to("vxpu")).pow(2).mean(), "backward")
                compiled_step()
            self.assertGreaterEqual(self.servicer.define_count, 3)
            self.assertGreaterEqual(self.servicer.call_count, 6)
            for rp, mp in zip(ref.parameters(), rem.parameters(), strict=True):
                torch.testing.assert_close(mp.cpu(), rp, atol=1e-5, rtol=1e-4)

    @unittest.skipUnless(_HAS_TRANSFORMERS, "transformers not installed")
    def test_transformers_causal_lm_forward_and_generate(self) -> None:
        """Verifies tiny AutoModelForCausalLM from_pretrained, forward, and greedy generate on 'vxpu'."""
        from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

        _call(torch, "manual_seed", 0)
        cfg = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        )
        cpu_lm: Any = Qwen2ForCausalLM(cfg).eval()
        ids = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
        with torch.no_grad():
            ref_logits: torch.Tensor = cpu_lm(ids).logits
            ref_gen: torch.Tensor = cpu_lm.generate(ids, max_new_tokens=3, do_sample=False)

        with tempfile.TemporaryDirectory() as tmpdir, remote.enable(router=self.address, logical=True) as sess:
            self.assertTrue(remote_pretrained._targets_remote_device(sess, "vxpu"))  # pyright: ignore[reportPrivateUsage]
            self.assertTrue(remote_pretrained._targets_remote_device(sess, {"": "vxpu"}))  # pyright: ignore[reportPrivateUsage]
            cpu_lm.save_pretrained(tmpdir)
            rem_lm: Any = getattr(AutoModelForCausalLM, "from_pretrained")(tmpdir, device_map="vxpu").eval()
            first_param = next(rem_lm.parameters())
            self.assertIsInstance(first_param.data, remote.RemoteTensor)
            self.assertEqual(first_param.device, torch.device("vxpu", 0))
            with torch.no_grad():
                rem_logits: torch.Tensor = rem_lm(ids.to("vxpu")).logits
                rem_gen: torch.Tensor = rem_lm.generate(ids.to("vxpu"), max_new_tokens=3, do_sample=False)
            self.assertIsInstance(rem_logits, remote.RemoteTensor)
            torch.testing.assert_close(rem_logits.cpu(), ref_logits, atol=1e-4, rtol=1e-4)
            self.assertTrue(torch.equal(rem_gen.cpu(), ref_gen))


if __name__ == "__main__":
    unittest.main()
