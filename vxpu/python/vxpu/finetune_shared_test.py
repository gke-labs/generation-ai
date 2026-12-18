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

"""Multi-session integration test for shared-base LoRA fine-tuning on one TensorWorker."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent import futures
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing
from multiprocessing.queues import Queue as MpQueue
from multiprocessing.synchronize import Event as MpEvent
import os
import struct
import tempfile
import threading
from typing import TypedDict
import unittest
from urllib.parse import parse_qs, urlparse

import grpc
import torch
from torch import nn
import torch.nn.functional as F

from vxpu import remote, worker_pb2, worker_pb2_grpc, worker_server

_BASE_ARTIFACT = "org/shared-base:v1"
_IN_DIM, _HIDDEN_DIM, _OUT_DIM, _RANK, _STEPS, _LR = 8, 8, 4, 4, 4, 5e-2


class _SessionConfig(TypedDict):
    label: str
    addr: str
    base_artifact: str
    save_artifact: str
    lora_a: bytes
    lora_b: bytes
    x: bytes
    target: bytes


class _SessionOutcome(TypedDict):
    label: str
    session_id: str
    error: str
    read_only_rejected: bool
    losses: list[float]
    saved_artifact: str
    saved_digest: str
    saved_tensor_count: int
    grad_a: bytes
    grad_b: bytes
    base_fc1: bytes
    base_fc2: bytes


def _manual_seed(seed: int) -> None:
    seed_fn: Callable[[int], object] = getattr(torch, "manual_seed")
    seed_fn(seed)


def _backward(loss: torch.Tensor) -> None:
    bw: Callable[[], None] = getattr(loss, "backward")
    bw()


def _opt_step(opt: torch.optim.Optimizer) -> None:
    step_fn: Callable[[], object] = getattr(opt, "step")
    step_fn()


def _f32_from_bytes(raw: bytes, shape: list[int]) -> torch.Tensor:
    return worker_server.bytes_to_tensor(raw, shape, "float32", torch.device("cpu"))


def _write_safetensors(blob_dir: str, tensors: Mapping[str, torch.Tensor]) -> tuple[str, bytes]:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in sorted(tensors.items()):
        raw = worker_server.tensor_to_bytes(tensor)
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    sha = hashlib.sha256(payload).hexdigest()
    with open(os.path.join(blob_dir, sha), "wb") as f:
        f.write(payload)
    return sha, payload


def _decode_safetensors(blob_dir: str, sha: str, payload: bytes) -> dict[str, torch.Tensor]:
    path = os.path.join(blob_dir, sha)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(payload)
    sources = worker_server.inspect_safetensors_blobs(
        blob_dir, [worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")], []
    )
    return {
        src.tensor_name: worker_server.bytes_to_tensor(
            payload[src.data_offset : src.data_offset + src.nbytes],
            list(src.shape),
            worker_server.dtype_to_name(src.dtype),
            torch.device("cpu"),
        )
        for src in sources
    }


class _SharedBaseLoRA(nn.Module):
    """Frozen two-layer base MLP with a trainable low-rank adapter on layer 1."""

    def __init__(
        self, fc1_weight: torch.Tensor, fc2_weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor
    ) -> None:
        super().__init__()
        self.fc1_weight = nn.Parameter(fc1_weight, requires_grad=False)
        self.fc2_weight = nn.Parameter(fc2_weight, requires_grad=False)
        self.lora_a = nn.Parameter(lora_a, requires_grad=True)
        self.lora_b = nn.Parameter(lora_b, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.fc1_weight) + F.linear(F.linear(x, self.lora_a), self.lora_b)
        return F.linear(F.silu(h), self.fc2_weight)


def _train_cpu_reference(
    fc1: torch.Tensor,
    fc2: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    x: torch.Tensor,
    target: torch.Tensor,
) -> tuple[list[float], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model = _SharedBaseLoRA(fc1.clone(), fc2.clone(), lora_a.clone(), lora_b.clone())
    opt = torch.optim.AdamW([model.lora_a, model.lora_b], lr=_LR)
    losses: list[float] = []
    last_grads: dict[str, torch.Tensor] = {}
    for _ in range(_STEPS):
        opt.zero_grad()
        loss = F.mse_loss(model(x), target)
        losses.append(float(loss.item()))
        _backward(loss)
        assert model.lora_a.grad is not None and model.lora_b.grad is not None
        last_grads = {"lora_a": model.lora_a.grad.detach().clone(), "lora_b": model.lora_b.grad.detach().clone()}
        _opt_step(opt)
    return losses, {"lora_a": model.lora_a.detach().clone(), "lora_b": model.lora_b.detach().clone()}, last_grads


class _LocalModelstoreServicer(worker_server.TensorWorkerServicer):
    """TensorWorkerServicer wiring LoadModelWeights and SaveModelWeights to a local modelstore."""

    def __init__(self, blob_dir: str, modelstore_url: str) -> None:
        super().__init__(default_device="cpu", keep_alive_s=0, blob_dir=blob_dir, modelstore_url=modelstore_url)
        self._stats_lock = threading.Lock()
        self.artifacts: dict[str, str] = {}
        self.create_models: list[str] = []
        self.define_counts: dict[str, int] = {}
        self.call_counts: dict[str, int] = {}
        self.get_counts: dict[str, int] = {}
        self.save_get_deltas: dict[str, int] = {}

    def CreateSession(
        self, request: worker_pb2.CreateSessionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CreateSessionResponse:
        with self._stats_lock:
            self.create_models.append(request.model)
        return super().CreateSession(request, context)

    def LoadModelWeights(
        self, request: worker_pb2.LoadModelWeightsRequest, context: grpc.ServicerContext
    ) -> worker_pb2.LoadModelWeightsResponse:
        if not request.blobs and request.artifact:
            with self._stats_lock:
                sha = self.artifacts.get(request.artifact, "")
            if not sha:
                context.abort(grpc.StatusCode.NOT_FOUND, f"unknown artifact {request.artifact!r}")
            request = worker_pb2.LoadModelWeightsRequest(
                session_id=request.session_id,
                artifact=request.artifact,
                tensor_names=list(request.tensor_names),
                blobs=[worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")],
            )
        return super().LoadModelWeights(request, context)

    def DefineFunction(
        self, request: worker_pb2.DefineFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.DefineFunctionResponse:
        with self._stats_lock:
            self.define_counts[request.session_id] = self.define_counts.get(request.session_id, 0) + 1
        return super().DefineFunction(request, context)

    def CallFunction(
        self, request: worker_pb2.CallFunctionRequest, context: grpc.ServicerContext
    ) -> worker_pb2.CallFunctionResponse:
        with self._stats_lock:
            self.call_counts[request.session_id] = self.call_counts.get(request.session_id, 0) + 1
        return super().CallFunction(request, context)

    def GetTensor(
        self, request: worker_pb2.GetTensorRequest, context: grpc.ServicerContext
    ) -> worker_pb2.GetTensorResponse:
        with self._stats_lock:
            self.get_counts[request.session_id] = self.get_counts.get(request.session_id, 0) + 1
        return super().GetTensor(request, context)

    def SaveModelWeights(
        self, request: worker_pb2.SaveModelWeightsRequest, context: grpc.ServicerContext
    ) -> worker_pb2.SaveModelWeightsResponse:
        with self._stats_lock:
            get_before = self.get_counts.get(request.session_id, 0)
        resp = super().SaveModelWeights(request, context)
        sha = resp.weights_digest.removeprefix("sha256:")
        with self._stats_lock:
            self.artifacts[request.artifact] = sha
            self.save_get_deltas[request.session_id] = self.get_counts.get(request.session_id, 0) - get_before
        return worker_pb2.SaveModelWeightsResponse(
            artifact=request.artifact,
            digest=resp.weights_digest,
            commit=sha,
            tensor_count=resp.tensor_count,
            total_bytes=resp.weights_bytes,
            weights_digest=resp.weights_digest,
            weights_bytes=resp.weights_bytes,
        )


def _run_session_worker(
    cfg: _SessionConfig,
    loaded_evt: MpEvent,
    train_evt: MpEvent,
    saved_evt: MpEvent,
    close_evt: MpEvent,
    out_queue: MpQueue[_SessionOutcome],
) -> None:
    """Runs one researcher's RemoteSession: load shared base, compile+train LoRA, and publish."""
    try:
        with remote.enable(router=cfg["addr"], device="cpu", model=cfg["base_artifact"]) as sess:
            loaded = remote.load_model_weights(cfg["base_artifact"])
            loaded_evt.set()
            if not train_evt.wait(timeout=30.0):
                raise TimeoutError(f"{cfg['label']}: timed out waiting for train barrier")

            read_only_rejected = False
            try:
                with torch.no_grad():
                    loaded["fc1.weight"].add_(1.0)
            except grpc.RpcError as exc:
                read_only_rejected = exc.code() == grpc.StatusCode.FAILED_PRECONDITION

            model = _SharedBaseLoRA(
                loaded["fc1.weight"],
                loaded["fc2.weight"],
                _f32_from_bytes(cfg["lora_a"], [_RANK, _IN_DIM]).to("cuda"),
                _f32_from_bytes(cfg["lora_b"], [_HIDDEN_DIM, _RANK]).to("cuda"),
            )
            compiled = torch.compile(model, backend=remote.backend)
            opt = torch.optim.AdamW([model.lora_a, model.lora_b], lr=_LR)
            x_rem = _f32_from_bytes(cfg["x"], [4, _IN_DIM]).to("cuda")
            target_rem = _f32_from_bytes(cfg["target"], [4, _OUT_DIM]).to("cuda")

            losses: list[float] = []
            last_grad_a: torch.Tensor | None = None
            last_grad_b: torch.Tensor | None = None
            for _ in range(_STEPS):
                opt.zero_grad()
                loss = F.mse_loss(compiled(x_rem), target_rem)
                losses.append(float(loss.item()))
                _backward(loss)
                assert model.lora_a.grad is not None and model.lora_b.grad is not None
                last_grad_a = model.lora_a.grad.detach().clone()
                last_grad_b = model.lora_b.grad.detach().clone()
                _opt_step(opt)

            saved = remote.save_model_weights(
                cfg["save_artifact"],
                {"lora_a": model.lora_a.detach(), "lora_b": model.lora_b.detach()},
                base_artifact=cfg["base_artifact"],
                safetensors_metadata={"session": cfg["label"]},
            )
            saved_evt.set()
            if not close_evt.wait(timeout=30.0):
                raise TimeoutError(f"{cfg['label']}: timed out waiting for close barrier")

            assert last_grad_a is not None and last_grad_b is not None
            out_queue.put(
                {
                    "label": cfg["label"],
                    "session_id": sess.session_id,
                    "error": "",
                    "read_only_rejected": read_only_rejected,
                    "losses": losses,
                    "saved_artifact": saved.artifact,
                    "saved_digest": saved.weights_digest,
                    "saved_tensor_count": saved.tensor_count,
                    "grad_a": worker_server.tensor_to_bytes(last_grad_a.cpu()),
                    "grad_b": worker_server.tensor_to_bytes(last_grad_b.cpu()),
                    "base_fc1": worker_server.tensor_to_bytes(loaded["fc1.weight"].cpu()),
                    "base_fc2": worker_server.tensor_to_bytes(loaded["fc2.weight"].cpu()),
                }
            )
    except BaseException as exc:
        loaded_evt.set()
        saved_evt.set()
        out_queue.put(
            {
                "label": cfg["label"],
                "session_id": "",
                "error": f"{type(exc).__name__}: {exc}",
                "read_only_rejected": False,
                "losses": [],
                "saved_artifact": "",
                "saved_digest": "",
                "saved_tensor_count": 0,
                "grad_a": b"",
                "grad_b": b"",
                "base_fc1": b"",
                "base_fc2": b"",
            }
        )


class TestMultiSessionSharedBaseLoRA(unittest.TestCase):
    """Tests concurrent multi-session LoRA training over shared read-only modelstore weights."""

    def test_concurrent_shared_base_lora_finetune_and_publish(self) -> None:
        blobs: dict[str, bytes] = {}
        blobs_lock = threading.Lock()

        class _BlobHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def do_HEAD(self) -> None:
                sha = urlparse(self.path).path.split("/blobs/", 1)[-1].removeprefix("sha256:")
                with blobs_lock:
                    exists = sha in blobs
                self.send_response(200 if exists else 404)
                self.end_headers()

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                digest = parse_qs(parsed.query).get("digest", [""])[0]
                with blobs_lock:
                    blobs[digest.removeprefix("sha256:")] = body
                self.send_response(201)
                self.send_header("Docker-Content-Digest", digest)
                self.end_headers()

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _BlobHandler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                blob_dir = os.path.join(tmpdir, "blobs")
                os.makedirs(blob_dir, exist_ok=True)

                _manual_seed(17)
                base_fc1 = torch.randn(_HIDDEN_DIM, _IN_DIM, dtype=torch.float32) * 0.4
                base_fc2 = torch.randn(_OUT_DIM, _HIDDEN_DIM, dtype=torch.float32) * 0.4
                lora_a_init = torch.randn(_RANK, _IN_DIM, dtype=torch.float32) * 0.1
                lora_b_init = torch.randn(_HIDDEN_DIM, _RANK, dtype=torch.float32) * 0.1
                x_input = torch.randn(4, _IN_DIM, dtype=torch.float32)
                target_a = torch.full((4, _OUT_DIM), 1.5, dtype=torch.float32)
                target_b = torch.full((4, _OUT_DIM), -1.5, dtype=torch.float32)

                base_sha, base_payload = _write_safetensors(
                    blob_dir, {"fc1.weight": base_fc1, "fc2.weight": base_fc2}
                )
                with blobs_lock:
                    blobs[base_sha] = base_payload
                base_bytes = base_fc1.numel() * base_fc1.element_size() + base_fc2.numel() * base_fc2.element_size()

                servicer = _LocalModelstoreServicer(
                    blob_dir=blob_dir, modelstore_url=f"http://127.0.0.1:{httpd.server_port}"
                )
                servicer.artifacts[_BASE_ARTIFACT] = base_sha
                server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
                worker_pb2_grpc.add_TensorWorkerServicer_to_server(servicer, server)
                port = server.add_insecure_port("127.0.0.1:0")
                server.start()
                addr = f"127.0.0.1:{port}"
                channel = grpc.insecure_channel(addr)
                stub = worker_pb2_grpc.TensorWorkerStub(channel)

                mp_ctx = multiprocessing.get_context("spawn")
                loaded_a, loaded_b, train_evt = mp_ctx.Event(), mp_ctx.Event(), mp_ctx.Event()
                saved_a, saved_b, close_evt = mp_ctx.Event(), mp_ctx.Event(), mp_ctx.Event()
                out_queue: MpQueue[_SessionOutcome] = mp_ctx.Queue()

                def _cfg(label: str, save_artifact: str, target: torch.Tensor) -> _SessionConfig:
                    return {
                        "label": label,
                        "addr": addr,
                        "base_artifact": _BASE_ARTIFACT,
                        "save_artifact": save_artifact,
                        "lora_a": worker_server.tensor_to_bytes(lora_a_init),
                        "lora_b": worker_server.tensor_to_bytes(lora_b_init),
                        "x": worker_server.tensor_to_bytes(x_input),
                        "target": worker_server.tensor_to_bytes(target),
                    }

                proc_a = mp_ctx.Process(
                    target=_run_session_worker,
                    args=(_cfg("session_a", "org/lora-a:v1", target_a), loaded_a, train_evt, saved_a, close_evt, out_queue),
                )
                proc_b = mp_ctx.Process(
                    target=_run_session_worker,
                    args=(_cfg("session_b", "org/lora-b:v1", target_b), loaded_b, train_evt, saved_b, close_evt, out_queue),
                )
                try:
                    proc_a.start()
                    proc_b.start()
                    self.assertTrue(loaded_a.wait(timeout=30.0), "session_a did not load base weights")
                    self.assertTrue(loaded_b.wait(timeout=30.0), "session_b did not load base weights")
                    if not out_queue.empty():
                        self.fail(f"worker failed during load: {out_queue.get_nowait()['error']}")

                    # Both concurrent sessions share frozen base weights with zero duplicate allocation.
                    status_loaded = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                    self.assertEqual(status_loaded.active_sessions, 2)
                    self.assertEqual(status_loaded.shared_device_weights, 2)
                    dev_tier = next(t for t in status_loaded.tiers if t.tier == worker_pb2.MEMORY_TIER_DEVICE)
                    self.assertEqual(dev_tier.used_bytes, base_bytes)
                    self.assertEqual(dev_tier.handle_count, 4)
                    self.assertEqual(servicer.create_models, [_BASE_ARTIFACT, _BASE_ARTIFACT])

                    # Train independent AOTAutograd LoRA adapters and publish distinct artifacts concurrently.
                    train_evt.set()
                    self.assertTrue(saved_a.wait(timeout=60.0), "session_a did not finish training")
                    self.assertTrue(saved_b.wait(timeout=60.0), "session_b did not finish training")

                    status_trained = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                    self.assertEqual(status_trained.active_sessions, 2)
                    self.assertEqual(status_trained.shared_device_weights, 2)

                    close_evt.set()
                    results: dict[str, _SessionOutcome] = {}
                    for _ in range(2):
                        item = out_queue.get(timeout=30.0)
                        results[item["label"]] = item
                    proc_a.join(timeout=30.0)
                    proc_b.join(timeout=30.0)
                    self.assertEqual(proc_a.exitcode, 0)
                    self.assertEqual(proc_b.exitcode, 0)

                    res_a, res_b = results["session_a"], results["session_b"]
                    self.assertEqual(res_a["error"], "")
                    self.assertEqual(res_b["error"], "")
                    self.assertTrue(res_a["read_only_rejected"])
                    self.assertTrue(res_b["read_only_rejected"])

                    for res in (res_a, res_b):
                        sid = res["session_id"]
                        self.assertGreaterEqual(servicer.define_counts.get(sid, 0), 2)
                        self.assertGreaterEqual(servicer.call_counts.get(sid, 0), _STEPS * 2)
                        self.assertEqual(servicer.save_get_deltas.get(sid, -1), 0)

                    status_closed = stub.GetWorkerStatus(worker_pb2.GetWorkerStatusRequest())
                    self.assertEqual(status_closed.active_sessions, 0)
                    self.assertEqual(status_closed.shared_device_weights, 0)

                    ref_a = _train_cpu_reference(base_fc1, base_fc2, lora_a_init, lora_b_init, x_input, target_a)
                    ref_b = _train_cpu_reference(base_fc1, base_fc2, lora_a_init, lora_b_init, x_input, target_b)

                    self.assertEqual(res_a["saved_artifact"], "org/lora-a:v1")
                    self.assertEqual(res_b["saved_artifact"], "org/lora-b:v1")
                    self.assertEqual(res_a["saved_tensor_count"], 2)
                    self.assertEqual(res_b["saved_tensor_count"], 2)
                    self.assertNotEqual(res_a["saved_digest"], res_b["saved_digest"])

                    sha_a = res_a["saved_digest"].removeprefix("sha256:")
                    sha_b = res_b["saved_digest"].removeprefix("sha256:")
                    with blobs_lock:
                        pub_a = _decode_safetensors(blob_dir, sha_a, blobs[sha_a])
                        pub_b = _decode_safetensors(blob_dir, sha_b, blobs[sha_b])

                    for res, pub, (ref_losses, ref_weights, ref_grads) in (
                        (res_a, pub_a, ref_a),
                        (res_b, pub_b, ref_b),
                    ):
                        self.assertLess(res["losses"][-1], res["losses"][0])
                        for got_l, want_l in zip(res["losses"], ref_losses, strict=True):
                            self.assertAlmostEqual(got_l, want_l, places=4)
                        torch.testing.assert_close(pub["lora_a"], ref_weights["lora_a"])
                        torch.testing.assert_close(pub["lora_b"], ref_weights["lora_b"])
                        torch.testing.assert_close(_f32_from_bytes(res["grad_a"], [_RANK, _IN_DIM]), ref_grads["lora_a"])
                        torch.testing.assert_close(
                            _f32_from_bytes(res["grad_b"], [_HIDDEN_DIM, _RANK]), ref_grads["lora_b"]
                        )
                        self.assertTrue(torch.equal(_f32_from_bytes(res["base_fc1"], [_HIDDEN_DIM, _IN_DIM]), base_fc1))
                        self.assertTrue(torch.equal(_f32_from_bytes(res["base_fc2"], [_OUT_DIM, _HIDDEN_DIM]), base_fc2))

                    self.assertGreater((pub_a["lora_a"] - pub_b["lora_a"]).abs().max().item(), 1e-2)
                    self.assertGreater((pub_a["lora_b"] - pub_b["lora_b"]).abs().max().item(), 1e-2)
                finally:
                    train_evt.set()
                    close_evt.set()
                    for proc in (proc_a, proc_b):
                        if proc.is_alive():
                            proc.terminate()
                            proc.join(timeout=5.0)
                    channel.close()
                    server.stop(grace=1)
                    servicer.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
