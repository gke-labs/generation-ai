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

"""Unit tests for host RAM bounding in engine.fetch_bound_tensors."""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import gc
import os
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest import mock
import weakref

import torch

from . import engine, rehydrate
from .testutil import requires_cuda


def _write_fixture_blob(
    workdir: str, specs: Sequence[tuple[str, torch.Tensor]]
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Writes tensors into one local file and returns (bound, files) descriptors."""
    blob = bytearray()
    file_sha = "1" * 64
    bound: list[tuple[str, dict[str, Any]]] = []
    for fqn, tensor in specs:
        raw = bytes(tensor.contiguous().view(torch.uint8).numpy())
        offset = len(blob)
        blob.extend(raw)
        bound.append(
            (
                fqn,
                {
                    "file_sha256": file_sha,
                    "offset": offset,
                    "length": len(raw),
                    "dtype": "F32",
                    "shape": list(tensor.shape),
                },
            )
        )
    path = os.path.join(workdir, "weights.bin")
    with open(path, "wb") as f:
        f.write(blob)
    files: dict[str, dict[str, Any]] = {
        file_sha: {
            "size": len(blob),
            "name": "weights.bin",
            "source": "file://" + path,
        }
    }
    return bound, files


class FetchBoundTensorsTest(unittest.TestCase):
    """Verifies byte-bounded prefetching and large-tensor copy behavior."""

    def test_prefetch_byte_backpressure(self) -> None:
        """Producer pauses once queued bytes reach max_queue_bytes and resumes after worker drains."""
        gen = torch.Generator().manual_seed(7)
        specs = [(f"w.{i}", torch.randn((1024,), generator=gen, dtype=torch.float32)) for i in range(4)]
        tensor_bytes = 1024 * 4  # 4096 bytes each

        with tempfile.TemporaryDirectory(prefix="vxpu-bound-bp-") as workdir:
            bound, files = _write_fixture_blob(workdir, specs)
            first_entered = threading.Event()
            release_first = threading.Event()
            second_fetched = threading.Event()
            yielded: list[int] = []
            yield_lock = threading.Lock()
            orig_fetch_tensors = engine.fetch_tensors

            def spy_fetch_tensors(
                refs: Sequence[Mapping[str, Any]],
                file_map: Mapping[str, Mapping[str, Any]],
                cas_dir: str | None = None,
                stop_event: Any = None,
            ) -> Iterator[tuple[int, torch.Tensor, int]]:
                for idx, tensor, downloaded in orig_fetch_tensors(
                    refs, file_map, cas_dir=cas_dir, stop_event=stop_event
                ):
                    with yield_lock:
                        yielded.append(idx)
                        if len(yielded) == 2:
                            second_fetched.set()
                    yield idx, tensor, downloaded

            def hook(item: tuple[str, torch.Tensor, int]) -> None:
                if item[0] == "w.0":
                    first_entered.set()
                    self.assertTrue(release_first.wait(timeout=5.0))

            shared: dict[str, torch.Tensor] = {}
            downloaded_total = 0

            def on_bytes(n: int) -> None:
                nonlocal downloaded_total
                downloaded_total += n

            def run_fetch() -> None:
                with mock.patch.object(engine, "fetch_tensors", side_effect=spy_fetch_tensors):
                    engine.fetch_bound_tensors(
                        bound,
                        files,
                        shared,
                        "cpu",
                        bytes_callback=on_bytes,
                        copy_worker_hook=hook,
                        max_queue_items=32,
                        max_queue_bytes=tensor_bytes * 2,
                    )

            worker = threading.Thread(target=run_fetch, daemon=True)
            worker.start()
            self.assertTrue(first_entered.wait(timeout=5.0))
            self.assertTrue(second_fetched.wait(timeout=5.0))
            # Allow the producer loop to reach the byte-budget wait before asserting.
            time.sleep(0.05)
            with yield_lock:
                self.assertEqual(len(yielded), 2)

            release_first.set()
            worker.join(timeout=5.0)
            self.assertFalse(worker.is_alive())

            self.assertEqual(downloaded_total, tensor_bytes * len(specs))
            for fqn, expected in specs:
                self.assertTrue(torch.equal(shared[fqn], expected))

    def test_single_tensor_larger_than_byte_budget_makes_progress(self) -> None:
        """A tensor larger than max_queue_bytes still runs without deadlocking and drains before the next fetch."""
        gen = torch.Generator().manual_seed(11)
        specs = [
            ("huge.0", torch.randn((4096,), generator=gen, dtype=torch.float32)),
            ("huge.1", torch.randn((4096,), generator=gen, dtype=torch.float32)),
        ]
        tensor_bytes = 4096 * 4  # 16384 bytes each, larger than max_queue_bytes=4096

        with tempfile.TemporaryDirectory(prefix="vxpu-bound-huge-") as workdir:
            bound, files = _write_fixture_blob(workdir, specs)
            first_entered = threading.Event()
            release_first = threading.Event()
            yielded: list[int] = []
            yield_lock = threading.Lock()
            orig_fetch_tensors = engine.fetch_tensors

            def spy_fetch_tensors(
                refs: Sequence[Mapping[str, Any]],
                file_map: Mapping[str, Mapping[str, Any]],
                cas_dir: str | None = None,
                stop_event: Any = None,
            ) -> Iterator[tuple[int, torch.Tensor, int]]:
                for idx, tensor, downloaded in orig_fetch_tensors(
                    refs, file_map, cas_dir=cas_dir, stop_event=stop_event
                ):
                    with yield_lock:
                        yielded.append(idx)
                    yield idx, tensor, downloaded

            def hook(item: tuple[str, torch.Tensor, int]) -> None:
                if item[0] == "huge.0":
                    first_entered.set()
                    self.assertTrue(release_first.wait(timeout=5.0))

            shared: dict[str, torch.Tensor] = {}

            def run_fetch() -> None:
                with mock.patch.object(engine, "fetch_tensors", side_effect=spy_fetch_tensors):
                    engine.fetch_bound_tensors(
                        bound,
                        files,
                        shared,
                        "cpu",
                        copy_worker_hook=hook,
                        max_queue_items=32,
                        max_queue_bytes=tensor_bytes // 4,
                    )

            worker = threading.Thread(target=run_fetch, daemon=True)
            worker.start()
            self.assertTrue(first_entered.wait(timeout=5.0))
            time.sleep(0.05)
            with yield_lock:
                self.assertEqual(yielded, [0])

            release_first.set()
            worker.join(timeout=5.0)
            self.assertFalse(worker.is_alive())

            for fqn, expected in specs:
                self.assertTrue(torch.equal(shared[fqn], expected))

    def test_cuda_large_tensor_skips_pin_memory_and_releases_before_next_fetch(self) -> None:
        """Tensors above pin_memory_max_bytes skip pin_memory() and free host storage before the next fetch."""
        gen = torch.Generator().manual_seed(19)
        small_tensor = torch.randn((512,), generator=gen, dtype=torch.float32)  # 2048 B
        large_0 = torch.randn((4096,), generator=gen, dtype=torch.float32)  # 16384 B
        large_1 = torch.randn((4096,), generator=gen, dtype=torch.float32)  # 16384 B
        specs = [("small", small_tensor), ("large.0", large_0), ("large.1", large_1)]

        pinned_sizes: list[int] = []
        sync_calls = 0
        large_0_host_ref: list[weakref.ReferenceType[torch.Tensor]] = []
        large_0_alive_when_large_1_fetched: list[bool] = []

        class _FakeStream:
            def __init__(self, device: Any = None) -> None:
                self.device = device

            def synchronize(self) -> None:
                nonlocal sync_calls
                sync_calls += 1

        def fake_pin_memory(self: torch.Tensor) -> torch.Tensor:
            pinned_sizes.append(self.numel() * self.element_size())
            return self.clone()

        def fake_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.clone()

        def fake_stream_ctx(_stream: Any) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

        with tempfile.TemporaryDirectory(prefix="vxpu-bound-simcuda-") as workdir:
            bound, files = _write_fixture_blob(workdir, specs)
            orig_fetch_tensors = engine.fetch_tensors

            def tracking_fetch_tensors(
                refs: Sequence[Mapping[str, Any]],
                file_map: Mapping[str, Mapping[str, Any]],
                cas_dir: str | None = None,
                stop_event: Any = None,
            ) -> Iterator[tuple[int, torch.Tensor, int]]:
                for idx, tensor, downloaded in orig_fetch_tensors(
                    refs, file_map, cas_dir=cas_dir, stop_event=stop_event
                ):
                    if bound[idx][0] == "large.0":
                        large_0_host_ref.append(weakref.ref(tensor))
                    elif bound[idx][0] == "large.1":
                        gc.collect()
                        large_0_alive_when_large_1_fetched.append(large_0_host_ref[0]() is not None)
                    holder = [tensor]
                    del tensor
                    yield idx, holder.pop(), downloaded

            shared: dict[str, torch.Tensor] = {}
            with (
                mock.patch.object(rehydrate, "PART_BYTES", 8192),
                mock.patch.object(engine, "fetch_tensors", side_effect=tracking_fetch_tensors),
                mock.patch.object(torch.cuda, "Stream", _FakeStream),
                mock.patch.object(torch.cuda, "stream", fake_stream_ctx),
                mock.patch.object(torch.Tensor, "pin_memory", fake_pin_memory),
                mock.patch.object(torch.Tensor, "to", fake_to),
            ):
                engine.fetch_bound_tensors(
                    bound,
                    files,
                    shared,
                    "cuda:0",
                    max_queue_bytes=8192,
                    pin_memory_max_bytes=4096,
                )

            self.assertEqual(pinned_sizes, [small_tensor.numel() * small_tensor.element_size()])
            self.assertEqual(large_0_alive_when_large_1_fetched, [False])
            self.assertGreaterEqual(sync_calls, 3)
            for fqn, expected in specs:
                self.assertTrue(torch.equal(shared[fqn], expected))

    def test_stop_event_and_copy_error_unblock_waiting_producer(self) -> None:
        """Cancellation and worker exceptions promptly unblock a producer waiting on byte budget."""
        gen = torch.Generator().manual_seed(23)
        specs = [(f"t.{i}", torch.randn((2048,), generator=gen, dtype=torch.float32)) for i in range(3)]
        tensor_bytes = 2048 * 4

        with tempfile.TemporaryDirectory(prefix="vxpu-bound-err-") as workdir:
            bound, files = _write_fixture_blob(workdir, specs)

            # 1. stop_event unblocks producer waiting on byte budget.
            stop = threading.Event()
            hook_entered = threading.Event()

            def slow_hook(_item: tuple[str, torch.Tensor, int]) -> None:
                hook_entered.set()
                stop.wait(timeout=5.0)

            def trigger_stop() -> None:
                hook_entered.wait(timeout=5.0)
                time.sleep(0.05)
                stop.set()

            stopper = threading.Thread(target=trigger_stop, daemon=True)
            stopper.start()
            t0 = time.monotonic()
            shared_stopped: dict[str, torch.Tensor] = {}
            engine.fetch_bound_tensors(
                bound,
                files,
                shared_stopped,
                "cpu",
                stop_event=stop,
                copy_worker_hook=slow_hook,
                max_queue_bytes=tensor_bytes // 2,
            )
            stopper.join(timeout=5.0)
            self.assertLess(time.monotonic() - t0, 2.0)

            # 2. Worker exception propagates promptly to the caller.
            def failing_hook(_item: tuple[str, torch.Tensor, int]) -> None:
                raise ValueError("simulated copy failure")

            shared_err: dict[str, torch.Tensor] = {}
            with self.assertRaisesRegex(ValueError, "simulated copy failure"):
                engine.fetch_bound_tensors(
                    bound,
                    files,
                    shared_err,
                    "cpu",
                    copy_worker_hook=failing_hook,
                    max_queue_bytes=tensor_bytes // 2,
                )

    @requires_cuda
    def test_cuda_real_large_and_small_tensors(self) -> None:
        """On a real CUDA device, large tensors bypass pin_memory() and arrive bit-identically."""
        gen = torch.Generator().manual_seed(31)
        small_tensor = torch.randn((1024,), generator=gen, dtype=torch.float32)  # 4 KiB
        large_0 = torch.randn((32768,), generator=gen, dtype=torch.float32)  # 128 KiB
        large_1 = torch.randn((32768,), generator=gen, dtype=torch.float32)  # 128 KiB
        specs = [("small", small_tensor), ("large.0", large_0), ("large.1", large_1)]

        orig_pin_memory = torch.Tensor.pin_memory
        pinned_sizes: list[int] = []

        def spy_pin_memory(self: torch.Tensor, device: Any = None) -> torch.Tensor:
            pinned_sizes.append(self.numel() * self.element_size())
            if device is None:
                return orig_pin_memory(self)
            return orig_pin_memory(self, device)

        large_0_host_ref: list[weakref.ReferenceType[torch.Tensor]] = []
        large_0_alive_on_second: list[bool] = []
        orig_fetch_tensors = engine.fetch_tensors

        with tempfile.TemporaryDirectory(prefix="vxpu-bound-cuda-") as workdir:
            bound, files = _write_fixture_blob(workdir, specs)

            def tracking_fetch_tensors(
                refs: Sequence[Mapping[str, Any]],
                file_map: Mapping[str, Mapping[str, Any]],
                cas_dir: str | None = None,
                stop_event: Any = None,
            ) -> Iterator[tuple[int, torch.Tensor, int]]:
                for idx, tensor, downloaded in orig_fetch_tensors(
                    refs, file_map, cas_dir=cas_dir, stop_event=stop_event
                ):
                    if bound[idx][0] == "large.0":
                        large_0_host_ref.append(weakref.ref(tensor))
                    elif bound[idx][0] == "large.1":
                        gc.collect()
                        large_0_alive_on_second.append(large_0_host_ref[0]() is not None)
                    holder = [tensor]
                    del tensor
                    yield idx, holder.pop(), downloaded

            shared: dict[str, torch.Tensor] = {}
            with (
                mock.patch.object(rehydrate, "PART_BYTES", 64 * 1024),
                mock.patch.object(engine, "fetch_tensors", side_effect=tracking_fetch_tensors),
                mock.patch.object(torch.Tensor, "pin_memory", spy_pin_memory),
            ):
                engine.fetch_bound_tensors(
                    bound,
                    files,
                    shared,
                    "cuda",
                    max_queue_bytes=32 * 1024,
                    pin_memory_max_bytes=16 * 1024,
                )

            self.assertEqual(pinned_sizes, [small_tensor.numel() * small_tensor.element_size()])
            self.assertEqual(large_0_alive_on_second, [False])
            for fqn, expected in specs:
                self.assertEqual(shared[fqn].device.type, "cuda")
                self.assertTrue(torch.equal(shared[fqn].cpu(), expected))


class WeightlessDecodeLoadTest(unittest.TestCase):
    """Verifies load_dense_decode(..., load_weights=False) skips fetching bound and stacked blobs."""

    def test_weightless_load_allocates_shapes_and_preserves_non_weights(self) -> None:
        """load_weights=False avoids weight fetches and localblobs while preserving derived, constant, state, and alias tensors."""
        import json
        import math

        from . import localblobs, plan as plan_mod

        class DummyDecode(torch.nn.Module):
            embed_scale: torch.Tensor
            kv_cache: torch.Tensor
            unused_buf: torch.Tensor
            const_mask: torch.Tensor

            def __init__(self) -> None:
                super().__init__()
                self.w_bound = torch.nn.Parameter(torch.empty((4, 3), dtype=torch.bfloat16), requires_grad=False)
                self.w_alias = torch.nn.Parameter(torch.empty((4, 3), dtype=torch.bfloat16), requires_grad=False)
                self.w_stacked = torch.nn.Parameter(torch.empty((2, 4, 3), dtype=torch.int32), requires_grad=False)
                self.register_buffer("embed_scale", torch.empty((1,), dtype=torch.float32))
                self.register_buffer("kv_cache", torch.zeros((2, 4), dtype=torch.float32))
                self.register_buffer("unused_buf", torch.empty((0,), dtype=torch.float32))
                self.register_buffer("const_mask", torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = x.to(torch.bfloat16) @ self.w_bound.t() + x.to(torch.bfloat16) @ self.w_alias.t()
                stacked_sum = self.w_stacked[0, :, 0].to(torch.float32)
                return out.to(torch.float32) * self.embed_scale + self.kv_cache[0] + self.const_mask + stacked_sum

        with tempfile.TemporaryDirectory(prefix="vxpu-weightless-") as td:
            with torch.device("meta"):
                meta_mod = DummyDecode()
                ep = torch.export.export(meta_mod, (torch.empty((1, 3), dtype=torch.float32, device="meta"),), strict=False)
            # Inject const_mask as a real CPU tensor after meta export, matching export.py.
            ep.state_dict["const_mask"] = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cpu")
            torch.export.save(ep, os.path.join(td, "decode.pt2"))

            manifest: dict[str, Any] = {
                "config": {"model_type": "custom_dummy", "hidden_size": 16},
                "files": {
                    "deadbeef": {
                        "name": "model.safetensors",
                        "size": 1024,
                        "source": "http://127.0.0.1:1/must-not-be-fetched.safetensors",
                    }
                },
                "tensors": {
                    "e0": {"file_sha256": "deadbeef", "offset": 0, "length": 48, "shape": [4, 3], "dtype": "I32"},
                    "e1": {"file_sha256": "deadbeef", "offset": 48, "length": 48, "shape": [4, 3], "dtype": "I32"},
                },
            }
            binding: dict[str, Any] = {
                "bound": {
                    "w_bound": {"file_sha256": "deadbeef", "offset": 0, "length": 24, "shape": [4, 3], "dtype": "BF16"},
                    "prefill_only_weight": {"file_sha256": "deadbeef", "offset": 24, "length": 24, "shape": [4, 3], "dtype": "BF16"},
                },
                "stacked": {
                    "w_stacked": {"parts": [["e0"], ["e1"]], "cat_dim": 0, "stack": True},
                },
                "derived": ["embed_scale"],
                "state": ["kv_cache"],
                "unused": ["unused_buf"],
                "aliases": {"w_alias": "w_bound"},
            }
            with open(os.path.join(td, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with open(os.path.join(td, "binding.json"), "w", encoding="utf-8") as f:
                json.dump(binding, f)

            with mock.patch.dict(os.environ, {"VXPU_BLOB_DIR": os.path.join(td, "blobs")}):
                plan = plan_mod.Plan("cpu")
            with (
                mock.patch.object(engine, "fetch_bound_tensors", side_effect=AssertionError("must not fetch bound")),
                mock.patch.object(engine, "fetch_stacked_tensors", side_effect=AssertionError("must not fetch stacked")),
                mock.patch.object(rehydrate, "fetch_tensors", side_effect=AssertionError("must not fetch tensors")),
                mock.patch.object(localblobs, "localize", side_effect=AssertionError("must not localize blobs")),
            ):
                decode = engine.load_dense_decode_artifact(td, plan, device="cpu", load_weights=False)

            state = decode.state_dict()
            self.assertEqual(tuple(state["w_bound"].shape), (4, 3))
            self.assertEqual(state["w_bound"].dtype, torch.bfloat16)
            self.assertTrue(state["w_bound"].is_contiguous())
            self.assertEqual(tuple(state["w_stacked"].shape), (2, 4, 3))
            self.assertEqual(state["w_stacked"].dtype, torch.int32)
            self.assertTrue(state["w_stacked"].is_contiguous())
            self.assertEqual(state["w_alias"].data_ptr(), state["w_bound"].data_ptr())
            self.assertNotIn("prefill_only_weight", state)

            # Derived, state, and constant tensors keep their real values.
            self.assertTrue(torch.allclose(state["embed_scale"], torch.tensor([math.sqrt(16.0)])))
            self.assertTrue(torch.equal(state["kv_cache"], torch.zeros((2, 4), dtype=torch.float32)))
            self.assertTrue(torch.equal(state["const_mask"], torch.tensor([1.0, 2.0, 3.0, 4.0])))


class EngineTensorWorkerConvergenceTest(unittest.TestCase):
    """Verifies compiled serving loops execute through shared TensorWorker handles and functions."""

    def test_serving_loops_share_worker_handles_and_compiled_segments(self) -> None:
        import grpc
        from vxpu import aoti, export as export_mod, plan_pb2, segments, worker_pb2, worker_pb2_grpc, worker_server
        from vxpu.fixtures import tiny_qwen3_moe

        with tempfile.TemporaryDirectory(prefix="vxpu-engine-worker-") as td:
            model_dir = tiny_qwen3_moe.write_draft(os.path.join(td, "model"))
            art_dir = os.path.join(td, "artifact")
            export_fn: Any = export_mod.export_artifact
            _ = export_fn(model_dir, art_dir, max_cache_len=32)

            prompt = [1, 2, 3, 4]
            params = engine.SamplingParams(do_sample=False)

            ref_eng = engine.Engine(art_dir, device="cpu")
            try:
                ref_sid = ref_eng.new_session()
                ref_tokens = [
                    tok for ev in ref_eng.generate(ref_sid, prompt, 3, params) for tok in ev["token_ids"]
                ]

                # Compile the decode segment into a .pt2 package and build a PlanFile for it.
                aoti_cache = os.path.join(td, "aoti_cache")
                os.makedirs(aoti_cache, exist_ok=True)
                assert ref_eng._decode is not None  # pyright: ignore[reportPrivateUsage]
                decode_gm: torch.fx.GraphModule = ref_eng._decode  # pyright: ignore[reportPrivateUsage]
                attr_targets = {
                    n.name: str(n.target) for n in decode_gm.graph.nodes if n.op == "get_attr"
                }
                split_gm, _ = segments.split_at_host_ops(decode_gm)
                seg_name, sub_mod = segments.segments_of(split_gm)[0]
                assert isinstance(sub_mod, torch.fx.GraphModule)
                sub_gm = sub_mod
                pkg_key = "tiny_decode_seg"
                ex_args = aoti.example_args(split_gm, seg_name, sub_gm, "cpu")
                aoti.compile_package(
                    torch.export.export(sub_gm, ex_args, strict=False),
                    os.path.join(aoti_cache, f"{pkg_key}.pt2"),
                )
                reads = [
                    plan_pb2.Value(name=attr_targets[ph.name], kind=plan_pb2.VALUE_KIND_RESIDENT, resident=attr_targets[ph.name])
                    if ph.name in attr_targets
                    else plan_pb2.Value(name=ph.name, kind=plan_pb2.VALUE_KIND_STEP_INPUT)
                    for ph in sub_gm.graph.nodes
                    if ph.op == "placeholder"
                ]
                out_node = next(n for n in reversed(list(sub_gm.graph.nodes)) if n.op == "output")
                raw_outs: Any = out_node.args[0]
                out_nodes: list[torch.fx.Node] = []
                if isinstance(raw_outs, torch.fx.Node):
                    out_nodes.append(raw_outs)
                else:
                    seq_outs: Sequence[object] = raw_outs
                    out_nodes.extend(n for n in seq_outs if isinstance(n, torch.fx.Node))
                writes = [plan_pb2.Value(name=n.name, kind=plan_pb2.VALUE_KIND_STEP_OUTPUT) for n in out_nodes]
                pkg_plan = plan_pb2.PlanFile(
                    plan_hash="tiny-pkg-plan",
                    programs=[
                        plan_pb2.Program(
                            name="decode",
                            graph="decode",
                            segments=[
                                plan_pb2.Segment(
                                    name=seg_name,
                                    run=plan_pb2.SEGMENT_RUN_PACKAGE,
                                    package_key=pkg_key,
                                    reads=reads,
                                    writes=writes,
                                )
                            ],
                        )
                    ],
                )
            finally:
                ref_eng.close()

            # Use a short keep_alive_s to verify managed engine sessions are never idle-reaped.
            server, servicer = worker_server.create_server(
                max_workers=2, device="cpu", keep_alive_s=1, package_dir=aoti_cache
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            eng: engine.Engine | None = None
            try:
                with mock.patch.dict(os.environ, {"VXPU_AOTI_CACHE_DIR": aoti_cache}):
                    eng = engine.Engine(art_dir, device="cpu", plan=pkg_plan, worker=servicer)

                s1 = eng.new_session()
                s2 = eng.new_session()
                h1 = eng.session_handles(s1)
                h2 = eng.session_handles(s2)

                # Serving parity on split-decode compiled package through TensorWorker.
                with mock.patch.object(
                    servicer,
                    "call_compiled_function_local",
                    wraps=servicer.call_compiled_function_local,
                ) as spy_compiled:
                    got_tokens = [tok for ev in eng.generate(s1, prompt, 3, params) for tok in ev["token_ids"]]
                self.assertEqual(got_tokens, ref_tokens)
                self.assertGreater(spy_compiled.call_count, 0)
                self.assertFalse(hasattr(worker_server._AOTIPackageFunction, "call_unpacked"))  # pyright: ignore[reportPrivateUsage]

                # Compiled segments reuse Engine.weight_handles across torch.nn.Parameter wrappers
                # without registering duplicate weight handles in _worker_model_session_id.
                weight_handle_set = set(eng.weight_handles.values())
                weight_views = {
                    segments.tensor_view_key(t)
                    for name, t in eng.shared.items()
                    if name in eng.weight_handles
                }
                model_sid: str = eng._worker_model_session_id  # pyright: ignore[reportPrivateUsage]
                used_pinned: set[int] = set()
                for call in spy_compiled.call_args_list:
                    pinned_arg = call.args[2]
                    used_pinned.update(h for h in pinned_arg if h > 0)
                used_weight_handles = {
                    h
                    for h in used_pinned
                    if segments.tensor_view_key(servicer.memory.get_resident_entry(model_sid, h).tensor)
                    in weight_views
                }
                self.assertGreater(len(used_weight_handles), 0)
                self.assertTrue(used_weight_handles.issubset(weight_handle_set))
                extra_model_handles = set(servicer.memory.session_handles(model_sid)) - weight_handle_set
                for h in extra_model_handles:
                    self.assertNotIn(
                        segments.tensor_view_key(servicer.memory.get_resident_entry(model_sid, h).tensor),
                        weight_views,
                    )
                s1_stats = stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=s1))
                s1_fn_counts = {f.name: f.call_count for f in s1_stats.functions}
                self.assertGreater(s1_fn_counts.get("decode", 0), 0)

                # Switch to s2 and back to s1 to exercise split-decode resident KV rebind with zero deadlock.
                got_s2 = [tok for ev in eng.generate(s2, [2, 3, 4, 5], 2, params) for tok in ev["token_ids"]]
                self.assertEqual(len(got_s2), 2)

                # Invoke decode on s1 over gRPC CallFunction after s2 held _resident (triggers rebind).
                put_ids = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=s1, shape=[1, 1], dtype="int64",
                        data=worker_server.tensor_to_bytes(torch.tensor([[got_tokens[-1]]], dtype=torch.long)),
                    )
                ).tensor.handle
                put_pos = stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=s1, shape=[1], dtype="int64",
                        data=worker_server.tensor_to_bytes(torch.tensor([len(prompt) + 3], dtype=torch.long)),
                    )
                ).tensor.handle
                step_resp = stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=s1, handle=h1["functions"]["decode"], input_handles=[put_ids, put_pos]
                    )
                )
                self.assertEqual(len(step_resp.outputs), 1)

                # Shared physical paged KV pools must not be exposed on per-session handles.
                self.assertEqual(h1["kv_cache"], {})
                w_name, w_handle = next(iter(h1["weights"].items()))
                sum_resp = stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=s1, op="aten.sum.default",
                        args=[worker_pb2.OpArg(tensor_handle=w_handle)],
                    )
                )
                got_sum = stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=s1, handle=sum_resp.result.tensor.handle)
                )
                shared_weights: dict[str, torch.Tensor] = eng.shared
                torch.testing.assert_close(
                    worker_server.bytes_to_tensor(got_sum.data, list(got_sum.tensor.shape), got_sum.tensor.dtype, torch.device("cpu")),
                    shared_weights[w_name].sum(),
                )
                with self.assertRaises(grpc.RpcError) as ro_ctx:
                    stub.RunOp(
                        worker_pb2.RunOpRequest(
                            session_id=s1, op="aten.add_.Scalar",
                            args=[worker_pb2.OpArg(tensor_handle=w_handle), worker_pb2.OpArg(float_val=1.0)],
                        )
                    )
                self.assertEqual(ro_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                # Pre-flight check_program rejects keys outside PACKAGE_KEY_RE and non-CPU/CUDA devices.
                with self.assertRaises(ValueError):
                    segments.check_program(
                        plan_pb2.Program(
                            segments=[plan_pb2.Segment(name="submod_0", run=plan_pb2.SEGMENT_RUN_PACKAGE, package_key=".bad")]
                        ),
                        "cpu",
                        aoti_cache,
                    )
                with self.assertRaises(ValueError):
                    segments.check_program(pkg_plan.programs[0], "tpu", aoti_cache)

                # Engine-owned model and serving sessions survive past keep_alive_s=1 without reaping.
                time.sleep(1.3)
                after_idle = [tok for ev in eng.generate(s2, [2, 3, 4, 5], 1, params) for tok in ev["token_ids"]]
                self.assertEqual(len(after_idle), 1)
                self.assertIn(next(iter(h2["weights"].values())), servicer.memory.session_handles(s2))

                eng.close_session(s1)
                with self.assertRaises(grpc.RpcError) as closed_ctx:
                    stub.GetTensor(worker_pb2.GetTensorRequest(session_id=s1, handle=w_handle))
                self.assertEqual(closed_ctx.exception.code(), grpc.StatusCode.NOT_FOUND)
            finally:
                if eng is not None:
                    eng.close()
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_executor_new_session_exposes_worker_handles_over_grpc(self) -> None:
        from concurrent import futures
        import grpc
        from transformers import LlamaConfig, LlamaForCausalLM
        from vxpu import (
            export as export_mod,
            server as server_mod,
            vxpu_pb2,
            vxpu_pb2_grpc,
            worker_pb2,
            worker_pb2_grpc,
            worker_server,
        )
        from vxpu.fixtures import tiny_qwen3_moe

        with tempfile.TemporaryDirectory(prefix="vxpu-newsession-handles-") as td:
            # 1. Static per-session KV model: verify lean default vs opt-in handle discovery and TensorWorker calls.
            llama_dir = os.path.join(td, "llama_model")
            llama_art = os.path.join(td, "llama_art")
            cfg = LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=32,
                dtype=torch.float32,
            )
            llama_model: Any = LlamaForCausalLM(cfg)
            llama_model.save_pretrained(llama_dir, safe_serialization=True)
            export_fn: Any = export_mod.export_artifact
            _ = export_fn(llama_dir, llama_art, max_cache_len=16)

            exec_servicer = server_mod.ExecutorServicer(device="cpu")
            grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
            vxpu_grpc: Any = vxpu_pb2_grpc
            vxpu_grpc.add_ExecutorServicer_to_server(exec_servicer, grpc_server)
            worker_pb2_grpc.add_TensorWorkerServicer_to_server(exec_servicer.worker, grpc_server)
            port = grpc_server.add_insecure_port("127.0.0.1:0")
            grpc_server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            exec_stub: Any = vxpu_grpc.ExecutorStub(channel)
            worker_stub = worker_pb2_grpc.TensorWorkerStub(channel)
            try:
                eng = engine.Engine(llama_art, device="cpu", worker=exec_servicer.worker)
                with exec_servicer.lock:
                    exec_servicer.engine = eng
                    exec_servicer.plan_hash = "static-kv-plan"

                lean: vxpu_pb2.NewSessionResponse = exec_stub.NewSession(vxpu_pb2.NewSessionRequest())
                self.assertTrue(lean.session_id)
                self.assertEqual(lean.worker_session_id, lean.session_id)
                self.assertEqual(lean.plan_hash, "static-kv-plan")
                self.assertEqual(len(lean.weights), 0)
                self.assertEqual(len(lean.kv_cache), 0)
                self.assertEqual(len(lean.functions), 0)

                full: vxpu_pb2.NewSessionResponse = exec_stub.NewSession(
                    vxpu_pb2.NewSessionRequest(include_worker_handles=True)
                )
                wsid = full.worker_session_id
                self.assertEqual(wsid, full.session_id)
                self.assertGreater(len(full.weights), 0)
                self.assertGreater(len(full.kv_cache), 0)
                self.assertEqual([w.name for w in full.weights], sorted(w.name for w in full.weights))
                self.assertEqual([k.name for k in full.kv_cache], sorted(k.name for k in full.kv_cache))
                self.assertEqual([f.name for f in full.functions], ["decode", "prefill"])
                self.assertTrue(all(w.tensor.read_only for w in full.weights))
                self.assertTrue(all(k.tensor.read_only for k in full.kv_cache))
                fn_by_name = {f.name: f for f in full.functions}
                for fn_info in fn_by_name.values():
                    self.assertEqual(fn_info.num_inputs, 2)
                    self.assertEqual(fn_info.num_outputs, 1)

                # Drive RunOp and CallFunction over TensorWorker using only handles from NewSessionResponse.
                w_meta = full.weights[0]
                kv_meta = full.kv_cache[0]
                shared_weights: dict[str, torch.Tensor] = eng.shared
                self.assertEqual(list(w_meta.tensor.shape), list(shared_weights[w_meta.name].shape))

                w_sum = worker_stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=wsid,
                        op="aten.sum.default",
                        args=[worker_pb2.OpArg(tensor_handle=w_meta.tensor.handle)],
                    )
                )
                w_sum_bytes = worker_stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=wsid, handle=w_sum.result.tensor.handle)
                )
                torch.testing.assert_close(
                    worker_server.bytes_to_tensor(
                        w_sum_bytes.data, list(w_sum_bytes.tensor.shape), w_sum_bytes.tensor.dtype, torch.device("cpu")
                    ),
                    shared_weights[w_meta.name].sum(),
                )

                kv_sum = worker_stub.RunOp(
                    worker_pb2.RunOpRequest(
                        session_id=wsid,
                        op="aten.sum.default",
                        args=[worker_pb2.OpArg(tensor_handle=kv_meta.tensor.handle)],
                    )
                )
                self.assertGreater(kv_sum.result.tensor.handle, 0)

                prefill_ids = worker_stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=wsid,
                        shape=[1, 3],
                        dtype="int64",
                        data=worker_server.tensor_to_bytes(torch.tensor([[1, 2, 3]], dtype=torch.long)),
                    )
                ).tensor.handle
                prefill_pos = worker_stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=wsid,
                        shape=[3],
                        dtype="int64",
                        data=worker_server.tensor_to_bytes(torch.tensor([0, 1, 2], dtype=torch.long)),
                    )
                ).tensor.handle
                prefill_out = worker_stub.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=wsid,
                        handle=fn_by_name["prefill"].handle,
                        input_handles=[prefill_ids, prefill_pos],
                    )
                )
                self.assertEqual(len(prefill_out.outputs), 1)
                self.assertEqual(list(prefill_out.outputs[0].shape)[-1], 64)

                # Read-only and protected guards remain enforced on discovered handles and session.
                for ro_handle in (w_meta.tensor.handle, kv_meta.tensor.handle):
                    with self.assertRaises(grpc.RpcError) as ro_ctx:
                        worker_stub.RunOp(
                            worker_pb2.RunOpRequest(
                                session_id=wsid,
                                op="aten.add_.Scalar",
                                args=[worker_pb2.OpArg(tensor_handle=ro_handle), worker_pb2.OpArg(float_val=1.0)],
                            )
                        )
                    self.assertEqual(ro_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                with self.assertRaises(grpc.RpcError) as free_t_ctx:
                    worker_stub.FreeTensors(
                        worker_pb2.FreeTensorsRequest(session_id=wsid, handles=[w_meta.tensor.handle])
                    )
                self.assertEqual(free_t_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                with self.assertRaises(grpc.RpcError) as free_f_ctx:
                    worker_stub.FreeFunctions(
                        worker_pb2.FreeFunctionsRequest(session_id=wsid, handles=[fn_by_name["decode"].handle])
                    )
                self.assertEqual(free_f_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)
                with self.assertRaises(grpc.RpcError) as close_ctx:
                    worker_stub.CloseSession(worker_pb2.CloseSessionRequest(session_id=wsid))
                self.assertEqual(close_ctx.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)

                # 2. Paged-KV model: shared physical paged KV pool remains excluded from kv_cache.
                paged_model = tiny_qwen3_moe.write_draft(os.path.join(td, "paged_model"))
                paged_art = os.path.join(td, "paged_art")
                _ = export_fn(paged_model, paged_art, max_cache_len=32)
                paged_eng = engine.Engine(paged_art, device="cpu", worker=exec_servicer.worker)
                with exec_servicer.lock:
                    exec_servicer.engine = paged_eng
                eng.close()
                paged_resp: vxpu_pb2.NewSessionResponse = exec_stub.NewSession(
                    vxpu_pb2.NewSessionRequest(include_worker_handles=True)
                )
                self.assertGreater(len(paged_resp.weights), 0)
                self.assertEqual(len(paged_resp.kv_cache), 0)
                self.assertEqual([f.name for f in paged_resp.functions], ["decode", "prefill"])
            finally:
                with exec_servicer.lock:
                    cur_eng = exec_servicer.engine
                    exec_servicer.engine = None
                if cur_eng is not None:
                    cur_eng.close()
                channel.close()
                grpc_server.stop(grace=1)
                exec_servicer.worker.close()

    def test_staged_modelstore_weights_shared_pinned_and_cleanly_evictable(self) -> None:
        """Verifies Engine and TensorWorker share staged safetensors storage, pin while serving, and evict cleanly after close."""
        import json
        import shutil
        import grpc

        from . import export as export_mod, worker_memory, worker_pb2, worker_pb2_grpc, worker_server
        from .fixtures import tiny_qwen3_moe

        prompt = [3, 17, 42, 91]
        params = engine.SamplingParams(do_sample=False)
        with tempfile.TemporaryDirectory(prefix="vxpu-shared-weights-") as td:
            model_dir = tiny_qwen3_moe.write_draft(os.path.join(td, "model"))
            art_dir = os.path.join(td, "artifact")
            blob_dir = os.path.join(td, "blobs")
            spill_dir = os.path.join(td, "spill")
            os.makedirs(blob_dir)
            os.makedirs(spill_dir)
            export_mod.export_artifact(model_dir, art_dir, max_cache_len=32)

            with open(os.path.join(art_dir, "manifest.json"), encoding="utf-8") as f:
                manifest: dict[str, Any] = json.load(f)
            with open(os.path.join(art_dir, "binding.json"), encoding="utf-8") as f:
                binding: dict[str, Any] = json.load(f)

            # Direct local fallback (no blob_dir) establishes reference serving tokens.
            ref_eng = engine.Engine(art_dir, device="cpu")
            try:
                ref_sid = ref_eng.new_session()
                ref_tokens = [
                    tok for ev in ref_eng.generate(ref_sid, prompt, 3, params) for tok in ev["token_ids"]
                ]
            finally:
                ref_eng.close()

            # Stage checkpoint safetensors blobs by sha256 as vxpu-agent StageBlobs does.
            weight_blobs: list[worker_pb2.WeightBlob] = []
            for sha, entry in manifest["files"].items():
                src_url = str(entry["source"])
                self.assertTrue(src_url.startswith("file://"))
                shutil.copyfile(src_url.removeprefix("file://"), os.path.join(blob_dir, sha))
                weight_blobs.append(worker_pb2.WeightBlob(sha256=sha, filename=str(entry["name"])))

            bound_count = len(binding["bound"])
            self.assertGreater(bound_count, 0)
            bound_bytes = sum(int(ref["length"]) for ref in binding["bound"].values())

            swap_cfg = worker_memory.SwapConfig(
                device_budget_bytes=bound_bytes,
                host_budget_bytes=bound_bytes,
                spill_dir=spill_dir,
            )
            server, servicer = worker_server.create_server(
                max_workers=2,
                device="cpu",
                keep_alive_s=0,
                swap_config=swap_cfg,
                blob_dir=blob_dir,
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            channel = grpc.insecure_channel(f"127.0.0.1:{port}")
            stub = worker_pb2_grpc.TensorWorkerStub(channel)
            eng: engine.Engine | None = None
            eng2: engine.Engine | None = None
            try:
                # 1. Engine loads staged weights first into TensorWorker's shared pool.
                # worker.blob_dir must take precedence over a stale VXPU_BLOB_DIR env var.
                other_blob_dir = os.path.join(td, "other_blobs")
                os.makedirs(other_blob_dir)
                with mock.patch.dict(os.environ, {"VXPU_BLOB_DIR": other_blob_dir}):
                    eng = engine.Engine(art_dir, device="cpu", worker=servicer)
                s1 = eng.new_session()
                h1 = eng.session_handles(s1)
                got_tokens = [
                    tok for ev in eng.generate(s1, prompt, 3, params) for tok in ev["token_ids"]
                ]
                self.assertEqual(got_tokens, ref_tokens)

                stats_after_engine = servicer.memory.stats()
                self.assertEqual(stats_after_engine.shared_device_weights, bound_count)

                # 2. Co-located TensorWorker session calling LoadModelWeights reuses resident storage.
                co_sid = stub.CreateSession(worker_pb2.CreateSessionRequest(device="cpu")).session_id
                load_resp = stub.LoadModelWeights(
                    worker_pb2.LoadModelWeightsRequest(
                        session_id=co_sid,
                        artifact="org/tiny-draft:main",
                        blobs=weight_blobs,
                    )
                )
                co_handles = {w.name: int(w.tensor.handle) for w in load_resp.weights}
                stats_after_co = servicer.memory.stats()
                self.assertEqual(stats_after_co.shared_device_weights, bound_count)
                self.assertEqual(stats_after_co.device_bytes, stats_after_engine.device_bytes)

                sample_fqn = next(fqn for fqn in binding["bound"] if fqn in co_handles)
                eng_ptr = eng.shared[sample_fqn].untyped_storage().data_ptr()
                s1_ptr = servicer.memory.get_resident(s1, h1["weights"][sample_fqn]).untyped_storage().data_ptr()
                co_ptr = servicer.memory.get_resident(co_sid, co_handles[sample_fqn]).untyped_storage().data_ptr()
                self.assertEqual(eng_ptr, co_ptr)
                self.assertEqual(s1_ptr, co_ptr)
                expected_sample = eng.shared[sample_fqn].clone()
                sample_ref = weakref.ref(eng.shared[sample_fqn])

                # 3. Memory pressure while Engine is serving must not evict pinned shared weights.
                pressure = torch.ones((max(bound_bytes // 4, 64),), dtype=torch.float32)
                stub.PutTensor(
                    worker_pb2.PutTensorRequest(
                        session_id=co_sid,
                        shape=list(pressure.shape),
                        dtype="float32",
                        data=worker_server.tensor_to_bytes(pressure),
                    )
                )
                self.assertEqual(servicer.memory.stats().clean_evictions, 0)
                self.assertEqual(servicer.memory.stats().shared_device_weights, bound_count)

                # 4. Closing Engine unpins and drops direct references so co_sid can cleanly
                # evict to Tier.BLOB and reclaim memory even while eng is still referenced.
                eng.close()
                self.assertEqual(eng.shared, {})
                servicer.memory.spill_session(co_sid)
                gc.collect()
                self.assertIsNone(sample_ref())
                eng = None
                stats_evicted = servicer.memory.stats()
                self.assertGreaterEqual(stats_evicted.clean_evictions, bound_count)
                self.assertEqual(stats_evicted.shared_device_weights, 0)

                fetched = stub.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=co_sid, handle=co_handles[sample_fqn])
                )
                got_tensor = worker_server.bytes_to_tensor(
                    fetched.data, list(fetched.tensor.shape), fetched.tensor.dtype, torch.device("cpu")
                )
                self.assertTrue(torch.equal(got_tensor, expected_sample))
                self.assertGreaterEqual(servicer.memory.stats().faults_from_blob, 1)

                # 5. Reverse order: Engine loading after co_sid already resident reuses weights with 0 disk bytes.
                for handle in co_handles.values():
                    servicer.memory.get_resident(co_sid, handle)
                eng2 = engine.Engine(art_dir, device="cpu", worker=servicer)
                self.assertEqual(eng2.bytes_fetched, 0)
                self.assertEqual(
                    eng2.shared[sample_fqn].untyped_storage().data_ptr(),
                    servicer.memory.get_resident(co_sid, co_handles[sample_fqn]).untyped_storage().data_ptr(),
                )
                s2 = eng2.new_session()
                got_tokens2 = [
                    tok for ev in eng2.generate(s2, prompt, 3, params) for tok in ev["token_ids"]
                ]
                self.assertEqual(got_tokens2, ref_tokens)
            finally:
                if eng2 is not None:
                    eng2.close()
                if eng is not None:
                    eng.close()
                channel.close()
                server.stop(grace=1)
                servicer.close()

    def test_staged_shared_weights_preserve_casts_views_and_spmd_sharding(self) -> None:
        """Verifies dtype casts, byte views, and TPU SPMD sharding never mutate shared read-only weights in place."""
        import hashlib
        import json
        import struct

        from . import worker_pb2, worker_server

        class _CastAndViewModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w_cast = torch.nn.Parameter(torch.zeros((2, 3), dtype=torch.float32), requires_grad=False)
                self.w_bytes = torch.nn.Parameter(torch.zeros((2, 3), dtype=torch.uint8), requires_grad=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.w_cast.sum() + self.w_bytes.to(torch.float32).sum()

        w_cast_ckpt = torch.tensor([[1.5, -2.0, 0.25], [3.0, 0.5, -1.25]], dtype=torch.float16)
        w_bytes_ckpt = torch.tensor([[-1, 0, 127], [-128, 42, -5]], dtype=torch.int8)

        with tempfile.TemporaryDirectory(prefix="vxpu-cast-shard-") as td:
            blob_dir = os.path.join(td, "blobs")
            os.makedirs(blob_dir)
            cast_raw = worker_server.tensor_to_bytes(w_cast_ckpt)
            bytes_raw = worker_server.tensor_to_bytes(w_bytes_ckpt)
            header = {
                "w_cast": {
                    "dtype": "F16",
                    "shape": list(w_cast_ckpt.shape),
                    "data_offsets": [0, len(cast_raw)],
                },
                "w_bytes": {
                    "dtype": "I8",
                    "shape": list(w_bytes_ckpt.shape),
                    "data_offsets": [len(cast_raw), len(cast_raw) + len(bytes_raw)],
                },
            }
            header_bytes = json.dumps(header).encode("utf-8")
            payload = struct.pack("<Q", len(header_bytes)) + header_bytes + cast_raw + bytes_raw
            sha = hashlib.sha256(payload).hexdigest()
            blob_path = os.path.join(blob_dir, sha)
            with open(blob_path, "wb") as f:
                f.write(payload)

            data_start = 8 + len(header_bytes)
            manifest: dict[str, Any] = {
                "config": {"model_type": "custom_dummy"},
                "files": {
                    sha: {
                        "name": "model.safetensors",
                        "size": len(payload),
                        "source": f"file://{blob_path}",
                    }
                },
                "tensors": {},
            }
            binding: dict[str, Any] = {
                "bound": {
                    "w_cast": {
                        "file_sha256": sha,
                        "offset": data_start,
                        "length": len(cast_raw),
                        "dtype": "F16",
                        "shape": list(w_cast_ckpt.shape),
                    },
                    "w_bytes": {
                        "file_sha256": sha,
                        "offset": data_start + len(cast_raw),
                        "length": len(bytes_raw),
                        "dtype": "I8",
                        "shape": list(w_bytes_ckpt.shape),
                    },
                },
                "stacked": {},
                "derived": [],
                "state": [],
                "unused": [],
                "aliases": {},
            }
            exported = torch.export.export(_CastAndViewModule(), (torch.zeros((1,), dtype=torch.float32),))
            torch.export.save(exported, os.path.join(td, "decode.pt2"))

            servicer = worker_server.TensorWorkerServicer(
                default_device="cpu", keep_alive_s=0, blob_dir=blob_dir
            )
            try:
                co_sid, _ = servicer.open_session("cpu")
                sources = worker_server.inspect_safetensors_blobs(
                    blob_dir, [worker_pb2.WeightBlob(sha256=sha, filename="model.safetensors")], ()
                )
                co_loaded = servicer.load_shared_weights_local(co_sid, sources)
                co_tensors = {src.tensor_name: t for src, (_, t) in zip(sources, co_loaded)}

                eng_sid, _ = servicer.open_session("cpu", managed=True)
                handles: dict[str, int] = {}
                decode_mod, shared_loaded, _, _, _, _, _, _ = engine.load_dense_decode(
                    td,
                    manifest,
                    binding,
                    {},
                    "cpu",
                    worker=servicer,
                    worker_session_id=eng_sid,
                    blob_dir=blob_dir,
                    weight_handles=handles,
                )
                state = decode_mod.state_dict()
                self.assertEqual(state["w_cast"].dtype, torch.float32)
                self.assertTrue(torch.equal(state["w_cast"], w_cast_ckpt.to(torch.float32)))
                self.assertEqual(state["w_bytes"].dtype, torch.uint8)
                self.assertTrue(torch.equal(state["w_bytes"], w_bytes_ckpt.view(torch.uint8)))

                # Shared TensorWorker tensors remain unmutated with their original checkpoint dtypes.
                self.assertEqual(co_tensors["w_cast"].dtype, torch.float16)
                self.assertTrue(torch.equal(co_tensors["w_cast"], w_cast_ckpt))
                self.assertEqual(co_tensors["w_bytes"].dtype, torch.int8)
                self.assertTrue(torch.equal(co_tensors["w_bytes"], w_bytes_ckpt))
                self.assertEqual(
                    shared_loaded["w_cast"].untyped_storage().data_ptr(),
                    co_tensors["w_cast"].untyped_storage().data_ptr(),
                )
                self.assertEqual(
                    shared_loaded["w_bytes"].untyped_storage().data_ptr(),
                    co_tensors["w_bytes"].untyped_storage().data_ptr(),
                )

                # With SPMD sharding active, shard_tensor runs on Engine's private tensors, never on co_sid's shared tensors.
                sharded_calls: list[tuple[str, int]] = []

                class _FakeSharding:
                    def shard_tensor(self, name: str, tensor: torch.Tensor) -> None:
                        sharded_calls.append((name, id(tensor)))

                fake_sharding: Any = _FakeSharding()
                sharded_handles: dict[str, int] = {}
                with mock.patch.object(engine.xla_runtime, "sync"):
                    sharded_mod, _, _, _, _, _, _, _ = engine.load_dense_decode(
                        td,
                        manifest,
                        binding,
                        {},
                        "cpu",
                        sharding=fake_sharding,
                        worker=servicer,
                        worker_session_id=eng_sid,
                        blob_dir=blob_dir,
                        weight_handles=sharded_handles,
                    )
                sharded_names = {name for name, _ in sharded_calls}
                sharded_ids = {tid for _, tid in sharded_calls}
                self.assertIn("w_cast", sharded_names)
                self.assertIn("w_bytes", sharded_names)
                self.assertNotIn(id(co_tensors["w_cast"]), sharded_ids)
                self.assertNotIn(id(co_tensors["w_bytes"]), sharded_ids)
                self.assertEqual(sharded_handles, {})
                self.assertTrue(torch.equal(sharded_mod.state_dict()["w_cast"], w_cast_ckpt.to(torch.float32)))
                self.assertTrue(torch.equal(sharded_mod.state_dict()["w_bytes"], w_bytes_ckpt.view(torch.uint8)))
            finally:
                servicer.close()

    def test_staged_bound_weights_ignore_unbound_dtypes_duplicates_and_corrupt_shard(self) -> None:
        """Verifies per-shard inspection ignores unbound unsupported dtypes and cross-shard duplicate names and falls back per shard on header errors."""
        import hashlib
        import json
        import struct

        from . import worker_server

        class _ThreeWeightModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = torch.nn.Parameter(torch.zeros((2,), dtype=torch.float32), requires_grad=False)
                self.w2 = torch.nn.Parameter(torch.zeros((2,), dtype=torch.float32), requires_grad=False)
                self.w3 = torch.nn.Parameter(torch.zeros((2,), dtype=torch.float32), requires_grad=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.w1.sum() + self.w2.sum() + self.w3.sum()

        w1_val = torch.tensor([1.0, 2.0], dtype=torch.float32)
        w2_val = torch.tensor([3.0, 4.0], dtype=torch.float32)
        w3_val = torch.tensor([5.0, 6.0], dtype=torch.float32)
        dup_val = torch.tensor([9.0, 10.0], dtype=torch.float32)

        def _make_safetensors(header: dict[str, Any], body: bytes) -> tuple[bytes, int]:
            hb = json.dumps(header).encode("utf-8")
            return struct.pack("<Q", len(hb)) + hb + body, 8 + len(hb)

        with tempfile.TemporaryDirectory(prefix="vxpu-shard-fallback-") as td:
            blob_dir = os.path.join(td, "blobs")
            os.makedirs(blob_dir)

            # Shard 1: valid bound w1, unbound tensor with unsupported dtype "F4", and unbound "dup".
            w1_raw = worker_server.tensor_to_bytes(w1_val)
            dup_raw = worker_server.tensor_to_bytes(dup_val)
            fp4_raw = b"\x00\x01\x02\x03"
            s1_payload, s1_data = _make_safetensors(
                {
                    "w1": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(w1_raw)]},
                    "extra_fp4": {"dtype": "F4", "shape": [8], "data_offsets": [len(w1_raw), len(w1_raw) + len(fp4_raw)]},
                    "dup": {"dtype": "F32", "shape": [2], "data_offsets": [len(w1_raw) + len(fp4_raw), len(w1_raw) + len(fp4_raw) + len(dup_raw)]},
                },
                w1_raw + fp4_raw + dup_raw,
            )
            s1_sha = hashlib.sha256(s1_payload).hexdigest()
            s1_path = os.path.join(blob_dir, s1_sha)
            with open(s1_path, "wb") as f:
                f.write(s1_payload)

            # Shard 2: valid bound w2 and cross-shard duplicate name "dup".
            w2_raw = worker_server.tensor_to_bytes(w2_val)
            s2_payload, s2_data = _make_safetensors(
                {
                    "w2": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(w2_raw)]},
                    "dup": {"dtype": "F32", "shape": [2], "data_offsets": [len(w2_raw), len(w2_raw) + len(dup_raw)]},
                },
                w2_raw + dup_raw,
            )
            s2_sha = hashlib.sha256(s2_payload).hexdigest()
            s2_path = os.path.join(blob_dir, s2_sha)
            with open(s2_path, "wb") as f:
                f.write(s2_payload)

            # Shard 3: staged file has a corrupt header so inspection fails and w3 falls back cleanly.
            w3_raw = worker_server.tensor_to_bytes(w3_val)
            corrupt_header = b"not-json-header!"
            s3_payload = struct.pack("<Q", len(corrupt_header)) + corrupt_header + w3_raw
            s3_sha = hashlib.sha256(s3_payload).hexdigest()
            s3_path = os.path.join(blob_dir, s3_sha)
            with open(s3_path, "wb") as f:
                f.write(s3_payload)
            s3_data = 8 + len(corrupt_header)

            manifest: dict[str, Any] = {
                "config": {"model_type": "custom_dummy"},
                "files": {
                    s1_sha: {"name": "model-00001.safetensors", "size": len(s1_payload), "source": f"file://{s1_path}"},
                    s2_sha: {"name": "model-00002.safetensors", "size": len(s2_payload), "source": f"file://{s2_path}"},
                    s3_sha: {"name": "model-00003.safetensors", "size": len(s3_payload), "source": f"file://{s3_path}"},
                },
                "tensors": {},
            }
            binding: dict[str, Any] = {
                "bound": {
                    "w1": {"file_sha256": s1_sha, "offset": s1_data, "length": len(w1_raw), "dtype": "F32", "shape": [2]},
                    "w2": {"file_sha256": s2_sha, "offset": s2_data, "length": len(w2_raw), "dtype": "F32", "shape": [2]},
                    "w3": {"file_sha256": s3_sha, "offset": s3_data, "length": len(w3_raw), "dtype": "F32", "shape": [2]},
                },
                "stacked": {},
                "derived": [],
                "state": [],
                "unused": [],
                "aliases": {},
            }
            exported = torch.export.export(_ThreeWeightModule(), (torch.zeros((1,), dtype=torch.float32),))
            torch.export.save(exported, os.path.join(td, "decode.pt2"))

            servicer = worker_server.TensorWorkerServicer(
                default_device="cpu", keep_alive_s=0, blob_dir=blob_dir
            )
            try:
                eng_sid, _ = servicer.open_session("cpu", managed=True)
                handles: dict[str, int] = {}
                decode_mod, _, _, _, _, _, _, _ = engine.load_dense_decode(
                    td,
                    manifest,
                    binding,
                    {},
                    "cpu",
                    worker=servicer,
                    worker_session_id=eng_sid,
                    blob_dir=blob_dir,
                    weight_handles=handles,
                )
                # w1 and w2 loaded through TensorWorker's shared pool; w3 fell back to fetch_bound_tensors.
                self.assertEqual(set(handles.keys()), {"w1", "w2"})
                self.assertEqual(servicer.memory.stats().shared_device_weights, 2)
                state = decode_mod.state_dict()
                self.assertTrue(torch.equal(state["w1"], w1_val))
                self.assertTrue(torch.equal(state["w2"], w2_val))
                self.assertTrue(torch.equal(state["w3"], w3_val))
            finally:
                servicer.close()


class ManifestRevisionLoadTest(unittest.TestCase):
    """Verifies Engine loads tokenizer and generation config via modelstore, manifest revision, and local paths."""

    def _engine_with_source(
        self,
        source: dict[str, Any],
        *,
        modelstore_url: str = "",
    ) -> Any:
        eng: Any = engine.Engine.__new__(engine.Engine)
        eng.manifest = {"source": source}
        eng.modelstore_url = modelstore_url.rstrip("/")
        return eng

    def test_non_local_manifest_forwards_commit_sha_and_revision(self) -> None:
        """Non-local repos without modelstore forward commit_sha, else revision, else omit revision."""
        from transformers import AutoTokenizer, GenerationConfig

        cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
            (
                {"repo": "org/ft-model", "revision": "v1", "commit_sha": "abc1234"},
                {"revision": "abc1234"},
            ),
            (
                {"repo": "org/ft-model", "revision": "v2", "commit_sha": ""},
                {"revision": "v2"},
            ),
            (
                {"repo": "org/ft-model", "revision": "v3"},
                {"revision": "v3"},
            ),
            (
                {"repo": "org/ft-model"},
                {},
            ),
        ]
        for source, want_kwargs in cases:
            with self.subTest(source=source):
                eng = self._engine_with_source(source)
                fake_tok = object()
                fake_gen_cfg = GenerationConfig(eos_token_id=7)
                with (
                    mock.patch.object(AutoTokenizer, "from_pretrained", return_value=fake_tok) as tok_mock,
                    mock.patch.object(GenerationConfig, "from_pretrained", return_value=fake_gen_cfg) as gen_mock,
                ):
                    tok, gen_cfg = eng._load_tokenizer_and_generation_config()
                    self.assertIs(tok, fake_tok)
                    self.assertEqual(gen_cfg["eos_token_id"], 7)

                tok_mock.assert_called_once_with(source["repo"], **want_kwargs)
                gen_mock.assert_called_once_with(source["repo"], **want_kwargs)

    def test_modelstore_fetch_uses_per_call_endpoint_and_cleans_temp_dir(self) -> None:
        """When modelstore_url is set, Engine fetches metadata from modelstore without mutating HF_ENDPOINT."""
        import huggingface_hub
        from transformers import AutoTokenizer, GenerationConfig
        from vxpu.plan import env_text

        source: dict[str, Any] = {
            "repo": "org/ft-model",
            "revision": "v1",
            "commit_sha": "abc1234",
        }
        eng = self._engine_with_source(source, modelstore_url="http://modelstore.modelstore/")
        fake_tok = object()
        fake_gen_cfg = GenerationConfig(eos_token_id=11)
        captured: dict[str, Any] = {}
        env_before = env_text("HF_ENDPOINT", None)

        def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
            captured["repo_id"] = repo_id
            captured["kwargs"] = kwargs
            os.makedirs(kwargs["local_dir"], exist_ok=True)
            return str(kwargs["local_dir"])

        with (
            mock.patch.object(huggingface_hub, "snapshot_download", side_effect=fake_snapshot_download),
            mock.patch.object(AutoTokenizer, "from_pretrained", return_value=fake_tok) as tok_mock,
            mock.patch.object(GenerationConfig, "from_pretrained", return_value=fake_gen_cfg) as gen_mock,
        ):
            tok, gen_cfg = eng._load_tokenizer_and_generation_config()

        self.assertIs(tok, fake_tok)
        self.assertEqual(gen_cfg["eos_token_id"], 11)
        self.assertEqual(env_text("HF_ENDPOINT", None), env_before)
        self.assertEqual(captured["repo_id"], "org/ft-model")
        self.assertEqual(captured["kwargs"]["revision"], "abc1234")
        self.assertEqual(captured["kwargs"]["endpoint"], "http://modelstore.modelstore")
        local_dir = str(captured["kwargs"]["local_dir"])
        tok_mock.assert_called_once_with(local_dir)
        gen_mock.assert_called_once_with(local_dir)
        # Temporary snapshot directory is removed once loading finishes.
        self.assertFalse(os.path.exists(os.path.dirname(local_dir)))

    def test_modelstore_not_found_falls_back_to_default_hub(self) -> None:
        """A 404 from modelstore falls back to the default Hub with the manifest revision."""
        import huggingface_hub
        from huggingface_hub.errors import (
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
        from transformers import AutoTokenizer, GenerationConfig

        resp_404 = mock.MagicMock()
        resp_404.status_code = 404
        resp_404.headers = {}
        wrapped_404 = LocalEntryNotFoundError("not cached")
        wrapped_404.__cause__ = HfHubHTTPError("404", response=resp_404)

        errors: list[Exception] = [
            RepositoryNotFoundError("missing repo", response=resp_404),
            RevisionNotFoundError("missing rev", response=resp_404),
            wrapped_404,
        ]
        source: dict[str, Any] = {
            "repo": "org/unimported",
            "revision": "main",
            "commit_sha": "deadbeef",
        }
        for err in errors:
            with self.subTest(err=type(err).__name__):
                eng = self._engine_with_source(source, modelstore_url="http://modelstore.modelstore")
                fake_tok = object()
                fake_gen_cfg = GenerationConfig(eos_token_id=13)
                with (
                    mock.patch.object(huggingface_hub, "snapshot_download", side_effect=err),
                    mock.patch.object(AutoTokenizer, "from_pretrained", return_value=fake_tok) as tok_mock,
                    mock.patch.object(GenerationConfig, "from_pretrained", return_value=fake_gen_cfg) as gen_mock,
                ):
                    tok, gen_cfg = eng._load_tokenizer_and_generation_config()

                self.assertIs(tok, fake_tok)
                self.assertEqual(gen_cfg["eos_token_id"], 13)
                tok_mock.assert_called_once_with("org/unimported", revision="deadbeef")
                gen_mock.assert_called_once_with("org/unimported", revision="deadbeef")

    def test_modelstore_transient_error_fails_load(self) -> None:
        """Non-404 modelstore failures propagate instead of silently falling back or dropping the tokenizer."""
        import huggingface_hub
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        resp_503 = mock.MagicMock()
        resp_503.status_code = 503
        resp_503.headers = {}
        wrapped_503 = LocalEntryNotFoundError("unavailable")
        wrapped_503.__cause__ = HfHubHTTPError("503", response=resp_503)

        eng = self._engine_with_source(
            {"repo": "org/ft-model", "revision": "v1"},
            modelstore_url="http://modelstore.modelstore",
        )
        with (
            mock.patch.object(huggingface_hub, "snapshot_download", side_effect=wrapped_503),
            self.assertRaises(LocalEntryNotFoundError),
        ):
            eng._load_tokenizer_and_generation_config()

    def test_local_directory_checkpoint_omits_revision_and_skips_modelstore(self) -> None:
        """Local checkpoint directories skip modelstore, omit revision, and tolerate missing tokenizer files."""
        import huggingface_hub
        from transformers import AutoTokenizer, GenerationConfig

        with tempfile.TemporaryDirectory(prefix="vxpu-local-ckpt-") as local_dir:
            source: dict[str, Any] = {
                "repo": local_dir,
                "revision": "local",
                "commit_sha": "local",
            }
            eng = self._engine_with_source(source, modelstore_url="http://modelstore.modelstore")
            fake_gen_cfg = GenerationConfig(eos_token_id=9)

            # Without tokenizer files, tokenizer is None and neither snapshot_download nor AutoTokenizer runs.
            with (
                mock.patch.object(huggingface_hub, "snapshot_download") as snap_mock,
                mock.patch.object(AutoTokenizer, "from_pretrained") as tok_mock,
                mock.patch.object(GenerationConfig, "from_pretrained", return_value=fake_gen_cfg) as gen_mock,
            ):
                tok, gen_cfg = eng._load_tokenizer_and_generation_config()
                self.assertIsNone(tok)
                self.assertEqual(gen_cfg["eos_token_id"], 9)
            snap_mock.assert_not_called()
            tok_mock.assert_not_called()
            gen_mock.assert_called_once_with(local_dir)

            # With a tokenizer file present, both loaders receive the local path with no revision kwarg.
            with open(os.path.join(local_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            fake_tok = object()
            with (
                mock.patch.object(huggingface_hub, "snapshot_download") as snap_mock,
                mock.patch.object(AutoTokenizer, "from_pretrained", return_value=fake_tok) as tok_mock,
                mock.patch.object(GenerationConfig, "from_pretrained", return_value=fake_gen_cfg) as gen_mock,
            ):
                tok, gen_cfg = eng._load_tokenizer_and_generation_config()
                self.assertIs(tok, fake_tok)
                self.assertEqual(gen_cfg["eos_token_id"], 9)
            snap_mock.assert_not_called()
            tok_mock.assert_called_once_with(local_dir)
            gen_mock.assert_called_once_with(local_dir)


if __name__ == "__main__":
    unittest.main()
