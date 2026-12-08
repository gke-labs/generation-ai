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


class _StubTokenizer:
    """Minimal tokenizer stub for Engine.chat finish_reason tests."""

    bos_token: str | None = None

    def __call__(
        self, text: str, add_special_tokens: bool = True, return_tensors: str = "pt"
    ) -> dict[str, torch.Tensor]:
        del text, add_special_tokens, return_tensors
        return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool = True,
        return_tensors: str = "pt",
        return_dict: bool = True,
    ) -> dict[str, torch.Tensor]:
        del messages, add_generation_prompt, return_tensors, return_dict
        return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(t) for t in token_ids)


def _make_stub_engine(emitted_tokens: Sequence[int], max_cache_len: int, eos_id: int = 9) -> engine.Engine:
    """Builds a minimal Engine instance with deterministic scripted logits."""
    eng = engine.Engine.__new__(engine.Engine)
    vocab_size = 16
    step = {"i": 0}

    def next_logits(seq_len: int) -> torch.Tensor:
        idx = step["i"]
        step["i"] += 1
        tok = emitted_tokens[idx] if idx < len(emitted_tokens) else 5
        logits = torch.full((1, seq_len, vocab_size), -10.0)
        logits[0, -1, tok] = 10.0
        return logits

    def prefill_run(*, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        del cache_position
        return next_logits(int(input_ids.shape[1]))

    def decode_run(*, input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        del input_ids, cache_position
        return next_logits(1)

    def noop(_arg: Any) -> None:
        return None

    eng_any: Any = eng
    eng_any._lock = threading.Lock()
    eng_any.device = "cpu"
    eng_any.max_cache_len = max_cache_len
    eng_any.min_prefill_len = 2
    eng_any.eos_ids = {eos_id}
    eng_any.generation_config = {}
    eng_any.binding = {}
    eng_any.expert_mover = None
    eng_any.external_scope = contextlib.nullcontext
    eng_any._speculation = None
    eng_any._drafter = None
    eng_any._verify_split = None
    eng_any._decode_split = None
    eng_any._verify_run = None
    eng_any.run_record_file = None
    eng_any.step_plan_out_file = None
    eng_any.tokenizer = _StubTokenizer()
    eng_any.sessions = {"s1": {"state": {}, "cached_ids": [], "messages": []}}
    eng_any._current = None
    eng_any._bind = noop
    eng_any._reset_state = noop
    eng_any._prefill_run = prefill_run
    eng_any._decode_run = decode_run
    return eng


class FinishReasonTest(unittest.TestCase):
    """Verifies eos, length, and cache_limit finish_reason in Engine and ExecuteChat."""

    def _run_generate(
        self, emitted: Sequence[int], prompt: list[int], max_new_tokens: int, max_cache_len: int
    ) -> dict[str, Any]:
        eng_any: Any = _make_stub_engine(emitted, max_cache_len=max_cache_len)
        done: dict[str, Any] | None = None
        chunks: Iterator[dict[str, Any]] = eng_any.generate(
            "s1", prompt, max_new_tokens, engine.SamplingParams(do_sample=False)
        )
        for chunk in chunks:
            if chunk["done"]:
                done = chunk
        assert done is not None
        return done

    def test_generate_distinguishes_eos_length_and_cache_limit(self) -> None:
        # Stops at EOS before hitting max_new_tokens or max_cache_len.
        eos_done = self._run_generate([4, 9, 5], prompt=[1, 2, 3], max_new_tokens=10, max_cache_len=6)
        self.assertEqual(eos_done["finish_reason"], "eos")
        self.assertEqual(eos_done["generated"], 2)

        # EOS on the very last allowed cache slot still reports "eos".
        eos_last_done = self._run_generate([4, 5, 9], prompt=[1, 2, 3], max_new_tokens=10, max_cache_len=6)
        self.assertEqual(eos_last_done["finish_reason"], "eos")
        self.assertEqual(eos_last_done["generated"], 3)

        # Stops at max_new_tokens when cache has remaining room.
        len_done = self._run_generate([4, 5, 6, 7], prompt=[1, 2, 3], max_new_tokens=2, max_cache_len=10)
        self.assertEqual(len_done["finish_reason"], "length")
        self.assertEqual(len_done["generated"], 2)

        # Exact tie (max_new_tokens == allowed_tokens) reports "length".
        tie_done = self._run_generate([4, 5, 6], prompt=[1, 2, 3], max_new_tokens=3, max_cache_len=6)
        self.assertEqual(tie_done["finish_reason"], "length")
        self.assertEqual(tie_done["generated"], 3)

        # Requesting 0 tokens reports "length" even when prompt fills cache.
        zero_done = self._run_generate([4], prompt=[1, 2, 3], max_new_tokens=0, max_cache_len=3)
        self.assertEqual(zero_done["finish_reason"], "length")
        self.assertEqual(zero_done["generated"], 0)

        # Stops early because max_cache_len < prompt_len + max_new_tokens.
        cache_done = self._run_generate([4, 5, 6, 7], prompt=[1, 2, 3], max_new_tokens=10, max_cache_len=5)
        self.assertEqual(cache_done["finish_reason"], "cache_limit")
        self.assertEqual(cache_done["generated"], 2)

        # Prompt fills cache completely while caller requested > 0 tokens.
        full_done = self._run_generate([4], prompt=[1, 2, 3], max_new_tokens=4, max_cache_len=3)
        self.assertEqual(full_done["finish_reason"], "cache_limit")
        self.assertEqual(full_done["generated"], 0)

    def test_chat_and_execute_chat_carry_finish_reason(self) -> None:
        from . import server, vxpu_pb2

        for emitted, max_new, max_cache, expected in [
            ([4, 9], 10, 8, "eos"),
            ([4, 5, 6], 2, 8, "length"),
            ([4, 5, 6, 7], 10, 5, "cache_limit"),
        ]:
            eng = _make_stub_engine(emitted, max_cache_len=max_cache)
            servicer = server.ExecutorServicer.__new__(server.ExecutorServicer)
            servicer_any: Any = servicer
            servicer_any.lock = threading.Lock()
            servicer_any.engine = eng
            servicer_any.last_used = 0.0
            ctx = mock.MagicMock()
            req = vxpu_pb2.ExecuteChatRequest(
                request=vxpu_pb2.ChatRequest(session_id="s1", text="hi", max_new_tokens=max_new),
            )
            resp: vxpu_pb2.ExecuteChatResponse = servicer_any.ExecuteChat(req, ctx)
            self.assertEqual(resp.response.finish_reason, expected)


if __name__ == "__main__":
    unittest.main()
