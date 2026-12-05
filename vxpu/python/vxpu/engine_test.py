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


if __name__ == "__main__":
    unittest.main()
