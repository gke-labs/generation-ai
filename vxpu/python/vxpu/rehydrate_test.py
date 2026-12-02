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

"""Unit tests for memory-mapped weight helpers and HTTP range retries in rehydrate.py."""

import http.server
import mmap
import os
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
from unittest import mock

import torch

from . import rehydrate


class RehydrateTest(unittest.TestCase):
    """Verifies memory-mapping advice, page-cache release, and HTTP range retry behavior."""

    def test_advise_random(self) -> None:
        """advise_random applies MADV_RANDOM to a memory-mapped tensor when supported."""
        if getattr(mmap, "MADV_RANDOM", None) is None:
            self.skipTest("MADV_RANDOM unavailable on this platform")
        file_backed_fn: Any = getattr(rehydrate, "file_backed")
        advise_random_fn: Any = getattr(rehydrate, "advise_random")
        with tempfile.TemporaryDirectory(prefix="vxpu-advise-") as workdir:
            path = os.path.join(workdir, "advise-random.bin")
            mapped, *_ = file_backed_fn(path, 1 << 16)
            self.assertTrue(advise_random_fn(mapped))

    def test_page_cache_release(self) -> None:
        """release_mapping drops resident pages of a memory-mapped Parameter from page cache."""
        madv_pageout = getattr(mmap, "MADV_PAGEOUT", 21 if sys.platform.startswith("linux") else None)
        if madv_pageout is None:
            self.skipTest("MADV_PAGEOUT unavailable on this platform")

        file_backed_fn: Any = getattr(rehydrate, "file_backed")
        release_mapping_fn: Any = getattr(rehydrate, "release_mapping")
        resident_bytes_fn: Any = getattr(rehydrate, "resident_bytes")

        with tempfile.TemporaryDirectory(prefix="vxpu-pagecache-") as workdir:
            path = os.path.join(workdir, "page-cache-release.bin")
            length = 64 * 1024
            with open(path, "wb") as f:
                f.write(b"\x01" * length)
                f.flush()
                os.fsync(f.fileno())

            mapped, _fresh, commit = file_backed_fn(path, length)
            commit()
            # Read every byte to fault all pages into memory.
            _ = bytes(mapped.numpy())

            before = resident_bytes_fn(mapped)
            if before is None:
                self.skipTest("mincore unavailable")
            self.assertEqual(before, length)

            wrapped = mapped.view(torch.uint8)
            param = torch.nn.Parameter(wrapped, requires_grad=False)
            self.assertTrue(release_mapping_fn(param))

            after = resident_bytes_fn(param)
            self.assertEqual(after, 0)

    def test_read_range_retry(self) -> None:
        """_read_range retries transient 503 responses, bounds total wait, skips 404, and honors stop_event."""
        read_range_fn: Any = getattr(rehydrate, "_read_range")
        payload = b"0123456789abcdef"
        state = {"count_503": 0, "count_always_503": 0, "count_404": 0, "count_zero_retry_after": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/twice-503":
                    state["count_503"] += 1
                    if state["count_503"] <= 2:
                        self.send_response(503)
                        if state["count_503"] == 1:
                            self.send_header("Retry-After", "0.01")
                        self.end_headers()
                        return
                elif self.path == "/always-503":
                    state["count_always_503"] += 1
                    self.send_response(503)
                    self.end_headers()
                    return
                elif self.path == "/zero-retry-after":
                    state["count_zero_retry_after"] += 1
                    self.send_response(503)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                elif self.path == "/not-found":
                    state["count_404"] += 1
                    self.send_response(404)
                    self.end_headers()
                    return
                range_hdr = self.headers.get("Range") or ""
                start, end = map(int, range_hdr.removeprefix("bytes=").split("-"))
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        def _noop_log(*_args: Any) -> None:
            pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            # Case 1: Server returns 503 twice then 206 for a range.
            logged: list[str] = []
            buf = bytearray(8)
            read_range_fn(
                f"http://127.0.0.1:{port}/twice-503",
                2,
                8,
                memoryview(buf),
                log=logged.append,
                max_wait=1.0,
                backoff_base=0.01,
            )
            self.assertEqual(bytes(buf), payload[2:10])
            self.assertEqual(len(logged), 2)
            self.assertIn("0.01s", logged[0])
            for msg in logged:
                self.assertIn("503", msg)
                self.assertIn("offset 2", msg)
                self.assertIn("twice-503", msg)
                self.assertIn("wait", msg.lower())

            # Case 2: Server always returns 503: fails after bounded wait with attempt count.
            with self.assertRaises(Exception) as always_ctx:
                read_range_fn(
                    f"http://127.0.0.1:{port}/always-503",
                    0,
                    4,
                    memoryview(bytearray(4)),
                    log=_noop_log,
                    max_wait=0.03,
                    backoff_base=0.005,
                )
            self.assertIn("503", str(always_ctx.exception))
            self.assertIn("attempt", str(always_ctx.exception).lower())
            self.assertGreater(state["count_always_503"], 1)

            # Case 3: Server returns 404: not retried.
            logged_404: list[str] = []
            with self.assertRaises(Exception) as not_found_ctx:
                read_range_fn(
                    f"http://127.0.0.1:{port}/not-found",
                    0,
                    4,
                    memoryview(bytearray(4)),
                    log=logged_404.append,
                    max_wait=1.0,
                    backoff_base=0.01,
                )
            self.assertIn("404", str(not_found_ctx.exception))
            self.assertEqual(logged_404, [])
            self.assertEqual(state["count_404"], 1)

            # Case 4: Server returns 503 with Retry-After: 0: fails within budget with attempt count.
            with self.assertRaises(Exception) as zero_ctx:
                read_range_fn(
                    f"http://127.0.0.1:{port}/zero-retry-after",
                    0,
                    4,
                    memoryview(bytearray(4)),
                    log=_noop_log,
                    max_wait=0.03,
                    backoff_base=0.005,
                )
            self.assertIn("503", str(zero_ctx.exception))
            self.assertIn("attempt", str(zero_ctx.exception).lower())
            self.assertGreater(state["count_zero_retry_after"], 1)

            # Case 5: stop_event aborts retry wait promptly without exhausting max_wait.
            stop = threading.Event()
            timer = threading.Timer(0.02, stop.set)
            timer.start()
            t0 = time.monotonic()
            try:
                with self.assertRaises(RuntimeError) as stop_ctx:
                    read_range_fn(
                        f"http://127.0.0.1:{port}/always-503",
                        0,
                        4,
                        memoryview(bytearray(4)),
                        stop_event=stop,
                        log=_noop_log,
                        max_wait=10.0,
                        backoff_base=1.0,
                    )
            finally:
                timer.cancel()
            self.assertIn("load stopped", str(stop_ctx.exception))
            self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_fetch_stacked_coalesced_http(self) -> None:
        """fetch_stacked and fetch_stacked_batch coalesce multi-expert ranges with gaps, repack, CAS, and stop_event."""
        num_experts = 128
        raw_blob = bytearray()
        manifest_tensors: dict[str, dict[str, Any]] = {}
        file_sha = "0" * 64

        def add_tensor(name: str, tensor: torch.Tensor, dtype_code: str) -> None:
            raw = bytes(tensor.contiguous().view(torch.uint8).numpy())
            offset = len(raw_blob)
            raw_blob.extend(raw)
            manifest_tensors[name] = {
                "file_sha256": file_sha,
                "offset": offset,
                "length": len(raw),
                "dtype": dtype_code,
                "shape": list(tensor.shape),
            }

        gen = torch.Generator().manual_seed(42)
        expected_gate_raw: list[torch.Tensor] = []
        expected_up_raw: list[torch.Tensor] = []
        expected_zeros_raw: list[torch.Tensor] = []
        expected_scales_raw: list[torch.Tensor] = []

        # Lay out 128 experts with interleaved qweight, qzeros, scales, and unused gap bytes.
        for e in range(num_experts):
            gate = torch.randint(0, 1 << 30, (16, 4), generator=gen, dtype=torch.int32)
            up = torch.randint(0, 1 << 30, (16, 4), generator=gen, dtype=torch.int32)
            # GPTQ v1 nibbles must stay in 0..14 so +1 stays within 4 bits.
            zeros = torch.full((2, 4), 0x77777777, dtype=torch.int32) ^ (e & 0x7)
            scales = torch.randn((2, 32), generator=gen, dtype=torch.float16)

            add_tensor(f"e.{e}.gate.qweight", gate, "I32")
            raw_blob.extend(b"\xaa" * 128)  # unused interleaved gap
            add_tensor(f"e.{e}.up.qweight", up, "I32")
            add_tensor(f"e.{e}.gate.qzeros", zeros, "I32")
            raw_blob.extend(b"\xbb" * 128)  # unused interleaved gap
            add_tensor(f"e.{e}.gate.scales", scales, "F16")

            expected_gate_raw.append(gate)
            expected_up_raw.append(up)
            expected_zeros_raw.append(zeros)
            expected_scales_raw.append(scales)

        # Add a second separated region past a large gap to verify gap-splitting.
        large_gap_offset = len(raw_blob)
        raw_blob.extend(b"\xcc" * (64 * 1024))
        far_tensor = torch.randint(0, 1 << 30, (16, 4), generator=gen, dtype=torch.int32)
        add_tensor("far.qweight", far_tensor, "I32")
        self.assertGreater(manifest_tensors["far.qweight"]["offset"] - large_gap_offset, 32 * 1024)

        payload = bytes(raw_blob)
        lock = threading.Lock()
        requests_seen: list[tuple[int, int]] = []
        slow_stop = threading.Event()
        slow_first_chunk_sent = threading.Event()

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                range_hdr = self.headers.get("Range") or ""
                start, end = map(int, range_hdr.removeprefix("bytes=").split("-"))
                with lock:
                    requests_seen.append((start, end))
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                if self.path == "/slow":
                    # Drip small chunks so the client cancels mid-stream via stop_event.
                    step = 4096
                    for pos in range(0, len(chunk), step):
                        try:
                            self.wfile.write(chunk[pos : pos + step])
                            self.wfile.flush()
                        except OSError:
                            return
                        if pos == 0:
                            slow_first_chunk_sent.set()
                        if slow_stop.wait(0.05):
                            return
                    return
                self.wfile.write(chunk)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        port = server.server_port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{port}/model.safetensors"
            files: dict[str, dict[str, Any]] = {
                file_sha: {"size": len(payload), "name": "model.safetensors", "source": url}
            }

            # 1. Single fetch_stacked across 256 parts (gate + up concatenated per expert) with
            # AWQ repack and interleaved gaps coalesces into 1 HTTP Range GET.
            gate_up_spec: dict[str, Any] = {
                "parts": [[f"e.{e}.gate.qweight", f"e.{e}.up.qweight"] for e in range(num_experts)],
                "cat_dim": 1,
                "stack": True,
                "repack": "awq_qweight",
            }
            requests_seen.clear()
            got_gate_up, downloaded = rehydrate.fetch_stacked(gate_up_spec, manifest_tensors, files)
            expected_gate_up = torch.stack(
                [
                    torch.cat(
                        [rehydrate.repack_int4(g, "awq_qweight"), rehydrate.repack_int4(u, "awq_qweight")],
                        dim=1,
                    )
                    for g, u in zip(expected_gate_raw, expected_up_raw)
                ],
                dim=0,
            )
            self.assertEqual(len(requests_seen), 1)
            self.assertEqual(downloaded, num_experts * 2 * (16 * 4 * 4))
            self.assertTrue(torch.equal(got_gate_up, expected_gate_up))

            # 2. Tighter max_span bounds each range GET and still produces only a handful of requests.
            requests_seen.clear()
            got_bounded, _ = rehydrate.fetch_stacked(
                gate_up_spec, manifest_tensors, files, max_span=64 * 1024, max_gap=4 * 1024
            )
            self.assertGreater(len(requests_seen), 1)
            self.assertLessEqual(len(requests_seen), 6)
            for start, end in requests_seen:
                self.assertLessEqual(end - start + 1, 64 * 1024)
            self.assertTrue(torch.equal(got_bounded, expected_gate_up))

            # 3. fetch_stacked_batch coalesces all 4 interleaved specs (512 parts) into 1 HTTP GET.
            batch_specs: dict[str, dict[str, Any]] = {
                "gate_qweight": {
                    "parts": [[f"e.{e}.gate.qweight"] for e in range(num_experts)],
                    "cat_dim": 0,
                    "stack": True,
                    "repack": "awq_qweight",
                },
                "up_qweight": {
                    "parts": [[f"e.{e}.up.qweight"] for e in range(num_experts)],
                    "cat_dim": 0,
                    "stack": True,
                },
                "gate_qzeros": {
                    "parts": [[f"e.{e}.gate.qzeros"] for e in range(num_experts)],
                    "cat_dim": 0,
                    "stack": True,
                    "repack": "gptq_v1_qzeros",
                },
                "gate_scales": {
                    "parts": [[f"e.{e}.gate.scales"] for e in range(num_experts)],
                    "cat_dim": 0,
                    "stack": True,
                },
            }
            requests_seen.clear()
            got_batch: dict[str, torch.Tensor] = {}
            for fqn, tensor, _dl in rehydrate.fetch_stacked_batch(batch_specs, manifest_tensors, files):
                got_batch[fqn] = tensor
            self.assertEqual(len(requests_seen), 1)
            self.assertTrue(
                torch.equal(
                    got_batch["gate_qweight"],
                    torch.stack([rehydrate.repack_int4(t, "awq_qweight") for t in expected_gate_raw]),
                )
            )
            self.assertTrue(torch.equal(got_batch["up_qweight"], torch.stack(expected_up_raw)))
            self.assertTrue(
                torch.equal(
                    got_batch["gate_qzeros"],
                    torch.stack([rehydrate.repack_int4(t, "gptq_v1_qzeros") for t in expected_zeros_raw]),
                )
            )
            self.assertTrue(torch.equal(got_batch["gate_scales"], torch.stack(expected_scales_raw)))

            # 4. Large gap exceeding max_gap splits into separate HTTP Range requests.
            split_spec: dict[str, Any] = {
                "parts": [["e.0.gate.qweight"], ["far.qweight"]],
                "cat_dim": 0,
                "stack": True,
            }
            requests_seen.clear()
            got_split, _ = rehydrate.fetch_stacked(split_spec, manifest_tensors, files, max_gap=4096)
            self.assertEqual(len(requests_seen), 2)
            self.assertTrue(torch.equal(got_split, torch.stack([expected_gate_raw[0], far_tensor])))

            # 5. CAS caching serves warm reloads with 0 HTTP requests and handles partial cache misses.
            with tempfile.TemporaryDirectory(prefix="vxpu-coalesce-cas-") as cas_dir:
                requests_seen.clear()
                got_cold, dl_cold = rehydrate.fetch_stacked(
                    gate_up_spec, manifest_tensors, files, cas_dir=cas_dir
                )
                self.assertEqual(len(requests_seen), 1)
                self.assertGreater(dl_cold, 0)
                self.assertTrue(torch.equal(got_cold, expected_gate_up))

                requests_seen.clear()
                got_warm, dl_warm = rehydrate.fetch_stacked(
                    gate_up_spec, manifest_tensors, files, cas_dir=cas_dir
                )
                self.assertEqual(len(requests_seen), 0)
                self.assertEqual(dl_warm, 0)
                self.assertTrue(torch.equal(got_warm, expected_gate_up))

                # Evict 3 consecutive parts and verify only those uncached bytes are re-fetched.
                tensor_key_fn: Any = getattr(rehydrate, "tensor_key")
                evicted_bytes = 0
                for e in (10, 11, 12):
                    ref = manifest_tensors[f"e.{e}.gate.qweight"]
                    evicted_bytes += int(ref["length"])
                    os.remove(os.path.join(cas_dir, str(tensor_key_fn(ref))))
                requests_seen.clear()
                got_partial, dl_partial = rehydrate.fetch_stacked(
                    gate_up_spec, manifest_tensors, files, cas_dir=cas_dir
                )
                self.assertEqual(len(requests_seen), 1)
                self.assertEqual(dl_partial, evicted_bytes)
                self.assertTrue(torch.equal(got_partial, expected_gate_up))

            # 6. Tensors larger than PART_BYTES stay on the multi-part concurrent reader.
            requests_seen.clear()
            got_large: dict[int, torch.Tensor] = {}
            dl_large = 0
            with mock.patch.object(rehydrate, "PART_BYTES", 64):
                for idx, t, dl in rehydrate.fetch_tensors([manifest_tensors["e.0.gate.qweight"]], files):
                    got_large[idx] = t
                    dl_large += dl
            self.assertGreater(len(requests_seen), 1)
            self.assertEqual(dl_large, int(manifest_tensors["e.0.gate.qweight"]["length"]))
            self.assertTrue(torch.equal(got_large[0], expected_gate_raw[0]))

            # 7. Local file:// reads remain bit-identical.
            with tempfile.TemporaryDirectory(prefix="vxpu-coalesce-file-") as file_dir:
                local_path = os.path.join(file_dir, "model.safetensors")
                with open(local_path, "wb") as f:
                    f.write(payload)
                local_files: dict[str, dict[str, Any]] = {
                    file_sha: {"size": len(payload), "name": "model.safetensors", "source": "file://" + local_path}
                }
                got_local, dl_local = rehydrate.fetch_stacked(gate_up_spec, manifest_tensors, local_files)
                self.assertEqual(dl_local, num_experts * 2 * (16 * 4 * 4))
                self.assertTrue(torch.equal(got_local, expected_gate_up))

            # 8. stop_event cancels an in-flight coalesced HTTP stream promptly.
            slow_files: dict[str, dict[str, Any]] = {
                file_sha: {
                    "size": len(payload),
                    "name": "model.safetensors",
                    "source": f"http://127.0.0.1:{port}/slow",
                }
            }
            stop = threading.Event()

            def trigger_stop() -> None:
                slow_first_chunk_sent.wait(timeout=2.0)
                stop.set()

            stopper = threading.Thread(target=trigger_stop, daemon=True)
            stopper.start()
            t0 = time.monotonic()
            with mock.patch.object(rehydrate, "CHUNK", 4096):
                with self.assertRaises(RuntimeError) as stop_ctx:
                    rehydrate.fetch_stacked(gate_up_spec, manifest_tensors, slow_files, stop_event=stop)
            stopper.join(timeout=2.0)
            self.assertIn("load stopped", str(stop_ctx.exception))
            self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            slow_stop.set()
            server.shutdown()
            server.server_close()

    def test_coalesce_spans_overlap_and_qwen3_30b_scale(self) -> None:
        """_coalesce_spans merges overlapping ranges and keeps 48-layer Qwen3-30B-scale loads to ~150-300 spans."""
        coalesce_fn: Any = getattr(rehydrate, "_coalesce_spans")

        # Overlapping and duplicate ranges merge into one span bounded by the outer endpoints.
        spans = coalesce_fn([(100, 300, 0), (100, 300, 1), (200, 450, 2), (10_000, 10_100, 3)], 1024, 256)
        self.assertEqual(len(spans), 2)
        self.assertEqual((spans[0][0], spans[0][1]), (100, 450))
        self.assertEqual([idx for _, _, idx in spans[0][2]], [0, 1, 2])
        self.assertEqual((spans[1][0], spans[1][1]), (10_000, 10_100))

        # Simulate 48 layers x 128 experts across 4 shards (~74,739 tensors, ~16.93 GB total).
        total_spans = 0
        total_tensors = 0
        layers_per_shard = 12
        for _shard in range(4):
            bound_ranges: list[tuple[int, int, int]] = []
            stacked_ranges: list[tuple[int, int, int]] = []
            offset = 0
            for _layer in range(layers_per_shard):
                # ~21 bound attention/norm/router tensors (~12 MiB per layer).
                for _ in range(21):
                    size = 600 * 1024
                    bound_ranges.append((offset, offset + size, total_tensors))
                    offset += size
                    total_tensors += 1
                # 128 experts x 12 quantized tensors (~340 MiB per layer, with small gaps).
                for _ in range(128 * 12):
                    size = 220 * 1024
                    stacked_ranges.append((offset, offset + size, total_tensors))
                    offset += size + 1024
                    total_tensors += 1
            total_spans += len(coalesce_fn(bound_ranges))
            total_spans += len(coalesce_fn(stacked_ranges))
        self.assertEqual(total_tensors, 48 * (21 + 128 * 12))
        self.assertGreaterEqual(total_spans, 150)
        self.assertLessEqual(total_spans, 300)

    def test_hf_token_headers(self) -> None:
        """_range_headers attaches HF Bearer tokens only for HTTPS huggingface.co URLs."""
        range_headers_fn: Any = getattr(rehydrate, "_range_headers")
        hf_url = "https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/resolve/main/model.safetensors"
        local_url = "http://127.0.0.1:8080/model.safetensors"
        http_hf_url = "http://huggingface.co/Qwen/model.safetensors"

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
            self.assertEqual(range_headers_fn(hf_url, 0, 99), {"Range": "bytes=0-99"})

        with mock.patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": "hf_legacy"}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            self.assertEqual(
                range_headers_fn(hf_url, 10, 20),
                {"Range": "bytes=10-20", "Authorization": "Bearer hf_legacy"},
            )
            self.assertEqual(range_headers_fn(local_url, 10, 20), {"Range": "bytes=10-20"})
            self.assertEqual(range_headers_fn(http_hf_url, 10, 20), {"Range": "bytes=10-20"})

        with mock.patch.dict(
            os.environ,
            {"HF_TOKEN": "hf_primary", "HUGGING_FACE_HUB_TOKEN": "hf_legacy"},
            clear=False,
        ):
            self.assertEqual(
                range_headers_fn(hf_url, 0, 7),
                {"Range": "bytes=0-7", "Authorization": "Bearer hf_primary"},
            )


if __name__ == "__main__":
    unittest.main()
