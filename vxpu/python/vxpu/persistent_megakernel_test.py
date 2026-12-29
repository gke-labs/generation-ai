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

"""Unit tests and CUDA-graph benchmark checks for persistent_megakernel."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from . import testutil
from .kernels import persistent_megakernel as pm


class PersistentMegaKernelTest(unittest.TestCase):
    """Verifies deadlock-safety capping, validation, occupancy caching, parity, and CUDA-graph replay."""

    def test_cap_grid_size_enforces_deadlock_invariant(self) -> None:
        """Verifies persistent grid size never exceeds concurrent resident CTA occupancy."""
        self.assertEqual(pm.cap_grid_size(640, 116), 116)
        self.assertEqual(pm.cap_grid_size(16, 116), 16)
        for bad in ((0, 64), (64, 0), (-1, 16)):
            with self.assertRaises(ValueError):
                pm.cap_grid_size(*bad)

    def test_reference_and_validation_cpu(self) -> None:
        """Verifies CPU reference math and input/workspace validation guards."""
        cpu = torch.device("cpu")
        inp = pm.make_inputs(H=128, N=128, hc=4, block_n=32, block_k=32, dtype=torch.bfloat16, device=cpu, seed=7)
        out = pm.reference_decode_block(inp)
        self.assertEqual((tuple(out.shape), out.dtype), ((1, 1, 4, 128), torch.bfloat16))
        self.assertTrue(torch.isfinite(out).all())

        small = pm.make_inputs(H=1, N=1, hc=4, block_n=1, block_k=32, dtype=torch.bfloat16, device=cpu)
        for bad in (
            replace(inp, block_n=0),
            replace(inp, block_k=0),
            replace(small, block_n=-2, weight_scale_inv=torch.empty((0, 1), dtype=torch.float32)),
            replace(inp, weight=torch.zeros((64, 128), dtype=torch.float8_e4m3fn), weight_scale_inv=torch.ones((2, 4))),
            replace(inp, norm_w=inp.norm_w.to("meta")),
        ):
            with self.assertRaises(ValueError):
                pm.reference_decode_block(bad)

        ws = pm.MegaKernelWorkspace.allocate(128, 4, torch.bfloat16, cpu)
        for bad_ws in (
            replace(ws, scratch_x=torch.empty((64,), dtype=torch.bfloat16)),
            replace(ws, barrier=torch.zeros((3,), dtype=torch.int32)),
            replace(ws, barrier=torch.zeros((4,), dtype=torch.int64)),
            replace(ws, out=torch.empty((1, 1, 128, 4), dtype=torch.bfloat16).transpose(2, 3)),
            replace(ws, scratch_y=ws.scratch_y.to("meta")),
        ):
            with self.assertRaises(ValueError):
                pm._prepare(inp, bad_ws)  # pyright: ignore[reportPrivateUsage]

    def test_occupancy_cache_not_poisoned_during_capture(self) -> None:
        """Verifies CUDA graph capture returns 1 CTA/SM fallback without writing to _OCCUPANCY_CACHE."""
        cpu = torch.device("cpu")
        inp = pm.make_inputs(H=64, N=64, hc=4, block_n=32, block_k=32, dtype=torch.bfloat16, device=cpu)
        ws = pm.MegaKernelWorkspace.allocate(64, 4, torch.bfloat16, cpu)
        cache = pm._OCCUPANCY_CACHE  # pyright: ignore[reportPrivateUsage]
        saved = dict(cache)
        cache.clear()
        try:
            with (
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
                mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=58)),
            ):
                got = pm._resolve_occupancy(inp, inp.tensors(), ws, 4, 64)  # pyright: ignore[reportPrivateUsage]
            self.assertEqual(got, (58, 58))
            self.assertEqual(len(cache), 0)
        finally:
            cache.clear()
            cache.update(saved)

    @testutil.requires_cuda_triton
    def test_megakernel_parity_and_cuda_graph_replay(self) -> None:
        """Verifies numerical parity across shapes/dtypes and repeated CUDA-graph replays."""
        cuda = torch.device("cuda")
        for hidden, dtype, block in ((96, torch.bfloat16, 32), (256, torch.float16, 32), (256, torch.bfloat16, 128)):
            inp = pm.make_inputs(H=hidden, N=hidden, hc=4, block_n=block, block_k=block, dtype=dtype, device=cuda, seed=3)
            want = pm.reference_decode_block(inp)
            ws = pm.MegaKernelWorkspace.allocate(hidden, 4, dtype, cuda)
            got, sep = pm.run_megakernel(inp, workspace=ws), pm.run_separate(inp)
            torch.testing.assert_close(got.float(), want.float(), atol=5e-2, rtol=2e-2)
            torch.testing.assert_close(got.float(), sep.float(), atol=1e-3, rtol=1e-3)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                pm.run_megakernel(inp, workspace=ws)
            first: torch.Tensor | None = None
            for _ in range(10):
                ws.out.zero_()
                graph.replay()
                torch.cuda.synchronize()
                first = ws.out.clone() if first is None else first
                self.assertTrue(torch.equal(ws.out, first))
                torch.testing.assert_close(ws.out.float(), want.float(), atol=5e-2, rtol=2e-2)

    @testutil.requires_cuda_triton
    def test_benchmark_cuda_graph_deepseek_shape(self) -> None:
        """Runs parity and CUDA-graph latency comparison on DeepSeek-V4.1 H=5120, N=5120, hc=4."""
        res = pm.benchmark_cuda_graph(H=5120, N=5120, hc=4, block_n=32, block_k=32, warmup=5, iters=30)
        self.assertTrue(1 <= res.grid_size <= res.max_active_ctas)
        self.assertGreater(res.megakernel_us, 0.0)
        self.assertGreater(res.separate_us, 0.0)
        self.assertLess(res.max_abs_diff, 5e-2)
        print(
            f"[persistent_megakernel] H=5120 N=5120 hc=4: mega={res.megakernel_us:.2f} us/iter, "
            f"sep={res.separate_us:.2f} us/iter, speedup={res.speedup:.2f}x, "
            f"grid={res.grid_size}/{res.max_active_ctas}, max_abs_diff={res.max_abs_diff:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
