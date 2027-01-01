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

"""Tests for vxpu::l2_prefetch custom op, CPU reference, and CUDA Triton kernel."""

from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import l2_prefetch as l2_mod

_DTYPES = (torch.float8_e4m3fn, torch.uint8, torch.bfloat16, torch.float16, torch.float32)


def _sample_tensor(shape: tuple[int, ...], dtype: torch.dtype, device: str) -> torch.Tensor:
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
    return torch.randn(shape, dtype=torch.float32, device=device).to(dtype)


class L2PrefetchTest(unittest.TestCase):
    """Tests CPU no-op behavior, CTA clamping, FakeTensor/SymInt tracing, and validation."""

    def test_cpu_noop_dtypes_and_clamping(self) -> None:
        for dtype in _DTYPES:
            t = _sample_tensor((64, 128), dtype, "cpu")
            before = t.clone()
            handle = cast(torch.Tensor, ops.l2_prefetch(t))
            self.assertEqual(handle.shape, (l2_mod.DEFAULT_NUM_CTAS,))
            self.assertEqual(handle.dtype, torch.int32)
            self.assertEqual(handle.device, t.device)
            self.assertTrue(torch.equal(t, before))

        t = torch.randn((16, 32), dtype=torch.bfloat16)
        self.assertEqual(cast(torch.Tensor, ops.l2_prefetch(t, 0)).shape, (1,))
        self.assertEqual(cast(torch.Tensor, ops.l2_prefetch(t, 4)).shape, (4,))
        self.assertEqual(cast(torch.Tensor, ops.l2_prefetch(t, 999)).shape, (l2_mod.MAX_NUM_CTAS,))
        with self.assertRaises(ValueError):
            ops.l2_prefetch(t.t())

    def test_fake_symint_and_check(self) -> None:
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            s0 = shape_env.create_unbacked_symint()
            ft = torch.empty((s0, 512), dtype=torch.float8_e4m3fn)
            fh = cast(torch.Tensor, torch.ops.vxpu.l2_prefetch(ft, 8))
            self.assertEqual((tuple(fh.shape), fh.dtype), ((8,), torch.int32))

        res = check.run_check("vxpu::l2_prefetch", "reference", "64x128 bfloat16", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class L2PrefetchCudaTest(unittest.TestCase):
    """Tests CUDA Triton execution across dtypes, torch.compile reduce-overhead, and CUDA graphs."""

    def test_cuda_dtypes_empty_and_zero_mutation(self) -> None:
        for dtype in _DTYPES:
            t = _sample_tensor((512, 256), dtype, "cuda")
            before = t.clone()
            handle = cast(torch.Tensor, ops.l2_prefetch(t))
            torch.cuda.synchronize()
            self.assertEqual(handle.shape, (l2_mod.DEFAULT_NUM_CTAS,))
            self.assertTrue(torch.equal(handle, torch.zeros_like(handle)))
            self.assertTrue(torch.equal(t, before))

        empty = torch.empty((0, 64), dtype=torch.float8_e4m3fn, device="cuda")
        self.assertEqual(cast(torch.Tensor, ops.l2_prefetch(empty, 4)).shape, (4,))
        res = check.run_check("vxpu::l2_prefetch", "gpu_triton", "1024x512 float8_e4m3fn", device="cuda", repeat=3)
        self.assertTrue(res.passed, check.line(res))

    def test_lower_compile_reduce_overhead_and_cudagraph(self) -> None:
        w = _sample_tensor((1024, 512), torch.float8_e4m3fn, "cuda")
        before = w.clone()

        class _Mod(torch.nn.Module):
            def forward(self, weight: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, ops.l2_prefetch(weight, 16))

        gm = torch.export.export(_Mod(), (w,)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertTrue(any("vxpu_triton.l2_prefetch" in str(n.target) for n in gm.graph.nodes))

        compiled: Any = torch.compile(gm, mode="reduce-overhead", fullgraph=True)
        for _ in range(3):
            out = cast(torch.Tensor, compiled(w))
            self.assertEqual(out.shape, (16,))
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(w, before))

        _ = gm(w)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(torch.Tensor, gm(w))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured, torch.zeros_like(captured)))
        self.assertTrue(torch.equal(w, before))


if __name__ == "__main__":
    unittest.main()
