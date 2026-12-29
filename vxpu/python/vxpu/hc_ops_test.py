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

"""Tests for vxpu::hc_pre_rmsnorm and vxpu::hc_post_residual ops and Triton CUDA kernels."""

from collections.abc import Callable
from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import hc_post_residual as post_mod
from .kernels import hc_pre_rmsnorm as pre_mod
from .models.deepseek_v41 import DeepSeekV41DecoderLayer
from .models.layers import RMSNorm

_deepseek_hc_post = cast(
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    getattr(DeepSeekV41DecoderLayer, "_hc_post"),
)


def _deepseek_pre_rmsnorm(
    x: torch.Tensor, pre_mix: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    norm = RMSNorm(weight.shape[0], eps=eps, zero_centered=False)
    norm.weight = torch.nn.Parameter(weight, requires_grad=False)
    return cast(torch.Tensor, norm(DeepSeekV41DecoderLayer.hc_pre(x, pre_mix)))


class HCOpsTest(unittest.TestCase):
    """Tests CPU reference parity with DeepSeekV41DecoderLayer, FakeTensor, and validation."""

    def test_reference_matches_deepseek_v41(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for hc in (2, 4, 8):
                x, pre_mix, weight, eps = pre_mod.inputs(f"2x3x{hc}x192 {dt}", "cpu", seed=hc)
                got_pre = cast(torch.Tensor, ops.hc_pre_rmsnorm(x, pre_mix, weight, eps))
                want_pre = _deepseek_pre_rmsnorm(x, pre_mix, weight, eps)
                self.assertEqual(got_pre.dtype, dtype)
                torch.testing.assert_close(got_pre, want_pre, atol=0.0, rtol=0.0)

                y, residual, post, comb = post_mod.inputs(f"2x3x{hc}x192 {dt}", "cpu", seed=hc + 10)
                got_post = cast(torch.Tensor, ops.hc_post_residual(y, residual, post, comb))
                want_post = _deepseek_hc_post(y, residual, post, comb)
                self.assertEqual(got_post.dtype, dtype)
                torch.testing.assert_close(got_post, want_post, atol=0.0, rtol=0.0)

    def test_fake_meta_validation_and_check(self) -> None:
        with FakeTensorMode():
            fx = torch.empty(1, 2, 4, 5120, dtype=torch.bfloat16)
            fp = torch.empty(1, 2, 4, dtype=torch.float32)
            fw = torch.empty(5120, dtype=torch.bfloat16)
            fc = torch.empty(1, 2, 4, 4, dtype=torch.float32)
            fpre = cast(torch.Tensor, torch.ops.vxpu.hc_pre_rmsnorm(fx, fp, fw, 1e-20))
            self.assertEqual((tuple(fpre.shape), fpre.dtype), ((1, 2, 5120), torch.bfloat16))
            fpost = cast(torch.Tensor, torch.ops.vxpu.hc_post_residual(fpre, fx, fp, fc))
            self.assertEqual((tuple(fpost.shape), fpost.dtype), ((1, 2, 4, 5120), torch.bfloat16))

        x, pre_mix, weight, eps = pre_mod.inputs("1x2x4x64", "cpu")
        with self.assertRaises(ValueError):
            ops.hc_pre_rmsnorm(x, pre_mix[..., :2], weight, eps)
        with self.assertRaises(ValueError):
            ops.hc_pre_rmsnorm(x, pre_mix, weight[:32], eps)
        with self.assertRaises(ValueError):
            ops.hc_pre_rmsnorm(x, pre_mix, weight, -1.0)

        y, residual, post, comb = post_mod.inputs("1x2x4x64", "cpu")
        with self.assertRaises(ValueError):
            ops.hc_post_residual(y[..., :32], residual, post, comb)
        with self.assertRaises(ValueError):
            ops.hc_post_residual(y, residual, post, comb[..., :2])

        r_pre = check.run_check("vxpu::hc_pre_rmsnorm", "reference", "1x2x4x64", device="cpu", repeat=1)
        self.assertTrue(r_pre.passed, check.line(r_pre))
        r_post = check.run_check("vxpu::hc_post_residual", "reference", "1x2x4x64", device="cpu", repeat=1)
        self.assertTrue(r_post.passed, check.line(r_post))


@testutil.requires_cuda_triton
class HCOpsCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, multi-pass H, torch.compile, lowering, and CUDA graphs."""

    def test_triton_matches_deepseek_v41_dtypes_and_widths(self) -> None:
        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        pre_impl = next(i for i in plan.REGISTRY["vxpu::hc_pre_rmsnorm"] if i.name == "gpu_triton")
        post_impl = next(i for i in plan.REGISTRY["vxpu::hc_post_residual"] if i.name == "gpu_triton")
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for shape in ("1x1x4x5120", "2x3x2x192", "1x2x8x256", "1x1x16x128", "1x1x4x10240"):
                x, pre_mix, weight, eps = pre_mod.inputs(f"{shape} {dt}", "cuda", seed=7)
                got_pre = cast(torch.Tensor, pre_impl.fn(x, pre_mix, weight, eps))
                want_pre = _deepseek_pre_rmsnorm(x, pre_mix, weight, eps)
                self.assertEqual(got_pre.dtype, dtype)
                torch.testing.assert_close(got_pre, want_pre, atol=atol, rtol=rtol)

                y, residual, post, comb = post_mod.inputs(f"{shape} {dt}", "cuda", seed=13)
                got_post = cast(torch.Tensor, post_impl.fn(y, residual, post, comb))
                want_post = _deepseek_hc_post(y, residual, post, comb)
                self.assertEqual(got_post.dtype, dtype)
                torch.testing.assert_close(got_post, want_post, atol=atol, rtol=rtol)

    def test_compile_lower_and_cudagraph_capture(self) -> None:
        x, pre_mix, weight, eps = pre_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=19)
        _, _, post, comb = post_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=23)
        want_pre = _deepseek_pre_rmsnorm(x, pre_mix, weight, eps)
        want_post = _deepseek_hc_post(want_pre, x, post, comb)

        class _Mod(torch.nn.Module):
            def forward(
                self,
                x_in: torch.Tensor,
                pre_in: torch.Tensor,
                w_in: torch.Tensor,
                post_in: torch.Tensor,
                comb_in: torch.Tensor,
            ) -> torch.Tensor:
                h = cast(torch.Tensor, ops.hc_pre_rmsnorm(x_in, pre_in, w_in, eps))
                return cast(torch.Tensor, ops.hc_post_residual(h, x_in, post_in, comb_in))

        ep = torch.export.export(_Mod(), (x, pre_mix, weight, post, comb))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.hc_pre_rmsnorm" in t for t in targets))
        self.assertTrue(any("vxpu_triton.hc_post_residual" in t for t in targets))
        torch.testing.assert_close(
            cast(torch.Tensor, gm(x, pre_mix, weight, post, comb)), want_post, atol=2e-2, rtol=2e-2
        )

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        torch.testing.assert_close(
            cast(torch.Tensor, compiled(x, pre_mix, weight, post, comb)), want_post, atol=2e-2, rtol=2e-2
        )

        _ = gm(x, pre_mix, weight, post, comb)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(torch.Tensor, gm(x, pre_mix, weight, post, comb))
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, want_post, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
