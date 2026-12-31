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

"""Tests for vxpu::hc_post_pre_rmsnorm custom op, reference, and Triton CUDA kernel."""

from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import hc_post_pre_rmsnorm as fused_mod


def _unfused_reference(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_next = cast(torch.Tensor, ops.hc_post_residual(y, residual, post, comb))
    x_normed = cast(torch.Tensor, ops.hc_pre_rmsnorm(x_next, pre_mix, weight, eps))
    return x_next, x_normed


class HCPostPreRMSNormTest(unittest.TestCase):
    """Tests CPU reference parity with hc_post_residual + hc_pre_rmsnorm, FakeTensor, and validation."""

    def test_reference_matches_unfused_hc_ops(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for hc in (1, 2, 4, 8):
                y, residual, post, comb, pre_mix, weight, eps = fused_mod.inputs(
                    f"2x3x{hc}x192 {dt}", "cpu", seed=hc
                )
                got_next, got_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.hc_post_pre_rmsnorm(y, residual, post, comb, pre_mix, weight, eps),
                )
                want_next, want_normed = _unfused_reference(y, residual, post, comb, pre_mix, weight, eps)
                self.assertEqual(got_next.dtype, dtype)
                self.assertEqual(got_normed.dtype, dtype)
                torch.testing.assert_close(got_next, want_next, atol=0.0, rtol=0.0)
                torch.testing.assert_close(got_normed, want_normed, atol=0.0, rtol=0.0)

    def test_fake_meta_validation_and_check(self) -> None:
        with FakeTensorMode():
            fy = torch.empty(1, 2, 5120, dtype=torch.bfloat16)
            fres = torch.empty(1, 2, 4, 5120, dtype=torch.bfloat16)
            fpost = torch.empty(1, 2, 4, dtype=torch.float32)
            fcomb = torch.empty(1, 2, 4, 4, dtype=torch.float32)
            fpre = torch.empty(1, 2, 4, dtype=torch.float32)
            fw = torch.empty(5120, dtype=torch.bfloat16)
            fnext, fnorm = cast(
                tuple[torch.Tensor, torch.Tensor],
                torch.ops.vxpu.hc_post_pre_rmsnorm(fy, fres, fpost, fcomb, fpre, fw, 1e-20),
            )
            self.assertEqual((tuple(fnext.shape), fnext.dtype), ((1, 2, 4, 5120), torch.bfloat16))
            self.assertEqual((tuple(fnorm.shape), fnorm.dtype), ((1, 2, 5120), torch.bfloat16))

        y, residual, post, comb, pre_mix, weight, eps = fused_mod.inputs("1x2x4x64", "cpu")
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y[..., :32], residual, post, comb, pre_mix, weight, eps)
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y, residual, post[..., :2], comb, pre_mix, weight, eps)
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y, residual, post, comb[..., :2], pre_mix, weight, eps)
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y, residual, post, comb, pre_mix[..., :2], weight, eps)
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y, residual, post, comb, pre_mix, weight[:32], eps)
        with self.assertRaises(ValueError):
            ops.hc_post_pre_rmsnorm(y, residual, post, comb, pre_mix, weight, -1.0)

        res = check.run_check("vxpu::hc_post_pre_rmsnorm", "reference", "1x2x4x64", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class HCPostPreRMSNormCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, multi-pass H, torch.compile, lowering, and CUDA graphs."""

    def test_triton_matches_unfused_dtypes_and_widths(self) -> None:
        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        fused_impl = next(i for i in plan.REGISTRY["vxpu::hc_post_pre_rmsnorm"] if i.name == "gpu_triton")
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for shape in (
                "1x1x4x5120",
                "1x1x4x4096",
                "1x2x4x3072",
                "2x3x4x192",
                "1x2x1x256",
                "2x3x2x192",
                "1x2x8x256",
                "1x1x16x128",
                "1x1x4x10240",
            ):
                y, residual, post, comb, pre_mix, weight, eps = fused_mod.inputs(
                    f"{shape} {dt}", "cuda", seed=7
                )
                got_next, got_normed = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    fused_impl.fn(y, residual, post, comb, pre_mix, weight, eps),
                )
                want_next, want_normed = _unfused_reference(y, residual, post, comb, pre_mix, weight, eps)
                self.assertEqual(got_next.dtype, dtype)
                self.assertEqual(got_normed.dtype, dtype)
                torch.testing.assert_close(got_next, want_next, atol=atol, rtol=rtol)
                torch.testing.assert_close(got_normed, want_normed, atol=atol, rtol=rtol)

    def test_compile_lower_and_cudagraph_capture(self) -> None:
        y, residual, post, comb, pre_mix, weight, eps = fused_mod.inputs(
            "1x1x4x5120 bfloat16", "cuda", seed=19
        )
        want_next, want_normed = _unfused_reference(y, residual, post, comb, pre_mix, weight, eps)

        class _Mod(torch.nn.Module):
            def forward(
                self,
                y_in: torch.Tensor,
                res_in: torch.Tensor,
                post_in: torch.Tensor,
                comb_in: torch.Tensor,
                pre_in: torch.Tensor,
                w_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.hc_post_pre_rmsnorm(y_in, res_in, post_in, comb_in, pre_in, w_in, eps),
                )

        ep = torch.export.export(_Mod(), (y, residual, post, comb, pre_mix, weight))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.hc_post_pre_rmsnorm" in t for t in targets))
        got_next, got_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            gm(y, residual, post, comb, pre_mix, weight),
        )
        torch.testing.assert_close(got_next, want_next, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_normed, want_normed, atol=2e-2, rtol=2e-2)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        comp_next, comp_normed = cast(
            tuple[torch.Tensor, torch.Tensor],
            compiled(y, residual, post, comb, pre_mix, weight),
        )
        torch.testing.assert_close(comp_next, want_next, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(comp_normed, want_normed, atol=2e-2, rtol=2e-2)

        _ = gm(y, residual, post, comb, pre_mix, weight)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap_next, cap_normed = cast(
                tuple[torch.Tensor, torch.Tensor],
                gm(y, residual, post, comb, pre_mix, weight),
            )
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cap_next, want_next, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cap_normed, want_normed, atol=2e-2, rtol=2e-2)

        res = check.run_check("vxpu::hc_post_pre_rmsnorm", "gpu_triton", "1x1x4x5120", device="cuda", repeat=3)
        self.assertTrue(res.passed, check.line(res))


if __name__ == "__main__":
    unittest.main()
