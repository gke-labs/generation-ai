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

"""Tests for the Inductor-fusible triton_op fp8_block_linear b=1 matvec prototype."""

from typing import Any, cast
import unittest

import torch
import torch.nn.functional as F

from . import kernels, ops, plan, testutil
from .kernel_tools import fp8_block_linear_triton_op_poc as poc
from .kernels import fp8_block_linear as fp8_mod


class FP8BlockLinearTritonOpPocTest(unittest.TestCase):
    """Verifies CPU validation/reference parity and CUDA Inductor triton_op fusion."""

    def test_cpu_chain_parity_and_b1_validation(self) -> None:
        """Verifies CPU custom_op chain matches reference, skips discovery, and validates inputs."""
        _ = ops
        discovered = kernels.discover()
        self.assertNotIn(poc.__name__, discovered)
        self.assertFalse(any("triton_op_poc" in name for name in discovered))
        x, w, sc, bias, bn, bk = fp8_mod.inputs("1x256->128 bias", device="cpu", seed=3)
        nw = torch.ones((256,), dtype=x.dtype)
        up = torch.linspace(-1.0, 1.0, 128, dtype=x.dtype).unsqueeze(0)
        ref_impl = plan.reference_of("vxpu::fp8_block_linear")
        assert ref_impl is not None
        proj = cast(torch.Tensor, ref_impl.fn(poc.rms_norm(x, nw), w, sc, bias, bn, bk))
        torch.testing.assert_close(
            poc.rms_norm_fp8_silu_mul(x, nw, w, sc, up=up, use_triton_op=False, bias=bias, block_n=bn, block_k=bk),
            F.silu(proj.clamp(-6.0, 6.0)) * up, rtol=0.0, atol=0.0,
        )
        torch.testing.assert_close(
            poc.rms_norm_fp8_silu_mul(x, nw, w, sc, up=None, use_triton_op=False, bias=bias, block_n=bn, block_k=bk),
            F.silu(proj.clamp(-6.0, 6.0)) * 0.5, rtol=0.0, atol=0.0,
        )
        with self.assertRaisesRegex(ValueError, "b=1"):
            poc.validate_b1_input(torch.zeros((2, 256), dtype=x.dtype), 256)
        with self.assertRaises((RuntimeError, ValueError)):
            poc.fp8_block_matvec(x, w, sc, bias, bn, bk)

    @testutil.requires_cuda_triton
    def test_cuda_compile_cudagraph_parity_and_fusion(self) -> None:
        """Verifies CUDA-graph parity, Inductor output_code fusion, and latency comparison."""
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("fp8_block_matvec requires SM >= 8.9")

        results = poc.compare_paths("1x512->256 bias", warmup=5, iters=20)
        custom_t, triton_t = results["custom_op_mul_tensor"], results["triton_op_mul_tensor"]
        custom_s, triton_s = results["custom_op_mul_scalar"], results["triton_op_mul_scalar_fused"]
        torch.testing.assert_close(triton_t.output, custom_t.output, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(triton_s.output, custom_s.output, rtol=2e-2, atol=2e-2)
        self.assertGreaterEqual(custom_t.extern_vxpu_calls, 1)
        self.assertEqual(triton_t.extern_vxpu_calls, 0)
        self.assertIn("fp8_block_matvec_kernel", triton_t.triton_kernels)
        self.assertGreaterEqual(custom_s.extern_vxpu_calls, 1)
        self.assertEqual(triton_s.extern_vxpu_calls, 0)
        self.assertTrue(triton_s.fused_epilogue)
        self.assertEqual(len(triton_s.triton_kernels), 2)
        for r in results.values():
            self.assertGreater(r.latency_us, 0.0)

        # Verify CUDA-graph replay updates outputs when input x changes across calls.
        x0, w, sc, bias, bn, bk = fp8_mod.inputs("1x512->256 bias", device="cuda", seed=11)
        nw = torch.ones((512,), device="cuda", dtype=x0.dtype)
        ref_impl = plan.reference_of("vxpu::fp8_block_linear")
        assert ref_impl is not None

        def _chain(t: torch.Tensor) -> torch.Tensor:
            return poc.rms_norm_fp8_silu_mul(
                t, nw, w, sc, up=None, use_triton_op=True, bias=bias, block_n=bn, block_k=bk
            )

        inductor_config: Any = getattr(torch, "_inductor").config
        torch.compiler.reset()
        with inductor_config.patch(epilogue_fusion_user_defined_triton_kernel=True):
            compiled = torch.compile(_chain, mode="reduce-overhead")
            for seed in (11, 19, 23):
                nx, _, _, _, _, _ = fp8_mod.inputs("1x512->256 bias", device="cuda", seed=seed)
                proj = cast(torch.Tensor, ref_impl.fn(poc.rms_norm(nx, nw), w, sc, bias, bn, bk))
                want = F.silu(proj.clamp(-6.0, 6.0)) * 0.5
                torch.testing.assert_close(compiled(nx), want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
