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

"""Tests for vxpu::bf16_matvec op, reference, and Triton CUDA kernel."""

from typing import Any, cast
import unittest

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil, worker_server
from .kernel_tools.check import run_check
from .kernels import bf16_matvec as bf16_matvec_mod
from .kernels.bf16_matvec import gpu_triton as bf16_matvec_triton


class _BF16MatvecModule(torch.nn.Module):
    """Minimal module exercising vxpu::bf16_matvec for export, lowering, and compile."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            torch.ops.vxpu.bf16_matvec.default(x, self.weight, self.bias),
        )


def _fp32_ground_truth(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Computes float32 linear or batched matmul + optional bias and casts back to x.dtype."""
    if weight.ndim == 3:
        y = torch.bmm(x.to(torch.float32), weight.to(torch.float32).transpose(-1, -2))
        if bias is not None:
            b32 = bias.to(torch.float32)
            y = y + (b32.unsqueeze(1) if bias.ndim == 2 else b32)
        return y.to(x.dtype)
    y = F.linear(
        x.to(torch.float32),
        weight.to(torch.float32),
        None if bias is None else bias.to(torch.float32),
    )
    return y.to(x.dtype)


def _reference_expected(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Computes reference F.linear (2D weight) or torch.bmm (3D weight) output."""
    if weight.ndim == 3:
        y = torch.bmm(x, weight.transpose(-1, -2))
        if bias is not None:
            y = y + (bias.unsqueeze(1) if bias.ndim == 2 else bias)
        return y
    return F.linear(x, weight, bias)


class BF16MatvecCPUTest(unittest.TestCase):
    """Verifies vxpu::bf16_matvec reference math, validation, FakeTensor, and catalog."""

    def test_reference_matches_f_linear_and_bmm_cpu(self) -> None:
        """Verifies CPU reference for 2D F.linear and 3D torch.bmm across dtypes, biases, and empty shapes."""
        cases_2d: list[tuple[tuple[int, ...], int, torch.dtype, bool]] = [
            ((1, 128), 64, torch.bfloat16, False),
            ((4, 128), 64, torch.bfloat16, True),
            ((2, 3, 95), 73, torch.float16, True),
            ((5, 37), 17, torch.bfloat16, False),
            ((64,), 32, torch.bfloat16, True),
            ((64,), 32, torch.float16, False),
            ((0, 128), 64, torch.bfloat16, False),
            ((2, 0, 95), 73, torch.float16, True),
        ]
        gen = torch.Generator(device="cpu").manual_seed(17)
        for x_shape, n, dtype, with_bias in cases_2d:
            k = x_shape[-1]
            x = torch.randn(x_shape, generator=gen, dtype=torch.float32).to(dtype)
            w = ((k**-0.5) * torch.randn((n, k), generator=gen, dtype=torch.float32)).to(dtype)
            bias = (
                (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(dtype)
                if with_bias
                else None
            )
            want = F.linear(x, w, bias)
            got = cast(torch.Tensor, ops.bf16_matvec(x, w, bias))
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, dtype)
            self.assertTrue(
                torch.equal(got, want),
                f"2D reference mismatch for shape={x_shape}, N={n}, dtype={dtype}, bias={with_bias}",
            )

        # (B, M, K, N, dtype, bias_mode) where bias_mode in ("none", "batched", "shared")
        cases_3d: list[tuple[int, int, int, int, torch.dtype, str]] = [
            (2, 1, 128, 96, torch.bfloat16, "none"),
            (2, 1, 128, 96, torch.bfloat16, "batched"),
            (2, 3, 64, 48, torch.bfloat16, "shared"),
            (3, 5, 37, 29, torch.float16, "batched"),
            (0, 1, 64, 32, torch.bfloat16, "batched"),
            (2, 0, 64, 32, torch.float16, "shared"),
        ]
        for b, m, k, n, dtype, bias_mode in cases_3d:
            x = torch.randn((b, m, k), generator=gen, dtype=torch.float32).to(dtype)
            w = ((k**-0.5) * torch.randn((b, n, k), generator=gen, dtype=torch.float32)).to(dtype)
            bias: torch.Tensor | None = None
            if bias_mode == "batched":
                bias = (0.1 * torch.randn((b, n), generator=gen, dtype=torch.float32)).to(dtype)
            elif bias_mode == "shared":
                bias = (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(dtype)
            want = _reference_expected(x, w, bias)
            got = cast(torch.Tensor, ops.bf16_matvec(x, w, bias))
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, dtype)
            self.assertTrue(
                torch.equal(got, want),
                f"3D reference mismatch for B={b}, M={m}, K={k}, N={n}, dtype={dtype}, bias={bias_mode}",
            )

    def test_validation_meta_fake_and_worker_resolve(self) -> None:
        """Verifies 2D and 3D validation in eager/meta/fake modes and TensorWorker op resolution."""
        x, w, bias = bf16_matvec_mod.inputs("2x128->64 bias", "cpu", seed=1)
        assert bias is not None
        xb, wb, bias_b = bf16_matvec_mod.inputs("2x1x128->2x64 bias", "cpu", seed=2)
        assert bias_b is not None

        op_fn = worker_server.resolve_op("vxpu.bf16_matvec.default")
        self.assertTrue(callable(op_fn))
        worker_out = cast(torch.Tensor, op_fn(x, w, bias))
        self.assertEqual(worker_out.shape, (2, 64))
        self.assertEqual(worker_out.dtype, x.dtype)
        worker_out_3d = cast(torch.Tensor, op_fn(xb, wb, bias_b))
        self.assertEqual(worker_out_3d.shape, (2, 1, 64))
        self.assertEqual(worker_out_3d.dtype, xb.dtype)

        bad_cases: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = [
            # 2D validation failures
            (torch.tensor(1.0, dtype=torch.bfloat16), w, None),
            (x.to(torch.float32), w.to(torch.float32), None),
            (x, w.to(torch.float16), None),
            (x, w.unsqueeze(0).unsqueeze(0), None),
            (x[:, :64], w, None),
            (x, w, bias[:32]),
            (x, w, bias.unsqueeze(0)),
            (x, w, bias.to(torch.float16)),
            # 3D batched validation failures
            (x, wb, None),  # 2D x with 3D weight
            (xb[:1], wb, None),  # mismatched batch dim
            (xb[:, :, :64], wb, None),  # mismatched K
            (xb, wb, bias_b[:1]),  # mismatched bias batch dim
            (xb, wb, bias_b[:, :32]),  # mismatched bias N
            (xb, wb, bias_b.unsqueeze(1)),  # rank-3 bias
            (xb, wb, bias_b.to(torch.float16)),  # mismatched bias dtype
        ]
        for bx, bw, bbias in bad_cases:
            with self.assertRaises(ValueError):
                ops.bf16_matvec(bx, bw, bbias)
            with self.assertRaises(ValueError):
                ops.bf16_matvec(
                    bx.to("meta"),
                    bw.to("meta"),
                    None if bbias is None else bbias.to("meta"),
                )

        for tx, tw, tb, want_shape in (
            (x, w, bias, (2, 64)),
            (xb, wb, bias_b, (2, 1, 64)),
            (xb, wb, bias, (2, 1, 64)),
        ):
            meta_out = cast(
                torch.Tensor,
                ops.bf16_matvec(tx.to("meta"), tw.to("meta"), tb.to("meta")),
            )
            self.assertEqual(meta_out.device.type, "meta")
            self.assertEqual(meta_out.shape, want_shape)
            self.assertEqual(meta_out.dtype, tx.dtype)

            with FakeTensorMode() as mode:
                fx = mode.from_tensor(tx)
                fw = mode.from_tensor(tw)
                fb = mode.from_tensor(tb)
                fout = cast(torch.Tensor, torch.ops.vxpu.bf16_matvec.default(fx, fw, fb))
                self.assertEqual(fout.shape, want_shape)
                self.assertEqual(fout.dtype, tx.dtype)

    def test_select_matvec_tiles(self) -> None:
        """Verifies select_matvec_tiles picks single-pass K=2048 for small-N M=1 without altering other shapes."""
        self.assertIn("1x2048->256", bf16_matvec_mod.SCORE_SHAPES)
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 256, 2048), (1, 2048, 0, 4))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 512, 2048), (1, 2048, 0, 4))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 257, 2048), (1, 2048, 0, 4))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 513, 2048), (1, 512, 0, 1))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(2, 256, 2048), (1, 512, 0, 1))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 1536, 1536), (1, 512, 0, 1))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 1536, 1024), (1, 1024, 0, 1))
        self.assertEqual(bf16_matvec_triton.select_matvec_tiles(1, 1536, 5120), (2, 512, 0, 1))

    def test_check_harness_cpu_reference(self) -> None:
        """Verifies kernel_tools.check runs the CPU reference on 2D and 3D specs."""
        for spec in (
            "1x128->64",
            "1x2048->256",
            "2x96->48 float16 bias",
            "2x1x128->2x64 bias",
            "2x3x96->2x48 float16 shared_bias",
        ):
            res = run_check("vxpu::bf16_matvec", "reference", spec, device="cpu", repeat=1)
            self.assertTrue(res.passed, res)
            self.assertEqual(res.deviation, 0.0)


@testutil.requires_cuda_triton
class BF16MatvecCUDATest(unittest.TestCase):
    """Verifies vxpu::bf16_matvec gpu_triton parity, fallbacks, lowering, and CUDA graphs."""

    def _get_impls(self) -> tuple[Any, Any]:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::bf16_matvec"]}
        return impls["gpu_triton"], impls["reference"]

    def test_gpu_triton_parity_shapes_dtypes_and_fallbacks(self) -> None:
        """Verifies gpu_triton against reference across 2D decode shapes, M=0..16, odd N/K, and dtypes."""
        gpu_impl, ref_impl = self._get_impls()
        if not gpu_impl.applies(plan.Plan("cuda")):
            self.skipTest("bf16_matvec gpu_triton not applicable on this host")

        cases: list[tuple[tuple[int, ...], int, torch.dtype, bool]] = [
            # Target DeepSeek-V4.1-Flash decode shapes
            ((1, 1536), 1536, torch.bfloat16, False),
            ((1, 1536), 1536, torch.bfloat16, True),
            ((1, 1024), 1024, torch.bfloat16, False),
            ((1, 2048), 256, torch.bfloat16, False),
            ((1, 2048), 256, torch.bfloat16, True),
            ((1, 2048), 256, torch.float16, True),
            ((1, 2048), 512, torch.bfloat16, False),
            ((1, 2048), 257, torch.bfloat16, True),
            ((1, 2048), 513, torch.bfloat16, False),
            ((2, 2048), 256, torch.bfloat16, False),
            ((1, 5120), 1536, torch.bfloat16, False),
            ((1, 1536), 5120, torch.bfloat16, True),
            # Small-M multi-row fast path (M = 2, 3, 4)
            ((2, 1536), 1536, torch.bfloat16, True),
            ((3, 1024), 1024, torch.bfloat16, False),
            ((4, 5120), 1536, torch.bfloat16, True),
            ((4, 1536), 5120, torch.float16, True),
            # FP16 decode shapes
            ((1, 1536), 1536, torch.float16, False),
            ((1, 1024), 1024, torch.float16, True),
            ((2, 1536), 5120, torch.float16, False),
            # Larger M fallback to F.linear
            ((5, 1536), 1536, torch.bfloat16, True),
            ((8, 1024), 1024, torch.bfloat16, False),
            ((16, 256), 128, torch.float16, True),
            # 1D, 3D-activation-with-2D-weight, and empty inputs
            ((1536,), 1536, torch.bfloat16, True),
            ((2, 2, 768), 512, torch.bfloat16, False),
            ((0, 1536), 1536, torch.bfloat16, False),
            ((2, 0, 256), 128, torch.float16, True),
            # Arbitrary / non-power-of-two / unaligned N and K + tail paths
            ((1, 1), 1, torch.bfloat16, True),
            ((1, 7), 3, torch.bfloat16, False),
            ((1, 37), 17, torch.bfloat16, True),
            ((1, 48), 33, torch.float16, False),
            ((1, 127), 129, torch.bfloat16, True),
            ((1, 513), 511, torch.bfloat16, False),
            ((1, 768), 1025, torch.bfloat16, True),
            ((1, 2049), 1535, torch.bfloat16, False),
            ((1, 2300), 513, torch.float16, True),
            ((3, 2560), 771, torch.bfloat16, True),
        ]

        gen = torch.Generator(device="cpu").manual_seed(42)
        for x_shape, n, dtype, with_bias in cases:
            k = x_shape[-1]
            x = torch.randn(x_shape, generator=gen, dtype=torch.float32).to(
                device="cuda", dtype=dtype
            )
            w = ((k**-0.5) * torch.randn((n, k), generator=gen, dtype=torch.float32)).to(
                device="cuda", dtype=dtype
            )
            bias = (
                (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(
                    device="cuda", dtype=dtype
                )
                if with_bias
                else None
            )
            got = cast(torch.Tensor, gpu_impl.fn(x, w, bias))
            want = cast(torch.Tensor, ref_impl.fn(x, w, bias))
            want_f32 = _fp32_ground_truth(x, w, bias)

            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, dtype)
            if got.numel() == 0:
                continue
            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            torch.testing.assert_close(
                got,
                want,
                atol=atol,
                rtol=rtol,
                msg=f"gpu_triton vs reference mismatch for shape={x_shape}, N={n}, dtype={dtype}, bias={with_bias}",
            )
            torch.testing.assert_close(
                got,
                want_f32,
                atol=atol,
                rtol=rtol,
                msg=f"gpu_triton vs fp32 mismatch for shape={x_shape}, N={n}, dtype={dtype}, bias={with_bias}",
            )

    def test_gpu_triton_3d_batched_parity_and_fallbacks(self) -> None:
        """Verifies gpu_triton 3D batched matvec across wo_a shape, M=1..4, M>4 fallback, empty B/M, and biases."""
        gpu_impl, ref_impl = self._get_impls()
        if not gpu_impl.applies(plan.Plan("cuda")):
            self.skipTest("bf16_matvec gpu_triton not applicable on this host")

        # (B, M, K, N, dtype, bias_mode)
        cases: list[tuple[int, int, int, int, torch.dtype, str]] = [
            # DeepSeek-V4.1-Flash TP=4 wo_a batched shape
            (2, 1, 1024, 1536, torch.bfloat16, "none"),
            (2, 1, 1024, 1536, torch.bfloat16, "batched"),
            (2, 1, 1024, 1536, torch.bfloat16, "shared"),
            (2, 1, 1024, 1536, torch.float16, "batched"),
            (2, 1, 2048, 256, torch.bfloat16, "batched"),
            # Small-M batched fast path (M = 1..4) and BN=2 batched path (K >= 4096, 512 <= N <= 2048)
            (2, 2, 1024, 1536, torch.bfloat16, "batched"),
            (2, 3, 1024, 1536, torch.bfloat16, "shared"),
            (4, 4, 1536, 1536, torch.bfloat16, "batched"),
            (2, 1, 4096, 1024, torch.bfloat16, "batched"),
            (2, 1, 4096, 1025, torch.bfloat16, "shared"),  # odd N with BN=2
            # Larger M fallback to torch.bmm
            (2, 5, 1024, 1536, torch.bfloat16, "batched"),
            (2, 8, 512, 256, torch.float16, "shared"),
            # Empty batch / empty rows
            (0, 1, 1024, 1536, torch.bfloat16, "none"),
            (0, 2, 1024, 1536, torch.bfloat16, "batched"),
            (2, 0, 1024, 1536, torch.float16, "shared"),
            # Odd / tail batched shapes
            (3, 1, 37, 17, torch.bfloat16, "batched"),
            (3, 2, 769, 513, torch.bfloat16, "shared"),
            (2, 3, 1535, 1025, torch.float16, "batched"),
        ]

        gen = torch.Generator(device="cpu").manual_seed(99)
        for b, m, k, n, dtype, bias_mode in cases:
            x = torch.randn((b, m, k), generator=gen, dtype=torch.float32).to(
                device="cuda", dtype=dtype
            )
            w = ((k**-0.5) * torch.randn((b, n, k), generator=gen, dtype=torch.float32)).to(
                device="cuda", dtype=dtype
            )
            bias: torch.Tensor | None = None
            if bias_mode == "batched":
                bias = (0.1 * torch.randn((b, n), generator=gen, dtype=torch.float32)).to(
                    device="cuda", dtype=dtype
                )
            elif bias_mode == "shared":
                bias = (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(
                    device="cuda", dtype=dtype
                )

            got = cast(torch.Tensor, gpu_impl.fn(x, w, bias))
            want = cast(torch.Tensor, ref_impl.fn(x, w, bias))
            want_f32 = _fp32_ground_truth(x, w, bias)

            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, dtype)
            if got.numel() == 0:
                continue
            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            torch.testing.assert_close(
                got,
                want,
                atol=atol,
                rtol=rtol,
                msg=f"3D gpu_triton vs reference mismatch for B={b}, M={m}, K={k}, N={n}, dtype={dtype}, bias={bias_mode}",
            )
            torch.testing.assert_close(
                got,
                want_f32,
                atol=atol,
                rtol=rtol,
                msg=f"3D gpu_triton vs fp32 mismatch for B={b}, M={m}, K={k}, N={n}, dtype={dtype}, bias={bias_mode}",
            )

    def test_non_contiguous_inputs_cuda(self) -> None:
        """Verifies gpu_triton handles non-contiguous 2D and transposed 3D tensors on CUDA."""
        gpu_impl, ref_impl = self._get_impls()
        if not gpu_impl.applies(plan.Plan("cuda")):
            self.skipTest("bf16_matvec gpu_triton not applicable on this host")

        gen = torch.Generator(device="cpu").manual_seed(7)
        x_full = torch.randn((2, 1024), generator=gen, dtype=torch.float32).to(
            device="cuda", dtype=torch.bfloat16
        )
        w_full = (0.03 * torch.randn((1024, 512), generator=gen, dtype=torch.float32)).to(
            device="cuda", dtype=torch.bfloat16
        )
        x_nc = x_full[:, ::2]
        w_nc = w_full.t()[:, ::2]
        self.assertFalse(x_nc.is_contiguous())
        self.assertFalse(w_nc.is_contiguous())

        got = cast(torch.Tensor, gpu_impl.fn(x_nc, w_nc, None))
        want = cast(torch.Tensor, ref_impl.fn(x_nc, w_nc, None))
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)

        # 3D transposed weight view: (B=2, K=1024, N=1536).transpose(-1, -2) -> (2, 1536, 1024)
        xb_full = torch.randn((2, 2, 2048), generator=gen, dtype=torch.float32).to(
            device="cuda", dtype=torch.bfloat16
        )
        xb_nc = xb_full[:, :1, ::2]
        w_bkn = (0.03 * torch.randn((2, 1024, 1536), generator=gen, dtype=torch.float32)).to(
            device="cuda", dtype=torch.bfloat16
        )
        w_bnk_nc = w_bkn.transpose(-1, -2)
        bias_b = (0.1 * torch.randn((2, 1536), generator=gen, dtype=torch.float32)).to(
            device="cuda", dtype=torch.bfloat16
        )
        self.assertFalse(xb_nc.is_contiguous())
        self.assertFalse(w_bnk_nc.is_contiguous())

        got_3d = cast(torch.Tensor, gpu_impl.fn(xb_nc, w_bnk_nc, bias_b))
        want_3d = cast(torch.Tensor, ref_impl.fn(xb_nc, w_bnk_nc, bias_b))
        torch.testing.assert_close(got_3d, want_3d, atol=2e-2, rtol=2e-2)

    def test_check_harness_cuda(self) -> None:
        """Verifies kernel_tools.check passes for gpu_triton on 2D and 3D target shapes."""
        for spec in (
            "1x1536->1536",
            "1x1024->1024",
            "1x2048->256",
            "1x2048->256 float16 bias",
            "1x5120->1536",
            "1x1536->5120 bias",
            "1x1536->1536 float16 bias",
            "4x1536->1536",
            "2x1x1024->2x1536",
            "2x1x1024->2x1536 bias",
            "2x1x1024->2x1536 shared_bias float16",
            "2x4x1024->2x1536",
        ):
            res = run_check("vxpu::bf16_matvec", "gpu_triton", spec, device="cuda", repeat=3)
            self.assertTrue(res.passed, res)

    def test_lower_and_cudagraph_replay(self) -> None:
        """Verifies export, plan lowering, torch.compile, and CUDA graph replay for 2D and 3D shapes."""
        for spec in ("1x1536->1536 bias", "1x2048->256 bias", "2x1x1024->2x1536 bias"):
            x, w, bias = bf16_matvec_mod.inputs(spec, "cuda", seed=11)
            mod = _BF16MatvecModule(w, bias).eval().cuda()
            ep = torch.export.export(mod, (x,))
            gm = ep.module()
            lower.lower(gm, plan.Plan("cuda"))

            targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
            self.assertTrue(
                any("vxpu_triton.bf16_matvec" in t for t in targets),
                f"expected vxpu_triton.bf16_matvec in lowered graph for {spec}, got {targets}",
            )

            expected = _reference_expected(x, w, bias)
            compiled: Any = torch.compile(mod, fullgraph=True)
            torch.testing.assert_close(
                cast(torch.Tensor, compiled(x)), expected, atol=2e-2, rtol=2e-2
            )

            # Warm up and capture in a CUDA graph to verify capturability and zero-drift replay.
            static_x = x.clone()
            with torch.no_grad():
                eager_out = cast(torch.Tensor, gm(static_x))
                torch.cuda.synchronize()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    graph_out = cast(torch.Tensor, gm(static_x))
                static_x.copy_(x)
                g.replay()
                torch.cuda.synchronize()

            torch.testing.assert_close(graph_out, eager_out, atol=0.0, rtol=0.0)
            torch.testing.assert_close(graph_out, expected, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
