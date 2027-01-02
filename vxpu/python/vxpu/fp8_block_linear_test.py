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

"""Tests for vxpu::fp8_block_linear under the kernel contract."""

import json
import math
import unittest
from typing import Any, cast
from unittest import mock

import torch

from . import lower, ops, plan, plan_pb2, testutil, worker_server
from .kernel_tools.check import find_inputs, run_check
from .kernels import fp8_block_linear as fp8_block_mod
from .kernels import fp8_block_linear_swiglu as fp8_block_swiglu_mod
from .kernels.fp8_block_linear import gpu_triton as gpu_triton_mod


def _explicit_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    """Computes elementwise block dequantization and float32 matmul as ground truth."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    w_f32 = weight.to(torch.float32)
    scale = (
        weight_scale_inv.repeat_interleave(block_n, dim=0)[:n, :]
        .repeat_interleave(block_k, dim=1)[:, :k]
    )
    y = torch.matmul(x.reshape(-1, k).to(torch.float32), (w_f32 * scale).t())
    if bias is not None:
        y = y + bias.to(torch.float32)
    return y.to(x.dtype).reshape(tuple(x.shape[:-1]) + (n,))


class _FP8BlockLinearModule(torch.nn.Module):
    """Minimal module exercising vxpu::fp8_block_linear for export, compile, and lowering."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: torch.Tensor | None,
        block_n: int,
        block_k: int,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale_inv", weight_scale_inv)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias: torch.Tensor | None = None
        self.block_n = block_n
        self.block_k = block_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            torch.ops.vxpu.fp8_block_linear.default(
                x, self.weight, self.weight_scale_inv, self.bias, self.block_n, self.block_k
            ),
        )


class _FP8BlockLinearSwiGLUModule(torch.nn.Module):
    """Minimal module exercising vxpu::fp8_block_linear_swiglu for export, compile, and lowering."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: torch.Tensor | None,
        block_n: int,
        block_k: int,
        swiglu_limit: float,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale_inv", weight_scale_inv)
        self.register_buffer("bias", bias)
        self.block_n = block_n
        self.block_k = block_k
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            torch.ops.vxpu.fp8_block_linear_swiglu.default(
                x,
                self.weight,
                self.weight_scale_inv,
                self.bias,
                self.block_n,
                self.block_k,
                self.swiglu_limit,
            ),
        )


class FP8BlockLinearKernelTest(unittest.TestCase):
    """Verifies vxpu::fp8_block_linear reference math, registration, and Triton CUDA kernel."""

    def test_reference_matches_explicit_dequant_cpu(self) -> None:
        """Verifies CPU reference across dtypes, bias, non-power-of-two, rank, and empty shapes."""
        cases: list[tuple[tuple[int, ...], int, int, int, torch.dtype, bool]] = [
            ((1, 256), 128, 128, 128, torch.bfloat16, False),
            ((4, 256), 128, 128, 128, torch.bfloat16, True),
            ((2, 3, 195), 130, 128, 128, torch.float16, True),
            ((5, 37), 17, 13, 17, torch.float32, False),
            ((128,), 64, 64, 64, torch.bfloat16, True),
            ((0, 256), 128, 128, 128, torch.bfloat16, False),
            ((2, 0, 195), 130, 128, 128, torch.float16, True),
        ]
        gen = torch.Generator(device="cpu").manual_seed(23)
        for x_shape, n, bn, bk, dtype, with_bias in cases:
            k = x_shape[-1]
            x = torch.randn(x_shape, generator=gen, dtype=torch.float32).to(dtype)
            w = torch.randn((n, k), generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn)
            sc = torch.empty((math.ceil(n / bn), math.ceil(k / bk)), dtype=torch.float32).uniform_(
                0.01, 0.2, generator=gen
            )
            bias = (
                (0.1 * torch.randn((n,), generator=gen, dtype=torch.float32)).to(dtype)
                if with_bias
                else None
            )
            want = _explicit_reference(x, w, sc, bias, bn, bk)
            got = cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_linear.default(x, w, sc, bias, bn, bk),
            )
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, dtype)
            self.assertTrue(
                torch.equal(got, want),
                f"reference mismatch for shape={x_shape}, N={n}, block=({bn},{bk}), dtype={dtype}, bias={with_bias}",
            )

    def test_validation_meta_fake_and_worker_resolve(self) -> None:
        """Verifies validation in eager/meta/fake modes and TensorWorker op resolution."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        x, w, sc, bias, bn, bk = fp8_block_mod.inputs("2x256->128 bias", "cpu", seed=1)
        assert bias is not None
        op_fn = worker_server.resolve_op("vxpu.fp8_block_linear.default")
        self.assertTrue(callable(op_fn))
        worker_out = cast(torch.Tensor, op_fn(x, w, sc, bias, bn, bk))
        self.assertEqual(worker_out.shape, (2, 128))
        self.assertEqual(worker_out.dtype, x.dtype)

        bad_cases: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]] = [
            (torch.tensor(1.0, dtype=x.dtype), w, sc, None, bn, bk),
            (x.to(torch.int32), w, sc, None, bn, bk),
            (x, w.to(torch.bfloat16), sc, None, bn, bk),
            (x[:, :128], w, sc, None, bn, bk),
            (x, w, sc.to(torch.bfloat16), None, bn, bk),
            (x, w, sc[:, :1], None, bn, bk),
            (x, w, sc, bias[:64], bn, bk),
            (x, w, sc, bias.unsqueeze(0), bn, bk),
            (x, w, sc, None, 0, bk),
            (x, w, sc, None, bn, -1),
        ]
        for bx, bw, bsc, bbias, bbn, bbk in bad_cases:
            with self.assertRaises(ValueError):
                torch.ops.vxpu.fp8_block_linear.default(bx, bw, bsc, bbias, bbn, bbk)
            with self.assertRaises(ValueError):
                torch.ops.vxpu.fp8_block_linear.default(
                    bx.to("meta"),
                    bw.to("meta"),
                    bsc.to("meta"),
                    None if bbias is None else bbias.to("meta"),
                    bbn,
                    bbk,
                )
            with FakeTensorMode():
                fx = torch.empty(bx.shape, dtype=bx.dtype)
                fw = torch.empty(bw.shape, dtype=bw.dtype)
                fsc = torch.empty(bsc.shape, dtype=bsc.dtype)
                fbias = None if bbias is None else torch.empty(bbias.shape, dtype=bbias.dtype)
                with self.assertRaises(ValueError):
                    torch.ops.vxpu.fp8_block_linear.default(fx, fw, fsc, fbias, bbn, bbk)

        out_meta = cast(
            torch.Tensor,
            torch.ops.vxpu.fp8_block_linear.default(
                x.to("meta"), w.to("meta"), sc.to("meta"), bias.to("meta"), bn, bk
            ),
        )
        self.assertEqual(out_meta.shape, (2, 128))
        self.assertEqual(out_meta.dtype, x.dtype)

        with FakeTensorMode():
            out_fake = cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_linear.default(
                    torch.empty((2, 3, 256), dtype=torch.float16),
                    torch.empty((128, 256), dtype=torch.float8_e4m3fn),
                    torch.empty((1, 2), dtype=torch.float32),
                    None,
                    128,
                    128,
                ),
            )
            self.assertEqual(out_fake.shape, (2, 3, 128))
            self.assertEqual(out_fake.dtype, torch.float16)

    def test_input_builder_shapes_and_modifiers(self) -> None:
        """Verifies the input builder parses shapes, block sizes, bias, and dtypes."""
        x, w, sc, bias, bn, bk = fp8_block_mod.inputs("2x3x195->130 bn=64 bk=64 bias float16", "cpu", seed=5)
        self.assertEqual(x.shape, (2, 3, 195))
        self.assertEqual(x.dtype, torch.float16)
        self.assertEqual(w.shape, (130, 195))
        self.assertEqual(w.dtype, torch.float8_e4m3fn)
        self.assertEqual(sc.shape, (3, 4))
        self.assertEqual(sc.dtype, torch.float32)
        self.assertIsNotNone(bias)
        assert bias is not None
        self.assertEqual(bias.shape, (130,))
        self.assertEqual(bias.dtype, torch.float16)
        self.assertEqual((bn, bk), (64, 64))

        with self.assertRaises(ValueError):
            fp8_block_mod.inputs("1x128->64 bn=0", "cpu")
        with self.assertRaises(ValueError):
            fp8_block_mod.inputs("1x128->64 bogus", "cpu")

    def test_kernel_contract_registration_and_sm89_guard(self) -> None:
        """Verifies catalog registration and SM >= 8.9 gating for gpu_triton."""
        op = "vxpu::fp8_block_linear"
        self.assertIn(op, plan.REGISTRY)
        impls = plan.REGISTRY[op]
        names = [im.name for im in impls]
        self.assertEqual(names, ["gpu_triton", "reference"])

        ref_impl = next(im for im in impls if im.name == "reference")
        self.assertTrue(ref_impl.reference)
        self.assertEqual(ref_impl.numerics, "bit-identical")
        self.assertEqual(ref_impl.devices, ("cpu", "cuda", "tpu"))
        self.assertTrue(ref_impl.lowerable)
        self.assertEqual(ref_impl.kind, plan_pb2.SITE_KIND_DENSE_GEMV)

        triton_impl = next(im for im in impls if im.name == "gpu_triton")
        self.assertEqual(triton_impl.numerics, "rounding")
        self.assertEqual(triton_impl.devices, ("cuda",))
        self.assertTrue(triton_impl.lowerable)
        self.assertEqual(triton_impl.kind, plan_pb2.SITE_KIND_DENSE_GEMV)
        self.assertIsNotNone(triton_impl.applies)

        table = plan.load_table(json.dumps({"sites": [{"op": op, "impl": "gpu_triton"}]}))
        self.assertIsNotNone(table)

        fake_plan: dict[str, bool] = {"triton": True}
        assert triton_impl.applies is not None
        with (
            mock.patch.object(gpu_triton_mod, "_base_triton_applies", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        ):
            self.assertFalse(triton_impl.applies(fake_plan, rows=1))
        for cap in ((8, 9), (9, 0), (10, 0)):
            with (
                mock.patch.object(gpu_triton_mod, "_base_triton_applies", return_value=True),
                mock.patch("torch.cuda.get_device_capability", return_value=cap),
            ):
                self.assertTrue(triton_impl.applies(fake_plan, rows=1))

    def test_cpu_kernel_check(self) -> None:
        """Verifies kernel-check runs cleanly on CPU for the reference implementation."""
        res = run_check("vxpu::fp8_block_linear", "reference", "1x256->128", device="cpu", repeat=3)
        self.assertTrue(res.passed, f"CPU reference check failed: {res}")
        self.assertEqual(res.deviation, 0.0)
        self.assertGreater(res.bytes, 0)

    def test_matvec_tile_selection(self) -> None:
        """Verifies adaptive 1D matvec tile choices across decode shapes and fallbacks."""
        # Small-N large-K uses BN=1, BK=1024, 4 warps to maximize SM occupancy.
        self.assertEqual(gpu_triton_mod.select_matvec_tiles(1, 576, 5120, 32, 32), (1, 1024, 0, 4, 0, True))
        self.assertEqual(gpu_triton_mod.select_matvec_tiles(1, 1536, 5120, 32, 32), (2, 1024, 0, 2, 0, True))
        self.assertEqual(gpu_triton_mod.select_matvec_tiles(1, 5120, 3072, 32, 32), (2, 1024, 0, 2, 0, True))
        self.assertEqual(gpu_triton_mod.select_matvec_tiles(1, 5120, 576, 32, 32), (2, 512, 64, 1, 0, True))
        self.assertEqual(gpu_triton_mod.select_matvec_tiles(4, 576, 5120, 128, 128), (2, 1024, 0, 4, 0, True))
        # Fallbacks when K <= block_k or block_k is non-power-of-two.
        self.assertFalse(gpu_triton_mod.select_matvec_tiles(1, 128, 128, 128, 128)[5])
        self.assertFalse(gpu_triton_mod.select_matvec_tiles(1, 64, 512, 32, 17)[5])

        # Vectorized M=1 tile selection adapts BN, vector width V, and warps to SM count
        # across the five DeepSeek-V4.1 TP=4 shapes and falls back when unaligned.
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(1664, 5120, 32, 32, 58), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(2048, 1536, 32, 32, 58), (2, 128, 16, 4, True))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(5120, 3072, 32, 32, 58), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(1152, 5120, 32, 32, 58), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(5120, 576, 32, 32, 58), (2, 64, 16, 1, True))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(512, 5120, 32, 32, 58), (2, 128, 8, 4, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(1664, 5120, 32, 32, 188), (2, 128, 8, 4, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(2048, 1536, 32, 32, 188), (2, 128, 16, 4, True))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(5120, 3072, 32, 32, 188), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(1152, 5120, 32, 32, 188), (2, 128, 8, 4, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(5120, 576, 32, 32, 188), (2, 64, 16, 1, True))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(2048, 2048, 128, 128, 58), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_vec16_tiles(128, 5120, 32, 32, 188), (1, 128, 16, 4, False))
        self.assertIsNone(gpu_triton_mod.select_vec16_tiles(130, 195, 128, 128, 58))
        self.assertIsNone(gpu_triton_mod.select_vec16_tiles(64, 512, 32, 17, 58))

        # Packed u32 M=1 tile selection covers all DeepSeek-V4.1 TP=4 decode shapes on both
        # 58-SM (L4) and 188-SM (Blackwell) GPUs and falls back when unaligned.
        self.assertEqual(gpu_triton_mod.select_u32_tiles(1664, 5120, 32, 32, 58), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(2048, 1536, 32, 32, 58), (2, 128, 16, 4, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 384, 32, 32, 58), (2, 16, 32, 1, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 256, 32, 32, 58), (4, 32, 8, 1, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(1664, 5120, 32, 32, 188), (1, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(1408, 5120, 32, 32, 188), (1, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(1152, 5120, 32, 32, 188), (1, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(2048, 1536, 32, 32, 188), (1, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(2048, 1280, 32, 32, 188), (2, 128, 16, 4, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 576, 32, 32, 188), (2, 64, 16, 2, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 384, 32, 32, 188), (2, 16, 32, 1, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 256, 32, 32, 188), (4, 32, 8, 1, True))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 3072, 32, 32, 188), (2, 64, 16, 2, False))
        self.assertEqual(gpu_triton_mod.select_u32_tiles(5120, 368, 32, 16, 188), (2, 32, 16, 1, True))
        self.assertIsNone(gpu_triton_mod.select_u32_tiles(130, 195, 128, 128, 188))
        self.assertIsNone(gpu_triton_mod.select_u32_tiles(64, 512, 32, 17, 188))
        # Multi-row M in 2..4 fixes BN == 1 to keep per-thread registers low and occupancy high.
        for m_rows in (2, 3, 4):
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(5120, 256, 32, 32, 188, M=m_rows), (1, 16, 16, 1, True)
            )
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(1664, 5120, 32, 32, 58, M=m_rows), (1, 64, 16, 2, False)
            )
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(1664, 5120, 32, 32, 188, M=m_rows), (1, 64, 16, 2, False)
            )
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(5120, 384, 32, 32, 188, M=m_rows), (1, 16, 32, 1, True)
            )
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(2048, 256, 32, 32, 58, fuse_swiglu=True, M=m_rows),
                (1, 16, 16, 1, True),
            )
            self.assertEqual(
                gpu_triton_mod.select_u32_tiles(576, 5120, 32, 32, 188, fuse_swiglu=True, M=m_rows),
                (1, 64, 16, 2, False),
            )
        self.assertIsNone(gpu_triton_mod.select_u32_tiles(5120, 256, 32, 32, 58, M=0))
        self.assertIsNone(gpu_triton_mod.select_u32_tiles(5120, 256, 32, 32, 58, M=5))

    def test_selection_context_and_shape_scoped_table(self) -> None:
        """Verifies ops.context formats {rows}x{K}->{N}, stays symbolic-safe, and matches shape tables."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        x, w, sc, bias, bn, bk = fp8_block_mod.inputs("2x256->128 bias", "cpu", seed=7)
        dev, key, ctx = ops.context("vxpu::fp8_block_linear", x, w, sc, bias, bn, bk)
        self.assertEqual((dev, key, ctx), ("cpu", "2x256->128", {"rows": 2}))

        x3, w3, sc3, _, bn3, bk3 = fp8_block_mod.inputs("2x3x256->128", "cpu", seed=8)
        dev3, key3, ctx3 = ops.context("vxpu::fp8_block_linear", x3, w3, sc3, None, bn3, bk3)
        self.assertEqual((dev3, key3, ctx3), ("cpu", "6x256->128", {"rows": 6}))

        # Symbolic leading dimension must not specialize and must omit "rows" from ctx.
        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            s0 = shape_env.create_unbacked_symint()
            fx = torch.empty((s0, 256), dtype=torch.bfloat16)
            fw = torch.empty((128, 256), dtype=torch.float8_e4m3fn)
            fsc = torch.empty((1, 2), dtype=torch.float32)
            s_dev, s_key, s_ctx = ops.context("vxpu::fp8_block_linear", fx, fw, fsc, None, 128, 128)
            self.assertEqual(s_dev, "cpu")
            self.assertEqual(s_key, f"{s0}x256->128")
            self.assertEqual(s_ctx, {})

        # A shape-scoped plan-table entry matches {rows}x{K}->{N} without colliding on K.
        table_json = json.dumps(
            {
                "sites": [
                    {
                        "op": "vxpu::fp8_block_linear",
                        "shapes": "1x256->128",
                        "impl": "gpu_triton",
                    }
                ]
            }
        )
        table = plan.load_table(table_json)
        plan_mod: Any = plan
        matched: Any = plan_mod.table_entry(table, "vxpu::fp8_block_linear", None, "1x256->128")
        self.assertIsNotNone(matched)
        self.assertEqual(matched["impl"], "gpu_triton")
        self.assertIsNone(plan_mod.table_entry(table, "vxpu::fp8_block_linear", None, "1x256->256"))

        # Verify ops.select uses {rows}x{K}->{N}: 1x256->128 matches the GPU-only entry (raising
        # ConfigError on CPU lowering), while 1x256->256 does not collide and selects reference.
        p = plan.Plan("cpu", triton_available=False, given={"VXPU_PLAN_TABLE": table_json})
        x1, w1, sc1, _, bn1, bk1 = fp8_block_mod.inputs("1x256->128", "cpu", seed=9)
        with self.assertRaises(plan.ConfigError):
            ops.select(
                "vxpu::fp8_block_linear", x1, w1, sc1, None, bn1, bk1, plan=p, lowering=True
            )
        x2, w2, sc2, _, bn2, bk2 = fp8_block_mod.inputs("1x256->256", "cpu", seed=10)
        chosen = ops.select(
            "vxpu::fp8_block_linear", x2, w2, sc2, None, bn2, bk2, plan=p, lowering=True
        )
        self.assertEqual(chosen.name, "reference")

        # Dynamic-shape export + CPU lowering succeeds without specializing symbolic rows.
        x_dyn, w_dyn, sc_dyn, b_dyn, bn_dyn, bk_dyn = fp8_block_mod.inputs(
            "4x256->128 bias", "cpu", seed=11
        )
        mod = _FP8BlockLinearModule(w_dyn, sc_dyn, b_dyn, bn_dyn, bk_dyn).eval()
        seq = torch.export.Dim("seq", min=1, max=64)
        gm = torch.export.export(mod, (x_dyn,), dynamic_shapes={"x": {0: seq}}).module()
        rep = lower.lower(gm, plan.Plan("cpu"))
        self.assertEqual(rep["vxpu::fp8_block_linear"]["lowered"]["reference"], 1)
        for rows in (1, 13):
            nx = torch.randn((rows, 256), dtype=torch.bfloat16)
            got = cast(torch.Tensor, gm(nx))
            want = _explicit_reference(nx, w_dyn, sc_dyn, b_dyn, bn_dyn, bk_dyn)
            self.assertEqual(got.shape, (rows, 128))
            self.assertTrue(torch.equal(got, want))

    @testutil.requires_cuda
    def test_cuda_gpu_triton_parity_and_check(self) -> None:
        """Verifies gpu_triton matches reference across decode, prefill, non-pow2, bias, and empty inputs."""
        triton_impl = next(im for im in plan.REGISTRY["vxpu::fp8_block_linear"] if im.name == "gpu_triton")
        plan_mod: Any = plan
        if triton_impl.applies is None or not triton_impl.applies(plan_mod.default_plan("cuda"), rows=1):
            self.skipTest("gpu_triton requires Triton and CUDA SM >= 8.9")

        ref_impl = plan.reference_of("vxpu::fp8_block_linear")
        assert ref_impl is not None
        ops_mod: Any = ops

        shapes_and_tols: list[tuple[str, float]] = [
            ("1x256->128", 2e-2),
            ("1x256->128 bias", 2e-2),
            ("1x256->128 float16 bias", 5e-3),
            ("1x256->128 float32 bias", 1e-4),
            ("1x195->130 bias", 2e-2),
            ("1x37->17 bn=13 bk=17 bias", 2e-2),
            ("1x5120->1536 bn=32 bk=32", 2e-2),
            ("1x5120->1664 bn=32 bk=32", 2e-2),
            ("1x5120->1664 bn=32 bk=32 bias", 2e-2),
            ("1x5120->1408 bn=32 bk=32 bias", 2e-2),
            ("1x1536->2048 bn=32 bk=32 bias", 2e-2),
            ("1x1280->2048 bn=32 bk=32 bias", 2e-2),
            ("1x384->5120 bn=32 bk=32", 2e-2),
            ("1x384->5121 bn=32 bk=32 bias", 2e-2),
            ("1x256->5120 bn=32 bk=32", 2e-2),
            ("1x256->5121 bn=32 bk=32 bias", 2e-2),
            ("1x3072->5120 bn=32 bk=32 float16", 5e-3),
            ("1x5120->1152 bn=32 bk=32", 2e-2),
            ("1x5120->576 bn=32 bk=32 bias", 2e-2),
            ("1x5120->352 bn=32 bk=32", 2e-2),
            ("1x5120->513 bn=32 bk=32 float16 bias", 5e-3),
            ("1x2560->512 bn=32 bk=32 float32 bias", 1e-4),
            ("1x576->5120 bn=32 bk=32", 2e-2),
            ("1x576->5121 bn=32 bk=32 bias", 2e-2),
            ("1x576->576 bn=32 bk=32 float32 bias", 1e-4),
            ("1x550->130 bn=32 bk=32 bias", 2e-2),
            ("1x2560->1537 bn=32 bk=32 bias", 2e-2),
            ("1x640->576 bn=128 bk=128 bias", 2e-2),
            ("1x5120->576 bn=128 bk=128", 2e-2),
            ("1x5120->1536 bn=128 bk=128 float16 bias", 5e-3),
            ("2x576->576 bn=32 bk=32 bias", 2e-2),
            ("2x256->5120 bn=32 bk=32", 2e-2),
            ("3x384->5121 bn=32 bk=32 bias", 2e-2),
            ("3x2560->1537 bn=32 bk=32 bias", 2e-2),
            ("3x640->1537 bn=128 bk=128 float16 bias", 5e-3),
            ("4x1536->576 bn=32 bk=32 float16 bias", 5e-3),
            ("4x1536->2048 bn=32 bk=32 bias", 2e-2),
            ("4x5120->1664 bn=32 bk=32", 2e-2),
            ("4x3072->5120 bn=32 bk=32 bias", 2e-2),
            ("4x4096->4096 bn=128 bk=128 bias", 2e-2),
            ("2x2x576->5120 bn=32 bk=32 bias", 2e-2),
            ("1x128->64 bn=128 bk=128 bias", 2e-2),
            ("1x128->65 bn=13 bk=128 bias", 2e-2),
            ("1x576->130 bn=128 bk=128 bias", 2e-2),
            ("1x1536->256 bn=128 bk=128 float32", 1e-4),
            ("4x512->130 bn=13 bk=32 bias", 2e-2),
            ("1x512->64 bn=32 bk=17 bias", 2e-2),
            ("5x576->128 bn=32 bk=32 bias", 2e-2),
            ("4x256->128", 2e-2),
            ("4x256->128 bias", 2e-2),
            ("8x512->256 float16 bias", 5e-3),
            ("32x512->256", 2e-2),
            ("128x512->384 bias", 2e-2),
            ("257x195->130 bias", 2e-2),
            ("3x37->17 bn=13 bk=17 float32 bias", 1e-4),
            ("2x3x256->128 bias", 2e-2),
            ("1x2048->4096", 2e-2),
        ]
        for shape, tol in shapes_and_tols:
            args = fp8_block_mod.inputs(shape, device="cuda", seed=17)
            got = cast(torch.Tensor, ops_mod.call("vxpu::fp8_block_linear", triton_impl.fn, *args))
            want = cast(torch.Tensor, ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, *args))
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, want.dtype)
            torch.testing.assert_close(got, want, rtol=tol, atol=tol)

        # Verify empty/zero-row, 1D, unaligned storage-offset, and SM 8.9 fallback paths on CUDA.
        x_base, w, sc, bias, bn, bk = fp8_block_mod.inputs("1x195->130 bias", device="cuda", seed=19)
        for x_edge in (
            torch.empty((0, 195), dtype=x_base.dtype, device="cuda"),
            torch.empty((2, 0, 195), dtype=x_base.dtype, device="cuda"),
            x_base.squeeze(0),
        ):
            for b_edge in (None, bias):
                got_edge = gpu_triton_mod.gpu_triton(x_edge, w, sc, b_edge, bn, bk)
                want_edge = cast(
                    torch.Tensor,
                    ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, x_edge, w, sc, b_edge, bn, bk),
                )
                self.assertEqual(got_edge.shape, want_edge.shape)
                self.assertEqual(got_edge.dtype, want_edge.dtype)
                if x_edge.numel() > 0:
                    torch.testing.assert_close(got_edge, want_edge, rtol=2e-2, atol=2e-2)

        x_fb, w_fb, sc_fb, b_fb, bn_fb, bk_fb = fp8_block_mod.inputs(
            "1x1536->2048 bn=32 bk=32 bias", device="cuda", seed=23
        )
        want_fb = cast(
            torch.Tensor,
            ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, x_fb, w_fb, sc_fb, b_fb, bn_fb, bk_fb),
        )
        # Non-4-aligned storage_offset on x falls back cleanly from u32 to vec16.
        x_buf = torch.empty((1, 1537), dtype=x_fb.dtype, device="cuda")
        x_buf[:, 1:].copy_(x_fb)
        got_unaligned = gpu_triton_mod.gpu_triton(x_buf[:, 1:], w_fb, sc_fb, b_fb, bn_fb, bk_fb)
        torch.testing.assert_close(got_unaligned, want_fb, rtol=2e-2, atol=2e-2)
        # Exercise the SM 8.9-9.x f16x2 PTX fallback even on SM >= 10.0 GPUs.
        cuda_mod: Any = torch.cuda
        sm_count = int(cuda_mod.get_device_properties(x_fb.device).multi_processor_count)
        with mock.patch.object(gpu_triton_mod, "_cuda_device_info", return_value=(sm_count, False)):
            got_sm89 = gpu_triton_mod.gpu_triton(x_fb, w_fb, sc_fb, b_fb, bn_fb, bk_fb)
        torch.testing.assert_close(got_sm89, want_fb, rtol=2e-2, atol=2e-2)

        for shape in ("1x2048->2048", "1x4096->4096", "64x1024->2048 bias"):
            res = run_check(
                "vxpu::fp8_block_linear",
                "gpu_triton",
                shape,
                device="cuda",
                card=torch.cuda.get_device_name(0),
                bandwidth_gbs=300.0,
                floor="nominal",
                repeat=5,
            )
            self.assertTrue(res.passed, f"gpu_triton kernel-check failed on {shape}: {res}")

    @testutil.requires_cuda
    def test_cuda_torch_compile_cudagraph_and_lower(self) -> None:
        """Verifies torch.compile(mode='reduce-overhead'), lowering, and CUDA graph capture/replay."""
        triton_impl = next(im for im in plan.REGISTRY["vxpu::fp8_block_linear"] if im.name == "gpu_triton")
        plan_mod: Any = plan
        if triton_impl.applies is None or not triton_impl.applies(plan_mod.default_plan("cuda"), rows=1):
            self.skipTest("gpu_triton requires Triton and CUDA SM >= 8.9")

        ref_impl = plan.reference_of("vxpu::fp8_block_linear")
        assert ref_impl is not None
        ops_mod: Any = ops

        for shape in (
            "1x256->128",
            "1x256->5120 bn=32 bk=32",
            "1x384->5120 bn=32 bk=32",
            "1x195->130 bias",
            "1x576->5120 bn=32 bk=32",
            "1x1536->2048 bn=32 bk=32",
            "1x5120->1664 bn=32 bk=32 bias",
            "2x1536->576 bn=32 bk=32",
            "3x576->5121 bn=32 bk=32 bias",
            "4x5120->1664 bn=32 bk=32 bias",
            "4x3072->5120 bn=32 bk=32",
            "32x256->128 bias",
        ):
            torch.compiler.reset()
            x, w, sc, bias, bn, bk = fp8_block_mod.inputs(shape, device="cuda", seed=29)
            mod = _FP8BlockLinearModule(w, sc, bias, bn, bk).eval()
            compiled = torch.compile(mod, mode="reduce-overhead")
            # Run twice to trigger CUDA graph capture and replay inside reduce-overhead.
            for seed in (29, 41):
                nx, _, _, _, _, _ = fp8_block_mod.inputs(shape, device="cuda", seed=seed)
                got = cast(torch.Tensor, compiled(nx))
                want = cast(
                    torch.Tensor,
                    ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, nx, w, sc, bias, bn, bk),
                )
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

            # Verify torch.export + vxpu lower.lower + manual CUDA graph capture/replay.
            ep = torch.export.export(mod, (x,))
            gm = ep.module()
            rep = lower.lower(gm, plan.Plan("cuda"))
            self.assertEqual(rep["vxpu::fp8_block_linear"]["lowered"]["gpu_triton"], 1)

            s_x = x.clone()
            _ = gm(s_x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = cast(torch.Tensor, gm(s_x))
            for seed in (29, 53):
                nx, _, _, _, _, _ = fp8_block_mod.inputs(shape, device="cuda", seed=seed)
                s_x.copy_(nx)
                g.replay()
                torch.cuda.synchronize()
                want = cast(
                    torch.Tensor,
                    ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, nx, w, sc, bias, bn, bk),
                )
                torch.testing.assert_close(out_g, want, rtol=2e-2, atol=2e-2)

    @testutil.requires_cuda
    def test_cuda_dynamic_shape_export_and_lower(self) -> None:
        """Verifies dynamic-shape export and gpu_triton lowering preserve symbolic M."""
        triton_impl = next(im for im in plan.REGISTRY["vxpu::fp8_block_linear"] if im.name == "gpu_triton")
        plan_mod: Any = plan
        if triton_impl.applies is None or not triton_impl.applies(plan_mod.default_plan("cuda"), rows=1):
            self.skipTest("gpu_triton requires Triton and CUDA SM >= 8.9")

        ref_impl = plan.reference_of("vxpu::fp8_block_linear")
        assert ref_impl is not None
        ops_mod: Any = ops

        # Test both 2D (seq, K) and 3D (1, seq, K) dynamic shapes lowered to gpu_triton.
        for example_shape, dyn_axis in (("4x256->128 bias", 0), ("1x4x195->130", 1)):
            x, w, sc, bias, bn, bk = fp8_block_mod.inputs(example_shape, device="cuda", seed=31)
            mod = _FP8BlockLinearModule(w, sc, bias, bn, bk).eval()
            seq = torch.export.Dim("seq", min=1, max=128)
            gm = torch.export.export(mod, (x,), dynamic_shapes={"x": {dyn_axis: seq}}).module()
            rep = lower.lower(gm, plan.Plan("cuda"))
            self.assertEqual(rep["vxpu::fp8_block_linear"]["lowered"]["gpu_triton"], 1)

            compiled_gm = torch.compile(gm)
            for rows in (1, 37):
                nx_shape = (rows, x.shape[-1]) if dyn_axis == 0 else (1, rows, x.shape[-1])
                gen = torch.Generator(device="cpu").manual_seed(100 + rows)
                nx = torch.randn(nx_shape, generator=gen, dtype=torch.float32).to(
                    device="cuda", dtype=x.dtype
                )
                want = cast(
                    torch.Tensor,
                    ops_mod.call("vxpu::fp8_block_linear", ref_impl.fn, nx, w, sc, bias, bn, bk),
                )
                got_eager = cast(torch.Tensor, gm(nx))
                self.assertEqual(got_eager.shape, want.shape)
                torch.testing.assert_close(got_eager, want, rtol=2e-2, atol=2e-2)

                got_compiled = cast(torch.Tensor, compiled_gm(nx))
                self.assertEqual(got_compiled.shape, want.shape)
                torch.testing.assert_close(got_compiled, want, rtol=2e-2, atol=2e-2)

    def test_swiglu_registration_discovery_validation_and_cpu_parity(self) -> None:
        """Verifies vxpu::fp8_block_linear_swiglu registration, kernel_tools discovery, clamping, and NaN."""
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        op = "vxpu::fp8_block_linear_swiglu"
        impls = {im.name: im for im in plan.REGISTRY[op]}
        self.assertIn("reference", impls)
        self.assertIn("gpu_triton", impls)
        self.assertTrue(impls["reference"].lowerable)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertIn("fp8_block_linear_swiglu", dir(ops))
        self.assertIs(
            worker_server.resolve_op("vxpu.fp8_block_linear_swiglu.default"),
            torch.ops.vxpu.fp8_block_linear_swiglu.default,
        )

        # Verify kernel_tools discovery, SCORE_SHAPES, and CPU kernel-check.
        self.assertIs(find_inputs(op), fp8_block_swiglu_mod.inputs)
        self.assertTrue(fp8_block_swiglu_mod.SCORE_SHAPES)
        res = run_check(op, "reference", "1x256->128 bn=32 bk=32 limit=10", device="cpu", repeat=2)
        self.assertTrue(res.passed, f"CPU reference check failed: {res}")

        # Verify meta tensor shape, context key, and symbolic-safe context extraction.
        x, w, sc, bias, bn, bk, limit = fp8_block_swiglu_mod.inputs(
            "1x256->128 bn=32 bk=32 bias limit=10", "cpu", seed=11
        )
        out_meta = cast(
            torch.Tensor,
            ops.fp8_block_linear_swiglu(
                x.to("meta"), w.to("meta"), sc.to("meta"), bias.to("meta") if bias is not None else None, bn, bk, limit
            ),
        )
        self.assertTrue(out_meta.is_meta)
        self.assertEqual(out_meta.shape, (1, 64))
        self.assertEqual(out_meta.dtype, x.dtype)

        dev, key, ctx = ops.context(op, x, w, sc, bias, bn, bk, limit)
        self.assertEqual((dev, key, ctx), ("cpu", "1x256->128 limit=10", {"swiglu_limit": 10.0, "rows": 1}))

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):
            s0 = shape_env.create_unbacked_symint()
            fx = torch.empty((s0, 256), dtype=torch.bfloat16)
            fw = torch.empty((128, 256), dtype=torch.float8_e4m3fn)
            fsc = torch.empty((4, 8), dtype=torch.float32)
            s_dev, _, s_ctx = ops.context(op, fx, fw, fsc, None, 32, 32, 10.0)
            self.assertEqual(s_dev, "cpu")
            self.assertNotIn("rows", s_ctx)
            self.assertEqual(s_ctx["swiglu_limit"], 10.0)

        # Validation rejects odd weight N and negative/non-finite swiglu_limit.
        with self.assertRaises(ValueError):
            fp8_block_swiglu_mod.inputs("1x128->65 limit=10", "cpu")
        with self.assertRaises(ValueError):
            ops.fp8_block_linear_swiglu(x, w, sc, bias, bn, bk, -1.0)
        with self.assertRaises(ValueError):
            ops.fp8_block_linear_swiglu(x, w, sc, bias, bn, bk, float("nan"))
        with self.assertRaises(ValueError):
            ops.fp8_block_linear_swiglu(x, w, sc, bias, bn, bk, float("inf"))

        # Verify clamped, unclamped, asymmetric clamp, bias, non-divisible block_n, and 3D parity.
        for spec in (
            "1x256->128 bn=32 bk=32 limit=10",
            "1x256->128 bn=32 bk=32",
            "1x256->192 bn=128 bk=128 bias limit=7",
            "2x3x195->130 float16 limit=10",
        ):
            sx, sw, ssc, sbias, sbn, sbk, slimit = fp8_block_swiglu_mod.inputs(spec, "cpu", seed=17)
            got = cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_linear_swiglu.default(sx, sw, ssc, sbias, sbn, sbk, slimit),
            )
            linear_f32 = _explicit_reference(sx.float(), sw, ssc, sbias, sbn, sbk)
            want = fp8_block_mod.apply_swiglu_f32(linear_f32, slimit).to(sx.dtype)
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, want.dtype)
            torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

        empty_out = cast(
            torch.Tensor,
            torch.ops.vxpu.fp8_block_linear_swiglu.default(x[:0], w, sc, bias, bn, bk, limit),
        )
        self.assertEqual(empty_out.shape, (0, 64))
        self.assertEqual(empty_out.dtype, x.dtype)

        # Verify asymmetric clamping (negative gate unclamped, positive gate <= limit, |up| <= limit)
        # and NaN propagation under clamped SwiGLU.
        x_a = torch.ones((1, 32), dtype=torch.float32)
        w_a = torch.ones((4, 32), dtype=torch.float8_e4m3fn)
        sc_a = torch.ones((1, 1), dtype=torch.float32)
        bias_a = torch.tensor([-50.0, 50.0, -50.0, 50.0], dtype=torch.float32)
        # Linear outputs: gate=[-18, 82], up=[-18, 82]; limit=10 -> gate=[-18, 10], up=[-10, 10].
        got_a = cast(
            torch.Tensor, ops.fp8_block_linear_swiglu(x_a, w_a, sc_a, bias_a, 32, 32, 10.0)
        )
        want_a = fp8_block_mod.apply_swiglu_f32(
            torch.tensor([[-18.0, 82.0, -18.0, 82.0]], dtype=torch.float32), 10.0
        )
        torch.testing.assert_close(got_a, want_a, rtol=1e-5, atol=1e-5)

        sc_nan = torch.tensor([[float("nan")], [1.0]], dtype=torch.float32)
        got_nan = cast(
            torch.Tensor, ops.fp8_block_linear_swiglu(x_a, w_a, sc_nan, None, 2, 32, 10.0)
        )
        self.assertTrue(torch.isnan(got_nan).all())

    @testutil.requires_cuda
    def test_cuda_swiglu_parity_nan_compile_and_cudagraph(self) -> None:
        """Verifies CUDA gpu_triton SwiGLU parity, NaN propagation, reduce-overhead compile, and CUDA Graph."""
        op = "vxpu::fp8_block_linear_swiglu"
        triton_impl = next(im for im in plan.REGISTRY[op] if im.name == "gpu_triton")
        plan_mod: Any = plan
        if triton_impl.applies is None or not triton_impl.applies(plan_mod.default_plan("cuda"), rows=1):
            self.skipTest("gpu_triton requires Triton and CUDA SM >= 8.9")

        ref_impl = plan.reference_of(op)
        assert ref_impl is not None
        ops_mod: Any = ops

        # Cover u32 multi-tile (TP=4 shared expert 1x5120->576), block_n boundary crossing
        # (N=576 not divisible by bn=128), u32 single-tile BN=1 & BN=2, unclamped, bias,
        # vec16 (fp16/fp32), odd-K/M>1 fallbacks, 3D input, and zero rows.
        for spec in (
            "1x5120->1152 bn=32 bk=32 limit=10",
            "1x5120->1152 bn=128 bk=128 limit=10",
            "1x5120->1152 bn=32 bk=32 bias limit=10",
            "1x5120->1152 bn=32 bk=32",
            "1x256->2048 bn=32 bk=32 limit=10",
            "1x512->1152 bn=32 bk=32 bias limit=10",
            "1x1024->512 bn=32 bk=32",
            "1x256->128 float16 limit=10",
            "1x5120->1152 bn=32 bk=32 float32 limit=10",
            "1x1x256->128 bn=32 bk=32 limit=10",
            "1x195->130 bias limit=10",
            "2x512->256 bn=32 bk=32 limit=10",
            "2x5120->1152 bn=32 bk=32 bias limit=10",
            "3x576->1152 bn=32 bk=32 limit=10",
            "3x2560->1154 bn=32 bk=32 bias limit=10",
            "4x5120->1152 bn=32 bk=32 limit=10",
            "4x5120->1152 bn=128 bk=128 bias limit=10",
            "4x5120->1152 bn=32 bk=32",
            "4x384->2048 bn=32 bk=32 limit=10",
            "4x256->2048 bn=32 bk=32 bias limit=10",
            "2x2x576->1152 bn=32 bk=32 limit=10",
            "4x195->130 bias limit=10",
            "16x256->128 bias limit=10",
        ):
            x, w, sc, bias, bn, bk, limit = fp8_block_swiglu_mod.inputs(spec, device="cuda", seed=37)
            got = cast(
                torch.Tensor,
                ops_mod.call(op, triton_impl.fn, x, w, sc, bias, bn, bk, limit),
            )
            want = cast(
                torch.Tensor,
                ops_mod.call(op, ref_impl.fn, x, w, sc, bias, bn, bk, limit),
            )
            self.assertEqual(got.shape, want.shape, f"shape mismatch on {spec}")
            self.assertEqual(got.dtype, want.dtype, f"dtype mismatch on {spec}")
            tol = 1e-3 if x.dtype == torch.float32 else 2e-2
            torch.testing.assert_close(got, want, rtol=tol, atol=tol, msg=f"mismatch on {spec}")

        # Verify M in 2..4 BF16 takes the fused u32 path without falling back to apply_swiglu_f32.
        for m_rows in (2, 3, 4):
            xm, wm, scm, bm, bnm, bkm, limm = fp8_block_swiglu_mod.inputs(
                f"{m_rows}x5120->1152 bn=32 bk=32 bias limit=10", device="cuda", seed=39
            )
            with mock.patch.object(
                gpu_triton_mod, "apply_swiglu_f32", side_effect=AssertionError("expected fused u32")
            ):
                got_m = cast(
                    torch.Tensor,
                    ops_mod.call(op, triton_impl.fn, xm, wm, scm, bm, bnm, bkm, limm),
                )
            want_m = cast(
                torch.Tensor,
                ops_mod.call(op, ref_impl.fn, xm, wm, scm, bm, bnm, bkm, limm),
            )
            torch.testing.assert_close(got_m, want_m, rtol=2e-2, atol=2e-2)

        x0, w0, sc0, b0, bn0, bk0, lim0 = fp8_block_swiglu_mod.inputs(
            "1x256->128 bn=32 bk=32 limit=10", device="cuda", seed=38
        )
        got0 = cast(
            torch.Tensor, ops_mod.call(op, triton_impl.fn, x0[:0], w0, sc0, b0, bn0, bk0, lim0)
        )
        self.assertEqual(got0.shape, (0, 64))
        self.assertEqual(got0.dtype, x0.dtype)

        # Verify asymmetric clamping (large negative/positive inputs) and NaN propagation on CUDA
        # through both u32 (bfloat16) and vec16 (float32) fused kernels.
        for dt in (torch.bfloat16, torch.float32):
            x_c = torch.ones((1, 64), dtype=dt, device="cuda")
            w_c = torch.ones((4, 64), dtype=torch.float8_e4m3fn, device="cuda")
            sc_c = torch.ones((2, 2), dtype=torch.float32, device="cuda")
            bias_c = torch.tensor([-100.0, 100.0, -100.0, 100.0], dtype=dt, device="cuda")
            got_c = cast(
                torch.Tensor, ops_mod.call(op, triton_impl.fn, x_c, w_c, sc_c, bias_c, 2, 32, 10.0)
            )
            want_c = cast(
                torch.Tensor, ops_mod.call(op, ref_impl.fn, x_c, w_c, sc_c, bias_c, 2, 32, 10.0)
            )
            tol = 1e-3 if dt == torch.float32 else 2e-2
            torch.testing.assert_close(got_c, want_c, rtol=tol, atol=tol)

            # NaN in gate scale propagates; NaN in up scale propagates.
            sc_g_nan = torch.tensor([[float("nan"), 1.0], [1.0, 1.0]], dtype=torch.float32, device="cuda")
            got_g_nan = cast(
                torch.Tensor, ops_mod.call(op, triton_impl.fn, x_c, w_c, sc_g_nan, None, 2, 32, 10.0)
            )
            self.assertTrue(torch.isnan(got_g_nan).all(), f"gate NaN dropped for {dt}")

            sc_u_nan = torch.tensor([[1.0, 1.0], [float("nan"), 1.0]], dtype=torch.float32, device="cuda")
            got_u_nan = cast(
                torch.Tensor, ops_mod.call(op, triton_impl.fn, x_c, w_c, sc_u_nan, None, 2, 32, 10.0)
            )
            self.assertTrue(torch.isnan(got_u_nan).all(), f"up NaN dropped for {dt}")

        # Verify kernel-check on the DeepSeek-V4.1-Flash TP=4 shared-expert SCORE_SHAPES.
        for shape in fp8_block_swiglu_mod.SCORE_SHAPES:
            res = run_check(
                op,
                "gpu_triton",
                shape,
                device="cuda",
                card=torch.cuda.get_device_name(0),
                bandwidth_gbs=300.0,
                floor="nominal",
                repeat=5,
            )
            self.assertTrue(res.passed, f"gpu_triton kernel-check failed on {shape}: {res}")

        # Verify torch.compile(mode='reduce-overhead'), vxpu.lower, and manual CUDA Graph capture/replay.
        for spec in (
            "1x5120->1152 bn=32 bk=32 limit=10",
            "1x5120->1152 bn=32 bk=32",
            "1x256->128 bn=32 bk=32 bias limit=10",
            "3x576->1152 bn=32 bk=32 bias limit=10",
            "4x256->128 bn=32 bk=32 limit=10",
            "4x5120->1152 bn=32 bk=32 limit=10",
        ):
            torch.compiler.reset()
            x, w, sc, bias, bn, bk, limit = fp8_block_swiglu_mod.inputs(spec, device="cuda", seed=43)
            mod = _FP8BlockLinearSwiGLUModule(w, sc, bias, bn, bk, limit).eval()
            compiled = torch.compile(mod, mode="reduce-overhead")
            for seed in (43, 59):
                nx, _, _, _, _, _, _ = fp8_block_swiglu_mod.inputs(spec, device="cuda", seed=seed)
                got = cast(torch.Tensor, compiled(nx))
                want = cast(
                    torch.Tensor,
                    ops_mod.call(op, ref_impl.fn, nx, w, sc, bias, bn, bk, limit),
                )
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

            gm = torch.export.export(mod, (x,)).module()
            rep = lower.lower(gm, plan.Plan("cuda"))
            self.assertEqual(rep[op]["lowered"]["gpu_triton"], 1)
            self.assertIn("vxpu_triton.fp8_block_linear_swiglu", gm.code)

            s_x = x.clone()
            _ = gm(s_x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = cast(torch.Tensor, gm(s_x))
            for seed in (43, 67):
                nx, _, _, _, _, _, _ = fp8_block_swiglu_mod.inputs(spec, device="cuda", seed=seed)
                s_x.copy_(nx)
                g.replay()
                torch.cuda.synchronize()
                want = cast(
                    torch.Tensor,
                    ops_mod.call(op, ref_impl.fn, nx, w, sc, bias, bn, bk, limit),
                )
                torch.testing.assert_close(out_g, want, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
