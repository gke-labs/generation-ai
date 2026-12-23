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

"""Numerical, lowering, torch.compile, and CUDA graph tests for vxpu::fp8_block_grouped_mm."""

from typing import Any, cast
import unittest
from unittest import mock

import torch

from . import lower, ops, plan
from .kernels import fp8_block_grouped_mm as grouped_mod
from .kernels.fp8_block_grouped_mm import gpu_triton as grouped_triton
from .testutil import requires_cuda_triton


def _naive_grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    offs: torch.Tensor,
    block_n: int,
    block_k: int,
    transpose_b: bool,
) -> torch.Tensor:
    """Computes element-wise block-scaled FP8 grouped matmul in float32 as ground truth."""
    m = x.shape[0]
    n = weight.shape[1] if transpose_b else weight.shape[2]
    out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    offs_list = [int(v.item()) for v in offs.to(device="cpu", dtype=torch.int64)]
    prev = 0
    for e, end in enumerate(offs_list):
        if end > prev:
            w_f = weight[e].to(torch.float32)
            s_f = weight_scale_inv[e].to(torch.float32)
            b0, b1 = (block_n, block_k) if transpose_b else (block_k, block_n)
            d0, d1 = w_f.shape
            s_exp = s_f.repeat_interleave(b0, dim=0)[:d0, :].repeat_interleave(b1, dim=1)[:, :d1]
            w_deq = w_f * s_exp
            rhs = w_deq.T if transpose_b else w_deq
            out[prev:end] = x[prev:end].to(torch.float32) @ rhs
        prev = end
    return out.to(x.dtype)


def _make_inputs(
    m: int,
    k: int,
    n: int,
    offs_list: list[int],
    block_n: int,
    block_k: int,
    transpose_b: bool,
    dtype: torch.dtype,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Creates deterministic test tensors with explicit cumulative offsets."""
    e = len(offs_list)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, k), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    w_shape = (e, n, k) if transpose_b else (e, k, n)
    s_shape = (
        (e, (n + block_n - 1) // block_n, (k + block_k - 1) // block_k)
        if transpose_b
        else (e, (k + block_k - 1) // block_k, (n + block_n - 1) // block_n)
    )
    weight = (torch.randn(w_shape, generator=gen, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn).to(device)
    scale_inv = torch.empty(s_shape, dtype=torch.float32).uniform_(0.02, 0.25, generator=gen).to(device)
    offs = torch.tensor(offs_list, dtype=torch.int32, device=device)
    return x, weight, scale_inv, offs


class _FP8BlockGroupedMMModule(torch.nn.Module):
    """Minimal module exercising vxpu::fp8_block_grouped_mm for export and lowering checks."""

    def __init__(self, block_n: int, block_k: int, transpose_b: bool) -> None:
        super().__init__()
        self.block_n = block_n
        self.block_k = block_k
        self.transpose_b = transpose_b

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        return cast(
            torch.Tensor,
            ops.fp8_block_grouped_mm(
                x, weight, weight_scale_inv, offs, self.block_n, self.block_k, self.transpose_b
            ),
        )


class FP8BlockGroupedMMTest(unittest.TestCase):
    """Verifies reference, validation, SM guard, and CUDA Triton paths for vxpu::fp8_block_grouped_mm."""

    def test_reference_cpu_transpose_modes_and_dtypes(self) -> None:
        """Verifies eager and traced CPU reference across dtypes, transpose_b, and unaligned shapes."""
        ref = plan.reference_of("vxpu::fp8_block_grouped_mm")
        assert ref is not None
        ops_ns: Any = getattr(torch.ops, "vxpu")

        cases = [
            (19, 75, 100, [0, 5, 5, 13, 13, 19], 64, 32, True, torch.bfloat16, 1),
            (19, 75, 100, [0, 5, 5, 13, 13, 19], 32, 64, False, torch.bfloat16, 2),
            (11, 48, 37, [3, 3, 11, 11], 16, 16, True, torch.float16, 3),
            (11, 48, 37, [3, 3, 11, 11], 16, 16, False, torch.float16, 4),
            (14, 53, 41, [0, 0, 7, 10], 37, 29, True, torch.float32, 5),
            (14, 53, 41, [0, 0, 7, 10], 29, 37, False, torch.float32, 6),
            (6, 32, 32, [0, 0, 0, 0], 16, 16, True, torch.bfloat16, 7),
        ]
        for m, k, n, offs_list, bn, bk, tb, dtype, seed in cases:
            with self.subTest(m=m, k=k, n=n, tb=tb, dtype=dtype, offs=offs_list):
                x, w, s, offs = _make_inputs(m, k, n, offs_list, bn, bk, tb, dtype, "cpu", seed=seed)
                want = _naive_grouped_mm(x, w, s, offs, bn, bk, tb)
                got_op = cast(torch.Tensor, ops_ns.fp8_block_grouped_mm.default(x, w, s, offs, bn, bk, tb))
                got_traced = cast(torch.Tensor, ref.fn(x, w, s, offs, bn, bk, tb, tk=object()))
                self.assertEqual(got_op.shape, (m, n))
                self.assertEqual(got_op.dtype, dtype)
                tol = 1e-2 if dtype != torch.float32 else 1e-5
                torch.testing.assert_close(got_op, want, rtol=tol, atol=tol)
                torch.testing.assert_close(got_traced, want, rtol=tol, atol=tol)

    def test_empty_m_zero_cpu(self) -> None:
        """Verifies M=0 returns an empty (0, N) tensor matching x dtype."""
        for tb in (True, False):
            x, w, s, offs = _make_inputs(0, 64, 48, [0, 0, 0, 0], 32, 32, tb, torch.bfloat16, "cpu")
            got = cast(torch.Tensor, ops.fp8_block_grouped_mm(x, w, s, offs, 32, 32, tb))
            self.assertEqual(tuple(got.shape), (0, 48))
            self.assertEqual(got.dtype, torch.bfloat16)

    def test_inputs_builder_and_validation(self) -> None:
        """Verifies synthetic input builder, active_bytes clamping, and invalid argument rejection."""
        args = grouped_mod.inputs("32x64->48 e=6 bn=32 bk=32 transpose_b=false float16", "cpu", seed=11)
        out = cast(torch.Tensor, ops.fp8_block_grouped_mm(*args))
        self.assertEqual(tuple(out.shape), (32, 48))
        self.assertGreater(grouped_mod.active_bytes(args, out), 0)

        for bad_shapes in (
            "32x64->48 e=4 bn=0 bk=32",
            "32x64->48 e=4 bn=32 bk=0",
            "32x64->48 e=4 bn=-32 bk=32",
            "32x64->48 e=4 bn=32 bk=-16",
        ):
            with self.assertRaises(ValueError):
                grouped_mod.inputs(bad_shapes, "cpu")

        x, w, s, offs, bn, bk, tb = args
        offs_clamped = torch.tensor([0, 32, 32, 32, 32, 32], dtype=torch.int32)
        offs_exceeding = torch.tensor([0, 40, 50, 60, 70, 80], dtype=torch.int32)
        self.assertEqual(
            grouped_mod.active_bytes((x, w, s, offs_exceeding, bn, bk, tb), out),
            grouped_mod.active_bytes((x, w, s, offs_clamped, bn, bk, tb), out),
        )

        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x.to(torch.float64), w, s, offs, bn, bk, tb)
        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x, w.to(torch.bfloat16), s, offs, bn, bk, tb)
        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x, w, s.to(torch.bfloat16), offs, bn, bk, tb)
        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x, w, s, offs.to(torch.int64), bn, bk, tb)
        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x, w, s, offs, 0, bk, tb)
        with self.assertRaises(ValueError):
            ops.fp8_block_grouped_mm(x, w, s[:, :1, :], offs, bn, bk, tb)

    def test_dynamic_m_lowering_preserves_symbolic_m_and_per_expert_weights(self) -> None:
        """Verifies dynamic-M export/lowering avoids specializing M and never materializes [M, N, K] weights."""
        x, w, s, offs = _make_inputs(10, 32, 24, [0, 4, 4, 10], 16, 16, True, torch.bfloat16, "cpu", seed=21)
        mod = _FP8BlockGroupedMMModule(16, 16, True)
        m_dim = torch.export.Dim("m", min=2, max=64)
        ep = torch.export.export(mod, (x, w, s, offs), dynamic_shapes=({0: m_dim}, None, None, None))
        gm = ep.module()

        rep = lower.lower(gm, plan.Plan("cpu"), write_record=False)
        self.assertEqual(rep["vxpu::fp8_block_grouped_mm"]["lowered"]["reference"], 1)

        # Lowered reference must dequantize one 2D expert matrix at a time, never a 3D [M, N, K] tensor.
        for node in gm.graph.nodes:
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor) and val.ndim >= 3:
                self.assertTrue(all(type(d) is int for d in val.shape), f"unexpected M-sized 3D tensor: {val.shape}")

        # Run the lowered dynamic-M graph at a different row count to verify M was not specialized.
        x2, _, _, offs2 = _make_inputs(17, 32, 24, [3, 3, 11, 17], 16, 16, True, torch.bfloat16, "cpu", seed=22)
        got = cast(torch.Tensor, gm(x2, w, s, offs2))
        want = _naive_grouped_mm(x2, w, s, offs2, 16, 16, True)
        torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

    def test_applies_guards_sm89_capability(self) -> None:
        """Verifies gpu_triton applies requires SM >= 8.9 FP8 capability."""

        class _FakePlan:
            def __init__(self, cap: str) -> None:
                self.hardware = {"gpu_capability": cap}

            def __getitem__(self, key: str) -> Any:
                return key == "triton"

        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp8_block_grouped_mm"] if i.name == "gpu_triton")
        assert triton_impl.applies is not None
        with (
            mock.patch.object(grouped_triton, "_base_applies", return_value=True),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            self.assertFalse(triton_impl.applies(_FakePlan("8.0")))
            self.assertFalse(triton_impl.applies(_FakePlan("8.6")))
            self.assertTrue(triton_impl.applies(_FakePlan("8.9")))
            self.assertTrue(triton_impl.applies(_FakePlan("9.0")))

    @requires_cuda_triton
    def test_gpu_triton_matches_reference(self) -> None:
        """Verifies Triton parity with reference across transpose modes, dtypes, sparse groups, and shapes."""
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires SM >= 8.9 for FP8")

        ref = plan.reference_of("vxpu::fp8_block_grouped_mm")
        assert ref is not None
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp8_block_grouped_mm"] if i.name == "gpu_triton")

        cases = [
            (64, 128, 128, [0, 17, 17, 33, 64, 64], 128, 128, True, torch.bfloat16, 10),
            (64, 128, 128, [0, 17, 17, 33, 64, 64], 128, 128, False, torch.bfloat16, 11),
            (95, 256, 192, [1, 1, 20, 20, 20, 77, 95, 95], 64, 64, True, torch.float16, 12),
            (95, 256, 192, [1, 1, 20, 20, 20, 77, 95, 95], 64, 64, False, torch.float16, 13),
            (43, 137, 109, [0, 0, 11, 29, 43], 64, 32, True, torch.float32, 14),
            (43, 137, 109, [0, 0, 11, 29, 43], 32, 64, False, torch.float32, 15),
            # Unaligned non-power-of-two scale block sizes + trailing rows past offs[-1].
            (35, 91, 77, [0, 13, 13, 27], 37, 53, True, torch.bfloat16, 16),
            (35, 91, 77, [0, 13, 13, 27], 53, 37, False, torch.bfloat16, 17),
            # All experts empty.
            (16, 64, 64, [0, 0, 0, 0], 64, 64, True, torch.bfloat16, 18),
            # Larger MoE shape with many experts and sparse groups.
            (512, 2048, 512, [min(512, i * 16) if i % 4 == 0 else min(512, (i - (i % 4)) * 16) for i in range(1, 129)], 128, 128, True, torch.bfloat16, 19),
            (512, 512, 2048, [min(512, i * 16) if i % 4 == 0 else min(512, (i - (i % 4)) * 16) for i in range(1, 129)], 128, 128, False, torch.bfloat16, 20),
        ]
        for m, k, n, offs_list, bn, bk, tb, dtype, seed in cases:
            with self.subTest(m=m, k=k, n=n, bn=bn, bk=bk, tb=tb, dtype=dtype):
                x, w, s, offs = _make_inputs(m, k, n, offs_list, bn, bk, tb, dtype, "cuda", seed=seed)
                got = cast(torch.Tensor, triton_impl.fn(x, w, s, offs, bn, bk, tb))
                want = cast(torch.Tensor, ref.fn(x, w, s, offs, bn, bk, tb))
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.dtype, want.dtype)
                if dtype == torch.float32:
                    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
                elif dtype == torch.float16:
                    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
                else:
                    torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)

    @requires_cuda_triton
    def test_gpu_triton_m_zero(self) -> None:
        """Verifies M=0 on CUDA returns an empty (0, N) tensor without launching a kernel."""
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires SM >= 8.9 for FP8")

        for tb in (True, False):
            x, w, s, offs = _make_inputs(0, 128, 64, [0, 0, 0, 0], 64, 64, tb, torch.bfloat16, "cuda")
            got = cast(torch.Tensor, ops.fp8_block_grouped_mm(x, w, s, offs, 64, 64, tb))
            self.assertEqual(tuple(got.shape), (0, 64))
            self.assertEqual(got.dtype, torch.bfloat16)

    @requires_cuda_triton
    def test_gpu_triton_torch_compile_and_cuda_graph(self) -> None:
        """Verifies torch.compile, lowering to vxpu_triton, and CUDA graph replay with dynamic offs."""
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires SM >= 8.9 for FP8")

        ref = plan.reference_of("vxpu::fp8_block_grouped_mm")
        assert ref is not None
        p = plan.Plan("cuda")

        for tb in (True, False):
            with self.subTest(transpose_b=tb):
                x, w, s, offs = _make_inputs(
                    48, 128, 96, [0, 12, 12, 31, 48, 48], 64, 64, tb, torch.bfloat16, "cuda", seed=30 + int(tb)
                )
                mod = _FP8BlockGroupedMMModule(64, 64, tb).cuda()

                # Direct torch.compile over the custom op.
                compiled = torch.compile(mod)
                got_compiled = cast(torch.Tensor, compiled(x, w, s, offs))
                want = cast(torch.Tensor, ref.fn(x, w, s, offs, 64, 64, tb))
                torch.testing.assert_close(got_compiled, want, rtol=3e-2, atol=3e-2)

                # Export, lower to vxpu_triton, and capture/replay in a CUDA graph with mutated offs.
                ep = torch.export.export(mod, (x, w, s, offs))
                gm = ep.module()
                rep = lower.lower(gm, p, write_record=False)
                self.assertEqual(rep["vxpu::fp8_block_grouped_mm"]["lowered"]["gpu_triton"], 1)

                # Warmup before capture.
                _ = gm(x, w, s, offs)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_buf = cast(torch.Tensor, gm(x, w, s, offs))

                # Replay with different activations and different empty/non-empty group offsets.
                x2, _, _, offs2 = _make_inputs(
                    48, 128, 96, [7, 7, 22, 22, 40, 48], 64, 64, tb, torch.bfloat16, "cuda", seed=99
                )
                x.copy_(x2)
                offs.copy_(offs2)
                graph.replay()
                torch.cuda.synchronize()

                want2 = cast(torch.Tensor, ref.fn(x, w, s, offs, 64, 64, tb))
                torch.testing.assert_close(out_buf, want2, rtol=3e-2, atol=3e-2)


if __name__ == "__main__":
    unittest.main()
