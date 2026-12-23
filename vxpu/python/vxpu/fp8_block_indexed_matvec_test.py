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

"""Unit tests for vxpu::fp8_block_indexed_matvec (reference and Triton CUDA)."""

import unittest
from typing import Any, cast
from unittest import mock

import torch

from . import lower, ops, plan, testutil, worker_server
from .kernels import fp8_block_indexed_matvec as op_mod
from .kernels.fp8_block_indexed_matvec import gpu_triton as gpu_mod


def _naive_matvec(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    indices: torch.Tensor,
    block_n: int,
    block_k: int,
) -> torch.Tensor:
    """Computes per-row float32 reference output with explicit block index lookup."""
    M, K = x.shape
    E, N, _ = weight.shape
    out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    n_idx = torch.arange(N, device=x.device) // block_n
    k_idx = torch.arange(K, device=x.device) // block_k
    for m in range(M):
        e = max(0, min(int(indices[m].item()), E - 1))
        w = weight[e].to(torch.float32) * weight_scale_inv[e][n_idx[:, None], k_idx[None, :]]
        out[m] = w @ x[m].to(torch.float32)
    return out.to(x.dtype)


class _MatvecModule(torch.nn.Module):
    """Minimal module calling vxpu::fp8_block_indexed_matvec for export and lowering checks."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, block_n: int, block_k: int) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.block_n = block_n
        self.block_k = block_k

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            ops.fp8_block_indexed_matvec(x, self.weight, self.scale, indices, self.block_n, self.block_k),
        )


class FP8BlockIndexedMatvecTest(unittest.TestCase):
    """Verifies contract, reference, Triton numerics, and compile/CUDA graph safety."""

    def test_registration_worker_resolve_and_applies_guard(self) -> None:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::fp8_block_indexed_matvec"]}
        self.assertIn("gpu_triton", impls)
        self.assertIn("reference", impls)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertTrue(impls["reference"].lowerable)

        resolved = worker_server.resolve_op("vxpu.fp8_block_indexed_matvec.default")
        self.assertIs(resolved, torch.ops.vxpu.fp8_block_indexed_matvec.default)

        applies = impls["gpu_triton"].applies
        assert applies is not None

        fake_plan: dict[str, Any] = {"triton": True}
        with (
            mock.patch.object(gpu_mod, "_base_applies", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        ):
            self.assertFalse(applies(fake_plan))
        with (
            mock.patch.object(gpu_mod, "_base_applies", return_value=True),
            mock.patch("torch.cuda.get_device_capability", return_value=(8, 9)),
        ):
            self.assertTrue(applies(fake_plan))
        with mock.patch.object(gpu_mod, "_base_applies", return_value=False):
            self.assertFalse(applies(fake_plan))

    def test_reference_cpu_shapes_duplicates_zero_and_non_multiple_blocks(self) -> None:
        cases = (
            ("8x256->128 e=16 bn=128 bk=128 bfloat16", 2e-2, 2e-2),
            ("6x256->128 e=12 bn=128 bk=128 float16", 2e-3, 2e-3),
            ("4x200->150 e=8 bn=128 bk=128 float32", 1e-5, 1e-5),
            ("5x173->97 e=6 bn=64 bk=48 bfloat16", 2e-2, 2e-2),
            ("0x128->64 e=4 bn=64 bk=64 bfloat16", 0.0, 0.0),
        )
        for idx, (shape, rtol, atol) in enumerate(cases):
            x, weight, scale, indices, bn, bk = op_mod.inputs(shape, device="cpu", seed=idx + 1)
            if x.shape[0] >= 4:
                # Exercise duplicate expert indices and int32 index dtype.
                indices = torch.tensor([2, 2, 0, 2] + [1] * (x.shape[0] - 4), dtype=torch.int32)
            got = cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_indexed_matvec.default(x, weight, scale, indices, bn, bk),
            )
            want = _naive_matvec(x, weight, scale, indices, bn, bk)
            self.assertEqual(got.shape, (x.shape[0], weight.shape[1]))
            self.assertEqual(got.dtype, x.dtype)
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)

        # Out-of-range indices clamp safely to [0, E - 1].
        x, weight, scale, _, bn, bk = op_mod.inputs("4x64->32 e=5 bn=32 bk=32 float32", device="cpu", seed=99)
        oob = torch.tensor([-7, 0, 5, 42], dtype=torch.int64)
        got_oob = cast(torch.Tensor, ops.fp8_block_indexed_matvec(x, weight, scale, oob, bn, bk))
        want_oob = _naive_matvec(x, weight, scale, oob, bn, bk)
        torch.testing.assert_close(got_oob, want_oob, rtol=1e-5, atol=1e-5)

    def test_validation_rejects_bad_inputs(self) -> None:
        x, w, s, idx, bn, bk = op_mod.inputs("4x64->32 e=4 bn=32 bk=32 bfloat16", device="cpu", seed=3)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x.unsqueeze(0), w, s, idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x.to(torch.int32), w, s, idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w.to(torch.bfloat16), s, idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s.to(torch.bfloat16), idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s, idx.to(torch.float32), bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s, idx[:-1], bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x[:, :-1], w, s, idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s[:, :-1, :], idx, bn, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s, idx, 0, bk)
        with self.assertRaises(ValueError):
            op_mod.validate_fp8_block_indexed_matvec_args(x, w, s, idx, bn, -1)

    def test_meta_fake_tensor_export_and_active_bytes(self) -> None:
        x, w, s, idx, bn, bk = op_mod.inputs("4x128->64 e=8 bn=64 bk=64 bfloat16", device="cpu", seed=5)
        out_meta = cast(
            torch.Tensor,
            ops.fp8_block_indexed_matvec(
                x.to("meta"), w.to("meta"), s.to("meta"), idx.to("meta"), bn, bk
            ),
        )
        self.assertTrue(out_meta.is_meta)
        self.assertEqual(out_meta.shape, (4, 64))
        self.assertEqual(out_meta.dtype, torch.bfloat16)

        mod = _MatvecModule(w, s, bn, bk)
        ep = torch.export.export(mod, (x, idx))
        got = cast(torch.Tensor, ep.module()(x, idx))
        want = cast(torch.Tensor, ops.fp8_block_indexed_matvec(x, w, s, idx, bn, bk))
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        dup_idx = torch.tensor([1, 1, 3, 1], dtype=torch.int64)
        ab = op_mod.active_bytes((x, w, s, dup_idx, bn, bk), want)
        per_expert = 64 * 128 * 1 + 1 * 2 * 4
        expected = x.numel() * 2 + dup_idx.numel() * 8 + want.numel() * 2 + 2 * per_expert
        self.assertEqual(ab, expected)

    @testutil.requires_cuda_triton
    def test_gpu_triton_matches_reference(self) -> None:
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires SM >= 8.9 for native FP8")

        ref = plan.reference_of("vxpu::fp8_block_indexed_matvec")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp8_block_indexed_matvec"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            ("8x2048->768 e=64 bn=128 bk=128 bfloat16", 2e-2, 2e-2),
            ("16x1024->512 e=32 bn=128 bk=128 float16", 2e-2, 2e-2),
            ("4x512->256 e=16 bn=128 bk=128 float32", 1e-4, 1e-4),
            ("1x256->128 e=8 bn=64 bk=64 bfloat16", 2e-2, 2e-2),
            ("6x200->150 e=8 bn=128 bk=128 bfloat16", 2e-2, 2e-2),
            ("5x200->150 e=8 bn=100 bk=128 float32", 1e-4, 1e-4),
            ("5x200->150 e=8 bn=128 bk=100 float32", 1e-4, 1e-4),
            ("7x173->97 e=6 bn=37 bk=53 float32", 1e-4, 1e-4),
            ("0x256->128 e=8 bn=128 bk=128 bfloat16", 0.0, 0.0),
        )
        for seed, (shape, rtol, atol) in enumerate(cases):
            x, w, s, idx, bn, bk = op_mod.inputs(shape, device="cuda", seed=seed + 10)
            if x.shape[0] >= 4:
                # Duplicate expert indices and int32 dtype.
                idx = torch.tensor(
                    [1, 1, 0, 1] + [int(i % w.shape[0]) for i in range(x.shape[0] - 4)],
                    dtype=torch.int32,
                    device="cuda",
                )
            want = cast(torch.Tensor, ref.fn(x, w, s, idx, bn, bk))
            got = cast(torch.Tensor, triton_impl.fn(x, w, s, idx, bn, bk))
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, want.dtype)
            torch.testing.assert_close(got, want, rtol=rtol, atol=atol)

            # Verify default dispatch on CUDA SM >= 8.9 selects gpu_triton.
            dispatched = cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_indexed_matvec.default(x, w, s, idx, bn, bk),
            )
            torch.testing.assert_close(dispatched, got, rtol=0.0, atol=0.0)

        # Out-of-range indices clamp safely in-kernel without CUDA faults.
        x, w, s, _, bn, bk = op_mod.inputs("4x256->128 e=8 bn=128 bk=128 float32", device="cuda", seed=77)
        oob = torch.tensor([-10, 0, 8, 999], dtype=torch.int64, device="cuda")
        want_oob = cast(torch.Tensor, ref.fn(x, w, s, oob, bn, bk))
        got_oob = cast(torch.Tensor, triton_impl.fn(x, w, s, oob, bn, bk))
        torch.testing.assert_close(got_oob, want_oob, rtol=1e-4, atol=1e-4)

        # Non-contiguous x slice matches reference.
        x_nc = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(x_nc.is_contiguous())
        idx_nc = torch.tensor([0, 3, 3, 7], dtype=torch.int64, device="cuda")
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x_nc, w, s, idx_nc, bn, bk)),
            cast(torch.Tensor, ref.fn(x_nc, w, s, idx_nc, bn, bk)),
            rtol=2e-2,
            atol=2e-2,
        )

        # M >= 65536 exceeds CUDA's gridDim.y limit and must launch via 1D gridDim.x.
        x_big, w_big, s_big, idx_big, bn_big, bk_big = op_mod.inputs(
            "65536x16->16 e=2 bn=8 bk=16 float32", device="cuda", seed=88
        )
        want_big = cast(torch.Tensor, ref.fn(x_big, w_big, s_big, idx_big, bn_big, bk_big))
        got_big = cast(torch.Tensor, triton_impl.fn(x_big, w_big, s_big, idx_big, bn_big, bk_big))
        torch.testing.assert_close(got_big, want_big, rtol=1e-4, atol=1e-4)

    @testutil.requires_cuda_triton
    def test_gpu_torch_compile_reduce_overhead_and_cuda_graph(self) -> None:
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("requires SM >= 8.9 for native FP8")

        ref = plan.reference_of("vxpu::fp8_block_indexed_matvec")
        assert ref is not None

        x, w, s, idx, bn, bk = op_mod.inputs("8x512->256 e=16 bn=128 bk=128 bfloat16", device="cuda", seed=31)

        def fn(act: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
            return cast(
                torch.Tensor,
                torch.ops.vxpu.fp8_block_indexed_matvec.default(act, w, s, expert_ids, bn, bk),
            )

        compiled = cast(Any, torch.compile(fn, mode="reduce-overhead"))
        for step in range(3):
            step_x = torch.randn_like(x)
            step_idx = torch.tensor([(step + i) % 16 for i in range(8)], dtype=torch.int64, device="cuda")
            if step == 2:
                step_idx[0] = -1
                step_idx[1] = 16
            got = cast(torch.Tensor, compiled(step_x, step_idx))
            want = cast(torch.Tensor, ref.fn(step_x, w, s, step_idx, bn, bk))
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

        # Explicit CUDA graph capture and replay with in-place buffer updates.
        buf_x = x.clone()
        buf_idx = idx.clone()
        _ = fn(buf_x, buf_idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf_y = fn(buf_x, buf_idx)
        buf_x.copy_(torch.randn_like(buf_x))
        buf_idx.copy_(torch.tensor([5, 5, 2, 15, 0, 15, 3, 2], dtype=torch.int64, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        want_g = cast(torch.Tensor, ref.fn(buf_x, w, s, buf_idx, bn, bk))
        torch.testing.assert_close(buf_y, want_g, rtol=2e-2, atol=2e-2)

        # Export + vxpu.lower lowering to vxpu_triton::fp8_block_indexed_matvec.
        mod = _MatvecModule(w, s, bn, bk)
        gm = torch.export.export(mod, (x, idx)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.fp8_block_indexed_matvec", gm.code)
        got_lowered = cast(torch.Tensor, gm(buf_x, buf_idx))
        torch.testing.assert_close(got_lowered, want_g, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
