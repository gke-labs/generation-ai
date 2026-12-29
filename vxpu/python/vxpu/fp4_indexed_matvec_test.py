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

"""Unit tests for vxpu::fp4_indexed_matvec (reference and Triton CUDA)."""

import unittest
from typing import Any, cast

import torch

from . import lower, ops, plan, testutil, worker_server
from .kernels import fp4_indexed_matvec as op_mod
from .kernels.fp4_indexed_matvec import gpu_triton as fp4_matvec_triton
from .models import layers


def _naive_unpack_bmm(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes naive dequantize_fp4 + bmm baseline in float32 rounded to bfloat16."""
    E, N, k_half = packed_weight.shape
    K = k_half * 2
    M, top_k = expert_indices.shape
    if M == 0:
        return x.new_empty((0, top_k, N))
    idx = expert_indices.to(torch.int64).clamp(0, E - 1).reshape(-1)
    w_sel = packed_weight.index_select(0, idx)
    s_sel = scale.index_select(0, idx)
    w_f32 = layers.dequantize_fp4(w_sel, s_sel, torch.float32)
    if x.ndim == 2:
        x_flat = x.repeat_interleave(top_k, dim=0)
    else:
        x_flat = x.reshape(M * top_k, K)
    out = torch.bmm(w_f32, x_flat.to(torch.float32).unsqueeze(-1)).squeeze(-1)
    return out.reshape(M, top_k, N).to(torch.bfloat16)


class _FP4MatvecModule(torch.nn.Module):
    """Minimal module calling vxpu::fp4_indexed_matvec for export and lowering checks."""

    def __init__(self, packed_weight: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, ops.fp4_indexed_matvec(x, self.packed_weight, self.scale, expert_indices))


class FP4IndexedMatvecTest(unittest.TestCase):
    """Verifies contract, reference, Triton numerics, and compile/CUDA graph safety."""

    def test_registration_worker_resolve_meta_export_and_active_bytes(self) -> None:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::fp4_indexed_matvec"]}
        self.assertIn("gpu_triton", impls)
        self.assertIn("reference", impls)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertTrue(impls["reference"].lowerable)
        self.assertIn("fp4_indexed_matvec", dir(ops))

        resolved = worker_server.resolve_op("vxpu.fp4_indexed_matvec.default")
        self.assertIs(resolved, torch.ops.vxpu.fp4_indexed_matvec.default)

        x, w, s, idx = op_mod.inputs("1x128->64 e=16 k=6", device="cpu", seed=1)
        out_meta = cast(
            torch.Tensor,
            ops.fp4_indexed_matvec(x.to("meta"), w.to("meta"), s.to("meta"), idx.to("meta")),
        )
        self.assertTrue(out_meta.is_meta)
        self.assertEqual(out_meta.shape, (1, 6, 64))
        self.assertEqual(out_meta.dtype, torch.bfloat16)

        mod = _FP4MatvecModule(w, s)
        ep = torch.export.export(mod, (x, idx))
        got = cast(torch.Tensor, ep.module()(x, idx))
        want = cast(torch.Tensor, ops.fp4_indexed_matvec(x, w, s, idx))
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        # CPU lowering of reference must succeed without triggering data-dependent slicing on FakeTensor.
        gm_cpu = torch.export.export(mod, (x, idx)).module()
        lower.lower(gm_cpu, plan.Plan("cpu"))
        torch.testing.assert_close(cast(torch.Tensor, gm_cpu(x, idx)), want, rtol=1e-2, atol=1e-2)

        dup_idx = torch.tensor([[1, 1, 3, 1, 3, 5]], dtype=torch.int64)
        ab = op_mod.active_bytes((x, w, s, dup_idx), want)
        per_expert = 64 * 64 * 1 + 64 * 4 * 1
        expected = x.numel() * 2 + dup_idx.numel() * 8 + want.numel() * 2 + 3 * per_expert
        self.assertEqual(ab, expected)

        # Out-of-range indices clamp to [0, E - 1] before counting unique active experts (here {0, 15}).
        oob_idx = torch.tensor([[-3, -1, 0, 16, 42, 99]], dtype=torch.int64)
        ab_oob = op_mod.active_bytes((x, w, s, oob_idx), want)
        expected_oob = x.numel() * 2 + oob_idx.numel() * 8 + want.numel() * 2 + 2 * per_expert
        self.assertEqual(ab_oob, expected_oob)

    def test_reference_cpu_parity_across_dtypes_ranks_block_sizes_and_edge_cases(self) -> None:
        cases = (
            "1x256->192 e=16 k=6",
            "8x256->192 e=16 k=6 int8 e8m0",
            "1x192->256 e=16 k=6 3d",
            "8x192->256 e=16 k=6 3d int8 float32",
            "2x128->96 e=12 k=4 bs=16 float32",
            "2x128->96 e=12 k=4 bs=16 bfloat16 3d",
            "3x170->97 e=10 k=4 bs=10 int8 float32",
            "2x64->33 e=8 k=3 bs=1 e8m0",
            "2x256->48 e=8 k=4 bs=256 e8m0",
            "20x128->64 e=16 k=4",  # M > _CPU_SLICE_MAX_M exercises vectorized fallback on CPU
            "0x128->64 e=16 k=6",
        )
        for seed, shape in enumerate(cases):
            x, w, s, idx = op_mod.inputs(shape, device="cpu", seed=seed + 10)
            got = cast(torch.Tensor, torch.ops.vxpu.fp4_indexed_matvec.default(x, w, s, idx))
            want = _naive_unpack_bmm(x, w, s, idx)
            self.assertEqual(got.shape, (x.shape[0], idx.shape[1], w.shape[1]))
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

        # Duplicate indices, int32 indices, and out-of-range clamping (both 2D and 3D).
        for rank_mod in ("2d", "3d"):
            x, w, s, _ = op_mod.inputs(f"2x64->48 e=8 k=4 int8 e8m0 {rank_mod}", device="cpu", seed=99)
            oob_idx = torch.tensor([[-3, 2, 2, 12], [0, 7, 7, 99]], dtype=torch.int32)
            got_oob = cast(torch.Tensor, ops.fp4_indexed_matvec(x, w, s, oob_idx))
            want_oob = _naive_unpack_bmm(x, w, s, oob_idx)
            torch.testing.assert_close(got_oob, want_oob, rtol=1e-2, atol=1e-2)

    def test_validation_rejects_bad_inputs(self) -> None:
        x, w, s, idx = op_mod.inputs("2x64->32 e=8 k=4", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x.unsqueeze(0).unsqueeze(0), w, s, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x.to(torch.float32), w, s, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x, w.to(torch.bfloat16), s, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x, w, s.to(torch.float16), idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x, w, s, idx.to(torch.float32))
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x, w, s, idx[:-1])
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x[:, :-2], w, s, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x, w, s[:, :-1, :], idx)
        with self.assertRaises(ValueError):
            # K=64 is not divisible by num_blocks=3.
            bad_s = torch.ones((8, 32, 3), dtype=torch.float32)
            op_mod.validate_fp4_indexed_matvec_args(x, w, bad_s, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_args(x.unsqueeze(1).expand(2, 3, 64), w, s, idx)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x64->32 e=8 k=4 2d 3d", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x63->32 e=8 k=4 bs=1", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x64->32 e=8 k=4 bs=12", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x64->32 e=8 k=4 uint8 int8", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x64->32 e=8 k=4 e8m0 float32", device="cpu", seed=5)

    def test_context_shape_round_trip_2d_and_3d(self) -> None:
        for spec, want_key, want_x_shape, want_bs in (
            ("2x64->32 e=8 k=4", "2x64->32 e=8 k=4 bs=32 2d", (2, 64), 32),
            ("2x64->32 e=8 k=4 bs=16 2d", "2x64->32 e=8 k=4 bs=16 2d", (2, 64), 16),
            ("2x64->32 e=8 k=4 bs=16 3d", "2x64->32 e=8 k=4 bs=16 3d", (2, 4, 64), 16),
        ):
            x, w, s, idx = op_mod.inputs(spec, device="cpu", seed=3)
            self.assertEqual(tuple(x.shape), want_x_shape)
            dev, key, ctx = ops.context("vxpu::fp4_indexed_matvec", x, w, s, idx)
            self.assertEqual(
                (dev, key, ctx),
                (
                    "cpu",
                    want_key,
                    {
                        "dtype": torch.bfloat16,
                        "weight_dtype": torch.uint8,
                        "scale_dtype": torch.float8_e8m0fnu,
                        "block_size": want_bs,
                        "rows": 2,
                    },
                ),
            )
            x2, w2, s2, idx2 = op_mod.inputs(key, device="cpu", seed=3)
            self.assertEqual((x2.shape, w2.shape, s2.shape, idx2.shape), (x.shape, w.shape, s.shape, idx.shape))

    def test_select_tiles_tp4_decode_and_non_pow2_k(self) -> None:
        select_tiles = getattr(fp4_matvec_triton, "_select_tiles")
        self.assertEqual(select_tiles(1152, 5120, 32, 6), (8, 512, 0, 4, 0))
        self.assertEqual(select_tiles(5120, 576, 32, 6), (16, 512, 64, 2, 0))
        self.assertEqual(select_tiles(5120, 1152, 32, 6), (16, 512, 128, 2, 0))
        self.assertEqual(select_tiles(5120, 288, 32, 6), (16, 256, 32, 2, 0))
        self.assertEqual(select_tiles(5120, 608, 32, 6), (16, 512, 128, 2, 0))
        self.assertEqual(select_tiles(5120, 896, 32, 6), (16, 512, 0, 2, 0))
        self.assertEqual(select_tiles(1152, 5120, 512, 6), (8, 512, 0, 4, 1))
        self.assertEqual(select_tiles(97, 170, 10, 4), (8, 256, 0, 4, 2))

        select_blk32 = getattr(fp4_matvec_triton, "_select_blk32_tiles")
        self.assertEqual(select_blk32(1152, 160, 6), (1, 4, 32, 0, 1))
        self.assertEqual(select_blk32(5120, 18, 6), (4, 8, 16, 2, 2))
        self.assertEqual(select_blk32(256, 18, 6), (2, 8, 16, 2, 1))
        self.assertEqual(select_blk32(5120, 36, 6), (1, 8, 32, 4, 1))
        self.assertEqual(select_blk32(5120, 72, 6), (1, 4, 32, 8, 1))
        self.assertEqual(select_blk32(5120, 9, 6), (4, 4, 8, 2, 1))
        self.assertEqual(select_blk32(5120, 19, 6), (2, 4, 16, 4, 1))
        self.assertEqual(select_blk32(512, 28, 4), (1, 4, 32, 0, 1))
        self.assertEqual(select_blk32(3, 160, 6), (1, 2, 32, 0, 1))
        self.assertEqual(select_blk32(1, 160, 6), (1, 1, 32, 0, 1))
        self.assertIsNone(select_blk32(512, 4, 6))

    @testutil.requires_cuda_triton
    def test_gpu_triton_matches_naive_and_reference(self) -> None:
        ref = plan.reference_of("vxpu::fp4_indexed_matvec")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp4_indexed_matvec"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            "1x5120->1152 e=384 k=6",  # TP=4 gate_up decode (block_size=32, 2D)
            "1x576->5120 e=384 k=6 3d",  # TP=4 down decode (non-pow2 K=576, S_TAIL=2)
            "4x5120->1152 e=32 k=6",  # multi-row TP=4 gate_up
            "4x576->5120 e=32 k=6 3d",  # multi-row TP=4 down
            "1x5120->3 e=8 k=4",  # odd tiny N on blk32 fast path
            "1x5120->2304 e=384 k=6",
            "8x5120->2304 e=384 k=6",
            "1x2304->5120 e=384 k=6 3d",
            "4x2304->5120 e=64 k=6 3d int8 e8m0",
            "1x1152->5120 e=64 k=6 3d",  # TP=2 down (non-pow2 K=1152, S_TAIL=4)
            "1x288->5120 e=64 k=6 3d",  # TP=8 down (non-pow2 K=288, S_TAIL=2)
            "2x608->5123 e=16 k=6 3d",  # masked tail and non-multiple-of-BN N
            "2x896->512 e=16 k=4 float32",  # masked main loop with float32 scales
            "2x576->77 e=16 k=4 bfloat16",  # non-pow2 K=576 with odd N and bfloat16 scales
            "4x512->256 e=32 k=6 bs=16 int8 float32",
            "4x512->256 e=32 k=6 bs=16 uint8 bfloat16 3d",
            "3x512->128 e=16 k=4 bs=512 e8m0",  # SCALE_MODE == 1 (block_size >= BK)
            "3x170->97 e=16 k=4 bs=10 int8 float32",  # SCALE_MODE == 2 (non-pow2 block_size)
            "2x64->33 e=8 k=3 bs=1 e8m0",  # SCALE_MODE == 2 (odd block_size = 1)
            "5x300->113 e=12 k=4 bs=30 3d float32",  # non-pow2 K and N, 3D
            "0x256->128 e=32 k=6",
        )
        for seed, shape in enumerate(cases):
            x, w, s, idx = op_mod.inputs(shape, device="cuda", seed=seed + 20)
            want_naive = _naive_unpack_bmm(x, w, s, idx)
            want_ref = cast(torch.Tensor, ref.fn(x, w, s, idx))
            got = cast(torch.Tensor, triton_impl.fn(x, w, s, idx))
            self.assertEqual(got.shape, want_naive.shape)
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got, want_naive, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(got, want_ref, rtol=2e-2, atol=2e-2)

            dispatched = cast(torch.Tensor, torch.ops.vxpu.fp4_indexed_matvec.default(x, w, s, idx))
            torch.testing.assert_close(dispatched, got, rtol=0.0, atol=0.0)

        # Direct kernel parity for float16 and float32 activations on non-pow2 K=576.
        x_bf16, w_dt, s_dt, idx_dt = op_mod.inputs("2x576->128 e=16 k=6 3d", device="cuda", seed=55)
        kern = getattr(fp4_matvec_triton, "_kernel")
        s_u8 = s_dt.view(torch.uint8)
        for act_dtype, tol in ((torch.float16, 2e-2), (torch.float32, 1e-3)):
            x_dt = x_bf16.to(act_dtype)
            y_dt = torch.empty((2, 6, 128), dtype=act_dtype, device="cuda")
            kern[((128 // 8) * 2 * 6,)](
                x_dt, w_dt, s_u8, idx_dt, y_dt, 16, 128, 576, 18, 6,
                x_dt.stride(0), x_dt.stride(1), w_dt.stride(0), w_dt.stride(1), s_u8.stride(0), s_u8.stride(1),
                BLOCK_SIZE=32, BN=8, BK=512, BK_TAIL=64, IS_E8M0=True, SCALE_MODE=0,
                EVEN_K=False, EVEN_TAIL=True, EVEN_N=True, num_warps=4, num_stages=2,
            )
            w_f32 = layers.dequantize_fp4(w_dt.index_select(0, idx_dt.reshape(-1)), s_dt.index_select(0, idx_dt.reshape(-1)), torch.float32)
            want_dt = torch.bmm(w_f32, x_dt.reshape(-1, 576).to(torch.float32).unsqueeze(-1)).squeeze(-1).reshape(2, 6, 128).to(act_dtype)
            torch.testing.assert_close(y_dt, want_dt, rtol=tol, atol=tol)

        # Exhaustive check of all 16 E2M1 nibbles (both low and high positions) and e8m0 subnormal byte 0x00.
        all_nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
        packed_all = (all_nibbles | (all_nibbles.flip(0) << 4)).reshape(1, 1, 16)
        scale_e8m0 = torch.tensor([[[127, 0]]], dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
        x_eye = torch.eye(32, dtype=torch.bfloat16, device="cuda")
        idx_eye = torch.zeros((32, 1), dtype=torch.int64, device="cuda")
        got_all = cast(torch.Tensor, triton_impl.fn(x_eye, packed_all, scale_e8m0, idx_eye))
        want_all = _naive_unpack_bmm(x_eye, packed_all, scale_e8m0, idx_eye)
        torch.testing.assert_close(got_all, want_all, rtol=0.0, atol=0.0)

        # Same exhaustive check on the block_size=32 fast path (K=256, num_blocks=8), including
        # extreme bf16 activations outside fp16 range (1e-12 and 1e6) to verify exact f32 math.
        packed_blk32 = packed_all.repeat(1, 1, 8)
        scale_blk32 = torch.tensor(
            [[[127, 0, 127, 128, 126, 127, 127, 127]]], dtype=torch.uint8, device="cuda"
        ).view(torch.float8_e8m0fnu)
        x_eye_256 = torch.eye(256, dtype=torch.bfloat16, device="cuda")
        x_eye_256[64:96] *= 1e-12
        x_eye_256[96:128] *= 1e6
        idx_eye_256 = torch.zeros((256, 1), dtype=torch.int64, device="cuda")
        got_blk32 = cast(torch.Tensor, triton_impl.fn(x_eye_256, packed_blk32, scale_blk32, idx_eye_256))
        want_blk32 = _naive_unpack_bmm(x_eye_256, packed_blk32, scale_blk32, idx_eye_256)
        torch.testing.assert_close(got_blk32, want_blk32, rtol=0.0, atol=0.0)

        # Out-of-range clamping, duplicate indices, int32 dtype, int8 weights, and non-contiguous x.
        x_nc = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(x_nc.is_contiguous())
        _, w_s, s_s, _ = op_mod.inputs("4x256->128 e=8 k=4 int8 e8m0", device="cuda", seed=77)
        oob = torch.tensor(
            [[-5, 2, 2, 9], [0, 7, 7, 42], [1, 1, 1, 1], [3, 4, 5, 6]],
            dtype=torch.int32,
            device="cuda",
        )
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x_nc, w_s, s_s, oob)),
            _naive_unpack_bmm(x_nc, w_s, s_s, oob),
            rtol=2e-2,
            atol=2e-2,
        )

    @testutil.requires_cuda_triton
    def test_gpu_compile_cuda_graph_and_lowering(self) -> None:
        x, w, s, idx = op_mod.inputs("1x576->256 e=64 k=6 3d int8 e8m0", device="cuda", seed=31)

        def fn(act: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, torch.ops.vxpu.fp4_indexed_matvec.default(act, w, s, expert_ids))

        compiled = cast(Any, torch.compile(fn, mode="reduce-overhead"))
        for step in range(3):
            step_x = torch.randn_like(x)
            step_idx = torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda")
            if step == 2:
                step_idx[0, 0] = -1
                step_idx[0, 1] = 64
            torch.testing.assert_close(
                cast(torch.Tensor, compiled(step_x, step_idx)),
                _naive_unpack_bmm(step_x, w, s, step_idx),
                rtol=2e-2,
                atol=2e-2,
            )

        # Explicit CUDA graph capture and replay.
        buf_x, buf_idx = x.clone(), idx.clone()
        _ = fn(buf_x, buf_idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf_y = fn(buf_x, buf_idx)
        buf_x.copy_(torch.randn_like(buf_x))
        buf_idx.copy_(torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        want_g = _naive_unpack_bmm(buf_x, w, s, buf_idx)
        torch.testing.assert_close(buf_y, want_g, rtol=2e-2, atol=2e-2)

        # Export + vxpu.lower lowering to vxpu_triton::fp4_indexed_matvec.
        mod = _FP4MatvecModule(w, s)
        gm = torch.export.export(mod, (x, idx)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.fp4_indexed_matvec", gm.code)
        torch.testing.assert_close(cast(torch.Tensor, gm(buf_x, buf_idx)), want_g, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
