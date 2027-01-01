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

"""Unit tests for vxpu::fp4_indexed_matvec and vxpu::fp4_indexed_matvec_swiglu."""

import contextlib
import unittest
from typing import Any, cast
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import torch.nn.functional as F

from . import lower, ops, plan, testutil, worker_server
from .kernel_tools import check as kernel_check
from .kernel_tools import score as kernel_score
from .kernels import _triton_util
from .kernels import fp4_indexed_matvec as op_mod
from .kernels import fp4_indexed_matvec_swiglu as swiglu_op_mod
from .kernels import fp4_indexed_matvec_weighted_sum as ws_op_mod
from .kernels import fp8_block_linear as fp8_block_mod
from .kernels import fp8_block_linear_swiglu as fp8_block_swiglu_mod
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


def _reference_swiglu(gu: torch.Tensor, swiglu_limit: float) -> torch.Tensor:
    """Applies DeepSeek-V4.1 / RoutedExperts contiguous [gate; up] SwiGLU in float32."""
    gate, up = gu.chunk(2, dim=-1)
    gf = gate.float()
    uf = up.float()
    if swiglu_limit > 0.0:
        gf = gf.clamp(max=swiglu_limit)
        uf = uf.clamp(min=-swiglu_limit, max=swiglu_limit)
    return (F.silu(gf) * uf).to(gu.dtype)


class _FP4MatvecModule(torch.nn.Module):
    """Minimal module calling vxpu::fp4_indexed_matvec for export and lowering checks."""

    def __init__(self, packed_weight: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, ops.fp4_indexed_matvec(x, self.packed_weight, self.scale, expert_indices))


class _FP4MatvecSwiGLUModule(torch.nn.Module):
    """Minimal module calling vxpu::fp4_indexed_matvec_swiglu for export and lowering checks."""

    def __init__(self, packed_weight: torch.Tensor, scale: torch.Tensor, swiglu_limit: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("scale", scale)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            ops.fp4_indexed_matvec_swiglu(x, self.packed_weight, self.scale, expert_indices, self.swiglu_limit),
        )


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
        self.assertEqual(select_tiles(1152, 5120, 32, 6), (16, 512, 0, 4, 0, True))
        self.assertEqual(select_tiles(5120, 576, 32, 6), (32, 512, 64, 4, 0, True))
        self.assertEqual(select_tiles(5120, 1152, 32, 6), (32, 512, 128, 4, 0, True))
        self.assertEqual(select_tiles(5120, 288, 32, 6), (32, 256, 32, 2, 0, True))
        self.assertEqual(select_tiles(5120, 608, 32, 6), (32, 512, 128, 4, 0, True))
        self.assertEqual(select_tiles(5120, 896, 32, 6), (32, 512, 0, 4, 0, True))
        self.assertEqual(select_tiles(1152, 5120, 512, 6), (8, 512, 0, 4, 1, False))
        self.assertEqual(select_tiles(97, 170, 10, 4), (8, 256, 0, 4, 2, False))
        self.assertEqual(select_tiles(128, 576, 4, 6), (8, 512, 64, 4, 0, False))

        # Wide-SM zero-barrier SwiGLU tile selector: disabled on 58-SM L4, enabled on 188-SM Blackwell.
        self.assertIsNone(fp4_matvec_triton.select_swiglu_vec_tiles(5120, 32, 58))
        self.assertEqual(fp4_matvec_triton.select_swiglu_vec_tiles(5120, 32, 188), (64, 2, 2, False))
        self.assertEqual(fp4_matvec_triton.select_swiglu_vec_tiles(1536, 32, 188), (64, 2, 2, False))
        self.assertEqual(fp4_matvec_triton.select_swiglu_vec_tiles(576, 32, 188), (64, 2, 2, True))
        self.assertEqual(fp4_matvec_triton.select_swiglu_vec_tiles(512, 16, 188), (32, 2, 1, True))
        self.assertEqual(fp4_matvec_triton.select_swiglu_vec_tiles(256, 32, 188), (16, 2, 1, True))
        self.assertIsNone(fp4_matvec_triton.select_swiglu_vec_tiles(170, 10, 188))
        self.assertIsNone(fp4_matvec_triton.select_swiglu_vec_tiles(5120, 8, 188))
        self.assertIsNone(fp4_matvec_triton.select_swiglu_vec_tiles(2048, 2048, 188))

    @testutil.requires_cuda_triton
    def test_gpu_triton_matches_naive_and_reference(self) -> None:
        ref = plan.reference_of("vxpu::fp4_indexed_matvec")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp4_indexed_matvec"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            "1x5120->1152 e=384 k=6",  # TP=4 gate_up decode (block_size=32, 2D)
            "1x576->5120 e=384 k=6 3d",  # TP=4 down decode (non-pow2 K=576, BK_TAIL=64, BN=32)
            "4x5120->1152 e=64 k=6",  # TP=4 gate_up m > 1
            "4x576->5120 e=64 k=6 3d",  # TP=4 down m > 1
            "1x5120->2304 e=384 k=6",
            "8x5120->2304 e=384 k=6",
            "1x2304->5120 e=384 k=6 3d",
            "4x2304->5120 e=64 k=6 3d int8 e8m0",
            "1x1152->5120 e=64 k=6 3d",  # TP=2 down (non-pow2 K=1152, BK_TAIL=128)
            "1x288->5120 e=64 k=6 3d",  # TP=8 down (non-pow2 K=288, BK=256, BK_TAIL=32)
            "2x608->5123 e=16 k=6 3d",  # masked BK_TAIL=128 and non-multiple-of-BN N
            "2x896->512 e=16 k=4 float32",  # rem > BK // 2 single-loop fallback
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

        # Direct kernel parity for float16 and float32 activations on non-pow2 K=576 and K=5120.
        kern = getattr(fp4_matvec_triton, "_kernel")
        u32_kern = getattr(fp4_matvec_triton, "_u32_kernel")
        for spec, bk_tail, single_main in (
            ("2x576->128 e=16 k=6 3d", 64, True),
            ("2x5120->128 e=16 k=6", 0, False),
        ):
            x_bf16, w_dt, s_dt, idx_dt = op_mod.inputs(spec, device="cuda", seed=55)
            E_dt, N_dt, K_dt, nb_dt, tk_dt = op_mod.validate_fp4_indexed_matvec_args(x_bf16, w_dt, s_dt, idx_dt)
            s_u8 = s_dt.view(torch.uint8)
            w_i32 = w_dt.view(torch.int32)
            w_f32 = layers.dequantize_fp4(
                w_dt.index_select(0, idx_dt.reshape(-1)),
                s_dt.index_select(0, idx_dt.reshape(-1)),
                torch.float32,
            )
            for act_dtype, tol in ((torch.float16, 2e-2), (torch.float32, 1e-3)):
                x_dt = x_bf16.to(act_dtype)
                x_flat = x_dt.repeat_interleave(tk_dt, dim=0) if x_dt.ndim == 2 else x_dt.reshape(-1, K_dt)
                want_dt = torch.bmm(w_f32, x_flat.to(torch.float32).unsqueeze(-1)).squeeze(-1).reshape(
                    x_dt.shape[0], tk_dt, N_dt
                ).to(act_dtype)
                sxr = x_dt.stride(1) if x_dt.ndim == 3 else 0

                y_dt = torch.empty((x_dt.shape[0], tk_dt, N_dt), dtype=act_dtype, device="cuda")
                kern[((N_dt // 8) * x_dt.shape[0] * tk_dt,)](
                    x_dt, w_dt, s_u8, idx_dt, y_dt, E_dt, N_dt, K_dt, nb_dt, tk_dt,
                    x_dt.stride(0), sxr, w_dt.stride(0), w_dt.stride(1), s_u8.stride(0), s_u8.stride(1),
                    BLOCK_SIZE=32, BN=8, BK=512, BK_TAIL=bk_tail, IS_E8M0=True, SCALE_MODE=0,
                    EVEN_K=(K_dt % 512 == 0), EVEN_TAIL=(bk_tail > 0), EVEN_N=True, num_warps=4, num_stages=2,
                )
                torch.testing.assert_close(y_dt, want_dt, rtol=tol, atol=tol)

                if torch.cuda.get_device_capability(x_dt.device) >= (8, 0):
                    y_u32 = torch.empty((x_dt.shape[0], tk_dt, N_dt), dtype=act_dtype, device="cuda")
                    u32_kern[((N_dt // 16) * x_dt.shape[0] * tk_dt,)](
                        x_dt, w_i32, s_u8, idx_dt, y_u32, E_dt, N_dt, K_dt, nb_dt, tk_dt,
                        x_dt.stride(0), sxr, w_i32.stride(0), w_i32.stride(1), s_u8.stride(0), s_u8.stride(1),
                        BLOCK_SIZE=32, BN=16, BK=512, BK_TAIL=bk_tail, IS_E8M0=True,
                        EVEN_K=(K_dt % 512 == 0), EVEN_TAIL=(bk_tail > 0), EVEN_N=True,
                        ALIGN4=True, SINGLE_MAIN=single_main, num_warps=4, num_stages=1 if single_main else 2,
                    )
                    torch.testing.assert_close(y_u32, want_dt, rtol=tol, atol=tol)

        # Exhaustive check of all 16 E2M1 nibbles (both low and high positions) and e8m0 subnormal byte 0x00.
        all_nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
        packed_all = (all_nibbles | (all_nibbles.flip(0) << 4)).reshape(1, 1, 16)
        scale_e8m0 = torch.tensor([[[127, 0]]], dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
        x_eye = torch.eye(32, dtype=torch.bfloat16, device="cuda")
        idx_eye = torch.zeros((32, 1), dtype=torch.int64, device="cuda")
        got_all = cast(torch.Tensor, triton_impl.fn(x_eye, packed_all, scale_e8m0, idx_eye))
        want_all = _naive_unpack_bmm(x_eye, packed_all, scale_e8m0, idx_eye)
        torch.testing.assert_close(got_all, want_all, rtol=0.0, atol=0.0)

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

    def test_swiglu_registration_meta_export_validation_and_cpu_parity(self) -> None:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::fp4_indexed_matvec_swiglu"]}
        self.assertIn("gpu_triton", impls)
        self.assertIn("reference", impls)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertTrue(impls["reference"].lowerable)
        self.assertIn("fp4_indexed_matvec_swiglu", dir(ops))

        resolved = worker_server.resolve_op("vxpu.fp4_indexed_matvec_swiglu.default")
        self.assertIs(resolved, torch.ops.vxpu.fp4_indexed_matvec_swiglu.default)

        x, w, s, idx = op_mod.inputs("1x128->64 e=16 k=6", device="cpu", seed=11)
        out_meta = cast(
            torch.Tensor,
            ops.fp4_indexed_matvec_swiglu(x.to("meta"), w.to("meta"), s.to("meta"), idx.to("meta"), 10.0),
        )
        self.assertTrue(out_meta.is_meta)
        self.assertEqual(out_meta.shape, (1, 6, 32))
        self.assertEqual(out_meta.dtype, torch.bfloat16)

        dev, key, ctx = ops.context("vxpu::fp4_indexed_matvec_swiglu", x, w, s, idx, 10.0)
        self.assertEqual(dev, "cpu")
        self.assertEqual(key, "1x128->64 e=16 k=6 bs=32 2d limit=10")
        self.assertEqual(ctx["swiglu_limit"], 10.0)

        # kernel_tools discovery, input builder round-trip, active_bytes hook, and scoring.
        found_inputs = kernel_check.find_inputs("vxpu::fp4_indexed_matvec_swiglu")
        found_active_bytes = kernel_check.find_active_bytes("vxpu::fp4_indexed_matvec_swiglu")
        self.assertIs(found_inputs, swiglu_op_mod.inputs)
        self.assertIs(found_active_bytes, swiglu_op_mod.active_bytes)
        self.assertIn("vxpu::fp4_indexed_matvec_swiglu", kernel_score.discover_scorable_ops())

        rx, rw, rs, ridx, rlimit = swiglu_op_mod.inputs(key, device="cpu", seed=11)
        self.assertEqual((rx.shape, rw.shape, rs.shape, ridx.shape, rlimit), (x.shape, w.shape, s.shape, idx.shape, 10.0))
        res = kernel_check.run_check("vxpu::fp4_indexed_matvec_swiglu", "reference", key, device="cpu", repeat=1)
        self.assertTrue(res.passed)
        out_swiglu = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(rx, rw, rs, ridx, rlimit))
        self.assertEqual(res.bytes, swiglu_op_mod.active_bytes((rx, rw, rs, ridx, rlimit), out_swiglu))
        with self.assertRaises(ValueError):
            swiglu_op_mod.inputs("1x64->33 e=8 k=4 limit=10", device="cpu", seed=1)
        with self.assertRaises(ValueError):
            swiglu_op_mod.inputs("1x64->32 e=8 k=4 limit=-1", device="cpu", seed=1)
        with self.assertRaises(ValueError):
            swiglu_op_mod.inputs("1x64->32 e=8 k=4 limit=5 limit=10", device="cpu", seed=1)

        for limit in (0.0, 10.0):
            mod = _FP4MatvecSwiGLUModule(w, s, limit)
            ep = torch.export.export(mod, (x, idx))
            want = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(x, w, s, idx, limit))
            torch.testing.assert_close(cast(torch.Tensor, ep.module()(x, idx)), want, rtol=0.0, atol=0.0)
            gm_cpu = torch.export.export(mod, (x, idx)).module()
            lower.lower(gm_cpu, plan.Plan("cpu"))
            torch.testing.assert_close(cast(torch.Tensor, gm_cpu(x, idx)), want, rtol=1e-2, atol=1e-2)

        # Validation rejects odd N and negative or non-finite swiglu_limit.
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_swiglu_args(x, w[:, :-1, :], s[:, :-1, :], idx, 0.0)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_swiglu_args(x, w, s, idx, -1.0)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_swiglu_args(x, w, s, idx, float("nan"))
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_swiglu_args(x, w, s, idx, float("inf"))

        # CPU parity against fp4_indexed_matvec + reference SwiGLU (clamped and unclamped).
        cases = (
            "1x256->192 e=16 k=6",
            "8x256->192 e=16 k=6 int8 e8m0",
            "1x192->256 e=16 k=6 3d",
            "2x128->96 e=12 k=4 bs=16 float32",
            "3x170->98 e=10 k=4 bs=10 int8 bfloat16",
            "20x128->64 e=16 k=4",
            "0x128->64 e=16 k=6",
        )
        for seed, shape in enumerate(cases):
            cx, cw, cs, cidx = op_mod.inputs(shape, device="cpu", seed=seed + 100)
            gu_ref = cast(torch.Tensor, ops.fp4_indexed_matvec(cx, cw, cs, cidx))
            for limit in (0.0, 1.5, 10.0):
                got = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(cx, cw, cs, cidx, limit))
                want = _reference_swiglu(gu_ref, limit)
                self.assertEqual(got.shape, (cx.shape[0], cidx.shape[1], cw.shape[1] // 2))
                self.assertEqual(got.dtype, torch.bfloat16)
                torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)

        # Verify asymmetric gate clamp (max only, negative gate unclamped) vs symmetric up clamp.
        x_big = torch.full((1, 32), 2.0, dtype=torch.bfloat16)
        # Nibbles: +6.0 (0x07), -6.0 (0x0F). Scale 1.0 (e8m0 byte 127).
        w_sign = torch.zeros((1, 4, 16), dtype=torch.uint8)
        w_sign[0, 0, :] = 0x77  # gate[0] = +6 * 2 * 32 = +384 (> limit)
        w_sign[0, 1, :] = 0xFF  # gate[1] = -6 * 2 * 32 = -384 (< -limit, stays unclamped -> silu(-384) = 0)
        w_sign[0, 2, :] = 0x77  # up[0]   = +384 (clamped to +limit)
        w_sign[0, 3, :] = 0xFF  # up[1]   = -384 (clamped to -limit)
        s_one = torch.full((1, 4, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        idx_zero = torch.zeros((1, 1), dtype=torch.int64)
        got_clamp = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(x_big, w_sign, s_one, idx_zero, 10.0))
        want_clamp = _reference_swiglu(_naive_unpack_bmm(x_big, w_sign, s_one, idx_zero), 10.0)
        torch.testing.assert_close(got_clamp, want_clamp, rtol=1e-2, atol=1e-2)
        self.assertAlmostEqual(float(got_clamp[0, 0, 1].item()), 0.0, places=3)

    @testutil.requires_cuda_triton
    def test_gpu_triton_swiglu_matches_reference_and_unfused(self) -> None:
        ref = plan.reference_of("vxpu::fp4_indexed_matvec_swiglu")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp4_indexed_matvec_swiglu"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            "1x5120->1152 e=384 k=6",  # DeepSeek-V4.1-Flash TP=4 gate_up (N_out=576, BN=8)
            "1x5120->2304 e=384 k=6",  # DeepSeek-V4.1-Flash TP=2 gate_up (N_out=1152, BN=8)
            "1x5120->4608 e=64 k=6",  # DeepSeek-V4.1-Flash TP=1 gate_up (N_out=2304, BN=8)
            "1x5120->576 e=64 k=6",  # DeepSeek-V4.1-Flash TP=8 gate_up (N_out=288, BN=4)
            "4x5120->1152 e=64 k=6",  # multi-token decode
            "1x1536->134 e=16 k=6",  # multi-tile K > 1024 with masked tail + odd N_out=67
            "1x576->256 e=64 k=6 3d",  # non-pow2 K=576, BK_TAIL=64, SINGLE_MAIN=True
            "2x608->134 e=16 k=6",  # odd N_out=67 (non-multiple of BN) + masked BK_TAIL
            "2x896->512 e=16 k=4 float32",  # rem > BK // 2
            "2x576->78 e=16 k=4 bfloat16",  # odd N_out=39 with bfloat16 scales
            "4x512->256 e=32 k=6 bs=16 int8 float32",
            "3x512->128 e=16 k=4 bs=512 e8m0",  # SCALE_MODE == 1
            "3x170->98 e=16 k=4 bs=10 int8 float32",  # SCALE_MODE == 2
            "2x64->34 e=8 k=3 bs=1 e8m0",  # SCALE_MODE == 2 (odd block_size = 1)
            "0x256->128 e=32 k=6",
        )
        for seed, shape in enumerate(cases):
            x, w, s, idx = op_mod.inputs(shape, device="cuda", seed=seed + 200)
            gu_unfused = cast(torch.Tensor, ops.fp4_indexed_matvec(x, w, s, idx))
            for limit in (0.0, 1.5, 10.0):
                want_ref = cast(torch.Tensor, ref.fn(x, w, s, idx, limit))
                want_unfused = _reference_swiglu(gu_unfused, limit)
                got = cast(torch.Tensor, triton_impl.fn(x, w, s, idx, limit))
                self.assertEqual(got.shape, want_ref.shape)
                self.assertEqual(got.dtype, torch.bfloat16)
                torch.testing.assert_close(got, want_ref, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(got, want_unfused, rtol=3e-2, atol=3e-2)

                dispatched = cast(torch.Tensor, torch.ops.vxpu.fp4_indexed_matvec_swiglu.default(x, w, s, idx, limit))
                torch.testing.assert_close(dispatched, got, rtol=0.0, atol=0.0)

        # Verify asymmetric gate clamp vs symmetric up clamp on GPU u32 path.
        x_big = torch.full((1, 512), 2.0, dtype=torch.bfloat16, device="cuda")
        w_sign = torch.zeros((1, 16, 256), dtype=torch.uint8, device="cuda")
        w_sign[0, 0:4, :] = 0x77  # gate > +limit
        w_sign[0, 4:8, :] = 0xFF  # gate < -limit (must not clamp at -limit)
        w_sign[0, 8:12, :] = 0x77  # up > +limit (clamps to +limit)
        w_sign[0, 12:16, :] = 0xFF  # up < -limit (clamps to -limit)
        s_one = torch.full((1, 16, 16), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
        idx_zero = torch.zeros((1, 1), dtype=torch.int64, device="cuda")
        got_clamp = cast(torch.Tensor, triton_impl.fn(x_big, w_sign, s_one, idx_zero, 10.0))
        want_clamp = cast(torch.Tensor, ref.fn(x_big, w_sign, s_one, idx_zero, 10.0))
        torch.testing.assert_close(got_clamp, want_clamp, rtol=1e-2, atol=1e-2)

        # Verify NaN propagates through clamped SwiGLU for both UE8M0 byte 255 (gate/up) and NaN activations.
        s_nan_u8 = torch.full((1, 16, 16), 127, dtype=torch.uint8, device="cuda")
        s_nan_u8[0, 0, 0] = 255  # gate[0] becomes NaN
        s_nan_u8[0, 9, 0] = 255  # up[1] becomes NaN
        s_nan = s_nan_u8.view(torch.float8_e8m0fnu)
        got_s_nan = cast(torch.Tensor, triton_impl.fn(x_big, w_sign, s_nan, idx_zero, 10.0))
        want_s_nan = cast(torch.Tensor, ref.fn(x_big, w_sign, s_nan, idx_zero, 10.0))
        self.assertTrue(bool(torch.isnan(got_s_nan[0, 0, 0]).item()))
        self.assertTrue(bool(torch.isnan(got_s_nan[0, 0, 1]).item()))
        self.assertFalse(bool(torch.isnan(got_s_nan[0, 0, 2:]).any().item()))
        torch.testing.assert_close(got_s_nan, want_s_nan, rtol=1e-2, atol=1e-2, equal_nan=True)

        x_nan = x_big.clone()
        x_nan[0, 0] = float("nan")
        got_x_nan = cast(torch.Tensor, triton_impl.fn(x_nan, w_sign, s_one, idx_zero, 10.0))
        want_x_nan = cast(torch.Tensor, ref.fn(x_nan, w_sign, s_one, idx_zero, 10.0))
        self.assertTrue(bool(torch.isnan(got_x_nan).all().item()))
        torch.testing.assert_close(got_x_nan, want_x_nan, rtol=1e-2, atol=1e-2, equal_nan=True)

        # Non-contiguous x, int32 OOB/duplicate indices, and int8 weights.
        x_nc = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)[:, ::2]
        _, w_s, s_s, _ = op_mod.inputs("4x256->128 e=8 k=4 int8 e8m0", device="cuda", seed=277)
        oob = torch.tensor(
            [[-5, 2, 2, 9], [0, 7, 7, 42], [1, 1, 1, 1], [3, 4, 5, 6]],
            dtype=torch.int32,
            device="cuda",
        )
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x_nc, w_s, s_s, oob, 10.0)),
            cast(torch.Tensor, ref.fn(x_nc, w_s, s_s, oob, 10.0)),
            rtol=2e-2,
            atol=2e-2,
        )

        # Direct coverage of wide-SM zero-barrier _swiglu_u32_kernel so L4 CI tests it too.
        swiglu_vec_kern = getattr(fp4_matvec_triton, "_swiglu_u32_kernel")
        if torch.cuda.get_device_capability(x_big.device) >= (8, 0):
            for spec, limit in (
                ("1x5120->1152 e=32 k=6", 10.0),
                ("1x1536->134 e=16 k=6", 10.0),
                ("2x576->78 e=16 k=4 bfloat16", 0.0),
                ("4x512->256 e=16 k=6 bs=16 int8 float32", 1.5),
            ):
                vx, vw, vs, vidx = op_mod.inputs(spec, device="cuda", seed=299)
                vE, vN, vK, vnb, vtk = op_mod.validate_fp4_indexed_matvec_swiglu_args(vx, vw, vs, vidx, limit)
                vbs = vK // vnb
                cfg = fp4_matvec_triton.select_swiglu_vec_tiles(vK, vbs, 188)
                assert cfg is not None
                vt, vv, vwarps, vsingle = cfg
                vw_i32 = (vw if vw.dtype == torch.uint8 else vw.view(torch.uint8)).view(torch.int32)
                vs_e8m0 = vs.dtype == torch.float8_e8m0fnu
                vs_raw = vs.view(torch.uint8) if vs_e8m0 else vs
                vy = torch.empty((vx.shape[0], vtk, vN), dtype=vx.dtype, device="cuda")
                swiglu_vec_kern[(vN * vx.shape[0] * vtk,)](
                    vx.view(torch.int64), vw_i32, vs_raw, vidx, vy, vE, vN, vK, vnb, vtk,
                    vx.stride(0) // 4, (vx.stride(1) // 4) if vx.ndim == 3 else 0,
                    vw_i32.stride(0), vw_i32.stride(1), vs_raw.stride(0), vs_raw.stride(1),
                    BLOCK_SIZE=vbs, T=vt, V_U32=vv, IS_E8M0=vs_e8m0,
                    EVEN_K=(vK % (vt * vv * 8) == 0), SINGLE_TILE=vsingle,
                    ALIGN4=(vw_i32.stride(1) % 4 == 0 and vw_i32.stride(0) % 4 == 0),
                    swiglu_limit=limit, HAS_LIMIT=(limit > 0.0), num_warps=vwarps, num_stages=1,
                )
                torch.testing.assert_close(vy, cast(torch.Tensor, ref.fn(vx, vw, vs, vidx, limit)), rtol=2e-2, atol=2e-2)

            # Verify asymmetric clamp and PropagateNan.ALL on _swiglu_u32_kernel directly.
            for x_in, s_in in ((x_big, s_one), (x_big, s_nan), (x_nan, s_one)):
                vy_n = torch.empty((1, 1, 8), dtype=torch.bfloat16, device="cuda")
                w_i32_n = w_sign.view(torch.int32)
                s_u8_n = s_in.view(torch.uint8)
                swiglu_vec_kern[(8,)](
                    x_in.view(torch.int64), w_i32_n, s_u8_n, idx_zero, vy_n, 1, 8, 512, 16, 1,
                    x_in.stride(0) // 4, 0, w_i32_n.stride(0), w_i32_n.stride(1),
                    s_u8_n.stride(0), s_u8_n.stride(1),
                    BLOCK_SIZE=32, T=32, V_U32=2, IS_E8M0=True, EVEN_K=True, SINGLE_TILE=True,
                    ALIGN4=True, swiglu_limit=10.0, HAS_LIMIT=True, num_warps=1, num_stages=1,
                )
                torch.testing.assert_close(
                    vy_n, cast(torch.Tensor, ref.fn(x_in, w_sign, s_in, idx_zero, 10.0)),
                    rtol=1e-2, atol=1e-2, equal_nan=True,
                )

    @testutil.requires_cuda_triton
    def test_gpu_swiglu_compile_cuda_graph_and_lowering(self) -> None:
        x, w, s, idx = op_mod.inputs("1x5120->1152 e=64 k=6 int8 e8m0", device="cuda", seed=301)
        limit = 10.0

        def fn(act: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
            return cast(
                torch.Tensor,
                torch.ops.vxpu.fp4_indexed_matvec_swiglu.default(act, w, s, expert_ids, limit),
            )

        compiled = cast(Any, torch.compile(fn, mode="reduce-overhead"))
        for step in range(3):
            step_x = torch.randn_like(x)
            step_idx = torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda")
            if step == 2:
                step_idx[0, 0] = -1
                step_idx[0, 1] = 64
            want = _reference_swiglu(_naive_unpack_bmm(step_x, w, s, step_idx), limit)
            torch.testing.assert_close(cast(torch.Tensor, compiled(step_x, step_idx)), want, rtol=3e-2, atol=3e-2)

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
        want_g = _reference_swiglu(_naive_unpack_bmm(buf_x, w, s, buf_idx), limit)
        torch.testing.assert_close(buf_y, want_g, rtol=3e-2, atol=3e-2)

        # Export + vxpu.lower lowering to vxpu_triton::fp4_indexed_matvec_swiglu.
        mod = _FP4MatvecSwiGLUModule(w, s, limit)
        gm = torch.export.export(mod, (x, idx)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.fp4_indexed_matvec_swiglu", gm.code)
        torch.testing.assert_close(cast(torch.Tensor, gm(buf_x, buf_idx)), want_g, rtol=3e-2, atol=3e-2)

    def test_weighted_sum_cpu_validation_discovery_and_export(self) -> None:
        self.assertIn("vxpu::fp4_indexed_matvec_weighted_sum", plan.REGISTRY)
        self.assertIn("vxpu::fp4_indexed_matvec_weighted_sum", kernel_score.discover_scorable_ops())
        self.assertIs(kernel_check.find_inputs("vxpu::fp4_indexed_matvec_weighted_sum"), ws_op_mod.inputs)
        self.assertIs(kernel_check.find_active_bytes("vxpu::fp4_indexed_matvec_weighted_sum"), ws_op_mod.active_bytes)
        self.assertIs(
            worker_server.resolve_op("vxpu.fp4_indexed_matvec_weighted_sum.default"),
            torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default,
        )
        self.assertEqual(
            ws_op_mod.SCORE_SHAPES,
            ("1x1152->5120 e=384 k=6 residual", "8x1152->5120 e=384 k=6 residual"),
        )
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(1152, 32), (64, 4, 2, True))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(2304, 32), (64, 4, 2, False))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(1152, 16), (64, 2, 2, False))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(576, 32), (64, 2, 2, True))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(512, 16), (32, 2, 1, True))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(256, 32), (16, 2, 1, True))
        self.assertEqual(fp4_matvec_triton.select_weighted_sum_vec_tiles(2048, 2048), (64, 4, 2, True))
        self.assertIsNone(fp4_matvec_triton.select_weighted_sum_vec_tiles(170, 10))
        self.assertIsNone(fp4_matvec_triton.select_weighted_sum_vec_tiles(4096, 4096))

        def unfused_weighted_sum(
            x: torch.Tensor,
            w: torch.Tensor,
            s: torch.Tensor,
            idx: torch.Tensor,
            wt: torch.Tensor,
            res: torch.Tensor | None,
        ) -> torch.Tensor:
            m = idx.shape[0]
            top_k = idx.shape[1]
            x3 = x.reshape(m, top_k, x.shape[-1])
            mv = _naive_unpack_bmm(x3.to(torch.bfloat16), w, s, idx).to(torch.float32)
            out = (mv * wt.to(torch.float32).unsqueeze(-1)).sum(dim=1)
            if res is not None:
                out = out + res.to(torch.float32)
            return out.to(x.dtype)

        for spec in (
            "1x128->96 e=12 k=6",
            "1x128->96 e=12 k=6 residual",
            "4x128->96 e=12 k=6 residual wt_bf16 int8 e8m0",
            "4x128->96 e=12 k=4 float16 residual",
            "20x64->48 e=8 k=4 residual",
            "0x64->48 e=8 k=4 residual",
        ):
            args = ws_op_mod.inputs(spec, device="cpu", seed=411)
            got = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(*args))
            self.assertEqual(tuple(got.shape), (args[3].shape[0], args[1].shape[1]))
            self.assertEqual(got.dtype, args[0].dtype)
            if args[3].shape[0] > 0:
                want = unfused_weighted_sum(*args)
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
                self.assertGreater(ws_op_mod.active_bytes(args, got), 0)
            else:
                self.assertEqual(ws_op_mod.active_bytes(args, got), 0)

        # Rank-2 [top_k, K] and rank-4 [B, S, top_k, K] activation layouts.
        x1, w1, s1, idx1, wt1, res1 = ws_op_mod.inputs("1x128->96 e=12 k=6 residual", device="cpu", seed=412)
        want1 = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(x1, w1, s1, idx1, wt1, res1))
        got_2d = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(x1.squeeze(0), w1, s1, idx1, wt1, res1))
        torch.testing.assert_close(got_2d, want1, rtol=0.0, atol=0.0)
        x4, w4, s4, idx4, wt4, res4 = ws_op_mod.inputs("4x128->96 e=12 k=6 residual", device="cpu", seed=413)
        want4 = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(x4, w4, s4, idx4, wt4, res4))
        got_4d = cast(
            torch.Tensor,
            ops.fp4_indexed_matvec_weighted_sum(x4.view(2, 2, 6, 128), w4, s4, idx4, wt4, res4),
        )
        torch.testing.assert_close(got_4d, want4, rtol=0.0, atol=0.0)

        # Validation rejects bad residual shape, expert_weights shape, and x dtype.
        assert res1 is not None
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_weighted_sum_args(x1, w1, s1, idx1, wt1, res1[:, :-1])
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_weighted_sum_args(x1, w1, s1, idx1, wt1[:, :-1], res1)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_indexed_matvec_weighted_sum_args(x1.float(), w1, s1, idx1, wt1, None)

        # kernel_check + export + CPU lowering with and without residual.
        res_chk = kernel_check.run_check(
            "vxpu::fp4_indexed_matvec_weighted_sum", "reference", "1x128->96 e=8 k=4 residual", device="cpu", repeat=1
        )
        self.assertTrue(res_chk.passed, res_chk)

        class _WSMod(torch.nn.Module):
            def __init__(self, pw: torch.Tensor, sc: torch.Tensor, use_res: bool) -> None:
                super().__init__()
                self.pw = torch.nn.Parameter(pw, requires_grad=False)
                self.sc = torch.nn.Parameter(sc, requires_grad=False)
                self.use_res = use_res

            def forward(
                self, act: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor, res: torch.Tensor
            ) -> torch.Tensor:
                r = res if self.use_res else None
                return cast(
                    torch.Tensor,
                    torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default(act, self.pw, self.sc, idx, wt, r),
                )

        for use_res in (False, True):
            mod = _WSMod(w1, s1, use_res)
            gm = torch.export.export(mod, (x1, idx1, wt1, res1)).module()
            lower.lower(gm, plan.Plan("cpu"))
            want_r = cast(
                torch.Tensor,
                ops.fp4_indexed_matvec_weighted_sum(x1, w1, s1, idx1, wt1, res1 if use_res else None),
            )
            torch.testing.assert_close(cast(torch.Tensor, gm(x1, idx1, wt1, res1)), want_r, rtol=1e-2, atol=1e-2)

    @testutil.requires_cuda_triton
    def test_gpu_triton_weighted_sum_matches_reference_and_unfused(self) -> None:
        ref = plan.reference_of("vxpu::fp4_indexed_matvec_weighted_sum")
        triton_impl = next(
            i for i in plan.REGISTRY["vxpu::fp4_indexed_matvec_weighted_sum"] if i.name == "gpu_triton"
        )
        assert ref is not None
        cases = (
            "1x1152->5120 e=64 k=6",
            "1x1152->5120 e=64 k=6 residual",
            "1x1152->5120 e=64 k=6 residual wt_bf16 int8 e8m0",
            "4x1152->5120 e=64 k=6 residual",
            "4x1152->5120 e=64 k=6",
            "1x576->5120 e=32 k=6 residual",
            "1x2304->1024 e=16 k=6 residual",
            "1x1152->256 e=16 k=6 bs=16 residual",
            "1x512->256 e=16 k=6 bs=16 residual",
            "1x1152->5120 e=32 k=6 float16 residual",
            "4x170->97 e=8 k=4 bs=10 residual",
            "1x2048->128 e=8 k=4 bs=2048 residual",
            "0x1152->5120 e=16 k=6 residual",
        )
        for idx_i, spec in enumerate(cases):
            args = ws_op_mod.inputs(spec, device="cuda", seed=500 + idx_i)
            got = cast(torch.Tensor, triton_impl.fn(*args))
            want = cast(torch.Tensor, ref.fn(*args))
            self.assertEqual(got.shape, want.shape, spec)
            self.assertEqual(got.dtype, want.dtype, spec)
            if args[3].shape[0] > 0:
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2, msg=spec)

        # Rank-2 [top_k, K], rank-4 [B, S, top_k, K], non-contiguous residual, and OOB int32 indices.
        x1, w1, s1, idx1, wt1, res1 = ws_op_mod.inputs("1x1152->5120 e=32 k=6 residual", device="cuda", seed=520)
        assert res1 is not None
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x1.squeeze(0), w1, s1, idx1, wt1, res1)),
            cast(torch.Tensor, ref.fn(x1, w1, s1, idx1, wt1, res1)),
            rtol=2e-2,
            atol=2e-2,
        )
        x4, w4, s4, _, wt4, res4 = ws_op_mod.inputs("4x256->192 e=16 k=6 residual", device="cuda", seed=521)
        oob = torch.tensor(
            [[-3, 0, 2, 2, 15, 99], [1, 3, 5, 7, 9, 11], [0, 0, 0, 0, 0, 0], [14, 15, 16, -1, 4, 8]],
            dtype=torch.int32,
            device="cuda",
        )
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x4.view(2, 2, 6, 256), w4, s4, oob, wt4, res4)),
            cast(torch.Tensor, ref.fn(x4, w4, s4, oob, wt4, res4)),
            rtol=2e-2,
            atol=2e-2,
        )

        # kernel_check verification on DeepSeek-V4.1-Flash down_proj shape.
        for spec in ("1x1152->5120 e=64 k=6 residual", "4x1152->5120 e=64 k=6"):
            chk = kernel_check.run_check(
                "vxpu::fp4_indexed_matvec_weighted_sum", "gpu_triton", spec, device="cuda", repeat=2
            )
            self.assertTrue(chk.passed, chk)

    @testutil.requires_cuda_triton
    def test_gpu_weighted_sum_compile_cuda_graph_and_lowering(self) -> None:
        x, w, s, idx, wt, res = ws_op_mod.inputs("1x1152->5120 e=64 k=6 residual int8 e8m0", device="cuda", seed=540)
        assert res is not None
        ref = plan.reference_of("vxpu::fp4_indexed_matvec_weighted_sum")
        assert ref is not None

        def fn_with_res(
            act: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor, residual: torch.Tensor
        ) -> torch.Tensor:
            return cast(
                torch.Tensor,
                torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default(act, w, s, expert_ids, weights, residual),
            )

        compiled = cast(Any, torch.compile(fn_with_res, mode="reduce-overhead"))
        for _ in range(3):
            step_x = torch.randn_like(x)
            step_idx = torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda")
            step_wt = torch.softmax(torch.randn_like(wt), dim=-1)
            step_res = torch.randn_like(res)
            want = cast(torch.Tensor, ref.fn(step_x, w, s, step_idx, step_wt, step_res))
            torch.testing.assert_close(
                cast(torch.Tensor, compiled(step_x, step_idx, step_wt, step_res)),
                want,
                rtol=2e-2,
                atol=2e-2,
            )

        # Explicit CUDA graph capture and replay (with and without residual).
        for use_res in (True, False):
            buf_x, buf_idx, buf_wt, buf_res = x.clone(), idx.clone(), wt.clone(), res.clone()
            r_in = buf_res if use_res else None
            _ = torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default(buf_x, w, s, buf_idx, buf_wt, r_in)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                buf_y = cast(
                    torch.Tensor,
                    torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default(buf_x, w, s, buf_idx, buf_wt, r_in),
                )
            buf_x.copy_(torch.randn_like(buf_x))
            buf_idx.copy_(torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda"))
            buf_wt.copy_(torch.softmax(torch.randn_like(buf_wt), dim=-1))
            if use_res:
                buf_res.copy_(torch.randn_like(buf_res))
            g.replay()
            torch.cuda.synchronize()
            want_g = cast(torch.Tensor, ref.fn(buf_x, w, s, buf_idx, buf_wt, buf_res if use_res else None))
            torch.testing.assert_close(buf_y, want_g, rtol=2e-2, atol=2e-2)

        # Export + vxpu.lower lowering to vxpu_triton::fp4_indexed_matvec_weighted_sum.
        class _WSModule(torch.nn.Module):
            def __init__(self, pw: torch.Tensor, sc: torch.Tensor) -> None:
                super().__init__()
                self.pw = torch.nn.Parameter(pw, requires_grad=False)
                self.sc = torch.nn.Parameter(sc, requires_grad=False)

            def forward(
                self, act: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor, residual: torch.Tensor
            ) -> torch.Tensor:
                return cast(
                    torch.Tensor,
                    torch.ops.vxpu.fp4_indexed_matvec_weighted_sum.default(
                        act, self.pw, self.sc, expert_ids, weights, residual
                    ),
                )

        gm = torch.export.export(_WSModule(w, s), (x, idx, wt, res)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.fp4_indexed_matvec_weighted_sum", gm.code)
        want_l = cast(torch.Tensor, ref.fn(x, w, s, idx, wt, res))
        torch.testing.assert_close(cast(torch.Tensor, gm(x, idx, wt, res)), want_l, rtol=2e-2, atol=2e-2)

    @staticmethod
    def _build_shared_expert_overlap_inputs(
        device: str,
        *,
        m: int,
        hidden: int,
        sh_inter: int,
        routed_inter: int,
        num_experts: int,
        top_k: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x, sh_gu_w, sh_gu_s, _, _, _, _ = fp8_block_swiglu_mod.inputs(
            f"{m}x{hidden}->{2 * sh_inter} bn=32 bk=32 limit=10", device=device, seed=610
        )
        _, sh_dn_w, sh_dn_s, _, _, _ = fp8_block_mod.inputs(
            f"{m}x{sh_inter}->{hidden} bn=32 bk=32", device=device, seed=611
        )
        _, r_gu_w, r_gu_s, idx, _ = swiglu_op_mod.inputs(
            f"{m}x{hidden}->{2 * routed_inter} e={num_experts} k={top_k} limit=10",
            device=device,
            seed=612,
        )
        _, r_dn_w, r_dn_s, _, wt, _ = ws_op_mod.inputs(
            f"{m}x{routed_inter}->{hidden} e={num_experts} k={top_k}",
            device=device,
            seed=613,
        )
        return x, idx, wt, sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s

    def test_shared_expert_side_stream_cpu_and_fake(self) -> None:
        x, idx, wt, sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s = (
            self._build_shared_expert_overlap_inputs(
                "cpu", m=1, hidden=128, sh_inter=64, routed_inter=64, num_experts=8, top_k=2
            )
        )
        mod_seq = _SharedExpertOverlapModule(sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s, False)
        mod_side = _SharedExpertOverlapModule(sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s, True)

        want = mod_seq(x, idx, wt)
        got = mod_side(x, idx, wt)
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

        # Verify side_stream_context and wait_side_stream are invoked only when enabled.
        events: list[str] = []

        @contextlib.contextmanager
        def _trace_side(device: torch.device, *, fork: bool = True) -> Any:
            events.append(f"enter({device.type},fork={fork})")
            yield None
            events.append(f"exit({device.type})")

        def _trace_wait(device: torch.device) -> None:
            events.append(f"wait({device.type})")

        with (
            mock.patch.object(ops, "side_stream_context", side_effect=_trace_side),
            mock.patch("vxpu.kernels.fp8_block_linear.reference.side_stream_context", side_effect=_trace_side),
            mock.patch.object(_triton_util, "wait_side_stream", side_effect=_trace_wait),
        ):
            _ = mod_seq(x, idx, wt)
            self.assertEqual(events, [])
            _ = mod_side(x, idx, wt)
            self.assertEqual(
                events,
                ["enter(cpu,fork=True)", "exit(cpu)", "enter(cpu,fork=True)", "exit(cpu)", "wait(cpu)"],
            )

        # Verify default-omitted trailing flags remain backwards compatible.
        sh_mid_def = cast(torch.Tensor, ops.fp8_block_linear_swiglu(x, sh_gu_w, sh_gu_s, None, 32, 32, 10.0))
        sh_out_def = cast(torch.Tensor, ops.fp8_block_linear(sh_mid_def, sh_dn_w, sh_dn_s, None, 32, 32))
        routed_def = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(x, r_gu_w, r_gu_s, idx, 10.0))
        out_def = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(routed_def, r_dn_w, r_dn_s, idx, wt, sh_out_def))
        torch.testing.assert_close(out_def, want, atol=0.0, rtol=0.0)

        with FakeTensorMode() as mode:
            fx, fidx, fwt = mode.from_tensor(x), mode.from_tensor(idx), mode.from_tensor(wt)
            fsh_gu_w, fsh_gu_s = mode.from_tensor(sh_gu_w), mode.from_tensor(sh_gu_s)
            fsh_dn_w, fsh_dn_s = mode.from_tensor(sh_dn_w), mode.from_tensor(sh_dn_s)
            fr_gu_w, fr_gu_s = mode.from_tensor(r_gu_w), mode.from_tensor(r_gu_s)
            fr_dn_w, fr_dn_s = mode.from_tensor(r_dn_w), mode.from_tensor(r_dn_s)
            f_mid = cast(torch.Tensor, ops.fp8_block_linear_swiglu(fx, fsh_gu_w, fsh_gu_s, None, 32, 32, 10.0, True))
            f_sh = cast(torch.Tensor, ops.fp8_block_linear(f_mid, fsh_dn_w, fsh_dn_s, None, 32, 32, True))
            f_rt = cast(torch.Tensor, ops.fp4_indexed_matvec_swiglu(fx, fr_gu_w, fr_gu_s, fidx, 10.0))
            f_out = cast(torch.Tensor, ops.fp4_indexed_matvec_weighted_sum(f_rt, fr_dn_w, fr_dn_s, fidx, fwt, f_sh, True))
            self.assertEqual(tuple(f_out.shape), tuple(x.shape))
            self.assertEqual(f_out.dtype, x.dtype)

        gm = torch.export.export(mod_side, (x, idx, wt)).module()
        lower.lower(gm, plan.Plan("cpu"))
        torch.testing.assert_close(cast(torch.Tensor, gm(x, idx, wt)), want, atol=0.0, rtol=0.0)

    @testutil.requires_cuda_triton
    def test_gpu_shared_expert_side_stream_overlap_cudagraph_and_compile(self) -> None:
        x, idx, wt, sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s = (
            self._build_shared_expert_overlap_inputs(
                "cuda", m=1, hidden=5120, sh_inter=576, routed_inter=1152, num_experts=32, top_k=6
            )
        )
        seq_mod = _SharedExpertOverlapModule(sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s, False)
        side_mod = _SharedExpertOverlapModule(sh_gu_w, sh_gu_s, sh_dn_w, sh_dn_s, r_gu_w, r_gu_s, r_dn_w, r_dn_s, True)

        want = seq_mod(x, idx, wt)
        got = side_mod(x, idx, wt)
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

        # Also verify M > 1 fallback SwiGLU path inside side_stream_context.
        x4 = x.repeat(4, 1) * torch.linspace(0.7, 1.3, 4, device="cuda", dtype=x.dtype).unsqueeze(1)
        idx4 = idx.repeat(4, 1)
        wt4 = wt.repeat(4, 1)
        torch.testing.assert_close(side_mod(x4, idx4, wt4), seq_mod(x4, idx4, wt4), atol=0.0, rtol=0.0)

        # Manual CUDA Graph capture/replay with side-stream fork/join inside capture.
        buf_x, buf_idx, buf_wt = x.clone(), idx.clone(), wt.clone()
        _ = side_mod(buf_x, buf_idx, buf_wt)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = side_mod(buf_x, buf_idx, buf_wt)
        for step in range(3):
            step_x = x * (1.0 + 0.1 * step)
            step_idx = (idx + step) % 32
            step_wt = torch.softmax(wt + 0.1 * step, dim=-1)
            buf_x.copy_(step_x)
            buf_idx.copy_(step_idx)
            buf_wt.copy_(step_wt)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(cg_out, seq_mod(step_x, step_idx, step_wt), atol=0.0, rtol=0.0)

        # torch.compile(mode="reduce-overhead") across changing inputs.
        try:
            compiled: Any = torch.compile(side_mod, mode="reduce-overhead", fullgraph=True)
            for step in range(4):
                step_x = x * (1.0 - 0.05 * step)
                step_idx = (idx + 2 * step) % 32
                step_wt = torch.softmax(wt - 0.05 * step, dim=-1)
                ref_out = seq_mod(step_x, step_idx, step_wt)
                torch.compiler.cudagraph_mark_step_begin()
                out = cast(torch.Tensor, compiled(step_x, step_idx, step_wt))
                torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
        finally:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]

        # Export + vxpu.lower lowering preserves side-stream flags and exact parity.
        gm = torch.export.export(side_mod, (x, idx, wt)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.fp4_indexed_matvec_weighted_sum", gm.code)
        if torch.cuda.get_device_capability(x.device) >= (8, 9):
            self.assertIn("vxpu_triton.fp8_block_linear_swiglu", gm.code)
            self.assertIn("vxpu_triton.fp8_block_linear", gm.code)
        torch.testing.assert_close(cast(torch.Tensor, gm(x, idx, wt)), want, atol=0.0, rtol=0.0)


class _SharedExpertOverlapModule(torch.nn.Module):
    """Runs FP8 shared expert on the side stream concurrently with FP4 routed experts."""

    def __init__(
        self,
        sh_gu_w: torch.Tensor,
        sh_gu_s: torch.Tensor,
        sh_dn_w: torch.Tensor,
        sh_dn_s: torch.Tensor,
        r_gu_w: torch.Tensor,
        r_gu_s: torch.Tensor,
        r_dn_w: torch.Tensor,
        r_dn_s: torch.Tensor,
        use_side: bool,
    ) -> None:
        super().__init__()
        self.register_buffer("sh_gu_w", sh_gu_w)
        self.register_buffer("sh_gu_s", sh_gu_s)
        self.register_buffer("sh_dn_w", sh_dn_w)
        self.register_buffer("sh_dn_s", sh_dn_s)
        self.register_buffer("r_gu_w", r_gu_w)
        self.register_buffer("r_gu_s", r_gu_s)
        self.register_buffer("r_dn_w", r_dn_w)
        self.register_buffer("r_dn_s", r_dn_s)
        self.use_side = use_side

    def forward(self, x: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        sh_mid = cast(
            torch.Tensor,
            ops.fp8_block_linear_swiglu(x, self.sh_gu_w, self.sh_gu_s, None, 32, 32, 10.0, self.use_side),
        )
        sh_out = cast(
            torch.Tensor,
            ops.fp8_block_linear(sh_mid, self.sh_dn_w, self.sh_dn_s, None, 32, 32, self.use_side),
        )
        routed_mid = cast(
            torch.Tensor,
            ops.fp4_indexed_matvec_swiglu(x, self.r_gu_w, self.r_gu_s, idx, 10.0),
        )
        return cast(
            torch.Tensor,
            ops.fp4_indexed_matvec_weighted_sum(
                routed_mid, self.r_dn_w, self.r_dn_s, idx, wt, sh_out, self.use_side
            ),
        )


if __name__ == "__main__":
    unittest.main()
