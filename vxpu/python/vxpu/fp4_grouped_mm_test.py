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

"""Unit and GPU tests for vxpu::fp4_grouped_mm (reference and Triton CUDA)."""

from collections.abc import Callable
from typing import Any, cast
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from . import lower, ops, plan, testutil, worker_server
from .kernels import fp4_grouped_mm as op_mod
from .kernels.fp4_grouped_mm import gpu_triton as triton_mod
from .kernels.fp4_grouped_mm import reference as ref_mod
from .models import layers

_GROUPED_MM = cast(Callable[..., torch.Tensor], getattr(F, "grouped_mm"))


def _dequant_grouped_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    scale_inv: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Computes baseline layers.dequantize_fp4 + grouped matmul (F.grouped_mm on CUDA)."""
    m = x.shape[0]
    n = w.shape[1]
    if m == 0:
        return x.new_empty((0, n))
    offs_list = [int(v.item()) for v in offs.to(device="cpu", dtype=torch.int64)]
    if x.is_cuda and offs_list[-1] == m and all(
        0 <= offs_list[i] <= m and (i == 0 or offs_list[i] >= offs_list[i - 1])
        for i in range(len(offs_list))
    ):
        w_deq = layers.dequantize_fp4(w, scale_inv, x.dtype)
        return _GROUPED_MM(x, w_deq.transpose(1, 2), offs=offs)

    w_f32 = layers.dequantize_fp4(w, scale_inv, torch.float32)
    out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    prev = 0
    for e, raw_end in enumerate(offs_list):
        end = min(max(raw_end, prev), m)
        if end > prev:
            out[prev:end] = x[prev:end].to(torch.float32) @ w_f32[e].t()
        prev = end
    return out.to(x.dtype)


def _make_inputs(
    m: int,
    k: int,
    n: int,
    offs_list: list[int],
    block_size: int,
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Creates deterministic packed FP4 grouped matmul tensors with explicit offsets."""
    e = len(offs_list)
    num_blocks = k // block_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.25).to(device=device, dtype=x_dtype)
    w = torch.randint(0, 256, (e, n, k // 2), generator=gen, dtype=torch.uint8).view(w_dtype).to(device)
    if scale_dtype == torch.float8_e8m0fnu:
        scale_inv = (
            torch.randint(120, 127, (e, n, num_blocks), generator=gen, dtype=torch.uint8)
            .view(torch.float8_e8m0fnu)
            .to(device)
        )
    else:
        scale_inv = torch.empty((e, n, num_blocks), dtype=torch.float32).uniform_(
            0.02, 0.25, generator=gen
        ).to(device=device, dtype=scale_dtype)
    offs = torch.tensor(offs_list, dtype=torch.int32, device=device)
    return x, w, scale_inv, offs


class _FP4GroupedMMModule(torch.nn.Module):
    """Minimal module calling vxpu::fp4_grouped_mm for export and lowering checks."""

    def __init__(self, w: torch.Tensor, scale_inv: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w", w)
        self.register_buffer("scale_inv", scale_inv)

    def forward(self, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, ops.fp4_grouped_mm(x, self.w, self.scale_inv, offs))


class FP4GroupedMMTest(unittest.TestCase):
    """Verifies registration, reference, validation, Triton numerics, and compile/CUDA graph safety."""

    def test_registration_worker_resolve_meta_export_and_active_bytes(self) -> None:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::fp4_grouped_mm"]}
        self.assertIn("gpu_triton", impls)
        self.assertIn("reference", impls)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertTrue(impls["reference"].lowerable)
        self.assertIn("fp4_grouped_mm", dir(ops))

        resolved = worker_server.resolve_op("vxpu.fp4_grouped_mm.default")
        self.assertIs(resolved, torch.ops.vxpu.fp4_grouped_mm.default)

        for x_dtype in (torch.bfloat16, torch.float16):
            spec = f"12x128->64 e=6 {str(x_dtype).removeprefix('torch.')}"
            x, w, s, offs = op_mod.inputs(spec, device="cpu", seed=1)
            out_meta = cast(
                torch.Tensor,
                ops.fp4_grouped_mm(x.to("meta"), w.to("meta"), s.to("meta"), offs.to("meta")),
            )
            self.assertTrue(out_meta.is_meta)
            self.assertEqual(out_meta.shape, (12, 64))
            self.assertEqual(out_meta.dtype, x_dtype)

        x, w, s, offs = op_mod.inputs("12x128->64 e=6", device="cpu", seed=2)
        mod = _FP4GroupedMMModule(w, s)
        ep = torch.export.export(mod, (x, offs))
        got = cast(torch.Tensor, ep.module()(x, offs))
        want = cast(torch.Tensor, ops.fp4_grouped_mm(x, w, s, offs))
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        # Active bytes counts only active experts and clamps out-of-range offsets.
        offs_sparse = torch.tensor([0, 4, 4, 12, 12, 12], dtype=torch.int32)
        offs_oob = torch.tensor([0, 4, 4, 20, 30, 40], dtype=torch.int32)
        per_expert = 64 * 64 * 1 + 64 * 4 * 1
        expected = x.numel() * 2 + offs_sparse.numel() * 4 + want.numel() * 2 + 2 * per_expert
        self.assertEqual(op_mod.active_bytes((x, w, s, offs_sparse), want), expected)
        self.assertEqual(op_mod.active_bytes((x, w, s, offs_oob), want), expected)

    def test_reference_cpu_parity_and_skips_unused_experts(self) -> None:
        ref = plan.reference_of("vxpu::fp4_grouped_mm")
        assert ref is not None

        cases = (
            (19, 128, 96, [0, 5, 5, 13, 13, 19], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 1),
            (19, 128, 96, [0, 5, 5, 13, 13, 19], 32, torch.float16, torch.int8, torch.float8_e8m0fnu, 2),
            (11, 64, 37, [3, 3, 11, 11], 16, torch.bfloat16, torch.int8, torch.float32, 3),
            (11, 64, 37, [3, 3, 11, 11], 16, torch.float16, torch.uint8, torch.bfloat16, 4),
            (14, 170, 53, [0, 0, 7, 10], 10, torch.bfloat16, torch.int8, torch.float32, 5),
            (8, 64, 33, [0, 4, 4, 8], 1, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 6),
            (8, 128, 48, [0, 3, 8, 8], 128, torch.float16, torch.int8, torch.float8_e8m0fnu, 7),
            (6, 64, 32, [0, 0, 0, 0], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 8),
            (0, 128, 64, [0, 0, 0, 0], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 9),
        )
        for m, k, n, offs_list, bs, x_dt, w_dt, s_dt, seed in cases:
            with self.subTest(m=m, k=k, n=n, bs=bs, x_dt=x_dt, w_dt=w_dt, s_dt=s_dt):
                x, w, s, offs = _make_inputs(m, k, n, offs_list, bs, x_dt, w_dt, s_dt, "cpu", seed=seed)
                want = _dequant_grouped_mm(x, w, s, offs)
                got_op = cast(torch.Tensor, torch.ops.vxpu.fp4_grouped_mm.default(x, w, s, offs))
                got_traced = cast(torch.Tensor, ref.fn(x, w, s, offs, tk=object()))
                self.assertEqual(got_op.shape, (m, n))
                self.assertEqual(got_op.dtype, x_dt)
                torch.testing.assert_close(got_op, want, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(got_traced, want, rtol=1e-2, atol=1e-2)

        # Non-monotonic and exceeding offsets clamp to [prev, M] on CPU.
        x, w, s, offs = _make_inputs(
            10, 64, 32, [4, 2, 15, 20], 32, torch.bfloat16, torch.int8, torch.float8_e8m0fnu, "cpu", seed=41
        )
        got = cast(torch.Tensor, torch.ops.vxpu.fp4_grouped_mm.default(x, w, s, offs))
        torch.testing.assert_close(got, _dequant_grouped_mm(x, w, s, offs), rtol=1e-2, atol=1e-2)

        # Eager CPU reference must only unpack active experts (2 of 8 here).
        x_sp, w_sp, s_sp, offs_sp = _make_inputs(
            10,
            64,
            32,
            [0, 0, 4, 4, 4, 10, 10, 10],
            32,
            torch.bfloat16,
            torch.uint8,
            torch.float8_e8m0fnu,
            "cpu",
            seed=42,
        )
        unpack_fn = cast(Callable[[torch.Tensor, torch.Tensor], torch.Tensor], getattr(ref_mod, "_unpack_fp4_f32"))
        with mock.patch.object(ref_mod, "_unpack_fp4_f32", wraps=unpack_fn) as spy:
            got_sp = cast(torch.Tensor, ops.fp4_grouped_mm(x_sp, w_sp, s_sp, offs_sp))
            self.assertEqual(spy.call_count, 2)
        torch.testing.assert_close(got_sp, _dequant_grouped_mm(x_sp, w_sp, s_sp, offs_sp), rtol=1e-2, atol=1e-2)

    def test_dynamic_m_lowering_and_cpu_torch_compile(self) -> None:
        x, w, s, offs = _make_inputs(
            10, 64, 32, [0, 4, 4, 10], 32, torch.bfloat16, torch.int8, torch.float8_e8m0fnu, "cpu", seed=21
        )
        mod = _FP4GroupedMMModule(w, s)
        m_dim = torch.export.Dim("m", min=2, max=64)
        ep = torch.export.export(mod, (x, offs), dynamic_shapes=({0: m_dim}, None))
        gm = ep.module()

        rep = lower.lower(gm, plan.Plan("cpu"), write_record=False)
        self.assertEqual(rep["vxpu::fp4_grouped_mm"]["lowered"]["reference"], 1)

        # Lowered reference must unpack one 2D expert at a time, never materializing [E, N, K] or [M, N, K].
        for node in gm.graph.nodes:
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor) and val.ndim >= 3:
                self.assertNotEqual(tuple(val.shape), (4, 32, 64))
                self.assertTrue(all(type(d) is int for d in val.shape), f"unexpected M-sized 3D tensor: {val.shape}")

        x2, _, _, offs2 = _make_inputs(
            17, 64, 32, [3, 3, 11, 17], 32, torch.bfloat16, torch.int8, torch.float8_e8m0fnu, "cpu", seed=22
        )
        torch.testing.assert_close(
            cast(torch.Tensor, gm(x2, offs2)), _dequant_grouped_mm(x2, w, s, offs2), rtol=1e-2, atol=1e-2
        )

        # Direct torch.compile on CPU over the custom op.
        compiled = cast(Any, torch.compile(mod))
        torch.testing.assert_close(
            cast(torch.Tensor, compiled(x, offs)), _dequant_grouped_mm(x, w, s, offs), rtol=1e-2, atol=1e-2
        )

    def test_validation_and_context_round_trip(self) -> None:
        x, w, s, offs = op_mod.inputs("8x64->32 e=4", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x.unsqueeze(0), w, s, offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x.to(torch.float32), w, s, offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w.to(torch.bfloat16), s, offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, s.to(torch.float16), offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, s, offs.to(torch.int64))
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, s, offs.unsqueeze(0))
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, s, offs[:-1])
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x[:, :-2], w, s, offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, s[:, :-1, :], offs)
        with self.assertRaises(ValueError):
            op_mod.validate_fp4_grouped_mm_args(x, w, torch.ones((4, 32, 3), dtype=torch.float32), offs)
        for bad_spec in (
            "8x63->32 e=4 bs=1",
            "8x64->32 e=4 bs=12",
            "8x64->32 e=4 uint8 int8",
            "8x64->32 e=4 e8m0 float32",
            "8x64->32 e=4 float16 bfloat16",
            "8x64->32 e=4 bogus",
        ):
            with self.assertRaises(ValueError):
                op_mod.inputs(bad_spec, device="cpu", seed=5)

        for spec, want_key, want_x_dt, want_w_dt, want_s_dt, want_bs in (
            ("8x64->32 e=4", "8x64->32 e=4 bs=32", torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 32),
            (
                "8x64->32 e=4 bs=16 float16 int8 scale=bfloat16",
                "8x64->32 e=4 bs=16",
                torch.float16,
                torch.int8,
                torch.bfloat16,
                16,
            ),
        ):
            tx, tw, ts, toffs = op_mod.inputs(spec, device="cpu", seed=3)
            dev, key, ctx = ops.context("vxpu::fp4_grouped_mm", tx, tw, ts, toffs)
            self.assertEqual(
                (dev, key, ctx),
                (
                    "cpu",
                    want_key,
                    {
                        "dtype": want_x_dt,
                        "weight_dtype": want_w_dt,
                        "scale_dtype": want_s_dt,
                        "block_size": want_bs,
                        "rows": 8,
                    },
                ),
            )
            tx2, tw2, ts2, toffs2 = op_mod.inputs(key, device="cpu", seed=3)
            self.assertEqual((tx2.shape, tw2.shape, ts2.shape, toffs2.shape), (tx.shape, tw.shape, ts.shape, toffs.shape))

    def test_select_tile_config_multi_scale_k_and_scheduling(self) -> None:
        select_cfg = cast(
            Callable[..., tuple[int, int, int, int, int, int, bool]],
            getattr(triton_mod, "_select_tile_config"),
        )
        # DeepSeek-V4.1-Flash MoE prefill (small avg_m, block_size=32) picks wide BLOCK_K > block_size
        # and direct 2D expert scheduling.
        bm, bn, bk, scale_mode, warps, stages, direct = select_cfg(
            768, 384, 4608, 5120, 32, 1, torch.bfloat16
        )
        self.assertEqual((bm, bn, bk, scale_mode, warps, stages, direct), (16, 128, 256, 0, 4, 3, True))
        self.assertGreater(bk, 32)

        # Dynamic M on wide-E models also selects direct expert scheduling and multi-scale BLOCK_K.
        dyn_cfg = select_cfg(object(), 384, 5120, 2304, 32, 1, torch.bfloat16)
        self.assertEqual(dyn_cfg, (16, 128, 256, 0, 4, 3, True))

        # Large avg_m uses persistent scheduling with BLOCK_M=64 and BLOCK_K=128 > block_size.
        large_cfg = select_cfg(4096, 64, 2304, 5120, 32, 1, torch.bfloat16)
        self.assertEqual(large_cfg, (64, 64, 128, 0, 4, 2, False))

        # E >= 65535 exceeds CUDA gridDim.y (e + 1 > 65535) and falls back to the 1D persistent grid.
        self.assertTrue(select_cfg(65534, 65534, 64, 256, 32, 1, torch.bfloat16)[6])
        self.assertFalse(select_cfg(65535, 65535, 64, 256, 32, 1, torch.bfloat16)[6])
        self.assertFalse(select_cfg(object(), 65535, 64, 256, 32, 1, torch.bfloat16)[6])

        # Float16 keeps post-dot float32 scaling (SCALE_MODE=1) for block_size=16/32/64 and
        # float32 fallback (SCALE_MODE=2) for unaligned block sizes.
        self.assertEqual(select_cfg(64, 8, 128, 256, 32, 1, torch.float16)[2:4], (32, 1))
        self.assertEqual(select_cfg(64, 8, 128, 256, 16, 1, torch.float16)[2:4], (16, 1))
        self.assertEqual(select_cfg(64, 8, 128, 256, 64, 1, torch.float16)[2:4], (64, 1))
        self.assertEqual(select_cfg(35, 4, 97, 170, 10, 4, torch.float16)[3], 2)

        # Aligned block_size >= BLOCK_K uses single-scale mode; unaligned block_size falls back to mode 2.
        self.assertEqual(select_cfg(43, 5, 109, 256, 256, 1, torch.bfloat16)[3], 1)
        self.assertEqual(select_cfg(35, 4, 97, 170, 10, 4, torch.bfloat16)[3], 2)

    @testutil.requires_cuda_triton
    def test_gpu_triton_matches_dequant_grouped_mm_and_reference(self) -> None:
        ref = plan.reference_of("vxpu::fp4_grouped_mm")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fp4_grouped_mm"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            (64, 256, 128, [0, 17, 17, 33, 64, 64], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 10),
            (64, 256, 128, [0, 17, 17, 33, 64, 64], 32, torch.float16, torch.int8, torch.float8_e8m0fnu, 11),
            # Multi-scale-block K-tiling (BLOCK_K=256 > block_size=32, wide BLOCK_N=128, direct expert).
            (
                37,
                512,
                640,
                [0, 5, 5, 11, 19, 19, 28, 37],
                32,
                torch.bfloat16,
                torch.uint8,
                torch.float8_e8m0fnu,
                19,
            ),
            (
                37,
                512,
                640,
                [0, 5, 5, 11, 19, 19, 28, 37],
                32,
                torch.float16,
                torch.int8,
                torch.float32,
                20,
            ),
            # Large avg_m persistent path with multi-scale-block K-tiling (BLOCK_M=64, BLOCK_K=128 > 32).
            (160, 512, 256, [0, 45, 90, 160], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 22),
            (95, 256, 192, [1, 1, 20, 20, 20, 77, 95, 95], 16, torch.bfloat16, torch.int8, torch.float32, 12),
            (95, 256, 192, [1, 1, 20, 20, 20, 77, 95, 95], 64, torch.float16, torch.uint8, torch.bfloat16, 13),
            (43, 256, 109, [0, 0, 11, 29, 43], 256, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 14),
            # Unaligned non-power-of-two block sizes + trailing rows past offs[-1].
            (35, 170, 97, [0, 13, 13, 27], 10, torch.bfloat16, torch.int8, torch.float32, 15),
            (17, 64, 33, [0, 7, 7, 17], 1, torch.float16, torch.uint8, torch.float8_e8m0fnu, 16),
            # All experts empty.
            (16, 128, 64, [0, 0, 0, 0], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 17),
            # M = 0.
            (0, 128, 64, [0, 0, 0, 0], 32, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 18),
        )
        for m, k, n, offs_list, bs, x_dt, w_dt, s_dt, seed in cases:
            with self.subTest(m=m, k=k, n=n, bs=bs, x_dt=x_dt, w_dt=w_dt, s_dt=s_dt):
                x, w, s, offs = _make_inputs(m, k, n, offs_list, bs, x_dt, w_dt, s_dt, "cuda", seed=seed)
                want_grouped = _dequant_grouped_mm(x, w, s, offs)
                want_ref = cast(torch.Tensor, ref.fn(x, w, s, offs))
                got = cast(torch.Tensor, triton_impl.fn(x, w, s, offs))
                self.assertEqual(got.shape, (m, n))
                self.assertEqual(got.dtype, x_dt)
                tol = 2e-2 if x_dt == torch.float16 else 3e-2
                torch.testing.assert_close(got, want_grouped, rtol=tol, atol=tol)
                torch.testing.assert_close(got, want_ref, rtol=tol, atol=tol)

                dispatched = cast(torch.Tensor, torch.ops.vxpu.fp4_grouped_mm.default(x, w, s, offs))
                torch.testing.assert_close(dispatched, got, rtol=0.0, atol=0.0)

        # Wide K=2304 multi-scale-block K-tiling (BLOCK_K=256 > block_size=32) against
        # layers.dequantize_fp4 + F.grouped_mm and the float32 reference.
        select_cfg = cast(
            Callable[..., tuple[int, int, int, int, int, int, bool]],
            getattr(triton_mod, "_select_tile_config"),
        )
        for x_dt, w_dt, s_dt, seed in (
            (torch.bfloat16, torch.uint8, torch.float8_e8m0fnu, 21),
            (torch.float16, torch.int8, torch.float8_e8m0fnu, 23),
        ):
            with self.subTest(k=2304, bs=32, x_dt=x_dt, w_dt=w_dt, s_dt=s_dt):
                offs_2304 = [0, 4, 4, 12, 12, 19, 23, 23, 31, 31, 40, 40, 48, 55, 55, 61]
                x, w, s, offs = _make_inputs(61, 2304, 640, offs_2304, 32, x_dt, w_dt, s_dt, "cuda", seed=seed)
                x = (x.float() * 0.25).to(x_dt)
                cfg = select_cfg(61, 16, 640, 2304, 32, s.element_size(), x_dt)
                if x_dt == torch.bfloat16:
                    self.assertGreater(cfg[2], 32)
                    self.assertEqual(cfg[3], 0)
                else:
                    self.assertEqual(cfg[2:4], (32, 1))
                got = cast(torch.Tensor, triton_impl.fn(x, w, s, offs))
                tol = 2e-2 if x_dt == torch.float16 else 3e-2
                torch.testing.assert_close(got, _dequant_grouped_mm(x, w, s, offs), rtol=tol, atol=tol)
                torch.testing.assert_close(got, cast(torch.Tensor, ref.fn(x, w, s, offs)), rtol=tol, atol=tol)

        # Float16 dynamic range: scales outside float16's 5-bit exponent range (<= 2^-25 and >= 2^16,
        # plus 16384.0 * 6.0 > 65504 with zero nibbles/activations) must match the float32 reference
        # without underflowing to zero or overflowing to NaN across aligned (32, 16) and unaligned (10) blocks.
        for k_ext, bs_ext in ((256, 32), (256, 16), (170, 10)):
            with self.subTest(float16_extreme_scales=True, k=k_ext, bs=bs_ext):
                num_blocks = k_ext // bs_ext
                # Row 0: large activation (1e4) paired with tiny UE8M0 scale e=100 (2^-27).
                # Row 1: zero activation paired with huge UE8M0 scale e=143 (2^16 = 65536).
                # Row 2: tiny activation (2^-13) paired with huge UE8M0 scale e=143 and zero nibbles.
                x_ext = torch.zeros((3, k_ext), dtype=torch.float16, device="cuda")
                x_ext[0, :bs_ext] = 10000.0
                x_ext[2, :bs_ext] = 2.0**-13
                # Pack E2M1 code 6 (4.0) in low nibble and code 0 (0.0) in high nibble, plus code 7 (6.0).
                w_ext = torch.zeros((1, 4, k_ext // 2), dtype=torch.uint8, device="cuda")
                w_ext[0, 0, : bs_ext // 2] = 0x06  # lo=4.0, hi=0.0
                w_ext[0, 1, : bs_ext // 2] = 0x07  # lo=6.0, hi=0.0
                w_ext[0, 2, : bs_ext // 2] = 0x66  # lo=4.0, hi=4.0
                w_ext[0, 3, : bs_ext // 2] = 0x70  # lo=0.0, hi=6.0
                offs_ext = torch.tensor([3], dtype=torch.int32, device="cuda")

                s_small = torch.full((1, 4, num_blocks), 100, dtype=torch.uint8, device="cuda").view(
                    torch.float8_e8m0fnu
                )
                got_small = cast(torch.Tensor, triton_impl.fn(x_ext, w_ext, s_small, offs_ext))
                want_small = cast(torch.Tensor, ref.fn(x_ext, w_ext, s_small, offs_ext))
                self.assertTrue(torch.isfinite(got_small).all())
                self.assertGreater(float(got_small[0, 0].item()), 0.0)
                torch.testing.assert_close(got_small, want_small, rtol=1e-2, atol=1e-4)

                s_large_e8m0 = torch.full((1, 4, num_blocks), 143, dtype=torch.uint8, device="cuda").view(
                    torch.float8_e8m0fnu
                )
                got_large = cast(torch.Tensor, triton_impl.fn(x_ext[1:], w_ext, s_large_e8m0, torch.tensor([2], dtype=torch.int32, device="cuda")))
                want_large = cast(torch.Tensor, ref.fn(x_ext[1:], w_ext, s_large_e8m0, torch.tensor([2], dtype=torch.int32, device="cuda")))
                self.assertTrue(torch.isfinite(got_large).all())
                torch.testing.assert_close(got_large, want_large, rtol=1e-2, atol=1e-2)

                s_large_f32 = torch.full((1, 4, num_blocks), 16384.0, dtype=torch.float32, device="cuda")
                got_f32 = cast(torch.Tensor, triton_impl.fn(x_ext[1:], w_ext, s_large_f32, torch.tensor([2], dtype=torch.int32, device="cuda")))
                want_f32 = cast(torch.Tensor, ref.fn(x_ext[1:], w_ext, s_large_f32, torch.tensor([2], dtype=torch.int32, device="cuda")))
                self.assertTrue(torch.isfinite(got_f32).all())
                torch.testing.assert_close(got_f32, want_f32, rtol=1e-2, atol=1e-2)

        # Realistic DeepSeek-V4.1-Flash prefill shapes with 384 experts and sparse groups.
        # Full-bank layers.dequantize_fp4 exceeds 22 GiB L4 HBM for 384 experts, so compare
        # against the per-expert reference and verify peak HBM stays well below unpacked size.
        for seed, shape in enumerate(op_mod.SCORE_SHAPES):
            x, w, s, offs = op_mod.inputs(shape, device="cuda", seed=seed + 50)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            got = cast(torch.Tensor, torch.ops.vxpu.fp4_grouped_mm.default(x, w, s, offs))
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated() - base_alloc
            unpacked_bytes = w.shape[0] * w.shape[1] * (w.shape[2] * 2) * x.element_size()
            self.assertLess(peak_delta, unpacked_bytes // 10)
            want = cast(torch.Tensor, ref.fn(x, w, s, offs))
            torch.testing.assert_close(got, want, rtol=3e-2, atol=3e-2)
            del x, w, s, offs, got, want
            torch.cuda.empty_cache()

        # Exhaustive check of all 16 E2M1 nibbles (both low and high positions) and e8m0 byte 0x00.
        all_nibbles = torch.arange(16, dtype=torch.uint8, device="cuda")
        packed_all = (all_nibbles | (all_nibbles.flip(0) << 4)).reshape(1, 1, 16)
        scale_e8m0 = torch.tensor([[[127, 0]]], dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
        x_eye = torch.eye(32, dtype=torch.bfloat16, device="cuda")
        offs_eye = torch.tensor([32], dtype=torch.int32, device="cuda")
        got_all = cast(torch.Tensor, triton_impl.fn(x_eye, packed_all, scale_e8m0, offs_eye))
        want_all = _dequant_grouped_mm(x_eye, packed_all, scale_e8m0, offs_eye)
        torch.testing.assert_close(got_all, want_all, rtol=0.0, atol=0.0)

        # Non-contiguous x and out-of-range/non-monotonic offsets.
        x_nc = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(x_nc.is_contiguous())
        _, w_s, s_s, _ = op_mod.inputs("16x128->64 e=6 int8 e8m0", device="cuda", seed=77)
        offs_oob = torch.tensor([0, 6, 4, 16, 16, 25], dtype=torch.int32, device="cuda")
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x_nc, w_s, s_s, offs_oob)),
            _dequant_grouped_mm(x_nc, w_s, s_s, offs_oob),
            rtol=3e-2,
            atol=3e-2,
        )

    @testutil.requires_cuda_triton
    def test_gpu_triton_torch_compile_lowering_and_cuda_graph(self) -> None:
        p = plan.Plan("cuda")
        for x_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(x_dtype=x_dtype):
                x, w, s, offs = _make_inputs(
                    48,
                    256,
                    128,
                    [0, 12, 12, 31, 48, 48],
                    32,
                    x_dtype,
                    torch.int8,
                    torch.float8_e8m0fnu,
                    "cuda",
                    seed=30,
                )
                mod = _FP4GroupedMMModule(w, s).cuda()
                tol = 2e-2 if x_dtype == torch.float16 else 3e-2

                # Direct torch.compile over the custom op.
                compiled = cast(Any, torch.compile(mod, mode="reduce-overhead"))
                for step in range(3):
                    step_x = torch.randn_like(x) * 0.25
                    step_offs = torch.tensor(
                        [0, 12, 12, 31, 48, 48] if step % 2 == 0 else [7, 7, 22, 22, 40, 48],
                        dtype=torch.int32,
                        device="cuda",
                    )
                    torch.testing.assert_close(
                        cast(torch.Tensor, compiled(step_x, step_offs)),
                        _dequant_grouped_mm(step_x, w, s, step_offs),
                        rtol=tol,
                        atol=tol,
                    )

                # Export, lower to vxpu_triton::fp4_grouped_mm, and capture/replay in a CUDA graph.
                gm = torch.export.export(mod, (x, offs)).module()
                rep = lower.lower(gm, p, write_record=False)
                self.assertEqual(rep["vxpu::fp4_grouped_mm"]["lowered"]["gpu_triton"], 1)
                self.assertIn("vxpu_triton.fp4_grouped_mm", gm.code)

                buf_x, buf_offs = x.clone(), offs.clone()
                _ = gm(buf_x, buf_offs)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_buf = cast(torch.Tensor, gm(buf_x, buf_offs))

                x2, _, _, offs2 = _make_inputs(
                    48,
                    256,
                    128,
                    [7, 7, 22, 22, 40, 48],
                    32,
                    x_dtype,
                    torch.int8,
                    torch.float8_e8m0fnu,
                    "cuda",
                    seed=99,
                )
                buf_x.copy_(x2)
                buf_offs.copy_(offs2)
                graph.replay()
                torch.cuda.synchronize()

                torch.testing.assert_close(out_buf, _dequant_grouped_mm(buf_x, w, s, buf_offs), rtol=tol, atol=tol)

        # Dynamic-M export and lowering on wide E=64 exercises direct-expert scheduling with symbolic M.
        x_w, w_w, s_w, offs_w = op_mod.inputs("32x512->512 e=64", device="cuda", seed=40)
        mod_w = _FP4GroupedMMModule(w_w, s_w).cuda()
        m_dim = torch.export.Dim("m", min=2, max=128)
        gm_dyn = torch.export.export(mod_w, (x_w, offs_w), dynamic_shapes=({0: m_dim}, None)).module()
        rep_dyn = lower.lower(gm_dyn, p, write_record=False)
        self.assertEqual(rep_dyn["vxpu::fp4_grouped_mm"]["lowered"]["gpu_triton"], 1)
        for m_step, seed in ((12, 41), (75, 42)):
            x_step, _, _, offs_step = op_mod.inputs(f"{m_step}x512->512 e=64", device="cuda", seed=seed)
            torch.testing.assert_close(
                cast(torch.Tensor, gm_dyn(x_step, offs_step)),
                _dequant_grouped_mm(x_step, w_w, s_w, offs_step),
                rtol=3e-2,
                atol=3e-2,
            )


if __name__ == "__main__":
    unittest.main()
