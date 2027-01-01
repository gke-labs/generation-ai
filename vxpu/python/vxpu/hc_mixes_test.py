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

"""Tests for vxpu::hc_mixes op and fused Triton CUDA kernels."""

import contextlib
from typing import Any, cast
import unittest
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import _triton_util
from .kernels import hc_mixes as mixes_mod
from .kernels import hc_post_pre_rmsnorm as post_pre_mod
from .kernels.hc_mixes import gpu_triton as hc_mixes_triton
from .models.deepseek_v41 import DeepSeekV41Config, DeepSeekV41DecoderLayer


def _deepseek_hc_mixes(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_sinkhorn_iters: int,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs DeepSeekV41DecoderLayer._hc_mixes directly for ground-truth parity checks."""
    hc = int(x.shape[-2])
    hidden_size = int(x.shape[-1])
    cfg = DeepSeekV41Config(
        vocab_size=64,
        hidden_size=hidden_size,
        moe_intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=8,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=8,
        rms_norm_eps=norm_eps,
        n_routed_experts=2,
        n_shared_experts=0,
        num_experts_per_tok=1,
        hc_mult=hc,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
        hc_eps=hc_eps,
    )
    layer = DeepSeekV41DecoderLayer(cfg, layer_idx=0)
    layer_mixes: Any = getattr(layer, "_hc_mixes")
    return cast(
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        layer_mixes(x, hc_fn, hc_scale, hc_base),
    )


class HCMixesTest(unittest.TestCase):
    """Tests CPU reference parity with DeepSeekV41DecoderLayer._hc_mixes, FakeTensor, and validation."""

    def test_reference_matches_deepseek_v41(self) -> None:
        cases = (
            ("1x1x4x64", 20, 1e-20, 1e-6),
            ("2x3x4x192", 20, 1e-20, 1e-6),
            ("1x2x1x32", 5, 1e-6, 1e-5),
            ("1x2x3x48", 1, 1e-12, 1e-6),
            ("2x1x5x37", 10, 0.0, 0.0),
            ("1x1x8x64", 20, 1e-20, 1e-6),
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for idx, (shape, iters, norm_eps, hc_eps) in enumerate(cases):
                spec = f"{shape} {dt} iters={iters} norm_eps={norm_eps} hc_eps={hc_eps}"
                args = mixes_mod.inputs(spec, "cpu", seed=idx + 1)
                got = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ops.hc_mixes(*args))
                want = _deepseek_hc_mixes(*args)
                for g, w in zip(got, want):
                    self.assertEqual(g.dtype, torch.float32)
                    self.assertEqual(g.shape, w.shape)
                    torch.testing.assert_close(g, w, atol=0.0, rtol=0.0)

    def test_arbitrary_leading_dims(self) -> None:
        for shape in ("4x64", "3x4x64", "2x2x3x4x64"):
            args = mixes_mod.inputs(f"{shape} bfloat16", "cpu", seed=11)
            x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = args
            got = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ops.hc_mixes(*args))
            lead = x.shape[:-2]
            self.assertEqual(tuple(got[0].shape), (*lead, 4))
            self.assertEqual(tuple(got[1].shape), (*lead, 4))
            self.assertEqual(tuple(got[2].shape), (*lead, 4, 4))
            # Compare against 4D reshape through DeepSeekV41DecoderLayer._hc_mixes.
            x4 = x.reshape(1, -1, 4, 64)
            want = _deepseek_hc_mixes(x4, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps)
            torch.testing.assert_close(got[0].reshape(1, -1, 4), want[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(got[1].reshape(1, -1, 4), want[1], atol=0.0, rtol=0.0)
            torch.testing.assert_close(got[2].reshape(1, -1, 4, 4), want[2], atol=0.0, rtol=0.0)

    def test_fake_meta_validation_and_check(self) -> None:
        with FakeTensorMode():
            fx = torch.empty(1, 2, 4, 5120, dtype=torch.bfloat16)
            ffn = torch.empty(24, 20480, dtype=torch.float32)
            fsc = torch.empty(3, dtype=torch.float32)
            fbs = torch.empty(24, dtype=torch.float32)
            fpre, fpost, fcomb = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                torch.ops.vxpu.hc_mixes(fx, ffn, fsc, fbs, 20, 1e-20, 1e-6),
            )
            self.assertEqual((tuple(fpre.shape), fpre.dtype), ((1, 2, 4), torch.float32))
            self.assertEqual((tuple(fpost.shape), fpost.dtype), ((1, 2, 4), torch.float32))
            self.assertEqual((tuple(fcomb.shape), fcomb.dtype), ((1, 2, 4, 4), torch.float32))

        mx = torch.empty(2, 3, 4, 64, dtype=torch.bfloat16, device="meta")
        mfn = torch.empty(24, 256, dtype=torch.float32, device="meta")
        msc = torch.empty(3, dtype=torch.float32, device="meta")
        mbs = torch.empty(24, dtype=torch.float32, device="meta")
        mpre, mpost, mcomb = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ops.hc_mixes(mx, mfn, msc, mbs),
        )
        self.assertEqual((tuple(mpre.shape), mpre.dtype), ((2, 3, 4), torch.float32))
        self.assertEqual((tuple(mpost.shape), mpost.dtype), ((2, 3, 4), torch.float32))
        self.assertEqual((tuple(mcomb.shape), mcomb.dtype), ((2, 3, 4, 4), torch.float32))

        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = mixes_mod.inputs("1x2x4x64", "cpu")
        with self.assertRaises(ValueError):
            ops.hc_mixes(x[0, 0, 0], hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn[:12], hc_scale, hc_base, iters, norm_eps, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn, hc_scale[:2], hc_base, iters, norm_eps, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base[:12], iters, norm_eps, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base, 0, norm_eps, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base, iters, -1.0, hc_eps)
        with self.assertRaises(ValueError):
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base, iters, norm_eps, -1.0)

        res = check.run_check("vxpu::hc_mixes", "reference", "1x2x4x64", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))

    def test_select_proj_config_sm_aware(self) -> None:
        # 58-SM L4 b=1 decode: 20 exact single-tile splits of BK=1024 (480 CTAs).
        self.assertEqual(
            hc_mixes_triton.select_proj_config(1, 24, 20480, sm_count=58),
            (1, 1024, 20, 4, 1, True),
        )
        # 188-SM Blackwell b=1 decode: 10 exact single-tile splits of BK=2048 (240 CTAs).
        self.assertEqual(
            hc_mixes_triton.select_proj_config(1, 24, 20480, sm_count=188),
            (1, 2048, 10, 4, 1, True),
        )
        # 188-SM Blackwell b=4 speculative verify: 20 exact single-tile splits of BK=1024.
        self.assertEqual(
            hc_mixes_triton.select_proj_config(4, 24, 20480, sm_count=188),
            (1, 1024, 20, 4, 1, True),
        )
        # Unaligned k_dim falls back cleanly to multi-tile split-K.
        bn, bk, sk, warps, stages, single_tile = hc_mixes_triton.select_proj_config(
            1, 24, 3000, sm_count=188
        )
        self.assertEqual((bn, bk, warps, stages, single_tile), (1, 512, 2, 2, False))
        self.assertGreaterEqual(sk, 1)
        # Larger batches pack 4 output rows per CTA.
        bn_b, _, _, _, _, _ = hc_mixes_triton.select_proj_config(16, 24, 20480, sm_count=188)
        self.assertEqual(bn_b, 4)

    def test_side_stream_helper_and_op_flags(self) -> None:
        cpu = torch.device("cpu")
        self.assertIsNone(_triton_util.get_side_stream(cpu))
        with _triton_util.side_stream_context(cpu) as s:
            self.assertIsNone(s)
        _triton_util.wait_side_stream(cpu)

        events: list[str] = []

        class _FakeStream:
            def __init__(self, name: str, device: int = 0, priority: int = 0) -> None:
                self.name = name
                self.device = device
                self.priority = priority

            def wait_stream(self, other: "_FakeStream") -> None:
                events.append(f"{self.name}.wait({other.name})")

        main_stream = _FakeStream("main")
        created: list[_FakeStream] = []

        def _make_stream(*, device: int, priority: int = 0) -> _FakeStream:
            st = _FakeStream(f"side{device}", device=device, priority=priority)
            created.append(st)
            return st

        @contextlib.contextmanager
        def _fake_stream_ctx(st: _FakeStream) -> Any:
            events.append(f"enter({st.name})")
            try:
                yield
            finally:
                events.append(f"exit({st.name})")

        with (
            mock.patch.dict(_triton_util._SIDE_STREAMS, {}, clear=True),  # pyright: ignore[reportPrivateUsage]
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(torch.cuda, "current_stream", return_value=main_stream),
            mock.patch.object(torch.cuda, "Stream", side_effect=_make_stream),
            mock.patch.object(torch.cuda, "stream", side_effect=_fake_stream_ctx),
        ):
            cuda0 = torch.device("cuda:0")
            _triton_util.wait_side_stream(cuda0)
            self.assertEqual(created, [])
            self.assertEqual(events, [])

            with _triton_util.side_stream_context(cuda0, fork=True) as s1:
                self.assertIs(s1, created[0])
            self.assertEqual(len(created), 1)
            self.assertEqual((created[0].device, created[0].priority), (0, 0))

            with _triton_util.side_stream_context(torch.device("cuda"), fork=False) as s2:
                self.assertIs(s2, created[0])
            self.assertEqual(len(created), 1)

            _triton_util.wait_side_stream(cuda0)
            self.assertEqual(
                events,
                [
                    "side0.wait(main)",
                    "enter(side0)",
                    "exit(side0)",
                    "enter(side0)",
                    "exit(side0)",
                    "main.wait(side0)",
                ],
            )

        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = mixes_mod.inputs(
            "1x2x4x64 float32", "cpu", seed=31
        )
        y, residual, _, _, _, weight, eps = post_pre_mod.inputs("1x2x4x64 float32", "cpu", seed=32)
        pre0, post0, comb0 = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps),
        )
        pre1, post1, comb1 = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ops.hc_mixes(x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps, True),
        )
        for a, b in zip((pre0, post0, comb0), (pre1, post1, comb1)):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

        want_next, want_norm = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(y, residual, post0, comb0, pre0, weight, eps),
        )
        got_next, got_norm = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.hc_post_pre_rmsnorm(y, residual, post1, comb1, pre1, weight, eps, True),
        )
        torch.testing.assert_close(got_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(got_norm, want_norm, atol=0.0, rtol=0.0)

        tp_next, tp_norm = cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.tp_all_reduce_hc_post_pre_rmsnorm(y, residual, post1, comb1, pre1, weight, eps, True),
        )
        torch.testing.assert_close(tp_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(tp_norm, want_norm, atol=0.0, rtol=0.0)

        with FakeTensorMode() as mode:
            fx, ffn, fsc, fbs = (mode.from_tensor(t) for t in (x, hc_fn, hc_scale, hc_base))
            fy, fres, fw = mode.from_tensor(y), mode.from_tensor(residual), mode.from_tensor(weight)
            fpre, fpost, fcomb = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                ops.hc_mixes(fx, ffn, fsc, fbs, iters, norm_eps, hc_eps, True),
            )
            fnext, fnorm = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.hc_post_pre_rmsnorm(fy, fres, fpost, fcomb, fpre, fw, eps, True),
            )
            ftp_next, ftp_norm = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.tp_all_reduce_hc_post_pre_rmsnorm(fy, fres, fpost, fcomb, fpre, fw, eps, True),
            )
            self.assertEqual(tuple(fnext.shape), tuple(residual.shape))
            self.assertEqual(tuple(fnorm.shape), tuple(y.shape))
            self.assertEqual(tuple(ftp_next.shape), tuple(residual.shape))
            self.assertEqual(tuple(ftp_norm.shape), tuple(y.shape))


@testutil.requires_cuda_triton
class HCMixesCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, multi-token batches, torch.compile, lowering, and CUDA graphs."""

    def test_triton_matches_reference_shapes_and_dtypes(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::hc_mixes"] if i.name == "gpu_triton")
        ref_impl = next(i for i in plan.REGISTRY["vxpu::hc_mixes"] if i.name == "reference")

        shapes = (
            ("1x1x4x5120", 20, 1e-20, 1e-6),
            ("1x1x4x5120", 1, 1e-20, 1e-6),
            ("1x1x4x5120", 30, 1e-20, 1e-6),
            ("1x1x4x5120", 20, 0.0, 0.0),
            ("1x1x4x750", 20, 1e-20, 1e-6),
            ("1x4x4x5120", 20, 1e-20, 1e-6),
            ("2x3x4x5120", 20, 1e-20, 1e-6),
            ("4x8x4x256", 20, 1e-20, 1e-6),
            ("1x1x1x64", 5, 1e-6, 1e-6),
            ("1x2x2x192", 1, 1e-20, 1e-6),
            ("1x2x3x192", 20, 1e-20, 1e-6),
            ("2x2x5x77", 10, 0.0, 0.0),
            ("1x1x8x256", 20, 1e-20, 1e-6),
            ("1x1x16x128", 20, 1e-20, 1e-6),
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for idx, (shape, iters, norm_eps, hc_eps) in enumerate(shapes):
                spec = f"{shape} {dt} iters={iters} norm_eps={norm_eps} hc_eps={hc_eps}"
                args = mixes_mod.inputs(spec, "cuda", seed=idx + 7)
                got = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], triton_impl.fn(*args))
                want = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ref_impl.fn(*args))
                for g, w in zip(got, want):
                    self.assertEqual(g.dtype, torch.float32)
                    self.assertEqual(g.shape, w.shape)
                    torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        # Verify non-contiguous input tensor.
        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = mixes_mod.inputs(
            "2x3x4x128 bfloat16", "cuda", seed=41
        )
        x_nc = x.transpose(0, 1)
        self.assertFalse(x_nc.is_contiguous())
        got_nc = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            triton_impl.fn(x_nc, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps),
        )
        want_nc = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ref_impl.fn(x_nc, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps),
        )
        for g, w in zip(got_nc, want_nc):
            torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        # Verify the SPLIT_K > 20 chunked reduction path (k_dim=65536 -> split_k=32 on
        # Blackwell, 64 on L4) and dual-potential Sinkhorn stability under large logit magnitudes.
        args_hi = mixes_mod.inputs("1x1x4x16384 bfloat16", "cuda", seed=43)
        x_hi, fn_hi, sc_hi, bs_hi, it_hi, ne_hi, he_hi = args_hi
        sc_hi = sc_hi * 50.0
        bs_hi = bs_hi * 50.0
        got_hi = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            triton_impl.fn(x_hi, fn_hi, sc_hi, bs_hi, it_hi, ne_hi, he_hi),
        )
        want_hi = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ref_impl.fn(x_hi, fn_hi, sc_hi, bs_hi, it_hi, ne_hi, he_hi),
        )
        for g, w in zip(got_hi, want_hi):
            torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        # Verify hc_eps=0.0 with extreme comb logit spread (reducible support + near-FLT_MIN
        # entry) stays finite and matches reference without u_i * v_j overflow to NaN.
        x_ext = torch.zeros((1, 1, 4, 64), device="cuda", dtype=torch.bfloat16)
        fn_ext = torch.zeros((24, 256), device="cuda", dtype=torch.float32)
        sc_ext = torch.zeros((3,), device="cuda", dtype=torch.float32)
        bs_ext = torch.zeros((24,), device="cuda", dtype=torch.float32)
        bs_ext[8:] = torch.tensor(
            [
                -87.0,
                -200.0,
                -200.0,
                0.0,
                -200.0,
                0.0,
                -200.0,
                -200.0,
                -200.0,
                0.0,
                0.0,
                -200.0,
                -200.0,
                -200.0,
                -200.0,
                0.0,
            ],
            device="cuda",
            dtype=torch.float32,
        )
        for iters_ext in (4, 20):
            got_ext = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                triton_impl.fn(x_ext, fn_ext, sc_ext, bs_ext, iters_ext, 1e-20, 0.0),
            )
            want_ext = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                ref_impl.fn(x_ext, fn_ext, sc_ext, bs_ext, iters_ext, 1e-20, 0.0),
            )
            for g, w in zip(got_ext, want_ext):
                self.assertTrue(bool(torch.isfinite(g).all()))
                torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        # Verify _cuda_sm_count resolves unindexed torch.device("cuda") cleanly.
        sm_count_fn: Any = getattr(hc_mixes_triton, "_cuda_sm_count")
        self.assertEqual(
            sm_count_fn(torch.device("cuda")),
            sm_count_fn(torch.device("cuda:0")),
        )

    def test_compile_lower_and_cudagraph_capture(self) -> None:
        args = mixes_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=19)
        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = args
        ref_impl = next(i for i in plan.REGISTRY["vxpu::hc_mixes"] if i.name == "reference")
        want = cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], ref_impl.fn(*args))

        class _Mod(torch.nn.Module):
            def forward(
                self,
                x_in: torch.Tensor,
                fn_in: torch.Tensor,
                sc_in: torch.Tensor,
                bs_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    ops.hc_mixes(x_in, fn_in, sc_in, bs_in, iters, norm_eps, hc_eps),
                )

        ep = torch.export.export(_Mod(), (x, hc_fn, hc_scale, hc_base))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.hc_mixes" in t for t in targets))
        got_lowered = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor], gm(x, hc_fn, hc_scale, hc_base)
        )
        for g, w in zip(got_lowered, want):
            torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        got_compiled = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor], compiled(x, hc_fn, hc_scale, hc_base)
        )
        for g, w in zip(got_compiled, want):
            torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        _ = gm(x, hc_fn, hc_scale, hc_base)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor], gm(x, hc_fn, hc_scale, hc_base)
            )
        g.replay()
        torch.cuda.synchronize()
        for c, w in zip(captured, want):
            torch.testing.assert_close(c, w, atol=1e-4, rtol=1e-4)

        res = check.run_check("vxpu::hc_mixes", "gpu_triton", "1x1x4x5120 bfloat16", device="cuda", repeat=5)
        self.assertTrue(res.passed, check.line(res))

    def test_dynamic_leading_dims_export_and_lower(self) -> None:
        args = mixes_mod.inputs("1x4x4x5120 bfloat16", "cuda", seed=29)
        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = args
        ref_impl = next(i for i in plan.REGISTRY["vxpu::hc_mixes"] if i.name == "reference")

        class _Mod(torch.nn.Module):
            def forward(
                self,
                x_in: torch.Tensor,
                fn_in: torch.Tensor,
                sc_in: torch.Tensor,
                bs_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    ops.hc_mixes(x_in, fn_in, sc_in, bs_in, iters, norm_eps, hc_eps),
                )

        seq_dim = torch.export.Dim("seq", min=1, max=64)
        dyn_shapes: dict[str, Any] = {
            "x_in": {1: seq_dim},
            "fn_in": None,
            "sc_in": None,
            "bs_in": None,
        }
        ep = torch.export.export(_Mod(), (x, hc_fn, hc_scale, hc_base), dynamic_shapes=dyn_shapes)
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.hc_mixes" in t for t in targets))

        # Re-export the lowered graph with the same dynamic sequence dimension to prove
        # _run_hc_mixes does not specialize or add narrow guards on symbolic leading dims.
        re_ep = torch.export.export(gm, (x, hc_fn, hc_scale, hc_base), dynamic_shapes=dyn_shapes)
        re_gm = re_ep.module()

        for seq in (1, 3, 4, 7, 16):
            xs = torch.randn((1, seq, 4, 5120), device="cuda", dtype=torch.bfloat16)
            got = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                re_gm(xs, hc_fn, hc_scale, hc_base),
            )
            want = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                ref_impl.fn(xs, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps),
            )
            for g, w in zip(got, want):
                self.assertEqual(g.shape, w.shape)
                torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

        compiled: Any = torch.compile(gm, dynamic=True, fullgraph=True)
        for seq in (1, 3, 7, 16):
            xs = torch.randn((1, seq, 4, 5120), device="cuda", dtype=torch.bfloat16)
            got = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                compiled(xs, hc_fn, hc_scale, hc_base),
            )
            want = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                ref_impl.fn(xs, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps),
            )
            for g, w in zip(got, want):
                torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4)

    def test_side_stream_overlap_cudagraph_and_compile(self) -> None:
        args = mixes_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=37)
        x, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps = args
        _, residual, _, _, _, weight, eps = post_pre_mod.inputs("1x1x4x5120 bfloat16", "cuda", seed=38)
        gen = torch.Generator(device="cuda").manual_seed(39)
        act = torch.randn((1, 1, 5120), device="cuda", dtype=torch.bfloat16, generator=gen)
        w_proj = torch.randn((5120, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02

        main_stream = torch.cuda.current_stream(x.device)
        side_stream = _triton_util.get_side_stream(x.device)
        self.assertIsNotNone(side_stream)
        self.assertIs(side_stream, _triton_util.get_side_stream(torch.device("cuda")))
        self.assertNotEqual(side_stream, main_stream)
        with _triton_util.side_stream_context(x.device) as active:
            self.assertIs(active, side_stream)
            self.assertEqual(torch.cuda.current_stream(x.device), side_stream)
        _triton_util.wait_side_stream(x.device)

        class _OverlapMod(torch.nn.Module):
            def __init__(self, use_side: bool, use_tp: bool = False) -> None:
                super().__init__()
                self.use_side = use_side
                self.use_tp = use_tp

            def forward(
                self,
                x_in: torch.Tensor,
                act_in: torch.Tensor,
                res_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                pre, post, comb = cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    ops.hc_mixes(
                        x_in, hc_fn, hc_scale, hc_base, iters, norm_eps, hc_eps, self.use_side
                    ),
                )
                y_main = torch.matmul(act_in, w_proj)
                if self.use_tp:
                    return cast(
                        tuple[torch.Tensor, torch.Tensor],
                        ops.tp_all_reduce_hc_post_pre_rmsnorm(
                            y_main, res_in, post, comb, pre, weight, eps, self.use_side
                        ),
                    )
                return cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.hc_post_pre_rmsnorm(
                        y_main, res_in, post, comb, pre, weight, eps, self.use_side
                    ),
                )

        seq_mod = _OverlapMod(use_side=False)
        side_mod = _OverlapMod(use_side=True)
        tp_side_mod = _OverlapMod(use_side=True, use_tp=True)

        want_next, want_norm = seq_mod(x, act, residual)
        got_next, got_norm = side_mod(x, act, residual)
        torch.testing.assert_close(got_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(got_norm, want_norm, atol=0.0, rtol=0.0)

        tp_next, tp_norm = tp_side_mod(x, act, residual)
        torch.testing.assert_close(tp_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(tp_norm, want_norm, atol=0.0, rtol=0.0)

        # Manual CUDA Graph capture/replay with side-stream fork/join inside capture.
        static_x, static_act, static_res = x.clone(), act.clone(), residual.clone()
        _ = side_mod(static_x, static_act, static_res)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_next, cg_norm = side_mod(static_x, static_act, static_res)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_next, want_next, atol=0.0, rtol=0.0)
        torch.testing.assert_close(cg_norm, want_norm, atol=0.0, rtol=0.0)

        # torch.compile(mode="reduce-overhead") across changing inputs.
        try:
            compiled: Any = torch.compile(side_mod, mode="reduce-overhead", fullgraph=True)
            for step in range(4):
                step_x = x * (1.0 + 0.1 * step)
                step_act = act * (1.0 - 0.05 * step)
                step_res = residual + 0.05 * step
                ref_next, ref_norm = seq_mod(step_x, step_act, step_res)
                torch.compiler.cudagraph_mark_step_begin()
                out_next, out_norm = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    compiled(step_x, step_act, step_res),
                )
                torch.testing.assert_close(out_next, ref_next, atol=0.0, rtol=0.0)
                torch.testing.assert_close(out_norm, ref_norm, atol=0.0, rtol=0.0)
        finally:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]


if __name__ == "__main__":
    unittest.main()
