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

"""Tests for vxpu::fused_qk_rope custom op, reference, and Triton CUDA kernel."""

from collections.abc import Callable
from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import fused_qk_rope as rope_mod
from .models import deepseek_v41
from .models.layers import apply_rotary_pos_emb

_deepseek_apply_tail_rope = cast(
    Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    getattr(deepseek_v41, "_apply_tail_rope"),
)


def _pytorch_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(0) if cos.ndim == 2 else cos
    s = sin.unsqueeze(0) if sin.ndim == 2 else sin
    return (
        apply_rotary_pos_emb(q, c, s, unsqueeze_dim=unsqueeze_dim),
        apply_rotary_pos_emb(k, c, s, unsqueeze_dim=unsqueeze_dim),
    )


class FusedQKRopeTest(unittest.TestCase):
    """Tests CPU reference parity, FakeTensor shapes, validation, and kernel_tools.check."""

    def test_reference_matches_apply_rotary_pos_emb(self) -> None:
        shapes = (
            "1x1x16+1x64 bshd",
            "1x1x16+1x64 bhsd",
            "2x5x16+4x128 bhsd per_batch",
            "2x4x32+8x128:64 bshd",
            "2x3x16+1x512:64 bshd 2d_cos",
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for shape in shapes:
                q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs(
                    f"{shape} {dt}", "cpu", seed=7
                )
                got_q, got_k = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.fused_qk_rope(q, k, cos, sin, unsqueeze_dim, interleaved, tail),
                )
                want_q, want_k = _pytorch_qk_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
                self.assertEqual(got_q.dtype, dtype)
                self.assertEqual(got_k.dtype, dtype)
                torch.testing.assert_close(got_q, want_q, atol=0.0, rtol=0.0)
                torch.testing.assert_close(got_k, want_k, atol=0.0, rtol=0.0)

    def test_reference_matches_deepseek_v41_tail_rope(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for shape in ("1x1x16+1x64", "1x1x16+1x512:64", "2x4x16+1x512:64 per_batch"):
                q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs(
                    f"{shape} {dt} bshd interleaved tail fp32_cos", "cpu", seed=11
                )
                got_q, got_k = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.fused_qk_rope(q, k, cos, sin, unsqueeze_dim, interleaved, tail),
                )
                want_q = _deepseek_apply_tail_rope(q, cos, sin)
                want_k = _deepseek_apply_tail_rope(k, cos, sin)
                self.assertEqual(got_q.dtype, dtype)
                self.assertEqual(got_k.dtype, dtype)
                torch.testing.assert_close(got_q, want_q, atol=0.0, rtol=0.0)
                torch.testing.assert_close(got_k, want_k, atol=0.0, rtol=0.0)

    def test_non_contiguous_inputs(self) -> None:
        q_raw = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16)
        k_raw = torch.randn(2, 4, 2, 64, dtype=torch.bfloat16)
        q_bhsd = q_raw.transpose(1, 2)
        k_bhsd = k_raw.transpose(1, 2)
        angles = torch.randn(1, 4, 32, dtype=torch.float32)
        emb = torch.cat((angles, angles), dim=-1)
        cos = emb.cos().to(torch.bfloat16)
        sin = emb.sin().to(torch.bfloat16)

        got_q, got_k = cast(
            tuple[torch.Tensor, torch.Tensor], ops.fused_qk_rope(q_bhsd, k_bhsd, cos, sin, 1)
        )
        want_q, want_k = _pytorch_qk_rope(q_bhsd, k_bhsd, cos, sin, unsqueeze_dim=1)
        torch.testing.assert_close(got_q, want_q, atol=0.0, rtol=0.0)
        torch.testing.assert_close(got_k, want_k, atol=0.0, rtol=0.0)

    def test_fake_meta_validation_and_check(self) -> None:
        with FakeTensorMode():
            fq = torch.empty(1, 1, 16, 512, dtype=torch.bfloat16)
            fk = torch.empty(1, 1, 1, 512, dtype=torch.bfloat16)
            fcos = torch.empty(1, 1, 64, dtype=torch.bfloat16)
            fsin = torch.empty(1, 1, 64, dtype=torch.bfloat16)
            out_q, out_k = cast(
                tuple[torch.Tensor, torch.Tensor],
                torch.ops.vxpu.fused_qk_rope(fq, fk, fcos, fsin, 2, False, True),
            )
            self.assertEqual((tuple(out_q.shape), out_q.dtype), ((1, 1, 16, 512), torch.bfloat16))
            self.assertEqual((tuple(out_k.shape), out_k.dtype), ((1, 1, 1, 512), torch.bfloat16))

        q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs("1x2x16+1x64 bshd", "cpu")
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q.squeeze(0), k, cos, sin, unsqueeze_dim, interleaved, tail)
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q, k, cos, sin, 3, interleaved, tail)
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q, k[..., :32], cos, sin, unsqueeze_dim, interleaved, tail)
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q, k, cos[..., :63], sin[..., :63], unsqueeze_dim, False, tail)
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q, k, cos[..., :33], sin[..., :33], unsqueeze_dim, True, tail)
        with self.assertRaises(ValueError):
            ops.fused_qk_rope(q, k.to(torch.float32), cos, sin, unsqueeze_dim, interleaved, tail)

        res = check.run_check("vxpu::fused_qk_rope", "reference", "1x1x16+1x64 bshd", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class FusedQKRopeCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, partial/non-contiguous inputs, lowering, compile, and CUDA graphs."""

    def test_triton_matches_apply_rotary_pos_emb(self) -> None:
        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        impl = next(i for i in plan.REGISTRY["vxpu::fused_qk_rope"] if i.name == "gpu_triton")
        shapes = (
            "1x1x16+1x64 bshd",
            "1x1x16+1x64 bhsd",
            "2x5x16+4x128 bhsd per_batch",
            "2x4x32+8x128:64 bshd",
            "1x1x16+1x512:64 bshd 2d_cos",
        )
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for shape in shapes:
                q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs(
                    f"{shape} {dt}", "cuda", seed=13
                )
                got_q, got_k = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    impl.fn(q, k, cos, sin, unsqueeze_dim, interleaved, tail),
                )
                want_q, want_k = _pytorch_qk_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
                self.assertEqual(got_q.dtype, dtype)
                self.assertEqual(got_k.dtype, dtype)
                torch.testing.assert_close(got_q, want_q, atol=atol, rtol=rtol)
                torch.testing.assert_close(got_k, want_k, atol=atol, rtol=rtol)

    def test_triton_matches_deepseek_v41_tail_rope(self) -> None:
        tols = {
            torch.bfloat16: (1e-2, 1e-2),
            torch.float16: (2e-3, 2e-3),
            torch.float32: (1e-4, 1e-4),
        }
        impl = next(i for i in plan.REGISTRY["vxpu::fused_qk_rope"] if i.name == "gpu_triton")
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for shape in ("1x1x16+1x64", "1x1x16+1x512:64", "2x4x16+1x512:64 per_batch"):
                q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs(
                    f"{shape} {dt} bshd interleaved tail fp32_cos", "cuda", seed=17
                )
                got_q, got_k = cast(
                    tuple[torch.Tensor, torch.Tensor],
                    impl.fn(q, k, cos, sin, unsqueeze_dim, interleaved, tail),
                )
                want_q = _deepseek_apply_tail_rope(q, cos, sin)
                want_k = _deepseek_apply_tail_rope(k, cos, sin)
                torch.testing.assert_close(got_q, want_q, atol=atol, rtol=rtol)
                torch.testing.assert_close(got_k, want_k, atol=atol, rtol=rtol)

    def test_triton_non_contiguous_views(self) -> None:
        impl = next(i for i in plan.REGISTRY["vxpu::fused_qk_rope"] if i.name == "gpu_triton")
        # Transposed [B, H, S, D] views from [B, S, H, D] projections.
        q_bhsd = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        k_bhsd = torch.randn(2, 4, 1, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        angles = torch.randn(1, 4, 32, device="cuda", dtype=torch.float32)
        emb = torch.cat((angles, angles), dim=-1)
        cos = emb.cos().to(torch.bfloat16)
        sin = emb.sin().to(torch.bfloat16)
        got_q, got_k = cast(
            tuple[torch.Tensor, torch.Tensor], impl.fn(q_bhsd, k_bhsd, cos, sin, 1, False, False)
        )
        want_q, want_k = _pytorch_qk_rope(q_bhsd, k_bhsd, cos, sin, unsqueeze_dim=1)
        torch.testing.assert_close(got_q, want_q, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_k, want_k, atol=2e-2, rtol=2e-2)

        # Sliced tail [..., -64:] views from [B, S, H, 512] buffers.
        q_full = torch.randn(1, 1, 16, 512, device="cuda", dtype=torch.bfloat16)
        k_full = torch.randn(1, 1, 1, 512, device="cuda", dtype=torch.bfloat16)
        q_tail = q_full[..., -64:]
        k_tail = k_full[..., -64:]
        angles1 = torch.randn(1, 1, 32, device="cuda", dtype=torch.float32)
        got_qt, got_kt = cast(
            tuple[torch.Tensor, torch.Tensor],
            impl.fn(q_tail, k_tail, angles1.cos(), angles1.sin(), 2, True, False),
        )
        want_qt = _deepseek_apply_tail_rope(q_tail, angles1.cos(), angles1.sin())
        want_kt = _deepseek_apply_tail_rope(k_tail, angles1.cos(), angles1.sin())
        torch.testing.assert_close(got_qt, want_qt, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(got_kt, want_kt, atol=1e-2, rtol=1e-2)

    def test_compile_lower_cudagraph_and_check(self) -> None:
        q, k, cos, sin, unsqueeze_dim, interleaved, tail = rope_mod.inputs(
            "1x1x16+1x64 bshd bfloat16", "cuda", seed=23
        )
        want_q, want_k = _pytorch_qk_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

        class _Mod(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                cos_in: torch.Tensor,
                sin_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.fused_qk_rope(
                        q_in, k_in, cos_in, sin_in, unsqueeze_dim, interleaved, tail
                    ),
                )

        ep = torch.export.export(_Mod(), (q, k, cos, sin))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.fused_qk_rope" in t for t in targets))
        got_q, got_k = cast(tuple[torch.Tensor, torch.Tensor], gm(q, k, cos, sin))
        torch.testing.assert_close(got_q, want_q, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(got_k, want_k, atol=2e-2, rtol=2e-2)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        cq, ck = cast(tuple[torch.Tensor, torch.Tensor], compiled(q, k, cos, sin))
        torch.testing.assert_close(cq, want_q, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ck, want_k, atol=2e-2, rtol=2e-2)

        _ = gm(q, k, cos, sin)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap_q, cap_k = cast(tuple[torch.Tensor, torch.Tensor], gm(q, k, cos, sin))
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cap_q, want_q, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cap_k, want_k, atol=2e-2, rtol=2e-2)

        res = check.run_check("vxpu::fused_qk_rope", "gpu_triton", "1x1x16+1x64 bshd", device="cuda", repeat=3)
        self.assertTrue(res.passed, check.line(res))


if __name__ == "__main__":
    unittest.main()
