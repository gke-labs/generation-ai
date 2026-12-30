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

_ROTATE_HALF_SHAPES: tuple[str, ...] = (
    "1x1x16+1x64 bshd",
    "1x1x16+1x64 bhsd",
    "2x5x16+4x128 bhsd per_batch",
    "2x4x32+8x128:64 bshd",
    "1x1x16+1x512:64 bshd 2d_cos",
)
_TAIL_ROPE_SHAPES: tuple[str, ...] = ("1x1x16+1x64", "1x1x16+1x512:64", "2x4x16+1x512:64 per_batch")


def _pytorch_qk_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(0) if cos.ndim == 2 else cos
    s = sin.unsqueeze(0) if sin.ndim == 2 else sin
    return (
        apply_rotary_pos_emb(q, c, s, unsqueeze_dim=unsqueeze_dim),
        apply_rotary_pos_emb(k, c, s, unsqueeze_dim=unsqueeze_dim),
    )


def _gpu_triton_fn() -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    return cast(
        Callable[..., tuple[torch.Tensor, torch.Tensor]],
        next(i for i in plan.REGISTRY["vxpu::fused_qk_rope"] if i.name == "gpu_triton").fn,
    )


def _assert_pair_close(
    got: tuple[torch.Tensor, torch.Tensor],
    want: tuple[torch.Tensor, torch.Tensor],
    dtype: torch.dtype,
    atol: float,
    rtol: float,
) -> None:
    for g, w in zip(got, want):
        assert g.dtype == dtype, f"expected {dtype}, got {g.dtype}"
        torch.testing.assert_close(g, w, atol=atol, rtol=rtol)


class FusedQKRopeTest(unittest.TestCase):
    """Tests CPU reference parity, FakeTensor shapes, validation, and kernel_tools.check."""

    def test_reference_matches_apply_rotary_pos_emb_and_deepseek_tail(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for shape in _ROTATE_HALF_SHAPES:
                q, k, cos, sin, udim, inter, tail = rope_mod.inputs(f"{shape} {dt}", "cpu", seed=7)
                got = cast(tuple[torch.Tensor, torch.Tensor], ops.fused_qk_rope(q, k, cos, sin, udim, inter, tail))
                _assert_pair_close(got, _pytorch_qk_rope(q, k, cos, sin, udim), dtype, 0.0, 0.0)
            for shape in _TAIL_ROPE_SHAPES:
                q, k, cos, sin, udim, inter, tail = rope_mod.inputs(
                    f"{shape} {dt} bshd interleaved tail fp32_cos", "cpu", seed=11
                )
                got = cast(tuple[torch.Tensor, torch.Tensor], ops.fused_qk_rope(q, k, cos, sin, udim, inter, tail))
                want = (_deepseek_apply_tail_rope(q, cos, sin), _deepseek_apply_tail_rope(k, cos, sin))
                _assert_pair_close(got, want, dtype, 0.0, 0.0)

    def test_non_contiguous_inputs(self) -> None:
        q = torch.randn(2, 4, 16, 64, dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn(2, 4, 2, 64, dtype=torch.bfloat16).transpose(1, 2)
        emb = torch.randn(1, 4, 32, dtype=torch.float32).repeat(1, 1, 2)
        cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
        got = cast(tuple[torch.Tensor, torch.Tensor], ops.fused_qk_rope(q, k, cos, sin, 1))
        _assert_pair_close(got, _pytorch_qk_rope(q, k, cos, sin, 1), torch.bfloat16, 0.0, 0.0)

    def test_fake_meta_validation_and_check(self) -> None:
        with FakeTensorMode():
            fq = torch.empty(1, 1, 16, 512, dtype=torch.bfloat16)
            fk = torch.empty(1, 1, 1, 512, dtype=torch.bfloat16)
            fcos = torch.empty(1, 1, 64, dtype=torch.bfloat16)
            out_q, out_k = cast(
                tuple[torch.Tensor, torch.Tensor],
                torch.ops.vxpu.fused_qk_rope(fq, fk, fcos, fcos, 2, False, True),
            )
            self.assertEqual((tuple(out_q.shape), out_q.dtype), ((1, 1, 16, 512), torch.bfloat16))
            self.assertEqual((tuple(out_k.shape), out_k.dtype), ((1, 1, 1, 512), torch.bfloat16))

        q, k, cos, sin, udim, inter, tail = rope_mod.inputs("1x2x16+1x64 bshd", "cpu")
        scalar = torch.tensor(1.0, dtype=q.dtype)
        bad_calls: tuple[tuple[Any, ...], ...] = (
            (q.squeeze(0), k, cos, sin, udim, inter, tail),
            (q, k, cos, sin, 3, inter, tail),
            (q, k[..., :32], cos, sin, udim, inter, tail),
            (q, k, scalar, scalar, udim, inter, tail),
            (q, k, cos[..., :63], sin[..., :63], udim, False, tail),
            (q, k, cos[..., :33], sin[..., :33], udim, True, tail),
            (q, k.to(torch.float32), cos, sin, udim, inter, tail),
        )
        for args in bad_calls:
            with self.assertRaises(ValueError):
                ops.fused_qk_rope(*args)

        res = check.run_check("vxpu::fused_qk_rope", "reference", "1x1x16+1x64 bshd", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class FusedQKRopeCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, non-contiguous views, lowering, compile, and CUDA graphs."""

    def test_triton_matches_rotate_half_and_deepseek_tail(self) -> None:
        fn = _gpu_triton_fn()
        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for shape in _ROTATE_HALF_SHAPES:
                q, k, cos, sin, udim, inter, tail = rope_mod.inputs(f"{shape} {dt}", "cuda", seed=13)
                _assert_pair_close(
                    fn(q, k, cos, sin, udim, inter, tail),
                    _pytorch_qk_rope(q, k, cos, sin, udim),
                    dtype, atol, rtol,
                )
            for shape in _TAIL_ROPE_SHAPES:
                q, k, cos, sin, udim, inter, tail = rope_mod.inputs(
                    f"{shape} {dt} bshd interleaved tail fp32_cos", "cuda", seed=17
                )
                want = (_deepseek_apply_tail_rope(q, cos, sin), _deepseek_apply_tail_rope(k, cos, sin))
                _assert_pair_close(fn(q, k, cos, sin, udim, inter, tail), want, dtype, atol, rtol)

    def test_triton_non_contiguous_views(self) -> None:
        fn = _gpu_triton_fn()
        q_bhsd = torch.randn(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        k_bhsd = torch.randn(2, 4, 1, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        emb = torch.randn(1, 4, 32, device="cuda", dtype=torch.float32).repeat(1, 1, 2)
        cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
        _assert_pair_close(
            fn(q_bhsd, k_bhsd, cos, sin, 1, False, False),
            _pytorch_qk_rope(q_bhsd, k_bhsd, cos, sin, 1),
            torch.bfloat16, 2e-2, 2e-2,
        )

        q_tail = torch.randn(1, 1, 16, 512, device="cuda", dtype=torch.bfloat16)[..., -64:]
        k_tail = torch.randn(1, 1, 1, 512, device="cuda", dtype=torch.bfloat16)[..., -64:]
        angles = torch.randn(1, 1, 32, device="cuda", dtype=torch.float32)
        c1, s1 = angles.cos(), angles.sin()
        _assert_pair_close(
            fn(q_tail, k_tail, c1, s1, 2, True, False),
            (_deepseek_apply_tail_rope(q_tail, c1, s1), _deepseek_apply_tail_rope(k_tail, c1, s1)),
            torch.bfloat16, 1e-2, 1e-2,
        )

    def test_compile_lower_cudagraph_and_check(self) -> None:
        q, k, cos, sin, udim, inter, tail = rope_mod.inputs("1x1x16+1x64 bshd bfloat16", "cuda", seed=23)
        want = _pytorch_qk_rope(q, k, cos, sin, udim)

        class _Mod(torch.nn.Module):
            def forward(
                self, qi: torch.Tensor, ki: torch.Tensor, ci: torch.Tensor, si: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return cast(
                    tuple[torch.Tensor, torch.Tensor],
                    ops.fused_qk_rope(qi, ki, ci, si, udim, inter, tail),
                )

        gm = torch.export.export(_Mod(), (q, k, cos, sin)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertTrue(any("vxpu_triton.fused_qk_rope" in str(n.target) for n in gm.graph.nodes))
        _assert_pair_close(cast(tuple[torch.Tensor, torch.Tensor], gm(q, k, cos, sin)), want, torch.bfloat16, 2e-2, 2e-2)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        _assert_pair_close(cast(tuple[torch.Tensor, torch.Tensor], compiled(q, k, cos, sin)), want, torch.bfloat16, 2e-2, 2e-2)

        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap = cast(tuple[torch.Tensor, torch.Tensor], gm(q, k, cos, sin))
        g.replay()
        torch.cuda.synchronize()
        _assert_pair_close(cap, want, torch.bfloat16, 2e-2, 2e-2)

        res = check.run_check("vxpu::fused_qk_rope", "gpu_triton", "1x1x16+1x64 bshd", device="cuda", repeat=3)
        self.assertTrue(res.passed, check.line(res))


if __name__ == "__main__":
    unittest.main()
