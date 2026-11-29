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

"""Numerical checks for vxpu::fused_add_rmsnorm and vxpu::fused_qk_norm_rope."""

import unittest
from typing import Any, cast

import torch

from . import lower, ops, plan
from .kernels import fused_add_rmsnorm as add_norm_mod
from .kernels import fused_qk_norm_rope as qk_rope_mod


class _FusedAddRMSNormModule(torch.nn.Module):
    """Minimal module exercising vxpu::fused_add_rmsnorm for export and lowering checks."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.fused_add_rmsnorm(x, residual, self.weight, self.eps),
        )


class _FusedQKNormRopeModule(torch.nn.Module):
    """Minimal module exercising vxpu::fused_qk_norm_rope for export and lowering checks."""

    def __init__(self, q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.q_weight = torch.nn.Parameter(q_weight, requires_grad=False)
        self.k_weight = torch.nn.Parameter(k_weight, requires_grad=False)
        self.eps = eps

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            ops.fused_qk_norm_rope(q, k, self.q_weight, self.k_weight, cos, sin, self.eps),
        )


class FusedNormRopeKernelTest(unittest.TestCase):
    """Verifies reference and CUDA Triton numerics for fused_add_rmsnorm and fused_qk_norm_rope."""

    def test_fused_add_rmsnorm_reference_cpu(self) -> None:
        for shape in ("1x2048", "4x2048 float16", "2x3x96 float32"):
            x, residual, weight, eps = add_norm_mod.inputs(shape, device="cpu", seed=7)
            normed, hidden = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.fused_add_rmsnorm(x, residual, weight, eps),
            )
            want_hidden = x + residual
            xf = want_hidden.to(torch.float32)
            want_normed = weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
            torch.testing.assert_close(hidden, want_hidden, rtol=0.0, atol=0.0)
            torch.testing.assert_close(normed, want_normed, rtol=0.0, atol=0.0)

    def test_fused_qk_norm_rope_reference_cpu(self) -> None:
        for shape in ("1x1x32+4x128", "1x4x32+4x128 float16", "2x3x8+2x64 float32"):
            q, k, qw, kw, cos, sin, eps = qk_rope_mod.inputs(shape, device="cpu", seed=11)
            q_out, k_out = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops.fused_qk_norm_rope(q, k, qw, kw, cos, sin, eps),
            )
            half = q.shape[-1] // 2
            qf = q.to(torch.float32)
            qn = qw * (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(q.dtype)
            kf = k.to(torch.float32)
            kn = kw * (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(k.dtype)
            c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
            want_q = (qn * c) + (torch.cat((-qn[..., half:], qn[..., :half]), dim=-1) * s)
            want_k = (kn * c) + (torch.cat((-kn[..., half:], kn[..., :half]), dim=-1) * s)
            torch.testing.assert_close(q_out, want_q, rtol=0.0, atol=0.0)
            torch.testing.assert_close(k_out, want_k, rtol=0.0, atol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_add_rmsnorm_gpu_triton_matches_reference(self) -> None:
        ops_mod: Any = ops
        ref = plan.reference_of("vxpu::fused_add_rmsnorm")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fused_add_rmsnorm"] if i.name == "gpu_triton")
        assert ref is not None
        for shape, tol in (
            ("1x2048", 2e-2),
            ("4x2048", 2e-2),
            ("1x2048 float16", 5e-3),
            ("2x3x192", 2e-2),
            ("1x10240", 2e-2),
        ):
            args = add_norm_mod.inputs(shape, device="cuda", seed=13)
            got_n, got_h = cast(tuple[torch.Tensor, torch.Tensor], ops_mod.call("vxpu::fused_add_rmsnorm", triton_impl.fn, *args))
            want_n, want_h = cast(tuple[torch.Tensor, torch.Tensor], ops_mod.call("vxpu::fused_add_rmsnorm", ref.fn, *args))
            torch.testing.assert_close(got_h, want_h, rtol=tol, atol=tol)
            torch.testing.assert_close(got_n, want_n, rtol=tol, atol=tol)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_qk_norm_rope_gpu_triton_matches_reference(self) -> None:
        ops_mod: Any = ops
        ref = plan.reference_of("vxpu::fused_qk_norm_rope")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::fused_qk_norm_rope"] if i.name == "gpu_triton")
        assert ref is not None
        for shape, tol in (
            ("1x1x32+4x128", 2e-2),
            ("1x4x32+4x128", 2e-2),
            ("1x1x32+4x128 float16", 5e-3),
            ("2x3x8+2x96", 2e-2),
        ):
            args = qk_rope_mod.inputs(shape, device="cuda", seed=19)
            got_q, got_k = cast(tuple[torch.Tensor, torch.Tensor], ops_mod.call("vxpu::fused_qk_norm_rope", triton_impl.fn, *args))
            want_q, want_k = cast(tuple[torch.Tensor, torch.Tensor], ops_mod.call("vxpu::fused_qk_norm_rope", ref.fn, *args))
            torch.testing.assert_close(got_q, want_q, rtol=tol, atol=tol)
            torch.testing.assert_close(got_k, want_k, rtol=tol, atol=tol)

    def test_validation_rejects_mismatched_dtypes_and_nonfinite_eps(self) -> None:
        x, residual, weight, eps = add_norm_mod.inputs("1x2048", device="cpu", seed=1)
        with self.assertRaises(ValueError):
            ops.fused_add_rmsnorm(x, residual, weight.float(), eps)
        with self.assertRaises(ValueError):
            ops.fused_add_rmsnorm(x, residual, weight, float("nan"))
        with self.assertRaises(ValueError):
            ops.fused_add_rmsnorm(x, residual, weight, float("inf"))
        with self.assertRaises(ValueError):
            ops.fused_add_rmsnorm(x, residual, weight, -1e-6)

        q, k, qw, kw, cos, sin, qk_eps = qk_rope_mod.inputs("1x1x32+4x128", device="cpu", seed=2)
        for bad_args in (
            (q, k, qw.float(), kw, cos, sin, qk_eps),
            (q, k, qw, kw.float(), cos, sin, qk_eps),
            (q, k, qw, kw, cos.float(), sin.float(), qk_eps),
            (q, k, qw, kw, cos.float(), sin, qk_eps),
            (q, k, qw, kw, cos, sin, float("nan")),
            (q, k, qw, kw, cos, sin, float("inf")),
            (q, k, qw, kw, cos, sin, -1e-6),
        ):
            with self.assertRaises(ValueError):
                ops.fused_qk_norm_rope(*bad_args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_lower_and_cudagraph_capture_cuda(self) -> None:
        """Verifies both ops lower to vxpu_triton and match reference under CUDA graph capture/replay."""
        ops_mod: Any = ops
        ref_add = plan.reference_of("vxpu::fused_add_rmsnorm")
        ref_qk = plan.reference_of("vxpu::fused_qk_norm_rope")
        assert ref_add is not None and ref_qk is not None

        x, residual, weight, eps = add_norm_mod.inputs("1x2048", device="cuda", seed=3)
        ep_add = torch.export.export(_FusedAddRMSNormModule(weight, eps).eval(), (x, residual))
        gm_add = ep_add.module()
        rep_add = lower.lower(gm_add, plan.Plan("cuda"))
        self.assertEqual(rep_add["vxpu::fused_add_rmsnorm"]["lowered"]["gpu_triton"], 1)

        s_x, s_res = x.clone(), residual.clone()
        # Warm up Triton compilation on a side stream before CUDA graph capture.
        _ = gm_add(s_x, s_res)
        torch.cuda.synchronize()
        g_add = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_add):
            out_n, out_h = cast(tuple[torch.Tensor, torch.Tensor], gm_add(s_x, s_res))
        for seed in (3, 31):
            nx, nres, _, _ = add_norm_mod.inputs("1x2048", device="cuda", seed=seed)
            s_x.copy_(nx)
            s_res.copy_(nres)
            g_add.replay()
            torch.cuda.synchronize()
            want_n, want_h = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_mod.call("vxpu::fused_add_rmsnorm", ref_add.fn, nx, nres, weight, eps),
            )
            torch.testing.assert_close(out_n, want_n, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_h, want_h, rtol=2e-2, atol=2e-2)

        q, k, qw, kw, cos, sin, qk_eps = qk_rope_mod.inputs("1x1x32+4x128", device="cuda", seed=5)
        ep_qk = torch.export.export(_FusedQKNormRopeModule(qw, kw, qk_eps).eval(), (q, k, cos, sin))
        gm_qk = ep_qk.module()
        rep_qk = lower.lower(gm_qk, plan.Plan("cuda"))
        self.assertEqual(rep_qk["vxpu::fused_qk_norm_rope"]["lowered"]["gpu_triton"], 1)

        s_q, s_k, s_cos, s_sin = q.clone(), k.clone(), cos.clone(), sin.clone()
        _ = gm_qk(s_q, s_k, s_cos, s_sin)
        torch.cuda.synchronize()
        g_qk = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_qk):
            out_q, out_k = cast(tuple[torch.Tensor, torch.Tensor], gm_qk(s_q, s_k, s_cos, s_sin))
        for seed in (5, 37):
            nq, nk, _, _, ncos, nsin, _ = qk_rope_mod.inputs("1x1x32+4x128", device="cuda", seed=seed)
            s_q.copy_(nq)
            s_k.copy_(nk)
            s_cos.copy_(ncos)
            s_sin.copy_(nsin)
            g_qk.replay()
            torch.cuda.synchronize()
            want_q, want_k = cast(
                tuple[torch.Tensor, torch.Tensor],
                ops_mod.call("vxpu::fused_qk_norm_rope", ref_qk.fn, nq, nk, qw, kw, ncos, nsin, qk_eps),
            )
            torch.testing.assert_close(out_q, want_q, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_k, want_k, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
