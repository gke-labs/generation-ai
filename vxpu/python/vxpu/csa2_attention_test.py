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

"""Tests for vxpu::csa2_attention custom op, reference implementation, and Triton CUDA kernel."""

from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import csa2_attention as csa2_mod


def _manual_csa2_reference(
    q: torch.Tensor,
    rows: torch.Tensor,
    valid: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    num_heads = q.shape[2]
    rows_f = rows.float()
    scores = torch.einsum("bmhd,bmtd->bmht", q.float(), rows_f) * scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, num_heads, 1)
    smax = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    p = torch.exp(scores - smax)
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink - smax)
    return (torch.einsum("bmht,bmtd->bmhd", p, rows_f) / denom).to(q.dtype)


class CSA2AttentionTest(unittest.TestCase):
    """Tests vxpu::csa2_attention registration, reference math, FakeTensor, and validation."""

    def test_reference_matches_formula_and_all_masked(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dtype_name = str(dtype).removeprefix("torch.")
            for t_len in (1, 17, 128):
                q, rows, valid, sink, scale = csa2_mod.inputs(
                    f"2x3 h=8 t={t_len} d=64 {dtype_name}", "cpu", seed=t_len
                )
                got = ops.csa2_attention(q, rows, valid, sink, scale)
                want = _manual_csa2_reference(q, rows, valid, sink, scale)
                self.assertEqual(got.dtype, dtype)
                torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)

        # All-masked rows stay finite (zero) for both finite and -inf attn_sink.
        q, rows, valid, sink, scale = csa2_mod.inputs("1x2 h=16 t=32 d=128 float32", "cpu", seed=7)
        for test_sink in (sink, torch.full_like(sink, float("-inf"))):
            out = ops.csa2_attention(q, rows, torch.zeros_like(valid), test_sink, scale)
            self.assertTrue(torch.isfinite(out).all().item())
            torch.testing.assert_close(out, torch.zeros_like(q), atol=0.0, rtol=0.0)

    def test_fake_meta_validation_and_kernel_check(self) -> None:
        with FakeTensorMode():
            fq = torch.empty(1, 2, 16, 128, dtype=torch.bfloat16)
            fr = torch.empty(1, 2, 128, 128, dtype=torch.bfloat16)
            fv = torch.ones(1, 2, 128, dtype=torch.bool)
            fs = torch.zeros(16, dtype=torch.float32)
            fout = torch.ops.vxpu.csa2_attention(fq, fr, fv, fs, 128**-0.5)
            self.assertEqual(tuple(fout.shape), (1, 2, 16, 128))
            self.assertEqual(fout.dtype, torch.bfloat16)

        q, rows, valid, sink, scale = csa2_mod.inputs("1x1 h=8 t=16 d=64", "cpu")
        with self.assertRaises(ValueError):
            ops.csa2_attention(q, rows, valid.to(torch.int32), sink, scale)
        with self.assertRaises(ValueError):
            ops.csa2_attention(q, rows, valid, sink[:4], scale)
        with self.assertRaises(ValueError):
            ops.csa2_attention(q, rows, valid, sink, 0.0)

        res = check.run_check("vxpu::csa2_attention", "reference", "1x1 h=8 t=32 d=64", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class CSA2AttentionCudaTest(unittest.TestCase):
    """Tests Triton CUDA parity, all-masked sink-only rows, torch.compile, and CUDA graphs."""

    def test_triton_matches_reference_dtypes_and_lengths(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::csa2_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::csa2_attention")
        assert ref_impl is not None

        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        for dtype, (atol, rtol) in tols.items():
            dtype_name = str(dtype).removeprefix("torch.")
            for d_dim in (64, 128):
                for t_len in (1, 17, 128, 640):
                    args = csa2_mod.inputs(
                        f"1x2 h=16 t={t_len} d={d_dim} {dtype_name}", "cuda", seed=t_len + d_dim
                    )
                    got = cast(torch.Tensor, triton_impl.fn(*args))
                    want = cast(torch.Tensor, ref_impl.fn(*args))
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    def test_all_masked_and_broadcast_valid(self) -> None:
        ref_impl = plan.reference_of("vxpu::csa2_attention")
        assert ref_impl is not None
        q, rows, valid, sink, scale = csa2_mod.inputs("2x3 h=16 t=128 d=128 bfloat16", "cuda", seed=11)
        # All-masked row + broadcast valid (stride(0) == 0, matching DeepSeekV41Attention).
        v_zero = torch.zeros(1, 3, 128, dtype=torch.bool, device="cuda").expand(2, 3, 128)
        for test_sink in (sink, torch.full_like(sink, float("-inf"))):
            out = ops.csa2_attention(q, rows, v_zero, test_sink, scale)
            ref = cast(torch.Tensor, ref_impl.fn(q, rows, v_zero, test_sink, scale))
            self.assertTrue(torch.isfinite(out).all().item())
            torch.testing.assert_close(out, torch.zeros_like(q), atol=0.0, rtol=0.0)
            torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)

        v_bcast = valid[:1].expand(2, 3, 128)
        got = ops.csa2_attention(q, rows, v_bcast, sink, scale)
        want = _manual_csa2_reference(q, rows, v_bcast, sink, scale)
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)

    def test_compile_lower_and_cudagraph_capture(self) -> None:
        q, rows, valid, sink, scale = csa2_mod.inputs("1x1 h=16 t=128 d=128 bfloat16", "cuda", seed=19)
        want = _manual_csa2_reference(q, rows, valid, sink, scale)

        class _Mod(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                r_in: torch.Tensor,
                v_in: torch.Tensor,
                s_in: torch.Tensor,
            ) -> torch.Tensor:
                return ops.csa2_attention(q_in, r_in, v_in, s_in, scale)

        ep = torch.export.export(_Mod(), (q, rows, valid, sink))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertTrue(any("vxpu_triton.csa2_attention" in str(n.target) for n in gm.graph.nodes))
        torch.testing.assert_close(cast(torch.Tensor, gm(q, rows, valid, sink)), want, atol=2e-2, rtol=2e-2)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        torch.testing.assert_close(cast(torch.Tensor, compiled(q, rows, valid, sink)), want, atol=2e-2, rtol=2e-2)

        # Warm up Triton compilation outside CUDA graph capture, then capture and replay.
        _ = ops.csa2_attention(q, rows, valid, sink, scale)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = ops.csa2_attention(q, rows, valid, sink, scale)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, want, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
