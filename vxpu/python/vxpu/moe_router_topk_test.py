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

"""Tests for vxpu::moe_router_topk reference and Triton CUDA kernels."""

import json
from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, plan_pb2, testutil
from .kernel_tools import check
from .kernels import moe_router_topk as router_mod
from .kernels.moe_router_topk.gpu_triton import (
    MOE_ROUTER_TOPK_EXACT_ROWS,
    gpu_triton,
)
from .models.deepseek_v41 import DeepSeekV41Config, DeepSeekV41Gate


def _deepseek_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scoring_func: str,
    gate_temp: float,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = DeepSeekV41Config(
        hidden_size=int(weight.shape[1]),
        n_routed_experts=int(weight.shape[0]),
        num_experts_per_tok=top_k,
        scoring_func=scoring_func,
        gate_temp=gate_temp,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        num_hidden_layers=1,
        num_attention_heads=8,
        o_groups=2,
        head_dim=16,
        qk_rope_head_dim=8,
    )
    gate = DeepSeekV41Gate(cfg)
    with torch.no_grad():
        gate.weight = torch.nn.Parameter(weight, requires_grad=False)
        gate.e_score_correction_bias = torch.nn.Parameter(bias, requires_grad=False)
    return gate(x)


class MoeRouterTopkTest(unittest.TestCase):
    """Tests CPU reference parity with DeepSeekV41Gate, tie-breaking, validation, and catalog metadata."""

    def test_reference_matches_deepseek_v41_gate(self) -> None:
        ops_mod: Any = ops
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for scoring_func in ("sqrtsoftplus", "sigmoid", "softmax"):
                for norm_topk_prob in (True, False):
                    for top_k, gate_temp, scale in ((1, 1.0, 1.5), (6, 0.7, 2.5)):
                        x, w, b, k, sf, temp, norm, sc = router_mod.inputs(
                            f"3x128->32 k={top_k} scoring={scoring_func} temp={gate_temp} "
                            f"norm={int(norm_topk_prob)} scale={scale} {dt}",
                            "cpu",
                            seed=top_k + (10 if norm_topk_prob else 0),
                        )
                        got_idx, got_w = ops_mod.moe_router_topk(x, w, b, k, sf, temp, norm, sc)
                        want_idx, want_w = _deepseek_gate(x, w, b, k, sf, temp, norm, sc)
                        self.assertEqual(got_idx.dtype, torch.int64)
                        self.assertEqual(got_w.dtype, torch.float32)
                        self.assertTrue(torch.equal(got_idx, want_idx))
                        torch.testing.assert_close(got_w, want_w, atol=0.0, rtol=0.0)

    def test_bias_steers_selection_and_deterministic_ties(self) -> None:
        ops_mod: Any = ops
        x = torch.zeros((1, 16), dtype=torch.bfloat16)
        w = torch.zeros((16, 16), dtype=torch.bfloat16)
        bias = torch.zeros((16,), dtype=torch.float32)
        idx, weights = ops_mod.moe_router_topk(x, w, bias, 6, "sqrtsoftplus", 1.0, True, 1.5)
        self.assertTrue(torch.equal(idx, torch.arange(6, dtype=torch.int64).unsqueeze(0)))
        torch.testing.assert_close(weights, torch.full((1, 6), 0.25, dtype=torch.float32), atol=1e-6, rtol=0.0)

        # Negative and positive biases steer top-k selection without altering gathered scores.
        bias2 = torch.full((16,), -5.0, dtype=torch.float32)
        bias2[10] = 3.0
        bias2[4] = 3.0
        bias2[15] = 2.0
        idx2, w2 = ops_mod.moe_router_topk(x, w, bias2, 3, "sigmoid", 1.0, False, 2.0)
        self.assertEqual(idx2[0].tolist(), [4, 10, 15])
        torch.testing.assert_close(w2, torch.full((1, 3), 1.0, dtype=torch.float32), atol=1e-6, rtol=0.0)

    def test_fake_meta_validation_registration_and_check(self) -> None:
        ops_mod: Any = ops
        with FakeTensorMode():
            fx = torch.empty(1, 5120, dtype=torch.bfloat16)
            fw = torch.empty(384, 5120, dtype=torch.bfloat16)
            fb = torch.empty(384, dtype=torch.float32)
            fidx, fwts = torch.ops.vxpu.moe_router_topk(fx, fw, fb, 6, "sqrtsoftplus", 1.0, True, 1.5)
            self.assertEqual((tuple(fidx.shape), fidx.dtype), ((1, 6), torch.int64))
            self.assertEqual((tuple(fwts.shape), fwts.dtype), ((1, 6), torch.float32))

        x, w, b, k, sf, temp, norm, sc = router_mod.inputs("1x64->16 k=6", "cpu")
        meta_idx, meta_w = ops_mod.moe_router_topk(x.to("meta"), w.to("meta"), b.to("meta"), k, sf, temp, norm, sc)
        self.assertEqual((tuple(meta_idx.shape), meta_idx.dtype), ((1, 6), torch.int64))
        self.assertEqual((tuple(meta_w.shape), meta_w.dtype), ((1, 6), torch.float32))

        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x[:, :32], w, b, k, sf, temp, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b[:8], k, sf, temp, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b, 0, sf, temp, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b, 17, sf, temp, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b, k, "unknown", temp, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b, k, sf, 0.0, norm, sc)
        with self.assertRaises(ValueError):
            ops_mod.moe_router_topk(x, w, b, k, sf, temp, norm, float("nan"))

        op = "vxpu::moe_router_topk"
        self.assertIn(op, plan.REGISTRY)
        impl_names = [im.name for im in plan.REGISTRY[op]]
        self.assertLess(impl_names.index("gpu_triton"), impl_names.index("reference"))
        triton_impl = next(im for im in plan.REGISTRY[op] if im.name == "gpu_triton")
        self.assertEqual(triton_impl.devices, ("cuda",))
        self.assertTrue(triton_impl.lowerable)
        self.assertEqual(triton_impl.kind, plan_pb2.SITE_KIND_EXPERT_OP)
        assert triton_impl.condition is not None
        self.assertTrue(triton_impl.condition.HasField("exact_rows"))
        self.assertEqual(triton_impl.condition.exact_rows, MOE_ROUTER_TOPK_EXACT_ROWS)

        res = check.run_check(op, "reference", "1x64->16 k=6", device="cpu", repeat=1)
        self.assertTrue(res.passed, check.line(res))
        expected_bytes = 1 * 64 * 2 + 16 * 64 * 2 + 16 * 4 + 1 * 6 * 8 + 1 * 6 * 4
        self.assertEqual(res.bytes, expected_bytes)


@testutil.requires_cuda_triton
class MoeRouterTopkCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity across E=16..512, scoring modes, ties, lowering, and CUDA graphs."""

    def test_triton_matches_reference_modes_dtypes_and_sizes(self) -> None:
        ref_impl = plan.reference_of("vxpu::moe_router_topk")
        assert ref_impl is not None
        ops_mod: Any = ops

        cases = (
            ("1x256->16 k=6 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 101),
            ("1x256->16 k=6 scoring=sigmoid temp=0.9 norm=1 scale=1.5 bfloat16", 102),
            ("1x256->16 k=6 scoring=softmax temp=1.1 norm=0 scale=1.0 bfloat16", 103),
            ("1x5120->16 k=6 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 1),
            ("1x5120->16 k=6 scoring=sigmoid temp=0.8 norm=1 scale=2.0 bfloat16", 2),
            ("1x5120->16 k=6 scoring=softmax temp=1.2 norm=0 scale=1.0 bfloat16", 3),
            ("1x5120->384 k=6 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 4),
            ("1x5120->384 k=6 scoring=sigmoid temp=0.5 norm=1 scale=1.5 bfloat16", 5),
            ("1x5120->384 k=6 scoring=softmax temp=1.0 norm=1 scale=1.5 bfloat16", 6),
            ("1x5120->384 k=1 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 7),
            ("1x5120->384 k=16 scoring=sqrtsoftplus temp=1.0 norm=0 scale=1.5 float16", 8),
            ("1x5120->512 k=8 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 float32", 9),
            ("1x300->37 k=5 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 10),
            ("1x1x5120->64 k=6 scoring=sqrtsoftplus temp=1.0 norm=1 scale=1.5 bfloat16", 11),
        )
        for shape, seed in cases:
            args = router_mod.inputs(shape, "cuda", seed=seed)
            got_idx, got_w = gpu_triton(*args)
            want_idx, want_w = ops_mod.call("vxpu::moe_router_topk", ref_impl.fn, *args)
            self.assertEqual(got_idx.shape, want_idx.shape, shape)
            self.assertEqual(got_w.shape, want_w.shape, shape)
            self.assertEqual(got_idx.dtype, torch.int64, shape)
            self.assertEqual(got_w.dtype, torch.float32, shape)
            self.assertTrue(torch.equal(got_idx, want_idx), f"index mismatch for {shape}: {got_idx} vs {want_idx}")
            torch.testing.assert_close(got_w, want_w, atol=1e-4, rtol=1e-4, msg=f"weight mismatch for {shape}")

        for shape in ("1x5120->16 k=6", "1x5120->384 k=6"):
            res = check.run_check("vxpu::moe_router_topk", "gpu_triton", shape, device="cuda", repeat=3)
            self.assertTrue(res.passed, check.line(res))

    def test_triton_extreme_logits_negative_bias_and_ties(self) -> None:
        ref_impl = plan.reference_of("vxpu::moe_router_topk")
        assert ref_impl is not None
        ops_mod: Any = ops

        # Ties with negative biases across both single-launch (E=16) and 2-stage (E=384).
        for num_experts in (16, 384):
            x = torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda")
            w = torch.zeros((num_experts, 128), dtype=torch.bfloat16, device="cuda")
            bias = torch.full((num_experts,), -3.5, dtype=torch.float32, device="cuda")
            bias[num_experts - 1] = -1.0
            bias[7] = -1.0
            bias[2] = -1.0
            got_idx, got_w = gpu_triton(x, w, bias, 6, "sqrtsoftplus", 1.0, True, 1.5)
            want_idx, want_w = ops_mod.call(
                "vxpu::moe_router_topk", ref_impl.fn, x, w, bias, 6, "sqrtsoftplus", 1.0, True, 1.5
            )
            self.assertTrue(torch.equal(got_idx, want_idx))
            torch.testing.assert_close(got_w, want_w, atol=1e-5, rtol=1e-5)

            # Extreme positive and negative logits exercise softplus threshold and small-exp branches.
            x_ext = torch.ones((1, 64), dtype=torch.float32, device="cuda")
            w_ext = torch.zeros((num_experts, 64), dtype=torch.float32, device="cuda")
            w_ext[0, :] = 1.0   # logit = +64 (> 20)
            w_ext[1, :] = 2.0   # logit = +128 (> 88.7)
            w_ext[2, :] = -0.5  # logit = -32 (< -20)
            w_ext[3, :] = -2.0  # logit = -128 (exp underflow)
            b_ext = torch.linspace(-2.0, 2.0, num_experts, dtype=torch.float32, device="cuda")
            got_ei, got_ew = gpu_triton(x_ext, w_ext, b_ext, 6, "sqrtsoftplus", 1.0, True, 1.5)
            want_ei, want_ew = ops_mod.call(
                "vxpu::moe_router_topk", ref_impl.fn, x_ext, w_ext, b_ext, 6, "sqrtsoftplus", 1.0, True, 1.5
            )
            self.assertTrue(torch.equal(got_ei, want_ei))
            torch.testing.assert_close(got_ew, want_ew, atol=1e-5, rtol=1e-5)

    def test_planner_dispatch_lowering_compile_and_cudagraph(self) -> None:
        ops_mod: Any = ops
        x, w, b, k, sf, temp, norm, sc = router_mod.inputs("1x5120->384 k=6 bfloat16", "cuda", seed=19)
        want_idx, want_w = _deepseek_gate(x, w, b, k, sf, temp, norm, sc)

        p: Any = plan.Plan("cuda", given={"VXPU_PLAN_TABLE": json.dumps({"sites": []})})
        self.assertEqual(ops_mod.select("vxpu::moe_router_topk", x, w, b, k, sf, temp, norm, sc, plan=p).name, "gpu_triton")

        # M > 1 falls back to reference.
        x2, w2, b2, *_ = router_mod.inputs("2x5120->384 k=6 bfloat16", "cuda", seed=23)
        self.assertEqual(ops_mod.select("vxpu::moe_router_topk", x2, w2, b2, k, sf, temp, norm, sc, plan=p).name, "reference")

        # E > 512 falls back to reference.
        x_big, w_big, b_big, *_ = router_mod.inputs("1x128->600 k=6 bfloat16", "cuda", seed=29)
        self.assertEqual(
            ops_mod.select("vxpu::moe_router_topk", x_big, w_big, b_big, k, sf, temp, norm, sc, plan=p).name,
            "reference",
        )

        class _Mod(torch.nn.Module):
            def forward(
                self, x_in: torch.Tensor, w_in: torch.Tensor, b_in: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                res = ops_mod.moe_router_topk(x_in, w_in, b_in, k, sf, temp, norm, sc)
                return cast(torch.Tensor, res[0]), cast(torch.Tensor, res[1])

        ep = torch.export.export(_Mod(), (x, w, b))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.moe_router_topk" in t for t in targets))

        got_idx, got_w = gm(x, w, b)
        self.assertTrue(torch.equal(got_idx, want_idx))
        torch.testing.assert_close(got_w, want_w, atol=1e-4, rtol=1e-4)

        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        c_idx, c_w = compiled(x, w, b)
        self.assertTrue(torch.equal(c_idx, want_idx))
        torch.testing.assert_close(c_w, want_w, atol=1e-4, rtol=1e-4)

        _ = gm(x, w, b)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_idx, cg_w = gm(x, w, b)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_idx, want_idx))
        torch.testing.assert_close(cg_w, want_w, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
