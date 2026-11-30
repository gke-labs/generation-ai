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

"""Tests for vxpu::moe_topk_softmax under the kernel contract."""

import json
import unittest
from typing import Any

import torch
import torch.nn.functional as F

from . import ops, plan, plan_pb2
from .kernel_tools.check import run_check
from .kernels import moe_topk_softmax as router_mod
from .kernels.moe_topk_softmax.gpu_triton import MOE_TOPK_SOFTMAX_MAX_ROWS, gpu_triton


class MoeTopkSoftmaxKernelTest(unittest.TestCase):
    """Verifies vxpu::moe_topk_softmax reference math, tie-breaking, validation, and Triton CUDA kernel."""

    def test_reference_matches_explicit_softmax_and_renorm(self) -> None:
        """Verifies reference fp32 softmax, top-k selection, and optional weight renormalization."""
        gen = torch.Generator(device="cpu").manual_seed(31)
        ops_mod: Any = ops
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for renormalize in (True, False):
                logits = torch.randn((2, 3, 128), generator=gen, dtype=dtype)
                got_w, got_i = ops_mod.moe_topk_softmax(logits, 8, renormalize)

                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True, stable=True)
                want_w = sorted_probs[..., :8]
                want_i = sorted_ids[..., :8]
                if renormalize:
                    want_w = want_w / want_w.sum(dim=-1, keepdim=True)
                want_w = want_w.to(dtype)

                self.assertEqual(got_w.shape, (2, 3, 8))
                self.assertEqual(got_i.shape, (2, 3, 8))
                self.assertEqual(got_w.dtype, dtype)
                self.assertEqual(got_i.dtype, torch.int64)
                torch.testing.assert_close(got_w, want_w, rtol=0.0, atol=0.0)
                self.assertTrue(torch.equal(got_i, want_i))

    def test_reference_deterministic_lowest_index_tie_breaking(self) -> None:
        """Verifies exact ties select lowest expert indices deterministically."""
        ops_mod: Any = ops
        zeros = torch.zeros((2, 128), dtype=torch.bfloat16)
        w, idx = ops_mod.moe_topk_softmax(zeros, 8, True)
        expected_ids = torch.arange(8, dtype=torch.int64).unsqueeze(0).expand(2, 8)
        self.assertTrue(torch.equal(idx, expected_ids))
        torch.testing.assert_close(w, torch.full((2, 8), 0.125, dtype=torch.bfloat16))

    def test_validation_and_registration(self) -> None:
        """Verifies upfront argument validation, active_bytes, and kernel contract registration."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        logits, top_k, renormalize = router_mod.inputs("4x128 k=8", "cpu")
        ops_mod: Any = ops

        bad_cases: list[tuple[torch.Tensor, int, bool]] = [
            (torch.tensor(1.0), 1, True),
            (torch.zeros((2, 8), dtype=torch.int32), 2, True),
            (logits, 0, True),
            (logits, 129, True),
            (logits, True, True),
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                router_mod.validate_moe_topk_softmax_args(*bad)
            if not isinstance(bad[1], bool):
                with self.assertRaises(ValueError):
                    ops_mod.moe_topk_softmax(*bad)
                with FakeTensorMode():
                    f_logits = torch.empty(bad[0].shape, dtype=bad[0].dtype)
                    with self.assertRaises(ValueError):
                        ops_mod.moe_topk_softmax(f_logits, bad[1], bad[2])

        meta_w, meta_i = ops_mod.moe_topk_softmax(logits.to("meta"), top_k, renormalize)
        self.assertEqual(meta_w.shape, (4, 8))
        self.assertEqual(meta_i.shape, (4, 8))
        self.assertEqual(meta_w.dtype, logits.dtype)
        self.assertEqual(meta_i.dtype, torch.int64)

        op = "vxpu::moe_topk_softmax"
        self.assertIn(op, plan.REGISTRY)
        impl_names = [im.name for im in plan.REGISTRY[op]]
        self.assertIn("reference", impl_names)
        self.assertIn("gpu_triton", impl_names)
        self.assertLess(impl_names.index("gpu_triton"), impl_names.index("reference"))

        triton_impl = next(im for im in plan.REGISTRY[op] if im.name == "gpu_triton")
        self.assertEqual(triton_impl.devices, ("cuda",))
        self.assertTrue(triton_impl.lowerable)
        self.assertEqual(triton_impl.kind, plan_pb2.SITE_KIND_EXPERT_OP)
        assert triton_impl.condition is not None
        self.assertTrue(triton_impl.condition.HasField("max_rows"))
        self.assertEqual(triton_impl.condition.max_rows, MOE_TOPK_SOFTMAX_MAX_ROWS)

        res = run_check(op, "reference", "1x128 k=8", device="cpu", repeat=3)
        self.assertTrue(res.passed, res)
        self.assertEqual(res.bytes, 1 * 128 * 2 + 1 * 8 * 2 + 1 * 8 * 8)

        for bad_shape in ("", "128 k=8", "1x128", "0x128 k=8", "1x8 k=16", "1x128 k=8 renorm=2", "1x128 k=8 nope"):
            with self.assertRaises(ValueError):
                router_mod.inputs(bad_shape, "cpu")

    def test_gpu_triton_cuda_correctness_ties_and_graph_capture(self) -> None:
        """Verifies gpu_triton matches reference on CUDA including ties, 3D inputs, and CUDA graphs."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        triton_impl = next((im for im in plan.REGISTRY["vxpu::moe_topk_softmax"] if im.name == "gpu_triton"), None)
        if triton_impl is None or not triton_impl.applies or not triton_impl.applies(plan.Plan("cuda"), rows=1):
            self.skipTest("Triton CUDA not available")

        shapes = (
            "1x128 k=8",
            "4x128 k=8",
            "8x128 k=8",
            "1x128 k=8 renorm=0",
            "2x128 k=8 float16",
            "2x128 k=8 float32",
            "3x60 k=6",
            "1x8 k=2",
        )
        for shape in shapes:
            res = run_check(
                "vxpu::moe_topk_softmax",
                "gpu_triton",
                shape,
                device="cuda",
                repeat=3,
            )
            self.assertTrue(res.passed, f"shape={shape} failed: {res}")

        ops_mod: Any = ops
        ref_impl = plan.reference_of("vxpu::moe_topk_softmax")
        assert ref_impl is not None

        # Exact tie-breaking on all-zeros and partial ties must match reference deterministically.
        zeros = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda")
        got_zw, got_zi = gpu_triton(zeros, 8, True)
        want_zw, want_zi = ops_mod.call("vxpu::moe_topk_softmax", ref_impl.fn, zeros, 8, True)
        self.assertTrue(torch.equal(got_zi, want_zi))
        torch.testing.assert_close(got_zw, want_zw, rtol=1e-3, atol=1e-3)

        tied = torch.tensor(
            [[1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 0.5, 2.0, 3.0, 1.0] + [0.0] * 118],
            dtype=torch.bfloat16,
            device="cuda",
        )
        got_tw, got_ti = gpu_triton(tied, 8, True)
        want_tw, want_ti = ops_mod.call("vxpu::moe_topk_softmax", ref_impl.fn, tied, 8, True)
        self.assertTrue(torch.equal(got_ti, want_ti))
        torch.testing.assert_close(got_tw, want_tw, rtol=1e-3, atol=1e-3)

        # Verify 3D [B, S, E] inputs preserve leading shape.
        logits, top_k, renorm = router_mod.inputs("4x128 k=8", "cuda", seed=13)
        logits3d = logits.view(2, 2, 128)
        got_3w, got_3i = gpu_triton(logits3d, top_k, renorm)
        want_3w, want_3i = ops_mod.call("vxpu::moe_topk_softmax", ref_impl.fn, logits3d, top_k, renorm)
        self.assertEqual(got_3w.shape, (2, 2, 8))
        self.assertEqual(got_3i.shape, (2, 2, 8))
        self.assertTrue(torch.equal(got_3i, want_3i))
        torch.testing.assert_close(got_3w, want_3w, rtol=1e-2, atol=1e-2)

        # Verify CUDA graph capture and replay.
        cg_logits, cg_k, cg_r = router_mod.inputs("1x128 k=8", "cuda", seed=19)
        want_cw, want_ci = ops_mod.call("vxpu::moe_topk_softmax", ref_impl.fn, cg_logits, cg_k, cg_r)
        _ = gpu_triton(cg_logits, cg_k, cg_r)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_w, cg_i = gpu_triton(cg_logits, cg_k, cg_r)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cg_i, want_ci))
        torch.testing.assert_close(cg_w, want_cw, rtol=1e-2, atol=1e-2)

        # Verify planner selection dispatches gpu_triton for M <= 8 and falls back to reference for M > 8.
        p: Any = plan.Plan("cuda", given={"VXPU_PLAN_TABLE": json.dumps({"sites": []})})
        self.assertEqual(ops_mod.select("vxpu::moe_topk_softmax", cg_logits, cg_k, cg_r, plan=p).name, "gpu_triton")
        big_logits, big_k, big_r = router_mod.inputs("12x128 k=8", "cuda", seed=23)
        self.assertEqual(ops_mod.select("vxpu::moe_topk_softmax", big_logits, big_k, big_r, plan=p).name, "reference")
        with ops_mod.bound(p):
            w_small, i_small = ops_mod.moe_topk_softmax(cg_logits, cg_k, cg_r)
            self.assertTrue(torch.equal(i_small, want_ci))
            torch.testing.assert_close(w_small, want_cw, rtol=1e-2, atol=1e-2)
            w_big, i_big = ops_mod.moe_topk_softmax(big_logits, big_k, big_r)
            self.assertEqual(w_big.shape, (12, 8))
            self.assertEqual(i_big.shape, (12, 8))


if __name__ == "__main__":
    unittest.main()
