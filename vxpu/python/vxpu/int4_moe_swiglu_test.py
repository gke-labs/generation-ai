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

"""Tests for vxpu::int4_moe_swiglu under the kernel contract."""

import json
import unittest
from typing import Any

import torch

from . import ops, plan, plan_pb2
from .kernel_tools.check import run_check
from .kernels import int4_moe as int4_moe_mod
from .kernels import int4_moe_swiglu as swiglu_mod
from .kernels.int4_moe_swiglu.gpu_triton import INT4_MOE_SWIGLU_MAX_ROWS, gpu_triton


def _dequant_explicit(
    weight_q: torch.Tensor,
    zero_q: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Dequantizes one [K, N] expert weight matrix elementwise in float32."""
    K, N = int(weight_q.shape[0]), int(weight_q.shape[1])
    out = torch.empty((K, N), dtype=torch.float32)
    for k in range(K):
        g = k // group_size
        out[k] = (weight_q[k].float() - zero_q[g].float()) * scales[g].float()
    return out


class Int4MoeSwiGLUKernelTest(unittest.TestCase):
    """Verifies vxpu::int4_moe_swiglu reference math, validation, registration, and Triton CUDA kernel."""

    def test_reference_matches_explicit_per_expert_swiglu(self) -> None:
        """Verifies the reference matches explicit elementwise dequant and silu(gate) * up."""
        gen = torch.Generator(device="cpu").manual_seed(29)
        E = 6
        top_k = 2
        for group_size in (64, 128):
            K = group_size * 2
            I = group_size
            n_groups_k = K // group_size
            for dtype in (torch.bfloat16, torch.float16):
                gate_wq = torch.randint(0, 16, (E, K, I), generator=gen, dtype=torch.int32)
                gate_zq = torch.randint(0, 16, (E, n_groups_k, I), generator=gen, dtype=torch.int32)
                gate_qw, gate_qz = int4_moe_mod.pack_int4_experts(gate_wq, gate_zq)
                gate_sc = torch.empty((E, n_groups_k, I), dtype=torch.float32).uniform_(0.01, 0.08, generator=gen).to(dtype)

                up_wq = torch.randint(0, 16, (E, K, I), generator=gen, dtype=torch.int32)
                up_zq = torch.randint(0, 16, (E, n_groups_k, I), generator=gen, dtype=torch.int32)
                up_qw, up_qz = int4_moe_mod.pack_int4_experts(up_wq, up_zq)
                up_sc = torch.empty((E, n_groups_k, I), dtype=torch.float32).uniform_(0.01, 0.08, generator=gen).to(dtype)

                x = torch.randn((2, 2, K), generator=gen, dtype=dtype)
                topk_ids = torch.tensor([[[0, 3], [3, 5]], [[5, 0], [1, 3]]], dtype=torch.int64)

                expected = torch.zeros((2, 2, top_k, I), dtype=torch.float32)
                for b in range(2):
                    for s in range(2):
                        xb = x[b, s].float()
                        for r in range(top_k):
                            e = int(topk_ids[b, s, r].item())
                            wg = _dequant_explicit(gate_wq[e], gate_zq[e], gate_sc[e], group_size)
                            wu = _dequant_explicit(up_wq[e], up_zq[e], up_sc[e], group_size)
                            expected[b, s, r] = torch.nn.functional.silu(xb @ wg) * (xb @ wu)
                expected_out = expected.to(dtype)

                ops_mod: Any = ops
                got: torch.Tensor = ops_mod.int4_moe_swiglu(
                    x,
                    topk_ids,
                    gate_qw,
                    gate_sc,
                    gate_qz,
                    up_qw,
                    up_sc,
                    up_qz,
                )
                self.assertEqual(got.shape, (2, 2, top_k, I))
                self.assertEqual(got.dtype, dtype)
                torch.testing.assert_close(got, expected_out, rtol=1e-3, atol=1e-3)

    def test_validation_and_registration(self) -> None:
        """Verifies upfront argument validation, active_bytes, and kernel contract registration."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        args = swiglu_mod.inputs("2x128->64 e=4 k=2 g=64", "cpu")
        x, ids, gqw, gsc, gqz, uqw, usc, uqz = args
        ops_mod: Any = ops

        bad_cases: list[tuple[torch.Tensor, ...]] = [
            (x.to(torch.int32), ids, gqw, gsc, gqz, uqw, usc, uqz),
            (x, ids.to(torch.float32), gqw, gsc, gqz, uqw, usc, uqz),
            (x, ids[:1], gqw, gsc, gqz, uqw, usc, uqz),
            (x, ids, gqw.to(torch.int64), gsc, gqz, uqw, usc, uqz),
            (x, ids, gqw, gsc[0], gqz, uqw, usc, uqz),
            (x, ids, gqw, gsc, gqz[:, :, :4], uqw, usc, uqz),
            (x, ids, gqw, gsc, gqz, uqw[:2], usc[:2], uqz[:2]),
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                ops_mod.int4_moe_swiglu(*bad)
            with FakeTensorMode():
                fbad = tuple(torch.empty(t.shape, dtype=t.dtype) for t in bad)
                with self.assertRaises(ValueError):
                    ops_mod.int4_moe_swiglu(*fbad)

        out_meta: torch.Tensor = ops_mod.int4_moe_swiglu(*(t.to("meta") for t in args))
        self.assertEqual(out_meta.shape, (2, 2, 64))
        self.assertEqual(out_meta.dtype, x.dtype)

        bad_ids = ids.clone()
        bad_ids[0, 0] = 4
        with self.assertRaises(ValueError):
            ops_mod.int4_moe_swiglu(x, bad_ids, gqw, gsc, gqz, uqw, usc, uqz)

        op = "vxpu::int4_moe_swiglu"
        self.assertIn(op, plan.REGISTRY)
        impls = plan.REGISTRY[op]
        names = [im.name for im in impls]
        self.assertIn("reference", names)
        self.assertIn("gpu_triton", names)
        self.assertLess(names.index("gpu_triton"), names.index("reference"))

        triton_impl = next(im for im in impls if im.name == "gpu_triton")
        self.assertEqual(triton_impl.numerics, "rounding")
        self.assertEqual(triton_impl.devices, ("cuda",))
        self.assertEqual(triton_impl.kind, plan_pb2.SITE_KIND_EXPERT_OP)
        self.assertTrue(triton_impl.lowerable)
        self.assertIsNotNone(triton_impl.condition)
        assert triton_impl.condition is not None
        self.assertEqual(triton_impl.condition.max_rows, INT4_MOE_SWIGLU_MAX_ROWS)

        table = plan.load_table(json.dumps({"sites": [{"op": op, "impl": "gpu_triton"}]}))
        self.assertIsNotNone(table)

        res = run_check(op, "reference", "1x256->128 e=8 k=2", device="cpu", repeat=3)
        self.assertTrue(res.passed, f"CPU reference check failed: {res}")
        self.assertEqual(res.deviation, 0.0)

    def test_cuda_gpu_triton_accuracy_and_check(self) -> None:
        """Verifies gpu_triton matches the reference on CUDA across decode shapes, dtypes, and CUDA graphs."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        triton_impl = next((im for im in plan.REGISTRY["vxpu::int4_moe_swiglu"] if im.name == "gpu_triton"), None)
        plan_mod: Any = plan
        if triton_impl is None or triton_impl.applies is None or not triton_impl.applies(plan_mod.default_plan("cuda"), rows=1):
            self.skipTest("gpu_triton does not apply on this environment")

        shapes_list = [
            "1x256->128 e=8 k=2",
            "1x256->128 e=8 k=2 g=64",
            "4x256->128 e=8 k=2 float16",
            "1x2048->768 e=128 k=8",
            "4x2048->768 e=128 k=8",
            "8x2048->768 e=128 k=8",
        ]
        for shape in shapes_list:
            res = run_check(
                "vxpu::int4_moe_swiglu",
                "gpu_triton",
                shape,
                device="cuda",
                card=torch.cuda.get_device_name(0),
                bandwidth_gbs=300.0,
                floor="nominal",
                repeat=5,
            )
            self.assertTrue(res.passed, f"gpu_triton kernel-check failed on {shape}: {res}")

        # Verify 3D input shape preservation [B, S, K] -> [B, S, top_k, I] with int64 topk_ids.
        args = swiglu_mod.inputs("4x256->128 e=8 k=2", "cuda", seed=11)
        x3d = args[0].view(2, 2, 256)
        ids3d = args[1].to(torch.int64).view(2, 2, 2)
        ops_mod: Any = ops
        ref_impl = plan.reference_of("vxpu::int4_moe_swiglu")
        self.assertIsNotNone(ref_impl)
        assert ref_impl is not None
        got_3d = gpu_triton(x3d, ids3d, *args[2:])
        want_3d: torch.Tensor = ops_mod.call("vxpu::int4_moe_swiglu", ref_impl.fn, x3d, ids3d, *args[2:])
        self.assertEqual(got_3d.shape, (2, 2, 2, 128))
        self.assertEqual(got_3d.dtype, x3d.dtype)
        torch.testing.assert_close(got_3d, want_3d, rtol=1e-2, atol=1e-2)

        # Verify CUDA graph capture and replay succeed without host synchronization.
        cg_args = swiglu_mod.inputs("1x256->128 e=8 k=2", "cuda", seed=17)
        want_cg: torch.Tensor = ops_mod.call("vxpu::int4_moe_swiglu", ref_impl.fn, *cg_args)
        for _ in range(2):
            _ = gpu_triton(*cg_args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got_cg = gpu_triton(*cg_args)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(got_cg, want_cg, rtol=1e-2, atol=1e-2)

        # Verify out-of-range expert indices (-1 and E) do not fault and write zeros.
        oob_args = swiglu_mod.inputs("2x256->128 e=8 k=2", "cuda", seed=29)
        ox, oids = oob_args[0], oob_args[1].clone()
        oids[0, 1] = -1
        oids[1, 0] = 8
        got_oob = gpu_triton(ox, oids, *oob_args[2:])
        torch.cuda.synchronize()
        self.assertEqual(float(got_oob[0, 1].abs().max().item()), 0.0)
        self.assertEqual(float(got_oob[1, 0].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
