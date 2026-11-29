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

"""Tests for vxpu::gqa_attention custom op, SDPA reference, and CUDA Triton kernel."""

from typing import Any, cast
import unittest

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from . import ops, plan
from .kernel_tools import check
from .kernels import gqa_attention as gqa_mod


def _manual_gqa_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_position: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    bsz, hq, _, head_dim = q.shape
    hkv = k_cache.shape[1]
    s_max = k_cache.shape[2]
    groups = hq // hkv
    k = k_cache.unsqueeze(2).expand(bsz, hkv, groups, s_max, head_dim).reshape(bsz, hq, s_max, head_dim)
    v = v_cache.unsqueeze(2).expand(bsz, hkv, groups, s_max, head_dim).reshape(bsz, hq, s_max, head_dim)
    positions = torch.arange(s_max, device=q.device, dtype=cache_position.dtype)
    allowed = (positions.unsqueeze(0) <= cache_position.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v.float()).to(q.dtype)


class GQAAttentionTest(unittest.TestCase):
    """Tests vxpu::gqa_attention registration, validation, reference math, and kernel-check."""

    def test_reference_matches_manual_causal_gqa(self) -> None:
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            for shapes in (
                "1x1 hq=8 hkv=2 d=64 kv=32 pos=1",
                "1x1 hq=8 hkv=2 d=64 kv=32 pos=19",
                "1x4 hq=8 hkv=2 d=64 kv=32 pos=25",
                "2x3 hq=6 hkv=2 d=48 kv=24 pos=15",
            ):
                q, k_cache, v_cache, cache_position, scale = gqa_mod.inputs(
                    f"{shapes} {str(dtype).removeprefix('torch.')}", "cpu", seed=7
                )
                got = ops.gqa_attention(q, k_cache, v_cache, cache_position, scale)
                want = _manual_gqa_reference(q, k_cache, v_cache, cache_position, scale)
                torch.testing.assert_close(got, want, rtol=tol, atol=tol)

    def test_registration_and_metadata(self) -> None:
        impls = plan.REGISTRY["vxpu::gqa_attention"]
        names = [impl.name for impl in impls]
        self.assertIn("reference", names)
        self.assertIn("gpu_triton", names)
        self.assertLess(names.index("gpu_triton"), names.index("reference"))

        triton_impl = next(impl for impl in impls if impl.name == "gpu_triton")
        self.assertTrue(triton_impl.lowerable)
        self.assertEqual(triton_impl.devices, ("cuda",))
        self.assertIsNotNone(triton_impl.condition)
        assert triton_impl.condition is not None
        self.assertEqual(triton_impl.condition.max_rows, 8)

    def test_meta_and_fake_tensor_support(self) -> None:
        q = torch.empty((1, 32, 4, 128), dtype=torch.bfloat16, device="meta")
        k_cache = torch.empty((1, 4, 2048, 128), dtype=torch.bfloat16, device="meta")
        v_cache = torch.empty((1, 4, 2048, 128), dtype=torch.bfloat16, device="meta")
        cache_position = torch.empty((4,), dtype=torch.int64, device="meta")
        out_meta = ops.gqa_attention(q, k_cache, v_cache, cache_position, 128**-0.5)
        self.assertEqual(tuple(out_meta.shape), (1, 32, 4, 128))
        self.assertEqual(out_meta.dtype, torch.bfloat16)
        self.assertTrue(out_meta.is_meta)

        with FakeTensorMode():
            fq = torch.empty((1, 32, 1, 128), dtype=torch.bfloat16)
            fk = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16)
            fv = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16)
            fp = torch.empty((1,), dtype=torch.int64)
            fout = torch.ops.vxpu.gqa_attention(fq, fk, fv, fp, 128**-0.5)
            self.assertEqual(tuple(fout.shape), (1, 32, 1, 128))
            self.assertEqual(fout.dtype, torch.bfloat16)

    def test_active_bytes_uses_active_cache_prefix(self) -> None:
        args = gqa_mod.inputs("1x1 hq=32 hkv=4 d=128 kv=2048 pos=64", "cpu")
        out = ops.gqa_attention(*args)
        got = gqa_mod.active_bytes(args, out)
        # Q (8192) + out (8192) + K_active (65536) + V_active (65536) + pos (8)
        want = 2 * (1 * 32 * 1 * 128 * 2) + 2 * (1 * 4 * 64 * 128 * 2) + 8
        self.assertEqual(got, want)

    def test_validation_rejects_bad_inputs(self) -> None:
        q, k_cache, v_cache, cache_position, scale = gqa_mod.inputs("1x2 hq=8 hkv=2 d=64 kv=32 pos=16", "cpu")
        with self.assertRaises(ValueError):
            ops.gqa_attention(q[:, :7], k_cache, v_cache, cache_position, scale)
        with self.assertRaises(ValueError):
            ops.gqa_attention(q, k_cache, v_cache[:, :, :16], cache_position, scale)
        with self.assertRaises(ValueError):
            ops.gqa_attention(q, k_cache, v_cache, cache_position[:1], scale)
        with self.assertRaises(ValueError):
            ops.gqa_attention(q, k_cache, v_cache, cache_position, 0.0)
        with self.assertRaises(ValueError):
            ops.gqa_attention(q, k_cache.float(), v_cache.float(), cache_position, scale)

    def test_kernel_check_reference_cpu(self) -> None:
        res = check.run_check("vxpu::gqa_attention", "reference", "1x1 hq=8 hkv=2 d=64 kv=32 pos=16", device="cpu", repeat=1)
        self.assertTrue(res.passed)
        self.assertEqual(res.deviation, 0.0)


class GQAAttentionCUDATest(unittest.TestCase):
    """CUDA accuracy, edge-case, and CUDA-graph capture tests for vxpu::gqa_attention gpu_triton."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

    def test_gpu_triton_matches_reference_across_shapes_and_dtypes(self) -> None:
        cases = (
            ("1x1 hq=32 hkv=4 d=128 kv=64 pos=1", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=64 pos=64", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=512 pos=512", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=2048 pos=64", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=2048 pos=512", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=2048 pos=2048", torch.bfloat16, 2e-2),
            ("1x4 hq=32 hkv=4 d=128 kv=2048 pos=64", torch.bfloat16, 2e-2),
            ("1x4 hq=32 hkv=4 d=128 kv=2048 pos=512", torch.bfloat16, 2e-2),
            ("1x4 hq=32 hkv=4 d=128 kv=2048 pos=2048", torch.bfloat16, 2e-2),
            ("1x8 hq=32 hkv=4 d=128 kv=2048 pos=1024", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 kv=512 pos=300", torch.float16, 5e-3),
            ("1x4 hq=32 hkv=4 d=128 kv=512 pos=300", torch.float32, 1e-4),
            # Generic non-power-of-two GQA ratio, batch > 1, and head_dim != 128
            ("2x3 hq=6 hkv=2 d=80 kv=192 pos=130", torch.bfloat16, 2e-2),
            ("1x2 hq=4 hkv=4 d=64 kv=256 pos=73", torch.bfloat16, 2e-2),
        )
        triton_impl = next(i for i in plan.REGISTRY["vxpu::gqa_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::gqa_attention")
        assert ref_impl is not None

        for shape_spec, dtype, tol in cases:
            with self.subTest(shape=shape_spec, dtype=dtype):
                dtype_name = str(dtype).removeprefix("torch.")
                args = gqa_mod.inputs(f"{shape_spec} {dtype_name}", "cuda", seed=11)
                got = cast(torch.Tensor, triton_impl.fn(*args))
                want = cast(torch.Tensor, ref_impl.fn(*args))
                torch.testing.assert_close(got, want, rtol=tol, atol=tol)

    def test_gpu_triton_cuda_graph_capture_and_dynamic_cache_position_replay(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::gqa_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::gqa_attention")
        assert ref_impl is not None

        q, k_cache, v_cache, cache_position, scale = gqa_mod.inputs(
            "1x4 hq=32 hkv=4 d=128 kv=2048 pos=64", "cuda", seed=17
        )
        # Warm up Triton compilation outside CUDA graph capture.
        _ = triton_impl.fn(q, k_cache, v_cache, cache_position, scale)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_out = cast(torch.Tensor, triton_impl.fn(q, k_cache, v_cache, cache_position, scale))

        for active_len in (8, 64, 512, 1500, 2048):
            cache_position.copy_(
                torch.arange(active_len - 4, active_len, dtype=cache_position.dtype, device="cuda")
            )
            graph.replay()
            torch.cuda.synchronize()
            want = cast(torch.Tensor, ref_impl.fn(q, k_cache, v_cache, cache_position, scale))
            torch.testing.assert_close(captured_out, want, rtol=2e-2, atol=2e-2)

    def test_kernel_check_gpu_triton_cuda(self) -> None:
        for shape in (
            "1x1 hq=32 hkv=4 d=128 kv=2048 pos=64",
            "1x1 hq=32 hkv=4 d=128 kv=2048 pos=512",
            "1x1 hq=32 hkv=4 d=128 kv=2048",
            "1x4 hq=32 hkv=4 d=128 kv=2048",
        ):
            res: Any = check.run_check("vxpu::gqa_attention", "gpu_triton", shape, device="cuda", repeat=5)
            self.assertTrue(res.passed, check.line(res))


if __name__ == "__main__":
    unittest.main()
