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

"""Unit tests for vxpu::bf16_indexed_matvec (reference and Triton CUDA)."""

import unittest
from typing import Any, cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import lower, ops, plan, testutil, worker_server
from .kernels import bf16_indexed_matvec as op_mod


def _naive_index_select_bmm(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_indices: torch.Tensor,
) -> torch.Tensor:
    """Computes naive index_select + bmm baseline in float32 rounded to bfloat16."""
    E, N, K = weight.shape
    M, top_k = expert_indices.shape
    idx = expert_indices.to(torch.int64).clamp(0, E - 1).reshape(-1)
    w_sel = weight.index_select(0, idx).to(torch.float32)
    if x.ndim == 2:
        x_flat = x.repeat_interleave(top_k, dim=0)
    else:
        x_flat = x.reshape(M * top_k, K)
    out = torch.bmm(w_sel, x_flat.to(torch.float32).unsqueeze(-1)).squeeze(-1)
    return out.reshape(M, top_k, N).to(torch.bfloat16)


class _MatvecModule(torch.nn.Module):
    """Minimal module calling vxpu::bf16_indexed_matvec for export and lowering checks."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, ops.bf16_indexed_matvec(x, self.weight, expert_indices))


class BF16IndexedMatvecTest(unittest.TestCase):
    """Verifies contract, reference, Triton numerics, and compile/CUDA graph safety."""

    def test_registration_worker_resolve_meta_export_and_active_bytes(self) -> None:
        impls = {impl.name: impl for impl in plan.REGISTRY["vxpu::bf16_indexed_matvec"]}
        self.assertIn("gpu_triton", impls)
        self.assertIn("reference", impls)
        self.assertTrue(impls["gpu_triton"].lowerable)
        self.assertTrue(impls["reference"].lowerable)
        self.assertIn("bf16_indexed_matvec", dir(ops))

        resolved = worker_server.resolve_op("vxpu.bf16_indexed_matvec.default")
        self.assertIs(resolved, torch.ops.vxpu.bf16_indexed_matvec.default)

        x, w, idx = op_mod.inputs("1x128->64 e=64 k=6", device="cpu", seed=1)
        out_meta = cast(
            torch.Tensor,
            ops.bf16_indexed_matvec(x.to("meta"), w.to("meta"), idx.to("meta")),
        )
        self.assertTrue(out_meta.is_meta)
        self.assertEqual(out_meta.shape, (1, 6, 64))
        self.assertEqual(out_meta.dtype, torch.bfloat16)

        mod = _MatvecModule(w)
        ep = torch.export.export(mod, (x, idx))
        got = cast(torch.Tensor, ep.module()(x, idx))
        want = cast(torch.Tensor, ops.bf16_indexed_matvec(x, w, idx))
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)

        dup_idx = torch.tensor([[1, 1, 3, 1, 3, 5]], dtype=torch.int64)
        ab = op_mod.active_bytes((x, w, dup_idx), want)
        expected = x.numel() * 2 + dup_idx.numel() * 8 + want.numel() * 2 + 3 * (64 * 128 * 2)
        self.assertEqual(ab, expected)

    def test_reference_cpu_parity_m1_m8_e64_topk6_and_edge_cases(self) -> None:
        cases = (
            "1x256->192 e=64 k=6",
            "8x256->192 e=64 k=6",
            "1x192->256 e=64 k=6 3d",
            "8x192->256 e=64 k=6 3d",
            "3x173->97 e=16 k=4",
            "0x128->64 e=64 k=6",
        )
        for seed, shape in enumerate(cases):
            x, w, idx = op_mod.inputs(shape, device="cpu", seed=seed + 10)
            got = cast(torch.Tensor, torch.ops.vxpu.bf16_indexed_matvec.default(x, w, idx))
            want = _naive_index_select_bmm(x, w, idx)
            self.assertEqual(got.shape, (x.shape[0], idx.shape[1], w.shape[1]))
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)

        # Duplicate indices, int32 indices, and out-of-range clamping.
        x, w, _ = op_mod.inputs("2x64->48 e=8 k=4", device="cpu", seed=99)
        oob_idx = torch.tensor([[-3, 2, 2, 12], [0, 7, 7, 99]], dtype=torch.int32)
        got_oob = cast(torch.Tensor, ops.bf16_indexed_matvec(x, w, oob_idx))
        want_oob = _naive_index_select_bmm(x, w, oob_idx)
        torch.testing.assert_close(got_oob, want_oob, rtol=1e-2, atol=1e-2)

    def test_host_cpu_zero_copy_parity_and_lowering(self) -> None:
        class _WeightCopyGuard(TorchDispatchMode):
            weight_ptr: int = 0
            expert_numel: int = 0
            mm_calls: int = 0

            def __torch_dispatch__(
                self,
                func: Any,
                types: tuple[type, ...],
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                del types
                if func is torch.ops.aten.index_select.default:
                    if isinstance(args[0], torch.Tensor) and args[0].untyped_storage().data_ptr() == self.weight_ptr:
                        raise AssertionError("unexpected index_select materializing weight slices")
                if func in (torch.ops.aten.mm.default, torch.ops.aten.mm.out):
                    self.mm_calls += 1
                res = func(*args, **(kwargs or {}))
                if (
                    isinstance(res, torch.Tensor)
                    and res.untyped_storage().data_ptr() != self.weight_ptr
                    and res.numel() >= self.expert_numel
                ):
                    raise AssertionError(
                        f"unexpected weight-sized allocation {tuple(res.shape)} ({res.dtype}) in {func}"
                    )
                return res

        def make_guard(weight: torch.Tensor) -> _WeightCopyGuard:
            guard = _WeightCopyGuard()
            guard.weight_ptr = weight.untyped_storage().data_ptr()
            guard.expert_numel = weight[0].numel()
            guard.mm_calls = 0
            return guard

        ref = plan.reference_of("vxpu::bf16_indexed_matvec")
        assert ref is not None

        # Decode 2D/3D parity, exact match with bf16_indexed_matvec, and zero-copy weight access.
        for seed, spec in enumerate((
            "1x128->64 e=16 k=4",
            "1x128->64 e=16 k=4 3d",
            "8x128->64 e=16 k=4",
            "8x128->64 e=16 k=4 3d",
            "0x128->64 e=16 k=4",
        )):
            x, w, idx = op_mod.inputs(spec, device="cpu", seed=seed + 50)
            guard = make_guard(w)
            with guard:
                got_ref = cast(torch.Tensor, ref.fn(x, w, idx))
            if x.shape[0] > 0:
                flat_idx = idx.reshape(-1)
                unique_experts = len({int(flat_idx[i].item()) for i in range(flat_idx.numel())})
                self.assertEqual(guard.mm_calls, unique_experts)
            got_host = cast(torch.Tensor, ops.host_bf16_indexed_matvec(x, w, idx))
            want_naive = _naive_index_select_bmm(x, w, idx)
            self.assertTrue(torch.equal(got_host, got_ref))
            torch.testing.assert_close(got_host, want_naive, rtol=1e-2, atol=1e-2)

        # Duplicate indices on M=1 group into one matmul per unique expert.
        # Out-of-range clamping and non-contiguous inputs also match.
        x1, w1, _ = op_mod.inputs("1x128->64 e=8 k=4", device="cpu", seed=61)
        dup_m1 = torch.tensor([[-2, 0, 5, 11]], dtype=torch.int32)  # Clamps to [0, 0, 5, 7] (3 unique experts).
        guard_dup = make_guard(w1)
        with guard_dup:
            got_dup_ref = cast(torch.Tensor, ref.fn(x1, w1, dup_m1))
        self.assertEqual(guard_dup.mm_calls, 3)
        got_dup = cast(torch.Tensor, ops.host_bf16_indexed_matvec(x1, w1, dup_m1))
        self.assertTrue(torch.equal(got_dup, got_dup_ref))
        torch.testing.assert_close(got_dup, _naive_index_select_bmm(x1, w1, dup_m1), rtol=1e-2, atol=1e-2)

        x_nc = torch.randn((4, 256), dtype=torch.bfloat16)[::2, ::2]
        w_nc = (torch.randn((8, 128, 256), dtype=torch.float32) * 0.02).to(torch.bfloat16)[:, ::2, ::2]
        idx_nc = torch.tensor([[3, 3, 5, 5], [0, 0, 0, 0], [5, 1, 3, 7], [2, 2, 2, 2]], dtype=torch.int64)[::2, ::2]
        got_nc = cast(torch.Tensor, ops.host_bf16_indexed_matvec(x_nc, w_nc, idx_nc))
        torch.testing.assert_close(got_nc, _naive_index_select_bmm(x_nc, w_nc, idx_nc), rtol=1e-2, atol=1e-2)

        # CPU lowering uses the static traced fallback without failing on data-dependent control flow.
        x_low, w_low, idx_low = op_mod.inputs("2x64->32 e=8 k=4", device="cpu", seed=62)
        gm = torch.export.export(_MatvecModule(w_low), (x_low, idx_low)).module()
        lower.lower(gm, plan.Plan("cpu"))
        torch.testing.assert_close(
            cast(torch.Tensor, gm(x_low, idx_low)),
            _naive_index_select_bmm(x_low, w_low, idx_low),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_validation_rejects_bad_inputs(self) -> None:
        x, w, idx = op_mod.inputs("2x64->32 e=8 k=4", device="cpu", seed=5)
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x.unsqueeze(0).unsqueeze(0), w, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x.to(torch.float32), w, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x, w.to(torch.float16), idx)
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x, w, idx.to(torch.float32))
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x, w, idx[:-1])
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x[:, :-1], w, idx)
        with self.assertRaises(ValueError):
            op_mod.validate_bf16_indexed_matvec_args(x.unsqueeze(1).expand(2, 3, 64), w, idx)
        with self.assertRaises(ValueError):
            op_mod.inputs("2x64->32 e=8 k=4 2d 3d", device="cpu", seed=5)

    def test_context_shape_round_trip_2d_and_3d(self) -> None:
        for spec, want_key, want_x_shape in (
            ("2x64->32 e=8 k=4", "2x64->32 e=8 k=4 2d", (2, 64)),
            ("2x64->32 e=8 k=4 2d", "2x64->32 e=8 k=4 2d", (2, 64)),
            ("2x64->32 e=8 k=4 3d", "2x64->32 e=8 k=4 3d", (2, 4, 64)),
        ):
            x, w, idx = op_mod.inputs(spec, device="cpu", seed=3)
            self.assertEqual(tuple(x.shape), want_x_shape)
            dev, key, ctx = ops.context("vxpu::bf16_indexed_matvec", x, w, idx)
            self.assertEqual((dev, key, ctx), ("cpu", want_key, {"dtype": torch.bfloat16, "rows": 2}))
            x2, w2, idx2 = op_mod.inputs(key, device="cpu", seed=3)
            self.assertEqual((x2.shape, w2.shape, idx2.shape), (x.shape, w.shape, idx.shape))

    @testutil.requires_cuda_triton
    def test_gpu_triton_matches_naive_and_reference(self) -> None:
        ref = plan.reference_of("vxpu::bf16_indexed_matvec")
        triton_impl = next(i for i in plan.REGISTRY["vxpu::bf16_indexed_matvec"] if i.name == "gpu_triton")
        assert ref is not None

        cases = (
            "1x2048->2816 e=64 k=6",
            "8x2048->2816 e=64 k=6",
            "1x1408->2048 e=64 k=6 3d",
            "8x1408->2048 e=64 k=6 3d",
            "16x512->256 e=64 k=6",
            "5x173->97 e=16 k=4 3d",
            "0x256->128 e=64 k=6",
        )
        for seed, shape in enumerate(cases):
            x, w, idx = op_mod.inputs(shape, device="cuda", seed=seed + 20)
            want_naive = _naive_index_select_bmm(x, w, idx)
            want_ref = cast(torch.Tensor, ref.fn(x, w, idx))
            got = cast(torch.Tensor, triton_impl.fn(x, w, idx))
            self.assertEqual(got.shape, want_naive.shape)
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got, want_naive, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(got, want_ref, rtol=2e-2, atol=2e-2)

            dispatched = cast(torch.Tensor, torch.ops.vxpu.bf16_indexed_matvec.default(x, w, idx))
            torch.testing.assert_close(dispatched, got, rtol=0.0, atol=0.0)

        # Out-of-range clamping, duplicate indices, int32 dtype, and non-contiguous x.
        x_nc = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(x_nc.is_contiguous())
        _, w_s, _ = op_mod.inputs("4x256->128 e=8 k=4", device="cuda", seed=77)
        oob = torch.tensor([[-5, 2, 2, 9], [0, 7, 7, 42], [1, 1, 1, 1], [3, 4, 5, 6]], dtype=torch.int32, device="cuda")
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(x_nc, w_s, oob)),
            _naive_index_select_bmm(x_nc, w_s, oob),
            rtol=2e-2,
            atol=2e-2,
        )

    @testutil.requires_cuda_triton
    def test_gpu_compile_cuda_graph_and_lowering(self) -> None:
        x, w, idx = op_mod.inputs("8x512->256 e=64 k=6", device="cuda", seed=31)

        def fn(act: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, torch.ops.vxpu.bf16_indexed_matvec.default(act, w, expert_ids))

        compiled = cast(Any, torch.compile(fn, mode="reduce-overhead"))
        for step in range(3):
            step_x = torch.randn_like(x)
            step_idx = torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda")
            if step == 2:
                step_idx[0, 0] = -1
                step_idx[0, 1] = 64
            torch.testing.assert_close(
                cast(torch.Tensor, compiled(step_x, step_idx)),
                _naive_index_select_bmm(step_x, w, step_idx),
                rtol=2e-2,
                atol=2e-2,
            )

        # Explicit CUDA graph capture and replay.
        buf_x, buf_idx = x.clone(), idx.clone()
        _ = fn(buf_x, buf_idx)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf_y = fn(buf_x, buf_idx)
        buf_x.copy_(torch.randn_like(buf_x))
        buf_idx.copy_(torch.randint(0, 64, idx.shape, dtype=torch.int64, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        want_g = _naive_index_select_bmm(buf_x, w, buf_idx)
        torch.testing.assert_close(buf_y, want_g, rtol=2e-2, atol=2e-2)

        # Export + vxpu.lower lowering to vxpu_triton::bf16_indexed_matvec.
        mod = _MatvecModule(w)
        gm = torch.export.export(mod, (x, idx)).module()
        lower.lower(gm, plan.Plan("cuda"))
        self.assertIn("vxpu_triton.bf16_indexed_matvec", gm.code)
        torch.testing.assert_close(cast(torch.Tensor, gm(buf_x, buf_idx)), want_g, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
