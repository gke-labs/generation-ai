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

"""Tests for vxpu::paged_kv_write and vxpu::paged_gqa_attention custom ops and Triton kernels."""

import os
import tempfile
from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import aoti, lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import paged_gqa_attention as paged_gqa_mod


def _scatter_contiguous_to_pool(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    num_pages: int,
    page_size: int,
    active_len: int,
    *,
    poison_unused: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs logical [0, active_len) entries of contiguous caches into shuffled physical pools."""
    bsz, hkv, _s_max, head_dim = k_cache.shape
    fill = float("nan") if poison_unused else 0.0
    k_pool = torch.full((num_pages, hkv, page_size, head_dim), fill, dtype=k_cache.dtype, device=k_cache.device)
    v_pool = torch.full((num_pages, hkv, page_size, head_dim), fill, dtype=v_cache.dtype, device=v_cache.device)
    for b in range(bsz):
        for pos in range(active_len):
            phys = int(block_table[b, pos // page_size].item())
            slot = pos % page_size
            k_pool[phys, :, slot, :] = k_cache[b, :, pos, :]
            v_pool[phys, :, slot, :] = v_cache[b, :, pos, :]
    return k_pool, v_pool


class PagedKVTest(unittest.TestCase):
    """CPU/meta/export/validation tests for vxpu::paged_kv_write and vxpu::paged_gqa_attention."""

    def test_paged_write_and_attention_match_contiguous_gqa(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(42)
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            for bsz, hq, hkv, head_dim, page_size, num_pages, max_blocks, steps in (
                # Prefill -> decode -> speculative verify across shuffled pages.
                (1, 8, 2, 64, 16, 12, 8, (25, 1, 4, 1)),
                # Non-power-of-two page size and B > 1.
                (2, 6, 2, 48, 12, 20, 6, (17, 1, 3)),
            ):
                s_cap = max_blocks * page_size
                k_contig = torch.zeros((bsz, hkv, s_cap, head_dim), dtype=dtype)
                v_contig = torch.zeros((bsz, hkv, s_cap, head_dim), dtype=dtype)
                k_pool = torch.full((num_pages, hkv, page_size, head_dim), float("nan"), dtype=dtype)
                v_pool = torch.full((num_pages, hkv, page_size, head_dim), float("nan"), dtype=dtype)
                # Poison unused block_table entries with -1 to prove they are never read.
                block_table = torch.full((bsz, max_blocks), -1, dtype=torch.int32)
                perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32)
                next_free = 0
                pos_cursor = 0
                scale = float(head_dim**-0.5)

                for step_len in steps:
                    end_pos = pos_cursor + step_len
                    needed_blocks = (end_pos + page_size - 1) // page_size
                    for b in range(bsz):
                        for blk in range(needed_blocks):
                            if int(block_table[b, blk].item()) < 0:
                                block_table[b, blk] = perm[next_free]
                                next_free += 1

                    q = (torch.randn((bsz, hq, step_len, head_dim), generator=gen) * 0.5).to(dtype)
                    k = (torch.randn((bsz, hkv, step_len, head_dim), generator=gen) * 0.5).to(dtype)
                    v = (torch.randn((bsz, hkv, step_len, head_dim), generator=gen) * 0.5).to(dtype)
                    cache_pos = torch.arange(pos_cursor, end_pos, dtype=torch.int64)

                    k_contig.index_copy_(2, cache_pos, k)
                    v_contig.index_copy_(2, cache_pos, v)
                    ops.paged_kv_write(k, v, k_pool, v_pool, block_table, cache_pos)

                    got = ops.paged_gqa_attention(q, k_pool, v_pool, block_table, cache_pos, scale)
                    want = ops.gqa_attention(q, k_contig, v_contig, cache_pos, scale)
                    torch.testing.assert_close(got, want, rtol=tol, atol=tol)
                    pos_cursor = end_pos

    def test_registration_and_metadata(self) -> None:
        for op_name, triton_numerics in (
            ("vxpu::paged_kv_write", "bit-identical"),
            ("vxpu::paged_gqa_attention", "rounding"),
        ):
            impls = plan.REGISTRY[op_name]
            names = [impl.name for impl in impls]
            self.assertIn("reference", names)
            self.assertIn("gpu_triton", names)
            self.assertLess(names.index("gpu_triton"), names.index("reference"))
            triton_impl = next(impl for impl in impls if impl.name == "gpu_triton")
            self.assertTrue(triton_impl.lowerable)
            self.assertEqual(triton_impl.devices, ("cuda",))
            self.assertEqual(triton_impl.numerics, triton_numerics)
            self.assertIsNone(triton_impl.condition)

    def test_meta_fake_tensor_export_and_lower(self) -> None:
        q = torch.empty((1, 8, 4, 64), dtype=torch.bfloat16, device="meta")
        k = torch.empty((1, 2, 4, 64), dtype=torch.bfloat16, device="meta")
        v = torch.empty((1, 2, 4, 64), dtype=torch.bfloat16, device="meta")
        k_pool = torch.empty((16, 2, 16, 64), dtype=torch.bfloat16, device="meta")
        v_pool = torch.empty((16, 2, 16, 64), dtype=torch.bfloat16, device="meta")
        bt = torch.empty((1, 8), dtype=torch.int32, device="meta")
        pos = torch.empty((4,), dtype=torch.int64, device="meta")

        ops.paged_kv_write(k, v, k_pool, v_pool, bt, pos)
        out_meta = ops.paged_gqa_attention(q, k_pool, v_pool, bt, pos, 64**-0.5)
        self.assertEqual(tuple(out_meta.shape), (1, 8, 4, 64))
        self.assertEqual(out_meta.dtype, torch.bfloat16)
        self.assertTrue(out_meta.is_meta)

        with FakeTensorMode():
            fq = torch.empty((1, 8, 1, 64), dtype=torch.bfloat16)
            fk = torch.empty((1, 2, 1, 64), dtype=torch.bfloat16)
            fv = torch.empty((1, 2, 1, 64), dtype=torch.bfloat16)
            fkp = torch.empty((16, 2, 16, 64), dtype=torch.bfloat16)
            fvp = torch.empty((16, 2, 16, 64), dtype=torch.bfloat16)
            fbt = torch.empty((1, 8), dtype=torch.int32)
            fp = torch.empty((1,), dtype=torch.int64)
            torch.ops.vxpu.paged_kv_write(fk, fv, fkp, fvp, fbt, fp)
            fout = torch.ops.vxpu.paged_gqa_attention(fq, fkp, fvp, fbt, fp, 64**-0.5)
            self.assertEqual(tuple(fout.shape), (1, 8, 1, 64))
            self.assertEqual(fout.dtype, torch.bfloat16)

        class PagedStep(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("k_pool", torch.zeros((8, 2, 16, 32), dtype=torch.float32))
                self.register_buffer("v_pool", torch.zeros((8, 2, 16, 32), dtype=torch.float32))

            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                v_in: torch.Tensor,
                bt_in: torch.Tensor,
                pos_in: torch.Tensor,
            ) -> torch.Tensor:
                kp = cast(torch.Tensor, self.k_pool)
                vp = cast(torch.Tensor, self.v_pool)
                ops.paged_kv_write(k_in, v_in, kp, vp, bt_in, pos_in)
                return ops.paged_gqa_attention(q_in, kp, vp, bt_in, pos_in, 32**-0.5)

        mod = PagedStep()
        ex_q = torch.randn((1, 4, 2, 32), dtype=torch.float32)
        ex_k = torch.randn((1, 2, 2, 32), dtype=torch.float32)
        ex_v = torch.randn((1, 2, 2, 32), dtype=torch.float32)
        ex_bt = torch.tensor([[5, 2, 0, 0]], dtype=torch.int32)
        ex_pos = torch.tensor([0, 1], dtype=torch.int64)
        want = mod(ex_q, ex_k, ex_v, ex_bt, ex_pos)

        mod.k_pool.zero_()  # type: ignore[operator]
        mod.v_pool.zero_()  # type: ignore[operator]
        ep = torch.export.export(mod, (ex_q, ex_k, ex_v, ex_bt, ex_pos))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cpu"))
        got = cast(torch.Tensor, gm(ex_q, ex_k, ex_v, ex_bt, ex_pos))
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    def test_active_bytes_counts_only_active_tokens_and_blocks(self) -> None:
        args = paged_gqa_mod.inputs("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=64", "cpu")
        out = ops.paged_gqa_attention(*args)
        got = paged_gqa_mod.active_bytes(args, out)
        # Q (8192) + out (8192) + K/V active (2 * 4 * 64 * 128 * 2) + bt (4 * 4) + pos (8)
        want = 2 * (1 * 32 * 1 * 128 * 2) + 2 * (1 * 4 * 64 * 128 * 2) + (1 * 4 * 4) + 8
        self.assertEqual(got, want)

    def test_validation_rejects_bad_inputs(self) -> None:
        q, k_pool, v_pool, bt, pos, scale = paged_gqa_mod.inputs("1x2 hq=8 hkv=2 d=64 pages=8 ps=16 pos=16", "cpu")
        k = torch.randn((1, 2, 2, 64), dtype=q.dtype)
        v = torch.randn((1, 2, 2, 64), dtype=q.dtype)

        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v[:, :1], k_pool, v_pool, bt, pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool, v_pool, bt[0], pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool, v_pool, bt, pos[:1])
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q[:, :7], k_pool, v_pool, bt, pos, scale)
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool, v_pool[:4], bt, pos, scale)
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool, v_pool, bt, pos, 0.0)
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool.float(), v_pool.float(), bt, pos, scale)
        # Device-mismatch checks across all tensor arguments.
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v.to("meta"), k_pool, v_pool, bt, pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool.to("meta"), v_pool, bt, pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool, v_pool.to("meta"), bt, pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool, v_pool, bt.to("meta"), pos)
        with self.assertRaises(ValueError):
            ops.paged_kv_write(k, v, k_pool, v_pool, bt, pos.to("meta"))
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool.to("meta"), v_pool, bt, pos, scale)
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool, v_pool, bt.to("meta"), pos, scale)
        with self.assertRaises(ValueError):
            ops.paged_gqa_attention(q, k_pool, v_pool, bt, pos.to("meta"), scale)

    def test_negative_and_oob_positions_and_pages_cpu(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(77)
        bsz, hq, hkv, head_dim, num_pages, page_size, max_blocks = 1, 8, 2, 32, 6, 4, 3
        scale = float(head_dim**-0.5)
        k_pool = torch.full((num_pages, hkv, page_size, head_dim), 7.0, dtype=torch.float32)
        v_pool = torch.full((num_pages, hkv, page_size, head_dim), -3.0, dtype=torch.float32)
        # Logical block 0 -> page 2, block 1 -> -1 (unallocated), block 2 -> 99 (out of range).
        bt = torch.tensor([[2, -1, 99]], dtype=torch.int32)
        # pos=0 valid (page 2 slot 0), pos=-1 negative, pos=4 maps to phys -1, pos=8 maps to phys 99, pos=s_cap OOB.
        pos = torch.tensor([0, -1, 4, 8, max_blocks * page_size], dtype=torch.int64)
        k = torch.randn((bsz, hkv, 5, head_dim), generator=gen, dtype=torch.float32)
        v = torch.randn((bsz, hkv, 5, head_dim), generator=gen, dtype=torch.float32)

        ops.paged_kv_write(k, v, k_pool, v_pool, bt, pos)
        # Only page 2 slot 0 was written; page 0 slot 0 and the last page must remain untouched.
        torch.testing.assert_close(k_pool[2, :, 0, :], k[0, :, 0, :])
        torch.testing.assert_close(v_pool[2, :, 0, :], v[0, :, 0, :])
        self.assertTrue(torch.all(k_pool[0] == 7.0))
        self.assertTrue(torch.all(k_pool[-1] == 7.0))
        self.assertTrue(torch.all(k_pool[2, :, 1:, :] == 7.0))
        self.assertTrue(torch.all(v_pool[-1] == -3.0))

        # Attention with mixed negative and valid positions returns zeros for negative rows and finite outputs for valid rows.
        q = torch.randn((bsz, hq, 3, head_dim), generator=gen, dtype=torch.float32)
        attn_pos = torch.tensor([-1, 0, -2], dtype=torch.int64)
        out = ops.paged_gqa_attention(q, k_pool, v_pool, bt, attn_pos, scale)
        self.assertFalse(torch.isnan(out).any())
        self.assertTrue(torch.all(out[:, :, 0, :] == 0.0))
        self.assertTrue(torch.all(out[:, :, 2, :] == 0.0))
        # Row 1 attends solely to logical position 0 (page 2 slot 0), so its output equals v[0, :, 0, :] expanded to Hq.
        want_row1 = v[:, :, 0:1, :].repeat_interleave(hq // hkv, dim=1)
        torch.testing.assert_close(out[:, :, 1:2, :], want_row1, rtol=1e-5, atol=1e-5)

        # All-negative cache_position returns all zeros with no NaNs.
        out_all_neg = ops.paged_gqa_attention(q, k_pool, v_pool, bt, torch.tensor([-1, -1, -1], dtype=torch.int64), scale)
        self.assertTrue(torch.all(out_all_neg == 0.0))

        # Valid write targeting (page=0, slot=0) alongside invalid entries must not be clobbered.
        bt_zero = torch.tensor([[0, -1, 99]], dtype=torch.int32)
        ops.paged_kv_write(k, v, k_pool, v_pool, bt_zero, pos)
        torch.testing.assert_close(k_pool[0, :, 0, :], k[0, :, 0, :])
        torch.testing.assert_close(v_pool[0, :, 0, :], v[0, :, 0, :])
        self.assertTrue(torch.all(k_pool[-1] == 7.0))

    def test_kernel_check_reference_cpu(self) -> None:
        res = check.run_check(
            "vxpu::paged_gqa_attention",
            "reference",
            "1x1 hq=8 hkv=2 d=64 pages=16 ps=16 pos=40",
            device="cpu",
            repeat=1,
        )
        self.assertTrue(res.passed)
        self.assertEqual(res.deviation, 0.0)

    def test_torch_compile_fullgraph_and_parity(self) -> None:
        def paged_step(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            k_pool: torch.Tensor,
            v_pool: torch.Tensor,
            block_table: torch.Tensor,
            cache_position: torch.Tensor,
            scale: float,
        ) -> torch.Tensor:
            torch.ops.vxpu.paged_kv_write.default(k, v, k_pool, v_pool, block_table, cache_position)
            return torch.ops.vxpu.paged_gqa_attention.default(
                q, k_pool, v_pool, block_table, cache_position, scale
            )

        bsz, hq, hkv, head_dim, page_size, num_pages, max_blocks = 2, 8, 2, 64, 16, 16, 4
        s_max = max_blocks * page_size
        scale = float(head_dim**-0.5)
        gen = torch.Generator(device="cpu").manual_seed(123)
        try:
            for dynamic in (False, True):
                for dtype, idx_dtype, tol in (
                    (torch.float32, torch.int32, 1e-5),
                    (torch.bfloat16, torch.int64, 2e-2),
                    (torch.float16, torch.int32, 2e-2),
                ):
                    torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
                    compiled = cast(
                        Any,
                        torch.compile(paged_step, backend="inductor", fullgraph=True, dynamic=dynamic),
                    )
                    perm = torch.randperm(num_pages, generator=gen, dtype=idx_dtype)
                    block_table = perm[: bsz * max_blocks].reshape(bsz, max_blocks)
                    k_pool = torch.zeros((num_pages, hkv, page_size, head_dim), dtype=dtype)
                    v_pool = torch.zeros_like(k_pool)
                    k_contig = torch.zeros((bsz, hkv, s_max, head_dim), dtype=dtype)
                    v_contig = torch.zeros_like(k_contig)
                    pos_cursor = 0
                    for q_len in (6, 1, 3):
                        q = (torch.randn((bsz, hq, q_len, head_dim), generator=gen) * 0.5).to(dtype)
                        k = (torch.randn((bsz, hkv, q_len, head_dim), generator=gen) * 0.5).to(dtype)
                        v = (torch.randn((bsz, hkv, q_len, head_dim), generator=gen) * 0.5).to(dtype)
                        cache_pos = torch.arange(pos_cursor, pos_cursor + q_len, dtype=idx_dtype)
                        pos_cursor += q_len

                        k_contig.index_copy_(2, cache_pos.to(torch.int64), k)
                        v_contig.index_copy_(2, cache_pos.to(torch.int64), v)
                        want = ops.gqa_attention(q, k_contig, v_contig, cache_pos, scale)
                        got = cast(
                            torch.Tensor,
                            compiled(q, k, v, k_pool, v_pool, block_table, cache_pos, scale),
                        )
                        torch.testing.assert_close(got, want, rtol=tol, atol=tol)
                    want_kp, want_vp = _scatter_contiguous_to_pool(
                        k_contig, v_contig, block_table, num_pages, page_size, pos_cursor
                    )
                    self.assertTrue(torch.equal(k_pool, want_kp))
                    self.assertTrue(torch.equal(v_pool, want_vp))
        finally:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]


@testutil.requires_cuda
class PagedKVCUDATest(unittest.TestCase):
    """CUDA parity, unused-page isolation, lowering, and CUDA graph capture tests."""

    def test_paged_kv_write_gpu_triton_matches_reference(self) -> None:
        triton_write = next(i for i in plan.REGISTRY["vxpu::paged_kv_write"] if i.name == "gpu_triton")
        ref_write = plan.reference_of("vxpu::paged_kv_write")
        assert ref_write is not None

        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for bsz, hkv, seq_len, head_dim, num_pages, page_size, bt_dtype in (
                (1, 4, 1, 128, 32, 16, torch.int32),
                (1, 4, 4, 128, 32, 16, torch.int32),
                (1, 4, 64, 128, 32, 16, torch.int64),
                (2, 2, 19, 80, 24, 12, torch.int32),
            ):
                with self.subTest(dtype=dtype, bsz=bsz, seq_len=seq_len, page_size=page_size):
                    gen = torch.Generator(device="cpu").manual_seed(13)
                    k = torch.randn((bsz, hkv, seq_len, head_dim), generator=gen).to(dtype).cuda()
                    v = torch.randn((bsz, hkv, seq_len, head_dim), generator=gen).to(dtype).cuda()
                    kp_got = torch.zeros((num_pages, hkv, page_size, head_dim), dtype=dtype, device="cuda")
                    vp_got = torch.zeros_like(kp_got)
                    kp_ref = torch.zeros_like(kp_got)
                    vp_ref = torch.zeros_like(vp_got)
                    max_blocks = num_pages // bsz
                    perm = torch.randperm(num_pages, generator=gen, dtype=bt_dtype)
                    bt = perm[: bsz * max_blocks].reshape(bsz, max_blocks).cuda()
                    pos = torch.arange(5, 5 + seq_len, dtype=torch.int64, device="cuda")

                    triton_write.fn(k, v, kp_got, vp_got, bt, pos)
                    ref_write.fn(k, v, kp_ref, vp_ref, bt, pos)
                    self.assertTrue(torch.equal(kp_got, kp_ref))
                    self.assertTrue(torch.equal(vp_got, vp_ref))

    def test_paged_gqa_gpu_triton_matches_reference_and_contiguous(self) -> None:
        triton_attn = next(i for i in plan.REGISTRY["vxpu::paged_gqa_attention"] if i.name == "gpu_triton")
        ref_attn = plan.reference_of("vxpu::paged_gqa_attention")
        assert ref_attn is not None

        cases = (
            # Decode M=1 across short (single-stage) and long (split-KV) active lengths.
            ("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=1", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=64", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=512", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=2048", torch.bfloat16, 2e-2),
            ("1x1 hq=32 hkv=4 d=128 pages=128 ps=32 pos=2048", torch.bfloat16, 2e-2),
            # Speculative verify M=4 and M=8.
            ("1x4 hq=32 hkv=4 d=128 pages=256 ps=16 pos=64", torch.bfloat16, 2e-2),
            ("1x4 hq=32 hkv=4 d=128 pages=256 ps=16 pos=512", torch.bfloat16, 2e-2),
            ("1x4 hq=32 hkv=4 d=128 pages=256 ps=16 pos=2048", torch.bfloat16, 2e-2),
            ("1x8 hq=32 hkv=4 d=128 pages=256 ps=16 pos=1024", torch.bfloat16, 2e-2),
            # Prefill M > 8 (both cold start pos == M and prefix-cached pos > M).
            ("1x32 hq=32 hkv=4 d=128 pages=256 ps=16 pos=32", torch.bfloat16, 2e-2),
            ("1x64 hq=32 hkv=4 d=128 pages=256 ps=16 pos=192", torch.bfloat16, 2e-2),
            ("1x128 hq=32 hkv=4 d=128 pages=128 ps=32 pos=256", torch.bfloat16, 2e-2),
            # fp16, fp32, non-power-of-two GQA/page_size/head_dim, and B > 1.
            ("1x1 hq=32 hkv=4 d=128 pages=64 ps=16 pos=300", torch.float16, 5e-3),
            ("1x4 hq=32 hkv=4 d=128 pages=64 ps=16 pos=300", torch.float32, 1e-4),
            ("1x37 hq=8 hkv=2 d=64 pages=32 ps=12 pos=75", torch.float32, 1e-4),
            ("2x3 hq=6 hkv=2 d=80 pages=48 ps=8 pos=130", torch.bfloat16, 2e-2),
        )

        for shape_spec, dtype, tol in cases:
            with self.subTest(shape=shape_spec, dtype=dtype):
                dtype_name = str(dtype).removeprefix("torch.")
                args = paged_gqa_mod.inputs(f"{shape_spec} {dtype_name}", "cuda", seed=19)
                q, k_pool, v_pool, bt, pos, scale = args
                got = cast(torch.Tensor, triton_attn.fn(*args))
                want_ref = cast(torch.Tensor, ref_attn.fn(*args))
                torch.testing.assert_close(got, want_ref, rtol=tol, atol=tol)

                # Also compare against contiguous vxpu::gqa_attention on the same logical KV tokens.
                bsz, hkv, page_size, head_dim = (
                    q.shape[0],
                    k_pool.shape[1],
                    k_pool.shape[2],
                    k_pool.shape[3],
                )
                active_len = int(pos.max().item()) + 1
                active_blocks = (active_len + page_size - 1) // page_size
                phys = bt[:, :active_blocks].to(torch.int64)
                k_contig = k_pool[phys].permute(0, 2, 1, 3, 4).reshape(bsz, hkv, active_blocks * page_size, head_dim)
                v_contig = v_pool[phys].permute(0, 2, 1, 3, 4).reshape(bsz, hkv, active_blocks * page_size, head_dim)
                want_contig = ops.gqa_attention(q, k_contig, v_contig, pos, scale)
                torch.testing.assert_close(got, want_contig, rtol=tol, atol=tol)

    def test_negative_and_oob_positions_and_pages_cuda(self) -> None:
        triton_write = next(i for i in plan.REGISTRY["vxpu::paged_kv_write"] if i.name == "gpu_triton")
        ref_write = plan.reference_of("vxpu::paged_kv_write")
        triton_attn = next(i for i in plan.REGISTRY["vxpu::paged_gqa_attention"] if i.name == "gpu_triton")
        ref_attn = plan.reference_of("vxpu::paged_gqa_attention")
        assert ref_write is not None and ref_attn is not None

        gen = torch.Generator(device="cpu").manual_seed(91)
        bsz, hq, hkv, head_dim, num_pages, page_size, max_blocks = 1, 16, 4, 64, 16, 16, 8
        scale = float(head_dim**-0.5)

        # Write parity with valid, negative, >= s_cap positions and -1 / >= num_pages block_table entries.
        kp_got = torch.full((num_pages, hkv, page_size, head_dim), 5.0, dtype=torch.bfloat16, device="cuda")
        vp_got = torch.full_like(kp_got, -2.0)
        kp_ref = kp_got.clone()
        vp_ref = vp_got.clone()
        bt = torch.tensor([[3, 7, -1, 99, -1, -1, -1, -1]], dtype=torch.int32, device="cuda")
        write_pos = torch.tensor([0, 1, 16, -1, 32, 48, max_blocks * page_size], dtype=torch.int64, device="cuda")
        k = (torch.randn((bsz, hkv, 7, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
        v = (torch.randn((bsz, hkv, 7, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()

        triton_write.fn(k, v, kp_got, vp_got, bt, write_pos)
        ref_write.fn(k, v, kp_ref, vp_ref, bt, write_pos)
        self.assertTrue(torch.equal(kp_got, kp_ref))
        self.assertTrue(torch.equal(vp_got, vp_ref))
        # Last pool page must remain untouched despite -1 sentinels.
        self.assertTrue(torch.all(kp_got[-1] == 5.0))
        self.assertTrue(torch.all(vp_got[-1] == -2.0))

        # Valid write targeting (page=0, slot=0) alongside invalid entries must match bit-identically.
        bt_zero = torch.tensor([[0, 7, -1, 99, -1, -1, -1, -1]], dtype=torch.int32, device="cuda")
        triton_write.fn(k, v, kp_got, vp_got, bt_zero, write_pos)
        ref_write.fn(k, v, kp_ref, vp_ref, bt_zero, write_pos)
        self.assertTrue(torch.equal(kp_got, kp_ref))
        self.assertTrue(torch.equal(vp_got, vp_ref))
        self.assertTrue(torch.equal(kp_got[0, :, 0, :], k[0, :, 0, :]))

        # Device mismatch raises before Triton launch.
        with self.assertRaises(ValueError):
            triton_write.fn(k, v, kp_got, vp_got, bt.cpu(), write_pos)
        with self.assertRaises(ValueError):
            triton_attn.fn(
                torch.randn((bsz, hq, 1, head_dim), dtype=torch.bfloat16, device="cuda"),
                kp_got,
                vp_got,
                bt,
                torch.tensor([0], dtype=torch.int64, device="cpu"),
                scale,
            )

        # Attention parity for negative cache_position across M=1 (decode), M=4 (verify), and M=16 (prefill).
        for pos_list in (
            [-1],
            [-1, 0, 16, -1],
            [-1, -1, -1, -1],
            [-1, 0, 1, -1, 16, -1, 0, 1, -1, 16, 0, -1, 1, 16, -1, 0],
            [-1] * 16,
        ):
            with self.subTest(pos=pos_list):
                seq_len = len(pos_list)
                q = (torch.randn((bsz, hq, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
                attn_pos = torch.tensor(pos_list, dtype=torch.int64, device="cuda")
                got = cast(torch.Tensor, triton_attn.fn(q, kp_got, vp_got, bt, attn_pos, scale))
                want = cast(torch.Tensor, ref_attn.fn(q, kp_got, vp_got, bt, attn_pos, scale))
                self.assertFalse(torch.isnan(got).any())
                self.assertFalse(torch.isnan(want).any())
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
                for m, p in enumerate(pos_list):
                    if p < 0:
                        self.assertTrue(torch.all(got[:, :, m, :] == 0.0))

    def test_unused_pool_pages_are_never_read_on_gpu(self) -> None:
        triton_attn = next(i for i in plan.REGISTRY["vxpu::paged_gqa_attention"] if i.name == "gpu_triton")
        gen = torch.Generator(device="cpu").manual_seed(23)
        bsz, hq, hkv, head_dim, num_pages, page_size, max_blocks = 1, 16, 4, 128, 64, 16, 32
        active_len = 50
        active_blocks = (active_len + page_size - 1) // page_size

        k_contig = (torch.randn((bsz, hkv, active_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
        v_contig = (torch.randn((bsz, hkv, active_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
        perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32)
        bt = torch.full((bsz, max_blocks), -1, dtype=torch.int32, device="cuda")
        bt[0, :active_blocks] = perm[:active_blocks].cuda()
        k_pool, v_pool = _scatter_contiguous_to_pool(
            k_contig, v_contig, bt, num_pages, page_size, active_len, poison_unused=True
        )
        scale = float(head_dim**-0.5)

        for seq_len in (1, 4, 24):
            q = (torch.randn((bsz, hq, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
            pos = torch.arange(active_len - seq_len, active_len, dtype=torch.int64, device="cuda")
            got = cast(torch.Tensor, triton_attn.fn(q, k_pool, v_pool, bt, pos, scale))
            want = ops.gqa_attention(q, k_contig, v_contig, pos, scale)
            self.assertFalse(torch.isnan(got).any())
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

    def test_cuda_graph_capture_with_inplace_block_table_and_position_updates(self) -> None:
        triton_write = next(i for i in plan.REGISTRY["vxpu::paged_kv_write"] if i.name == "gpu_triton")
        triton_attn = next(i for i in plan.REGISTRY["vxpu::paged_gqa_attention"] if i.name == "gpu_triton")

        bsz, hq, hkv, head_dim = 1, 32, 4, 128
        num_pages, page_size, max_blocks = 128, 16, 64
        seq_len = 4
        scale = float(head_dim**-0.5)

        gen = torch.Generator(device="cpu").manual_seed(31)
        perm = torch.randperm(num_pages, generator=gen, dtype=torch.int32)

        k_pool = torch.full((num_pages, hkv, page_size, head_dim), float("nan"), dtype=torch.bfloat16, device="cuda")
        v_pool = torch.full((num_pages, hkv, page_size, head_dim), float("nan"), dtype=torch.bfloat16, device="cuda")
        k_contig = torch.zeros((bsz, hkv, max_blocks * page_size, head_dim), dtype=torch.bfloat16, device="cuda")
        v_contig = torch.zeros_like(k_contig)

        q_buf = torch.empty((bsz, hq, seq_len, head_dim), dtype=torch.bfloat16, device="cuda")
        k_buf = torch.empty((bsz, hkv, seq_len, head_dim), dtype=torch.bfloat16, device="cuda")
        v_buf = torch.empty((bsz, hkv, seq_len, head_dim), dtype=torch.bfloat16, device="cuda")
        bt_buf = torch.full((bsz, max_blocks), -1, dtype=torch.int32, device="cuda")
        pos_buf = torch.arange(0, seq_len, dtype=torch.int64, device="cuda")
        bt_buf[0, 0] = perm[0].item()

        # Warm up Triton compilation outside CUDA graph capture.
        q_buf.copy_((torch.randn((bsz, hq, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16))
        k_buf.copy_((torch.randn((bsz, hkv, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16))
        v_buf.copy_((torch.randn((bsz, hkv, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16))
        triton_write.fn(k_buf, v_buf, k_pool, v_pool, bt_buf, pos_buf)
        _ = triton_attn.fn(q_buf, k_pool, v_pool, bt_buf, pos_buf, scale)
        torch.cuda.synchronize()

        # Reset pool and capture write + attention once.
        k_pool.fill_(float("nan"))
        v_pool.fill_(float("nan"))
        bt_buf.fill_(-1)
        bt_buf[0, 0] = perm[0].item()
        pos_buf.copy_(torch.arange(0, seq_len, dtype=torch.int64, device="cuda"))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            triton_write.fn(k_buf, v_buf, k_pool, v_pool, bt_buf, pos_buf)
            captured_out = cast(torch.Tensor, triton_attn.fn(q_buf, k_pool, v_pool, bt_buf, pos_buf, scale))

        # Replay across many steps spanning multiple shuffled physical pages with no re-capture.
        allocated_blocks = 0
        for step in range(20):
            start_pos = step * seq_len
            end_pos = start_pos + seq_len
            needed_blocks = (end_pos + page_size - 1) // page_size
            while allocated_blocks < needed_blocks:
                bt_buf[0, allocated_blocks] = int(perm[allocated_blocks].item())
                allocated_blocks += 1

            q_step = (torch.randn((bsz, hq, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
            k_step = (torch.randn((bsz, hkv, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
            v_step = (torch.randn((bsz, hkv, seq_len, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
            pos_step = torch.arange(start_pos, end_pos, dtype=torch.int64, device="cuda")

            q_buf.copy_(q_step)
            k_buf.copy_(k_step)
            v_buf.copy_(v_step)
            pos_buf.copy_(pos_step)

            graph.replay()
            torch.cuda.synchronize()

            k_contig.index_copy_(2, pos_step, k_step)
            v_contig.index_copy_(2, pos_step, v_step)
            want = ops.gqa_attention(q_step, k_contig, v_contig, pos_step, scale)
            self.assertFalse(torch.isnan(captured_out).any())
            torch.testing.assert_close(captured_out, want, rtol=2e-2, atol=2e-2)

    def test_export_lower_cuda_and_kernel_check(self) -> None:
        class PagedStep(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("k_pool", torch.zeros((32, 4, 16, 128), dtype=torch.bfloat16, device="cuda"))
                self.register_buffer("v_pool", torch.zeros((32, 4, 16, 128), dtype=torch.bfloat16, device="cuda"))

            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                v_in: torch.Tensor,
                bt_in: torch.Tensor,
                pos_in: torch.Tensor,
            ) -> torch.Tensor:
                kp = cast(torch.Tensor, self.k_pool)
                vp = cast(torch.Tensor, self.v_pool)
                ops.paged_kv_write(k_in, v_in, kp, vp, bt_in, pos_in)
                return ops.paged_gqa_attention(q_in, kp, vp, bt_in, pos_in, 128**-0.5)

        mod = PagedStep()
        q = (torch.randn((1, 32, 4, 128), device="cuda") * 0.5).to(torch.bfloat16)
        k = (torch.randn((1, 4, 4, 128), device="cuda") * 0.5).to(torch.bfloat16)
        v = (torch.randn((1, 4, 4, 128), device="cuda") * 0.5).to(torch.bfloat16)
        bt = torch.arange(16, dtype=torch.int32, device="cuda").flip(0).unsqueeze(0)
        pos = torch.arange(0, 4, dtype=torch.int64, device="cuda")

        want = mod(q, k, v, bt, pos)
        mod.k_pool.zero_()  # type: ignore[operator]
        mod.v_pool.zero_()  # type: ignore[operator]

        ep = torch.export.export(mod, (q, k, v, bt, pos))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        self.assertTrue(any("paged_kv_write" in t and "vxpu_triton" in t for t in targets), targets)
        self.assertTrue(any("paged_gqa_attention" in t and "vxpu_triton" in t for t in targets), targets)
        got = cast(torch.Tensor, gm(q, k, v, bt, pos))
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

        for shape in (
            "1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=64",
            "1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=512",
            "1x1 hq=32 hkv=4 d=128 pages=256 ps=16 pos=2048",
            "1x4 hq=32 hkv=4 d=128 pages=256 ps=16 pos=2048",
            "1x64 hq=32 hkv=4 d=128 pages=256 ps=16 pos=192",
        ):
            res: Any = check.run_check("vxpu::paged_gqa_attention", "gpu_triton", shape, device="cuda", repeat=5)
            self.assertTrue(res.passed, check.line(res))

    def test_torch_compile_fullgraph_cuda(self) -> None:
        def paged_step(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            k_pool: torch.Tensor,
            v_pool: torch.Tensor,
            block_table: torch.Tensor,
            cache_position: torch.Tensor,
            scale: float,
        ) -> torch.Tensor:
            torch.ops.vxpu.paged_kv_write.default(k, v, k_pool, v_pool, block_table, cache_position)
            return torch.ops.vxpu.paged_gqa_attention.default(
                q, k_pool, v_pool, block_table, cache_position, scale
            )

        bsz, hq, hkv, head_dim, page_size, num_pages, max_blocks = 2, 16, 4, 64, 16, 16, 4
        s_max = max_blocks * page_size
        scale = float(head_dim**-0.5)
        gen = torch.Generator(device="cuda").manual_seed(321)
        perm = torch.randperm(num_pages, generator=gen, device="cuda", dtype=torch.int32)
        block_table = perm[: bsz * max_blocks].reshape(bsz, max_blocks)
        k_pool = torch.zeros((num_pages, hkv, page_size, head_dim), dtype=torch.bfloat16, device="cuda")
        v_pool = torch.zeros_like(k_pool)
        k_contig = torch.zeros((bsz, hkv, s_max, head_dim), dtype=torch.bfloat16, device="cuda")
        v_contig = torch.zeros_like(k_contig)
        try:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
            compiled = cast(Any, torch.compile(paged_step, backend="inductor", fullgraph=True))
            pos_cursor = 0
            for q_len in (12, 1):
                q = (torch.randn((bsz, hq, q_len, head_dim), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
                k = (torch.randn((bsz, hkv, q_len, head_dim), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
                v = (torch.randn((bsz, hkv, q_len, head_dim), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
                cache_pos = torch.arange(pos_cursor, pos_cursor + q_len, dtype=torch.int32, device="cuda")
                pos_cursor += q_len

                k_contig.index_copy_(2, cache_pos.to(torch.int64), k)
                v_contig.index_copy_(2, cache_pos.to(torch.int64), v)
                want = ops.gqa_attention(q, k_contig, v_contig, cache_pos, scale)
                got = cast(
                    torch.Tensor,
                    compiled(q, k, v, k_pool, v_pool, block_table, cache_pos, scale),
                )
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
        finally:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]

    def test_multilayer_5d_pool_aoti_avoids_view_mutation_oob(self) -> None:
        """Multi-layer 5D paged KV pools lower to in-place layer writes without AOTI OOB copies."""
        num_layers, ex_pages, hq, hkv, page_size, head_dim = 8, 4096, 4, 2, 16, 32
        max_blocks, seq_len = 64, 4
        scale = float(head_dim**-0.5)

        class MultiLayerPagedStep(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                v_in: torch.Tensor,
                k_pool: torch.Tensor,
                v_pool: torch.Tensor,
                bt_in: torch.Tensor,
                pos_in: torch.Tensor,
            ) -> torch.Tensor:
                out = q_in
                for idx in range(num_layers):
                    layer_k = k_pool[idx]
                    layer_v = v_pool[idx]
                    ops.paged_kv_write(k_in + idx, v_in + (idx + 1), layer_k, layer_v, bt_in, pos_in)
                    out = ops.paged_gqa_attention(out, layer_k, layer_v, bt_in, pos_in, scale)
                return out

        mod = MultiLayerPagedStep().cuda()
        q = torch.ones((1, hq, seq_len, head_dim), dtype=torch.bfloat16, device="cuda") * 0.25
        k = torch.ones((1, hkv, seq_len, head_dim), dtype=torch.bfloat16, device="cuda") * 0.5
        v = torch.ones((1, hkv, seq_len, head_dim), dtype=torch.bfloat16, device="cuda") * 1.5
        k_pool = torch.zeros((num_layers, ex_pages, hkv, page_size, head_dim), dtype=torch.bfloat16, device="cuda")
        v_pool = torch.zeros_like(k_pool)
        bt = torch.zeros((1, max_blocks), dtype=torch.int32, device="cuda")
        pos = torch.arange(seq_len, dtype=torch.int64, device="cuda")

        num_pages = torch.export.Dim("num_pages", min=2)
        dyn_shapes: tuple[Any, ...] = (None, None, None, {1: num_pages}, {1: num_pages}, None, None)
        ep = torch.export.export(
            mod,
            (q, k, v, k_pool, v_pool, bt, pos),
            dynamic_shapes=dyn_shapes,
            strict=False,
        )
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(targets.count("vxpu_triton.paged_kv_write_layer.default"), num_layers, targets)
        self.assertEqual(targets.count("vxpu_triton.paged_kv_write.default"), 0, targets)

        with tempfile.TemporaryDirectory() as td:
            pt2_path = os.path.join(td, "multilayer_paged.pt2")
            aoti.build_segment_package(
                gm,
                (q, k, v, k_pool, v_pool, bt, pos),
                pt2_path,
                dynamic_shapes=dyn_shapes,
            )
            compiled = aoti.open_package(td, "multilayer_paged")
            for run_pages, phys_page in ((16, 5), (32, 27)):
                with self.subTest(num_pages=run_pages, phys_page=phys_page):
                    kp_got = torch.zeros(
                        (num_layers, run_pages, hkv, page_size, head_dim), dtype=torch.bfloat16, device="cuda"
                    )
                    vp_got = torch.zeros_like(kp_got)
                    kp_ref = torch.zeros_like(kp_got)
                    vp_ref = torch.zeros_like(vp_got)
                    bt_run = torch.full((1, max_blocks), -1, dtype=torch.int32, device="cuda")
                    bt_run[0, 0] = phys_page

                    out_got = cast(torch.Tensor, compiled(q, k, v, kp_got, vp_got, bt_run, pos))
                    out_ref = cast(torch.Tensor, mod(q, k, v, kp_ref, vp_ref, bt_run, pos))
                    self.assertTrue(torch.equal(out_got, out_ref))
                    self.assertTrue(torch.equal(kp_got, kp_ref))
                    self.assertTrue(torch.equal(vp_got, vp_ref))


if __name__ == "__main__":
    unittest.main()
