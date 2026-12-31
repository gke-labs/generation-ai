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

"""Tests for vxpu::csa2_decode_attention custom op, reference, and Triton CUDA kernel."""

from collections.abc import Callable
from typing import Any, cast
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from . import lower, ops, plan, testutil
from .kernel_tools import check
from .kernels import csa2_decode_attention as csa2_dec_mod
from .models.deepseek_v41 import (
    DeepSeekV41Attention,
    DeepSeekV41Cache,
    DeepSeekV41Config,
    DeepSeekV41RotaryEmbedding,
    _SharedAttentionState,  # pyright: ignore[reportPrivateUsage]
    _apply_tail_rope,  # pyright: ignore[reportPrivateUsage]
)
from .models.layers import RMSNorm

_deepseek_apply_tail_rope = cast(
    Callable[..., torch.Tensor],
    _apply_tail_rope,
)


def _unfused_deepseek_v41_csa2_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_pos: torch.Tensor,
    attn_sink: torch.Tensor,
    scale: float,
    window_size: int,
    eps: float,
) -> torch.Tensor:
    """Runs the exact unfused DeepSeekV41Attention sliding-window b=1 decode block."""
    bsz, _seq, num_heads, head_dim = q.shape
    norm = RMSNorm(head_dim, eps=eps, zero_centered=False)
    norm.weight = torch.nn.Parameter(kv_norm_weight, requires_grad=False)

    q_rot = _deepseek_apply_tail_rope(q, cos, sin)
    kv_cur = _deepseek_apply_tail_rope(cast(torch.Tensor, norm(k)), cos, sin)
    kv_cache.index_copy_(1, cache_pos, kv_cur.to(kv_cache.dtype))

    win_offsets = torch.arange(window_size, device=q.device, dtype=torch.long)
    win_pos = cache_pos.unsqueeze(-1) - (window_size - 1) + win_offsets
    win_valid = ((win_pos >= 0) & (win_pos <= cache_pos.unsqueeze(-1))).unsqueeze(0).expand(bsz, -1, -1)
    win_rows = kv_cache.index_select(1, win_pos.clamp(0, kv_cache.shape[1] - 1).reshape(-1)).view(
        bsz, 1, window_size, head_dim
    )

    rows_f = win_rows.float()
    scores = torch.einsum("bmhd,bmtd->bmht", q_rot.float(), rows_f) * scale
    scores = scores.masked_fill(~win_valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, num_heads, 1)
    smax = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    p = torch.exp(scores - smax)
    denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink - smax)
    o = (torch.einsum("bmht,bmtd->bmhd", p, rows_f) / denom).to(q.dtype)
    return _deepseek_apply_tail_rope(o, cos, sin, inverse=True)


def _run_sequential_s1(
    fn: Callable[..., Any],
    q: torch.Tensor,
    k: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_cache: torch.Tensor,
    base_pos: int,
    sink: torch.Tensor,
    scale: float,
    win: int,
    eps: float,
) -> torch.Tensor:
    """Runs seq_len sequential S_q == 1 calls and concatenates outputs along dim 1."""
    seq_len = q.shape[1]
    presliced = (cos.ndim == 2 and cos.shape[0] == seq_len) or (cos.ndim == 3 and cos.shape[1] == seq_len)
    outs: list[torch.Tensor] = []
    for i in range(seq_len):
        c_i = cos[..., i : i + 1, :] if presliced else cos
        s_i = sin[..., i : i + 1, :] if presliced else sin
        pos_i = torch.tensor([base_pos + i], dtype=torch.int64, device=q.device)
        outs.append(cast(torch.Tensor, fn(q[:, i : i + 1], k[:, i : i + 1], kw, c_i, s_i, kv_cache, pos_i, sink, scale, win, eps)))
    return torch.cat(outs, dim=1)


class CSA2DecodeAttentionTest(unittest.TestCase):
    """Tests CPU reference parity with DeepSeekV41Attention, FakeTensor, and validation."""

    def test_reference_matches_deepseek_v41_positions_and_dtypes(self) -> None:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            dt = str(dtype).removeprefix("torch.")
            for pos in (0, 5, 127, 200):
                for rope in (64, 128):
                    q, k, kw, cos, sin, kv_cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs(
                        f"2x1 h=8 d=128 rope={rope} w=128 kv=256 pos={pos} {dt}",
                        "cpu",
                        seed=pos + rope,
                    )
                    cache_ref = kv_cache.clone()
                    got = cast(
                        torch.Tensor,
                        ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos_t, sink, scale, win, eps),
                    )
                    want = _unfused_deepseek_v41_csa2_decode(
                        q, k, kw, cos, sin, cache_ref, pos_t, sink, scale, win, eps
                    )
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(kv_cache, cache_ref, atol=0.0, rtol=0.0)

    def test_reference_matches_deepseek_v41_attention_module(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(42)
        cfg = DeepSeekV41Config(
            num_hidden_layers=1,
            hidden_size=128,
            num_attention_heads=8,
            head_dim=64,
            qk_rope_head_dim=32,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            sliding_window=8,
            compress_ratios=(0,),
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
            engram_layer_ids=(),
        )
        attn = DeepSeekV41Attention(cfg, layer_idx=0).to(torch.bfloat16).eval()
        rope = DeepSeekV41RotaryEmbedding(cfg.qk_rope_head_dim, cfg.rope_theta)
        comp_rope = DeepSeekV41RotaryEmbedding(cfg.qk_rope_head_dim, cfg.compress_rope_theta)
        cache_ref = DeepSeekV41Cache.allocate(cfg, batch_size=1, max_cache_len=32, dtype=torch.bfloat16)
        cache_got = DeepSeekV41Cache.allocate(cfg, batch_size=1, max_cache_len=32, dtype=torch.bfloat16)

        with torch.no_grad():
            attn.attn_sink.copy_(torch.randn(attn.attn_sink.shape, generator=gen, dtype=attn.attn_sink.dtype) * 0.5)
            for step in range(14):
                hidden = torch.randn(1, 1, cfg.hidden_size, generator=gen, dtype=torch.bfloat16) * 0.5
                pos = torch.tensor([step], dtype=torch.long)
                cos, sin = rope(pos)
                cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)

                want_out = attn(hidden, cos, sin, comp_rope, pos, _SharedAttentionState(), cache=cache_ref)

                qr = attn.q_norm(attn.wq_a(hidden))
                q = attn.wq_b(qr).reshape(1, 1, cfg.num_attention_heads, cfg.head_dim)
                k = attn.wkv(hidden)
                o = cast(
                    torch.Tensor,
                    ops.csa2_decode_attention(
                        q,
                        k,
                        attn.kv_norm.weight,
                        cos,
                        sin,
                        cache_got.window_kv_cache[0],
                        pos,
                        attn.attn_sink,
                        attn.softmax_scale,
                        attn.window_size,
                        attn.kv_norm.eps,
                    ),
                )
                o_proj = o.reshape(1, 1, attn.o_groups, -1)
                w_oa = attn.wo_a.weight.to(o.dtype)
                o_proj = torch.einsum("bsgd,grd->bsgr", o_proj, w_oa.view(attn.o_groups, attn.o_lora_rank, -1))
                got_out = attn.wo_b(o_proj.flatten(2))

                torch.testing.assert_close(got_out, want_out, atol=0.0, rtol=0.0)
                torch.testing.assert_close(
                    cache_got.window_kv_cache[0], cache_ref.window_kv_cache[0], atol=0.0, rtol=0.0
                )

    def test_edge_cases_fake_validation_and_kernel_check(self) -> None:
        # Negative cache_pos leaves kv_cache untouched and returns finite zeros even with -inf sink.
        args = csa2_dec_mod.inputs("1x1 h=8 d=64 rope=32 w=16 kv=32 pos=-1 float32", "cpu", seed=3)
        orig_cache = args[5].clone()
        for sink in (args[7], torch.full_like(args[7], float("-inf"))):
            out = cast(torch.Tensor, ops.csa2_decode_attention(*args[:7], sink, *args[8:]))
            self.assertTrue(torch.isfinite(out).all().item())
            torch.testing.assert_close(out, torch.zeros_like(args[0]), atol=0.0, rtol=0.0)
            torch.testing.assert_close(args[5], orig_cache, atol=0.0, rtol=0.0)

        with FakeTensorMode():
            fq = torch.empty(1, 1, 16, 128, dtype=torch.bfloat16)
            fk = torch.empty(1, 1, 128, dtype=torch.bfloat16)
            fw = torch.empty(128, dtype=torch.bfloat16)
            fc = torch.empty(1, 1, 32, dtype=torch.float32)
            fs = torch.empty(1, 1, 32, dtype=torch.float32)
            fcache = torch.empty(1, 256, 128, dtype=torch.bfloat16)
            fpos = torch.empty(1, dtype=torch.int64)
            fsink = torch.empty(16, dtype=torch.float32)
            fout = cast(
                torch.Tensor,
                torch.ops.vxpu.csa2_decode_attention(fq, fk, fw, fc, fs, fcache, fpos, fsink, 128**-0.5, 128, 1e-20),
            )
            self.assertEqual((tuple(fout.shape), fout.dtype), ((1, 1, 16, 128), torch.bfloat16))

        q, k, kw, cos, sin, kv_cache, pos, sink, scale, win, eps = csa2_dec_mod.inputs(
            "1x1 h=8 d=64 rope=32 w=16 kv=32 pos=5", "cpu"
        )
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q.expand(1, 2, 8, 64), k, kw, cos, sin, kv_cache, pos, sink, scale, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw[:32], cos, sin, kv_cache, pos, sink, scale, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin[..., :8], kv_cache, pos, sink, scale, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos.float(), sink, scale, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos, sink[:4], scale, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos, sink, 0.0, win, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos, sink, scale, 0, eps)
        with self.assertRaises(ValueError):
            ops.csa2_decode_attention(q, k, kw, cos, sin, kv_cache, pos, sink, scale, win, -1.0)

        res = check.run_check(
            "vxpu::csa2_decode_attention",
            "reference",
            "1x1 h=8 d=64 rope=32 w=16 kv=32 pos=20",
            device="cpu",
            repeat=1,
        )
        self.assertTrue(res.passed, check.line(res))

    def test_inputs_default_pos_active_bytes_and_dynamic_symint(self) -> None:
        # Omitting pos= defaults relative to kv so planner shape summaries stay in bounds.
        args_small = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=16 kv=32", "cpu", seed=9)
        self.assertEqual(int(args_small[6][0].item()), 31)
        out_small = cast(torch.Tensor, ops.csa2_decode_attention(*args_small))
        self.assertGreater(float(out_small.abs().max().item()), 0.0)

        args_large = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=128 kv=256", "cpu", seed=9)
        self.assertEqual(int(args_large[6][0].item()), 200)

        # active_bytes counts overlapping historical KV reads even when pos >= max_cache_len.
        base_args = csa2_dec_mod.inputs("1x1 h=8 d=64 rope=32 w=16 kv=32 pos=-1 bfloat16", "cpu", seed=13)
        base_bytes = csa2_dec_mod.active_bytes(base_args, base_args[0])
        row_bytes = 64 * base_args[5].element_size()
        expected_rows = {
            -1: 0,
            0: 1,
            5: 6,
            20: 16,
            31: 16,
            35: 12,  # reads [20, 32), writes 0
            46: 1,  # reads [31, 32), writes 0
            47: 0,  # window [32, 48) has no overlap with [0, 32)
        }
        for pos_val, want_rows in expected_rows.items():
            pos_args = csa2_dec_mod.inputs(
                f"1x1 h=8 d=64 rope=32 w=16 kv=32 pos={pos_val} bfloat16", "cpu", seed=13
            )
            got_bytes = csa2_dec_mod.active_bytes(pos_args, pos_args[0])
            self.assertEqual(got_bytes - base_bytes, want_rows * row_bytes, f"pos={pos_val}")

        # Symbolic B and max_cache_len must trace without int() specialization errors.
        class _DynamicMod(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                kw_in: torch.Tensor,
                cos_in: torch.Tensor,
                sin_in: torch.Tensor,
                cache_in: torch.Tensor,
                pos_in: torch.Tensor,
                sink_in: torch.Tensor,
            ) -> torch.Tensor:
                return cast(
                    torch.Tensor,
                    ops.csa2_decode_attention(
                        q_in, k_in, kw_in, cos_in, sin_in, cache_in, pos_in, sink_in, 64**-0.5, 16, 1e-6
                    ),
                )

        dyn_args = csa2_dec_mod.inputs("2x1 h=8 d=64 rope=32 w=16 kv=32 pos=5 bfloat16", "cpu", seed=15)
        b_dim = torch.export.Dim("batch", min=1, max=8)
        kv_dim = torch.export.Dim("max_cache_len", min=16, max=256)
        ep = torch.export.export(
            _DynamicMod(),
            dyn_args[:8],
            dynamic_shapes={
                "q_in": {0: b_dim},
                "k_in": {0: b_dim},
                "kw_in": None,
                "cos_in": None,
                "sin_in": None,
                "cache_in": {0: b_dim, 1: kv_dim},
                "pos_in": None,
                "sink_in": None,
            },
        )
        # Verify the exported graph preserves symbolic B and max_cache_len in fake tensors and context.
        out_node = next(n for n in ep.graph.nodes if "csa2_decode_attention" in str(n.target))
        out_val = cast(torch.Tensor, out_node.meta["val"])
        self.assertIsNot(type(out_val.shape[0]), int)
        call_vals = [cast(torch.Tensor, a.meta["val"]) for a in out_node.args[:8]]
        _dev, _shape, ctx = ops.context("vxpu::csa2_decode_attention", *call_vals, 64**-0.5, 16, 1e-6)
        self.assertNotIn("rows", ctx)
        self.assertEqual(ctx["head_dim"], 64)

    def test_rope_table_indexing_and_scalar_pos(self) -> None:
        table_len = 32
        cos_f32, sin_f32 = DeepSeekV41RotaryEmbedding(32, 10000.0)(torch.arange(table_len, dtype=torch.int64))
        for tbl_dtype in (torch.float32, torch.bfloat16):
            cos_tbl, sin_tbl = cos_f32.to(tbl_dtype), sin_f32.to(tbl_dtype)
            for pos_val in (-1, 0, 5, 20, 35):
                q, k, kw, _c, _s, cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs(
                    f"1x1 h=8 d=64 rope=32 w=16 kv=32 pos={pos_val} bfloat16", "cpu", seed=pos_val + 40
                )
                idx = max(0, min(pos_val, table_len - 1))
                c_tbl, c_pre = cache.clone(), cache.clone()
                got = cast(torch.Tensor, ops.csa2_decode_attention(q, k, kw, cos_tbl, sin_tbl, c_tbl, pos_t, sink, scale, win, eps))
                want = cast(torch.Tensor, ops.csa2_decode_attention(q, k, kw, cos_tbl[idx].view(1, 1, -1), sin_tbl[idx].view(1, 1, -1), c_pre, pos_t, sink, scale, win, eps))
                torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
                torch.testing.assert_close(c_tbl, c_pre, atol=0.0, rtol=0.0)

        # Verify 3D per-batch tables, 1D/2D pre-sliced, scalar/2D pos, active_bytes, dynamic export, and bad shapes.
        q2, k2, kw2, _c2, _s2, cache2, pos2, sink2, scale2, win2, eps2 = csa2_dec_mod.inputs("2x1 h=8 d=64 rope=32 w=16 kv=32 pos=7 bfloat16", "cpu", seed=51)
        cos_3d = torch.stack((cos_f32, cos_f32.roll(3, dims=0)), dim=0)
        sin_3d = torch.stack((sin_f32, sin_f32.roll(3, dims=0)), dim=0)
        c_got, c_want = cache2.clone(), cache2.clone()
        got_3d = cast(torch.Tensor, ops.csa2_decode_attention(q2, k2, kw2, cos_3d, sin_3d, c_got, pos2, sink2, scale2, win2, eps2))
        want_3d = cast(torch.Tensor, ops.csa2_decode_attention(q2, k2, kw2, cos_3d[:, 7:8], sin_3d[:, 7:8], c_want, pos2, sink2, scale2, win2, eps2))
        torch.testing.assert_close(got_3d, want_3d, atol=0.0, rtol=0.0)
        torch.testing.assert_close(c_got, c_want, atol=0.0, rtol=0.0)

        q1, k1, kw1, _c1, _s1, cache1, pos1, sink1, scale1, win1, eps1 = csa2_dec_mod.inputs("1x1 h=8 d=64 rope=32 w=16 kv=32 pos=7 bfloat16", "cpu", seed=52)
        c_pre1, s_pre1 = cos_f32[7:8].unsqueeze(0), sin_f32[7:8].unsqueeze(0)
        want_1 = cast(torch.Tensor, ops.csa2_decode_attention(q1, k1, kw1, c_pre1, s_pre1, cache1.clone(), pos1, sink1, scale1, win1, eps1))
        for c_in, s_in, p_in in (
            (cos_f32[7], sin_f32[7], pos1),
            (cos_f32[7:8], sin_f32[7:8], pos1),
            (cos_f32, sin_f32, pos1.squeeze(0)),
            (cos_f32, sin_f32, pos1.unsqueeze(0)),
        ):
            got_v = cast(torch.Tensor, ops.csa2_decode_attention(q1, k1, kw1, c_in, s_in, cache1.clone(), p_in, sink1, scale1, win1, eps1))
            torch.testing.assert_close(got_v, want_1, atol=0.0, rtol=0.0)
        self.assertEqual(
            csa2_dec_mod.active_bytes((q1, k1, kw1, cos_f32, sin_f32, cache1, pos1.squeeze(0), sink1, scale1, win1, eps1), q1),
            csa2_dec_mod.active_bytes((q1, k1, kw1, c_pre1, s_pre1, cache1, pos1, sink1, scale1, win1, eps1), q1),
        )

        class _TableMod(torch.nn.Module):
            def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, kw_in: torch.Tensor, cos_in: torch.Tensor, sin_in: torch.Tensor, cache_in: torch.Tensor, pos_in: torch.Tensor, sink_in: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, ops.csa2_decode_attention(q_in, k_in, kw_in, cos_in, sin_in, cache_in, pos_in, sink_in, scale1, win1, eps1))

        seq_dim = torch.export.Dim("max_seq_len", min=1, max=4096)
        ep = torch.export.export(_TableMod(), (q1, k1, kw1, cos_f32, sin_f32, cache1, pos1, sink1), dynamic_shapes={"q_in": None, "k_in": None, "kw_in": None, "cos_in": {0: seq_dim}, "sin_in": {0: seq_dim}, "cache_in": None, "pos_in": None, "sink_in": None})
        self.assertTrue(any("csa2_decode_attention" in str(n.target) for n in ep.graph.nodes))
        for bad_c, bad_s, bad_p in (
            (cos_f32.view(1, 1, table_len, 16), sin_f32.view(1, 1, table_len, 16), pos1),
            (cos_f32[:0], sin_f32[:0], pos1),
            (cos_f32, sin_f32, torch.tensor([0, 1])),
        ):
            with self.assertRaises(ValueError):
                ops.csa2_decode_attention(q1, k1, kw1, bad_c, bad_s, cache1, bad_p, sink1, scale1, win1, eps1)

    def test_multi_token_causal_verify_matches_sequential_decode(self) -> None:
        table_len = 64
        cos_tbl, sin_tbl = DeepSeekV41RotaryEmbedding(32, 10000.0)(torch.arange(table_len, dtype=torch.int64))

        # Cover straddling 0, start, sliding-window wrap boundary (14..17 with w=16), steady state, straddling kv=32, and OOB.
        for pos_val in (-2, 0, 14, 20, 30, 35):
            for win in (16, 2, 1):
                q, k, kw, cos_pre, sin_pre, cache, pos_t, sink, scale, _, eps = csa2_dec_mod.inputs(
                    f"1x4 h=8 d=64 rope=32 w={win} kv=32 pos={pos_val} bfloat16", "cpu", seed=pos_val + win + 80
                )
                for cos_in, sin_in in ((cos_pre, sin_pre), (cos_tbl, sin_tbl)):
                    c_got, c_want = cache.clone(), cache.clone()
                    got = cast(
                        torch.Tensor,
                        ops.csa2_decode_attention(q, k, kw, cos_in, sin_in, c_got, pos_t, sink, scale, win, eps),
                    )
                    want = _run_sequential_s1(
                        ops.csa2_decode_attention, q, k, kw, cos_in, sin_in, c_want, pos_val, sink, scale, win, eps
                    )
                    torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(c_got, c_want, atol=0.0, rtol=0.0)

        # Verify scalar, [1], [1, 4] cache_pos variants, 2D/3D pre-sliced and batched tables, FakeTensor, and validation.
        q2, k2, kw2, cos2, sin2, cache2, pos2, sink2, scale2, win2, eps2 = csa2_dec_mod.inputs(
            "2x4 h=8 d=64 rope=32 w=16 kv=32 pos=14 bfloat16", "cpu", seed=91
        )
        c_seq = cache2.clone()
        want2 = _run_sequential_s1(
            ops.csa2_decode_attention, q2, k2, kw2, cos2, sin2, c_seq, 14, sink2, scale2, win2, eps2
        )
        for c_in, s_in, p_in in (
            (cos2[0], sin2[0], torch.tensor(14, dtype=torch.int64)),
            (cos2, sin2, torch.tensor([14], dtype=torch.int64)),
            (cos2, sin2, pos2.unsqueeze(0)),
        ):
            c_try = cache2.clone()
            got2 = cast(
                torch.Tensor, ops.csa2_decode_attention(q2, k2, kw2, c_in, s_in, c_try, p_in, sink2, scale2, win2, eps2)
            )
            torch.testing.assert_close(got2, want2, atol=0.0, rtol=0.0)
            torch.testing.assert_close(c_try, c_seq, atol=0.0, rtol=0.0)

        for bad_c, bad_s, bad_p in (
            (cos_tbl[:1], sin_tbl[:1], pos2),
            (cos_tbl[:2], sin_tbl[:2], pos2),
            (cos_tbl[0], sin_tbl[0], pos2),
            (cos2, sin2, torch.tensor([14, 15], dtype=torch.int64)),
        ):
            with self.assertRaises(ValueError):
                ops.csa2_decode_attention(q2, k2, kw2, bad_c, bad_s, cache2, bad_p, sink2, scale2, win2, eps2)

        with FakeTensorMode():
            fq = torch.empty(1, 4, 16, 128, dtype=torch.bfloat16)
            fk = torch.empty(1, 4, 128, dtype=torch.bfloat16)
            fw = torch.empty(128, dtype=torch.bfloat16)
            fc = torch.empty(64, 32, dtype=torch.float32)
            fs = torch.empty(64, 32, dtype=torch.float32)
            fcache = torch.empty(1, 256, 128, dtype=torch.bfloat16)
            fpos = torch.empty(4, dtype=torch.int64)
            fsink = torch.empty(16, dtype=torch.float32)
            fout = cast(
                torch.Tensor,
                torch.ops.vxpu.csa2_decode_attention(fq, fk, fw, fc, fs, fcache, fpos, fsink, 128**-0.5, 128, 1e-20),
            )
            self.assertEqual((tuple(fout.shape), fout.dtype), ((1, 4, 16, 128), torch.bfloat16))

        res = check.run_check(
            "vxpu::csa2_decode_attention",
            "reference",
            "1x4 h=8 d=64 rope=32 w=16 kv=32 pos=14",
            device="cpu",
            repeat=1,
        )
        self.assertTrue(res.passed, check.line(res))


@testutil.requires_cuda_triton
class CSA2DecodeAttentionCudaTest(unittest.TestCase):
    """Tests CUDA Triton parity, multi-step decode, lowering, torch.compile, and CUDA graphs."""

    def test_triton_matches_reference_positions_dtypes_and_shapes(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::csa2_decode_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::csa2_decode_attention")
        assert ref_impl is not None

        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for pos in (0, 5, 127, 200):
                for shape in (
                    f"1x1 h=16 d=128 rope=64 w=128 kv=256 pos={pos} {dt}",
                    f"2x1 h=64 d=128 rope=64 w=128 kv=256 pos={pos} {dt}",
                    f"1x1 h=16 d=128 rope=128 w=16 kv=256 pos={pos} {dt}",
                    f"1x1 h=16 d=64 rope=32 w=1 kv=256 pos={pos} {dt}",
                ):
                    args = csa2_dec_mod.inputs(shape, "cuda", seed=pos + 17)
                    ref_args = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
                    got = cast(torch.Tensor, triton_impl.fn(*args))
                    want = cast(torch.Tensor, ref_impl.fn(*ref_args))
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
                    torch.testing.assert_close(args[5], ref_args[5], atol=atol, rtol=rtol)

        # Verify max supported head_dim=256 and non-contiguous kv_cache stride.
        args_256 = csa2_dec_mod.inputs("1x1 h=16 d=256 rope=64 w=128 kv=256 pos=200 bfloat16", "cuda", seed=31)
        ref_256 = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args_256)
        got_256 = cast(torch.Tensor, triton_impl.fn(*args_256))
        want_256 = cast(torch.Tensor, ref_impl.fn(*ref_256))
        torch.testing.assert_close(got_256, want_256, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(args_256[5], ref_256[5], atol=2e-2, rtol=2e-2)

        q, k, kw, cos, sin, kv_cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs(
            "1x1 h=16 d=128 rope=64 w=128 kv=256 pos=200 bfloat16", "cuda", seed=37
        )
        padded_got = torch.zeros(1, 256, 256, dtype=kv_cache.dtype, device=kv_cache.device)
        padded_got[:, :, ::2].copy_(kv_cache)
        padded_ref = padded_got.clone()
        got_nc = cast(
            torch.Tensor,
            triton_impl.fn(q, k, kw, cos, sin, padded_got[:, :, ::2], pos_t, sink, scale, win, eps),
        )
        want_nc = cast(
            torch.Tensor,
            ref_impl.fn(q, k, kw, cos, sin, padded_ref[:, :, ::2], pos_t, sink, scale, win, eps),
        )
        torch.testing.assert_close(got_nc, want_nc, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(padded_got, padded_ref, atol=2e-2, rtol=2e-2)

    def test_edge_cases_and_multistep_decode(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::csa2_decode_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::csa2_decode_attention")
        assert ref_impl is not None

        # Negative cache_pos and -inf sink remain finite zeros and leave kv_cache unchanged.
        args = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=128 kv=256 pos=-1 bfloat16", "cuda", seed=5)
        orig_cache = args[5].clone()
        for sink in (args[7], torch.full_like(args[7], float("-inf"))):
            got = cast(torch.Tensor, triton_impl.fn(*args[:7], sink, *args[8:]))
            self.assertTrue(torch.isfinite(got).all().item())
            torch.testing.assert_close(got, torch.zeros_like(args[0]), atol=0.0, rtol=0.0)
            torch.testing.assert_close(args[5], orig_cache, atol=0.0, rtol=0.0)

        # Overlapping out-of-bounds pos reads [20, 32) without writing past max_cache_len.
        oob_args = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=16 kv=32 pos=35 bfloat16", "cuda", seed=23)
        oob_ref = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in oob_args)
        oob_orig_cache = oob_args[5].clone()
        oob_got = cast(torch.Tensor, triton_impl.fn(*oob_args))
        oob_want = cast(torch.Tensor, ref_impl.fn(*oob_ref))
        torch.testing.assert_close(oob_got, oob_want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(oob_args[5], oob_orig_cache, atol=0.0, rtol=0.0)

        # Mixed-dtype q (fp16) and kv_cache (fp32/bf16) must not narrow historical KV rows to fp16.
        for cache_dtype in (torch.float32, torch.bfloat16):
            q_m, k_m, kw_m, cos_m, sin_m, cache_m, pos_m, sink_m, scale_m, win_m, eps_m = csa2_dec_mod.inputs(
                "1x1 h=16 d=128 rope=64 w=16 kv=32 pos=20 float16", "cuda", seed=29
            )
            cache_mix = cache_m.to(cache_dtype)
            if cache_dtype == torch.float32:
                # Exceeds fp16 max (65504) on a historical row so narrowing to fp16 would produce inf/NaN;
                # keep q small so the fp32 dot product stays within finite fp16 output range.
                q_m = q_m * 1e-4
                cache_mix[:, 10, 0] = 100000.0
                cache_mix[:, 10, 1:] = 0.0
                sink_m = torch.full_like(sink_m, 20.0)
            cache_mix_ref = cache_mix.clone()
            got_m = cast(
                torch.Tensor,
                triton_impl.fn(q_m, k_m, kw_m, cos_m, sin_m, cache_mix, pos_m, sink_m, scale_m, win_m, eps_m),
            )
            want_m = cast(
                torch.Tensor,
                ref_impl.fn(q_m, k_m, kw_m, cos_m, sin_m, cache_mix_ref, pos_m, sink_m, scale_m, win_m, eps_m),
            )
            self.assertEqual(got_m.dtype, torch.float16)
            self.assertTrue(torch.isfinite(got_m).all().item())
            torch.testing.assert_close(got_m, want_m, atol=5e-3, rtol=5e-3)
            torch.testing.assert_close(cache_mix, cache_mix_ref, atol=5e-3, rtol=5e-3)

        # Sequential decode across cache_pos=0 .. window+5 verifies KV writes feed subsequent steps.
        window = 16
        max_len = 40
        base_args = csa2_dec_mod.inputs(
            f"1x1 h=16 d=128 rope=64 w={window} kv={max_len} pos=0 bfloat16", "cuda", seed=11
        )
        kw = base_args[2]
        sink = base_args[7]
        scale, eps = base_args[8], base_args[10]
        cache_got = torch.zeros_like(base_args[5])
        cache_ref = torch.zeros_like(base_args[5])
        for step in range(window + 6):
            step_args = csa2_dec_mod.inputs(
                f"1x1 h=16 d=128 rope=64 w={window} kv={max_len} pos={step} bfloat16", "cuda", seed=100 + step
            )
            q_s, k_s, cos_s, sin_s, pos_s = step_args[0], step_args[1], step_args[3], step_args[4], step_args[6]
            got = cast(
                torch.Tensor,
                triton_impl.fn(q_s, k_s, kw, cos_s, sin_s, cache_got, pos_s, sink, scale, window, eps),
            )
            want = cast(
                torch.Tensor,
                ref_impl.fn(q_s, k_s, kw, cos_s, sin_s, cache_ref, pos_s, sink, scale, window, eps),
            )
            torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cache_got, cache_ref, atol=2e-2, rtol=2e-2)

    def test_lower_compile_and_cudagraph_capture(self) -> None:
        args = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=128 kv=256 pos=200 bfloat16", "cuda", seed=19)
        q, k, kw, cos, sin, kv_cache, pos, sink, scale, win, eps = args

        class _Mod(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                kw_in: torch.Tensor,
                cos_in: torch.Tensor,
                sin_in: torch.Tensor,
                cache_in: torch.Tensor,
                pos_in: torch.Tensor,
                sink_in: torch.Tensor,
            ) -> torch.Tensor:
                return cast(
                    torch.Tensor,
                    ops.csa2_decode_attention(q_in, k_in, kw_in, cos_in, sin_in, cache_in, pos_in, sink_in, scale, win, eps),
                )

        # Lowering via torch.export + lower.lower.
        cache_low = kv_cache.clone()
        cache_ref = kv_cache.clone()
        want = _unfused_deepseek_v41_csa2_decode(q, k, kw, cos, sin, cache_ref, pos, sink, scale, win, eps)
        ep = torch.export.export(_Mod(), (q, k, kw, cos, sin, kv_cache.clone(), pos, sink))
        gm = ep.module()
        lower.lower(gm, plan.Plan("cuda"))
        targets = [str(n.target) for n in gm.graph.nodes]
        self.assertTrue(any("vxpu_triton.csa2_decode_attention" in t for t in targets), targets)
        got_low = cast(torch.Tensor, gm(q, k, kw, cos, sin, cache_low, pos, sink))
        torch.testing.assert_close(got_low, want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cache_low, cache_ref, atol=2e-2, rtol=2e-2)

        # torch.compile fullgraph.
        cache_comp = kv_cache.clone()
        compiled: Any = torch.compile(_Mod(), fullgraph=True)
        got_comp = cast(torch.Tensor, compiled(q, k, kw, cos, sin, cache_comp, pos, sink))
        torch.testing.assert_close(got_comp, want, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cache_comp, cache_ref, atol=2e-2, rtol=2e-2)

        # CUDA graph capture and replay across changing cache_pos values.
        cache_cg = kv_cache.clone()
        pos_cg = torch.tensor([0], dtype=torch.int64, device="cuda")
        _ = gm(q, k, kw, cos, sin, kv_cache.clone(), pos_cg, sink)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(torch.Tensor, gm(q, k, kw, cos, sin, cache_cg, pos_cg, sink))
        for replay_pos in (0, 17, 200):
            cache_cg.copy_(kv_cache)
            cache_exp = kv_cache.clone()
            pos_cg.fill_(replay_pos)
            g.replay()
            torch.cuda.synchronize()
            want_replay = _unfused_deepseek_v41_csa2_decode(
                q, k, kw, cos, sin, cache_exp, pos_cg, sink, scale, win, eps
            )
            torch.testing.assert_close(captured, want_replay, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(cache_cg, cache_exp, atol=2e-2, rtol=2e-2)

    def test_rope_table_indexing_parity_and_cudagraph(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::csa2_decode_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::csa2_decode_attention")
        assert ref_impl is not None
        table_len = 64
        cos_f32, sin_f32 = DeepSeekV41RotaryEmbedding(64, 10000.0).to("cuda")(torch.arange(table_len, dtype=torch.int64, device="cuda"))

        for tbl_dtype in (torch.float32, torch.bfloat16):
            cos_tbl, sin_tbl = cos_f32.to(tbl_dtype), sin_f32.to(tbl_dtype)
            for pos_val in (-1, 0, 5, 31, 70):
                q, k, kw, _c, _s, kv_cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs(
                    f"1x1 h=16 d=128 rope=64 w=32 kv=64 pos={pos_val} bfloat16", "cuda", seed=pos_val + 60
                )
                idx = max(0, min(pos_val, table_len - 1))
                c_tbl, c_pre, c_ref = kv_cache.clone(), kv_cache.clone(), kv_cache.clone()
                got_tbl = cast(torch.Tensor, triton_impl.fn(q, k, kw, cos_tbl, sin_tbl, c_tbl, pos_t, sink, scale, win, eps))
                got_pre = cast(torch.Tensor, triton_impl.fn(q, k, kw, cos_tbl[idx].view(1, 1, -1), sin_tbl[idx].view(1, 1, -1), c_pre, pos_t, sink, scale, win, eps))
                want_ref = cast(torch.Tensor, ref_impl.fn(q, k, kw, cos_tbl, sin_tbl, c_ref, pos_t, sink, scale, win, eps))
                torch.testing.assert_close(got_tbl, got_pre, atol=0.0, rtol=0.0)
                torch.testing.assert_close(c_tbl, c_pre, atol=0.0, rtol=0.0)
                torch.testing.assert_close(got_tbl, want_ref, atol=2e-2, rtol=2e-2)

        # Verify strided 2D table, 0D scalar pos, and 3D per-batch table.
        q, k, kw, _c, _s, kv_cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs("1x1 h=16 d=128 rope=64 w=32 kv=64 pos=19 bfloat16", "cuda", seed=73)
        cos_pad = torch.zeros(table_len * 2, 32, dtype=torch.bfloat16, device="cuda")
        sin_pad = torch.zeros_like(cos_pad)
        cos_pad[::2].copy_(cos_f32.to(torch.bfloat16))
        sin_pad[::2].copy_(sin_f32.to(torch.bfloat16))
        c_strided, c_pre = kv_cache.clone(), kv_cache.clone()
        got_strided = cast(torch.Tensor, triton_impl.fn(q, k, kw, cos_pad[::2], sin_pad[::2], c_strided, pos_t.squeeze(0), sink, scale, win, eps))
        got_pre = cast(torch.Tensor, triton_impl.fn(q, k, kw, cos_pad[38:39].unsqueeze(0), sin_pad[38:39].unsqueeze(0), c_pre, pos_t, sink, scale, win, eps))
        torch.testing.assert_close(got_strided, got_pre, atol=0.0, rtol=0.0)
        torch.testing.assert_close(c_strided, c_pre, atol=0.0, rtol=0.0)

        q2, k2, kw2, _c2, _s2, cache2, pos2, sink2, scale2, win2, eps2 = csa2_dec_mod.inputs("2x1 h=16 d=128 rope=64 w=32 kv=64 pos=19 bfloat16", "cuda", seed=74)
        cos_3d = torch.stack((cos_f32, cos_f32.roll(5, dims=0)), dim=0)
        sin_3d = torch.stack((sin_f32, sin_f32.roll(5, dims=0)), dim=0)
        c2_tbl, c2_pre = cache2.clone(), cache2.clone()
        torch.testing.assert_close(
            cast(torch.Tensor, triton_impl.fn(q2, k2, kw2, cos_3d, sin_3d, c2_tbl, pos2, sink2, scale2, win2, eps2)),
            cast(torch.Tensor, triton_impl.fn(q2, k2, kw2, cos_3d[:, 19:20], sin_3d[:, 19:20], c2_pre, pos2, sink2, scale2, win2, eps2)),
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(c2_tbl, c2_pre, atol=0.0, rtol=0.0)

        # Lowered CUDA graph replay and torch.compile(mode="reduce-overhead") across changing pos without host sync.
        class _TableMod(torch.nn.Module):
            def forward(self, q_in: torch.Tensor, k_in: torch.Tensor, kw_in: torch.Tensor, cos_in: torch.Tensor, sin_in: torch.Tensor, cache_in: torch.Tensor, pos_in: torch.Tensor, sink_in: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, ops.csa2_decode_attention(q_in, k_in, kw_in, cos_in, sin_in, cache_in, pos_in, sink_in, scale, win, eps))

        pos_cg = torch.tensor([0], dtype=torch.int64, device="cuda")
        gm = torch.export.export(_TableMod(), (q, k, kw, cos_f32, sin_f32, kv_cache.clone(), pos_cg, sink)).module()
        lower.lower(gm, plan.Plan("cuda"))
        _ = gm(q, k, kw, cos_f32, sin_f32, kv_cache.clone(), pos_cg, sink)
        torch.cuda.synchronize()
        cache_cg, cache_comp = kv_cache.clone(), kv_cache.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(torch.Tensor, gm(q, k, kw, cos_f32, sin_f32, cache_cg, pos_cg, sink))
        compiled: Any = torch.compile(_TableMod(), fullgraph=True, mode="reduce-overhead")
        for replay_pos in (0, 17, 50):
            cache_cg.copy_(kv_cache)
            cache_comp.copy_(kv_cache)
            cache_pre = kv_cache.clone()
            pos_cg.fill_(replay_pos)
            g.replay()
            torch.cuda.synchronize()
            got_comp = cast(torch.Tensor, compiled(q, k, kw, cos_f32, sin_f32, cache_comp, pos_cg, sink))
            want_pre = cast(torch.Tensor, triton_impl.fn(q, k, kw, cos_f32[replay_pos].view(1, 1, -1), sin_f32[replay_pos].view(1, 1, -1), cache_pre, pos_cg, sink, scale, win, eps))
            torch.testing.assert_close(captured, want_pre, atol=0.0, rtol=0.0)
            torch.testing.assert_close(cache_cg, cache_pre, atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_comp, want_pre, atol=0.0, rtol=0.0)
            torch.testing.assert_close(cache_comp, cache_pre, atol=0.0, rtol=0.0)

    def test_multi_token_causal_verify_triton_parity_and_cudagraph(self) -> None:
        triton_impl = next(i for i in plan.REGISTRY["vxpu::csa2_decode_attention"] if i.name == "gpu_triton")
        ref_impl = plan.reference_of("vxpu::csa2_decode_attention")
        assert ref_impl is not None

        table_len = 64
        cos_f32, sin_f32 = DeepSeekV41RotaryEmbedding(64, 10000.0).to("cuda")(
            torch.arange(table_len, dtype=torch.int64, device="cuda")
        )
        tols = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-4, 1e-4),
        }

        # Verify S_q = 4 parity against 4 sequential S_q = 1 Triton calls and reference across dtypes,
        # pre-sliced and table-indexed cos/sin, and sliding-window/cache boundaries.
        for dtype, (atol, rtol) in tols.items():
            dt = str(dtype).removeprefix("torch.")
            for pos_val in (-2, 0, 14, 30, 35):
                q, k, kw, cos_pre, sin_pre, cache, pos_t, sink, scale, win, eps = csa2_dec_mod.inputs(
                    f"1x4 h=16 d=128 rope=64 w=16 kv=32 pos={pos_val} {dt}", "cuda", seed=pos_val + 120
                )
                for cos_in, sin_in in ((cos_pre, sin_pre), (cos_f32, sin_f32)):
                    c_got, c_seq, c_ref = cache.clone(), cache.clone(), cache.clone()
                    got = cast(
                        torch.Tensor,
                        triton_impl.fn(q, k, kw, cos_in, sin_in, c_got, pos_t, sink, scale, win, eps),
                    )
                    want_seq = _run_sequential_s1(
                        triton_impl.fn, q, k, kw, cos_in, sin_in, c_seq, pos_val, sink, scale, win, eps
                    )
                    want_ref = cast(
                        torch.Tensor,
                        ref_impl.fn(q, k, kw, cos_in, sin_in, c_ref, pos_t, sink, scale, win, eps),
                    )
                    torch.testing.assert_close(got, want_seq, atol=atol, rtol=rtol)
                    torch.testing.assert_close(c_got, c_seq, atol=0.0, rtol=0.0)
                    torch.testing.assert_close(got, want_ref, atol=atol, rtol=rtol)

        # Verify multi-batch, S_q = 5, win < S_q, bf16 RoPE table, and scalar cache_pos.
        q_b, k_b, kw_b, _cb, _sb, cache_b, pos_b, sink_b, scale_b, win_b, eps_b = csa2_dec_mod.inputs(
            "2x5 h=64 d=128 rope=64 w=2 kv=64 pos=15 bfloat16", "cuda", seed=140
        )
        cos_bf16, sin_bf16 = cos_f32.to(torch.bfloat16), sin_f32.to(torch.bfloat16)
        c_got_b, c_seq_b = cache_b.clone(), cache_b.clone()
        got_b = cast(
            torch.Tensor,
            triton_impl.fn(q_b, k_b, kw_b, cos_bf16, sin_bf16, c_got_b, pos_b[:1].squeeze(0), sink_b, scale_b, win_b, eps_b),
        )
        want_b = _run_sequential_s1(
            triton_impl.fn, q_b, k_b, kw_b, cos_bf16, sin_bf16, c_seq_b, 15, sink_b, scale_b, win_b, eps_b
        )
        torch.testing.assert_close(got_b, want_b, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(c_got_b, c_seq_b, atol=0.0, rtol=0.0)

        # Verify lowered CUDA graph capture/replay and torch.compile(mode="reduce-overhead") for S_q = 4.
        q, k, kw, _c, _s, kv_cache, _pos, sink, scale, win, eps = csa2_dec_mod.inputs(
            "1x4 h=16 d=128 rope=64 w=16 kv=64 pos=0 bfloat16", "cuda", seed=150
        )

        class _VerifyMod(torch.nn.Module):
            def forward(
                self,
                q_in: torch.Tensor,
                k_in: torch.Tensor,
                kw_in: torch.Tensor,
                cos_in: torch.Tensor,
                sin_in: torch.Tensor,
                cache_in: torch.Tensor,
                pos_in: torch.Tensor,
                sink_in: torch.Tensor,
            ) -> torch.Tensor:
                return cast(
                    torch.Tensor,
                    ops.csa2_decode_attention(q_in, k_in, kw_in, cos_in, sin_in, cache_in, pos_in, sink_in, scale, win, eps),
                )

        pos_cg = torch.arange(0, 4, dtype=torch.int64, device="cuda")
        gm = torch.export.export(_VerifyMod(), (q, k, kw, cos_f32, sin_f32, kv_cache.clone(), pos_cg, sink)).module()
        lower.lower(gm, plan.Plan("cuda"))
        _ = gm(q, k, kw, cos_f32, sin_f32, kv_cache.clone(), pos_cg, sink)
        torch.cuda.synchronize()
        cache_cg, cache_comp = kv_cache.clone(), kv_cache.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured = cast(torch.Tensor, gm(q, k, kw, cos_f32, sin_f32, cache_cg, pos_cg, sink))
        compiled: Any = torch.compile(_VerifyMod(), fullgraph=True, mode="reduce-overhead")
        for replay_pos in (0, 14, 48):
            cache_cg.copy_(kv_cache)
            cache_comp.copy_(kv_cache)
            cache_seq = kv_cache.clone()
            pos_cg.copy_(torch.arange(replay_pos, replay_pos + 4, dtype=torch.int64, device="cuda"))
            g.replay()
            torch.cuda.synchronize()
            got_comp = cast(torch.Tensor, compiled(q, k, kw, cos_f32, sin_f32, cache_comp, pos_cg, sink))
            want_seq = _run_sequential_s1(
                triton_impl.fn, q, k, kw, cos_f32, sin_f32, cache_seq, replay_pos, sink, scale, win, eps
            )
            torch.testing.assert_close(captured, want_seq, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(cache_cg, cache_seq, atol=0.0, rtol=0.0)
            torch.testing.assert_close(got_comp, want_seq, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(cache_comp, cache_seq, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
