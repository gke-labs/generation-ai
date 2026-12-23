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

"""Unit and CUDA GPU tests for executor-side block-FP8 FX graph rewrites."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
import sys
from typing import Any
import unittest
from unittest import mock

import torch
from torch._dynamo.utils import counters as dynamo_counters
from torch._subclasses.fake_tensor import FakeTensorMode

from vxpu import fx_rewrites, testutil, worker_pb2, worker_server
from vxpu.fx_rewrites import fp8_block_matmul

_ATEN: Any = torch.ops.aten
_EXEC: Any = torch.ops.vxpu_exec


@dataclass(frozen=True)
class _FakeSlotMeta:
    shape: tuple[int, ...]
    dtype: torch.dtype


def _targets(gm: torch.fx.GraphModule) -> list[object]:
    return [n.target for n in gm.graph.nodes if n.op == "call_function"]


def _add_functional_dequant(
    graph: torch.fx.Graph,
    w_fp8: torch.fx.Node,
    scale: torch.fx.Node,
    w_shape: tuple[int, ...],
    compute_dtype: torch.dtype,
    block_size: int = 128,
    *,
    swap_mul_args: bool = False,
) -> torch.fx.Node:
    *lead, n, k = w_shape
    sn, sk = n // block_size, k // block_size
    w_cast = graph.call_function(_ATEN._to_copy.default, args=(w_fp8,), kwargs={"dtype": compute_dtype})
    w_blk = graph.call_function(_ATEN.view.default, args=(w_cast, [*lead, sn, block_size, sk, block_size]))
    s_cast = graph.call_function(_ATEN._to_copy.default, args=(scale,), kwargs={"dtype": compute_dtype})
    s_blk = graph.call_function(_ATEN.view.default, args=(s_cast, [*lead, sn, 1, sk, 1]))
    mul_args = (s_blk, w_blk) if swap_mul_args else (w_blk, s_blk)
    mul = graph.call_function(_ATEN.mul.Tensor, args=mul_args)
    return graph.call_function(_ATEN.view.default, args=(mul, [*lead, n, k]))


def _add_inplace_mul_dequant(
    graph: torch.fx.Graph,
    w_fp8: torch.fx.Node,
    scale: torch.fx.Node,
    w_shape: tuple[int, ...],
    compute_dtype: torch.dtype,
    block_size: int = 128,
    *,
    with_noop_slices: bool = True,
) -> tuple[torch.fx.Node, torch.fx.Node]:
    """Builds the HF transformers in-place view mul_ dequantization subgraph."""
    *lead, n, k = w_shape
    sn, sk = n // block_size, k // block_size
    s_bf16 = graph.call_function(_ATEN._to_copy.default, args=(scale,), kwargs={"dtype": compute_dtype})
    w_bf16 = graph.call_function(_ATEN._to_copy.default, args=(w_fp8,), kwargs={"dtype": compute_dtype})

    s_u1 = graph.call_function(_ATEN.unsqueeze.default, args=(s_bf16, -2))
    s_exp = graph.call_function(_ATEN.expand.default, args=(s_u1, [*lead, sn, block_size, sk]))
    s_cln = graph.call_function(_ATEN.clone.default, args=(s_exp,))
    s_vw = graph.call_function(_ATEN.view.default, args=(s_cln, [*lead, n, sk]))
    if with_noop_slices:
        s_vw = graph.call_function(_ATEN.alias.default, args=(s_vw,))
        s_vw = graph.call_function(_ATEN.slice.Tensor, args=(s_vw, -2, 0, n, 1))
    s_ready = graph.call_function(_ATEN.unsqueeze.default, args=(s_vw, -1))

    w_src = w_bf16
    if with_noop_slices:
        w_src = graph.call_function(_ATEN.alias.default, args=(w_src,))
        w_src = graph.call_function(_ATEN.slice.Tensor, args=(w_src, -1, 0, k, 1))
    w_view = graph.call_function(_ATEN.view.default, args=(w_src, [*lead, n, sk, block_size]))
    mul_ = graph.call_function(_ATEN.mul_.Tensor, args=(w_view, s_ready))
    return w_bf16, mul_


def _quantize_weight_block_fp8(
    w_f32: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a 2D or 3D float32 weight tensor into 128x128 block-scaled float8_e4m3fn."""
    *lead, n, k = w_f32.shape
    sn, sk = n // block_size, k // block_size
    blk = w_f32.reshape(*lead, sn, block_size, sk, block_size)
    amax = blk.abs().amax(dim=(-3, -1)).clamp(min=1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    w_q = (blk / scale_inv.unsqueeze(-2).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_q.reshape(*lead, n, k).contiguous(), scale_inv.contiguous()


def _reference_dequant_fp8(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    *lead, n, k = w_fp8.shape
    sn, sk = n // block_size, k // block_size
    w_blk = w_fp8.to(dtype).view(*lead, sn, block_size, sk, block_size)
    s_blk = scale_inv.to(dtype).view(*lead, sn, 1, sk, 1)
    return (w_blk * s_blk).view(*lead, n, k)


def _reference_quantize_act_1x128(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Reference 1x128 dynamic FP8 activation quantize+dequantize in float32."""
    m, k = x.shape
    sk = k // block_size
    blk = x.float().reshape(m, sk, block_size)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0
    q = (blk / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(m, k)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _tensor_slot_meta(t: torch.Tensor) -> worker_pb2.SlotMeta:
    return worker_pb2.SlotMeta(shape=list(t.shape), dtype=_dtype_name(t.dtype))


class FP8BlockMatmulRewriteCPUTest(unittest.TestCase):
    """CPU unit tests for FX pattern matching, graph rewriting, and negative guards."""

    def test_dense_linear_functional_mm_and_addmm(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            for with_bias in (False, True):
                with self.subTest(dtype=dtype, with_bias=with_bias):
                    g = torch.fx.Graph()
                    x = g.placeholder("x")
                    w = g.placeholder("w")
                    s = g.placeholder("s")
                    bias = g.placeholder("bias") if with_bias else None

                    w_deq = _add_functional_dequant(g, w, s, (256, 384), dtype, swap_mul_args=with_bias)
                    w_t = g.call_function(_ATEN.t.default, args=(w_deq,))
                    if with_bias:
                        assert bias is not None
                        out = g.call_function(_ATEN.addmm.default, args=(bias, x, w_t))
                    else:
                        out = g.call_function(_ATEN.mm.default, args=(x, w_t))
                    g.output((out,))
                    gm = torch.fx.GraphModule(torch.nn.Module(), g)

                    slot_meta: list[_FakeSlotMeta] = [
                        _FakeSlotMeta((16, 384), dtype),
                        _FakeSlotMeta((256, 384), torch.float8_e4m3fn),
                        _FakeSlotMeta((2, 3), torch.float32),
                    ]
                    if with_bias:
                        slot_meta.append(_FakeSlotMeta((256,), dtype))

                    rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, slot_meta=slot_meta)
                    self.assertEqual(rewritten, 1)
                    self.assertEqual(_targets(gm), [_EXEC.fp8_block_linear.default])
                    call = next(n for n in gm.graph.nodes if n.op == "call_function")
                    self.assertEqual(call.args, (x, w, s, bias))

    def test_dense_linear_inplace_mul_form(self) -> None:
        for with_bias in (False, True):
            with self.subTest(with_bias=with_bias):
                g = torch.fx.Graph()
                x = g.placeholder("x")
                w = g.placeholder("w")
                s = g.placeholder("s")
                bias = g.placeholder("bias") if with_bias else None

                w_deq, _ = _add_inplace_mul_dequant(g, w, s, (256, 256), torch.bfloat16)
                w_t = g.call_function(_ATEN.t.default, args=(w_deq,))
                if with_bias:
                    assert bias is not None
                    out = g.call_function(_ATEN.addmm.default, args=(bias, x, w_t))
                else:
                    out = g.call_function(_ATEN.mm.default, args=(x, w_t))
                g.output((out,))
                gm = torch.fx.GraphModule(torch.nn.Module(), g)

                examples = [
                    torch.empty((8, 256), dtype=torch.bfloat16),
                    torch.empty((256, 256), dtype=torch.float8_e4m3fn),
                    torch.empty((2, 2), dtype=torch.float32),
                ]
                if with_bias:
                    examples.append(torch.empty((256,), dtype=torch.bfloat16))

                rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, example_inputs=examples)
                self.assertEqual(rewritten, 1)
                self.assertEqual(_targets(gm), [_EXEC.fp8_block_linear.default])
                call = next(n for n in gm.graph.nodes if n.op == "call_function")
                self.assertEqual(call.args, (x, w, s, bias))

    def test_indexed_moe_decode_both_bmm_and_dequant_forms(self) -> None:
        for dequant_form in ("functional", "inplace_mul"):
            for bmm_form in ("qwen4", "transformers"):
                with self.subTest(dequant_form=dequant_form, bmm_form=bmm_form):
                    g = torch.fx.Graph()
                    x = g.placeholder("x")
                    w_bank = g.placeholder("w_bank")
                    s_bank = g.placeholder("s_bank")
                    ids = g.placeholder("ids")

                    w_idx = g.call_function(_ATEN.index.Tensor, args=(w_bank, [ids]))
                    s_idx = g.call_function(_ATEN.index.Tensor, args=(s_bank, [ids]))
                    if dequant_form == "functional":
                        w_deq = _add_functional_dequant(g, w_idx, s_idx, (4, 256, 256), torch.bfloat16)
                    else:
                        w_deq, _ = _add_inplace_mul_dequant(g, w_idx, s_idx, (4, 256, 256), torch.bfloat16)

                    if bmm_form == "qwen4":
                        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, -1))
                        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, x_u))
                        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
                    else:
                        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, 1))
                        w_t = g.call_function(_ATEN.transpose.int, args=(w_deq, -1, -2))
                        bmm = g.call_function(_ATEN.bmm.default, args=(x_u, w_t))
                        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, 1))
                    g.output((out,))
                    gm = torch.fx.GraphModule(torch.nn.Module(), g)

                    slot_meta = [
                        _FakeSlotMeta((4, 256), torch.bfloat16),
                        _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                        _FakeSlotMeta((8, 2, 2), torch.float32),
                        _FakeSlotMeta((4,), torch.int64),
                    ]
                    rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, slot_meta=slot_meta)
                    self.assertEqual(rewritten, 1)
                    # Both aten.index.Tensor gathers and all dequant nodes must be eliminated.
                    self.assertEqual(_targets(gm), [_EXEC.fp8_block_indexed_matvec.default])
                    call = next(n for n in gm.graph.nodes if n.op == "call_function")
                    self.assertEqual(call.args, (x, w_bank, s_bank, ids))

    def test_non_indexed_batched_bmm(self) -> None:
        g = torch.fx.Graph()
        x = g.placeholder("x")
        w = g.placeholder("w")
        s = g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (4, 128, 256), torch.float16)
        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, -1))
        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, x_u))
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)

        slot_meta = [
            _FakeSlotMeta((4, 256), torch.float16),
            _FakeSlotMeta((4, 128, 256), torch.float8_e4m3fn),
            _FakeSlotMeta((4, 1, 2), torch.float32),
        ]
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, slot_meta=slot_meta)
        self.assertEqual(rewritten, 1)
        self.assertEqual(_targets(gm), [_EXEC.fp8_block_indexed_matvec.default])
        call = next(n for n in gm.graph.nodes if n.op == "call_function")
        self.assertEqual(call.args, (x, w, s, None))

    def test_grouped_mm_both_dequant_forms(self) -> None:
        for dequant_form in ("functional", "inplace_mul"):
            with self.subTest(dequant_form=dequant_form):
                g = torch.fx.Graph()
                x = g.placeholder("x")
                w = g.placeholder("w")
                s = g.placeholder("s")
                offs = g.placeholder("offs")

                if dequant_form == "functional":
                    w_deq = _add_functional_dequant(g, w, s, (4, 256, 256), torch.bfloat16)
                else:
                    w_deq, _ = _add_inplace_mul_dequant(g, w, s, (4, 256, 256), torch.bfloat16)
                w_t = g.call_function(_ATEN.transpose.int, args=(w_deq, 1, 2))
                out = g.call_function(_ATEN._grouped_mm.default, args=(x, w_t), kwargs={"offs": offs})
                g.output((out,))
                gm = torch.fx.GraphModule(torch.nn.Module(), g)

                slot_meta = [
                    _FakeSlotMeta((32, 256), torch.bfloat16),
                    _FakeSlotMeta((4, 256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((4, 2, 2), torch.float32),
                    _FakeSlotMeta((4,), torch.int32),
                ]
                rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, slot_meta=slot_meta)
                self.assertEqual(rewritten, 1)
                self.assertEqual(_targets(gm), [_EXEC.fp8_block_grouped_mm.default])
                call = next(n for n in gm.graph.nodes if n.op == "call_function")
                self.assertEqual(call.args, (x, w, s, offs))

    def test_chained_two_stage_moe_rewrites_both_projections(self) -> None:
        g = torch.fx.Graph()
        x = g.placeholder("x")
        w1 = g.placeholder("w1")
        s1 = g.placeholder("s1")
        w2 = g.placeholder("w2")
        s2 = g.placeholder("s2")
        ids = g.placeholder("ids")

        w1_idx = g.call_function(_ATEN.index.Tensor, args=(w1, [ids]))
        s1_idx = g.call_function(_ATEN.index.Tensor, args=(s1, [ids]))
        w1_deq = _add_functional_dequant(g, w1_idx, s1_idx, (4, 256, 128), torch.bfloat16)
        h = g.call_function(
            _ATEN.squeeze.dim,
            args=(g.call_function(_ATEN.bmm.default, args=(w1_deq, g.call_function(_ATEN.unsqueeze.default, args=(x, -1)))), -1),
        )
        w2_idx = g.call_function(_ATEN.index.Tensor, args=(w2, [ids]))
        s2_idx = g.call_function(_ATEN.index.Tensor, args=(s2, [ids]))
        w2_deq = _add_functional_dequant(g, w2_idx, s2_idx, (4, 128, 256), torch.bfloat16)
        out = g.call_function(
            _ATEN.squeeze.dim,
            args=(g.call_function(_ATEN.bmm.default, args=(w2_deq, g.call_function(_ATEN.unsqueeze.default, args=(h, -1)))), -1),
        )
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)

        slot_meta = [
            _FakeSlotMeta((4, 128), torch.bfloat16),
            _FakeSlotMeta((8, 256, 128), torch.float8_e4m3fn),
            _FakeSlotMeta((8, 2, 1), torch.float32),
            _FakeSlotMeta((8, 128, 256), torch.float8_e4m3fn),
            _FakeSlotMeta((8, 1, 2), torch.float32),
            _FakeSlotMeta((4,), torch.int64),
        ]
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(gm, slot_meta=slot_meta)
        self.assertEqual(rewritten, 2)
        self.assertEqual(
            _targets(gm),
            [_EXEC.fp8_block_indexed_matvec.default, _EXEC.fp8_block_indexed_matvec.default],
        )

    def test_negative_cases_left_untouched(self) -> None:
        # 1. Non-FP8 weight (bf16 weight)
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.bfloat16),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 2. Non-128 block size (64x64)
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16, block_size=64)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((4, 4), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 3. Non-multiple of 128 weight shape (N=192)
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_cast = g.call_function(_ATEN._to_copy.default, args=(w,), kwargs={"dtype": torch.bfloat16})
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_cast,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((192, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 4. Extra outside use of dequantized weight (functional form)
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out, w_deq))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 5. Extra outside use of w_bf16 (in-place mul_ form)
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq, _ = _add_inplace_mul_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out, w_deq))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 6. addmm with 2D residual (not 1D bias)
        g = torch.fx.Graph()
        x, w, s, res = g.placeholder("x"), g.placeholder("w"), g.placeholder("s"), g.placeholder("res")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(
            _ATEN.addmm.default,
            args=(res, x, g.call_function(_ATEN.t.default, args=(w_deq,))),
        )
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
                _FakeSlotMeta((8, 256), torch.bfloat16),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

    def test_device_capability_env_gating_and_cache_key(self) -> None:
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        slot_meta = [
            _FakeSlotMeta((8, 256), torch.bfloat16),
            _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
            _FakeSlotMeta((2, 2), torch.float32),
        ]

        # Non-CUDA devices are never rewritten.
        for dev in (torch.device("cpu"), torch.device("meta")):
            self.assertFalse(fx_rewrites.fx_rewrites_enabled(dev))
            self.assertEqual(fx_rewrites.rewrite_op_graph(gm, device=dev, slot_meta=slot_meta), 0)

        cuda0 = torch.device("cuda", 0)
        with (
            mock.patch.object(fx_rewrites, "triton_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
        ):
            self.assertFalse(fx_rewrites.fx_rewrites_enabled(cuda0))

        with (
            mock.patch.object(fx_rewrites, "triton_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        ):
            with mock.patch.dict(os.environ, {"VXPU_DISABLE_FX_REWRITES": "0"}):
                self.assertTrue(fx_rewrites.fx_rewrites_enabled(cuda0))
            with mock.patch.dict(os.environ, {"VXPU_DISABLE_FX_REWRITES": "1"}):
                self.assertFalse(fx_rewrites.fx_rewrites_enabled(cuda0))

        # Cache key must distinguish rewrite-enabled vs rewrite-disabled on CUDA SM >= 8.9.
        fn_obj = worker_server._CompiledFunction(  # pyright: ignore[reportPrivateUsage]
            name="fp8_linear",
            num_inputs=3,
            num_slots=4,
            ops=(),
            output_slots=(0,),
            device=cuda0,
            slot_meta=(
                worker_server._SlotMeta((8, 256), torch.bfloat16),  # pyright: ignore[reportPrivateUsage]
                worker_server._SlotMeta((256, 256), torch.float8_e4m3fn),  # pyright: ignore[reportPrivateUsage]
                worker_server._SlotMeta((2, 2), torch.float32),  # pyright: ignore[reportPrivateUsage]
                worker_server._SlotMeta((8, 256), torch.bfloat16),  # pyright: ignore[reportPrivateUsage]
            ),
        )
        with (
            mock.patch.object(fx_rewrites, "triton_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        ):
            with mock.patch.dict(os.environ, {"VXPU_DISABLE_FX_REWRITES": "0"}):
                key_enabled = worker_server._compiled_graph_cache_key(fn_obj, cuda0)  # pyright: ignore[reportPrivateUsage]
            with mock.patch.dict(os.environ, {"VXPU_DISABLE_FX_REWRITES": "1"}):
                key_disabled = worker_server._compiled_graph_cache_key(fn_obj, cuda0)  # pyright: ignore[reportPrivateUsage]
        self.assertNotEqual(key_enabled, key_disabled)

    def test_custom_op_and_fake_validation_errors(self) -> None:
        # Exercise both register_fake (under FakeTensorMode) and direct eager op calls.
        def check_raises(op: Any, args: tuple[object, ...]) -> None:
            with self.assertRaises(ValueError):
                op(*args)
            with FakeTensorMode() as fake_mode:
                fake_args = tuple(
                    fake_mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args
                )
                with self.assertRaises(ValueError):
                    op(*fake_args)

        x = torch.empty((4, 256), dtype=torch.bfloat16)
        w2 = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
        s2 = torch.empty((2, 2), dtype=torch.float32)
        bias = torch.empty((256,), dtype=torch.bfloat16)

        # Valid fake calls succeed and return expected shapes/dtypes.
        with FakeTensorMode() as fake_mode:
            out_lin = _EXEC.fp8_block_linear.default(
                fake_mode.from_tensor(x),
                fake_mode.from_tensor(w2),
                fake_mode.from_tensor(s2),
                fake_mode.from_tensor(bias),
            )
            self.assertEqual(tuple(out_lin.shape), (4, 256))
            self.assertEqual(out_lin.dtype, torch.bfloat16)

        # fp8_block_linear invalid cases
        check_raises(_EXEC.fp8_block_linear.default, (torch.empty((2, 4, 256), dtype=torch.bfloat16), w2, s2, None))
        check_raises(_EXEC.fp8_block_linear.default, (torch.empty((4, 256), dtype=torch.float32), w2, s2, None))
        check_raises(_EXEC.fp8_block_linear.default, (x, torch.empty((0, 256), dtype=torch.float8_e4m3fn), torch.empty((0, 2), dtype=torch.float32), None))
        check_raises(_EXEC.fp8_block_linear.default, (torch.empty((4, 0), dtype=torch.bfloat16), torch.empty((256, 0), dtype=torch.float8_e4m3fn), torch.empty((2, 0), dtype=torch.float32), None))
        check_raises(_EXEC.fp8_block_linear.default, (x, torch.empty((192, 256), dtype=torch.float8_e4m3fn), s2, None))
        check_raises(_EXEC.fp8_block_linear.default, (torch.empty((4, 128), dtype=torch.bfloat16), w2, s2, None))
        check_raises(_EXEC.fp8_block_linear.default, (x, torch.empty((256, 256), dtype=torch.bfloat16), s2, None))
        check_raises(_EXEC.fp8_block_linear.default, (x, w2, torch.empty((2, 1), dtype=torch.float32), None))
        check_raises(_EXEC.fp8_block_linear.default, (x, w2, torch.empty((2, 2), dtype=torch.int32), None))
        check_raises(_EXEC.fp8_block_linear.default, (x, w2, s2, torch.empty((4, 256), dtype=torch.bfloat16)))
        check_raises(_EXEC.fp8_block_linear.default, (x, w2, s2, torch.empty((128,), dtype=torch.bfloat16)))
        check_raises(_EXEC.fp8_block_linear.default, (x, w2, s2, torch.empty((256,), dtype=torch.float32)))
        with FakeTensorMode() as fake_mode:
            with self.assertRaises(ValueError):
                _EXEC.fp8_block_linear.default(
                    fake_mode.from_tensor(x),
                    fake_mode.from_tensor(torch.empty((256, 256), dtype=torch.float8_e4m3fn, device="meta")),
                    fake_mode.from_tensor(s2),
                    None,
                )

        # fp8_block_indexed_matvec invalid cases
        w3 = torch.empty((6, 256, 256), dtype=torch.float8_e4m3fn)
        s3 = torch.empty((6, 2, 2), dtype=torch.float32)
        check_raises(_EXEC.fp8_block_indexed_matvec.default, (x, w3, s3, None))  # e=6 != s=4
        check_raises(_EXEC.fp8_block_indexed_matvec.default, (x, w3, s3, torch.empty((3,), dtype=torch.int64)))
        check_raises(_EXEC.fp8_block_indexed_matvec.default, (x, w3, s3, torch.empty((4,), dtype=torch.uint8)))
        check_raises(_EXEC.fp8_block_indexed_matvec.default, (x, w3, s3, torch.empty((4,), dtype=torch.bool)))
        check_raises(
            _EXEC.fp8_block_indexed_matvec.default,
            (
                x,
                torch.empty((0, 256, 256), dtype=torch.float8_e4m3fn),
                torch.empty((0, 2, 2), dtype=torch.float32),
                torch.empty((4,), dtype=torch.int64),
            ),
        )

        # fp8_block_grouped_mm invalid cases and e=0 fake shape
        check_raises(_EXEC.fp8_block_grouped_mm.default, (x, w3, s3, torch.empty((5,), dtype=torch.int32)))
        check_raises(_EXEC.fp8_block_grouped_mm.default, (x, w3, s3, torch.empty((6,), dtype=torch.int64)))
        with FakeTensorMode() as fake_mode:
            out_e0 = _EXEC.fp8_block_grouped_mm.default(
                fake_mode.from_tensor(x),
                fake_mode.from_tensor(torch.empty((0, 256, 256), dtype=torch.float8_e4m3fn)),
                fake_mode.from_tensor(torch.empty((0, 2, 2), dtype=torch.float32)),
                fake_mode.from_tensor(torch.empty((0,), dtype=torch.int32)),
            )
            self.assertEqual(tuple(out_e0.shape), (4, 256))

    def test_index_mask_and_batch_mismatch_rejection(self) -> None:
        # 1. uint8 mask index must not be fused as integer expert ids (and _infer_node_spec
        # must not infer shape (E, N, K) for it).
        g = torch.fx.Graph()
        x = g.placeholder("x")
        w_bank = g.placeholder("w_bank")
        s_bank = g.placeholder("s_bank")
        mask = g.placeholder("mask")
        w_idx = g.call_function(_ATEN.index.Tensor, args=(w_bank, [mask]))
        s_idx = g.call_function(_ATEN.index.Tensor, args=(s_bank, [mask]))
        w_idx.meta[fx_rewrites.SLOT_META_KEY] = ((3, 256, 256), torch.float8_e4m3fn)
        s_idx.meta[fx_rewrites.SLOT_META_KEY] = ((3, 2, 2), torch.float32)
        w_deq = _add_functional_dequant(g, w_idx, s_idx, (3, 256, 256), torch.bfloat16)
        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, -1))
        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, x_u))
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)

        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((3, 256), torch.bfloat16),
                _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((8, 2, 2), torch.float32),
                _FakeSlotMeta((8,), torch.uint8),
            ],
        )
        # Rewrites batched bmm on the already-masked tensors, keeping aten.index.Tensor intact.
        self.assertEqual(rewritten, 1)
        self.assertIn(_ATEN.index.Tensor, _targets(gm))
        mv = next(n for n in gm.graph.nodes if n.target == _EXEC.fp8_block_indexed_matvec.default)
        self.assertEqual(mv.args, (x, w_idx, s_idx, None))

        # 2. bool mask with missing slot_meta must not fuse into expert_ids.
        g = torch.fx.Graph()
        x = g.placeholder("x")
        w_bank = g.placeholder("w_bank")
        s_bank = g.placeholder("s_bank")
        scores = g.placeholder("scores")
        bool_mask = g.call_function(_ATEN.gt.Scalar, args=(scores, 0.0))
        w_idx = g.call_function(_ATEN.index.Tensor, args=(w_bank, [bool_mask]))
        s_idx = g.call_function(_ATEN.index.Tensor, args=(s_bank, [bool_mask]))
        w_idx.meta[fx_rewrites.SLOT_META_KEY] = ((3, 256, 256), torch.float8_e4m3fn)
        s_idx.meta[fx_rewrites.SLOT_META_KEY] = ((3, 2, 2), torch.float32)
        w_deq = _add_functional_dequant(g, w_idx, s_idx, (3, 256, 256), torch.bfloat16)
        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, -1))
        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, x_u))
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((3, 256), torch.bfloat16),
                _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((8, 2, 2), torch.float32),
                _FakeSlotMeta((8,), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 1)
        self.assertIn(_ATEN.index.Tensor, _targets(gm))
        mv = next(n for n in gm.graph.nodes if n.target == _EXEC.fp8_block_indexed_matvec.default)
        self.assertEqual(mv.args, (x, w_idx, s_idx, None))

        # 3. Non-indexed bmm with mismatched batch size (x has 5, w has 4) must not rewrite.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (4, 128, 256), torch.bfloat16)
        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, g.call_function(_ATEN.unsqueeze.default, args=(x, -1))))
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((5, 256), torch.bfloat16),
                _FakeSlotMeta((4, 128, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((4, 1, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 4. _grouped_mm with int64 offs must not rewrite.
        g = torch.fx.Graph()
        x, w, s, offs = g.placeholder("x"), g.placeholder("w"), g.placeholder("s"), g.placeholder("offs")
        w_deq = _add_functional_dequant(g, w, s, (4, 256, 256), torch.bfloat16)
        w_t = g.call_function(_ATEN.transpose.int, args=(w_deq, 1, 2))
        out = g.call_function(_ATEN._grouped_mm.default, args=(x, w_t), kwargs={"offs": offs})
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((16, 256), torch.bfloat16),
                _FakeSlotMeta((4, 256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((4, 2, 2), torch.float32),
                _FakeSlotMeta((4,), torch.int64),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

    def test_dtype_soundness_cast_device_uncast_scale_and_bias_dtype(self) -> None:
        # 1. _to_copy with device kwarg and dtype=float32 must not inherit float8_e4m3fn.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_f32 = g.call_function(
            _ATEN._to_copy.default,
            args=(w,),
            kwargs={"dtype": torch.float32, "device": torch.device("cpu")},
        )
        w_deq = _add_functional_dequant(g, w_f32, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 2. Functional dequant with uncast float32 scale promotes mul to float32 -> reject.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_cast = g.call_function(_ATEN._to_copy.default, args=(w,), kwargs={"dtype": torch.bfloat16})
        w_blk = g.call_function(_ATEN.view.default, args=(w_cast, [2, 128, 2, 128]))
        s_blk = g.call_function(_ATEN.view.default, args=(s, [2, 1, 2, 1]))
        mul = g.call_function(_ATEN.mul.Tensor, args=(w_blk, s_blk))
        w_deq = g.call_function(_ATEN.view.default, args=(mul, [256, 256]))
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # Same graph with bfloat16 scale matching compute_dtype still rewrites cleanly.
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.bfloat16),
            ],
        )
        self.assertEqual(rewritten, 1)

        # 3. addmm with mismatched bias dtype (float32 vs bfloat16) must not rewrite.
        g = torch.fx.Graph()
        x, w, s, bias = g.placeholder("x"), g.placeholder("w"), g.placeholder("s"), g.placeholder("bias")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.addmm.default, args=(bias, x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
                _FakeSlotMeta((256,), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

    def test_out_of_range_permute_and_unsqueeze_axes_rejected(self) -> None:
        # 1. Out-of-range permute dims (3, 2) on 2D weight.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        w_t = g.call_function(_ATEN.permute.default, args=(w_deq, [3, 2]))
        out = g.call_function(_ATEN.mm.default, args=(x, w_t))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 2. Out-of-range unsqueeze dims in in-place mul_ scale expansion.
        for bad_u1_dim, bad_tail_dim in ((4, -1), (-2, 5), (-2, -4)):
            with self.subTest(bad_u1_dim=bad_u1_dim, bad_tail_dim=bad_tail_dim):
                g = torch.fx.Graph()
                x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
                s_bf16 = g.call_function(_ATEN._to_copy.default, args=(s,), kwargs={"dtype": torch.bfloat16})
                w_bf16 = g.call_function(_ATEN._to_copy.default, args=(w,), kwargs={"dtype": torch.bfloat16})
                s_u1 = g.call_function(_ATEN.unsqueeze.default, args=(s_bf16, bad_u1_dim))
                s_exp = g.call_function(_ATEN.expand.default, args=(s_u1, [2, 128, 2]))
                s_vw = g.call_function(_ATEN.view.default, args=(s_exp, [256, 2]))
                s_ready = g.call_function(_ATEN.unsqueeze.default, args=(s_vw, bad_tail_dim))
                w_vw = g.call_function(_ATEN.view.default, args=(w_bf16, [256, 2, 128]))
                g.call_function(_ATEN.mul_.Tensor, args=(w_vw, s_ready))
                out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_bf16,))))
                g.output((out,))
                gm = torch.fx.GraphModule(torch.nn.Module(), g)
                before = str(gm.graph)
                rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
                    gm,
                    slot_meta=[
                        _FakeSlotMeta((8, 256), torch.bfloat16),
                        _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                        _FakeSlotMeta((2, 2), torch.float32),
                    ],
                )
                self.assertEqual(rewritten, 0)
                self.assertEqual(str(gm.graph), before)

    def test_intervening_inplace_mutation_blocks_rewrite(self) -> None:
        # 1. Mutation between weight cast and mm blocks dense linear rewrite.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        g.call_function(_ATEN.zero_.default, args=(w,))
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((8, 256), torch.bfloat16),
                _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((2, 2), torch.float32),
            ],
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(str(gm.graph), before)

        # 2. Mutation between aten.index.Tensor and dequant blocks index fusion while preserving
        # the pre-mutation gathered tensors.
        g = torch.fx.Graph()
        x = g.placeholder("x")
        w_bank = g.placeholder("w_bank")
        s_bank = g.placeholder("s_bank")
        ids = g.placeholder("ids")
        w_idx = g.call_function(_ATEN.index.Tensor, args=(w_bank, [ids]))
        s_idx = g.call_function(_ATEN.index.Tensor, args=(s_bank, [ids]))
        g.call_function(_ATEN.zero_.default, args=(w_bank,))
        w_deq = _add_functional_dequant(g, w_idx, s_idx, (4, 256, 256), torch.bfloat16)
        x_u = g.call_function(_ATEN.unsqueeze.default, args=(x, -1))
        bmm = g.call_function(_ATEN.bmm.default, args=(w_deq, x_u))
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        rewritten = fp8_block_matmul.rewrite_fp8_block_matmul(
            gm,
            slot_meta=[
                _FakeSlotMeta((4, 256), torch.bfloat16),
                _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                _FakeSlotMeta((8, 2, 2), torch.float32),
                _FakeSlotMeta((4,), torch.int64),
            ],
        )
        self.assertEqual(rewritten, 1)
        self.assertIn(_ATEN.index.Tensor, _targets(gm))
        mv = next(n for n in gm.graph.nodes if n.target == _EXEC.fp8_block_indexed_matvec.default)
        self.assertEqual(mv.args, (x, w_idx, s_idx, None))

    def test_out_dtype_and_expected_shape_pinning(self) -> None:
        x_bf16 = torch.empty((4, 256), dtype=torch.bfloat16)
        x_fp16 = torch.empty((4, 256), dtype=torch.float16)
        w2 = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
        s2 = torch.empty((2, 2), dtype=torch.float32)

        # Runtime & register_fake reject mismatched out_dtype and mismatched expected_n/expected_k.
        for bad_kwargs in (
            {"out_dtype": torch.bfloat16},
            {"expected_n": 128},
            {"expected_k": 128},
            {"expected_n": -1},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                x_in = x_fp16 if "out_dtype" in bad_kwargs else x_bf16
                with self.assertRaises(ValueError):
                    _EXEC.fp8_block_linear.default(x_in, w2, s2, None, **bad_kwargs)
                with FakeTensorMode() as fake_mode:
                    with self.assertRaises(ValueError):
                        _EXEC.fp8_block_linear.default(
                            fake_mode.from_tensor(x_in),
                            fake_mode.from_tensor(w2),
                            fake_mode.from_tensor(s2),
                            None,
                            **bad_kwargs,
                        )

        # Functional dequant passes out_dtype without pinning expected_n/expected_k.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_deq = _add_functional_dequant(g, w, s, (256, 256), torch.bfloat16)
        out = g.call_function(_ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_deq,))))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((4, 256), torch.bfloat16),
                    _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((2, 2), torch.float32),
                ],
            ),
            1,
        )
        call = next(n for n in gm.graph.nodes if n.op == "call_function")
        self.assertEqual(call.kwargs, {"out_dtype": torch.bfloat16})

        # Concrete-end slice on N pins expected_n=256 so runtime shape drift raises ValueError.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_bf16, _ = _add_inplace_mul_dequant(
            g, w, s, (256, 256), torch.bfloat16, with_noop_slices=False
        )
        w_sliced = g.call_function(_ATEN.slice.Tensor, args=(w_bf16, 0, 0, 256, 1))
        out = g.call_function(
            _ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_sliced,)))
        )
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((4, 256), torch.bfloat16),
                    _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((2, 2), torch.float32),
                ],
            ),
            1,
        )
        call = next(n for n in gm.graph.nodes if n.op == "call_function")
        self.assertEqual(call.kwargs, {"out_dtype": torch.bfloat16, "expected_n": 256})

        # Sentinel-end slice (end=sys.maxsize) does NOT pin expected_n/expected_k.
        g = torch.fx.Graph()
        x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
        w_bf16, _ = _add_inplace_mul_dequant(
            g, w, s, (256, 256), torch.bfloat16, with_noop_slices=False
        )
        w_sliced = g.call_function(_ATEN.slice.Tensor, args=(w_bf16, 0, 0, sys.maxsize, 1))
        out = g.call_function(
            _ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_sliced,)))
        )
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((4, 256), torch.bfloat16),
                    _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((2, 2), torch.float32),
                ],
            ),
            1,
        )
        call = next(n for n in gm.graph.nodes if n.op == "call_function")
        self.assertEqual(call.kwargs, {"out_dtype": torch.bfloat16})

    def test_invalid_slice_args_and_overlong_or_bool_index_rejected(self) -> None:
        # 1. Invalid slice args (step=None, step=True, start=False) must not be stripped.
        for bad_start, bad_step in ((0, None), (0, True), (False, 1)):
            with self.subTest(bad_start=bad_start, bad_step=bad_step):
                g = torch.fx.Graph()
                x, w, s = g.placeholder("x"), g.placeholder("w"), g.placeholder("s")
                w_bf16, _ = _add_inplace_mul_dequant(
                    g, w, s, (256, 256), torch.bfloat16, with_noop_slices=False
                )
                w_sl = g.call_function(_ATEN.slice.Tensor, args=(w_bf16, 0, bad_start, None, bad_step))
                out = g.call_function(
                    _ATEN.mm.default, args=(x, g.call_function(_ATEN.t.default, args=(w_sl,)))
                )
                g.output((out,))
                gm = torch.fx.GraphModule(torch.nn.Module(), g)
                before = str(gm.graph)
                self.assertEqual(
                    fp8_block_matmul.rewrite_fp8_block_matmul(
                        gm,
                        slot_meta=[
                            _FakeSlotMeta((4, 256), torch.bfloat16),
                            _FakeSlotMeta((256, 256), torch.float8_e4m3fn),
                            _FakeSlotMeta((2, 2), torch.float32),
                        ],
                    ),
                    0,
                )
                self.assertEqual(str(gm.graph), before)

        # 2. Concrete-end slice on leading dim (dim=0 of 3D weight) must not be stripped.
        g = torch.fx.Graph()
        x, w, s, offs = g.placeholder("x"), g.placeholder("w"), g.placeholder("s"), g.placeholder("offs")
        w_bf16, _ = _add_inplace_mul_dequant(
            g, w, s, (4, 256, 256), torch.bfloat16, with_noop_slices=False
        )
        w_sl = g.call_function(_ATEN.slice.Tensor, args=(w_bf16, 0, 0, 4, 1))
        w_t = g.call_function(_ATEN.transpose.int, args=(w_sl, 1, 2))
        out = g.call_function(_ATEN._grouped_mm.default, args=(x, w_t), kwargs={"offs": offs})
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((16, 256), torch.bfloat16),
                    _FakeSlotMeta((4, 256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((4, 2, 2), torch.float32),
                    _FakeSlotMeta((4,), torch.int32),
                ],
            ),
            0,
        )
        self.assertEqual(str(gm.graph), before)

        # 3. Over-long index list ([ids, None, None, None] on 3D bank) must not fuse.
        g = torch.fx.Graph()
        x, w_bank, s_bank, ids = (
            g.placeholder("x"),
            g.placeholder("w_bank"),
            g.placeholder("s_bank"),
            g.placeholder("ids"),
        )
        w_idx = g.call_function(_ATEN.index.Tensor, args=(w_bank, [ids, None, None, None]))
        s_idx = g.call_function(_ATEN.index.Tensor, args=(s_bank, [ids, None, None, None]))
        w_deq = _add_functional_dequant(g, w_idx, s_idx, (4, 256, 256), torch.bfloat16)
        bmm = g.call_function(
            _ATEN.bmm.default, args=(w_deq, g.call_function(_ATEN.unsqueeze.default, args=(x, -1)))
        )
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((4, 256), torch.bfloat16),
                    _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((8, 2, 2), torch.float32),
                    _FakeSlotMeta((4,), torch.int64),
                ],
            ),
            0,
        )
        self.assertEqual(str(gm.graph), before)

        # 4. index_select with bool dim=False must not fuse.
        g = torch.fx.Graph()
        x, w_bank, s_bank, ids = (
            g.placeholder("x"),
            g.placeholder("w_bank"),
            g.placeholder("s_bank"),
            g.placeholder("ids"),
        )
        w_idx = g.call_function(_ATEN.index_select.default, args=(w_bank, False, ids))
        s_idx = g.call_function(_ATEN.index_select.default, args=(s_bank, False, ids))
        w_deq = _add_functional_dequant(g, w_idx, s_idx, (4, 256, 256), torch.bfloat16)
        bmm = g.call_function(
            _ATEN.bmm.default, args=(w_deq, g.call_function(_ATEN.unsqueeze.default, args=(x, -1)))
        )
        out = g.call_function(_ATEN.squeeze.dim, args=(bmm, -1))
        g.output((out,))
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        before = str(gm.graph)
        self.assertEqual(
            fp8_block_matmul.rewrite_fp8_block_matmul(
                gm,
                slot_meta=[
                    _FakeSlotMeta((4, 256), torch.bfloat16),
                    _FakeSlotMeta((8, 256, 256), torch.float8_e4m3fn),
                    _FakeSlotMeta((8, 2, 2), torch.float32),
                    _FakeSlotMeta((4,), torch.int64),
                ],
            ),
            0,
        )
        self.assertEqual(str(gm.graph), before)


@testutil.requires_cuda_triton
class FP8BlockMatmulCUDATest(unittest.TestCase):
    """CUDA GPU numerical parity and DefineFunction/CallFunction e2e tests (SM 8.9+)."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cap = torch.cuda.get_device_capability(0)
        if (int(cap[0]), int(cap[1])) < (8, 9):
            raise unittest.SkipTest(f"FP8 Triton kernels require SM >= 8.9, got SM {cap[0]}.{cap[1]}")

    def setUp(self) -> None:
        torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]
        self.device = torch.device("cuda", 0)

    def test_fp8_block_linear_numerical_parity(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            for m in (0, 1, 17, 73):
                for with_bias in (False, True):
                    with self.subTest(dtype=dtype, m=m, with_bias=with_bias):
                        n, k = 256, 384
                        scale_w = k**-0.5
                        x = torch.randn(m, k, device=self.device).to(dtype)
                        w_fp8, s_inv = _quantize_weight_block_fp8(
                            torch.randn(n, k, device=self.device) * scale_w
                        )
                        bias = (torch.randn(n, device=self.device) * 0.2).to(dtype) if with_bias else None

                        actual = _EXEC.fp8_block_linear.default(x, w_fp8, s_inv, bias)
                        w_ref = _reference_dequant_fp8(w_fp8, s_inv, dtype)
                        expected_aten = torch.nn.functional.linear(x, w_ref, bias)
                        self.assertEqual(actual.shape, expected_aten.shape)
                        self.assertEqual(actual.dtype, dtype)
                        if m > 0:
                            # Exact FP8-activation reference verifies zero kernel/scaling bugs.
                            x_qref = _reference_quantize_act_1x128(x)
                            w_f32 = _reference_dequant_fp8(w_fp8, s_inv, torch.float32)
                            expected_fp8 = torch.nn.functional.linear(
                                x_qref, w_f32, bias.float() if bias is not None else None
                            ).to(dtype)
                            self.assertLess((actual.float() - expected_fp8.float()).abs().mean().item(), 1e-2)
                            torch.testing.assert_close(actual.float(), expected_fp8.float(), rtol=5e-2, atol=8e-2)
                            # Parity against pure-ATen BF16/FP16 dequant+linear within FP8 tolerance.
                            self.assertLess((actual.float() - expected_aten.float()).abs().mean().item(), 3.5e-2)
                            torch.testing.assert_close(actual.float(), expected_aten.float(), rtol=8e-2, atol=1.5e-1)

    def test_fp8_block_indexed_matvec_numerical_parity(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            for use_ids in (True, False):
                with self.subTest(dtype=dtype, use_ids=use_ids):
                    e, s, n, k = (6, 4, 256, 384) if use_ids else (4, 4, 256, 384)
                    scale_w = k**-0.5
                    x = torch.randn(s, k, device=self.device).to(dtype)
                    w_bank, s_bank = _quantize_weight_block_fp8(
                        torch.randn(e, n, k, device=self.device) * scale_w
                    )
                    ids = torch.tensor([5, 0, -1, 2], dtype=torch.int64, device=self.device) if use_ids else None

                    actual = _EXEC.fp8_block_indexed_matvec.default(x, w_bank, s_bank, ids)
                    w_sel = w_bank[ids] if ids is not None else w_bank
                    s_sel = s_bank[ids] if ids is not None else s_bank
                    w_ref = _reference_dequant_fp8(w_sel, s_sel, dtype)
                    expected = torch.bmm(w_ref, x.unsqueeze(-1)).squeeze(-1)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)

    def test_fp8_block_grouped_mm_numerical_parity_including_empty_experts(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            for counts in ([0, 17, 0, 65, 0, 5], [0, 0, 0, 0], [19]):
                with self.subTest(dtype=dtype, counts=counts):
                    e = len(counts)
                    s = sum(counts)
                    n, k = 256, 256
                    scale_w = k**-0.5
                    x = torch.randn(s, k, device=self.device).to(dtype)
                    w_fp8, s_inv = _quantize_weight_block_fp8(
                        torch.randn(e, n, k, device=self.device) * scale_w
                    )
                    offs = torch.cumsum(
                        torch.tensor(counts, dtype=torch.int32, device=self.device),
                        dim=0,
                        dtype=torch.int32,
                    )

                    actual = _EXEC.fp8_block_grouped_mm.default(x, w_fp8, s_inv, offs)
                    self.assertEqual(actual.shape, (s, n))
                    self.assertEqual(actual.dtype, dtype)
                    if s > 0:
                        x_qref = _reference_quantize_act_1x128(x)
                        w_f32 = _reference_dequant_fp8(w_fp8, s_inv, torch.float32)
                        expected_fp8 = torch.empty((s, n), dtype=dtype, device=self.device)
                        start = 0
                        for exp_idx, cnt in enumerate(counts):
                            if cnt > 0:
                                expected_fp8[start : start + cnt] = (
                                    x_qref[start : start + cnt] @ w_f32[exp_idx].t()
                                ).to(dtype)
                                start += cnt
                        self.assertLess((actual.float() - expected_fp8.float()).abs().mean().item(), 1e-2)
                        torch.testing.assert_close(actual.float(), expected_fp8.float(), rtol=5e-2, atol=8e-2)

                        w_ref = _reference_dequant_fp8(w_fp8, s_inv, dtype)
                        expected_aten = _ATEN._grouped_mm.default(x, w_ref.transpose(1, 2), offs=offs)
                        self.assertLess((actual.float() - expected_aten.float()).abs().mean().item(), 3.5e-2)
                        torch.testing.assert_close(actual.float(), expected_aten.float(), rtol=8e-2, atol=1.5e-1)

    def test_on_device_bounds_safety_for_bad_expert_ids_and_offs(self) -> None:
        # 1. Out-of-range expert_ids in fp8_block_indexed_matvec produce exact zeros for invalid
        # rows without OOB reads, while valid rows still match pure ATen.
        e, n, k = 4, 256, 256
        scale_w = k**-0.5
        x = torch.randn(4, k, device=self.device).to(torch.bfloat16)
        w_bank, s_bank = _quantize_weight_block_fp8(torch.randn(e, n, k, device=self.device) * scale_w)
        bad_ids = torch.tensor([e + 5, -e - 3, 0, -1], dtype=torch.int64, device=self.device)
        actual = _EXEC.fp8_block_indexed_matvec.default(x, w_bank, s_bank, bad_ids)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(actual[0], torch.zeros(n, dtype=torch.bfloat16, device=self.device)))
        self.assertTrue(torch.equal(actual[1], torch.zeros(n, dtype=torch.bfloat16, device=self.device)))
        valid_ids = torch.tensor([0, 3], dtype=torch.int64, device=self.device)
        w_ref = _reference_dequant_fp8(w_bank[valid_ids], s_bank[valid_ids], torch.bfloat16)
        expected_valid = torch.bmm(w_ref, x[2:].unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(actual[2:].float(), expected_valid.float(), rtol=2e-2, atol=2e-2)

        # 2. Out-of-range, negative, and non-monotonic offs in fp8_block_grouped_mm stay strictly
        # in-bounds and match sanitized cummax(clamp(0, s)) reference.
        s_rows = 16
        x_grp = torch.randn(s_rows, k, device=self.device).to(torch.bfloat16)
        bad_offs = torch.tensor([-4, 10, 5, 999], dtype=torch.int32, device=self.device)
        actual_grp = _EXEC.fp8_block_grouped_mm.default(x_grp, w_bank, s_bank, bad_offs)
        torch.cuda.synchronize()
        self.assertEqual(actual_grp.shape, (s_rows, n))
        safe_offs = torch.cummax(bad_offs.clamp(0, s_rows), dim=0).values
        w_ref_all = _reference_dequant_fp8(w_bank, s_bank, torch.bfloat16)
        expected_grp = _ATEN._grouped_mm.default(x_grp, w_ref_all.transpose(1, 2), offs=safe_offs)
        torch.testing.assert_close(actual_grp.float(), expected_grp.float(), rtol=8e-2, atol=1.5e-1)

        # 3. e == 0 with s > 0 returns deterministic zeros without launching a 0-expert kernel.
        out_e0 = _EXEC.fp8_block_grouped_mm.default(
            x_grp,
            torch.empty((0, n, k), dtype=torch.float8_e4m3fn, device=self.device),
            torch.empty((0, n // 128, k // 128), dtype=torch.float32, device=self.device),
            torch.empty((0,), dtype=torch.int32, device=self.device),
        )
        self.assertTrue(torch.equal(out_e0, torch.zeros((s_rows, n), dtype=torch.bfloat16, device=self.device)))

    def _run_define_and_call(
        self,
        *,
        name: str,
        inputs: Sequence[torch.Tensor],
        ops: Sequence[worker_pb2.FunctionOp],
        output_slot: int,
        slot_meta: Sequence[worker_pb2.SlotMeta],
        compile_mode: str,
    ) -> torch.Tensor:
        servicer = worker_server.TensorWorkerServicer(default_device=str(self.device))
        ctx = mock.MagicMock()
        sid = servicer.CreateSession(
            worker_pb2.CreateSessionRequest(device=str(self.device)), ctx
        ).session_id
        try:
            handles: list[int] = [servicer.register_tensor(sid, t) for t in inputs]

            def_req = worker_pb2.DefineFunctionRequest(
                session_id=sid,
                name=name,
                num_inputs=len(inputs),
                ops=list(ops),
                output_slots=[output_slot],
                compile=True,
                compile_mode=compile_mode,
                slot_meta=list(slot_meta),
            )
            fn_handle = servicer.DefineFunction(def_req, ctx).handle
            if compile_mode == "reduce-overhead":
                dynamo_counters["inductor"].clear()

            # Five calls exercise the full reduce-overhead lifecycle: eager observe,
            # compile+warmup, CUDA graph record, and two graph replays.
            out_t: torch.Tensor | None = None
            for _ in range(5):
                call_resp = servicer.CallFunction(
                    worker_pb2.CallFunctionRequest(
                        session_id=sid,
                        handle=fn_handle,
                        input_handles=handles,
                    ),
                    ctx,
                )
                out_meta = call_resp.outputs[0]
                out_handle = out_meta.handle
                get_resp = servicer.GetTensor(
                    worker_pb2.GetTensorRequest(session_id=sid, handle=out_handle),
                    ctx,
                )
                out_t = worker_server.bytes_to_tensor(
                    get_resp.data,
                    list(out_meta.shape),
                    out_meta.dtype,
                    torch.device("cpu"),
                )
                servicer.FreeTensors(
                    worker_pb2.FreeTensorsRequest(session_id=sid, handles=[out_handle]),
                    ctx,
                )
            fn_obj = servicer._sessions[sid].functions[fn_handle]  # pyright: ignore[reportPrivateUsage]
            assert isinstance(fn_obj, worker_server._CompiledFunction)  # pyright: ignore[reportPrivateUsage]
            self.assertTrue(fn_obj._compiled_succeeded)  # pyright: ignore[reportPrivateUsage]
            self.assertIsNotNone(fn_obj._compiled_entry)  # pyright: ignore[reportPrivateUsage]
            if compile_mode == "reduce-overhead":
                self.assertEqual(dynamo_counters["inductor"]["cudagraph_skips"], 0)
            assert out_t is not None
            return out_t
        finally:
            servicer.CloseSession(worker_pb2.CloseSessionRequest(session_id=sid), ctx)
            servicer.close()

    def test_define_and_call_function_default_and_reduce_overhead(self) -> None:
        def sl(i: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(value_slot=i)

        def il(v: int) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(int_val=v)

        def ilist(vals: Sequence[int]) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(
                sequence_val=worker_pb2.OpArgList(
                    items=[worker_pb2.OpArg(int_val=v) for v in vals]
                )
            )

        def kw(name: str, value: worker_pb2.OpArg) -> worker_pb2.NamedOpArg:
            return worker_pb2.NamedOpArg(name=name, value=value)

        def darg(dt: torch.dtype) -> worker_pb2.OpArg:
            return worker_pb2.OpArg(dtype_val=_dtype_name(dt))

        # 1. Dense linear (functional dequant + mm)
        m, n, k = 16, 256, 256
        scale_w = k**-0.5
        x = torch.randn(m, k, device=self.device).to(torch.bfloat16)
        w, s = _quantize_weight_block_fp8(torch.randn(n, k, device=self.device) * scale_w)
        w_ref = _reference_dequant_fp8(w, s, torch.bfloat16)
        expected_dense = torch.mm(x, w_ref.t()).cpu()

        dense_ops = [
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(1)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(3), ilist([2, 128, 2, 128])]),
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(2)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(5), ilist([2, 1, 2, 1])]),
            worker_pb2.FunctionOp(op="aten.mul.Tensor", args=[sl(4), sl(6)]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(7), ilist([256, 256])]),
            worker_pb2.FunctionOp(op="aten.t.default", args=[sl(8)]),
            worker_pb2.FunctionOp(op="aten.mm.default", args=[sl(0), sl(9)]),
        ]
        dense_meta = [
            _tensor_slot_meta(x),
            _tensor_slot_meta(w),
            _tensor_slot_meta(s),
            worker_pb2.SlotMeta(shape=[256, 256], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[2, 2], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[2, 1, 2, 1], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[256, 256], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[256, 256], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[m, n], dtype="bfloat16"),
        ]

        # 2. Indexed MoE decode (index + functional dequant + bmm + squeeze)
        e, s_tok = 4, 4
        x_moe = torch.randn(s_tok, k, device=self.device).to(torch.bfloat16)
        w_bank, s_bank = _quantize_weight_block_fp8(torch.randn(e, n, k, device=self.device) * scale_w)
        ids = torch.tensor([3, 1, 0, 2], dtype=torch.int64, device=self.device)
        expected_moe = (
            torch.bmm(
                _reference_dequant_fp8(w_bank[ids], s_bank[ids], torch.bfloat16),
                x_moe.unsqueeze(-1),
            )
            .squeeze(-1)
            .cpu()
        )

        idx_list_arg = worker_pb2.OpArg(sequence_val=worker_pb2.OpArgList(items=[sl(3)]))
        moe_ops = [
            worker_pb2.FunctionOp(op="aten.index.Tensor", args=[sl(1), idx_list_arg]),
            worker_pb2.FunctionOp(op="aten.index.Tensor", args=[sl(2), idx_list_arg]),
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(4)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(6), ilist([s_tok, 2, 128, 2, 128])]),
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(5)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(8), ilist([s_tok, 2, 1, 2, 1])]),
            worker_pb2.FunctionOp(op="aten.mul.Tensor", args=[sl(7), sl(9)]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(10), ilist([s_tok, n, k])]),
            worker_pb2.FunctionOp(op="aten.unsqueeze.default", args=[sl(0), il(-1)]),
            worker_pb2.FunctionOp(op="aten.bmm.default", args=[sl(11), sl(12)]),
            worker_pb2.FunctionOp(op="aten.squeeze.dim", args=[sl(13), il(-1)]),
        ]
        moe_meta = [
            _tensor_slot_meta(x_moe),
            _tensor_slot_meta(w_bank),
            _tensor_slot_meta(s_bank),
            _tensor_slot_meta(ids),
            worker_pb2.SlotMeta(shape=[s_tok, n, k], dtype="float8_e4m3fn"),
            worker_pb2.SlotMeta(shape=[s_tok, 2, 2], dtype="float32"),
            worker_pb2.SlotMeta(shape=[s_tok, n, k], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, 2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, 2, 2], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, 2, 1, 2, 1], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, 2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, n, k], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, k, 1], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, n, 1], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_tok, n], dtype="bfloat16"),
        ]

        # 3. Grouped MoE prefill (functional dequant + transpose + _grouped_mm with empty expert)
        counts = [0, 9, 0, 15]
        s_grp = sum(counts)
        x_grp = torch.randn(s_grp, k, device=self.device).to(torch.bfloat16)
        offs = torch.cumsum(
            torch.tensor(counts, dtype=torch.int32, device=self.device),
            dim=0,
            dtype=torch.int32,
        )
        expected_grp = _ATEN._grouped_mm.default(
            x_grp,
            _reference_dequant_fp8(w_bank, s_bank, torch.bfloat16).transpose(1, 2),
            offs=offs,
        ).cpu()

        grp_ops = [
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(1)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(4), ilist([e, 2, 128, 2, 128])]),
            worker_pb2.FunctionOp(op="aten._to_copy.default", args=[sl(2)], kwargs=[kw("dtype", darg(torch.bfloat16))]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(6), ilist([e, 2, 1, 2, 1])]),
            worker_pb2.FunctionOp(op="aten.mul.Tensor", args=[sl(5), sl(7)]),
            worker_pb2.FunctionOp(op="aten.view.default", args=[sl(8), ilist([e, n, k])]),
            worker_pb2.FunctionOp(op="aten.transpose.int", args=[sl(9), il(1), il(2)]),
            worker_pb2.FunctionOp(op="aten._grouped_mm.default", args=[sl(0), sl(10)], kwargs=[kw("offs", sl(3))]),
        ]
        grp_meta = [
            _tensor_slot_meta(x_grp),
            _tensor_slot_meta(w_bank),
            _tensor_slot_meta(s_bank),
            _tensor_slot_meta(offs),
            worker_pb2.SlotMeta(shape=[e, n, k], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, 2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, 2, 2], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, 2, 1, 2, 1], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, 2, 128, 2, 128], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, n, k], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[e, k, n], dtype="bfloat16"),
            worker_pb2.SlotMeta(shape=[s_grp, n], dtype="bfloat16"),
        ]

        orig_rewrite = fx_rewrites.rewrite_op_graph
        for compile_mode in ("", "reduce-overhead"):
            with self.subTest(compile_mode=compile_mode):
                rewrite_counts: list[int] = []

                def _spy_rewrite(*args: Any, **kwargs: Any) -> int:
                    count = orig_rewrite(*args, **kwargs)
                    rewrite_counts.append(count)
                    return count

                with (
                    mock.patch.dict(os.environ, {"VXPU_DISABLE_FX_REWRITES": "0"}),
                    mock.patch.object(fx_rewrites, "rewrite_op_graph", side_effect=_spy_rewrite),
                ):
                    out_dense = self._run_define_and_call(
                        name=f"fp8_dense_{compile_mode}",
                        inputs=(x, w, s),
                        ops=dense_ops,
                        output_slot=10,
                        slot_meta=dense_meta,
                        compile_mode=compile_mode,
                    )
                    torch.testing.assert_close(out_dense.float(), expected_dense.float(), rtol=8e-2, atol=1e-1)

                    out_moe = self._run_define_and_call(
                        name=f"fp8_moe_{compile_mode}",
                        inputs=(x_moe, w_bank, s_bank, ids),
                        ops=moe_ops,
                        output_slot=14,
                        slot_meta=moe_meta,
                        compile_mode=compile_mode,
                    )
                    torch.testing.assert_close(out_moe.float(), expected_moe.float(), rtol=2e-2, atol=2e-2)

                    out_grp = self._run_define_and_call(
                        name=f"fp8_grp_{compile_mode}",
                        inputs=(x_grp, w_bank, s_bank, offs),
                        ops=grp_ops,
                        output_slot=11,
                        slot_meta=grp_meta,
                        compile_mode=compile_mode,
                    )
                    torch.testing.assert_close(out_grp.float(), expected_grp.float(), rtol=8e-2, atol=1e-1)

                self.assertEqual(rewrite_counts, [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
