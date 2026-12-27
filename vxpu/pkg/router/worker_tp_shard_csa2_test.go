// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package router

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func csa2Replacer(bsz, seq, heads, headDim, ropeDim, kvLen, oGroups, oRank, qLora, hidden int) *strings.Replacer {
	i := strconv.Itoa
	hd, gr := heads*headDim, oGroups*oRank
	return strings.NewReplacer(
		"{BS}", i(bsz*seq), "{B}", i(bsz), "{S}", i(seq), "{H}", i(heads), "{D}", i(headDim),
		"{HD}", i(hd), "{NR}", i(headDim-ropeDim), "{RD}", i(ropeDim), "{RH}", i(ropeDim/2),
		"{T}", i(kvLen), "{G}", i(oGroups), "{R}", i(oRank), "{GR}", i(gr), "{DG}", i(hd/oGroups),
		"{QL}", i(qLora), "{HS}", i(hidden), "{SC}", fmt.Sprintf("%g", 1.0/math.Sqrt(float64(headDim))),
	)
}

// buildCSA2EinsumDSL constructs a DeepSeek-V4.1 CSA2 attention graph matching
// DeepSeekV41Attention.forward: wq_b -> tail RoPE -> MQA einsum scores ->
// masked_fill -> sink softmax -> MQA einsum values -> inverse tail RoPE ->
// grouped wo_a einsum -> row-parallel wo_b.
func buildCSA2EinsumDSL(bsz, seq, heads, headDim, ropeDim, kvLen, oGroups, oRank, qLora, hidden int) string {
	return csa2Replacer(bsz, seq, heads, headDim, ropeDim, kvLen, oGroups, oRank, qLora, hidden).Replace(`
		%qr: f32[{BS}, {QL}]
		%cos: f32[{B}, {S}, 1, {RH}]
		%sin: f32[{B}, {S}, 1, {RH}]
		%neg_sin: f32[{B}, {S}, 1, {RH}]
		%rows: f32[{B}, {S}, {T}, {D}]
		%inv_mask: f32[{B}, {S}, 1, {T}]
		bound %wq_b: f32[{HD}, {QL}]
		bound %attn_sink: f32[{H}]
		bound %wo_a: f32[{GR}, {DG}]
		bound %wo_b: f32[{HS}, {GR}]
		%wqb_t: f32[{QL}, {HD}] = aten.t.default(%wq_b)
		%q2: f32[{BS}, {HD}] = aten.mm.default(%qr, %wqb_t)
		%q4: f32[{B}, {S}, {H}, {D}] = aten.reshape.default(%q2, [{B}, {S}, {H}, {D}])
		%q_head: f32[{B}, {S}, {H}, {NR}] = aten.slice.Tensor(%q4, 3, 0, {NR}, 1)
		%q_tail: f32[{B}, {S}, {H}, {RD}] = aten.slice.Tensor(%q4, 3, {NR}, {D}, 1)
		%q_tail_f: f32[{B}, {S}, {H}, {RD}] = aten.to.dtype(%q_tail, f32)
		%q_pair: f32[{B}, {S}, {H}, {RH}, 2] = aten.reshape.default(%q_tail_f, [{B}, {S}, {H}, {RH}, 2])
		(%qx0: f32[{B}, {S}, {H}, {RH}], %qx1: f32[{B}, {S}, {H}, {RH}]) = aten.unbind.int(%q_pair, -1)
		%qxc0: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%qx0, %cos)
		%qxs1: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%qx1, %sin)
		%qr0: f32[{B}, {S}, {H}, {RH}] = aten.sub.Tensor(%qxc0, %qxs1)
		%qxs0: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%qx0, %sin)
		%qxc1: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%qx1, %cos)
		%qr1: f32[{B}, {S}, {H}, {RH}] = aten.add.Tensor(%qxs0, %qxc1)
		%q_stk: f32[{B}, {S}, {H}, {RH}, 2] = aten.stack.default([%qr0, %qr1], -1)
		%q_rot: f32[{B}, {S}, {H}, {RD}] = aten.flatten.using_ints(%q_stk, -2)
		%q_rot_d: f32[{B}, {S}, {H}, {RD}] = aten._to_copy.default(%q_rot, dtype=f32)
		%q_rope: f32[{B}, {S}, {H}, {D}] = aten.cat.default([%q_head, %q_rot_d], -1)
		%q_f: f32[{B}, {S}, {H}, {D}] = aten.to.dtype(%q_rope, f32)
		%scores_raw: f32[{B}, {S}, {H}, {T}] = aten.einsum.default("bmhd,bmtd->bmht", [%q_f, %rows])
		%scores_sc: f32[{B}, {S}, {H}, {T}] = aten.mul.Tensor(%scores_raw, {SC})
		%scores: f32[{B}, {S}, {H}, {T}] = aten.masked_fill.Scalar(%scores_sc, %inv_mask, -inf)
		%sink_f: f32[{H}] = aten.to.dtype(%attn_sink, f32)
		%sink: f32[1, 1, {H}, 1] = aten.view.default(%sink_f, [1, 1, {H}, 1])
		%s_amax: f32[{B}, {S}, {H}, 1] = aten.amax.default(%scores, [-1], true)
		%smax: f32[{B}, {S}, {H}, 1] = aten.maximum.default(%s_amax, %sink)
		%s_shift: f32[{B}, {S}, {H}, {T}] = aten.sub.Tensor(%scores, %smax)
		%p: f32[{B}, {S}, {H}, {T}] = aten.exp.default(%s_shift)
		%p_sum: f32[{B}, {S}, {H}, 1] = aten.sum.dim_IntList(%p, [-1], true)
		%sink_shift: f32[{B}, {S}, {H}, 1] = aten.sub.Tensor(%sink, %smax)
		%sink_exp: f32[{B}, {S}, {H}, 1] = aten.exp.default(%sink_shift)
		%denom: f32[{B}, {S}, {H}, 1] = aten.add.Tensor(%p_sum, %sink_exp)
		%pv: f32[{B}, {S}, {H}, {D}] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
		%o_f: f32[{B}, {S}, {H}, {D}] = aten.div.Tensor(%pv, %denom)
		%o_cast: f32[{B}, {S}, {H}, {D}] = aten.to.dtype(%o_f, f32)
		%o_head: f32[{B}, {S}, {H}, {NR}] = aten.slice.Tensor(%o_cast, 3, 0, {NR}, 1)
		%o_tail: f32[{B}, {S}, {H}, {RD}] = aten.slice.Tensor(%o_cast, 3, {NR}, {D}, 1)
		%o_pair: f32[{B}, {S}, {H}, {RH}, 2] = aten.reshape.default(%o_tail, [{B}, {S}, {H}, {RH}, 2])
		%ox0: f32[{B}, {S}, {H}, {RH}] = aten.select.int(%o_pair, -1, 0)
		%ox1: f32[{B}, {S}, {H}, {RH}] = aten.select.int(%o_pair, -1, 1)
		%oxc0: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%ox0, %cos)
		%oxs1: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%ox1, %neg_sin)
		%or0: f32[{B}, {S}, {H}, {RH}] = aten.sub.Tensor(%oxc0, %oxs1)
		%oxs0: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%ox0, %neg_sin)
		%oxc1: f32[{B}, {S}, {H}, {RH}] = aten.mul.Tensor(%ox1, %cos)
		%or1: f32[{B}, {S}, {H}, {RH}] = aten.add.Tensor(%oxs0, %oxc1)
		%o_stk: f32[{B}, {S}, {H}, {RH}, 2] = aten.stack.default([%or0, %or1], -1)
		%o_rot: f32[{B}, {S}, {H}, {RD}] = aten.flatten.using_ints(%o_stk, -2)
		%o_rope: f32[{B}, {S}, {H}, {D}] = aten.cat.default([%o_head, %o_rot], -1)
		%o_grp: f32[{B}, {S}, {G}, {DG}] = aten.reshape.default(%o_rope, [{B}, {S}, {G}, -1])
		%woa_d: f32[{GR}, {DG}] = aten.to.dtype(%wo_a, f32)
		%woa_3d: f32[{G}, {R}, {DG}] = aten.view.default(%woa_d, [{G}, {R}, -1])
		%o_proj: f32[{B}, {S}, {G}, {R}] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
		%o_flat: f32[{B}, {S}, {GR}] = aten.flatten.using_ints(%o_proj, 2)
		%o_2d: f32[{BS}, {GR}] = aten.view.default(%o_flat, [{BS}, {GR}])
		%wob_t: f32[{GR}, {HS}] = aten.t.default(%wo_b)
		%out_2d: f32[{BS}, {HS}] = aten.mm.default(%o_2d, %wob_t)
		%out: f32[{B}, {S}, {HS}] = aten.view.default(%out_2d, [{B}, {S}, {HS}])
		return %out`)
}

// buildCSA2DecomposedDSL constructs a CSA2 attention graph whose einsums are
// lowered into aten.matmul.default, aten.bmm.default, aten.permute.default,
// and aten.expand.default (matching AOTAutograd decomposition).
func buildCSA2DecomposedDSL(bsz, seq, heads, headDim, kvLen, oGroups, oRank, qLora, hidden int) string {
	return csa2Replacer(bsz, seq, heads, headDim, 0, kvLen, oGroups, oRank, qLora, hidden).Replace(`
		%qr: f32[{BS}, {QL}]
		%rows: f32[{B}, {S}, {T}, {D}]
		%inv_mask: f32[{B}, {S}, 1, {T}]
		bound %wq_b: f32[{HD}, {QL}]
		bound %attn_sink: f32[{H}]
		bound %wo_a: f32[{GR}, {DG}]
		bound %wo_b: f32[{HS}, {GR}]
		%wqb_t: f32[{QL}, {HD}] = aten.t.default(%wq_b)
		%q2: f32[{BS}, {HD}] = aten.mm.default(%qr, %wqb_t)
		%q: f32[{B}, {S}, {H}, {D}] = aten.view.default(%q2, [{B}, {S}, {H}, {D}])
		%rows_t: f32[{B}, {S}, {D}, {T}] = aten.transpose.int(%rows, -2, -1)
		%scores_raw: f32[{B}, {S}, {H}, {T}] = aten.matmul.default(%q, %rows_t)
		%scores_sc: f32[{B}, {S}, {H}, {T}] = aten.mul.Scalar(%scores_raw, {SC})
		%scores: f32[{B}, {S}, {H}, {T}] = aten.masked_fill.Scalar(%scores_sc, %inv_mask, -inf)
		%sink_v: f32[1, 1, {H}, 1] = aten.view.default(%attn_sink, [1, 1, {H}, 1])
		%sink: f32[{B}, {S}, {H}, 1] = aten.expand.default(%sink_v, [{B}, {S}, {H}, 1])
		%s_amax: f32[{B}, {S}, {H}, 1] = aten.amax.default(%scores, [-1], true)
		%smax: f32[{B}, {S}, {H}, 1] = aten.maximum.default(%s_amax, %sink)
		%s_shift: f32[{B}, {S}, {H}, {T}] = aten.sub.Tensor(%scores, %smax)
		%p: f32[{B}, {S}, {H}, {T}] = aten.exp.default(%s_shift)
		%p_sum: f32[{B}, {S}, {H}, 1] = aten.sum.dim_IntList(%p, [-1], true)
		%sink_shift: f32[{B}, {S}, {H}, 1] = aten.sub.Tensor(%sink, %smax)
		%sink_exp: f32[{B}, {S}, {H}, 1] = aten.exp.default(%sink_shift)
		%denom: f32[{B}, {S}, {H}, 1] = aten.add.Tensor(%p_sum, %sink_exp)
		%p_3d: f32[{BS}, {H}, {T}] = aten.view.default(%p, [{BS}, {H}, {T}])
		%rows_3d: f32[{BS}, {T}, {D}] = aten.view.default(%rows, [{BS}, {T}, {D}])
		%pv_3d: f32[{BS}, {H}, {D}] = aten.bmm.default(%p_3d, %rows_3d)
		%pv: f32[{B}, {S}, {H}, {D}] = aten.view.default(%pv_3d, [{B}, {S}, {H}, {D}])
		%o: f32[{B}, {S}, {H}, {D}] = aten.div.Tensor(%pv, %denom)
		%o_grp: f32[{B}, {S}, {G}, {DG}] = aten.reshape.default(%o, [{B}, {S}, {G}, {DG}])
		%o_perm: f32[{G}, {B}, {S}, {DG}] = aten.permute.default(%o_grp, [2, 0, 1, 3])
		%o_bmm: f32[{G}, {BS}, {DG}] = aten.reshape.default(%o_perm, [{G}, {BS}, {DG}])
		%woa_3d: f32[{G}, {R}, {DG}] = aten.view.default(%wo_a, [{G}, {R}, {DG}])
		%woa_t: f32[{G}, {DG}, {R}] = aten.permute.default(%woa_3d, [0, 2, 1])
		%proj_bmm: f32[{G}, {BS}, {R}] = aten.bmm.default(%o_bmm, %woa_t)
		%proj_4d: f32[{G}, {B}, {S}, {R}] = aten.reshape.default(%proj_bmm, [{G}, {B}, {S}, {R}])
		%o_proj: f32[{B}, {S}, {G}, {R}] = aten.permute.default(%proj_4d, [1, 2, 0, 3])
		%o_2d: f32[{BS}, {GR}] = aten.reshape.default(%o_proj, [{BS}, {GR}])
		%wob_t: f32[{GR}, {HS}] = aten.t.default(%wo_b)
		%out: f32[{BS}, {HS}] = aten.mm.default(%o_2d, %wob_t)
		return %out`)
}

// buildMinimalCSA2DSL constructs a compact CSA2 graph with optional extra
// inputs, weights, ops, and return expression for composition and fail-closed tests.
func buildMinimalCSA2DSL(bsz, seq, heads, headDim, oGroups, oRank int, extraDyn, extraBound, extraOps, ret string) string {
	return csa2Replacer(bsz, seq, heads, headDim, 0, 4, oGroups, oRank, 6, 6).Replace(`
		%qr: f32[{BS}, {QL}]
		%rows: f32[{B}, {S}, {T}, {D}]
		%inv_mask: f32[{B}, {S}, 1, {T}]
		` + extraDyn + `
		bound %wq_b: f32[{HD}, {QL}]
		bound %attn_sink: f32[{H}]
		bound %wo_a: f32[{GR}, {DG}]
		bound %wo_b: f32[{HS}, {GR}]
		` + extraBound + `
		%wqb_t: f32[{QL}, {HD}] = aten.t.default(%wq_b)
		%q2: f32[{BS}, {HD}] = aten.mm.default(%qr, %wqb_t)
		%q: f32[{B}, {S}, {H}, {D}] = aten.reshape.default(%q2, [{B}, {S}, {H}, {D}])
		%sc_raw: f32[{B}, {S}, {H}, {T}] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
		%sc: f32[{B}, {S}, {H}, {T}] = aten.masked_fill.Scalar(%sc_raw, %inv_mask, -inf)
		%sink: f32[1, 1, {H}, 1] = aten.view.default(%attn_sink, [1, 1, {H}, 1])
		%amax: f32[{B}, {S}, {H}, 1] = aten.amax.default(%sc, [-1], true)
		%smax: f32[{B}, {S}, {H}, 1] = aten.maximum.default(%amax, %sink)
		%s_sh: f32[{B}, {S}, {H}, {T}] = aten.sub.Tensor(%sc, %smax)
		%p: f32[{B}, {S}, {H}, {T}] = aten.exp.default(%s_sh)
		%p_sum: f32[{B}, {S}, {H}, 1] = aten.sum.dim_IntList(%p, [-1], true)
		%s_diff: f32[{B}, {S}, {H}, 1] = aten.sub.Tensor(%sink, %smax)
		%s_exp: f32[{B}, {S}, {H}, 1] = aten.exp.default(%s_diff)
		%denom: f32[{B}, {S}, {H}, 1] = aten.add.Tensor(%p_sum, %s_exp)
		%pv: f32[{B}, {S}, {H}, {D}] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
		%o: f32[{B}, {S}, {H}, {D}] = aten.div.Tensor(%pv, %denom)
		%o_grp: f32[{B}, {S}, {G}, {DG}] = aten.reshape.default(%o, [{B}, {S}, {G}, -1])
		%woa_3d: f32[{G}, {R}, {DG}] = aten.view.default(%wo_a, [{G}, {R}, -1])
		%o_proj: f32[{B}, {S}, {G}, {R}] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
		%o_2d: f32[{BS}, {GR}] = aten.reshape.default(%o_proj, [{BS}, {GR}])
		%wob_t: f32[{GR}, {HS}] = aten.t.default(%wo_b)
		%attn_out: f32[{BS}, {HS}] = aten.mm.default(%o_2d, %wob_t)
		` + extraOps + `
		return ` + ret)
}

func testStrides(shape []int64) []int64 {
	st, acc := make([]int64, len(shape)), int64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		st[i], acc = acc, acc*shape[i]
	}
	return st
}

func evalBroadcastOp(t *testing.T, a, b testTensor, fn func(x, y float64) float64) testTensor {
	t.Helper()
	r := max(len(a.shape), len(b.shape))
	outShape, aPad, bPad := make([]int64, r), r-len(a.shape), r-len(b.shape)
	for d := range r {
		da, db := int64(1), int64(1)
		if d >= aPad {
			da = a.shape[d-aPad]
		}
		if d >= bPad {
			db = b.shape[d-bPad]
		}
		if da != db && da != 1 && db != 1 {
			t.Fatalf("broadcast mismatch %v vs %v", a.shape, b.shape)
		}
		outShape[d] = max(da, db)
	}
	n, _ := shapeNumel(outShape)
	aSt, bSt, outSt, out := testStrides(a.shape), testStrides(b.shape), testStrides(outShape), make([]float64, n)
	for idx := range n {
		rem, ai, bi := idx, int64(0), int64(0)
		for d := range r {
			c := rem / outSt[d]
			rem %= outSt[d]
			if d >= aPad && a.shape[d-aPad] > 1 {
				ai += c * aSt[d-aPad]
			}
			if d >= bPad && b.shape[d-bPad] > 1 {
				bi += c * bSt[d-bPad]
			}
		}
		out[idx] = fn(a.data[ai], b.data[bi])
	}
	return testTensor{shape: outShape, data: out}
}

func evalPermute(src testTensor, dims []int64) testTensor {
	r := len(src.shape)
	outShape, perm := make([]int64, r), make([]int, r)
	for i, raw := range dims {
		d := normDim(raw, r)
		perm[i], outShape[i] = d, src.shape[d]
	}
	inSt, outSt, out := testStrides(src.shape), testStrides(outShape), make([]float64, len(src.data))
	for idx := range int64(len(out)) {
		rem, srcIdx := idx, int64(0)
		for d := range r {
			c := rem / outSt[d]
			rem %= outSt[d]
			srcIdx += c * inSt[perm[d]]
		}
		out[idx] = src.data[srcIdx]
	}
	return testTensor{shape: outShape, data: out}
}

func evalSlice(src testTensor, dim int, start, end int64) testTensor {
	dimSz := src.shape[dim]
	if start < 0 {
		start += dimSz
	}
	if end < 0 {
		end += dimSz
	}
	start, end = max(int64(0), min(start, dimSz)), max(int64(0), min(end, dimSz))
	end = max(start, end)
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	outShape, out := slices.Clone(src.shape), make([]float64, outer*(end-start)*inner)
	outShape[dim] = end - start
	for o := range outer {
		copy(out[o*(end-start)*inner:(o+1)*(end-start)*inner], src.data[(o*dimSz+start)*inner:(o*dimSz+end)*inner])
	}
	return testTensor{shape: outShape, data: out}
}

func evalSelect(src testTensor, dim int, index int64) testTensor {
	if index < 0 {
		index += src.shape[dim]
	}
	t := evalSlice(src, dim, index, index+1)
	t.shape = slices.Concat(src.shape[:dim], src.shape[dim+1:])
	return t
}

func evalCat(parts []testTensor, dim int) testTensor {
	outer, _ := shapeNumel(parts[0].shape[:dim])
	inner, _ := shapeNumel(parts[0].shape[dim+1:])
	var totalD int64
	for _, p := range parts {
		totalD += p.shape[dim]
	}
	outShape, out := slices.Clone(parts[0].shape), make([]float64, outer*totalD*inner)
	outShape[dim] = totalD
	for o := range outer {
		dst := o * totalD * inner
		for _, p := range parts {
			sz := p.shape[dim] * inner
			copy(out[dst:dst+sz], p.data[o*sz:(o+1)*sz])
			dst += sz
		}
	}
	return testTensor{shape: outShape, data: out}
}

func evalReduceDim(src testTensor, dim int, keepdim, isMax bool) testTensor {
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz, outShape := src.shape[dim], slices.Concat(src.shape[:dim], src.shape[dim+1:])
	if keepdim {
		outShape = slices.Clone(src.shape)
		outShape[dim] = 1
	}
	out := make([]float64, outer*inner)
	for o := range outer {
		for i := range inner {
			acc := 0.0
			if isMax {
				acc = math.Inf(-1)
			}
			for d := range dimSz {
				if v := src.data[(o*dimSz+d)*inner+i]; isMax {
					acc = max(acc, v)
				} else {
					acc += v
				}
			}
			out[o*inner+i] = acc
		}
	}
	return testTensor{shape: outShape, data: out}
}

func evalEinsum(eq string, a, b testTensor) testTensor {
	inPart, outSub, _ := strings.Cut(strings.ReplaceAll(eq, " ", ""), "->")
	subA, subB, _ := strings.Cut(inPart, ",")
	dimSz, outMap := map[byte]int64{}, map[byte]bool{}
	var all, contract []byte
	for _, pair := range []struct {
		s  string
		sh []int64
	}{{subA, a.shape}, {subB, b.shape}} {
		for i := range len(pair.s) {
			if c := pair.s[i]; dimSz[c] == 0 {
				dimSz[c], all = pair.sh[i], append(all, c)
			}
		}
	}
	outShape := make([]int64, len(outSub))
	for i := range len(outSub) {
		outShape[i], outMap[outSub[i]] = dimSz[outSub[i]], true
	}
	for _, c := range all {
		if !outMap[c] {
			contract = append(contract, c)
		}
	}
	aSt, bSt, outSt := testStrides(a.shape), testStrides(b.shape), testStrides(outShape)
	nOut, _ := shapeNumel(outShape)
	out, coords := make([]float64, nOut), map[byte]int64{}
	var rec func(int, *float64)
	rec = func(ci int, acc *float64) {
		if ci == len(contract) {
			var ai, bi int64
			for i := range len(subA) {
				ai += coords[subA[i]] * aSt[i]
			}
			for i := range len(subB) {
				bi += coords[subB[i]] * bSt[i]
			}
			*acc += a.data[ai] * b.data[bi]
			return
		}
		for v := range dimSz[contract[ci]] {
			coords[contract[ci]] = v
			rec(ci+1, acc)
		}
	}
	for oi := range nOut {
		rem := oi
		for i := range len(outSub) {
			coords[outSub[i]], rem = rem/outSt[i], rem%outSt[i]
		}
		rec(0, &out[oi])
	}
	return testTensor{shape: outShape, data: out}
}

func evalBatchedMatmul(a, b testTensor) testTensor {
	r := max(len(a.shape), len(b.shape))
	m, k, n := a.shape[len(a.shape)-2], a.shape[len(a.shape)-1], b.shape[len(b.shape)-1]
	batchShape, aPad, bPad := make([]int64, r-2), r-len(a.shape), r-len(b.shape)
	for d := range batchShape {
		da, db := int64(1), int64(1)
		if d >= aPad {
			da = a.shape[d-aPad]
		}
		if d >= bPad {
			db = b.shape[d-bPad]
		}
		batchShape[d] = max(da, db)
	}
	aSt, bSt, bOutSt := testStrides(a.shape), testStrides(b.shape), testStrides(batchShape)
	nBatch, _ := shapeNumel(batchShape)
	out := make([]float64, nBatch*m*n)
	for bi := range nBatch {
		rem, aBase, bBase := bi, int64(0), int64(0)
		for d := range batchShape {
			c := rem / bOutSt[d]
			rem %= bOutSt[d]
			if d >= aPad && a.shape[d-aPad] > 1 {
				aBase += c * aSt[d-aPad]
			}
			if d >= bPad && b.shape[d-bPad] > 1 {
				bBase += c * bSt[d-bPad]
			}
		}
		for mi := range m {
			for ni := range n {
				var acc float64
				for ki := range k {
					acc += a.data[aBase+mi*k+ki] * b.data[bBase+ki*n+ni]
				}
				out[(bi*m+mi)*n+ni] = acc
			}
		}
	}
	return testTensor{shape: append(batchShape, m, n), data: out}
}

// evalCSA2Op evaluates CSA2 attention ops and broadcast/reduction/transpose ops
// inside evalTPMultiRank so CSA2 tests reuse the shared multi-rank evaluator.
func evalCSA2Op(t *testing.T, op *pb.FunctionOp, slots []testTensor) ([]testTensor, bool) {
	t.Helper()
	args := op.GetArgs()
	one := func(v testTensor) ([]testTensor, bool) { return []testTensor{v}, true }
	argTensor := func(a *pb.OpArg) testTensor {
		if s, ok := argSlot(a); ok {
			return slots[s]
		}
		if bv, ok := a.GetKind().(*pb.OpArg_BoolVal); ok {
			if bv.BoolVal {
				return testTensor{data: []float64{1}}
			}
			return testTensor{data: []float64{0}}
		}
		return testTensor{data: []float64{evalFloatArg(a)}}
	}
	switch op.GetOp() {
	case "aten.unbind.int":
		src := slots[args[0].GetValueSlot()]
		dim, _ := argNormDim(args[1], len(src.shape))
		outs := make([]testTensor, src.shape[dim])
		for idx := range src.shape[dim] {
			outs[idx] = evalSelect(src, dim, idx)
		}
		return outs, true
	case "aten.slice.Tensor":
		src := slots[args[0].GetValueSlot()]
		dim, _ := argNormDim(args[1], len(src.shape))
		start, _ := argInt(args[2])
		end, _ := argInt(args[3])
		return one(evalSlice(src, dim, start, end))
	case "aten.select.int":
		src := slots[args[0].GetValueSlot()]
		dim, _ := argNormDim(args[1], len(src.shape))
		idx, _ := argInt(args[2])
		return one(evalSelect(src, dim, idx))
	case "aten.cat.default", "aten.stack.default":
		items := args[0].GetSequenceVal().GetItems()
		parts := make([]testTensor, len(items))
		for i, it := range items {
			parts[i] = slots[it.GetValueSlot()]
		}
		if op.GetOp() == "aten.cat.default" {
			dim, _ := argNormDim(args[1], len(parts[0].shape))
			return one(evalCat(parts, dim))
		}
		dim, _ := argNormDim(args[1], len(parts[0].shape)+1)
		for i, p := range parts {
			parts[i] = testTensor{shape: slices.Concat(p.shape[:dim], []int64{1}, p.shape[dim:]), data: p.data}
		}
		return one(evalCat(parts, dim))
	case "aten.permute.default":
		dims, _ := argIntSeq(args[1])
		return one(evalPermute(slots[args[0].GetValueSlot()], dims))
	case "aten.transpose.int":
		src := slots[args[0].GetValueSlot()]
		d0, _ := argNormDim(args[1], len(src.shape))
		d1, _ := argNormDim(args[2], len(src.shape))
		dims := make([]int64, len(src.shape))
		for i := range dims {
			dims[i] = int64(i)
		}
		dims[d0], dims[d1] = dims[d1], dims[d0]
		return one(evalPermute(src, dims))
	case "aten.expand.default":
		src := slots[args[0].GetValueSlot()]
		target, _ := argIntSeq(args[1])
		for i, d := range target {
			if d == -1 {
				target[i] = src.shape[i-(len(target)-len(src.shape))]
			}
		}
		n, _ := shapeNumel(target)
		return one(evalBroadcastOp(t, src, testTensor{shape: target, data: make([]float64, n)}, func(x, _ float64) float64 { return x }))
	case "aten.add.Tensor":
		return one(evalBroadcastOp(t, argTensor(args[0]), argTensor(args[1]), func(x, y float64) float64 { return x + y }))
	case "aten.sub.Tensor":
		return one(evalBroadcastOp(t, argTensor(args[0]), argTensor(args[1]), func(x, y float64) float64 { return x - y }))
	case "aten.mul.Tensor":
		return one(evalBroadcastOp(t, argTensor(args[0]), argTensor(args[1]), func(x, y float64) float64 { return x * y }))
	case "aten.div.Tensor":
		return one(evalBroadcastOp(t, argTensor(args[0]), argTensor(args[1]), func(x, y float64) float64 { return x / y }))
	case "aten.maximum.default":
		return one(evalBroadcastOp(t, argTensor(args[0]), argTensor(args[1]), func(x, y float64) float64 { return max(x, y) }))
	case "aten.masked_fill.Scalar":
		fill := evalFloatArg(args[2])
		return one(evalBroadcastOp(t, slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()], func(x, m float64) float64 {
			if m != 0 {
				return fill
			}
			return x
		}))
	case "aten.mul.Scalar", "aten.exp.default":
		src := slots[args[0].GetValueSlot()]
		buf := make([]float64, len(src.data))
		for i, v := range src.data {
			if op.GetOp() == "aten.exp.default" {
				buf[i] = math.Exp(v)
			} else {
				buf[i] = v * evalFloatArg(args[1])
			}
		}
		return one(testTensor{shape: slices.Clone(src.shape), data: buf})
	case "aten.amax.default", "aten.sum.dim_IntList":
		src := slots[args[0].GetValueSlot()]
		dims, _ := argIntSeq(args[1])
		kd := false
		if len(args) >= 3 && !isNoneArg(args[2]) {
			kd, _ = argBool(args[2])
		}
		return one(evalReduceDim(src, normDim(dims[0], len(src.shape)), kd, op.GetOp() == "aten.amax.default"))
	case "aten.einsum.default":
		items := args[1].GetSequenceVal().GetItems()
		return one(evalEinsum(args[0].GetStringVal(), slots[items[0].GetValueSlot()], slots[items[1].GetValueSlot()]))
	case "aten.bmm.default", "aten.matmul.default":
		return one(evalBatchedMatmul(slots[args[0].GetValueSlot()], slots[args[1].GetValueSlot()]))
	}
	return nil, false
}

func makeCSA2MaskInput(maskIdx int, req *pb.DefineFunctionRequest) []testTensor {
	inputs := makeGraphInputs(req)
	mask := &inputs[maskIdx]
	kvLen := mask.shape[len(mask.shape)-1]
	for i := range mask.data {
		if int64(i)%kvLen == kvLen-1 {
			mask.data[i] = 1
		} else {
			mask.data[i] = 0
		}
	}
	return inputs
}

func assertCSA2WeightSpecs(t *testing.T, p *TPShardedPlan, ws int, wantShapes [][]int64) {
	t.Helper()
	wantDims := []int{0, 0, 0, 1}
	for i, dim := range wantDims {
		got := p.WeightShards[i]
		if !got.Sharded || got.Dim != dim || got.SplitHalves || !slices.Equal(got.RankShapes[0], wantShapes[i]) {
			t.Fatalf("ws=%d weight[%d]=%+v, want sharded dim=%d shape=%v", ws, i, got, dim, wantShapes[i])
		}
	}
}

func TestShardDefineFunctionTP_CSA2Attention(t *testing.T) {
	for _, tc := range []struct {
		name    string
		dsl     string
		maskIdx int
	}{
		{"einsum_with_tail_rope", buildCSA2EinsumDSL(2, 3, 8, 8, 4, 4, 4, 4, 6, 6), 5},
		{"decomposed_bmm_matmul", buildCSA2DecomposedDSL(2, 3, 8, 8, 4, 4, 4, 6, 6), 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			inputs := makeCSA2MaskInput(tc.maskIdx, req)
			for _, ws := range []int{2, 4} {
				p := assertTPPlanEquiv(t, req, ws, inputs)
				if p.ShardedBlocks != 1 {
					t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
				}
				assertCSA2WeightSpecs(t, p, ws, [][]int64{
					{int64(64 / ws), 6}, {int64(8 / ws)}, {int64(16 / ws), 16}, {6, int64(16 / ws)},
				})
				ops := opNamesOf(p.RankRequests[0])
				arIdx := slices.Index(ops, TPAllReduceSumOp)
				if arIdx <= 0 || ops[arIdx-1] != "aten.mm.default" || slices.Contains(ops[arIdx+1:], TPAllReduceSumOp) {
					t.Fatalf("ws=%d want single %s immediately after wo_b mm; ops=%v", ws, TPAllReduceSumOp, ops)
				}
			}
		})
	}
}

func TestShardDefineFunctionTP_CSA2WhileLoopAndComposition(t *testing.T) {
	hasAR := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == TPAllReduceSumOp })
	}

	t.Run("while_loop_prefill_and_decode", func(t *testing.T) {
		block := parseATenGraph(t, buildCSA2DecomposedDSL(1, 2, 8, 8, 4, 4, 4, 6, 6))
		loopReq := wrapTPWhileLoop(block, 2, true)
		inputs := makeCSA2MaskInput(3, loopReq)
		inputs[0] = testTensor{data: []float64{0}}
		for _, ws := range []int{2, 4} {
			p := assertTPPlanEquiv(t, loopReq, ws, inputs)
			ops := p.RankRequests[0].GetOps()
			wl := ops[len(ops)-1].GetWhileLoop()
			if p.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(wl.GetBody().GetOps()) {
				t.Fatalf("ws=%d unexpected while_loop plan: blocks=%d", ws, p.ShardedBlocks)
			}
			wantShapes := [][]int64{{int64(64 / ws), 6}, {int64(8 / ws)}, {int64(16 / ws), 16}, {6, int64(16 / ws)}}
			assertCSA2WeightSpecs(t, p, ws, wantShapes)
			for i, want := range wantShapes {
				if !slices.Equal(wl.GetCond().GetSlotMeta()[4+i].GetShape(), want) ||
					!slices.Equal(wl.GetBody().GetSlotMeta()[4+i].GetShape(), want) {
					t.Fatalf("ws=%d loop meta[%d] mismatch: cond=%v body=%v want=%v",
						ws, i, wl.GetCond().GetSlotMeta()[4+i].GetShape(), wl.GetBody().GetSlotMeta()[4+i].GetShape(), want)
				}
			}
		}
	})

	t.Run("composes_with_dense_mlp_and_moe", func(t *testing.T) {
		req := parseATenGraph(t, buildMinimalCSA2DSL(1, 2, 4, 8, 2, 4,
			`%idx: i32[2, 2]`,
			`bound %wg: f32[8, 6]
			bound %wu: f32[8, 6]
			bound %wd: f32[6, 8]
			bound %w_up: bf16[4, 8, 6]
			bound %w_dn: bf16[4, 6, 8]`,
			`%wgt: f32[6, 8] = aten.t.default(%wg)
			%gate: f32[2, 8] = aten.mm.default(%attn_out, %wgt)
			%wut: f32[6, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%attn_out, %wut)
			%act: f32[2, 8] = aten.silu.default(%gate)
			%mid: f32[2, 8] = aten.mul.Tensor(%act, %up)
			%wdt: f32[8, 6] = aten.t.default(%wd)
			%mlp_out: f32[2, 6] = aten.mm.default(%mid, %wdt)
			%moe_in: bf16[2, 6] = aten.to.dtype(%mlp_out, bf16)
			%moe_u: bf16[2, 2, 8] = vxpu.bf16_indexed_matvec.default(%moe_in, %w_up, %idx)
			%moe_a: bf16[2, 2, 8] = aten.silu.default(%moe_u)
			%moe_d: bf16[2, 2, 6] = vxpu.bf16_indexed_matvec.default(%moe_a, %w_dn, %idx)
			%out: bf16[2, 6] = aten.sum.dim_IntList(%moe_d, [1], false)`,
			`%out`))
		inputs := makeCSA2MaskInput(2, req)
		inputs[3] = testTensor{shape: []int64{2, 2}, data: []float64{0, 2, 1, 3}}
		p := assertTPPlanEquiv(t, req, 2, inputs)
		if p.ShardedBlocks != 3 {
			t.Fatalf("ShardedBlocks=%d, want 3 (CSA2 + MLP + MoE)", p.ShardedBlocks)
		}
		for i, wantDim := range []int{0, 0, 0, 1, 0, 0, 1, 1, 2} {
			if !p.WeightShards[i].Sharded || p.WeightShards[i].Dim != wantDim {
				t.Fatalf("weight[%d]=%+v, want sharded dim=%d", i, p.WeightShards[i], wantDim)
			}
		}
	})
}

func TestShardDefineFunctionTP_CSA2DivisibilityAndFailClosed(t *testing.T) {
	t.Run("rejects_non_divisible_or_leaking_blocks", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			ws   int
			dsl  string
		}{
			{"o_groups_not_divisible", 4, buildCSA2EinsumDSL(1, 2, 8, 8, 4, 4, 2, 4, 6, 6)},
			{"o_groups_eq_1", 2, buildCSA2EinsumDSL(1, 1, 4, 8, 4, 4, 1, 4, 6, 6)},
			{"num_heads_not_divisible", 2, buildMinimalCSA2DSL(1, 1, 3, 8, 2, 4, "", "", "", "%attn_out")},
			{"shared_attn_sink_outside_block", 2, buildMinimalCSA2DSL(1, 1, 4, 8, 2, 4, "", "", "%leak: f32[4] = aten.neg.default(%attn_sink)", "%attn_out, %leak")},
			{"escaping_sharded_intermediate", 2, buildMinimalCSA2DSL(1, 1, 4, 8, 2, 4, "", "", "", "%attn_out, %q")},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := parseATenGraph(t, tc.dsl)
				orig := proto.CloneOf(req)
				if _, err := ShardDefineFunctionTP(req, tc.ws); err == nil {
					t.Fatalf("expected error for %s (ws=%d), got nil", tc.name, tc.ws)
				}
				if !proto.Equal(req, orig) {
					t.Fatalf("request was mutated on error for %s", tc.name)
				}
			})
		}
	})

	t.Run("non_divisible_csa2_leaves_graph_valid_for_other_blocks", func(t *testing.T) {
		// CSA2 has o_groups=2 (not divisible by ws=4), while the following MLP has inter=8 (divisible by 4).
		req := parseATenGraph(t, buildMinimalCSA2DSL(1, 2, 4, 8, 2, 4, "",
			`bound %wu: f32[8, 6]
			bound %wd: f32[6, 8]`,
			`%wut: f32[6, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%attn_out, %wut)
			%act: f32[2, 8] = aten.silu.default(%up)
			%wdt: f32[8, 6] = aten.t.default(%wd)
			%out: f32[2, 6] = aten.mm.default(%act, %wdt)`,
			`%out`))
		p := assertTPPlanEquiv(t, req, 4, makeCSA2MaskInput(2, req))
		if p.ShardedBlocks != 1 {
			t.Fatalf("ShardedBlocks=%d, want 1 (only MLP)", p.ShardedBlocks)
		}
		for i := range 4 {
			if p.WeightShards[i].Sharded {
				t.Fatalf("CSA2 weight[%d] unexpectedly sharded: %+v", i, p.WeightShards[i])
			}
		}
		if !p.WeightShards[4].Sharded || p.WeightShards[4].Dim != 0 || !p.WeightShards[5].Sharded || p.WeightShards[5].Dim != 1 {
			t.Fatalf("MLP weights unexpected: %+v", p.WeightShards[4:])
		}
	})
}
