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
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// buildCSA2EinsumDSL constructs a DeepSeek-V4.1 CSA2 attention graph matching
// DeepSeekV41Attention.forward: wq_b -> tail RoPE -> MQA einsum scores ->
// masked_fill -> sink softmax -> MQA einsum values -> inverse tail RoPE ->
// grouped wo_a einsum -> row-parallel wo_b.
func buildCSA2EinsumDSL(bsz, seq, heads, headDim, ropeDim, kvLen, oGroups, oRank, qLora, hidden int) string {
	bs := bsz * seq
	hd := heads * headDim
	nonRope := headDim - ropeDim
	ropeHalf := ropeDim / 2
	dPerGroup := hd / oGroups
	gr := oGroups * oRank
	scale := 1.0 / math.Sqrt(float64(headDim))
	return fmt.Sprintf(`
		%%qr: f32[%d, %d]
		%%cos: f32[%d, %d, 1, %d]
		%%sin: f32[%d, %d, 1, %d]
		%%neg_sin: f32[%d, %d, 1, %d]
		%%rows: f32[%d, %d, %d, %d]
		%%inv_mask: f32[%d, %d, 1, %d]
		bound %%wq_b: f32[%d, %d]
		bound %%attn_sink: f32[%d]
		bound %%wo_a: f32[%d, %d]
		bound %%wo_b: f32[%d, %d]
		%%wqb_t: f32[%d, %d] = aten.t.default(%%wq_b)
		%%q2: f32[%d, %d] = aten.mm.default(%%qr, %%wqb_t)
		%%q4: f32[%d, %d, %d, %d] = aten.reshape.default(%%q2, [%d, %d, %d, %d])
		%%q_head: f32[%d, %d, %d, %d] = aten.slice.Tensor(%%q4, 3, 0, %d, 1)
		%%q_tail: f32[%d, %d, %d, %d] = aten.slice.Tensor(%%q4, 3, %d, %d, 1)
		%%q_tail_f: f32[%d, %d, %d, %d] = aten.to.dtype(%%q_tail, f32)
		%%q_pair: f32[%d, %d, %d, %d, 2] = aten.reshape.default(%%q_tail_f, [%d, %d, %d, %d, 2])
		(%%qx0: f32[%d, %d, %d, %d], %%qx1: f32[%d, %d, %d, %d]) = aten.unbind.int(%%q_pair, -1)
		%%qxc0: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%qx0, %%cos)
		%%qxs1: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%qx1, %%sin)
		%%qr0: f32[%d, %d, %d, %d] = aten.sub.Tensor(%%qxc0, %%qxs1)
		%%qxs0: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%qx0, %%sin)
		%%qxc1: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%qx1, %%cos)
		%%qr1: f32[%d, %d, %d, %d] = aten.add.Tensor(%%qxs0, %%qxc1)
		%%q_stk: f32[%d, %d, %d, %d, 2] = aten.stack.default([%%qr0, %%qr1], -1)
		%%q_rot: f32[%d, %d, %d, %d] = aten.flatten.using_ints(%%q_stk, -2)
		%%q_rot_d: f32[%d, %d, %d, %d] = aten._to_copy.default(%%q_rot, dtype=f32)
		%%q_rope: f32[%d, %d, %d, %d] = aten.cat.default([%%q_head, %%q_rot_d], -1)
		%%q_f: f32[%d, %d, %d, %d] = aten.to.dtype(%%q_rope, f32)
		%%scores_raw: f32[%d, %d, %d, %d] = aten.einsum.default("bmhd,bmtd->bmht", [%%q_f, %%rows])
		%%scores_sc: f32[%d, %d, %d, %d] = aten.mul.Scalar(%%scores_raw, %g)
		%%scores: f32[%d, %d, %d, %d] = aten.masked_fill.Scalar(%%scores_sc, %%inv_mask, -inf)
		%%sink_f: f32[%d] = aten.to.dtype(%%attn_sink, f32)
		%%sink: f32[1, 1, %d, 1] = aten.view.default(%%sink_f, [1, 1, %d, 1])
		%%s_amax: f32[%d, %d, %d, 1] = aten.amax.default(%%scores, [-1], true)
		%%smax: f32[%d, %d, %d, 1] = aten.maximum.default(%%s_amax, %%sink)
		%%s_shift: f32[%d, %d, %d, %d] = aten.sub.Tensor(%%scores, %%smax)
		%%p: f32[%d, %d, %d, %d] = aten.exp.default(%%s_shift)
		%%p_sum: f32[%d, %d, %d, 1] = aten.sum.dim_IntList(%%p, [-1], true)
		%%sink_shift: f32[%d, %d, %d, 1] = aten.sub.Tensor(%%sink, %%smax)
		%%sink_exp: f32[%d, %d, %d, 1] = aten.exp.default(%%sink_shift)
		%%denom: f32[%d, %d, %d, 1] = aten.add.Tensor(%%p_sum, %%sink_exp)
		%%pv: f32[%d, %d, %d, %d] = aten.einsum.default("bmht,bmtd->bmhd", [%%p, %%rows])
		%%o_f: f32[%d, %d, %d, %d] = aten.div.Tensor(%%pv, %%denom)
		%%o_cast: f32[%d, %d, %d, %d] = aten.to.dtype(%%o_f, f32)
		%%o_head: f32[%d, %d, %d, %d] = aten.slice.Tensor(%%o_cast, 3, 0, %d, 1)
		%%o_tail: f32[%d, %d, %d, %d] = aten.slice.Tensor(%%o_cast, 3, %d, %d, 1)
		%%o_pair: f32[%d, %d, %d, %d, 2] = aten.reshape.default(%%o_tail, [%d, %d, %d, %d, 2])
		%%ox0: f32[%d, %d, %d, %d] = aten.select.int(%%o_pair, -1, 0)
		%%ox1: f32[%d, %d, %d, %d] = aten.select.int(%%o_pair, -1, 1)
		%%oxc0: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%ox0, %%cos)
		%%oxs1: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%ox1, %%neg_sin)
		%%or0: f32[%d, %d, %d, %d] = aten.sub.Tensor(%%oxc0, %%oxs1)
		%%oxs0: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%ox0, %%neg_sin)
		%%oxc1: f32[%d, %d, %d, %d] = aten.mul.Tensor(%%ox1, %%cos)
		%%or1: f32[%d, %d, %d, %d] = aten.add.Tensor(%%oxs0, %%oxc1)
		%%o_stk: f32[%d, %d, %d, %d, 2] = aten.stack.default([%%or0, %%or1], -1)
		%%o_rot: f32[%d, %d, %d, %d] = aten.flatten.using_ints(%%o_stk, -2)
		%%o_rope: f32[%d, %d, %d, %d] = aten.cat.default([%%o_head, %%o_rot], -1)
		%%o_grp: f32[%d, %d, %d, %d] = aten.reshape.default(%%o_rope, [%d, %d, %d, -1])
		%%woa_d: f32[%d, %d] = aten.to.dtype(%%wo_a, f32)
		%%woa_3d: f32[%d, %d, %d] = aten.view.default(%%woa_d, [%d, %d, -1])
		%%o_proj: f32[%d, %d, %d, %d] = aten.einsum.default("bsgd,grd->bsgr", [%%o_grp, %%woa_3d])
		%%o_flat: f32[%d, %d, %d] = aten.flatten.using_ints(%%o_proj, 2)
		%%o_2d: f32[%d, %d] = aten.view.default(%%o_flat, [%d, %d])
		%%wob_t: f32[%d, %d] = aten.t.default(%%wo_b)
		%%out_2d: f32[%d, %d] = aten.mm.default(%%o_2d, %%wob_t)
		%%out: f32[%d, %d, %d] = aten.view.default(%%out_2d, [%d, %d, %d])
		return %%out`,
		bs, qLora,
		bsz, seq, ropeHalf,
		bsz, seq, ropeHalf,
		bsz, seq, ropeHalf,
		bsz, seq, kvLen, headDim,
		bsz, seq, kvLen,
		hd, qLora,
		heads,
		gr, dPerGroup,
		hidden, gr,
		qLora, hd,
		bs, hd,
		bsz, seq, heads, headDim, bsz, seq, heads, headDim,
		bsz, seq, heads, nonRope, nonRope,
		bsz, seq, heads, ropeDim, nonRope, headDim,
		bsz, seq, heads, ropeDim,
		bsz, seq, heads, ropeHalf, bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf, bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeDim,
		bsz, seq, heads, ropeDim,
		bsz, seq, heads, headDim,
		bsz, seq, heads, headDim,
		bsz, seq, heads, kvLen,
		bsz, seq, heads, kvLen, scale,
		bsz, seq, heads, kvLen,
		heads,
		heads, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads, kvLen,
		bsz, seq, heads, kvLen,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads, headDim,
		bsz, seq, heads, headDim,
		bsz, seq, heads, headDim,
		bsz, seq, heads, nonRope, nonRope,
		bsz, seq, heads, ropeDim, nonRope, headDim,
		bsz, seq, heads, ropeHalf, bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeHalf,
		bsz, seq, heads, ropeDim,
		bsz, seq, heads, headDim,
		bsz, seq, oGroups, dPerGroup, bsz, seq, oGroups,
		gr, dPerGroup,
		oGroups, oRank, dPerGroup, oGroups, oRank,
		bsz, seq, oGroups, oRank,
		bsz, seq, gr,
		bs, gr, bs, gr,
		gr, hidden,
		bs, hidden,
		bsz, seq, hidden, bsz, seq, hidden,
	)
}

// buildCSA2DecomposedDSL constructs a CSA2 attention graph whose einsums are
// lowered into aten.matmul.default, aten.bmm.default, aten.permute.default,
// and aten.expand.default (matching AOTAutograd decomposition).
func buildCSA2DecomposedDSL(bsz, seq, heads, headDim, kvLen, oGroups, oRank, qLora, hidden int) string {
	bs := bsz * seq
	hd := heads * headDim
	dPerGroup := hd / oGroups
	gr := oGroups * oRank
	scale := 1.0 / math.Sqrt(float64(headDim))
	return fmt.Sprintf(`
		%%qr: f32[%d, %d]
		%%rows: f32[%d, %d, %d, %d]
		%%inv_mask: f32[%d, %d, 1, %d]
		bound %%wq_b: f32[%d, %d]
		bound %%attn_sink: f32[%d]
		bound %%wo_a: f32[%d, %d]
		bound %%wo_b: f32[%d, %d]
		%%wqb_t: f32[%d, %d] = aten.t.default(%%wq_b)
		%%q2: f32[%d, %d] = aten.mm.default(%%qr, %%wqb_t)
		%%q: f32[%d, %d, %d, %d] = aten.view.default(%%q2, [%d, %d, %d, %d])
		%%rows_t: f32[%d, %d, %d, %d] = aten.transpose.int(%%rows, -2, -1)
		%%scores_raw: f32[%d, %d, %d, %d] = aten.matmul.default(%%q, %%rows_t)
		%%scores_sc: f32[%d, %d, %d, %d] = aten.mul.Scalar(%%scores_raw, %g)
		%%scores: f32[%d, %d, %d, %d] = aten.masked_fill.Scalar(%%scores_sc, %%inv_mask, -inf)
		%%sink_v: f32[1, 1, %d, 1] = aten.view.default(%%attn_sink, [1, 1, %d, 1])
		%%sink: f32[%d, %d, %d, 1] = aten.expand.default(%%sink_v, [%d, %d, %d, 1])
		%%s_amax: f32[%d, %d, %d, 1] = aten.amax.default(%%scores, [-1], true)
		%%smax: f32[%d, %d, %d, 1] = aten.maximum.default(%%s_amax, %%sink)
		%%s_shift: f32[%d, %d, %d, %d] = aten.sub.Tensor(%%scores, %%smax)
		%%p: f32[%d, %d, %d, %d] = aten.exp.default(%%s_shift)
		%%p_sum: f32[%d, %d, %d, 1] = aten.sum.dim_IntList(%%p, [-1], true)
		%%sink_shift: f32[%d, %d, %d, 1] = aten.sub.Tensor(%%sink, %%smax)
		%%sink_exp: f32[%d, %d, %d, 1] = aten.exp.default(%%sink_shift)
		%%denom: f32[%d, %d, %d, 1] = aten.add.Tensor(%%p_sum, %%sink_exp)
		%%p_3d: f32[%d, %d, %d] = aten.view.default(%%p, [%d, %d, %d])
		%%rows_3d: f32[%d, %d, %d] = aten.view.default(%%rows, [%d, %d, %d])
		%%pv_3d: f32[%d, %d, %d] = aten.bmm.default(%%p_3d, %%rows_3d)
		%%pv: f32[%d, %d, %d, %d] = aten.view.default(%%pv_3d, [%d, %d, %d, %d])
		%%o: f32[%d, %d, %d, %d] = aten.div.Tensor(%%pv, %%denom)
		%%o_grp: f32[%d, %d, %d, %d] = aten.reshape.default(%%o, [%d, %d, %d, %d])
		%%o_perm: f32[%d, %d, %d, %d] = aten.permute.default(%%o_grp, [2, 0, 1, 3])
		%%o_bmm: f32[%d, %d, %d] = aten.reshape.default(%%o_perm, [%d, %d, %d])
		%%woa_3d: f32[%d, %d, %d] = aten.view.default(%%wo_a, [%d, %d, %d])
		%%woa_t: f32[%d, %d, %d] = aten.permute.default(%%woa_3d, [0, 2, 1])
		%%proj_bmm: f32[%d, %d, %d] = aten.bmm.default(%%o_bmm, %%woa_t)
		%%proj_4d: f32[%d, %d, %d, %d] = aten.reshape.default(%%proj_bmm, [%d, %d, %d, %d])
		%%o_proj: f32[%d, %d, %d, %d] = aten.permute.default(%%proj_4d, [1, 2, 0, 3])
		%%o_2d: f32[%d, %d] = aten.reshape.default(%%o_proj, [%d, %d])
		%%wob_t: f32[%d, %d] = aten.t.default(%%wo_b)
		%%out: f32[%d, %d] = aten.mm.default(%%o_2d, %%wob_t)
		return %%out`,
		bs, qLora,
		bsz, seq, kvLen, headDim,
		bsz, seq, kvLen,
		hd, qLora,
		heads,
		gr, dPerGroup,
		hidden, gr,
		qLora, hd,
		bs, hd,
		bsz, seq, heads, headDim, bsz, seq, heads, headDim,
		bsz, seq, headDim, kvLen,
		bsz, seq, heads, kvLen,
		bsz, seq, heads, kvLen, scale,
		bsz, seq, heads, kvLen,
		heads, heads,
		bsz, seq, heads, bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads, kvLen,
		bsz, seq, heads, kvLen,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bsz, seq, heads,
		bs, heads, kvLen, bs, heads, kvLen,
		bs, kvLen, headDim, bs, kvLen, headDim,
		bs, heads, headDim,
		bsz, seq, heads, headDim, bsz, seq, heads, headDim,
		bsz, seq, heads, headDim,
		bsz, seq, oGroups, dPerGroup, bsz, seq, oGroups, dPerGroup,
		oGroups, bsz, seq, dPerGroup,
		oGroups, bs, dPerGroup, oGroups, bs, dPerGroup,
		oGroups, oRank, dPerGroup, oGroups, oRank, dPerGroup,
		oGroups, dPerGroup, oRank,
		oGroups, bs, oRank,
		oGroups, bsz, seq, oRank, oGroups, bsz, seq, oRank,
		bsz, seq, oGroups, oRank,
		bs, gr, bs, gr,
		gr, hidden,
		bs, hidden,
	)
}

func testStrides(shape []int64) []int64 {
	st := make([]int64, len(shape))
	acc := int64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		st[i] = acc
		acc *= shape[i]
	}
	return st
}

func evalBroadcastOp(t *testing.T, a, b testTensor, fn func(x, y float64) float64) testTensor {
	t.Helper()
	r := max(len(a.shape), len(b.shape))
	outShape := make([]int64, r)
	aPad, bPad := r-len(a.shape), r-len(b.shape)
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
	aSt, bSt, outSt := testStrides(a.shape), testStrides(b.shape), testStrides(outShape)
	out := make([]float64, n)
	for idx := range n {
		rem := idx
		ai, bi := int64(0), int64(0)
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
	outShape := make([]int64, r)
	perm := make([]int, r)
	for i, raw := range dims {
		d := normDim(raw, r)
		perm[i], outShape[i] = d, src.shape[d]
	}
	inSt, outSt := testStrides(src.shape), testStrides(outShape)
	out := make([]float64, len(src.data))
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
	start = max(int64(0), min(start, dimSz))
	end = max(start, min(end, dimSz))
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	outShape := slices.Clone(src.shape)
	outShape[dim] = end - start
	out := make([]float64, outer*(end-start)*inner)
	for o := range outer {
		copy(out[o*(end-start)*inner:(o+1)*(end-start)*inner], src.data[(o*dimSz+start)*inner:(o*dimSz+end)*inner])
	}
	return testTensor{shape: outShape, data: out}
}

func evalSelect(src testTensor, dim int, index int64) testTensor {
	if index < 0 {
		index += src.shape[dim]
	}
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	outShape := slices.Concat(src.shape[:dim], src.shape[dim+1:])
	out := make([]float64, outer*inner)
	for o := range outer {
		copy(out[o*inner:(o+1)*inner], src.data[(o*src.shape[dim]+index)*inner:(o*src.shape[dim]+index+1)*inner])
	}
	return testTensor{shape: outShape, data: out}
}

func evalCat(parts []testTensor, dim int) testTensor {
	outer, _ := shapeNumel(parts[0].shape[:dim])
	inner, _ := shapeNumel(parts[0].shape[dim+1:])
	totalD := int64(0)
	for _, p := range parts {
		totalD += p.shape[dim]
	}
	outShape := slices.Clone(parts[0].shape)
	outShape[dim] = totalD
	out := make([]float64, outer*totalD*inner)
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

func evalStack(parts []testTensor, dim int) testTensor {
	unsqueezed := make([]testTensor, len(parts))
	for i, p := range parts {
		sh := slices.Concat(p.shape[:dim], []int64{1}, p.shape[dim:])
		unsqueezed[i] = testTensor{shape: sh, data: p.data}
	}
	return evalCat(unsqueezed, dim)
}

func evalReduceLast(src testTensor, dim int, keepdim, isMax bool) testTensor {
	outer, _ := shapeNumel(src.shape[:dim])
	inner, _ := shapeNumel(src.shape[dim+1:])
	dimSz := src.shape[dim]
	var outShape []int64
	if keepdim {
		outShape = slices.Clone(src.shape)
		outShape[dim] = 1
	} else {
		outShape = slices.Concat(src.shape[:dim], src.shape[dim+1:])
	}
	out := make([]float64, outer*inner)
	for o := range outer {
		for i := range inner {
			acc := 0.0
			if isMax {
				acc = math.Inf(-1)
			}
			for d := range dimSz {
				v := src.data[(o*dimSz+d)*inner+i]
				if isMax {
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

func evalEinsum(t *testing.T, eq string, a, b testTensor) testTensor {
	t.Helper()
	inPart, outSub, _ := strings.Cut(strings.ReplaceAll(eq, " ", ""), "->")
	subA, subB, _ := strings.Cut(inPart, ",")
	dimSz := map[byte]int64{}
	var all []byte
	addSub := func(sub string, sh []int64) {
		for i := range len(sub) {
			c := sub[i]
			if _, ok := dimSz[c]; !ok {
				dimSz[c], all = sh[i], append(all, c)
			}
		}
	}
	addSub(subA, a.shape)
	addSub(subB, b.shape)
	outShape := make([]int64, len(outSub))
	outMap := map[byte]bool{}
	for i := range len(outSub) {
		outShape[i], outMap[outSub[i]] = dimSz[outSub[i]], true
	}
	var contract []byte
	for _, c := range all {
		if !outMap[c] {
			contract = append(contract, c)
		}
	}
	aSt, bSt, outSt := testStrides(a.shape), testStrides(b.shape), testStrides(outShape)
	nOut, _ := shapeNumel(outShape)
	out := make([]float64, nOut)
	coords := map[byte]int64{}
	var rec func(ci int, acc *float64)
	rec = func(ci int, acc *float64) {
		if ci == len(contract) {
			ai, bi := int64(0), int64(0)
			for i := range len(subA) {
				ai += coords[subA[i]] * aSt[i]
			}
			for i := range len(subB) {
				bi += coords[subB[i]] * bSt[i]
			}
			*acc += a.data[ai] * b.data[bi]
			return
		}
		c := contract[ci]
		for v := range dimSz[c] {
			coords[c] = v
			rec(ci+1, acc)
		}
	}
	for oi := range nOut {
		rem := oi
		for i := range len(outSub) {
			coords[outSub[i]] = rem / outSt[i]
			rem %= outSt[i]
		}
		var acc float64
		rec(0, &acc)
		out[oi] = acc
	}
	return testTensor{shape: outShape, data: out}
}

func evalBatchedMatmul(t *testing.T, a, b testTensor) testTensor {
	t.Helper()
	r := max(len(a.shape), len(b.shape))
	m, k, n := a.shape[len(a.shape)-2], a.shape[len(a.shape)-1], b.shape[len(b.shape)-1]
	batchRank := r - 2
	batchShape := make([]int64, batchRank)
	aPad, bPad := r-len(a.shape), r-len(b.shape)
	for d := range batchRank {
		da, db := int64(1), int64(1)
		if d >= aPad {
			da = a.shape[d-aPad]
		}
		if d >= bPad {
			db = b.shape[d-bPad]
		}
		batchShape[d] = max(da, db)
	}
	outShape := append(slices.Clone(batchShape), m, n)
	aSt, bSt, bOutSt := testStrides(a.shape), testStrides(b.shape), testStrides(batchShape)
	nBatch, _ := shapeNumel(batchShape)
	out := make([]float64, nBatch*m*n)
	for bi := range nBatch {
		rem, aBase, bBase := bi, int64(0), int64(0)
		for d := range batchRank {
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
				acc := 0.0
				for ki := range k {
					acc += a.data[aBase+mi*k+ki] * b.data[bBase+ki*n+ni]
				}
				out[(bi*m+mi)*n+ni] = acc
			}
		}
	}
	return testTensor{shape: outShape, data: out}
}

func evalCSA2TPMultiRank(t *testing.T, reqs []*pb.DefineFunctionRequest, rankInputs [][]testTensor) [][]testTensor {
	t.Helper()
	slots := make([][]testTensor, len(reqs))
	for r, in := range rankInputs {
		slots[r] = slices.Clone(in)
	}
	for opIdx, op0 := range reqs[0].GetOps() {
		if wl0 := op0.GetWhileLoop(); wl0 != nil {
			nCarried := len(wl0.GetCarriedSlots())
			carried, inv := make([][]testTensor, len(reqs)), make([][]testTensor, len(reqs))
			condReqs, bodyReqs := make([]*pb.DefineFunctionRequest, len(reqs)), make([]*pb.DefineFunctionRequest, len(reqs))
			for r, req := range reqs {
				wl := req.GetOps()[opIdx].GetWhileLoop()
				for _, s := range wl.GetCarriedSlots() {
					carried[r] = append(carried[r], slots[r][s])
				}
				for _, s := range wl.GetInvariantSlots() {
					inv[r] = append(inv[r], slots[r][s])
				}
				c, b := wl.GetCond(), wl.GetBody()
				condReqs[r] = &pb.DefineFunctionRequest{NumInputs: c.GetNumInputs(), Ops: c.GetOps(), OutputSlots: c.GetOutputSlots(), SlotMeta: c.GetSlotMeta()}
				bodyReqs[r] = &pb.DefineFunctionRequest{NumInputs: b.GetNumInputs(), Ops: b.GetOps(), OutputSlots: b.GetOutputSlots(), SlotMeta: b.GetSlotMeta()}
			}
			for {
				loopIn := make([][]testTensor, len(reqs))
				for r := range reqs {
					loopIn[r] = append(slices.Clone(carried[r]), inv[r]...)
				}
				if evalCSA2TPMultiRank(t, condReqs, loopIn)[0][0].data[0] == 0 {
					break
				}
				carried = evalCSA2TPMultiRank(t, bodyReqs, loopIn)
			}
			for r := range reqs {
				if len(carried[r]) != nCarried {
					t.Fatalf("rank %d while_loop returned %d carried outputs, want %d", r, len(carried[r]), nCarried)
				}
				slots[r] = append(slots[r], carried[r]...)
			}
			continue
		}
		if op0.GetOp() == TPAllReduceSumOp {
			s := op0.GetArgs()[0].GetValueSlot()
			sum := make([]float64, len(slots[0][s].data))
			for r := range slots {
				for j, v := range slots[r][s].data {
					sum[j] += v
				}
			}
			for r := range slots {
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(slots[0][s].shape), data: slices.Clone(sum)})
			}
			continue
		}
		for r, req := range reqs {
			op, args := req.GetOps()[opIdx], req.GetOps()[opIdx].GetArgs()
			switch op.GetOp() {
			case "aten.unbind.int":
				src := slots[r][args[0].GetValueSlot()]
				dim, _ := argNormDim(args[1], len(src.shape))
				for idx := range src.shape[dim] {
					slots[r] = append(slots[r], evalSelect(src, dim, idx))
				}
			case "aten.chunk.default":
				src := slots[r][args[0].GetValueSlot()]
				dim := 0
				if len(args) >= 3 && !isNoneArg(args[2]) {
					dim, _ = argNormDim(args[2], len(src.shape))
				}
				a, b := evalChunk2(src, dim)
				slots[r] = append(slots[r], a, b)
			case "aten.slice.Tensor":
				src := slots[r][args[0].GetValueSlot()]
				dim, _ := argNormDim(args[1], len(src.shape))
				start, _ := argInt(args[2])
				end, _ := argInt(args[3])
				slots[r] = append(slots[r], evalSlice(src, dim, start, end))
			case "aten.select.int":
				src := slots[r][args[0].GetValueSlot()]
				dim, _ := argNormDim(args[1], len(src.shape))
				idx, _ := argInt(args[2])
				slots[r] = append(slots[r], evalSelect(src, dim, idx))
			case "aten.cat.default":
				items := args[0].GetSequenceVal().GetItems()
				parts := make([]testTensor, len(items))
				for i, it := range items {
					parts[i] = slots[r][it.GetValueSlot()]
				}
				dim, _ := argNormDim(args[1], len(parts[0].shape))
				slots[r] = append(slots[r], evalCat(parts, dim))
			case "aten.stack.default":
				items := args[0].GetSequenceVal().GetItems()
				parts := make([]testTensor, len(items))
				for i, it := range items {
					parts[i] = slots[r][it.GetValueSlot()]
				}
				dim, _ := argNormDim(args[1], len(parts[0].shape)+1)
				slots[r] = append(slots[r], evalStack(parts, dim))
			case "aten.permute.default":
				dims, _ := argIntSeq(args[1])
				slots[r] = append(slots[r], evalPermute(slots[r][args[0].GetValueSlot()], dims))
			case "aten.transpose.int":
				src := slots[r][args[0].GetValueSlot()]
				d0, _ := argNormDim(args[1], len(src.shape))
				d1, _ := argNormDim(args[2], len(src.shape))
				dims := make([]int64, len(src.shape))
				for i := range dims {
					dims[i] = int64(i)
				}
				dims[d0], dims[d1] = dims[d1], dims[d0]
				slots[r] = append(slots[r], evalPermute(src, dims))
			case "aten.expand.default":
				src := slots[r][args[0].GetValueSlot()]
				target, _ := argIntSeq(args[1])
				for i, d := range target {
					if d == -1 {
						target[i] = src.shape[i-(len(target)-len(src.shape))]
					}
				}
				n, _ := shapeNumel(target)
				zeros := testTensor{shape: target, data: make([]float64, n)}
				slots[r] = append(slots[r], evalBroadcastOp(t, src, zeros, func(x, _ float64) float64 { return x }))
			case "aten.add.Tensor":
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, y float64) float64 { return x + y }))
			case "aten.sub.Tensor":
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, y float64) float64 { return x - y }))
			case "aten.mul.Tensor":
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, y float64) float64 { return x * y }))
			case "aten.div.Tensor":
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, y float64) float64 { return x / y }))
			case "aten.maximum.default":
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, y float64) float64 { return max(x, y) }))
			case "aten.masked_fill.Scalar":
				fill := evalFloatArg(args[2])
				slots[r] = append(slots[r], evalBroadcastOp(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], func(x, m float64) float64 {
					if m != 0 {
						return fill
					}
					return x
				}))
			case "aten.mul.Scalar":
				src, sc := slots[r][args[0].GetValueSlot()], evalFloatArg(args[1])
				buf := make([]float64, len(src.data))
				for i, v := range src.data {
					buf[i] = v * sc
				}
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(src.shape), data: buf})
			case "aten.exp.default":
				src := slots[r][args[0].GetValueSlot()]
				buf := make([]float64, len(src.data))
				for i, v := range src.data {
					buf[i] = math.Exp(v)
				}
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(src.shape), data: buf})
			case "aten.amax.default":
				src := slots[r][args[0].GetValueSlot()]
				dims, _ := argIntSeq(args[1])
				kd, _ := argBool(args[2])
				slots[r] = append(slots[r], evalReduceLast(src, normDim(dims[0], len(src.shape)), kd, true))
			case "aten.sum.dim_IntList":
				src := slots[r][args[0].GetValueSlot()]
				dims, _ := argIntSeq(args[1])
				kd := false
				if len(args) >= 3 && !isNoneArg(args[2]) {
					kd, _ = argBool(args[2])
				}
				slots[r] = append(slots[r], evalReduceLast(src, normDim(dims[0], len(src.shape)), kd, false))
			case "aten.einsum.default":
				items := args[1].GetSequenceVal().GetItems()
				slots[r] = append(slots[r], evalEinsum(t, args[0].GetStringVal(), slots[r][items[0].GetValueSlot()], slots[r][items[1].GetValueSlot()]))
			case "aten.bmm.default", "aten.matmul.default":
				slots[r] = append(slots[r], evalBatchedMatmul(t, slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()]))
			case "aten.to.dtype", "aten._to_copy.default":
				src := slots[r][args[0].GetValueSlot()]
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(src.shape), data: slices.Clone(src.data)})
			case bf16IndexedMatvecWorkerOp:
				slots[r] = append(slots[r], evalIndexedMatvec(slots[r][args[0].GetValueSlot()], slots[r][args[1].GetValueSlot()], slots[r][args[2].GetValueSlot()], nil))
			case "aten.lt.Scalar":
				v := 0.0
				if slots[r][args[0].GetValueSlot()].data[0] < evalFloatArg(args[1]) {
					v = 1.0
				}
				slots[r] = append(slots[r], testTensor{data: []float64{v}})
			case "aten.add.Scalar":
				src, delta := slots[r][args[0].GetValueSlot()], evalFloatArg(args[1])
				buf := make([]float64, len(src.data))
				for i, x := range src.data {
					buf[i] = x + delta
				}
				slots[r] = append(slots[r], testTensor{shape: slices.Clone(src.shape), data: buf})
			default:
				out := evalTestGraph(t, &pb.DefineFunctionRequest{
					NumInputs: uint32(len(slots[r])), Ops: []*pb.FunctionOp{op},
					OutputSlots: []uint32{uint32(len(slots[r]))}, SlotMeta: req.GetSlotMeta()[:len(slots[r])+1],
				}, slots[r])[0]
				slots[r] = append(slots[r], out)
			}
		}
	}
	outs := make([][]testTensor, len(reqs))
	for r, req := range reqs {
		for _, s := range req.GetOutputSlots() {
			outs[r] = append(outs[r], slots[r][s])
		}
	}
	return outs
}

func assertCSA2TPEquiv(t *testing.T, req *pb.DefineFunctionRequest, worldSize int, fullInputs []testTensor) *TPShardedPlan {
	t.Helper()
	orig := proto.CloneOf(req)
	plan, err := ShardDefineFunctionTP(req, worldSize)
	if err != nil || !proto.Equal(req, orig) {
		t.Fatalf("ShardDefineFunctionTP(ws=%d) err=%v mutated=%v", worldSize, err, !proto.Equal(req, orig))
	}
	want := evalCSA2TPMultiRank(t, []*pb.DefineFunctionRequest{orig}, [][]testTensor{fullInputs})[0]
	rankInputs, dyn := make([][]testTensor, worldSize), int(req.GetNumInputs())
	for r := range worldSize {
		rankInputs[r] = slices.Clone(fullInputs)
		for bi, spec := range plan.WeightShards {
			if spec.Sharded {
				rankInputs[r][dyn+bi] = sliceTensorSpec(fullInputs[dyn+bi], spec, r, worldSize)
			}
			if !slices.Equal(rankInputs[r][dyn+bi].shape, spec.RankShapes[r]) {
				t.Fatalf("weight[%d] rank %d shape=%v, manifest=%v", bi, r, rankInputs[r][dyn+bi].shape, spec.RankShapes[r])
			}
		}
	}
	for r, got := range evalCSA2TPMultiRank(t, plan.RankRequests, rankInputs) {
		for i := range want {
			if !slices.Equal(got[i].shape, want[i].shape) {
				t.Fatalf("rank %d out[%d] shape=%v, want %v", r, i, got[i].shape, want[i].shape)
			}
			for j, w := range want[i].data {
				if diff := math.Abs(got[i].data[j] - w); math.IsNaN(diff) || diff > 1e-11*max(1, math.Abs(w)) {
					t.Fatalf("rank %d out[%d][%d]=%g, want %g", r, i, j, got[i].data[j], w)
				}
			}
		}
	}
	return plan
}

func makeCSA2MaskInput(maskIdx int, req *pb.DefineFunctionRequest) []testTensor {
	inputs := makeGraphInputs(req)
	// Mask out the last KV slot per query so masked_fill exercises real -inf masking.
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

func TestShardDefineFunctionTP_CSA2AttentionEinsum(t *testing.T) {
	req := parseATenGraph(t, buildCSA2EinsumDSL(2, 3, 8, 8, 4, 4, 4, 4, 6, 6))
	inputs := makeCSA2MaskInput(5, req)
	for _, ws := range []int{2, 4} {
		p := assertCSA2TPEquiv(t, req, ws, inputs)
		if p.ShardedBlocks != 1 {
			t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
		}
		wantSpecs := []struct {
			name  string
			dim   int
			shape []int64
		}{
			{"wq_b", 0, []int64{int64(64 / ws), 6}},
			{"attn_sink", 0, []int64{int64(8 / ws)}},
			{"wo_a", 0, []int64{int64(16 / ws), 16}},
			{"wo_b", 1, []int64{6, int64(16 / ws)}},
		}
		for i, want := range wantSpecs {
			got := p.WeightShards[i]
			if !got.Sharded || got.Dim != want.dim || got.SplitHalves || !slices.Equal(got.RankShapes[0], want.shape) {
				t.Fatalf("ws=%d %s=%+v, want sharded dim=%d shape=%v", ws, want.name, got, want.dim, want.shape)
			}
		}
		ops := opNamesOf(p.RankRequests[0])
		arIdx := slices.Index(ops, TPAllReduceSumOp)
		if arIdx <= 0 || ops[arIdx-1] != "aten.mm.default" || slices.Contains(ops[arIdx+1:], TPAllReduceSumOp) {
			t.Fatalf("ws=%d want single %s immediately after wo_b mm; ops=%v", ws, TPAllReduceSumOp, ops)
		}
	}
}

func TestShardDefineFunctionTP_CSA2AttentionDecomposedBMMMatmul(t *testing.T) {
	req := parseATenGraph(t, buildCSA2DecomposedDSL(2, 3, 8, 8, 4, 4, 4, 6, 6))
	inputs := makeCSA2MaskInput(2, req)
	for _, ws := range []int{2, 4} {
		p := assertCSA2TPEquiv(t, req, ws, inputs)
		if p.ShardedBlocks != 1 {
			t.Fatalf("ws=%d ShardedBlocks=%d, want 1", ws, p.ShardedBlocks)
		}
		wantDims := []int{0, 0, 0, 1}
		wantShapes := [][]int64{{int64(64 / ws), 6}, {int64(8 / ws)}, {int64(16 / ws), 16}, {6, int64(16 / ws)}}
		for i := range wantDims {
			got := p.WeightShards[i]
			if !got.Sharded || got.Dim != wantDims[i] || !slices.Equal(got.RankShapes[0], wantShapes[i]) {
				t.Fatalf("ws=%d weight[%d]=%+v, want dim=%d shape=%v", ws, i, got, wantDims[i], wantShapes[i])
			}
		}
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
			p := assertCSA2TPEquiv(t, loopReq, ws, inputs)
			ops := p.RankRequests[0].GetOps()
			wl := ops[len(ops)-1].GetWhileLoop()
			if p.ShardedBlocks != 2 || !hasAR(ops) || !hasAR(wl.GetBody().GetOps()) {
				t.Fatalf("ws=%d unexpected while_loop plan: blocks=%d", ws, p.ShardedBlocks)
			}
			wantShapes := [][]int64{{int64(64 / ws), 6}, {int64(8 / ws)}, {int64(16 / ws), 16}, {6, int64(16 / ws)}}
			for i, want := range wantShapes {
				if !p.WeightShards[i].Sharded || !slices.Equal(p.WeightShards[i].RankShapes[0], want) {
					t.Fatalf("ws=%d weight[%d]=%+v, want %v", ws, i, p.WeightShards[i], want)
				}
				// Invariant slots in cond/body start after step + 3 dynamic inputs (index 4..7).
				if !slices.Equal(wl.GetCond().GetSlotMeta()[4+i].GetShape(), want) ||
					!slices.Equal(wl.GetBody().GetSlotMeta()[4+i].GetShape(), want) {
					t.Fatalf("ws=%d loop meta[%d] mismatch: cond=%v body=%v want=%v",
						ws, i, wl.GetCond().GetSlotMeta()[4+i].GetShape(), wl.GetBody().GetSlotMeta()[4+i].GetShape(), want)
				}
			}
		}
	})

	t.Run("composes_with_dense_mlp_and_moe", func(t *testing.T) {
		// Combine CSA2 attention + SwiGLU dense MLP + BF16 MoE indexed_matvec in one graph.
		req := parseATenGraph(t, `%qr: f32[2, 6]
			%rows: f32[1, 2, 4, 8]
			%inv_mask: f32[1, 2, 1, 4]
			%idx: i32[2, 2]
			bound %wq_b: f32[32, 6]
			bound %attn_sink: f32[4]
			bound %wo_a: f32[8, 16]
			bound %wo_b: f32[6, 8]
			bound %wg: f32[8, 6]
			bound %wu: f32[8, 6]
			bound %wd: f32[6, 8]
			bound %w_up: bf16[4, 8, 6]
			bound %w_dn: bf16[4, 6, 8]
			%wqb_t: f32[6, 32] = aten.t.default(%wq_b)
			%q2: f32[2, 32] = aten.mm.default(%qr, %wqb_t)
			%q: f32[1, 2, 4, 8] = aten.reshape.default(%q2, [1, 2, 4, 8])
			%sc_raw: f32[1, 2, 4, 4] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
			%sc: f32[1, 2, 4, 4] = aten.masked_fill.Scalar(%sc_raw, %inv_mask, -inf)
			%sink: f32[1, 1, 4, 1] = aten.view.default(%attn_sink, [1, 1, 4, 1])
			%amax: f32[1, 2, 4, 1] = aten.amax.default(%sc, [-1], true)
			%smax: f32[1, 2, 4, 1] = aten.maximum.default(%amax, %sink)
			%p: f32[1, 2, 4, 4] = aten.exp.default(%sc)
			%p_sum: f32[1, 2, 4, 1] = aten.sum.dim_IntList(%p, [-1], true)
			%s_diff: f32[1, 2, 4, 1] = aten.sub.Tensor(%sink, %smax)
			%s_exp: f32[1, 2, 4, 1] = aten.exp.default(%s_diff)
			%denom: f32[1, 2, 4, 1] = aten.add.Tensor(%p_sum, %s_exp)
			%pv: f32[1, 2, 4, 8] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
			%o: f32[1, 2, 4, 8] = aten.div.Tensor(%pv, %denom)
			%o_grp: f32[1, 2, 2, 16] = aten.reshape.default(%o, [1, 2, 2, -1])
			%woa_3d: f32[2, 4, 16] = aten.view.default(%wo_a, [2, 4, -1])
			%o_proj: f32[1, 2, 2, 4] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
			%o_2d: f32[2, 8] = aten.reshape.default(%o_proj, [2, 8])
			%wob_t: f32[8, 6] = aten.t.default(%wo_b)
			%attn_out: f32[2, 6] = aten.mm.default(%o_2d, %wob_t)
			%wgt: f32[6, 8] = aten.t.default(%wg)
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
			%out: bf16[2, 6] = aten.sum.dim_IntList(%moe_d, [1], false)
			return %out`)
		inputs := makeCSA2MaskInput(2, req)
		inputs[3] = testTensor{shape: []int64{2, 2}, data: []float64{0, 2, 1, 3}}
		p := assertCSA2TPEquiv(t, req, 2, inputs)
		if p.ShardedBlocks != 3 {
			t.Fatalf("ShardedBlocks=%d, want 3 (CSA2 + MLP + MoE)", p.ShardedBlocks)
		}
		wantDims := []int{0, 0, 0, 1, 0, 0, 1, 1, 2}
		for i, wantDim := range wantDims {
			if !p.WeightShards[i].Sharded || p.WeightShards[i].Dim != wantDim {
				t.Fatalf("weight[%d]=%+v, want sharded dim=%d", i, p.WeightShards[i], wantDim)
			}
		}
	})
}

func TestShardDefineFunctionTP_CSA2DivisibilityAndFailClosed(t *testing.T) {
	t.Run("rejects_non_divisible_heads_or_groups", func(t *testing.T) {
		cases := []struct {
			name string
			ws   int
			req  *pb.DefineFunctionRequest
		}{
			{
				name: "o_groups_not_divisible_by_ws",
				ws:   4,
				// num_heads=8 divisible by 4, o_groups*o_lora_rank=8 divisible by 4, but o_groups=2 is not.
				req: parseATenGraph(t, buildCSA2EinsumDSL(1, 2, 8, 8, 4, 4, 2, 4, 6, 6)),
			},
			{
				name: "o_groups_eq_1_not_divisible",
				ws:   2,
				// o_groups=1, o_lora_rank=4: o_groups*o_lora_rank=4 is divisible by 2, but o_groups=1 is not.
				req: parseATenGraph(t, buildCSA2EinsumDSL(1, 1, 4, 8, 4, 4, 1, 4, 6, 6)),
			},
			{
				name: "num_heads_not_divisible_by_ws",
				ws:   2,
				// Synthetic shape where o_groups=2 is divisible by 2, but num_heads=3 is not.
				req: parseATenGraph(t, `%qr: f32[1, 6]
					%rows: f32[1, 1, 4, 8]
					bound %wq_b: f32[24, 6]
					bound %attn_sink: f32[3]
					bound %wo_a: f32[8, 12]
					bound %wo_b: f32[6, 8]
					%wqb_t: f32[6, 24] = aten.t.default(%wq_b)
					%q2: f32[1, 24] = aten.mm.default(%qr, %wqb_t)
					%q: f32[1, 1, 3, 8] = aten.reshape.default(%q2, [1, 1, 3, 8])
					%sc: f32[1, 1, 3, 4] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
					%sink: f32[1, 1, 3, 1] = aten.view.default(%attn_sink, [1, 1, 3, 1])
					%amax: f32[1, 1, 3, 1] = aten.amax.default(%sc, [-1], true)
					%smax: f32[1, 1, 3, 1] = aten.maximum.default(%amax, %sink)
					%p: f32[1, 1, 3, 4] = aten.exp.default(%smax)
					%pv: f32[1, 1, 3, 8] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
					%o_grp: f32[1, 1, 2, 12] = aten.reshape.default(%pv, [1, 1, 2, -1])
					%woa_3d: f32[2, 4, 12] = aten.view.default(%wo_a, [2, 4, -1])
					%o_proj: f32[1, 1, 2, 4] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
					%o_2d: f32[1, 8] = aten.reshape.default(%o_proj, [1, 8])
					%wob_t: f32[8, 6] = aten.t.default(%wo_b)
					%out: f32[1, 6] = aten.mm.default(%o_2d, %wob_t)
					return %out`),
			},
			{
				name: "shared_attn_sink_outside_block",
				ws:   2,
				req: parseATenGraph(t, `%qr: f32[1, 6]
					%rows: f32[1, 1, 4, 8]
					bound %wq_b: f32[32, 6]
					bound %attn_sink: f32[4]
					bound %wo_a: f32[8, 16]
					bound %wo_b: f32[6, 8]
					%wqb_t: f32[6, 32] = aten.t.default(%wq_b)
					%q2: f32[1, 32] = aten.mm.default(%qr, %wqb_t)
					%q: f32[1, 1, 4, 8] = aten.reshape.default(%q2, [1, 1, 4, 8])
					%sc: f32[1, 1, 4, 4] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
					%sink: f32[1, 1, 4, 1] = aten.view.default(%attn_sink, [1, 1, 4, 1])
					%smax: f32[1, 1, 4, 1] = aten.maximum.default(%sc, %sink)
					%pv: f32[1, 1, 4, 8] = aten.einsum.default("bmht,bmtd->bmhd", [%smax, %rows])
					%o_grp: f32[1, 1, 2, 16] = aten.reshape.default(%pv, [1, 1, 2, -1])
					%woa_3d: f32[2, 4, 16] = aten.view.default(%wo_a, [2, 4, -1])
					%o_proj: f32[1, 1, 2, 4] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
					%o_2d: f32[1, 8] = aten.reshape.default(%o_proj, [1, 8])
					%wob_t: f32[8, 6] = aten.t.default(%wo_b)
					%out: f32[1, 6] = aten.mm.default(%o_2d, %wob_t)
					%sink_leak: f32[4] = aten.neg.default(%attn_sink)
					return %out, %sink_leak`),
			},
			{
				name: "escaping_sharded_intermediate",
				ws:   2,
				req: parseATenGraph(t, `%qr: f32[1, 6]
					%rows: f32[1, 1, 4, 8]
					bound %wq_b: f32[32, 6]
					bound %attn_sink: f32[4]
					bound %wo_a: f32[8, 16]
					bound %wo_b: f32[6, 8]
					%wqb_t: f32[6, 32] = aten.t.default(%wq_b)
					%q2: f32[1, 32] = aten.mm.default(%qr, %wqb_t)
					%q: f32[1, 1, 4, 8] = aten.reshape.default(%q2, [1, 1, 4, 8])
					%sc: f32[1, 1, 4, 4] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
					%sink: f32[1, 1, 4, 1] = aten.view.default(%attn_sink, [1, 1, 4, 1])
					%smax: f32[1, 1, 4, 1] = aten.maximum.default(%sc, %sink)
					%pv: f32[1, 1, 4, 8] = aten.einsum.default("bmht,bmtd->bmhd", [%smax, %rows])
					%o_grp: f32[1, 1, 2, 16] = aten.reshape.default(%pv, [1, 1, 2, -1])
					%woa_3d: f32[2, 4, 16] = aten.view.default(%wo_a, [2, 4, -1])
					%o_proj: f32[1, 1, 2, 4] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
					%o_2d: f32[1, 8] = aten.reshape.default(%o_proj, [1, 8])
					%wob_t: f32[8, 6] = aten.t.default(%wo_b)
					%out: f32[1, 6] = aten.mm.default(%o_2d, %wob_t)
					return %out, %q`),
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				orig := proto.CloneOf(tc.req)
				if _, err := ShardDefineFunctionTP(tc.req, tc.ws); err == nil {
					t.Fatalf("expected error for %s (ws=%d), got nil", tc.name, tc.ws)
				}
				if !proto.Equal(tc.req, orig) {
					t.Fatalf("request was mutated on error for %s", tc.name)
				}
			})
		}
	})

	t.Run("non_divisible_csa2_leaves_graph_valid_for_other_blocks", func(t *testing.T) {
		// CSA2 block has o_groups=2 (not divisible by ws=4), while the following MLP has inter=8 (divisible by 4).
		// CSA2 must stay replicated while the MLP shards cleanly without corrupting the graph.
		req := parseATenGraph(t, `%qr: f32[2, 6]
			%rows: f32[1, 2, 4, 8]
			bound %wq_b: f32[32, 6]
			bound %attn_sink: f32[4]
			bound %wo_a: f32[8, 16]
			bound %wo_b: f32[6, 8]
			bound %wu: f32[8, 6]
			bound %wd: f32[6, 8]
			%wqb_t: f32[6, 32] = aten.t.default(%wq_b)
			%q2: f32[2, 32] = aten.mm.default(%qr, %wqb_t)
			%q: f32[1, 2, 4, 8] = aten.reshape.default(%q2, [1, 2, 4, 8])
			%sc: f32[1, 2, 4, 4] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
			%sink: f32[1, 1, 4, 1] = aten.view.default(%attn_sink, [1, 1, 4, 1])
			%amax: f32[1, 2, 4, 1] = aten.amax.default(%sc, [-1], true)
			%smax: f32[1, 2, 4, 1] = aten.maximum.default(%amax, %sink)
			%p: f32[1, 2, 4, 4] = aten.exp.default(%sc)
			%pv: f32[1, 2, 4, 8] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
			%o_grp: f32[1, 2, 2, 16] = aten.reshape.default(%pv, [1, 2, 2, -1])
			%woa_3d: f32[2, 4, 16] = aten.view.default(%wo_a, [2, 4, -1])
			%o_proj: f32[1, 2, 2, 4] = aten.einsum.default("bsgd,grd->bsgr", [%o_grp, %woa_3d])
			%o_2d: f32[2, 8] = aten.reshape.default(%o_proj, [2, 8])
			%wob_t: f32[8, 6] = aten.t.default(%wo_b)
			%attn_out: f32[2, 6] = aten.mm.default(%o_2d, %wob_t)
			%wut: f32[6, 8] = aten.t.default(%wu)
			%up: f32[2, 8] = aten.mm.default(%attn_out, %wut)
			%act: f32[2, 8] = aten.silu.default(%up)
			%wdt: f32[8, 6] = aten.t.default(%wd)
			%out: f32[2, 6] = aten.mm.default(%act, %wdt)
			return %out`)
		p := assertCSA2TPEquiv(t, req, 4, makeGraphInputs(req))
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
