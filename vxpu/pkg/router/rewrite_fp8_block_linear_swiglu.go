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
	"slices"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	fp8BlockLinearSwiGLURuleName  = "fp8_block_linear_swiglu"
	fp8BlockLinearSwiGLUCatalogOp = "vxpu::fp8_block_linear_swiglu"
	fp8BlockLinearSwiGLUWorkerOp  = "vxpu.fp8_block_linear_swiglu.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: fp8BlockLinearSwiGLURuleName,
		// Run after fp8_block_linear (priority 0) and horizontal_fp8_block_linear
		// (priority 10) so both pre-merged gate_up_proj and horizontally fused
		// w1+w3 MLPs compose and replay cleanly via OptimizationRecipe.
		priority:  11,
		catalogOp: fp8BlockLinearSwiGLUCatalogOp,
		opNames:   []string{fp8BlockLinearWorkerOp},
		pureOps:   []string{fp8BlockLinearSwiGLUWorkerOp},
		match:     matchFP8BlockLinearSwiGLU,
	})
}

func matchFP8BlockLinearSwiGLU(g *ssaGraph, lin *ssaNode) *ssaRewrite {
	xSlot, wSlot, sSlot, blockN, blockK, wantShape, n2, dtype, ok := parseFP8BlockLinearSwiGLURoot(g, lin)
	if !ok {
		return nil
	}
	m := &swigluTailMatcher{g: g, root: lin, baseDtype: dtype, matched: []*ssaNode{lin}}
	outSlot, swigluLimit, ok := m.matchTail(lin.outputs[0], wantShape, n2)
	if !ok {
		return nil
	}

	prov := firstProvenance(m.matched...)
	rw := g.newRewrite(lin, m.matched...)
	fused := rw.emit(&pb.FunctionOp{
		Op: fp8BlockLinearSwiGLUWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(xSlot),
			opSlotArg(wSlot),
			opSlotArg(sSlot),
			{Kind: &pb.OpArg_NoneVal{NoneVal: true}},
			intOpArg(blockN),
			intOpArg(blockK),
			{Kind: &pb.OpArg_FloatVal{FloatVal: swigluLimit}},
		},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: wantShape, Dtype: dtype})[0]
	if outShape := g.meta(outSlot).GetShape(); !slices.Equal(outShape, wantShape) {
		fused = rw.emit(&pb.FunctionOp{
			Op:           "aten.reshape.default",
			Args:         []*pb.OpArg{opSlotArg(fused), intSeqOpArg(outShape)},
			ProvenanceId: prov,
		}, &pb.SlotMeta{Shape: slices.Clone(outShape), Dtype: dtype})[0]
	}
	rw.replaceSlot(outSlot, fused)
	return rw
}

func parseFP8BlockLinearSwiGLURoot(
	g *ssaGraph, lin *ssaNode,
) (xSlot, wSlot, sSlot uint32, blockN, blockK int64, wantShape []int64, n2 int64, dtype string, ok bool) {
	if !lin.pure || lin.op.GetUnpackOutputs() != 0 || len(lin.outputs) != 1 {
		return 0, 0, 0, 0, 0, nil, 0, "", false
	}
	b, okB := bindOp(lin.op, fp8BlockLinearWorkerOp, 0, "x", "weight", "weight_scale_inv", "bias", "block_n", "block_k")
	if !okB || (b[3] != nil && !isNoneArg(b[3])) {
		return 0, 0, 0, 0, 0, nil, 0, "", false
	}
	xSlot, okX := argSlot(b[0])
	wSlot, okW := argSlot(b[1])
	sSlot, okS := argSlot(b[2])
	blockN, okBN := int64(128), true
	if b[4] != nil && !isNoneArg(b[4]) {
		blockN, okBN = argInt(b[4])
	}
	blockK, okBK := int64(128), true
	if b[5] != nil && !isNoneArg(b[5]) {
		blockK, okBK = argInt(b[5])
	}
	xm, wm, sm, om := g.meta(xSlot), g.meta(wSlot), g.meta(sSlot), g.meta(lin.outputs[0])
	if !okX || !okW || !okS || !okBN || !okBK ||
		!validSlotMetaMin(xm, 1) || !validMeta(wm, 2) || !validMeta(sm, 2) || !validSlotMetaMin(om, 1) {
		return 0, 0, 0, 0, 0, nil, 0, "", false
	}
	xs, ws, ss, os := xm.GetShape(), wm.GetShape(), sm.GetShape(), om.GetShape()
	dtype, rank, n2, kDim := xm.GetDtype(), len(xs), ws[0], ws[1]
	if !fusedAddRMSNormDtypes[dtype] || om.GetDtype() != dtype ||
		wm.GetDtype() != fp8WeightDtype || sm.GetDtype() != fp8ScaleDtype ||
		n2 <= 0 || n2%2 != 0 || kDim <= 0 || blockN <= 0 || blockK <= 0 ||
		xs[rank-1] != kDim || ss[0] != (n2-1)/blockN+1 || ss[1] != (kDim-1)/blockK+1 ||
		len(os) != rank || !slices.Equal(os[:rank-1], xs[:rank-1]) || os[rank-1] != n2 {
		return 0, 0, 0, 0, 0, nil, 0, "", false
	}
	wantShape = append(slices.Clone(xs[:rank-1]), n2/2)
	return xSlot, wSlot, sSlot, blockN, blockK, wantShape, n2, dtype, true
}
