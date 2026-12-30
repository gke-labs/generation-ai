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
	bf16MatvecRuleName  = "bf16_matvec"
	bf16MatvecCatalogOp = "vxpu::bf16_matvec"
	bf16MatvecWorkerOp  = "vxpu.bf16_matvec.default"
	// bf16MatvecMaxRows matches _MATVEC_MAX_ROWS in kernels/bf16_matvec/gpu_triton.py.
	bf16MatvecMaxRows = 4
	// bf16MatvecMinK avoids dispatching tiny reductions where 1-warp 1D matvec under-utilizes memory loads.
	bf16MatvecMinK = 64
	// bf16MatvecMaxN excludes huge vocabulary lm_head projections where 1-warp-per-row launches too many CTAs.
	bf16MatvecMaxN = 16384
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:         bf16MatvecRuleName,
		priority:     20,
		catalogOp:    bf16MatvecCatalogOp,
		opNames:      []string{"aten.bmm.default", "aten.mm.default", "aten.addmm.default", "aten.linear.default"},
		pureOps:      []string{bf16MatvecWorkerOp},
		matchBounded: matchBF16Matvec,
	})
}

func isBF16MatvecDtype(dtype string) bool {
	return dtype == "bfloat16" || dtype == "float16"
}

func matchBF16Matvec(g *ssaGraph, node *ssaNode, maxRows int64, hasMaxRows bool) *ssaRewrite {
	limit := int64(bf16MatvecMaxRows)
	if hasMaxRows && maxRows < limit {
		limit = maxRows
	}
	if limit <= 0 {
		return nil
	}
	if node.op.GetOp() == "aten.bmm.default" {
		return matchBF16MatvecBMM(g, node, limit)
	}
	return matchBF16MatvecLinear(g, node, limit)
}

func matchBF16MatvecBMM(g *ssaGraph, node *ssaNode, maxRows int64) *ssaRewrite {
	xSlot, rhsSlot, ok := matchBinaryOp(node.op, "aten.bmm.default")
	outSlot := node.outputs[0]
	xm, rm, om := g.meta(xSlot), g.meta(rhsSlot), g.meta(outSlot)
	if !ok || !validSlotMeta(xm, 3) || !validSlotMeta(rm, 3) || !validSlotMeta(om, 3) {
		return nil
	}
	xd := xm.GetDtype()
	if !isBF16MatvecDtype(xd) || rm.GetDtype() != xd || om.GetDtype() != xd {
		return nil
	}
	xs, rs := xm.GetShape(), rm.GetShape()
	b, m, k, n := xs[0], xs[1], xs[2], rs[2]
	if b <= 0 || m < 1 || m > maxRows || k < bf16MatvecMinK || n <= 0 || n > bf16MatvecMaxN ||
		rs[0] != b || rs[1] != k || !metaMatches(om, []int64{b, m, n}, xd) {
		return nil
	}
	if wSlot, tNodes, okT := peelTransposedBoundWeight(g, rhsSlot, node, []int64{b, n, k}, xd); okT {
		return emitBF16MatvecRewrite(g, node, append([]*ssaNode{node}, tNodes...), xSlot, wSlot, 0, false)
	}
	if !derivesFromBoundWeights(g, rhsSlot) {
		return nil
	}
	wSlot, copyNodes := g.stripTransparent(rhsSlot, node, peelCopies)
	matched := append([]*ssaNode{node}, copyNodes...)
	if hasInternalInput(g, matched, xSlot, wSlot) {
		return nil
	}
	prov := firstProvenance(matched...)
	rw := g.newRewrite(node, matched...)
	// Emit a pure transpose so while_loop_licm and worker constant folding can
	// materialize the [B, N, K] weight outside the loop or per-step graph.
	wT := rw.emit(&pb.FunctionOp{
		Op:           "aten.transpose.int",
		Args:         []*pb.OpArg{opSlotArg(wSlot), intOpArg(1), intOpArg(2)},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: []int64{b, n, k}, Dtype: xd})[0]
	out := rw.emit(&pb.FunctionOp{
		Op:           bf16MatvecWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(xSlot), opSlotArg(wT), {Kind: &pb.OpArg_NoneVal{NoneVal: true}}},
		ProvenanceId: prov,
	}, om)[0]
	rw.replaceSlot(outSlot, out)
	return rw
}

func matchBF16MatvecLinear(g *ssaGraph, node *ssaNode, maxRows int64) *ssaRewrite {
	xSlot, wSlot, biasSlot, hasBias, needT, ok := parseLinearAnchor(node.op)
	outSlot := node.outputs[0]
	xm, wm, om := g.meta(xSlot), g.meta(wSlot), g.meta(outSlot)
	if !ok || !validSlotMetaMin(xm, 1) || (needT && len(xm.GetShape()) != 2) || !validSlotMeta(wm, 2) || om == nil {
		return nil
	}
	xd := xm.GetDtype()
	if !isBF16MatvecDtype(xd) || wm.GetDtype() != xd || om.GetDtype() != xd {
		return nil
	}
	xs, ws := xm.GetShape(), wm.GetShape()
	k := xs[len(xs)-1]
	rows, okR := shapeProduct(xs[:len(xs)-1])
	n, wk := ws[0], ws[1]
	if needT {
		wk, n = ws[0], ws[1]
	}
	if !okR || rows < 1 || rows > maxRows || k < bf16MatvecMinK || wk != k || n <= 0 || n > bf16MatvecMaxN ||
		!metaMatches(om, append(slices.Clone(xs[:len(xs)-1]), n), xd) {
		return nil
	}
	if hasBias && !metaMatches(g.meta(biasSlot), []int64{n}, xd) {
		return nil
	}
	matched := []*ssaNode{node}
	if needT {
		rawW, tNodes, okT := peelTransposedBoundWeight(g, wSlot, node, []int64{n, k}, xd)
		if !okT {
			return nil
		}
		wSlot, matched = rawW, append(matched, tNodes...)
	} else if !derivesFromBoundWeights(g, wSlot) {
		return nil
	}
	return emitBF16MatvecRewrite(g, node, matched, xSlot, wSlot, biasSlot, hasBias)
}

func peelTransposedBoundWeight(g *ssaGraph, wSlot uint32, at *ssaNode, wantShape []int64, dtype string) (uint32, []*ssaNode, bool) {
	cur, matched := g.stripTransparent(wSlot, at, peelCopies)
	trans := g.producer(cur)
	if !g.noBarrierBetween(trans, at) || trans.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	switch trans.op.GetOp() {
	case "aten.t.default", "aten.transpose.int", "aten.permute.default":
	default:
		return 0, nil, false
	}
	src, ok := opSlot(trans.op, 0, "self")
	if !ok || !metaMatches(g.meta(src), wantShape, dtype) {
		return 0, nil, false
	}
	if _, ok := (&fp8TransposeMatch{In: cur, Trans: trans, Src: src}).check(g, at); !ok {
		return 0, nil, false
	}
	if !derivesFromBoundWeights(g, src) {
		return 0, nil, false
	}
	return src, append(matched, trans), true
}

func emitBF16MatvecRewrite(g *ssaGraph, node *ssaNode, matched []*ssaNode, xSlot, wSlot, biasSlot uint32, hasBias bool) *ssaRewrite {
	if hasInternalInput(g, matched, xSlot, wSlot) || (hasBias && hasInternalInput(g, matched, biasSlot)) {
		return nil
	}
	biasArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	if hasBias {
		biasArg = opSlotArg(biasSlot)
	}
	outSlot := node.outputs[0]
	rw := g.newRewrite(node, matched...)
	out := rw.emit(&pb.FunctionOp{
		Op:           bf16MatvecWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(xSlot), opSlotArg(wSlot), biasArg},
		ProvenanceId: firstProvenance(matched...),
	}, g.meta(outSlot))[0]
	rw.replaceSlot(outSlot, out)
	return rw
}
