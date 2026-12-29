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
	"math"
	"slices"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const horizontalFP8RuleName = "horizontal_fp8_block_linear"

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: horizontalFP8RuleName, priority: 10, catalogOp: fp8BlockLinearCatalogOp,
		opNames: []string{fp8BlockLinearWorkerOp}, match: matchHorizontalFP8,
	})
}

type horizontalFP8Member struct {
	// node is the pure vxpu.fp8_block_linear.default SSA node in the fused group.
	node *ssaNode
	// baseSlot is the peeled activation source slot shared across the group.
	baseSlot uint32
	// xSlot is the earliest-defined activation slot matching xShape.
	xSlot uint32
	// wSlot is the [N, K] float8_e4m3fn weight slot read by node.
	wSlot uint32
	// scaleSlot is the [N/blockN, ceil(K/blockK)] float32 scale slot read by node.
	scaleSlot uint32
	// xShape is the activation tensor shape [..., K].
	xShape []int64
	// rows is the product of all leading activation dimensions before K.
	rows int64
	// n is the output channel width of this projection.
	n int64
	// k is the inner reduction dimension.
	k int64
	// blockN is the output-channel quantization block size.
	blockN int64
	// blockK is the reduction-dimension quantization block size.
	blockK int64
	// dtype is the activation and output floating-point dtype.
	dtype string
}

// matchHorizontalFP8 fuses sibling vxpu.fp8_block_linear.default projections
// sharing an activation input, block sizes, dtype, and absent bias into one
// wider projection followed by aten.split_with_sizes.default.
func matchHorizontalFP8(g *ssaGraph, seed *ssaNode) *ssaRewrite {
	if len(g.boundInputs) == 0 {
		return nil
	}
	first, ok := parseHorizontalFP8(g, seed)
	if !ok || !boundFP8Valid(g, first) || (first.rows == 1 && !sharedSplitOutputSafe(g, first.node.outputs[0])) {
		return nil
	}
	group, xSlot, sumN := []horizontalFP8Member{first}, first.xSlot, first.n
	var anchor *ssaNode
	for _, u := range findSiblingMMs(g, first.baseSlot, seed) {
		cand, ok := parseHorizontalFP8(g, u)
		if !ok || cand.baseSlot != first.baseSlot || cand.dtype != first.dtype ||
			cand.blockN != first.blockN || cand.blockK != first.blockK ||
			!slices.Equal(cand.xShape, first.xShape) || cand.n > math.MaxInt64-sumN ||
			!boundFP8Valid(g, cand) || (cand.rows == 1 && !sharedSplitOutputSafe(g, cand.node.outputs[0])) {
			continue
		}
		nextX := xSlot
		if g.slots[cand.xSlot].producer < g.slots[xSlot].producer {
			nextX = cand.xSlot
		}
		nextGroup := append(slices.Clip(group), cand)
		if nextAnchor, ok := pickHorizontalFP8Anchor(g, nextX, nextGroup); ok {
			group, xSlot, sumN, anchor = nextGroup, nextX, sumN+cand.n, nextAnchor
		}
	}
	if len(group) < 2 || anchor == nil {
		return nil
	}
	return emitHorizontalFP8(g, anchor, xSlot, sumN, group)
}

func boundFP8Valid(g *ssaGraph, mem horizontalFP8Member) bool {
	return derivesFromBoundWeights(g, mem.wSlot) && derivesFromBoundWeights(g, mem.scaleSlot)
}

func parseHorizontalFP8(g *ssaGraph, node *ssaNode) (horizontalFP8Member, bool) {
	if !node.pure || node.op.GetUnpackOutputs() != 0 || len(node.outputs) != 1 {
		return horizontalFP8Member{}, false
	}
	b, ok := bindOp(node.op, fp8BlockLinearWorkerOp, 0, "x", "weight", "weight_scale_inv", "bias", "block_n", "block_k")
	if !ok || (b[3] != nil && !isNoneArg(b[3])) {
		return horizontalFP8Member{}, false
	}
	x, okX := argSlot(b[0])
	w, okW := argSlot(b[1])
	s, okS := argSlot(b[2])
	blockN, okBN := int64(128), true
	if b[4] != nil && !isNoneArg(b[4]) {
		blockN, okBN = argInt(b[4])
	}
	blockK, okBK := int64(128), true
	if b[5] != nil && !isNoneArg(b[5]) {
		blockK, okBK = argInt(b[5])
	}
	xm, wm, sm, om := g.meta(x), g.meta(w), g.meta(s), g.meta(node.outputs[0])
	if !okX || !okW || !okS || !okBN || !okBK ||
		!validSlotMetaMin(xm, 1) || !validMeta(wm, 2) || !validMeta(sm, 2) || !validSlotMetaMin(om, 1) {
		return horizontalFP8Member{}, false
	}
	xs, ws, ss, os := xm.GetShape(), wm.GetShape(), sm.GetShape(), om.GetShape()
	dtype, rank, nDim, kDim := xm.GetDtype(), len(xs), ws[0], ws[1]
	rows, okR := shapeNumel(xs[:rank-1])
	if !okR || rows <= 0 || !fusedAddRMSNormDtypes[dtype] || om.GetDtype() != dtype ||
		wm.GetDtype() != fp8WeightDtype || sm.GetDtype() != fp8ScaleDtype ||
		nDim <= 0 || kDim <= 0 || blockN <= 0 || blockK <= 0 || nDim%blockN != 0 ||
		xs[rank-1] != kDim || ss[0] != nDim/blockN || ss[1] != (kDim-1)/blockK+1 ||
		len(os) != rank || !slices.Equal(os[:rank-1], xs[:rank-1]) || os[rank-1] != nDim ||
		w == x || s == x || w == s {
		return horizontalFP8Member{}, false
	}
	baseSlot, xSlot := peelActivationShape(g, x, node, xs, dtype)
	return horizontalFP8Member{
		node: node, baseSlot: baseSlot, xSlot: xSlot, wSlot: w, scaleSlot: s,
		xShape: xs, rows: rows, n: nDim, k: kDim, blockN: blockN, blockK: blockK, dtype: dtype,
	}, true
}

func peelActivationShape(g *ssaGraph, x uint32, at *ssaNode, want []int64, dtype string) (uint32, uint32) {
	cur, best := x, x
	for {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) {
			return cur, best
		}
		src, ok := firstSlotArg(p.op)
		if !ok || !isActivationPeelStep(g, p, src, cur) {
			return cur, best
		}
		cur = src
		if metaMatches(g.meta(cur), want, dtype) && g.slots[cur].producer < g.slots[best].producer {
			best = cur
		}
	}
}

func pickHorizontalFP8Anchor(g *ssaGraph, xSlot uint32, group []horizontalFP8Member) (*ssaNode, bool) {
	minAnchor, maxAnchor := g.slots[xSlot].producer+1, group[len(group)-1].node.idx
	for _, mem := range group {
		minAnchor = max(minAnchor, g.slots[mem.wSlot].producer+1, g.slots[mem.scaleSlot].producer+1)
		for _, u := range g.uses(mem.node.outputs[0]) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(group[0].node.idx, minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], group[0].node) {
		return nil, false
	}
	return &g.nodes[idx], true
}

func emitHorizontalFP8(g *ssaGraph, anchor *ssaNode, xSlot uint32, sumN int64, group []horizontalFP8Member) *ssaRewrite {
	first := group[0]
	nodes := make([]*ssaNode, len(group))
	wCatArgs, sCatArgs := make([]*pb.OpArg, len(group)), make([]*pb.OpArg, len(group))
	splitSizes, outMetas := make([]*pb.OpArg, len(group)), make([]*pb.SlotMeta, len(group))
	for i, mem := range group {
		nodes[i], wCatArgs[i], sCatArgs[i] = mem.node, opSlotArg(mem.wSlot), opSlotArg(mem.scaleSlot)
		splitSizes[i], outMetas[i] = intOpArg(mem.n), g.meta(mem.node.outputs[0])
	}
	prov, rw := firstProvenance(nodes...), g.newRewrite(anchor, nodes...)
	seq := func(items []*pb.OpArg) *pb.OpArg {
		return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
	}
	wCat := rw.emit(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seq(wCatArgs), intOpArg(0)}, ProvenanceId: prov},
		&pb.SlotMeta{Shape: []int64{sumN, first.k}, Dtype: fp8WeightDtype})[0]
	sCat := rw.emit(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seq(sCatArgs), intOpArg(0)}, ProvenanceId: prov},
		&pb.SlotMeta{Shape: []int64{sumN / first.blockN, (first.k-1)/first.blockK + 1}, Dtype: fp8ScaleDtype})[0]
	rank := len(first.xShape)
	yShape := append(slices.Clone(first.xShape[:rank-1]), sumN)
	yFused := rw.emit(&pb.FunctionOp{
		Op: fp8BlockLinearWorkerOp, ProvenanceId: prov,
		Args: []*pb.OpArg{opSlotArg(xSlot), opSlotArg(wCat), opSlotArg(sCat), {Kind: &pb.OpArg_NoneVal{NoneVal: true}}, intOpArg(first.blockN), intOpArg(first.blockK)},
	}, &pb.SlotMeta{Shape: yShape, Dtype: first.dtype})[0]
	splits := rw.emit(&pb.FunctionOp{
		Op: "aten.split_with_sizes.default", UnpackOutputs: uint32(len(group)), ProvenanceId: prov,
		Args: []*pb.OpArg{opSlotArg(yFused), seq(splitSizes), intOpArg(int64(rank - 1))},
	}, outMetas...)
	for i, mem := range group {
		out := splits[i]
		if first.rows > 1 {
			out = rw.emit(&pb.FunctionOp{Op: "aten.contiguous.default", Args: []*pb.OpArg{opSlotArg(out)}, ProvenanceId: prov}, outMetas[i])[0]
		}
		rw.replaceSlot(mem.node.outputs[0], out)
	}
	return rw
}
