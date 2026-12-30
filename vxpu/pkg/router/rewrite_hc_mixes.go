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
	hcMixesRuleName  = "hc_mixes"
	hcMixesCatalogOp = "vxpu::hc_mixes"
	hcMixesWorkerOp  = "vxpu.hc_mixes.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: hcMixesRuleName,
		// Run before hc_sinkhorn (priority 0) so hc_mixes fuses the full
		// _hc_mixes subgraph before hc_sinkhorn splits off the Sinkhorn tail.
		priority:  -1,
		catalogOp: hcMixesCatalogOp,
		opNames:   []string{"aten._softmax.default", "aten.softmax.int"},
		pureOps:   []string{hcMixesWorkerOp},
		match:     matchHCMixes,
	})
}

func matchHCMixes(g *ssaGraph, sm *ssaNode) *ssaRewrite {
	combShape, hc, combAff, headNodes, ok := matchHCCombHeadWith(g, sm, hcFusedMaxMult, false)
	if !ok {
		return nil
	}
	combNode, iters, hcEps, chainNodes, ok := matchSinkhornChain(g, sm, combShape)
	if !ok {
		return nil
	}
	lead := combShape[:len(combShape)-2]
	hcShape, mixShape := append(slices.Clone(lead), hc), append(slices.Clone(lead), (2+hc)*hc)
	if !metaMatches(g.meta(combAff.mixesSlot), mixShape, "float32") {
		return nil
	}
	preNode, preMatched, ok := findHCBranch(g, combAff, sm, mixShape, hcShape, 0, hc, 0, hcEps, false)
	if !ok {
		return nil
	}
	postNode, postMatched, ok := findHCBranch(g, combAff, sm, mixShape, hcShape, hc, 2*hc, 1, hcEps, true)
	if !ok {
		return nil
	}
	sinkhornNodes := slices.Concat(headNodes, combAff.matched, chainNodes, preMatched, postMatched)
	if !slotUsedOnlyBy(g, combAff.mixesSlot, sinkhornNodes) {
		return nil
	}
	xSlot, hcFnSlot, normEps, prodNodes, internalProd, ok := matchHCMixesProducer(g, combAff.mixesSlot, sm, lead, hc, mixShape)
	if !ok {
		return nil
	}
	allMatched := slices.Concat(sinkhornNodes, prodNodes)
	preOut, postOut, combOut := preNode.outputs[0], postNode.outputs[0], combNode.outputs[0]
	if hasInternalInput(g, allMatched, xSlot, hcFnSlot, combAff.scaleSlot, combAff.baseSlot) ||
		hasExternalInternalUse(g, slices.Concat(sinkhornNodes, internalProd), allMatched, preOut, postOut, combOut) {
		return nil
	}
	anchor := pickHCOutputsAnchor(g, sm, []uint32{xSlot, hcFnSlot, combAff.scaleSlot, combAff.baseSlot}, preNode, postNode, combNode)
	if anchor == nil {
		return nil
	}

	rw := g.newRewrite(anchor, allMatched...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            hcMixesWorkerOp,
		UnpackOutputs: 3,
		Args: []*pb.OpArg{
			opSlotArg(xSlot), opSlotArg(hcFnSlot), opSlotArg(combAff.scaleSlot), opSlotArg(combAff.baseSlot),
			intOpArg(iters), {Kind: &pb.OpArg_FloatVal{FloatVal: normEps}}, {Kind: &pb.OpArg_FloatVal{FloatVal: hcEps}},
		},
		ProvenanceId: firstProvenance(combNode, sm, preNode, postNode),
	}, g.meta(preOut), g.meta(postOut), g.meta(combOut))
	rw.replaceSlot(preOut, outs[0])
	rw.replaceSlot(postOut, outs[1])
	rw.replaceSlot(combOut, outs[2])
	return rw
}

func matchHCMixesProducer(g *ssaGraph, mixesSlot uint32, sm *ssaNode, lead []int64, hc int64, mixShape []int64) (uint32, uint32, float64, []*ssaNode, []*ssaNode, bool) {
	mixMul := g.producer(mixesSlot)
	if !g.noBarrierBetween(mixMul, sm) || mixMul.op.GetUnpackOutputs() != 0 {
		return 0, 0, 0, nil, nil, false
	}
	m0, m1, ok := matchBinaryOp(mixMul.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, 0, nil, nil, false
	}
	varShape := append(slices.Clone(lead), 1)
	mixWidth := (2 + hc) * hc
	for _, pair := range [2][2]uint32{{m0, m1}, {m1, m0}} {
		rsqrtSlot, rsqrtPre, okR := peelPrivateBroadcast(g, pair[1], sm, mixShape, varShape)
		if !okR {
			continue
		}
		rsqrtNode := g.producer(rsqrtSlot)
		if !g.noBarrierBetween(rsqrtNode, sm) || rsqrtNode.op.GetUnpackOutputs() != 0 {
			continue
		}
		rArgs, okRS := bindOp(rsqrtNode.op, "aten.rsqrt.default", 0, "self")
		if !okRS {
			continue
		}
		varEpsSlot, okVE := argSlot(rArgs[0])
		if !okVE {
			continue
		}
		xfFromSq, sqNode, xfShape, normEps, varNodes, okV := matchHCRMSNormVariance(g, varEpsSlot, sm, varShape)
		if !okV || len(xfShape) != len(lead)+1 || !slices.Equal(xfShape[:len(lead)], lead) {
			continue
		}
		hcDim := xfShape[len(lead)]
		if hcDim <= 0 || hcDim%hc != 0 {
			continue
		}
		xfFromLin, linConsumer, hcFnSlot, linInternal, wNodes, okL := matchHCLinear(g, pair[0], sm, lead, xfShape, mixShape, hcDim, mixWidth)
		if !okL {
			continue
		}
		xfSlot, xfAlNodes, okSh := resolveSharedHSlot(g, xfFromSq, sqNode, xfFromLin, linConsumer, sm, xfShape)
		if !okSh {
			continue
		}
		xShape := append(slices.Clone(lead), hc, hcDim/hc)
		xSlot, xFlatNodes, xPostPeel, okX := matchHCMixesInputX(g, xfSlot, sm, xShape)
		if !okX {
			continue
		}
		internal := slices.Concat([]*ssaNode{mixMul, rsqrtNode}, rsqrtPre, varNodes, linInternal, xfAlNodes, xFlatNodes)
		return xSlot, hcFnSlot, normEps, slices.Concat(internal, wNodes, xPostPeel), internal, true
	}
	return 0, 0, 0, nil, nil, false
}

func matchHCLinear(g *ssaGraph, linCand uint32, sm *ssaNode, lead, xfShape, mixShape []int64, hcDim, mixWidth int64) (uint32, *ssaNode, uint32, []*ssaNode, []*ssaNode, bool) {
	linNode, linAl, ok := resolvePrivateOp(g, linCand, sm, mixShape, "float32")
	if !ok || linNode.op.GetUnpackOutputs() != 0 {
		return 0, nil, 0, nil, nil, false
	}
	switch linNode.op.GetOp() {
	case "aten.linear.default":
		a, okL := bindOp(linNode.op, "aten.linear.default", 0, "input", "weight", "bias")
		if !okL || !isNoneArg(a[2]) {
			return 0, nil, 0, nil, nil, false
		}
		inSlot, okIn := argSlot(a[0])
		wRaw, okW := argSlot(a[1])
		if !okIn || !okW || !metaMatches(g.meta(inSlot), xfShape, "float32") || !metaMatches(g.meta(wRaw), []int64{mixWidth, hcDim}, "float32") {
			return 0, nil, 0, nil, nil, false
		}
		hcFnSlot, wNodes := peelHCWidening(g, wRaw, sm)
		if !validHCFPMeta(g.meta(hcFnSlot), []int64{mixWidth, hcDim}) {
			return 0, nil, 0, nil, nil, false
		}
		return inSlot, linNode, hcFnSlot, append(linAl, linNode), wNodes, true
	case "aten.matmul.default", "aten.mm.default":
		if linNode.op.GetOp() == "aten.mm.default" && len(lead) != 1 {
			return 0, nil, 0, nil, nil, false
		}
		inSlot, wRaw, okM := matchBinaryOp(linNode.op, linNode.op.GetOp())
		if !okM || !metaMatches(g.meta(inSlot), xfShape, "float32") || !metaMatches(g.meta(wRaw), []int64{hcDim, mixWidth}, "float32") {
			return 0, nil, 0, nil, nil, false
		}
		hcFnSlot, wNodes, okW := peelHCWeightTranspose(g, wRaw, sm, mixWidth, hcDim)
		return inSlot, linNode, hcFnSlot, append(linAl, linNode), wNodes, okW
	default:
		return matchHCWrappedMM(g, linNode, linAl, sm, lead, xfShape, hcDim, mixWidth)
	}
}

func matchHCWrappedMM(g *ssaGraph, linNode *ssaNode, linAl []*ssaNode, sm *ssaNode, lead, xfShape []int64, hcDim, mixWidth int64) (uint32, *ssaNode, uint32, []*ssaNode, []*ssaNode, bool) {
	rows, okRows := shapeNumel(lead)
	if !okRows || rows <= 0 {
		return 0, nil, 0, nil, nil, false
	}
	mmOutSlot, okOut := matchReshapeStep(g, linNode, linNode.outputs[0])
	if !okOut && len(lead) == 0 {
		mmOutSlot, okOut = parseSqueezeDim0(linNode.op)
	}
	mmOutShape, xf2dShape := []int64{rows, mixWidth}, []int64{rows, hcDim}
	if !okOut || !metaMatches(g.meta(mmOutSlot), mmOutShape, "float32") {
		return 0, nil, 0, nil, nil, false
	}
	mmNode, mmAl, okMM := resolvePrivateOp(g, mmOutSlot, sm, mmOutShape, "float32")
	if !okMM {
		return 0, nil, 0, nil, nil, false
	}
	in2dSlot, wRaw, okM := matchBinaryOp(mmNode.op, "aten.mm.default")
	if !okM || !metaMatches(g.meta(in2dSlot), xf2dShape, "float32") || !metaMatches(g.meta(wRaw), []int64{hcDim, mixWidth}, "float32") {
		return 0, nil, 0, nil, nil, false
	}
	hcFnSlot, wNodes, okW := peelHCWeightTranspose(g, wRaw, sm, mixWidth, hcDim)
	if !okW {
		return 0, nil, 0, nil, nil, false
	}
	if len(lead) == 1 {
		return in2dSlot, mmNode, hcFnSlot, slices.Concat(linAl, []*ssaNode{linNode, mmNode}, mmAl), wNodes, true
	}
	flat2dNode, flat2dAl, okF := resolvePrivateOp(g, in2dSlot, sm, xf2dShape, "float32")
	if !okF || flat2dNode.op.GetUnpackOutputs() != 0 {
		return 0, nil, 0, nil, nil, false
	}
	var inSlot uint32
	var okIn bool
	if len(lead) == 0 {
		inSlot, okIn = matchReshapeStep(g, flat2dNode, flat2dNode.outputs[0])
		if !okIn {
			inSlot, okIn = parseHCUnsqueezeOp(flat2dNode.op, 2, 0)
		}
	} else {
		inSlot, okIn = matchReshapeOrFlatten(g, flat2dNode, flat2dNode.outputs[0], len(xfShape), 0, len(xfShape)-2)
	}
	if !okIn || !metaMatches(g.meta(inSlot), xfShape, "float32") {
		return 0, nil, 0, nil, nil, false
	}
	return inSlot, flat2dNode, hcFnSlot, slices.Concat(linAl, []*ssaNode{linNode, mmNode, flat2dNode}, mmAl, flat2dAl), wNodes, true
}

func peelHCWeightTranspose(g *ssaGraph, wRaw uint32, sm *ssaNode, mixWidth, hcDim int64) (uint32, []*ssaNode, bool) {
	cur, pre := peelHCWidening(g, wRaw, sm)
	if !validHCFPMeta(g.meta(cur), []int64{hcDim, mixWidth}) {
		return 0, nil, false
	}
	tNode := g.producer(cur)
	if !g.noBarrierBetween(tNode, sm) || tNode.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	tSrc, ok := parse2DTransposeOp(tNode.op)
	if !ok || !metaMatches(g.meta(tSrc), []int64{mixWidth, hcDim}, g.meta(cur).GetDtype()) {
		return 0, nil, false
	}
	wSlot, post := peelHCWidening(g, tSrc, sm)
	if !validHCFPMeta(g.meta(wSlot), []int64{mixWidth, hcDim}) {
		return 0, nil, false
	}
	return wSlot, slices.Concat(pre, []*ssaNode{tNode}, post), true
}

func parse2DTransposeOp(op *pb.FunctionOp) (uint32, bool) {
	switch op.GetOp() {
	case "aten.t.default":
		a, ok := bindOp(op, "aten.t.default", 0, "self")
		if !ok {
			return 0, false
		}
		return argSlot(a[0])
	case "aten.transpose.int":
		a, ok := bindOp(op, "aten.transpose.int", 0, "self", "dim0", "dim1")
		if !ok {
			return 0, false
		}
		src, okS := argSlot(a[0])
		d0, ok0 := argNormDim(a[1], 2)
		d1, ok1 := argNormDim(a[2], 2)
		return src, okS && ok0 && ok1 && ((d0 == 0 && d1 == 1) || (d0 == 1 && d1 == 0))
	case "aten.permute.default":
		a, ok := bindOp(op, "aten.permute.default", 0, "self", "dims")
		if !ok {
			return 0, false
		}
		src, okS := argSlot(a[0])
		dims, okD := argIntSeq(a[1])
		return src, okS && okD && len(dims) == 2 && normDim(dims[0], 2) == 1 && normDim(dims[1], 2) == 0
	default:
		return 0, false
	}
}

func parseSqueezeDim0(op *pb.FunctionOp) (uint32, bool) {
	switch op.GetOp() {
	case "aten.squeeze.dim":
		a, ok := bindOp(op, "aten.squeeze.dim", 0, "self", "dim")
		if !ok {
			return 0, false
		}
		src, okS := argSlot(a[0])
		d, okD := argNormDim(a[1], 2)
		return src, okS && okD && d == 0
	case "aten.squeeze.default":
		a, ok := bindOp(op, "aten.squeeze.default", 0, "self")
		if !ok {
			return 0, false
		}
		return argSlot(a[0])
	default:
		return 0, false
	}
}

func peelPrivateBroadcast(g *ssaGraph, slot uint32, sm *ssaNode, mixShape, varShape []int64) (uint32, []*ssaNode, bool) {
	cur, pre, ok := peelPrivateAliases(g, slot, sm)
	if !ok {
		return 0, nil, false
	}
	if p := g.producer(cur); g.noBarrierBetween(p, sm) && p.op.GetOp() == "aten.expand.default" && p.op.GetUnpackOutputs() == 0 && metaMatches(g.meta(cur), mixShape, "float32") {
		expSrc, okS := firstSlotArg(p.op)
		if !okS || !matchShapePeelStep(p.op, g.meta(expSrc), g.meta(cur), false, peelShapeOps) || !metaMatches(g.meta(expSrc), varShape, "float32") {
			return 0, nil, false
		}
		base, post, okB := peelPrivateAliases(g, expSrc, sm)
		return base, slices.Concat(pre, []*ssaNode{p}, post), okB
	}
	return cur, pre, metaMatches(g.meta(cur), varShape, "float32")
}

func matchHCMixesInputX(g *ssaGraph, xfSlot uint32, sm *ssaNode, xShape []int64) (uint32, []*ssaNode, []*ssaNode, bool) {
	cur := xfSlot
	var nodes []*ssaNode
	for {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, sm) || p.op.GetUnpackOutputs() != 0 {
			return 0, nil, nil, false
		}
		if src, ok := matchHCStep(g, p.op, cur, true); ok {
			if !slotPrivate(g, src) {
				return 0, nil, nil, false
			}
			cur, nodes = src, append(nodes, p)
			continue
		}
		xRank := len(xShape)
		xRaw, okF := matchReshapeOrFlatten(g, p, cur, xRank, xRank-2, xRank-1)
		if !okF || !validHCFPMeta(g.meta(xRaw), xShape) {
			return 0, nil, nil, false
		}
		nodes = append(nodes, p)
		xSlot, postPeel := peelHCWidening(g, xRaw, sm)
		if !validHCFPMeta(g.meta(xSlot), xShape) {
			return 0, nil, nil, false
		}
		return xSlot, nodes, postPeel, true
	}
}

func validHCFPMeta(m *pb.SlotMeta, wantShape []int64) bool {
	return validSlotMeta(m, len(wantShape)) && slices.Equal(m.GetShape(), wantShape) && fusedAddRMSNormDtypes[m.GetDtype()]
}

func slotUsedOnlyBy(g *ssaGraph, slot uint32, allowed []*ssaNode) bool {
	uses := g.uses(slot)
	if g.isGraphOutput(slot) || len(uses) == 0 {
		return false
	}
	for _, u := range uses {
		if !slices.Contains(allowed, u) {
			return false
		}
	}
	return true
}

func hasExternalInternalUse(g *ssaGraph, nodes, allowed []*ssaNode, outs ...uint32) bool {
	for _, n := range nodes {
		for _, s := range n.outputs {
			if slices.Contains(outs, s) {
				continue
			}
			if !slotUsedOnlyBy(g, s, allowed) {
				return true
			}
		}
	}
	return false
}
