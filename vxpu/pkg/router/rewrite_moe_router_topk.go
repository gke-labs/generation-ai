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
	moeRouterTopKRuleName   = "moe_router_topk"
	moeRouterTopKCatalogOp  = "vxpu::moe_router_topk"
	moeRouterTopKWorkerOp   = "vxpu.moe_router_topk.default"
	moeRouterTopKMaxExperts = 512
	moeRouterTopKMaxTopK    = 16
	moeRouterNormEps        = 1e-20
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:         moeRouterTopKRuleName,
		catalogOp:    moeRouterTopKCatalogOp,
		opNames:      []string{"aten.gather.default"},
		pureOps:      []string{moeRouterTopKWorkerOp},
		matchBounded: matchMoERouterTopK,
	})
}

func matchMoERouterTopK(g *ssaGraph, gather *ssaNode, maxRows int64, hasMaxRows bool) *ssaRewrite {
	scoresIn, idxSlot, biasedIn, topk, gatherShape, scoresShape, idxAl, ok := matchRouterGatherTopK(g, gather, maxRows, hasMaxRows)
	if !ok {
		return nil
	}
	numExperts, topK := scoresShape[len(scoresShape)-1], gatherShape[len(gatherShape)-1]
	scoresBase, biasSlot, biasInt, biasPrep, ok := matchRouterBiasAdd(g, scoresIn, biasedIn, gather, topk, numExperts)
	if !ok {
		return nil
	}
	logitsIn, scoringFunc, scoreNodes, ok := matchRouterScoring(g, scoresBase, scoresShape, topk)
	if !ok {
		return nil
	}
	xSlot, wSlot, gateTemp, linInt, linPrep, ok := matchRouterLinearAndTemp(g, logitsIn, scoresShape, topk)
	if !ok {
		return nil
	}
	weightsSlot, normProb, routedScale, postInt := matchRouterTail(g, gather, gather.outputs[0], gatherShape, topK)

	internal := slices.Concat(linInt, scoreNodes, biasInt, []*ssaNode{topk, gather}, postInt)
	matched := slices.Concat(internal, idxAl, linPrep, biasPrep)
	if !routerInternalsPrivate(g, topk, internal, matched, idxSlot, weightsSlot) ||
		hasInternalInput(g, matched, xSlot, wSlot, biasSlot) {
		return nil
	}

	rw := g.newRewrite(topk, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            moeRouterTopKWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(xSlot),
			opSlotArg(wSlot),
			opSlotArg(biasSlot),
			intOpArg(topK),
			{Kind: &pb.OpArg_StringVal{StringVal: scoringFunc}},
			{Kind: &pb.OpArg_FloatVal{FloatVal: gateTemp}},
			{Kind: &pb.OpArg_BoolVal{BoolVal: normProb}},
			{Kind: &pb.OpArg_FloatVal{FloatVal: routedScale}},
		},
		ProvenanceId: firstProvenance(matched...),
	},
		&pb.SlotMeta{Shape: slices.Clone(gatherShape), Dtype: "int64"},
		&pb.SlotMeta{Shape: slices.Clone(gatherShape), Dtype: "float32"},
	)
	rw.replaceSlot(idxSlot, outs[0])
	rw.replaceSlot(weightsSlot, outs[1])
	return rw
}

func matchRouterGatherTopK(g *ssaGraph, gather *ssaNode, maxRows int64, hasMaxRows bool) (scoresIn, idxSlot, biasedIn uint32, topk *ssaNode, gatherShape, scoresShape []int64, idxAl []*ssaNode, ok bool) {
	gArgs, okG := bindOp(gather.op, "aten.gather.default", 0, "self", "dim", "index", "sparse_grad")
	if !okG {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	if gArgs[3] != nil {
		if sg, okSG := argBool(gArgs[3]); !okSG || sg {
			return 0, 0, 0, nil, nil, nil, nil, false
		}
	}
	sIn, okS := argSlot(gArgs[0])
	iIn, okI := argSlot(gArgs[2])
	gMeta, sMeta, iMeta := g.meta(gather.outputs[0]), g.meta(sIn), g.meta(iIn)
	if !okS || !okI || !validSlotMetaMin(gMeta, 1) || !validSlotMetaMin(sMeta, 1) || !validSlotMetaMin(iMeta, 1) ||
		gMeta.GetDtype() != "float32" || sMeta.GetDtype() != "float32" || iMeta.GetDtype() != "int64" {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	sShape, gShape := sMeta.GetShape(), gMeta.GetShape()
	rank := len(sShape)
	dim, okD := argNormDim(gArgs[1], rank)
	rows, okR := leadingRows(sShape)
	numExperts, topK := sShape[rank-1], gShape[rank-1]
	if !okD || dim != rank-1 || !okR || rows <= 0 || (hasMaxRows && rows > maxRows) ||
		!slices.Equal(iMeta.GetShape(), gShape) || !shapeLeadingMatch(gShape, sShape, topK) ||
		numExperts <= 0 || numExperts > moeRouterTopKMaxExperts || topK <= 0 || topK > numExperts || topK > moeRouterTopKMaxTopK {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	iSlot, iAl := g.stripTransparent(iIn, gather, peelAliases)
	tk := g.producer(iSlot)
	if !g.noBarrierBetween(tk, gather) || tk.op.GetOp() != "aten.topk.default" ||
		tk.op.GetUnpackOutputs() != 2 || len(tk.outputs) != 2 || tk.outputs[1] != iSlot ||
		len(g.uses(tk.outputs[0])) != 0 || g.isGraphOutput(tk.outputs[0]) {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	k, okK := parseTopKScalars(tk.op, rank)
	tArgs, okT := bindOp(tk.op, "aten.topk.default", 2, "self", "k", "dim", "largest", "sorted")
	if !okK || !okT || k != topK {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	bIn, okB := argSlot(tArgs[0])
	if !okB || !metaMatches(g.meta(bIn), sShape, "float32") {
		return 0, 0, 0, nil, nil, nil, nil, false
	}
	return sIn, iSlot, bIn, tk, gShape, sShape, iAl, true
}

func matchRouterBiasAdd(g *ssaGraph, scoresIn, biasedIn uint32, gather, topk *ssaNode, numExperts int64) (scoresBase, biasSlot uint32, internal, prep []*ssaNode, ok bool) {
	biasedSlot, biasedAl := g.stripTransparent(biasedIn, topk, peelAliases)
	addNode := g.producer(biasedSlot)
	if !g.noBarrierBetween(addNode, topk) {
		return 0, 0, nil, nil, false
	}
	aSlot, bSlot, okA := matchResidualAdd(addNode.op)
	if !okA {
		return 0, 0, nil, nil, false
	}
	sBase, gatherScoresAl := g.stripTransparent(scoresIn, gather, peelAliases)
	for _, pair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		if asBase, addScoresAl := g.stripTransparent(pair[0], addNode, peelAliases); asBase == sBase {
			bs, bNodes := peelHCWidening(g, pair[1], topk)
			if bm := g.meta(bs); validSlotMeta(bm, 1) && bm.GetShape()[0] == numExperts && fusedAddRMSNormDtypes[bm.GetDtype()] {
				return sBase, bs, slices.Concat(gatherScoresAl, addScoresAl, []*ssaNode{addNode}, biasedAl), bNodes, true
			}
		}
	}
	return 0, 0, nil, nil, false
}

func matchRouterScoring(g *ssaGraph, scoresSlot uint32, scoresShape []int64, at *ssaNode) (uint32, string, []*ssaNode, bool) {
	node := g.producer(scoresSlot)
	if !g.noBarrierBetween(node, at) || node.op.GetUnpackOutputs() != 0 {
		return 0, "", nil, false
	}
	switch node.op.GetOp() {
	case "aten.sqrt.default":
		args, ok := bindOp(node.op, "aten.sqrt.default", 0, "self")
		if !ok {
			return 0, "", nil, false
		}
		spIn, okS := argSlot(args[0])
		if !okS || !metaMatches(g.meta(spIn), scoresShape, "float32") {
			return 0, "", nil, false
		}
		spSlot, spAl := g.stripTransparent(spIn, node, peelAliases)
		spNode := g.producer(spSlot)
		if !g.noBarrierBetween(spNode, at) {
			return 0, "", nil, false
		}
		spArgs, okSP := bindOp(spNode.op, "aten.softplus.default", 0, "self", "beta", "threshold")
		if !okSP || !argOptionalFloatEq(spArgs[1], 1.0) || !argOptionalFloatEq(spArgs[2], 20.0) {
			return 0, "", nil, false
		}
		logitsIn, okL := argSlot(spArgs[0])
		return logitsIn, "sqrtsoftplus", slices.Concat([]*ssaNode{node}, spAl, []*ssaNode{spNode}), okL && metaMatches(g.meta(logitsIn), scoresShape, "float32")
	case "aten.sigmoid.default":
		args, ok := bindOp(node.op, "aten.sigmoid.default", 0, "self")
		if !ok {
			return 0, "", nil, false
		}
		logitsIn, okL := argSlot(args[0])
		return logitsIn, "sigmoid", []*ssaNode{node}, okL && metaMatches(g.meta(logitsIn), scoresShape, "float32")
	case "aten._softmax.default", "aten.softmax.int":
		logitsIn, okL := selfSlotArg(node.op)
		return logitsIn, "softmax", []*ssaNode{node}, okL && metaMatches(g.meta(logitsIn), scoresShape, "float32") &&
			softmaxScalarOK(node.op, len(scoresShape), "float32", "float32")
	}
	return 0, "", nil, false
}

func matchRouterLinearAndTemp(g *ssaGraph, logitsIn uint32, scoresShape []int64, at *ssaNode) (xSlot, wSlot uint32, gateTemp float64, internal, prep []*ssaNode, ok bool) {
	linCur, linAl := g.stripTransparent(logitsIn, at, peelAliases)
	linNode := g.producer(linCur)
	if !g.noBarrierBetween(linNode, at) {
		return 0, 0, 0, nil, nil, false
	}
	gateTemp = 1.0
	if opName := linNode.op.GetOp(); opName == "aten.div.Scalar" || opName == "aten.div.Tensor" {
		args, okD := bindOp(linNode.op, opName, 0, "self", "other")
		if !okD || !metaMatches(g.meta(linNode.outputs[0]), scoresShape, "float32") {
			return 0, 0, 0, nil, nil, false
		}
		prev, okS := argSlot(args[0])
		temp, okV := argFiniteFloat(args[1])
		if !okS || !okV || temp <= 0 || !metaMatches(g.meta(prev), scoresShape, "float32") {
			return 0, 0, 0, nil, nil, false
		}
		gateTemp = temp
		internal = append(internal, linNode)
		var moreAl []*ssaNode
		linCur, moreAl = g.stripTransparent(prev, linNode, peelAliases)
		linAl = append(linAl, moreAl...)
		linNode = g.producer(linCur)
		if !g.noBarrierBetween(linNode, at) {
			return 0, 0, 0, nil, nil, false
		}
	}

	rank, numExperts := len(scoresShape), scoresShape[len(scoresShape)-1]
	xRaw, wRaw, _, hasBias, needT, okL := parseLinearAnchor(linNode.op)
	if !okL || hasBias || (needT && rank != 2) {
		return 0, 0, 0, nil, nil, false
	}
	xm, wm := g.meta(xRaw), g.meta(wRaw)
	if !validSlotMeta(xm, rank) || !validSlotMeta(wm, 2) || xm.GetDtype() != "float32" || wm.GetDtype() != "float32" {
		return 0, 0, 0, nil, nil, false
	}
	h := xm.GetShape()[rank-1]
	if h <= 0 || !shapeLeadingMatch(xm.GetShape(), scoresShape, h) {
		return 0, 0, 0, nil, nil, false
	}
	var ws uint32
	var wNodes []*ssaNode
	if needT {
		if wm.GetShape()[0] != h || wm.GetShape()[1] != numExperts {
			return 0, 0, 0, nil, nil, false
		}
		var okT bool
		if ws, wNodes, okT = peelRouterTranspose2D(g, wRaw, at, numExperts, h); !okT {
			return 0, 0, 0, nil, nil, false
		}
	} else {
		if wm.GetShape()[0] != numExperts || wm.GetShape()[1] != h {
			return 0, 0, 0, nil, nil, false
		}
		ws, wNodes = peelHCWidening(g, wRaw, at)
	}
	xs, xNodes := peelHCWidening(g, xRaw, at)
	return xs, ws, gateTemp, append(append(internal, linNode), linAl...), slices.Concat(xNodes, wNodes), true
}

func peelRouterTranspose2D(g *ssaGraph, slot uint32, at *ssaNode, numExperts, hiddenSize int64) (uint32, []*ssaNode, bool) {
	cur, pre := peelHCWidening(g, slot, at)
	p := g.producer(cur)
	if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	var src uint32
	var ok bool
	switch p.op.GetOp() {
	case "aten.t.default":
		if a, okB := bindOp(p.op, "aten.t.default", 0, "self"); okB {
			src, ok = argSlot(a[0])
		}
	case "aten.transpose.int":
		if a, okB := bindOp(p.op, "aten.transpose.int", 0, "self", "dim0", "dim1"); okB {
			d0, ok0 := argNormDim(a[1], 2)
			d1, ok1 := argNormDim(a[2], 2)
			s, okS := argSlot(a[0])
			src, ok = s, okS && ok0 && ok1 && ((d0 == 0 && d1 == 1) || (d0 == 1 && d1 == 0))
		}
	}
	if !ok || !metaMatches(g.meta(src), []int64{numExperts, hiddenSize}, g.meta(cur).GetDtype()) {
		return 0, nil, false
	}
	base, post := peelHCWidening(g, src, at)
	return base, slices.Concat(pre, []*ssaNode{p}, post), validSlotMeta(g.meta(base), 2) && fusedAddRMSNormDtypes[g.meta(base).GetDtype()]
}

func matchRouterTail(g *ssaGraph, anchor *ssaNode, gatherOut uint32, gatherShape []int64, topK int64) (weightsSlot uint32, normProb bool, routedScale float64, post []*ssaNode) {
	weightsSlot, routedScale = gatherOut, 1.0
	if topK > 1 && !g.isGraphOutput(weightsSlot) && len(g.uses(weightsSlot)) == 2 {
		rank, uses := len(gatherShape), g.uses(weightsSlot)
		for _, pair := range [2][2]*ssaNode{{uses[0], uses[1]}, {uses[1], uses[0]}} {
			sumNode, divNode := pair[0], pair[1]
			if !g.noBarrierBetween(anchor, sumNode) || !g.noBarrierBetween(anchor, divNode) {
				continue
			}
			dim, okS := parseHCSumDim(sumNode.op, weightsSlot, rank)
			sumOut := sumNode.outputs[0]
			sumMeta := g.meta(sumOut)
			if !okS || dim != rank-1 || !slotPrivate(g, sumOut) || !validSlotMeta(sumMeta, rank) ||
				sumMeta.GetDtype() != "float32" || !shapeLeadingMatch(sumMeta.GetShape(), gatherShape, 1) {
				continue
			}
			epsAdd := g.uses(sumOut)[0]
			addIn, eps, okE := parseHCScalarOp(g, epsAdd, false, anchor, sumMeta.GetShape())
			if !okE || addIn != sumOut || eps <= 0 || float32(eps) != float32(moeRouterNormEps) || !slotPrivate(g, epsAdd.outputs[0]) {
				continue
			}
			divNum, divDen, okDiv := parseHCDiv(divNode.op)
			if okDiv && divNum == weightsSlot && divDen == epsAdd.outputs[0] && metaMatches(g.meta(divNode.outputs[0]), gatherShape, "float32") {
				weightsSlot, normProb, post = divNode.outputs[0], true, append(post, sumNode, epsAdd, divNode)
				break
			}
		}
	}
	if slotPrivate(g, weightsSlot) {
		mulNode := g.uses(weightsSlot)[0]
		if src, scale, okM := parseHCScalarOp(g, mulNode, true, anchor, gatherShape); okM && src == weightsSlot {
			weightsSlot, routedScale, post = mulNode.outputs[0], scale, append(post, mulNode)
		}
	}
	return weightsSlot, normProb, routedScale, post
}

func routerInternalsPrivate(g *ssaGraph, anchor *ssaNode, internal, matched []*ssaNode, idxSlot, weightsSlot uint32) bool {
	matchedSet := make(map[*ssaNode]bool, len(matched))
	for _, n := range matched {
		if !g.noBarrierBetween(n, anchor) {
			return false
		}
		matchedSet[n] = true
	}
	for _, n := range internal {
		for _, out := range n.outputs {
			if out == idxSlot || out == weightsSlot {
				continue
			}
			if g.isGraphOutput(out) || slices.ContainsFunc(g.uses(out), func(u *ssaNode) bool { return !matchedSet[u] }) {
				return false
			}
		}
	}
	return true
}

func argOptionalFloatEq(a *pb.OpArg, want float64) bool {
	if isNoneArg(a) {
		return true
	}
	v, ok := argFiniteFloat(a)
	return ok && v == want
}
