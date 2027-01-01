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
	fp4IndexedMatvecWeightedSumRuleName  = "fp4_indexed_matvec_weighted_sum"
	fp4IndexedMatvecWeightedSumCatalogOp = "vxpu::fp4_indexed_matvec_weighted_sum"
	fp4IndexedMatvecWeightedSumWorkerOp  = "vxpu.fp4_indexed_matvec_weighted_sum.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: fp4IndexedMatvecWeightedSumRuleName,
		// Run after fp4_indexed_matvec (priority 0) so this rule composes on top
		// of it and replays cleanly via OptimizationRecipe.
		priority:  1,
		catalogOp: fp4IndexedMatvecWeightedSumCatalogOp,
		opNames:   []string{fp4IndexedMatvecWorkerOp},
		pureOps:   []string{fp4IndexedMatvecWeightedSumWorkerOp},
		match:     matchFP4IndexedMatvecWeightedSum,
	})
}

type fp4WeightedSumMatcher struct {
	// g is the SSA graph for the current rewrite pass.
	g *ssaGraph
	// root is the fp4_indexed_matvec node starting the match.
	root *ssaNode
	// baseDtype is the native activation and output dtype of root.
	baseDtype string
	// matched accumulates every pure node consumed by the fused op.
	matched []*ssaNode
}

func matchFP4IndexedMatvecWeightedSum(g *ssaGraph, mv *ssaNode) *ssaRewrite {
	inSlots, mTokens, topK, n, k, baseDtype, ok := parseFP4WeightedSumRoot(g, mv)
	if !ok {
		return nil
	}
	m := &fp4WeightedSumMatcher{g: g, root: mv, baseDtype: baseDtype, matched: []*ssaNode{mv}}
	totalOut, xIn := mTokens*topK*n, inSlots[0]

	afterMV := m.walkForward(mv.outputs[0], false, n, totalOut)
	firstUse := m.soleConsumer(afterMV)
	if firstUse == nil {
		return nil
	}

	var ewSlot, sumIn uint32
	var mulNode *ssaNode
	switch firstUse.op.GetOp() {
	case "aten.mul.Tensor":
		if ewSlot, ok = m.matchPostWeightMul(firstUse, afterMV, mTokens, topK); !ok {
			return nil
		}
		mulNode, m.matched = firstUse, append(m.matched, firstUse)
		sumIn = m.walkForward(firstUse.outputs[0], true, n, totalOut)
	case "aten.sum.dim_IntList":
		var preNodes []*ssaNode
		if xIn, ewSlot, preNodes, ok = matchPreMatvecWeightMul(g, xIn, mv, mTokens, topK, k, baseDtype); !ok {
			return nil
		}
		m.matched, sumIn = append(m.matched, preNodes...), afterMV
	default:
		return nil
	}

	sumNode := m.soleConsumer(sumIn)
	if sumNode == nil || !matchTopKSum(g, sumNode, sumIn, mTokens, topK, n, baseDtype) {
		return nil
	}
	m.matched = append(m.matched, sumNode)

	wantOut := []int64{mTokens, n}
	postSum := m.walkPostSum(sumNode.outputs[0], wantOut, mTokens*n)
	outSlot, resSlot, addNode, hasRes := m.matchOptionalResidualAdd(postSum, wantOut)
	if !hasRes {
		if canonicalDtype(g.meta(postSum).GetDtype()) != baseDtype {
			return nil
		}
		outSlot = postSum
	}

	anchor := mv
	if mulNode != nil && !g.definedBefore(ewSlot, anchor) {
		anchor = mulNode
	}
	if hasRes && !g.definedBefore(resSlot, anchor) {
		anchor = addNode
	}
	if !g.noBarrierBetween(anchor, mv) {
		return nil
	}
	inputs := []uint32{xIn, inSlots[1], inSlots[2], inSlots[3], ewSlot}
	if hasRes {
		inputs = append(inputs, resSlot)
	}
	for _, in := range inputs {
		if !g.definedBefore(in, anchor) || hasInternalInput(g, m.matched, in) {
			return nil
		}
	}

	prov := firstProvenance(m.matched...)
	rw := g.newRewrite(anchor, m.matched...)
	if !isValidWeightedSumXShape(g.meta(xIn).GetShape(), mTokens, topK, k) {
		xIn = emitReshape(rw, xIn, []int64{mTokens, topK, k}, baseDtype, prov)
	}
	ewIn := ewSlot
	if !slices.Equal(g.meta(ewIn).GetShape(), []int64{mTokens, topK}) {
		ewIn = emitReshape(rw, ewIn, []int64{mTokens, topK}, canonicalDtype(g.meta(ewSlot).GetDtype()), prov)
	}
	resArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	if hasRes {
		resArg = opSlotArg(resSlot)
	}
	fused := rw.emit(&pb.FunctionOp{
		Op: fp4IndexedMatvecWeightedSumWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(xIn), opSlotArg(inSlots[1]), opSlotArg(inSlots[2]),
			opSlotArg(inSlots[3]), opSlotArg(ewIn), resArg,
		},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: wantOut, Dtype: baseDtype})[0]
	if outShape := g.meta(outSlot).GetShape(); !slices.Equal(outShape, wantOut) {
		fused = emitReshape(rw, fused, slices.Clone(outShape), baseDtype, prov)
	}
	rw.replaceSlot(outSlot, fused)
	return rw
}

func emitReshape(rw *ssaRewrite, slot uint32, shape []int64, dtype string, prov uint32) uint32 {
	return rw.emit(&pb.FunctionOp{
		Op:           "aten.reshape.default",
		Args:         []*pb.OpArg{opSlotArg(slot), intSeqOpArg(shape)},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: shape, Dtype: dtype})[0]
}

func isWeightedSumXDtype(d string) bool { return d == "bfloat16" || d == "float16" }
func isWeightedSumWeightDtype(d string) bool {
	return d == "float32" || d == "bfloat16" || d == "float16"
}

func isValidWeightedSumXShape(sh []int64, mTokens, topK, k int64) bool {
	switch len(sh) {
	case 2:
		return mTokens == 1 && sh[0] == topK && sh[1] == k
	case 3:
		return sh[0] == mTokens && sh[1] == topK && sh[2] == k
	case 4:
		return sh[0] > 0 && sh[1] > 0 && sh[0]*sh[1] == mTokens && sh[2] == topK && sh[3] == k
	default:
		return false
	}
}

func parseFP4WeightedSumRoot(g *ssaGraph, mv *ssaNode) (slots [4]uint32, mTokens, topK, n, k int64, dtype string, ok bool) {
	if !mv.pure || mv.op.GetUnpackOutputs() != 0 || len(mv.outputs) != 1 {
		return slots, 0, 0, 0, 0, "", false
	}
	args, okB := bindOp(mv.op, fp4IndexedMatvecWorkerOp, 0, "x", "packed_weight", "scale", "expert_indices")
	if !okB {
		return slots, 0, 0, 0, 0, "", false
	}
	for i := range 4 {
		if slots[i], ok = argSlot(args[i]); !ok {
			return slots, 0, 0, 0, 0, "", false
		}
	}
	om := g.meta(mv.outputs[0])
	if !validMeta(om, 3) {
		return slots, 0, 0, 0, 0, "", false
	}
	dtype = canonicalDtype(om.GetDtype())
	mTokens, topK, n = om.GetShape()[0], om.GetShape()[1], om.GetShape()[2]
	xm, wm, sm, idxm := g.meta(slots[0]), g.meta(slots[1]), g.meta(slots[2]), g.meta(slots[3])
	if !isWeightedSumXDtype(dtype) || mTokens <= 0 || topK <= 0 || n <= 0 ||
		xm == nil || canonicalDtype(xm.GetDtype()) != dtype ||
		!validMeta(wm, 3) || !isFP4WeightDtype(wm.GetDtype()) ||
		!validMeta(sm, 3) || !isFP4ScaleDtype(sm.GetDtype()) ||
		!validMeta(idxm, 2) || (idxm.GetDtype() != "int32" && idxm.GetDtype() != "int64") {
		return slots, 0, 0, 0, 0, "", false
	}
	ws, ss, idxs := wm.GetShape(), sm.GetShape(), idxm.GetShape()
	k = ws[2] * 2
	if ws[0] <= 0 || ws[1] != n || ws[2] <= 0 ||
		ss[0] != ws[0] || ss[1] != n || ss[2] <= 0 || k%ss[2] != 0 ||
		!isValidWeightedSumXShape(xm.GetShape(), mTokens, topK, k) ||
		idxs[0] != mTokens || idxs[1] != topK {
		return slots, 0, 0, 0, 0, "", false
	}
	return slots, mTokens, topK, n, k, dtype, true
}

func (m *fp4WeightedSumMatcher) soleConsumer(slot uint32) *ssaNode {
	if !slotPrivate(m.g, slot) {
		return nil
	}
	u := m.g.uses(slot)[0]
	if !m.g.noBarrierBetween(u, m.root) || !u.pure || u.op.GetUnpackOutputs() != 0 || len(u.outputs) != 1 {
		return nil
	}
	return u
}

func (m *fp4WeightedSumMatcher) walkForward(start uint32, allowDowncast bool, lastDim, totalElems int64) uint32 {
	cur := start
	for u := m.soleConsumer(cur); u != nil; u = m.soleConsumer(cur) {
		out := u.outputs[0]
		curMeta, outMeta := m.g.meta(cur), m.g.meta(out)
		if curMeta == nil || outMeta == nil {
			break
		}
		if src, ok := m.g.matchTransparentStep(u.op, out, peelCopies); ok && src == cur {
			cur, m.matched = out, append(m.matched, u)
			continue
		}
		if src, ok := parsePureCast(u.op); ok && src == cur && sameValidShape(curMeta, outMeta, false) {
			cD, oD := canonicalDtype(curMeta.GetDtype()), canonicalDtype(outMeta.GetDtype())
			if isSameOrWideningF32(m.baseDtype, cD, oD) || (allowDowncast && cD == "float32" && oD == m.baseDtype) {
				cur, m.matched = out, append(m.matched, u)
				continue
			}
		}
		if isRowMajorSameLastDimReshape(m.g, u, cur, out, lastDim, totalElems) {
			cur, m.matched = out, append(m.matched, u)
			continue
		}
		break
	}
	return cur
}

func (m *fp4WeightedSumMatcher) matchPostWeightMul(mulNode *ssaNode, curSlot uint32, mTokens, topK int64) (uint32, bool) {
	a, b, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	if !ok || (a != curSlot && b != curSlot) {
		return 0, false
	}
	other := b
	if b == curSlot {
		other = a
	}
	curShape := m.g.meta(curSlot).GetShape()
	outMeta := m.g.meta(mulNode.outputs[0])
	if outMeta == nil || !slices.Equal(outMeta.GetShape(), curShape) {
		return 0, false
	}
	if outDtype := canonicalDtype(outMeta.GetDtype()); outDtype != m.baseDtype && outDtype != "float32" {
		return 0, false
	}
	return peelExpertWeights(m.g, other, mulNode, mTokens, topK, curShape)
}

// matchPreMatvecWeightMul matches the DeepSeek-V4.1 weight_before_down pattern
// where per-expert activations are multiplied by routing weights before
// down_proj, commuting the scalar expert weight into fp4_indexed_matvec_weighted_sum.
func matchPreMatvecWeightMul(
	g *ssaGraph, xSlot uint32, mv *ssaNode, mTokens, topK, k int64, baseDtype string,
) (uint32, uint32, []*ssaNode, bool) {
	totalX, cur := mTokens*topK*k, xSlot
	var preNodes []*ssaNode
	var mulNode *ssaNode
	for slotPrivate(g, cur) {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, mv) || p.op.GetUnpackOutputs() != 0 || len(p.outputs) != 1 {
			return 0, 0, nil, false
		}
		if p.op.GetOp() == "aten.mul.Tensor" {
			mulNode = p
			break
		}
		if src, ok := g.matchTransparentStep(p.op, cur, peelCopies); ok {
			cur, preNodes = src, append(preNodes, p)
		} else if src, ok := parsePureCast(p.op); ok && sameValidShape(g.meta(src), g.meta(cur), false) &&
			(canonicalDtype(g.meta(src).GetDtype()) == baseDtype || canonicalDtype(g.meta(src).GetDtype()) == "float32") {
			cur, preNodes = src, append(preNodes, p)
		} else if src, ok := selfSlotArg(p.op); ok && isRowMajorSameLastDimReshape(g, p, src, cur, k, totalX) {
			cur, preNodes = src, append(preNodes, p)
		} else {
			return 0, 0, nil, false
		}
	}
	if mulNode == nil {
		return 0, 0, nil, false
	}
	a, b, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	mulMeta := g.meta(cur)
	if !ok || (canonicalDtype(mulMeta.GetDtype()) != baseDtype && canonicalDtype(mulMeta.GetDtype()) != "float32") {
		return 0, 0, nil, false
	}
	for _, pair := range [2][2]uint32{{a, b}, {b, a}} {
		ewSlot, okW := peelExpertWeights(g, pair[1], mulNode, mTokens, topK, mulMeta.GetShape())
		if !okW {
			continue
		}
		if xBase, okX := peelPreMulActivation(g, pair[0], mulNode, mTokens, topK, k, baseDtype); okX {
			return xBase, ewSlot, append(preNodes, mulNode), true
		}
	}
	return 0, 0, nil, false
}

func peelPreMulActivation(g *ssaGraph, slot uint32, at *ssaNode, mTokens, topK, k int64, baseDtype string) (uint32, bool) {
	totalX, cur := mTokens*topK*k, slot
	best, hasBest := uint32(0), false
	for {
		if sm := g.meta(cur); sm != nil && canonicalDtype(sm.GetDtype()) == baseDtype {
			sh := sm.GetShape()
			if len(sh) >= 3 && isValidWeightedSumXShape(sh, mTokens, topK, k) {
				return cur, true
			}
			if len(sh) == 2 && sh[0] == mTokens*topK && sh[1] == k && !hasBest {
				best, hasBest = cur, true
			}
		}
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 || len(p.outputs) != 1 {
			return best, hasBest
		}
		if src, ok := g.matchTransparentStep(p.op, cur, peelCopies); ok {
			cur = src
		} else if src, ok := parsePureCast(p.op); ok && sameValidShape(g.meta(src), g.meta(cur), false) &&
			isSameOrWideningF32(baseDtype, canonicalDtype(g.meta(src).GetDtype()), canonicalDtype(g.meta(cur).GetDtype())) {
			cur = src
		} else if src, ok := selfSlotArg(p.op); ok && isRowMajorSameLastDimReshape(g, p, src, cur, k, totalX) {
			cur = src
		} else {
			return best, hasBest
		}
	}
}

func peelCopiesAndCasts(g *ssaGraph, slot uint32, at *ssaNode, castOK func(srcDtype, dstDtype string) bool) uint32 {
	for cur := slot; ; {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 || len(p.outputs) != 1 {
			return cur
		}
		if src, ok := g.matchTransparentStep(p.op, cur, peelCopies); ok {
			cur = src
		} else if src, ok := parsePureCast(p.op); ok && sameValidShape(g.meta(src), g.meta(cur), false) &&
			castOK(canonicalDtype(g.meta(src).GetDtype()), canonicalDtype(g.meta(cur).GetDtype())) {
			cur = src
		} else {
			return cur
		}
	}
}

func peelExpertWeights(g *ssaGraph, slot uint32, at *ssaNode, mTokens, topK int64, mulShape []int64) (uint32, bool) {
	rows := mTokens * topK
	strip := func(s uint32) uint32 {
		return peelCopiesAndCasts(g, s, at, func(src, _ string) bool { return isWeightedSumWeightDtype(src) })
	}
	isScalarPerExpert := func(sh []int64) bool {
		return slices.Equal(sh, []int64{mTokens, topK, 1}) ||
			slices.Equal(sh, []int64{rows, 1}) ||
			(mTokens == 1 && slices.Equal(sh, []int64{topK, 1}))
	}
	cur := strip(slot)
	cm := g.meta(cur)
	if !validSlotMetaMin(cm, 2) || !isWeightedSumWeightDtype(canonicalDtype(cm.GetDtype())) {
		return 0, false
	}
	if !isScalarPerExpert(cm.GetShape()) {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetOp() != "aten.expand.default" || p.op.GetUnpackOutputs() != 0 {
			return 0, false
		}
		expSrc, okS := selfSlotArg(p.op)
		if !okS || !slices.Equal(cm.GetShape(), mulShape) ||
			!matchShapePeelStep(p.op, g.meta(expSrc), cm, false, peelShapeOps) ||
			!isScalarPerExpert(g.meta(expSrc).GetShape()) {
			return 0, false
		}
		cur = strip(expSrc)
	}
	for {
		cur = strip(cur)
		if slices.Equal(g.meta(cur).GetShape(), []int64{mTokens, topK}) {
			return cur, true
		}
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 || len(p.outputs) != 1 || p.op.GetOp() == "aten.expand.default" {
			break
		}
		src, ok := g.matchTransparentStep(p.op, cur, peelShapeOps)
		if !ok && len(p.inputs) == 1 {
			switch p.op.GetOp() {
			case "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default", "aten.flatten.using_ints":
				src, ok = selfSlotArg(p.op)
			}
		}
		if !ok {
			break
		}
		sm := g.meta(src)
		if prod, okP := shapeProduct(sm.GetShape()); !okP || prod != rows || !isWeightedSumWeightDtype(canonicalDtype(sm.GetDtype())) {
			break
		}
		cur = src
	}
	sh := g.meta(cur).GetShape()
	if slices.Equal(sh, []int64{mTokens, topK}) || isScalarPerExpert(sh) || (mTokens == 1 && slices.Equal(sh, []int64{topK})) {
		return cur, true
	}
	return 0, false
}

func matchTopKSum(g *ssaGraph, sumNode *ssaNode, sumIn uint32, mTokens, topK, n int64, baseDtype string) bool {
	sb, ok := bindOp(sumNode.op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	if !ok {
		return false
	}
	selfSlot, okS := argSlot(sb[0])
	dims, okD := argIntSeq(sb[1])
	if !okS || selfSlot != sumIn || !okD || len(dims) != 1 {
		return false
	}
	keepdim := false
	if sb[2] != nil && !isNoneArg(sb[2]) {
		bv, okB := sb[2].GetKind().(*pb.OpArg_BoolVal)
		if !okB {
			return false
		}
		keepdim = bv.BoolVal
	}
	inShape := g.meta(sumIn).GetShape()
	var wantOut []int64
	switch {
	case slices.Equal(inShape, []int64{mTokens, topK, n}) && normDim(dims[0], 3) == 1:
		wantOut = []int64{mTokens, n}
		if keepdim {
			wantOut = []int64{mTokens, 1, n}
		}
	case mTokens == 1 && slices.Equal(inShape, []int64{topK, n}) && normDim(dims[0], 2) == 0:
		wantOut = []int64{n}
		if keepdim {
			wantOut = []int64{1, n}
		}
	default:
		return false
	}
	outMeta := g.meta(sumNode.outputs[0])
	if outMeta == nil || !slices.Equal(outMeta.GetShape(), wantOut) {
		return false
	}
	outDtype := canonicalDtype(outMeta.GetDtype())
	return (outDtype == baseDtype || outDtype == "float32") && dtypeArgOK(sb[3], outDtype)
}

func (m *fp4WeightedSumMatcher) walkPostSum(start uint32, wantOut []int64, total int64) uint32 {
	cur := start
	for u := m.soleConsumer(cur); u != nil; u = m.soleConsumer(cur) {
		out := u.outputs[0]
		curMeta, outMeta := m.g.meta(cur), m.g.meta(out)
		if curMeta == nil || outMeta == nil {
			break
		}
		if src, ok := m.g.matchTransparentStep(u.op, out, peelCopies); ok && src == cur {
			cur, m.matched = out, append(m.matched, u)
		} else if src, ok := parsePureCast(u.op); ok && src == cur && sameValidShape(curMeta, outMeta, false) &&
			(canonicalDtype(curMeta.GetDtype()) == canonicalDtype(outMeta.GetDtype()) ||
				(canonicalDtype(curMeta.GetDtype()) == "float32" && canonicalDtype(outMeta.GetDtype()) == m.baseDtype)) {
			cur, m.matched = out, append(m.matched, u)
		} else if !slices.Equal(curMeta.GetShape(), wantOut) && slices.Equal(outMeta.GetShape(), wantOut) &&
			isRowMajorSameLastDimReshape(m.g, u, cur, out, wantOut[1], total) {
			cur, m.matched = out, append(m.matched, u)
		} else {
			break
		}
	}
	return cur
}

func (m *fp4WeightedSumMatcher) matchOptionalResidualAdd(postSum uint32, wantShape []int64) (outSlot, resSlot uint32, addNode *ssaNode, ok bool) {
	if !slices.Equal(m.g.meta(postSum).GetShape(), wantShape) {
		return 0, 0, nil, false
	}
	cur, u := postSum, m.soleConsumer(postSum)
	var extra []*ssaNode
	if u != nil && u.op.GetOp() != "aten.add.Tensor" && canonicalDtype(m.g.meta(cur).GetDtype()) == m.baseDtype {
		if src, okC := parsePureCast(u.op); okC && src == cur && metaMatches(m.g.meta(u.outputs[0]), wantShape, "float32") {
			extra, cur = append(extra, u), u.outputs[0]
			u = m.soleConsumer(cur)
		}
	}
	if u == nil || u.op.GetOp() != "aten.add.Tensor" {
		return 0, 0, nil, false
	}
	ab, okB := bindOp(u.op, "aten.add.Tensor", 0, "self", "other", "alpha")
	if !okB || !isAlphaOneOrNone(ab[2]) {
		return 0, 0, nil, false
	}
	a0, ok0 := argSlot(ab[0])
	a1, ok1 := argSlot(ab[1])
	if !ok0 || !ok1 || a0 == a1 || (a0 != cur && a1 != cur) {
		return 0, 0, nil, false
	}
	resRaw := a1
	if a1 == cur {
		resRaw = a0
	}
	addOut := u.outputs[0]
	addMeta := m.g.meta(addOut)
	if addMeta == nil || !slices.Equal(addMeta.GetShape(), wantShape) {
		return 0, 0, nil, false
	}
	addDtype := canonicalDtype(addMeta.GetDtype())
	if addDtype != m.baseDtype && addDtype != "float32" {
		return 0, 0, nil, false
	}
	extra, finalOut := append(extra, u), addOut
	if addDtype == "float32" {
		for c := m.soleConsumer(finalOut); c != nil; c = m.soleConsumer(finalOut) {
			out := c.outputs[0]
			if src, okC := m.g.matchTransparentStep(c.op, out, peelCopies); okC && src == finalOut {
				finalOut, extra = out, append(extra, c)
			} else if src, okC := parsePureCast(c.op); okC && src == finalOut && metaMatches(m.g.meta(out), wantShape, m.baseDtype) {
				finalOut, extra = out, append(extra, c)
				break
			} else {
				break
			}
		}
		if canonicalDtype(m.g.meta(finalOut).GetDtype()) != m.baseDtype {
			return 0, 0, nil, false
		}
	}
	resSlot = peelCopiesAndCasts(m.g, resRaw, m.root, func(src, dst string) bool {
		return isSameOrWideningF32(m.baseDtype, src, dst)
	})
	resMeta := m.g.meta(resSlot)
	if resMeta == nil || !slices.Equal(resMeta.GetShape(), wantShape) {
		return 0, 0, nil, false
	}
	if rd := canonicalDtype(resMeta.GetDtype()); rd != m.baseDtype && rd != "float32" {
		return 0, 0, nil, false
	}
	resProd := m.g.producer(resSlot)
	if resProd != nil && !m.g.noBarrierBetween(resProd, m.root) {
		return 0, 0, nil, false
	}
	if !m.g.definedBefore(resSlot, m.root) && !(resProd != nil && resProd.idx > m.root.idx && resProd.idx < u.idx) {
		return 0, 0, nil, false
	}
	m.matched = append(m.matched, extra...)
	return finalOut, resSlot, u, true
}
