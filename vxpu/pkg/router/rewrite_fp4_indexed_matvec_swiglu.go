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
	fp4IndexedMatvecSwiGLURuleName  = "fp4_indexed_matvec_swiglu"
	fp4IndexedMatvecSwiGLUCatalogOp = "vxpu::fp4_indexed_matvec_swiglu"
	fp4IndexedMatvecSwiGLUWorkerOp  = "vxpu.fp4_indexed_matvec_swiglu.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: fp4IndexedMatvecSwiGLURuleName,
		// Run after fp4_indexed_matvec (priority 0) so this rule composes on top
		// of it and replays cleanly via OptimizationRecipe.
		priority:  1,
		catalogOp: fp4IndexedMatvecSwiGLUCatalogOp,
		opNames:   []string{fp4IndexedMatvecWorkerOp},
		pureOps:   []string{fp4IndexedMatvecSwiGLUWorkerOp},
		match:     matchFP4IndexedMatvecSwiGLU,
	})
}

type swigluTailMatcher struct {
	// g is the SSA graph for the current rewrite pass.
	g *ssaGraph
	// root is the root projection node anchoring the rewrite.
	root *ssaNode
	// baseDtype is the native activation and output dtype of root.
	baseDtype string
	// matched accumulates every pure node consumed by the fused op.
	matched []*ssaNode
}

func matchFP4IndexedMatvecSwiGLU(g *ssaGraph, mv *ssaNode) *ssaRewrite {
	inSlots, mTokens, topK, n2, ok := parseFP4IndexedMatvecRoot(g, mv)
	if !ok {
		return nil
	}
	want3D := []int64{mTokens, topK, n2 / 2}
	m := &swigluTailMatcher{g: g, root: mv, baseDtype: "bfloat16", matched: []*ssaNode{mv}}
	outSlot, swigluLimit, ok := m.matchTail(mv.outputs[0], want3D, n2)
	if !ok {
		return nil
	}

	prov := firstProvenance(m.matched...)
	rw := g.newRewrite(mv, m.matched...)
	fused := rw.emit(&pb.FunctionOp{
		Op: fp4IndexedMatvecSwiGLUWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(inSlots[0]), opSlotArg(inSlots[1]), opSlotArg(inSlots[2]), opSlotArg(inSlots[3]),
			{Kind: &pb.OpArg_FloatVal{FloatVal: swigluLimit}},
		},
		ProvenanceId: prov,
	}, &pb.SlotMeta{Shape: want3D, Dtype: "bfloat16"})[0]
	if outShape := g.meta(outSlot).GetShape(); !slices.Equal(outShape, want3D) {
		fused = rw.emit(&pb.FunctionOp{
			Op:           "aten.reshape.default",
			Args:         []*pb.OpArg{opSlotArg(fused), intSeqOpArg(outShape)},
			ProvenanceId: prov,
		}, &pb.SlotMeta{Shape: slices.Clone(outShape), Dtype: "bfloat16"})[0]
	}
	rw.replaceSlot(outSlot, fused)
	return rw
}

func (m *swigluTailMatcher) matchTail(rootOut uint32, wantShape []int64, n2 int64) (uint32, float64, bool) {
	totalElems, okProd := shapeProduct(m.g.meta(rootOut).GetShape())
	if !okProd {
		return 0, 0, false
	}
	nHalf := n2 / 2
	guSlot := m.walkForward(rootOut, true, n2, totalElems)
	guMeta := m.g.meta(guSlot)
	guShape := guMeta.GetShape()
	halfShape := append(slices.Clone(guShape[:len(guShape)-1]), nHalf)

	gateSlot, upSlot, ok := m.matchSplit(guSlot, halfShape, guMeta.GetDtype(), n2, nHalf)
	if !ok {
		return 0, 0, false
	}
	actCur, hasGateClamp, gateLimit, ok := m.matchGateBranch(gateSlot)
	if !ok {
		return 0, 0, false
	}
	upCur, hasUpClamp, upLimit, ok := m.matchUpBranch(upSlot)
	if !ok || hasGateClamp != hasUpClamp || (hasGateClamp && gateLimit != upLimit) || actCur == upCur {
		return 0, 0, false
	}
	swigluLimit := 0.0
	if hasGateClamp {
		swigluLimit = gateLimit
	}
	outSlot, ok := m.matchMulAndOutput(actCur, upCur, halfShape, wantShape)
	if !ok {
		return 0, 0, false
	}
	return outSlot, swigluLimit, true
}

func (m *swigluTailMatcher) soleConsumer(slot uint32) *ssaNode {
	if !slotPrivate(m.g, slot) {
		return nil
	}
	u := m.g.uses(slot)[0]
	if !m.g.noBarrierBetween(u, m.root) || !u.pure || u.op.GetUnpackOutputs() != 0 || len(u.outputs) != 1 {
		return nil
	}
	return u
}

func parseFP4IndexedMatvecRoot(g *ssaGraph, mv *ssaNode) (slots [4]uint32, mTokens, topK, n2 int64, ok bool) {
	if !mv.pure || mv.op.GetUnpackOutputs() != 0 || len(mv.outputs) != 1 {
		return slots, 0, 0, 0, false
	}
	args, okB := bindOp(mv.op, fp4IndexedMatvecWorkerOp, 0, "x", "packed_weight", "scale", "expert_indices")
	if !okB {
		return slots, 0, 0, 0, false
	}
	for i := range 4 {
		if slots[i], ok = argSlot(args[i]); !ok {
			return slots, 0, 0, 0, false
		}
	}
	om := g.meta(mv.outputs[0])
	if !validMeta(om, 3) || om.GetDtype() != "bfloat16" {
		return slots, 0, 0, 0, false
	}
	mTokens, topK, n2 = om.GetShape()[0], om.GetShape()[1], om.GetShape()[2]
	xm, wm, sm, idxm := g.meta(slots[0]), g.meta(slots[1]), g.meta(slots[2]), g.meta(slots[3])
	if topK <= 0 || n2 <= 0 || n2%2 != 0 ||
		!validSlotMetaMin(xm, 2) || len(xm.GetShape()) > 3 || xm.GetDtype() != "bfloat16" ||
		!validMeta(wm, 3) || !isFP4WeightDtype(wm.GetDtype()) ||
		!validMeta(sm, 3) || !isFP4ScaleDtype(sm.GetDtype()) ||
		!validMeta(idxm, 2) || (idxm.GetDtype() != "int32" && idxm.GetDtype() != "int64") {
		return slots, 0, 0, 0, false
	}
	xs, ws, ss, idxs := xm.GetShape(), wm.GetShape(), sm.GetShape(), idxm.GetShape()
	k := ws[2] * 2
	if ws[0] <= 0 || ws[1] != n2 || ws[2] <= 0 ||
		ss[0] != ws[0] || ss[1] != n2 || ss[2] <= 0 || k%ss[2] != 0 ||
		xs[0] != mTokens || (len(xs) == 3 && xs[1] != topK) || xs[len(xs)-1] != k ||
		idxs[0] != mTokens || idxs[1] != topK {
		return slots, 0, 0, 0, false
	}
	return slots, mTokens, topK, n2, true
}

func (m *swigluTailMatcher) walkForward(start uint32, allowReshape bool, lastDim, totalElems int64) uint32 {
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
		if src, ok := parsePureCast(u.op); ok && src == cur &&
			sameValidShape(curMeta, outMeta, false) && isSameOrWideningF32(m.baseDtype, curMeta.GetDtype(), outMeta.GetDtype()) {
			cur, m.matched = out, append(m.matched, u)
			continue
		}
		if allowReshape && isRowMajorSameLastDimReshape(m.g, u, cur, out, lastDim, totalElems) {
			cur, m.matched = out, append(m.matched, u)
			continue
		}
		break
	}
	return cur
}

func isRowMajorSameLastDimReshape(g *ssaGraph, u *ssaNode, cur, out uint32, lastDim, totalElems int64) bool {
	outMeta := g.meta(out)
	if !validSlotMetaMin(outMeta, 1) || outMeta.GetDtype() != g.meta(cur).GetDtype() {
		return false
	}
	outShape := outMeta.GetShape()
	prod, okProd := shapeProduct(outShape)
	if outShape[len(outShape)-1] != lastDim || !okProd || prod != totalElems {
		return false
	}
	if u.op.GetOp() != "aten.expand.default" {
		if src, ok := g.matchTransparentStep(u.op, out, peelShapeOps); ok && src == cur {
			return true
		}
	}
	switch u.op.GetOp() {
	case "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default", "aten.flatten.using_ints":
		src, ok := selfSlotArg(u.op)
		return ok && src == cur && len(u.inputs) == 1
	}
	return false
}

func (m *swigluTailMatcher) matchSplit(guSlot uint32, halfShape []int64, guDtype string, n2, nHalf int64) (uint32, uint32, bool) {
	if m.g.isGraphOutput(guSlot) || (guDtype != m.baseDtype && guDtype != "float32") {
		return 0, 0, false
	}
	rank, uses := len(halfShape), m.g.uses(guSlot)
	switch len(uses) {
	case 1:
		u := uses[0]
		if !m.g.noBarrierBetween(u, m.root) || !u.pure || u.op.GetUnpackOutputs() != 2 || len(u.outputs) != 2 {
			return 0, 0, false
		}
		var b []*pb.OpArg
		var okS bool
		switch u.op.GetOp() {
		case "aten.chunk.default":
			b, okS = bindOp(u.op, "aten.chunk.default", 2, "self", "chunks", "dim")
			okS = okS && argIntEq(b[1], 2)
		case "aten.split.Tensor":
			b, okS = bindOp(u.op, "aten.split.Tensor", 2, "self", "split_size", "dim")
			okS = okS && argIntEq(b[1], nHalf)
		case "aten.split_with_sizes.default":
			b, okS = bindOp(u.op, "aten.split_with_sizes.default", 2, "self", "split_sizes", "dim")
			if okS {
				sz := b[1].GetSequenceVal().GetItems()
				okS = len(sz) == 2 && argIntEq(sz[0], nHalf) && argIntEq(sz[1], nHalf)
			}
		}
		if !okS {
			return 0, 0, false
		}
		src, okSrc := argSlot(b[0])
		dim, okDim := optNormDim(b[2], rank)
		if !okSrc || src != guSlot || !okDim || dim != rank-1 ||
			!metaMatches(m.g.meta(u.outputs[0]), halfShape, guDtype) ||
			!metaMatches(m.g.meta(u.outputs[1]), halfShape, guDtype) {
			return 0, 0, false
		}
		m.matched = append(m.matched, u)
		return u.outputs[0], u.outputs[1], true

	case 2:
		u0, u1 := uses[0], uses[1]
		if u0 == u1 || !m.g.noBarrierBetween(u0, m.root) || !m.g.noBarrierBetween(u1, m.root) ||
			!u0.pure || !u1.pure || u0.op.GetUnpackOutputs() != 0 || u1.op.GetUnpackOutputs() != 0 ||
			len(u0.outputs) != 1 || len(u1.outputs) != 1 {
			return 0, 0, false
		}
		for _, pair := range [2][2]*ssaNode{{u0, u1}, {u1, u0}} {
			gNode, uNode := pair[0], pair[1]
			in0, ok0 := parseSliceLastDim(gNode.op, rank, n2, 0, nHalf)
			in1, ok1 := parseSliceLastDim(uNode.op, rank, n2, nHalf, n2)
			if ok0 && ok1 && in0 == guSlot && in1 == guSlot &&
				metaMatches(m.g.meta(gNode.outputs[0]), halfShape, guDtype) &&
				metaMatches(m.g.meta(uNode.outputs[0]), halfShape, guDtype) {
				m.matched = append(m.matched, gNode, uNode)
				return gNode.outputs[0], uNode.outputs[0], true
			}
		}
	}
	return 0, 0, false
}

func (m *swigluTailMatcher) matchGateBranch(gateSlot uint32) (uint32, bool, float64, bool) {
	cur := m.walkForward(gateSlot, false, 0, 0)
	hasClamp, limit := false, 0.0
	if u := m.soleConsumer(cur); u != nil && sameValidShape(m.g.meta(cur), m.g.meta(u.outputs[0]), true) {
		if hasMin, _, hasMax, maxVal, isClamp := parseClampBounds(u.op, cur); isClamp {
			if hasMin || !hasMax || maxVal <= 0 {
				return 0, false, 0, false
			}
			hasClamp, limit = true, maxVal
			m.matched = append(m.matched, u)
			cur = m.walkForward(u.outputs[0], false, 0, 0)
		}
	}
	silu := m.soleConsumer(cur)
	if silu == nil || !sameValidShape(m.g.meta(cur), m.g.meta(silu.outputs[0]), true) {
		return 0, false, 0, false
	}
	sb, ok := bindOp(silu.op, "aten.silu.default", 0, "self")
	if !ok {
		return 0, false, 0, false
	}
	if sIn, okS := argSlot(sb[0]); !okS || sIn != cur {
		return 0, false, 0, false
	}
	m.matched = append(m.matched, silu)
	return m.walkForward(silu.outputs[0], false, 0, 0), hasClamp, limit, true
}

func (m *swigluTailMatcher) matchUpBranch(upSlot uint32) (uint32, bool, float64, bool) {
	cur := m.walkForward(upSlot, false, 0, 0)
	u := m.soleConsumer(cur)
	if u == nil || !sameValidShape(m.g.meta(cur), m.g.meta(u.outputs[0]), true) {
		return cur, false, 0, true
	}
	hasMin, minVal, hasMax, maxVal, isClamp := parseClampBounds(u.op, cur)
	if !isClamp {
		return cur, false, 0, true
	}
	cur, m.matched = u.outputs[0], append(m.matched, u)
	if !hasMin || !hasMax {
		cur = m.walkForward(cur, false, 0, 0)
		u2 := m.soleConsumer(cur)
		if u2 == nil || !sameValidShape(m.g.meta(cur), m.g.meta(u2.outputs[0]), true) {
			return 0, false, 0, false
		}
		hasMin2, minVal2, hasMax2, maxVal2, isClamp2 := parseClampBounds(u2.op, cur)
		if !isClamp2 || (hasMin && hasMin2) || (hasMax && hasMax2) {
			return 0, false, 0, false
		}
		if hasMin2 {
			hasMin, minVal = true, minVal2
		}
		if hasMax2 {
			hasMax, maxVal = true, maxVal2
		}
		cur, m.matched = u2.outputs[0], append(m.matched, u2)
	}
	if !hasMin || !hasMax || maxVal <= 0 || minVal != -maxVal {
		return 0, false, 0, false
	}
	return m.walkForward(cur, false, 0, 0), true, maxVal, true
}

func (m *swigluTailMatcher) matchMulAndOutput(actCur, upCur uint32, halfShape, wantShape []int64) (uint32, bool) {
	mulNode := m.soleConsumer(actCur)
	if mulNode == nil || mulNode != m.soleConsumer(upCur) {
		return 0, false
	}
	mb, ok := bindOp(mulNode.op, "aten.mul.Tensor", 0, "self", "other")
	if !ok {
		return 0, false
	}
	lhs, okL := argSlot(mb[0])
	rhs, okR := argSlot(mb[1])
	if !okL || !okR || !((lhs == actCur && rhs == upCur) || (lhs == upCur && rhs == actCur)) {
		return 0, false
	}
	wantDtype := m.baseDtype
	if m.g.meta(actCur).GetDtype() == "float32" || m.g.meta(upCur).GetDtype() == "float32" {
		wantDtype = "float32"
	}
	outSlot := mulNode.outputs[0]
	if !metaMatches(m.g.meta(outSlot), halfShape, wantDtype) {
		return 0, false
	}
	m.matched = append(m.matched, mulNode)
	if wantDtype != m.baseDtype {
		outSlot = m.walkForward(outSlot, false, 0, 0)
		c := m.soleConsumer(outSlot)
		if c == nil {
			return 0, false
		}
		if src, okC := parsePureCast(c.op); !okC || src != outSlot || !metaMatches(m.g.meta(c.outputs[0]), halfShape, m.baseDtype) {
			return 0, false
		}
		outSlot, m.matched = c.outputs[0], append(m.matched, c)
	}
	if !slices.Equal(m.g.meta(outSlot).GetShape(), wantShape) {
		if v := m.soleConsumer(outSlot); v != nil && v.op.GetOp() != "aten.expand.default" {
			if src, okV := m.g.matchTransparentStep(v.op, v.outputs[0], peelShapeOps); okV && src == outSlot &&
				metaMatches(m.g.meta(v.outputs[0]), wantShape, m.baseDtype) {
				outSlot, m.matched = v.outputs[0], append(m.matched, v)
			}
		}
	}
	return outSlot, true
}

func isSameOrWideningF32(baseDtype, src, dst string) bool {
	return (src == baseDtype && (dst == baseDtype || dst == "float32")) || (src == "float32" && dst == "float32")
}

func parseClampBounds(op *pb.FunctionOp, inSlot uint32) (hasMin bool, minVal float64, hasMax bool, maxVal float64, ok bool) {
	switch name := op.GetOp(); name {
	case "aten.clamp.default":
		b, okB := bindOp(op, name, 0, "self", "min", "max")
		if !okB {
			return false, 0, false, 0, false
		}
		if s, okS := argSlot(b[0]); !okS || s != inSlot {
			return false, 0, false, 0, false
		}
		if !isNoneArg(b[1]) {
			if minVal, hasMin = argFiniteFloat(b[1]); !hasMin {
				return false, 0, false, 0, false
			}
		}
		if !isNoneArg(b[2]) {
			if maxVal, hasMax = argFiniteFloat(b[2]); !hasMax {
				return false, 0, false, 0, false
			}
		}
		return hasMin, minVal, hasMax, maxVal, hasMin || hasMax
	case "aten.clamp_max.default", "aten.clamp_min.default":
		param := "max"
		if name == "aten.clamp_min.default" {
			param = "min"
		}
		b, okB := bindOp(op, name, 0, "self", param)
		if !okB {
			return false, 0, false, 0, false
		}
		s, okS := argSlot(b[0])
		v, okV := argFiniteFloat(b[1])
		if !okS || s != inSlot || !okV {
			return false, 0, false, 0, false
		}
		if param == "min" {
			return true, v, false, 0, true
		}
		return false, 0, true, v, true
	}
	return false, 0, false, 0, false
}
