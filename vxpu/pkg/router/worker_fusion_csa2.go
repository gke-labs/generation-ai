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
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	csa2AttentionRuleName   = "csa2_attention"
	csa2AttentionCatalogOp  = "vxpu::csa2_attention"
	csa2AttentionWorkerOp   = "vxpu.csa2_attention.default"
	csa2AttentionMaxHeadDim = 256
)

// +ssa:rule=csa2_attention,catalog=vxpu::csa2_attention,pure=vxpu.csa2_attention.default,anchor=Div
type csa2AttentionMatch struct {
	// Div is the root normalization division node (pv / denom).
	Div *ssaNode `ssa:"root,op=aten.div.Tensor"`
	// PV is the value-weighted sum tensor [B, S, H, D].
	PV uint32 `ssa:"arg=Div.0:self,dtype=float32,rank=4"`
	// Denom is the sink-augmented softmax denominator [B, S, H, 1].
	Denom uint32 `ssa:"arg=Div.1:other,dtype=float32,rank=4"`
	// Out is the float32 division output [B, S, H, D].
	Out uint32 `ssa:"out=Div.0,dtype=float32,shape=$PV"`
}

type csa2Matcher struct {
	g     *ssaGraph
	at    *ssaNode
	nodes []*ssaNode
}

func (c *csa2Matcher) strip(slot uint32, mode ssaPeelMode) uint32 {
	base, extra := c.g.stripTransparent(slot, c.at, mode)
	c.nodes = append(c.nodes, extra...)
	return base
}

func (c *csa2Matcher) prod(slot uint32) *ssaNode {
	if p := c.g.producer(slot); c.g.noBarrierBetween(p, c.at) {
		return p
	}
	return nil
}

func (c *csa2Matcher) bind(slot uint32, opName string, params ...string) (*ssaNode, []*pb.OpArg, bool) {
	if p := c.prod(c.strip(slot, peelAliases)); p != nil {
		if b, ok := bindOp(p.op, opName, 0, params...); ok {
			return p, b, true
		}
	}
	return nil, nil, false
}

func isCSA2RowMajorView(op *pb.FunctionOp) bool {
	name := op.GetOp()
	return op.GetUnpackOutputs() == 0 && len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0 && isIntSeqArg(op.GetArgs()[1]) &&
		(name == "aten.view.default" || name == "aten.reshape.default" || name == "aten._unsafe_view.default")
}

func (c *csa2Matcher) peelView(slot uint32, mode ssaPeelMode, wantShape []int64, dtype string) (uint32, bool) {
	if p := c.prod(c.strip(slot, mode)); p != nil && isCSA2RowMajorView(p.op) {
		if src, ok := argSlot(p.op.GetArgs()[0]); ok && (wantShape == nil || metaMatches(c.g.meta(src), wantShape, dtype)) {
			c.nodes = append(c.nodes, p)
			return src, true
		}
	}
	return 0, false
}

func (c *csa2Matcher) peelExpand(slot uint32, wantShape []int64, dtype string) uint32 {
	if p, eb, ok := c.bind(slot, "aten.expand.default", "self", "size", "implicit"); ok {
		if src, okS := argSlot(eb[0]); okS && metaMatches(c.g.meta(src), wantShape, dtype) {
			c.nodes = append(c.nodes, p)
			return c.strip(src, peelAliases)
		}
	}
	return c.strip(slot, peelAliases)
}

func (c *csa2Matcher) peelCast(slot uint32) uint32 {
	cur := c.strip(slot, peelAliases)
	if p := c.prod(cur); p != nil && p.op.GetUnpackOutputs() == 0 {
		if src, ok := parsePureCast(p.op); ok && sameValidShape(c.g.meta(src), c.g.meta(cur), false) && fusedAddRMSNormDtypes[canonicalDtype(c.g.meta(src).GetDtype())] {
			c.nodes = append(c.nodes, p)
			return c.strip(src, peelAliases)
		}
	}
	return cur
}

func (c *csa2Matcher) tryCommutative(a, d uint32, fn func(x, y uint32) bool) bool {
	for _, pair := range [2][2]uint32{{a, d}, {d, a}} {
		saved := len(c.nodes)
		if fn(pair[0], pair[1]) {
			return true
		}
		c.nodes = c.nodes[:saved]
	}
	return false
}

func (m *csa2AttentionMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	if _, ok := bindOp(m.Div.op, "aten.div.Tensor", 0, "self", "other"); !ok {
		return false
	}
	ps := g.meta(m.PV).GetShape()
	b, s, h, d := ps[0], ps[1], ps[2], ps[3]
	if h <= 0 || d <= 0 || d > csa2AttentionMaxHeadDim || !metaMatches(g.meta(m.Denom), []int64{b, s, h, 1}, "float32") {
		return false
	}
	c := csa2Matcher{g: g, at: m.Div, nodes: slices.Clone(rw.matched)}
	pSlot, scoresRaw, validSlot, sinkSlot, scale, tLen, ok := c.matchSoftmaxCore(m.Denom, b, s, h)
	if !ok {
		return false
	}
	qF, qkRowsF, ok1 := c.matchMatmul(scoresRaw, b, s, h, d, tLen, true)
	pvP, pvRowsF, ok2 := c.matchMatmul(m.PV, b, s, h, tLen, d, false)
	if !ok1 || !ok2 || c.strip(pSlot, peelAliases) != c.strip(pvP, peelAliases) {
		return false
	}
	qSlot, rowsSlot := c.peelCast(qF), c.peelCast(qkRowsF)
	outDtype := canonicalDtype(g.meta(qSlot).GetDtype())
	if rowsSlot != c.peelCast(pvRowsF) || !fusedAddRMSNormDtypes[outDtype] || canonicalDtype(g.meta(rowsSlot).GetDtype()) != outDtype {
		return false
	}
	outNode, outSlot := m.Div, m.Out
	if slotPrivate(g, m.Out) {
		if u := g.uses(m.Out)[0]; g.noBarrierBetween(u, m.Div) && u.op.GetUnpackOutputs() == 0 {
			if src, okC := parsePureCast(u.op); okC && src == m.Out && sameValidShape(g.meta(m.Out), g.meta(u.outputs[0]), false) && canonicalDtype(g.meta(u.outputs[0]).GetDtype()) == outDtype {
				outNode, outSlot, c.nodes = u, u.outputs[0], append(c.nodes, u)
			}
		}
	}
	if canonicalDtype(g.meta(outSlot).GetDtype()) != outDtype || !allIntermediatesPrivate(g, c.nodes, outNode) ||
		slices.ContainsFunc([]uint32{qSlot, rowsSlot, validSlot, sinkSlot}, func(in uint32) bool { return !g.definedBefore(in, m.Div) }) {
		return false
	}
	rw.matched = c.nodes
	fused := rw.emit(&pb.FunctionOp{
		Op:           csa2AttentionWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(qSlot), opSlotArg(rowsSlot), opSlotArg(validSlot), opSlotArg(sinkSlot), {Kind: &pb.OpArg_FloatVal{FloatVal: scale}}},
		ProvenanceId: firstProvenance(rw.matched...),
	}, &pb.SlotMeta{Dtype: outDtype, Shape: []int64{b, s, h, d}})[0]
	rw.replaceSlot(outSlot, fused)
	return true
}

func (c *csa2Matcher) matchSoftmaxCore(denom uint32, b, s, h int64) (pSlot, scoresRaw, validSlot, sinkSlot uint32, scale float64, tLen int64, ok bool) {
	addNode := c.prod(c.strip(denom, peelAliases))
	if addNode == nil {
		return
	}
	a, d, okAdd := matchResidualAdd(addNode.op)
	if !okAdd {
		return
	}
	c.nodes = append(c.nodes, addNode)
	var sinkExp, smaxExp uint32
	if !c.tryCommutative(a, d, func(x, y uint32) bool {
		if pS, t, okS := c.matchReduceLast(x, "aten.sum.dim_IntList", b, s, h); okS {
			if sk, sm, okE := c.matchExpSub(y, nil, []int64{b, s, h, 1}); okE {
				pSlot, sinkExp, smaxExp, tLen = pS, sk, sm, t
				return true
			}
		}
		return false
	}) {
		return
	}
	scoresSlot, smaxP, okExp := c.matchExpSub(pSlot, []int64{b, s, h, tLen}, []int64{b, s, h, 1})
	smaxSlot := c.strip(smaxExp, peelAliases)
	if !okExp || smaxSlot != c.strip(smaxP, peelAliases) {
		return
	}
	scoresMax, sinkMax, okMax := c.matchSmax(smaxSlot, b, s, h, tLen)
	scoresBase := c.strip(scoresSlot, peelAliases)
	if !okMax || scoresBase != c.strip(scoresMax, peelAliases) {
		return
	}
	sinkSlot, ok1 := c.matchSink(sinkExp, h)
	sinkSlot2, ok2 := c.matchSink(sinkMax, h)
	mfNode, mb, okMF := c.bind(scoresBase, "aten.masked_fill.Scalar", "self", "mask", "value")
	if !ok1 || !ok2 || sinkSlot != sinkSlot2 || !okMF {
		return
	}
	scScaled, okSelf := argSlot(mb[0])
	maskSlot, okMask := argSlot(mb[1])
	fv, okF := mb[2].GetKind().(*pb.OpArg_FloatVal)
	if !okSelf || !okMask || !okF || !math.IsInf(fv.FloatVal, -1) || !metaMatches(c.g.meta(scScaled), []int64{b, s, h, tLen}, "float32") {
		return
	}
	c.nodes = append(c.nodes, mfNode)
	if validSlot, ok = c.matchValidMask(maskSlot, b, s, tLen); !ok {
		return
	}
	scoresRaw, scale, ok = c.matchScale(scScaled, []int64{b, s, h, tLen})
	return
}

func (c *csa2Matcher) matchReduceLast(slot uint32, opName string, b, s, h int64) (uint32, int64, bool) {
	params := []string{"self", "dim", "keepdim"}
	if opName == "aten.sum.dim_IntList" {
		params = append(params, "dtype")
	}
	n, args, ok := c.bind(slot, opName, params...)
	if !ok || (len(args) == 4 && !isNoneArg(args[3]) && canonicalDtype(args[3].GetDtypeVal()) != "float32") {
		return 0, 0, false
	}
	src, okS := argSlot(args[0])
	dim, okD := argSingleIntSeq(args[1])
	kd, okK := argBool(args[2])
	sm := c.g.meta(src)
	if !okS || !okD || !isLastDim(dim, 4) || !okK || !kd || sm == nil || canonicalDtype(sm.GetDtype()) != "float32" || len(sm.GetShape()) != 4 {
		return 0, 0, false
	}
	if sh := sm.GetShape(); sh[0] == b && sh[1] == s && sh[2] == h && sh[3] > 0 {
		c.nodes = append(c.nodes, n)
		return src, sh[3], true
	}
	return 0, 0, false
}

func (c *csa2Matcher) matchExpSub(slot uint32, lhsShape, rhsShape []int64) (uint32, uint32, bool) {
	expNode, eb, ok := c.bind(slot, "aten.exp.default", "self")
	if !ok {
		return 0, 0, false
	}
	expIn, okS := argSlot(eb[0])
	if !okS {
		return 0, 0, false
	}
	subNode, sb, okSub := c.bind(expIn, "aten.sub.Tensor", "self", "other", "alpha")
	if !okSub || (!isNoneArg(sb[2]) && func() bool { v, okA := argFiniteFloat(sb[2]); return !okA || v != 1 }()) {
		return 0, 0, false
	}
	lhs, okL := argSlot(sb[0])
	rhs, okR := argSlot(sb[1])
	if !okL || !okR || !metaMatches(c.g.meta(rhs), rhsShape, "float32") || (lhsShape != nil && !metaMatches(c.g.meta(lhs), lhsShape, "float32")) {
		return 0, 0, false
	}
	c.nodes = append(c.nodes, expNode, subNode)
	return lhs, rhs, true
}

func (c *csa2Matcher) matchSmax(slot uint32, b, s, h, tLen int64) (sc, sink uint32, ok bool) {
	n, mb, okB := c.bind(slot, "aten.maximum.default", "self", "other")
	if !okB {
		return
	}
	a, okA := argSlot(mb[0])
	d, okD := argSlot(mb[1])
	if !okA || !okD {
		return
	}
	c.nodes = append(c.nodes, n)
	ok = c.tryCommutative(a, d, func(x, y uint32) bool {
		if s0, t, okR := c.matchReduceLast(x, "aten.amax.default", b, s, h); okR && t == tLen {
			sc, sink = s0, y
			return true
		}
		return false
	})
	return
}

func (c *csa2Matcher) matchSink(slot uint32, h int64) (uint32, bool) {
	cur := c.peelExpand(slot, []int64{1, 1, h, 1}, "float32")
	if !metaMatches(c.g.meta(cur), []int64{1, 1, h, 1}, "float32") {
		return 0, false
	}
	for range 4 {
		if metaMatches(c.g.meta(cur), []int64{h}, "float32") {
			s := c.peelCast(cur)
			return s, fusedAddRMSNormDtypes[canonicalDtype(c.g.meta(s).GetDtype())]
		}
		p := c.prod(cur)
		if p == nil || p.op.GetOp() == "aten.expand.default" {
			return 0, false
		}
		src, ok := c.g.matchTransparentStep(p.op, cur, peelAliases|peelShapeOps)
		if !ok {
			return 0, false
		}
		c.nodes, cur = append(c.nodes, p), src
	}
	return 0, false
}

func (c *csa2Matcher) matchValidMask(slot uint32, b, s, tLen int64) (uint32, bool) {
	cur := c.peelExpand(slot, []int64{b, s, 1, tLen}, "bool")
	if !metaMatches(c.g.meta(cur), []int64{b, s, 1, tLen}, "bool") {
		return 0, false
	}
	var notSeen, unsqSeen bool
	for range 2 {
		p := c.prod(c.strip(cur, peelAliases))
		if p == nil {
			return 0, false
		}
		switch op := p.op.GetOp(); {
		case !notSeen && (op == "aten.logical_not.default" || op == "aten.bitwise_not.default"):
			nb, ok := bindOp(p.op, op, 0, "self")
			if !ok {
				return 0, false
			}
			in, okS := argSlot(nb[0])
			if !okS || !sameValidShape(c.g.meta(in), c.g.meta(p.outputs[0]), true) {
				return 0, false
			}
			notSeen, cur, c.nodes = true, in, append(c.nodes, p)
		case !unsqSeen && isCSA2RowMajorView(p.op):
			in, okS := argSlot(p.op.GetArgs()[0])
			if !okS || !metaMatches(c.g.meta(in), []int64{b, s, tLen}, "bool") {
				return 0, false
			}
			unsqSeen, cur, c.nodes = true, in, append(c.nodes, p)
		case !unsqSeen && op == "aten.unsqueeze.default":
			ub, ok := bindOp(p.op, op, 0, "self", "dim")
			if !ok {
				return 0, false
			}
			in, okS := argSlot(ub[0])
			if dim, okD := argNormDim(ub[1], 4); !okS || !okD || dim != 2 || !metaMatches(c.g.meta(in), []int64{b, s, tLen}, "bool") {
				return 0, false
			}
			unsqSeen, cur, c.nodes = true, in, append(c.nodes, p)
		default:
			return 0, false
		}
	}
	return cur, notSeen && unsqSeen
}

func (c *csa2Matcher) matchScale(slot uint32, wantShape []int64) (uint32, float64, bool) {
	n := c.prod(c.strip(slot, peelAliases))
	if n == nil || (n.op.GetOp() != "aten.mul.Scalar" && n.op.GetOp() != "aten.mul.Tensor") {
		return 0, 0, false
	}
	mb, ok := bindOp(n.op, n.op.GetOp(), 0, "self", "other")
	if !ok {
		return 0, 0, false
	}
	isTensor := n.op.GetOp() == "aten.mul.Tensor"
	pairs := [][2]*pb.OpArg{{mb[0], mb[1]}}
	if isTensor {
		pairs = append(pairs, [2]*pb.OpArg{mb[1], mb[0]})
	}
	isFloat := func(dt string) bool { d := canonicalDtype(dt); return d == "float32" || d == "float64" }
	for _, pair := range pairs {
		src, okS := argSlot(pair[0])
		if !okS || !metaMatches(c.g.meta(src), wantShape, "float32") {
			continue
		}
		if v, okF := argFiniteFloat(pair[1]); okF && v > 0 {
			c.nodes = append(c.nodes, n)
			return src, v, true
		}
		s0, okA := argSlot(pair[1])
		if !isTensor || !okA {
			continue
		}
		sm := c.g.meta(s0)
		if sm == nil || len(sm.GetShape()) != 0 || !isFloat(sm.GetDtype()) {
			continue
		}
		p, sb, okB := c.bind(s0, "aten.scalar_tensor.default", "s", "dtype", "layout", "device", "pin_memory")
		if !okB || (!isNoneArg(sb[1]) && (!isKind[*pb.OpArg_DtypeVal](sb[1]) || !isFloat(sb[1].GetDtypeVal()) || canonicalDtype(sb[1].GetDtypeVal()) != canonicalDtype(sm.GetDtype()))) {
			continue
		}
		if v, okF := argFiniteFloat(sb[0]); okF && v > 0 {
			c.nodes = append(c.nodes, n, p)
			return src, v, true
		}
	}
	return 0, 0, false
}

func (c *csa2Matcher) matchMatmul(slot uint32, b, s, m, k, n int64, transB bool) (uint32, uint32, bool) {
	lhsShape, rhsShape := []int64{b, s, m, k}, []int64{b, s, k, n}
	if transB {
		rhsShape = []int64{b, s, n, k}
	}
	base := c.strip(slot, peelCopies)
	if prod := c.prod(base); prod != nil && prod.op.GetOp() == "aten.einsum.default" {
		return c.matchEinsum(prod, lhsShape, rhsShape, transB)
	}
	bmmOut, okV := c.peelBMMOutput(base, b, s, m, n)
	if !okV {
		return 0, 0, false
	}
	bmmNode, bb, okBMM := c.bind(bmmOut, "aten.bmm.default", "self", "mat2")
	if !okBMM {
		return 0, 0, false
	}
	lhsIn, okL := argSlot(bb[0])
	rhsIn, okR := argSlot(bb[1])
	if !okL || !okR || !metaMatches(c.g.meta(lhsIn), []int64{b * s, m, k}, "float32") || !metaMatches(c.g.meta(rhsIn), []int64{b * s, k, n}, "float32") {
		return 0, 0, false
	}
	c.nodes = append(c.nodes, bmmNode)
	lhsPre, okLV := c.peelView(lhsIn, peelCopies, nil, "")
	rhsPre, okRV := c.peelView(rhsIn, peelCopies, nil, "")
	if !okLV || !okRV {
		return 0, 0, false
	}
	lhs, okLH := c.tracePermChain(lhsPre, lhsShape, false)
	rhs, okRH := c.tracePermChain(rhsPre, rhsShape, transB)
	return lhs, rhs, okLH && okRH
}

// peelBMMOutput peels either a direct view or a view-permute-view wrapper back
// to the [b*s, m, n] bmm output. It verifies that any intermediate permute
// preserves the relative order of non-unit axes.
func (c *csa2Matcher) peelBMMOutput(slot uint32, b, s, m, n int64) (uint32, bool) {
	saved, bmmShape := len(c.nodes), []int64{b * s, m, n}
	outerSrc, ok := c.peelView(slot, peelCopies, nil, "")
	if !ok {
		c.nodes = c.nodes[:saved]
		return 0, false
	}
	if metaMatches(c.g.meta(outerSrc), bmmShape, "float32") {
		return outerSrc, true
	}
	var chain []*ssaNode
	for cur, step := outerSrc, 0; step < 8; step++ {
		cur = c.strip(cur, peelCopies)
		if vm := c.g.meta(cur); vm != nil && canonicalDtype(vm.GetDtype()) == "float32" && len(vm.GetShape()) > 0 &&
			!slices.ContainsFunc(vm.GetShape(), func(d int64) bool { return d < 0 }) {
			if len(chain) > 0 && metaMatches(vm, bmmShape, "float32") && verifyCSA2Perm(chain, vm.GetShape(), false) {
				c.nodes = append(c.nodes, chain...)
				return cur, true
			}
			if bmmOut, okV := c.peelView(cur, peelCopies, bmmShape, "float32"); okV {
				if verifyCSA2Perm(chain, vm.GetShape(), false) {
					c.nodes = append(c.nodes, chain...)
					return bmmOut, true
				}
				break
			}
		}
		p, src, okP := c.stepPermProd(cur)
		if !okP {
			break
		}
		chain, cur = append(chain, p), src
	}
	c.nodes = c.nodes[:saved]
	return 0, false
}

func (c *csa2Matcher) stepPermProd(cur uint32) (*ssaNode, uint32, bool) {
	p := c.prod(cur)
	if p == nil || p.op.GetUnpackOutputs() != 0 {
		return nil, 0, false
	}
	if op := p.op.GetOp(); op != "aten.permute.default" && op != "aten.transpose.int" && op != "aten.unsqueeze.default" {
		return nil, 0, false
	}
	src, ok := firstSlotArg(p.op)
	return p, src, ok
}

func (c *csa2Matcher) matchEinsum(prod *ssaNode, lhsShape, rhsShape []int64, transB bool) (uint32, uint32, bool) {
	eb, ok := bindOp(prod.op, "aten.einsum.default", 0, "equation", "tensors", "path")
	if !ok || !isKind[*pb.OpArg_StringVal](eb[0]) {
		return 0, 0, false
	}
	eq := strings.ReplaceAll(eb[0].GetStringVal(), " ", "")
	items := eb[1].GetSequenceVal().GetItems()
	if len(items) != 2 || len(eq) != 15 || eq[4] != ',' || eq[9:11] != "->" {
		return 0, 0, false
	}
	ch := [5]byte{eq[11], eq[12], eq[13], eq[14], eq[3]}
	for i, chb := range ch {
		if !((chb >= 'a' && chb <= 'z') || (chb >= 'A' && chb <= 'Z')) || slices.Contains(ch[i+1:], chb) {
			return 0, 0, false
		}
	}
	k, n := ch[4], ch[3]
	if transB {
		k, n = n, k
	}
	lhs, okL := argSlot(items[0])
	rhs, okR := argSlot(items[1])
	if eq[:4] != string([]byte{ch[0], ch[1], ch[2], ch[4]}) || eq[5:9] != string([]byte{ch[0], ch[1], k, n}) ||
		!okL || !okR || !metaMatches(c.g.meta(lhs), lhsShape, "float32") || !metaMatches(c.g.meta(rhs), rhsShape, "float32") {
		return 0, 0, false
	}
	c.nodes = append(c.nodes, prod)
	return lhs, rhs, true
}

// tracePermChain walks back through permute, transpose, unsqueeze, and copy
// ops to a 4D float32 tensor with srcShape. It verifies that non-unit axes
// preserve the forward order [0, 1, 2, 3], or [0, 1, 3, 2] when transLast is true.
func (c *csa2Matcher) tracePermChain(slot uint32, srcShape []int64, transLast bool) (uint32, bool) {
	var chain []*ssaNode
	for cur, step := slot, 0; step < 8; step++ {
		cur = c.strip(cur, peelCopies)
		if metaMatches(c.g.meta(cur), srcShape, "float32") && verifyCSA2Perm(chain, srcShape, transLast) {
			c.nodes = append(c.nodes, chain...)
			return cur, true
		}
		p, src, ok := c.stepPermProd(cur)
		if !ok {
			return 0, false
		}
		chain, cur = append(chain, p), src
	}
	return 0, false
}

func verifyCSA2Perm(chain []*ssaNode, srcShape []int64, transLast bool) bool {
	n := len(srcShape)
	if n == 0 || (transLast && n < 2) {
		return false
	}
	axes, want := make([]int, n), make([]int, n)
	for i := range n {
		axes[i], want[i] = i, i
	}
	if transLast {
		want[n-2], want[n-1] = n-1, n-2
	}
	for i := len(chain) - 1; i >= 0; i-- {
		var ok bool
		if axes, ok = stepCSA2Perm(chain[i].op, axes); !ok {
			return false
		}
	}
	isUnit := func(a int) bool { return a < 0 || srcShape[a] == 1 }
	return slices.Equal(slices.DeleteFunc(axes, isUnit), slices.DeleteFunc(want, isUnit))
}

func stepCSA2Perm(op *pb.FunctionOp, axes []int) ([]int, bool) {
	switch name := op.GetOp(); name {
	case "aten.permute.default":
		b, ok := bindOp(op, name, 0, "self", "dims")
		if !ok {
			return nil, false
		}
		perm, okP := argIntSeq(b[1])
		if !okP || len(perm) != len(axes) {
			return nil, false
		}
		next, seen := make([]int, len(axes)), make([]bool, len(axes))
		for j, raw := range perm {
			d := normDim(raw, len(axes))
			if d < 0 || d >= len(axes) || seen[d] {
				return nil, false
			}
			seen[d], next[j] = true, axes[d]
		}
		return next, true
	case "aten.transpose.int":
		if b, ok := bindOp(op, name, 0, "self", "dim0", "dim1"); ok {
			d0, ok0 := argNormDim(b[1], len(axes))
			if d1, ok1 := argNormDim(b[2], len(axes)); ok0 && ok1 {
				axes[d0], axes[d1] = axes[d1], axes[d0]
				return axes, true
			}
		}
	case "aten.unsqueeze.default":
		if b, ok := bindOp(op, name, 0, "self", "dim"); ok {
			if d, okD := argNormDim(b[1], len(axes)+1); okD {
				return slices.Insert(axes, d, -1), true
			}
		}
	}
	return nil, false
}

func allIntermediatesPrivate(g *ssaGraph, matched []*ssaNode, outNode *ssaNode) bool {
	inSet := make(map[int]bool, len(matched))
	for _, n := range matched {
		inSet[n.idx] = true
	}
	for _, n := range matched {
		if n == outNode {
			continue
		}
		for _, out := range n.outputs {
			if g.isGraphOutput(out) || slices.ContainsFunc(g.slots[out].uses, func(u int) bool { return !inSet[u] }) {
				return false
			}
		}
	}
	return true
}
