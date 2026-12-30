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
	fusedQKRopeRuleName  = "fused_qk_rope"
	fusedQKRopeCatalogOp = "vxpu::fused_qk_rope"
	fusedQKRopeWorkerOp  = "vxpu.fused_qk_rope.default"
	fusedQKRopeMaxDim    = 4096
)

var (
	fusedQKRopeTermOps = []string{
		"aten.add.Tensor", "aten.cat.default", "aten._to_copy.default",
		"aten.to.dtype", "aten.flatten.using_ints", "aten.reshape.default", "aten.view.default",
	}
	fusedQKRopeExtraTraverse = map[string]bool{
		"aten._to_copy.default": true, "aten.to.dtype": true,
		"aten.add.Tensor": true, "aten.sub.Tensor": true,
		"aten.stack.default": true, "aten.flatten.using_ints": true,
	}
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: fusedQKRopeRuleName, catalogOp: fusedQKRopeCatalogOp,
		opNames: fusedQKRopeTermOps, pureOps: []string{fusedQKRopeWorkerOp},
		match: matchFusedQKRope,
	})
}

type qkRopeBranch struct {
	// term is the terminal SSA node producing the rotated branch output.
	term *ssaNode
	// xSlot is the unrotated input slot ([B, H, S, D], [B, S, H, D], or 3D [B, S, D]).
	xSlot uint32
	// cosSlot is the resolved base cosine slot shared with the partner branch.
	cosSlot uint32
	// sinSlot is the resolved base sine slot shared with the partner branch.
	sinSlot uint32
	// b, s, d, r are batch, sequence, head dim, and rotary dim.
	b, s, d, r int64
	// unsqueezeDim is 1 for [B, H, S, D] or 2 for [B, S, H, D].
	unsqueezeDim int64
	// rank3 is true for 3D [B, S, D] DeepSeek-V4.1 MQA KV branches.
	rank3 bool
	// interleaved is true for DeepSeek-V4.1 interleaved pairs and false for rotate-half.
	interleaved bool
	// tail is true when partial RoPE rotates trailing channels instead of leading channels.
	tail bool
	// branchNodes holds branch-private SSA nodes (excluding shared cos/sin views).
	branchNodes []*ssaNode
	// cosSinNodes holds peeled cos/sin view or cast nodes that may be shared across layers.
	cosSinNodes []*ssaNode
}

func (b qkRopeBranch) cosWidth() int64 {
	if b.interleaved {
		return b.r / 2
	}
	return b.r
}

func matchFusedQKRope(g *ssaGraph, term *ssaNode) *ssaRewrite {
	for _, layout := range [2]int64{1, 2} {
		q, ok := parseQKRopeBranch(g, term, layout)
		if !ok || !allIntermediatesPrivate(g, q.branchNodes, q.term) {
			continue
		}
		qDtype, cosSeed := g.meta(q.xSlot).GetDtype(), q.cosSlot
		if base2D, _, ok2 := peelCos2D(g, cosSeed, q.term, q.s, q.cosWidth(), g.meta(cosSeed).GetDtype()); ok2 {
			cosSeed = base2D
		}
		for _, kTerm := range findCosRopeTerms(g, cosSeed, q.term, fusedQKRopeExtraTraverse, fusedQKRopeTermOps) {
			k, okK := parseQKRopeBranch(g, kTerm, q.unsqueezeDim)
			if !okK || k.interleaved != q.interleaved || k.tail != q.tail ||
				k.b != q.b || k.s != q.s || k.d != q.d || k.r != q.r ||
				g.meta(k.xSlot).GetDtype() != qDtype || !allIntermediatesPrivate(g, k.branchNodes, k.term) {
				continue
			}
			cosSlot, sinSlot, extraCos, okCS := alignSharedCosSin(g, q, k)
			if !okCS {
				continue
			}
			allBranch := slices.Concat(q.branchNodes, k.branchNodes)
			if hasInternalInput(g, allBranch, q.xSlot, k.xSlot, cosSlot, sinSlot) {
				continue
			}
			if anchor := pickQKRopeAnchor(g, q.term, k.term, min(q.term.idx, k.term.idx), q.xSlot, k.xSlot, cosSlot, sinSlot); anchor != nil {
				return emitFusedQKRope(g, anchor, q, k, cosSlot, sinSlot, slices.Concat(allBranch, q.cosSinNodes, k.cosSinNodes, extraCos))
			}
		}
	}
	return nil
}

func alignSharedCosSin(g *ssaGraph, q, k qkRopeBranch) (uint32, uint32, []*ssaNode, bool) {
	cw := q.cosWidth()
	norm2D := func(slot uint32, at *ssaNode) (uint32, *ssaNode) {
		if src, n, ok := peelCos2D(g, slot, at, q.s, cw, g.meta(slot).GetDtype()); ok {
			return src, n
		}
		return slot, nil
	}
	qc, qcn := norm2D(q.cosSlot, q.term)
	kc, kcn := norm2D(k.cosSlot, k.term)
	qs, qsn := norm2D(q.sinSlot, q.term)
	ks, ksn := norm2D(k.sinSlot, k.term)
	if qc == kc && qs == ks && metaMatches(g.meta(qc), g.meta(qs).GetShape(), g.meta(qs).GetDtype()) {
		var extra []*ssaNode
		for _, n := range []*ssaNode{qcn, kcn, qsn, ksn} {
			if n != nil {
				extra = append(extra, n)
			}
		}
		return qc, qs, extra, true
	}
	return q.cosSlot, q.sinSlot, nil, q.cosSlot == k.cosSlot && q.sinSlot == k.sinSlot
}

func peelCos2D(g *ssaGraph, slot uint32, at *ssaNode, s, c int64, dtype string) (uint32, *ssaNode, bool) {
	p := g.producer(slot)
	if !metaMatches(g.meta(slot), []int64{1, s, c}, dtype) || !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	if a, ok := bindOp(p.op, "aten.unsqueeze.default", 0, "self", "dim"); ok {
		src, okS := argSlot(a[0])
		dim, okD := argNormDim(a[1], 3)
		return src, p, okS && okD && dim == 0 && metaMatches(g.meta(src), []int64{s, c}, dtype)
	}
	src, ok := parseSimpleView(p.op)
	return src, p, ok && metaMatches(g.meta(src), []int64{s, c}, dtype)
}

func emitFusedQKRope(g *ssaGraph, anchor *ssaNode, q, k qkRopeBranch, cosSlot, sinSlot uint32, matched []*ssaNode) *ssaRewrite {
	rw, prov := g.newRewrite(anchor, matched...), firstProvenance(q.term, k.term)
	dim2 := func() *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: 2}} }
	wrapIn := func(b qkRopeBranch) (uint32, *pb.SlotMeta) {
		m := g.meta(b.xSlot)
		if !b.rank3 {
			return b.xSlot, m
		}
		m4 := &pb.SlotMeta{Dtype: m.GetDtype(), Shape: []int64{b.b, b.s, 1, b.d}}
		return rw.emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(b.xSlot), dim2()}, ProvenanceId: prov}, m4)[0], m4
	}
	qIn, qMeta4 := wrapIn(q)
	kIn, kMeta4 := wrapIn(k)
	outs := rw.emit(&pb.FunctionOp{
		Op: fusedQKRopeWorkerOp, UnpackOutputs: 2, ProvenanceId: prov,
		Args: []*pb.OpArg{
			opSlotArg(qIn), opSlotArg(kIn), opSlotArg(cosSlot), opSlotArg(sinSlot),
			{Kind: &pb.OpArg_IntVal{IntVal: q.unsqueezeDim}},
			{Kind: &pb.OpArg_BoolVal{BoolVal: q.interleaved}},
			{Kind: &pb.OpArg_BoolVal{BoolVal: q.tail}},
		},
	}, qMeta4, kMeta4)
	unwrap := func(b qkRopeBranch, slot uint32) uint32 {
		if !b.rank3 {
			return slot
		}
		return rw.emit(&pb.FunctionOp{Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(slot), dim2()}, ProvenanceId: prov}, g.meta(b.term.outputs[0]))[0]
	}
	rw.replaceSlot(q.term.outputs[0], unwrap(q, outs[0]))
	rw.replaceSlot(k.term.outputs[0], unwrap(k, outs[1]))
	return rw
}

func parseQKRopeBranch(g *ssaGraph, term *ssaNode, layout int64) (qkRopeBranch, bool) {
	if term == nil || term.op.GetUnpackOutputs() != 0 {
		return qkRopeBranch{}, false
	}
	if term.op.GetOp() == "aten.cat.default" {
		return parsePartialRopeBranch(g, term, layout)
	}
	// Defer inner full-RoPE nodes consumed exclusively by an outer downcast or partial cat.
	if out := term.outputs[0]; !g.isGraphOutput(out) && g.useCount(out) == 1 {
		if u := g.uses(out)[0]; g.noBarrierBetween(u, term) && u.op.GetUnpackOutputs() == 0 {
			if u.op.GetOp() == "aten.cat.default" {
				if _, ok := parsePartialRopeBranch(g, u, layout); ok {
					return qkRopeBranch{}, false
				}
			} else if _, okC := parsePureCast(u.op); okC {
				if _, ok := parseFullRopeBranch(g, u, layout); ok {
					return qkRopeBranch{}, false
				}
			}
		}
	}
	return parseFullRopeBranch(g, term, layout)
}

func parseFullRopeBranch(g *ssaGraph, term *ssaNode, layout int64) (qkRopeBranch, bool) {
	m := g.meta(term.outputs[0])
	shape, dtype := m.GetShape(), m.GetDtype()
	b, s, h, d, ok := ropeDims(shape, dtype, layout)
	if !ok || d > fusedQKRopeMaxDim {
		return qkRopeBranch{}, false
	}
	br, ok := parseRopeCore(g, term.outputs[0], term, shape, dtype, layout, b, s, h)
	if !ok {
		return qkRopeBranch{}, false
	}
	xSlot, al := g.stripTransparent(br.xSlot, term, peelAliases)
	if p := g.producer(xSlot); g.noBarrierBetween(p, term) && p.op.GetUnpackOutputs() == 0 {
		if src, okSl := parseSliceLastDim(p.op, len(shape), d, 0, d); okSl && metaMatches(g.meta(src), shape, dtype) {
			b2, al2 := g.stripTransparent(src, term, peelAliases)
			xSlot, al = b2, slices.Concat(al, []*ssaNode{p}, al2)
		}
	}
	br.term, br.xSlot, br.d, br.r, br.unsqueezeDim, br.rank3 = term, xSlot, d, d, layout, len(shape) == 3
	br.branchNodes = append(br.branchNodes, al...)
	return br, true
}

func parsePartialRopeBranch(g *ssaGraph, cat *ssaNode, layout int64) (qkRopeBranch, bool) {
	m := g.meta(cat.outputs[0])
	shape, dtype := m.GetShape(), m.GetDtype()
	b, s, h, d, okDim := ropeDims(shape, dtype, layout)
	args, okOp := bindOp(cat.op, "aten.cat.default", 0, "tensors", "dim")
	slot0, slot1, okPair := parseTwoSlotSeq(args)
	if !okDim || !okOp || !okPair || !isLastDimArg(args[1], len(shape)) {
		return qkRopeBranch{}, false
	}
	rank := len(shape)
	for _, tail := range [2]bool{false, true} {
		rotSlot, nopeSlot := slot0, slot1
		if tail {
			rotSlot, nopeSlot = slot1, slot0
		}
		rotM, nopeM := g.meta(rotSlot), g.meta(nopeSlot)
		if rotM == nil || nopeM == nil || rotM.GetDtype() != dtype || nopeM.GetDtype() != dtype ||
			len(rotM.GetShape()) != rank || len(nopeM.GetShape()) != rank ||
			!slices.Equal(rotM.GetShape()[:rank-1], shape[:rank-1]) || !slices.Equal(nopeM.GetShape()[:rank-1], shape[:rank-1]) {
			continue
		}
		r, nope := rotM.GetShape()[rank-1], nopeM.GetShape()[rank-1]
		if r <= 0 || nope <= 0 || r+nope != d || r%2 != 0 || r > fusedQKRopeMaxDim {
			continue
		}
		br, okC := parseRopeCore(g, rotSlot, cat, rotM.GetShape(), dtype, layout, b, s, h)
		if !okC {
			continue
		}
		fSlot, sSlot, fLen, sLen := br.xSlot, nopeSlot, r, nope
		if tail {
			fSlot, sSlot, fLen, sLen = nopeSlot, br.xSlot, nope, r
		}
		if xSlot, splitNodes, okSp := parseLastDimPartition(g, fSlot, sSlot, cat, shape, dtype, fLen, sLen); okSp {
			br.term, br.xSlot, br.d, br.r, br.unsqueezeDim, br.rank3, br.tail = cat, xSlot, d, r, layout, rank == 3, tail
			br.branchNodes = slices.Concat([]*ssaNode{cat}, br.branchNodes, splitNodes)
			return br, true
		}
	}
	return qkRopeBranch{}, false
}

func ropeDims(shape []int64, dtype string, layout int64) (int64, int64, int64, int64, bool) {
	if !fusedAddRMSNormDtypes[dtype] {
		return 0, 0, 0, 0, false
	}
	if len(shape) == 3 {
		d := shape[2]
		return shape[0], shape[1], 1, d, layout == 2 && shape[0] >= 0 && shape[1] >= 0 && d > 0 && d%2 == 0
	}
	if len(shape) != 4 || shape[0] < 0 || shape[1] < 0 || shape[2] < 0 {
		return 0, 0, 0, 0, false
	}
	d := shape[3]
	if layout == 1 {
		return shape[0], shape[2], shape[1], d, shape[1] > 0 && d > 0 && d%2 == 0
	}
	return shape[0], shape[1], shape[2], d, shape[2] > 0 && d > 0 && d%2 == 0
}

func parseRopeCore(g *ssaGraph, rotSlot uint32, at *ssaNode, shape []int64, outDtype string, layout, b, s, h int64) (qkRopeBranch, bool) {
	if len(shape) == 4 {
		arithDtype, addSlot, castNodes := outDtype, rotSlot, []*ssaNode(nil)
		if outDtype != "float32" {
			if src, cn, ok := peelCastOp(g, rotSlot, at, shape, "float32"); ok {
				arithDtype, addSlot, castNodes = "float32", src, cn
			}
		}
		if add, addAl := resolveOp(g, addSlot, at, shape, arithDtype); add != nil {
			if xArith, cosSlot, sinSlot, bNodes, csNodes, ok := parseRotateHalfAdd(g, add, shape, arithDtype, layout, b, s, h); ok {
				if xSlot, upNodes, okUp := unwrapUpcastTo(g, xArith, at, shape, arithDtype, outDtype); okUp {
					return qkRopeBranch{
						xSlot: xSlot, cosSlot: cosSlot, sinSlot: sinSlot, b: b, s: s,
						branchNodes: slices.Concat(castNodes, addAl, bNodes, upNodes), cosSinNodes: csNodes,
					}, true
				}
			}
		}
	}
	return parseInterleavedCore(g, rotSlot, at, shape, outDtype, layout, b, s, h)
}

func parseInterleavedCore(g *ssaGraph, rotSlot uint32, at *ssaNode, shape []int64, outDtype string, layout, b, s, h int64) (qkRopeBranch, bool) {
	rank, half := len(shape), shape[len(shape)-1]/2
	pairShape := append(slices.Clone(shape[:rank-1]), half)
	pair2Shape := append(slices.Clone(pairShape), 2)

	r0Slot, r1Slot, stkNodes, okStk := parseInterleavedStack(g, rotSlot, at, shape, pair2Shape, outDtype)
	if !okStk {
		return qkRopeBranch{}, false
	}
	pairTensor, c0, c1, s1, s0, mathNodes, okMath := parseInterleavedPairMath(g, r0Slot, r1Slot, at, pairShape, pair2Shape)
	if !okMath {
		return qkRopeBranch{}, false
	}
	cosBase, sinBase, csNodes, okCS := resolveInterleavedCosSin(g, at, c0, c1, s1, s0, b, s, h, half, layout, rank == 3, outDtype)
	pView, viewAl := resolveOp(g, pairTensor, at, pair2Shape, "float32")
	if !okCS || pView == nil {
		return qkRopeBranch{}, false
	}
	xF32, okView := parseSimpleView(pView.op)
	if !okView || !metaMatches(g.meta(xF32), shape, "float32") {
		return qkRopeBranch{}, false
	}
	xSlot, upNodes, okUp := unwrapUpcastTo(g, xF32, at, shape, "float32", outDtype)
	if !okUp {
		return qkRopeBranch{}, false
	}
	return qkRopeBranch{
		xSlot: xSlot, cosSlot: cosBase, sinSlot: sinBase, b: b, s: s, interleaved: true,
		branchNodes: slices.Concat(stkNodes, mathNodes, []*ssaNode{pView}, viewAl, upNodes),
		cosSinNodes: csNodes,
	}, true
}

func parseInterleavedStack(g *ssaGraph, rotSlot uint32, at *ssaNode, shape, pair2Shape []int64, outDtype string) (uint32, uint32, []*ssaNode, bool) {
	flatSlot, castNodes, okCast := peelCastOp(g, rotSlot, at, shape, "float32")
	if !okCast {
		if outDtype != "float32" {
			return 0, 0, nil, false
		}
		flatSlot, castNodes = g.stripTransparent(rotSlot, at, peelAliases)
	}
	stkSlot, flatNodes, okFlat := parsePairFlatten(g, flatSlot, at, shape, pair2Shape)
	stk, stkAl := resolveOp(g, stkSlot, at, pair2Shape, "float32")
	if !okFlat || stk == nil {
		return 0, 0, nil, false
	}
	stkArgs, okStk := bindOp(stk.op, "aten.stack.default", 0, "tensors", "dim")
	r0Slot, r1Slot, okPair := parseTwoSlotSeq(stkArgs)
	if !okStk || !okPair || !isLastDimArg(stkArgs[1], len(shape)+1) {
		return 0, 0, nil, false
	}
	return r0Slot, r1Slot, slices.Concat(castNodes, flatNodes, []*ssaNode{stk}, stkAl), true
}

func parseInterleavedPairMath(g *ssaGraph, r0Slot, r1Slot uint32, at *ssaNode, pairShape, pair2Shape []int64) (uint32, uint32, uint32, uint32, uint32, []*ssaNode, bool) {
	sub, subAl := resolveOp(g, r0Slot, at, pairShape, "float32")
	add, addAl := resolveOp(g, r1Slot, at, pairShape, "float32")
	if sub == nil || add == nil || sub.op.GetOp() != "aten.sub.Tensor" {
		return 0, 0, 0, 0, 0, nil, false
	}
	subL, subR, okSub := matchResidualAdd(&pb.FunctionOp{Op: "aten.add.Tensor", Args: sub.op.GetArgs(), Kwargs: sub.op.GetKwargs(), UnpackOutputs: sub.op.GetUnpackOutputs()})
	addA, addB, okAdd := matchResidualAdd(add.op)
	m0c, m0c0, m0c1, m0cAl, okM0c := resolveMul(g, subL, at, pairShape, "float32")
	m1s, m1s0, m1s1, m1sAl, okM1s := resolveMul(g, subR, at, pairShape, "float32")
	if !okSub || !okAdd || !okM0c || !okM1s {
		return 0, 0, 0, 0, 0, nil, false
	}
	x0, c0, x1, s1, pairTensor, pairNodes, okPair := matchSubPairOperands(g, at, m0c0, m0c1, m1s0, m1s1, pair2Shape)
	if !okPair {
		return 0, 0, 0, 0, 0, nil, false
	}
	for _, ord := range [2][2]uint32{{addA, addB}, {addB, addA}} {
		m0s, m0s0, m0s1, m0sAl, okM0s := resolveMul(g, ord[0], at, pairShape, "float32")
		m1c, m1c0, m1c1, m1cAl, okM1c := resolveMul(g, ord[1], at, pairShape, "float32")
		if !okM0s || !okM1c {
			continue
		}
		s0, m0sXAl, okS0 := matchOtherMulOperand(g, at, m0s0, m0s1, x0)
		c1, m1cXAl, okC1 := matchOtherMulOperand(g, at, m1c0, m1c1, x1)
		if okS0 && okC1 {
			nodes := slices.Concat([]*ssaNode{sub, add, m0c, m1s, m0s, m1c}, subAl, addAl, m0cAl, m1sAl, m0sAl, m1cAl, pairNodes, m0sXAl, m1cXAl)
			return pairTensor, c0, c1, s1, s0, nodes, true
		}
	}
	return 0, 0, 0, 0, 0, nil, false
}

func matchSubPairOperands(g *ssaGraph, at *ssaNode, m0c0, m0c1, m1s0, m1s1 uint32, pair2Shape []int64) (uint32, uint32, uint32, uint32, uint32, []*ssaNode, bool) {
	for _, p0 := range [2][2]uint32{{m0c0, m0c1}, {m0c1, m0c0}} {
		for _, p1 := range [2][2]uint32{{m1s0, m1s1}, {m1s1, m1s0}} {
			x0, x0Al := g.stripTransparent(p0[0], at, peelAliases)
			x1, x1Al := g.stripTransparent(p1[0], at, peelAliases)
			if pairTensor, spNodes, ok := parsePairUnbind(g, x0, x1, at, pair2Shape); ok {
				return x0, p0[1], x1, p1[1], pairTensor, slices.Concat(x0Al, x1Al, spNodes), true
			}
		}
	}
	return 0, 0, 0, 0, 0, nil, false
}

func resolveInterleavedCosSin(g *ssaGraph, at *ssaNode, c0, c1, s1, s0 uint32, b, s, h, half, layout int64, rank3 bool, outDtype string) (uint32, uint32, []*ssaNode, bool) {
	targets := []string{""}
	if outDtype != "float32" {
		targets = []string{outDtype, ""}
	}
	for _, castTo := range targets {
		cb0, cp0, okC0 := peelCosSinForLayout(g, c0, at, b, s, h, half, layout, rank3, "float32", castTo)
		cb1, cp1, okC1 := peelCosSinForLayout(g, c1, at, b, s, h, half, layout, rank3, "float32", castTo)
		sb1, sp1, okS1 := peelCosSinForLayout(g, s1, at, b, s, h, half, layout, rank3, "float32", castTo)
		sb0, sp0, okS0 := peelCosSinForLayout(g, s0, at, b, s, h, half, layout, rank3, "float32", castTo)
		if okC0 && okC1 && okS1 && okS0 && cb0 == cb1 && sb1 == sb0 &&
			metaMatches(g.meta(cb0), g.meta(sb0).GetShape(), g.meta(sb0).GetDtype()) {
			return cb0, sb0, slices.Concat(cp0, cp1, sp1, sp0), true
		}
	}
	return 0, 0, nil, false
}

func resolveMul(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (*ssaNode, uint32, uint32, []*ssaNode, bool) {
	n, al := resolveOp(g, slot, at, shape, dtype)
	if n == nil {
		return nil, 0, 0, nil, false
	}
	a, b, ok := matchBinaryOp(n.op, "aten.mul.Tensor")
	return n, a, b, al, ok
}

func matchOtherMulOperand(g *ssaGraph, at *ssaNode, a, b, want uint32) (uint32, []*ssaNode, bool) {
	if ab, al := g.stripTransparent(a, at, peelAliases); ab == want {
		return b, al, true
	}
	if bb, al := g.stripTransparent(b, at, peelAliases); bb == want {
		return a, al, true
	}
	return 0, nil, false
}

func peelCastOp(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, srcDtype string) (uint32, []*ssaNode, bool) {
	base, al := g.stripTransparent(slot, at, peelAliases)
	if p := g.producer(base); g.noBarrierBetween(p, at) && p.op.GetUnpackOutputs() == 0 {
		if src, ok := parsePureCast(p.op); ok && metaMatches(g.meta(src), shape, srcDtype) {
			return src, append(al, p), true
		}
	}
	return 0, nil, false
}

func unwrapUpcastTo(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, arithDtype, outDtype string) (uint32, []*ssaNode, bool) {
	if src, cn, ok := peelCastOp(g, slot, at, shape, outDtype); ok {
		b2, al2 := g.stripTransparent(src, at, peelAliases)
		return b2, append(cn, al2...), true
	}
	if arithDtype == outDtype {
		base, al := g.stripTransparent(slot, at, peelAliases)
		return base, al, true
	}
	return 0, nil, false
}

func parseSimpleView(op *pb.FunctionOp) (uint32, bool) {
	if (op.GetOp() == "aten.reshape.default" || op.GetOp() == "aten.view.default") && len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0 {
		return argSlot(op.GetArgs()[0])
	}
	return 0, false
}

func parsePairFlatten(g *ssaGraph, slot uint32, at *ssaNode, outShape, inShape []int64) (uint32, []*ssaNode, bool) {
	p, al := resolveOp(g, slot, at, outShape, "float32")
	if p == nil {
		return 0, nil, false
	}
	if src, ok := parseSimpleView(p.op); ok && metaMatches(g.meta(src), inShape, "float32") {
		return src, append(al, p), true
	}
	if a, ok := bindOp(p.op, "aten.flatten.using_ints", 0, "self", "start_dim", "end_dim"); ok {
		rank := len(outShape)
		src, okS := argSlot(a[0])
		st, okSt := argNormDim(a[1], rank+1)
		en, okEn := rank, true
		if a[2] != nil && !isNoneArg(a[2]) {
			en, okEn = argNormDim(a[2], rank+1)
		}
		return src, append(al, p), okS && okSt && okEn && st == rank-1 && en == rank && metaMatches(g.meta(src), inShape, "float32")
	}
	return 0, nil, false
}

func parsePairUnbind(g *ssaGraph, x0, x1 uint32, at *ssaNode, pair2Shape []int64) (uint32, []*ssaNode, bool) {
	p0, p1 := g.producer(x0), g.producer(x1)
	if !g.noBarrierBetween(p0, at) || !g.noBarrierBetween(p1, at) {
		return 0, nil, false
	}
	rank2 := len(pair2Shape)
	if p0 == p1 {
		a, ok := bindOp(p0.op, "aten.unbind.int", 2, "self", "dim")
		if !ok || p0.outputs[0] != x0 || p0.outputs[1] != x1 || !isLastDimArg(a[1], rank2) {
			return 0, nil, false
		}
		src, okS := argSlot(a[0])
		return src, []*ssaNode{p0}, okS && metaMatches(g.meta(src), pair2Shape, "float32")
	}
	a0, ok0 := bindOp(p0.op, "aten.select.int", 0, "self", "dim", "index")
	a1, ok1 := bindOp(p1.op, "aten.select.int", 0, "self", "dim", "index")
	if !ok0 || !ok1 || !isLastDimArg(a0[1], rank2) || !isLastDimArg(a1[1], rank2) {
		return 0, nil, false
	}
	i0, okI0 := argInt(a0[2])
	i1, okI1 := argInt(a1[2])
	s0, okS0 := argSlot(a0[0])
	s1, okS1 := argSlot(a1[0])
	if !okI0 || !okI1 || !okS0 || !okS1 || i0 != 0 || i1 != 1 {
		return 0, nil, false
	}
	b0, al0 := g.stripTransparent(s0, at, peelAliases)
	b1, al1 := g.stripTransparent(s1, at, peelAliases)
	return b0, slices.Concat([]*ssaNode{p0, p1}, al0, al1), b0 == b1 && metaMatches(g.meta(b0), pair2Shape, "float32")
}
