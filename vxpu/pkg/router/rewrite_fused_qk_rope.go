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
	"cmp"
	"slices"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	fusedQKRopeRuleName  = "fused_qk_rope"
	fusedQKRopeCatalogOp = "vxpu::fused_qk_rope"
	fusedQKRopeWorkerOp  = "vxpu.fused_qk_rope.default"
	fusedQKRopeMaxDim    = 4096
)

var fusedQKRopeTermOps = []string{
	"aten.add.Tensor", "aten.cat.default", "aten._to_copy.default",
	"aten.to.dtype", "aten.to.dtype_layout", "aten.flatten.using_ints",
	"aten.reshape.default", "aten.view.default",
}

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
	// b, s, h, d, r are batch, sequence, head count, head dim, and rotary dim.
	b, s, h, d, r int64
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
		if !ok {
			continue
		}
		qDtype, cosSeed := g.meta(q.xSlot).GetDtype(), q.cosSlot
		if base2D, _, ok2 := peelCos2D(g, cosSeed, q.term, q.s, q.cosWidth(), g.meta(cosSeed).GetDtype()); ok2 {
			cosSeed = base2D
		}
		for _, kTerm := range findPartnerRopeTerms(g, cosSeed, q.term) {
			k, okK := parseQKRopeBranch(g, kTerm, q.unsqueezeDim)
			if !okK || k.interleaved != q.interleaved || k.tail != q.tail ||
				k.b != q.b || k.s != q.s || k.d != q.d || k.r != q.r ||
				g.meta(k.xSlot).GetDtype() != qDtype {
				continue
			}
			cosSlot, sinSlot, extraCos, okCS := alignSharedCosSin(g, q, k)
			if !okCS {
				continue
			}
			q.cosSlot, q.sinSlot, k.cosSlot, k.sinSlot = cosSlot, sinSlot, cosSlot, sinSlot
			allBranch := slices.Concat(q.branchNodes, k.branchNodes)
			if !branchIntermediatesPrivate(g, q.term, k.term, allBranch) ||
				hasInternalInput(g, allBranch, q.xSlot, k.xSlot, cosSlot, sinSlot) {
				continue
			}
			if anchor := pickQKRopeBranchAnchor(g, q, k); anchor != nil {
				return emitFusedQKRope(g, anchor, q, k, slices.Concat(allBranch, q.cosSinNodes, k.cosSinNodes, extraCos))
			}
		}
	}
	return nil
}

func alignSharedCosSin(g *ssaGraph, q, k qkRopeBranch) (uint32, uint32, []*ssaNode, bool) {
	cw := q.cosWidth()
	qc, qcn, okQC := peelCos2D(g, q.cosSlot, q.term, q.s, cw, g.meta(q.cosSlot).GetDtype())
	kc, kcn, okKC := peelCos2D(g, k.cosSlot, k.term, k.s, cw, g.meta(k.cosSlot).GetDtype())
	qs, qsn, okQS := peelCos2D(g, q.sinSlot, q.term, q.s, cw, g.meta(q.sinSlot).GetDtype())
	ks, ksn, okKS := peelCos2D(g, k.sinSlot, k.term, k.s, cw, g.meta(k.sinSlot).GetDtype())
	if okQC && okKC && okQS && okKS && qc == kc && qs == ks && g.meta(qc).GetDtype() == g.meta(qs).GetDtype() {
		return qc, qs, []*ssaNode{qcn, kcn, qsn, ksn}, true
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

func emitFusedQKRope(g *ssaGraph, anchor *ssaNode, q, k qkRopeBranch, matched []*ssaNode) *ssaRewrite {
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
			opSlotArg(qIn), opSlotArg(kIn), opSlotArg(q.cosSlot), opSlotArg(q.sinSlot),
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

func ropeDims(shape []int64, dtype string, layout int64) (b, s, h, d int64, ok bool) {
	if !fusedAddRMSNormDtypes[dtype] {
		return 0, 0, 0, 0, false
	}
	if len(shape) == 3 {
		d = shape[2]
		return shape[0], shape[1], 1, d, layout == 2 && shape[0] >= 0 && shape[1] >= 0 && d > 0 && d%2 == 0
	}
	if len(shape) != 4 || shape[0] < 0 || shape[1] < 0 || shape[2] < 0 {
		return 0, 0, 0, 0, false
	}
	d = shape[3]
	if layout == 1 {
		return shape[0], shape[2], shape[1], d, shape[1] > 0 && d > 0 && d%2 == 0
	}
	return shape[0], shape[1], shape[2], d, shape[2] > 0 && d > 0 && d%2 == 0
}

func parseRopeCore(g *ssaGraph, rotSlot uint32, at *ssaNode, shape []int64, outDtype string, layout, b, s, h int64) (qkRopeBranch, bool) {
	if len(shape) == 4 {
		if br, ok := parseRotateHalfCore(g, rotSlot, at, shape, outDtype, layout, b, s, h); ok {
			return br, true
		}
	}
	return parseInterleavedCore(g, rotSlot, at, shape, outDtype, layout, b, s, h)
}

func parseRotateHalfCore(g *ssaGraph, rotSlot uint32, at *ssaNode, shape []int64, outDtype string, layout, b, s, h int64) (qkRopeBranch, bool) {
	arithDtype, addSlot, castNodes := outDtype, rotSlot, []*ssaNode(nil)
	if outDtype != "float32" {
		if src, cn, ok := peelCastOp(g, rotSlot, at, shape, "float32"); ok {
			arithDtype, addSlot, castNodes = "float32", src, cn
		}
	}
	add, addAl := resolveOp(g, addSlot, at, shape, arithDtype)
	if add == nil {
		return qkRopeBranch{}, false
	}
	aSlot, bSlot, okAdd := matchResidualAdd(add.op)
	if !okAdd {
		return qkRopeBranch{}, false
	}
	for _, pair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		cosMul, cm0, cm1, cosAl, okC := resolveMul(g, pair[0], at, shape, arithDtype)
		sinMul, sm0, sm1, sinAl, okS := resolveMul(g, pair[1], at, shape, arithDtype)
		if !okC || !okS {
			continue
		}
		for _, sp := range [2][2]uint32{{sm0, sm1}, {sm1, sm0}} {
			xRot, rotNodes, okRot := parseRotateHalfSplit(g, sp[0], at, shape, arithDtype, outDtype)
			if !okRot {
				continue
			}
			for _, cp := range [2][2]uint32{{cm0, cm1}, {cm1, cm0}} {
				xCos, cosXNodes, okXC := unwrapUpcastTo(g, cp[0], at, shape, arithDtype, outDtype)
				if !okXC || xCos != xRot {
					continue
				}
				cosBase, cosP, okCos := peelCosSinForLayout(g, cp[1], at, b, s, h, shape[3], layout, false, arithDtype, false, outDtype)
				sinBase, sinP, okSin := peelCosSinForLayout(g, sp[1], at, b, s, h, shape[3], layout, false, arithDtype, false, outDtype)
				if okCos && okSin && metaMatches(g.meta(cosBase), g.meta(sinBase).GetShape(), g.meta(sinBase).GetDtype()) {
					return qkRopeBranch{
						xSlot: xRot, cosSlot: cosBase, sinSlot: sinBase, b: b, s: s, h: h,
						branchNodes: slices.Concat(castNodes, []*ssaNode{add, cosMul, sinMul}, addAl, cosAl, sinAl, rotNodes, cosXNodes),
						cosSinNodes: slices.Concat(cosP, sinP),
					}, true
				}
			}
		}
	}
	return qkRopeBranch{}, false
}

func parseRotateHalfSplit(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, arithDtype, outDtype string) (uint32, []*ssaNode, bool) {
	cat, catAl := resolveOp(g, slot, at, shape, arithDtype)
	if cat == nil {
		return 0, nil, false
	}
	args, ok := bindOp(cat.op, "aten.cat.default", 0, "tensors", "dim")
	negHiSlot, loSlot, okPair := parseTwoSlotSeq(args)
	half := []int64{shape[0], shape[1], shape[2], shape[3] / 2}
	neg, negAl := resolveOp(g, negHiSlot, at, half, arithDtype)
	if !ok || !okPair || !isLastDimArg(args[1], len(shape)) || neg == nil {
		return 0, nil, false
	}
	negArgs, okN := bindOp(neg.op, "aten.neg.default", 0, "self")
	if !okN {
		return 0, nil, false
	}
	hiArg, okH := argSlot(negArgs[0])
	if !okH {
		return 0, nil, false
	}
	if xArith, spNodes, okSp := parseLastDimPartition(g, loSlot, hiArg, at, shape, arithDtype, shape[3]/2, shape[3]/2); okSp {
		if xOut, upNodes, okUp := unwrapUpcastTo(g, xArith, at, shape, arithDtype, outDtype); okUp {
			return xOut, slices.Concat([]*ssaNode{cat, neg}, catAl, negAl, spNodes, upNodes), true
		}
	}
	if arithDtype != outDtype {
		loOut, loUp, okLo := unwrapUpcastTo(g, loSlot, at, half, arithDtype, outDtype)
		hiOut, hiUp, okHi := unwrapUpcastTo(g, hiArg, at, half, arithDtype, outDtype)
		if okLo && okHi {
			if xOut, spNodes, okSp := parseLastDimPartition(g, loOut, hiOut, at, shape, outDtype, shape[3]/2, shape[3]/2); okSp {
				return xOut, slices.Concat([]*ssaNode{cat, neg}, catAl, negAl, loUp, hiUp, spNodes), true
			}
		}
	}
	return 0, nil, false
}

func parseInterleavedCore(g *ssaGraph, rotSlot uint32, at *ssaNode, shape []int64, outDtype string, layout, b, s, h int64) (qkRopeBranch, bool) {
	rank, half := len(shape), shape[len(shape)-1]/2
	pairShape := append(slices.Clone(shape[:rank-1]), half)
	pair2Shape := append(slices.Clone(pairShape), 2)

	flatSlot, castNodes, okCast := peelCastOp(g, rotSlot, at, shape, "float32")
	if !okCast {
		if outDtype != "float32" {
			return qkRopeBranch{}, false
		}
		flatSlot, castNodes = g.stripTransparent(rotSlot, at, peelAliases)
	}
	stkSlot, flatNodes, okFlat := parsePairShapeOp(g, flatSlot, at, shape, pair2Shape, true)
	stk, stkAl := resolveOp(g, stkSlot, at, pair2Shape, "float32")
	if !okFlat || stk == nil {
		return qkRopeBranch{}, false
	}
	stkArgs, okStk := bindOp(stk.op, "aten.stack.default", 0, "tensors", "dim")
	r0Slot, r1Slot, okPair := parseTwoSlotSeq(stkArgs)
	sub, subAl := resolveOp(g, r0Slot, at, pairShape, "float32")
	add, addAl := resolveOp(g, r1Slot, at, pairShape, "float32")
	if !okStk || !okPair || !isLastDimArg(stkArgs[1], rank+1) || sub == nil || add == nil || sub.op.GetOp() != "aten.sub.Tensor" {
		return qkRopeBranch{}, false
	}
	subL, subR, okSub := matchResidualAdd(&pb.FunctionOp{Op: "aten.add.Tensor", Args: sub.op.GetArgs(), Kwargs: sub.op.GetKwargs(), UnpackOutputs: sub.op.GetUnpackOutputs()})
	addA, addB, okAdd := matchResidualAdd(add.op)
	m0c, m0c0, m0c1, m0cAl, okM0c := resolveMul(g, subL, at, pairShape, "float32")
	m1s, m1s0, m1s1, m1sAl, okM1s := resolveMul(g, subR, at, pairShape, "float32")
	if !okSub || !okAdd || !okM0c || !okM1s {
		return qkRopeBranch{}, false
	}
	for _, addOrd := range [2][2]uint32{{addA, addB}, {addB, addA}} {
		m0s, m0s0, m0s1, m0sAl, okM0s := resolveMul(g, addOrd[0], at, pairShape, "float32")
		m1c, m1c0, m1c1, m1cAl, okM1c := resolveMul(g, addOrd[1], at, pairShape, "float32")
		if !okM0s || !okM1c {
			continue
		}
		for _, p0c := range [2][2]uint32{{m0c0, m0c1}, {m0c1, m0c0}} {
			for _, p1s := range [2][2]uint32{{m1s0, m1s1}, {m1s1, m1s0}} {
				x0Base, x0Al := g.stripTransparent(p0c[0], at, peelAliases)
				x1Base, x1Al := g.stripTransparent(p1s[0], at, peelAliases)
				pairTensor, spNodes, okUnbind := parsePairUnbind(g, x0Base, x1Base, at, pair2Shape)
				c1Slot, m1cXAl, okM1cX := matchOtherMulOperand(g, at, m1c0, m1c1, x1Base)
				s0Slot, m0sXAl, okM0sX := matchOtherMulOperand(g, at, m0s0, m0s1, x0Base)
				if !okUnbind || !okM1cX || !okM0sX {
					continue
				}
				cosBase, sinBase, csNodes, okCS := resolveInterleavedCosSin(g, at, p0c[1], c1Slot, p1s[1], s0Slot, b, s, h, half, layout, rank == 3, outDtype)
				xF32, viewNodes, okView := parsePairShapeOp(g, pairTensor, at, pair2Shape, shape, false)
				if !okCS || !okView {
					continue
				}
				if xSlot, upNodes, okUp := unwrapUpcastTo(g, xF32, at, shape, "float32", outDtype); okUp {
					return qkRopeBranch{
						xSlot: xSlot, cosSlot: cosBase, sinSlot: sinBase, b: b, s: s, h: h, interleaved: true,
						branchNodes: slices.Concat(
							castNodes, flatNodes, []*ssaNode{stk, sub, add, m0c, m1s, m0s, m1c},
							stkAl, subAl, addAl, m0cAl, m1sAl, m0sAl, m1cAl, x0Al, x1Al, m1cXAl, m0sXAl, spNodes, viewNodes, upNodes,
						),
						cosSinNodes: csNodes,
					}, true
				}
			}
		}
	}
	return qkRopeBranch{}, false
}

func resolveInterleavedCosSin(g *ssaGraph, at *ssaNode, c0, c1, s1, s0 uint32, b, s, h, half, layout int64, rank3 bool, outDtype string) (uint32, uint32, []*ssaNode, bool) {
	modes := []bool{false}
	if outDtype != "float32" {
		modes = []bool{true, false}
	}
	for _, allowCast := range modes {
		cb0, cp0, okC0 := peelCosSinForLayout(g, c0, at, b, s, h, half, layout, rank3, "float32", allowCast, outDtype)
		cb1, cp1, okC1 := peelCosSinForLayout(g, c1, at, b, s, h, half, layout, rank3, "float32", allowCast, outDtype)
		sb1, sp1, okS1 := peelCosSinForLayout(g, s1, at, b, s, h, half, layout, rank3, "float32", allowCast, outDtype)
		sb0, sp0, okS0 := peelCosSinForLayout(g, s0, at, b, s, h, half, layout, rank3, "float32", allowCast, outDtype)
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
	switch op.GetOp() {
	case "aten.reshape.default", "aten.view.default", "aten._unsafe_view.default":
		if len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0 {
			return argSlot(op.GetArgs()[0])
		}
	}
	return 0, false
}

func parsePairShapeOp(g *ssaGraph, slot uint32, at *ssaNode, outShape, inShape []int64, isFlatten bool) (uint32, []*ssaNode, bool) {
	p, al := resolveOp(g, slot, at, outShape, "float32")
	if p == nil {
		return 0, nil, false
	}
	if src, ok := parseSimpleView(p.op); ok && metaMatches(g.meta(src), inShape, "float32") {
		return src, append(al, p), true
	}
	if isFlatten {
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
	} else if a, ok := bindOp(p.op, "aten.unflatten.int", 0, "self", "dim", "sizes"); ok && isLastDimArg(a[1], len(inShape)) {
		src, okS := argSlot(a[0])
		return src, append(al, p), okS && metaMatches(g.meta(src), inShape, "float32")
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

func parseLastDimPartition(g *ssaGraph, firstSlot, secondSlot uint32, at *ssaNode, fullShape []int64, dtype string, firstLen, secondLen int64) (uint32, []*ssaNode, bool) {
	rank, d := len(fullShape), fullShape[len(fullShape)-1]
	p0, al0 := resolveOp(g, firstSlot, at, append(slices.Clone(fullShape[:rank-1]), firstLen), dtype)
	p1, al1 := resolveOp(g, secondSlot, at, append(slices.Clone(fullShape[:rank-1]), secondLen), dtype)
	if p0 == nil || p1 == nil {
		return 0, nil, false
	}
	if p0 == p1 {
		b0, _ := g.stripTransparent(firstSlot, at, peelAliases)
		b1, _ := g.stripTransparent(secondSlot, at, peelAliases)
		if len(p0.outputs) != 2 || b0 != p0.outputs[0] || b1 != p0.outputs[1] {
			return 0, nil, false
		}
		var src uint32
		var ok bool
		switch p0.op.GetOp() {
		case "aten.chunk.default":
			if a, okB := bindOp(p0.op, "aten.chunk.default", 2, "self", "chunks", "dim"); okB && isLastDimArg(a[2], rank) {
				v, okV := argInt(a[1])
				src, ok = argSlot(a[0])
				ok = ok && okV && v == 2 && firstLen == secondLen
			}
		case "aten.split.Tensor":
			if a, okB := bindOp(p0.op, "aten.split.Tensor", 2, "self", "split_size", "dim"); okB && isLastDimArg(a[2], rank) {
				v, okV := argInt(a[1])
				src, ok = argSlot(a[0])
				ok = ok && okV && v == firstLen && firstLen == secondLen
			}
		case "aten.split_with_sizes.default":
			if a, okB := bindOp(p0.op, "aten.split_with_sizes.default", 2, "self", "split_sizes", "dim"); okB && isLastDimArg(a[2], rank) {
				if sz := a[1].GetSequenceVal().GetItems(); len(sz) == 2 {
					s0, ok0 := argInt(sz[0])
					s1, ok1 := argInt(sz[1])
					src, ok = argSlot(a[0])
					ok = ok && ok0 && ok1 && s0 == firstLen && s1 == secondLen
				}
			}
		}
		if !ok || !metaMatches(g.meta(src), fullShape, dtype) {
			return 0, nil, false
		}
		base, al := g.stripTransparent(src, at, peelAliases)
		return base, slices.Concat([]*ssaNode{p0}, al0, al1, al), true
	}
	in0, ok0 := parseSliceLastDim(p0.op, rank, d, 0, firstLen)
	in1, ok1 := parseSliceLastDim(p1.op, rank, d, firstLen, d)
	if !ok0 || !ok1 || !metaMatches(g.meta(in0), fullShape, dtype) || !metaMatches(g.meta(in1), fullShape, dtype) {
		return 0, nil, false
	}
	b0, bAl0 := g.stripTransparent(in0, at, peelAliases)
	b1, bAl1 := g.stripTransparent(in1, at, peelAliases)
	return b0, slices.Concat([]*ssaNode{p0, p1}, al0, al1, bAl0, bAl1), b0 == b1
}

func peelCosSinForLayout(g *ssaGraph, slot uint32, at *ssaNode, b, s, h, c, layout int64, rank3 bool, curDtype string, allowCast bool, altDtype string) (uint32, []*ssaNode, bool) {
	if !isAlignedCosShape(g.meta(slot).GetShape(), b, s, h, c, layout, rank3) || g.meta(slot).GetDtype() != curDtype {
		return 0, nil, false
	}
	cur, dtype := slot, curDtype
	var peeled []*ssaNode
	for range len(g.nodes) {
		curShape := g.meta(cur).GetShape()
		if isCosBaseShape(curShape, b, s, c) {
			if allowCast && dtype != altDtype {
				if src, cn, ok := peelCastOp(g, cur, at, curShape, altDtype); ok {
					base, al := g.stripTransparent(src, at, peelAliases)
					return base, slices.Concat(peeled, cn, al), true
				}
			}
			base, al := g.stripTransparent(cur, at, peelAliases)
			return base, append(peeled, al...), true
		}
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
			return 0, nil, false
		}
		if allowCast && dtype != altDtype {
			if src, ok := parsePureCast(p.op); ok && metaMatches(g.meta(src), curShape, altDtype) {
				cur, dtype, peeled = src, altDtype, append(peeled, p)
				continue
			}
		}
		src, ok := firstSlotArg(p.op)
		if !ok || g.meta(src).GetDtype() != dtype || !stepCosSinViewForLayout(p.op, curShape, g.meta(src).GetShape(), b, s, h, c, layout, rank3) {
			return 0, nil, false
		}
		cur, peeled = src, append(peeled, p)
	}
	return 0, nil, false
}

func isAlignedCosShape(sh []int64, b, s, h, c, layout int64, rank3 bool) bool {
	if rank3 {
		return isCosBaseShape(sh, b, s, c)
	}
	if layout == 2 {
		return isAligned4DShape(sh, b, s, h, c)
	}
	return (len(sh) == 2 && sh[0] == s && sh[1] == c) || (len(sh) == 3 && sh[0] == 1 && sh[1] == s && sh[2] == c) ||
		(len(sh) == 4 && (sh[0] == 1 || sh[0] == b) && (sh[1] == 1 || sh[1] == h) && sh[2] == s && sh[3] == c)
}

func stepCosSinViewForLayout(op *pb.FunctionOp, cur, src []int64, b, s, h, c, layout int64, rank3 bool) bool {
	if !rank3 && layout == 2 {
		if op.GetOp() == "aten._unsafe_view.default" {
			return stepCosSinView(&pb.FunctionOp{Op: "aten.view.default", Args: op.GetArgs(), Kwargs: op.GetKwargs()}, cur, src, b, s, h, c)
		}
		if s == 1 && op.GetOp() == "aten.unsqueeze.default" {
			if a, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim"); ok {
				if dim, okD := argNormDim(a[1], len(src)+1); okD && len(src) == 3 && len(cur) == 4 && dim == 1 && cur[2] == 1 && isCosBaseShape(src, b, s, c) {
					return true
				}
			}
		}
		return stepCosSinView(op, cur, src, b, s, h, c)
	}
	switch op.GetOp() {
	case "aten.alias.default", "aten.detach.default", "aten.contiguous.default":
		return len(op.GetArgs()) == 1 && len(op.GetKwargs()) == 0 && slices.Equal(cur, src)
	case "aten.expand.default":
		a, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
		return ok && a[1] != nil && len(src) <= len(cur) && isAlignedCosShape(src, b, s, h, c, layout, rank3) &&
			(rank3 && (len(src) == 2 || src[0] == 1 || src[0] == cur[0]) ||
				!rank3 && (len(src) < 4 || ((src[0] == 1 || src[0] == cur[0]) && (src[1] == 1 || src[1] == cur[1]))))
	case "aten.unsqueeze.default":
		a, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return false
		}
		dim, okD := argNormDim(a[1], len(src)+1)
		if !okD || !isCosBaseShape(src, b, s, c) {
			return false
		}
		if len(src) == 2 && len(cur) == 3 {
			return dim == 0
		}
		return !rank3 && len(src) == 3 && len(cur) == 4 &&
			((dim == 1 && cur[1] == 1) || (dim == 0 && src[0] == 1 && cur[0] == 1) || (s == 1 && dim == 2 && cur[1] == 1))
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		if len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
			return false
		}
		if slices.Equal(cur, src) {
			return true
		}
		if !rank3 && len(cur) == 4 && cur[1] != 1 {
			return false
		}
		if !rank3 && isAlignedCosShape(src, b, s, h, c, 1, false) && (len(src) < 4 || (src[0] == 1 && src[1] == 1)) && (len(cur) < 4 || cur[0] == 1) {
			return true
		}
		curB, srcB := int64(1), int64(1)
		if (!rank3 && len(cur) == 4) || (rank3 && len(cur) == 3) {
			curB = cur[0]
		}
		if len(src) == 3 {
			srcB = src[0]
		}
		return isCosBaseShape(src, b, s, c) && curB == srcB
	}
	return false
}

func findPartnerRopeTerms(g *ssaGraph, cosSlot uint32, qTerm *ssaNode) []*ssaNode {
	queue, seen, seenTerm := []uint32{cosSlot}, map[uint32]bool{cosSlot: true}, map[int]bool{}
	var terms []*ssaNode
	for ; len(queue) > 0; queue = queue[1:] {
		for _, u := range g.uses(queue[0]) {
			if !g.noBarrierBetween(u, qTerm) || len(u.outputs) != 1 {
				continue
			}
			op, out := u.op.GetOp(), u.outputs[0]
			if u.idx > qTerm.idx && slices.Contains(fusedQKRopeTermOps, op) && !seenTerm[u.idx] {
				seenTerm[u.idx], terms = true, append(terms, u)
			}
			if !seen[out] && (cosSinViewOps[op] || op == "aten._unsafe_view.default" ||
				op == "aten._to_copy.default" || op == "aten.to.dtype" || op == "aten.to.dtype_layout" ||
				op == "aten.mul.Tensor" || op == "aten.add.Tensor" || op == "aten.sub.Tensor" ||
				op == "aten.stack.default" || op == "aten.flatten.using_ints") {
				seen[out], queue = true, append(queue, out)
			}
		}
	}
	slices.SortFunc(terms, func(a, b *ssaNode) int { return cmp.Compare(a.idx, b.idx) })
	return terms
}

func branchIntermediatesPrivate(g *ssaGraph, qTerm, kTerm *ssaNode, nodes []*ssaNode) bool {
	inBranch := make(map[int]bool, len(nodes))
	for _, n := range nodes {
		inBranch[n.idx] = true
	}
	for _, n := range nodes {
		if n == qTerm || n == kTerm {
			continue
		}
		for _, out := range n.outputs {
			if g.isGraphOutput(out) {
				return false
			}
			for _, u := range g.uses(out) {
				if !inBranch[u.idx] {
					return false
				}
			}
		}
	}
	return true
}

func parseTwoSlotSeq(args []*pb.OpArg) (uint32, uint32, bool) {
	if len(args) == 0 || args[0] == nil {
		return 0, 0, false
	}
	seq, ok := args[0].GetKind().(*pb.OpArg_SequenceVal)
	if !ok || len(seq.SequenceVal.GetItems()) != 2 {
		return 0, 0, false
	}
	a, okA := argSlot(seq.SequenceVal.GetItems()[0])
	b, okB := argSlot(seq.SequenceVal.GetItems()[1])
	return a, b, okA && okB
}

func pickQKRopeBranchAnchor(g *ssaGraph, q, k qkRopeBranch) *ssaNode {
	minAnchor, maxAnchor := 0, max(q.term.idx, k.term.idx)
	for _, in := range []uint32{q.xSlot, k.xSlot, q.cosSlot, q.sinSlot} {
		if p := g.producer(in); p != nil {
			minAnchor = max(minAnchor, p.idx+1)
		}
	}
	for _, out := range []uint32{q.term.outputs[0], k.term.outputs[0]} {
		for _, u := range g.uses(out) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(min(q.term.idx, k.term.idx), minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], q.term) {
		return nil
	}
	return &g.nodes[idx]
}
