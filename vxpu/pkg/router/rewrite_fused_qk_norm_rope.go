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
	fusedQKNormRopeRuleName  = "fused_qk_norm_rope"
	fusedQKNormRopeCatalogOp = "vxpu::fused_qk_norm_rope"
	fusedQKNormRopeWorkerOp  = "vxpu.fused_qk_norm_rope.default"
)

var cosSinViewOps = map[string]bool{
	"aten.alias.default": true, "aten.contiguous.default": true, "aten.detach.default": true,
	"aten.expand.default": true, "aten.reshape.default": true, "aten.unsqueeze.default": true,
	"aten.view.default": true,
}

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      fusedQKNormRopeRuleName,
		catalogOp: fusedQKNormRopeCatalogOp,
		opNames:   []string{"aten.add.Tensor"},
		pureOps:   []string{fusedQKNormRopeWorkerOp},
		match:     matchFusedQKNormRope,
	})
}

type normRopeBranch struct {
	// add is the terminal RoPE addition node producing the rotated branch output.
	add *ssaNode
	// norm is the per-head RMSNorm node feeding the RoPE branch.
	norm *ssaNode
	// xSlot is the pre-norm input tensor slot with shape [B, S, H, D].
	xSlot uint32
	// wSlot is the RMSNorm weight tensor slot with shape [D].
	wSlot uint32
	// cosSlot is the resolved base cosine tensor slot shared with the partner branch.
	cosSlot uint32
	// sinSlot is the resolved base sine tensor slot shared with the partner branch.
	sinSlot uint32
	// eps is the validated RMSNorm epsilon value.
	eps float64
	// matched holds all pure SSA nodes matched as part of this branch.
	matched []*ssaNode
}

func matchFusedQKNormRope(g *ssaGraph, add *ssaNode) *ssaRewrite {
	q, ok := parseNormRopeBranch(g, add)
	if !ok {
		return nil
	}
	qm, qs := g.meta(q.xSlot), g.meta(q.xSlot).GetShape()
	for _, kAdd := range findCosRopeTerms(g, q.cosSlot, add, nil, []string{"aten.add.Tensor"}) {
		k, ok := parseNormRopeBranch(g, kAdd)
		if !ok || k.cosSlot != q.cosSlot || k.sinSlot != q.sinSlot || k.eps != q.eps {
			continue
		}
		km, ks := g.meta(k.xSlot), g.meta(k.xSlot).GetShape()
		if km.GetDtype() != qm.GetDtype() || ks[0] != qs[0] || ks[1] != qs[1] || ks[3] != qs[3] {
			continue
		}
		anchor := pickQKRopeAnchor(g, q.add, k.add, min(q.norm.idx, k.norm.idx), q.xSlot, k.xSlot, q.wSlot, k.wSlot, q.cosSlot, q.sinSlot)
		if anchor == nil {
			continue
		}
		rw := g.newRewrite(anchor, append(slices.Clone(q.matched), k.matched...)...)
		qOut, kOut := q.add.outputs[0], k.add.outputs[0]
		outs := rw.emit(&pb.FunctionOp{
			Op: fusedQKNormRopeWorkerOp, UnpackOutputs: 2,
			Args: []*pb.OpArg{
				opSlotArg(q.xSlot), opSlotArg(k.xSlot), opSlotArg(q.wSlot), opSlotArg(k.wSlot),
				opSlotArg(q.cosSlot), opSlotArg(q.sinSlot), {Kind: &pb.OpArg_FloatVal{FloatVal: q.eps}},
			},
			ProvenanceId: firstProvenance(q.add, k.add, q.norm, k.norm),
		}, g.meta(qOut), g.meta(kOut))
		rw.replaceSlot(qOut, outs[0])
		rw.replaceSlot(kOut, outs[1])
		return rw
	}
	return nil
}

func parseNormRopeBranch(g *ssaGraph, add *ssaNode) (normRopeBranch, bool) {
	shape, dtype := g.meta(add.outputs[0]).GetShape(), g.meta(add.outputs[0]).GetDtype()
	if len(shape) != 4 || !fusedAddRMSNormDtypes[dtype] ||
		shape[0] < 0 || shape[1] < 0 || shape[2] <= 0 || shape[3] <= 0 || shape[3]%2 != 0 {
		return normRopeBranch{}, false
	}
	normOut, cosSlot, sinSlot, branchNodes, cosSinNodes, ok := parseRotateHalfAdd(g, add, shape, dtype, 2, shape[0], shape[1], shape[2])
	if !ok {
		return normRopeBranch{}, false
	}
	norm := g.producer(normOut)
	if !g.noBarrierBetween(norm, add) {
		return normRopeBranch{}, false
	}
	xSlot, normDim, wSlot, eps, okN := parseRMSNorm(norm.op)
	if !okN || normDim != shape[3] || !metaMatches(g.meta(xSlot), shape, dtype) ||
		!metaMatches(g.meta(normOut), shape, dtype) || !metaMatches(g.meta(wSlot), []int64{shape[3]}, dtype) {
		return normRopeBranch{}, false
	}
	return normRopeBranch{add, norm, xSlot, wSlot, cosSlot, sinSlot, eps, slices.Concat(branchNodes, []*ssaNode{norm}, cosSinNodes)}, true
}

func parseRotateHalfAdd(g *ssaGraph, add *ssaNode, shape []int64, dtype string, layout, b, s, h int64) (uint32, uint32, uint32, []*ssaNode, []*ssaNode, bool) {
	aSlot, bSlot, ok := matchResidualAdd(add.op)
	if !ok {
		return 0, 0, 0, nil, nil, false
	}
	for _, pair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		cosMul, cAl := resolveOp(g, pair[0], add, shape, dtype)
		sinMul, sAl := resolveOp(g, pair[1], add, shape, dtype)
		if cosMul == nil || sinMul == nil {
			continue
		}
		cm0, cm1, okC := matchBinaryOp(cosMul.op, "aten.mul.Tensor")
		sm0, sm1, okS := matchBinaryOp(sinMul.op, "aten.mul.Tensor")
		if !okC || !okS {
			continue
		}
		for _, sp := range [2][2]uint32{{sm0, sm1}, {sm1, sm0}} {
			xSlot, rotNodes, okRot := parseRotateHalf(g, sp[0], add, shape, dtype)
			if !okRot {
				continue
			}
			cSlot, xAl, okX := matchOtherMulOperand(g, add, cm0, cm1, xSlot)
			if !okX {
				continue
			}
			cosSlot, cosP, okCos := peelCosSinForLayout(g, cSlot, add, b, s, h, shape[3], layout, false, dtype, "")
			sinSlot, sinP, okSin := peelCosSinForLayout(g, sp[1], add, b, s, h, shape[3], layout, false, dtype, "")
			if okCos && okSin && metaMatches(g.meta(cosSlot), g.meta(sinSlot).GetShape(), g.meta(sinSlot).GetDtype()) {
				return xSlot, cosSlot, sinSlot, slices.Concat([]*ssaNode{add, cosMul, sinMul}, cAl, sAl, xAl, rotNodes), slices.Concat(cosP, sinP), true
			}
		}
	}
	return 0, 0, 0, nil, nil, false
}

func parseRotateHalf(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (uint32, []*ssaNode, bool) {
	cat, catAl := resolveOp(g, slot, at, shape, dtype)
	if cat == nil {
		return 0, nil, false
	}
	catArgs, okC := bindOp(cat.op, "aten.cat.default", 0, "tensors", "dim")
	negHiSlot, loSlot, okPair := parseTwoSlotSeq(catArgs)
	half := []int64{shape[0], shape[1], shape[2], shape[3] / 2}
	neg, negAl := resolveOp(g, negHiSlot, at, half, dtype)
	if !okC || !okPair || !isLastDimArg(catArgs[1], len(shape)) || neg == nil {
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
	xSlot, splitNodes, okSp := parseLastDimPartition(g, loSlot, hiArg, at, shape, dtype, shape[3]/2, shape[3]/2)
	if !okSp {
		return 0, nil, false
	}
	return xSlot, slices.Concat([]*ssaNode{cat, neg}, catAl, negAl, splitNodes), true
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

func peelCosSinForLayout(g *ssaGraph, slot uint32, at *ssaNode, b, s, h, d, layout int64, rank3 bool, curDtype, castToDtype string) (uint32, []*ssaNode, bool) {
	if !isAlignedCosShape(g.meta(slot).GetShape(), b, s, h, d, layout, rank3) || g.meta(slot).GetDtype() != curDtype {
		return 0, nil, false
	}
	cur, dtype := slot, curDtype
	var peeled []*ssaNode
	for range len(g.nodes) {
		curShape := g.meta(cur).GetShape()
		if isCosBaseShape(curShape, b, s, d) {
			if castToDtype != "" && dtype != castToDtype {
				if src, cn, ok := peelCastOp(g, cur, at, curShape, castToDtype); ok {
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
		if castToDtype != "" && dtype != castToDtype {
			if src, ok := parsePureCast(p.op); ok && metaMatches(g.meta(src), curShape, castToDtype) {
				cur, dtype, peeled = src, castToDtype, append(peeled, p)
				continue
			}
		}
		src, ok := firstSlotArg(p.op)
		if !ok || g.meta(src).GetDtype() != dtype || !stepCosSinViewForLayout(p.op, curShape, g.meta(src).GetShape(), b, s, h, d, layout) {
			return 0, nil, false
		}
		cur, peeled = src, append(peeled, p)
	}
	return 0, nil, false
}

func isAlignedCosShape(sh []int64, b, s, h, d, layout int64, rank3 bool) bool {
	if rank3 {
		return isCosBaseShape(sh, b, s, d)
	}
	if layout == 1 {
		return (len(sh) == 2 && sh[0] == s && sh[1] == d) || (len(sh) == 3 && sh[0] == 1 && sh[1] == s && sh[2] == d) ||
			(len(sh) == 4 && (sh[0] == 1 || sh[0] == b) && (sh[1] == 1 || sh[1] == h) && sh[2] == s && sh[3] == d)
	}
	return (len(sh) == 3 && sh[0] == s && sh[1] == 1 && sh[2] == d) ||
		(len(sh) == 4 && (sh[0] == 1 || sh[0] == b) && sh[1] == s && (sh[2] == 1 || sh[2] == h) && sh[3] == d)
}

func isCosBaseShape(sh []int64, b, s, d int64) bool {
	return (len(sh) == 2 && sh[0] == s && sh[1] == d) ||
		(len(sh) == 3 && (sh[0] == 1 || sh[0] == b) && sh[1] == s && sh[2] == d)
}

func stepCosSinViewForLayout(op *pb.FunctionOp, cur, src []int64, b, s, h, d, layout int64) bool {
	switch op.GetOp() {
	case "aten.alias.default", "aten.detach.default", "aten.contiguous.default":
		return len(op.GetArgs()) == 1 && len(op.GetKwargs()) == 0 && slices.Equal(cur, src)
	case "aten.expand.default":
		a, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
		return ok && a[1] != nil && len(src) <= len(cur) && isAlignedCosShape(src, b, s, h, d, layout, false) &&
			(len(src) < 4 || ((src[0] == 1 || src[0] == cur[0]) && (src[layout] == 1 || src[layout] == cur[layout])))
	case "aten.unsqueeze.default":
		a, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return false
		}
		dim, okD := argNormDim(a[1], len(src)+1)
		if !okD {
			return false
		}
		if len(src) == 2 && len(cur) == 3 && isCosBaseShape(src, b, s, d) {
			return (layout == 1 && dim == 0) || (layout == 2 && dim == 1)
		}
		if len(src) == 3 && len(cur) == 4 {
			if layout == 2 && dim == 0 && isAlignedCosShape(src, b, s, h, d, 2, false) {
				return true
			}
			if isCosBaseShape(src, b, s, d) && cur[layout] == 1 {
				if layout == 1 {
					return dim == 1 || (dim == 0 && src[0] == 1 && cur[0] == 1) || (s == 1 && dim == 2)
				}
				return dim == 2 || (s == 1 && dim == 1)
			}
		}
		return false
	case "aten.view.default", "aten.reshape.default":
		if len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
			return false
		}
		if slices.Equal(cur, src) {
			return true
		}
		if len(cur) == 4 && cur[layout] != 1 {
			return false
		}
		if isAlignedCosShape(src, b, s, h, d, layout, false) &&
			(len(src) < 4 || (src[0] == 1 && src[layout] == 1)) && (len(cur) < 4 || cur[0] == 1) {
			return true
		}
		curB, srcB := int64(1), int64(1)
		if len(cur) == 4 {
			curB = cur[0]
		}
		if len(src) == 3 {
			srcB = src[0]
		}
		return isCosBaseShape(src, b, s, d) && curB == srcB
	}
	return false
}

func findCosRopeTerms(g *ssaGraph, cosSlot uint32, qTerm *ssaNode, extraTraverse map[string]bool, termOps []string) []*ssaNode {
	queue, seen, seenTerm := []uint32{cosSlot}, map[uint32]bool{cosSlot: true}, map[int]bool{}
	var terms []*ssaNode
	for ; len(queue) > 0; queue = queue[1:] {
		for _, u := range g.uses(queue[0]) {
			if !g.noBarrierBetween(u, qTerm) || len(u.outputs) != 1 {
				continue
			}
			op, out := u.op.GetOp(), u.outputs[0]
			if u.idx > qTerm.idx && slices.Contains(termOps, op) && !seenTerm[u.idx] {
				seenTerm[u.idx], terms = true, append(terms, u)
			}
			if !seen[out] && (cosSinViewOps[op] || op == "aten.mul.Tensor" || extraTraverse[op]) {
				seen[out], queue = true, append(queue, out)
			}
		}
	}
	slices.SortFunc(terms, func(a, b *ssaNode) int { return cmp.Compare(a.idx, b.idx) })
	return terms
}

func pickQKRopeAnchor(g *ssaGraph, qTerm, kTerm *ssaNode, preferredIdx int, inputs ...uint32) *ssaNode {
	minAnchor, maxAnchor := 0, max(qTerm.idx, kTerm.idx)
	for _, in := range inputs {
		if p := g.producer(in); p != nil {
			minAnchor = max(minAnchor, p.idx+1)
		}
	}
	for _, out := range []uint32{qTerm.outputs[0], kTerm.outputs[0]} {
		for _, u := range g.uses(out) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(preferredIdx, minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], qTerm) {
		return nil
	}
	return &g.nodes[idx]
}

func resolveOp(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (*ssaNode, []*ssaNode) {
	base, al := g.stripTransparent(slot, at, peelAliases)
	p := g.producer(base)
	if !g.noBarrierBetween(p, at) || !metaMatches(g.meta(base), shape, dtype) {
		return nil, nil
	}
	return p, al
}

func parseSliceLastDim(op *pb.FunctionOp, rank int, dimLen, wantStart, wantEnd int64) (uint32, bool) {
	args, ok := bindOp(op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step")
	if !ok || !isLastDimArg(args[1], rank) {
		return 0, false
	}
	src, okS := argSlot(args[0])
	clamp := func(arg *pb.OpArg, def int64) (int64, bool) {
		if isNoneArg(arg) {
			return def, true
		}
		v, ok := argInt(arg)
		if v < 0 {
			v += dimLen
		}
		return min(max(v, 0), dimLen), ok
	}
	start, okSt := clamp(args[2], 0)
	end, okEn := clamp(args[3], dimLen)
	step, okStep := int64(1), true
	if args[4] != nil {
		step, okStep = argInt(args[4])
	}
	return src, okS && okSt && okEn && okStep && step == 1 && start == wantStart && end == wantEnd
}
