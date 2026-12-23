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
	for _, kAdd := range findCosRopeAdds(g, q.cosSlot, add) {
		k, ok := parseNormRopeBranch(g, kAdd)
		if !ok || k.cosSlot != q.cosSlot || k.sinSlot != q.sinSlot || k.eps != q.eps {
			continue
		}
		km, ks := g.meta(k.xSlot), g.meta(k.xSlot).GetShape()
		if km.GetDtype() != qm.GetDtype() || ks[0] != qs[0] || ks[1] != qs[1] || ks[3] != qs[3] {
			continue
		}
		anchor := pickQKRopeAnchor(g, q, k)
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
	aSlot, bSlot, ok := matchResidualAdd(add.op)
	shape, dtype := g.meta(add.outputs[0]).GetShape(), g.meta(add.outputs[0]).GetDtype()
	if !ok || len(shape) != 4 || !fusedAddRMSNormDtypes[dtype] ||
		shape[0] < 0 || shape[1] < 0 || shape[2] <= 0 || shape[3] <= 0 || shape[3]%2 != 0 {
		return normRopeBranch{}, false
	}
	for _, pair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		if br, ok := parseNormRopePair(g, add, pair[0], pair[1], shape, dtype); ok {
			return br, true
		}
	}
	return normRopeBranch{}, false
}

func parseNormRopePair(g *ssaGraph, add *ssaNode, cosMulSlot, sinMulSlot uint32, shape []int64, dtype string) (normRopeBranch, bool) {
	cosMul, cAl := resolveOp(g, cosMulSlot, add, shape, dtype)
	sinMul, sAl := resolveOp(g, sinMulSlot, add, shape, dtype)
	if cosMul == nil || sinMul == nil {
		return normRopeBranch{}, false
	}
	cm0, cm1, okC := matchBinaryOp(cosMul.op, "aten.mul.Tensor")
	sm0, sm1, okS := matchBinaryOp(sinMul.op, "aten.mul.Tensor")
	if !okC || !okS {
		return normRopeBranch{}, false
	}
	b, s, h, d := shape[0], shape[1], shape[2], shape[3]
	for _, sp := range [2][2]uint32{{sm0, sm1}, {sm1, sm0}} {
		normOut, rotNodes, ok := parseRotateHalf(g, sp[0], add, shape, dtype)
		if !ok {
			continue
		}
		cSlot, xAl := cm1, []*ssaNode(nil)
		if base, al := g.stripTransparent(cm0, add, peelAliases); base == normOut {
			xAl = al
		} else if base, al := g.stripTransparent(cm1, add, peelAliases); base == normOut {
			cSlot, xAl = cm0, al
		} else {
			continue
		}
		norm := g.producer(normOut)
		if !g.noBarrierBetween(norm, add) {
			continue
		}
		xSlot, normDim, wSlot, eps, ok := parseRMSNorm(norm.op)
		cosSlot, cosP, okCos := peelCosSin(g, cSlot, add, b, s, h, d, dtype)
		sinSlot, sinP, okSin := peelCosSin(g, sp[1], add, b, s, h, d, dtype)
		if !ok || normDim != d || !okCos || !okSin ||
			!metaMatches(g.meta(xSlot), shape, dtype) || !metaMatches(g.meta(normOut), shape, dtype) ||
			!metaMatches(g.meta(wSlot), []int64{d}, dtype) || !slices.Equal(g.meta(cosSlot).GetShape(), g.meta(sinSlot).GetShape()) {
			continue
		}
		matched := slices.Concat([]*ssaNode{add, cosMul, sinMul, norm}, cAl, sAl, xAl, rotNodes, cosP, sinP)
		return normRopeBranch{add, norm, xSlot, wSlot, cosSlot, sinSlot, eps, matched}, true
	}
	return normRopeBranch{}, false
}

func parseRotateHalf(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (uint32, []*ssaNode, bool) {
	cat, catAl := resolveOp(g, slot, at, shape, dtype)
	if cat == nil {
		return 0, nil, false
	}
	catArgs, okC := bindOp(cat.op, "aten.cat.default", 0, "tensors", "dim")
	if !okC || !isLastDimArg(catArgs[1], len(shape)) {
		return 0, nil, false
	}
	items := catArgs[0].GetSequenceVal().GetItems()
	if _, okSeq := catArgs[0].GetKind().(*pb.OpArg_SequenceVal); !okSeq || len(items) != 2 {
		return 0, nil, false
	}
	negHiSlot, okA := argSlot(items[0])
	loSlot, okB := argSlot(items[1])
	half := []int64{shape[0], shape[1], shape[2], shape[3] / 2}
	neg, negAl := resolveOp(g, negHiSlot, at, half, dtype)
	if !okA || !okB || neg == nil {
		return 0, nil, false
	}
	negArgs, okN := bindOp(neg.op, "aten.neg.default", 0, "self")
	if !okN {
		return 0, nil, false
	}
	hiArg, okH := argSlot(negArgs[0])
	hiSlice, hiAl := resolveOp(g, hiArg, at, half, dtype)
	loSlice, loAl := resolveOp(g, loSlot, at, half, dtype)
	if !okH || hiSlice == nil || loSlice == nil {
		return 0, nil, false
	}
	hiIn, okHi := parseSliceLastDim(hiSlice.op, len(shape), shape[3], shape[3]/2, shape[3])
	loIn, okLo := parseSliceLastDim(loSlice.op, len(shape), shape[3], 0, shape[3]/2)
	hiNorm, hiNAl := g.stripTransparent(hiIn, at, peelAliases)
	loNorm, loNAl := g.stripTransparent(loIn, at, peelAliases)
	if !okHi || !okLo || hiNorm != loNorm {
		return 0, nil, false
	}
	return hiNorm, slices.Concat([]*ssaNode{cat, neg, hiSlice, loSlice}, catAl, negAl, hiAl, loAl, hiNAl, loNAl), true
}

func peelCosSin(g *ssaGraph, slot uint32, at *ssaNode, b, s, h, d int64, dtype string) (uint32, []*ssaNode, bool) {
	if !isAligned4DShape(g.meta(slot).GetShape(), b, s, h, d) || g.meta(slot).GetDtype() != dtype {
		return 0, nil, false
	}
	cur := slot
	var peeled []*ssaNode
	for range len(g.nodes) {
		curShape := g.meta(cur).GetShape()
		if isCosBaseShape(curShape, b, s, d) {
			base, al := g.stripTransparent(cur, at, peelAliases)
			return base, append(peeled, al...), true
		}
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
			return 0, nil, false
		}
		src, ok := firstSlotArg(p.op)
		if !ok || g.meta(src).GetDtype() != dtype || !stepCosSinView(p.op, curShape, g.meta(src).GetShape(), b, s, h, d) {
			return 0, nil, false
		}
		cur, peeled = src, append(peeled, p)
	}
	return 0, nil, false
}

func isAligned4DShape(sh []int64, b, s, h, d int64) bool {
	return (len(sh) == 3 && sh[0] == s && sh[1] == 1 && sh[2] == d) ||
		(len(sh) == 4 && (sh[0] == 1 || sh[0] == b) && sh[1] == s && (sh[2] == 1 || sh[2] == h) && sh[3] == d)
}

func isCosBaseShape(sh []int64, b, s, d int64) bool {
	return (len(sh) == 2 && sh[0] == s && sh[1] == d) ||
		(len(sh) == 3 && (sh[0] == 1 || sh[0] == b) && sh[1] == s && sh[2] == d)
}

func stepCosSinView(op *pb.FunctionOp, cur, src []int64, b, s, h, d int64) bool {
	switch op.GetOp() {
	case "aten.alias.default", "aten.detach.default", "aten.contiguous.default":
		return len(op.GetArgs()) == 1 && len(op.GetKwargs()) == 0 && slices.Equal(cur, src)
	case "aten.expand.default":
		a, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
		return ok && a[1] != nil && len(src) <= len(cur) && isAligned4DShape(src, b, s, h, d) &&
			(len(src) == 3 || ((src[0] == 1 || src[0] == cur[0]) && (src[2] == 1 || src[2] == cur[2])))
	case "aten.unsqueeze.default":
		a, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return false
		}
		dim, okD := argNormDim(a[1], len(src)+1)
		return okD && ((len(src) == 3 && len(cur) == 4 && dim == 0 && isAligned4DShape(src, b, s, h, d)) ||
			(isCosBaseShape(src, b, s, d) && ((len(src) == 2 && len(cur) == 3 && dim == 1) || (len(src) == 3 && len(cur) == 4 && dim == 2 && cur[2] == 1))))
	case "aten.view.default", "aten.reshape.default":
		if len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
			return false
		}
		if slices.Equal(cur, src) {
			return true
		}
		if len(cur) == 4 && cur[2] != 1 {
			return false
		}
		if isAligned4DShape(src, b, s, h, d) && (len(src) == 3 || (src[0] == 1 && src[2] == 1)) && (len(cur) == 3 || cur[0] == 1) {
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

func findCosRopeAdds(g *ssaGraph, cosSlot uint32, qAdd *ssaNode) []*ssaNode {
	q, seen, seenAdd := []uint32{cosSlot}, map[uint32]bool{cosSlot: true}, map[int]bool{}
	var adds []*ssaNode
	for ; len(q) > 0; q = q[1:] {
		for _, u := range g.uses(q[0]) {
			if !g.noBarrierBetween(u, qAdd) || len(u.outputs) != 1 {
				continue
			}
			out := u.outputs[0]
			if (cosSinViewOps[u.op.GetOp()] || u.op.GetOp() == "aten.mul.Tensor") && !seen[out] {
				seen[out], q = true, append(q, out)
			} else if u.op.GetOp() == "aten.add.Tensor" && u.idx > qAdd.idx && !seenAdd[u.idx] {
				seenAdd[u.idx], adds = true, append(adds, u)
			}
		}
	}
	slices.SortFunc(adds, func(a, b *ssaNode) int { return cmp.Compare(a.idx, b.idx) })
	return adds
}

func pickQKRopeAnchor(g *ssaGraph, q, k normRopeBranch) *ssaNode {
	minAnchor, maxAnchor := 0, max(q.add.idx, k.add.idx)
	for _, in := range []uint32{q.xSlot, k.xSlot, q.wSlot, k.wSlot, q.cosSlot, q.sinSlot} {
		if p := g.producer(in); p != nil {
			minAnchor = max(minAnchor, p.idx+1)
		}
	}
	for _, out := range []uint32{q.add.outputs[0], k.add.outputs[0]} {
		for _, u := range g.uses(out) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(min(q.norm.idx, k.norm.idx), minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], q.add) {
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
