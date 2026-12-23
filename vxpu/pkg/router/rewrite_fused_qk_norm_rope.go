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

var (
	cosSinViewOps = map[string]bool{
		"aten.alias.default": true, "aten.contiguous.default": true, "aten.detach.default": true,
		"aten.expand.default": true, "aten.reshape.default": true, "aten.unsqueeze.default": true,
		"aten.view.default": true,
	}

	normRopeBranchPattern = patResidualAdd(
		patAlias(patOp("aten.mul.Tensor",
			patAlias(patRMSNorm(patSlot("x"), patSlot("w")).as("norm")),
			patSlot("cos_in"),
		).commute().as("cos_mul")),
		patAlias(patOp("aten.mul.Tensor",
			patAlias(patOpNamed("aten.cat.default", []string{"tensors", "dim"},
				patSeq(
					patAlias(patOpNamed("aten.neg.default", []string{"self"},
						patAlias(patSliceLastDim("hi", patAlias(patSlot("norm")))),
					).as("neg")),
					patAlias(patSliceLastDim("lo", patAlias(patSlot("norm")))),
				),
				patInt("cat_dim"),
			).as("cat")),
			patSlot("sin_in"),
		).commute().as("sin_mul")),
	).commute().as("add")
)

func patSliceLastDim(prefix string, src ssaPattern) ssaPattern {
	return patOpNamed("aten.slice.Tensor", []string{"self", "dim", "start", "end", "step"},
		src, patInt(prefix+"_dim"), patInt(prefix+"_start").orNone(), patInt(prefix+"_end").orNone(), patInt(prefix+"_step").orOmitted(),
	).as(prefix)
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
	// b, s, and d are the shared batch, sequence, and head dimensions.
	b, s, d int64
	// dtype is the shared branch tensor dtype.
	dtype string
	// matched holds all pure SSA nodes matched as part of this branch.
	matched []*ssaNode
}

func matchFusedQKNormRope(g *ssaGraph, add *ssaNode) *ssaRewrite {
	q, ok := parseNormRopeBranch(g, add)
	if !ok {
		return nil
	}
	for _, kAdd := range findCosRopeAdds(g, q.cosSlot, add) {
		k, ok := parseNormRopeBranch(g, kAdd)
		if !ok || k.cosSlot != q.cosSlot || k.sinSlot != q.sinSlot || k.eps != q.eps ||
			k.dtype != q.dtype || k.b != q.b || k.s != q.s || k.d != q.d {
			continue
		}
		anchor := pickQKRopeAnchor(g, q, k)
		if anchor == nil {
			continue
		}
		rw := g.newRewrite(anchor, slices.Concat(q.matched, k.matched)...)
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
	if len(g.meta(add.outputs[0]).GetShape()) != 4 {
		return normRopeBranch{}, false
	}
	var br normRopeBranch
	_, ok := matchPattern(g, add, &normRopeBranchPattern, func(e *patEnv) bool {
		addOut, cosMul, sinMul := add.outputs[0], e.slot("cos_mul"), e.slot("sin_mul")
		catOut, negOut, hiOut, loOut := e.slot("cat"), e.slot("neg"), e.slot("hi"), e.slot("lo")
		normOut, x, w := e.slot("norm"), e.slot("x"), e.slot("w")
		eps, okEps := e.floatVal("eps")
		if !okEps || eps < 0 ||
			!e.unifyDtype(g, "dt", fusedAddRMSNormDtypes, addOut, cosMul, sinMul, catOut, negOut, hiOut, loOut, normOut, x, w) ||
			!e.unifyShape(g, []string{"B", "S", "H", "D"}, addOut, cosMul, sinMul, catOut, normOut, x) {
			return false
		}
		b, s, h, d := e.dim("B"), e.dim("S"), e.dim("H"), e.dim("D")
		if h <= 0 || d <= 0 || d%2 != 0 || e.intOr("norm_dim", 0) != d || !isLastDim(e.intOr("cat_dim", 0), 4) ||
			!e.bindDim("half", d/2) ||
			!e.unifyShape(g, []string{"B", "S", "H", "half"}, negOut, hiOut, loOut) ||
			!e.unifyShape(g, []string{"D"}, w) ||
			!matchSliceLastDimBounds(e, "hi", 4, d, d/2, d) ||
			!matchSliceLastDimBounds(e, "lo", 4, d, 0, d/2) {
			return false
		}
		dt := e.dtype("dt")
		cosSlot, cosP, okCos := peelCosSin(g, e.slot("cos_in"), add, b, s, h, d, dt)
		sinSlot, sinP, okSin := peelCosSin(g, e.slot("sin_in"), add, b, s, h, d, dt)
		if !okCos || !okSin || !slices.Equal(g.meta(cosSlot).GetShape(), g.meta(sinSlot).GetShape()) {
			return false
		}
		br = normRopeBranch{
			add: add, norm: e.node("norm"), xSlot: x, wSlot: w,
			cosSlot: cosSlot, sinSlot: sinSlot, eps: eps,
			b: b, s: s, d: d, dtype: dt, matched: slices.Concat(e.matched, cosP, sinP),
		}
		return true
	})
	return br, ok
}

func matchSliceLastDimBounds(e *patEnv, prefix string, rank int, dimLen, wantStart, wantEnd int64) bool {
	clamp := func(key string, def int64) int64 {
		v, ok := e.intVal(key)
		if !ok {
			return def
		}
		if v < 0 {
			v += dimLen
		}
		return min(max(v, 0), dimLen)
	}
	return isLastDim(e.intOr(prefix+"_dim", 0), rank) && e.intOr(prefix+"_step", 1) == 1 &&
		clamp(prefix+"_start", 0) == wantStart && clamp(prefix+"_end", dimLen) == wantEnd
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
