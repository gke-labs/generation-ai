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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	gqaAttentionRuleName   = "gqa_attention"
	gqaAttentionCatalogOp  = "vxpu::gqa_attention"
	gqaAttentionWorkerOp   = "vxpu.gqa_attention.default"
	gqaAttentionMaxRows    = 8
	gqaAttentionMaxHeadDim = 256
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      gqaAttentionRuleName,
		catalogOp: gqaAttentionCatalogOp,
		opNames:   []string{"aten.scaled_dot_product_attention.default"},
		pureOps:   []string{gqaAttentionWorkerOp},
		match:     matchGQAAttentionDecode,
	})
}

var (
	sdpaArgNames   = []string{"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
	arangeArgNames = map[string][]string{
		"aten.arange.default":    {"end", "dtype", "layout", "device", "pin_memory"},
		"aten.arange.start":      {"start", "end", "dtype", "layout", "device", "pin_memory"},
		"aten.arange.start_step": {"start", "end", "step", "dtype", "layout", "device", "pin_memory"},
	}
	// kvStateMutatorOps allowlists in-place ops that mutate only arg 0.
	kvStateMutatorOps = map[string]bool{
		"aten.copy_.default": true, "aten.fill_.Scalar": true, "aten.index_copy_.default": true,
		"aten.index_put_.default": true, "aten.scatter_.src": true, "aten.scatter_.value": true, "aten.zero_.default": true,
	}
)

type sdpaCall struct {
	// qSlot, kSlot, vSlot, and maskSlot are the four tensor arguments to SDPA.
	qSlot, kSlot, vSlot, maskSlot uint32
	// scale is the explicit positive attention scale, or 0 when omitted or None.
	scale float64
	// enableGQA reports whether SDPA enabled native grouped-query attention.
	enableGQA bool
}

func bindOpArgs(op *pb.FunctionOp, names ...string) ([]*pb.OpArg, bool) {
	if op.GetUnpackOutputs() != 0 || len(op.GetArgs()) > len(names) {
		return nil, false
	}
	bound := make([]*pb.OpArg, len(names))
	for i, arg := range op.GetArgs() {
		if arg == nil || arg.GetKind() == nil {
			return nil, false
		}
		bound[i] = arg
	}
	for _, kw := range op.GetKwargs() {
		idx, v := slices.Index(names, kw.GetName()), kw.GetValue()
		if idx < 0 || bound[idx] != nil || v == nil || v.GetKind() == nil {
			return nil, false
		}
		bound[idx] = v
	}
	return bound, true
}

func isKind[T any](a *pb.OpArg) bool { _, ok := a.GetKind().(T); return ok }
func isPosDtype(dt string) bool      { return dt == "int32" || dt == "int64" }
func allOnes(s []int64) bool         { return !slices.ContainsFunc(s, func(d int64) bool { return d != 1 }) }
func intArgEq(a *pb.OpArg, w int64) bool {
	v, ok := a.GetKind().(*pb.OpArg_IntVal)
	return ok && v.IntVal == w
}
func isZeroArg(a *pb.OpArg) bool {
	f, ok := a.GetKind().(*pb.OpArg_FloatVal)
	return (ok && !math.IsNaN(f.FloatVal) && f.FloatVal == 0) || intArgEq(a, 0)
}
func isWideningPosCast(inDt, outDt string) bool {
	return isPosDtype(inDt) && (inDt == outDt || (inDt == "int32" && outDt == "int64"))
}
func sdpaIsPure(op *pb.FunctionOp) bool {
	b, ok := bindOpArgs(op, sdpaArgNames...)
	return ok && (b[4] == nil || isZeroArg(b[4]))
}

func parseSDPA(op *pb.FunctionOp) (sdpaCall, bool) {
	b, ok := bindOpArgs(op, sdpaArgNames...)
	if !ok {
		return sdpaCall{}, false
	}
	q, okQ := b[0].GetKind().(*pb.OpArg_ValueSlot)
	k, okK := b[1].GetKind().(*pb.OpArg_ValueSlot)
	v, okV := b[2].GetKind().(*pb.OpArg_ValueSlot)
	m, okM := b[3].GetKind().(*pb.OpArg_ValueSlot)
	c, okC := b[5].GetKind().(*pb.OpArg_BoolVal)
	gqa, okG := b[7].GetKind().(*pb.OpArg_BoolVal)
	if !okQ || !okK || !okV || !okM || (b[4] != nil && !isZeroArg(b[4])) || (b[5] != nil && (!okC || c.BoolVal)) || (b[7] != nil && !okG) {
		return sdpaCall{}, false
	}
	call := sdpaCall{qSlot: q.ValueSlot, kSlot: k.ValueSlot, vSlot: v.ValueSlot, maskSlot: m.ValueSlot, enableGQA: b[7] != nil && gqa.BoolVal}
	if b[6] != nil && !isKind[*pb.OpArg_NoneVal](b[6]) {
		if f, ok := b[6].GetKind().(*pb.OpArg_FloatVal); ok && !math.IsNaN(f.FloatVal) && !math.IsInf(f.FloatVal, 0) && f.FloatVal > 0 {
			call.scale = f.FloatVal
		} else if i, ok := b[6].GetKind().(*pb.OpArg_IntVal); ok && i.IntVal > 0 && i.IntVal <= 1<<53 {
			call.scale = float64(i.IntVal)
		} else {
			return sdpaCall{}, false
		}
	}
	return call, true
}

// matchGQAAttentionDecode rewrites static-KV-cache decode SDPA into
// vxpu.gqa_attention.default when the mask is a pure contiguous
// arange(S_max) <= cache_position predicate and the tensors satisfy the
// vxpu::gqa_attention kernel contract (B*M <= 8, head_dim <= 256, Hq % Hkv == 0,
// matching floating dtypes, dropout_p == 0, is_causal == false).
func matchGQAAttentionDecode(g *ssaGraph, sdpa *ssaNode) *ssaRewrite {
	call, ok := parseSDPA(sdpa.op)
	if !ok {
		return nil
	}
	qs, dt, ks, out := g.meta(call.qSlot).GetShape(), g.meta(call.qSlot).GetDtype(), g.meta(call.kSlot).GetShape(), sdpa.outputs[0]
	if !fusedAddRMSNormDtypes[dt] || len(qs) != 4 || len(ks) != 4 || !metaMatches(g.meta(out), qs, dt) ||
		!metaMatches(g.meta(call.kSlot), ks, dt) || !metaMatches(g.meta(call.vSlot), ks, dt) {
		return nil
	}
	bsz, hq, m, headDim, hk, sMax := qs[0], qs[1], qs[2], qs[3], ks[1], ks[2]
	if bsz <= 0 || hq <= 0 || m <= 0 || headDim <= 0 || hk <= 0 || sMax <= 0 || ks[0] != bsz || ks[3] != headDim ||
		(hk != hq && (!call.enableGQA || hq%hk != 0)) || m > gqaAttentionMaxRows || bsz > gqaAttentionMaxRows/m || headDim > gqaAttentionMaxHeadDim {
		return nil
	}
	kCache, vCache, matched := call.kSlot, call.vSlot, []*ssaNode{sdpa}
	if ku, kn, okK := unwrapRepeatKV(g, call.kSlot, sdpa, bsz, hk, sMax, headDim, dt); okK {
		if vu, vn, okV := unwrapRepeatKV(g, call.vSlot, sdpa, bsz, hk, sMax, headDim, dt); okV &&
			slices.Equal(g.meta(ku).GetShape(), g.meta(vu).GetShape()) && hq%g.meta(ku).GetShape()[1] == 0 {
			kCache, vCache, matched = ku, vu, append(append(matched, kn...), vn...)
		}
	}
	cpSlot, maskNodes, ok := matchCausalDecodeMask(g, call.maskSlot, bsz, hq, m, sMax)
	if !ok || !g.definedBefore(cpSlot, sdpa) || !maskSafeAt(g, cpSlot, maskNodes, sdpa) {
		return nil
	}
	for _, n := range maskNodes {
		if n.barrierEpoch == sdpa.barrierEpoch {
			matched = append(matched, n)
		}
	}
	scale := call.scale
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headDim))
	}
	slot := func(s uint32) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_ValueSlot{ValueSlot: s}} }
	rw := g.newRewrite(sdpa, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op:           gqaAttentionWorkerOp,
		Args:         []*pb.OpArg{slot(call.qSlot), slot(kCache), slot(vCache), slot(cpSlot), {Kind: &pb.OpArg_FloatVal{FloatVal: scale}}},
		ProvenanceId: sdpa.op.GetProvenanceId(),
	}, g.meta(out))
	rw.replaceSlot(out, outs[0])
	return rw
}

func stepShapeOp(g *ssaGraph, p *ssaNode, cur uint32, allowCopy bool, allowCast func(string, string) bool) (uint32, bool, bool) {
	if p == nil || !p.pure || p.op.GetUnpackOutputs() != 0 {
		return 0, false, false
	}
	op, outMeta := p.op, g.meta(cur)
	if allowCast != nil {
		if s, ok := parsePureCast(op); ok && sameValidShape(g.meta(s), outMeta, false) && allowCast(g.meta(s).GetDtype(), outMeta.GetDtype()) {
			return s, true, true
		}
	}
	s, ok := firstSlotArg(op)
	if !ok || g.meta(s).GetDtype() != outMeta.GetDtype() {
		return 0, false, false
	}
	same, inR, outR := sameValidShape(g.meta(s), outMeta, true), len(g.meta(s).GetShape()), len(outMeta.GetShape())
	switch op.GetOp() {
	case "aten.alias.default", "aten.detach.default":
		return s, true, same && len(op.GetArgs()) == 1 && len(op.GetKwargs()) == 0
	case "aten.contiguous.default", "aten.clone.default":
		return s, true, allowCopy && same && len(op.GetArgs()) == 1 && !slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() != "memory_format" })
	case "aten.slice.Tensor":
		b, ok := bindOpArgs(op, "self", "dim", "start", "end", "step")
		return s, true, same && ok && (b[2] == nil || isKind[*pb.OpArg_NoneVal](b[2]) || intArgEq(b[2], 0)) && (b[4] == nil || intArgEq(b[4], 1))
	case "aten.view.default", "aten.reshape.default":
		return s, same, len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0
	case "aten.unsqueeze.default":
		b, ok := bindOpArgs(op, "self", "dim")
		return s, false, ok && b[0] != nil && isKind[*pb.OpArg_IntVal](b[1]) && inR+1 == outR
	case "aten.expand.default":
		b, ok := bindOpArgs(op, "self", "size", "implicit")
		return s, false, ok && b[0] != nil && b[1] != nil && inR <= outR && (b[2] == nil || isKind[*pb.OpArg_BoolVal](b[2]))
	}
	return 0, false, false
}

func peelChain(g *ssaGraph, start uint32, anchor *ssaNode, allowCopy bool, stop func(*ssaNode, uint32) bool, allowCast func(string, string) bool, allowShape func(string, []int64, []int64) bool) (uint32, *ssaNode, []*ssaNode) {
	var nodes []*ssaNode
	for cur := start; ; {
		p := g.producer(cur)
		if p == nil || !p.pure || (anchor != nil && !g.noBarrierBetween(p, anchor)) {
			return cur, nil, nodes
		}
		if stop != nil && stop(p, cur) {
			return cur, p, nodes
		}
		src, id, ok := stepShapeOp(g, p, cur, allowCopy, allowCast)
		if !ok || (!id && (allowShape == nil || !allowShape(p.op.GetOp(), g.meta(src).GetShape(), g.meta(cur).GetShape()))) {
			return cur, nil, nodes
		}
		nodes, cur = append(nodes, p), src
	}
}

func unwrapRepeatKV(g *ssaGraph, slot uint32, anchor *ssaNode, bsz, hk, sMax, headDim int64, dtype string) (uint32, []*ssaNode, bool) {
	var nodes []*ssaNode
	step := func(s uint32, cp bool, ops ...string) (uint32, uint32, bool) {
		cur, _, ns := peelChain(g, s, anchor, cp, nil, nil, nil)
		p := g.producer(cur)
		src, _, ok := stepShapeOp(g, p, cur, false, nil)
		if !g.noBarrierBetween(p, anchor) || !ok || !slices.Contains(ops, p.op.GetOp()) {
			return 0, 0, false
		}
		nodes = append(append(nodes, ns...), p)
		return cur, src, true
	}
	_, flatSrc, ok := step(slot, false, "aten.reshape.default", "aten.view.default")
	if !ok {
		return 0, nil, false
	}
	expOut, expSrc, ok := step(flatSrc, true, "aten.expand.default")
	es := g.meta(expOut).GetShape()
	if !ok || len(es) != 5 || g.meta(expOut).GetDtype() != dtype || es[0] != bsz || es[1] <= 0 || es[2] <= 1 ||
		es[1]*es[2] != hk || es[3] != sMax || es[4] != headDim || !metaMatches(g.meta(expSrc), []int64{bsz, es[1], 1, sMax, headDim}, dtype) {
		return 0, nil, false
	}
	_, src, ok := step(expSrc, false, "aten.unsqueeze.default", "aten.view.default", "aten.reshape.default")
	if !ok || !metaMatches(g.meta(src), []int64{bsz, es[1], sMax, headDim}, dtype) {
		return 0, nil, false
	}
	base, _, tail := peelChain(g, src, anchor, false, nil, nil, nil)
	return base, append(nodes, tail...), true
}

func matchCausalDecodeMask(g *ssaGraph, maskSlot uint32, bsz, hq, m, sMax int64) (uint32, []*ssaNode, bool) {
	ms := g.meta(maskSlot).GetShape()
	hasTail := func(s []int64) bool { return len(s) >= 2 && len(s) <= 4 && s[len(s)-2] == m && s[len(s)-1] == sMax }
	if g.meta(maskSlot).GetDtype() != "bool" || !hasTail(ms) || (len(ms) == 3 && ms[0] != 1 && ms[0] != hq) ||
		(len(ms) == 4 && ((ms[0] != 1 && ms[0] != bsz) || (ms[1] != 1 && ms[1] != hq))) {
		return 0, nil, false
	}
	cur, cmp, nodes := peelChain(g, maskSlot, nil, true,
		func(p *ssaNode, _ uint32) bool {
			return p.op.GetOp() == "aten.le.Tensor" || p.op.GetOp() == "aten.ge.Tensor"
		},
		func(inDt, outDt string) bool { return inDt == "bool" && outDt == "bool" },
		func(opName string, in, out []int64) bool {
			return hasTail(in) && (opName == "aten.unsqueeze.default" || opName == "aten.expand.default" || (allOnes(out[:len(out)-2]) && allOnes(in[:len(in)-2])))
		},
	)
	if cs := g.meta(cur).GetShape(); cmp == nil || cmp.op.GetUnpackOutputs() != 0 || len(cmp.op.GetArgs()) != 2 || len(cmp.op.GetKwargs()) != 0 || !hasTail(cs) || !allOnes(cs[:len(cs)-2]) {
		return 0, nil, false
	}
	lhs, okL := cmp.op.GetArgs()[0].GetKind().(*pb.OpArg_ValueSlot)
	rhs, okR := cmp.op.GetArgs()[1].GetKind().(*pb.OpArg_ValueSlot)
	if !okL || !okR {
		return 0, nil, false
	}
	kvSlot, qpSlot := lhs.ValueSlot, rhs.ValueSlot
	if cmp.op.GetOp() == "aten.ge.Tensor" {
		kvSlot, qpSlot = qpSlot, kvSlot
	}
	isKV := func(s []int64) bool {
		return len(s) >= 1 && len(s) <= 4 && s[len(s)-1] == sMax && allOnes(s[:len(s)-1])
	}
	if ks := g.meta(kvSlot).GetShape(); !isPosDtype(g.meta(kvSlot).GetDtype()) || len(ks) < 1 || len(ks) > 4 || ks[len(ks)-1] != sMax {
		return 0, nil, false
	}
	_, arange, kvNodes := peelChain(g, kvSlot, nil, true,
		func(p *ssaNode, cur uint32) bool { return matchZeroStepArange(p.op, g.meta(cur), sMax) },
		isWideningPosCast, func(opName string, in, out []int64) bool {
			return isKV(in) && (opName == "aten.expand.default" || isKV(out))
		},
	)
	cpSlot, qpNodes, okQ := matchCachePosOperand(g, qpSlot, m)
	return cpSlot, append(append(append(append(nodes, cmp), kvNodes...), arange), qpNodes...), arange != nil && okQ
}

func matchZeroStepArange(op *pb.FunctionOp, meta *pb.SlotMeta, sMax int64) bool {
	names, ok := arangeArgNames[op.GetOp()]
	if !ok || !isPosDtype(meta.GetDtype()) || !slices.Equal(meta.GetShape(), []int64{sMax}) || (meta.GetDtype() == "int32" && sMax > math.MaxInt32) {
		return false
	}
	b, ok := bindOpArgs(op, names...)
	n, endIdx := len(names), min(1, len(names)-5)
	if !ok || !intArgEq(b[endIdx], sMax) || (n >= 6 && !intArgEq(b[0], 0)) || (n == 7 && b[2] != nil && !intArgEq(b[2], 1)) {
		return false
	}
	lay, okL := b[n-3].GetKind().(*pb.OpArg_LayoutVal)
	pin, okP := b[n-1].GetKind().(*pb.OpArg_BoolVal)
	return (b[n-3] == nil || isKind[*pb.OpArg_NoneVal](b[n-3]) || (okL && lay.LayoutVal == "strided")) &&
		(b[n-1] == nil || isKind[*pb.OpArg_NoneVal](b[n-1]) || (okP && !pin.BoolVal))
}

func matchCachePosOperand(g *ssaGraph, slot uint32, m int64) (uint32, []*ssaNode, bool) {
	isQueryAxis := func(s []int64, allowExp bool) bool {
		return (len(s) == 1 && s[0] == m && m == 1) ||
			(len(s) >= 2 && len(s) <= 4 && s[len(s)-2] == m && s[len(s)-1] > 0 && (allowExp || s[len(s)-1] == 1) && allOnes(s[:len(s)-2]))
	}
	isSingleM := func(s []int64) bool {
		i := slices.Index(s, m)
		return len(s) >= 1 && len(s) <= 4 && i >= 0 && allOnes(s[:i]) && allOnes(s[i+1:])
	}
	if !isQueryAxis(g.meta(slot).GetShape(), true) || !isPosDtype(g.meta(slot).GetDtype()) {
		return 0, nil, false
	}
	cur, _, nodes := peelChain(g, slot, nil, true, nil, isWideningPosCast, func(opName string, in, out []int64) bool {
		return (opName == "aten.expand.default" && isQueryAxis(in, false)) || (opName != "aten.expand.default" && isSingleM(out) && isSingleM(in))
	})
	return cur, nodes, isPosDtype(g.meta(cur).GetDtype()) && slices.Equal(g.meta(cur).GetShape(), []int64{m})
}

func aliasRoot(g *ssaGraph, slot uint32, visit func(...uint32)) uint32 {
	for {
		if visit != nil {
			visit(slot)
		}
		if p := g.producer(slot); p != nil && isMayAliasOp(p.op) {
			if src, ok := firstSlotArg(p.op); ok {
				slot = src
				continue
			}
		}
		return slot
	}
}

func maskSafeAt(g *ssaGraph, cpSlot uint32, maskNodes []*ssaNode, sdpa *ssaNode) bool {
	if len(maskNodes) == 0 {
		return false
	}
	sameEpoch, minIdx := true, sdpa.idx
	for _, n := range maskNodes {
		if n == nil || !n.pure || n.idx >= sdpa.idx {
			return false
		}
		minIdx, sameEpoch = min(minIdx, n.idx), sameEpoch && n.barrierEpoch == sdpa.barrierEpoch
	}
	if sameEpoch {
		return true
	}
	isFresh := func(s uint32) bool { p := g.producer(s); return p != nil && p.pure && !isMayAliasOp(p.op) }
	protected, queue := make(map[uint32]bool, len(maskNodes)+4), make([]uint32, 0, len(maskNodes)+4)
	add := func(slots ...uint32) {
		for _, s := range slots {
			if !protected[s] {
				protected[s], queue = true, append(queue, s)
			}
		}
	}
	cpRoot := aliasRoot(g, cpSlot, add)
	if cpRoot >= g.numInputs && !isFresh(cpRoot) {
		return false
	}
	for _, n := range maskNodes {
		add(n.outputs...)
	}
	for i := 0; i < len(queue); i++ {
		for _, u := range g.uses(queue[i]) {
			if isMayAliasOp(u.op) {
				add(u.outputs...)
			}
		}
	}
	for idx := minIdx + 1; idx < sdpa.idx; idx++ {
		b := &g.nodes[idx]
		if b.pure {
			continue
		}
		dst, ok := firstSlotArg(b.op)
		if !ok || !kvStateMutatorOps[b.op.GetOp()] || slices.ContainsFunc(b.op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }) {
			return false
		}
		dstRoot := aliasRoot(g, dst, nil)
		if protected[dst] || protected[dstRoot] || (dstRoot >= g.numInputs && !isFresh(dstRoot)) ||
			(dstRoot < g.numInputs && cpRoot < g.numInputs && !fusedAddRMSNormDtypes[g.meta(dstRoot).GetDtype()]) {
			return false
		}
	}
	return true
}
