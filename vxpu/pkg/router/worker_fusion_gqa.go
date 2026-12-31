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

var (
	sdpaArgNames   = []string{"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
	arangeArgNames = map[string][]string{
		"aten.arange.default":    {"end", "dtype", "layout", "device", "pin_memory"},
		"aten.arange.start":      {"start", "end", "dtype", "layout", "device", "pin_memory"},
		"aten.arange.start_step": {"start", "end", "step", "dtype", "layout", "device", "pin_memory"},
	}
	// kvStateMutatorOps allowlists in-place ops that mutate only arg 0.
	kvStateMutatorOps = map[string]bool{
		"aten.copy_.default": true, "aten.fill_.Scalar": true, "aten.fill_.Tensor": true, "aten.index_copy_.default": true,
		"aten.index_put_.default": true, "aten.scatter_.src": true, "aten.scatter_.value": true, "aten.zero_.default": true,
	}
)

// +ssa:rule=gqa_attention,catalog=vxpu::gqa_attention,pure=vxpu.gqa_attention.default,anchor=SDPA
type gqaAttentionMatch struct {
	// SDPA is the root scaled dot-product attention node.
	SDPA *ssaNode `ssa:"root,op=aten.scaled_dot_product_attention.default"`
	// Query is the 4D query tensor [B, Hq, M, D].
	Query uint32 `ssa:"arg=SDPA.0:query,dtype=$T:fp"`
	// Key is the 4D key cache tensor [B, Hk, S_max, D].
	Key uint32 `ssa:"arg=SDPA.1:key,dtype=$T"`
	// Value is the 4D value cache tensor matching Key's shape and dtype.
	Value uint32 `ssa:"arg=SDPA.2:value,dtype=$T,shape=$Key"`
	// Mask is the bool causal decode mask tensor.
	Mask uint32 `ssa:"arg=SDPA.3:attn_mask,dtype=bool"`
	// Out is the SDPA output slot matching Query's shape and dtype.
	Out uint32 `ssa:"out=SDPA.0,dtype=$T,shape=$Query"`
	// KRepeat optionally unwraps a repeat_kv expansion on Key.
	KRepeat *repeatKVMatch `ssa:"sub=Key,optional"`
	// VRepeat optionally unwraps a repeat_kv expansion on Value.
	VRepeat *repeatKVMatch `ssa:"sub=Value,optional"`
	// MaskLE matches an arange <= cache_position causal mask subgraph.
	MaskLE *causalMaskLEMatch `ssa:"sub=Mask,optional"`
	// MaskGE matches a cache_position >= arange causal mask subgraph.
	MaskGE *causalMaskGEMatch `ssa:"sub=Mask,optional"`
}

// +ssa:pattern,check
type repeatKVMatch struct {
	// Input is the repeated 4D KV slot fed into SDPA.
	Input uint32 `ssa:"in"`
	// Flat collapses the 5D expanded KV tensor back to 4D.
	Flat *ssaNode `ssa:"from=Input,peel=identity,op=aten.reshape.default|aten.view.default"`
	// Expand broadcasts the singleton KV group dimension.
	Expand *ssaNode `ssa:"from=Flat.0:self,peel=copies,op=aten.expand.default"`
	// ExpandOut is the 5D expanded KV slot.
	ExpandOut uint32 `ssa:"out=Expand.0,dtype=$Input"`
	// ExpandIn is the 5D singleton-group KV slot before expansion.
	ExpandIn uint32 `ssa:"arg=Expand.0:self,dtype=$Input"`
	// Unsqueeze inserts the singleton group axis into the 4D KV cache.
	Unsqueeze *ssaNode `ssa:"from=ExpandIn,peel=identity,op=aten.unsqueeze.default|aten.view.default|aten.reshape.default"`
	// Base is the underlying 4D KV cache slot after peeling identity aliases and slices.
	Base uint32 `ssa:"arg=Unsqueeze.0:self,peel=identity,dtype=$Input"`
}

// +ssa:pattern,crossbarrier
type causalMaskLEMatch struct {
	// Mask is the bool attention mask slot feeding SDPA.
	Mask uint32 `ssa:"in,dtype=bool"`
	// Cmp compares key positions <= query positions.
	Cmp *ssaNode `ssa:"from=Mask,peel=shapes,op=aten.le.Tensor"`
	// MaskPeel holds the pure shape, copy, and cast ops between Mask and Cmp.
	MaskPeel []*ssaNode `ssa:"peel=Cmp"`
	// Arange generates the contiguous [0, S_max) key positions.
	Arange *ssaNode `ssa:"from=Cmp.0:self,peel=shapes,op=aten.arange.default|aten.arange.start|aten.arange.start_step"`
	// KVPeel holds the pure shape, copy, and cast ops between Cmp and Arange.
	KVPeel []*ssaNode `ssa:"peel=Arange"`
	// CachePos is the cache_position slot after peeling pure shape, copy, and cast ops.
	CachePos uint32 `ssa:"arg=Cmp.1:other,peel=shapes"`
	// QPPeel holds the pure shape, copy, and cast ops between Cmp and CachePos.
	QPPeel []*ssaNode `ssa:"peel=CachePos"`
}

// +ssa:pattern,crossbarrier
type causalMaskGEMatch struct {
	// Mask is the bool attention mask slot feeding SDPA.
	Mask uint32 `ssa:"in,dtype=bool"`
	// Cmp compares query positions >= key positions.
	Cmp *ssaNode `ssa:"from=Mask,peel=shapes,op=aten.ge.Tensor"`
	// MaskPeel holds the pure shape, copy, and cast ops between Mask and Cmp.
	MaskPeel []*ssaNode `ssa:"peel=Cmp"`
	// CachePos is the cache_position slot after peeling pure shape, copy, and cast ops.
	CachePos uint32 `ssa:"arg=Cmp.0:self,peel=shapes"`
	// QPPeel holds the pure shape, copy, and cast ops between Cmp and CachePos.
	QPPeel []*ssaNode `ssa:"peel=CachePos"`
	// Arange generates the contiguous [0, S_max) key positions.
	Arange *ssaNode `ssa:"from=Cmp.1:other,peel=shapes,op=aten.arange.default|aten.arange.start|aten.arange.start_step"`
	// KVPeel holds the pure shape, copy, and cast ops between Cmp and Arange.
	KVPeel []*ssaNode `ssa:"peel=Arange"`
}

func isPosDtype(dt string) bool { return dt == "int32" || dt == "int64" }
func allOnes(s []int64) bool    { return !slices.ContainsFunc(s, func(d int64) bool { return d != 1 }) }
func isWideningPosCast(inDt, outDt string) bool {
	return isPosDtype(inDt) && (inDt == outDt || (inDt == "int32" && outDt == "int64"))
}
func isZeroArg(a *pb.OpArg) bool {
	f, ok := a.GetKind().(*pb.OpArg_FloatVal)
	return (ok && !math.IsNaN(f.FloatVal) && f.FloatVal == 0) || argIntEq(a, 0)
}
func sdpaIsPure(op *pb.FunctionOp) bool {
	b, ok := bindOp(op, "aten.scaled_dot_product_attention.default", 0, sdpaArgNames...)
	return ok && (b[4] == nil || isZeroArg(b[4]))
}

func parseSDPAScalars(op *pb.FunctionOp) (float64, bool, bool) {
	b, ok := bindOp(op, "aten.scaled_dot_product_attention.default", 0, sdpaArgNames...)
	if !ok {
		return 0, false, false
	}
	causal, okC := argBool(b[5])
	gqa, okG := argBool(b[7])
	if (b[4] != nil && !isZeroArg(b[4])) || (b[5] != nil && (!okC || causal)) || (b[7] != nil && !okG) {
		return 0, false, false
	}
	var scale float64
	if !isNoneArg(b[6]) {
		if f, ok := b[6].GetKind().(*pb.OpArg_FloatVal); ok && !math.IsNaN(f.FloatVal) && !math.IsInf(f.FloatVal, 0) && f.FloatVal > 0 {
			scale = f.FloatVal
		} else if i, ok := argInt(b[6]); ok && i > 0 && i <= 1<<53 {
			scale = float64(i)
		} else {
			return 0, false, false
		}
	}
	return scale, b[7] != nil && gqa, true
}

func (r *repeatKVMatch) check(g *ssaGraph, _ *ssaNode) ([]*ssaNode, bool) {
	_, okF := g.matchTransparentStep(r.Flat.op, r.Flat.outputs[0], peelShapeOps)
	_, okE := g.matchTransparentStep(r.Expand.op, r.ExpandOut, peelShapeOps)
	_, okU := g.matchTransparentStep(r.Unsqueeze.op, r.Unsqueeze.outputs[0], peelShapeOps)
	inShape, es := g.meta(r.Input).GetShape(), g.meta(r.ExpandOut).GetShape()
	if !okF || !okE || !okU || len(inShape) != 4 || len(es) != 5 {
		return nil, false
	}
	bsz, hk, sMax, headDim := inShape[0], inShape[1], inShape[2], inShape[3]
	return nil, bsz > 0 && sMax > 0 && headDim > 0 && es[0] == bsz && es[1] > 0 && es[2] > 1 &&
		es[1]*es[2] == hk && es[3] == sMax && es[4] == headDim &&
		slices.Equal(g.meta(r.ExpandIn).GetShape(), []int64{bsz, es[1], 1, sMax, headDim}) &&
		slices.Equal(g.meta(r.Base).GetShape(), []int64{bsz, es[1], sMax, headDim})
}

// rewrite lowers static-KV-cache decode SDPA into vxpu.gqa_attention.default
// when the mask is a pure contiguous arange(S_max) <= cache_position predicate
// and the tensors satisfy the vxpu::gqa_attention kernel contract.
func (m *gqaAttentionMatch) rewrite(g *ssaGraph, rw *ssaRewrite) bool {
	scale, enableGQA, ok := parseSDPAScalars(m.SDPA.op)
	qs, ks := g.meta(m.Query).GetShape(), g.meta(m.Key).GetShape()
	if !ok || len(qs) != 4 || len(ks) != 4 {
		return false
	}
	bsz, hq, qLen, headDim, hk, sMax := qs[0], qs[1], qs[2], qs[3], ks[1], ks[2]
	if bsz <= 0 || hq <= 0 || qLen <= 0 || headDim <= 0 || hk <= 0 || sMax <= 0 || ks[0] != bsz || ks[3] != headDim ||
		(hk != hq && (!enableGQA || hq%hk != 0)) || (!g.allowUnboundedGQARows && (qLen > gqaAttentionMaxRows || bsz > gqaAttentionMaxRows/qLen)) || headDim > gqaAttentionMaxHeadDim {
		return false
	}
	kCache, vCache := m.Key, m.Value
	if m.KRepeat != nil && m.VRepeat != nil &&
		slices.Equal(g.meta(m.KRepeat.Base).GetShape(), g.meta(m.VRepeat.Base).GetShape()) &&
		hq%g.meta(m.KRepeat.Base).GetShape()[1] == 0 {
		kCache, vCache = m.KRepeat.Base, m.VRepeat.Base
	}
	cpSlot, maskNodes, ok := m.validateCausalMask(g, bsz, hq, qLen, sMax)
	if !ok || !g.definedBefore(cpSlot, m.SDPA) || !maskSafeAt(g, cpSlot, maskNodes, m.SDPA) {
		return false
	}
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(headDim))
	}
	outs := rw.emit(&pb.FunctionOp{
		Op:           gqaAttentionWorkerOp,
		Args:         []*pb.OpArg{opSlotArg(m.Query), opSlotArg(kCache), opSlotArg(vCache), opSlotArg(cpSlot), {Kind: &pb.OpArg_FloatVal{FloatVal: scale}}},
		ProvenanceId: m.SDPA.op.GetProvenanceId(),
	}, g.meta(m.Out))
	rw.replaceSlot(m.Out, outs[0])
	return true
}

func (m *gqaAttentionMatch) validateCausalMask(g *ssaGraph, bsz, hq, qLen, sMax int64) (uint32, []*ssaNode, bool) {
	var cmp, arange *ssaNode
	var maskPeel, kvPeel, qpPeel []*ssaNode
	var cpSlot uint32
	switch {
	case m.MaskLE != nil:
		cmp, arange, maskPeel, kvPeel, qpPeel, cpSlot = m.MaskLE.Cmp, m.MaskLE.Arange, m.MaskLE.MaskPeel, m.MaskLE.KVPeel, m.MaskLE.QPPeel, m.MaskLE.CachePos
	case m.MaskGE != nil:
		cmp, arange, maskPeel, kvPeel, qpPeel, cpSlot = m.MaskGE.Cmp, m.MaskGE.Arange, m.MaskGE.MaskPeel, m.MaskGE.KVPeel, m.MaskGE.QPPeel, m.MaskGE.CachePos
	default:
		return 0, nil, false
	}
	ms, cs := g.meta(m.Mask).GetShape(), g.meta(cmp.outputs[0]).GetShape()
	hasTail := func(s []int64) bool { return len(s) >= 2 && len(s) <= 4 && s[len(s)-2] == qLen && s[len(s)-1] == sMax }
	lhs, rhs, okBin := matchBinaryOp(cmp.op, cmp.op.GetOp())
	if !okBin || !hasTail(ms) || !hasTail(cs) || !allOnes(cs[:len(cs)-2]) ||
		(len(ms) == 3 && ms[0] != 1 && ms[0] != hq) ||
		(len(ms) == 4 && ((ms[0] != 1 && ms[0] != bsz) || (ms[1] != 1 && ms[1] != hq))) {
		return 0, nil, false
	}
	kvSlot, qpSlot := lhs, rhs
	if cmp.op.GetOp() == "aten.ge.Tensor" {
		kvSlot, qpSlot = rhs, lhs
	}
	isKV := func(s []int64) bool {
		return len(s) >= 1 && len(s) <= 4 && s[len(s)-1] == sMax && allOnes(s[:len(s)-1])
	}
	isQueryAxis := func(s []int64, allowExp bool) bool {
		return (len(s) == 1 && s[0] == qLen && qLen == 1) ||
			(len(s) >= 2 && len(s) <= 4 && s[len(s)-2] == qLen && s[len(s)-1] > 0 && (allowExp || s[len(s)-1] == 1) && allOnes(s[:len(s)-2]))
	}
	isSingleM := func(s []int64) bool {
		i := slices.Index(s, qLen)
		return len(s) >= 1 && len(s) <= 4 && i >= 0 && allOnes(s[:i]) && allOnes(s[i+1:])
	}
	if ks := g.meta(kvSlot).GetShape(); !isPosDtype(g.meta(kvSlot).GetDtype()) || len(ks) < 1 || len(ks) > 4 || ks[len(ks)-1] != sMax ||
		!isPosDtype(g.meta(qpSlot).GetDtype()) || !isQueryAxis(g.meta(qpSlot).GetShape(), true) ||
		!matchZeroStepArange(arange.op, g.meta(arange.outputs[0]), sMax) {
		return 0, nil, false
	}
	maskCast := func(inDt, outDt string) bool { return inDt == "bool" && outDt == "bool" }
	maskShape := func(opName string, in, out []int64) bool {
		return hasTail(in) && (opName == "aten.unsqueeze.default" || opName == "aten.expand.default" || (allOnes(out[:len(out)-2]) && allOnes(in[:len(in)-2])))
	}
	kvShape := func(opName string, in, out []int64) bool {
		return isKV(in) && (opName == "aten.expand.default" || isKV(out))
	}
	qpShape := func(opName string, in, out []int64) bool {
		return (opName == "aten.expand.default" && isQueryAxis(in, false)) || (opName != "aten.expand.default" && isSingleM(out) && isSingleM(in))
	}
	if slices.ContainsFunc(maskPeel, func(p *ssaNode) bool { return !validPeelNode(g, p, maskCast, maskShape) }) ||
		slices.ContainsFunc(kvPeel, func(p *ssaNode) bool { return !validPeelNode(g, p, isWideningPosCast, kvShape) }) {
		return 0, nil, false
	}
	validQP := qpPeel
	for i, p := range qpPeel {
		if !validPeelNode(g, p, isWideningPosCast, qpShape) {
			cpSlot, validQP = p.outputs[0], qpPeel[:i]
			break
		}
	}
	if !isPosDtype(g.meta(cpSlot).GetDtype()) || !slices.Equal(g.meta(cpSlot).GetShape(), []int64{qLen}) {
		return 0, nil, false
	}
	return cpSlot, slices.Concat(maskPeel, []*ssaNode{cmp}, kvPeel, []*ssaNode{arange}, validQP), true
}

func validPeelNode(g *ssaGraph, p *ssaNode, allowCast func(string, string) bool, allowShape func(string, []int64, []int64) bool) bool {
	outMeta := g.meta(p.outputs[0])
	if src, ok := parsePureCast(p.op); ok {
		return allowCast(g.meta(src).GetDtype(), outMeta.GetDtype())
	}
	src, ok := firstSlotArg(p.op)
	if !ok {
		return false
	}
	inS, outS := g.meta(src).GetShape(), outMeta.GetShape()
	if p.op.GetOp() != "aten.expand.default" && slices.Equal(inS, outS) {
		return true
	}
	return allowShape(p.op.GetOp(), inS, outS)
}

func matchZeroStepArange(op *pb.FunctionOp, meta *pb.SlotMeta, sMax int64) bool {
	names, ok := arangeArgNames[op.GetOp()]
	if !ok || !isPosDtype(meta.GetDtype()) || !slices.Equal(meta.GetShape(), []int64{sMax}) || (meta.GetDtype() == "int32" && sMax > math.MaxInt32) {
		return false
	}
	b, ok := bindOpArgs(op, names...)
	n, endIdx := len(names), min(1, len(names)-5)
	if !ok || !argIntEq(b[endIdx], sMax) || (n >= 6 && !argIntEq(b[0], 0)) || (n == 7 && b[2] != nil && !argIntEq(b[2], 1)) {
		return false
	}
	lay, okL := b[n-3].GetKind().(*pb.OpArg_LayoutVal)
	pin, okP := argBool(b[n-1])
	return (isNoneArg(b[n-3]) || (okL && lay.LayoutVal == "strided")) && (isNoneArg(b[n-1]) || (okP && !pin))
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
