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
	csa2DecodeAttentionRuleName   = "csa2_decode_attention"
	csa2DecodeAttentionCatalogOp  = "vxpu::csa2_decode_attention"
	csa2DecodeAttentionWorkerOp   = "vxpu.csa2_decode_attention.default"
	csa2DecodeAttentionPriority   = 10
	csa2DecodeAttentionMaxHeadDim = 256
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      csa2DecodeAttentionRuleName,
		priority:  csa2DecodeAttentionPriority,
		catalogOp: csa2DecodeAttentionCatalogOp,
		opNames: []string{
			"aten.cat.default", "aten._to_copy.default", "aten.to.dtype", "aten.to.dtype_layout",
			"aten.flatten.using_ints", "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
		},
		match: matchCSA2DecodeAttention,
	})
}

type csa2DecodeMatcher struct {
	// g is the SSA graph for the current rewrite pass.
	g *ssaGraph
	// root is the decode attention output anchor node.
	root *ssaNode
	// at defines the active barrier epoch for pure node lookups.
	at *ssaNode
	// data holds private data-path nodes that must not escape the rewritten block.
	data []*ssaNode
	// aux holds pure cos/sin/arange/pos views that may be shared across layers.
	aux []*ssaNode
	// prevEpoch and curEpoch bound the barrier epochs immediately around index_copy_.
	prevEpoch, curEpoch int
}

type kvCopyMatch struct {
	// node is the in-place aten.index_copy_.default barrier node.
	node *ssaNode
	// cacheSlot, posSlot, and srcSlot are the cache, position, and source args of index_copy_.
	cacheSlot, posSlot, srcSlot uint32
	// maxCacheLen is the sequence capacity of cacheSlot.
	maxCacheLen int64
	// dtype is the canonical dtype of cacheSlot.
	dtype string
}

type tailRopeResult struct {
	// xSlot, cosSlot, and sinSlot are the pre-RoPE tensor and canonical 3D cos/sin slots.
	xSlot, cosSlot, sinSlot uint32
	// halfRope is D_rope / 2.
	halfRope int64
}

type csa2CoreResult struct {
	// qRotSlot, rowsSlot, validSlot, and sinkSlot are the tensor inputs to vxpu.csa2_attention.default.
	qRotSlot, rowsSlot, validSlot, sinkSlot uint32
	// scale is the positive attention score scaling factor.
	scale float64
	// windowSize is the sliding-window row count W.
	windowSize int64
}

func (m *csa2DecodeMatcher) strip(slot uint32, mode ssaPeelMode) uint32 {
	base, peeled := m.g.stripTransparent(slot, m.at, mode)
	m.data = append(m.data, peeled...)
	return base
}

func (m *csa2DecodeMatcher) prod(slot uint32) *ssaNode {
	p := m.g.producer(m.strip(slot, peelAliases))
	if !m.g.noBarrierBetween(p, m.at) || len(p.outputs) != 1 {
		return nil
	}
	return p
}

func (m *csa2DecodeMatcher) bind(slot uint32, opName string, params ...string) (*ssaNode, []*pb.OpArg, bool) {
	if p := m.prod(slot); p != nil {
		if b, ok := bindOp(p.op, opName, 0, params...); ok {
			return p, b, true
		}
	}
	return nil, nil, false
}

func (m *csa2DecodeMatcher) recordAux(p *ssaNode) {
	if p.barrierEpoch == m.prevEpoch || p.barrierEpoch == m.curEpoch {
		m.aux = append(m.aux, p)
	}
}

// canPeelCrossBarrier checks whether stepping past p to src is safe when p sits
// before an earlier mutation barrier (barrierEpoch < prevEpoch).
func (m *csa2DecodeMatcher) canPeelCrossBarrier(p *ssaNode, src uint32) bool {
	return alwaysAliasOps[p.op.GetOp()] || m.slotUnmutatedAfter(p, src)
}

func (m *csa2DecodeMatcher) slotUnmutatedAfter(p *ssaNode, src uint32) bool {
	if p.barrierEpoch >= m.prevEpoch {
		return true
	}
	isFresh := func(s uint32) bool {
		pr := m.g.producer(s)
		return pr != nil && pr.pure && !isMayAliasOp(pr.op)
	}
	srcRoot := aliasRoot(m.g, src, nil)
	if srcRoot >= m.g.numInputs && !isFresh(srcRoot) {
		return false
	}
	for idx := p.idx + 1; idx < m.root.idx; idx++ {
		b := &m.g.nodes[idx]
		if b.pure {
			continue
		}
		var mutDst uint32
		switch {
		case b.op.GetOp() == TPAllReduceSumOp || b.op.GetOp() == TPAllGatherOp || b.op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp:
			continue
		case b.op.GetOp() == csa2DecodeAttentionWorkerOp && len(b.op.GetArgs()) >= 6:
			var ok bool
			mutDst, ok = argSlot(b.op.GetArgs()[5])
			if !ok {
				return false
			}
		case kvStateMutatorOps[b.op.GetOp()] && !slices.ContainsFunc(b.op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }):
			var ok bool
			mutDst, ok = firstSlotArg(b.op)
			if !ok {
				return false
			}
		default:
			return false
		}
		dstRoot := aliasRoot(m.g, mutDst, nil)
		if dstRoot == srcRoot || (dstRoot >= m.g.numInputs && !isFresh(dstRoot)) {
			return false
		}
	}
	return true
}

func matchCSA2DecodeAttention(g *ssaGraph, root *ssaNode) *ssaRewrite {
	b, h, d, qDtype, ok := validateCSA2DecodeRoot(g, root)
	if !ok {
		return nil
	}
	kvCopy, ok := matchPrecedingKVIndexCopy(g, root, b, d)
	if !ok {
		return nil
	}
	outShape := []int64{b, 1, h, d}
	m := &csa2DecodeMatcher{g: g, root: root, at: root, prevEpoch: kvCopy.node.barrierEpoch - 1, curEpoch: root.barrierEpoch}

	oRope, ok := m.matchTailRope(root.outputs[0], outShape, qDtype, true)
	if !ok {
		return nil
	}
	core, ok := m.matchFusedCSA2Core(oRope.xSlot, b, h, d, qDtype, kvCopy.dtype)
	if !ok {
		return nil
	}
	winPos, ok := m.matchWinRows(core.rowsSlot, kvCopy, b, core.windowSize, d)
	if !ok {
		return nil
	}
	cachePosSlot, ok := m.matchWinValidAndPos(core.validSlot, winPos, kvCopy.posSlot, b, core.windowSize)
	if !ok {
		return nil
	}
	qSlot, kSlot, wSlot, eps, ok := m.matchQKRoPEAndKNorm(core.qRotSlot, kvCopy.srcSlot, outShape, qDtype, kvCopy.dtype, oRope)
	if !ok {
		return nil
	}
	cosSlot, sinSlot := m.foldRopeTableLookup(oRope.cosSlot, oRope.sinSlot, cachePosSlot, kvCopy.cacheSlot, b, oRope.halfRope)

	dataNodes := dedupSSANodes(m.data)
	allMatched := dedupSSANodes(dataNodes, m.aux)
	inputs := []uint32{qSlot, kSlot, wSlot, cosSlot, sinSlot, kvCopy.cacheSlot, cachePosSlot, core.sinkSlot}
	if !validateCSA2DecodeSafety(g, root, kvCopy.node, kvCopy.cacheSlot, dataNodes, allMatched, inputs) {
		return nil
	}
	return buildCSA2DecodeRewrite(g, root, kvCopy.node, dataNodes, allMatched, inputs, qDtype, outShape, core.scale, core.windowSize, eps)
}

func validateCSA2DecodeRoot(g *ssaGraph, root *ssaNode) (int64, int64, int64, string, bool) {
	if len(root.outputs) != 1 || root.barrierEpoch < 2 {
		return 0, 0, 0, "", false
	}
	outSlot := root.outputs[0]
	outMeta := g.meta(outSlot)
	if !validSlotMeta(outMeta, 4) {
		return 0, 0, 0, "", false
	}
	sh := outMeta.GetShape()
	b, s, h, d := sh[0], sh[1], sh[2], sh[3]
	qDtype := canonicalDtype(outMeta.GetDtype())
	if b <= 0 || s != 1 || h <= 0 || d <= 0 || d > csa2DecodeAttentionMaxHeadDim || d%2 != 0 || !fusedAddRMSNormDtypes[qDtype] {
		return 0, 0, 0, "", false
	}
	// Defer flatten/view roots to a wrapping cast so no redundant cast remains.
	if (root.op.GetOp() == "aten.flatten.using_ints" || isCSA2RowMajorView(root.op)) && slotPrivate(g, outSlot) {
		if u := g.uses(outSlot)[0]; g.noBarrierBetween(u, root) {
			if src, ok := parsePureCast(u.op); ok && src == outSlot && metaMatches(g.meta(u.outputs[0]), sh, qDtype) {
				return 0, 0, 0, "", false
			}
		}
	}
	return b, h, d, qDtype, true
}

func validateCSA2DecodeSafety(
	g *ssaGraph, root, copyNode *ssaNode, cacheSlot uint32, dataNodes, allMatched []*ssaNode, inputs []uint32,
) bool {
	if !allIntermediatesPrivate(g, append(slices.Clone(dataNodes), copyNode), root) ||
		hasInternalInput(g, allMatched, inputs...) || hasInternalInput(g, []*ssaNode{copyNode}, inputs...) {
		return false
	}
	cacheRoot := aliasRoot(g, cacheSlot, nil)
	for i, in := range inputs {
		if !g.definedBefore(in, root) || (i != 5 && aliasRoot(g, in, nil) == cacheRoot) {
			return false
		}
	}
	inSet := make(map[int]bool, len(allMatched)+1)
	inSet[copyNode.idx] = true
	for _, n := range allMatched {
		inSet[n.idx] = true
	}
	for idx := copyNode.idx + 1; idx <= root.idx; idx++ {
		if inSet[idx] {
			continue
		}
		for _, in := range g.nodes[idx].inputs {
			if in == copyNode.outputs[0] || aliasRoot(g, in, nil) == cacheRoot {
				return false
			}
		}
	}
	return true
}

func buildCSA2DecodeRewrite(
	g *ssaGraph, root, copyNode *ssaNode, dataNodes, allMatched []*ssaNode, inputs []uint32,
	qDtype string, outShape []int64, scale float64, windowSize int64, eps float64,
) *ssaRewrite {
	rw := g.newRewrite(root, allMatched...)
	rw.replacedImpure = []*ssaNode{copyNode}
	args := make([]*pb.OpArg, 0, len(inputs)+3)
	for _, in := range inputs {
		args = append(args, opSlotArg(in))
	}
	args = append(args,
		&pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: scale}},
		&pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: windowSize}},
		&pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
	)
	fused := rw.emit(&pb.FunctionOp{
		Op:           csa2DecodeAttentionWorkerOp,
		Args:         args,
		ProvenanceId: firstProvenance(append([]*ssaNode{root, copyNode}, dataNodes...)...),
	}, &pb.SlotMeta{Dtype: qDtype, Shape: outShape})[0]
	rw.replaceSlot(root.outputs[0], fused)
	return rw
}

func isSameOrWideningFPCast(srcDtype, dstDtype string) bool {
	s, d := canonicalDtype(srcDtype), canonicalDtype(dstDtype)
	return fusedAddRMSNormDtypes[s] && fusedAddRMSNormDtypes[d] && (s == d || d == "float32")
}

func isViewOrExpandOp(opName string) bool {
	switch opName {
	case "aten.alias.default", "aten.detach.default", "aten.contiguous.default", "aten.clone.default",
		"aten.expand.default", "aten.unsqueeze.default", "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		return true
	}
	return false
}

func matchPrecedingKVIndexCopy(g *ssaGraph, root *ssaNode, b, d int64) (kvCopyMatch, bool) {
	var copyNode *ssaNode
	for idx := root.idx - 1; idx >= 0; idx-- {
		if !g.nodes[idx].pure {
			copyNode = &g.nodes[idx]
			break
		}
	}
	if copyNode == nil || copyNode.barrierEpoch != root.barrierEpoch-1 || len(copyNode.outputs) != 1 || g.isGraphOutput(copyNode.outputs[0]) {
		return kvCopyMatch{}, false
	}
	cb, ok := bindOp(copyNode.op, "aten.index_copy_.default", 0, "self", "dim", "index", "source")
	if !ok {
		return kvCopyMatch{}, false
	}
	cacheSlot, okS := argSlot(cb[0])
	dim, okD := argNormDim(cb[1], 3)
	posSlot, okI := argSlot(cb[2])
	srcSlot, okSrc := argSlot(cb[3])
	cm, pm := g.meta(cacheSlot), g.meta(posSlot)
	if !okS || !okD || dim != 1 || !okI || !okSrc || !validSlotMeta(cm, 3) || !validSlotMeta(pm, 1) ||
		cm.GetShape()[0] != b || cm.GetShape()[1] <= 0 || cm.GetShape()[2] != d ||
		pm.GetShape()[0] != 1 || !isPosDtype(canonicalDtype(pm.GetDtype())) {
		return kvCopyMatch{}, false
	}
	cacheDtype := canonicalDtype(cm.GetDtype())
	if !fusedAddRMSNormDtypes[cacheDtype] || !metaMatches(g.meta(srcSlot), []int64{b, 1, d}, cacheDtype) {
		return kvCopyMatch{}, false
	}
	return kvCopyMatch{copyNode, cacheSlot, posSlot, srcSlot, cm.GetShape()[1], cacheDtype}, true
}

func (m *csa2DecodeMatcher) matchFusedCSA2Core(oCoreSlot uint32, b, h, d int64, qDtype, cacheDtype string) (csa2CoreResult, bool) {
	node, args, ok := m.bind(oCoreSlot, csa2AttentionWorkerOp, "q", "rows", "valid", "attn_sink", "scale")
	if !ok {
		return csa2CoreResult{}, false
	}
	qSlot, okQ := argSlot(args[0])
	rowsSlot, okR := argSlot(args[1])
	validSlot, okV := argSlot(args[2])
	sinkSlot, okS := argSlot(args[3])
	scale, okSc := argFiniteFloat(args[4])
	rm, sm := m.g.meta(rowsSlot), m.g.meta(sinkSlot)
	if !okQ || !okR || !okV || !okS || !okSc || scale <= 0 || !validSlotMeta(rm, 4) || !validSlotMeta(sm, 1) ||
		rm.GetShape()[0] != b || rm.GetShape()[1] != 1 || rm.GetShape()[2] <= 0 || rm.GetShape()[3] != d ||
		canonicalDtype(rm.GetDtype()) != cacheDtype {
		return csa2CoreResult{}, false
	}
	w := rm.GetShape()[2]
	if !metaMatches(m.g.meta(qSlot), []int64{b, 1, h, d}, qDtype) ||
		!metaMatches(m.g.meta(validSlot), []int64{b, 1, w}, "bool") ||
		sm.GetShape()[0] != h || !fusedAddRMSNormDtypes[canonicalDtype(sm.GetDtype())] {
		return csa2CoreResult{}, false
	}
	m.data = append(m.data, node)
	return csa2CoreResult{qSlot, rowsSlot, validSlot, sinkSlot, scale, w}, true
}

func (m *csa2DecodeMatcher) matchQKRoPEAndKNorm(
	qRotSlot, kvCurRaw uint32, outShape []int64, qDtype, cacheDtype string, oRope tailRopeResult,
) (uint32, uint32, uint32, float64, bool) {
	b, d := outShape[0], outShape[3]
	if qSlot, kNormSlot, kDtype, kNode, ok := m.matchFusedQKRopePair(qRotSlot, kvCurRaw, outShape, qDtype, cacheDtype, oRope); ok {
		savedAt := m.at
		m.at = kNode
		kSlot, wSlot, eps, okN := m.matchKRMSNorm(kNormSlot, b, d, kDtype)
		m.at = savedAt
		return qSlot, kSlot, wSlot, eps, okN
	}
	qSlot, ok := m.matchQTailRope(qRotSlot, outShape, qDtype, oRope)
	if !ok {
		return 0, 0, 0, 0, false
	}
	kSlot, wSlot, eps, ok := m.matchKTailRopeAndNorm(kvCurRaw, b, d, cacheDtype, oRope)
	return qSlot, kSlot, wSlot, eps, ok
}

func (m *csa2DecodeMatcher) matchFusedQKRopePair(
	qRotSlot, kvCurRaw uint32, outShape []int64, qDtype, cacheDtype string, oRope tailRopeResult,
) (uint32, uint32, string, *ssaNode, bool) {
	b, d := outShape[0], outShape[3]
	qProd := m.g.producer(qRotSlot)
	if qProd == nil || !qProd.pure || qProd.barrierEpoch != m.prevEpoch || len(qProd.outputs) != 2 || qProd.outputs[0] != qRotSlot {
		return 0, 0, "", nil, false
	}
	fb, ok := bindOp(qProd.op, fusedQKRopeWorkerOp, 2, "q", "k", "cos", "sin", "unsqueeze_dim", "interleaved", "tail")
	if !ok {
		return 0, 0, "", nil, false
	}
	fQ, okQ := argSlot(fb[0])
	fK, okK := argSlot(fb[1])
	fCos, okC := argSlot(fb[2])
	fSin, okS := argSlot(fb[3])
	unsqDim, okU := argInt(fb[4])
	interleaved, okI := argBool(fb[5])
	tail, okT := argBool(fb[6])
	if !okQ || !okK || !okC || !okS || !okU || unsqDim != 2 || !okI || !interleaved || !okT || (!tail && oRope.halfRope*2 != d) ||
		!metaMatches(m.g.meta(fQ), outShape, qDtype) || !metaMatches(m.g.meta(fK), []int64{b, 1, 1, d}, qDtype) ||
		!m.cosSinMatchesFused(fCos, oRope.cosSlot, oRope.halfRope) || !m.cosSinMatchesFused(fSin, oRope.sinSlot, oRope.halfRope) {
		return 0, 0, "", nil, false
	}
	// Verify kvCurRaw is (optional cast of) aten.squeeze.dim(qProd.outputs[1], 2) and fK is aten.unsqueeze.default(kNorm, 2).
	kShape := []int64{b, 1, d}
	kvNode := m.g.producer(kvCurRaw)
	if kvNode == nil || !kvNode.pure || kvNode.barrierEpoch != m.prevEpoch || len(kvNode.outputs) != 1 {
		return 0, 0, "", nil, false
	}
	var extraNodes []*ssaNode
	sqSlot := kvCurRaw
	if src, okC := parsePureCast(kvNode.op); okC && metaMatches(m.g.meta(src), kShape, qDtype) && metaMatches(m.g.meta(kvCurRaw), kShape, cacheDtype) {
		extraNodes, sqSlot = append(extraNodes, kvNode), src
		kvNode = m.g.producer(sqSlot)
	}
	if kvNode == nil || !kvNode.pure || kvNode.barrierEpoch != m.prevEpoch || len(kvNode.outputs) != 1 {
		return 0, 0, "", nil, false
	}
	sqB, okSq := bindOp(kvNode.op, "aten.squeeze.dim", 0, "self", "dim")
	if !okSq {
		return 0, 0, "", nil, false
	}
	sqSrc, okSS := argSlot(sqB[0])
	sqDim, okSD := argNormDim(sqB[1], 4)
	if !okSS || sqSrc != qProd.outputs[1] || !okSD || sqDim != 2 {
		return 0, 0, "", nil, false
	}
	unsqNode := m.g.producer(fK)
	if unsqNode == nil || !unsqNode.pure || unsqNode.barrierEpoch != m.prevEpoch || len(unsqNode.outputs) != 1 {
		return 0, 0, "", nil, false
	}
	uB, okUB := bindOp(unsqNode.op, "aten.unsqueeze.default", 0, "self", "dim")
	if !okUB {
		return 0, 0, "", nil, false
	}
	kNormSlot, okKN := argSlot(uB[0])
	uDim, okUD := argNormDim(uB[1], 4)
	if !okKN || !okUD || uDim != 2 || !metaMatches(m.g.meta(kNormSlot), kShape, qDtype) {
		return 0, 0, "", nil, false
	}
	m.data = append(m.data, qProd, kvNode, unsqNode)
	m.data = append(m.data, extraNodes...)
	return fQ, kNormSlot, qDtype, unsqNode, true
}

func (m *csa2DecodeMatcher) cosSinMatchesFused(fusedSlot, base3DSlot uint32, halfRope int64) bool {
	cur := m.peelCosSinCastAliases(fusedSlot)
	base := m.peelCosSinCastAliases(base3DSlot)
	if cur == base {
		return true
	}
	p := m.g.producer(base)
	dtype := m.g.meta(base).GetDtype()
	if p == nil || !p.pure || len(p.outputs) != 1 || !metaMatches(m.g.meta(base), []int64{1, 1, halfRope}, dtype) {
		return false
	}
	var src uint32
	var ok bool
	if a, okU := bindOp(p.op, "aten.unsqueeze.default", 0, "self", "dim"); okU {
		s, okS := argSlot(a[0])
		dim, okD := argNormDim(a[1], 3)
		src, ok = s, okS && okD && dim == 0
	} else {
		src, ok = parseSimpleView(p.op)
	}
	return ok && metaMatches(m.g.meta(src), []int64{1, halfRope}, dtype) && m.canPeelCrossBarrier(p, src) && m.peelCosSinCastAliases(src) == cur
}

func (m *csa2DecodeMatcher) peelCosSinCastAliases(slot uint32) uint32 {
	cur := slot
	for range 8 {
		p := m.g.producer(cur)
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return cur
		}
		if src, ok := m.peelWideningFPCast(p, cur); ok {
			m.recordAux(p)
			cur = src
			continue
		}
		if src, ok := m.g.matchTransparentStep(p.op, cur, peelAliases); ok && m.canPeelCrossBarrier(p, src) {
			m.recordAux(p)
			cur = src
			continue
		}
		return cur
	}
	return cur
}

func (m *csa2DecodeMatcher) matchQTailRope(qRotSlot uint32, outShape []int64, qDtype string, oRope tailRopeResult) (uint32, bool) {
	qProd := m.g.producer(qRotSlot)
	if qProd == nil || !qProd.pure || (qProd.barrierEpoch != m.prevEpoch && qProd.barrierEpoch != m.curEpoch) {
		return 0, false
	}
	savedAt := m.at
	m.at = qProd
	qRope, ok := m.matchTailRope(qRotSlot, outShape, qDtype, false)
	m.at = savedAt
	return qRope.xSlot, ok && qRope.cosSlot == oRope.cosSlot && qRope.sinSlot == oRope.sinSlot && qRope.halfRope == oRope.halfRope
}

func (m *csa2DecodeMatcher) matchKTailRopeAndNorm(
	kvCurRaw uint32, b, d int64, cacheDtype string, oRope tailRopeResult,
) (uint32, uint32, float64, bool) {
	p := m.g.producer(kvCurRaw)
	if p == nil || !p.pure || p.barrierEpoch != m.prevEpoch || len(p.outputs) != 1 {
		return 0, 0, 0, false
	}
	kShape := []int64{b, 1, d}
	savedAt := m.at
	defer func() { m.at = savedAt }()
	sameRope := func(r tailRopeResult) bool {
		return r.cosSlot == oRope.cosSlot && r.sinSlot == oRope.sinSlot && r.halfRope == oRope.halfRope
	}

	var kRope tailRopeResult
	kDtype, matched := cacheDtype, false
	if src, ok := parsePureCast(p.op); ok && validSlotMeta(m.g.meta(src), 3) && slices.Equal(m.g.meta(src).GetShape(), kShape) {
		srcDtype := canonicalDtype(m.g.meta(src).GetDtype())
		if srcProd := m.g.producer(src); fusedAddRMSNormDtypes[srcDtype] && m.g.noBarrierBetween(srcProd, p) {
			savedData, savedAux := len(m.data), len(m.aux)
			m.at = srcProd
			if r, okR := m.matchTailRope(src, kShape, srcDtype, false); okR && sameRope(r) {
				m.data = append(m.data, p)
				kRope, kDtype, matched = r, srcDtype, true
			} else {
				m.data, m.aux = m.data[:savedData], m.aux[:savedAux]
			}
		}
	}
	if !matched {
		m.at = p
		r, okR := m.matchTailRope(kvCurRaw, kShape, cacheDtype, false)
		if !okR || !sameRope(r) {
			return 0, 0, 0, false
		}
		kRope = r
	}
	m.at = p
	return m.matchKRMSNorm(kRope.xSlot, b, d, kDtype)
}

func (m *csa2DecodeMatcher) matchTailRope(slot uint32, wantShape []int64, wantDtype string, inverse bool) (tailRopeResult, bool) {
	rank, d := len(wantShape), wantShape[len(wantShape)-1]
	cur := m.strip(slot, peelAliases)
	prod := m.prod(cur)
	if prod == nil || !metaMatches(m.g.meta(cur), wantShape, wantDtype) {
		return tailRopeResult{}, false
	}
	if prod.op.GetOp() == "aten.cat.default" {
		return m.matchPartialTailRope(prod, wantShape, wantDtype, inverse)
	}
	tailIn, cosSlot, sinSlot, ok := m.matchRotatedTail(cur, wantShape[:rank-1], wantShape[0], d, wantDtype, inverse)
	if !ok {
		return tailRopeResult{}, false
	}
	xSlot := m.strip(tailIn, peelIdentity)
	if p := m.prod(xSlot); p != nil {
		if src, okS := parseSliceLastDim(p.op, rank, d, 0, d); okS && metaMatches(m.g.meta(src), wantShape, wantDtype) {
			m.data = append(m.data, p)
			xSlot = m.strip(src, peelIdentity)
		}
	}
	return tailRopeResult{xSlot, cosSlot, sinSlot, d / 2}, metaMatches(m.g.meta(xSlot), wantShape, wantDtype)
}

func (m *csa2DecodeMatcher) matchPartialTailRope(catNode *ssaNode, wantShape []int64, wantDtype string, inverse bool) (tailRopeResult, bool) {
	rank, d := len(wantShape), wantShape[len(wantShape)-1]
	cb, ok := bindOp(catNode.op, "aten.cat.default", 0, "tensors", "dim")
	if !ok || !isLastDimArg(cb[1], rank) || len(cb[0].GetSequenceVal().GetItems()) != 2 {
		return tailRopeResult{}, false
	}
	items := cb[0].GetSequenceVal().GetItems()
	headSlot, okH := argSlot(items[0])
	rotSlot, okR := argSlot(items[1])
	hm, rm := m.g.meta(headSlot), m.g.meta(rotSlot)
	if !okH || !okR || !validSlotMeta(hm, rank) || !validSlotMeta(rm, rank) ||
		canonicalDtype(hm.GetDtype()) != wantDtype || canonicalDtype(rm.GetDtype()) != wantDtype {
		return tailRopeResult{}, false
	}
	headDim, rd := hm.GetShape()[rank-1], rm.GetShape()[rank-1]
	if headDim <= 0 || rd <= 0 || rd%2 != 0 || headDim+rd != d ||
		!slices.Equal(hm.GetShape()[:rank-1], wantShape[:rank-1]) || !slices.Equal(rm.GetShape()[:rank-1], wantShape[:rank-1]) {
		return tailRopeResult{}, false
	}
	m.data = append(m.data, catNode)
	peelSlice := func(s uint32, start, end int64) (uint32, bool) {
		p := m.prod(m.strip(s, peelIdentity))
		if p == nil {
			return 0, false
		}
		src, okS := parseSliceLastDim(p.op, rank, d, start, end)
		if !okS {
			return 0, false
		}
		m.data = append(m.data, p)
		return m.strip(src, peelIdentity), true
	}
	xFromHead, ok := peelSlice(headSlot, 0, headDim)
	if !ok || !metaMatches(m.g.meta(xFromHead), wantShape, wantDtype) {
		return tailRopeResult{}, false
	}
	tailIn, cosSlot, sinSlot, ok := m.matchRotatedTail(rotSlot, wantShape[:rank-1], wantShape[0], rd, wantDtype, inverse)
	if !ok {
		return tailRopeResult{}, false
	}
	xFromTail, ok := peelSlice(tailIn, headDim, d)
	return tailRopeResult{xFromHead, cosSlot, sinSlot, rd / 2}, ok && xFromTail == xFromHead
}

func (m *csa2DecodeMatcher) matchRotatedTail(rotSlot uint32, prefix []int64, b, rd int64, wantDtype string, inverse bool) (uint32, uint32, uint32, bool) {
	rank, half := len(prefix)+1, rd/2
	rotShape := append(slices.Clone(prefix), rd)
	pairShape := append(slices.Clone(prefix), half, 2)
	halfShape := append(slices.Clone(prefix), half)

	out0, out1, ok := m.matchRotatedTailOutput(rotSlot, rank, rotShape, pairShape, halfShape)
	if !ok {
		return 0, 0, 0, false
	}
	return m.matchTailRopeArithAndInputs(out0, out1, b, rank, half, halfShape, pairShape, rotShape, wantDtype, inverse)
}

func (m *csa2DecodeMatcher) matchRotatedTailOutput(rotSlot uint32, rank int, rotShape, pairShape, halfShape []int64) (uint32, uint32, bool) {
	cur := m.strip(rotSlot, peelAliases)
	if p := m.prod(cur); p != nil {
		if src, ok := parsePureCast(p.op); ok && metaMatches(m.g.meta(src), rotShape, "float32") {
			m.data = append(m.data, p)
			cur = m.strip(src, peelAliases)
		}
	}
	flatNode := m.prod(cur)
	if flatNode == nil || !metaMatches(m.g.meta(cur), rotShape, "float32") {
		return 0, 0, false
	}
	var stackSlot uint32
	var ok bool
	if fb, okF := bindOp(flatNode.op, "aten.flatten.using_ints", 0, "self", "start_dim", "end_dim"); okF {
		src, okS := argSlot(fb[0])
		start, okSt := argNormDim(fb[1], rank+1)
		end, okEn := rank, true
		if fb[2] != nil && !isNoneArg(fb[2]) {
			end, okEn = argNormDim(fb[2], rank+1)
		}
		stackSlot, ok = src, okS && okSt && okEn && start == rank-1 && end == rank
	} else if isCSA2RowMajorView(flatNode.op) {
		stackSlot, ok = firstSlotArg(flatNode.op)
	}
	if !ok || !metaMatches(m.g.meta(stackSlot), pairShape, "float32") {
		return 0, 0, false
	}
	m.data = append(m.data, flatNode)
	return m.matchPairStack(stackSlot, halfShape)
}

func (m *csa2DecodeMatcher) matchRotatedTailInput(x0, x1 uint32, pairShape, rotShape []int64, wantDtype string) (uint32, bool) {
	pairSlot, ok := m.matchPairUnbind(x0, x1, pairShape)
	if !ok {
		return 0, false
	}
	reshNode := m.prod(m.strip(pairSlot, peelCopies))
	if reshNode == nil || !isCSA2RowMajorView(reshNode.op) {
		return 0, false
	}
	tailF32, ok := firstSlotArg(reshNode.op)
	if !ok || !metaMatches(m.g.meta(tailF32), rotShape, "float32") {
		return 0, false
	}
	m.data = append(m.data, reshNode)
	tailBase := m.strip(tailF32, peelCopies)
	if p := m.prod(tailBase); p != nil {
		if src, ok := parsePureCast(p.op); ok && metaMatches(m.g.meta(src), rotShape, wantDtype) {
			m.data = append(m.data, p)
			tailBase = src
		}
	}
	return tailBase, metaMatches(m.g.meta(tailBase), rotShape, wantDtype)
}

func (m *csa2DecodeMatcher) matchPairStack(stackSlot uint32, halfShape []int64) (uint32, uint32, bool) {
	pairRank := len(halfShape) + 1
	p := m.prod(m.strip(stackSlot, peelCopies))
	if p == nil {
		return 0, 0, false
	}
	if sb, ok := bindOp(p.op, "aten.stack.default", 0, "tensors", "dim"); ok && isLastDimArg(sb[1], pairRank) && len(sb[0].GetSequenceVal().GetItems()) == 2 {
		items := sb[0].GetSequenceVal().GetItems()
		a, okA := argSlot(items[0])
		b, okB := argSlot(items[1])
		if !okA || !okB || !metaMatches(m.g.meta(a), halfShape, "float32") || !metaMatches(m.g.meta(b), halfShape, "float32") {
			return 0, 0, false
		}
		m.data = append(m.data, p)
		return a, b, true
	}
	cb, ok := bindOp(p.op, "aten.cat.default", 0, "tensors", "dim")
	if !ok || !isLastDimArg(cb[1], pairRank) || len(cb[0].GetSequenceVal().GetItems()) != 2 {
		return 0, 0, false
	}
	unsqShape := append(slices.Clone(halfShape), 1)
	peelUnsq := func(item *pb.OpArg) (uint32, bool) {
		s, okI := argSlot(item)
		up := m.prod(s)
		if !okI || up == nil || !metaMatches(m.g.meta(up.outputs[0]), unsqShape, "float32") {
			return 0, false
		}
		var src uint32
		var okS bool
		if ub, okU := bindOp(up.op, "aten.unsqueeze.default", 0, "self", "dim"); okU && isLastDimArg(ub[1], pairRank) {
			src, okS = argSlot(ub[0])
		} else if isCSA2RowMajorView(up.op) {
			src, okS = firstSlotArg(up.op)
		}
		if !okS || !metaMatches(m.g.meta(src), halfShape, "float32") {
			return 0, false
		}
		m.data = append(m.data, up)
		return src, true
	}
	items := cb[0].GetSequenceVal().GetItems()
	a, okA := peelUnsq(items[0])
	b, okB := peelUnsq(items[1])
	if !okA || !okB {
		return 0, 0, false
	}
	m.data = append(m.data, p)
	return a, b, true
}

func (m *csa2DecodeMatcher) matchTailRopeArithAndInputs(
	out0, out1 uint32, b int64, rank int, half int64, halfShape, pairShape, rotShape []int64, wantDtype string, inverse bool,
) (uint32, uint32, uint32, bool) {
	n0, subB, okSub := m.bind(out0, "aten.sub.Tensor", "self", "other", "alpha")
	n1 := m.prod(out1)
	if !okSub || !isAlphaOneOrNone(subB[2]) || n1 == nil {
		return 0, 0, 0, false
	}
	subL, okSL := argSlot(subB[0])
	subR, okSR := argSlot(subB[1])
	addL, addR, okAdd := matchResidualAdd(n1.op)
	if !okSL || !okSR || !okAdd {
		return 0, 0, 0, false
	}
	p0a, p0b, ok0 := m.matchF32Mul(subL, halfShape)
	p1a, p1b, ok1 := m.matchF32Mul(subR, halfShape)
	a0, a1, okA := m.matchF32Mul(addL, halfShape)
	a2, a3, okB := m.matchF32Mul(addR, halfShape)
	if !ok0 || !ok1 || !okA || !okB {
		return 0, 0, 0, false
	}
	m.data = append(m.data, n0, n1)
	addTerms := [2][2]uint32{{a0, a1}, {a2, a3}}
	for _, c0 := range [2][2]uint32{{p0a, p0b}, {p0b, p0a}} {
		for _, c1 := range [2][2]uint32{{p1a, p1b}, {p1b, p1a}} {
			for _, ord := range [2][2][2]uint32{{addTerms[0], addTerms[1]}, {addTerms[1], addTerms[0]}} {
				if tailIn, cosSlot, sinSlot, ok := m.tryTailRopePairing(c0, c1, ord, b, rank, half, pairShape, rotShape, wantDtype, inverse); ok {
					return tailIn, cosSlot, sinSlot, true
				}
			}
		}
	}
	return 0, 0, 0, false
}

func (m *csa2DecodeMatcher) tryTailRopePairing(
	c0, c1 [2]uint32, ord [2][2]uint32, b int64, rank int, half int64, pairShape, rotShape []int64, wantDtype string, inverse bool,
) (uint32, uint32, uint32, bool) {
	savedData, savedAux := len(m.data), len(m.aux)
	rollback := func() (uint32, uint32, uint32, bool) {
		m.data, m.aux = m.data[:savedData], m.aux[:savedAux]
		return 0, 0, 0, false
	}
	x0 := m.strip(c0[0], peelAliases)
	x1 := m.strip(c1[0], peelAliases)
	if x0 == x1 {
		return rollback()
	}
	other := func(t [2]uint32, want uint32) (uint32, bool) {
		if b0, al := m.g.stripTransparent(t[0], m.at, peelAliases); b0 == want {
			m.data = append(m.data, al...)
			return t[1], true
		}
		if b1, al := m.g.stripTransparent(t[1], m.at, peelAliases); b1 == want {
			m.data = append(m.data, al...)
			return t[0], true
		}
		return 0, false
	}
	s2, okS := other(ord[0], x0)
	c2, okC := other(ord[1], x1)
	if !okS || !okC {
		return rollback()
	}
	cos1, okC1 := m.peelCosSin(c0[1], b, rank, half, false)
	cos2, okC2 := m.peelCosSin(c2, b, rank, half, false)
	sin1, okS1 := m.peelCosSin(c1[1], b, rank, half, inverse)
	sin2, okS2 := m.peelCosSin(s2, b, rank, half, inverse)
	if !okC1 || !okC2 || !okS1 || !okS2 || cos1 != cos2 || sin1 != sin2 || !slices.Equal(m.g.meta(cos1).GetShape(), m.g.meta(sin1).GetShape()) {
		return rollback()
	}
	tailIn, ok := m.matchRotatedTailInput(x0, x1, pairShape, rotShape, wantDtype)
	if !ok {
		return rollback()
	}
	return tailIn, cos1, sin1, true
}

func (m *csa2DecodeMatcher) matchF32Mul(slot uint32, wantShape []int64) (uint32, uint32, bool) {
	p := m.prod(slot)
	if p == nil || !metaMatches(m.g.meta(p.outputs[0]), wantShape, "float32") {
		return 0, 0, false
	}
	a, b, ok := matchBinaryOp(p.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, false
	}
	m.data = append(m.data, p)
	return a, b, true
}

func (m *csa2DecodeMatcher) matchPairUnbind(x0, x1 uint32, pairShape []int64) (uint32, bool) {
	p0, p1 := m.g.producer(x0), m.g.producer(x1)
	if !m.g.noBarrierBetween(p0, m.at) || !m.g.noBarrierBetween(p1, m.at) {
		return 0, false
	}
	pairRank := len(pairShape)
	if p0 == p1 && p0.op.GetOp() == "aten.unbind.int" && len(p0.outputs) == 2 && x0 == p0.outputs[0] && x1 == p0.outputs[1] {
		ub, ok := bindOp(p0.op, "aten.unbind.int", 2, "self", "dim")
		if !ok || !isLastDimArg(ub[1], pairRank) {
			return 0, false
		}
		src, okS := argSlot(ub[0])
		if !okS || !metaMatches(m.g.meta(src), pairShape, "float32") {
			return 0, false
		}
		m.data = append(m.data, p0)
		return src, true
	}
	parseSel := func(op *pb.FunctionOp, want int64) (uint32, bool) {
		sb, ok := bindOp(op, "aten.select.int", 0, "self", "dim", "index")
		if !ok || !isLastDimArg(sb[1], pairRank) {
			return 0, false
		}
		src, okS := argSlot(sb[0])
		idx, okI := argInt(sb[2])
		if idx < 0 {
			idx += 2
		}
		return src, okS && okI && idx == want
	}
	s0, ok0 := parseSel(p0.op, 0)
	s1, ok1 := parseSel(p1.op, 1)
	if !ok0 || !ok1 {
		return 0, false
	}
	b0, b1 := m.strip(s0, peelAliases), m.strip(s1, peelAliases)
	if b0 != b1 || !metaMatches(m.g.meta(b0), pairShape, "float32") {
		return 0, false
	}
	m.data = append(m.data, p0, p1)
	return b0, true
}

func (m *csa2DecodeMatcher) peelCosSin(slot uint32, b int64, xRank int, half int64, expectNeg bool) (uint32, bool) {
	isBase3D := func(s uint32) bool {
		mt := m.g.meta(s)
		return validSlotMeta(mt, 3) && fusedAddRMSNormDtypes[canonicalDtype(mt.GetDtype())] &&
			(mt.GetShape()[0] == 1 || mt.GetShape()[0] == b) && mt.GetShape()[1] == 1 && mt.GetShape()[2] == half
	}
	cur, negCount := slot, 0
	for range 12 {
		p := m.g.producer(cur)
		baseReady := isBase3D(cur) && ((expectNeg && negCount == 1) || (!expectNeg && negCount == 0))
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return cur, baseReady
		}
		if src, ok := parsePureCast(p.op); ok && sameValidShape(m.g.meta(src), m.g.meta(cur), false) &&
			isSameOrWideningFPCast(m.g.meta(src).GetDtype(), m.g.meta(cur).GetDtype()) && m.canPeelCrossBarrier(p, src) {
			m.recordAux(p)
			cur = src
			continue
		}
		if baseReady {
			if src, ok := m.g.matchTransparentStep(p.op, cur, peelAliases); ok && isBase3D(src) && m.canPeelCrossBarrier(p, src) {
				m.recordAux(p)
				cur = src
				continue
			}
			return cur, true
		}
		if nb, ok := bindOp(p.op, "aten.neg.default", 0, "self"); ok {
			src, okS := argSlot(nb[0])
			if !okS || !sameValidShape(m.g.meta(src), m.g.meta(cur), true) || !expectNeg || negCount > 0 || !m.canPeelCrossBarrier(p, src) {
				return 0, false
			}
			negCount++
			m.recordAux(p)
			cur = src
			continue
		}
		if src, ok := peelCosSinShapeStep(m.g, p.op, cur, b, xRank, half); ok && m.canPeelCrossBarrier(p, src) {
			m.recordAux(p)
			cur = src
			continue
		}
		return 0, false
	}
	return 0, false
}

func peelCosSinShapeStep(g *ssaGraph, op *pb.FunctionOp, cur uint32, b int64, xRank int, half int64) (uint32, bool) {
	if !isViewOrExpandOp(op.GetOp()) {
		return 0, false
	}
	src, ok := firstSlotArg(op)
	sm, cm := g.meta(src), g.meta(cur)
	if !ok || sm == nil || cm == nil || canonicalDtype(sm.GetDtype()) != canonicalDtype(cm.GetDtype()) {
		return 0, false
	}
	ss, cs := sm.GetShape(), cm.GetShape()
	is3Dto4D := xRank == 4 && len(ss) == 3 && len(cs) == 4 && (ss[0] == 1 || ss[0] == b) && ss[1] == 1 && ss[2] == half &&
		cs[0] == ss[0] && cs[1] == 1 && cs[2] == 1 && cs[3] == half
	switch op.GetOp() {
	case "aten.expand.default":
		if len(ss) != len(cs) || (len(cs) != 3 && len(cs) != 4) || cs[len(cs)-1] != half {
			return 0, false
		}
		for i := range cs {
			if ss[i] != cs[i] && ss[i] != 1 {
				return 0, false
			}
		}
		return src, true
	case "aten.unsqueeze.default":
		ub, okU := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !okU {
			return 0, false
		}
		dim, okD := argNormDim(ub[1], 4)
		return src, okD && dim == 2 && is3Dto4D
	default:
		return src, slices.Equal(ss, cs) || is3Dto4D
	}
}

func (m *csa2DecodeMatcher) foldRopeTableLookup(cosSlot, sinSlot, cachePosSlot, cacheSlot uint32, b, halfRope int64) (uint32, uint32) {
	savedAux := len(m.aux)
	posRoot, okP := m.peelSingleElemPos(cachePosSlot, cachePosSlot, 0, false)
	cosTbl, okC := m.peelRopeTableSlot(cosSlot, cachePosSlot, posRoot, b, halfRope)
	sinTbl, okS := m.peelRopeTableSlot(sinSlot, cachePosSlot, posRoot, b, halfRope)
	cacheRoot := aliasRoot(m.g, cacheSlot, nil)
	if !okP || !okC || !okS || !slices.Equal(m.g.meta(cosTbl).GetShape(), m.g.meta(sinTbl).GetShape()) ||
		aliasRoot(m.g, cosTbl, nil) == cacheRoot || aliasRoot(m.g, sinTbl, nil) == cacheRoot {
		m.aux = m.aux[:savedAux]
		return cosSlot, sinSlot
	}
	return cosTbl, sinTbl
}

func ropeStepBatch(mt *pb.SlotMeta, maxBatch, halfRope int64) (int64, bool) {
	sh := mt.GetShape()
	if mt == nil || !fusedAddRMSNormDtypes[canonicalDtype(mt.GetDtype())] || len(sh) < 1 || len(sh) > 4 || sh[len(sh)-1] != halfRope {
		return 0, false
	}
	if allOnes(sh[:len(sh)-1]) {
		return 1, true
	}
	return maxBatch, maxBatch > 1 && len(sh) >= 2 && sh[0] == maxBatch && allOnes(sh[1:len(sh)-1])
}

func (m *csa2DecodeMatcher) peelRopeTableSlot(slot, cachePosSlot, posRoot uint32, b, halfRope int64) (uint32, bool) {
	cur, curBatch, ok := slot, int64(0), false
	if curBatch, ok = ropeStepBatch(m.g.meta(cur), b, halfRope); !ok {
		return 0, false
	}
	for range 12 {
		p := m.g.producer(cur)
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return 0, false
		}
		if tbl, okL := m.matchRopeTableLookupOp(p, cur, cachePosSlot, posRoot, curBatch, halfRope); okL {
			m.recordAux(p)
			return m.peelCosSinCastAliases(tbl), true
		}
		if src, okC := m.peelWideningFPCast(p, cur); okC {
			m.recordAux(p)
			cur = src
			continue
		}
		src, okW := m.peelRopeViewStep(p, cur, true)
		srcBatch, okB := ropeStepBatch(m.g.meta(src), curBatch, halfRope)
		if !okW || !okB || (p.op.GetOp() != "aten.expand.default" && srcBatch != curBatch) {
			return 0, false
		}
		m.recordAux(p)
		cur, curBatch = src, srcBatch
	}
	return 0, false
}

func (m *csa2DecodeMatcher) peelWideningFPCast(p *ssaNode, cur uint32) (uint32, bool) {
	src, ok := parsePureCast(p.op)
	return src, ok && sameValidShape(m.g.meta(src), m.g.meta(cur), false) &&
		isSameOrWideningFPCast(m.g.meta(src).GetDtype(), m.g.meta(cur).GetDtype()) && m.canPeelCrossBarrier(p, src)
}

func (m *csa2DecodeMatcher) peelRopeViewStep(p *ssaNode, cur uint32, keepLastDim bool) (uint32, bool) {
	if src, ok := m.g.matchTransparentStep(p.op, cur, peelAliases|peelSameCopies|peelFullSlice|peelShapeOps); ok && m.canPeelCrossBarrier(p, src) {
		return src, true
	}
	src, ok := firstSlotArg(p.op)
	sm, cm := m.g.meta(src), m.g.meta(cur)
	if !ok || sm == nil || cm == nil || canonicalDtype(sm.GetDtype()) != canonicalDtype(cm.GetDtype()) || !m.canPeelCrossBarrier(p, src) {
		return 0, false
	}
	ss := sm.GetShape()
	switch p.op.GetOp() {
	case "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims":
		return src, len(ss) > len(cm.GetShape())
	case "aten.select.int":
		if sb, okS := bindOp(p.op, "aten.select.int", 0, "self", "dim", "index"); okS {
			d, okD := argNormDim(sb[1], len(ss))
			idx, okI := argInt(sb[2])
			return src, okD && (!keepLastDim || d < len(ss)-1) && ss[d] == 1 && okI && (idx == 0 || idx == -1)
		}
	}
	return 0, false
}

func (m *csa2DecodeMatcher) matchRopeTableLookupOp(p *ssaNode, cur, cachePosSlot, posRoot uint32, curBatch, halfRope int64) (uint32, bool) {
	tbl, okT := firstSlotArg(p.op)
	cm, tm := m.g.meta(cur), m.g.meta(tbl)
	if !okT || cm == nil || tm == nil || canonicalDtype(tm.GetDtype()) != canonicalDtype(cm.GetDtype()) || !fusedAddRMSNormDtypes[canonicalDtype(cm.GetDtype())] {
		return 0, false
	}
	sh, seqDim := tm.GetShape(), -1
	if len(sh) == 2 && curBatch == 1 && sh[0] > 0 && sh[1] == halfRope {
		seqDim = 0
	} else if len(sh) == 3 && sh[0] == curBatch && sh[1] > 0 && sh[2] == halfRope {
		seqDim = 1
	}
	if seqDim < 0 || !m.slotUnmutatedAfter(p, tbl) {
		return 0, false
	}
	idx, end, isSlice, ok := parseRopeLookupIdx(m.g, p.op, len(sh), len(cm.GetShape()), seqDim)
	if !ok || !m.slotUnmutatedAfter(p, idx) {
		return 0, false
	}
	if isSlice {
		return tbl, m.slotUnmutatedAfter(p, end) && m.matchTablePosSlice(idx, end, cachePosSlot, posRoot, sh[seqDim])
	}
	return tbl, m.matchTablePosIndex(idx, cachePosSlot, posRoot, sh[seqDim])
}

func parseRopeLookupIdx(g *ssaGraph, op *pb.FunctionOp, rank, outRank, seqDim int) (idx, end uint32, isSlice, ok bool) {
	dimOK := func(a *pb.OpArg) bool { d, okD := argNormDim(a, rank); return okD && d == seqDim }
	switch opName := op.GetOp(); opName {
	case "aten.index_select.default", "aten.select.int":
		b, okB := bindOp(op, opName, 0, "self", "dim", "index")
		wantRank := rank
		if opName == "aten.select.int" {
			wantRank--
		}
		if okB && dimOK(b[1]) && outRank == wantRank {
			idx, ok = argSlot(b[2])
			return idx, 0, false, ok && (opName == "aten.select.int" || len(g.meta(idx).GetShape()) <= 1)
		}
	case "aten.index.Tensor":
		if b, okB := bindOp(op, "aten.index.Tensor", 0, "self", "indices"); okB {
			if seq, okS := b[1].GetKind().(*pb.OpArg_SequenceVal); okS {
				items := seq.SequenceVal.GetItems()
				if len(items) > seqDim && len(items) <= rank &&
					!slices.ContainsFunc(items[:seqDim], func(a *pb.OpArg) bool { return !isNoneArg(a) }) &&
					!slices.ContainsFunc(items[seqDim+1:], func(a *pb.OpArg) bool { return !isNoneArg(a) }) {
					idx, ok = argSlot(items[seqDim])
					return idx, 0, false, ok && outRank == rank-1+len(g.meta(idx).GetShape())
				}
			}
		}
	case "aten.slice.Tensor":
		if b, okB := bindOp(op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step"); okB && dimOK(b[1]) && outRank == rank && (isNoneArg(b[4]) || argIntEq(b[4], 1)) {
			idx, ok1 := argSlot(b[2])
			end, ok2 := argSlot(b[3])
			return idx, end, true, ok1 && ok2
		}
	}
	return 0, 0, false, false
}

func (m *csa2DecodeMatcher) peelSingleElemPos(slot, cachePosSlot, posRoot uint32, recordAux bool) (uint32, bool) {
	isPos := func(s uint32) bool {
		mt := m.g.meta(s)
		return mt != nil && isPosDtype(canonicalDtype(mt.GetDtype())) && allOnes(mt.GetShape())
	}
	if !isPos(slot) {
		return 0, false
	}
	cur := slot
	for range 8 {
		if recordAux && cur == cachePosSlot {
			return posRoot, true
		}
		p := m.g.producer(cur)
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return cur, true
		}
		src, ok := parsePureCast(p.op)
		if !ok || !sameValidShape(m.g.meta(src), m.g.meta(cur), false) ||
			!isWideningPosCast(canonicalDtype(m.g.meta(src).GetDtype()), canonicalDtype(m.g.meta(cur).GetDtype())) || !m.slotUnmutatedAfter(p, src) {
			if src, ok = m.peelRopeViewStep(p, cur, false); !ok || !isPos(src) {
				return cur, true
			}
		}
		if recordAux {
			m.recordAux(p)
		}
		cur = src
	}
	return cur, true
}

func (m *csa2DecodeMatcher) matchTablePosIndex(idxSlot, cachePosSlot, posRoot uint32, tableLen int64) bool {
	base, ok := m.peelSingleElemPos(idxSlot, cachePosSlot, posRoot, true)
	if !ok || base == posRoot {
		return ok
	}
	p := m.g.producer(base)
	if p == nil || !p.pure || len(p.outputs) != 1 {
		return false
	}
	cb, okC := bindOp(p.op, "aten.clamp.default", 0, "self", "min", "max")
	src, okS := uint32(0), false
	if okC && argIntEq(cb[1], 0) && argIntEq(cb[2], tableLen-1) {
		src, okS = argSlot(cb[0])
	}
	if !okS || !m.slotUnmutatedAfter(p, src) {
		return false
	}
	m.recordAux(p)
	unclamped, okU := m.peelSingleElemPos(src, cachePosSlot, posRoot, true)
	return okU && unclamped == posRoot
}

func (m *csa2DecodeMatcher) matchTablePosSlice(start, end, cachePosSlot, posRoot uint32, tableLen int64) bool {
	startBase, okS := m.peelSingleElemPos(start, cachePosSlot, posRoot, true)
	endBase, okE := m.peelSingleElemPos(end, cachePosSlot, posRoot, true)
	endProd := m.g.producer(endBase)
	if !okS || !okE || endProd == nil || !endProd.pure || len(endProd.outputs) != 1 {
		return false
	}
	endArg, okOff := parseIntOffset(endProd.op, 1)
	endArgBase, okEA := m.peelSingleElemPos(endArg, cachePosSlot, posRoot, true)
	if !okOff || !m.slotUnmutatedAfter(endProd, endArg) || !okEA || endArgBase != startBase {
		return false
	}
	m.recordAux(endProd)
	return m.matchTablePosIndex(startBase, cachePosSlot, posRoot, tableLen)
}

func (m *csa2DecodeMatcher) matchWinRows(rowsSlot uint32, kvCopy kvCopyMatch, b, windowSize, d int64) (uint32, bool) {
	viewNode := m.prod(m.strip(rowsSlot, peelCopies))
	if viewNode == nil || !isCSA2RowMajorView(viewNode.op) {
		return 0, false
	}
	selOut, ok := firstSlotArg(viewNode.op)
	if !ok || !metaMatches(m.g.meta(selOut), []int64{b, windowSize, d}, kvCopy.dtype) {
		return 0, false
	}
	selNode, sb, ok := m.bind(m.strip(selOut, peelCopies), "aten.index_select.default", "self", "dim", "index")
	if !ok {
		return 0, false
	}
	srcSlot, okS := argSlot(sb[0])
	dim, okD := argNormDim(sb[1], 3)
	idxSlot, okI := argSlot(sb[2])
	if !okS || !okD || dim != 1 || !okI {
		return 0, false
	}
	if srcBase := m.strip(srcSlot, peelAliases); srcBase != kvCopy.cacheSlot && srcBase != kvCopy.node.outputs[0] {
		return 0, false
	}
	idxMeta := m.g.meta(idxSlot)
	if !validSlotMeta(idxMeta, 1) || idxMeta.GetShape()[0] != windowSize || !isPosDtype(canonicalDtype(idxMeta.GetDtype())) {
		return 0, false
	}
	m.data = append(m.data, viewNode, selNode)
	idxCur := m.strip(idxSlot, peelCopies)
	if p := m.prod(idxCur); p != nil && (isCSA2RowMajorView(p.op) || p.op.GetOp() == "aten.squeeze.dim" || p.op.GetOp() == "aten.squeeze.default") {
		if src, okF := firstSlotArg(p.op); okF && validSlotMeta(m.g.meta(src), 2) &&
			m.g.meta(src).GetShape()[0] == 1 && m.g.meta(src).GetShape()[1] == windowSize &&
			canonicalDtype(m.g.meta(src).GetDtype()) == canonicalDtype(m.g.meta(idxCur).GetDtype()) {
			m.data, idxCur = append(m.data, p), src
		}
	}
	clampNode, cb, ok := m.bind(idxCur, "aten.clamp.default", "self", "min", "max")
	if !ok || !argIntEq(cb[1], 0) || !argIntEq(cb[2], kvCopy.maxCacheLen-1) {
		return 0, false
	}
	wp, okWP := argSlot(cb[0])
	if !okWP {
		return 0, false
	}
	m.data = append(m.data, clampNode)
	return wp, true
}

func (m *csa2DecodeMatcher) matchWinValidAndPos(validSlot, winPosFromRows, copyPosRaw uint32, b, windowSize int64) (uint32, bool) {
	cur := m.peelWinValidShape(validSlot, b, windowSize)
	andNode := m.prod(cur)
	if andNode == nil || !metaMatches(m.g.meta(cur), []int64{1, windowSize}, "bool") {
		return 0, false
	}
	opName := andNode.op.GetOp()
	if opName != "aten.bitwise_and.Tensor" && opName != "aten.logical_and.default" {
		return 0, false
	}
	lhs, rhs, ok := matchBinaryOp(andNode.op, opName)
	if !ok {
		return 0, false
	}
	m.data = append(m.data, andNode)

	var wpGe, wpLe, cpHi uint32
	found := false
	for _, pair := range [2][2]uint32{{lhs, rhs}, {rhs, lhs}} {
		geNode := m.prod(pair[0])
		leNode := m.prod(pair[1])
		if geNode == nil || leNode == nil {
			continue
		}
		geOp := geNode.op.GetOp()
		if geOp != "aten.ge.Scalar" && geOp != "aten.ge.Tensor" {
			continue
		}
		gb, okG := bindOp(geNode.op, geOp, 0, "self", "other")
		if !okG || !argIntEq(gb[1], 0) ||
			!metaMatches(m.g.meta(geNode.outputs[0]), []int64{1, windowSize}, "bool") ||
			!metaMatches(m.g.meta(leNode.outputs[0]), []int64{1, windowSize}, "bool") {
			continue
		}
		gSlot, okGS := argSlot(gb[0])
		lSlot, cpSlot, okL := matchBinaryOp(leNode.op, "aten.le.Tensor")
		if okGS && okL && validSlotMeta(m.g.meta(lSlot), 2) && m.g.meta(lSlot).GetShape()[0] == 1 && m.g.meta(lSlot).GetShape()[1] == windowSize {
			m.data = append(m.data, geNode, leNode)
			wpGe, wpLe, cpHi, found = gSlot, lSlot, cpSlot, true
			break
		}
	}
	wpBase := m.strip(winPosFromRows, peelAliases)
	if !found || wpBase != m.strip(wpGe, peelAliases) || wpBase != m.strip(wpLe, peelAliases) {
		return 0, false
	}
	cpFromValid, okV := m.peelCachePos(cpHi)
	cpFromCopy, okC := m.peelCachePos(copyPosRaw)
	cpFromWP, okWP := m.matchWinPosExpr(wpBase, windowSize)
	return cpFromCopy, okV && okC && okWP && cpFromValid == cpFromCopy && cpFromWP == cpFromCopy
}

func (m *csa2DecodeMatcher) peelWinValidShape(validSlot uint32, b, windowSize int64) uint32 {
	cur := m.strip(validSlot, peelAliases)
	if p := m.prod(cur); p != nil && p.op.GetOp() == "aten.expand.default" {
		if src, ok := firstSlotArg(p.op); ok && (metaMatches(m.g.meta(src), []int64{1, 1, windowSize}, "bool") ||
			metaMatches(m.g.meta(src), []int64{b, 1, windowSize}, "bool")) {
			m.data = append(m.data, p)
			cur = m.strip(src, peelAliases)
		}
	}
	if p := m.prod(cur); p != nil {
		if ub, ok := bindOp(p.op, "aten.unsqueeze.default", 0, "self", "dim"); ok {
			if src, okS := argSlot(ub[0]); okS {
				if dim, okD := argNormDim(ub[1], 3); okD && dim == 0 && metaMatches(m.g.meta(src), []int64{1, windowSize}, "bool") {
					m.data = append(m.data, p)
					return m.strip(src, peelAliases)
				}
			}
		} else if isCSA2RowMajorView(p.op) {
			if src, ok := firstSlotArg(p.op); ok && metaMatches(m.g.meta(src), []int64{1, windowSize}, "bool") &&
				(metaMatches(m.g.meta(cur), []int64{1, 1, windowSize}, "bool") || (b == 1 && metaMatches(m.g.meta(cur), []int64{b, 1, windowSize}, "bool"))) {
				m.data = append(m.data, p)
				return m.strip(src, peelAliases)
			}
		}
	}
	return cur
}

func (m *csa2DecodeMatcher) matchWinPosExpr(wpSlot uint32, windowSize int64) (uint32, bool) {
	if !validSlotMeta(m.g.meta(wpSlot), 2) || m.g.meta(wpSlot).GetShape()[0] != 1 || m.g.meta(wpSlot).GetShape()[1] != windowSize ||
		!isPosDtype(canonicalDtype(m.g.meta(wpSlot).GetDtype())) {
		return 0, false
	}
	if p := m.prod(wpSlot); p != nil {
		if a, b, ok := matchResidualAdd(p.op); ok {
			for _, pair := range [2][2]uint32{{a, b}, {b, a}} {
				if m.matchWindowArange(pair[1], windowSize) {
					if cp, okSub := m.matchCachePosMinus(pair[0], windowSize-1); okSub {
						m.data = append(m.data, p)
						return cp, true
					}
				}
			}
		}
	}
	if windowSize == 1 {
		return m.peelCachePos(wpSlot)
	}
	return 0, false
}

func (m *csa2DecodeMatcher) matchCachePosMinus(slot uint32, offset int64) (uint32, bool) {
	cur := m.strip(slot, peelAliases)
	if offset == 0 {
		if cp, ok := m.peelCachePos(cur); ok {
			return cp, true
		}
	}
	p := m.prod(cur)
	if p == nil {
		return 0, false
	}
	src, ok := parseIntOffset(p.op, -offset)
	if !ok {
		return 0, false
	}
	cp, ok := m.peelCachePos(src)
	if !ok {
		return 0, false
	}
	m.data = append(m.data, p)
	return cp, true
}

func parseIntOffset(op *pb.FunctionOp, delta int64) (uint32, bool) {
	switch opName := op.GetOp(); opName {
	case "aten.add.Scalar", "aten.add.Tensor":
		if ab, ok := bindOp(op, opName, 0, "self", "other", "alpha"); ok && isAlphaOneOrNone(ab[2]) {
			if argIntEq(ab[1], delta) {
				return argSlot(ab[0])
			}
			if opName == "aten.add.Tensor" && argIntEq(ab[0], delta) {
				return argSlot(ab[1])
			}
		}
	case "aten.sub.Scalar", "aten.sub.Tensor":
		if sb, ok := bindOp(op, opName, 0, "self", "other", "alpha"); ok && isAlphaOneOrNone(sb[2]) && argIntEq(sb[1], -delta) {
			return argSlot(sb[0])
		}
	}
	return 0, false
}

func isAlphaOneOrNone(a *pb.OpArg) bool {
	if a == nil || isNoneArg(a) || argIntEq(a, 1) {
		return true
	}
	f, ok := argFiniteFloat(a)
	return ok && f == 1
}

func (m *csa2DecodeMatcher) matchWindowArange(slot uint32, length int64) bool {
	for cur, step := slot, 0; length > 0 && step < 4; step++ {
		p := m.g.producer(cur)
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return false
		}
		if matchZeroStepArange(p.op, m.g.meta(cur), length) {
			if !m.canPeelCrossBarrier(p, p.outputs[0]) {
				return false
			}
			m.recordAux(p)
			return true
		}
		src, ok := firstSlotArg(p.op)
		if !ok || !isViewOrExpandOp(p.op.GetOp()) || !validSlotMeta(m.g.meta(src), 1) || m.g.meta(src).GetShape()[0] != length || !m.canPeelCrossBarrier(p, src) {
			return false
		}
		m.recordAux(p)
		cur = src
	}
	return false
}

func (m *csa2DecodeMatcher) peelCachePos(slot uint32) (uint32, bool) {
	isBasePos := func(s uint32) bool {
		mt := m.g.meta(s)
		return validSlotMeta(mt, 1) && mt.GetShape()[0] == 1 && isPosDtype(canonicalDtype(mt.GetDtype()))
	}
	cur := slot
	for range 8 {
		p := m.g.producer(cur)
		if p == nil || !p.pure || len(p.outputs) != 1 {
			return cur, isBasePos(cur)
		}
		if src, ok := parsePureCast(p.op); ok && sameValidShape(m.g.meta(src), m.g.meta(cur), false) &&
			isWideningPosCast(canonicalDtype(m.g.meta(src).GetDtype()), canonicalDtype(m.g.meta(cur).GetDtype())) && m.canPeelCrossBarrier(p, src) {
			m.recordAux(p)
			cur = src
			continue
		}
		if isBasePos(cur) {
			if src, ok := m.g.matchTransparentStep(p.op, cur, peelAliases); ok && isBasePos(src) && m.canPeelCrossBarrier(p, src) {
				m.recordAux(p)
				cur = src
				continue
			}
			return cur, true
		}
		src, ok := firstSlotArg(p.op)
		sm, cm := m.g.meta(src), m.g.meta(cur)
		if !ok || !isViewOrExpandOp(p.op.GetOp()) || sm == nil || cm == nil ||
			canonicalDtype(sm.GetDtype()) != canonicalDtype(cm.GetDtype()) || len(sm.GetShape()) == 0 || !allOnes(sm.GetShape()) ||
			!m.canPeelCrossBarrier(p, src) {
			return 0, false
		}
		m.recordAux(p)
		cur = src
	}
	return 0, false
}

func (m *csa2DecodeMatcher) matchKRMSNorm(kNormSlot uint32, b, d int64, kDtype string) (uint32, uint32, float64, bool) {
	kShape := []int64{b, 1, d}
	prod := m.prod(kNormSlot)
	if prod == nil {
		return 0, 0, 0, false
	}
	if prod.op.GetOp() == "aten.rms_norm.default" {
		inSlot, normDim, wRaw, eps, ok := parseRMSNorm(prod.op)
		if !ok || normDim != d || eps < 0 || math.IsNaN(eps) || math.IsInf(eps, 0) || !metaMatches(m.g.meta(inSlot), kShape, kDtype) {
			return 0, 0, 0, false
		}
		wSlot, okW := m.peelKRMSNormWeight(wRaw, d)
		if !okW {
			return 0, 0, 0, false
		}
		m.data = append(m.data, prod)
		return inSlot, wSlot, eps, true
	}
	scaledSlot := prod.outputs[0]
	if src, ok := parsePureCast(prod.op); ok && metaMatches(m.g.meta(src), kShape, "float32") && metaMatches(m.g.meta(scaledSlot), kShape, kDtype) {
		m.data = append(m.data, prod)
		scaledSlot = m.strip(src, peelAliases)
		prod = m.prod(scaledSlot)
	}
	if prod == nil || !metaMatches(m.g.meta(scaledSlot), kShape, "float32") {
		return 0, 0, 0, false
	}
	hFromMul, rsqrtSlot, wSlot, ok := m.matchKRMSNormScaleChain(prod, b, d, kShape)
	if !ok {
		return 0, 0, 0, false
	}
	hFromSq, eps, ok := m.matchKRMSNormVariance(rsqrtSlot, b, d)
	if !ok {
		return 0, 0, 0, false
	}
	hBase := m.strip(hFromMul, peelAliases)
	if hBase != m.strip(hFromSq, peelAliases) || !metaMatches(m.g.meta(hBase), kShape, "float32") {
		return 0, 0, 0, false
	}
	if cp := m.prod(hBase); cp != nil {
		if src, okC := parsePureCast(cp.op); okC && metaMatches(m.g.meta(src), kShape, kDtype) {
			m.data = append(m.data, cp)
			return src, wSlot, eps, true
		}
	}
	return hBase, wSlot, eps, kDtype == "float32"
}

func (m *csa2DecodeMatcher) matchKRMSNormScaleChain(mulNode *ssaNode, b, d int64, kShape []int64) (uint32, uint32, uint32, bool) {
	mulA, mulB, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, 0, false
	}
	for _, pair := range [2][2]uint32{{mulA, mulB}, {mulB, mulA}} {
		saved := len(m.data)
		if ws, okW := m.peelKRMSNormWeight(pair[1], d); okW {
			if m0, m1, okM := m.matchF32Mul(pair[0], kShape); okM {
				for _, mp := range [2][2]uint32{{m0, m1}, {m1, m0}} {
					if rp := m.prod(mp[1]); rp != nil && rp.op.GetOp() == "aten.rsqrt.default" && metaMatches(m.g.meta(rp.outputs[0]), []int64{b, 1, 1}, "float32") {
						m.data = append(m.data, mulNode)
						return mp[0], mp[1], ws, true
					}
				}
			}
		}
		m.data = m.data[:saved]
	}
	return 0, 0, 0, false
}

func (m *csa2DecodeMatcher) matchKRMSNormVariance(rsqrtSlot uint32, b, d int64) (uint32, float64, bool) {
	varShape := []int64{b, 1, 1}
	rsqrtNode, rb, ok := m.bind(rsqrtSlot, "aten.rsqrt.default", "self")
	if !ok {
		return 0, 0, false
	}
	varEpsSlot, okVE := argSlot(rb[0])
	if !okVE {
		return 0, 0, false
	}
	addNode := m.prod(varEpsSlot)
	if addNode == nil {
		return 0, 0, false
	}
	meanSlot, eps, okAdd := parseHCScalarOp(m.g, addNode, false, m.at, varShape)
	if !okAdd || eps < 0 {
		return 0, 0, false
	}
	meanNode, mb, okM := m.bind(meanSlot, "aten.mean.dim", "self", "dim", "keepdim", "dtype")
	if !okM || !metaMatches(m.g.meta(meanSlot), varShape, "float32") {
		return 0, 0, false
	}
	sqSlot, okSq := argSlot(mb[0])
	dim, okDim := argSingleIntSeq(mb[1])
	keepdim, okKD := argBool(mb[2])
	sqNode := m.prod(sqSlot)
	if !okSq || !okDim || !isLastDim(dim, 3) || !okKD || !keepdim || sqNode == nil ||
		(!isNoneArg(mb[3]) && (!isKind[*pb.OpArg_DtypeVal](mb[3]) || canonicalDtype(mb[3].GetDtypeVal()) != "float32")) ||
		!metaMatches(m.g.meta(sqSlot), []int64{b, 1, d}, "float32") {
		return 0, 0, false
	}
	hSlot, okSqOp := parseHCSquareOp(sqNode.op)
	if !okSqOp || !metaMatches(m.g.meta(hSlot), []int64{b, 1, d}, "float32") {
		return 0, 0, false
	}
	m.data = append(m.data, rsqrtNode, addNode, meanNode, sqNode)
	return hSlot, eps, true
}

func (m *csa2DecodeMatcher) peelKRMSNormWeight(slot uint32, d int64) (uint32, bool) {
	cur := slot
	for range 6 {
		mt := m.g.meta(cur)
		is1D := validSlotMeta(mt, 1) && mt.GetShape()[0] == d && fusedAddRMSNormDtypes[canonicalDtype(mt.GetDtype())]
		p := m.prod(cur)
		if p == nil {
			return cur, is1D
		}
		if src, ok := parsePureCast(p.op); ok && sameValidShape(m.g.meta(src), m.g.meta(cur), false) &&
			isSameOrWideningFPCast(m.g.meta(src).GetDtype(), m.g.meta(cur).GetDtype()) {
			m.data, cur = append(m.data, p), src
			continue
		}
		if is1D {
			if src, ok := m.g.matchTransparentStep(p.op, cur, peelAliases); ok {
				m.data, cur = append(m.data, p), src
				continue
			}
			return cur, true
		}
		src, ok := firstSlotArg(p.op)
		sm := m.g.meta(src)
		if !ok || !isViewOrExpandOp(p.op.GetOp()) || mt == nil || sm == nil ||
			len(mt.GetShape()) == 0 || len(sm.GetShape()) == 0 ||
			mt.GetShape()[len(mt.GetShape())-1] != d || sm.GetShape()[len(sm.GetShape())-1] != d ||
			!allOnes(sm.GetShape()[:len(sm.GetShape())-1]) ||
			(p.op.GetOp() != "aten.expand.default" && !allOnes(mt.GetShape()[:len(mt.GetShape())-1])) {
			return 0, false
		}
		m.data, cur = append(m.data, p), src
	}
	return 0, false
}

func dedupSSANodes(lists ...[]*ssaNode) []*ssaNode {
	var out []*ssaNode
	seen := make(map[int]bool)
	for _, list := range lists {
		for _, n := range list {
			if n != nil && !seen[n.idx] {
				seen[n.idx] = true
				out = append(out, n)
			}
		}
	}
	return out
}
