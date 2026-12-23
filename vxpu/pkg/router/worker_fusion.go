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
	"context"
	"math"
	"slices"
	"strings"
	"sync"

	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	fusedAddRMSNormRuleName  = "fused_add_rmsnorm"
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
	fusedQKNormRopeRuleName  = "fused_qk_norm_rope"
	fusedQKNormRopeCatalogOp = "vxpu::fused_qk_norm_rope"
	fusedQKNormRopeWorkerOp  = "vxpu.fused_qk_norm_rope.default"
	moeTopKSoftmaxRuleName   = "moe_topk_softmax"
	moeTopKSoftmaxCatalogOp  = "vxpu::moe_topk_softmax"
	moeTopKSoftmaxWorkerOp   = "vxpu.moe_topk_softmax.default"
)

var (
	defaultKernelCatalog  = sync.OnceValues(kernelplan.DefaultKernelCatalog)
	fusedAddRMSNormDtypes = map[string]bool{"bfloat16": true, "float16": true, "float32": true}
	cosSinViewOps         = map[string]bool{
		"aten.alias.default": true, "aten.contiguous.default": true, "aten.detach.default": true,
		"aten.expand.default": true, "aten.reshape.default": true, "aten.unsqueeze.default": true,
		"aten.view.default": true,
	}

	defaultRewriteRules = []ssaRewriteRule{
		{
			name:      fusedAddRMSNormRuleName,
			catalogOp: fusedAddRMSNormCatalogOp,
			opNames:   []string{"aten.rms_norm.default"},
			match:     matchFusedAddRMSNorm,
		},
		{
			catalogOp: gqaAttentionCatalogOp,
			opNames:   []string{"aten.scaled_dot_product_attention.default"},
			match:     matchGQAAttentionDecode,
		},
		{
			name:      fusedQKNormRopeRuleName,
			catalogOp: fusedQKNormRopeCatalogOp,
			opNames:   []string{"aten.add.Tensor"},
			match:     matchFusedQKNormRope,
		},
		{
			name:         moeTopKSoftmaxRuleName,
			catalogOp:    moeTopKSoftmaxCatalogOp,
			opNames:      []string{"aten.topk.default"},
			matchBounded: matchMoETopKSoftmax,
		},
		{
			name:      fp8BlockLinearRuleName,
			catalogOp: fp8BlockLinearCatalogOp,
			opNames:   []string{"aten.linear.default", "aten.mm.default", "aten.addmm.default"},
			match:     matchFP8BlockLinear,
		},
		{
			name:      fp8BlockIndexedMatvecRuleName,
			catalogOp: fp8BlockIndexedMatvecCatalogOp,
			opNames:   []string{"aten.bmm.default"},
			match:     matchFP8BlockIndexedMatvec,
		},
		{
			name:      fp8BlockGroupedMMRuleName,
			catalogOp: fp8BlockGroupedMMCatalogOp,
			opNames:   []string{"aten._grouped_mm.default"},
			match:     matchFP8BlockGroupedMM,
		},
	}
)

func (s *Server) servingTargetDevice(ctx context.Context, target servingWorkerTarget) string {
	if target.placement.IsTPU() {
		return "tpu"
	}
	if target.placement.IsAccelerator() {
		return "cuda"
	}
	s.mu.RLock()
	info, ok := s.executors[target.endpoint]
	s.mu.RUnlock()
	if !ok {
		return ""
	}
	dev, err := executorDevice(&info)
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Unable to derive serving session device from executor hardware", "endpoint", target.endpoint, "err", err)
		return ""
	}
	return dev
}

func executorDevice(info *executorInfo) (string, error) {
	mk, err := executorMachineKind(info)
	if err != nil {
		return "", err
	}
	return kernelplan.DeviceForMachineKind(mk)
}

func catalogOpMaxRows(device, catalogOp string) (maxRows int64, hasMaxRows, supported bool) {
	cat, err := defaultKernelCatalog()
	if err != nil {
		return 0, false, false
	}
	return catalogOpMaxRowsForCatalog(cat, device, catalogOp)
}

func catalogOpMaxRowsForCatalog(cat *planpb.KernelCatalog, device, catalogOp string) (maxRows int64, hasMaxRows, supported bool) {
	if cat == nil || strings.TrimSpace(device) == "" {
		return 0, false, false
	}
	target, unbounded := kernelplan.NormalizeDeviceType(device), false
	for _, b := range cat.GetBodies() {
		cond := b.GetCondition()
		if b.GetOp() != catalogOp || b.GetName() == "reference" ||
			(cond != nil && cond.GetRequireExternalFact() != "") ||
			!slices.ContainsFunc(b.GetDevices(), func(d string) bool { return kernelplan.NormalizeDeviceType(d) == target }) {
			continue
		}
		supported = true
		if cond == nil || cond.MaxRows == nil {
			unbounded = true
		} else if mr := int64(cond.GetMaxRows()); !hasMaxRows || mr > maxRows {
			maxRows, hasMaxRows = mr, true
		}
	}
	return maxRows, hasMaxRows && !unbounded, supported
}

func activeRewriteRulesForDevice(device string, rules []ssaRewriteRule) []ssaRewriteRule {
	return activeRewriteRulesWithLookup(device, rules, catalogOpMaxRows)
}

func activeRewriteRulesWithLookup(device string, rules []ssaRewriteRule, lookup func(device, catalogOp string) (int64, bool, bool)) []ssaRewriteRule {
	var active []ssaRewriteRule
	for _, rule := range rules {
		if rule.catalogOp != "" {
			maxRows, hasMaxRows, ok := lookup(device, rule.catalogOp)
			if !ok {
				continue
			}
			if rule.match == nil && rule.matchBounded != nil {
				mb := rule.matchBounded
				rule.match = func(g *ssaGraph, n *ssaNode) *ssaRewrite { return mb(g, n, maxRows, hasMaxRows) }
			}
		}
		active = append(active, rule)
	}
	return active
}

// rewriteDefineFunctionForDevice runs registered SSA rewrite rules gated by
// device capabilities from kernel_catalog.json and returns the rewritten
// request alongside per-rule match counts in deterministic rule order.
// DefineFunctionRequest.slot_meta is advisory and is not re-checked by
// CallFunction, so mislabeled graphs rely on kernel argument validators failing
// closed at runtime (and hoisting across pure intervening ops may shift runtime
// error ordering).
func rewriteDefineFunctionForDevice(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	active := activeRewriteRulesForDevice(device, defaultRewriteRules)
	if len(active) == 0 {
		return req, nil
	}
	return rewriteDefineFunctionWithRuleSummary(req, active)
}

func matchFusedAddRMSNorm(g *ssaGraph, norm *ssaNode) *ssaRewrite {
	inSlot, normDim, wSlot, eps, ok := parseRMSNorm(norm.op)
	if !ok {
		return nil
	}
	baseSlot, aliases := g.stripTransparent(inSlot, norm, peelAliases)
	add := g.producer(baseSlot)
	if add == nil || !g.noBarrierBetween(add, norm) || !g.definedBefore(wSlot, add) {
		return nil
	}
	xSlot, resSlot, ok := matchResidualAdd(add.op)
	if !ok {
		return nil
	}
	xShape, xDtype := g.meta(xSlot).GetShape(), g.meta(xSlot).GetDtype()
	normOut, addOut := norm.outputs[0], add.outputs[0]
	if !fusedAddRMSNormDtypes[xDtype] || len(xShape) == 0 || xShape[len(xShape)-1] != normDim ||
		slices.ContainsFunc(xShape, func(d int64) bool { return d < 0 }) ||
		!metaMatches(g.meta(resSlot), xShape, xDtype) || !metaMatches(g.meta(addOut), xShape, xDtype) ||
		!metaMatches(g.meta(normOut), xShape, xDtype) || !metaMatches(g.meta(wSlot), []int64{normDim}, xDtype) {
		return nil
	}
	rw := g.newRewrite(add, append([]*ssaNode{add, norm}, aliases...)...)
	outs := rw.emit(&pb.FunctionOp{
		Op: fusedAddRMSNormWorkerOp, UnpackOutputs: 2,
		Args:         []*pb.OpArg{opSlotArg(xSlot), opSlotArg(resSlot), opSlotArg(wSlot), {Kind: &pb.OpArg_FloatVal{FloatVal: eps}}},
		ProvenanceId: firstProvenance(norm, add),
	}, g.meta(normOut), g.meta(addOut))
	rw.replaceSlot(normOut, outs[0])
	rw.replaceSlot(addOut, outs[1])
	return rw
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

func matchMoETopKSoftmax(g *ssaGraph, topk *ssaNode, maxRows int64, hasMaxRows bool) *ssaRewrite {
	probsIn, topK, topkDim, ok := parseTopK(topk.op)
	if !ok {
		return nil
	}
	probsSlot, probAl := g.stripTransparent(probsIn, topk, peelAliases)
	softmax := g.producer(probsSlot)
	shape, probsDtype := g.meta(probsSlot).GetShape(), g.meta(probsSlot).GetDtype()
	rank := len(shape)
	rows, okRows := leadingRows(shape)
	if !g.noBarrierBetween(softmax, topk) || rank == 0 || !fusedAddRMSNormDtypes[probsDtype] ||
		!okRows || shape[rank-1] <= 0 || topK <= 0 || topK > shape[rank-1] ||
		(hasMaxRows && rows > maxRows) || !isLastDim(topkDim, rank) {
		return nil
	}
	softInRaw, halfToFloat, softDtype, ok := parseSoftmaxLastDim(softmax.op, rank, probsDtype)
	if !ok {
		return nil
	}
	softIn, softInAl := g.stripTransparent(softInRaw, topk, peelAliases)
	softInDtype := g.meta(softIn).GetDtype()
	outShape := append(slices.Clone(shape[:rank-1]), topK)
	rawWeights, ids := topk.outputs[0], topk.outputs[1]
	inDtypeOK := probsDtype == softInDtype
	if halfToFloat {
		inDtypeOK = (softInDtype == "float16" || softInDtype == "bfloat16") && probsDtype == "float32"
	} else if softDtype != "" {
		inDtypeOK = probsDtype == "float32" || probsDtype == softInDtype
	}
	if !inDtypeOK || !fusedAddRMSNormDtypes[softInDtype] || !slices.Equal(g.meta(softIn).GetShape(), shape) ||
		!metaMatches(g.meta(rawWeights), outShape, probsDtype) || !metaMatches(g.meta(ids), outShape, "int64") {
		return nil
	}
	renormalize, weightsSlot := false, rawWeights
	var divNode *ssaNode
	var renormNodes []*ssaNode
	if !g.isGraphOutput(rawWeights) {
		if dn, nodes, ok := matchWeightRenorm(g, rawWeights, topk, outShape, probsDtype); ok {
			renormalize, weightsSlot, divNode, renormNodes = true, dn.outputs[0], dn, nodes
		}
	}
	logitsSlot, weightsOutSlot, castNodes, ok := resolveMoEDtypePair(g, topk, softIn, probsDtype, weightsSlot, shape, outShape)
	if !ok {
		return nil
	}
	matched := slices.Concat([]*ssaNode{softmax, topk}, probAl, softInAl, renormNodes, castNodes)
	rw := g.newRewrite(topk, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op: moeTopKSoftmaxWorkerOp, UnpackOutputs: 2,
		Args:         []*pb.OpArg{opSlotArg(logitsSlot), {Kind: &pb.OpArg_IntVal{IntVal: topK}}, {Kind: &pb.OpArg_BoolVal{BoolVal: renormalize}}},
		ProvenanceId: firstProvenance(topk, divNode, softmax),
	}, g.meta(weightsOutSlot), g.meta(ids))
	rw.replaceSlot(weightsOutSlot, outs[0])
	rw.replaceSlot(ids, outs[1])
	return rw
}

func resolveMoEDtypePair(g *ssaGraph, topk *ssaNode, softIn uint32, probsDtype string, weightsSlot uint32, shape, outShape []int64) (uint32, uint32, []*ssaNode, bool) {
	softInDtype := g.meta(softIn).GetDtype()
	hasDirect := softInDtype == probsDtype
	lowLogits, hasLow, lowDtype := softIn, !hasDirect, softInDtype
	var upcastNodes []*ssaNode
	if hasDirect && probsDtype == "float32" {
		if src, casts := g.stripTransparent(softIn, topk, peelCasts); len(casts) == 1 {
			if sm := g.meta(src); (sm.GetDtype() == "bfloat16" || sm.GetDtype() == "float16") && slices.Equal(sm.GetShape(), shape) {
				lowLogits, hasLow, lowDtype, upcastNodes = src, true, sm.GetDtype(), casts
			}
		}
	}
	if hasLow && !g.isGraphOutput(weightsSlot) {
		if uses := g.uses(weightsSlot); len(uses) == 1 && g.noBarrierBetween(uses[0], topk) && uses[0].op.GetUnpackOutputs() == 0 {
			if src, ok := parsePureCast(uses[0].op); ok && src == weightsSlot && metaMatches(g.meta(uses[0].outputs[0]), outShape, lowDtype) {
				return lowLogits, uses[0].outputs[0], append(upcastNodes, uses[0]), true
			}
		}
	}
	if !hasDirect {
		return 0, 0, nil, false
	}
	return softIn, weightsSlot, nil, true
}

func matchWeightRenorm(g *ssaGraph, rawWeights uint32, topk *ssaNode, outShape []int64, dtype string) (*ssaNode, []*ssaNode, bool) {
	uses := g.uses(rawWeights)
	if len(uses) != 2 {
		return nil, nil, false
	}
	var sumNode, divNode *ssaNode
	for _, u := range uses {
		if !g.noBarrierBetween(u, topk) {
			return nil, nil, false
		}
		if u.op.GetOp() == "aten.sum.dim_IntList" {
			sumNode = u
		} else if u.op.GetOp() == "aten.div.Tensor" || u.op.GetOp() == "aten.div.Tensor_mode" {
			divNode = u
		} else {
			return nil, nil, false
		}
	}
	sumShape := append(slices.Clone(outShape[:len(outShape)-1]), 1)
	if sumNode == nil || divNode == nil || !matchSumLastKeepDim(sumNode.op, rawWeights, len(outShape), dtype) ||
		!metaMatches(g.meta(sumNode.outputs[0]), sumShape, dtype) {
		return nil, nil, false
	}
	aSlot, bSlot, ok := parseDivTensor(divNode.op)
	denomBase, denomAl := g.stripTransparent(bSlot, topk, peelAliases)
	if !ok || aSlot != rawWeights || denomBase != sumNode.outputs[0] || !metaMatches(g.meta(divNode.outputs[0]), outShape, dtype) {
		return nil, nil, false
	}
	for _, n := range append([]*ssaNode{sumNode}, denomAl...) {
		if g.isGraphOutput(n.outputs[0]) || len(g.uses(n.outputs[0])) != 1 {
			return nil, nil, false
		}
	}
	return divNode, append([]*ssaNode{sumNode, divNode}, denomAl...), true
}

func resolveOp(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (*ssaNode, []*ssaNode) {
	base, al := g.stripTransparent(slot, at, peelAliases)
	p := g.producer(base)
	if !g.noBarrierBetween(p, at) || !metaMatches(g.meta(base), shape, dtype) {
		return nil, nil
	}
	return p, al
}

func opSlotArg(s uint32) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_ValueSlot{ValueSlot: s}} }
func isNoneArg(a *pb.OpArg) bool   { _, ok := a.GetKind().(*pb.OpArg_NoneVal); return a == nil || ok }
func argSlot(a *pb.OpArg) (uint32, bool) {
	_, ok := a.GetKind().(*pb.OpArg_ValueSlot)
	return a.GetValueSlot(), ok
}
func argInt(a *pb.OpArg) (int64, bool) {
	_, ok := a.GetKind().(*pb.OpArg_IntVal)
	return a.GetIntVal(), ok
}
func argBool(a *pb.OpArg) (bool, bool) {
	_, ok := a.GetKind().(*pb.OpArg_BoolVal)
	return a.GetBoolVal(), ok
}
func isLastDim(dim int64, rank int) bool {
	if dim < 0 {
		dim += int64(rank)
	}
	return rank > 0 && dim == int64(rank-1)
}
func argNormDim(a *pb.OpArg, rank int) (int, bool) {
	d, ok := argInt(a)
	if d < 0 {
		d += int64(rank)
	}
	return int(d), ok && rank > 0 && d >= 0 && d < int64(rank)
}
func isLastDimArg(a *pb.OpArg, rank int) bool { d, ok := argInt(a); return ok && isLastDim(d, rank) }
func argSingleIntSeq(a *pb.OpArg) (int64, bool) {
	_, okSeq := a.GetKind().(*pb.OpArg_SequenceVal)
	items := a.GetSequenceVal().GetItems()
	if !okSeq || len(items) != 1 {
		return 0, false
	}
	return argInt(items[0])
}

func bindOp(op *pb.FunctionOp, name string, unpack uint32, params ...string) ([]*pb.OpArg, bool) {
	if op.GetOp() != name || op.GetUnpackOutputs() != unpack || len(op.GetArgs()) > len(params) {
		return nil, false
	}
	out := make([]*pb.OpArg, len(params))
	for i, a := range op.GetArgs() {
		if a == nil || a.GetKind() == nil {
			return nil, false
		}
		out[i] = a
	}
	for _, kw := range op.GetKwargs() {
		idx := slices.Index(params, kw.GetName())
		if idx < 0 || out[idx] != nil || kw.GetValue() == nil || kw.GetValue().GetKind() == nil {
			return nil, false
		}
		out[idx] = kw.GetValue()
	}
	return out, true
}

func leadingRows(shape []int64) (int64, bool) {
	rows := int64(1)
	for _, d := range shape[:max(len(shape)-1, 0)] {
		if d < 0 || (d > 0 && rows > math.MaxInt64/d) {
			return 0, false
		}
		rows *= d
	}
	return rows, len(shape) > 0
}

func canonicalDtype(name string) string {
	if name == "float" {
		return "float32"
	}
	if name == "half" {
		return "float16"
	}
	return name
}

func firstProvenance(nodes ...*ssaNode) uint32 {
	for _, n := range nodes {
		if n != nil && n.op.GetProvenanceId() != 0 {
			return n.op.GetProvenanceId()
		}
	}
	return 0
}

func metaMatches(m *pb.SlotMeta, shape []int64, dtype string) bool {
	return m != nil && m.GetDtype() == dtype && slices.Equal(m.GetShape(), shape)
}

func matchResidualAdd(op *pb.FunctionOp) (uint32, uint32, bool) {
	if op.GetOp() != "aten.add.Tensor" || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 2 {
		return 0, 0, false
	}
	for i, kw := range op.GetKwargs() {
		iv, okI := kw.GetValue().GetKind().(*pb.OpArg_IntVal)
		fv, okF := kw.GetValue().GetKind().(*pb.OpArg_FloatVal)
		if i > 0 || kw.GetName() != "alpha" || (!(okI && iv.IntVal == 1) && !(okF && fv.FloatVal == 1.0)) {
			return 0, 0, false
		}
	}
	x, okX := argSlot(op.GetArgs()[0])
	r, okR := argSlot(op.GetArgs()[1])
	return x, r, okX && okR
}

func matchBinaryOp(op *pb.FunctionOp, name string) (uint32, uint32, bool) {
	if op.GetOp() != name || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
		return 0, 0, false
	}
	a, okA := argSlot(op.GetArgs()[0])
	b, okB := argSlot(op.GetArgs()[1])
	return a, b, okA && okB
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

func parseSoftmaxLastDim(op *pb.FunctionOp, rank int, outDtype string) (src uint32, halfToFloat bool, dtype string, ok bool) {
	if args, okB := bindOp(op, "aten._softmax.default", 0, "self", "dim", "half_to_float"); okB {
		s, okS := argSlot(args[0])
		h, okH := argBool(args[2])
		return s, h, "", okS && okH && isLastDimArg(args[1], rank)
	}
	args, okB := bindOp(op, "aten.softmax.int", 0, "self", "dim", "dtype")
	if !okB || !isLastDimArg(args[1], rank) {
		return 0, false, "", false
	}
	s, okS := argSlot(args[0])
	if !isNoneArg(args[2]) {
		if _, okDt := args[2].GetKind().(*pb.OpArg_DtypeVal); !okDt || canonicalDtype(args[2].GetDtypeVal()) != outDtype {
			return 0, false, "", false
		}
		dtype = args[2].GetDtypeVal()
	}
	return s, false, dtype, okS
}

func parseTopK(op *pb.FunctionOp) (src uint32, k, dim int64, ok bool) {
	args, okB := bindOp(op, "aten.topk.default", 2, "self", "k", "dim", "largest", "sorted")
	if !okB {
		return 0, 0, 0, false
	}
	s, okS := argSlot(args[0])
	kv, okK := argInt(args[1])
	dim, okD := int64(-1), true
	if args[2] != nil {
		dim, okD = argInt(args[2])
	}
	for _, flag := range args[3:5] {
		if flag != nil {
			if b, okB := argBool(flag); !okB || !b {
				return 0, 0, 0, false
			}
		}
	}
	return s, kv, dim, okS && okK && okD
}

func matchSumLastKeepDim(op *pb.FunctionOp, wantSrc uint32, rank int, wantDtype string) bool {
	args, ok := bindOp(op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	if !ok {
		return false
	}
	s, okS := argSlot(args[0])
	rawDim, okD := argSingleIntSeq(args[1])
	kd, okKD := argBool(args[2])
	if !okS || s != wantSrc || !okD || !isLastDim(rawDim, rank) || !okKD || !kd {
		return false
	}
	if !isNoneArg(args[3]) {
		_, okDt := args[3].GetKind().(*pb.OpArg_DtypeVal)
		return okDt && canonicalDtype(args[3].GetDtypeVal()) == wantDtype
	}
	return true
}

func parseDivTensor(op *pb.FunctionOp) (uint32, uint32, bool) {
	if a, b, ok := matchBinaryOp(op, "aten.div.Tensor"); ok {
		return a, b, true
	}
	if args, ok := bindOp(op, "aten.div.Tensor_mode", 0, "self", "other", "rounding_mode"); ok && isNoneArg(args[2]) {
		a, okA := argSlot(args[0])
		b, okB := argSlot(args[1])
		return a, b, okA && okB
	}
	return 0, 0, false
}

func parseRMSNorm(op *pb.FunctionOp) (inSlot uint32, normDim int64, wSlot uint32, eps float64, ok bool) {
	args, okB := bindOp(op, "aten.rms_norm.default", 0, "input", "normalized_shape", "weight", "eps")
	if !okB {
		return 0, 0, 0, 0, false
	}
	inSlot, okIn := argSlot(args[0])
	normDim, okDim := argSingleIntSeq(args[1])
	wSlot, okW := argSlot(args[2])
	if !okIn || !okDim || normDim <= 0 || !okW {
		return 0, 0, 0, 0, false
	}
	switch e := args[3].GetKind().(type) {
	case *pb.OpArg_FloatVal:
		if !math.IsNaN(e.FloatVal) && !math.IsInf(e.FloatVal, 0) && e.FloatVal >= 0 {
			return inSlot, normDim, wSlot, e.FloatVal, true
		}
	case *pb.OpArg_IntVal:
		if e.IntVal >= 0 && e.IntVal <= 1<<53 {
			return inSlot, normDim, wSlot, float64(e.IntVal), true
		}
	}
	return 0, 0, 0, 0, false
}
