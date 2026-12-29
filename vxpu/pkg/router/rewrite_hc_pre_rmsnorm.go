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
	hcPreRMSNormRuleName  = "hc_pre_rmsnorm"
	hcPreRMSNormCatalogOp = "vxpu::hc_pre_rmsnorm"
	hcPreRMSNormWorkerOp  = "vxpu.hc_pre_rmsnorm.default"
	// hcFusedMaxMult matches HC_PRE_RMSNORM_MAX_HC and HC_POST_RESIDUAL_MAX_HC in gpu_triton.py.
	hcFusedMaxMult = 16
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      hcPreRMSNormRuleName,
		catalogOp: hcPreRMSNormCatalogOp,
		opNames:   []string{"aten.rsqrt.default", "aten.rms_norm.default"},
		pureOps:   []string{hcPreRMSNormWorkerOp},
		match:     matchHCPreRMSNorm,
	})
}

func matchHCPreRMSNorm(g *ssaGraph, node *ssaNode) *ssaRewrite {
	if node.op.GetOp() == "aten.rms_norm.default" {
		return matchHCPreFusedRMSNorm(g, node)
	}
	return matchHCPreDecomposedRMSNorm(g, node)
}

func matchHCPreDecomposedRMSNorm(g *ssaGraph, rsqrt *ssaNode) *ssaRewrite {
	rArgs, ok := bindOp(rsqrt.op, "aten.rsqrt.default", 0, "self")
	if !ok {
		return nil
	}
	varEpsSlot, ok := argSlot(rArgs[0])
	rsqrtOut := rsqrt.outputs[0]
	rsqrtMeta := g.meta(rsqrtOut)
	if !ok || !validSlotMetaMin(rsqrtMeta, 1) || rsqrtMeta.GetDtype() != "float32" || !slotPrivate(g, rsqrtOut) {
		return nil
	}
	varShape := rsqrtMeta.GetShape()
	if varShape[len(varShape)-1] != 1 {
		return nil
	}
	hFromSq, sqNode, outShape, eps, varNodes, ok := matchHCRMSNormVariance(g, varEpsSlot, rsqrt, varShape)
	if !ok {
		return nil
	}
	mul1, mul2, hFromMul, wSlot, normNodes, ok := matchHCRMSNormScale(g, rsqrt, outShape)
	if !ok {
		return nil
	}
	hSlot, hAlNodes, ok := resolveSharedHSlot(g, hFromSq, sqNode, hFromMul, mul1, rsqrt, outShape)
	if !ok {
		return nil
	}
	xSlot, preSlot, sumNode, preNodes, ok := matchHCPreFromFloat32(g, hSlot, rsqrt, outShape)
	if !ok {
		return nil
	}
	outNode, tailNodes, ok := matchHCTerminalCast(g, mul2, outShape, g.meta(xSlot).GetDtype())
	if !ok {
		return nil
	}
	matched := slices.Concat([]*ssaNode{rsqrt}, varNodes, normNodes, hAlNodes, preNodes, tailNodes)
	return buildHCPreRMSNormRewrite(g, outNode, matched, xSlot, preSlot, wSlot, eps, firstProvenance(outNode, mul2, rsqrt, sumNode))
}

func matchHCPreFusedRMSNorm(g *ssaGraph, norm *ssaNode) *ssaRewrite {
	inSlot, normDim, wRaw, eps, ok := parseRMSNorm(norm.op)
	outMeta := g.meta(norm.outputs[0])
	if !ok || wRaw == inSlot || !validSlotMetaMin(outMeta, 1) || !fusedAddRMSNormDtypes[outMeta.GetDtype()] {
		return nil
	}
	outShape, outDtype := outMeta.GetShape(), outMeta.GetDtype()
	hiddenSize := outShape[len(outShape)-1]
	if hiddenSize <= 0 || normDim != hiddenSize || !metaMatches(g.meta(inSlot), outShape, outDtype) {
		return nil
	}
	wSlot, wNodes := peelHCWidening(g, wRaw, norm)
	if !validSlotMeta(g.meta(wSlot), 1) || g.meta(wSlot).GetShape()[0] != hiddenSize || !fusedAddRMSNormDtypes[g.meta(wSlot).GetDtype()] {
		return nil
	}
	xSlot, preSlot, sumNode, preNodes, ok := matchHCPreFromReduced(g, inSlot, norm, outShape, outDtype)
	if !ok {
		return nil
	}
	return buildHCPreRMSNormRewrite(g, norm, slices.Concat([]*ssaNode{norm}, wNodes, preNodes), xSlot, preSlot, wSlot, eps, firstProvenance(norm, sumNode))
}

func buildHCPreRMSNormRewrite(g *ssaGraph, outNode *ssaNode, matched []*ssaNode, xSlot, preSlot, wSlot uint32, eps float64, prov uint32) *ssaRewrite {
	if hasInternalInput(g, matched, xSlot, preSlot, wSlot) {
		return nil
	}
	outSlot := outNode.outputs[0]
	rw := g.newRewrite(outNode, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op: hcPreRMSNormWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(xSlot), opSlotArg(preSlot), opSlotArg(wSlot),
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: prov,
	}, g.meta(outSlot))
	rw.replaceSlot(outSlot, outs[0])
	return rw
}

func hasInternalInput(g *ssaGraph, matched []*ssaNode, slots ...uint32) bool {
	for _, s := range slots {
		if prod := g.producer(s); prod != nil && slices.Contains(matched, prod) {
			return true
		}
	}
	return false
}

func matchHCRMSNormVariance(g *ssaGraph, varEpsSlot uint32, rsqrt *ssaNode, varShape []int64) (uint32, *ssaNode, []int64, float64, []*ssaNode, bool) {
	outRank := len(varShape)
	addNode, addAl, ok := resolvePrivateOp(g, varEpsSlot, rsqrt, varShape, "float32")
	if !ok {
		return 0, nil, nil, 0, nil, false
	}
	meanSlot, eps, ok := parseHCScalarOp(g, addNode, false, rsqrt, varShape)
	if !ok || eps < 0 {
		return 0, nil, nil, 0, nil, false
	}
	meanNode, meanAl, ok := resolvePrivateOp(g, meanSlot, rsqrt, varShape, "float32")
	if !ok {
		return 0, nil, nil, 0, nil, false
	}
	mArgs, ok := bindOp(meanNode.op, "aten.mean.dim", 0, "self", "dim", "keepdim", "dtype")
	if !ok {
		return 0, nil, nil, 0, nil, false
	}
	sqSlot, okSq := argSlot(mArgs[0])
	mDim, okDim := argSingleIntSeq(mArgs[1])
	kd, okKD := argBool(mArgs[2])
	if !okSq || !okDim || normDim(mDim, outRank) != outRank-1 || !okKD || !kd || !dtypeArgOK(mArgs[3], "float32") {
		return 0, nil, nil, 0, nil, false
	}
	sqBase, sqAl, ok := peelPrivateAliases(g, sqSlot, rsqrt)
	if !ok {
		return 0, nil, nil, 0, nil, false
	}
	sqNode, sqMeta := g.producer(sqBase), g.meta(sqBase)
	if !g.noBarrierBetween(sqNode, rsqrt) || !validSlotMeta(sqMeta, outRank) || sqMeta.GetDtype() != "float32" {
		return 0, nil, nil, 0, nil, false
	}
	outShape := sqMeta.GetShape()
	if outShape[outRank-1] <= 0 || !slices.Equal(outShape[:outRank-1], varShape[:outRank-1]) {
		return 0, nil, nil, 0, nil, false
	}
	hSlot, ok := parseHCSquareOp(sqNode.op)
	if !ok || !metaMatches(g.meta(hSlot), outShape, "float32") {
		return 0, nil, nil, 0, nil, false
	}
	return hSlot, sqNode, outShape, eps, slices.Concat([]*ssaNode{addNode, meanNode, sqNode}, addAl, meanAl, sqAl), true
}

func parseHCSquareOp(op *pb.FunctionOp) (uint32, bool) {
	if op.GetOp() == "aten.pow.Tensor_Scalar" {
		args, ok := bindOp(op, "aten.pow.Tensor_Scalar", 0, "self", "exponent")
		if !ok {
			return 0, false
		}
		self, okS := argSlot(args[0])
		exp, okE := argFiniteFloat(args[1])
		return self, okS && okE && exp == 2.0
	}
	a, b, ok := matchBinaryOp(op, "aten.mul.Tensor")
	return a, ok && a == b
}

func otherBinaryOperand(op *pb.FunctionOp, name string, known uint32) (uint32, bool) {
	a, b, ok := matchBinaryOp(op, name)
	if !ok || a == b {
		return 0, false
	}
	if a == known {
		return b, true
	}
	if b == known {
		return a, true
	}
	return 0, false
}

func matchHCRMSNormScale(g *ssaGraph, rsqrt *ssaNode, outShape []int64) (*ssaNode, *ssaNode, uint32, uint32, []*ssaNode, bool) {
	rsqrtOut := rsqrt.outputs[0]
	mul1 := g.uses(rsqrtOut)[0]
	if !g.noBarrierBetween(mul1, rsqrt) || !metaMatches(g.meta(mul1.outputs[0]), outShape, "float32") || !slotPrivate(g, mul1.outputs[0]) {
		return nil, nil, 0, 0, nil, false
	}
	hFromMul, ok := otherBinaryOperand(mul1.op, "aten.mul.Tensor", rsqrtOut)
	if !ok || !metaMatches(g.meta(hFromMul), outShape, "float32") {
		return nil, nil, 0, 0, nil, false
	}
	mul1Out := mul1.outputs[0]
	mul2 := g.uses(mul1Out)[0]
	if !g.noBarrierBetween(mul2, rsqrt) || !metaMatches(g.meta(mul2.outputs[0]), outShape, "float32") {
		return nil, nil, 0, 0, nil, false
	}
	wRaw, ok := otherBinaryOperand(mul2.op, "aten.mul.Tensor", mul1Out)
	hiddenSize := outShape[len(outShape)-1]
	if !ok || !validSlotMeta(g.meta(wRaw), 1) || g.meta(wRaw).GetShape()[0] != hiddenSize || !fusedAddRMSNormDtypes[g.meta(wRaw).GetDtype()] {
		return nil, nil, 0, 0, nil, false
	}
	wSlot, wNodes := peelHCWidening(g, wRaw, rsqrt)
	if !validSlotMeta(g.meta(wSlot), 1) || g.meta(wSlot).GetShape()[0] != hiddenSize || !fusedAddRMSNormDtypes[g.meta(wSlot).GetDtype()] {
		return nil, nil, 0, 0, nil, false
	}
	return mul1, mul2, hFromMul, wSlot, slices.Concat([]*ssaNode{mul1, mul2}, wNodes), true
}

func resolveSharedHSlot(g *ssaGraph, hFromSq uint32, sqNode *ssaNode, hFromMul uint32, mul1, at *ssaNode, outShape []int64) (uint32, []*ssaNode, bool) {
	peelToBranch := func(slot uint32, consumer *ssaNode) (uint32, *ssaNode, []*ssaNode) {
		cur, root := slot, consumer
		var peeled []*ssaNode
		for slotPrivate(g, cur) {
			p := g.producer(cur)
			if !g.noBarrierBetween(p, at) {
				break
			}
			src, ok := g.matchTransparentStep(p.op, cur, peelAliases)
			if !ok {
				break
			}
			cur, root, peeled = src, p, append(peeled, p)
		}
		return cur, root, peeled
	}
	h1, sqRoot, al1 := peelToBranch(hFromSq, sqNode)
	h2, mulRoot, al2 := peelToBranch(hFromMul, mul1)
	if h1 != h2 || sqRoot == mulRoot || g.isGraphOutput(h1) || g.useCount(h1) != 2 || !metaMatches(g.meta(h1), outShape, "float32") {
		return 0, nil, false
	}
	uses := g.uses(h1)
	if !slices.Contains(uses, sqRoot) || !slices.Contains(uses, mulRoot) {
		return 0, nil, false
	}
	return h1, slices.Concat(al1, al2), true
}

func matchHCPreFromFloat32(g *ssaGraph, hSlot uint32, at *ssaNode, outShape []int64) (uint32, uint32, *ssaNode, []*ssaNode, bool) {
	cur, chain, p, ok := peelPrivateFP32Chain(g, hSlot, at, outShape)
	if !ok {
		return 0, 0, nil, nil, false
	}
	if p.op.GetOp() == "aten.sum.dim_IntList" {
		xSlot, preSlot, sumNodes, okSum := matchHCPreSum(g, p, at, outShape, "float32")
		return xSlot, preSlot, p, slices.Concat(chain, sumNodes), okSum
	}
	src, okC := parsePureCast(p.op)
	if !okC || !sameValidShape(g.meta(src), g.meta(cur), false) || !slotPrivate(g, src) {
		return 0, 0, nil, nil, false
	}
	srcDt := g.meta(src).GetDtype()
	if srcDt == "float32" || !fusedAddRMSNormDtypes[srcDt] {
		return 0, 0, nil, nil, false
	}
	xSlot, preSlot, sumNode, subNodes, okSub := matchHCPreFromReduced(g, src, at, outShape, srcDt)
	return xSlot, preSlot, sumNode, slices.Concat(chain, []*ssaNode{p}, subNodes), okSub
}

func matchHCPreFromReduced(g *ssaGraph, reducedSlot uint32, at *ssaNode, outShape []int64, wantXDtype string) (uint32, uint32, *ssaNode, []*ssaNode, bool) {
	if !metaMatches(g.meta(reducedSlot), outShape, wantXDtype) || !slotPrivate(g, reducedSlot) {
		return 0, 0, nil, nil, false
	}
	cur := reducedSlot
	var chain []*ssaNode
	if wantXDtype != "float32" {
		castNode, al, ok := resolvePrivateOp(g, reducedSlot, at, outShape, wantXDtype)
		if !ok || castNode.op.GetUnpackOutputs() != 0 {
			return 0, 0, nil, nil, false
		}
		sumRaw, okC := parsePureCast(castNode.op)
		if !okC || !metaMatches(g.meta(sumRaw), outShape, "float32") || !slotPrivate(g, sumRaw) {
			return 0, 0, nil, nil, false
		}
		cur, chain = sumRaw, append(al, castNode)
	}
	_, f32Chain, sumNode, ok := peelPrivateFP32Chain(g, cur, at, outShape)
	if !ok || sumNode.op.GetOp() != "aten.sum.dim_IntList" {
		return 0, 0, nil, nil, false
	}
	xSlot, preSlot, sumNodes, okSum := matchHCPreSum(g, sumNode, at, outShape, wantXDtype)
	return xSlot, preSlot, sumNode, slices.Concat(chain, f32Chain, sumNodes), okSum
}

// peelPrivateFP32Chain walks private aliases and same-dtype float32 casts
// backward from start until reaching the first non-identity producer.
func peelPrivateFP32Chain(g *ssaGraph, start uint32, at *ssaNode, shape []int64) (uint32, []*ssaNode, *ssaNode, bool) {
	cur := start
	var chain []*ssaNode
	for {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) || p.op.GetUnpackOutputs() != 0 {
			return 0, nil, nil, false
		}
		if src, ok := g.matchTransparentStep(p.op, cur, peelAliases); ok && slotPrivate(g, src) {
			cur, chain = src, append(chain, p)
			continue
		}
		if src, ok := parsePureCast(p.op); ok && metaMatches(g.meta(src), shape, "float32") && slotPrivate(g, src) {
			cur, chain = src, append(chain, p)
			continue
		}
		return cur, chain, p, true
	}
}

func matchHCPreSum(g *ssaGraph, sumNode, at *ssaNode, outShape []int64, wantXDtype string) (uint32, uint32, []*ssaNode, bool) {
	if !g.noBarrierBetween(sumNode, at) || !metaMatches(g.meta(sumNode.outputs[0]), outShape, "float32") {
		return 0, 0, nil, false
	}
	inRank := len(outShape) + 1
	mulSlot, ok := parseHCSumReduce(sumNode.op, inRank, inRank-2)
	if !ok {
		return 0, 0, nil, false
	}
	mulBase, mulAl, ok := peelPrivateAliases(g, mulSlot, at)
	if !ok {
		return 0, 0, nil, false
	}
	mulNode, mulMeta := g.producer(mulBase), g.meta(mulBase)
	if !g.noBarrierBetween(mulNode, at) || !validSlotMeta(mulMeta, inRank) || mulMeta.GetDtype() != "float32" {
		return 0, 0, nil, false
	}
	mulShape := mulMeta.GetShape()
	hc, hiddenSize := mulShape[inRank-2], mulShape[inRank-1]
	if hc <= 0 || hc > hcFusedMaxMult || hiddenSize != outShape[len(outShape)-1] || !slices.Equal(mulShape[:inRank-2], outShape[:len(outShape)-1]) {
		return 0, 0, nil, false
	}
	a, b, ok := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
	if !ok {
		return 0, 0, nil, false
	}
	preShape := append(slices.Clone(mulShape[:inRank-2]), hc)
	preUnsqShape := append(slices.Clone(preShape), 1)
	for _, pair := range [2][2]uint32{{a, b}, {b, a}} {
		preCand, xCand := pair[0], pair[1]
		xCandMeta := g.meta(xCand)
		if !validSlotMeta(xCandMeta, inRank) || !fusedAddRMSNormDtypes[xCandMeta.GetDtype()] || !slices.Equal(xCandMeta.GetShape(), mulShape) {
			continue
		}
		preSlot, preNodes, okPre := peelHCUnsqueeze(g, preCand, at, mulShape, preUnsqShape, preShape, inRank-1)
		if !okPre {
			continue
		}
		xSlot, xNodes := peelHCWidening(g, xCand, at)
		if metaMatches(g.meta(xSlot), mulShape, wantXDtype) {
			return xSlot, preSlot, slices.Concat([]*ssaNode{sumNode, mulNode}, mulAl, preNodes, xNodes), true
		}
	}
	return 0, 0, nil, false
}

func resolvePrivateOp(g *ssaGraph, slot uint32, at *ssaNode, shape []int64, dtype string) (*ssaNode, []*ssaNode, bool) {
	base, al, ok := peelPrivateAliases(g, slot, at)
	if !ok {
		return nil, nil, false
	}
	prod := g.producer(base)
	if !g.noBarrierBetween(prod, at) || !metaMatches(g.meta(base), shape, dtype) {
		return nil, nil, false
	}
	return prod, al, true
}

// peelPrivateAliases walks pure shape-preserving aliases backward from slot
// while every visited slot (including slot and the returned base) is private.
func peelPrivateAliases(g *ssaGraph, slot uint32, at *ssaNode) (uint32, []*ssaNode, bool) {
	if !slotPrivate(g, slot) {
		return 0, nil, false
	}
	var peeled []*ssaNode
	cur := slot
	for {
		p := g.producer(cur)
		if !g.noBarrierBetween(p, at) {
			return cur, peeled, true
		}
		src, ok := g.matchTransparentStep(p.op, cur, peelAliases)
		if !ok {
			return cur, peeled, true
		}
		if !slotPrivate(g, src) {
			return 0, nil, false
		}
		cur, peeled = src, append(peeled, p)
	}
}

// peelHCWidening peels pure identity ops and lossless floating-point widening
// casts backward from slot without crossing mutation barriers.
func peelHCWidening(g *ssaGraph, slot uint32, at *ssaNode) (uint32, []*ssaNode) {
	var peeled []*ssaNode
	cur := slot
	for p := g.producer(cur); g.noBarrierBetween(p, at); p = g.producer(cur) {
		src, ok := matchHCStep(g, p.op, cur, true)
		if !ok {
			break
		}
		cur, peeled = src, append(peeled, p)
	}
	return cur, peeled
}

// peelHCUnsqueeze peels optional widening casts, an optional broadcast expand,
// a single size-1 axis insertion at wantDim, and optional input widening casts.
func peelHCUnsqueeze(g *ssaGraph, slot uint32, at *ssaNode, broadcastShape, unsqShape, srcShape []int64, wantDim int) (uint32, []*ssaNode, bool) {
	cur, preNodes := peelHCWidening(g, slot, at)
	curMeta := g.meta(cur)
	if curMeta == nil || !fusedAddRMSNormDtypes[curMeta.GetDtype()] {
		return 0, nil, false
	}
	if p := g.producer(cur); g.noBarrierBetween(p, at) && p.op.GetOp() == "aten.expand.default" && p.op.GetUnpackOutputs() == 0 && slices.Equal(curMeta.GetShape(), broadcastShape) {
		if expSrc, ok := firstSlotArg(p.op); ok && matchShapePeelStep(p.op, g.meta(expSrc), curMeta, false, peelShapeOps) && slices.Equal(g.meta(expSrc).GetShape(), unsqShape) {
			next, more := peelHCWidening(g, expSrc, at)
			preNodes = slices.Concat(preNodes, []*ssaNode{p}, more)
			cur, curMeta = next, g.meta(next)
		}
	}
	if curMeta == nil || !fusedAddRMSNormDtypes[curMeta.GetDtype()] || !slices.Equal(curMeta.GetShape(), unsqShape) {
		return 0, nil, false
	}
	uNode := g.producer(cur)
	if !g.noBarrierBetween(uNode, at) || uNode.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	inSlot, ok := parseHCUnsqueezeOp(uNode.op, len(unsqShape), wantDim)
	if !ok || !metaMatches(g.meta(inSlot), srcShape, curMeta.GetDtype()) {
		return 0, nil, false
	}
	base, postNodes := peelHCWidening(g, inSlot, at)
	if !validSlotMeta(g.meta(base), len(srcShape)) || !fusedAddRMSNormDtypes[g.meta(base).GetDtype()] || !slices.Equal(g.meta(base).GetShape(), srcShape) {
		return 0, nil, false
	}
	return base, slices.Concat(preNodes, []*ssaNode{uNode}, postNodes), true
}

func parseHCUnsqueezeOp(op *pb.FunctionOp, outRank, wantDim int) (uint32, bool) {
	switch op.GetOp() {
	case "aten.unsqueeze.default":
		args, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return 0, false
		}
		self, okS := argSlot(args[0])
		dim, okD := argNormDim(args[1], outRank)
		return self, okS && okD && dim == wantDim
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		if len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 || !isIntSeqArg(op.GetArgs()[1]) {
			return 0, false
		}
		return firstSlotArg(op)
	default:
		return 0, false
	}
}

func parseHCSumReduce(op *pb.FunctionOp, inRank, wantDim int) (uint32, bool) {
	args, ok := bindOp(op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	if !ok {
		return 0, false
	}
	self, okS := argSlot(args[0])
	d, okD := argSingleIntSeq(args[1])
	kdOK := isNoneArg(args[2])
	if !kdOK {
		kd, okKD := argBool(args[2])
		kdOK = okKD && !kd
	}
	return self, okS && okD && normDim(d, inRank) == wantDim && kdOK && dtypeArgOK(args[3], "float32")
}

// matchHCTerminalCast resolves the final output node of an FP32 subgraph whose
// fused kernel returns wantDtype. For bfloat16 and float16 it requires a
// private cast to wantDtype; for float32 it absorbs an optional private
// same-dtype cast.
func matchHCTerminalCast(g *ssaGraph, f32Node *ssaNode, wantShape []int64, wantDtype string) (*ssaNode, []*ssaNode, bool) {
	if wantDtype == "float32" {
		if slotPrivate(g, f32Node.outputs[0]) {
			u := g.uses(f32Node.outputs[0])[0]
			if g.noBarrierBetween(f32Node, u) && u.op.GetUnpackOutputs() == 0 {
				if src, ok := parsePureCast(u.op); ok && src == f32Node.outputs[0] && metaMatches(g.meta(u.outputs[0]), wantShape, "float32") {
					return u, []*ssaNode{f32Node, u}, true
				}
			}
		}
		return f32Node, []*ssaNode{f32Node}, true
	}
	cur := f32Node.outputs[0]
	if !slotPrivate(g, cur) {
		return nil, nil, false
	}
	matched := []*ssaNode{f32Node}
	for {
		u := g.uses(cur)[0]
		if !g.noBarrierBetween(f32Node, u) || u.op.GetUnpackOutputs() != 0 {
			return nil, nil, false
		}
		if src, ok := parsePureCast(u.op); ok && src == cur {
			if !metaMatches(g.meta(u.outputs[0]), wantShape, wantDtype) {
				return nil, nil, false
			}
			return u, append(matched, u), true
		}
		if src, ok := g.matchTransparentStep(u.op, u.outputs[0], peelAliases); ok && src == cur && slotPrivate(g, u.outputs[0]) {
			cur, matched = u.outputs[0], append(matched, u)
			continue
		}
		return nil, nil, false
	}
}
