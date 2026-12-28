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
	hcSinkhornRuleName  = "hc_sinkhorn"
	hcSinkhornCatalogOp = "vxpu::hc_sinkhorn"
	hcSinkhornWorkerOp  = "vxpu.hc_sinkhorn.default"
	hcSinkhornMaxMult   = 64
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      hcSinkhornRuleName,
		catalogOp: hcSinkhornCatalogOp,
		opNames:   []string{"aten._softmax.default", "aten.softmax.int"},
		pureOps:   []string{hcSinkhornWorkerOp},
		match:     matchHCSinkhorn,
	})
}

type hcAffineMatch struct {
	// mixesSlot is the resolved mixes input slot with shape [...lead, (2+hc)*hc].
	mixesSlot uint32
	// scaleSlot is the resolved hc_scale input slot with shape [3].
	scaleSlot uint32
	// baseSlot is the resolved hc_base input slot with shape [(2+hc)*hc].
	baseSlot uint32
	// matched holds all pure SSA nodes matched for this affine branch.
	matched []*ssaNode
}

func matchHCSinkhorn(g *ssaGraph, sm *ssaNode) *ssaRewrite {
	combShape, hc, combAff, headNodes, ok := matchHCCombHead(g, sm)
	if !ok {
		return nil
	}
	combNode, iters, eps, chainNodes, ok := matchSinkhornChain(g, sm, combShape)
	if !ok {
		return nil
	}
	lead := combShape[:len(combShape)-2]
	hcShape, mixShape := append(slices.Clone(lead), hc), append(slices.Clone(lead), (2+hc)*hc)
	preNode, preMatched, ok := findHCBranch(g, combAff, sm, mixShape, hcShape, 0, hc, 0, eps, false)
	if !ok {
		return nil
	}
	postNode, postMatched, ok := findHCBranch(g, combAff, sm, mixShape, hcShape, hc, 2*hc, 1, eps, true)
	if !ok {
		return nil
	}
	anchor := pickHCSinkhornAnchor(g, sm, combAff, preNode, postNode, combNode)
	if anchor == nil {
		return nil
	}

	preOut, postOut, combOut := preNode.outputs[0], postNode.outputs[0], combNode.outputs[0]
	rw := g.newRewrite(anchor, slices.Concat(headNodes, combAff.matched, chainNodes, preMatched, postMatched)...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            hcSinkhornWorkerOp,
		UnpackOutputs: 3,
		Args: []*pb.OpArg{
			opSlotArg(combAff.mixesSlot), opSlotArg(combAff.scaleSlot), opSlotArg(combAff.baseSlot),
			intOpArg(hc), intOpArg(iters), {Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: firstProvenance(combNode, sm, preNode, postNode),
	}, g.meta(preOut), g.meta(postOut), g.meta(combOut))
	rw.replaceSlot(preOut, outs[0])
	rw.replaceSlot(postOut, outs[1])
	rw.replaceSlot(combOut, outs[2])
	return rw
}

func matchHCCombHead(g *ssaGraph, sm *ssaNode) ([]int64, int64, hcAffineMatch, []*ssaNode, bool) {
	combMeta := g.meta(sm.outputs[0])
	combShape := combMeta.GetShape()
	combRank := len(combShape)
	if !validSlotMetaMin(combMeta, 2) || combMeta.GetDtype() != "float32" {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	hc := combShape[combRank-1]
	// Triton hc_split_sinkhorn holds [hc, hc] in registers and requires a small power-of-two hc.
	if combShape[combRank-2] != hc || hc <= 0 || hc > hcSinkhornMaxMult || (hc&(hc-1)) != 0 {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	smInSlot, ok := opSlot(sm.op, 0, "self")
	if !ok {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	smIn, smInAl := g.stripTransparent(smInSlot, sm, peelAliases)
	if !metaMatches(g.meta(smIn), combShape, "float32") || !softmaxScalarOK(sm.op, combRank, "float32", "float32") {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	lead, mixWidth := combShape[:combRank-2], (2+hc)*hc
	combFlatShape, mixShape := append(slices.Clone(lead), hc*hc), append(slices.Clone(lead), mixWidth)
	reshapeNode := g.producer(smIn)
	if !g.noBarrierBetween(reshapeNode, sm) || reshapeNode.op.GetUnpackOutputs() != 0 {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	affCombSlot, ok := matchReshapeStep(g, reshapeNode, smIn)
	if !ok || !metaMatches(g.meta(affCombSlot), combFlatShape, "float32") {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	combAff, ok := parseHCAffine(g, affCombSlot, sm, mixShape, combFlatShape, 2*hc, mixWidth, 2)
	if !ok {
		return nil, 0, hcAffineMatch{}, nil, false
	}
	return combShape, hc, combAff, slices.Concat([]*ssaNode{sm, reshapeNode}, smInAl), true
}

func matchSinkhornChain(g *ssaGraph, sm *ssaNode, combShape []int64) (*ssaNode, int64, float64, []*ssaNode, bool) {
	smOut, combRank := sm.outputs[0], len(combShape)
	if !slotPrivate(g, smOut) {
		return nil, 0, 0, nil, false
	}
	addEps0 := g.uses(smOut)[0]
	addIn, eps, ok := parseHCScalarOp(g, addEps0, false, sm, combShape)
	if !ok || addIn != smOut || eps < 0 {
		return nil, 0, 0, nil, false
	}
	combNode, step0, ok := matchSinkhornNormStep(g, addEps0.outputs[0], sm, combShape, combRank-2, eps)
	if !ok {
		return nil, 0, 0, nil, false
	}
	matched, iters := append([]*ssaNode{addEps0}, step0...), int64(1)
	for {
		mid, rowNodes, okRow := matchSinkhornNormStep(g, combNode.outputs[0], sm, combShape, combRank-1, eps)
		if !okRow {
			break
		}
		next, colNodes, okCol := matchSinkhornNormStep(g, mid.outputs[0], sm, combShape, combRank-2, eps)
		if !okCol {
			return nil, 0, 0, nil, false
		}
		combNode, iters = next, iters+1
		matched = slices.Concat(matched, rowNodes, colNodes)
	}
	if feedsSinkhornLikeStep(g, combNode.outputs[0], sm, combShape) {
		return nil, 0, 0, nil, false
	}
	return combNode, iters, eps, matched, true
}

func parseHCAffine(g *ssaGraph, slot uint32, at *ssaNode, mixShape, outShape []int64, start, end int64, scaleIdx int) (hcAffineMatch, bool) {
	addNode, addAl := resolveOp(g, slot, at, outShape, "float32")
	if addNode == nil {
		return hcAffineMatch{}, false
	}
	aSlot, bSlot, ok := matchResidualAdd(addNode.op)
	if !ok {
		return hcAffineMatch{}, false
	}
	mixWidth := mixShape[len(mixShape)-1]
	for _, addPair := range [2][2]uint32{{aSlot, bSlot}, {bSlot, aSlot}} {
		mulNode, mulAl := resolveOp(g, addPair[0], at, outShape, "float32")
		if mulNode == nil || !metaMatches(g.meta(addPair[1]), []int64{end - start}, "float32") {
			continue
		}
		m0, m1, okMul := matchBinaryOp(mulNode.op, "aten.mul.Tensor")
		baseSlot, baseNodes, okBase := peelHCSource(g, addPair[1], at, []int64{mixWidth}, func(op *pb.FunctionOp) (uint32, bool) {
			return parseSliceLastDim(op, 1, mixWidth, start, end)
		})
		if !okMul || !okBase {
			continue
		}
		for _, mulPair := range [2][2]uint32{{m0, m1}, {m1, m0}} {
			if !metaMatches(g.meta(mulPair[0]), outShape, "float32") || !metaMatches(g.meta(mulPair[1]), nil, "float32") {
				continue
			}
			mixesSlot, mixNodes, okMix := peelHCSource(g, mulPair[0], at, mixShape, func(op *pb.FunctionOp) (uint32, bool) {
				return parseSliceLastDim(op, len(mixShape), mixWidth, start, end)
			})
			scaleSlot, scNodes, okSc := peelHCSource(g, mulPair[1], at, []int64{3}, func(op *pb.FunctionOp) (uint32, bool) {
				return parseHCScaleSelect(op, scaleIdx)
			})
			if okMix && okSc {
				return hcAffineMatch{
					mixesSlot: mixesSlot, scaleSlot: scaleSlot, baseSlot: baseSlot,
					matched: slices.Concat([]*ssaNode{addNode, mulNode}, addAl, mulAl, baseNodes, mixNodes, scNodes),
				}, true
			}
		}
	}
	return hcAffineMatch{}, false
}

func peelHCSource(g *ssaGraph, slot uint32, at *ssaNode, srcShape []int64, parse func(*pb.FunctionOp) (uint32, bool)) (uint32, []*ssaNode, bool) {
	strip := func(cur uint32) (uint32, []*ssaNode) {
		var peeled []*ssaNode
		for p := g.producer(cur); g.noBarrierBetween(p, at); p = g.producer(cur) {
			src, ok := matchHCStep(g, p.op, cur, true)
			if !ok {
				break
			}
			cur, peeled = src, append(peeled, p)
		}
		return cur, peeled
	}
	raw, prePeel := strip(slot)
	prod := g.producer(raw)
	if !g.noBarrierBetween(prod, at) || prod.op.GetUnpackOutputs() != 0 {
		return 0, nil, false
	}
	inSlot, ok := parse(prod.op)
	if !ok || !fusedAddRMSNormDtypes[g.meta(inSlot).GetDtype()] || !slices.Equal(g.meta(inSlot).GetShape(), srcShape) {
		return 0, nil, false
	}
	base, postPeel := strip(inSlot)
	if !fusedAddRMSNormDtypes[g.meta(base).GetDtype()] || !slices.Equal(g.meta(base).GetShape(), srcShape) {
		return 0, nil, false
	}
	return base, slices.Concat(prePeel, []*ssaNode{prod}, postPeel), true
}

func matchHCStep(g *ssaGraph, op *pb.FunctionOp, cur uint32, widen bool) (uint32, bool) {
	if !widen {
		return g.matchTransparentStep(op, cur, peelAliases)
	}
	if src, ok := g.matchTransparentStep(op, cur, peelIdentity); ok {
		return src, true
	}
	if op.GetUnpackOutputs() != 0 {
		return 0, false
	}
	src, ok := parsePureCast(op)
	if !ok || !sameValidShape(g.meta(src), g.meta(cur), false) {
		return 0, false
	}
	srcDt, curDt := g.meta(src).GetDtype(), g.meta(cur).GetDtype()
	// Only peel lossless widening (fp16/bf16 -> fp32) or same-dtype casts so
	// narrowing round-trips like fp32 -> bf16 -> fp32 keep their quantization.
	return src, fusedAddRMSNormDtypes[srcDt] && (srcDt == curDt || curDt == "float32")
}

func parseHCScaleSelect(op *pb.FunctionOp, wantIdx int) (uint32, bool) {
	args, ok := bindOp(op, "aten.select.int", 0, "self", "dim", "index")
	if !ok {
		return 0, false
	}
	self, okS := argSlot(args[0])
	dim, okD := argNormDim(args[1], 1)
	idx, okI := argNormDim(args[2], 3)
	return self, okS && okD && dim == 0 && okI && idx == wantIdx
}

func parseHCSumDim(op *pb.FunctionOp, wantSlot uint32, rank int) (int, bool) {
	args, ok := bindOp(op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	if !ok {
		return 0, false
	}
	s, okS := argSlot(args[0])
	d, okD := argSingleIntSeq(args[1])
	kd, okKD := argBool(args[2])
	return normDim(d, rank), okS && s == wantSlot && okD && okKD && kd && dtypeArgOK(args[3], "float32")
}

func parseHCDiv(op *pb.FunctionOp) (uint32, uint32, bool) {
	args, ok := bindOp(op, "aten.div.Tensor", 0, "self", "other")
	if !ok {
		args, ok = bindOp(op, "aten.div.Tensor_mode", 0, "self", "other", "rounding_mode")
		ok = ok && isNoneArg(args[2])
	}
	if !ok {
		return 0, 0, false
	}
	num, okN := argSlot(args[0])
	den, okD := argSlot(args[1])
	return num, den, okN && okD
}

func matchSinkhornNormStep(g *ssaGraph, inSlot uint32, at *ssaNode, shape []int64, dim int, wantEps float64) (*ssaNode, []*ssaNode, bool) {
	if g.isGraphOutput(inSlot) || g.useCount(inSlot) != 2 {
		return nil, nil, false
	}
	uses := g.uses(inSlot)
	sumNode, divNode := uses[0], uses[1]
	if sumNode.op.GetOp() != "aten.sum.dim_IntList" {
		sumNode, divNode = divNode, sumNode
	}
	if !g.noBarrierBetween(sumNode, at) || !g.noBarrierBetween(divNode, at) {
		return nil, nil, false
	}
	sumShape := slices.Clone(shape)
	sumShape[dim] = 1
	sumOut := sumNode.outputs[0]
	gotDim, okSum := parseHCSumDim(sumNode.op, inSlot, len(shape))
	if !okSum || gotDim != dim || !metaMatches(g.meta(sumOut), sumShape, "float32") || !slotPrivate(g, sumOut) {
		return nil, nil, false
	}
	addNode := g.uses(sumOut)[0]
	addIn, eps, okEps := parseHCScalarOp(g, addNode, false, at, sumShape)
	denOut := addNode.outputs[0]
	num, den, okDiv := parseHCDiv(divNode.op)
	if !okEps || addIn != sumOut || eps != wantEps || !slotPrivate(g, denOut) || !okDiv || num != inSlot || den != denOut || !metaMatches(g.meta(divNode.outputs[0]), shape, "float32") {
		return nil, nil, false
	}
	return divNode, []*ssaNode{sumNode, addNode, divNode}, true
}

func feedsSinkhornLikeStep(g *ssaGraph, slot uint32, at *ssaNode, shape []int64) bool {
	var hasSum, hasDiv bool
	for _, u := range g.uses(slot) {
		if !g.noBarrierBetween(u, at) {
			continue
		}
		if d, ok := parseHCSumDim(u.op, slot, len(shape)); ok && (d == len(shape)-1 || d == len(shape)-2) {
			hasSum = true
		} else if num, _, ok := parseHCDiv(u.op); ok && num == slot {
			hasDiv = true
		}
	}
	return hasSum && hasDiv
}

func findHCBranch(g *ssaGraph, combAff hcAffineMatch, at *ssaNode, mixShape, hcShape []int64, start, end int64, scaleIdx int, wantEps float64, isPost bool) (*ssaNode, []*ssaNode, bool) {
	tailOps, wantVal := []string{"aten.add.Scalar", "aten.add.Tensor"}, wantEps
	if isPost {
		tailOps, wantVal = []string{"aten.mul.Scalar", "aten.mul.Tensor"}, 2.0
	}
	for _, sel := range forwardHCUses(g, combAff.scaleSlot, at, true, "aten.select.int") {
		if _, ok := parseHCScaleSelect(sel.op, scaleIdx); !ok {
			continue
		}
		for _, mul := range forwardHCUses(g, sel.outputs[0], at, true, "aten.mul.Tensor") {
			for _, add := range forwardHCUses(g, mul.outputs[0], at, false, "aten.add.Tensor") {
				aff, ok := parseHCAffine(g, add.outputs[0], at, mixShape, hcShape, start, end, scaleIdx)
				if !ok || aff.mixesSlot != combAff.mixesSlot || aff.scaleSlot != combAff.scaleSlot || aff.baseSlot != combAff.baseSlot {
					continue
				}
				for _, sig := range forwardHCUses(g, add.outputs[0], at, false, "aten.sigmoid.default") {
					if _, okS := bindOp(sig.op, "aten.sigmoid.default", 0, "self"); !okS || !metaMatches(g.meta(sig.outputs[0]), hcShape, "float32") {
						continue
					}
					for _, out := range forwardHCUses(g, sig.outputs[0], at, false, tailOps...) {
						if inS, v, okV := parseHCScalarOp(g, out, isPost, at, hcShape); okV && v == wantVal {
							base, al := g.stripTransparent(inS, out, peelAliases)
							if base == sig.outputs[0] {
								return out, slices.Concat(aff.matched, []*ssaNode{sig, out}, al), true
							}
						}
					}
				}
			}
		}
	}
	return nil, nil, false
}

func forwardHCUses(g *ssaGraph, start uint32, at *ssaNode, widen bool, opNames ...string) []*ssaNode {
	queue, seen := []uint32{start}, map[uint32]bool{start: true}
	var out []*ssaNode
	for i := 0; i < len(queue); i++ {
		cur := queue[i]
		for _, u := range g.uses(cur) {
			if !g.noBarrierBetween(u, at) {
				continue
			}
			if slices.Contains(opNames, u.op.GetOp()) {
				out = append(out, u)
			}
			if len(u.outputs) == 1 && !seen[u.outputs[0]] {
				if src, ok := matchHCStep(g, u.op, u.outputs[0], widen); ok && src == cur {
					seen[u.outputs[0]] = true
					queue = append(queue, u.outputs[0])
				}
			}
		}
	}
	return out
}

func parseHCScalarOp(g *ssaGraph, node *ssaNode, isMul bool, at *ssaNode, wantShape []int64) (uint32, float64, bool) {
	if !g.noBarrierBetween(node, at) {
		return 0, 0, false
	}
	opName := node.op.GetOp()
	scalarOp, tensorOp, params := "aten.add.Scalar", "aten.add.Tensor", []string{"self", "other", "alpha"}
	if isMul {
		scalarOp, tensorOp, params = "aten.mul.Scalar", "aten.mul.Tensor", []string{"self", "other"}
	}
	if opName != scalarOp && opName != tensorOp {
		return 0, 0, false
	}
	args, ok := bindOp(node.op, opName, 0, params...)
	if !ok || !metaMatches(g.meta(node.outputs[0]), wantShape, "float32") {
		return 0, 0, false
	}
	if len(args) == 3 && !isNoneArg(args[2]) {
		alpha, okA := argFiniteFloat(args[2])
		if !okA || alpha != 1.0 {
			return 0, 0, false
		}
	}
	if s, okS := argSlot(args[0]); okS {
		if v, okV := argFiniteFloat(args[1]); okV {
			return s, v, true
		}
	}
	if opName == tensorOp {
		if s, okS := argSlot(args[1]); okS {
			if v, okV := argFiniteFloat(args[0]); okV {
				return s, v, true
			}
		}
	}
	return 0, 0, false
}

func argFiniteFloat(a *pb.OpArg) (float64, bool) {
	switch v := a.GetKind().(type) {
	case *pb.OpArg_FloatVal:
		return v.FloatVal, !math.IsNaN(v.FloatVal) && !math.IsInf(v.FloatVal, 0)
	case *pb.OpArg_IntVal:
		if v.IntVal >= -(1<<53) && v.IntVal <= 1<<53 {
			return float64(v.IntVal), true
		}
	}
	return 0, false
}

func pickHCSinkhornAnchor(g *ssaGraph, sm *ssaNode, aff hcAffineMatch, pre, post, comb *ssaNode) *ssaNode {
	minAnchor, maxAnchor := 0, max(pre.idx, max(post.idx, comb.idx))
	for _, in := range []uint32{aff.mixesSlot, aff.scaleSlot, aff.baseSlot} {
		if p := g.producer(in); p != nil {
			minAnchor = max(minAnchor, p.idx+1)
		}
	}
	for _, out := range []uint32{pre.outputs[0], post.outputs[0], comb.outputs[0]} {
		for _, u := range g.uses(out) {
			maxAnchor = min(maxAnchor, u.idx)
		}
	}
	idx := max(min(pre.idx, min(post.idx, comb.idx)), minAnchor)
	if idx > maxAnchor || !g.noBarrierBetween(&g.nodes[idx], sm) {
		return nil
	}
	return &g.nodes[idx]
}
