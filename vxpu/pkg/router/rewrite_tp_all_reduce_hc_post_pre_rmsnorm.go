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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	tpAllReduceHCPostPreRMSNormRuleName  = "tp_all_reduce_hc_post_pre_rmsnorm"
	tpAllReduceHCPostPreRMSNormCatalogOp = "vxpu::tp_all_reduce_hc_post_pre_rmsnorm"
	tpAllReduceHCPostPreRMSNormWorkerOp  = "vxpu.tp_all_reduce_hc_post_pre_rmsnorm.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: tpAllReduceHCPostPreRMSNormRuleName,
		// Run after hc_post_pre_rmsnorm (priority 1) so this rule composes on
		// top of hc_post_residual + hc_pre_rmsnorm and replays cleanly via
		// OptimizationRecipe. Keep the fused collective op outside pureOps.
		priority:  2,
		catalogOp: tpAllReduceHCPostPreRMSNormCatalogOp,
		opNames:   []string{hcPostPreRMSNormWorkerOp},
		match:     matchTPAllReduceHCPostPreRMSNorm,
	})
}

func matchTPAllReduceHCPostPreRMSNorm(g *ssaGraph, hc *ssaNode) *ssaRewrite {
	if len(hc.outputs) != 2 {
		return nil
	}
	hcArgs, ok := bindOp(hc.op, hcPostPreRMSNormWorkerOp, 2, "y", "residual", "post", "comb", "pre_mix", "weight", "eps")
	if !ok {
		return nil
	}
	yRaw, okY := argSlot(hcArgs[0])
	resSlot, okRes := argSlot(hcArgs[1])
	postSlot, okPost := argSlot(hcArgs[2])
	combSlot, okComb := argSlot(hcArgs[3])
	preMixSlot, okPre := argSlot(hcArgs[4])
	wSlot, okW := argSlot(hcArgs[5])
	eps, okEps := hcPostPreRMSNormDefaultEps, true
	if hcArgs[6] != nil {
		eps, okEps = argFiniteFloat(hcArgs[6])
	}
	if !okY || !okRes || !okPost || !okComb || !okPre || !okW || !okEps || eps < 0 {
		return nil
	}
	if yRaw == resSlot || yRaw == postSlot || yRaw == combSlot || yRaw == preMixSlot || yRaw == wSlot {
		return nil
	}

	resMeta := g.meta(resSlot)
	if !validSlotMetaMin(resMeta, 2) || !fusedAddRMSNormDtypes[resMeta.GetDtype()] {
		return nil
	}
	resShape, outDtype := resMeta.GetShape(), resMeta.GetDtype()
	rank := len(resShape)
	hcMult, hiddenSize := resShape[rank-2], resShape[rank-1]
	if hcMult <= 0 || hcMult > hcFusedMaxMult || hiddenSize <= 0 {
		return nil
	}
	lead := resShape[:rank-2]
	yShape := append(slices.Clone(lead), hiddenSize)
	hcShape := append(slices.Clone(lead), hcMult)
	combShape := append(slices.Clone(lead), hcMult, hcMult)
	wShape := []int64{hiddenSize}

	yMeta := g.meta(yRaw)
	if !hcFloatMetaMatches(yMeta, yShape) ||
		!hcFloatMetaMatches(g.meta(postSlot), hcShape) ||
		!hcFloatMetaMatches(g.meta(combSlot), combShape) ||
		!hcFloatMetaMatches(g.meta(preMixSlot), hcShape) ||
		!hcFloatMetaMatches(g.meta(wSlot), wShape) ||
		!metaMatches(g.meta(hc.outputs[0]), resShape, outDtype) ||
		!metaMatches(g.meta(hc.outputs[1]), yShape, outDtype) {
		return nil
	}
	yNumel, okNumel := shapeProduct(yShape)
	if !okNumel || yNumel <= 0 {
		return nil
	}

	ar, peeled, ok := matchPrecedingTPAllReduce(g, yRaw, hc, yMeta.GetDtype(), yNumel)
	if !ok {
		return nil
	}
	arArgs, ok := bindOp(ar.op, TPAllReduceSumOp, 0, "x")
	if !ok {
		return nil
	}
	arInSlot, ok := argSlot(arArgs[0])
	if !ok {
		return nil
	}
	arInMeta := g.meta(arInSlot)
	if !sameValidShape(arInMeta, g.meta(ar.outputs[0]), true) || arInMeta.GetDtype() != yMeta.GetDtype() {
		return nil
	}
	arNumel, okARNumel := shapeProduct(arInMeta.GetShape())
	if !okARNumel || arNumel != yNumel {
		return nil
	}

	matched := make([]*ssaNode, 0, len(peeled)+1)
	matched = append(matched, hc)
	matched = append(matched, peeled...)
	rw := g.newRewrite(hc, matched...)
	rw.replacedImpure = []*ssaNode{ar}

	prov := firstProvenance(hc, ar)
	yArgSlot := arInSlot
	if !slices.Equal(arInMeta.GetShape(), yShape) {
		reshaped := rw.emit(&pb.FunctionOp{
			Op:           "aten.reshape.default",
			Args:         []*pb.OpArg{opSlotArg(arInSlot), intSeqOpArg(yShape)},
			ProvenanceId: prov,
		}, proto.CloneOf(yMeta))
		yArgSlot = reshaped[0]
	}
	outs := rw.emit(&pb.FunctionOp{
		Op:            tpAllReduceHCPostPreRMSNormWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(yArgSlot),
			opSlotArg(resSlot),
			opSlotArg(postSlot),
			opSlotArg(combSlot),
			opSlotArg(preMixSlot),
			opSlotArg(wSlot),
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: prov,
	}, g.meta(hc.outputs[0]), g.meta(hc.outputs[1]))
	rw.replaceSlot(hc.outputs[0], outs[0])
	rw.replaceSlot(hc.outputs[1], outs[1])
	return rw
}

func matchPrecedingTPAllReduce(g *ssaGraph, yRaw uint32, hc *ssaNode, wantDtype string, wantNumel int64) (*ssaNode, []*ssaNode, bool) {
	var peeled []*ssaNode
	for cur := yRaw; ; {
		p := g.producer(cur)
		if p == nil || len(p.outputs) != 1 || g.isGraphOutput(cur) || g.useCount(cur) != 1 {
			return nil, nil, false
		}
		if p.op.GetOp() == TPAllReduceSumOp {
			if p.pure || p.idx >= hc.idx || p.barrierEpoch != hc.barrierEpoch-1 {
				return nil, nil, false
			}
			return p, peeled, true
		}
		if !g.noBarrierBetween(p, hc) {
			return nil, nil, false
		}
		src, ok := matchTPTransparentViewStep(g, p.op, cur, wantDtype, wantNumel)
		if !ok {
			return nil, nil, false
		}
		peeled = append(peeled, p)
		cur = src
	}
}

func matchTPTransparentViewStep(g *ssaGraph, op *pb.FunctionOp, cur uint32, wantDtype string, wantNumel int64) (uint32, bool) {
	if op.GetUnpackOutputs() != 0 {
		return 0, false
	}
	src, ok := firstSlotArg(op)
	if !ok {
		return 0, false
	}
	inMeta, outMeta := g.meta(src), g.meta(cur)
	if inMeta == nil || outMeta == nil || inMeta.GetDtype() != wantDtype || outMeta.GetDtype() != wantDtype {
		return 0, false
	}
	inNumel, okIn := shapeProduct(inMeta.GetShape())
	outNumel, okOut := shapeProduct(outMeta.GetShape())
	if !okIn || !okOut || inNumel != wantNumel || outNumel != wantNumel {
		return 0, false
	}
	if s, okAl := g.matchTransparentStep(op, cur, peelAliases); okAl && s == src {
		return src, true
	}
	switch op.GetOp() {
	case "aten.view.default", "aten.reshape.default", "aten._unsafe_view.default":
		if len(op.GetArgs()) == 2 && len(op.GetKwargs()) == 0 && isIntSeqArg(op.GetArgs()[1]) {
			return src, true
		}
	case "aten.unsqueeze.default":
		if matchShapePeelStep(op, inMeta, outMeta, false, peelShapeOps) {
			return src, true
		}
	case "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.flatten.using_ints":
		if len(op.GetKwargs()) == 0 {
			return src, true
		}
	}
	if sameValidShape(inMeta, outMeta, true) {
		if cSrc, okC := parsePureCast(op); okC && cSrc == src {
			return src, true
		}
		if op.GetOp() == "aten.contiguous.default" || op.GetOp() == "aten.clone.default" {
			if _, okB := bindOp(op, op.GetOp(), 0, "self", "memory_format"); okB {
				return src, true
			}
		}
	}
	return 0, false
}
