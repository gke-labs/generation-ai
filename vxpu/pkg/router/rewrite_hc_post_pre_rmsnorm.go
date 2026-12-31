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
	hcPostPreRMSNormRuleName  = "hc_post_pre_rmsnorm"
	hcPostPreRMSNormCatalogOp = "vxpu::hc_post_pre_rmsnorm"
	hcPostPreRMSNormWorkerOp  = "vxpu.hc_post_pre_rmsnorm.default"
	// hcPostPreRMSNormDefaultEps matches the default eps parameter of vxpu::hc_pre_rmsnorm.
	hcPostPreRMSNormDefaultEps = 1e-6
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name: hcPostPreRMSNormRuleName,
		// Run after hc_post_residual and hc_pre_rmsnorm (priority 0) so this
		// rule composes on top of both rules and replays in OptimizationRecipe.
		priority:  1,
		catalogOp: hcPostPreRMSNormCatalogOp,
		opNames:   []string{hcPreRMSNormWorkerOp},
		pureOps:   []string{hcPostPreRMSNormWorkerOp},
		match:     matchHCPostPreRMSNorm,
	})
}

func matchHCPostPreRMSNorm(g *ssaGraph, pre *ssaNode) *ssaRewrite {
	preArgs, ok := bindOp(pre.op, hcPreRMSNormWorkerOp, 0, "x", "pre_mix", "weight", "eps")
	if !ok {
		return nil
	}
	xRaw, okX := argSlot(preArgs[0])
	preMixSlot, okPre := argSlot(preArgs[1])
	wSlot, okW := argSlot(preArgs[2])
	eps, okEps := hcPostPreRMSNormDefaultEps, true
	if preArgs[3] != nil {
		eps, okEps = argFiniteFloat(preArgs[3])
	}
	if !okX || !okPre || !okW || !okEps || eps < 0 {
		return nil
	}

	xSlot, xAl := g.stripTransparent(xRaw, pre, peelAliases)
	post := g.producer(xSlot)
	if !g.noBarrierBetween(post, pre) {
		return nil
	}
	postArgs, ok := bindOp(post.op, hcPostResidualWorkerOp, 0, "y", "residual", "post", "comb")
	if !ok {
		return nil
	}
	ySlot, okY := argSlot(postArgs[0])
	resSlot, okRes := argSlot(postArgs[1])
	postMixSlot, okPost := argSlot(postArgs[2])
	combSlot, okComb := argSlot(postArgs[3])
	if !okY || !okRes || !okPost || !okComb ||
		!g.definedBefore(preMixSlot, post) || !g.definedBefore(wSlot, post) {
		return nil
	}

	resMeta := g.meta(resSlot)
	if !validSlotMetaMin(resMeta, 2) || !fusedAddRMSNormDtypes[resMeta.GetDtype()] {
		return nil
	}
	resShape, outDtype := resMeta.GetShape(), resMeta.GetDtype()
	rank := len(resShape)
	hc, hiddenSize := resShape[rank-2], resShape[rank-1]
	if hc <= 0 || hc > hcFusedMaxMult || hiddenSize <= 0 {
		return nil
	}
	lead := resShape[:rank-2]
	yShape := append(slices.Clone(lead), hiddenSize)
	hcShape := append(slices.Clone(lead), hc)
	combShape := append(slices.Clone(lead), hc, hc)
	wShape := []int64{hiddenSize}

	postOut, preOut := post.outputs[0], pre.outputs[0]
	if !hcFloatMetaMatches(g.meta(ySlot), yShape) ||
		!hcFloatMetaMatches(g.meta(postMixSlot), hcShape) ||
		!hcFloatMetaMatches(g.meta(combSlot), combShape) ||
		!hcFloatMetaMatches(g.meta(preMixSlot), hcShape) ||
		!hcFloatMetaMatches(g.meta(wSlot), wShape) ||
		!metaMatches(g.meta(postOut), resShape, outDtype) ||
		!metaMatches(g.meta(preOut), yShape, outDtype) {
		return nil
	}

	matched := make([]*ssaNode, 0, len(xAl)+2)
	matched = append(matched, post, pre)
	matched = append(matched, xAl...)
	rw := g.newRewrite(post, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            hcPostPreRMSNormWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(ySlot),
			opSlotArg(resSlot),
			opSlotArg(postMixSlot),
			opSlotArg(combSlot),
			opSlotArg(preMixSlot),
			opSlotArg(wSlot),
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: firstProvenance(post, pre),
	}, g.meta(postOut), g.meta(preOut))
	rw.replaceSlot(postOut, outs[0])
	rw.replaceSlot(preOut, outs[1])
	return rw
}

func hcFloatMetaMatches(m *pb.SlotMeta, shape []int64) bool {
	return m != nil && fusedAddRMSNormDtypes[m.GetDtype()] && slices.Equal(m.GetShape(), shape)
}
