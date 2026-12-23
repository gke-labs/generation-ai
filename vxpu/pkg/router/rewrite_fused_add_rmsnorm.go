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
	fusedAddRMSNormRuleName  = "fused_add_rmsnorm"
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:      fusedAddRMSNormRuleName,
		catalogOp: fusedAddRMSNormCatalogOp,
		opNames:   []string{"aten.rms_norm.default"},
		pureOps:   []string{fusedAddRMSNormWorkerOp},
		match:     matchFusedAddRMSNorm,
	})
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
