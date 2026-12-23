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

import pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"

const (
	fusedAddRMSNormRuleName  = "fused_add_rmsnorm"
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
)

func patResidualAdd(a, b ssaPattern) ssaPattern {
	return patOp("aten.add.Tensor", a, b).withOptionalKwarg("alpha", patNumEq(1))
}

func patRMSNorm(in, w ssaPattern) ssaPattern {
	return patOpNamed("aten.rms_norm.default", []string{"input", "normalized_shape", "weight", "eps"},
		in, patSeq(patInt("norm_dim")), w, patNum("eps"))
}

var fusedAddRMSNormPattern = patRMSNorm(
	patAlias(patResidualAdd(patSlot("x"), patSlot("res")).as("add")),
	patSlot("w"),
).as("norm")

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
	env, ok := matchPattern(g, norm, &fusedAddRMSNormPattern, func(e *patEnv) bool {
		add := e.node("add")
		x, res, w := e.slot("x"), e.slot("res"), e.slot("w")
		normDim, _ := e.intVal("norm_dim")
		eps, okEps := e.floatVal("eps")
		return okEps && eps >= 0 && normDim > 0 && g.definedBefore(w, add) &&
			e.bindDim("D", normDim) &&
			e.unifyDtype(g, "dt", fusedAddRMSNormDtypes, x, res, w, add.outputs[0], norm.outputs[0]) &&
			e.unifyShapeSuffix(g, "lead", []string{"D"}, x, res, add.outputs[0], norm.outputs[0]) &&
			e.unifyShape(g, []string{"D"}, w)
	})
	if !ok {
		return nil
	}
	add := env.node("add")
	eps, _ := env.floatVal("eps")
	normOut, addOut := norm.outputs[0], add.outputs[0]
	rw := g.newRewrite(add, env.matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op: fusedAddRMSNormWorkerOp, UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(env.slot("x")), opSlotArg(env.slot("res")), opSlotArg(env.slot("w")),
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: firstProvenance(norm, add),
	}, g.meta(normOut), g.meta(addOut))
	rw.replaceSlot(normOut, outs[0])
	rw.replaceSlot(addOut, outs[1])
	return rw
}
