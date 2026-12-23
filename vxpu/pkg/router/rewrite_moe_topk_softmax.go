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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	moeTopKSoftmaxRuleName  = "moe_topk_softmax"
	moeTopKSoftmaxCatalogOp = "vxpu::moe_topk_softmax"
	moeTopKSoftmaxWorkerOp  = "vxpu.moe_topk_softmax.default"
)

var (
	moeLowFloatDtypes = map[string]bool{"bfloat16": true, "float16": true}

	moeSoftmaxPattern = patAny(
		patOpNamed("aten._softmax.default", []string{"self", "dim", "half_to_float"},
			patAlias(patSlot("soft_in")), patInt("soft_dim"), patBool("half_to_float")),
		patOpNamed("aten.softmax.int", []string{"self", "dim", "dtype"},
			patAlias(patSlot("soft_in")), patInt("soft_dim"), patDtype("soft_dtype").orNone()),
	).as("softmax")

	moeTopKSoftmaxPattern = patOpNamed("aten.topk.default", []string{"self", "k", "dim", "largest", "sorted"},
		patAlias(moeSoftmaxPattern),
		patInt("k"), patInt("topk_dim").orOmitted(), patBoolEq(true).orOmitted(), patBoolEq(true).orOmitted(),
	).withUnpack(2).as("topk")

	moeSumLastDimPattern = patOpNamed("aten.sum.dim_IntList", []string{"self", "dim", "keepdim", "dtype"},
		patSlot("raw_weights"), patSeq(patInt("sum_dim")), patBoolEq(true), patDtype("sum_dtype").orNone(),
	).as("sum")

	moeWeightRenormPattern = patAny(
		patOp("aten.div.Tensor", patSlot("raw_weights"), patAlias(moeSumLastDimPattern)),
		patOpNamed("aten.div.Tensor_mode", []string{"self", "other", "rounding_mode"},
			patSlot("raw_weights"), patAlias(moeSumLastDimPattern), patNone()),
	).as("div")

	moeDowncastPattern = patPureCast(patSlot("weights_in")).as("downcast")
)

func init() {
	registerRewriteRule(ssaRewriteRule{
		name:         moeTopKSoftmaxRuleName,
		catalogOp:    moeTopKSoftmaxCatalogOp,
		opNames:      []string{"aten.topk.default"},
		pureOps:      []string{moeTopKSoftmaxWorkerOp},
		matchBounded: matchMoETopKSoftmax,
	})
}

func matchMoETopKSoftmax(g *ssaGraph, topk *ssaNode, maxRows int64, hasMaxRows bool) *ssaRewrite {
	env, ok := matchPattern(g, topk, &moeTopKSoftmaxPattern, func(e *patEnv) bool {
		probs, softIn := e.slot("softmax"), e.slot("soft_in")
		rawWeights, ids := topk.outputs[0], topk.outputs[1]
		topK, _ := e.intVal("k")
		if topK <= 0 || !e.bindDim("K", topK) ||
			!e.unifyDtype(g, "probs_dt", fusedAddRMSNormDtypes, probs, rawWeights) ||
			!e.unifyDtype(g, "in_dt", fusedAddRMSNormDtypes, softIn) ||
			g.meta(ids).GetDtype() != "int64" ||
			!e.unifyShapeSuffix(g, "lead", []string{"E"}, probs, softIn) ||
			!e.unifyShapeSuffix(g, "lead", []string{"K"}, rawWeights, ids) {
			return false
		}
		lead := e.shape("lead")
		rank, experts := len(lead)+1, e.dim("E")
		rows, okRows := leadingRows(lead)
		if !okRows || experts <= 0 || topK > experts || (hasMaxRows && rows > maxRows) ||
			!isLastDim(e.intOr("topk_dim", -1), rank) || !isLastDim(e.intOr("soft_dim", 0), rank) {
			return false
		}
		probsDt, inDt := e.dtype("probs_dt"), e.dtype("in_dt")
		if halfToFloat, isH2F := e.boolVal("half_to_float"); isH2F && halfToFloat {
			return moeLowFloatDtypes[inDt] && probsDt == "float32"
		}
		if softDt, hasSoftDt := e.dtypeArg("soft_dtype"); hasSoftDt {
			return softDt == probsDt && (probsDt == "float32" || probsDt == inDt)
		}
		return probsDt == inDt
	})
	if !ok {
		return nil
	}
	rawWeights, ids := topk.outputs[0], topk.outputs[1]
	renormalize, weightsSlot, divNode := matchMoEWeightRenorm(g, env, topk, rawWeights)
	logitsSlot, weightsOutSlot, ok := resolveMoEDtypePair(g, env, topk, weightsSlot)
	if !ok {
		return nil
	}
	topK, _ := env.intVal("k")
	rw := g.newRewrite(topk, env.matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op: moeTopKSoftmaxWorkerOp, UnpackOutputs: 2,
		Args:         []*pb.OpArg{opSlotArg(logitsSlot), {Kind: &pb.OpArg_IntVal{IntVal: topK}}, {Kind: &pb.OpArg_BoolVal{BoolVal: renormalize}}},
		ProvenanceId: firstProvenance(topk, divNode, env.node("softmax")),
	}, g.meta(weightsOutSlot), g.meta(ids))
	rw.replaceSlot(weightsOutSlot, outs[0])
	rw.replaceSlot(ids, outs[1])
	return rw
}

func matchMoEWeightRenorm(g *ssaGraph, env *patEnv, topk *ssaNode, rawWeights uint32) (bool, uint32, *ssaNode) {
	uses := g.uses(rawWeights)
	if g.isGraphOutput(rawWeights) || len(uses) != 2 {
		return false, rawWeights, nil
	}
	rank := len(env.shape("lead")) + 1
	for _, u := range uses {
		before := len(env.matched)
		if env.matchNode(g, u, topk, &moeWeightRenormPattern, func(e *patEnv) bool {
			sumOut := e.slot("sum")
			sumDt, hasSumDt := e.dtypeArg("sum_dtype")
			if e.slot("raw_weights") != rawWeights || !isLastDim(e.intOr("sum_dim", 0), rank) ||
				!e.bindDim("one", 1) ||
				!e.unifyDtype(g, "probs_dt", nil, sumOut, u.outputs[0]) ||
				!e.unifyShapeSuffix(g, "lead", []string{"one"}, sumOut) ||
				!e.unifyShapeSuffix(g, "lead", []string{"K"}, u.outputs[0]) ||
				(hasSumDt && sumDt != e.dtype("probs_dt")) {
				return false
			}
			for _, n := range e.matched[before:] {
				if n != u && (g.isGraphOutput(n.outputs[0]) || len(g.uses(n.outputs[0])) != 1) {
					return false
				}
			}
			return true
		}) {
			return true, u.outputs[0], u
		}
	}
	return false, rawWeights, nil
}

func resolveMoEDtypePair(g *ssaGraph, env *patEnv, topk *ssaNode, weightsSlot uint32) (uint32, uint32, bool) {
	softIn, probsDt, inDt := env.slot("soft_in"), env.dtype("probs_dt"), env.dtype("in_dt")
	matchDowncast := func(wantDtype string) (uint32, bool) {
		uses := g.uses(weightsSlot)
		if g.isGraphOutput(weightsSlot) || len(uses) != 1 {
			return 0, false
		}
		u := uses[0]
		ok := env.matchNode(g, u, topk, &moeDowncastPattern, func(e *patEnv) bool {
			return e.slot("weights_in") == weightsSlot &&
				g.meta(u.outputs[0]).GetDtype() == wantDtype &&
				e.unifyShapeSuffix(g, "lead", []string{"K"}, u.outputs[0])
		})
		return u.outputs[0], ok
	}
	if inDt != probsDt {
		out, ok := matchDowncast(inDt)
		return softIn, out, ok
	}
	if probsDt == "float32" {
		if low, casts := g.stripTransparent(softIn, topk, peelCasts); len(casts) == 1 &&
			moeLowFloatDtypes[g.meta(low).GetDtype()] &&
			env.unifyShapeSuffix(g, "lead", []string{"E"}, low) {
			if out, ok := matchDowncast(g.meta(low).GetDtype()); ok {
				env.matched = append(env.matched, casts...)
				return low, out, true
			}
		}
	}
	return softIn, weightsSlot, true
}

func leadingRows(lead []int64) (int64, bool) {
	rows := int64(1)
	for _, d := range lead {
		if d < 0 || (d > 0 && rows > math.MaxInt64/d) {
			return 0, false
		}
		rows *= d
	}
	return rows, true
}
