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
	moeTopKSoftmaxRuleName  = "moe_topk_softmax"
	moeTopKSoftmaxCatalogOp = "vxpu::moe_topk_softmax"
	moeTopKSoftmaxWorkerOp  = "vxpu.moe_topk_softmax.default"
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
