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

// +ssa:rule=moe_topk_softmax,catalog=vxpu::moe_topk_softmax,pure=vxpu.moe_topk_softmax.default,anchor=TopK,bounded
type moeTopKSoftmaxMatch struct {
	// TopK is the root top-k selection node with 2 unpacked outputs.
	TopK *ssaNode `ssa:"root,op=aten.topk.default,unpack=2"`
	// Probs is the softmax probability tensor feeding TopK through optional aliases.
	Probs uint32 `ssa:"arg=TopK.0:self,peel=aliases,dtype=$P:fp"`
	// Softmax is the trailing-dimension softmax producing Probs.
	Softmax *ssaNode `ssa:"from=Probs,op=aten._softmax.default|aten.softmax.int"`
	// SoftIn is the pre-softmax logits slot after peeling aliases.
	SoftIn uint32 `ssa:"arg=Softmax.0:self,peel=aliases,dtype=$S:fp,shape=$Probs"`
	// RawWeights is the first TopK output containing unnormalized expert weights.
	RawWeights uint32 `ssa:"out=TopK.0,dtype=$P"`
	// Indices is the second TopK output containing int64 expert indices.
	Indices uint32 `ssa:"out=TopK.1,dtype=int64,shape=$RawWeights"`
	// Renorm optionally matches a sum and div renormalization of RawWeights.
	Renorm *moeWeightRenormMatch `ssa:"sub=RawWeights,optional"`
}

// +ssa:pattern,check
type moeWeightRenormMatch struct {
	// Input is the top-k raw weights slot consumed by Sum and Div.
	Input uint32 `ssa:"in,uses=2"`
	// Sum reduces Input over its trailing dimension with keepdim=true.
	Sum *ssaNode `ssa:"use=Input,op=aten.sum.dim_IntList"`
	// SumOut is the trailing-unit denominator slot.
	SumOut uint32 `ssa:"out=Sum.0,dtype=$Input"`
	// Div divides Input by SumOut through optional private aliases.
	Div *ssaNode `ssa:"use=Input,op=aten.div.Tensor|aten.div.Tensor_mode"`
	// Out is the renormalized weights slot.
	Out uint32 `ssa:"out=Div.0,dtype=$Input,shape=$Input"`
}

func (r *moeWeightRenormMatch) check(g *ssaGraph, at *ssaNode) ([]*ssaNode, bool) {
	if g.isGraphOutput(r.Input) || !slotPrivate(g, r.SumOut) {
		return nil, false
	}
	meta := g.meta(r.Input)
	sumArgs, okSum := bindOp(r.Sum.op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	if !okSum || !shapeLeadingMatch(g.meta(r.SumOut).GetShape(), meta.GetShape(), 1) {
		return nil, false
	}
	s, okS := argSlot(sumArgs[0])
	dim, okD := argSingleIntSeq(sumArgs[1])
	kd, okKD := argBool(sumArgs[2])
	if !okS || s != r.Input || !okD || !isLastDim(dim, len(meta.GetShape())) || !okKD || !kd || !dtypeArgOK(sumArgs[3], meta.GetDtype()) {
		return nil, false
	}
	divArgs, okDiv := bindOp(r.Div.op, "aten.div.Tensor", 0, "self", "other")
	if !okDiv {
		divArgs, okDiv = bindOp(r.Div.op, "aten.div.Tensor_mode", 0, "self", "other", "rounding_mode")
		okDiv = okDiv && isNoneArg(divArgs[2])
	}
	if !okDiv {
		return nil, false
	}
	a, okA := argSlot(divArgs[0])
	b, okB := argSlot(divArgs[1])
	denom, denomAl := g.stripTransparent(b, at, peelAliases)
	if !okA || !okB || a != r.Input || denom != r.SumOut ||
		slices.ContainsFunc(denomAl, func(n *ssaNode) bool { return !slotPrivate(g, n.outputs[0]) }) {
		return nil, false
	}
	return denomAl, true
}

func (m *moeTopKSoftmaxMatch) rewrite(g *ssaGraph, rw *ssaRewrite, maxRows int64, hasMaxRows bool) bool {
	probsMeta := g.meta(m.Probs)
	shape, probsDtype := probsMeta.GetShape(), probsMeta.GetDtype()
	rank := len(shape)
	rows, okRows := leadingRows(shape)
	k, okTopK := parseTopKScalars(m.TopK.op, rank)
	if !okTopK || rank == 0 || !okRows || shape[rank-1] <= 0 || k <= 0 || k > shape[rank-1] ||
		(hasMaxRows && rows > maxRows) || !shapeLeadingMatch(g.meta(m.RawWeights).GetShape(), shape, k) {
		return false
	}
	softInDtype := g.meta(m.SoftIn).GetDtype()
	if !softmaxScalarOK(m.Softmax.op, rank, probsDtype, softInDtype) {
		return false
	}
	renormalize, weightsSlot := false, m.RawWeights
	var divNode *ssaNode
	if m.Renorm != nil {
		renormalize, weightsSlot, divNode = true, m.Renorm.Out, m.Renorm.Div
	}
	logitsSlot, weightsOutSlot, castNodes, ok := m.resolveDtypePair(g, probsDtype, softInDtype, weightsSlot)
	if !ok {
		return false
	}
	rw.matched = append(rw.matched, castNodes...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            moeTopKSoftmaxWorkerOp,
		UnpackOutputs: 2,
		Args:          []*pb.OpArg{opSlotArg(logitsSlot), {Kind: &pb.OpArg_IntVal{IntVal: k}}, {Kind: &pb.OpArg_BoolVal{BoolVal: renormalize}}},
		ProvenanceId:  firstProvenance(m.TopK, divNode, m.Softmax),
	}, g.meta(weightsOutSlot), g.meta(m.Indices))
	rw.replaceSlot(weightsOutSlot, outs[0])
	rw.replaceSlot(m.Indices, outs[1])
	return true
}

func (m *moeTopKSoftmaxMatch) resolveDtypePair(g *ssaGraph, probsDtype, softInDtype string, weightsSlot uint32) (uint32, uint32, []*ssaNode, bool) {
	hasDirect := softInDtype == probsDtype
	lowLogits, hasLow, lowDtype := m.SoftIn, !hasDirect, softInDtype
	var upcasts []*ssaNode
	if hasDirect && probsDtype == "float32" {
		if src, casts := g.stripTransparent(m.SoftIn, m.TopK, peelCasts); len(casts) == 1 {
			if sm := g.meta(src); (sm.GetDtype() == "bfloat16" || sm.GetDtype() == "float16") && slices.Equal(sm.GetShape(), g.meta(m.Probs).GetShape()) {
				lowLogits, hasLow, lowDtype, upcasts = src, true, sm.GetDtype(), casts
			}
		}
	}
	if hasLow && slotPrivate(g, weightsSlot) {
		dc := g.uses(weightsSlot)[0]
		if g.noBarrierBetween(dc, m.TopK) && dc.op.GetUnpackOutputs() == 0 {
			if src, ok := parsePureCast(dc.op); ok && src == weightsSlot &&
				metaMatches(g.meta(dc.outputs[0]), g.meta(weightsSlot).GetShape(), lowDtype) {
				return lowLogits, dc.outputs[0], append(upcasts, dc), true
			}
		}
	}
	if !hasDirect {
		return 0, 0, nil, false
	}
	return m.SoftIn, weightsSlot, nil, true
}

func parseTopKScalars(op *pb.FunctionOp, rank int) (int64, bool) {
	args, ok := bindOp(op, "aten.topk.default", 2, "self", "k", "dim", "largest", "sorted")
	if !ok {
		return 0, false
	}
	k, okK := argInt(args[1])
	largest, okL := true, true
	if args[3] != nil {
		largest, okL = argBool(args[3])
	}
	sorted, okS := true, true
	if args[4] != nil {
		sorted, okS = argBool(args[4])
	}
	return k, okK && (args[2] == nil || isLastDimArg(args[2], rank)) && okL && largest && okS && sorted
}

func softmaxScalarOK(op *pb.FunctionOp, rank int, probsDtype, softInDtype string) bool {
	if args, ok := bindOp(op, "aten._softmax.default", 0, "self", "dim", "half_to_float"); ok {
		h, okH := argBool(args[2])
		if !okH || !isLastDimArg(args[1], rank) {
			return false
		}
		return (!h && probsDtype == softInDtype) || (h && (softInDtype == "float16" || softInDtype == "bfloat16") && probsDtype == "float32")
	}
	args, ok := bindOp(op, "aten.softmax.int", 0, "self", "dim", "dtype")
	if !ok || !isLastDimArg(args[1], rank) || !dtypeArgOK(args[2], probsDtype) {
		return false
	}
	return probsDtype == softInDtype || (!isNoneArg(args[2]) && probsDtype == "float32")
}

func dtypeArgOK(a *pb.OpArg, want string) bool {
	if isNoneArg(a) {
		return true
	}
	dv, ok := a.GetKind().(*pb.OpArg_DtypeVal)
	return ok && canonicalDtype(dv.DtypeVal) == want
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
