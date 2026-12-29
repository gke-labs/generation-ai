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

const tpAllReduceCoalesceRuleName = "tp_all_reduce_coalesce"

func hasTPAllReduceSum(ops []*pb.FunctionOp, depth int) bool {
	return depth <= maxSubgraphDepth && slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool {
		wl := op.GetWhileLoop()
		return op.GetOp() == TPAllReduceSumOp || (wl != nil && (hasTPAllReduceSum(wl.GetCond().GetOps(), depth+1) || hasTPAllReduceSum(wl.GetBody().GetOps(), depth+1)))
	})
}

// coalesceTPAllReduceSums fuses pairs of vxpu.tp_all_reduce_sum.default
// collectives feeding an aten.add.Tensor with unit alpha into one collective
// after the add. It commutes pure shape, same-dtype or widening floating-point
// cast, and dim-sum ops ahead of the collective across top-level graphs and
// nested WhileLoop subgraphs without mutating req.
func coalesceTPAllReduceSums(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	return coalesceTPAllReduceSumsAtDepth(req, 0)
}

func coalesceTPAllReduceSumsAtDepth(req *pb.DefineFunctionRequest, depth int) (*pb.DefineFunctionRequest, int) {
	if req == nil || !hasTPAllReduceSum(req.GetOps(), depth) {
		return req, 0
	}
	cur, total := req, 0
	if len(cur.GetSlotMeta()) > 0 {
		for range maxRewritePasses {
			next, n := coalesceTPAllReduceSumsOnce(cur)
			if n == 0 {
				break
			}
			cur, total = next, total+n
		}
	} else if !hasWhileLoop(cur.GetOps()) || !validWithoutSlotMeta(cur) {
		return req, 0
	}
	if hasWhileLoop(cur.GetOps()) && depth < maxSubgraphDepth {
		var subCount int
		cur, subCount = coalesceTPAllReduceWhileLoops(cur, cur != req, depth)
		total += subCount
	}
	if total == 0 {
		return req, 0
	}
	return cur, total
}

func coalesceTPAllReduceWhileLoops(req *pb.DefineFunctionRequest, owned bool, depth int) (*pb.DefineFunctionRequest, int) {
	cur, total := req, 0
	rewriteSub := func(sub *pb.FunctionSubgraph, expectedIn int64, wantOuts int) (*pb.FunctionSubgraph, int) {
		if int64(sub.GetNumInputs()) != expectedIn || len(sub.GetOutputSlots()) != wantOuts {
			return sub, 0
		}
		rewritten, n := coalesceTPAllReduceSumsAtDepth(&pb.DefineFunctionRequest{
			NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(),
			OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: cur.GetProvenance(),
		}, depth+1)
		if n == 0 {
			return sub, 0
		}
		return &pb.FunctionSubgraph{
			NumInputs: sub.GetNumInputs(), Ops: rewritten.GetOps(),
			OutputSlots: rewritten.GetOutputSlots(), SlotMeta: rewritten.GetSlotMeta(),
		}, n
	}
	for i, op := range cur.GetOps() {
		wl := op.GetWhileLoop()
		if wl == nil {
			continue
		}
		expectedIn := int64(len(wl.GetCarriedSlots())) + int64(len(wl.GetInvariantSlots()))
		cond, nCond := rewriteSub(wl.GetCond(), expectedIn, 1)
		body, nBody := rewriteSub(wl.GetBody(), expectedIn, len(wl.GetCarriedSlots()))
		if nCond+nBody == 0 {
			continue
		}
		if !owned {
			cur, owned = proto.CloneOf(cur), true
		}
		cur.Ops[i].WhileLoop.Cond, cur.Ops[i].WhileLoop.Body = cond, body
		total += nCond + nBody
	}
	return cur, total
}

func coalesceTPAllReduceSumsOnce(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	g, ok := newSSAGraph(req)
	if !ok {
		return req, 0
	}
	removeAR, insertARAfter := make(map[int]uint32), make(map[int]uint32)
	for i := range g.nodes {
		addNode := &g.nodes[i]
		lhs, rhs, ok := matchResidualAdd(addNode.op)
		if !ok || lhs == rhs ||
			!sameValidShape(g.meta(lhs), g.meta(rhs), true) ||
			!sameValidShape(g.meta(lhs), g.meta(addNode.outputs[0]), true) {
			continue
		}
		ar1, x1, ok1 := traceTPAllReduceBranch(g, lhs)
		ar2, x2, ok2 := traceTPAllReduceBranch(g, rhs)
		if !ok1 || !ok2 || ar1.idx == ar2.idx {
			continue
		}
		lo, hi := min(ar1.idx, ar2.idx), max(ar1.idx, ar2.idx)
		if slices.ContainsFunc(g.nodes[lo+1:addNode.idx], func(n ssaNode) bool { return n.idx != hi && !n.pure }) {
			continue
		}
		removeAR[ar1.idx], removeAR[ar2.idx] = x1, x2
		insertARAfter[addNode.idx] = firstProvenance(addNode, ar1, ar2)
	}
	if len(insertARAfter) == 0 {
		return req, 0
	}
	return rebuildCoalescedTPAllReduceGraph(g, req, removeAR, insertARAfter)
}

func rebuildCoalescedTPAllReduceGraph(g *ssaGraph, req *pb.DefineFunctionRequest, removeAR, insertARAfter map[int]uint32) (*pb.DefineFunctionRequest, int) {
	matched := len(insertARAfter)
	outReq := proto.CloneOf(req)
	outReq.Ops = make([]*pb.FunctionOp, 0, len(g.nodes)-matched)
	outReq.SlotMeta = make([]*pb.SlotMeta, 0, len(g.slots)-matched)
	slotMap := make([]uint32, len(g.slots))
	for i := range int(g.numInputs) {
		slotMap[i] = uint32(i)
		outReq.SlotMeta = append(outReq.SlotMeta, proto.CloneOf(g.slots[i].meta))
	}
	for i := range g.nodes {
		n := &g.nodes[i]
		if inSlot, drop := removeAR[i]; drop {
			slotMap[n.outputs[0]] = slotMap[inSlot]
			continue
		}
		cloned := proto.CloneOf(n.op)
		visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
		start := uint32(len(outReq.SlotMeta))
		outReq.Ops = append(outReq.Ops, cloned)
		for j, s := range n.outputs {
			slotMap[s] = start + uint32(j)
			outReq.SlotMeta = append(outReq.SlotMeta, proto.CloneOf(g.slots[s].meta))
		}
		if prov, addAR := insertARAfter[i]; addAR {
			slotMap[n.outputs[0]] = uint32(len(outReq.SlotMeta))
			outReq.Ops = append(outReq.Ops, &pb.FunctionOp{
				Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(start)}, ProvenanceId: prov,
			})
			outReq.SlotMeta = append(outReq.SlotMeta, proto.CloneOf(g.slots[n.outputs[0]].meta))
		}
	}
	for i, s := range outReq.OutputSlots {
		outReq.OutputSlots[i] = slotMap[s]
	}
	if _, ok := newSSAGraph(outReq); !ok {
		return req, 0
	}
	return outReq, matched
}

func traceTPAllReduceBranch(g *ssaGraph, slot uint32) (*ssaNode, uint32, bool) {
	for cur := slot; ; {
		if !slotPrivate(g, cur) {
			return nil, 0, false
		}
		p := g.producer(cur)
		if p == nil || len(p.outputs) != 1 {
			return nil, 0, false
		}
		if p.op.GetOp() == TPAllReduceSumOp {
			if p.op.GetUnpackOutputs() != 0 || len(p.op.GetArgs()) != 1 || len(p.op.GetKwargs()) != 0 {
				return nil, 0, false
			}
			inSlot, ok := argSlot(p.op.GetArgs()[0])
			return p, inSlot, ok && sameValidShape(g.meta(inSlot), g.meta(p.outputs[0]), true)
		}
		next, ok := commuteWithAllReduceSum(g, p)
		if !ok {
			return nil, 0, false
		}
		cur = next
	}
}

func isSameOrWideningFPDtype(from, to string) bool {
	return from == to || (to == "float32" && (from == "bfloat16" || from == "float16"))
}

func commuteWithAllReduceSum(g *ssaGraph, n *ssaNode) (uint32, bool) {
	if !n.pure || n.op.GetUnpackOutputs() != 0 || len(n.outputs) != 1 || len(n.inputs) != 1 {
		return 0, false
	}
	src, ok := firstSlotArg(n.op)
	if !ok || src != n.inputs[0] {
		return 0, false
	}
	slotRefs := 0
	visitOpValueSlots(n.op, func(*uint32) bool { slotRefs++; return true })
	inMeta, outMeta := g.meta(src), g.meta(n.outputs[0])
	if slotRefs != 1 || !validSlotMetaMin(inMeta, 0) || !validSlotMetaMin(outMeta, 0) {
		return 0, false
	}
	switch opName := n.op.GetOp(); opName {
	case "aten._unsafe_view.default", "aten.alias.default", "aten.clone.default",
		"aten.contiguous.default", "aten.detach.default", "aten.permute.default",
		"aten.reshape.default", "aten.slice.Tensor", "aten.squeeze.dim",
		"aten.transpose.int", "aten.unsqueeze.default", "aten.view.default":
		return src, inMeta.GetDtype() == outMeta.GetDtype()
	case "aten.sum.dim_IntList":
		args, ok := bindOp(n.op, opName, 0, "self", "dim", "keepdim", "dtype")
		return src, ok && (isNoneArg(args[1]) || isIntSeqArg(args[1])) &&
			(isNoneArg(args[2]) || isKind[*pb.OpArg_BoolVal](args[2])) &&
			(isNoneArg(args[3]) || isKind[*pb.OpArg_DtypeVal](args[3])) &&
			isSameOrWideningFPDtype(inMeta.GetDtype(), outMeta.GetDtype())
	}
	castSrc, ok := parsePureCast(n.op)
	return src, ok && castSrc == src && sameValidShape(inMeta, outMeta, false) &&
		fusedAddRMSNormDtypes[inMeta.GetDtype()] && isSameOrWideningFPDtype(inMeta.GetDtype(), outMeta.GetDtype())
}
