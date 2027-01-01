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
	sharedExpertSideStreamRuleName = "shared_expert_side_stream"
	fp8BlockLinearDefaultBlock     = int64(128)
)

var (
	routedMoEOps = map[string]bool{
		moeRouterTopKWorkerOp: true, moeTopKSoftmaxWorkerOp: true,
		fp4IndexedMatvecSwiGLUWorkerOp: true, fp4IndexedMatvecWorkerOp: true,
		bf16IndexedMatvecWorkerOp: true, fp8BlockIndexedMatvecWorkerOp: true,
	}
	moeLayerBoundaryOps = map[string]bool{
		fp4IndexedMatvecWeightedSumWorkerOp: true, TPAllReduceSumOp: true, TPAllGatherOp: true,
		tpAllReduceHCPostPreRMSNormWorkerOp: true, hcPostPreRMSNormWorkerOp: true,
		hcPreRMSNormWorkerOp: true, fusedAddRMSNormWorkerOp: true,
		csa2DecodeAttentionWorkerOp: true, gqaAttentionWorkerOp: true,
	}
)

type sharedExpertSideStreamMatch struct {
	// chainIdx holds the 1 or 2 matched side-chain node indices in execution order.
	chainIdx []int
	// chainOps holds the rewritten side-chain ops with side_stream=true.
	chainOps []*pb.FunctionOp
	// insertBefore is the routed-branch node index before which chainOps launch.
	insertBefore int
	// spanStart is the earliest node index touched by this match.
	spanStart int
	// joinIdx is the node index of the joining fp4_indexed_matvec_weighted_sum op.
	joinIdx int
	// joinOp is the rewritten joining op with wait_side_stream=true.
	joinOp *pb.FunctionOp
}

// scheduleSharedExpertSideStream schedules independent 1-2 op FP8 shared-expert
// chains feeding vxpu.fp4_indexed_matvec_weighted_sum.default on the CUDA side
// stream ahead of the routed MoE branch so both branches overlap. It recurses
// into nested WhileLoopOp subgraphs without mutating req.
func scheduleSharedExpertSideStream(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	return scheduleSharedExpertSideStreamAtDepth(req, 0)
}

func hasSharedExpertOverlapCandidate(ops []*pb.FunctionOp, depth int) bool {
	if depth > maxSubgraphDepth {
		return false
	}
	hasFP8, hasJoin := false, false
	for _, op := range ops {
		switch op.GetOp() {
		case fp8BlockLinearWorkerOp, fp8BlockLinearSwiGLUWorkerOp:
			hasFP8 = true
		case fp4IndexedMatvecWeightedSumWorkerOp:
			hasJoin = true
		}
		if hasFP8 && hasJoin {
			return true
		}
		if wl := op.GetWhileLoop(); wl != nil &&
			(hasSharedExpertOverlapCandidate(wl.GetCond().GetOps(), depth+1) || hasSharedExpertOverlapCandidate(wl.GetBody().GetOps(), depth+1)) {
			return true
		}
	}
	return false
}

func scheduleSharedExpertSideStreamAtDepth(req *pb.DefineFunctionRequest, depth int) (*pb.DefineFunctionRequest, int) {
	if req == nil || !hasSharedExpertOverlapCandidate(req.GetOps(), depth) {
		return req, 0
	}
	cur, total := req, 0
	if len(cur.GetSlotMeta()) > 0 {
		if next, n := scheduleSharedExpertSideStreamOnce(cur); n > 0 {
			cur, total = next, total+n
		}
	} else if !hasWhileLoop(cur.GetOps()) || !validWithoutSlotMeta(cur) {
		return req, 0
	}
	if !hasWhileLoop(cur.GetOps()) || depth >= maxSubgraphDepth {
		return cur, total
	}
	owned := cur != req
	rewriteSub := func(sub *pb.FunctionSubgraph, expectedIn int64, wantOuts int) (*pb.FunctionSubgraph, int) {
		if int64(sub.GetNumInputs()) != expectedIn || len(sub.GetOutputSlots()) != wantOuts {
			return sub, 0
		}
		rw, n := scheduleSharedExpertSideStreamAtDepth(&pb.DefineFunctionRequest{
			NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(),
			OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: cur.GetProvenance(),
		}, depth+1)
		if n == 0 {
			return sub, 0
		}
		return &pb.FunctionSubgraph{NumInputs: sub.GetNumInputs(), Ops: rw.GetOps(), OutputSlots: rw.GetOutputSlots(), SlotMeta: rw.GetSlotMeta()}, n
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

func scheduleSharedExpertSideStreamOnce(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	g, ok := newSSAGraph(req)
	if !ok {
		return req, 0
	}
	busy := computeSideStreamBusy(g)
	var matches []sharedExpertSideStreamMatch
	moved := make(map[int]bool)
	for i := range g.nodes {
		if g.nodes[i].op.GetOp() != fp4IndexedMatvecWeightedSumWorkerOp {
			continue
		}
		m, ok := matchSharedExpertSideStream(g, busy, &g.nodes[i])
		if !ok || slices.ContainsFunc(matches, func(a sharedExpertSideStreamMatch) bool {
			return m.spanStart <= a.joinIdx && a.spanStart <= m.joinIdx
		}) {
			continue
		}
		matches = append(matches, m)
		for _, ci := range m.chainIdx {
			moved[ci] = true
		}
	}
	if len(matches) == 0 {
		return req, 0
	}
	return rebuildSharedExpertSideStreamGraph(g, req, matches, moved)
}

func sharedExpertOptFalseBool(a *pb.OpArg) bool {
	if a == nil {
		return true
	}
	v, ok := argBool(a)
	return ok && !v
}

func matchSharedExpertJoin(g *ssaGraph, join *ssaNode) ([6]uint32, *pb.FunctionOp, bool) {
	var slots [6]uint32
	b, ok := bindOp(join.op, fp4IndexedMatvecWeightedSumWorkerOp, 0,
		"x", "packed_weight", "scale", "expert_indices", "expert_weights", "residual", "wait_side_stream")
	if !ok || len(join.outputs) != 1 || b[5] == nil || isNoneArg(b[5]) || !sharedExpertOptFalseBool(b[6]) {
		return slots, nil, false
	}
	for i := range slots {
		if slots[i], ok = argSlot(b[i]); !ok {
			return slots, nil, false
		}
	}
	resSlot := slots[5]
	if uses := g.slots[resSlot].uses; g.isGraphOutput(resSlot) || len(uses) != 1 || uses[0] != join.idx ||
		slices.Contains(slots[:5], resSlot) {
		return slots, nil, false
	}
	args := make([]*pb.OpArg, 7)
	for i, s := range slots {
		args[i] = opSlotArg(s)
	}
	args[6] = boolOpArg(true)
	return slots, &pb.FunctionOp{Op: fp4IndexedMatvecWeightedSumWorkerOp, Args: args, ProvenanceId: join.op.GetProvenanceId()}, true
}

func matchSharedExpertChain(g *ssaGraph, joinIdx int, resSlot uint32) ([]int, []*pb.FunctionOp, []uint32, int, bool) {
	op2 := g.producer(resSlot)
	if op2 == nil || op2.idx >= joinIdx {
		return nil, nil, nil, 0, false
	}
	x2Slot, rw2, ok := rewriteSideStreamFP8Op(op2)
	if !ok {
		return nil, nil, nil, 0, false
	}
	chainNodes, chainOps := []*ssaNode{op2}, []*pb.FunctionOp{rw2}
	var internalSlot uint32
	hasInternal := false
	if op1 := g.producer(x2Slot); op1 != nil && op1.idx < op2.idx && len(op1.outputs) == 1 &&
		!g.isGraphOutput(x2Slot) && len(g.slots[x2Slot].uses) == 1 && g.slots[x2Slot].uses[0] == op2.idx {
		if _, rw1, ok1 := rewriteSideStreamFP8Op(op1); ok1 {
			chainNodes, chainOps = []*ssaNode{op1, op2}, []*pb.FunctionOp{rw1, rw2}
			internalSlot, hasInternal = x2Slot, true
		}
	}
	chainIdx := make([]int, len(chainNodes))
	var extInputs []uint32
	latestDefIdx := -1
	for i, cn := range chainNodes {
		chainIdx[i] = cn.idx
		for _, in := range cn.inputs {
			if hasInternal && in == internalSlot {
				continue
			}
			extInputs = append(extInputs, in)
			if p := g.producer(in); p != nil && p.idx > latestDefIdx {
				latestDefIdx = p.idx
			}
		}
	}
	return chainIdx, chainOps, extInputs, latestDefIdx, true
}

func matchSharedExpertSideStream(g *ssaGraph, busy []bool, join *ssaNode) (sharedExpertSideStreamMatch, bool) {
	slots, joinOp, ok := matchSharedExpertJoin(g, join)
	if !ok {
		return sharedExpertSideStreamMatch{}, false
	}
	chainIdx, chainOps, extInputs, latestDefIdx, ok := matchSharedExpertChain(g, join.idx, slots[5])
	if !ok {
		return sharedExpertSideStreamMatch{}, false
	}
	routedSeeds := []uint32{slots[0], slots[3], slots[4]}
	routedBranch := make([]bool, len(g.nodes))
	walkSharedExpertSlots(g, routedSeeds, func(_ uint32, p *ssaNode) (bool, bool) {
		if p == nil || moeLayerBoundaryOps[p.op.GetOp()] {
			return false, false
		}
		routedBranch[p.idx] = true
		return !routedMoEOps[p.op.GetOp()], false
	})
	if sharedExpertDependsOnRouted(g, extInputs, routedSeeds, routedBranch) {
		return sharedExpertSideStreamMatch{}, false
	}
	insertBefore := -1
	for i := latestDefIdx + 1; i < join.idx; i++ {
		if routedBranch[i] {
			insertBefore = i
			break
		}
	}
	if insertBefore < 0 {
		return sharedExpertSideStreamMatch{}, false
	}
	spanStart := min(chainIdx[0], insertBefore)
	if !sharedExpertSpanSafe(g, busy, spanStart, join.idx, chainIdx) {
		return sharedExpertSideStreamMatch{}, false
	}
	return sharedExpertSideStreamMatch{
		chainIdx: chainIdx, chainOps: chainOps,
		insertBefore: insertBefore, spanStart: spanStart,
		joinIdx: join.idx, joinOp: joinOp,
	}, true
}

func rewriteSideStreamFP8Op(n *ssaNode) (uint32, *pb.FunctionOp, bool) {
	if n == nil || !n.pure || n.op.GetUnpackOutputs() != 0 || len(n.outputs) != 1 {
		return 0, nil, false
	}
	isSwiGLU := n.op.GetOp() == fp8BlockLinearSwiGLUWorkerOp
	if !isSwiGLU && n.op.GetOp() != fp8BlockLinearWorkerOp {
		return 0, nil, false
	}
	params := []string{"x", "weight", "weight_scale_inv", "bias", "block_n", "block_k", "side_stream"}
	if isSwiGLU {
		params = []string{"x", "weight", "weight_scale_inv", "bias", "block_n", "block_k", "swiglu_limit", "side_stream"}
	}
	b, ok := bindOp(n.op, n.op.GetOp(), 0, params...)
	if !ok || !sharedExpertOptFalseBool(b[len(params)-1]) {
		return 0, nil, false
	}
	xSlot, okX := argSlot(b[0])
	wSlot, okW := argSlot(b[1])
	sSlot, okS := argSlot(b[2])
	if !okX || !okW || !okS {
		return 0, nil, false
	}
	biasArg := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	if b[3] != nil && !isNoneArg(b[3]) {
		bSlot, okB := argSlot(b[3])
		if !okB {
			return 0, nil, false
		}
		biasArg = opSlotArg(bSlot)
	}
	blockN, blockK := fp8BlockLinearDefaultBlock, fp8BlockLinearDefaultBlock
	if b[4] != nil {
		if blockN, ok = argInt(b[4]); !ok || blockN <= 0 {
			return 0, nil, false
		}
	}
	if b[5] != nil {
		if blockK, ok = argInt(b[5]); !ok || blockK <= 0 {
			return 0, nil, false
		}
	}
	args := []*pb.OpArg{opSlotArg(xSlot), opSlotArg(wSlot), opSlotArg(sSlot), biasArg, intOpArg(blockN), intOpArg(blockK)}
	if isSwiGLU {
		limit := 0.0
		if b[6] != nil {
			if limit, ok = argFiniteFloat(b[6]); !ok || limit < 0 {
				return 0, nil, false
			}
		}
		args = append(args, &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: limit}})
	}
	args = append(args, boolOpArg(true))
	return xSlot, &pb.FunctionOp{Op: n.op.GetOp(), Args: args, ProvenanceId: n.op.GetProvenanceId()}, true
}

// walkSharedExpertSlots traverses backward from seeds through SSA producers.
// visit returns (expandInputs, stopEarly); walkSharedExpertSlots returns true
// when visit requests an early stop.
func walkSharedExpertSlots(g *ssaGraph, seeds []uint32, visit func(slot uint32, prod *ssaNode) (bool, bool)) bool {
	visited := make([]bool, len(g.slots))
	queue := make([]uint32, 0, len(seeds))
	for _, s := range seeds {
		if !visited[s] {
			visited[s], queue = true, append(queue, s)
		}
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		p := g.producer(cur)
		expand, stop := visit(cur, p)
		if stop {
			return true
		}
		if expand && p != nil {
			for _, in := range p.inputs {
				if !visited[in] {
					visited[in], queue = true, append(queue, in)
				}
			}
		}
	}
	return false
}

func sharedExpertDependsOnRouted(g *ssaGraph, extInputs, routedSlots []uint32, routedBranch []bool) bool {
	routedTargets := make(map[uint32]bool, len(routedSlots))
	for _, s := range routedSlots {
		routedTargets[s] = true
		for cur := s; ; {
			p := g.producer(cur)
			if p == nil || !isMayAliasOp(p.op) {
				break
			}
			src, ok := selfSlotArg(p.op)
			if !ok {
				return true
			}
			routedTargets[src], cur = true, src
		}
	}
	return walkSharedExpertSlots(g, extInputs, func(cur uint32, p *ssaNode) (bool, bool) {
		if routedTargets[cur] || (p != nil && routedBranch[p.idx] && routedMoEOps[p.op.GetOp()]) {
			return false, true
		}
		return true, false
	})
}

func opSideStreamFlags(op *pb.FunctionOp) (forks, joins bool) {
	for _, kw := range op.GetKwargs() {
		switch kw.GetName() {
		case "side_stream":
			forks = forks || kw.GetValue().GetBoolVal()
		case "wait_side_stream":
			joins = joins || kw.GetValue().GetBoolVal()
		}
	}
	args := op.GetArgs()
	switch op.GetOp() {
	case fp8BlockLinearWorkerOp:
		forks = forks || (len(args) > 6 && args[6].GetBoolVal())
	case fp8BlockLinearSwiGLUWorkerOp, hcMixesWorkerOp:
		forks = forks || (len(args) > 7 && args[7].GetBoolVal())
	case fp4IndexedMatvecWeightedSumWorkerOp:
		joins = joins || (len(args) > 6 && args[6].GetBoolVal())
	case hcPostPreRMSNormWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp:
		joins = joins || (len(args) > 7 && args[7].GetBoolVal())
	}
	return forks, joins
}

func computeSideStreamBusy(g *ssaGraph) []bool {
	busy := make([]bool, len(g.nodes))
	active := false
	for i := range g.nodes {
		forks, joins := opSideStreamFlags(g.nodes[i].op)
		if forks {
			active = true
		}
		if active || joins {
			busy[i] = true
		}
		if joins && !forks {
			active = false
		}
	}
	return busy
}

func sharedExpertSpanSafe(g *ssaGraph, busy []bool, spanStart, joinIdx int, chainIdx []int) bool {
	if busy[joinIdx] {
		return false
	}
	for idx := spanStart; idx < joinIdx; idx++ {
		if busy[idx] || (!slices.Contains(chainIdx, idx) && !g.nodes[idx].pure) {
			return false
		}
	}
	return true
}

func rebuildSharedExpertSideStreamGraph(g *ssaGraph, req *pb.DefineFunctionRequest, matches []sharedExpertSideStreamMatch, moved map[int]bool) (*pb.DefineFunctionRequest, int) {
	insertAt := make(map[int]sharedExpertSideStreamMatch, len(matches))
	joinAt := make(map[int]sharedExpertSideStreamMatch, len(matches))
	for _, m := range matches {
		insertAt[m.insertBefore], joinAt[m.joinIdx] = m, m
	}
	outReq := proto.CloneOf(req)
	outReq.Ops, outReq.SlotMeta = make([]*pb.FunctionOp, 0, len(g.nodes)), make([]*pb.SlotMeta, 0, len(g.slots))
	slotMap := make([]uint32, len(g.slots))
	for i := range int(g.numInputs) {
		slotMap[i] = uint32(i)
		outReq.SlotMeta = append(outReq.SlotMeta, proto.CloneOf(g.slots[i].meta))
	}
	emitNode := func(orig *ssaNode, op *pb.FunctionOp) {
		cloned := proto.CloneOf(op)
		visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
		start := uint32(len(outReq.SlotMeta))
		outReq.Ops = append(outReq.Ops, cloned)
		for j, s := range orig.outputs {
			slotMap[s] = start + uint32(j)
			outReq.SlotMeta = append(outReq.SlotMeta, proto.CloneOf(g.slots[s].meta))
		}
	}
	for i := range g.nodes {
		if moved[i] {
			continue
		}
		if m, ok := insertAt[i]; ok {
			for k, ci := range m.chainIdx {
				emitNode(&g.nodes[ci], m.chainOps[k])
			}
		}
		if m, ok := joinAt[i]; ok {
			emitNode(&g.nodes[i], m.joinOp)
			continue
		}
		emitNode(&g.nodes[i], g.nodes[i].op)
	}
	for i, s := range outReq.OutputSlots {
		outReq.OutputSlots[i] = slotMap[s]
	}
	if _, ok := newSSAGraph(outReq); !ok {
		return req, 0
	}
	return outReq, len(matches)
}
