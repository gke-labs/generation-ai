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
	hcMixesSideStreamRuleName = "hc_mixes_side_stream"
	hcMixesDefaultIters       = int64(20)
	hcMixesDefaultNormEps     = 1e-20
	hcMixesDefaultHCEps       = 1e-6
)

type hcMixesSideStreamMatch struct {
	// mixIdx is the SSA node index of the matched vxpu.hc_mixes.default op.
	mixIdx int
	// mixOp is the rewritten hc_mixes op with side_stream=true.
	mixOp *pb.FunctionOp
	// arOp is the rewritten tp_all_reduce_hc_post_pre_rmsnorm op with wait_side_stream=true.
	arOp *pb.FunctionOp
}

type slotAliasKey struct {
	// kind distinguishes local slot IDs (0), WhileLoop input alias groups (1), and bound handles (2).
	kind uint8
	// id is the slot index, alias group ID, or bound input handle.
	id uint64
}

// scheduleHCMixesSideStream rewrites independent vxpu.hc_mixes.default ->
// vxpu.tp_all_reduce_hc_post_pre_rmsnorm.default pairs on CUDA to launch
// hc_mixes on the secondary CUDA stream immediately before the fused all-reduce
// so the mixing projection overlaps with NVLink communication. It recurses into
// nested WhileLoop subgraphs without mutating req.
func scheduleHCMixesSideStream(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	return scheduleHCMixesSideStreamAtDepth(req, 0, nil)
}

func hasHCMixesOverlapCandidate(ops []*pb.FunctionOp, depth int) bool {
	if depth > maxSubgraphDepth {
		return false
	}
	hasMix, hasAR := false, false
	for _, op := range ops {
		switch op.GetOp() {
		case hcMixesWorkerOp:
			hasMix = true
		case tpAllReduceHCPostPreRMSNormWorkerOp:
			hasAR = true
		}
		if hasMix && hasAR {
			return true
		}
		if wl := op.GetWhileLoop(); wl != nil &&
			(hasHCMixesOverlapCandidate(wl.GetCond().GetOps(), depth+1) || hasHCMixesOverlapCandidate(wl.GetBody().GetOps(), depth+1)) {
			return true
		}
	}
	return false
}

func scheduleHCMixesSideStreamAtDepth(req *pb.DefineFunctionRequest, depth int, inputGroups []uint32) (*pb.DefineFunctionRequest, int) {
	if req == nil || !hasHCMixesOverlapCandidate(req.GetOps(), depth) {
		return req, 0
	}
	cur, total := req, 0
	if len(cur.GetSlotMeta()) > 0 {
		if next, n := scheduleHCMixesSideStreamOnce(cur, inputGroups); n > 0 {
			cur, total = next, total+n
		}
	} else if !hasWhileLoop(cur.GetOps()) || !validWithoutSlotMeta(cur) {
		return req, 0
	}
	if !hasWhileLoop(cur.GetOps()) || depth >= maxSubgraphDepth {
		return cur, total
	}
	var outer *ssaGraph
	if len(cur.GetSlotMeta()) > 0 {
		outer, _ = newSSAGraph(cur)
	}
	owned := cur != req
	rewriteSub := func(sub *pb.FunctionSubgraph, expectedIn int64, wantOuts int, childGroups []uint32) (*pb.FunctionSubgraph, int) {
		if int64(sub.GetNumInputs()) != expectedIn || len(sub.GetOutputSlots()) != wantOuts {
			return sub, 0
		}
		rw, n := scheduleHCMixesSideStreamAtDepth(&pb.DefineFunctionRequest{
			NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(),
			OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: cur.GetProvenance(),
		}, depth+1, childGroups)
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
		childGroups := whileLoopInputAliasGroups(outer, wl, inputGroups)
		cond, nCond := rewriteSub(wl.GetCond(), expectedIn, 1, childGroups)
		body, nBody := rewriteSub(wl.GetBody(), expectedIn, len(wl.GetCarriedSlots()), childGroups)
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

func aliasKeyForRoot(g *ssaGraph, root uint32, inputGroups []uint32) slotAliasKey {
	if g != nil && root < g.numInputs {
		if h := g.boundInputs[root]; h != 0 {
			return slotAliasKey{kind: 2, id: h}
		}
		if len(inputGroups) > int(root) {
			return slotAliasKey{kind: 1, id: uint64(inputGroups[root])}
		}
	}
	return slotAliasKey{kind: 0, id: uint64(root)}
}

func whileLoopInputAliasGroups(outer *ssaGraph, wl *pb.WhileLoopOp, parentGroups []uint32) []uint32 {
	all := slices.Concat(wl.GetCarriedSlots(), wl.GetInvariantSlots())
	groups, keyToGroup, next := make([]uint32, len(all)), make(map[slotAliasKey]uint32, len(all)), uint32(1)
	for i, s := range all {
		key := slotAliasKey{kind: 0, id: uint64(s)}
		if outer != nil {
			if root, ok := strictAliasRoot(outer, s); ok {
				key = aliasKeyForRoot(outer, root, parentGroups)
			}
		}
		if grp := keyToGroup[key]; grp != 0 {
			groups[i] = grp
		} else {
			keyToGroup[key], groups[i], next = next, next, next+1
		}
	}
	return groups
}

func scheduleHCMixesSideStreamOnce(req *pb.DefineFunctionRequest, inputGroups []uint32) (*pb.DefineFunctionRequest, int) {
	g, ok := newSSAGraph(req)
	if !ok {
		return req, 0
	}
	matches, movedMix := make(map[int]hcMixesSideStreamMatch), make(map[int]bool)
	for i := range g.nodes {
		if g.nodes[i].op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp {
			if m, ok := matchHCMixesSideStreamPair(g, &g.nodes[i], inputGroups); ok && !movedMix[m.mixIdx] {
				matches[i], movedMix[m.mixIdx] = m, true
			}
		}
	}
	if len(matches) == 0 {
		return req, 0
	}
	return rebuildHCMixesSideStreamGraph(g, req, matches, movedMix)
}

func optNonNegFloat(a *pb.OpArg, def float64) (float64, bool) {
	if a == nil {
		return def, true
	}
	v, ok := argFiniteFloat(a)
	return v, ok && v >= 0
}

func optFalseBool(a *pb.OpArg) bool {
	if a == nil {
		return true
	}
	v, ok := argBool(a)
	return ok && !v
}

func matchHCMixesSideStreamPair(g *ssaGraph, ar *ssaNode, inputGroups []uint32) (hcMixesSideStreamMatch, bool) {
	arArgs, ok := bindOp(ar.op, tpAllReduceHCPostPreRMSNormWorkerOp, 2,
		"y", "residual", "post_mix", "comb_mix", "pre_mix", "weight", "eps", "wait_side_stream")
	if !ok || len(ar.outputs) != 2 || !optFalseBool(arArgs[7]) {
		return hcMixesSideStreamMatch{}, false
	}
	eps, okEps := optNonNegFloat(arArgs[6], hcPostPreRMSNormDefaultEps)
	ySlot, okY := argSlot(arArgs[0])
	resSlot, okRes := argSlot(arArgs[1])
	postSlot, okPost := argSlot(arArgs[2])
	combSlot, okComb := argSlot(arArgs[3])
	preSlot, okPre := argSlot(arArgs[4])
	wSlot, okW := argSlot(arArgs[5])
	if !okEps || !okY || !okRes || !okPost || !okComb || !okPre || !okW {
		return hcMixesSideStreamMatch{}, false
	}

	mix := g.producer(preSlot)
	if mix == nil || !mix.pure || mix.idx >= ar.idx || len(mix.outputs) != 3 ||
		preSlot != mix.outputs[0] || postSlot != mix.outputs[1] || combSlot != mix.outputs[2] {
		return hcMixesSideStreamMatch{}, false
	}
	for _, out := range mix.outputs {
		if uses := g.slots[out].uses; g.isGraphOutput(out) || len(uses) != 1 || uses[0] != ar.idx ||
			out == ySlot || out == resSlot || out == wSlot {
			return hcMixesSideStreamMatch{}, false
		}
	}

	mixArgs, ok := bindOp(mix.op, hcMixesWorkerOp, 3,
		"x", "hc_fn", "hc_scale", "hc_base", "hc_sinkhorn_iters", "norm_eps", "hc_eps", "side_stream")
	if !ok || !optFalseBool(mixArgs[7]) {
		return hcMixesSideStreamMatch{}, false
	}
	xSlot, okX := argSlot(mixArgs[0])
	fnSlot, okFn := argSlot(mixArgs[1])
	scSlot, okSc := argSlot(mixArgs[2])
	baseSlot, okBase := argSlot(mixArgs[3])
	iters, okIters := hcMixesDefaultIters, true
	if mixArgs[4] != nil {
		iters, okIters = argInt(mixArgs[4])
	}
	normEps, okNE := optNonNegFloat(mixArgs[5], hcMixesDefaultNormEps)
	hcEps, okHE := optNonNegFloat(mixArgs[6], hcMixesDefaultHCEps)
	if !okX || !okFn || !okSc || !okBase || !okIters || iters <= 0 || !okNE || !okHE ||
		hcMixesDependsOnSlot(g, mix.inputs, ySlot) || !hcMixesInputsUnmutatedBetween(g, mix, ar, inputGroups) {
		return hcMixesSideStreamMatch{}, false
	}

	return hcMixesSideStreamMatch{
		mixIdx: mix.idx,
		mixOp: &pb.FunctionOp{
			Op: hcMixesWorkerOp, UnpackOutputs: 3, ProvenanceId: mix.op.GetProvenanceId(),
			Args: []*pb.OpArg{
				opSlotArg(xSlot), opSlotArg(fnSlot), opSlotArg(scSlot), opSlotArg(baseSlot),
				intOpArg(iters), {Kind: &pb.OpArg_FloatVal{FloatVal: normEps}}, {Kind: &pb.OpArg_FloatVal{FloatVal: hcEps}}, boolOpArg(true),
			},
		},
		arOp: &pb.FunctionOp{
			Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2, ProvenanceId: ar.op.GetProvenanceId(),
			Args: []*pb.OpArg{
				opSlotArg(ySlot), opSlotArg(resSlot), opSlotArg(postSlot), opSlotArg(combSlot), opSlotArg(preSlot), opSlotArg(wSlot),
				{Kind: &pb.OpArg_FloatVal{FloatVal: eps}}, boolOpArg(true),
			},
		},
	}, true
}

func hcMixesDependsOnSlot(g *ssaGraph, mixInputs []uint32, ySlot uint32) bool {
	yTargets := map[uint32]bool{ySlot: true}
	for cur := ySlot; ; {
		p := g.producer(cur)
		if p == nil || !isMayAliasOp(p.op) {
			break
		}
		src, ok := selfSlotArg(p.op)
		if !ok {
			return true
		}
		yTargets[src], cur = true, src
	}
	visited, queue := make([]bool, len(g.slots)), make([]uint32, 0, len(mixInputs))
	push := func(s uint32) {
		if !visited[s] {
			visited[s], queue = true, append(queue, s)
		}
	}
	for _, s := range mixInputs {
		push(s)
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if yTargets[cur] {
			return true
		}
		if p := g.producer(cur); p != nil {
			for _, in := range p.inputs {
				push(in)
			}
		}
	}
	return false
}

func hcMixesInputsUnmutatedBetween(g *ssaGraph, mix, ar *ssaNode, inputGroups []uint32) bool {
	if mix.idx+1 == ar.idx || ar.barrierEpoch == mix.barrierEpoch+1 {
		return true
	}
	protected := make(map[slotAliasKey]bool, len(mix.inputs))
	for _, in := range mix.inputs {
		root, ok := strictAliasRoot(g, in)
		if !ok || (root >= g.numInputs && !isFreshNonAliasSlot(g, root)) {
			return false
		}
		protected[aliasKeyForRoot(g, root, inputGroups)] = true
	}
	for idx := mix.idx + 1; idx < ar.idx; idx++ {
		if g.nodes[idx].pure {
			continue
		}
		mutDsts, ok := mutatedTargetSlots(g.nodes[idx].op)
		if !ok {
			return false
		}
		for _, mutDst := range mutDsts {
			dstRoot, ok := strictAliasRoot(g, mutDst)
			if !ok || (dstRoot >= g.numInputs && !isFreshNonAliasSlot(g, dstRoot)) ||
				protected[aliasKeyForRoot(g, dstRoot, inputGroups)] {
				return false
			}
		}
	}
	return true
}

func mutatedTargetSlots(op *pb.FunctionOp) ([]uint32, bool) {
	switch name := op.GetOp(); {
	case name == TPAllReduceSumOp || name == TPAllGatherOp || name == tpAllReduceHCPostPreRMSNormWorkerOp:
		return nil, true
	case name == csa2DecodeAttentionWorkerOp:
		b, ok := bindOp(op, csa2DecodeAttentionWorkerOp, 0,
			"q", "k", "kv_norm_weight", "cos", "sin", "kv_cache", "cache_pos", "attn_sink", "scale", "window_size", "eps")
		if !ok {
			return nil, false
		}
		kv, ok := argSlot(b[5])
		return []uint32{kv}, ok
	case name == pagedKVWriteWorkerOp && len(op.GetKwargs()) == 0 && len(op.GetArgs()) >= 4:
		k, okK := argSlot(op.GetArgs()[2])
		v, okV := argSlot(op.GetArgs()[3])
		return []uint32{k, v}, okK && okV
	case kvStateMutatorOps[name] && !slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }):
		dst, ok := selfSlotArg(op)
		return []uint32{dst}, ok
	default:
		return nil, false
	}
}

func strictAliasRoot(g *ssaGraph, slot uint32) (uint32, bool) {
	for range len(g.nodes) + 1 {
		p := g.producer(slot)
		if p == nil || !isMayAliasOp(p.op) {
			return slot, true
		}
		src, ok := selfSlotArg(p.op)
		if !ok {
			return 0, false
		}
		slot = src
	}
	return 0, false
}

func isFreshNonAliasSlot(g *ssaGraph, slot uint32) bool {
	p := g.producer(slot)
	if p == nil {
		return false
	}
	if p.pure {
		return !isMayAliasOp(p.op)
	}
	switch p.op.GetOp() {
	case TPAllReduceSumOp, TPAllGatherOp, tpAllReduceHCPostPreRMSNormWorkerOp, csa2DecodeAttentionWorkerOp:
		return true
	}
	return false
}

func rebuildHCMixesSideStreamGraph(g *ssaGraph, req *pb.DefineFunctionRequest, matches map[int]hcMixesSideStreamMatch, movedMix map[int]bool) (*pb.DefineFunctionRequest, int) {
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
		if movedMix[i] {
			continue
		}
		if m, ok := matches[i]; ok {
			emitNode(&g.nodes[m.mixIdx], m.mixOp)
			emitNode(&g.nodes[i], m.arOp)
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
