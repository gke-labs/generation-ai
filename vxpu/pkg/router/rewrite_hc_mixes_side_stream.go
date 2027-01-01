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

// slotAliasKey identifies a proven storage allocation. The zero value (scope 0)
// represents unknown or tainted provenance and always fails closed.
type slotAliasKey struct {
	// scope is -1 for bound input handles, or depth+1 for slots defined at that graph depth.
	scope int
	// id is the bound input handle or SSA slot index within scope.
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

func hasTPAllReduceHC(ops []*pb.FunctionOp, depth int) bool {
	if depth > maxSubgraphDepth {
		return false
	}
	for _, op := range ops {
		if op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp {
			return true
		}
		if wl := op.GetWhileLoop(); wl != nil &&
			(hasTPAllReduceHC(wl.GetCond().GetOps(), depth+1) || hasTPAllReduceHC(wl.GetBody().GetOps(), depth+1)) {
			return true
		}
	}
	return false
}

func scheduleHCMixesSideStreamAtDepth(req *pb.DefineFunctionRequest, depth int, inputKeys []slotAliasKey) (*pb.DefineFunctionRequest, int) {
	if req == nil || !hasTPAllReduceHC(req.GetOps(), depth) {
		return req, 0
	}
	cur, total := req, 0
	if len(cur.GetSlotMeta()) > 0 {
		if next, n := scheduleHCMixesSideStreamOnce(cur, depth, inputKeys); n > 0 {
			cur, total = next, total+n
		}
	} else if !hasWhileLoop(cur.GetOps()) || !validWithoutSlotMeta(cur) {
		return req, 0
	}
	if !hasWhileLoop(cur.GetOps()) || depth >= maxSubgraphDepth {
		return cur, total
	}
	return scheduleHCMixesSideStreamWhileLoops(cur, cur != req, depth, inputKeys, total)
}

func scheduleHCMixesSideStreamWhileLoops(cur *pb.DefineFunctionRequest, owned bool, depth int, inputKeys []slotAliasKey, total int) (*pb.DefineFunctionRequest, int) {
	var outer *ssaGraph
	if len(cur.GetSlotMeta()) > 0 {
		outer, _ = newSSAGraph(cur)
	}
	rewriteSub := func(sub *pb.FunctionSubgraph, expectedIn int64, wantOuts int, childKeys []slotAliasKey) (*pb.FunctionSubgraph, int) {
		if int64(sub.GetNumInputs()) != expectedIn || len(sub.GetOutputSlots()) != wantOuts {
			return sub, 0
		}
		rw, n := scheduleHCMixesSideStreamAtDepth(&pb.DefineFunctionRequest{
			NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(),
			OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: cur.GetProvenance(),
		}, depth+1, childKeys)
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
		nCarried, inv := len(wl.GetCarriedSlots()), wl.GetInvariantSlots()
		// Leave carried slots and unknown/non-fresh outer slots at zero (tainted).
		childKeys := make([]slotAliasKey, nCarried+len(inv))
		if outer != nil {
			for j, s := range inv {
				if key, ok := slotStorageKey(outer, s, depth, inputKeys); ok {
					childKeys[nCarried+j] = key
				}
			}
		}
		cond, nCond := rewriteSub(wl.GetCond(), int64(len(childKeys)), 1, childKeys)
		body, nBody := rewriteSub(wl.GetBody(), int64(len(childKeys)), nCarried, childKeys)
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

func scheduleHCMixesSideStreamOnce(req *pb.DefineFunctionRequest, depth int, inputKeys []slotAliasKey) (*pb.DefineFunctionRequest, int) {
	g, ok := newSSAGraph(req)
	if !ok {
		return req, 0
	}
	matches, movedMix := make(map[int]hcMixesSideStreamMatch), make(map[int]bool)
	for i := range g.nodes {
		if g.nodes[i].op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp {
			if m, ok := matchHCMixesSideStreamPair(g, &g.nodes[i], depth, inputKeys); ok && !movedMix[m.mixIdx] {
				matches[i], movedMix[m.mixIdx] = m, true
			}
		}
	}
	if len(matches) == 0 {
		return req, 0
	}
	return rebuildHCMixesSideStreamGraph(g, req, matches, movedMix)
}

func fillOptNonNegFloat(arg **pb.OpArg, def float64) bool {
	if *arg == nil {
		*arg = &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: def}}
		return true
	}
	v, ok := argFiniteFloat(*arg)
	return ok && v >= 0
}

func setSideStreamFlag(arg **pb.OpArg) bool {
	if *arg != nil {
		if v, ok := argBool(*arg); !ok || v {
			return false
		}
	}
	*arg = boolOpArg(true)
	return true
}

func bindSideStreamMixArgs(op *pb.FunctionOp) ([]*pb.OpArg, bool) {
	args, ok := bindOp(op, hcMixesWorkerOp, 3,
		"x", "hc_fn", "hc_scale", "hc_base", "hc_sinkhorn_iters", "norm_eps", "hc_eps", "side_stream")
	if !ok || !fillOptNonNegFloat(&args[5], hcMixesDefaultNormEps) || !fillOptNonNegFloat(&args[6], hcMixesDefaultHCEps) || !setSideStreamFlag(&args[7]) {
		return nil, false
	}
	if args[4] == nil {
		args[4] = intOpArg(hcMixesDefaultIters)
	} else if iters, okI := argInt(args[4]); !okI || iters <= 0 {
		return nil, false
	}
	for i := range 4 {
		if _, ok := argSlot(args[i]); !ok {
			return nil, false
		}
	}
	return args, true
}

func matchHCMixesSideStreamPair(g *ssaGraph, ar *ssaNode, depth int, inputKeys []slotAliasKey) (hcMixesSideStreamMatch, bool) {
	arArgs, ok := bindOp(ar.op, tpAllReduceHCPostPreRMSNormWorkerOp, 2,
		"y", "residual", "post_mix", "comb_mix", "pre_mix", "weight", "eps", "wait_side_stream")
	if !ok || len(ar.outputs) != 2 || !fillOptNonNegFloat(&arArgs[6], hcPostPreRMSNormDefaultEps) || !setSideStreamFlag(&arArgs[7]) {
		return hcMixesSideStreamMatch{}, false
	}
	var arSlots [6]uint32
	for i := range arSlots {
		if arSlots[i], ok = argSlot(arArgs[i]); !ok {
			return hcMixesSideStreamMatch{}, false
		}
	}
	ySlot, resSlot, postSlot, combSlot, preSlot, wSlot := arSlots[0], arSlots[1], arSlots[2], arSlots[3], arSlots[4], arSlots[5]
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
	mixArgs, ok := bindSideStreamMixArgs(mix.op)
	if !ok || hcMixesDependsOnSlot(g, mix.inputs, ySlot) || !hcMixesInputsUnmutatedBetween(g, mix, ar, depth, inputKeys) {
		return hcMixesSideStreamMatch{}, false
	}
	return hcMixesSideStreamMatch{
		mixIdx: mix.idx,
		mixOp:  &pb.FunctionOp{Op: hcMixesWorkerOp, UnpackOutputs: 3, Args: mixArgs, ProvenanceId: mix.op.GetProvenanceId()},
		arOp:   &pb.FunctionOp{Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2, Args: arArgs, ProvenanceId: ar.op.GetProvenanceId()},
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
	visited, queue := make([]bool, len(g.slots)), slices.Clone(mixInputs)
	for _, s := range queue {
		visited[s] = true
	}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if yTargets[cur] {
			return true
		}
		if p := g.producer(cur); p != nil {
			for _, in := range p.inputs {
				if !visited[in] {
					visited[in], queue = true, append(queue, in)
				}
			}
		}
	}
	return false
}

func hcMixesInputsUnmutatedBetween(g *ssaGraph, mix, ar *ssaNode, depth int, inputKeys []slotAliasKey) bool {
	if mix.idx+1 == ar.idx || ar.barrierEpoch == mix.barrierEpoch+1 {
		return true
	}
	protected := make(map[slotAliasKey]bool, len(mix.inputs))
	for _, in := range mix.inputs {
		key, ok := slotStorageKey(g, in, depth, inputKeys)
		if !ok {
			return false
		}
		protected[key] = true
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
			key, ok := slotStorageKey(g, mutDst, depth, inputKeys)
			if !ok || protected[key] {
				return false
			}
		}
	}
	return true
}

func slotStorageKey(g *ssaGraph, slot uint32, depth int, inputKeys []slotAliasKey) (slotAliasKey, bool) {
	for range len(g.nodes) + 1 {
		p := g.producer(slot)
		if p == nil || !isMayAliasOp(p.op) {
			if slot >= g.numInputs {
				if !isFreshNonAliasSlot(g, slot) {
					return slotAliasKey{}, false
				}
				return slotAliasKey{scope: depth + 1, id: uint64(slot)}, true
			}
			if h := g.boundInputs[slot]; h != 0 {
				return slotAliasKey{scope: -1, id: h}, true
			}
			if inputKeys != nil {
				if int(slot) >= len(inputKeys) || inputKeys[slot].scope == 0 {
					return slotAliasKey{}, false
				}
				return inputKeys[slot], true
			}
			return slotAliasKey{scope: depth + 1, id: uint64(slot)}, true
		}
		src, ok := selfSlotArg(p.op)
		if !ok {
			return slotAliasKey{}, false
		}
		slot = src
	}
	return slotAliasKey{}, false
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
