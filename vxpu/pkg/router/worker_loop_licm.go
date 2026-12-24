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

const whileLoopLICMRuleName = "while_loop_licm"

type whileLoopLICMPlan struct {
	// hoistOps marks body op indices selected for hoisting before the loop.
	hoistOps []bool
	// hoistCount is the number of body ops marked in hoistOps.
	hoistCount int
	// boundarySlots lists hoisted body output slots consumed by remaining body ops.
	boundarySlots []uint32
	// keptInv lists original InvariantSlots indices still referenced in cond or body.
	keptInv []int
}

// hoistWhileLoopBoundWeights moves pure foldable weight-packing ops whose
// inputs derive exclusively from read-only invariant bound weights out of
// WhileLoopOp body subgraphs into their enclosing graph before each loop.
// It returns req untouched on any validation error or when no op qualifies.
func hoistWhileLoopBoundWeights(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	if req == nil || len(req.GetOps()) == 0 || len(req.GetBoundInputHandles()) == 0 ||
		slices.Contains(req.GetBoundInputHandles(), 0) {
		return req, 0
	}
	provCount, ok := validateProvenanceTable(req.GetProvenance())
	parentBound := rootBoundInputs(req)
	if !ok || len(parentBound) == 0 {
		return req, 0
	}
	budget := int64(maxLoopDonationSlots)
	return hoistSubgraphBoundWeights(req, parentBound, 0, provCount, &budget)
}

func hoistSubgraphBoundWeights(
	req *pb.DefineFunctionRequest, parentBound map[uint32]uint64, depth int, provCount uint32, budget *int64,
) (*pb.DefineFunctionRequest, int) {
	if depth > maxSubgraphDepth || len(parentBound) == 0 || !hasWhileLoop(req.GetOps()) {
		return req, 0
	}
	totalInputs := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	root, ok := buildLoopGraph(totalInputs, req.GetOps(), req.GetOutputSlots(), req.GetSlotMeta(), provCount, depth, budget)
	outerBound := analyzeOuterBoundHandles(req, parentBound, depth)
	if !ok || outerBound == nil {
		return req, 0
	}
	cur, owned, hoisted := req, false, 0
	plans, anyPlan := make([]*whileLoopLICMPlan, len(cur.GetOps())), false
	for i := range root.ops {
		wl := cur.GetOps()[i].GetWhileLoop()
		if wl == nil || wl.GetSpeculation() != nil {
			continue
		}
		cb := outerBound.whileLoopBoundInputs(wl)
		if len(cb) == 0 {
			continue
		}
		bodyG := root.ops[i].body
		if depth < maxSubgraphDepth && hasWhileLoop(wl.GetBody().GetOps()) {
			b := wl.GetBody()
			subReq := &pb.DefineFunctionRequest{
				NumInputs: b.GetNumInputs(), Ops: b.GetOps(),
				OutputSlots: b.GetOutputSlots(), SlotMeta: b.GetSlotMeta(), Provenance: cur.GetProvenance(),
			}
			if rew, n := hoistSubgraphBoundWeights(subReq, cb, depth+1, provCount, budget); n > 0 {
				if !owned {
					cur, owned = proto.CloneOf(cur), true
				}
				wl = cur.Ops[i].GetWhileLoop()
				wl.Body = proto.CloneOf(b)
				wl.Body.Ops, wl.Body.OutputSlots, wl.Body.SlotMeta = rew.GetOps(), rew.GetOutputSlots(), rew.GetSlotMeta()
				if bodyG, ok = buildLoopGraph(int64(wl.Body.GetNumInputs()), wl.Body.GetOps(), wl.Body.GetOutputSlots(), wl.Body.GetSlotMeta(), provCount, depth+1, budget); !ok {
					return req, 0
				}
				hoisted += n
			}
		}
		if plan := planWhileLoopLICM(wl, root.ops[i].cond, bodyG, cb, len(cur.GetSlotMeta()) > 0, depth, budget); plan != nil {
			plans[i], anyPlan, hoisted = plan, true, hoisted+plan.hoistCount
		}
	}
	if !anyPlan {
		return cur, hoisted
	}
	if rebuilt, ok := applyWhileLoopLICM(cur, uint32(totalInputs), uint32(len(root.slots)), plans); ok {
		return rebuilt, hoisted
	}
	return req, 0
}

func computeBodyUnsafeSlots(bodyG *loopGraph, inputs [][]uint32, depth int, budget *int64) []bool {
	unsafe, aliasAdj := make([]bool, len(bodyG.slots)), make([][]uint32, len(bodyG.slots))
	mark := func(slots ...uint32) {
		for _, s := range slots {
			unsafe[s] = true
		}
	}
	for idx, info := range bodyG.ops {
		op := info.op
		if innerWL := op.GetWhileLoop(); innerWL != nil {
			mark(innerWL.GetCarriedSlots()...)
			mark(info.outputs...)
			markInnerLoopUnsafe(innerWL, info.outputs[0], depth, budget, unsafe)
		} else if !isPureOp(op) {
			mark(inputs[idx]...)
			mark(info.outputs...)
		} else if isMayAliasOp(op) {
			if src, ok := selfSlotArg(op); !ok {
				mark(inputs[idx]...)
				mark(info.outputs...)
			} else {
				for _, out := range info.outputs {
					aliasAdj[src] = append(aliasAdj[src], out)
					aliasAdj[out] = append(aliasAdj[out], src)
				}
			}
		}
	}
	mark(bodyG.outputSlots...)
	var q []uint32
	for s, bad := range unsafe {
		if bad {
			q = append(q, uint32(s))
		}
	}
	for len(q) > 0 {
		cur := q[0]
		q = q[1:]
		for _, nxt := range aliasAdj[cur] {
			if !unsafe[nxt] {
				unsafe[nxt] = true
				q = append(q, nxt)
			}
		}
	}
	return unsafe
}

func markInnerLoopUnsafe(innerWL *pb.WhileLoopOp, start uint32, depth int, budget *int64, unsafe []bool) {
	alias := make(map[uint32]uint64, len(innerWL.GetInvariantSlots()))
	for _, s := range innerWL.GetInvariantSlots() {
		if !unsafe[s] {
			alias[s] = uint64(s) + 1
		}
	}
	if len(alias) == 0 {
		return
	}
	tainted := make(map[uint64]bool)
	ok := scanWhileLoopAliases(innerWL, start, alias, depth+1, budget, tainted)
	for _, s := range innerWL.GetInvariantSlots() {
		if !ok || tainted[uint64(s)+1] {
			unsafe[s] = true
		}
	}
}

func planWhileLoopLICM(
	wl *pb.WhileLoopOp, condG, bodyG *loopGraph, childBound map[uint32]uint64, requireBodyMeta bool, depth int, budget *int64,
) *whileLoopLICMPlan {
	body := wl.GetBody()
	if len(bodyG.ops) == 0 || ((requireBodyMeta || len(condG.slotMeta) > 0) && len(bodyG.slotMeta) == 0) {
		return nil
	}
	inputs := make([][]uint32, len(bodyG.ops))
	for i, info := range bodyG.ops {
		inSlots, ok := collectOpValueSlots(info.op, info.outputs[0])
		if !ok {
			return nil
		}
		inputs[i] = inSlots
	}
	unsafe := computeBodyUnsafeSlots(bodyG, inputs, depth, budget)
	hoistable, cand := make([]bool, len(bodyG.slots)), make([]bool, len(bodyG.ops))
	for s := range childBound {
		hoistable[s] = s < body.GetNumInputs() && !unsafe[s]
	}
	for i, info := range bodyG.ops {
		if info.op.GetWhileLoop() != nil || !isPureOp(info.op) || !isFoldableWeightOp(info.op) || len(inputs[i]) == 0 ||
			slices.ContainsFunc(inputs[i], func(s uint32) bool { return !hoistable[s] }) ||
			slices.ContainsFunc(info.outputs, func(s uint32) bool { return unsafe[s] }) {
			continue
		}
		cand[i] = true
		for _, out := range info.outputs {
			hoistable[out] = true
		}
	}
	work := licmBoundarySlots(bodyG, body.GetNumInputs(), cand)
	if len(work) == 0 {
		return nil
	}
	hoistOps, count := make([]bool, len(bodyG.ops)), 0
	for len(work) > 0 {
		s := work[len(work)-1]
		work = work[:len(work)-1]
		if p := bodyG.slots[s].producer; p >= 0 && cand[p] && !hoistOps[p] {
			hoistOps[p], count = true, count+1
			work = append(work, inputs[p]...)
		}
	}
	return &whileLoopLICMPlan{
		hoistOps: hoistOps, hoistCount: count,
		boundarySlots: licmBoundarySlots(bodyG, body.GetNumInputs(), hoistOps),
		keptInv:       keptInvariantIndices(wl, condG, bodyG, hoistOps),
	}
}

func licmBoundarySlots(bodyG *loopGraph, start uint32, selected []bool) []uint32 {
	var out []uint32
	for s := start; s < uint32(len(bodyG.slots)); s++ {
		if p := bodyG.slots[s].producer; p >= 0 && selected[p] &&
			(bodyG.slots[s].outputCount > 0 || slices.ContainsFunc(bodyG.slots[s].uses, func(u int) bool { return !selected[u] })) {
			out = append(out, s)
		}
	}
	return out
}

func keptInvariantIndices(wl *pb.WhileLoopOp, condG, bodyG *loopGraph, hoistOps []bool) []int {
	nCarried := uint32(len(wl.GetCarriedSlots()))
	var kept []int
	for j := range wl.GetInvariantSlots() {
		s := nCarried + uint32(j)
		if len(condG.slots[s].uses) > 0 || condG.slots[s].outputCount > 0 || bodyG.slots[s].outputCount > 0 ||
			slices.ContainsFunc(bodyG.slots[s].uses, func(u int) bool { return !hoistOps[u] }) {
			kept = append(kept, j)
		}
	}
	return kept
}

func applyWhileLoopLICM(
	req *pb.DefineFunctionRequest, totalInputs, totalSlots uint32, plans []*whileLoopLICMPlan,
) (*pb.DefineFunctionRequest, bool) {
	slotMap := make([]uint32, totalSlots)
	for i := range totalInputs {
		slotMap[i] = i
	}
	hasMeta := len(req.GetSlotMeta()) > 0
	var newMeta []*pb.SlotMeta
	if hasMeta {
		newMeta = appendClonedMeta(nil, req.GetSlotMeta()[:totalInputs])
	}
	newOps := make([]*pb.FunctionOp, 0, len(req.GetOps()))
	origSlot, nextSlot := totalInputs, totalInputs
	for i, op := range req.GetOps() {
		nOut, ok := opOutputCount(op)
		if !ok {
			return nil, false
		}
		if plans[i] != nil {
			emitted, meta, next, ok := emitHoistedLoop(op, plans[i], slotMap, nextSlot, hasMeta)
			if !ok {
				return nil, false
			}
			newOps, newMeta, nextSlot = append(newOps, emitted...), append(newMeta, meta...), next
		} else {
			cloned := proto.CloneOf(op)
			if !visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true }) {
				return nil, false
			}
			if sp := cloned.GetWhileLoop().GetSpeculation(); sp != nil && sp.GetHasPromptSlot() {
				if sp.GetPromptOuterSlot() >= origSlot {
					return nil, false
				}
				sp.PromptOuterSlot = slotMap[sp.GetPromptOuterSlot()]
			}
			newOps = append(newOps, cloned)
		}
		for range nOut {
			slotMap[origSlot] = nextSlot
			if hasMeta {
				newMeta = append(newMeta, proto.CloneOf(req.GetSlotMeta()[origSlot]))
			}
			origSlot, nextSlot = origSlot+1, nextSlot+1
		}
	}
	out := proto.CloneOf(req)
	out.Ops, out.SlotMeta = newOps, newMeta
	for i, s := range out.OutputSlots {
		out.OutputSlots[i] = slotMap[s]
	}
	return out, true
}

func emitHoistedLoop(
	op *pb.FunctionOp, plan *whileLoopLICMPlan, slotMap []uint32, nextSlot uint32, hasOuterMeta bool,
) ([]*pb.FunctionOp, []*pb.SlotMeta, uint32, bool) {
	wl, body := op.GetWhileLoop(), op.GetWhileLoop().GetBody()
	nCarried := uint32(len(wl.GetCarriedSlots()))
	hoistMap := make(map[uint32]uint32, plan.hoistCount)
	var extraMeta, metaSrc []*pb.SlotMeta
	if hasOuterMeta {
		metaSrc = body.GetSlotMeta()
	}
	emitted, nextSlot, ok := remapFilteredOps(
		body.GetOps(), body.GetNumInputs(), nextSlot, plan.hoistOps, false, metaSrc, &extraMeta, hoistMap,
		func(s *uint32) bool {
			if *s < body.GetNumInputs() {
				if *s < nCarried {
					return false
				}
				*s = slotMap[wl.GetInvariantSlots()[*s-nCarried]]
				return true
			}
			mapped, ok := hoistMap[*s]
			*s = mapped
			return ok
		},
	)
	if !ok {
		return nil, nil, 0, false
	}
	loopOp := proto.CloneOf(op)
	newWL := loopOp.GetWhileLoop()
	for k, s := range newWL.CarriedSlots {
		newWL.CarriedSlots[k] = slotMap[s]
	}
	newWL.InvariantSlots = make([]uint32, 0, len(plan.keptInv)+len(plan.boundarySlots))
	for _, j := range plan.keptInv {
		newWL.InvariantSlots = append(newWL.InvariantSlots, slotMap[wl.GetInvariantSlots()[j]])
	}
	for _, bs := range plan.boundarySlots {
		newWL.InvariantSlots = append(newWL.InvariantSlots, hoistMap[bs])
	}
	if newWL.Cond, ok = rebuildLICMSubgraph(wl.GetCond(), body, nCarried, plan, nil); !ok {
		return nil, nil, 0, false
	}
	if newWL.Body, ok = rebuildLICMSubgraph(body, body, nCarried, plan, plan.hoistOps); !ok {
		return nil, nil, 0, false
	}
	return append(emitted, loopOp), extraMeta, nextSlot, true
}

func rebuildLICMSubgraph(
	sub, body *pb.FunctionSubgraph, nCarried uint32, plan *whileLoopLICMPlan, skipOps []bool,
) (*pb.FunctionSubgraph, bool) {
	newInputs := nCarried + uint32(len(plan.keptInv)+len(plan.boundarySlots))
	slotMap := make(map[uint32]uint32, int(newInputs)+len(sub.GetOps()))
	for k := range nCarried {
		slotMap[k] = k
	}
	for pos, oldJ := range plan.keptInv {
		slotMap[nCarried+uint32(oldJ)] = nCarried + uint32(pos)
	}
	if skipOps != nil {
		for pos, bs := range plan.boundarySlots {
			slotMap[bs] = nCarried + uint32(len(plan.keptInv)+pos)
		}
	}
	var newMeta []*pb.SlotMeta
	if len(sub.GetSlotMeta()) > 0 {
		newMeta = appendClonedMeta(nil, sub.GetSlotMeta()[:nCarried])
		for _, oldJ := range plan.keptInv {
			newMeta = append(newMeta, proto.CloneOf(sub.GetSlotMeta()[nCarried+uint32(oldJ)]))
		}
		for _, bs := range plan.boundarySlots {
			newMeta = append(newMeta, proto.CloneOf(body.GetSlotMeta()[bs]))
		}
	}
	newOps, _, ok := remapFilteredOps(
		sub.GetOps(), sub.GetNumInputs(), newInputs, skipOps, true, sub.GetSlotMeta(), &newMeta, slotMap,
		func(s *uint32) bool { mapped, ok := slotMap[*s]; *s = mapped; return ok },
	)
	if !ok {
		return nil, false
	}
	out := proto.CloneOf(sub)
	out.NumInputs, out.Ops, out.SlotMeta = newInputs, newOps, newMeta
	for idx, s := range out.OutputSlots {
		mapped, ok := slotMap[s]
		if !ok {
			return nil, false
		}
		out.OutputSlots[idx] = mapped
	}
	return out, true
}

func remapFilteredOps(
	ops []*pb.FunctionOp, origSlot, nextSlot uint32, filter []bool, skipMatches bool,
	srcMeta []*pb.SlotMeta, dstMeta *[]*pb.SlotMeta, outMap map[uint32]uint32, remap func(*uint32) bool,
) ([]*pb.FunctionOp, uint32, bool) {
	out := make([]*pb.FunctionOp, 0, len(ops))
	for idx, op := range ops {
		nOut, ok := opOutputCount(op)
		if !ok {
			return nil, 0, false
		}
		if filter != nil && filter[idx] == skipMatches {
			origSlot += uint32(nOut)
			continue
		}
		cloned := proto.CloneOf(op)
		if !visitOpValueSlots(cloned, remap) {
			return nil, 0, false
		}
		out = append(out, cloned)
		for range nOut {
			outMap[origSlot] = nextSlot
			if len(srcMeta) > 0 {
				*dstMeta = append(*dstMeta, proto.CloneOf(srcMeta[origSlot]))
			}
			origSlot, nextSlot = origSlot+1, nextSlot+1
		}
	}
	return out, nextSlot, true
}

func appendClonedMeta(dst, src []*pb.SlotMeta) []*pb.SlotMeta {
	for _, m := range src {
		dst = append(dst, proto.CloneOf(m))
	}
	return dst
}
