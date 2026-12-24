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
	whileLoopBufferDonationRuleName = "while_loop_buffer_donation"
	maxWhileLoopSubgraphDepth       = 16
	// maxLoopDonationSlots bounds total SSA slots allocated across a request
	// and all nested while_loop subgraphs so malformed requests cannot OOM the router.
	maxLoopDonationSlots = 1 << 18
)

type loopUpdateSpec struct {
	// inplaceOp is the in-place ATen operator name replacing the functional update.
	inplaceOp string
	// argNames lists the ATen schema parameter names in positional order.
	argNames []string
	// requiredArgs is the number of leading argNames that must be present.
	requiredArgs int
	// checkArgs validates non-self argument kinds against the ATen schema.
	checkArgs func([]*pb.OpArg) bool
}

func checkDimIndexTensorArgs(b []*pb.OpArg) bool {
	return isKind[*pb.OpArg_IntVal](b[1]) && isKind[*pb.OpArg_ValueSlot](b[2]) && isKind[*pb.OpArg_ValueSlot](b[3])
}

var (
	loopBufferUpdateSpecs = map[string]loopUpdateSpec{
		"aten.index_copy.default": {"aten.index_copy_.default", []string{"self", "dim", "index", "source"}, 4, checkDimIndexTensorArgs},
		"aten.index_put.default": {"aten.index_put_.default", []string{"self", "indices", "values", "accumulate"}, 3, func(b []*pb.OpArg) bool {
			return isKind[*pb.OpArg_SequenceVal](b[1]) && isKind[*pb.OpArg_ValueSlot](b[2]) && (b[3] == nil || isKind[*pb.OpArg_BoolVal](b[3]))
		}},
		"aten.scatter.src": {"aten.scatter_.src", []string{"self", "dim", "index", "src"}, 4, checkDimIndexTensorArgs},
		"aten.scatter.value": {"aten.scatter_.value", []string{"self", "dim", "index", "value"}, 4, func(b []*pb.OpArg) bool {
			return isKind[*pb.OpArg_IntVal](b[1]) && isKind[*pb.OpArg_ValueSlot](b[2]) &&
				(isKind[*pb.OpArg_IntVal](b[3]) || isKind[*pb.OpArg_FloatVal](b[3]) || isKind[*pb.OpArg_BoolVal](b[3]))
		}},
	}

	// emptyAllocOps lists uninitialized factory ops that always return fresh,
	// dense, non-aliasing storage without mutating any inputs.
	emptyAllocOps = map[string]bool{
		"aten.empty.memory_format": true, "aten.empty_like.default": true, "aten.new_empty.default": true,
	}
)

type loopOpInfo struct {
	// op is the protobuf FunctionOp at this index.
	op *pb.FunctionOp
	// outputs lists the consecutive value slot indices produced by op.
	outputs []uint32
	// cond holds the validated condition subgraph when op is a WhileLoopOp.
	cond *loopGraph
	// body holds the validated body subgraph when op is a WhileLoopOp.
	body *loopGraph
}

type loopGraph struct {
	// ops holds per-op SSA metadata in execution order.
	ops []loopOpInfo
	// outputSlots lists the value slot indices returned by this graph.
	outputSlots []uint32
	// slots stores per-slot producer index, consumer op indices, and output count.
	slots []ssaSlotInfo
	// slotMeta stores optional per-slot shape and dtype metadata from the request.
	slotMeta []*pb.SlotMeta
}

func (g *loopGraph) meta(slot uint32) *pb.SlotMeta {
	if int(slot) >= len(g.slotMeta) {
		return nil
	}
	return g.slotMeta[slot]
}

type loopDonationPlan struct {
	// loopIdx is the index of the WhileLoopOp in the enclosing graph.
	loopIdx int
	// bodyOps maps body op indices to their replacement in-place op names.
	bodyOps map[int]string
	// nested holds planned donations for WhileLoopOps inside this loop's body.
	nested []loopDonationPlan
}

// donateWhileLoopBuffers rewrites functional carried-buffer updates inside CUDA
// while_loop bodies into in-place updates whenever unique buffer ownership and
// non-aliasing can be proved. It returns req untouched on any validation error
// or when no carried buffer qualifies for donation.
//
// This pass stays in plain Go instead of a +ssa:rule struct because it inspects
// whole-graph WhileLoopOp subgraphs recursively and proves arbitrary-depth
// ownership and alias safety across variadic carried buffers.
func donateWhileLoopBuffers(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	if req == nil || len(req.GetOps()) == 0 || slices.Contains(req.GetBoundInputHandles(), 0) {
		return req, 0
	}
	provCount, ok := validateProvenanceTable(req.GetProvenance())
	if !ok {
		return req, 0
	}
	totalInputs := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	slotBudget := int64(maxLoopDonationSlots)
	root, ok := buildLoopGraph(totalInputs, req.GetOps(), req.GetOutputSlots(), req.GetSlotMeta(), provCount, 0, &slotBudget)
	if !ok {
		return req, 0
	}
	plans, count := planLoopDonations(root)
	if count == 0 {
		return req, 0
	}
	out := proto.CloneOf(req)
	applyLoopDonations(out.GetOps(), plans)
	return out, count
}

func computeLoopOpSlots(totalInputs int64, ops []*pb.FunctionOp, slotMeta []*pb.SlotMeta, provCount uint32, slotBudget *int64) ([]uint32, []int, int64, bool) {
	limit := *slotBudget
	if len(slotMeta) > 0 && int64(len(slotMeta)) < limit {
		limit = int64(len(slotMeta))
	}
	if totalInputs < 0 || totalInputs > limit || int64(len(ops)) > limit-totalInputs {
		return nil, nil, 0, false
	}
	total := totalInputs
	starts, counts := make([]uint32, len(ops)), make([]int, len(ops))
	for i, op := range ops {
		if op == nil || op.GetProvenanceId() > provCount {
			return nil, nil, 0, false
		}
		starts[i] = uint32(total)
		var nOut int64
		if wl := op.GetWhileLoop(); wl != nil {
			nCarried := len(wl.GetCarriedSlots())
			if op.GetOp() != "" || len(op.GetArgs()) > 0 || len(op.GetKwargs()) > 0 ||
				wl.GetCond() == nil || wl.GetBody() == nil || nCarried == 0 ||
				(op.GetUnpackOutputs() != 0 && int(op.GetUnpackOutputs()) != nCarried) {
				return nil, nil, 0, false
			}
			nOut = int64(nCarried)
		} else if op.GetOp() == "" {
			return nil, nil, 0, false
		} else {
			nOut = max(int64(op.GetUnpackOutputs()), 1)
		}
		if nOut > limit-total {
			return nil, nil, 0, false
		}
		counts[i] = int(nOut)
		total += nOut
	}
	if len(slotMeta) > 0 && int64(len(slotMeta)) != total {
		return nil, nil, 0, false
	}
	*slotBudget -= total
	return starts, counts, total, true
}

func buildLoopGraph(totalInputs int64, ops []*pb.FunctionOp, outputSlots []uint32, slotMeta []*pb.SlotMeta, provCount uint32, depth int, slotBudget *int64) (*loopGraph, bool) {
	if depth > maxWhileLoopSubgraphDepth {
		return nil, false
	}
	opStarts, opCounts, total, ok := computeLoopOpSlots(totalInputs, ops, slotMeta, provCount, slotBudget)
	if !ok {
		return nil, false
	}
	g := &loopGraph{ops: make([]loopOpInfo, len(ops)), outputSlots: outputSlots, slots: make([]ssaSlotInfo, int(total)), slotMeta: slotMeta}
	for i := range g.slots {
		g.slots[i].producer = -1
	}
	for i, op := range ops {
		limit := opStarts[i]
		info := loopOpInfo{op: op, outputs: make([]uint32, opCounts[i])}
		if wl := op.GetWhileLoop(); wl != nil {
			condGraph, bodyGraph, ok := buildWhileLoopNode(g, i, limit, wl, provCount, depth, slotBudget)
			if !ok {
				return nil, false
			}
			info.cond, info.body = condGraph, bodyGraph
		} else {
			inSlots, ok := collectOpValueSlots(op, limit)
			if !ok {
				return nil, false
			}
			for _, s := range inSlots {
				g.slots[s].uses = append(g.slots[s].uses, i)
			}
		}
		for k := range opCounts[i] {
			slot := limit + uint32(k)
			info.outputs[k] = slot
			g.slots[slot].producer = i
		}
		g.ops[i] = info
	}
	for _, s := range outputSlots {
		if int64(s) >= total {
			return nil, false
		}
		g.slots[s].outputCount++
	}
	return g, true
}

func buildWhileLoopNode(g *loopGraph, opIdx int, limit uint32, wl *pb.WhileLoopOp, provCount uint32, depth int, slotBudget *int64) (*loopGraph, *loopGraph, bool) {
	seen := make(map[uint32]bool, len(wl.GetCarriedSlots())+len(wl.GetInvariantSlots()))
	for _, slots := range [][]uint32{wl.GetCarriedSlots(), wl.GetInvariantSlots()} {
		for _, s := range slots {
			if s >= limit {
				return nil, nil, false
			}
			if !seen[s] {
				seen[s] = true
				g.slots[s].uses = append(g.slots[s].uses, opIdx)
			}
		}
	}
	expectedInputs := int64(len(wl.GetCarriedSlots())) + int64(len(wl.GetInvariantSlots()))
	cond, body := wl.GetCond(), wl.GetBody()
	if int64(cond.GetNumInputs()) != expectedInputs || len(cond.GetOutputSlots()) != 1 ||
		int64(body.GetNumInputs()) != expectedInputs || len(body.GetOutputSlots()) != len(wl.GetCarriedSlots()) {
		return nil, nil, false
	}
	condGraph, ok := buildLoopGraph(expectedInputs, cond.GetOps(), cond.GetOutputSlots(), cond.GetSlotMeta(), provCount, depth+1, slotBudget)
	if !ok {
		return nil, nil, false
	}
	bodyGraph, ok := buildLoopGraph(expectedInputs, body.GetOps(), body.GetOutputSlots(), body.GetSlotMeta(), provCount, depth+1, slotBudget)
	if !ok {
		return nil, nil, false
	}
	return condGraph, bodyGraph, true
}

func planLoopDonations(g *loopGraph) ([]loopDonationPlan, int) {
	var plans []loopDonationPlan
	total := 0
	for i := range g.ops {
		wl := g.ops[i].op.GetWhileLoop()
		if wl == nil {
			continue
		}
		body := g.ops[i].body
		var bodyOps map[int]string
		for k := range wl.GetCarriedSlots() {
			if !canDonateCarriedSlot(g, i, k) {
				continue
			}
			updIdx, inplaceOp, ok := findDonatableBodyUpdate(body, uint32(k))
			if !ok {
				continue
			}
			if bodyOps == nil {
				bodyOps = make(map[int]string)
			}
			bodyOps[updIdx] = inplaceOp
			total++
		}
		nested, nestedCount := planLoopDonations(body)
		total += nestedCount
		if len(bodyOps) > 0 || len(nested) > 0 {
			plans = append(plans, loopDonationPlan{loopIdx: i, bodyOps: bodyOps, nested: nested})
		}
	}
	return plans, total
}

func applyLoopDonations(ops []*pb.FunctionOp, plans []loopDonationPlan) {
	for _, plan := range plans {
		bodyOps := ops[plan.loopIdx].GetWhileLoop().GetBody().GetOps()
		for opIdx, inplaceOp := range plan.bodyOps {
			bodyOps[opIdx].Op = inplaceOp
		}
		if len(plan.nested) > 0 {
			applyLoopDonations(bodyOps, plan.nested)
		}
	}
}

// collectAliases computes the transitive alias closure of root through pure
// may-alias ops. allowSlot validates each aliased slot, and visitUse returns
// (follow, ok) for each consumer op of an aliased slot.
func (g *loopGraph) collectAliases(root uint32, allowSlot func(uint32) bool, visitUse func(useIdx int, s uint32, op *pb.FunctionOp) (bool, bool)) (map[uint32]bool, bool) {
	aliases := map[uint32]bool{root: true}
	for queue := []uint32{root}; len(queue) > 0; {
		s := queue[0]
		queue = queue[1:]
		if allowSlot != nil && !allowSlot(s) {
			return nil, false
		}
		for _, useIdx := range g.slots[s].uses {
			useOp := g.ops[useIdx].op
			follow, ok := visitUse(useIdx, s, useOp)
			if !ok {
				return nil, false
			}
			if follow && isMayAliasOp(useOp) {
				for _, out := range g.ops[useIdx].outputs {
					if !aliases[out] {
						aliases[out] = true
						queue = append(queue, out)
					}
				}
			}
		}
	}
	return aliases, true
}

// walkAliases computes the transitive alias closure of root through pure
// may-alias ops. Every aliased slot must satisfy allowSlot. When stopIdx >= 0,
// uses after stopIdx fail and only root itself may appear at stopIdx.
func (g *loopGraph) walkAliases(root uint32, stopIdx int, allowSlot func(uint32) bool) (map[uint32]bool, bool) {
	return g.collectAliases(root, allowSlot, func(useIdx int, s uint32, useOp *pb.FunctionOp) (bool, bool) {
		if stopIdx >= 0 {
			if useIdx > stopIdx || (useIdx == stopIdx && s != root) {
				return false, false
			}
			if useIdx == stopIdx {
				return false, true
			}
		}
		return true, isPureOp(useOp)
	})
}

func isFreshAllocOp(op *pb.FunctionOp) bool {
	if op == nil || op.GetWhileLoop() != nil || op.GetUnpackOutputs() != 0 ||
		slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" }) {
		return false
	}
	return emptyAllocOps[op.GetOp()] || (isPureOp(op) && !isMayAliasOp(op))
}

func canDonateCarriedSlot(outer *loopGraph, loopIdx, k int) bool {
	wl := outer.ops[loopIdx].op.GetWhileLoop()
	root := wl.GetCarriedSlots()[k]
	if prodIdx := outer.slots[root].producer; prodIdx < 0 || !isFreshAllocOp(outer.ops[prodIdx].op) ||
		slices.Contains(wl.GetInvariantSlots(), root) {
		return false
	}
	for j, cs := range wl.GetCarriedSlots() {
		if cs == root && j != k {
			return false
		}
	}
	_, ok := outer.walkAliases(root, loopIdx, func(s uint32) bool { return outer.slots[s].outputCount == 0 })
	return ok
}

func findDonatableBodyUpdate(body *loopGraph, k uint32) (int, string, bool) {
	outSlot := body.outputSlots[k]
	updIdx := body.slots[outSlot].producer
	if updIdx < 0 {
		return 0, "", false
	}
	updOp := body.ops[updIdx].op
	spec, ok := loopBufferUpdateSpecs[updOp.GetOp()]
	if !ok {
		return 0, "", false
	}
	bound, ok := bindOpArgs(updOp, spec.argNames...)
	if !ok || slices.Contains(bound[:spec.requiredArgs], nil) {
		return 0, "", false
	}
	selfArg, ok := bound[0].GetKind().(*pb.OpArg_ValueSlot)
	if !ok || selfArg.ValueSlot != k || !spec.checkArgs(bound) {
		return 0, "", false
	}
	preAliases, ok := body.walkAliases(k, updIdx, func(s uint32) bool { return body.slots[s].outputCount == 0 })
	if !ok || slices.ContainsFunc(bound[1:], func(arg *pb.OpArg) bool {
		return !visitOpArgSlots(arg, func(s *uint32) bool { return !preAliases[*s] })
	}) {
		return 0, "", false
	}
	_, ok = body.walkAliases(outSlot, -1, func(s uint32) bool {
		for j, o := range body.outputSlots {
			if o == s && uint32(j) != k {
				return false
			}
		}
		return true
	})
	if !ok {
		return 0, "", false
	}
	return updIdx, spec.inplaceOp, true
}
