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
	"fmt"
	"maps"
	"math"
	"slices"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// TPAllReduceSumOp is the logical tensor-parallel sum collective op emitted
// after each row-parallel matmul.
const TPAllReduceSumOp = "vxpu.tp_all_reduce_sum.default"

var (
	tpUnaryOps = map[string]bool{"aten.silu.default": true, "aten.gelu.default": true, "aten.relu.default": true, "aten.contiguous.default": true}
	tpViewOps  = map[string]bool{"aten.view.default": true, "aten.reshape.default": true, "aten._unsafe_view.default": true}
)

// WeightShardSpec describes how a bound input weight is replicated or
// partitioned evenly across tensor-parallel ranks.
type WeightShardSpec struct {
	// Handle is the bound input tensor handle from DefineFunctionRequest.BoundInputHandles.
	Handle uint64
	// Sharded reports whether the weight is partitioned across ranks rather than replicated.
	Sharded bool
	// Dim is the partitioned tensor dimension when Sharded is true.
	Dim int
	// RankShapes lists each rank's local tensor shape in rank order.
	RankShapes [][]int64
}

// TPShardedPlan holds per-rank sharded DefineFunctionRequests and the bound
// weight sharding manifest produced by ShardDefineFunctionTP.
type TPShardedPlan struct {
	// WorldSize is the number of tensor-parallel ranks.
	WorldSize int
	// RankRequests holds one sharded DefineFunctionRequest per rank in rank order.
	RankRequests []*pb.DefineFunctionRequest
	// WeightShards describes how each bound input handle is replicated or sharded,
	// aligned with DefineFunctionRequest.BoundInputHandles.
	WeightShards []WeightShardSpec
	// ShardedBlocks is the number of Megatron-style column-to-row blocks sharded.
	ShardedBlocks int
}

type tpLinear struct {
	node, lhs, rhs, rawW, bias uint32
	wChain                     []uint32
	hasRawW, hasBias           bool
	k                          int64
}

type tpSlotDim struct {
	slot uint32
	dim  int
}

type tpGraphPlan struct {
	g          *ssaGraph
	slotDim    map[uint32]int
	rowLinears map[int]tpLinear
	loopPlans  map[int]*tpLoopPlan
	weightUses map[uint32]map[int]bool
	blocks     int
	lastErr    error
}

type tpLoopPlan struct {
	body     *tpGraphPlan
	condUsed map[uint32]bool
}

// ShardDefineFunctionTP partitions Megatron-style column-parallel to
// row-parallel linear blocks across worldSize ranks in the request and any
// nested WhileLoopOp body subgraphs, inserts vxpu.tp_all_reduce_sum.default
// after each row-parallel matmul, and returns per-rank requests with a
// bound-weight sharding manifest.
func ShardDefineFunctionTP(req *pb.DefineFunctionRequest, worldSize int) (*TPShardedPlan, error) {
	if worldSize < 2 || req == nil {
		return nil, fmt.Errorf("tp shard: requires world_size >= 2 and a non-nil request")
	}
	plan, err := analyzeTPGraph(req, nil, worldSize, 0)
	if err != nil {
		return nil, err
	}
	if plan.blocks == 0 {
		if plan.lastErr != nil {
			return nil, plan.lastErr
		}
		return nil, fmt.Errorf("tp shard: no shardable Megatron TP blocks found")
	}
	specs, err := buildWeightShardSpecs(plan.g, worldSize, plan.slotDim)
	if err != nil {
		return nil, err
	}
	baseReq, err := buildTPRankRequest(plan, worldSize, plan.slotDim)
	if err != nil {
		return nil, err
	}
	ranks := make([]*pb.DefineFunctionRequest, worldSize)
	for r := range ranks {
		ranks[r] = proto.CloneOf(baseReq)
	}
	return &TPShardedPlan{WorldSize: worldSize, RankRequests: ranks, WeightShards: specs, ShardedBlocks: plan.blocks}, nil
}

func analyzeTPGraph(req *pb.DefineFunctionRequest, boundInputs map[uint32]uint64, worldSize, depth int) (*tpGraphPlan, error) {
	if depth > maxSubgraphDepth {
		return nil, fmt.Errorf("tp shard: while_loop nesting exceeds %d", maxSubgraphDepth)
	}
	g, ok := newSSAGraph(req)
	if !ok || (depth == 0 && len(g.boundInputs) == 0) {
		return nil, fmt.Errorf("tp shard: invalid SSA graph or missing bound weights")
	}
	if depth > 0 {
		g.boundInputs = boundInputs
	}
	hasLoop := hasWhileLoop(req.GetOps())
	var outerBound *outerBoundProvenance
	if hasLoop && len(g.boundInputs) > 0 {
		if outerBound = analyzeOuterBoundHandles(req, g.boundInputs, depth); outerBound == nil {
			return nil, fmt.Errorf("tp shard: invalid while_loop bound weight provenance")
		}
	}
	plan := &tpGraphPlan{
		g: g, slotDim: map[uint32]int{}, rowLinears: map[int]tpLinear{},
		loopPlans: map[int]*tpLoopPlan{}, weightUses: map[uint32]map[int]bool{},
	}
	linears := map[int]tpLinear{}
	for i := range g.nodes {
		if g.nodes[i].op.GetWhileLoop() != nil {
			continue
		}
		rl, ok := parseTPLinear(g, &g.nodes[i], hasLoop, outerBound)
		if !ok {
			continue
		}
		blockSlots, blockCols, err := traceTPBlock(g, linears, rl, worldSize, plan.slotDim, hasLoop, outerBound)
		if err != nil {
			plan.lastErr = err
		}
		if err == nil && len(blockCols) > 0 {
			commitTPWeights(g, plan.slotDim, plan.weightUses, blockSlots, rl, blockCols)
			plan.rowLinears[i], plan.blocks = rl, plan.blocks+1
			for ci := range blockCols {
				delete(linears, ci)
			}
			continue
		}
		linears[i] = rl
	}
	if !hasLoop {
		return plan, nil
	}
	if err := analyzeTPWhileLoops(plan, outerBound, worldSize, depth); err != nil {
		return nil, err
	}
	for s, dim := range plan.slotDim {
		if s < g.numInputs {
			if err := plan.checkShardedInput(s, dim); err != nil {
				return nil, err
			}
		}
	}
	return plan, nil
}

func analyzeTPWhileLoops(plan *tpGraphPlan, outerBound *outerBoundProvenance, worldSize, depth int) error {
	g, provCount := plan.g, uint32(len(plan.g.req.GetProvenance().GetEntries()))
	for i := range g.nodes {
		wl := g.nodes[i].op.GetWhileLoop()
		if wl == nil {
			continue
		}
		if wl.GetSpeculation() != nil {
			return fmt.Errorf("tp shard: speculative while_loop is not supported")
		}
		nCarried := len(wl.GetCarriedSlots())
		expectedInputs := uint32(nCarried + len(wl.GetInvariantSlots()))
		cond, body := wl.GetCond(), wl.GetBody()
		condUsed, ok := inspectCondSubgraph(cond, expectedInputs, provCount)
		if !ok || body.GetNumInputs() != expectedInputs || len(body.GetOutputSlots()) != nCarried {
			return fmt.Errorf("tp shard: invalid while_loop subgraph signature")
		}
		childBound := make(map[uint32]uint64)
		for j, os := range wl.GetInvariantSlots() {
			if h := g.boundInputs[os]; h != 0 && (outerBound == nil || !outerBound.tainted[h]) {
				childBound[uint32(nCarried+j)] = h
			}
		}
		bodyReq := &pb.DefineFunctionRequest{
			NumInputs: body.GetNumInputs(), Ops: body.GetOps(),
			OutputSlots: body.GetOutputSlots(), SlotMeta: body.GetSlotMeta(), Provenance: g.req.GetProvenance(),
		}
		bodyPlan, err := analyzeTPGraph(bodyReq, childBound, worldSize, depth+1)
		if err != nil {
			return err
		}
		if bodyPlan.blocks == 0 && bodyPlan.lastErr != nil && plan.lastErr == nil {
			plan.lastErr = bodyPlan.lastErr
		}
		for j, os := range wl.GetInvariantSlots() {
			bodyDim, ok := bodyPlan.slotDim[uint32(nCarried+j)]
			if !ok {
				continue
			}
			if prev, exists := plan.slotDim[os]; exists && prev != bodyDim {
				return fmt.Errorf("tp shard: invariant weight slot %d has conflicting shard dims %d and %d", os, prev, bodyDim)
			}
			plan.slotDim[os] = bodyDim
		}
		plan.loopPlans[i], plan.blocks = &tpLoopPlan{body: bodyPlan, condUsed: condUsed}, plan.blocks+bodyPlan.blocks
	}
	return nil
}

func inspectCondSubgraph(cond *pb.FunctionSubgraph, expectedInputs, provCount uint32) (map[uint32]bool, bool) {
	if cond == nil || cond.GetNumInputs() != expectedInputs || len(cond.GetOutputSlots()) != 1 {
		return nil, false
	}
	used, total := map[uint32]bool{}, int64(expectedInputs)
	for _, op := range cond.GetOps() {
		outCount, ok := opOutputCount(op)
		if !ok || op.GetProvenanceId() > provCount || outCount > math.MaxUint32-total {
			return nil, false
		}
		inputs, ok := collectOpValueSlots(op, uint32(total))
		if !ok {
			return nil, false
		}
		for _, in := range inputs {
			if in < expectedInputs {
				used[in] = true
			}
		}
		total += outCount
	}
	out := cond.GetOutputSlots()[0]
	if (len(cond.GetSlotMeta()) > 0 && int64(len(cond.GetSlotMeta())) != total) || int64(out) >= total {
		return nil, false
	}
	if out < expectedInputs {
		used[out] = true
	}
	return used, true
}

func (p *tpGraphPlan) checkShardedInput(s uint32, dim int) error {
	if p.g.isGraphOutput(s) {
		return fmt.Errorf("tp shard: weight slot %d escapes as graph output", s)
	}
	if prev, ok := p.slotDim[s]; ok && prev != dim {
		return fmt.Errorf("tp shard: weight slot %d has conflicting shard dims %d and %d", s, prev, dim)
	}
	for _, u := range p.g.uses(s) {
		wl := u.op.GetWhileLoop()
		if wl == nil {
			if !p.weightUses[s][u.idx] {
				return fmt.Errorf("tp shard: weight slot %d is used outside sharded block", s)
			}
			continue
		}
		if slices.Contains(wl.GetCarriedSlots(), s) {
			return fmt.Errorf("tp shard: carried loop state slot %d conflicts with sharded dim %d", s, dim)
		}
		lp, nCarried := p.loopPlans[u.idx], len(wl.GetCarriedSlots())
		for j, inv := range wl.GetInvariantSlots() {
			if inv != s {
				continue
			}
			loc := uint32(nCarried + j)
			if lp.condUsed[loc] {
				return fmt.Errorf("tp shard: while_loop cond reads sharded invariant slot %d", s)
			}
			if !sameValidShape(p.g.meta(s), lp.body.g.meta(loc), true) ||
				(len(wl.GetCond().GetSlotMeta()) > 0 && !sameValidShape(p.g.meta(s), wl.GetCond().GetSlotMeta()[loc], true)) {
				return fmt.Errorf("tp shard: invariant weight slot %d shape mismatch across while_loop boundary", s)
			}
			if err := lp.body.checkShardedInput(loc, dim); err != nil {
				return err
			}
		}
	}
	return nil
}

func isShardableBound(g *ssaGraph, s uint32, allowWhileLoopUses bool, outerBound *outerBoundProvenance) bool {
	if g.boundInputs[s] == 0 || g.isGraphOutput(s) {
		return false
	}
	if !allowWhileLoopUses {
		return g.useCount(s) == 1 && !isMutatedPath(g, []uint32{s})
	}
	if outerBound == nil || outerBound.tainted[g.boundInputs[s]] {
		return false
	}
	nonLoopUses := 0
	for _, u := range g.uses(s) {
		if u.op.GetWhileLoop() == nil {
			nonLoopUses++
		}
	}
	return nonLoopUses == 1
}

func parseTPLinear(g *ssaGraph, n *ssaNode, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (tpLinear, bool) {
	mem, _, k, _, ok := parseHorizontalMM(g, n)
	if !ok {
		return tpLinear{}, false
	}
	var lhs uint32
	if mem.hasBias {
		_, lhs, _, _ = matchUnitAddMM(n.op)
	} else {
		lhs = n.op.GetArgs()[0].GetValueSlot()
	}
	lin := tpLinear{node: uint32(n.idx), lhs: lhs, rhs: mem.wSlot, bias: mem.biasSlot, hasBias: mem.hasBias, k: k}
	if !mem.hasRawWeight {
		return lin, lin.lhs != mem.wSlot && isShardableBound(g, mem.wSlot, allowWhileLoopUses, outerBound)
	}
	for cur := mem.wSlot; cur != mem.rawWeight; {
		src, ok := firstSlotArg(g.producer(cur).op)
		if !ok || g.isGraphOutput(cur) || g.useCount(cur) != 1 {
			return tpLinear{}, false
		}
		lin.wChain, cur = append(lin.wChain, cur), src
	}
	lin.rawW, lin.hasRawW = mem.rawWeight, true
	return lin, lin.lhs != mem.rawWeight && isShardableBound(g, mem.rawWeight, allowWhileLoopUses, outerBound)
}

func traceTPBlock(g *ssaGraph, linears map[int]tpLinear, rl tpLinear, worldSize int, globalSlots map[uint32]int, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (map[uint32]int, map[int]tpLinear, error) {
	if rl.k%int64(worldSize) != 0 {
		return nil, nil, fmt.Errorf("tp shard: hidden dim %d not divisible by %d", rl.k, worldSize)
	}
	blockSlots, blockCols, blockNodes := map[uint32]int{rl.lhs: 1}, map[int]tpLinear{}, map[int]bool{int(rl.node): true}
	var repInputs []uint32
	if rl.hasBias {
		repInputs = append(repInputs, rl.bias)
	}
	for q := []tpSlotDim{{rl.lhs, 1}}; len(q) > 0; q = q[1:] {
		cur := q[0]
		m, prod := g.meta(cur.slot), g.producer(cur.slot)
		if m == nil || cur.dim < 0 || cur.dim >= len(m.GetShape()) || m.GetShape()[cur.dim] <= 0 {
			return nil, nil, nil
		}
		if m.GetShape()[cur.dim]%int64(worldSize) != 0 {
			return nil, nil, fmt.Errorf("tp shard: dim %d not divisible by %d", m.GetShape()[cur.dim], worldSize)
		}
		if _, taken := globalSlots[cur.slot]; taken || cur.slot < g.numInputs || prod == nil || !prod.pure || prod.op.GetUnpackOutputs() != 0 || len(prod.outputs) != 1 {
			return nil, nil, nil
		}
		if cl, ok := linears[prod.idx]; ok {
			if cur.dim != 1 || (cl.hasBias && (cl.lhs == cl.bias || !isShardableBound(g, cl.bias, allowWhileLoopUses, outerBound))) {
				return nil, nil, nil
			}
			blockCols[prod.idx], blockNodes[prod.idx], repInputs = cl, true, append(repInputs, cl.lhs)
			continue
		}
		next, reps, err := stepTPBackward(g, prod, cur.dim, worldSize)
		if err != nil || len(next) == 0 {
			return nil, nil, err
		}
		blockNodes[prod.idx], repInputs = true, append(repInputs, reps...)
		for _, sd := range next {
			if prev, seen := blockSlots[sd.slot]; seen {
				if prev != sd.dim {
					return nil, nil, nil
				}
				continue
			}
			blockSlots[sd.slot], q = sd.dim, append(q, sd)
		}
	}
	if !tpBlockClosed(g, blockSlots, blockNodes, repInputs, globalSlots) {
		return nil, nil, nil
	}
	return blockSlots, blockCols, nil
}

func tpBlockClosed(g *ssaGraph, blockSlots map[uint32]int, blockNodes map[int]bool, repInputs []uint32, globalSlots map[uint32]int) bool {
	for s := range blockSlots {
		if g.isGraphOutput(s) || slices.ContainsFunc(g.uses(s), func(u *ssaNode) bool { return !blockNodes[u.idx] }) {
			return false
		}
	}
	return !slices.ContainsFunc(repInputs, func(s uint32) bool {
		_, inBlock := blockSlots[s]
		_, inGlobal := globalSlots[s]
		return inBlock || inGlobal
	})
}

func stepTPBackward(g *ssaGraph, n *ssaNode, outDim, worldSize int) ([]tpSlotDim, []uint32, error) {
	outS, args, op := g.meta(n.outputs[0]).GetShape(), n.op.GetArgs(), n.op.GetOp()
	switch {
	case tpUnaryOps[op]:
		if src, ok := firstSlotArg(n.op); ok && len(n.inputs) == 1 && sameValidShape(g.meta(src), g.meta(n.outputs[0]), false) {
			return []tpSlotDim{{src, outDim}}, nil, nil
		}
	case op == "aten.mul.Tensor" && len(args) == 2 && len(n.inputs) <= 2 && len(n.op.GetKwargs()) == 0:
		return stepTPBinaryMul(g, args, outS, outDim)
	case op == "aten.transpose.int" && len(args) == 3 && len(n.op.GetKwargs()) == 0:
		src, okS := argSlot(args[0])
		d0, ok0 := argNormDim(args[1], len(outS))
		d1, ok1 := argNormDim(args[2], len(outS))
		if okS && ok0 && ok1 {
			if outDim == d0 {
				outDim = d1
			} else if outDim == d1 {
				outDim = d0
			}
			return []tpSlotDim{{src, outDim}}, nil, nil
		}
	case tpViewOps[op] && len(args) == 2 && len(n.op.GetKwargs()) == 0 && isIntSeqArg(args[1]):
		if src, ok := argSlot(args[0]); ok && g.meta(src) != nil {
			if inDim, ok := viewShardDim(g.meta(src).GetShape(), outS, outDim, worldSize); ok {
				return []tpSlotDim{{src, inDim}}, nil, nil
			}
			return nil, nil, fmt.Errorf("tp shard: view %v -> %v not shard-safe for %d", g.meta(src).GetShape(), outS, worldSize)
		}
	case op == "aten.scaled_dot_product_attention.default":
		return stepTPSDPA(g, n, len(outS), outDim)
	}
	return nil, nil, nil
}

func stepTPBinaryMul(g *ssaGraph, args []*pb.OpArg, outS []int64, outDim int) ([]tpSlotDim, []uint32, error) {
	var sharded []tpSlotDim
	var rep []uint32
	for _, a := range args {
		s, ok := argSlot(a)
		if !ok || g.meta(s) == nil || len(g.meta(s).GetShape()) > len(outS) {
			return nil, nil, nil
		}
		inS := g.meta(s).GetShape()
		if inDim := outDim - (len(outS) - len(inS)); inDim < 0 || inS[inDim] == 1 {
			rep = append(rep, s)
		} else if inS[inDim] == outS[outDim] {
			sharded = append(sharded, tpSlotDim{s, inDim})
		} else {
			return nil, nil, nil
		}
	}
	return sharded, rep, nil
}

func stepTPSDPA(g *ssaGraph, n *ssaNode, outRank, outDim int) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.scaled_dot_product_attention.default", 0, sdpaArgNames...)
	if !ok || outRank != 4 || outDim != 1 || (b[4] != nil && !isZeroArg(b[4])) {
		return nil, nil, nil
	}
	qkv := make([]tpSlotDim, 3)
	for i, a := range b[:3] {
		s, ok := argSlot(a)
		if !ok || !validMeta(g.meta(s), 4) {
			return nil, nil, nil
		}
		qkv[i] = tpSlotDim{s, 1}
	}
	if isNoneArg(b[3]) {
		return qkv, nil, nil
	}
	ms, okM := argSlot(b[3])
	if !okM || g.meta(ms) == nil || (len(g.meta(ms).GetShape()) != 2 && (len(g.meta(ms).GetShape()) != 4 || g.meta(ms).GetShape()[1] != 1)) {
		return nil, nil, nil
	}
	return qkv, []uint32{ms}, nil
}

func viewShardDim(inShape, outShape []int64, outDim, worldSize int) (int, bool) {
	w := int64(worldSize)
	outPre, okP := shapeNumel(outShape[:outDim])
	outTail, okT := shapeNumel(outShape[outDim:])
	if !okP || !okT || outPre <= 0 || outTail <= 0 || outShape[outDim]%w != 0 {
		return -1, false
	}
	for inDim, d := range inShape {
		inPre, ok1 := shapeNumel(inShape[:inDim])
		inTail, ok2 := shapeNumel(inShape[inDim:])
		if d > 0 && d%w == 0 && ok1 && ok2 && inPre == outPre && inTail == outTail {
			return inDim, true
		}
	}
	return -1, false
}

func commitTPWeights(g *ssaGraph, dst map[uint32]int, uses map[uint32]map[int]bool, blockSlots map[uint32]int, rl tpLinear, cols map[int]tpLinear) {
	markUse := func(slot uint32, nodeIdx int) {
		if uses[slot] == nil {
			uses[slot] = map[int]bool{}
		}
		uses[slot][nodeIdx] = true
	}
	assign := func(lin tpLinear, rawDim, rhsDim int) {
		if !lin.hasRawW {
			dst[lin.rhs] = rhsDim
			markUse(lin.rhs, int(lin.node))
			return
		}
		dst[lin.rawW] = rawDim
		markUse(lin.rawW, g.producer(lin.wChain[len(lin.wChain)-1]).idx)
		for _, s := range lin.wChain {
			dst[s] = rhsDim
		}
	}
	maps.Copy(dst, blockSlots)
	assign(rl, 1, 0)
	for _, cl := range cols {
		assign(cl, 0, 1)
		if cl.hasBias {
			dst[cl.bias] = 0
			markUse(cl.bias, int(cl.node))
		}
	}
}

func buildWeightShardSpecs(g *ssaGraph, worldSize int, slotDim map[uint32]int) ([]WeightShardSpec, error) {
	handles, dyn := g.req.GetBoundInputHandles(), g.req.GetNumInputs()
	seen, specs := make(map[uint64]int, len(handles)), make([]WeightShardSpec, len(handles))
	for i, h := range handles {
		slot := dyn + uint32(i)
		dim, sharded := slotDim[slot]
		key := -1
		if sharded {
			key = dim
		}
		if prev, ok := seen[h]; ok && prev != key {
			return nil, fmt.Errorf("tp shard: bound handle %d has conflicting shard dims", h)
		}
		seen[h] = key
		shape, rankShapes := slices.Clone(g.meta(slot).GetShape()), make([][]int64, worldSize)
		if sharded {
			shape[dim] /= int64(worldSize)
		}
		for r := range worldSize {
			rankShapes[r] = slices.Clone(shape)
		}
		specs[i] = WeightShardSpec{Handle: h, Sharded: sharded, Dim: dim, RankShapes: rankShapes}
	}
	return specs, nil
}

func buildTPRankRequest(plan *tpGraphPlan, worldSize int, slotDim map[uint32]int) (*pb.DefineFunctionRequest, error) {
	g := plan.g
	outReq, slotMap := proto.CloneOf(g.req), make([]uint32, len(g.slots))
	outReq.Ops = make([]*pb.FunctionOp, 0, len(g.nodes)+len(plan.rowLinears)*2)
	outReq.SlotMeta = make([]*pb.SlotMeta, 0, len(g.slots)+len(plan.rowLinears)*2)
	shardedMeta := func(slot uint32) *pb.SlotMeta {
		m := proto.CloneOf(g.meta(slot))
		if dim, ok := slotDim[slot]; ok {
			m.Shape[dim] /= int64(worldSize)
		}
		return m
	}
	emit := func(op *pb.FunctionOp, metas ...*pb.SlotMeta) uint32 {
		start := uint32(len(outReq.SlotMeta))
		outReq.Ops, outReq.SlotMeta = append(outReq.Ops, op), append(outReq.SlotMeta, metas...)
		return start
	}
	for i := range int(g.numInputs) {
		slotMap[i], outReq.SlotMeta = uint32(i), append(outReq.SlotMeta, shardedMeta(uint32(i)))
	}
	for i := range g.nodes {
		n := &g.nodes[i]
		if rl, isRow := plan.rowLinears[i]; isRow {
			prov, outMeta := n.op.GetProvenanceId(), g.meta(n.outputs[0])
			out := emit(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{opSlotArg(slotMap[rl.lhs]), opSlotArg(slotMap[rl.rhs])}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			out = emit(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(out)}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			if rl.hasBias {
				out = emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(out), opSlotArg(slotMap[rl.bias])}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			}
			slotMap[n.outputs[0]] = out
			continue
		}
		outs := make([]*pb.SlotMeta, len(n.outputs))
		for j, s := range n.outputs {
			outs[j] = shardedMeta(s)
		}
		var op *pb.FunctionOp
		if lp, isLoop := plan.loopPlans[i]; isLoop {
			var err error
			op, err = buildTPWhileLoopOp(n.op, lp, slotMap, slotDim, worldSize)
			if err != nil {
				return nil, err
			}
		} else {
			op = cloneShardedOp(n, slotMap, slotDim, worldSize)
		}
		start := emit(op, outs...)
		for j, s := range n.outputs {
			slotMap[s] = start + uint32(j)
		}
	}
	for i, s := range outReq.OutputSlots {
		outReq.OutputSlots[i] = slotMap[s]
	}
	if _, ok := newSSAGraph(outReq); !ok {
		return nil, fmt.Errorf("tp shard: generated invalid SSA graph")
	}
	return outReq, nil
}

func buildTPWhileLoopOp(origOp *pb.FunctionOp, lp *tpLoopPlan, slotMap []uint32, outerSlotDim map[uint32]int, worldSize int) (*pb.FunctionOp, error) {
	cloned := proto.CloneOf(origOp)
	visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
	origWL, wl := origOp.GetWhileLoop(), cloned.GetWhileLoop()
	nCarried, childSlotDim := len(origWL.GetCarriedSlots()), maps.Clone(lp.body.slotDim)
	for j, os := range origWL.GetInvariantSlots() {
		dim, ok := outerSlotDim[os]
		if !ok {
			continue
		}
		loc := uint32(nCarried + j)
		childSlotDim[loc] = dim
		if int(loc) < len(wl.GetCond().GetSlotMeta()) {
			wl.Cond.SlotMeta[loc].Shape[dim] /= int64(worldSize)
		}
	}
	bodyReq, err := buildTPRankRequest(lp.body, worldSize, childSlotDim)
	if err != nil {
		return nil, err
	}
	wl.Body = &pb.FunctionSubgraph{
		NumInputs:   wl.GetBody().GetNumInputs(),
		Ops:         bodyReq.GetOps(),
		OutputSlots: bodyReq.GetOutputSlots(),
		SlotMeta:    bodyReq.GetSlotMeta(),
	}
	return cloned, nil
}

func cloneShardedOp(n *ssaNode, slotMap []uint32, slotDim map[uint32]int, worldSize int) *pb.FunctionOp {
	cloned := proto.CloneOf(n.op)
	visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
	if dim, ok := slotDim[n.outputs[0]]; ok && tpViewOps[cloned.GetOp()] && len(cloned.GetArgs()) >= 2 {
		if items := cloned.GetArgs()[1].GetSequenceVal().GetItems(); dim < len(items) {
			if iv, ok := argInt(items[dim]); ok && iv > 0 {
				items[dim] = intOpArg(iv / int64(worldSize))
			}
		}
	}
	return cloned
}
