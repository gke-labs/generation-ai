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
	"strings"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// TPAllReduceSumOp is the logical tensor-parallel sum collective op emitted
// after each row-parallel matmul.
const TPAllReduceSumOp = "vxpu.tp_all_reduce_sum.default"

// TPAllGatherOp is the logical tensor-parallel gather collective op emitted
// after a column-parallel output projection such as lm_head.
const TPAllGatherOp = "vxpu.tp_all_gather.default"

// tpMinVocabGatherOutFeatures is the minimum output feature dimension for
// sharding a standalone column-parallel output linear projection with
// TPAllGatherOp so small projections such as router gates stay replicated.
const tpMinVocabGatherOutFeatures = 4096

var (
	tpUnaryOps = map[string]bool{
		"aten.silu.default":       true,
		"aten.gelu.default":       true,
		"aten.relu.default":       true,
		"aten.exp.default":        true,
		"aten.neg.default":        true,
		"aten.add.Scalar":         true,
		"aten.sub.Scalar":         true,
		"aten.mul.Scalar":         true,
		"aten.div.Scalar":         true,
		"aten.contiguous.default": true,
		"aten.clone.default":      true,
		"aten.alias.default":      true,
		"aten.detach.default":     true,
		"aten.clamp.default":      true,
		"aten.clamp_min.default":  true,
		"aten.clamp_max.default":  true,
	}
	tpViewOps = map[string]bool{
		"aten.view.default":         true,
		"aten.reshape.default":      true,
		"aten._unsafe_view.default": true,
	}
	tpShapePassOps = map[string]bool{
		"aten.flatten.using_ints": true,
		"aten.squeeze.dim":        true,
		"aten.unsqueeze.default":  true,
	}
)

// WeightShardSpec describes how a bound input weight is replicated or
// partitioned evenly across tensor-parallel ranks.
type WeightShardSpec struct {
	// Handle is the bound input tensor handle from DefineFunctionRequest.BoundInputHandles.
	Handle uint64
	// Dtype is the canonical PyTorch dtype name of the bound weight from SlotMeta.
	Dtype string
	// Sharded reports whether the weight is partitioned across ranks rather than replicated.
	Sharded bool
	// Dim is the partitioned tensor dimension when Sharded is true.
	Dim int
	// SplitHalves reports whether Dim holds two concatenated equal halves
	// (such as gate_up_proj [E, 2*I, ...]) that each rank slices as paired
	// halves and concatenates along Dim.
	SplitHalves bool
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
	// ShardedBlocks is the number of Megatron-style column-to-row blocks and
	// vocabulary-parallel output projections sharded.
	ShardedBlocks int
}

type tpLinear struct {
	node, lhs, rhs, rawW, scale, bias uint32
	wChain                            []uint32
	hasRawW, hasBias, isFP8           bool
	xDim                              int
	n, k, blockN, blockK              int64
}

type tpMoEQuant uint8

const (
	tpMoEBF16 tpMoEQuant = iota
	tpMoEFP4
	tpMoEFP8Block
)

type tpMoEProj struct {
	node, x, weight, scale, aux uint32
	quant                       tpMoEQuant
	isGrouped                   bool
	xDim, outDim                int
	n, k                        int64
	numBlocks, blockN, blockK   int64
}

type tpColMoE struct {
	proj        tpMoEProj
	splitHalves bool
}

type tpShardDim struct {
	dim         int
	splitHalves bool
}

type tpSlotDim struct {
	slot uint32
	sd   tpShardDim
}

type tpGraphPlan struct {
	g               *ssaGraph
	slotDim         map[uint32]tpShardDim
	rowLinears      map[int]tpLinear
	gatherLinears   map[int]tpLinear
	vocabCandidates []tpLinear
	rowMoEs         map[int]tpMoEProj
	loopPlans       map[int]*tpLoopPlan
	weightUses      map[uint32]map[int]bool
	blocks          int
	lastErr         error
}

type tpLoopPlan struct {
	body     *tpGraphPlan
	condUsed map[uint32]bool
}

// ShardDefineFunctionTP partitions Megatron-style column-parallel to
// row-parallel dense and FP8 block-linear projections, CSA2 head-parallel
// attention, MoE indexed_matvec, MoE grouped_mm blocks, and standalone
// vocabulary-parallel output linear projections across worldSize ranks in the
// request and any nested WhileLoopOp body subgraphs, inserts
// vxpu.tp_all_reduce_sum.default after each row-parallel projection and
// vxpu.tp_all_gather.default after each vocabulary-parallel output projection,
// and returns per-rank requests with a bound-weight sharding manifest.
func ShardDefineFunctionTP(req *pb.DefineFunctionRequest, worldSize int) (*TPShardedPlan, error) {
	if worldSize < 2 || req == nil {
		return nil, fmt.Errorf("tp shard: requires world_size >= 2 and a non-nil request")
	}
	plan, err := analyzeTPGraph(req, nil, nil, worldSize, 0)
	if err != nil {
		return nil, err
	}
	commitTPVocabOutputs(plan, worldSize)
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

func analyzeTPGraph(req *pb.DefineFunctionRequest, boundInputs map[uint32]uint64, blocked map[uint32]error, worldSize, depth int) (*tpGraphPlan, error) {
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
	localBlocked := maps.Clone(blocked)
	if localBlocked == nil {
		localBlocked = map[uint32]error{}
	}
	var firstConflict error
	for {
		plan, conflicts, err := analyzeTPGraphOnce(g, hasLoop, outerBound, localBlocked, worldSize, depth)
		if err != nil {
			return nil, err
		}
		if len(conflicts) == 0 {
			if plan.blocks == 0 && plan.lastErr == nil && firstConflict != nil {
				plan.lastErr = firstConflict
			}
			return plan, nil
		}
		conflictSlots := make([]uint32, 0, len(conflicts))
		for s := range conflicts {
			conflictSlots = append(conflictSlots, s)
		}
		slices.Sort(conflictSlots)
		added := false
		for _, s := range conflictSlots {
			cerr := conflicts[s]
			if firstConflict == nil {
				firstConflict = cerr
			}
			if localBlocked[s] == nil {
				localBlocked[s], added = cerr, true
			}
			if h := g.boundInputs[s]; h != 0 {
				for s2, h2 := range g.boundInputs {
					if h2 == h && localBlocked[s2] == nil {
						localBlocked[s2], added = cerr, true
					}
				}
			}
		}
		if !added {
			return nil, firstConflict
		}
	}
}

func analyzeTPGraphOnce(g *ssaGraph, hasLoop bool, outerBound *outerBoundProvenance, blocked map[uint32]error, worldSize, depth int) (*tpGraphPlan, map[uint32]error, error) {
	plan := &tpGraphPlan{
		g: g, slotDim: map[uint32]tpShardDim{}, rowLinears: map[int]tpLinear{}, gatherLinears: map[int]tpLinear{},
		rowMoEs: map[int]tpMoEProj{}, loopPlans: map[int]*tpLoopPlan{}, weightUses: map[uint32]map[int]bool{},
	}
	linears := map[int]tpLinear{}
	moeProjs := map[int]tpMoEProj{}
	for i := range g.nodes {
		if g.nodes[i].op.GetWhileLoop() != nil {
			continue
		}
		if rl, ok := parseTPLinear(g, &g.nodes[i], hasLoop, outerBound); ok {
			if len(linears) > 0 && g.producer(rl.lhs) != nil {
				blockSlots, blockCols, err := traceTPBlock(g, linears, rl, worldSize, plan.slotDim, hasLoop, outerBound)
				if err != nil {
					plan.lastErr = err
				}
				if err == nil && len(blockCols) > 0 {
					if bErr := blockedLinearError(blocked, blockSlots, rl, blockCols); bErr != nil {
						plan.lastErr = bErr
						continue
					}
					commitTPWeights(g, plan.slotDim, plan.weightUses, blockSlots, rl, blockCols)
					plan.rowLinears[i], plan.blocks = rl, plan.blocks+1
					for ci := range blockCols {
						delete(linears, ci)
					}
					continue
				}
			}
			linears[i] = rl
			continue
		}
		rm, ok := parseTPMoEProj(g, &g.nodes[i], hasLoop, outerBound)
		if !ok {
			continue
		}
		if g.producer(rm.x) != nil && hasMatchingMoECol(moeProjs, rm.isGrouped) {
			blockSlots, blockCols, err := traceTPMoEBlock(g, moeProjs, rm, worldSize, plan.slotDim)
			if err != nil {
				plan.lastErr = err
			}
			if err == nil && len(blockCols) > 0 {
				if bErr := blockedMoEError(blocked, blockSlots, rm, blockCols); bErr != nil {
					plan.lastErr = bErr
					continue
				}
				commitTPMoEWeights(plan.slotDim, plan.weightUses, blockSlots, rm, blockCols)
				plan.rowMoEs[i], plan.blocks = rm, plan.blocks+1
				for ci := range blockCols {
					delete(moeProjs, ci)
				}
				continue
			}
		}
		moeProjs[i] = rm
	}
	collectTPVocabCandidates(plan, linears, worldSize, hasLoop, outerBound)
	if !hasLoop {
		return plan, nil, nil
	}
	conflicts, err := analyzeTPWhileLoops(plan, outerBound, blocked, worldSize, depth)
	if err != nil {
		return nil, nil, err
	}
	for s, sd := range plan.slotDim {
		if s < g.numInputs {
			if err := plan.checkShardedInput(s, sd); err != nil && conflicts[s] == nil {
				conflicts[s] = err
			}
		}
	}
	return plan, conflicts, nil
}

func blockedLinearError(blocked map[uint32]error, blockSlots map[uint32]tpShardDim, rl tpLinear, blockCols map[int]tpLinear) error {
	if len(blocked) == 0 {
		return nil
	}
	var best uint32
	var bestErr error
	check := func(s uint32) {
		if err := blocked[s]; err != nil && (bestErr == nil || s < best) {
			best, bestErr = s, err
		}
	}
	checkLin := func(l tpLinear) {
		if l.isFP8 {
			check(l.rhs)
			check(l.scale)
		} else if l.hasRawW {
			check(l.rawW)
		} else {
			check(l.rhs)
		}
	}
	checkLin(rl)
	for _, cl := range blockCols {
		checkLin(cl)
		if cl.hasBias {
			check(cl.bias)
		}
	}
	for s := range blockSlots {
		check(s)
	}
	return bestErr
}

func blockedMoEError(blocked map[uint32]error, blockSlots map[uint32]tpShardDim, rm tpMoEProj, blockCols map[int]tpColMoE) error {
	if len(blocked) == 0 {
		return nil
	}
	var best uint32
	var bestErr error
	check := func(s uint32) {
		if err := blocked[s]; err != nil && (bestErr == nil || s < best) {
			best, bestErr = s, err
		}
	}
	checkProj := func(p tpMoEProj) {
		check(p.weight)
		if p.quant != tpMoEBF16 {
			check(p.scale)
		}
	}
	checkProj(rm)
	for _, col := range blockCols {
		checkProj(col.proj)
	}
	for s := range blockSlots {
		check(s)
	}
	return bestErr
}

func (p *tpGraphPlan) outerInvariantBlocker(os uint32, wl *pb.WhileLoopOp, loc uint32, condUsed map[uint32]bool, body *pb.FunctionSubgraph, blocked map[uint32]error) error {
	if err := blocked[os]; err != nil {
		return err
	}
	if p.g.isGraphOutput(os) {
		return fmt.Errorf("tp shard: weight slot %d escapes as graph output", os)
	}
	for _, u := range p.g.uses(os) {
		if u.op.GetWhileLoop() == nil && !p.weightUses[os][u.idx] {
			return fmt.Errorf("tp shard: weight slot %d is used outside sharded block", os)
		}
	}
	if slices.Contains(wl.GetCarriedSlots(), os) {
		return fmt.Errorf("tp shard: carried loop state slot %d conflicts with sharded dim", os)
	}
	if condUsed[loc] {
		return fmt.Errorf("tp shard: while_loop cond reads sharded invariant slot %d", os)
	}
	if int(loc) >= len(body.GetSlotMeta()) || !sameValidShape(p.g.meta(os), body.GetSlotMeta()[loc], true) ||
		(len(wl.GetCond().GetSlotMeta()) > 0 && (int(loc) >= len(wl.GetCond().GetSlotMeta()) || !sameValidShape(p.g.meta(os), wl.GetCond().GetSlotMeta()[loc], true))) {
		return fmt.Errorf("tp shard: invariant weight slot %d shape mismatch across while_loop boundary", os)
	}
	if h := p.g.boundInputs[os]; h != 0 {
		for s2, h2 := range p.g.boundInputs {
			if h2 != h || s2 == os {
				continue
			}
			if err := blocked[s2]; err != nil {
				return err
			}
			if p.g.isGraphOutput(s2) {
				return fmt.Errorf("tp shard: weight slot %d escapes as graph output", s2)
			}
			for _, u := range p.g.uses(s2) {
				if u.op.GetWhileLoop() == nil && !p.weightUses[s2][u.idx] {
					return fmt.Errorf("tp shard: weight slot %d is used outside sharded block", s2)
				}
			}
		}
	}
	return nil
}

func analyzeTPWhileLoops(plan *tpGraphPlan, outerBound *outerBoundProvenance, blocked map[uint32]error, worldSize, depth int) (map[uint32]error, error) {
	g, provCount := plan.g, uint32(len(plan.g.req.GetProvenance().GetEntries()))
	conflicts := map[uint32]error{}
	for i := range g.nodes {
		wl := g.nodes[i].op.GetWhileLoop()
		if wl == nil {
			continue
		}
		if wl.GetSpeculation() != nil {
			return nil, fmt.Errorf("tp shard: speculative while_loop is not supported")
		}
		nCarried := len(wl.GetCarriedSlots())
		expectedInputs := uint32(nCarried + len(wl.GetInvariantSlots()))
		cond, body := wl.GetCond(), wl.GetBody()
		condUsed, ok := inspectCondSubgraph(cond, expectedInputs, provCount)
		if !ok || body.GetNumInputs() != expectedInputs || len(body.GetOutputSlots()) != nCarried {
			return nil, fmt.Errorf("tp shard: invalid while_loop subgraph signature")
		}
		childBound, childBlocked := make(map[uint32]uint64), map[uint32]error{}
		for j, os := range wl.GetInvariantSlots() {
			if h := g.boundInputs[os]; h != 0 && (outerBound == nil || !outerBound.tainted[h]) {
				loc := uint32(nCarried + j)
				childBound[loc] = h
				if bErr := plan.outerInvariantBlocker(os, wl, loc, condUsed, body, blocked); bErr != nil {
					childBlocked[loc] = bErr
				}
			}
		}
		bodyReq := &pb.DefineFunctionRequest{
			NumInputs: body.GetNumInputs(), Ops: body.GetOps(),
			OutputSlots: body.GetOutputSlots(), SlotMeta: body.GetSlotMeta(), Provenance: g.req.GetProvenance(),
		}
		bodyPlan, err := analyzeTPGraph(bodyReq, childBound, childBlocked, worldSize, depth+1)
		if err != nil {
			return nil, err
		}
		if bodyPlan.blocks == 0 && bodyPlan.lastErr != nil && plan.lastErr == nil {
			plan.lastErr = bodyPlan.lastErr
		}
		for j, os := range wl.GetInvariantSlots() {
			bodySD, ok := bodyPlan.slotDim[uint32(nCarried+j)]
			if !ok {
				continue
			}
			if prev, exists := plan.slotDim[os]; exists && prev != bodySD {
				if conflicts[os] == nil {
					conflicts[os] = fmt.Errorf("tp shard: invariant weight slot %d has conflicting shard dims %d and %d", os, prev.dim, bodySD.dim)
				}
				continue
			}
			plan.slotDim[os] = bodySD
		}
		plan.loopPlans[i], plan.blocks = &tpLoopPlan{body: bodyPlan, condUsed: condUsed}, plan.blocks+bodyPlan.blocks
	}
	return conflicts, nil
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

func (p *tpGraphPlan) checkShardedInput(s uint32, sd tpShardDim) error {
	if p.g.isGraphOutput(s) {
		return fmt.Errorf("tp shard: weight slot %d escapes as graph output", s)
	}
	if prev, ok := p.slotDim[s]; ok && prev != sd {
		return fmt.Errorf("tp shard: weight slot %d has conflicting shard dims %d and %d", s, prev.dim, sd.dim)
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
			return fmt.Errorf("tp shard: carried loop state slot %d conflicts with sharded dim %d", s, sd.dim)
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
			if err := lp.body.checkShardedInput(loc, sd); err != nil {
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
	if n.op.GetOp() == fp8BlockLinearWorkerOp {
		return parseFP8BlockLinear(g, n, allowWhileLoopUses, outerBound)
	}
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
	lin := tpLinear{node: uint32(n.idx), lhs: lhs, rhs: mem.wSlot, bias: mem.biasSlot, hasBias: mem.hasBias, xDim: 1, n: mem.n, k: k}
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

func parseFP8BlockLinear(g *ssaGraph, n *ssaNode, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (tpLinear, bool) {
	if !n.pure || n.op.GetUnpackOutputs() != 0 || len(n.outputs) != 1 {
		return tpLinear{}, false
	}
	b, ok := bindOp(n.op, fp8BlockLinearWorkerOp, 0, "x", "weight", "weight_scale_inv", "bias", "block_n", "block_k")
	if !ok {
		return tpLinear{}, false
	}
	x, okX := argSlot(b[0])
	w, okW := argSlot(b[1])
	s, okS := argSlot(b[2])
	if !okX || !okW || !okS {
		return tpLinear{}, false
	}
	var bias uint32
	hasBias := b[3] != nil && !isNoneArg(b[3])
	if hasBias {
		var okB bool
		if bias, okB = argSlot(b[3]); !okB {
			return tpLinear{}, false
		}
	}
	optBlock := func(a *pb.OpArg) (int64, bool) {
		if a == nil || isNoneArg(a) {
			return 128, true
		}
		return argInt(a)
	}
	blockN, okBN := optBlock(b[4])
	blockK, okBK := optBlock(b[5])
	xm, wm, sm, om := g.meta(x), g.meta(w), g.meta(s), g.meta(n.outputs[0])
	if !okBN || !okBK || !validSlotMetaMin(xm, 1) || !validMeta(wm, 2) || !validMeta(sm, 2) || !validSlotMetaMin(om, 1) {
		return tpLinear{}, false
	}
	xd, xs, ws, ss := xm.GetDtype(), xm.GetShape(), wm.GetShape(), sm.GetShape()
	nDim, k, xDim := ws[0], ws[1], len(xs)-1
	if !fusedAddRMSNormDtypes[xd] || om.GetDtype() != xd || wm.GetDtype() != fp8WeightDtype || sm.GetDtype() != fp8ScaleDtype ||
		nDim <= 0 || k <= 0 || blockN <= 0 || blockK <= 0 || xs[xDim] != k ||
		ss[0] != (nDim-1)/blockN+1 || ss[1] != (k-1)/blockK+1 ||
		!slices.Equal(om.GetShape(), append(slices.Clone(xs[:xDim]), nDim)) {
		return tpLinear{}, false
	}
	if hasBias {
		if bm := g.meta(bias); !validMeta(bm, 1) || bm.GetDtype() != xd || bm.GetShape()[0] != nDim || bias == w || bias == s {
			return tpLinear{}, false
		}
	}
	if w == s || w == x || s == x ||
		!isShardableBound(g, w, allowWhileLoopUses, outerBound) ||
		!isShardableBound(g, s, allowWhileLoopUses, outerBound) {
		return tpLinear{}, false
	}
	return tpLinear{
		node: uint32(n.idx), lhs: x, rhs: w, scale: s, bias: bias,
		hasBias: hasBias, isFP8: true, xDim: xDim, n: nDim, k: k, blockN: blockN, blockK: blockK,
	}, true
}

func hasMatchingMoECol(projs map[int]tpMoEProj, isGrouped bool) bool {
	for _, p := range projs {
		if p.isGrouped == isGrouped {
			return true
		}
	}
	return false
}

func parseTPMoEProj(g *ssaGraph, n *ssaNode, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (tpMoEProj, bool) {
	if !n.pure || n.op.GetUnpackOutputs() != 0 || len(n.outputs) != 1 {
		return tpMoEProj{}, false
	}
	switch n.op.GetOp() {
	case bf16IndexedMatvecWorkerOp, fp4IndexedMatvecWorkerOp:
		return parseTPIndexedMatvec(g, n, allowWhileLoopUses, outerBound)
	case fp4GroupedMMWorkerOp, fp8BlockGroupedMMWorkerOp:
		return parseTPGroupedMM(g, n, allowWhileLoopUses, outerBound)
	default:
		return tpMoEProj{}, false
	}
}

func parseTPIndexedMatvec(g *ssaGraph, n *ssaNode, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (tpMoEProj, bool) {
	if len(n.op.GetKwargs()) != 0 {
		return tpMoEProj{}, false
	}
	op, args := n.op.GetOp(), n.op.GetArgs()
	var x, w, s, idx uint32
	quant := tpMoEBF16
	switch op {
	case bf16IndexedMatvecWorkerOp:
		if len(args) != 3 {
			return tpMoEProj{}, false
		}
		var ok0, ok1, ok2 bool
		if x, ok0 = argSlot(args[0]); !ok0 {
			return tpMoEProj{}, false
		}
		if w, ok1 = argSlot(args[1]); !ok1 {
			return tpMoEProj{}, false
		}
		if idx, ok2 = argSlot(args[2]); !ok2 {
			return tpMoEProj{}, false
		}
	case fp4IndexedMatvecWorkerOp:
		if len(args) != 4 {
			return tpMoEProj{}, false
		}
		var ok0, ok1, ok2, ok3 bool
		if x, ok0 = argSlot(args[0]); !ok0 {
			return tpMoEProj{}, false
		}
		if w, ok1 = argSlot(args[1]); !ok1 {
			return tpMoEProj{}, false
		}
		if s, ok2 = argSlot(args[2]); !ok2 {
			return tpMoEProj{}, false
		}
		if idx, ok3 = argSlot(args[3]); !ok3 {
			return tpMoEProj{}, false
		}
		quant = tpMoEFP4
	default:
		return tpMoEProj{}, false
	}
	xm, wm, idxm, om := g.meta(x), g.meta(w), g.meta(idx), g.meta(n.outputs[0])
	if (!validMeta(xm, 2) && !validMeta(xm, 3)) || xm.GetDtype() != "bfloat16" ||
		!validMeta(wm, 3) || !validMeta(idxm, 2) ||
		(idxm.GetDtype() != "int32" && idxm.GetDtype() != "int64") ||
		!validMeta(om, 3) || om.GetDtype() != "bfloat16" {
		return tpMoEProj{}, false
	}
	ws, xs, idxs := wm.GetShape(), xm.GetShape(), idxm.GetShape()
	e, nDim, xDim := ws[0], ws[1], len(xs)-1
	mTokens, topK := xs[0], idxs[1]
	var k, numBlocks int64
	if quant == tpMoEBF16 {
		if wm.GetDtype() != "bfloat16" {
			return tpMoEProj{}, false
		}
		k = ws[2]
		if w == x || w == idx || !isShardableBound(g, w, allowWhileLoopUses, outerBound) {
			return tpMoEProj{}, false
		}
	} else {
		sm := g.meta(s)
		if !isFP4WeightDtype(wm.GetDtype()) || !validMeta(sm, 3) || !isFP4ScaleDtype(sm.GetDtype()) {
			return tpMoEProj{}, false
		}
		ss := sm.GetShape()
		kHalf := ws[2]
		k, numBlocks = kHalf*2, ss[2]
		if ss[0] != e || ss[1] != nDim || kHalf <= 0 || numBlocks <= 0 || k%numBlocks != 0 ||
			w == s || w == x || w == idx || s == x || s == idx ||
			!isShardableBound(g, w, allowWhileLoopUses, outerBound) ||
			!isShardableBound(g, s, allowWhileLoopUses, outerBound) {
			return tpMoEProj{}, false
		}
	}
	if e <= 0 || nDim <= 0 || k <= 0 || topK <= 0 || idxs[0] != mTokens || xs[xDim] != k ||
		(len(xs) == 3 && xs[1] != topK) || !slices.Equal(om.GetShape(), []int64{mTokens, topK, nDim}) {
		return tpMoEProj{}, false
	}
	return tpMoEProj{
		node: uint32(n.idx), x: x, weight: w, scale: s, aux: idx,
		quant: quant, xDim: xDim, outDim: 2, n: nDim, k: k, numBlocks: numBlocks,
	}, true
}

func parseTPGroupedMM(g *ssaGraph, n *ssaNode, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (tpMoEProj, bool) {
	var x, w, s, offs uint32
	var quant tpMoEQuant
	var blockN, blockK int64
	switch n.op.GetOp() {
	case fp4GroupedMMWorkerOp:
		args := n.op.GetArgs()
		if len(n.op.GetKwargs()) != 0 || len(args) != 4 {
			return tpMoEProj{}, false
		}
		var ok0, ok1, ok2, ok3 bool
		if x, ok0 = argSlot(args[0]); !ok0 {
			return tpMoEProj{}, false
		}
		if w, ok1 = argSlot(args[1]); !ok1 {
			return tpMoEProj{}, false
		}
		if s, ok2 = argSlot(args[2]); !ok2 {
			return tpMoEProj{}, false
		}
		if offs, ok3 = argSlot(args[3]); !ok3 {
			return tpMoEProj{}, false
		}
		quant = tpMoEFP4
	case fp8BlockGroupedMMWorkerOp:
		b, ok := bindOp(n.op, fp8BlockGroupedMMWorkerOp, 0, "x", "weight", "weight_scale_inv", "offs", "block_n", "block_k", "transpose_b")
		if !ok {
			return tpMoEProj{}, false
		}
		var ok0, ok1, ok2, ok3, ok4, ok5 bool
		if x, ok0 = argSlot(b[0]); !ok0 {
			return tpMoEProj{}, false
		}
		if w, ok1 = argSlot(b[1]); !ok1 {
			return tpMoEProj{}, false
		}
		if s, ok2 = argSlot(b[2]); !ok2 {
			return tpMoEProj{}, false
		}
		if offs, ok3 = argSlot(b[3]); !ok3 {
			return tpMoEProj{}, false
		}
		if blockN, ok4 = argInt(b[4]); !ok4 {
			return tpMoEProj{}, false
		}
		if blockK, ok5 = argInt(b[5]); !ok5 {
			return tpMoEProj{}, false
		}
		// Only forward transposed weights [E, N, K] match the dim-1/dim-2 TP sharding layout.
		if b[6] != nil {
			tb, ok6 := argBool(b[6])
			if !ok6 || !tb {
				return tpMoEProj{}, false
			}
		}
		quant = tpMoEFP8Block
	default:
		return tpMoEProj{}, false
	}
	xm, wm, sm, offsm, om := g.meta(x), g.meta(w), g.meta(s), g.meta(offs), g.meta(n.outputs[0])
	if !validMeta(xm, 2) || !validMeta(wm, 3) || !validMeta(sm, 3) ||
		!validMeta(offsm, 1) || offsm.GetDtype() != "int32" ||
		!validMeta(om, 2) || om.GetDtype() != xm.GetDtype() {
		return tpMoEProj{}, false
	}
	if w == s || w == x || w == offs || s == x || s == offs ||
		!isShardableBound(g, w, allowWhileLoopUses, outerBound) ||
		!isShardableBound(g, s, allowWhileLoopUses, outerBound) {
		return tpMoEProj{}, false
	}
	xs, ws, ss, offss := xm.GetShape(), wm.GetShape(), sm.GetShape(), offsm.GetShape()
	e, nDim := ws[0], ws[1]
	var k, numBlocks int64
	if quant == tpMoEFP4 {
		xd := xm.GetDtype()
		kHalf := ws[2]
		k, numBlocks = kHalf*2, ss[2]
		if (xd != "bfloat16" && xd != "float16") ||
			!isFP4WeightDtype(wm.GetDtype()) || !isFP4ScaleDtype(sm.GetDtype()) ||
			e <= 0 || nDim <= 0 || kHalf <= 0 || numBlocks <= 0 || k%numBlocks != 0 ||
			ss[0] != e || ss[1] != nDim {
			return tpMoEProj{}, false
		}
	} else {
		k = ws[2]
		if !fusedAddRMSNormDtypes[xm.GetDtype()] || wm.GetDtype() != fp8WeightDtype || sm.GetDtype() != fp8ScaleDtype ||
			e <= 0 || nDim <= 0 || k <= 0 || blockN <= 0 || blockK <= 0 ||
			ss[0] != e || ss[1] != (nDim-1)/blockN+1 || ss[2] != (k-1)/blockK+1 {
			return tpMoEProj{}, false
		}
	}
	if offss[0] != e || xs[1] != k || !slices.Equal(om.GetShape(), []int64{xs[0], nDim}) {
		return tpMoEProj{}, false
	}
	return tpMoEProj{
		node: uint32(n.idx), x: x, weight: w, scale: s, aux: offs,
		quant: quant, isGrouped: true, xDim: 1, outDim: 1, n: nDim, k: k,
		numBlocks: numBlocks, blockN: blockN, blockK: blockK,
	}, true
}

func traceTPBackwardBFS(
	g *ssaGraph,
	seed tpSlotDim,
	rootNode int,
	repInputs []uint32,
	worldSize int,
	globalSlots map[uint32]tpShardDim,
	onLeaf func(prod *ssaNode, cur tpSlotDim) (bool, []uint32, error),
) (map[uint32]tpShardDim, error) {
	blockSlots, blockNodes := map[uint32]tpShardDim{seed.slot: seed.sd}, map[int]bool{rootNode: true}
	leaves := 0
	for q := []tpSlotDim{seed}; len(q) > 0; q = q[1:] {
		cur := q[0]
		m, prod := g.meta(cur.slot), g.producer(cur.slot)
		if m == nil || cur.sd.dim < 0 || cur.sd.dim >= len(m.GetShape()) || m.GetShape()[cur.sd.dim] <= 0 {
			return nil, nil
		}
		if m.GetShape()[cur.sd.dim]%int64(worldSize) != 0 {
			return nil, fmt.Errorf("tp shard: dim %d not divisible by %d", m.GetShape()[cur.sd.dim], worldSize)
		}
		if _, taken := globalSlots[cur.slot]; taken {
			return nil, nil
		}
		if cur.slot < g.numInputs || prod == nil {
			matched, leafReps, err := onLeaf(nil, cur)
			if err != nil || !matched {
				return nil, err
			}
			repInputs = append(repInputs, leafReps...)
			continue
		}
		if !prod.pure {
			return nil, nil
		}
		isSplit2 := (prod.op.GetOp() == "aten.chunk.default" || prod.op.GetOp() == "aten.split.Tensor") &&
			prod.op.GetUnpackOutputs() == 2 && len(prod.outputs) == 2
		isUnbind := prod.op.GetOp() == "aten.unbind.int" && prod.op.GetUnpackOutputs() > 0 && len(prod.outputs) == int(prod.op.GetUnpackOutputs())
		if !isSplit2 && !isUnbind && (prod.op.GetUnpackOutputs() != 0 || len(prod.outputs) != 1) {
			return nil, nil
		}
		matched, leafReps, err := onLeaf(prod, cur)
		if err != nil {
			return nil, err
		}
		if matched {
			blockNodes[prod.idx], repInputs, leaves = true, append(repInputs, leafReps...), leaves+1
			continue
		}
		if isSplit2 || isUnbind {
			for _, other := range prod.outputs {
				if other == cur.slot {
					continue
				}
				if _, taken := globalSlots[other]; taken {
					return nil, nil
				}
				if prev, seen := blockSlots[other]; seen && prev != cur.sd {
					return nil, nil
				}
				blockSlots[other] = cur.sd
			}
		}
		next, reps, err := stepTPBackward(g, prod, cur.sd, worldSize)
		if err != nil || len(next) == 0 {
			return nil, err
		}
		blockNodes[prod.idx], repInputs = true, append(repInputs, reps...)
		for _, sd := range next {
			if prev, seen := blockSlots[sd.slot]; seen {
				if prev != sd.sd {
					return nil, nil
				}
				continue
			}
			blockSlots[sd.slot], q = sd.sd, append(q, sd)
		}
	}
	if leaves == 0 || !tpBlockClosed(g, blockSlots, blockNodes, repInputs, globalSlots) {
		return nil, nil
	}
	return blockSlots, nil
}

func traceTPBlock(g *ssaGraph, linears map[int]tpLinear, rl tpLinear, worldSize int, globalSlots map[uint32]tpShardDim, allowWhileLoopUses bool, outerBound *outerBoundProvenance) (map[uint32]tpShardDim, map[int]tpLinear, error) {
	ws := int64(worldSize)
	if rl.k%ws != 0 {
		return nil, nil, fmt.Errorf("tp shard: hidden dim %d not divisible by %d", rl.k, worldSize)
	}
	if rl.isFP8 && (rl.k/ws)%rl.blockK != 0 {
		return nil, nil, fmt.Errorf("tp shard: fp8 scale blocks for dim %d (block_k=%d) not divisible by %d", rl.k, rl.blockK, worldSize)
	}
	var repInputs []uint32
	if rl.hasBias {
		repInputs = append(repInputs, rl.bias)
	}
	blockCols := map[int]tpLinear{}
	blockSlots, err := traceTPBackwardBFS(g, tpSlotDim{rl.lhs, tpShardDim{dim: rl.xDim}}, int(rl.node), repInputs, worldSize, globalSlots, func(prod *ssaNode, cur tpSlotDim) (bool, []uint32, error) {
		if prod == nil {
			if cur.sd.splitHalves || !isShardableBound(g, cur.slot, allowWhileLoopUses, outerBound) {
				return false, nil, nil
			}
			return true, nil, nil
		}
		cl, ok := linears[prod.idx]
		if !ok {
			return false, nil, nil
		}
		if cur.sd.dim != cl.xDim || cur.sd.splitHalves || (cl.hasBias && (cl.lhs == cl.bias || !isShardableBound(g, cl.bias, allowWhileLoopUses, outerBound))) {
			return false, nil, nil
		}
		if cl.isFP8 && (cl.n/ws)%cl.blockN != 0 {
			return false, nil, fmt.Errorf("tp shard: fp8 scale blocks for dim %d (block_n=%d) not divisible by %d", cl.n, cl.blockN, worldSize)
		}
		blockCols[prod.idx] = cl
		return true, []uint32{cl.lhs}, nil
	})
	if err != nil || len(blockSlots) == 0 || len(blockCols) == 0 {
		return nil, nil, err
	}
	return blockSlots, blockCols, nil
}

func traceTPMoEBlock(g *ssaGraph, projs map[int]tpMoEProj, rm tpMoEProj, worldSize int, globalSlots map[uint32]tpShardDim) (map[uint32]tpShardDim, map[int]tpColMoE, error) {
	ws := int64(worldSize)
	if rm.k%ws != 0 {
		return nil, nil, fmt.Errorf("tp shard: moe intermediate dim %d not divisible by %d", rm.k, worldSize)
	}
	switch rm.quant {
	case tpMoEFP4:
		if (rm.k/2)%ws != 0 {
			return nil, nil, fmt.Errorf("tp shard: fp4 packed dim %d not divisible by %d", rm.k/2, worldSize)
		}
		if rm.numBlocks%ws != 0 {
			return nil, nil, fmt.Errorf("tp shard: fp4 scale blocks %d not divisible by %d", rm.numBlocks, worldSize)
		}
	case tpMoEFP8Block:
		if (rm.k/ws)%rm.blockK != 0 {
			return nil, nil, fmt.Errorf("tp shard: fp8 scale blocks for dim %d (block_k=%d) not divisible by %d", rm.k, rm.blockK, worldSize)
		}
	}
	blockCols := map[int]tpColMoE{}
	blockSlots, err := traceTPBackwardBFS(g, tpSlotDim{rm.x, tpShardDim{dim: rm.xDim}}, int(rm.node), []uint32{rm.aux}, worldSize, globalSlots, func(prod *ssaNode, cur tpSlotDim) (bool, []uint32, error) {
		if prod == nil {
			return false, nil, nil
		}
		cm, ok := projs[prod.idx]
		if !ok || cm.isGrouped != rm.isGrouped || cur.sd.dim != cm.outDim {
			return false, nil, nil
		}
		if cur.sd.splitHalves {
			if cm.n%(2*ws) != 0 {
				return false, nil, fmt.Errorf("tp shard: moe gate_up dim %d not divisible by %d", cm.n, 2*worldSize)
			}
			if cm.quant == tpMoEFP8Block && (cm.n/(2*ws))%cm.blockN != 0 {
				return false, nil, fmt.Errorf("tp shard: fp8 gate_up scale blocks for dim %d (block_n=%d) not divisible by %d", cm.n, cm.blockN, 2*worldSize)
			}
		} else {
			if cm.n%ws != 0 {
				return false, nil, fmt.Errorf("tp shard: moe intermediate dim %d not divisible by %d", cm.n, worldSize)
			}
			if cm.quant == tpMoEFP8Block && (cm.n/ws)%cm.blockN != 0 {
				return false, nil, fmt.Errorf("tp shard: fp8 scale blocks for dim %d (block_n=%d) not divisible by %d", cm.n, cm.blockN, worldSize)
			}
		}
		blockCols[prod.idx] = tpColMoE{proj: cm, splitHalves: cur.sd.splitHalves}
		return true, []uint32{cm.x, cm.aux}, nil
	})
	if err != nil || len(blockSlots) == 0 {
		return nil, nil, err
	}
	return blockSlots, blockCols, nil
}

func tpBlockClosed(g *ssaGraph, blockSlots map[uint32]tpShardDim, blockNodes map[int]bool, repInputs []uint32, globalSlots map[uint32]tpShardDim) bool {
	for s := range blockSlots {
		if g.isGraphOutput(s) {
			return false
		}
		for _, u := range g.uses(s) {
			if s < g.numInputs && u.op.GetWhileLoop() != nil {
				continue
			}
			if !blockNodes[u.idx] {
				return false
			}
		}
	}
	return !slices.ContainsFunc(repInputs, func(s uint32) bool {
		_, inBlock := blockSlots[s]
		_, inGlobal := globalSlots[s]
		return inBlock || inGlobal
	})
}

func stepTPBackward(g *ssaGraph, n *ssaNode, sd tpShardDim, worldSize int) ([]tpSlotDim, []uint32, error) {
	outS, args, op := g.meta(n.outputs[0]).GetShape(), n.op.GetArgs(), n.op.GetOp()
	switch {
	case tpUnaryOps[op]:
		if src, ok := firstSlotArg(n.op); ok && len(n.inputs) == 1 && sameValidShape(g.meta(src), g.meta(n.outputs[0]), false) {
			return []tpSlotDim{{src, sd}}, nil, nil
		}
	case op == "aten.to.dtype" || op == "aten._to_copy.default" || op == "aten.to.dtype_layout":
		if src, ok := parsePureCast(n.op); ok && len(n.inputs) == 1 && sameValidShape(g.meta(src), g.meta(n.outputs[0]), false) {
			return []tpSlotDim{{src, sd}}, nil, nil
		}
	case op == "aten.chunk.default" || op == "aten.split.Tensor":
		return stepTPChunkOrSplit(g, n, sd, worldSize)
	case op == "aten.add.Tensor" || op == "aten.sub.Tensor" || op == "aten.mul.Tensor" || op == "aten.div.Tensor" ||
		op == "aten.maximum.default" || op == "aten.masked_fill.Scalar" || op == "aten.masked_fill.Tensor" || op == "aten.where.self":
		return stepTPBroadcast(g, n, outS, sd)
	case op == "aten.transpose.int" && len(args) == 3 && len(n.op.GetKwargs()) == 0:
		src, okS := argSlot(args[0])
		d0, ok0 := argNormDim(args[1], len(outS))
		d1, ok1 := argNormDim(args[2], len(outS))
		if okS && ok0 && ok1 {
			nextDim := sd.dim
			if nextDim == d0 {
				nextDim = d1
			} else if nextDim == d1 {
				nextDim = d0
			}
			return []tpSlotDim{{src, tpShardDim{dim: nextDim, splitHalves: sd.splitHalves}}}, nil, nil
		}
	case op == "aten.permute.default":
		return stepTPPermute(g, n, outS, sd)
	case op == "aten.expand.default":
		return stepTPExpand(g, n, outS, sd)
	case op == "aten.slice.Tensor":
		return stepTPSlice(g, n, outS, sd)
	case op == "aten.select.int" || op == "aten.unbind.int":
		return stepTPSelectOrUnbind(g, n, outS, sd)
	case op == "aten.cat.default" || op == "aten.stack.default":
		return stepTPCatOrStack(g, n, outS, sd)
	case (op == "aten.amax.default" || op == "aten.sum.dim_IntList") && !sd.splitHalves:
		return stepTPReduce(g, n, outS, sd)
	case (op == "aten.softmax.int" || op == "aten._softmax.default") && !sd.splitHalves:
		return stepTPSoftmax(g, n, outS, sd)
	case op == "aten.einsum.default" && !sd.splitHalves:
		return stepTPEinsum(g, n, outS, sd)
	case (op == "aten.bmm.default" || op == "aten.matmul.default") && !sd.splitHalves:
		return stepTPMatmul(g, n, outS, sd)
	case tpViewOps[op] && len(args) == 2 && len(n.op.GetKwargs()) == 0 && isIntSeqArg(args[1]):
		if src, ok := argSlot(args[0]); ok && g.meta(src) != nil {
			if inDim, ok := viewShardDim(g.meta(src).GetShape(), outS, sd.dim, worldSize); ok {
				return []tpSlotDim{{src, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}}}, nil, nil
			}
			return nil, nil, fmt.Errorf("tp shard: view %v -> %v not shard-safe for %d", g.meta(src).GetShape(), outS, worldSize)
		}
	case tpShapePassOps[op] && len(n.inputs) == 1:
		if src, ok := firstSlotArg(n.op); ok && g.meta(src) != nil {
			inS := g.meta(src).GetShape()
			if op == "aten.squeeze.dim" && len(outS) != len(inS)-1 {
				return nil, nil, nil
			}
			if inDim, ok := viewShardDim(inS, outS, sd.dim, worldSize); ok {
				return []tpSlotDim{{src, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}}}, nil, nil
			}
			return nil, nil, fmt.Errorf("tp shard: shape op %s %v -> %v not shard-safe for %d", op, inS, outS, worldSize)
		}
	case op == "aten.scaled_dot_product_attention.default" && !sd.splitHalves:
		return stepTPSDPA(g, n, len(outS), sd.dim)
	}
	return nil, nil, nil
}

func optNormDim(a *pb.OpArg, rank int) (int, bool) {
	if a == nil || isNoneArg(a) {
		return 0, true
	}
	return argNormDim(a, rank)
}

func stepTPPermute(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.permute.default", 0, "self", "dims")
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	dims, okD := argIntSeq(b[1])
	if !okS || !okD || g.meta(src) == nil || len(dims) != len(outS) || len(g.meta(src).GetShape()) != len(outS) {
		return nil, nil, nil
	}
	seen, inDim := make([]bool, len(outS)), -1
	for outD, raw := range dims {
		d := normDim(raw, len(outS))
		if d < 0 || d >= len(outS) || seen[d] {
			return nil, nil, nil
		}
		seen[d] = true
		if outD == sd.dim {
			inDim = d
		}
	}
	if inDim < 0 || g.meta(src).GetShape()[inDim] != outS[sd.dim] {
		return nil, nil, nil
	}
	return []tpSlotDim{{src, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}}}, nil, nil
}

func stepTPExpand(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.expand.default", 0, "self", "size", "implicit")
	if !ok || !isIntSeqArg(b[1]) {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	if !okS || g.meta(src) == nil {
		return nil, nil, nil
	}
	inS := g.meta(src).GetShape()
	if inDim := sd.dim - (len(outS) - len(inS)); len(inS) <= len(outS) && inDim >= 0 && inS[inDim] == outS[sd.dim] {
		return []tpSlotDim{{src, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}}}, nil, nil
	}
	return nil, nil, nil
}

func stepTPSlice(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.slice.Tensor", 0, "self", "dim", "start", "end", "step")
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	if !okS || g.meta(src) == nil || len(g.meta(src).GetShape()) != len(outS) {
		return nil, nil, nil
	}
	inS := g.meta(src).GetShape()
	d, okD := optNormDim(b[1], len(inS))
	if !okD || inS[sd.dim] != outS[sd.dim] {
		return nil, nil, nil
	}
	end, okEnd := argInt(b[3])
	full := (isNoneArg(b[2]) || argIntEq(b[2], 0)) && (isNoneArg(b[3]) || (okEnd && end >= inS[d])) && (isNoneArg(b[4]) || argIntEq(b[4], 1))
	if d != sd.dim || full {
		return []tpSlotDim{{src, sd}}, nil, nil
	}
	return nil, nil, nil
}

func stepTPSelectOrUnbind(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	op := n.op.GetOp()
	b, ok := bindOp(n.op, "aten.select.int", 0, "self", "dim", "index")
	if op == "aten.unbind.int" {
		b, ok = bindOp(n.op, op, n.op.GetUnpackOutputs(), "self", "dim")
	}
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	if !okS || g.meta(src) == nil || len(g.meta(src).GetShape()) != len(outS)+1 {
		return nil, nil, nil
	}
	inS := g.meta(src).GetShape()
	d, okD := optNormDim(b[1], len(inS))
	if !okD || (op == "aten.unbind.int" && inS[d] != int64(len(n.outputs))) {
		return nil, nil, nil
	}
	inDim := sd.dim
	if d <= inDim {
		inDim++
	}
	if inS[inDim] != outS[sd.dim] {
		return nil, nil, nil
	}
	return []tpSlotDim{{src, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}}}, nil, nil
}

func stepTPCatOrStack(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	op := n.op.GetOp()
	b, ok := bindOp(n.op, op, 0, "tensors", "dim")
	if !ok {
		return nil, nil, nil
	}
	seq, okSeq := b[0].GetKind().(*pb.OpArg_SequenceVal)
	d, okD := optNormDim(b[1], len(outS))
	if !okSeq || len(seq.SequenceVal.GetItems()) == 0 || !okD || d == sd.dim {
		return nil, nil, nil
	}
	wantRank, inDim := len(outS), sd.dim
	if op == "aten.stack.default" {
		wantRank--
		if d < sd.dim {
			inDim--
		}
	}
	next := make([]tpSlotDim, 0, len(seq.SequenceVal.GetItems()))
	for _, it := range seq.SequenceVal.GetItems() {
		s, okS := argSlot(it)
		if !okS || g.meta(s) == nil || len(g.meta(s).GetShape()) != wantRank || g.meta(s).GetShape()[inDim] != outS[sd.dim] {
			return nil, nil, nil
		}
		next = append(next, tpSlotDim{s, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}})
	}
	return next, nil, nil
}

func stepTPSoftmax(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	op := n.op.GetOp()
	b, ok := bindOp(n.op, "aten.softmax.int", 0, "self", "dim", "dtype")
	if op == "aten._softmax.default" {
		b, ok = bindOp(n.op, op, 0, "self", "dim", "half_to_float")
	}
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	d, okD := argNormDim(b[1], len(outS))
	if !okS || !okD || d == sd.dim || !sameValidShape(g.meta(src), g.meta(n.outputs[0]), false) {
		return nil, nil, nil
	}
	return []tpSlotDim{{src, sd}}, nil, nil
}

func stepTPChunkOrSplit(g *ssaGraph, n *ssaNode, sd tpShardDim, worldSize int) ([]tpSlotDim, []uint32, error) {
	if sd.splitHalves || n.op.GetUnpackOutputs() != 2 || len(n.outputs) != 2 {
		return nil, nil, nil
	}
	op := n.op.GetOp()
	sizeParam := "chunks"
	if op == "aten.split.Tensor" {
		sizeParam = "split_size"
	}
	b, ok := bindOp(n.op, op, 2, "self", sizeParam, "dim")
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	sizeArg, okSz := argInt(b[1])
	if !okS || !okSz {
		return nil, nil, nil
	}
	sm, om0, om1 := g.meta(src), g.meta(n.outputs[0]), g.meta(n.outputs[1])
	if sm == nil || !sameValidShape(om0, om1, true) || len(sm.GetShape()) != len(om0.GetShape()) {
		return nil, nil, nil
	}
	srcS, outS := sm.GetShape(), om0.GetShape()
	splitDim, okD := optNormDim(b[2], len(srcS))
	if !okD || splitDim != sd.dim || outS[splitDim] <= 0 || outS[splitDim]%int64(worldSize) != 0 {
		return nil, nil, nil
	}
	if op == "aten.chunk.default" {
		if sizeArg != 2 {
			return nil, nil, nil
		}
	} else if sizeArg != outS[splitDim] {
		return nil, nil, nil
	}
	for d, s := range srcS {
		if d == splitDim {
			if s%2 != 0 || s/2 != outS[d] {
				return nil, nil, nil
			}
		} else if s != outS[d] {
			return nil, nil, nil
		}
	}
	return []tpSlotDim{{src, tpShardDim{dim: splitDim, splitHalves: true}}}, nil, nil
}

func stepTPBroadcast(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	var b []*pb.OpArg
	var ok bool
	switch op := n.op.GetOp(); op {
	case "aten.add.Tensor", "aten.sub.Tensor":
		if b, ok = bindOp(n.op, op, 0, "self", "other", "alpha"); ok {
			if _, isSlot := argSlot(b[2]); isSlot {
				return nil, nil, nil
			}
			b = b[:2]
		}
	case "aten.mul.Tensor", "aten.div.Tensor", "aten.maximum.default":
		b, ok = bindOp(n.op, op, 0, "self", "other")
	case "aten.masked_fill.Scalar":
		if b, ok = bindOp(n.op, op, 0, "self", "mask", "value"); ok {
			if _, isSlot := argSlot(b[2]); b[2] == nil || isSlot {
				return nil, nil, nil
			}
			b = b[:2]
		}
	case "aten.masked_fill.Tensor":
		b, ok = bindOp(n.op, op, 0, "self", "mask", "value")
	case "aten.where.self":
		b, ok = bindOp(n.op, op, 0, "condition", "self", "other")
	}
	if !ok {
		return nil, nil, nil
	}
	return stepTPBroadcastArgs(g, b, outS, sd)
}

func stepTPBroadcastArgs(g *ssaGraph, args []*pb.OpArg, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	var sharded []tpSlotDim
	var rep []uint32
	for _, a := range args {
		s, ok := argSlot(a)
		if !ok {
			switch a.GetKind().(type) {
			case *pb.OpArg_FloatVal, *pb.OpArg_IntVal, *pb.OpArg_BoolVal:
				continue
			default:
				return nil, nil, nil
			}
		}
		if g.meta(s) == nil || len(g.meta(s).GetShape()) > len(outS) {
			return nil, nil, nil
		}
		inS := g.meta(s).GetShape()
		if inDim := sd.dim - (len(outS) - len(inS)); inDim < 0 || inS[inDim] == 1 {
			rep = append(rep, s)
		} else if inS[inDim] == outS[sd.dim] {
			sharded = append(sharded, tpSlotDim{s, tpShardDim{dim: inDim, splitHalves: sd.splitHalves}})
		} else {
			return nil, nil, nil
		}
	}
	return sharded, rep, nil
}

func stepTPReduce(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.amax.default", 0, "self", "dim", "keepdim")
	if n.op.GetOp() == "aten.sum.dim_IntList" {
		b, ok = bindOp(n.op, "aten.sum.dim_IntList", 0, "self", "dim", "keepdim", "dtype")
	}
	if !ok {
		return nil, nil, nil
	}
	src, okS := argSlot(b[0])
	dims, okD := argIntSeq(b[1])
	if !okS || !okD || len(dims) == 0 || g.meta(src) == nil {
		return nil, nil, nil
	}
	inS, keepdim := g.meta(src).GetShape(), false
	if b[2] != nil && !isNoneArg(b[2]) {
		kd, okK := argBool(b[2])
		if !okK {
			return nil, nil, nil
		}
		keepdim = kd
	}
	reduced, nRed := make([]bool, len(inS)), 0
	for _, raw := range dims {
		d := normDim(raw, len(inS))
		if d < 0 || d >= len(inS) {
			return nil, nil, nil
		}
		if !reduced[d] {
			reduced[d], nRed = true, nRed+1
		}
	}
	inDim := -1
	if keepdim && len(outS) == len(inS) && !reduced[sd.dim] {
		inDim = sd.dim
	} else if !keepdim && len(outS) == len(inS)-nRed {
		for d, outIdx := 0, 0; d < len(inS); d++ {
			if !reduced[d] {
				if outIdx == sd.dim {
					inDim = d
					break
				}
				outIdx++
			}
		}
	}
	if inDim < 0 || inS[inDim] != outS[sd.dim] {
		return nil, nil, nil
	}
	return []tpSlotDim{{src, tpShardDim{dim: inDim}}}, nil, nil
}

func stepTPEinsum(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	b, ok := bindOp(n.op, "aten.einsum.default", 0, "equation", "tensors", "path")
	if !ok || len(n.inputs) > 2 {
		return nil, nil, nil
	}
	eqArg, okEq := b[0].GetKind().(*pb.OpArg_StringVal)
	seq, okSeq := b[1].GetKind().(*pb.OpArg_SequenceVal)
	if !okEq || !okSeq || len(seq.SequenceVal.GetItems()) != 2 {
		return nil, nil, nil
	}
	inPart, outSub, hasArrow := strings.Cut(strings.ReplaceAll(eqArg.StringVal, " ", ""), "->")
	sub0, sub1, hasComma := strings.Cut(inPart, ",")
	if !hasArrow || !hasComma || strings.Contains(sub1, ",") || len(outSub) != len(outS) {
		return nil, nil, nil
	}
	for _, sub := range []string{sub0, sub1, outSub} {
		for i := range len(sub) {
			if c := sub[i]; !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
				return nil, nil, nil
			}
		}
	}
	c := outSub[sd.dim]
	if strings.Count(outSub, string(c)) != 1 {
		return nil, nil, nil
	}
	subs := [2]string{sub0, sub1}
	var sharded []tpSlotDim
	var rep []uint32
	for i, it := range seq.SequenceVal.GetItems() {
		s, okS := argSlot(it)
		if !okS || g.meta(s) == nil || len(g.meta(s).GetShape()) != len(subs[i]) {
			return nil, nil, nil
		}
		if cnt := strings.Count(subs[i], string(c)); cnt == 0 {
			rep = append(rep, s)
		} else if idx := strings.IndexByte(subs[i], c); cnt == 1 && g.meta(s).GetShape()[idx] == outS[sd.dim] {
			sharded = append(sharded, tpSlotDim{s, tpShardDim{dim: idx}})
		} else {
			return nil, nil, nil
		}
	}
	return sharded, rep, nil
}

func stepTPMatmul(g *ssaGraph, n *ssaNode, outS []int64, sd tpShardDim) ([]tpSlotDim, []uint32, error) {
	op, otherName := n.op.GetOp(), "other"
	if op == "aten.bmm.default" {
		otherName = "mat2"
	}
	b, ok := bindOp(n.op, op, 0, "self", otherName)
	if !ok {
		return nil, nil, nil
	}
	s0, ok0 := argSlot(b[0])
	s1, ok1 := argSlot(b[1])
	if !ok0 || !ok1 || g.meta(s0) == nil || g.meta(s1) == nil {
		return nil, nil, nil
	}
	ls, rs, r := g.meta(s0).GetShape(), g.meta(s1).GetShape(), len(outS)
	if len(ls) < 2 || len(rs) < 2 || r != max(len(ls), len(rs)) ||
		(op == "aten.bmm.default" && (r != 3 || len(ls) != 3 || len(rs) != 3 || ls[0] != rs[0])) ||
		ls[len(ls)-1] != rs[len(rs)-2] || ls[len(ls)-2] != outS[r-2] || rs[len(rs)-1] != outS[r-1] {
		return nil, nil, nil
	}
	switch sd.dim {
	case r - 2:
		return []tpSlotDim{{s0, tpShardDim{dim: len(ls) - 2}}}, []uint32{s1}, nil
	case r - 1:
		return []tpSlotDim{{s1, tpShardDim{dim: len(rs) - 1}}}, []uint32{s0}, nil
	default:
		return stepTPBroadcastArgs(g, b[:2], outS, tpShardDim{dim: sd.dim})
	}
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
		qkv[i] = tpSlotDim{s, tpShardDim{dim: 1}}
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

func markTPWeightUse(uses map[uint32]map[int]bool, slot uint32, nodeIdx int) {
	if uses[slot] == nil {
		uses[slot] = map[int]bool{}
	}
	uses[slot][nodeIdx] = true
}

func assignTPLinearWeight(g *ssaGraph, dst map[uint32]tpShardDim, uses map[uint32]map[int]bool, lin tpLinear, rawDim, rhsDim int) {
	if lin.isFP8 {
		dst[lin.rhs] = tpShardDim{dim: rawDim}
		markTPWeightUse(uses, lin.rhs, int(lin.node))
		dst[lin.scale] = tpShardDim{dim: rawDim}
		markTPWeightUse(uses, lin.scale, int(lin.node))
		return
	}
	if !lin.hasRawW {
		dst[lin.rhs] = tpShardDim{dim: rhsDim}
		markTPWeightUse(uses, lin.rhs, int(lin.node))
		return
	}
	dst[lin.rawW] = tpShardDim{dim: rawDim}
	markTPWeightUse(uses, lin.rawW, g.producer(lin.wChain[len(lin.wChain)-1]).idx)
	for _, s := range lin.wChain {
		dst[s] = tpShardDim{dim: rhsDim}
	}
}

type tpVocabCandidate struct {
	plan *tpGraphPlan
	cl   tpLinear
}

type tpHandleUseMap map[*tpGraphPlan]map[uint32]map[int]bool

func collectTPVocabCandidates(plan *tpGraphPlan, linears map[int]tpLinear, worldSize int, allowWhileLoopUses bool, outerBound *outerBoundProvenance) {
	g := plan.g
	for i := range g.nodes {
		cl, ok := linears[i]
		if !ok || cl.isFP8 {
			continue
		}
		outSlot := g.nodes[i].outputs[0]
		outFeatures := g.meta(outSlot).GetShape()[1]
		if outFeatures < tpMinVocabGatherOutFeatures || !isVocabOutputLinear(g, outSlot, outFeatures) {
			continue
		}
		if cl.hasBias && (cl.lhs == cl.bias || cl.rhs == cl.bias || (cl.hasRawW && cl.rawW == cl.bias) ||
			!isShardableBound(g, cl.bias, allowWhileLoopUses, outerBound)) {
			continue
		}
		if outFeatures%int64(worldSize) != 0 {
			plan.lastErr = fmt.Errorf("tp shard: vocab dim %d not divisible by %d", outFeatures, worldSize)
			continue
		}
		plan.vocabCandidates = append(plan.vocabCandidates, cl)
	}
}

func tpLinearWeightSlot(g *ssaGraph, cl tpLinear) (uint32, tpShardDim, int) {
	if cl.hasRawW {
		return cl.rawW, tpShardDim{dim: 0}, g.producer(cl.wChain[len(cl.wChain)-1]).idx
	}
	return cl.rhs, tpShardDim{dim: 1}, int(cl.node)
}

func collectAllVocabCandidates(p *tpGraphPlan, out *[]tpVocabCandidate) {
	for _, cl := range p.vocabCandidates {
		*out = append(*out, tpVocabCandidate{plan: p, cl: cl})
	}
	for i := range p.g.nodes {
		if lp := p.loopPlans[i]; lp != nil {
			collectAllVocabCandidates(lp.body, out)
		}
	}
}

func commitTPVocabOutputs(root *tpGraphPlan, worldSize int) {
	var all []tpVocabCandidate
	collectAllVocabCandidates(root, &all)
	groups := map[uint64][]tpVocabCandidate{}
	var order []uint64
	for _, c := range all {
		wSlot, _, _ := tpLinearWeightSlot(c.plan.g, c.cl)
		h := c.plan.g.boundInputs[wSlot]
		if h == 0 {
			continue
		}
		if _, seen := groups[h]; !seen {
			order = append(order, h)
		}
		groups[h] = append(groups[h], c)
	}
	addUse := func(uses map[uint64]tpHandleUseMap, h uint64, p *tpGraphPlan, slot uint32, nodeIdx int) {
		if uses[h] == nil {
			uses[h] = tpHandleUseMap{}
		}
		if uses[h][p] == nil {
			uses[h][p] = map[uint32]map[int]bool{}
		}
		markTPWeightUse(uses[h][p], slot, nodeIdx)
	}
	for _, wHandle := range order {
		group := groups[wHandle]
		handleDims, handleUses := map[uint64]tpShardDim{}, map[uint64]tpHandleUseMap{}
		ok := true
		for _, c := range group {
			p, cl := c.plan, c.cl
			outSlot := p.g.nodes[cl.node].outputs[0]
			wSlot, wSD, wUseIdx := tpLinearWeightSlot(p.g, cl)
			if slices.ContainsFunc(append([]uint32{cl.lhs, outSlot}, cl.wChain...), func(s uint32) bool { _, taken := p.slotDim[s]; return taken }) {
				ok = false
				break
			}
			if prev, exists := handleDims[wHandle]; exists && prev != wSD {
				ok = false
				break
			}
			handleDims[wHandle] = wSD
			addUse(handleUses, wHandle, p, wSlot, wUseIdx)
			if cl.hasBias {
				bHandle := p.g.boundInputs[cl.bias]
				if bHandle == 0 || bHandle == wHandle {
					ok = false
					break
				}
				handleDims[bHandle] = tpShardDim{dim: 0}
				addUse(handleUses, bHandle, p, cl.bias, int(cl.node))
			}
		}
		for h, sd := range handleDims {
			if ok && !canShardBoundHandle(root, h, sd, handleUses[h], worldSize) {
				ok = false
			}
		}
		if !ok {
			continue
		}
		for h, sd := range handleDims {
			propagateBoundHandleDim(root, h, sd)
		}
		for _, c := range group {
			p, cl := c.plan, c.cl
			assignTPLinearWeight(p.g, p.slotDim, p.weightUses, cl, 0, 1)
			if cl.hasBias {
				p.slotDim[cl.bias] = tpShardDim{dim: 0}
				markTPWeightUse(p.weightUses, cl.bias, int(cl.node))
			}
			p.gatherLinears[int(cl.node)] = cl
			root.blocks++
		}
	}
}

func canShardBoundHandle(root *tpGraphPlan, h uint64, sd tpShardDim, usesForH tpHandleUseMap, worldSize int) bool {
	found := false
	for s, bh := range root.g.boundInputs {
		if bh != h {
			continue
		}
		found = true
		m := root.g.meta(s)
		if m == nil || sd.dim >= len(m.GetShape()) || m.GetShape()[sd.dim] <= 0 || m.GetShape()[sd.dim]%int64(worldSize) != 0 ||
			!canShardHandleSlot(root, s, sd, usesForH) {
			return false
		}
	}
	return found
}

func canShardHandleSlot(p *tpGraphPlan, s uint32, sd tpShardDim, usesForH tpHandleUseMap) bool {
	if p.g.isGraphOutput(s) {
		return false
	}
	if prev, ok := p.slotDim[s]; ok && prev != sd {
		return false
	}
	for _, u := range p.g.uses(s) {
		wl := u.op.GetWhileLoop()
		if wl == nil {
			if !p.weightUses[s][u.idx] && !usesForH[p][s][u.idx] {
				return false
			}
			continue
		}
		if slices.Contains(wl.GetCarriedSlots(), s) {
			return false
		}
		lp, nCarried := p.loopPlans[u.idx], len(wl.GetCarriedSlots())
		for j, inv := range wl.GetInvariantSlots() {
			if inv != s {
				continue
			}
			loc := uint32(nCarried + j)
			if lp.condUsed[loc] ||
				!sameValidShape(p.g.meta(s), lp.body.g.meta(loc), true) ||
				(len(wl.GetCond().GetSlotMeta()) > 0 && !sameValidShape(p.g.meta(s), wl.GetCond().GetSlotMeta()[loc], true)) ||
				!canShardHandleSlot(lp.body, loc, sd, usesForH) {
				return false
			}
		}
	}
	return true
}

func propagateBoundHandleDim(root *tpGraphPlan, h uint64, sd tpShardDim) {
	var prop func(p *tpGraphPlan, s uint32)
	prop = func(p *tpGraphPlan, s uint32) {
		p.slotDim[s] = sd
		for _, u := range p.g.uses(s) {
			wl := u.op.GetWhileLoop()
			if wl == nil {
				continue
			}
			lp, nCarried := p.loopPlans[u.idx], len(wl.GetCarriedSlots())
			for j, inv := range wl.GetInvariantSlots() {
				if inv == s {
					prop(lp.body, uint32(nCarried+j))
				}
			}
		}
	}
	for s, bh := range root.g.boundInputs {
		if bh == h {
			prop(root, s)
		}
	}
}

func isVocabOutputLinear(g *ssaGraph, startSlot uint32, vocab int64) bool {
	for cur, step := startSlot, 0; step < maxFusionArgDepth; step++ {
		if g.isGraphOutput(cur) {
			return true
		}
		curRank, uses := len(g.meta(cur).GetShape()), g.uses(cur)
		if slices.ContainsFunc(uses, func(u *ssaNode) bool { return isLastDimArgmax(u.op, cur, curRank) }) {
			return true
		}
		if len(uses) != 1 {
			return false
		}
		u := uses[0]
		if !u.pure || u.op.GetUnpackOutputs() != 0 || len(u.outputs) != 1 {
			return false
		}
		next := u.outputs[0]
		if nm := g.meta(next); nm == nil || len(nm.GetShape()) == 0 || nm.GetShape()[len(nm.GetShape())-1] != vocab || !isVocabPassthroughOp(u, cur, curRank) {
			return false
		}
		cur = next
	}
	return false
}

func isVocabPassthroughOp(u *ssaNode, cur uint32, curRank int) bool {
	op := u.op.GetOp()
	switch {
	case tpViewOps[op] || tpShapePassOps[op] || op == "aten.contiguous.default" || op == "aten.clone.default" || op == "aten.alias.default" || op == "aten.detach.default":
		src, ok := firstSlotArg(u.op)
		return ok && src == cur && len(u.inputs) == 1
	case op == "aten.to.dtype" || op == "aten._to_copy.default" || op == "aten.to.dtype_layout":
		src, ok := parsePureCast(u.op)
		return ok && src == cur && len(u.inputs) == 1
	case op == "aten.select.int" || op == "aten.slice.Tensor":
		names := []string{"self", "dim", "index"}
		if op == "aten.slice.Tensor" {
			names = []string{"self", "dim", "start", "end", "step"}
		}
		b, ok := bindOp(u.op, op, 0, names...)
		if !ok {
			return false
		}
		src, okS := argSlot(b[0])
		d, okD := optNormDim(b[1], curRank)
		return okS && src == cur && okD && d != curRank-1
	default:
		return false
	}
}

func isLastDimArgmax(op *pb.FunctionOp, slot uint32, rank int) bool {
	b, ok := bindOp(op, "aten.argmax.default", 0, "self", "dim", "keepdim")
	if !ok {
		return false
	}
	if src, okS := argSlot(b[0]); !okS || src != slot {
		return false
	}
	if b[1] == nil || isNoneArg(b[1]) {
		return rank == 1
	}
	d, okD := argNormDim(b[1], rank)
	return okD && d == rank-1
}

func commitTPWeights(g *ssaGraph, dst map[uint32]tpShardDim, uses map[uint32]map[int]bool, blockSlots map[uint32]tpShardDim, rl tpLinear, cols map[int]tpLinear) {
	maps.Copy(dst, blockSlots)
	for s := range blockSlots {
		if s < g.numInputs {
			for _, u := range g.uses(s) {
				if u.op.GetWhileLoop() == nil {
					markTPWeightUse(uses, s, u.idx)
				}
			}
		}
	}
	assignTPLinearWeight(g, dst, uses, rl, 1, 0)
	for _, cl := range cols {
		assignTPLinearWeight(g, dst, uses, cl, 0, 1)
		if cl.hasBias {
			dst[cl.bias] = tpShardDim{dim: 0}
			markTPWeightUse(uses, cl.bias, int(cl.node))
		}
	}
}

func commitTPMoEWeights(dst map[uint32]tpShardDim, uses map[uint32]map[int]bool, blockSlots map[uint32]tpShardDim, rm tpMoEProj, cols map[int]tpColMoE) {
	markUse := func(slot uint32, nodeIdx int) {
		if uses[slot] == nil {
			uses[slot] = map[int]bool{}
		}
		uses[slot][nodeIdx] = true
	}
	assign := func(p tpMoEProj, sd tpShardDim) {
		dst[p.weight] = sd
		markUse(p.weight, int(p.node))
		if p.quant != tpMoEBF16 {
			dst[p.scale] = sd
			markUse(p.scale, int(p.node))
		}
	}
	maps.Copy(dst, blockSlots)
	assign(rm, tpShardDim{dim: 2})
	for _, col := range cols {
		assign(col.proj, tpShardDim{dim: 1, splitHalves: col.splitHalves})
	}
}

type weightShardKey struct {
	sharded     bool
	dim         int
	splitHalves bool
}

func buildWeightShardSpecs(g *ssaGraph, worldSize int, slotDim map[uint32]tpShardDim) ([]WeightShardSpec, error) {
	handles, dyn := g.req.GetBoundInputHandles(), g.req.GetNumInputs()
	seen, specs := make(map[uint64]weightShardKey, len(handles)), make([]WeightShardSpec, len(handles))
	for i, h := range handles {
		slot := dyn + uint32(i)
		sd, sharded := slotDim[slot]
		key := weightShardKey{sharded: sharded, dim: sd.dim, splitHalves: sd.splitHalves}
		if prev, ok := seen[h]; ok && prev != key {
			return nil, fmt.Errorf("tp shard: bound handle %d has conflicting shard dims", h)
		}
		seen[h] = key
		meta := g.meta(slot)
		shape, rankShapes := slices.Clone(meta.GetShape()), make([][]int64, worldSize)
		if sharded {
			shape[sd.dim] /= int64(worldSize)
		}
		for r := range worldSize {
			rankShapes[r] = slices.Clone(shape)
		}
		specs[i] = WeightShardSpec{
			Handle:      h,
			Dtype:       canonicalDtype(meta.GetDtype()),
			Sharded:     sharded,
			Dim:         sd.dim,
			SplitHalves: sd.splitHalves,
			RankShapes:  rankShapes,
		}
	}
	return specs, nil
}

func buildTPRankRequest(plan *tpGraphPlan, worldSize int, slotDim map[uint32]tpShardDim) (*pb.DefineFunctionRequest, error) {
	g := plan.g
	outReq, slotMap := proto.CloneOf(g.req), make([]uint32, len(g.slots))
	extra := len(plan.rowLinears)*2 + len(plan.rowMoEs) + len(plan.gatherLinears)
	outReq.Ops = make([]*pb.FunctionOp, 0, len(g.nodes)+extra)
	outReq.SlotMeta = make([]*pb.SlotMeta, 0, len(g.slots)+extra)
	shardedMeta := func(slot uint32) *pb.SlotMeta {
		m := proto.CloneOf(g.meta(slot))
		if sd, ok := slotDim[slot]; ok {
			m.Shape[sd.dim] /= int64(worldSize)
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
			var out uint32
			if rl.isFP8 {
				noneVal := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
				out = emit(&pb.FunctionOp{
					Op:           fp8BlockLinearWorkerOp,
					Args:         []*pb.OpArg{opSlotArg(slotMap[rl.lhs]), opSlotArg(slotMap[rl.rhs]), opSlotArg(slotMap[rl.scale]), noneVal, intOpArg(rl.blockN), intOpArg(rl.blockK)},
					ProvenanceId: prov,
				}, proto.CloneOf(outMeta))
			} else {
				out = emit(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{opSlotArg(slotMap[rl.lhs]), opSlotArg(slotMap[rl.rhs])}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			}
			out = emit(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(out)}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			if rl.hasBias {
				out = emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(out), opSlotArg(slotMap[rl.bias])}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			}
			slotMap[n.outputs[0]] = out
			continue
		}
		if _, isGather := plan.gatherLinears[i]; isGather {
			prov, outMeta := n.op.GetProvenanceId(), g.meta(n.outputs[0])
			localMeta := proto.CloneOf(outMeta)
			localMeta.Shape[1] /= int64(worldSize)
			out := emit(cloneShardedOp(g, n, slotMap, slotDim, worldSize), localMeta)
			out = emit(&pb.FunctionOp{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(out), intOpArg(-1)}, ProvenanceId: prov}, proto.CloneOf(outMeta))
			slotMap[n.outputs[0]] = out
			continue
		}
		if _, isRowMoE := plan.rowMoEs[i]; isRowMoE {
			prov, outMeta := n.op.GetProvenanceId(), g.meta(n.outputs[0])
			out := emit(cloneShardedOp(g, n, slotMap, slotDim, worldSize), proto.CloneOf(outMeta))
			out = emit(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(out)}, ProvenanceId: prov}, proto.CloneOf(outMeta))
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
			op = cloneShardedOp(g, n, slotMap, slotDim, worldSize)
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

func buildTPWhileLoopOp(origOp *pb.FunctionOp, lp *tpLoopPlan, slotMap []uint32, outerSlotDim map[uint32]tpShardDim, worldSize int) (*pb.FunctionOp, error) {
	cloned := proto.CloneOf(origOp)
	visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
	origWL, wl := origOp.GetWhileLoop(), cloned.GetWhileLoop()
	nCarried, childSlotDim := len(origWL.GetCarriedSlots()), maps.Clone(lp.body.slotDim)
	for j, os := range origWL.GetInvariantSlots() {
		sd, ok := outerSlotDim[os]
		if !ok {
			continue
		}
		loc := uint32(nCarried + j)
		childSlotDim[loc] = sd
		if int(loc) < len(wl.GetCond().GetSlotMeta()) {
			wl.Cond.SlotMeta[loc].Shape[sd.dim] /= int64(worldSize)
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

func cloneShardedOp(g *ssaGraph, n *ssaNode, slotMap []uint32, slotDim map[uint32]tpShardDim, worldSize int) *pb.FunctionOp {
	cloned := proto.CloneOf(n.op)
	visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
	sd, ok := slotDim[n.outputs[0]]
	if !ok {
		return cloned
	}
	switch {
	case tpViewOps[cloned.GetOp()] || cloned.GetOp() == "aten.expand.default":
		var sizeArg *pb.OpArg
		if len(cloned.GetArgs()) >= 2 {
			sizeArg = cloned.GetArgs()[1]
		} else {
			for _, kw := range cloned.GetKwargs() {
				if kw.GetName() == "size" {
					sizeArg = kw.GetValue()
					break
				}
			}
		}
		if items := sizeArg.GetSequenceVal().GetItems(); sd.dim < len(items) {
			if iv, ok := argInt(items[sd.dim]); ok && iv > 0 {
				items[sd.dim] = intOpArg(iv / int64(worldSize))
			}
		}
	case cloned.GetOp() == "aten.split.Tensor":
		b, ok := bindOp(cloned, "aten.split.Tensor", 2, "self", "split_size", "dim")
		if !ok {
			return cloned
		}
		m := g.meta(n.outputs[0])
		if m == nil {
			return cloned
		}
		if splitDim, okD := optNormDim(b[2], len(m.GetShape())); okD && splitDim == sd.dim {
			if iv, okI := argInt(b[1]); okI && iv > 0 && iv%int64(worldSize) == 0 {
				b[1].Kind = &pb.OpArg_IntVal{IntVal: iv / int64(worldSize)}
			}
		}
	}
	return cloned
}
