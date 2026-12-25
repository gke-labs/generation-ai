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

// ShardDefineFunctionTP partitions Megatron-style column-parallel to
// row-parallel linear blocks across worldSize ranks, inserts
// vxpu.tp_all_reduce_sum.default after each row-parallel matmul, and returns
// per-rank requests with a bound-weight sharding manifest.
func ShardDefineFunctionTP(req *pb.DefineFunctionRequest, worldSize int) (*TPShardedPlan, error) {
	if worldSize < 2 || req == nil || hasWhileLoop(req.GetOps()) {
		return nil, fmt.Errorf("tp shard: requires world_size >= 2 and a loop-free request")
	}
	g, ok := newSSAGraph(req)
	if !ok || len(g.boundInputs) == 0 {
		return nil, fmt.Errorf("tp shard: invalid SSA graph or missing bound weights")
	}
	linears, slotDim, rowLinears := map[int]tpLinear{}, map[uint32]int{}, map[int]tpLinear{}
	var lastErr error
	for i := range g.nodes {
		rl, ok := parseTPLinear(g, &g.nodes[i])
		if !ok {
			continue
		}
		blockSlots, blockCols, err := traceTPBlock(g, linears, rl, worldSize, slotDim)
		if err != nil {
			lastErr = err
		}
		if err == nil && len(blockCols) > 0 {
			commitTPWeights(slotDim, blockSlots, rl, blockCols)
			rowLinears[i] = rl
			for ci := range blockCols {
				delete(linears, ci)
			}
			continue
		}
		linears[i] = rl
	}
	if len(rowLinears) == 0 {
		if lastErr != nil {
			return nil, lastErr
		}
		return nil, fmt.Errorf("tp shard: no shardable Megatron TP blocks found")
	}
	specs, err := buildWeightShardSpecs(g, worldSize, slotDim)
	if err != nil {
		return nil, err
	}
	baseReq, err := buildTPRankRequest(g, worldSize, slotDim, rowLinears)
	if err != nil {
		return nil, err
	}
	ranks := make([]*pb.DefineFunctionRequest, worldSize)
	for r := range ranks {
		ranks[r] = proto.CloneOf(baseReq)
	}
	return &TPShardedPlan{WorldSize: worldSize, RankRequests: ranks, WeightShards: specs, ShardedBlocks: len(rowLinears)}, nil
}

func isExclusiveBound(g *ssaGraph, s uint32) bool {
	return g.boundInputs[s] != 0 && !g.isGraphOutput(s) && g.useCount(s) == 1 && !isMutatedPath(g, []uint32{s})
}

func parseTPLinear(g *ssaGraph, n *ssaNode) (tpLinear, bool) {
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
		return lin, isExclusiveBound(g, mem.wSlot)
	}
	for cur := mem.wSlot; cur != mem.rawWeight; {
		src, ok := firstSlotArg(g.producer(cur).op)
		if !ok || g.isGraphOutput(cur) || g.useCount(cur) != 1 {
			return tpLinear{}, false
		}
		lin.wChain, cur = append(lin.wChain, cur), src
	}
	lin.rawW, lin.hasRawW = mem.rawWeight, true
	return lin, isExclusiveBound(g, mem.rawWeight)
}

func traceTPBlock(g *ssaGraph, linears map[int]tpLinear, rl tpLinear, worldSize int, globalSlots map[uint32]int) (map[uint32]int, map[int]tpLinear, error) {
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
			if cur.dim != 1 || (cl.hasBias && !isExclusiveBound(g, cl.bias)) {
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

func commitTPWeights(dst, blockSlots map[uint32]int, rl tpLinear, cols map[int]tpLinear) {
	assign := func(lin tpLinear, rawDim, rhsDim int) {
		if !lin.hasRawW {
			dst[lin.rhs] = rhsDim
			return
		}
		dst[lin.rawW] = rawDim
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

func buildTPRankRequest(g *ssaGraph, worldSize int, slotDim map[uint32]int, rowLinears map[int]tpLinear) (*pb.DefineFunctionRequest, error) {
	outReq, slotMap := proto.CloneOf(g.req), make([]uint32, len(g.slots))
	outReq.Ops, outReq.SlotMeta = make([]*pb.FunctionOp, 0, len(g.nodes)+len(rowLinears)*2), make([]*pb.SlotMeta, 0, len(g.slots)+len(rowLinears)*2)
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
		if rl, isRow := rowLinears[i]; isRow {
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
		start := emit(cloneShardedOp(n, slotMap, slotDim, worldSize), outs...)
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
