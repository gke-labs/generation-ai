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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	pagedKVRuleName           = "paged_kv"
	pagedKVWriteWorkerOp      = "vxpu.paged_kv_write.default"
	pagedGQAAttentionWorkerOp = "vxpu.paged_gqa_attention.default"
	// pagedKVMaxTotalBlocks caps B*max_blocks at rewrite time so the block
	// allocator fits well within int32 indices and bounded router memory.
	pagedKVMaxTotalBlocks int64 = 1 << 20
)

type pagedKVLayer struct {
	// attnIdx, kUpd, and vUpd are the SSA node indices of attention and K/V updates.
	attnIdx, kUpd, vUpd int
	// kBase, vBase, kSrc, vSrc, qSlot, and posSlot are the matched SSA slots.
	kBase, vBase, kSrc, vSrc, qSlot, posSlot uint32
	// scale is the attention scale argument forwarded to paged_gqa_attention.
	scale *pb.OpArg
}

// pagedKVSlot describes one dynamic KV cache input slot rewritten to a paged
// pool tensor of shape [numBlocks, H_kv, pageSize, D].
type pagedKVSlot struct {
	// slot is the dynamic input slot index in the original DefineFunctionRequest.
	slot uint32
	// shape is the paged pool tensor shape [numBlocks, H_kv, pageSize, D].
	shape []int64
	// dtype is the canonical PyTorch dtype name of the paged pool tensor.
	dtype string
}

// pagedKVFunctionPlan records the KV cache slots and block table geometry for a
// DefineFunction graph rewritten by rewritePagedKV.
type pagedKVFunctionPlan struct {
	// origNumInputs is the client-visible dynamic input count before appending the block_table slot.
	origNumInputs uint32
	// batchSize is the static batch dimension B of the rewritten KV caches.
	batchSize int64
	// sMax is the logical static KV cache sequence capacity S_max.
	sMax int64
	// pageSize is the physical KV page size in tokens.
	pageSize int64
	// maxBlocks is the number of logical blocks per sequence, ceil(S_max/pageSize).
	maxBlocks int64
	// slots lists each dynamic KV cache input slot rewritten to a paged pool.
	slots []pagedKVSlot
}

func matchGqaAttentionUnbounded(g *ssaGraph, root *ssaNode) *ssaRewrite {
	prev := g.allowUnboundedGQARows
	g.allowUnboundedGQARows = true
	rw := matchGqaAttention(g, root)
	g.allowUnboundedGQARows = prev
	return rw
}

// rewritePagedKVForDefineFunction rewrites contiguous static KV cache updates
// and attention ops into paged KV pool ops. When req still contains causal-mask
// SDPA ops (for example on CPU or for prefill lengths above gqaAttentionMaxRows),
// it speculatively lowers those SDPA ops into vxpu.gqa_attention.default and
// keeps the result only if paged KV lowering succeeds across the entire graph.
func rewritePagedKVForDefineFunction(req *pb.DefineFunctionRequest, pageSize int64) (*pb.DefineFunctionRequest, *pagedKVFunctionPlan, int) {
	if out, plan, count := rewritePagedKV(req, pageSize); count > 0 {
		return out, plan, count
	}
	if req == nil || pageSize <= 0 || !slices.ContainsFunc(req.GetOps(), func(op *pb.FunctionOp) bool {
		return op.GetOp() == "aten.scaled_dot_product_attention.default"
	}) {
		return req, nil, 0
	}
	cand, gqaSummary := rewriteDefineFunctionWithRuleSummary(req, []ssaRewriteRule{{
		name:  gqaAttentionRuleName,
		match: matchGqaAttentionUnbounded,
	}})
	if len(gqaSummary) == 0 {
		return req, nil, 0
	}
	if out, plan, count := rewritePagedKV(cand, pageSize); count > 0 {
		return out, plan, count
	}
	return req, nil, 0
}

// rewritePagedKV rewrites contiguous static KV cache updates and
// vxpu.gqa_attention.default ops into paged KV pool ops. It appends one shared
// block_table [B, max_blocks] int32 input, updates KV input SlotMeta to
// [num_blocks, H_kv, pageSize, D], and emits vxpu.paged_kv_write.default and
// vxpu.paged_gqa_attention.default. It returns req untouched on invalid graphs,
// unsupported attention ops, unknown S_max, returned or aliased KV caches, or
// block counts exceeding pagedKVMaxTotalBlocks.
func rewritePagedKV(req *pb.DefineFunctionRequest, pageSize int64) (*pb.DefineFunctionRequest, *pagedKVFunctionPlan, int) {
	if req == nil || pageSize <= 0 {
		return req, nil, 0
	}
	g, ok := newSSAGraph(req)
	if !ok || int64(len(g.slots)) >= math.MaxUint32 {
		return req, nil, 0
	}
	dyn, claimed := req.GetNumInputs(), make(map[uint32]bool)
	var layers []pagedKVLayer
	var batchSize, sMax int64
	for i := range g.nodes {
		op := g.nodes[i].op
		if op.GetWhileLoop() != nil {
			return req, nil, 0
		}
		switch op.GetOp() {
		case "aten.scaled_dot_product_attention.default", pagedKVWriteWorkerOp, pagedGQAAttentionWorkerOp:
			return req, nil, 0
		case gqaAttentionWorkerOp:
			layer, bsz, layerSMax, ok := matchPagedKVLayer(g, i, dyn, claimed)
			if !ok || (len(layers) > 0 && (bsz != batchSize || layerSMax != sMax)) {
				return req, nil, 0
			}
			batchSize, sMax, layers = bsz, layerSMax, append(layers, layer)
		}
	}
	if len(layers) == 0 || sMax > math.MaxInt64-pageSize {
		return req, nil, 0
	}
	maxBlocks := (sMax + pageSize - 1) / pageSize
	if batchSize > pagedKVMaxTotalBlocks/maxBlocks {
		return req, nil, 0
	}
	out, plan := buildPagedKVRequest(req, g, layers, batchSize, sMax, maxBlocks, batchSize*maxBlocks, pageSize)
	return out, plan, len(layers)
}

func matchPagedKVLayer(g *ssaGraph, attnIdx int, dyn uint32, claimed map[uint32]bool) (pagedKVLayer, int64, int64, bool) {
	b, ok := bindOp(g.nodes[attnIdx].op, gqaAttentionWorkerOp, 0, "q", "k_cache", "v_cache", "cache_position", "scale")
	if !ok || slices.Contains(b, nil) {
		return pagedKVLayer{}, 0, 0, false
	}
	qSlot, okQ := argSlot(b[0])
	kAttn, okK := argSlot(b[1])
	vAttn, okV := argSlot(b[2])
	posSlot, okP := argSlot(b[3])
	fScale, okF := b[4].GetKind().(*pb.OpArg_FloatVal)
	iScale, okI := argInt(b[4])
	scaleOK := (okF && !math.IsNaN(fScale.FloatVal) && !math.IsInf(fScale.FloatVal, 0) && fScale.FloatVal > 0) || (okI && iScale > 0 && iScale <= 1<<53)
	qm, km, vm, pm, om := g.meta(qSlot), g.meta(kAttn), g.meta(vAttn), g.meta(posSlot), g.meta(g.nodes[attnIdx].outputs[0])
	if !okQ || !okK || !okV || !okP || !scaleOK ||
		!validSlotMeta(qm, 4) || !validSlotMeta(km, 4) || !validSlotMeta(vm, 4) || !validSlotMeta(pm, 1) || !validSlotMeta(om, 4) {
		return pagedKVLayer{}, 0, 0, false
	}
	qs, ks, dt := qm.GetShape(), km.GetShape(), canonicalDtype(qm.GetDtype())
	bsz, hq, qLen, headDim, hkv, sMax := qs[0], qs[1], qs[2], qs[3], ks[1], ks[2]
	if !fusedAddRMSNormDtypes[dt] || !isPosDtype(canonicalDtype(pm.GetDtype())) ||
		bsz <= 0 || hq <= 0 || qLen <= 0 || headDim <= 0 || hkv <= 0 || sMax <= 0 ||
		ks[0] != bsz || ks[3] != headDim || hq%hkv != 0 || pm.GetShape()[0] != qLen ||
		!metaEq(km, ks, dt) || !metaEq(vm, ks, dt) || !metaEq(om, qs, dt) {
		return pagedKVLayer{}, 0, 0, false
	}
	srcShape := []int64{bsz, hkv, qLen, headDim}
	kUpd, kBase, kSrc, okK := matchKVUpdate(g, kAttn, attnIdx, posSlot, dyn, ks, srcShape, dt)
	vUpd, vBase, vSrc, okV := matchKVUpdate(g, vAttn, attnIdx, posSlot, dyn, ks, srcShape, dt)
	other := []uint32{kSrc, vSrc, qSlot, posSlot}
	if !okK || !okV || kBase == vBase || claimed[kBase] || claimed[vBase] || slices.Contains(other, kBase) || slices.Contains(other, vBase) {
		return pagedKVLayer{}, 0, 0, false
	}
	for j := min(kUpd, vUpd) + 1; j < attnIdx; j++ {
		if j != max(kUpd, vUpd) && !g.nodes[j].pure {
			return pagedKVLayer{}, 0, 0, false
		}
	}
	claimed[kBase], claimed[vBase] = true, true
	return pagedKVLayer{attnIdx, kUpd, vUpd, kBase, vBase, kSrc, vSrc, qSlot, posSlot, b[4]}, bsz, sMax, true
}

func matchKVUpdate(g *ssaGraph, attnSlot uint32, attnIdx int, posSlot, dyn uint32, cacheShape, srcShape []int64, dt string) (int, uint32, uint32, bool) {
	if updIdx := g.slots[attnSlot].producer; updIdx >= 0 {
		base, src, _, ok := parseKVUpdateOp(g.nodes[updIdx].op, posSlot)
		if !ok || updIdx >= attnIdx || base >= dyn || g.slots[base].outputCount > 0 || g.slots[attnSlot].outputCount > 0 ||
			!slices.Equal(g.slots[base].uses, []int{updIdx}) || !slices.Equal(g.slots[attnSlot].uses, []int{attnIdx}) ||
			!metaEq(g.meta(base), cacheShape, dt) || !metaEq(g.meta(src), srcShape, dt) {
			return 0, 0, 0, false
		}
		return updIdx, base, src, true
	}
	if attnSlot >= dyn || g.slots[attnSlot].outputCount > 0 || len(g.slots[attnSlot].uses) != 2 || g.slots[attnSlot].uses[1] != attnIdx {
		return 0, 0, 0, false
	}
	updIdx := g.slots[attnSlot].uses[0]
	base, src, inplace, ok := parseKVUpdateOp(g.nodes[updIdx].op, posSlot)
	updOut := g.nodes[updIdx].outputs[0]
	if !ok || !inplace || base != attnSlot || len(g.slots[updOut].uses) != 0 || g.slots[updOut].outputCount > 0 || !metaEq(g.meta(src), srcShape, dt) {
		return 0, 0, 0, false
	}
	return updIdx, base, src, true
}

func parseKVUpdateOp(op *pb.FunctionOp, wantPos uint32) (uint32, uint32, bool, bool) {
	name := op.GetOp()
	inplace := name == "aten.index_copy_.default" || name == "aten.index_put_.default"
	var selfArg, posArg, srcArg *pb.OpArg
	switch name {
	case "aten.index_copy.default", "aten.index_copy_.default":
		b, ok := bindOp(op, name, 0, "self", "dim", "index", "source")
		if !ok || slices.Contains(b, nil) {
			return 0, 0, false, false
		}
		if dim, ok := argNormDim(b[1], 4); !ok || dim != 2 {
			return 0, 0, false, false
		}
		selfArg, posArg, srcArg = b[0], b[2], b[3]
	case "aten.index_put.default", "aten.index_put_.default":
		b, ok := bindOp(op, name, 0, "self", "indices", "values", "accumulate")
		if !ok || b[0] == nil || b[1] == nil || b[2] == nil {
			return 0, 0, false, false
		}
		acc, okAcc := argBool(b[3])
		seq, okSeq := b[1].GetKind().(*pb.OpArg_SequenceVal)
		if (b[3] != nil && (!okAcc || acc)) || !okSeq {
			return 0, 0, false, false
		}
		it := seq.SequenceVal.GetItems()
		if (len(it) != 3 && len(it) != 4) || !isNoneArg(it[0]) || !isNoneArg(it[1]) || (len(it) == 4 && !isNoneArg(it[3])) {
			return 0, 0, false, false
		}
		selfArg, posArg, srcArg = b[0], it[2], b[2]
	default:
		return 0, 0, false, false
	}
	selfSlot, okS := argSlot(selfArg)
	posSlot, okP := argSlot(posArg)
	srcSlot, okV := argSlot(srcArg)
	if !okS || !okP || !okV || posSlot != wantPos || srcSlot == selfSlot || posSlot == selfSlot {
		return 0, 0, false, false
	}
	return selfSlot, srcSlot, inplace, true
}

func metaEq(m *pb.SlotMeta, shape []int64, dt string) bool {
	return m != nil && canonicalDtype(m.GetDtype()) == dt && slices.Equal(m.GetShape(), shape)
}

func buildPagedKVRequest(req *pb.DefineFunctionRequest, g *ssaGraph, layers []pagedKVLayer, bsz, sMax, maxBlocks, numBlocks, pageSize int64) (*pb.DefineFunctionRequest, *pagedKVFunctionPlan) {
	dyn, slotMap := req.GetNumInputs(), make([]uint32, len(g.slots))
	newMeta := make([]*pb.SlotMeta, 0, len(g.slots)+1-len(layers))
	for s := range dyn {
		slotMap[s], newMeta = s, append(newMeta, proto.CloneOf(g.slots[s].meta))
	}
	newMeta = append(newMeta, &pb.SlotMeta{Shape: []int64{bsz, maxBlocks}, Dtype: "int32"})
	for s := dyn; s < g.numInputs; s++ {
		slotMap[s], newMeta = s+1, append(newMeta, proto.CloneOf(g.slots[s].meta))
	}
	dropOp, writeOp, attnOp := make(map[int]bool, len(layers)), make(map[int]*pagedKVLayer, len(layers)), make(map[int]*pagedKVLayer, len(layers))
	kvSlots := make([]pagedKVSlot, 0, 2*len(layers))
	for i := range layers {
		l := &layers[i]
		km := g.meta(l.kBase)
		poolShape := []int64{numBlocks, km.GetShape()[1], pageSize, km.GetShape()[3]}
		dt := canonicalDtype(km.GetDtype())
		pm := &pb.SlotMeta{Shape: poolShape, Dtype: dt}
		newMeta[l.kBase], newMeta[l.vBase] = pm, proto.CloneOf(pm)
		kvSlots = append(kvSlots,
			pagedKVSlot{slot: l.kBase, shape: slices.Clone(poolShape), dtype: dt},
			pagedKVSlot{slot: l.vBase, shape: slices.Clone(poolShape), dtype: dt},
		)
		dropOp[min(l.kUpd, l.vUpd)], writeOp[max(l.kUpd, l.vUpd)], attnOp[l.attnIdx] = true, l, l
		slotMap[g.nodes[l.kUpd].outputs[0]], slotMap[g.nodes[l.vUpd].outputs[0]] = l.kBase, l.vBase
	}
	newOps, nextSlot := make([]*pb.FunctionOp, 0, len(g.nodes)-len(layers)), g.numInputs+1
	for i := range g.nodes {
		switch {
		case dropOp[i]:
		case writeOp[i] != nil:
			l := writeOp[i]
			args := []*pb.OpArg{opSlotArg(slotMap[l.kSrc]), opSlotArg(slotMap[l.vSrc]), opSlotArg(slotMap[l.kBase]), opSlotArg(slotMap[l.vBase]), opSlotArg(dyn), opSlotArg(slotMap[l.posSlot])}
			newOps = append(newOps, &pb.FunctionOp{Op: pagedKVWriteWorkerOp, Args: args, ProvenanceId: firstProvenance(&g.nodes[l.kUpd], &g.nodes[l.vUpd])})
			newMeta, nextSlot = append(newMeta, &pb.SlotMeta{}), nextSlot+1
		case attnOp[i] != nil:
			l := attnOp[i]
			args := []*pb.OpArg{opSlotArg(slotMap[l.qSlot]), opSlotArg(slotMap[l.kBase]), opSlotArg(slotMap[l.vBase]), opSlotArg(dyn), opSlotArg(slotMap[l.posSlot]), proto.CloneOf(l.scale)}
			newOps = append(newOps, &pb.FunctionOp{Op: pagedGQAAttentionWorkerOp, Args: args, ProvenanceId: g.nodes[i].op.GetProvenanceId()})
			slotMap[g.nodes[i].outputs[0]], newMeta, nextSlot = nextSlot, append(newMeta, proto.CloneOf(g.meta(g.nodes[i].outputs[0]))), nextSlot+1
		default:
			cloned := proto.CloneOf(g.nodes[i].op)
			visitOpValueSlots(cloned, func(s *uint32) bool { *s = slotMap[*s]; return true })
			newOps = append(newOps, cloned)
			for _, oldOut := range g.nodes[i].outputs {
				slotMap[oldOut], newMeta, nextSlot = nextSlot, append(newMeta, proto.CloneOf(g.meta(oldOut))), nextSlot+1
			}
		}
	}
	out := proto.CloneOf(req)
	out.NumInputs, out.Ops, out.SlotMeta, out.OutputSlots = dyn+1, newOps, newMeta, make([]uint32, len(req.GetOutputSlots()))
	for i, s := range req.GetOutputSlots() {
		out.OutputSlots[i] = slotMap[s]
	}
	plan := &pagedKVFunctionPlan{
		origNumInputs: dyn,
		batchSize:     bsz,
		sMax:          sMax,
		pageSize:      pageSize,
		maxBlocks:     maxBlocks,
		slots:         kvSlots,
	}
	return out, plan
}
