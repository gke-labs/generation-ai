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
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	whileLoopSpeculationRuleName   = "while_loop_speculative_decode"
	maxSpeculativeBatchSize        = 4
	defaultSpeculativeMaxDepth     = 3
	defaultSpeculativeInitialDepth = 3
	defaultSpeculativeNgramOrder   = 4
	fp4IndexedMatvecWeightedSumOp  = "vxpu.fp4_indexed_matvec_weighted_sum.default"
)

// attachSpeculativeWhileLoops recognizes single-token autoregressive
// WhileLoopOp decode graphs on CPU and CUDA and attaches planner-verified
// WhileLoopSpeculationPlan messages with synthesized multi-token verify
// subgraphs. It returns req untouched on any validation failure or when no
// loop qualifies.
func attachSpeculativeWhileLoops(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, int) {
	normDev := kernelplan.NormalizeDeviceType(device)
	if normDev != "cuda" && normDev != "cpu" {
		return req, 0
	}
	if req == nil || len(req.GetOps()) == 0 || len(req.GetSlotMeta()) == 0 || slices.Contains(req.GetBoundInputHandles(), 0) {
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

	plans := make(map[int]*pb.WhileLoopSpeculationPlan)
	for i := range root.ops {
		wl := root.ops[i].op.GetWhileLoop()
		if wl == nil || wl.GetSpeculation() != nil {
			continue
		}
		if plan, matched := planSpeculativeWhileLoop(req, root, i, wl); matched {
			plans[i] = plan
		}
	}
	if len(plans) == 0 {
		return req, 0
	}
	out := proto.CloneOf(req)
	for idx, plan := range plans {
		out.Ops[idx].WhileLoop.Speculation = plan
	}
	return out, len(plans)
}

type condLoopInfo struct {
	stepIdx  int
	maxSteps int64
	hasDone  bool
	doneIdx  int
}

func analyzeSpeculativeCond(outer *loopGraph, loopOpIdx int, cond *pb.FunctionSubgraph, numCarried int) (condLoopInfo, bool) {
	var info condLoopInfo
	if cond == nil || len(cond.GetOutputSlots()) != 1 || len(cond.GetSlotMeta()) == 0 {
		return info, false
	}
	cIdx, ok := buildBodySlotIndex(cond)
	if !ok {
		return info, false
	}
	used := make([]bool, len(cIdx.ops))
	outSlot := cond.GetOutputSlots()[0]
	outOp, outIdx, ok := cIdx.opFor(outSlot)
	if !ok {
		return info, false
	}
	used[outIdx] = true

	cmpSlot, ok := peelCondDoneGuard(outOp, outSlot, numCarried, cIdx, used, &info)
	if !ok {
		return info, false
	}
	cmpOp, cmpIdx, ok := cIdx.opFor(cmpSlot)
	if !ok {
		return info, false
	}
	used[cmpIdx] = true
	stepSlot, maxSteps, ok := matchSpeculativeCondLimit(outer, loopOpIdx, cmpOp, cmpIdx, cIdx, used)
	if !ok || int(stepSlot) >= numCarried || maxSteps < 2 || !isScalarIntMeta(cIdx.meta[stepSlot]) {
		return info, false
	}
	if info.hasDone && info.doneIdx == int(stepSlot) {
		return info, false
	}
	for _, u := range used {
		if !u {
			return info, false
		}
	}
	info.stepIdx = int(stepSlot)
	info.maxSteps = maxSteps
	return info, true
}

func matchSpeculativeCondLimit(
	outer *loopGraph,
	loopOpIdx int,
	cmpOp *pb.FunctionOp,
	cmpIdx int,
	cIdx *bodySlotIndex,
	used []bool,
) (uint32, int64, bool) {
	opName := cmpOp.GetOp()
	if opName != "aten.lt.Scalar" && opName != "aten.lt.Tensor" {
		return 0, 0, false
	}
	b, ok := bindOp(cmpOp, opName, 0, "self", "other")
	if !ok {
		return 0, 0, false
	}
	stepSlot, okS := argSlot(b[0])
	if !okS {
		return 0, 0, false
	}
	if maxSteps, okM := argInt(b[1]); okM {
		return stepSlot, maxSteps, true
	}
	if opName != "aten.lt.Tensor" || outer == nil || loopOpIdx < 0 || loopOpIdx >= len(outer.ops) || outer.ops[loopOpIdx].cond == nil {
		return 0, 0, false
	}
	limSlot, okL := argSlot(b[1])
	if !okL {
		return 0, 0, false
	}
	maxSteps, _, okC := resolveLoopScalarConst(outer, loopOpIdx, outer.ops[loopOpIdx].cond, limSlot, cmpIdx, false)
	if !okC {
		return 0, 0, false
	}
	for cur := limSlot; ; {
		op, opIdx, exists := cIdx.opFor(cur)
		if !exists {
			break
		}
		used[opIdx] = true
		if op.GetOp() != "aten.alias.default" && op.GetOp() != "aten.detach.default" && op.GetOp() != "aten.clone.default" {
			break
		}
		src, okSrc := opSlot(op, 0, "self")
		if !okSrc {
			break
		}
		cur = src
	}
	return stepSlot, maxSteps, true
}

func peelCondDoneGuard(outOp *pb.FunctionOp, outSlot uint32, numCarried int, cIdx *bodySlotIndex, used []bool, info *condLoopInfo) (uint32, bool) {
	var b []*pb.OpArg
	var ok bool
	if b, ok = bindOp(outOp, "aten.bitwise_and.Tensor", 0, "self", "other"); !ok {
		b, ok = bindOp(outOp, "aten.logical_and.default", 0, "self", "other")
	}
	if !ok {
		return outSlot, true
	}
	s0, ok0 := argSlot(b[0])
	s1, ok1 := argSlot(b[1])
	if !ok0 || !ok1 {
		return 0, false
	}
	if dIdx, ok := matchNotAllDone(s1, cIdx, used, numCarried); ok {
		info.hasDone, info.doneIdx = true, dIdx
		return s0, true
	}
	if dIdx, ok := matchNotAllDone(s0, cIdx, used, numCarried); ok {
		info.hasDone, info.doneIdx = true, dIdx
		return s1, true
	}
	return 0, false
}

func matchNotAllDone(slot uint32, cIdx *bodySlotIndex, used []bool, numCarried int) (int, bool) {
	notOp, notIdx, ok := cIdx.opFor(slot)
	if !ok {
		return 0, false
	}
	var b []*pb.OpArg
	if b, ok = bindOp(notOp, "aten.bitwise_not.default", 0, "self"); !ok {
		b, ok = bindOp(notOp, "aten.logical_not.default", 0, "self")
	}
	if !ok {
		return 0, false
	}
	allSlot, okA := argSlot(b[0])
	if !okA {
		return 0, false
	}
	allOp, allIdx, ok := cIdx.opFor(allSlot)
	if !ok {
		return 0, false
	}
	bAll, ok := bindOp(allOp, "aten.all.default", 0, "self")
	if !ok {
		return 0, false
	}
	doneSlot, okD := argSlot(bAll[0])
	if !okD || int(doneSlot) >= numCarried {
		return 0, false
	}
	dm := cIdx.meta[doneSlot]
	if dm == nil || dm.GetDtype() != "bool" || len(dm.GetShape()) != 1 || dm.GetShape()[0] < 1 {
		return 0, false
	}
	used[notIdx], used[allIdx] = true, true
	return int(doneSlot), true
}

func isIntDtype(dt string) bool { return dt == "int64" || dt == "int32" }
func isScalarIntMeta(m *pb.SlotMeta) bool {
	return m != nil && len(m.GetShape()) == 0 && isIntDtype(m.GetDtype())
}

type bodySlotIndex struct {
	ops       []*pb.FunctionOp
	meta      []*pb.SlotMeta
	opOfSlot  map[uint32]int
	opStarts  []uint32
	uses      [][]int
	numInputs int
}

func buildBodySlotIndex(sub *pb.FunctionSubgraph) (*bodySlotIndex, bool) {
	if sub == nil || len(sub.GetSlotMeta()) == 0 {
		return nil, false
	}
	ops := sub.GetOps()
	numInputs := int(sub.GetNumInputs())
	opOfSlot := make(map[uint32]int, len(ops))
	opStarts := make([]uint32, len(ops))
	cur := uint32(numInputs)
	for i, op := range ops {
		if op == nil || op.GetWhileLoop() != nil || op.GetOp() == "" {
			return nil, false
		}
		opStarts[i] = cur
		cnt := max(op.GetUnpackOutputs(), 1)
		for k := range cnt {
			opOfSlot[cur+k] = i
		}
		cur += cnt
	}
	if int(cur) != len(sub.GetSlotMeta()) {
		return nil, false
	}
	uses := make([][]int, int(cur))
	for i, op := range ops {
		inSlots, ok := collectOpValueSlots(op, opStarts[i])
		if !ok {
			return nil, false
		}
		for _, s := range inSlots {
			uses[s] = append(uses[s], i)
		}
	}
	return &bodySlotIndex{ops: ops, meta: sub.GetSlotMeta(), opOfSlot: opOfSlot, opStarts: opStarts, uses: uses, numInputs: numInputs}, true
}

func (b *bodySlotIndex) opFor(slot uint32) (*pb.FunctionOp, int, bool) {
	idx, ok := b.opOfSlot[slot]
	if !ok {
		return nil, -1, false
	}
	return b.ops[idx], idx, true
}

type loopCarriedRoles struct {
	stepIdx           int
	stepAddIdx        int
	tokIdx            int
	outTokensIdx      int
	outTokensOpIdx    int
	outTokensInplace  bool
	outTokensStepUnsq uint32
	nextTokSlot       uint32
	rawNextTokSlot    uint32
	hasDone           bool
	doneIdx           int
	hasEOS            bool
	eosInvIdx         uint32
	padTokenID        int64
	batchSize         int64
}

func planSpeculativeWhileLoop(
	req *pb.DefineFunctionRequest,
	outer *loopGraph,
	loopOpIdx int,
	wl *pb.WhileLoopOp,
) (*pb.WhileLoopSpeculationPlan, bool) {
	numCarried := len(wl.GetCarriedSlots())
	if numCarried < 3 {
		return nil, false
	}
	condInfo, ok := analyzeSpeculativeCond(outer, loopOpIdx, wl.GetCond(), numCarried)
	if !ok {
		return nil, false
	}
	body := wl.GetBody()
	idx, ok := buildBodySlotIndex(body)
	if !ok || len(body.GetOutputSlots()) != numCarried {
		return nil, false
	}
	roles, ok := analyzeCarriedRoles(condInfo, body.GetOutputSlots(), numCarried, idx)
	if !ok {
		return nil, false
	}
	greedySlot, sampleGuard, samplingOps, ok := extractGreedyAndSampleGuard(roles.rawNextTokSlot, numCarried, wl.GetInvariantSlots(), idx)
	if !ok {
		return nil, false
	}
	logitsInfo, ok := extractLogitsInfo(greedySlot, roles.batchSize, idx)
	if !ok {
		return nil, false
	}
	inputIdsSlot, ok := findInputIdsSlot(uint32(roles.tokIdx), roles.batchSize, idx)
	if !ok {
		return nil, false
	}
	pos1dSlot, posOffset, stepPosOpIdx, ok := findPos1DSlot(uint32(roles.stepIdx), roles.stepAddIdx, roles.outTokensStepUnsq, idx)
	if !ok {
		return nil, false
	}
	verifyCarriedIndices, carriedKVSlots, maxCacheLen, ok := identifyCarriedKVCaches(roles, body.GetOutputSlots(), numCarried, pos1dSlot, idx)
	if !ok {
		return nil, false
	}
	kvWriteOps, maxCacheLen, minCosTableLen, hasGQA, ok := verifyBodySideEffects(roles, pos1dSlot, numCarried, carriedKVSlots, samplingOps, maxCacheLen, idx)
	if !ok {
		return nil, false
	}

	roots := []uint32{logitsInfo.logitsSlot}
	for _, cIdx := range verifyCarriedIndices {
		roots = append(roots, body.GetOutputSlots()[cIdx])
	}
	for opIdx := range kvWriteOps {
		roots = append(roots, idx.opStarts[opIdx])
	}
	fwdOps, ok := collectForwardSlice(roots, inputIdsSlot, pos1dSlot, numCarried, carriedKVSlots, idx)
	if !ok || (stepPosOpIdx >= 0 && fwdOps[stepPosOpIdx]) {
		return nil, false
	}

	maxDepth := chooseMaxDraftDepth(roles.batchSize, condInfo.maxSteps, maxCacheLen, minCosTableLen, hasGQA)
	if maxDepth < 1 {
		return nil, false
	}
	verifyBody, verifyInvIndices, ok := synthesizeVerifyBody(
		idx, fwdOps, inputIdsSlot, pos1dSlot, logitsInfo,
		verifyCarriedIndices, body.GetOutputSlots(), numCarried, roles.batchSize, int64(maxDepth)+1,
	)
	if !ok {
		return nil, false
	}
	promptSlot, hasPrompt := findPromptOuterSlot(req, outer, loopOpIdx, wl, inputIdsSlot, roles.batchSize, idx)

	return &pb.WhileLoopSpeculationPlan{
		VerifyBody:               verifyBody,
		MaxDraftDepth:            uint32(maxDepth),
		InitialDraftDepth:        uint32(min(maxDepth, defaultSpeculativeInitialDepth)),
		MaxNgramOrder:            defaultSpeculativeNgramOrder,
		StepCarriedIndex:         uint32(roles.stepIdx),
		TokenCarriedIndex:        uint32(roles.tokIdx),
		OutputTokensCarriedIndex: uint32(roles.outTokensIdx),
		HasDoneCarried:           roles.hasDone,
		DoneCarriedIndex:         uint32(roles.doneIdx),
		PositionOffset:           posOffset,
		MaxSteps:                 condInfo.maxSteps,
		MaxCacheLen:              maxCacheLen,
		PadTokenId:               roles.padTokenID,
		HasEos:                   roles.hasEOS,
		EosInvariantIndex:        roles.eosInvIdx,
		HasPromptSlot:            hasPrompt,
		PromptOuterSlot:          promptSlot,
		SampleGuard:              sampleGuard,
		VerifyCarriedIndices:     verifyCarriedIndices,
		VerifyInvariantIndices:   verifyInvIndices,
		OutputTokensInplace:      roles.outTokensInplace,
	}, true
}

func analyzeCarriedRoles(condInfo condLoopInfo, bodyOutputs []uint32, numCarried int, idx *bodySlotIndex) (loopCarriedRoles, bool) {
	r := loopCarriedRoles{stepIdx: condInfo.stepIdx, outTokensIdx: -1, tokIdx: -1, hasDone: condInfo.hasDone, doneIdx: condInfo.doneIdx}
	stepSlot := uint32(condInfo.stepIdx)
	stepAddOp, stepAddIdx, ok := idx.opFor(bodyOutputs[condInfo.stepIdx])
	if !ok || !matchAddIntConst(stepAddOp, stepSlot, 1) {
		return r, false
	}
	r.stepAddIdx = stepAddIdx

	for k := range numCarried {
		if k == condInfo.stepIdx || (condInfo.hasDone && k == condInfo.doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 2 || !isIntDtype(m.GetDtype()) ||
			m.GetShape()[0] < 1 || m.GetShape()[0] > maxSpeculativeBatchSize || m.GetShape()[1] < condInfo.maxSteps {
			continue
		}
		op, opIdx, ok := idx.opFor(bodyOutputs[k])
		if !ok {
			continue
		}
		stepU, tokS, inplace, matched := matchOutTokensUpdate(op, uint32(k), stepSlot, m.GetShape()[0], idx)
		if !matched {
			continue
		}
		if len(idx.uses[k]) != 1 || idx.uses[k][0] != opIdx || r.outTokensIdx >= 0 {
			return r, false
		}
		r.outTokensIdx, r.outTokensOpIdx, r.outTokensInplace = k, opIdx, inplace
		r.outTokensStepUnsq, r.nextTokSlot, r.batchSize = stepU, tokS, m.GetShape()[0]
	}
	if r.outTokensIdx < 0 || (condInfo.hasDone && idx.meta[condInfo.doneIdx].GetShape()[0] != r.batchSize) {
		return r, false
	}

	for k := range numCarried {
		if k == condInfo.stepIdx || k == r.outTokensIdx || (condInfo.hasDone && k == condInfo.doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m != nil && len(m.GetShape()) == 1 && m.GetShape()[0] == r.batchSize && isIntDtype(m.GetDtype()) && bodyOutputs[k] == r.nextTokSlot {
			r.tokIdx = k
			break
		}
	}
	if r.tokIdx < 0 {
		return r, false
	}

	r.rawNextTokSlot = r.nextTokSlot
	if condInfo.hasDone {
		rawTok, padID, eosInv, ok := matchEOSDoneHandling(uint32(r.doneIdx), uint32(r.tokIdx), r.nextTokSlot, bodyOutputs[r.doneIdx], numCarried, r.batchSize, idx)
		if !ok {
			return r, false
		}
		r.rawNextTokSlot, r.padTokenID, r.eosInvIdx, r.hasEOS = rawTok, padID, eosInv, true
		return r, true
	}
	if dIdx, found := findPassthroughDoneSlot(r, bodyOutputs, numCarried, idx); found {
		r.hasDone, r.doneIdx = true, dIdx
	}
	return r, true
}

func findPassthroughDoneSlot(r loopCarriedRoles, bodyOutputs []uint32, numCarried int, idx *bodySlotIndex) (int, bool) {
	for k := range numCarried {
		if k == r.stepIdx || k == r.outTokensIdx || k == r.tokIdx {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 1 || m.GetShape()[0] != r.batchSize || m.GetDtype() != "bool" {
			continue
		}
		outS := bodyOutputs[k]
		if outS == uint32(k) && len(idx.uses[k]) == 0 {
			return k, true
		}
		if op, opIdx, ok := idx.opFor(outS); ok && op.GetOp() == "aten.clone.default" && len(idx.uses[k]) == 1 && idx.uses[k][0] == opIdx {
			if b, ok := bindOp(op, "aten.clone.default", 0, "self", "memory_format"); ok {
				if s, okS := argSlot(b[0]); okS && s == uint32(k) {
					return k, true
				}
			}
		}
	}
	return 0, false
}

func identifyCarriedKVCaches(
	r loopCarriedRoles,
	bodyOutputs []uint32,
	numCarried int,
	pos1dSlot uint32,
	idx *bodySlotIndex,
) ([]uint32, map[uint32]bool, int64, bool) {
	var verifyCarriedIndices []uint32
	carriedKVSlots := make(map[uint32]bool)
	var maxCacheLen int64
	for k := range numCarried {
		if k == r.stepIdx || k == r.outTokensIdx || k == r.tokIdx || (r.hasDone && k == r.doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 4 || m.GetShape()[0] != r.batchSize || m.GetShape()[2] < 2 {
			return nil, nil, 0, false
		}
		kvOp, kvOpIdx, ok := idx.opFor(bodyOutputs[k])
		if !ok || !isKVIndexCopy(kvOp, uint32(k), pos1dSlot, false) {
			return nil, nil, 0, false
		}
		for _, useIdx := range idx.uses[k] {
			if useIdx > kvOpIdx {
				return nil, nil, 0, false
			}
		}
		if sMax := m.GetShape()[2]; maxCacheLen == 0 {
			maxCacheLen = sMax
		} else if maxCacheLen != sMax {
			return nil, nil, 0, false
		}
		verifyCarriedIndices = append(verifyCarriedIndices, uint32(k))
		carriedKVSlots[uint32(k)] = true
	}
	return verifyCarriedIndices, carriedKVSlots, maxCacheLen, true
}

func verifyBodySideEffects(
	r loopCarriedRoles,
	pos1dSlot uint32,
	numCarried int,
	carriedKVSlots map[uint32]bool,
	samplingOps map[int]bool,
	maxCacheLen int64,
	idx *bodySlotIndex,
) (map[int]bool, int64, int64, bool, bool) {
	kvWriteOps := make(map[int]bool)
	var causalAttnCount int
	var minCosTableLen int64
	var hasGQA bool
	for opIdx, op := range idx.ops {
		name := op.GetOp()
		if opIdx == r.outTokensOpIdx && r.outTokensInplace {
			continue
		}
		switch name {
		case "aten.index_copy_.default":
			kvSlot, ok := matchAnyKVIndexCopy(op, pos1dSlot, r.batchSize, idx)
			if !ok {
				return nil, 0, 0, false, false
			}
			if sMax := idx.meta[kvSlot].GetShape()[2]; maxCacheLen == 0 {
				maxCacheLen = sMax
			} else if maxCacheLen != sMax {
				return nil, 0, 0, false, false
			}
			kvWriteOps[opIdx] = true
		case "aten.index_copy.default":
			if kvSlot, ok := matchAnyKVIndexCopy(op, pos1dSlot, r.batchSize, idx); ok && carriedKVSlots[kvSlot] {
				kvWriteOps[opIdx] = true
			} else if opIdx != r.outTokensOpIdx && !pureOps[name] {
				return nil, 0, 0, false, false
			}
		case "aten.scaled_dot_product_attention.default":
			if !verifyCausalSDPA(op, idx.opStarts[opIdx], pos1dSlot, maxCacheLen, idx) {
				return nil, 0, 0, false, false
			}
			causalAttnCount++
		case "vxpu.gqa_attention.default":
			if !verifyGQAAttention(op, pos1dSlot, maxCacheLen, idx) {
				return nil, 0, 0, false, false
			}
			causalAttnCount++
			hasGQA = true
		case csa2DecodeAttentionWorkerOp:
			kvSlot, cosTableLen, ok := verifyCSA2DecodeAttention(op, idx.opStarts[opIdx], pos1dSlot, r.batchSize, maxCacheLen, numCarried, idx)
			if !ok {
				return nil, 0, 0, false, false
			}
			if sMax := idx.meta[kvSlot].GetShape()[1]; maxCacheLen == 0 {
				maxCacheLen = sMax
			} else if maxCacheLen != sMax {
				return nil, 0, 0, false, false
			}
			if cosTableLen > 1 && (minCosTableLen == 0 || cosTableLen < minCosTableLen) {
				minCosTableLen = cosTableLen
			}
			kvWriteOps[opIdx] = true
			causalAttnCount++
		default:
			if pureOps[name] || name == "aten.clone.default" || name == "aten.contiguous.default" ||
				name == TPAllReduceSumOp || name == fp4IndexedMatvecWeightedSumOp || name == tpAllReduceHCPostPreRMSNormWorkerOp {
				continue
			}
			if samplingOps[opIdx] && name == "aten.rand_like.default" {
				continue
			}
			return nil, 0, 0, false, false
		}
	}
	if len(kvWriteOps) == 0 || causalAttnCount == 0 || maxCacheLen < 2 {
		return nil, 0, 0, false, false
	}
	return kvWriteOps, maxCacheLen, minCosTableLen, hasGQA, true
}

func chooseMaxDraftDepth(batchSize, maxSteps, maxCacheLen, minCosTableLen int64, hasGQAAttention bool) int32 {
	if batchSize < 1 || batchSize > maxSpeculativeBatchSize {
		return 0
	}
	maxWidth := int64(2)
	switch batchSize {
	case 1:
		maxWidth = defaultSpeculativeMaxDepth + 1
	case 2:
		maxWidth = 4
	}
	if hasGQAAttention {
		maxWidth = min(maxWidth, gqaAttentionMaxRows/batchSize)
	}
	maxWidth = min(maxWidth, min(maxSteps, maxCacheLen))
	// Keep static RoPE tables strictly longer than verifyWidth so the kernel
	// does not treat cos.shape[-2] == S_q as pre-sliced per-token RoPE.
	if minCosTableLen > 0 {
		maxWidth = min(maxWidth, minCosTableLen-1)
	}
	if maxWidth < 2 {
		return 0
	}
	return int32(maxWidth - 1)
}

func matchAddIntConst(op *pb.FunctionOp, targetSlot uint32, wantConst int64) bool {
	c, ok := extractAddIntConst(op, targetSlot)
	return ok && c == wantConst
}

func extractAddIntConst(op *pb.FunctionOp, targetSlot uint32) (int64, bool) {
	var b []*pb.OpArg
	var ok bool
	if op.GetOp() == "aten.add.Tensor" || op.GetOp() == "aten.add.Scalar" {
		b, ok = bindOp(op, op.GetOp(), 0, "self", "other", "alpha")
	}
	if !ok {
		return 0, false
	}
	if b[2] != nil && !isNoneArg(b[2]) {
		if a, okA := argInt(b[2]); !okA || a != 1 {
			return 0, false
		}
	}
	if s0, ok0 := argSlot(b[0]); ok0 && s0 == targetSlot {
		return argInt(b[1])
	}
	if s1, ok1 := argSlot(b[1]); ok1 && s1 == targetSlot {
		return argInt(b[0])
	}
	return 0, false
}

func matchOutTokensUpdate(op *pb.FunctionOp, outSlot, stepSlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, uint32, bool, bool) {
	inplace := op.GetOp() == "aten.index_copy_.default"
	if !inplace && op.GetOp() != "aten.index_copy.default" {
		return 0, 0, false, false
	}
	b, ok := bindOp(op, op.GetOp(), 0, "self", "dim", "index", "source")
	if !ok {
		return 0, 0, false, false
	}
	selfS, okSelf := argSlot(b[0])
	dimV, okDim := argInt(b[1])
	indexS, okIdx := argSlot(b[2])
	srcS, okSrc := argSlot(b[3])
	if !okSelf || !okDim || !okIdx || !okSrc || selfS != outSlot || dimV != 1 || !isUnsqueezeTo1D(indexS, stepSlot, idx) {
		return 0, 0, false, false
	}
	tokSlot, ok := peelUnsqueeze1To2D(srcS, batchSize, idx)
	if !ok {
		return 0, 0, false, false
	}
	return indexS, tokSlot, inplace, true
}

func isUnsqueezeTo1D(slot, srcSlot uint32, idx *bodySlotIndex) bool {
	op, _, ok := idx.opFor(slot)
	if !ok {
		return false
	}
	if b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim"); ok {
		s, okS := argSlot(b[0])
		d, okD := argInt(b[1])
		return okS && okD && s == srcSlot && (d == 0 || d == -1)
	}
	if b, ok := bindOp(op, "aten.view.default", 0, "self", "size"); ok {
		s, okS := argSlot(b[0])
		sz, okSz := argSingleIntSeq(b[1])
		return okS && okSz && s == srcSlot && (sz == 1 || sz == -1)
	}
	return false
}

func peelUnsqueeze1To2D(slot uint32, batchSize int64, idx *bodySlotIndex) (uint32, bool) {
	op, _, ok := idx.opFor(slot)
	if !ok {
		return 0, false
	}
	if b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim"); ok {
		s, okS := argSlot(b[0])
		d, okD := argInt(b[1])
		if okS && okD && (d == 1 || d == -1) && idx.meta[s] != nil && len(idx.meta[s].GetShape()) == 1 && idx.meta[s].GetShape()[0] == batchSize {
			return s, true
		}
	}
	if b, ok := bindOp(op, "aten.view.default", 0, "self", "size"); ok {
		s, okS := argSlot(b[0])
		sz, okSz := argIntSeq(b[1])
		if okS && okSz && len(sz) == 2 && sz[0] == batchSize && sz[1] == 1 && idx.meta[s] != nil && len(idx.meta[s].GetShape()) == 1 && idx.meta[s].GetShape()[0] == batchSize {
			return s, true
		}
	}
	return 0, false
}

func matchEOSDoneHandling(doneSlot, tokSlot, nextTokSlot, doneOutSlot uint32, numCarried int, batchSize int64, idx *bodySlotIndex) (uint32, int64, uint32, bool) {
	whereOp, _, ok := idx.opFor(nextTokSlot)
	if !ok {
		return 0, 0, 0, false
	}
	bw, ok := bindOp(whereOp, "aten.where.self", 0, "condition", "self", "other")
	if !ok {
		return 0, 0, 0, false
	}
	condS, okC := argSlot(bw[0])
	padS, okP := argSlot(bw[1])
	rawS, okR := argSlot(bw[2])
	if !okC || !okP || !okR || condS != doneSlot {
		return 0, 0, 0, false
	}
	padID, ok := matchPadFillValue(padS, tokSlot, rawS, batchSize, idx)
	if !ok {
		return 0, 0, 0, false
	}
	eosInvIdx, ok := matchDoneEOSOr(doneSlot, nextTokSlot, doneOutSlot, numCarried, idx)
	if !ok {
		return 0, 0, 0, false
	}
	return rawS, padID, eosInvIdx, true
}

func matchPadFillValue(padS, tokSlot, rawS uint32, batchSize int64, idx *bodySlotIndex) (int64, bool) {
	padOp, _, ok := idx.opFor(padS)
	if !ok {
		return 0, false
	}
	if bf, ok := bindOp(padOp, "aten.full_like.default", 0, "self", "fill_value", "dtype", "layout", "device", "pin_memory", "memory_format"); ok {
		s, okS := argSlot(bf[0])
		v, okV := argInt(bf[1])
		return v, okS && okV && (s == tokSlot || s == rawS)
	}
	if bf, ok := bindOp(padOp, "aten.full.default", 0, "size", "fill_value", "dtype", "layout", "device", "pin_memory"); ok {
		sz, okSz := argSingleIntSeq(bf[0])
		v, okV := argInt(bf[1])
		return v, okSz && okV && sz == batchSize
	}
	return 0, false
}

func matchDoneEOSOr(doneSlot, nextTokSlot, doneOutSlot uint32, numCarried int, idx *bodySlotIndex) (uint32, bool) {
	orOp, _, ok := idx.opFor(doneOutSlot)
	if !ok {
		return 0, false
	}
	var bo []*pb.OpArg
	if bo, ok = bindOp(orOp, "aten.bitwise_or.Tensor", 0, "self", "other"); !ok {
		bo, ok = bindOp(orOp, "aten.logical_or.default", 0, "self", "other")
	}
	if !ok {
		return 0, false
	}
	o0, ok0 := argSlot(bo[0])
	o1, ok1 := argSlot(bo[1])
	if !ok0 || !ok1 || (o0 != doneSlot && o1 != doneSlot) {
		return 0, false
	}
	anySlot := o1
	if o1 == doneSlot {
		anySlot = o0
	}
	anyOp, _, ok := idx.opFor(anySlot)
	if !ok {
		return 0, false
	}
	ba, ok := bindOp(anyOp, "aten.any.dim", 0, "self", "dim", "keepdim")
	if !ok {
		return 0, false
	}
	eqSlot, okEq := argSlot(ba[0])
	anyDim, okDim := argInt(ba[1])
	if !okEq || !okDim || (anyDim != -1 && anyDim != 1) {
		return 0, false
	}
	if ba[2] != nil && !isNoneArg(ba[2]) {
		if kd, okK := argBool(ba[2]); !okK || kd {
			return 0, false
		}
	}
	eqOp, _, ok := idx.opFor(eqSlot)
	if !ok {
		return 0, false
	}
	beq, ok := bindOp(eqOp, "aten.eq.Tensor", 0, "self", "other")
	if !ok {
		return 0, false
	}
	e0, oke0 := argSlot(beq[0])
	e1, oke1 := argSlot(beq[1])
	if !oke0 || !oke1 {
		return 0, false
	}
	var eosSlot uint32
	switch {
	case isUnsqueezeLast(e0, nextTokSlot, idx):
		eosSlot = e1
	case isUnsqueezeLast(e1, nextTokSlot, idx):
		eosSlot = e0
	default:
		return 0, false
	}
	if int(eosSlot) < numCarried || int(eosSlot) >= idx.numInputs {
		return 0, false
	}
	em := idx.meta[eosSlot]
	if em == nil || len(em.GetShape()) != 1 || em.GetShape()[0] < 1 || !isIntDtype(em.GetDtype()) {
		return 0, false
	}
	return uint32(int(eosSlot) - numCarried), true
}

func isUnsqueezeLast(slot, src uint32, idx *bodySlotIndex) bool {
	op, _, ok := idx.opFor(slot)
	if !ok {
		return false
	}
	b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
	if !ok {
		return false
	}
	s, okS := argSlot(b[0])
	d, okD := argInt(b[1])
	return okS && okD && s == src && (d == -1 || d == 1)
}

func extractGreedyAndSampleGuard(
	rawNextTokSlot uint32,
	numCarried int,
	invariantSlots []uint32,
	idx *bodySlotIndex,
) (uint32, *pb.FunctionSubgraph, map[int]bool, bool) {
	samplingOps := make(map[int]bool)
	op, _, exists := idx.opFor(rawNextTokSlot)
	if !exists {
		return 0, nil, nil, false
	}
	if op.GetOp() != "aten.where.self" {
		return rawNextTokSlot, nil, samplingOps, true
	}
	bw, ok := bindOp(op, "aten.where.self", 0, "condition", "self", "other")
	if !ok {
		return 0, nil, nil, false
	}
	condSlot, okC := argSlot(bw[0])
	sampledSlot, okS := argSlot(bw[1])
	gSlot, okG := argSlot(bw[2])
	if !okC || !okS || !okG {
		return 0, nil, nil, false
	}
	cm := idx.meta[condSlot]
	if cm == nil || len(cm.GetShape()) != 0 || cm.GetDtype() != "bool" {
		return 0, nil, nil, false
	}
	guard, ok := buildInvariantGuardSubgraph(condSlot, numCarried, len(invariantSlots), idx)
	if !ok {
		return 0, nil, nil, false
	}
	if !collectSamplingBranchOps(sampledSlot, samplingOps, idx) {
		return 0, nil, nil, false
	}
	return gSlot, guard, samplingOps, true
}

func collectSamplingBranchOps(sampledSlot uint32, samplingOps map[int]bool, idx *bodySlotIndex) bool {
	visited := make(map[uint32]bool)
	var walk func(slot uint32) bool
	walk = func(slot uint32) bool {
		if visited[slot] || int(slot) < idx.numInputs {
			return true
		}
		visited[slot] = true
		sop, sIdx, exists := idx.opFor(slot)
		if !exists {
			return false
		}
		switch sop.GetOp() {
		case "aten.index_copy_.default", "vxpu.gqa_attention.default", "vxpu.fused_add_rmsnorm.default", "vxpu.fused_swiglu.default":
			return true
		case "aten.rand_like.default":
			samplingOps[sIdx] = true
		default:
			if !pureOps[sop.GetOp()] && sop.GetOp() != TPAllReduceSumOp &&
				sop.GetOp() != fp4IndexedMatvecWeightedSumOp && sop.GetOp() != tpAllReduceHCPostPreRMSNormWorkerOp {
				return false
			}
		}
		inSlots, ok := collectOpValueSlots(sop, idx.opStarts[sIdx])
		if !ok {
			return false
		}
		for _, in := range inSlots {
			if !walk(in) {
				return false
			}
		}
		return true
	}
	return walk(sampledSlot)
}

func buildInvariantGuardSubgraph(condSlot uint32, numCarried, numInvariants int, idx *bodySlotIndex) (*pb.FunctionSubgraph, bool) {
	needed := make(map[int]bool)
	var visit func(slot uint32) bool
	visit = func(slot uint32) bool {
		if int(slot) < idx.numInputs {
			return int(slot) >= numCarried
		}
		op, opIdx, ok := idx.opFor(slot)
		if !ok || !pureOps[op.GetOp()] {
			return false
		}
		if needed[opIdx] {
			return true
		}
		needed[opIdx] = true
		inSlots, ok := collectOpValueSlots(op, idx.opStarts[opIdx])
		if !ok {
			return false
		}
		for _, in := range inSlots {
			if !visit(in) {
				return false
			}
		}
		return true
	}
	if !visit(condSlot) {
		return nil, false
	}
	slotMap := make(map[uint32]uint32, numInvariants+len(needed))
	slotMeta := make([]*pb.SlotMeta, 0, numInvariants+len(needed))
	for i := range numInvariants {
		oldSlot := uint32(numCarried + i)
		slotMap[oldSlot] = uint32(i)
		slotMeta = append(slotMeta, proto.CloneOf(idx.meta[oldSlot]))
	}
	var ops []*pb.FunctionOp
	nextSlot := uint32(numInvariants)
	for opIdx, op := range idx.ops {
		if !needed[opIdx] {
			continue
		}
		cloned, ok := remapFunctionOp(op, slotMap)
		if !ok {
			return nil, false
		}
		ops = append(ops, cloned)
		cnt := max(op.GetUnpackOutputs(), 1)
		for k := range cnt {
			oldSlot := idx.opStarts[opIdx] + k
			slotMap[oldSlot] = nextSlot
			slotMeta = append(slotMeta, proto.CloneOf(idx.meta[oldSlot]))
			nextSlot++
		}
	}
	outSlot, ok := slotMap[condSlot]
	if !ok {
		return nil, false
	}
	return &pb.FunctionSubgraph{NumInputs: uint32(numInvariants), Ops: ops, OutputSlots: []uint32{outSlot}, SlotMeta: slotMeta}, true
}

type verifyLogitsInfo struct {
	// logitsSlot is the [B, 1, V] (or 2D [B, V]) logits slot feeding argmax.
	logitsSlot uint32
	// logitsCastOp is an optional cast applied to logits before argmax.
	logitsCastOp *pb.FunctionOp
	// tpShardSize is the per-rank vocab shard width when greedy decoding uses distributed TP argmax.
	tpShardSize int64
	// tpWorldSize is the TP world size when tpShardSize is positive.
	tpWorldSize int64
}

func extractLogitsInfo(greedySlot uint32, batchSize int64, idx *bodySlotIndex) (verifyLogitsInfo, bool) {
	gm := idx.meta[greedySlot]
	if gm == nil || len(gm.GetShape()) != 1 || gm.GetShape()[0] != batchSize || !isIntDtype(gm.GetDtype()) {
		return verifyLogitsInfo{}, false
	}
	logits2d, shardSize, worldSize, ok := matchStandardArgmax(greedySlot, idx)
	if !ok {
		logits2d, shardSize, worldSize, ok = matchDistributedTPArgmax(greedySlot, batchSize, idx)
	}
	if !ok {
		return verifyLogitsInfo{}, false
	}
	m2 := idx.meta[logits2d]
	if m2 == nil || len(m2.GetShape()) != 2 || m2.GetShape()[0] != batchSize || m2.GetShape()[1] < 2 {
		return verifyLogitsInfo{}, false
	}

	cur := logits2d
	var castOp *pb.FunctionOp
	if op, _, exists := idx.opFor(cur); exists && (op.GetOp() == "aten._to_copy.default" || op.GetOp() == "aten.to.dtype") {
		if src, okS := argAtSlot(op, 0); okS {
			castOp, cur = op, src
		}
	}
	logitsSlot := cur
	if src3d, okS := peelLogitsSeqSelect(cur, idx); okS {
		m3 := idx.meta[src3d]
		if m3 != nil && len(m3.GetShape()) == 3 && m3.GetShape()[0] == batchSize && m3.GetShape()[1] == 1 && m3.GetShape()[2] == m2.GetShape()[1] {
			logitsSlot = src3d
		} else if shardSize == 0 {
			return verifyLogitsInfo{}, false
		}
	} else if shardSize == 0 {
		return verifyLogitsInfo{}, false
	}
	return verifyLogitsInfo{
		logitsSlot:   logitsSlot,
		logitsCastOp: castOp,
		tpShardSize:  shardSize,
		tpWorldSize:  worldSize,
	}, true
}

func isLastDim2D(arg *pb.OpArg) bool {
	d, ok := argInt(arg)
	return ok && (d == -1 || d == 1)
}

func matchStandardArgmax(greedySlot uint32, idx *bodySlotIndex) (uint32, int64, int64, bool) {
	argOp, _, exists := idx.opFor(greedySlot)
	if !exists {
		return 0, 0, 0, false
	}
	ba, ok := bindOp(argOp, "aten.argmax.default", 0, "self", "dim", "keepdim")
	if !ok || ba[1] == nil || isNoneArg(ba[1]) || !isLastDim2D(ba[1]) {
		return 0, 0, 0, false
	}
	logits2d, ok := argSlot(ba[0])
	if !ok {
		return 0, 0, 0, false
	}
	if ba[2] != nil && !isNoneArg(ba[2]) {
		if kd, okK := argBool(ba[2]); !okK || kd {
			return 0, 0, 0, false
		}
	}
	return logits2d, 0, 0, true
}

func matchDistributedTPArgmax(greedySlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, int64, int64, bool) {
	sqOp, _, ok := idx.opFor(greedySlot)
	if !ok {
		return 0, 0, 0, false
	}
	bsq, ok := bindOp(sqOp, "aten.squeeze.dim", 0, "self", "dim")
	if !ok || !isLastDim2D(bsq[1]) {
		return 0, 0, 0, false
	}
	sumSlot, ok := argSlot(bsq[0])
	if !ok {
		return 0, 0, 0, false
	}
	addOp, _, ok := idx.opFor(sumSlot)
	if !ok {
		return 0, 0, 0, false
	}
	badd, ok := bindOp(addOp, "aten.add.Tensor", 0, "self", "other", "alpha")
	if !ok {
		return 0, 0, 0, false
	}
	if badd[2] != nil && !isNoneArg(badd[2]) {
		if a, okA := argInt(badd[2]); !okA || a != 1 {
			return 0, 0, 0, false
		}
	}
	a0, ok0 := argSlot(badd[0])
	a1, ok1 := argSlot(badd[1])
	if !ok0 || !ok1 {
		return 0, 0, 0, false
	}
	bestRank, shardSize, gIdxSlot, ok := matchTPRankOffsetAndGather(a0, a1, idx)
	if !ok {
		bestRank, shardSize, gIdxSlot, ok = matchTPRankOffsetAndGather(a1, a0, idx)
	}
	if !ok || shardSize <= 1 {
		return 0, 0, 0, false
	}
	brOp, _, ok := idx.opFor(bestRank)
	if !ok {
		return 0, 0, 0, false
	}
	bbr, ok := bindOp(brOp, "aten.argmax.default", 0, "self", "dim", "keepdim")
	if !ok || !isLastDim2D(bbr[1]) {
		return 0, 0, 0, false
	}
	gValsSlot, okGV := argSlot(bbr[0])
	brKeep, okBK := argBool(bbr[2])
	if !okGV || !okBK || !brKeep {
		return 0, 0, 0, false
	}
	maxValsSlot, worldSize, ok := matchLastDimTPAllGather(gValsSlot, batchSize, idx)
	if !ok || worldSize <= 1 {
		return 0, 0, 0, false
	}
	maxIdxSlot, idxWorldSize, ok := matchLastDimTPAllGather(gIdxSlot, batchSize, idx)
	if !ok || idxWorldSize != worldSize {
		return 0, 0, 0, false
	}
	maxOp, maxOpIdx, ok := idx.opFor(maxValsSlot)
	if !ok || maxValsSlot != idx.opStarts[maxOpIdx] || maxIdxSlot != idx.opStarts[maxOpIdx]+1 {
		return 0, 0, 0, false
	}
	bm, ok := bindOp(maxOp, "aten.max.dim", 2, "self", "dim", "keepdim")
	if !ok || !isLastDim2D(bm[1]) {
		return 0, 0, 0, false
	}
	localSlot, okL := argSlot(bm[0])
	mKeep, okMK := argBool(bm[2])
	lm := idx.meta[localSlot]
	if !okL || !okMK || !mKeep || lm == nil || len(lm.GetShape()) != 2 || lm.GetShape()[0] != batchSize || lm.GetShape()[1] != shardSize {
		return 0, 0, 0, false
	}
	return localSlot, shardSize, worldSize, true
}

func matchTPRankOffsetAndGather(mulSlot, gatherSlot uint32, idx *bodySlotIndex) (uint32, int64, uint32, bool) {
	mulOp, _, okM := idx.opFor(mulSlot)
	gatOp, _, okG := idx.opFor(gatherSlot)
	if !okM || !okG {
		return 0, 0, 0, false
	}
	bm, ok := bindOp(mulOp, "aten.mul.Scalar", 0, "self", "other")
	if !ok {
		return 0, 0, 0, false
	}
	bestRank, okR := argSlot(bm[0])
	shardSize, okS := argInt(bm[1])
	bg, okBG := bindOp(gatOp, "aten.gather.default", 0, "self", "dim", "index", "sparse_grad")
	if !okR || !okS || !okBG || !isLastDim2D(bg[1]) {
		return 0, 0, 0, false
	}
	gIdxSlot, okGI := argSlot(bg[0])
	gRank, okGR := argSlot(bg[2])
	if !okGI || !okGR || gRank != bestRank {
		return 0, 0, 0, false
	}
	return bestRank, shardSize, gIdxSlot, true
}

func matchLastDimTPAllGather(slot uint32, batchSize int64, idx *bodySlotIndex) (uint32, int64, bool) {
	op, _, ok := idx.opFor(slot)
	if !ok {
		return 0, 0, false
	}
	b, ok := bindOp(op, TPAllGatherOp, 0, "x", "dim")
	if !ok {
		return 0, 0, false
	}
	src, ok := argSlot(b[0])
	if !ok || (b[1] != nil && !isNoneArg(b[1]) && !isLastDim2D(b[1])) {
		return 0, 0, false
	}
	sm, om := idx.meta[src], idx.meta[slot]
	if sm == nil || om == nil || len(sm.GetShape()) != 2 || len(om.GetShape()) != 2 ||
		sm.GetShape()[0] != batchSize || sm.GetShape()[1] != 1 || om.GetShape()[0] != batchSize {
		return 0, 0, false
	}
	return src, om.GetShape()[1], true
}

func peelLogitsSeqSelect(slot uint32, idx *bodySlotIndex) (uint32, bool) {
	selOp, _, exists := idx.opFor(slot)
	if !exists {
		return 0, false
	}
	switch selOp.GetOp() {
	case "aten.select.int":
		bs, ok := bindOp(selOp, "aten.select.int", 0, "self", "dim", "index")
		if !ok {
			return 0, false
		}
		s, okS := argSlot(bs[0])
		d, okD := argInt(bs[1])
		i, okI := argInt(bs[2])
		return s, okS && okD && okI && d == 1 && (i == -1 || i == 0)
	case "aten.squeeze.dim":
		bs, ok := bindOp(selOp, "aten.squeeze.dim", 0, "self", "dim")
		if !ok {
			return 0, false
		}
		s, okS := argSlot(bs[0])
		d, okD := argInt(bs[1])
		return s, okS && okD && d == 1
	case "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default":
		bs, ok := bindOp(selOp, selOp.GetOp(), 0, "self", "size")
		if !ok {
			return 0, false
		}
		return argSlot(bs[0])
	default:
		return 0, false
	}
}

func findInputIdsSlot(tokSlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, bool) {
	var found uint32
	var foundAny bool
	for _, useIdx := range idx.uses[tokSlot] {
		if idx.ops[useIdx].GetOp() == "aten.full_like.default" {
			continue
		}
		slot := idx.opStarts[useIdx]
		if src, ok := peelUnsqueeze1To2D(slot, batchSize, idx); ok && src == tokSlot && !foundAny {
			found, foundAny = slot, true
			continue
		}
		return 0, false
	}
	return found, foundAny
}

func findPos1DSlot(stepSlot uint32, stepAddIdx int, outTokensStepUnsq uint32, idx *bodySlotIndex) (uint32, int64, int, bool) {
	stepPosOpIdx := -1
	var pos1dSlot, posSourceSlot uint32
	var posOffset int64
	var hasPosSource bool
	for _, useIdx := range idx.uses[stepSlot] {
		slot := idx.opStarts[useIdx]
		if useIdx == stepAddIdx || slot == outTokensStepUnsq {
			continue
		}
		if c, matched := extractAddIntConst(idx.ops[useIdx], stepSlot); matched && c >= 0 && !hasPosSource {
			posSourceSlot, posOffset, stepPosOpIdx, hasPosSource = slot, c, useIdx, true
			continue
		}
		if isUnsqueezeTo1D(slot, stepSlot, idx) && !hasPosSource {
			pos1dSlot, posOffset, hasPosSource = slot, 0, true
			continue
		}
		return 0, 0, -1, false
	}
	if !hasPosSource {
		return 0, 0, -1, false
	}
	if stepPosOpIdx >= 0 {
		if len(idx.uses[posSourceSlot]) != 1 {
			return 0, 0, -1, false
		}
		uSlot := idx.opStarts[idx.uses[posSourceSlot][0]]
		if !isUnsqueezeTo1D(uSlot, posSourceSlot, idx) {
			return 0, 0, -1, false
		}
		pos1dSlot = uSlot
	}
	if len(idx.uses[pos1dSlot]) == 1 {
		cIdx := idx.uses[pos1dSlot][0]
		if opName := idx.ops[cIdx].GetOp(); opName == "aten._to_copy.default" || opName == "aten.to.dtype" {
			if cm := idx.meta[idx.opStarts[cIdx]]; cm != nil && len(cm.GetShape()) == 1 && cm.GetShape()[0] == 1 && isIntDtype(cm.GetDtype()) {
				pos1dSlot = idx.opStarts[cIdx]
			}
		}
	}
	pm := idx.meta[pos1dSlot]
	if pm == nil || len(pm.GetShape()) != 1 || pm.GetShape()[0] != 1 || !isIntDtype(pm.GetDtype()) {
		return 0, 0, -1, false
	}
	return pos1dSlot, posOffset, stepPosOpIdx, true
}

func isKVIndexCopy(op *pb.FunctionOp, cacheSlot, pos1dSlot uint32, inplaceOnly bool) bool {
	if op.GetOp() != "aten.index_copy_.default" && (inplaceOnly || op.GetOp() != "aten.index_copy.default") {
		return false
	}
	b, ok := bindOp(op, op.GetOp(), 0, "self", "dim", "index", "source")
	if !ok {
		return false
	}
	s, okS := argSlot(b[0])
	d, okD := argInt(b[1])
	ix, okI := argSlot(b[2])
	_, okSrc := argSlot(b[3])
	return okS && okD && okI && okSrc && s == cacheSlot && d == 2 && ix == pos1dSlot
}

func matchAnyKVIndexCopy(op *pb.FunctionOp, pos1dSlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, bool) {
	if op.GetOp() != "aten.index_copy_.default" && op.GetOp() != "aten.index_copy.default" {
		return 0, false
	}
	b, ok := bindOp(op, op.GetOp(), 0, "self", "dim", "index", "source")
	if !ok {
		return 0, false
	}
	cacheSlot, okS := argSlot(b[0])
	d, okD := argInt(b[1])
	ix, okI := argSlot(b[2])
	srcSlot, okSrc := argSlot(b[3])
	if !okS || !okD || !okI || !okSrc || d != 2 || ix != pos1dSlot || int(cacheSlot) >= idx.numInputs {
		return 0, false
	}
	cm, sm := idx.meta[cacheSlot], idx.meta[srcSlot]
	if cm == nil || sm == nil || len(cm.GetShape()) != 4 || len(sm.GetShape()) != 4 {
		return 0, false
	}
	if cm.GetShape()[0] != batchSize || cm.GetShape()[2] < 2 ||
		sm.GetShape()[0] != batchSize || sm.GetShape()[1] != cm.GetShape()[1] ||
		sm.GetShape()[2] != 1 || sm.GetShape()[3] != cm.GetShape()[3] {
		return 0, false
	}
	return cacheSlot, true
}

func verifyCausalSDPA(op *pb.FunctionOp, sdpaOutSlot, pos1dSlot uint32, maxCacheLen int64, idx *bodySlotIndex) bool {
	b, ok := bindOp(op, "aten.scaled_dot_product_attention.default", 0,
		"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
	if !ok {
		return false
	}
	if b[5] != nil && !isNoneArg(b[5]) {
		if ic, okIC := argBool(b[5]); !okIC || ic {
			return false
		}
	}
	if b[4] != nil && !isNoneArg(b[4]) && !isZeroNumericArg(b[4]) {
		return false
	}
	maskSlot, okM := argSlot(b[3])
	if !okM {
		return false
	}
	if containsCausalMaskExpr(maskSlot, pos1dSlot, maxCacheLen, idx, make(map[uint32]bool)) {
		return true
	}
	// Accept the exact all-masked-row NaN guard raw_mask | ~has_valid only when
	// has_valid = raw_mask.any(dim=-1, keepdim=True), raw_mask is strictly causal,
	// and every consumer of sdpaOutSlot zeroes out rows where has_valid is false.
	rawMask, hasValid, ok := matchMaskedRowNaNGuard(maskSlot, idx)
	if !ok || !containsCausalMaskExpr(rawMask, pos1dSlot, maxCacheLen, idx, make(map[uint32]bool)) {
		return false
	}
	return sdpaOutputGuardedByHasValid(sdpaOutSlot, hasValid, idx)
}

func isZeroNumericArg(a *pb.OpArg) bool {
	switch d := a.GetKind().(type) {
	case *pb.OpArg_FloatVal:
		return d.FloatVal == 0
	case *pb.OpArg_IntVal:
		return d.IntVal == 0
	default:
		return false
	}
}

func matchMaskedRowNaNGuard(maskSlot uint32, idx *bodySlotIndex) (rawMaskSlot, hasValidSlot uint32, ok bool) {
	orOp, _, exists := idx.opFor(maskSlot)
	if !exists {
		return 0, 0, false
	}
	var bo []*pb.OpArg
	if bo, ok = bindOp(orOp, "aten.bitwise_or.Tensor", 0, "self", "other"); !ok {
		bo, ok = bindOp(orOp, "aten.logical_or.default", 0, "self", "other")
	}
	if !ok {
		return 0, 0, false
	}
	s0, ok0 := argSlot(bo[0])
	s1, ok1 := argSlot(bo[1])
	if !ok0 || !ok1 {
		return 0, 0, false
	}
	if hv, matched := matchNotAnyLastKeepdim(s1, s0, idx); matched {
		return s0, hv, true
	}
	if hv, matched := matchNotAnyLastKeepdim(s0, s1, idx); matched {
		return s1, hv, true
	}
	return 0, 0, false
}

func matchNotAnyLastKeepdim(notSlot, expectedRawMask uint32, idx *bodySlotIndex) (uint32, bool) {
	notOp, _, exists := idx.opFor(notSlot)
	if !exists {
		return 0, false
	}
	var bn []*pb.OpArg
	var ok bool
	if bn, ok = bindOp(notOp, "aten.bitwise_not.default", 0, "self"); !ok {
		bn, ok = bindOp(notOp, "aten.logical_not.default", 0, "self")
	}
	if !ok {
		return 0, false
	}
	hvSlot, okH := argSlot(bn[0])
	if !okH {
		return 0, false
	}
	anyOp, _, exists := idx.opFor(hvSlot)
	if !exists {
		return 0, false
	}
	ba, ok := bindOp(anyOp, "aten.any.dim", 0, "self", "dim", "keepdim")
	if !ok {
		return 0, false
	}
	src, okS := argSlot(ba[0])
	dim, okD := argInt(ba[1])
	kd, okK := argBool(ba[2])
	rawMeta := idx.meta[src]
	return hvSlot, okS && okD && okK && src == expectedRawMask && rawMeta != nil && isLastDim(dim, len(rawMeta.GetShape())) && kd
}

func sdpaOutputGuardedByHasValid(sdpaOutSlot, hasValidSlot uint32, idx *bodySlotIndex) bool {
	if len(idx.uses[sdpaOutSlot]) == 0 {
		return false
	}
	var sawWhere bool
	for _, useIdx := range idx.uses[sdpaOutSlot] {
		op := idx.ops[useIdx]
		switch op.GetOp() {
		case "aten.zeros_like.default", "aten.full_like.default":
			continue
		case "aten.where.self":
			bw, ok := bindOp(op, "aten.where.self", 0, "condition", "self", "other")
			if !ok {
				return false
			}
			cSlot, okC := argSlot(bw[0])
			tSlot, okT := argSlot(bw[1])
			fSlot, okF := argSlot(bw[2])
			if !okC || !okT || !okF || cSlot != hasValidSlot || tSlot != sdpaOutSlot || fSlot == sdpaOutSlot {
				return false
			}
			sawWhere = true
		default:
			return false
		}
	}
	return sawWhere
}

func containsCausalMaskExpr(slot, pos1dSlot uint32, maxCacheLen int64, idx *bodySlotIndex, seen map[uint32]bool) bool {
	if seen[slot] || int(slot) < idx.numInputs {
		return false
	}
	seen[slot] = true
	op, _, ok := idx.opFor(slot)
	if !ok {
		return false
	}
	switch op.GetOp() {
	case "aten.le.Tensor":
		b, ok := bindOp(op, "aten.le.Tensor", 0, "self", "other")
		if !ok {
			return false
		}
		lhs, ok0 := argSlot(b[0])
		rhs, ok1 := argSlot(b[1])
		return ok0 && ok1 && tracesToArange(lhs, maxCacheLen, idx) && tracesToSlotThroughShapes(rhs, pos1dSlot, idx)
	case "aten.ge.Tensor":
		b, ok := bindOp(op, "aten.ge.Tensor", 0, "self", "other")
		if !ok {
			return false
		}
		lhs, ok0 := argSlot(b[0])
		rhs, ok1 := argSlot(b[1])
		return ok0 && ok1 && tracesToSlotThroughShapes(lhs, pos1dSlot, idx) && tracesToArange(rhs, maxCacheLen, idx)
	case "aten.alias.default", "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten.expand.default", "aten._to_copy.default", "aten.to.dtype":
		s, okS := argAtSlot(op, 0)
		return okS && containsCausalMaskExpr(s, pos1dSlot, maxCacheLen, idx, seen)
	case "aten.bitwise_and.Tensor", "aten.logical_and.default":
		s0, ok0 := argAtSlot(op, 0)
		s1, ok1 := argAtSlot(op, 1)
		return (ok0 && containsCausalMaskExpr(s0, pos1dSlot, maxCacheLen, idx, seen)) ||
			(ok1 && containsCausalMaskExpr(s1, pos1dSlot, maxCacheLen, idx, seen))
	}
	return false
}

func tracesToArange(slot uint32, maxCacheLen int64, idx *bodySlotIndex) bool {
	for range 8 {
		op, _, ok := idx.opFor(slot)
		if !ok {
			return false
		}
		switch op.GetOp() {
		case "aten.arange.default":
			if len(op.GetArgs()) >= 1 {
				end, okE := argInt(op.GetArgs()[0])
				return okE && (maxCacheLen == 0 || end == maxCacheLen)
			}
			return false
		case "aten.arange.start":
			if len(op.GetArgs()) >= 2 {
				start, ok0 := argInt(op.GetArgs()[0])
				end, ok1 := argInt(op.GetArgs()[1])
				return ok0 && ok1 && start == 0 && (maxCacheLen == 0 || end == maxCacheLen)
			}
			return false
		case "aten.alias.default", "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten._to_copy.default", "aten.to.dtype":
			s, okS := argAtSlot(op, 0)
			if !okS {
				return false
			}
			slot = s
		default:
			return false
		}
	}
	return false
}

func tracesToSlotThroughShapes(slot, target uint32, idx *bodySlotIndex) bool {
	for range 8 {
		if slot == target {
			return true
		}
		op, _, ok := idx.opFor(slot)
		if !ok {
			return false
		}
		switch op.GetOp() {
		case "aten.alias.default", "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten._to_copy.default", "aten.to.dtype":
			s, okS := argAtSlot(op, 0)
			if !okS {
				return false
			}
			slot = s
		default:
			return false
		}
	}
	return false
}

func verifyGQAAttention(op *pb.FunctionOp, pos1dSlot uint32, maxCacheLen int64, idx *bodySlotIndex) bool {
	b, ok := bindOp(op, "vxpu.gqa_attention.default", 0, "query", "key", "value", "cache_position", "scale")
	if !ok {
		return false
	}
	kSlot, okK := argSlot(b[1])
	posSlot, okP := argSlot(b[3])
	if !okK || !okP || posSlot != pos1dSlot {
		return false
	}
	km := idx.meta[kSlot]
	return km != nil && len(km.GetShape()) == 4 && (maxCacheLen == 0 || km.GetShape()[2] == maxCacheLen)
}

func verifyCSA2DecodeAttention(
	op *pb.FunctionOp,
	outSlot, pos1dSlot uint32,
	batchSize, maxCacheLen int64,
	numCarried int,
	idx *bodySlotIndex,
) (uint32, int64, bool) {
	b, ok := bindOp(op, csa2DecodeAttentionWorkerOp, 0,
		"q", "k", "kv_norm_weight", "cos", "sin", "kv_cache", "cache_pos", "attn_sink", "scale", "window_size", "eps")
	if !ok {
		return 0, 0, false
	}
	var slots [8]uint32
	var metas [8]*pb.SlotMeta
	for i := range 8 {
		s, okS := argSlot(b[i])
		if !okS || int(s) >= len(idx.meta) || idx.meta[s] == nil {
			return 0, 0, false
		}
		slots[i], metas[i] = s, idx.meta[s]
	}
	qM, kM, kwM, cosM, sinM, kvM, posM, sinkM := metas[0], metas[1], metas[2], metas[3], metas[4], metas[5], metas[6], metas[7]
	kvSlot, posSlot := slots[5], slots[6]

	scale, okSc := argFiniteFloat(b[8])
	winSize, okW := argInt(b[9])
	if !okSc || scale <= 0 || !okW || winSize <= 0 {
		return 0, 0, false
	}
	if b[10] != nil && !isNoneArg(b[10]) {
		if eps, okE := argFiniteFloat(b[10]); !okE || eps < 0 {
			return 0, 0, false
		}
	}

	qs, ks, kws, sinks := qM.GetShape(), kM.GetShape(), kwM.GetShape(), sinkM.GetShape()
	outM := idx.meta[outSlot]
	if outM == nil || !slices.Equal(outM.GetShape(), qs) || canonicalDtype(outM.GetDtype()) != canonicalDtype(qM.GetDtype()) ||
		len(qs) != 4 || qs[0] != batchSize || qs[1] != 1 || qs[2] < 1 || qs[3] < 1 ||
		len(ks) != 3 || ks[0] != batchSize || ks[1] != 1 || ks[2] != qs[3] ||
		len(kws) != 1 || kws[0] != qs[3] ||
		len(sinks) != 1 || sinks[0] != qs[2] {
		return 0, 0, false
	}
	headDim := qs[3]
	for _, m := range []*pb.SlotMeta{qM, kM, kwM, cosM, sinM, kvM, sinkM} {
		if !fusedAddRMSNormDtypes[canonicalDtype(m.GetDtype())] {
			return 0, 0, false
		}
	}

	// Require an invariant 3D kv_cache buffer that only this op mutates.
	// Subsequent decode steps then overwrite any rejected speculative tail cleanly.
	kvs := kvM.GetShape()
	if int(kvSlot) < numCarried || int(kvSlot) >= idx.numInputs || len(idx.uses[kvSlot]) != 1 ||
		len(kvs) != 3 || kvs[0] != batchSize || kvs[1] < 2 || kvs[2] != headDim ||
		(maxCacheLen != 0 && kvs[1] != maxCacheLen) {
		return 0, 0, false
	}
	for i, s := range slots {
		if i != 5 && s == kvSlot {
			return 0, 0, false
		}
	}

	posShape := posM.GetShape()
	posValidShape := (len(posShape) == 1 && posShape[0] == 1) ||
		(len(posShape) == 2 && posShape[0] == 1 && posShape[1] == 1)
	if !isIntDtype(posM.GetDtype()) || !posValidShape || !tracesToSlotThroughShapes(posSlot, pos1dSlot, idx) {
		return 0, 0, false
	}

	// Accept 2D [T, half_rope] or 3D [1|B, T, half_rope] cos and sin tensors.
	// T == 1 represents pre-sliced per-step RoPE, and T > 1 represents a static table indexed at pos + i.
	cosShape := cosM.GetShape()
	if canonicalDtype(cosM.GetDtype()) != canonicalDtype(sinM.GetDtype()) ||
		!slices.Equal(cosShape, sinM.GetShape()) || (len(cosShape) != 2 && len(cosShape) != 3) {
		return 0, 0, false
	}
	if len(cosShape) == 3 && cosShape[0] != 1 && cosShape[0] != batchSize {
		return 0, 0, false
	}
	halfRope := cosShape[len(cosShape)-1]
	cosTableLen := cosShape[len(cosShape)-2]
	if halfRope <= 0 || 2*halfRope > headDim || cosTableLen < 1 {
		return 0, 0, false
	}
	return kvSlot, cosTableLen, true
}

func collectForwardSlice(
	roots []uint32,
	inputIdsSlot, pos1dSlot uint32,
	numCarried int,
	carriedKVSlots map[uint32]bool,
	idx *bodySlotIndex,
) (map[int]bool, bool) {
	fwd := make(map[int]bool)
	var visit func(slot uint32) bool
	visit = func(slot uint32) bool {
		if slot == inputIdsSlot || slot == pos1dSlot {
			return true
		}
		if int(slot) < numCarried {
			// Only verified carried KV caches may enter verify_body; step, cur_tok, out_tokens, and done are rejected.
			return carriedKVSlots[slot]
		}
		if int(slot) < idx.numInputs {
			return true
		}
		op, opIdx, ok := idx.opFor(slot)
		if !ok {
			return false
		}
		if fwd[opIdx] {
			return true
		}
		fwd[opIdx] = true
		inSlots, ok := collectOpValueSlots(op, idx.opStarts[opIdx])
		if !ok {
			return false
		}
		for _, in := range inSlots {
			if !visit(in) {
				return false
			}
		}
		return true
	}
	for _, r := range roots {
		if !visit(r) {
			return nil, false
		}
	}
	return fwd, true
}

func findPromptOuterSlot(
	req *pb.DefineFunctionRequest,
	outer *loopGraph,
	loopOpIdx int,
	wl *pb.WhileLoopOp,
	inputIdsSlot uint32,
	batchSize int64,
	bodyIdx *bodySlotIndex,
) (uint32, bool) {
	var outerEmbedWeight uint32
	var foundEmbed bool
	numCarried := len(wl.GetCarriedSlots())
	for _, useIdx := range bodyIdx.uses[inputIdsSlot] {
		op := bodyIdx.ops[useIdx]
		if op.GetOp() != "aten.embedding.default" && op.GetOp() != hostEmbeddingWorkerOp {
			continue
		}
		wSlot, okW := argAtSlot(op, 0)
		iSlot, okI := argAtSlot(op, 1)
		if okW && okI && iSlot == inputIdsSlot && int(wSlot) >= numCarried && int(wSlot) < bodyIdx.numInputs {
			outerEmbedWeight = wl.GetInvariantSlots()[int(wSlot)-numCarried]
			foundEmbed = true
			break
		}
	}
	if !foundEmbed {
		return 0, false
	}
	outerMeta := req.GetSlotMeta()
	for i := range loopOpIdx {
		op := outer.ops[i].op
		if op.GetOp() != "aten.embedding.default" && op.GetOp() != hostEmbeddingWorkerOp {
			continue
		}
		wSlot, okW := argAtSlot(op, 0)
		pSlot, okP := argAtSlot(op, 1)
		if !okW || !okP || wSlot != outerEmbedWeight || pSlot >= req.GetNumInputs() {
			continue
		}
		if pm := outerMeta[pSlot]; pm != nil && len(pm.GetShape()) == 2 && pm.GetShape()[0] == batchSize && pm.GetShape()[1] >= 1 && isIntDtype(pm.GetDtype()) {
			return pSlot, true
		}
	}
	return 0, false
}
