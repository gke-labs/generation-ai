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
	"sync"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	whileLoopSpeculationRuleName   = "while_loop_speculative_decode"
	maxSpeculativeBatchSize        = 4
	defaultSpeculativeMaxDepth     = 4
	defaultSpeculativeInitialDepth = 3
	defaultSpeculativeNgramOrder   = 4
	speculativeProbeInterval       = 32
	speculativeStatsDecayWindow    = 1024
)

type symDimKind uint8

const (
	symConst symDimKind = iota
	symM
	symBM
)

type symDim struct {
	kind symDimKind
	val  int64
}

type symShape []symDim

func constSymShape(shape []int64) symShape {
	out := make(symShape, len(shape))
	for i, d := range shape {
		out[i] = symDim{kind: symConst, val: d}
	}
	return out
}

func (s symShape) concrete(batchSize, width int64) []int64 {
	out := make([]int64, len(s))
	for i, d := range s {
		switch d.kind {
		case symM:
			out[i] = width
		case symBM:
			out[i] = batchSize * width
		default:
			out[i] = d.val
		}
	}
	return out
}

func (s symShape) hasDynamic() bool {
	for _, d := range s {
		if d.kind != symConst {
			return true
		}
	}
	return false
}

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
		plan, matched := planSpeculativeWhileLoop(req, root, i, wl)
		if matched {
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
	stepIdx    int
	maxSteps   int64
	hasDone    bool
	doneIdx    int
	condOpUsed []bool
}

func analyzeSpeculativeCond(cond *pb.FunctionSubgraph, numCarried int) (condLoopInfo, bool) {
	var info condLoopInfo
	if cond == nil || len(cond.GetOutputSlots()) != 1 || len(cond.GetSlotMeta()) == 0 {
		return info, false
	}
	numInputs := int(cond.GetNumInputs())
	slotMeta := cond.GetSlotMeta()
	ops := cond.GetOps()
	opOfSlot := make(map[uint32]int, len(ops))
	cur := uint32(numInputs)
	for i, op := range ops {
		if op == nil || op.GetWhileLoop() != nil {
			return info, false
		}
		cnt := max(op.GetUnpackOutputs(), 1)
		for k := range cnt {
			opOfSlot[cur+k] = i
		}
		cur += cnt
	}
	if int(cur) != len(slotMeta) {
		return info, false
	}
	used := make([]bool, len(ops))
	outSlot := cond.GetOutputSlots()[0]
	outIdx, ok := opOfSlot[outSlot]
	if !ok {
		return info, false
	}
	outOp := ops[outIdx]
	used[outIdx] = true

	var cmpSlot uint32
	if b, ok := bindOp(outOp, "aten.bitwise_and.Tensor", 0, "self", "other"); ok {
		s0, ok0 := argSlot(b[0])
		s1, ok1 := argSlot(b[1])
		if !ok0 || !ok1 {
			return info, false
		}
		if dIdx, ok := matchNotAllDone(s1, ops, opOfSlot, used, numCarried, slotMeta); ok {
			cmpSlot = s0
			info.hasDone = true
			info.doneIdx = dIdx
		} else if dIdx, ok := matchNotAllDone(s0, ops, opOfSlot, used, numCarried, slotMeta); ok {
			cmpSlot = s1
			info.hasDone = true
			info.doneIdx = dIdx
		} else {
			return info, false
		}
	} else if b, ok := bindOp(outOp, "aten.logical_and.default", 0, "self", "other"); ok {
		s0, ok0 := argSlot(b[0])
		s1, ok1 := argSlot(b[1])
		if !ok0 || !ok1 {
			return info, false
		}
		if dIdx, ok := matchNotAllDone(s1, ops, opOfSlot, used, numCarried, slotMeta); ok {
			cmpSlot = s0
			info.hasDone = true
			info.doneIdx = dIdx
		} else if dIdx, ok := matchNotAllDone(s0, ops, opOfSlot, used, numCarried, slotMeta); ok {
			cmpSlot = s1
			info.hasDone = true
			info.doneIdx = dIdx
		} else {
			return info, false
		}
	} else {
		cmpSlot = outSlot
	}

	cmpIdx, ok := opOfSlot[cmpSlot]
	if !ok {
		return info, false
	}
	used[cmpIdx] = true
	b, ok := bindOp(ops[cmpIdx], "aten.lt.Scalar", 0, "self", "other")
	if !ok {
		return info, false
	}
	stepSlot, okS := argSlot(b[0])
	maxSteps, okM := argInt(b[1])
	if !okS || !okM || int(stepSlot) >= numCarried || maxSteps < 2 {
		return info, false
	}
	if !isScalarIntMeta(slotMeta[stepSlot]) {
		return info, false
	}
	if info.hasDone && info.doneIdx == int(stepSlot) {
		return info, false
	}
	// Require every op in cond to be accounted for so no hidden termination guard is ignored.
	for _, u := range used {
		if !u {
			return info, false
		}
	}
	info.stepIdx = int(stepSlot)
	info.maxSteps = maxSteps
	info.condOpUsed = used
	return info, true
}

func matchNotAllDone(slot uint32, ops []*pb.FunctionOp, opOfSlot map[uint32]int, used []bool, numCarried int, slotMeta []*pb.SlotMeta) (int, bool) {
	notIdx, ok := opOfSlot[slot]
	if !ok {
		return 0, false
	}
	var allSlot uint32
	if b, ok := bindOp(ops[notIdx], "aten.bitwise_not.default", 0, "self"); ok {
		s, okS := argSlot(b[0])
		if !okS {
			return 0, false
		}
		allSlot = s
	} else if b, ok := bindOp(ops[notIdx], "aten.logical_not.default", 0, "self"); ok {
		s, okS := argSlot(b[0])
		if !okS {
			return 0, false
		}
		allSlot = s
	} else {
		return 0, false
	}
	allIdx, ok := opOfSlot[allSlot]
	if !ok {
		return 0, false
	}
	bAll, ok := bindOp(ops[allIdx], "aten.all.default", 0, "self")
	if !ok {
		return 0, false
	}
	doneSlot, okD := argSlot(bAll[0])
	if !okD || int(doneSlot) >= numCarried {
		return 0, false
	}
	dm := slotMeta[doneSlot]
	if dm == nil || dm.GetDtype() != "bool" || len(dm.GetShape()) != 1 || dm.GetShape()[0] < 1 {
		return 0, false
	}
	used[notIdx] = true
	used[allIdx] = true
	return int(doneSlot), true
}

func isIntDtype(dt string) bool {
	return dt == "int64" || dt == "int32"
}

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
	return &bodySlotIndex{
		ops:       ops,
		meta:      sub.GetSlotMeta(),
		opOfSlot:  opOfSlot,
		opStarts:  opStarts,
		uses:      uses,
		numInputs: numInputs,
	}, true
}

func (b *bodySlotIndex) opFor(slot uint32) (*pb.FunctionOp, int, bool) {
	idx, ok := b.opOfSlot[slot]
	if !ok {
		return nil, -1, false
	}
	return b.ops[idx], idx, true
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
	condInfo, ok := analyzeSpeculativeCond(wl.GetCond(), numCarried)
	if !ok {
		return nil, false
	}
	body := wl.GetBody()
	idx, ok := buildBodySlotIndex(body)
	if !ok || len(body.GetOutputSlots()) != numCarried {
		return nil, false
	}

	// 1. Verify step carried update: step_next = step + 1.
	stepSlot := uint32(condInfo.stepIdx)
	stepOut := body.GetOutputSlots()[condInfo.stepIdx]
	stepAddOp, stepAddIdx, ok := idx.opFor(stepOut)
	if !ok || !matchAddIntConst(stepAddOp, stepSlot, 1) {
		return nil, false
	}

	// 2. Identify out_tokens carried slot updated along dim 1 at step.
	outTokensIdx := -1
	var outTokensInplace bool
	var outTokensOpIdx int
	var outTokensStepUnsq uint32
	var nextTokSlot uint32
	var batchSize int64
	for k := range numCarried {
		if k == condInfo.stepIdx || (condInfo.hasDone && k == condInfo.doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 2 || !isIntDtype(m.GetDtype()) {
			continue
		}
		if m.GetShape()[0] < 1 || m.GetShape()[0] > maxSpeculativeBatchSize || m.GetShape()[1] < condInfo.maxSteps {
			continue
		}
		op, opIdx, ok := idx.opFor(body.GetOutputSlots()[k])
		if !ok {
			continue
		}
		stepU, tokS, inplace, matched := matchOutTokensUpdate(op, uint32(k), stepSlot, m.GetShape()[0], idx)
		if !matched {
			continue
		}
		// out_tokens must only be used by its update op inside the loop body.
		if len(idx.uses[k]) != 1 || idx.uses[k][0] != opIdx {
			return nil, false
		}
		if outTokensIdx >= 0 {
			return nil, false
		}
		outTokensIdx = k
		outTokensInplace = inplace
		outTokensOpIdx = opIdx
		outTokensStepUnsq = stepU
		nextTokSlot = tokS
		batchSize = m.GetShape()[0]
	}
	if outTokensIdx < 0 {
		return nil, false
	}
	if condInfo.hasDone && idx.meta[condInfo.doneIdx].GetShape()[0] != batchSize {
		return nil, false
	}

	// 3. Identify cur_tok carried slot whose output is nextTokSlot.
	tokIdx := -1
	for k := range numCarried {
		if k == condInfo.stepIdx || k == outTokensIdx || (condInfo.hasDone && k == condInfo.doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 1 || m.GetShape()[0] != batchSize || !isIntDtype(m.GetDtype()) {
			continue
		}
		if body.GetOutputSlots()[k] == nextTokSlot {
			tokIdx = k
			break
		}
	}
	if tokIdx < 0 {
		return nil, false
	}

	// 4. Identify optional done carried slot and EOS handling.
	hasDone := condInfo.hasDone
	doneIdx := condInfo.doneIdx
	hasEOS := false
	var eosInvIdx uint32
	var padTokenID int64
	rawNextTokSlot := nextTokSlot
	if condInfo.hasDone {
		rawTok, padID, eosInv, ok := matchEOSDoneHandling(
			uint32(doneIdx), uint32(tokIdx), nextTokSlot, body.GetOutputSlots()[doneIdx], numCarried, batchSize, idx,
		)
		if !ok {
			return nil, false
		}
		rawNextTokSlot = rawTok
		padTokenID = padID
		eosInvIdx = eosInv
		hasEOS = true
	} else {
		// Check for a carried [B] bool done slot kept unchanged (e.g. eos_token_ids=()).
		for k := range numCarried {
			if k == condInfo.stepIdx || k == outTokensIdx || k == tokIdx {
				continue
			}
			m := idx.meta[k]
			if m == nil || len(m.GetShape()) != 1 || m.GetShape()[0] != batchSize || m.GetDtype() != "bool" {
				continue
			}
			outS := body.GetOutputSlots()[k]
			if outS == uint32(k) && len(idx.uses[k]) == 0 {
				hasDone = true
				doneIdx = k
				break
			}
			if op, opIdx, ok := idx.opFor(outS); ok && op.GetOp() == "aten.clone.default" && len(idx.uses[k]) == 1 && idx.uses[k][0] == opIdx {
				if b, ok := bindOp(op, "aten.clone.default", 0, "self", "memory_format"); ok {
					if s, okS := argSlot(b[0]); okS && s == uint32(k) {
						hasDone = true
						doneIdx = k
						break
					}
				}
			}
		}
	}

	// 5. Extract greedy argmax and optional runtime sampling guard from rawNextTokSlot.
	greedySlot, sampleGuard, samplingOps, ok := extractGreedyAndSampleGuard(rawNextTokSlot, numCarried, wl.GetInvariantSlots(), idx)
	if !ok {
		return nil, false
	}

	// 6. Trace greedySlot back to logits3d [B, 1, V] and optional float cast before argmax.
	logits3dSlot, logitsCastOp, ok := extractLogits3D(greedySlot, batchSize, idx)
	if !ok {
		return nil, false
	}

	// 7. Find input_ids ([B, 1] from cur_tok) and pos_1d ([1] from step + offset).
	inputIdsSlot, ok := findInputIdsSlot(uint32(tokIdx), batchSize, idx)
	if !ok {
		return nil, false
	}
	pos1dSlot, posOffset, stepPosOpIdx, ok := findPos1DSlot(stepSlot, stepAddIdx, outTokensStepUnsq, idx)
	if !ok {
		return nil, false
	}

	// 8. Identify carried KV caches and verify no unknown carried slots exist.
	var verifyCarriedIndices []uint32
	carriedKVSlots := make(map[uint32]bool)
	var maxCacheLen int64
	for k := range numCarried {
		if k == condInfo.stepIdx || k == outTokensIdx || k == tokIdx || (hasDone && k == doneIdx) {
			continue
		}
		m := idx.meta[k]
		if m == nil || len(m.GetShape()) != 4 || m.GetShape()[0] != batchSize || m.GetShape()[2] < 2 {
			return nil, false
		}
		kvOp, kvOpIdx, ok := idx.opFor(body.GetOutputSlots()[k])
		if !ok || !isKVIndexCopy(kvOp, uint32(k), pos1dSlot, false) {
			return nil, false
		}
		// Pre-update carried KV slot must not be read by any op after its update.
		for _, useIdx := range idx.uses[k] {
			if useIdx > kvOpIdx {
				return nil, false
			}
		}
		sMax := m.GetShape()[2]
		if maxCacheLen == 0 {
			maxCacheLen = sMax
		} else if maxCacheLen != sMax {
			return nil, false
		}
		verifyCarriedIndices = append(verifyCarriedIndices, uint32(k))
		carriedKVSlots[uint32(k)] = true
	}

	// 9. Verify EVERY op in body for side-effect soundness and locate KV writes + attention.
	kvWriteOpIndices := make(map[int]bool)
	var kvWriteCount int
	var causalAttnCount int
	var hasGQAAttention bool
	for opIdx, op := range idx.ops {
		name := op.GetOp()
		if opIdx == outTokensOpIdx && outTokensInplace {
			continue
		}
		if name == "aten.index_copy_.default" {
			kvSlot, ok := matchAnyKVIndexCopy(op, pos1dSlot, batchSize, idx)
			if !ok {
				return nil, false
			}
			sMax := idx.meta[kvSlot].GetShape()[2]
			if maxCacheLen == 0 {
				maxCacheLen = sMax
			} else if maxCacheLen != sMax {
				return nil, false
			}
			kvWriteOpIndices[opIdx] = true
			kvWriteCount++
			continue
		}
		if name == "aten.index_copy.default" {
			if kvSlot, ok := matchAnyKVIndexCopy(op, pos1dSlot, batchSize, idx); ok && carriedKVSlots[kvSlot] {
				kvWriteOpIndices[opIdx] = true
				kvWriteCount++
				continue
			}
			if opIdx == outTokensOpIdx {
				continue
			}
		}
		if name == "aten.scaled_dot_product_attention.default" {
			if !verifyCausalSDPA(op, pos1dSlot, maxCacheLen, idx) {
				return nil, false
			}
			causalAttnCount++
			continue
		}
		if name == "vxpu.gqa_attention.default" {
			if !verifyGQAAttention(op, pos1dSlot, maxCacheLen, idx) {
				return nil, false
			}
			causalAttnCount++
			hasGQAAttention = true
			continue
		}
		if pureOps[name] || name == "aten.clone.default" || name == "aten.contiguous.default" {
			continue
		}
		if samplingOps[opIdx] && name == "aten.rand_like.default" {
			continue
		}
		// Any unrecognized or mutating op anywhere in body fails closed.
		return nil, false
	}
	if kvWriteCount == 0 || causalAttnCount == 0 || maxCacheLen < 2 {
		return nil, false
	}

	// 10. Compute forward slice needed for verify_body (from logits3d + carried KV outputs + KV writes).
	roots := []uint32{logits3dSlot}
	for _, cIdx := range verifyCarriedIndices {
		roots = append(roots, body.GetOutputSlots()[cIdx])
	}
	for opIdx := range kvWriteOpIndices {
		roots = append(roots, idx.opStarts[opIdx])
	}
	fwdOps, ok := collectForwardSlice(roots, inputIdsSlot, pos1dSlot, uint32(condInfo.stepIdx), uint32(tokIdx), uint32(outTokensIdx), idx)
	if !ok {
		return nil, false
	}
	// Ensure stepPosOpIdx is not dragged into forward slice (verify takes verify_positions directly).
	if stepPosOpIdx >= 0 && fwdOps[stepPosOpIdx] {
		return nil, false
	}

	// 11. Choose verify width W = maxDraftDepth + 1 respecting batch size, GQA row budget, steps, and cache.
	maxDepth := chooseMaxDraftDepth(batchSize, condInfo.maxSteps, maxCacheLen, hasGQAAttention)
	if maxDepth < 1 {
		return nil, false
	}
	initialDepth := min(maxDepth, defaultSpeculativeInitialDepth)
	verifyWidth := int64(maxDepth) + 1

	// 12. Synthesize width-W verify_body subgraph via symbolic M-axis propagation.
	verifyBody, verifyInvIndices, ok := synthesizeVerifyBody(
		idx,
		fwdOps,
		inputIdsSlot,
		pos1dSlot,
		logits3dSlot,
		logitsCastOp,
		verifyCarriedIndices,
		body.GetOutputSlots(),
		numCarried,
		batchSize,
		verifyWidth,
	)
	if !ok {
		return nil, false
	}

	// 13. Optionally locate prompt_ids outer dynamic input for zero-weight prompt n-gram seeding.
	promptSlot, hasPrompt := findPromptOuterSlot(req, outer, loopOpIdx, wl, inputIdsSlot, batchSize, idx)

	return &pb.WhileLoopSpeculationPlan{
		VerifyBody:               verifyBody,
		MaxDraftDepth:            uint32(maxDepth),
		InitialDraftDepth:        uint32(initialDepth),
		MaxNgramOrder:            defaultSpeculativeNgramOrder,
		StepCarriedIndex:         uint32(condInfo.stepIdx),
		TokenCarriedIndex:        uint32(tokIdx),
		OutputTokensCarriedIndex: uint32(outTokensIdx),
		HasDoneCarried:           hasDone,
		DoneCarriedIndex:         uint32(doneIdx),
		PositionOffset:           posOffset,
		MaxSteps:                 condInfo.maxSteps,
		MaxCacheLen:              maxCacheLen,
		PadTokenId:               padTokenID,
		HasEos:                   hasEOS,
		EosInvariantIndex:        eosInvIdx,
		HasPromptSlot:            hasPrompt,
		PromptOuterSlot:          promptSlot,
		SampleGuard:              sampleGuard,
		VerifyCarriedIndices:     verifyCarriedIndices,
		VerifyInvariantIndices:   verifyInvIndices,
		OutputTokensInplace:      outTokensInplace,
	}, true
}

func chooseMaxDraftDepth(batchSize, maxSteps, maxCacheLen int64, hasGQAAttention bool) int32 {
	if batchSize < 1 || batchSize > maxSpeculativeBatchSize {
		return 0
	}
	var maxWidth int64
	switch batchSize {
	case 1:
		maxWidth = defaultSpeculativeMaxDepth + 1
	case 2:
		maxWidth = 4
	default:
		maxWidth = 2
	}
	if hasGQAAttention {
		gqaMaxW := gqaAttentionMaxRows / batchSize
		if gqaMaxW < maxWidth {
			maxWidth = gqaMaxW
		}
	}
	if maxSteps < maxWidth {
		maxWidth = maxSteps
	}
	if maxCacheLen < maxWidth {
		maxWidth = maxCacheLen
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
	switch op.GetOp() {
	case "aten.add.Tensor":
		b, ok = bindOp(op, "aten.add.Tensor", 0, "self", "other", "alpha")
	case "aten.add.Scalar":
		b, ok = bindOp(op, "aten.add.Scalar", 0, "self", "other", "alpha")
	default:
		return 0, false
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
		if c, okC := argInt(b[1]); okC {
			return c, true
		}
	}
	if s1, ok1 := argSlot(b[1]); ok1 && s1 == targetSlot {
		if c, okC := argInt(b[0]); okC {
			return c, true
		}
	}
	return 0, false
}

func matchOutTokensUpdate(op *pb.FunctionOp, outSlot, stepSlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, uint32, bool, bool) {
	var inplace bool
	var b []*pb.OpArg
	var ok bool
	switch op.GetOp() {
	case "aten.index_copy.default":
		b, ok = bindOp(op, "aten.index_copy.default", 0, "self", "dim", "index", "source")
	case "aten.index_copy_.default":
		b, ok = bindOp(op, "aten.index_copy_.default", 0, "self", "dim", "index", "source")
		inplace = true
	default:
		return 0, 0, false, false
	}
	if !ok {
		return 0, 0, false, false
	}
	selfS, okSelf := argSlot(b[0])
	dimV, okDim := argInt(b[1])
	indexS, okIdx := argSlot(b[2])
	srcS, okSrc := argSlot(b[3])
	if !okSelf || !okDim || !okIdx || !okSrc || selfS != outSlot || dimV != 1 {
		return 0, 0, false, false
	}
	if !isUnsqueezeTo1D(indexS, stepSlot, idx) {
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
		if okS && okD && (d == 1 || d == -1) {
			m := idx.meta[s]
			if m != nil && len(m.GetShape()) == 1 && m.GetShape()[0] == batchSize {
				return s, true
			}
		}
	}
	if b, ok := bindOp(op, "aten.view.default", 0, "self", "size"); ok {
		s, okS := argSlot(b[0])
		sz, okSz := argIntSeq(b[1])
		if okS && okSz && len(sz) == 2 && sz[0] == batchSize && sz[1] == 1 {
			m := idx.meta[s]
			if m != nil && len(m.GetShape()) == 1 && m.GetShape()[0] == batchSize {
				return s, true
			}
		}
	}
	return 0, false
}

func matchEOSDoneHandling(
	doneSlot, tokSlot, nextTokSlot, doneOutSlot uint32,
	numCarried int,
	batchSize int64,
	idx *bodySlotIndex,
) (rawTok uint32, padID int64, eosInvIdx uint32, ok bool) {
	// Match next_tok = where(done, full_like(cur_tok, pad_id), raw_next_tok).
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
	padOp, _, ok := idx.opFor(padS)
	if !ok {
		return 0, 0, 0, false
	}
	if bf, ok := bindOp(padOp, "aten.full_like.default", 0, "self", "fill_value", "dtype", "layout", "device", "pin_memory", "memory_format"); ok {
		s, okS := argSlot(bf[0])
		v, okV := argInt(bf[1])
		if !okS || !okV || (s != tokSlot && s != rawS) {
			return 0, 0, 0, false
		}
		padID = v
	} else if bf, ok := bindOp(padOp, "aten.full.default", 0, "size", "fill_value", "dtype", "layout", "device", "pin_memory"); ok {
		sz, okSz := argSingleIntSeq(bf[0])
		v, okV := argInt(bf[1])
		if !okSz || !okV || sz != batchSize {
			return 0, 0, 0, false
		}
		padID = v
	} else {
		return 0, 0, 0, false
	}

	// Match done_next = done | any(unsqueeze(next_tok, -1) == eos_tensor, dim=-1).
	orOp, _, ok := idx.opFor(doneOutSlot)
	if !ok {
		return 0, 0, 0, false
	}
	var bo []*pb.OpArg
	if bo, ok = bindOp(orOp, "aten.bitwise_or.Tensor", 0, "self", "other"); !ok {
		if bo, ok = bindOp(orOp, "aten.logical_or.default", 0, "self", "other"); !ok {
			return 0, 0, 0, false
		}
	}
	o0, ok0 := argSlot(bo[0])
	o1, ok1 := argSlot(bo[1])
	if !ok0 || !ok1 {
		return 0, 0, 0, false
	}
	var anySlot uint32
	switch {
	case o0 == doneSlot:
		anySlot = o1
	case o1 == doneSlot:
		anySlot = o0
	default:
		return 0, 0, 0, false
	}
	anyOp, _, ok := idx.opFor(anySlot)
	if !ok {
		return 0, 0, 0, false
	}
	ba, ok := bindOp(anyOp, "aten.any.dim", 0, "self", "dim", "keepdim")
	if !ok {
		return 0, 0, 0, false
	}
	eqSlot, okEq := argSlot(ba[0])
	anyDim, okDim := argInt(ba[1])
	if !okEq || !okDim || (anyDim != -1 && anyDim != 1) {
		return 0, 0, 0, false
	}
	if ba[2] != nil && !isNoneArg(ba[2]) {
		if kd, okK := argBool(ba[2]); !okK || kd {
			return 0, 0, 0, false
		}
	}
	eqOp, _, ok := idx.opFor(eqSlot)
	if !ok {
		return 0, 0, 0, false
	}
	beq, ok := bindOp(eqOp, "aten.eq.Tensor", 0, "self", "other")
	if !ok {
		return 0, 0, 0, false
	}
	e0, oke0 := argSlot(beq[0])
	e1, oke1 := argSlot(beq[1])
	if !oke0 || !oke1 {
		return 0, 0, 0, false
	}
	var eosSlot uint32
	if isUnsqueezeLast(e0, nextTokSlot, idx) {
		eosSlot = e1
	} else if isUnsqueezeLast(e1, nextTokSlot, idx) {
		eosSlot = e0
	} else {
		return 0, 0, 0, false
	}
	if int(eosSlot) < numCarried || int(eosSlot) >= idx.numInputs {
		return 0, 0, 0, false
	}
	em := idx.meta[eosSlot]
	if em == nil || len(em.GetShape()) != 1 || em.GetShape()[0] < 1 || !isIntDtype(em.GetDtype()) {
		return 0, 0, 0, false
	}
	return rawS, padID, uint32(int(eosSlot) - numCarried), true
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
) (greedySlot uint32, sampleGuard *pb.FunctionSubgraph, samplingOps map[int]bool, ok bool) {
	samplingOps = make(map[int]bool)
	op, _, exists := idx.opFor(rawNextTokSlot)
	if !exists {
		return 0, nil, nil, false
	}
	if op.GetOp() == "aten.argmax.default" {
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
	// Extract sample_guard as a pure subgraph over WhileLoopOp.invariant_slots.
	guard, ok := buildInvariantGuardSubgraph(condSlot, numCarried, len(invariantSlots), idx)
	if !ok {
		return 0, nil, nil, false
	}
	// Collect ops belonging to the sampling branch (allowing pure ops and rand_like;
	// shared forward-pass KV index_copy_ ops are validated separately across the full body).
	var walkSample func(slot uint32) bool
	visited := make(map[uint32]bool)
	walkSample = func(slot uint32) bool {
		if visited[slot] || int(slot) < idx.numInputs {
			return true
		}
		visited[slot] = true
		sop, sIdx, exists := idx.opFor(slot)
		if !exists {
			return false
		}
		if sop.GetOp() == "aten.index_copy_.default" || sop.GetOp() == "vxpu.gqa_attention.default" ||
			sop.GetOp() == "vxpu.fused_add_rmsnorm.default" || sop.GetOp() == "vxpu.fused_swiglu.default" {
			return true
		}
		if sop.GetOp() != "aten.rand_like.default" && !pureOps[sop.GetOp()] {
			return false
		}
		if sop.GetOp() == "aten.rand_like.default" {
			samplingOps[sIdx] = true
		}
		inSlots, ok := collectOpValueSlots(sop, idx.opStarts[sIdx])
		if !ok {
			return false
		}
		for _, in := range inSlots {
			if !walkSample(in) {
				return false
			}
		}
		return true
	}
	if !walkSample(sampledSlot) {
		return 0, nil, nil, false
	}
	return gSlot, guard, samplingOps, true
}

func buildInvariantGuardSubgraph(condSlot uint32, numCarried, numInvariants int, idx *bodySlotIndex) (*pb.FunctionSubgraph, bool) {
	needed := make(map[int]bool)
	var visit func(slot uint32) bool
	visit = func(slot uint32) bool {
		if int(slot) < idx.numInputs {
			// Guard must depend strictly on invariant slots, never on carried state.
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
		cloned := remapFunctionOp(op, slotMap)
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
	return &pb.FunctionSubgraph{
		NumInputs:   uint32(numInvariants),
		Ops:         ops,
		OutputSlots: []uint32{outSlot},
		SlotMeta:    slotMeta,
	}, true
}

func extractLogits3D(greedySlot uint32, batchSize int64, idx *bodySlotIndex) (logits3dSlot uint32, castOp *pb.FunctionOp, ok bool) {
	argOp, _, exists := idx.opFor(greedySlot)
	if !exists {
		return 0, nil, false
	}
	ba, ok := bindOp(argOp, "aten.argmax.default", 0, "self", "dim", "keepdim")
	if !ok {
		return 0, nil, false
	}
	logits2d, okL := argSlot(ba[0])
	if !okL {
		return 0, nil, false
	}
	if ba[1] != nil && !isNoneArg(ba[1]) {
		d, okD := argInt(ba[1])
		if !okD || (d != -1 && d != 1) {
			return 0, nil, false
		}
	}
	if ba[2] != nil && !isNoneArg(ba[2]) {
		if kd, okK := argBool(ba[2]); !okK || kd {
			return 0, nil, false
		}
	}
	m2 := idx.meta[logits2d]
	if m2 == nil || len(m2.GetShape()) != 2 || m2.GetShape()[0] != batchSize || m2.GetShape()[1] < 2 {
		return 0, nil, false
	}

	cur := logits2d
	if op, _, exists := idx.opFor(cur); exists && (op.GetOp() == "aten._to_copy.default" || op.GetOp() == "aten.to.dtype") {
		if len(op.GetArgs()) >= 1 {
			if src, okS := argSlot(op.GetArgs()[0]); okS {
				castOp = op
				cur = src
			}
		}
	}

	selOp, _, exists := idx.opFor(cur)
	if !exists {
		return 0, nil, false
	}
	var src3d uint32
	switch selOp.GetOp() {
	case "aten.select.int":
		bs, ok := bindOp(selOp, "aten.select.int", 0, "self", "dim", "index")
		if !ok {
			return 0, nil, false
		}
		s, okS := argSlot(bs[0])
		d, okD := argInt(bs[1])
		i, okI := argInt(bs[2])
		if !okS || !okD || !okI || d != 1 || (i != -1 && i != 0) {
			return 0, nil, false
		}
		src3d = s
	case "aten.squeeze.dim":
		bs, ok := bindOp(selOp, "aten.squeeze.dim", 0, "self", "dim")
		if !ok {
			return 0, nil, false
		}
		s, okS := argSlot(bs[0])
		d, okD := argInt(bs[1])
		if !okS || !okD || d != 1 {
			return 0, nil, false
		}
		src3d = s
	case "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default":
		bs, ok := bindOp(selOp, selOp.GetOp(), 0, "self", "size")
		if !ok {
			return 0, nil, false
		}
		s, okS := argSlot(bs[0])
		if !okS {
			return 0, nil, false
		}
		src3d = s
	default:
		return 0, nil, false
	}
	m3 := idx.meta[src3d]
	if m3 == nil || len(m3.GetShape()) != 3 || m3.GetShape()[0] != batchSize || m3.GetShape()[1] != 1 || m3.GetShape()[2] != m2.GetShape()[1] {
		return 0, nil, false
	}
	return src3d, castOp, true
}

func findInputIdsSlot(tokSlot uint32, batchSize int64, idx *bodySlotIndex) (uint32, bool) {
	var found uint32
	var foundAny bool
	for _, useIdx := range idx.uses[tokSlot] {
		op := idx.ops[useIdx]
		if op.GetOp() == "aten.full_like.default" {
			continue
		}
		slot := idx.opStarts[useIdx]
		if src, ok := peelUnsqueeze1To2D(slot, batchSize, idx); ok && src == tokSlot {
			if foundAny {
				return 0, false
			}
			found = slot
			foundAny = true
			continue
		}
		return 0, false
	}
	return found, foundAny
}

func findPos1DSlot(stepSlot uint32, stepAddIdx int, outTokensStepUnsq uint32, idx *bodySlotIndex) (pos1dSlot uint32, posOffset int64, stepPosOpIdx int, ok bool) {
	stepPosOpIdx = -1
	var posSourceSlot uint32
	var hasPosSource bool
	for _, useIdx := range idx.uses[stepSlot] {
		if useIdx == stepAddIdx {
			continue
		}
		slot := idx.opStarts[useIdx]
		if slot == outTokensStepUnsq {
			continue
		}
		op := idx.ops[useIdx]
		if c, matched := extractAddIntConst(op, stepSlot); matched && c >= 0 {
			if hasPosSource {
				return 0, 0, -1, false
			}
			posSourceSlot = slot
			posOffset = c
			stepPosOpIdx = useIdx
			hasPosSource = true
			continue
		}
		if isUnsqueezeTo1D(slot, stepSlot, idx) {
			if hasPosSource {
				return 0, 0, -1, false
			}
			pos1dSlot = slot
			posOffset = 0
			hasPosSource = true
			continue
		}
		return 0, 0, -1, false
	}
	if !hasPosSource {
		return 0, 0, -1, false
	}
	if stepPosOpIdx >= 0 {
		// Find the single unsqueeze(pos, 0) consumer of posSourceSlot.
		if len(idx.uses[posSourceSlot]) != 1 {
			return 0, 0, -1, false
		}
		uIdx := idx.uses[posSourceSlot][0]
		uSlot := idx.opStarts[uIdx]
		if !isUnsqueezeTo1D(uSlot, posSourceSlot, idx) {
			return 0, 0, -1, false
		}
		pos1dSlot = uSlot
	}
	// Peel an optional int64/int32 cast right after unsqueeze(pos, 0) if it is the sole consumer.
	if len(idx.uses[pos1dSlot]) == 1 {
		cIdx := idx.uses[pos1dSlot][0]
		cOp := idx.ops[cIdx]
		if cOp.GetOp() == "aten._to_copy.default" || cOp.GetOp() == "aten.to.dtype" {
			cm := idx.meta[idx.opStarts[cIdx]]
			if cm != nil && len(cm.GetShape()) == 1 && cm.GetShape()[0] == 1 && isIntDtype(cm.GetDtype()) {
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
	var b []*pb.OpArg
	var ok bool
	switch op.GetOp() {
	case "aten.index_copy_.default":
		b, ok = bindOp(op, "aten.index_copy_.default", 0, "self", "dim", "index", "source")
	case "aten.index_copy.default":
		if inplaceOnly {
			return false
		}
		b, ok = bindOp(op, "aten.index_copy.default", 0, "self", "dim", "index", "source")
	default:
		return false
	}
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
	var b []*pb.OpArg
	var ok bool
	switch op.GetOp() {
	case "aten.index_copy_.default":
		b, ok = bindOp(op, "aten.index_copy_.default", 0, "self", "dim", "index", "source")
	case "aten.index_copy.default":
		b, ok = bindOp(op, "aten.index_copy.default", 0, "self", "dim", "index", "source")
	default:
		return 0, false
	}
	if !ok {
		return 0, false
	}
	cacheSlot, okS := argSlot(b[0])
	d, okD := argInt(b[1])
	ix, okI := argSlot(b[2])
	srcSlot, okSrc := argSlot(b[3])
	if !okS || !okD || !okI || !okSrc || d != 2 || ix != pos1dSlot {
		return 0, false
	}
	if int(cacheSlot) >= idx.numInputs {
		return 0, false
	}
	cm := idx.meta[cacheSlot]
	sm := idx.meta[srcSlot]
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

func verifyCausalSDPA(op *pb.FunctionOp, pos1dSlot uint32, maxCacheLen int64, idx *bodySlotIndex) bool {
	b, ok := bindOp(op, "aten.scaled_dot_product_attention.default", 0,
		"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
	if !ok {
		return false
	}
	if b[5] != nil && !isNoneArg(b[5]) {
		if ic, okIC := argBool(b[5]); !okIC || ic {
			// is_causal=True over a static KV cache would mask by 0..qIdx instead of 0..pos.
			return false
		}
	}
	if b[4] != nil && !isNoneArg(b[4]) {
		switch d := b[4].GetKind().(type) {
		case *pb.OpArg_FloatVal:
			if d.FloatVal != 0 {
				return false
			}
		case *pb.OpArg_IntVal:
			if d.IntVal != 0 {
				return false
			}
		default:
			return false
		}
	}
	maskSlot, okM := argSlot(b[3])
	if !okM {
		return false
	}
	return containsCausalMaskExpr(maskSlot, pos1dSlot, maxCacheLen, idx, make(map[uint32]bool))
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
	case "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten.expand.default", "aten._to_copy.default", "aten.to.dtype":
		if len(op.GetArgs()) >= 1 {
			if s, okS := argSlot(op.GetArgs()[0]); okS {
				return containsCausalMaskExpr(s, pos1dSlot, maxCacheLen, idx, seen)
			}
		}
	case "aten.bitwise_and.Tensor", "aten.bitwise_or.Tensor", "aten.logical_and.default", "aten.logical_or.default":
		if len(op.GetArgs()) >= 2 {
			s0, ok0 := argSlot(op.GetArgs()[0])
			s1, ok1 := argSlot(op.GetArgs()[1])
			return (ok0 && containsCausalMaskExpr(s0, pos1dSlot, maxCacheLen, idx, seen)) ||
				(ok1 && containsCausalMaskExpr(s1, pos1dSlot, maxCacheLen, idx, seen))
		}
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
				if end, okE := argInt(op.GetArgs()[0]); okE && (maxCacheLen == 0 || end == maxCacheLen) {
					return true
				}
			}
			return false
		case "aten.arange.start":
			if len(op.GetArgs()) >= 2 {
				start, ok0 := argInt(op.GetArgs()[0])
				end, ok1 := argInt(op.GetArgs()[1])
				return ok0 && ok1 && start == 0 && (maxCacheLen == 0 || end == maxCacheLen)
			}
			return false
		case "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten._to_copy.default", "aten.to.dtype":
			if len(op.GetArgs()) >= 1 {
				if s, okS := argSlot(op.GetArgs()[0]); okS {
					slot = s
					continue
				}
			}
			return false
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
		case "aten.unsqueeze.default", "aten.view.default", "aten._unsafe_view.default", "aten._to_copy.default", "aten.to.dtype":
			if len(op.GetArgs()) >= 1 {
				if s, okS := argSlot(op.GetArgs()[0]); okS {
					slot = s
					continue
				}
			}
			return false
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

func collectForwardSlice(
	roots []uint32,
	inputIdsSlot, pos1dSlot, stepSlot, tokSlot, outTokensSlot uint32,
	idx *bodySlotIndex,
) (map[int]bool, bool) {
	fwd := make(map[int]bool)
	var visit func(slot uint32) bool
	visit = func(slot uint32) bool {
		if slot == inputIdsSlot || slot == pos1dSlot {
			return true
		}
		if int(slot) < idx.numInputs {
			// Forward pass must not read step, cur_tok, or out_tokens directly.
			return slot != stepSlot && slot != tokSlot && slot != outTokensSlot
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

func synthesizeVerifyBody(
	idx *bodySlotIndex,
	fwdOps map[int]bool,
	inputIdsSlot, pos1dSlot, logits3dSlot uint32,
	logitsCastOp *pb.FunctionOp,
	verifyCarriedIndices []uint32,
	bodyOutputSlots []uint32,
	numCarried int,
	batchSize, verifyWidth int64,
) (*pb.FunctionSubgraph, []uint32, bool) {
	// Collect invariant indices referenced by ops in the forward slice in deterministic order.
	invUsed := make(map[int]bool)
	for opIdx, op := range idx.ops {
		if !fwdOps[opIdx] {
			continue
		}
		inSlots, ok := collectOpValueSlots(op, idx.opStarts[opIdx])
		if !ok {
			return nil, nil, false
		}
		for _, s := range inSlots {
			if s == inputIdsSlot || s == pos1dSlot {
				continue
			}
			if int(s) >= numCarried && int(s) < idx.numInputs {
				invUsed[int(s)-numCarried] = true
			}
		}
	}
	verifyInvIndices := make([]uint32, 0, len(invUsed))
	for invIdx := range invUsed {
		verifyInvIndices = append(verifyInvIndices, uint32(invIdx))
	}
	slices.Sort(verifyInvIndices)

	// Build initial slot mapping and symbolic shapes for verify_body inputs.
	slotMap := make(map[uint32]uint32, 2+len(verifyCarriedIndices)+len(verifyInvIndices)+len(fwdOps))
	symShapes := make(map[uint32]symShape, len(idx.meta))
	var slotMeta []*pb.SlotMeta

	// Slot 0: verify_tokens [B, W]
	slotMap[inputIdsSlot] = 0
	symShapes[inputIdsSlot] = symShape{{symConst, batchSize}, {symM, 1}}
	slotMeta = append(slotMeta, &pb.SlotMeta{
		Shape: []int64{batchSize, verifyWidth},
		Dtype: idx.meta[inputIdsSlot].GetDtype(),
	})

	// Slot 1: verify_positions [W]
	slotMap[pos1dSlot] = 1
	symShapes[pos1dSlot] = symShape{{symM, 1}}
	slotMeta = append(slotMeta, &pb.SlotMeta{
		Shape: []int64{verifyWidth},
		Dtype: idx.meta[pos1dSlot].GetDtype(),
	})

	nextSlot := uint32(2)
	for _, cIdx := range verifyCarriedIndices {
		oldSlot := cIdx
		slotMap[oldSlot] = nextSlot
		symShapes[oldSlot] = constSymShape(idx.meta[oldSlot].GetShape())
		slotMeta = append(slotMeta, proto.CloneOf(idx.meta[oldSlot]))
		nextSlot++
	}
	for _, invIdx := range verifyInvIndices {
		oldSlot := uint32(numCarried) + invIdx
		slotMap[oldSlot] = nextSlot
		symShapes[oldSlot] = constSymShape(idx.meta[oldSlot].GetShape())
		slotMeta = append(slotMeta, proto.CloneOf(idx.meta[oldSlot]))
		nextSlot++
	}
	numVerifyInputs := nextSlot

	var outOps []*pb.FunctionOp
	for opIdx, op := range idx.ops {
		if !fwdOps[opIdx] {
			continue
		}
		cnt := max(op.GetUnpackOutputs(), 1)
		origOutMetas := make([]*pb.SlotMeta, cnt)
		for k := range cnt {
			origOutMetas[k] = idx.meta[idx.opStarts[opIdx]+k]
		}
		newOp, outSyms, ok := widenOpForVerify(op, slotMap, symShapes, origOutMetas, batchSize, verifyWidth)
		if !ok {
			return nil, nil, false
		}
		outOps = append(outOps, newOp)
		for k := range cnt {
			oldSlot := idx.opStarts[opIdx] + k
			slotMap[oldSlot] = nextSlot
			symShapes[oldSlot] = outSyms[k]
			slotMeta = append(slotMeta, &pb.SlotMeta{
				Shape: outSyms[k].concrete(batchSize, verifyWidth),
				Dtype: origOutMetas[k].GetDtype(),
			})
			nextSlot++
		}
	}

	logitsSym := symShapes[logits3dSlot]
	if len(logitsSym) != 3 || logitsSym[0].kind != symConst || logitsSym[0].val != batchSize ||
		logitsSym[1].kind != symM || logitsSym[2].kind != symConst {
		return nil, nil, false
	}
	logitsNewSlot, ok := slotMap[logits3dSlot]
	if !ok {
		return nil, nil, false
	}
	logitsArgSlot := logitsNewSlot
	vocabSize := logitsSym[2].val

	// Preserve optional dtype cast on logits before argmax (e.g. .float()).
	if logitsCastOp != nil {
		casted := proto.CloneOf(logitsCastOp)
		casted.Args[0] = opSlotArg(logitsNewSlot)
		outOps = append(outOps, casted)
		castDtype := idx.meta[logits3dSlot].GetDtype()
		for _, kw := range casted.GetKwargs() {
			if kw.GetName() == "dtype" {
				if dv, ok := kw.GetValue().GetKind().(*pb.OpArg_DtypeVal); ok && dv.DtypeVal != "" {
					castDtype = dv.DtypeVal
				}
			}
		}
		if len(casted.GetArgs()) >= 2 {
			if dv, ok := casted.GetArgs()[1].GetKind().(*pb.OpArg_DtypeVal); ok && dv.DtypeVal != "" {
				castDtype = dv.DtypeVal
			}
		}
		logitsArgSlot = nextSlot
		slotMeta = append(slotMeta, &pb.SlotMeta{
			Shape: []int64{batchSize, verifyWidth, vocabSize},
			Dtype: castDtype,
		})
		nextSlot++
	}

	// Emit target_tokens = aten.argmax.default(logits_3d, dim=-1) -> [B, W] int64.
	outOps = append(outOps, &pb.FunctionOp{
		Op: "aten.argmax.default",
		Args: []*pb.OpArg{
			opSlotArg(logitsArgSlot),
			{Kind: &pb.OpArg_IntVal{IntVal: -1}},
		},
	})
	targetTokensSlot := nextSlot
	slotMeta = append(slotMeta, &pb.SlotMeta{
		Shape: []int64{batchSize, verifyWidth},
		Dtype: "int64",
	})
	nextSlot++

	outputSlots := make([]uint32, 0, 1+len(verifyCarriedIndices))
	outputSlots = append(outputSlots, targetTokensSlot)
	for _, cIdx := range verifyCarriedIndices {
		outS, ok := slotMap[bodyOutputSlots[cIdx]]
		if !ok {
			return nil, nil, false
		}
		outputSlots = append(outputSlots, outS)
	}

	return &pb.FunctionSubgraph{
		NumInputs:   numVerifyInputs,
		Ops:         outOps,
		OutputSlots: outputSlots,
		SlotMeta:    slotMeta,
	}, verifyInvIndices, true
}

func widenOpForVerify(
	op *pb.FunctionOp,
	slotMap map[uint32]uint32,
	symShapes map[uint32]symShape,
	origOutMetas []*pb.SlotMeta,
	batchSize, verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	name := op.GetOp()
	remapped := remapFunctionOp(op, slotMap)
	inSlot := func(i int) (uint32, bool) {
		if i >= len(op.GetArgs()) {
			return 0, false
		}
		return argSlot(op.GetArgs()[i])
	}

	switch name {
	case "aten.embedding.default":
		wSlot, okW := inSlot(0)
		iSlot, okI := inSlot(1)
		if !okW || !okI {
			return nil, nil, false
		}
		wSym, iSym := symShapes[wSlot], symShapes[iSlot]
		if len(wSym) != 2 || wSym.hasDynamic() {
			return nil, nil, false
		}
		out := append(slices.Clone(iSym), wSym[1])
		return remapped, []symShape{out}, true

	case "aten.arange.default", "aten.arange.start", "aten.arange.start_step",
		"aten.full.default", "aten.zeros.default", "aten.ones.default",
		"aten.scalar_tensor.default", "aten.empty.memory_format":
		return remapped, []symShape{constSymShape(origOutMetas[0].GetShape())}, true

	case "aten.t.default":
		s, ok := inSlot(0)
		if !ok || symShapes[s].hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{constSymShape(origOutMetas[0].GetShape())}, true

	case "aten.cos.default", "aten.sin.default", "aten.neg.default", "aten.silu.default",
		"aten.gelu.default", "aten.relu.default", "aten.sigmoid.default", "aten.tanh.default",
		"aten.rsqrt.default", "aten.sqrt.default", "aten.exp.default", "aten.log.default",
		"aten.abs.default", "aten.reciprocal.default", "aten.bitwise_not.default",
		"aten.logical_not.default", "aten.pow.Tensor_Scalar", "aten.clamp.default",
		"aten.clamp_min.default", "aten.clamp_max.default", "aten._to_copy.default",
		"aten.to.dtype", "aten.clone.default", "aten.contiguous.default", "aten.zeros_like.default",
		"aten.ones_like.default", "aten.full_like.default", "aten.empty_like.default",
		"aten.add.Scalar", "aten.sub.Scalar", "aten.mul.Scalar", "aten.div.Scalar",
		"aten.eq.Scalar", "aten.ne.Scalar", "aten.lt.Scalar", "aten.le.Scalar",
		"aten.gt.Scalar", "aten.ge.Scalar":
		s, ok := inSlot(0)
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(symShapes[s])}, true

	case "aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor",
		"aten.maximum.default", "aten.minimum.default", "aten.le.Tensor", "aten.lt.Tensor",
		"aten.ge.Tensor", "aten.gt.Tensor", "aten.eq.Tensor", "aten.ne.Tensor",
		"aten.bitwise_and.Tensor", "aten.bitwise_or.Tensor", "aten.logical_and.default",
		"aten.logical_or.default":
		s0, ok0 := inSlot(0)
		if !ok0 {
			return nil, nil, false
		}
		s1, ok1 := inSlot(1)
		if !ok1 {
			return remapped, []symShape{slices.Clone(symShapes[s0])}, true
		}
		out, ok := broadcastSymShapes(symShapes[s0], symShapes[s1])
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{out}, true

	case "aten.where.self":
		s0, ok0 := inSlot(0)
		s1, ok1 := inSlot(1)
		s2, ok2 := inSlot(2)
		if !ok0 || !ok1 || !ok2 {
			return nil, nil, false
		}
		tmp, ok := broadcastSymShapes(symShapes[s0], symShapes[s1])
		if !ok {
			return nil, nil, false
		}
		out, ok := broadcastSymShapes(tmp, symShapes[s2])
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{out}, true

	case "aten.unsqueeze.default":
		b, ok := bindOp(op, "aten.unsqueeze.default", 0, "self", "dim")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		d, okD := argInt(b[1])
		if !okS || !okD {
			return nil, nil, false
		}
		inSym := symShapes[s]
		rank := len(inSym) + 1
		if d < 0 {
			d += int64(rank)
		}
		if d < 0 || int(d) > len(inSym) {
			return nil, nil, false
		}
		out := make(symShape, 0, rank)
		out = append(out, inSym[:d]...)
		out = append(out, symDim{kind: symConst, val: 1})
		out = append(out, inSym[d:]...)
		return remapped, []symShape{out}, true

	case "aten.squeeze.dim":
		b, ok := bindOp(op, "aten.squeeze.dim", 0, "self", "dim")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		d, okD := argNormDim(b[1], len(symShapes[s]))
		if !okS || !okD {
			return nil, nil, false
		}
		inSym := symShapes[s]
		if inSym[d].kind != symConst || inSym[d].val != 1 {
			return nil, nil, false
		}
		out := append(slices.Clone(inSym[:d]), inSym[d+1:]...)
		return remapped, []symShape{out}, true

	case "aten.transpose.int":
		b, ok := bindOp(op, "aten.transpose.int", 0, "self", "dim0", "dim1")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		inSym := symShapes[s]
		d0, ok0 := argNormDim(b[1], len(inSym))
		d1, ok1 := argNormDim(b[2], len(inSym))
		if !okS || !ok0 || !ok1 {
			return nil, nil, false
		}
		out := slices.Clone(inSym)
		out[d0], out[d1] = out[d1], out[d0]
		return remapped, []symShape{out}, true

	case "aten.permute.default":
		b, ok := bindOp(op, "aten.permute.default", 0, "self", "dims")
		if !ok {
			return nil, nil, false
		}
		s, okS := argSlot(b[0])
		dims, okD := argIntSeq(b[1])
		inSym := symShapes[s]
		if !okS || !okD || len(dims) != len(inSym) {
			return nil, nil, false
		}
		out := make(symShape, len(inSym))
		for i, d := range dims {
			if d < 0 {
				d += int64(len(inSym))
			}
			if d < 0 || int(d) >= len(inSym) {
				return nil, nil, false
			}
			out[i] = inSym[d]
		}
		return remapped, []symShape{out}, true

	case "aten.mean.dim", "aten.sum.dim_IntList", "aten.amax.default":
		return widenReductionOp(op, remapped, symShapes)

	case "aten.cat.default":
		return widenCatOp(op, remapped, symShapes, origOutMetas[0])

	case "aten.split.Tensor", "aten.split_with_sizes.default":
		return widenSplitOp(op, remapped, symShapes, origOutMetas)

	case "aten.slice.Tensor":
		return widenSliceOp(op, remapped, symShapes, origOutMetas[0])

	case "aten.mm.default":
		aSlot, okA := inSlot(0)
		bSlot, okB := inSlot(1)
		if !okA || !okB {
			return nil, nil, false
		}
		aSym, bSym := symShapes[aSlot], symShapes[bSlot]
		if len(aSym) != 2 || len(bSym) != 2 || aSym[1].kind != symConst || bSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{{aSym[0], bSym[1]}}, true

	case "aten.addmm.default":
		biasSlot, ok0 := inSlot(0)
		aSlot, ok1 := inSlot(1)
		bSlot, ok2 := inSlot(2)
		if !ok0 || !ok1 || !ok2 {
			return nil, nil, false
		}
		biasSym, aSym, bSym := symShapes[biasSlot], symShapes[aSlot], symShapes[bSlot]
		if biasSym.hasDynamic() || len(aSym) != 2 || len(bSym) != 2 || aSym[1].kind != symConst || bSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{{aSym[0], bSym[1]}}, true

	case "aten.linear.default":
		xSlot, okX := inSlot(0)
		wSlot, okW := inSlot(1)
		if !okX || !okW {
			return nil, nil, false
		}
		xSym, wSym := symShapes[xSlot], symShapes[wSlot]
		if len(xSym) < 2 || xSym[len(xSym)-1].kind != symConst || len(wSym) != 2 || wSym.hasDynamic() {
			return nil, nil, false
		}
		out := slices.Clone(xSym)
		out[len(out)-1] = wSym[0]
		return remapped, []symShape{out}, true

	case "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default":
		return widenViewOp(op, remapped, symShapes, origOutMetas[0], batchSize, verifyWidth)

	case "aten.expand.default":
		return widenExpandOp(op, remapped, symShapes, origOutMetas[0], verifyWidth)

	case "aten.index_copy_.default", "aten.index_copy.default":
		cacheSlot, okC := inSlot(0)
		posSlot, okP := inSlot(2)
		srcSlot, okS := inSlot(3)
		if !okC || !okP || !okS {
			return nil, nil, false
		}
		cSym, pSym, sSym := symShapes[cacheSlot], symShapes[posSlot], symShapes[srcSlot]
		if cSym.hasDynamic() || len(cSym) != 4 || len(pSym) != 1 || pSym[0].kind != symM ||
			len(sSym) != 4 || sSym[2].kind != symM || sSym[0].kind != symConst || sSym[1].kind != symConst || sSym[3].kind != symConst {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(cSym)}, true

	case "aten.scaled_dot_product_attention.default":
		qSlot, okQ := inSlot(0)
		kSlot, okK := inSlot(1)
		vSlot, okV := inSlot(2)
		if !okQ || !okK || !okV {
			return nil, nil, false
		}
		qSym, kSym, vSym := symShapes[qSlot], symShapes[kSlot], symShapes[vSlot]
		if len(qSym) != 4 || qSym[2].kind != symM || kSym.hasDynamic() || vSym.hasDynamic() {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(qSym)}, true

	case "vxpu.gqa_attention.default":
		qSlot, okQ := inSlot(0)
		kSlot, okK := inSlot(1)
		vSlot, okV := inSlot(2)
		pSlot, okP := inSlot(3)
		if !okQ || !okK || !okV || !okP {
			return nil, nil, false
		}
		qSym, kSym, vSym, pSym := symShapes[qSlot], symShapes[kSlot], symShapes[vSlot], symShapes[pSlot]
		if len(qSym) != 4 || qSym[2].kind != symM || kSym.hasDynamic() || vSym.hasDynamic() || len(pSym) != 1 || pSym[0].kind != symM {
			return nil, nil, false
		}
		return remapped, []symShape{slices.Clone(qSym)}, true

	case "vxpu.fused_add_rmsnorm.default":
		xSlot, okX := inSlot(0)
		resSlot, okR := inSlot(1)
		if !okX || !okR {
			return nil, nil, false
		}
		out, ok := broadcastSymShapes(symShapes[xSlot], symShapes[resSlot])
		if !ok || out[len(out)-1].kind != symConst {
			return nil, nil, false
		}
		return remapped, []symShape{out, slices.Clone(out)}, true

	case "vxpu.fused_swiglu.default":
		gSlot, okG := inSlot(0)
		uSlot, okU := inSlot(1)
		if !okG || !okU {
			return nil, nil, false
		}
		out, ok := broadcastSymShapes(symShapes[gSlot], symShapes[uSlot])
		if !ok {
			return nil, nil, false
		}
		return remapped, []symShape{out}, true

	default:
		return nil, nil, false
	}
}

func broadcastSymShapes(a, b symShape) (symShape, bool) {
	n := max(len(a), len(b))
	out := make(symShape, n)
	for i := range n {
		ia := len(a) - 1 - i
		ib := len(b) - 1 - i
		var da, db symDim
		hasA, hasB := ia >= 0, ib >= 0
		if hasA {
			da = a[ia]
		}
		if hasB {
			db = b[ib]
		}
		var d symDim
		switch {
		case !hasA:
			d = db
		case !hasB:
			d = da
		case da == db:
			d = da
		case da.kind == symConst && da.val == 1:
			d = db
		case db.kind == symConst && db.val == 1:
			d = da
		default:
			return nil, false
		}
		out[n-1-i] = d
	}
	return out, true
}

func widenReductionOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape) (*pb.FunctionOp, []symShape, bool) {
	if len(op.GetArgs()) < 2 {
		return nil, nil, false
	}
	s, okS := argSlot(op.GetArgs()[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dims, okD := argIntSeq(op.GetArgs()[1])
	if !okD {
		if single, okSingle := argInt(op.GetArgs()[1]); okSingle {
			dims = []int64{single}
		} else {
			return nil, nil, false
		}
	}
	keepdim := false
	if len(op.GetArgs()) >= 3 && !isNoneArg(op.GetArgs()[2]) {
		kd, okK := argBool(op.GetArgs()[2])
		if !okK {
			return nil, nil, false
		}
		keepdim = kd
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "keepdim" {
			kd, okK := argBool(kw.GetValue())
			if !okK {
				return nil, nil, false
			}
			keepdim = kd
		}
	}
	reduced := make(map[int]bool, len(dims))
	for _, d := range dims {
		if d < 0 {
			d += int64(len(inSym))
		}
		if d < 0 || int(d) >= len(inSym) || inSym[d].kind != symConst {
			// Never reduce across M or B*M.
			return nil, nil, false
		}
		reduced[int(d)] = true
	}
	out := make(symShape, 0, len(inSym))
	for i, dim := range inSym {
		if reduced[i] {
			if keepdim {
				out = append(out, symDim{kind: symConst, val: 1})
			}
			continue
		}
		out = append(out, dim)
	}
	return remapped, []symShape{out}, true
}

func widenCatOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.cat.default", 0, "tensors", "dim")
	if !ok {
		return nil, nil, false
	}
	seq := b[0].GetSequenceVal().GetItems()
	if len(seq) == 0 {
		return nil, nil, false
	}
	firstSlot, ok0 := argSlot(seq[0])
	if !ok0 {
		return nil, nil, false
	}
	baseSym := symShapes[firstSlot]
	dim := 0
	if b[1] != nil && !isNoneArg(b[1]) {
		d, okD := argNormDim(b[1], len(baseSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	if baseSym[dim].kind != symConst {
		return nil, nil, false
	}
	for _, item := range seq[1:] {
		s, okS := argSlot(item)
		if !okS {
			return nil, nil, false
		}
		cur := symShapes[s]
		if len(cur) != len(baseSym) || cur[dim].kind != symConst {
			return nil, nil, false
		}
		for i := range baseSym {
			if i != dim && cur[i] != baseSym[i] {
				return nil, nil, false
			}
		}
	}
	out := slices.Clone(baseSym)
	out[dim] = symDim{kind: symConst, val: outMeta.GetShape()[dim]}
	return remapped, []symShape{out}, true
}

func widenSplitOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, origOutMetas []*pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	if len(op.GetArgs()) < 2 {
		return nil, nil, false
	}
	s, okS := argSlot(op.GetArgs()[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dim := 0
	if len(op.GetArgs()) >= 3 && !isNoneArg(op.GetArgs()[2]) {
		d, okD := argNormDim(op.GetArgs()[2], len(inSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "dim" {
			d, okD := argNormDim(kw.GetValue(), len(inSym))
			if !okD {
				return nil, nil, false
			}
			dim = d
		}
	}
	if inSym[dim].kind != symConst {
		return nil, nil, false
	}
	outs := make([]symShape, len(origOutMetas))
	for i, m := range origOutMetas {
		cur := slices.Clone(inSym)
		cur[dim] = symDim{kind: symConst, val: m.GetShape()[dim]}
		outs[i] = cur
	}
	return remapped, outs, true
}

func widenSliceOp(op, remapped *pb.FunctionOp, symShapes map[uint32]symShape, outMeta *pb.SlotMeta) (*pb.FunctionOp, []symShape, bool) {
	if len(op.GetArgs()) < 1 {
		return nil, nil, false
	}
	s, okS := argSlot(op.GetArgs()[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	dim := 0
	if len(op.GetArgs()) >= 2 && !isNoneArg(op.GetArgs()[1]) {
		d, okD := argNormDim(op.GetArgs()[1], len(inSym))
		if !okD {
			return nil, nil, false
		}
		dim = d
	}
	if inSym[dim].kind != symConst {
		return nil, nil, false
	}
	out := slices.Clone(inSym)
	out[dim] = symDim{kind: symConst, val: outMeta.GetShape()[dim]}
	return remapped, []symShape{out}, true
}

func widenViewOp(
	op, remapped *pb.FunctionOp,
	symShapes map[uint32]symShape,
	outMeta *pb.SlotMeta,
	batchSize, verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, op.GetOp(), 0, "self", "size")
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	if !okS {
		return nil, nil, false
	}
	inSym := symShapes[s]
	outConcrete := outMeta.GetShape()
	if !inSym.hasDynamic() {
		return remapped, []symShape{constSymShape(outConcrete)}, true
	}

	var outSym symShape
	// Case 1: Flatten [B, M, rest...] -> [B*M, prod(rest)] (before mm/addmm).
	if len(inSym) >= 3 && inSym[0] == (symDim{symConst, batchSize}) && inSym[1].kind == symM &&
		len(outConcrete) == 2 && outConcrete[0] == batchSize {
		restProd := int64(1)
		allConst := true
		for _, d := range inSym[2:] {
			if d.kind != symConst {
				allConst = false
				break
			}
			restProd *= d.val
		}
		if allConst && restProd == outConcrete[1] {
			outSym = symShape{{symBM, batchSize}, {symConst, restProd}}
		}
	}
	// Case 2: Unflatten [B*M, Out] -> [B, M, rest...] (after mm/addmm).
	if outSym == nil && len(inSym) == 2 && inSym[0].kind == symBM && inSym[1].kind == symConst &&
		len(outConcrete) >= 3 && outConcrete[0] == batchSize && outConcrete[1] == 1 {
		restProd := int64(1)
		for _, d := range outConcrete[2:] {
			restProd *= d
		}
		if restProd == inSym[1].val {
			outSym = make(symShape, 0, len(outConcrete))
			outSym = append(outSym, symDim{symConst, batchSize}, symDim{symM, 1})
			for _, d := range outConcrete[2:] {
				outSym = append(outSym, symDim{symConst, d})
			}
		}
	}
	// Case 3: Split/merge trailing head dims while preserving [B, M, ...].
	if outSym == nil && len(inSym) >= 3 && inSym[0] == (symDim{symConst, batchSize}) && inSym[1].kind == symM &&
		len(outConcrete) >= 3 && outConcrete[0] == batchSize && outConcrete[1] == 1 {
		inProd, outProd := int64(1), int64(1)
		allConst := true
		for _, d := range inSym[2:] {
			if d.kind != symConst {
				allConst = false
				break
			}
			inProd *= d.val
		}
		for _, d := range outConcrete[2:] {
			outProd *= d
		}
		if allConst && inProd == outProd {
			outSym = make(symShape, 0, len(outConcrete))
			outSym = append(outSym, symDim{symConst, batchSize}, symDim{symM, 1})
			for _, d := range outConcrete[2:] {
				outSym = append(outSym, symDim{symConst, d})
			}
		}
	}
	if outSym == nil {
		return nil, nil, false
	}
	newShape := outSym.concrete(batchSize, verifyWidth)
	remapped.Args[1] = intSeqOpArg(newShape)
	return remapped, []symShape{outSym}, true
}

func widenExpandOp(
	op, remapped *pb.FunctionOp,
	symShapes map[uint32]symShape,
	outMeta *pb.SlotMeta,
	verifyWidth int64,
) (*pb.FunctionOp, []symShape, bool) {
	b, ok := bindOp(op, "aten.expand.default", 0, "self", "size", "implicit")
	if !ok {
		return nil, nil, false
	}
	s, okS := argSlot(b[0])
	target, okT := argIntSeq(b[1])
	if !okS || !okT {
		return nil, nil, false
	}
	inSym := symShapes[s]
	outConcrete := outMeta.GetShape()
	if len(target) != len(outConcrete) || len(inSym) > len(target) {
		return nil, nil, false
	}
	pad := len(target) - len(inSym)
	outSym := make(symShape, len(target))
	newTarget := slices.Clone(target)
	for i := range target {
		if i < pad {
			outSym[i] = symDim{kind: symConst, val: outConcrete[i]}
			continue
		}
		d := inSym[i-pad]
		if d.kind == symM {
			if target[i] != 1 && target[i] != -1 {
				return nil, nil, false
			}
			if target[i] == 1 {
				newTarget[i] = verifyWidth
			}
			outSym[i] = d
		} else if d.kind == symBM {
			return nil, nil, false
		} else {
			outSym[i] = symDim{kind: symConst, val: outConcrete[i]}
		}
	}
	remapped.Args[1] = intSeqOpArg(newTarget)
	return remapped, []symShape{outSym}, true
}

func argIntSeq(a *pb.OpArg) ([]int64, bool) {
	if a == nil {
		return nil, false
	}
	sv, ok := a.GetKind().(*pb.OpArg_SequenceVal)
	if !ok {
		return nil, false
	}
	items := sv.SequenceVal.GetItems()
	out := make([]int64, len(items))
	for i, it := range items {
		v, okV := argInt(it)
		if !okV {
			return nil, false
		}
		out[i] = v
	}
	return out, true
}

func intSeqOpArg(vals []int64) *pb.OpArg {
	items := make([]*pb.OpArg, len(vals))
	for i, v := range vals {
		items[i] = &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}}
	}
	return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
}

func remapFunctionOp(op *pb.FunctionOp, slotMap map[uint32]uint32) *pb.FunctionOp {
	out := proto.CloneOf(op)
	for i, a := range out.Args {
		out.Args[i] = remapOpArg(a, slotMap)
	}
	for _, kw := range out.Kwargs {
		kw.Value = remapOpArg(kw.Value, slotMap)
	}
	return out
}

func remapOpArg(a *pb.OpArg, slotMap map[uint32]uint32) *pb.OpArg {
	if a == nil {
		return nil
	}
	switch k := a.GetKind().(type) {
	case *pb.OpArg_ValueSlot:
		if mapped, ok := slotMap[k.ValueSlot]; ok {
			return opSlotArg(mapped)
		}
	case *pb.OpArg_SequenceVal:
		items := make([]*pb.OpArg, len(k.SequenceVal.GetItems()))
		for i, it := range k.SequenceVal.GetItems() {
			items[i] = remapOpArg(it, slotMap)
		}
		return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{
			Items:   items,
			IsTuple: k.SequenceVal.GetIsTuple(),
		}}}
	}
	return a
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
	// Find embedding weight slot used by aten.embedding.default(embedW, input_ids) in body.
	var outerEmbedWeight uint32
	var foundEmbed bool
	numCarried := len(wl.GetCarriedSlots())
	for _, useIdx := range bodyIdx.uses[inputIdsSlot] {
		op := bodyIdx.ops[useIdx]
		if op.GetOp() != "aten.embedding.default" || len(op.GetArgs()) < 2 {
			continue
		}
		wSlot, okW := argSlot(op.GetArgs()[0])
		iSlot, okI := argSlot(op.GetArgs()[1])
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
		if op.GetOp() != "aten.embedding.default" || len(op.GetArgs()) < 2 {
			continue
		}
		wSlot, okW := argSlot(op.GetArgs()[0])
		pSlot, okP := argSlot(op.GetArgs()[1])
		if !okW || !okP || wSlot != outerEmbedWeight || pSlot >= req.GetNumInputs() {
			continue
		}
		pm := outerMeta[pSlot]
		if pm != nil && len(pm.GetShape()) == 2 && pm.GetShape()[0] == batchSize && pm.GetShape()[1] >= 1 && isIntDtype(pm.GetDtype()) {
			return pSlot, true
		}
	}
	return 0, false
}

// speculativeFnKey identifies one DefineFunction handle in one worker session.
type speculativeFnKey struct {
	// sessionID identifies the owning TensorWorker session.
	sessionID string
	// handle identifies the defined function handle within that session.
	handle uint64
}

// speculativeFnState tracks live per-position acceptance counts, step timings,
// and the current Go-selected draft depth for one speculative DefineFunction.
type speculativeFnState struct {
	// maxDepth is the maximum draft depth supported by verify_body.
	maxDepth int32
	// initialDepth is the initial depth used on startup and periodic probes.
	initialDepth int32
	// currentDepth is the active Go-selected draft depth in [0, maxDepth].
	currentDepth int32
	// draftedByPos holds cumulative draft proposals at each draft position.
	draftedByPos []int64
	// acceptedByPos holds cumulative accepted drafts at each draft position.
	acceptedByPos []int64
	// baseStepCount is the number of timed single-token fallback steps.
	baseStepCount int64
	// baseStepTotalMs is the cumulative wall time of single-token steps in ms.
	baseStepTotalMs float64
	// verifyStepCount is the number of timed multi-token verify steps.
	verifyStepCount int64
	// verifyStepTotalMs is the cumulative wall time of verify steps in ms.
	verifyStepTotalMs float64
	// draftStepTotalMs is the cumulative wall time spent proposing n-gram drafts.
	draftStepTotalMs float64
	// callsSinceDisabled counts consecutive depth-0 calls between probe attempts.
	callsSinceDisabled int64
}

// speculativeLoopController owns adaptive speculation depth selection in Go for
// DefineFunction WhileLoopOp functions, reusing kernelplan.ChooseSpeculationDepth.
type speculativeLoopController struct {
	mu  sync.Mutex
	fns map[speculativeFnKey]*speculativeFnState
}

func (c *speculativeLoopController) register(sessionID string, handle uint64, maxDepth, initialDepth int32) {
	if sessionID == "" || handle == 0 || maxDepth <= 0 {
		return
	}
	initD := min(max(initialDepth, 0), maxDepth)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.fns == nil {
		c.fns = make(map[speculativeFnKey]*speculativeFnState)
	}
	c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}] = &speculativeFnState{
		maxDepth:      maxDepth,
		initialDepth:  initD,
		currentDepth:  initD,
		draftedByPos:  make([]int64, maxDepth),
		acceptedByPos: make([]int64, maxDepth),
	}
}

func (c *speculativeLoopController) chooseDepth(sessionID string, handle uint64) (uint32, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}]
	if st == nil {
		return 0, false
	}
	if st.currentDepth == 0 && st.callsSinceDisabled >= speculativeProbeInterval {
		// Periodically probe with a fresh window so long-lived sessions recover if workload shifts.
		st.callsSinceDisabled = 0
		clear(st.draftedByPos)
		clear(st.acceptedByPos)
		st.baseStepCount = 0
		st.baseStepTotalMs = 0
		st.verifyStepCount = 0
		st.verifyStepTotalMs = 0
		st.draftStepTotalMs = 0
		st.currentDepth = st.initialDepth
	}
	return uint32(st.currentDepth), true
}

func (c *speculativeLoopController) observe(sessionID string, handle uint64, stats *pb.SpeculationRunStats) (kernelplan.SpeculationDecision, bool) {
	if stats == nil {
		return kernelplan.SpeculationDecision{}, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	st := c.fns[speculativeFnKey{sessionID: sessionID, handle: handle}]
	if st == nil {
		return kernelplan.SpeculationDecision{}, false
	}
	if stats.GetActiveDepth() == 0 {
		if st.currentDepth == 0 {
			st.callsSinceDisabled++
		}
		return kernelplan.SpeculationDecision{}, false
	}

	drafted := stats.GetDraftedByPosition()
	accepted := stats.GetAcceptedByPosition()
	n := min(len(st.draftedByPos), min(len(drafted), len(accepted)))
	for i := range n {
		if drafted[i] > 0 {
			st.draftedByPos[i] += drafted[i]
		}
		if accepted[i] > 0 {
			st.acceptedByPos[i] += accepted[i]
		}
	}
	st.baseStepCount += max(stats.GetBaseStepCount(), 0)
	st.baseStepTotalMs += max(stats.GetBaseStepTotalMs(), 0)
	st.verifyStepCount += max(stats.GetVerifyStepCount(), 0)
	st.verifyStepTotalMs += max(stats.GetVerifyStepTotalMs(), 0)
	st.draftStepTotalMs += max(stats.GetDraftStepTotalMs(), 0)

	// Apply exponential window decay so recent workload acceptance shifts take effect.
	if len(st.draftedByPos) > 0 && st.draftedByPos[0] > speculativeStatsDecayWindow {
		for i := range st.draftedByPos {
			st.draftedByPos[i] /= 2
			st.acceptedByPos[i] /= 2
		}
		st.baseStepCount /= 2
		st.baseStepTotalMs /= 2
		st.verifyStepCount /= 2
		st.verifyStepTotalMs /= 2
		st.draftStepTotalMs /= 2
	}

	if len(st.draftedByPos) == 0 || st.draftedByPos[0] <= 0 {
		return kernelplan.SpeculationDecision{}, false
	}
	acc := &kernelplan.SpeculationAcceptance{
		DraftedByPosition:  slices.Clone(st.draftedByPos),
		AcceptedByPosition: slices.Clone(st.acceptedByPos),
	}
	cost := speculativeLoopCost(st)
	decision := kernelplan.ChooseSpeculationDepth(st.maxDepth, acc, cost, true)
	st.currentDepth = decision.Depth
	if decision.Depth > 0 {
		st.callsSinceDisabled = 0
	}
	return decision, true
}

func speculativeLoopCost(st *speculativeFnState) kernelplan.SpeculationCost {
	baseMs := 1.0
	if st.baseStepCount > 0 && st.baseStepTotalMs > 0 {
		baseMs = st.baseStepTotalMs / float64(st.baseStepCount)
	}
	verifyPerTok := 0.04 * baseMs
	draftFixed := 0.02 * baseMs
	if st.baseStepCount > 0 && st.baseStepTotalMs > 0 && st.verifyStepCount > 0 && st.verifyStepTotalMs > 0 {
		verifyMs := st.verifyStepTotalMs / float64(st.verifyStepCount)
		measuredPerTok := (verifyMs - baseMs) / float64(max(st.maxDepth, 1))
		if measuredPerTok > verifyPerTok {
			verifyPerTok = measuredPerTok
		}
		measuredDraft := st.draftStepTotalMs / float64(st.verifyStepCount)
		if measuredDraft > draftFixed {
			draftFixed = measuredDraft
		}
	}
	return kernelplan.SpeculationCost{
		BaseStepMs:       baseMs,
		VerifyBaseMs:     baseMs,
		VerifyPerTokenMs: verifyPerTok,
		DraftFixedMs:     draftFixed,
	}
}

func (c *speculativeLoopController) forgetFunctions(sessionID string, handles []uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, h := range handles {
		delete(c.fns, speculativeFnKey{sessionID: sessionID, handle: h})
	}
}

func (c *speculativeLoopController) forgetSession(sessionID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k := range c.fns {
		if k.sessionID == sessionID {
			delete(c.fns, k)
		}
	}
}

func firstSpeculativePlan(ops []*pb.FunctionOp) *pb.WhileLoopSpeculationPlan {
	for _, op := range ops {
		if plan := op.GetWhileLoop().GetSpeculation(); plan != nil {
			return plan
		}
	}
	return nil
}
