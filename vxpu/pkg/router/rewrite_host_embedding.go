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
	"cmp"
	"math"
	"slices"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	hostEmbeddingRuleName               = "host_embedding_offload"
	hostEmbeddingWorkerOp               = "vxpu.host_embedding.default"
	hostMoERuleName                     = "host_moe_offload"
	hostBF16IndexedMatvecWorkerOp       = "vxpu.host_bf16_indexed_matvec.default"
	hostFP4IndexedMatvecWorkerOp        = "vxpu.host_fp4_indexed_matvec.default"
	defaultMassiveSparseMinBytes        = int64(256) << 20
	defaultMassiveSparseMinScore        = 16.0
	defaultMassiveSparseHBMFraction     = 0.50
	defaultHostOffloadHBMFraction       = 0.85
	defaultHostRAMFraction              = 0.75
	defaultMassiveSparseHostRAMFraction = 0.50
)

func init() {
	pureOps[hostEmbeddingWorkerOp] = true
	pureOps[hostBF16IndexedMatvecWorkerOp] = true
	pureOps[hostFP4IndexedMatvecWorkerOp] = true
}

type offloadCandidateKind uint8

const (
	candidateEmbedding offloadCandidateKind = iota + 1
	candidateBF16MoE
	candidateFP4MoE
)

type hostOffloadInfo struct {
	bytes        int64
	rows         int64
	activeRows   int64
	is2D         bool
	isBF16Bank   bool
	isFP4Weight  bool
	isFP4Scale   bool
	usedEmbed    bool
	usedBF16MoE  bool
	usedFP4W     bool
	usedFP4S     bool
	fp4Partner   uint64
	hasPartner   bool
	disqualified bool
	tier         pb.BoundWeightTier
}

type placementCandidate struct {
	kind   offloadCandidateKind
	weight uint64
	scale  uint64
	bytes  int64
	score  float64
}

func (c placementCandidate) isMassiveSparse() bool {
	return c.kind == candidateEmbedding && c.bytes >= defaultMassiveSparseMinBytes && c.score >= defaultMassiveSparseMinScore
}

func (h *hostOffloadInfo) embedEligible() bool {
	return h != nil && h.is2D && h.bytes > 0 && h.rows > 0 &&
		h.usedEmbed && !h.usedBF16MoE && !h.usedFP4W && !h.usedFP4S && !h.disqualified
}

func (h *hostOffloadInfo) bf16MoEEligible() bool {
	return h != nil && h.isBF16Bank && h.bytes > 0 && h.rows > 0 &&
		h.usedBF16MoE && !h.usedEmbed && !h.usedFP4W && !h.usedFP4S && !h.disqualified
}

func fp4MoEEligible(info map[uint64]*hostOffloadInfo, wHandle uint64) (uint64, int64, bool) {
	w := info[wHandle]
	if w == nil || !w.isFP4Weight || w.bytes <= 0 || w.rows <= 0 || !w.usedFP4W || !w.hasPartner ||
		w.usedEmbed || w.usedBF16MoE || w.usedFP4S || w.disqualified {
		return 0, 0, false
	}
	sHandle := w.fp4Partner
	s := info[sHandle]
	if s == nil || !s.isFP4Scale || s.bytes <= 0 || s.rows != w.rows || !s.usedFP4S || !s.hasPartner || s.fp4Partner != wHandle ||
		s.usedEmbed || s.usedBF16MoE || s.usedFP4W || s.disqualified {
		return 0, 0, false
	}
	return sHandle, satAddInt64(w.bytes, s.bytes), true
}

func isHostTier(tier pb.BoundWeightTier) bool {
	return tier == pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM ||
		tier == pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_MMAP
}

func callerBoundTiersValid(handles []uint64, tiers []pb.BoundWeightTier) bool {
	if len(tiers) == 0 {
		return true
	}
	if len(tiers) != len(handles) {
		return false
	}
	seen := make(map[uint64]pb.BoundWeightTier, len(handles))
	for i, h := range handles {
		t := tiers[i]
		switch t {
		case pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED:
			continue
		case pb.BoundWeightTier_BOUND_WEIGHT_TIER_DEVICE,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_MMAP:
			if prev, ok := seen[h]; ok && prev != t {
				return false
			}
			seen[h] = t
		default:
			return false
		}
	}
	return true
}

// rewriteHostOffloads places read-only bound weights across DEVICE, HOST_RAM,
// and HOST_MMAP under accelerator HBM and host RAM budgets. It scores every
// offloadable weight (pure-gather embedding tables, BF16 MoE expert banks, and
// packed FP4 MoE weight-and-scale pairs) by total_bytes / active_bytes_per_step,
// spills the lowest-value weights off DEVICE until resident weights fit within
// HBM headroom, places hotter offloaded weights in HOST_RAM up to the host RAM
// budget, and spills colder or massive sparse weights to HOST_MMAP.
func rewriteHostOffloads(req *pb.DefineFunctionRequest, device string, hbmBudgetBytes, hostRAMBudgetBytes int64) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	if req == nil || len(req.GetOps()) == 0 || len(req.GetBoundInputHandles()) == 0 || hbmBudgetBytes <= 0 {
		return req, nil
	}
	if dev := kernelplan.NormalizeDeviceType(device); dev != "cuda" && dev != "tpu" {
		return req, nil
	}
	if !callerBoundTiersValid(req.GetBoundInputHandles(), req.GetBoundInputTiers()) {
		return req, nil
	}
	bound := rootBoundInputs(req)
	info, totalBoundBytes := collectHostOffloadInfo(req, bound)
	callerTier := make(map[uint64]pb.BoundWeightTier)
	for i, t := range req.GetBoundInputTiers() {
		if t != pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED {
			h := req.GetBoundInputHandles()[i]
			callerTier[h] = t
			if entry := info[h]; entry != nil {
				entry.disqualified = true
			}
		}
	}
	var callerHostBytes, callerHostRAMBytes int64
	for h, t := range callerTier {
		if entry := info[h]; entry != nil && isHostTier(t) {
			callerHostBytes = satAddInt64(callerHostBytes, entry.bytes)
			if t == pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM {
				callerHostRAMBytes = satAddInt64(callerHostRAMBytes, entry.bytes)
			}
		}
	}
	deviceBoundBytes := max(totalBoundBytes-callerHostBytes, 0)
	sparseHBMTrigger := int64(float64(hbmBudgetBytes) * defaultMassiveSparseHBMFraction)
	hbmLimit := int64(float64(hbmBudgetBytes) * defaultHostOffloadHBMFraction)
	if deviceBoundBytes <= sparseHBMTrigger && deviceBoundBytes <= hbmLimit {
		return req, nil
	}
	hasCandidate := false
	for _, entry := range info {
		if entry.bytes <= 0 || entry.rows <= 0 || entry.disqualified {
			continue
		}
		if (entry.is2D && entry.bytes >= defaultMassiveSparseMinBytes) ||
			(deviceBoundBytes > hbmLimit && (entry.is2D || entry.isBF16Bank || entry.isFP4Weight)) {
			hasCandidate = true
			break
		}
	}
	if !hasCandidate {
		return req, nil
	}
	rootInputs := req.GetNumInputs() + uint32(len(req.GetBoundInputHandles()))
	rootMeta := func(slot uint32) *pb.SlotMeta { return slotMetaAt(req.GetSlotMeta(), slot) }
	if !scanHostOffloadSubgraph(rootInputs, req.GetOps(), req.GetOutputSlots(), bound, rootMeta, info, 0) {
		return req, nil
	}
	candidates := collectPlacementCandidates(info)
	if len(candidates) == 0 {
		return req, nil
	}
	residentBytes := deviceBoundBytes
	var offloaded []placementCandidate
	for _, c := range candidates {
		if residentBytes <= sparseHBMTrigger {
			break
		}
		if residentBytes > hbmLimit || (c.isMassiveSparse() && residentBytes > sparseHBMTrigger) {
			residentBytes -= c.bytes
			offloaded = append(offloaded, c)
		}
	}
	if len(offloaded) == 0 {
		return req, nil
	}
	assignHostTiers(offloaded, info, hostRAMBudgetBytes, callerHostRAMBytes)

	out := proto.CloneOf(req)
	embedCount, moeCount := rewriteHostOffloadOps(out.GetOps(), bound, info)
	if embedCount == 0 && moeCount == 0 {
		return req, nil
	}
	var tiers []pb.BoundWeightTier
	if len(out.GetBoundInputTiers()) > 0 {
		tiers = slices.Clone(out.GetBoundInputTiers())
	} else {
		tiers = make([]pb.BoundWeightTier, len(out.GetBoundInputHandles()))
	}
	for i, h := range out.GetBoundInputHandles() {
		if tiers[i] != pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED {
			continue
		}
		if entry := info[h]; entry != nil && isHostTier(entry.tier) {
			tiers[i] = entry.tier
		}
	}
	out.BoundInputTiers = tiers

	var summary []*pb.FunctionRewriteRuleInfo
	if embedCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: hostEmbeddingRuleName, AppliedCount: uint32(embedCount)})
	}
	if moeCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: hostMoERuleName, AppliedCount: uint32(moeCount)})
	}
	return out, summary
}

func collectPlacementCandidates(info map[uint64]*hostOffloadInfo) []placementCandidate {
	var candidates []placementCandidate
	for h, entry := range info {
		switch {
		case entry.embedEligible():
			candidates = append(candidates, placementCandidate{
				kind:   candidateEmbedding,
				weight: h,
				bytes:  entry.bytes,
				score:  candidateScore(entry.rows, entry.activeRows),
			})
		case entry.bf16MoEEligible():
			candidates = append(candidates, placementCandidate{
				kind:   candidateBF16MoE,
				weight: h,
				bytes:  entry.bytes,
				score:  candidateScore(entry.rows, entry.activeRows),
			})
		default:
			if sHandle, totalBytes, ok := fp4MoEEligible(info, h); ok {
				candidates = append(candidates, placementCandidate{
					kind:   candidateFP4MoE,
					weight: h,
					scale:  sHandle,
					bytes:  totalBytes,
					score:  candidateScore(entry.rows, entry.activeRows),
				})
			}
		}
	}
	slices.SortFunc(candidates, func(a, b placementCandidate) int {
		return cmp.Or(
			cmp.Compare(b.score, a.score),
			cmp.Compare(b.bytes, a.bytes),
			cmp.Compare(a.weight, b.weight),
			cmp.Compare(a.scale, b.scale),
		)
	})
	return candidates
}

func assignHostTiers(offloaded []placementCandidate, info map[uint64]*hostOffloadInfo, hostRAMBudgetBytes, initialHostRAMUsed int64) {
	var hostRAMLimit, massiveSparseRAMLimit int64
	if hostRAMBudgetBytes > 0 {
		hostRAMLimit = int64(float64(hostRAMBudgetBytes) * defaultHostRAMFraction)
		massiveSparseRAMLimit = int64(float64(hostRAMBudgetBytes) * defaultMassiveSparseHostRAMFraction)
	}
	hostRAMUsed := initialHostRAMUsed
	// Walk offloaded candidates from hottest (lowest score) to coldest so active
	// MoE banks claim host RAM before sparse tables spill to read-only mmap.
	for i := len(offloaded) - 1; i >= 0; i-- {
		c := offloaded[i]
		tier := pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_MMAP
		if hostRAMBudgetBytes <= 0 {
			if !c.isMassiveSparse() {
				tier = pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM
			}
		} else {
			limit := hostRAMLimit
			if c.isMassiveSparse() {
				limit = massiveSparseRAMLimit
			}
			if satAddInt64(hostRAMUsed, c.bytes) <= limit {
				tier = pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM
				hostRAMUsed = satAddInt64(hostRAMUsed, c.bytes)
			}
		}
		info[c.weight].tier = tier
		if c.kind == candidateFP4MoE {
			info[c.scale].tier = tier
		}
	}
}

func candidateScore(rows, activeRows int64) float64 {
	if rows <= 0 {
		return 0
	}
	return float64(rows) / float64(max(activeRows, 1))
}

func collectHostOffloadInfo(req *pb.DefineFunctionRequest, bound map[uint32]uint64) (map[uint64]*hostOffloadInfo, int64) {
	slots := make([]uint32, 0, len(bound))
	for slot := range bound {
		slots = append(slots, slot)
	}
	slices.Sort(slots)

	info := make(map[uint64]*hostOffloadInfo, len(bound))
	for _, slot := range slots {
		handle := bound[slot]
		meta := slotMetaAt(req.GetSlotMeta(), slot)
		nbytes, ok := slotMetaBytes(meta)
		sh := meta.GetShape()
		var rows int64
		if ok && len(sh) > 0 && sh[0] > 0 {
			rows = sh[0]
		}
		is2D := ok && len(sh) == 2 && sh[0] > 0 && sh[1] > 0
		is3D := ok && len(sh) == 3 && sh[0] > 0 && sh[1] > 0 && sh[2] > 0
		isBF16Bank := is3D && meta.GetDtype() == "bfloat16"
		isFP4Weight := is3D && isFP4WeightDtype(meta.GetDtype())
		isFP4Scale := is3D && isFP4ScaleDtype(meta.GetDtype())
		if cur, seen := info[handle]; !seen {
			info[handle] = &hostOffloadInfo{
				bytes: nbytes, rows: rows, is2D: is2D, isBF16Bank: isBF16Bank,
				isFP4Weight: isFP4Weight, isFP4Scale: isFP4Scale,
			}
		} else {
			same := cur.bytes == nbytes && cur.rows == rows
			cur.is2D = cur.is2D && same && is2D
			cur.isBF16Bank = cur.isBF16Bank && same && isBF16Bank
			cur.isFP4Weight = cur.isFP4Weight && same && isFP4Weight
			cur.isFP4Scale = cur.isFP4Scale && same && isFP4Scale
			cur.bytes = max(cur.bytes, nbytes)
		}
	}
	var totalBytes int64
	for _, entry := range info {
		totalBytes = satAddInt64(totalBytes, entry.bytes)
	}
	return info, totalBytes
}

func scanHostOffloadSubgraph(
	numInputs uint32,
	ops []*pb.FunctionOp,
	outputSlots []uint32,
	slotHandle map[uint32]uint64,
	slotMeta func(uint32) *pb.SlotMeta,
	info map[uint64]*hostOffloadInfo,
	depth int,
) bool {
	if depth > maxSubgraphDepth {
		return false
	}
	disqualify := func(slots ...uint32) {
		for _, s := range slots {
			if h, ok := slotHandle[s]; ok {
				info[h].disqualified = true
			}
		}
	}
	disqualify(outputSlots...)
	curSlot := numInputs
	for _, op := range ops {
		outCount, ok := opOutputCount(op)
		if !ok || outCount > int64(math.MaxUint32-curSlot) {
			return false
		}
		if wl := op.GetWhileLoop(); wl != nil {
			if !scanHostOffloadWhileLoop(wl, slotHandle, slotMeta, info, disqualify, depth) {
				return false
			}
		} else if !scanHostOffloadOp(op, curSlot, slotHandle, slotMeta, info, disqualify) {
			return false
		}
		curSlot += uint32(outCount)
	}
	return true
}

func scanHostOffloadWhileLoop(
	wl *pb.WhileLoopOp,
	slotHandle map[uint32]uint64,
	slotMeta func(uint32) *pb.SlotMeta,
	info map[uint64]*hostOffloadInfo,
	disqualify func(...uint32),
	depth int,
) bool {
	disqualify(wl.GetCarriedSlots()...)
	if spec := wl.GetSpeculation(); spec != nil && spec.GetHasPromptSlot() {
		disqualify(spec.GetPromptOuterSlot())
	}
	inner := whileLoopInvariantHandles(wl, slotHandle)
	if wl.GetSpeculation().GetVerifyBody() != nil {
		for _, h := range inner {
			info[h].disqualified = true
		}
	}
	innerMetaMap := make(map[uint32]*pb.SlotMeta, len(wl.GetCarriedSlots())+len(wl.GetInvariantSlots()))
	for i, s := range wl.GetCarriedSlots() {
		if m := slotMeta(s); m != nil {
			innerMetaMap[uint32(i)] = m
		}
	}
	nCarried := uint32(len(wl.GetCarriedSlots()))
	for j, s := range wl.GetInvariantSlots() {
		if m := slotMeta(s); m != nil {
			innerMetaMap[nCarried+uint32(j)] = m
		}
	}
	for _, sub := range []*pb.FunctionSubgraph{wl.GetCond(), wl.GetBody()} {
		if sub == nil {
			continue
		}
		subMeta := func(slot uint32) *pb.SlotMeta {
			if m := slotMetaAt(sub.GetSlotMeta(), slot); m != nil && m.GetDtype() != "" {
				return m
			}
			return innerMetaMap[slot]
		}
		if !scanHostOffloadSubgraph(sub.GetNumInputs(), sub.GetOps(), sub.GetOutputSlots(), inner, subMeta, info, depth+1) {
			return false
		}
	}
	return true
}

func scanHostOffloadOp(
	op *pb.FunctionOp,
	curSlot uint32,
	slotHandle map[uint32]uint64,
	slotMeta func(uint32) *pb.SlotMeta,
	info map[uint64]*hostOffloadInfo,
	disqualify func(...uint32),
) bool {
	inSlots, ok := collectOpValueSlots(op, curSlot)
	if !ok {
		return false
	}
	if wSlot, idxSlot, okE := pureEmbeddingSlots(op); okE {
		disqualifyExcept(inSlots, disqualify, wSlot)
		if h, okH := slotHandle[wSlot]; okH {
			entry := info[h]
			entry.usedEmbed = true
			entry.activeRows = satAddInt64(entry.activeRows, activeSliceRows(idxSlot, entry.rows, slotMeta))
		}
		return true
	}
	if wSlot, idxSlot, okM := pureBF16IndexedMatvecSlots(op); okM {
		disqualifyExcept(inSlots, disqualify, wSlot)
		if h, okH := slotHandle[wSlot]; okH {
			entry := info[h]
			entry.usedBF16MoE = true
			entry.activeRows = satAddInt64(entry.activeRows, activeSliceRows(idxSlot, entry.rows, slotMeta))
		}
		return true
	}
	if wSlot, sSlot, idxSlot, okF := pureFP4IndexedMatvecSlots(op); okF {
		disqualifyExcept(inSlots, disqualify, wSlot, sSlot)
		wh, okW := slotHandle[wSlot]
		sh, okS := slotHandle[sSlot]
		if okW && okS && wh != sh {
			recordFP4Pair(info, wh, sh)
			w := info[wh]
			w.activeRows = satAddInt64(w.activeRows, activeSliceRows(idxSlot, w.rows, slotMeta))
		} else {
			disqualify(wSlot, sSlot)
		}
		return true
	}
	disqualify(inSlots...)
	return true
}

func activeSliceRows(idxSlot uint32, totalRows int64, slotMeta func(uint32) *pb.SlotMeta) int64 {
	if meta := slotMeta(idxSlot); meta != nil && meta.GetDtype() != "" {
		if elems, ok := shapeProduct(meta.GetShape()); ok && elems > 0 {
			if totalRows > 0 {
				return min(elems, totalRows)
			}
			return elems
		}
	}
	return 1
}

func recordFP4Pair(info map[uint64]*hostOffloadInfo, wHandle, sHandle uint64) {
	w, s := info[wHandle], info[sHandle]
	if w.hasPartner && w.fp4Partner != sHandle {
		w.disqualified = true
		info[w.fp4Partner].disqualified = true
		s.disqualified = true
		return
	}
	if s.hasPartner && s.fp4Partner != wHandle {
		s.disqualified = true
		info[s.fp4Partner].disqualified = true
		w.disqualified = true
		return
	}
	w.hasPartner, w.fp4Partner, w.usedFP4W = true, sHandle, true
	s.hasPartner, s.fp4Partner, s.usedFP4S = true, wHandle, true
}

func disqualifyExcept(inSlots []uint32, disqualify func(...uint32), keep ...uint32) {
	for _, s := range inSlots {
		if !slices.Contains(keep, s) {
			disqualify(s)
		}
	}
}

func rewriteHostOffloadOps(ops []*pb.FunctionOp, slotHandle map[uint32]uint64, info map[uint64]*hostOffloadInfo) (int, int) {
	embedCount, moeCount := 0, 0
	for _, op := range ops {
		if wl := op.GetWhileLoop(); wl != nil {
			inner := whileLoopInvariantHandles(wl, slotHandle)
			if cond := wl.GetCond(); cond != nil {
				e, m := rewriteHostOffloadOps(cond.GetOps(), inner, info)
				embedCount, moeCount = embedCount+e, moeCount+m
			}
			if body := wl.GetBody(); body != nil {
				e, m := rewriteHostOffloadOps(body.GetOps(), inner, info)
				embedCount, moeCount = embedCount+e, moeCount+m
			}
			continue
		}
		if wSlot, _, ok := pureEmbeddingSlots(op); ok {
			if h, okH := slotHandle[wSlot]; okH && isHostTier(info[h].tier) {
				op.Op = hostEmbeddingWorkerOp
				embedCount++
			}
			continue
		}
		if wSlot, _, ok := pureBF16IndexedMatvecSlots(op); ok {
			if h, okH := slotHandle[wSlot]; okH && isHostTier(info[h].tier) {
				op.Op = hostBF16IndexedMatvecWorkerOp
				moeCount++
			}
			continue
		}
		if wSlot, sSlot, _, ok := pureFP4IndexedMatvecSlots(op); ok {
			wh, okW := slotHandle[wSlot]
			sh, okS := slotHandle[sSlot]
			if okW && okS && isHostTier(info[wh].tier) && isHostTier(info[sh].tier) {
				op.Op = hostFP4IndexedMatvecWorkerOp
				moeCount++
			}
		}
	}
	return embedCount, moeCount
}

func whileLoopInvariantHandles(wl *pb.WhileLoopOp, slotHandle map[uint32]uint64) map[uint32]uint64 {
	inner := make(map[uint32]uint64)
	nCarried := uint32(len(wl.GetCarriedSlots()))
	for j, inv := range wl.GetInvariantSlots() {
		if h, ok := slotHandle[inv]; ok {
			inner[nCarried+uint32(j)] = h
		}
	}
	return inner
}

func pureEmbeddingSlots(op *pb.FunctionOp) (uint32, uint32, bool) {
	if op.GetOp() != "aten.embedding.default" || op.GetUnpackOutputs() != 0 {
		return 0, 0, false
	}
	args, ok := bindOp(op, "aten.embedding.default", 0, "weight", "indices", "padding_idx", "scale_grad_by_freq", "sparse")
	if !ok {
		return 0, 0, false
	}
	wSlot, okW := argSlot(args[0])
	idxSlot, okI := argSlot(args[1])
	return wSlot, idxSlot, okW && okI && wSlot != idxSlot
}

func pureBF16IndexedMatvecSlots(op *pb.FunctionOp) (uint32, uint32, bool) {
	if op.GetOp() != bf16IndexedMatvecWorkerOp || op.GetUnpackOutputs() != 0 {
		return 0, 0, false
	}
	args, ok := bindOp(op, bf16IndexedMatvecWorkerOp, 0, "x", "weight", "expert_indices")
	if !ok {
		return 0, 0, false
	}
	xSlot, okX := argSlot(args[0])
	wSlot, okW := argSlot(args[1])
	idxSlot, okI := argSlot(args[2])
	return wSlot, idxSlot, okX && okW && okI && wSlot != xSlot && wSlot != idxSlot
}

func pureFP4IndexedMatvecSlots(op *pb.FunctionOp) (uint32, uint32, uint32, bool) {
	if op.GetOp() != fp4IndexedMatvecWorkerOp || op.GetUnpackOutputs() != 0 {
		return 0, 0, 0, false
	}
	args, ok := bindOp(op, fp4IndexedMatvecWorkerOp, 0, "x", "packed_weight", "scale", "expert_indices")
	if !ok {
		return 0, 0, 0, false
	}
	xSlot, okX := argSlot(args[0])
	wSlot, okW := argSlot(args[1])
	sSlot, okS := argSlot(args[2])
	idxSlot, okI := argSlot(args[3])
	valid := okX && okW && okS && okI &&
		wSlot != xSlot && wSlot != idxSlot && sSlot != xSlot && sSlot != idxSlot && wSlot != sSlot
	return wSlot, sSlot, idxSlot, valid
}

func hasHostOffloadOp(g *loopGraph) bool {
	if g == nil {
		return false
	}
	for i := range g.ops {
		name := g.ops[i].op.GetOp()
		if name == hostEmbeddingWorkerOp || name == hostBF16IndexedMatvecWorkerOp || name == hostFP4IndexedMatvecWorkerOp ||
			hasHostOffloadOp(g.ops[i].cond) || hasHostOffloadOp(g.ops[i].body) {
			return true
		}
	}
	return false
}
