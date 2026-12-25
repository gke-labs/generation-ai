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
	hostEmbeddingRuleName             = "host_embedding_offload"
	hostEmbeddingWorkerOp             = "vxpu.host_embedding.default"
	hostMoERuleName                   = "host_moe_offload"
	hostBF16IndexedMatvecWorkerOp     = "vxpu.host_bf16_indexed_matvec.default"
	defaultHostEmbeddingMinTableBytes = int64(256) << 20
	defaultHostEmbeddingHBMFraction   = 0.50
	defaultHostMoEHBMFraction         = 0.85
)

func init() {
	pureOps[hostEmbeddingWorkerOp] = true
	pureOps[hostBF16IndexedMatvecWorkerOp] = true
}

type hostOffloadInfo struct {
	bytes        int64
	is2D         bool
	isBF16Bank   bool
	usedEmbed    bool
	usedMoE      bool
	disqualified bool
	offloadEmbed bool
	offloadMoE   bool
}

func (h *hostOffloadInfo) embedCandidate() bool {
	return h != nil && h.is2D && h.bytes >= defaultHostEmbeddingMinTableBytes
}

func (h *hostOffloadInfo) embedEligible() bool {
	return h.embedCandidate() && h.usedEmbed && !h.disqualified
}

func (h *hostOffloadInfo) moeCandidate() bool {
	return h != nil && h.isBF16Bank && h.bytes > 0
}

func (h *hostOffloadInfo) moeEligible() bool {
	return h.moeCandidate() && h.usedMoE && !h.disqualified
}

// rewriteHostOffloads offloads eligible read-only bound weight tables to host
// RAM under an accelerator HBM budget. Tier 1 offloads large pure-gather
// embedding tables to vxpu.host_embedding.default. If remaining bound weights
// still exceed the HBM budget, Tier 2 ranks eligible [E, N, K] BF16 routed MoE
// expert banks by byte size and rewrites their vxpu.bf16_indexed_matvec.default
// ops to vxpu.host_bf16_indexed_matvec.default until remaining resident weights
// fit within budget.
func rewriteHostOffloads(req *pb.DefineFunctionRequest, device string, hbmBudgetBytes int64) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	if req == nil || len(req.GetOps()) == 0 || len(req.GetBoundInputHandles()) == 0 || hbmBudgetBytes <= 0 {
		return req, nil
	}
	if dev := kernelplan.NormalizeDeviceType(device); dev != "cuda" && dev != "tpu" {
		return req, nil
	}
	bound := rootBoundInputs(req)
	info, totalBoundBytes := collectHostOffloadInfo(req, bound)
	embedTrigger := int64(float64(hbmBudgetBytes) * defaultHostEmbeddingHBMFraction)
	moeBudget := int64(float64(hbmBudgetBytes) * defaultHostMoEHBMFraction)
	if totalBoundBytes < embedTrigger && totalBoundBytes <= moeBudget {
		return req, nil
	}
	hasCandidate := false
	for _, entry := range info {
		if entry.embedCandidate() || (totalBoundBytes > moeBudget && entry.moeCandidate()) {
			hasCandidate = true
			break
		}
	}
	if !hasCandidate {
		return req, nil
	}
	rootInputs := req.GetNumInputs() + uint32(len(req.GetBoundInputHandles()))
	if !scanHostOffloadSubgraph(rootInputs, req.GetOps(), req.GetOutputSlots(), bound, info, 0) {
		return req, nil
	}
	var offloadedEmbedBytes int64
	hasEmbedOffload := false
	if totalBoundBytes >= embedTrigger {
		for _, entry := range info {
			if entry.embedEligible() {
				entry.offloadEmbed = true
				hasEmbedOffload = true
				offloadedEmbedBytes = satAddInt64(offloadedEmbedBytes, entry.bytes)
			}
		}
	}
	residentBytes := totalBoundBytes - offloadedEmbedBytes
	hasMoEOffload := false
	if residentBytes > moeBudget {
		var moeHandles []uint64
		for h, entry := range info {
			if entry.moeEligible() {
				moeHandles = append(moeHandles, h)
			}
		}
		slices.SortFunc(moeHandles, func(a, b uint64) int {
			return cmp.Or(cmp.Compare(info[b].bytes, info[a].bytes), cmp.Compare(a, b))
		})
		for _, h := range moeHandles {
			if residentBytes <= moeBudget {
				break
			}
			entry := info[h]
			entry.offloadMoE = true
			hasMoEOffload = true
			residentBytes -= entry.bytes
		}
	}
	if !hasEmbedOffload && !hasMoEOffload {
		return req, nil
	}
	out := proto.CloneOf(req)
	embedCount, moeCount := rewriteHostOffloadOps(out.GetOps(), bound, info)
	var summary []*pb.FunctionRewriteRuleInfo
	if embedCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: hostEmbeddingRuleName, AppliedCount: uint32(embedCount)})
	}
	if moeCount > 0 {
		summary = append(summary, &pb.FunctionRewriteRuleInfo{Rule: hostMoERuleName, AppliedCount: uint32(moeCount)})
	}
	return out, summary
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
		is2D := ok && len(sh) == 2 && sh[0] > 0 && sh[1] > 0
		isBF16Bank := ok && meta.GetDtype() == "bfloat16" && len(sh) == 3 && sh[0] > 0 && sh[1] > 0 && sh[2] > 0
		if cur, seen := info[handle]; !seen {
			info[handle] = &hostOffloadInfo{bytes: nbytes, is2D: is2D, isBF16Bank: isBF16Bank}
		} else {
			if cur.bytes != nbytes || !is2D {
				cur.is2D = false
			}
			if cur.bytes != nbytes || !isBF16Bank {
				cur.isBF16Bank = false
			}
			if nbytes > cur.bytes {
				cur.bytes = nbytes
			}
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
			if !scanHostOffloadWhileLoop(wl, slotHandle, info, disqualify, depth) {
				return false
			}
		} else if !scanHostOffloadOp(op, curSlot, slotHandle, info, disqualify) {
			return false
		}
		curSlot += uint32(outCount)
	}
	return true
}

func scanHostOffloadWhileLoop(
	wl *pb.WhileLoopOp,
	slotHandle map[uint32]uint64,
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
	for _, sub := range []*pb.FunctionSubgraph{wl.GetCond(), wl.GetBody()} {
		if sub != nil && !scanHostOffloadSubgraph(sub.GetNumInputs(), sub.GetOps(), sub.GetOutputSlots(), inner, info, depth+1) {
			return false
		}
	}
	return true
}

func scanHostOffloadOp(
	op *pb.FunctionOp,
	curSlot uint32,
	slotHandle map[uint32]uint64,
	info map[uint64]*hostOffloadInfo,
	disqualify func(...uint32),
) bool {
	inSlots, ok := collectOpValueSlots(op, curSlot)
	if !ok {
		return false
	}
	if wSlot, okE := pureEmbeddingWeightSlot(op); okE {
		disqualifyExcept(inSlots, wSlot, disqualify)
		if h, okH := slotHandle[wSlot]; okH {
			info[h].usedEmbed = true
		}
		return true
	}
	if wSlot, okM := pureBF16IndexedMatvecWeightSlot(op); okM {
		disqualifyExcept(inSlots, wSlot, disqualify)
		if h, okH := slotHandle[wSlot]; okH {
			info[h].usedMoE = true
		}
		return true
	}
	disqualify(inSlots...)
	return true
}

func disqualifyExcept(inSlots []uint32, keep uint32, disqualify func(...uint32)) {
	for _, s := range inSlots {
		if s != keep {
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
		if wSlot, ok := pureEmbeddingWeightSlot(op); ok {
			if h, okH := slotHandle[wSlot]; okH && info[h].offloadEmbed {
				op.Op = hostEmbeddingWorkerOp
				embedCount++
			}
			continue
		}
		if wSlot, ok := pureBF16IndexedMatvecWeightSlot(op); ok {
			if h, okH := slotHandle[wSlot]; okH && info[h].offloadMoE {
				op.Op = hostBF16IndexedMatvecWorkerOp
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

func pureEmbeddingWeightSlot(op *pb.FunctionOp) (uint32, bool) {
	if op.GetOp() != "aten.embedding.default" || op.GetUnpackOutputs() != 0 {
		return 0, false
	}
	args, ok := bindOp(op, "aten.embedding.default", 0, "weight", "indices", "padding_idx", "scale_grad_by_freq", "sparse")
	if !ok {
		return 0, false
	}
	wSlot, okW := argSlot(args[0])
	idxSlot, okI := argSlot(args[1])
	return wSlot, okW && okI && wSlot != idxSlot
}

func pureBF16IndexedMatvecWeightSlot(op *pb.FunctionOp) (uint32, bool) {
	if op.GetOp() != bf16IndexedMatvecWorkerOp || op.GetUnpackOutputs() != 0 {
		return 0, false
	}
	args, ok := bindOp(op, bf16IndexedMatvecWorkerOp, 0, "x", "weight", "expert_indices")
	if !ok {
		return 0, false
	}
	xSlot, okX := argSlot(args[0])
	wSlot, okW := argSlot(args[1])
	idxSlot, okI := argSlot(args[2])
	return wSlot, okX && okW && okI && wSlot != xSlot && wSlot != idxSlot
}

func hasHostOffloadOp(g *loopGraph) bool {
	if g == nil {
		return false
	}
	for i := range g.ops {
		name := g.ops[i].op.GetOp()
		if name == hostEmbeddingWorkerOp || name == hostBF16IndexedMatvecWorkerOp ||
			hasHostOffloadOp(g.ops[i].cond) || hasHostOffloadOp(g.ops[i].body) {
			return true
		}
	}
	return false
}
