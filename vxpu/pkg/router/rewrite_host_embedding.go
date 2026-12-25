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
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	hostEmbeddingRuleName             = "host_embedding_offload"
	hostEmbeddingWorkerOp             = "vxpu.host_embedding.default"
	defaultHostEmbeddingMinTableBytes = int64(256) << 20
	defaultHostEmbeddingHBMFraction   = 0.50
)

func init() {
	pureOps[hostEmbeddingWorkerOp] = true
}

type hostEmbeddingInfo struct {
	bytes        int64
	is2D         bool
	usedEmbed    bool
	disqualified bool
}

func (h *hostEmbeddingInfo) eligible() bool {
	return h != nil && h.is2D && h.bytes >= defaultHostEmbeddingMinTableBytes && h.usedEmbed && !h.disqualified
}

// rewriteHostEmbeddings rewrites aten.embedding.default on large read-only
// bound weight tables to vxpu.host_embedding.default when accelerator HBM is
// constrained and the table has no non-embedding uses.
func rewriteHostEmbeddings(req *pb.DefineFunctionRequest, device string, hbmBudgetBytes int64) (*pb.DefineFunctionRequest, int) {
	if req == nil || len(req.GetOps()) == 0 || len(req.GetBoundInputHandles()) == 0 || hbmBudgetBytes <= 0 {
		return req, 0
	}
	if dev := kernelplan.NormalizeDeviceType(device); dev != "cuda" && dev != "tpu" {
		return req, 0
	}
	bound := rootBoundInputs(req)
	info, totalBoundBytes := collectHostEmbeddingInfo(req, bound)
	if totalBoundBytes < int64(float64(hbmBudgetBytes)*defaultHostEmbeddingHBMFraction) {
		return req, 0
	}
	hasCandidate := false
	for _, entry := range info {
		if entry.is2D && entry.bytes >= defaultHostEmbeddingMinTableBytes {
			hasCandidate = true
			break
		}
	}
	if !hasCandidate {
		return req, 0
	}
	rootInputs := req.GetNumInputs() + uint32(len(req.GetBoundInputHandles()))
	if !scanHostEmbeddingSubgraph(rootInputs, req.GetOps(), req.GetOutputSlots(), bound, info, 0) {
		return req, 0
	}
	hasEligible := false
	for _, entry := range info {
		if entry.eligible() {
			hasEligible = true
			break
		}
	}
	if !hasEligible {
		return req, 0
	}
	out := proto.CloneOf(req)
	return out, rewriteHostEmbeddingOps(out.GetOps(), bound, info)
}

func collectHostEmbeddingInfo(req *pb.DefineFunctionRequest, bound map[uint32]uint64) (map[uint64]*hostEmbeddingInfo, int64) {
	slots := make([]uint32, 0, len(bound))
	for slot := range bound {
		slots = append(slots, slot)
	}
	slices.Sort(slots)

	info := make(map[uint64]*hostEmbeddingInfo, len(bound))
	for _, slot := range slots {
		handle := bound[slot]
		meta := slotMetaAt(req.GetSlotMeta(), slot)
		nbytes, ok := slotMetaBytes(meta)
		is2D := ok && len(meta.GetShape()) == 2 && meta.GetShape()[0] > 0 && meta.GetShape()[1] > 0
		if cur, seen := info[handle]; !seen {
			info[handle] = &hostEmbeddingInfo{bytes: nbytes, is2D: is2D}
		} else {
			if cur.bytes != nbytes || !is2D {
				cur.is2D = false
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

func scanHostEmbeddingSubgraph(
	numInputs uint32,
	ops []*pb.FunctionOp,
	outputSlots []uint32,
	slotHandle map[uint32]uint64,
	info map[uint64]*hostEmbeddingInfo,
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
			if !scanHostEmbeddingWhileLoop(wl, slotHandle, info, disqualify, depth) {
				return false
			}
		} else if !scanHostEmbeddingOp(op, curSlot, slotHandle, info, disqualify) {
			return false
		}
		curSlot += uint32(outCount)
	}
	return true
}

func scanHostEmbeddingWhileLoop(
	wl *pb.WhileLoopOp,
	slotHandle map[uint32]uint64,
	info map[uint64]*hostEmbeddingInfo,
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
		if sub != nil && !scanHostEmbeddingSubgraph(sub.GetNumInputs(), sub.GetOps(), sub.GetOutputSlots(), inner, info, depth+1) {
			return false
		}
	}
	return true
}

func scanHostEmbeddingOp(
	op *pb.FunctionOp,
	curSlot uint32,
	slotHandle map[uint32]uint64,
	info map[uint64]*hostEmbeddingInfo,
	disqualify func(...uint32),
) bool {
	inSlots, ok := collectOpValueSlots(op, curSlot)
	if !ok {
		return false
	}
	wSlot, ok := pureEmbeddingWeightSlot(op)
	if !ok {
		disqualify(inSlots...)
		return true
	}
	for _, s := range inSlots {
		if s != wSlot {
			disqualify(s)
		}
	}
	if h, ok := slotHandle[wSlot]; ok {
		info[h].usedEmbed = true
	}
	return true
}

func rewriteHostEmbeddingOps(ops []*pb.FunctionOp, slotHandle map[uint32]uint64, info map[uint64]*hostEmbeddingInfo) int {
	count := 0
	for _, op := range ops {
		if wl := op.GetWhileLoop(); wl != nil {
			inner := whileLoopInvariantHandles(wl, slotHandle)
			if cond := wl.GetCond(); cond != nil {
				count += rewriteHostEmbeddingOps(cond.GetOps(), inner, info)
			}
			if body := wl.GetBody(); body != nil {
				count += rewriteHostEmbeddingOps(body.GetOps(), inner, info)
			}
			continue
		}
		if wSlot, ok := pureEmbeddingWeightSlot(op); ok {
			if h, ok := slotHandle[wSlot]; ok && info[h].eligible() {
				op.Op = hostEmbeddingWorkerOp
				count++
			}
		}
	}
	return count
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

func hasHostEmbeddingOp(g *loopGraph) bool {
	if g == nil {
		return false
	}
	for i := range g.ops {
		if g.ops[i].op.GetOp() == hostEmbeddingWorkerOp || hasHostEmbeddingOp(g.ops[i].cond) || hasHostEmbeddingOp(g.ops[i].body) {
			return true
		}
	}
	return false
}
