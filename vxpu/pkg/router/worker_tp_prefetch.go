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
	"maps"
	"slices"
	"strings"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	tpAllReducePrefetchRuleName   = "tp_all_reduce_prefetch"
	tpAllReducePrefetchMinBytes   = 1 << 20
	tpAllReducePrefetchWindow     = 32
	tpAllReducePrefetchMaxWeights = 2
)

// populateTPAllReducePrefetch attaches up to two downstream bound weight slots
// as prefetch_w0 and prefetch_w1 keyword arguments on CUDA TP all-reduce ops.
// The pass walks top-level ops and nested WhileLoopOp bodies, skipping
// host-offloaded weights, non-bound tensors, small tensors (< 1 MiB), indexed
// tables, and ops past the next TP collective.
func populateTPAllReducePrefetch(req *pb.DefineFunctionRequest) (*pb.DefineFunctionRequest, int) {
	if req == nil || len(req.GetOps()) == 0 || len(req.GetBoundInputHandles()) == 0 || !hasTPAllReducePrefetchTarget(req.GetOps(), 0) {
		return req, 0
	}
	handles, tiers := req.GetBoundInputHandles(), req.GetBoundInputTiers()
	if !callerBoundTiersValid(handles, tiers) {
		return req, 0
	}
	hasTiers := len(tiers) > 0
	rootBound := make(map[uint32]uint32, len(handles))
	for i, h := range handles {
		if h == 0 || (hasTiers && isHostTier(tiers[i])) {
			continue
		}
		slot := req.GetNumInputs() + uint32(i)
		rootBound[slot] = slot
	}
	if len(rootBound) == 0 {
		return req, 0
	}
	out := proto.CloneOf(req)
	numInputs := out.GetNumInputs() + uint32(len(out.GetBoundInputHandles()))
	count := populateTPAllReducePrefetchGraph(out.GetOps(), numInputs, out.GetSlotMeta(), rootBound, 0)
	if count == 0 {
		return req, 0
	}
	return out, count
}

func hasTPAllReducePrefetchTarget(ops []*pb.FunctionOp, depth int) bool {
	if depth > maxSubgraphDepth {
		return false
	}
	for _, op := range ops {
		if canAttachTPPrefetch(op) {
			return true
		}
		if body := op.GetWhileLoop().GetBody(); body != nil && hasTPAllReducePrefetchTarget(body.GetOps(), depth+1) {
			return true
		}
	}
	return false
}

func populateTPAllReducePrefetchGraph(
	ops []*pb.FunctionOp, numInputs uint32, slotMeta []*pb.SlotMeta, inputBound map[uint32]uint32, depth int,
) int {
	if depth > maxSubgraphDepth || len(ops) == 0 || len(inputBound) == 0 {
		return 0
	}
	opStarts, opOuts := make([]uint32, len(ops)), make([]uint32, len(ops))
	opInputs := make([][]uint32, len(ops))
	boundBase, hoistedBound := maps.Clone(inputBound), maps.Clone(inputBound)
	nextSlot := numInputs
	for i, op := range ops {
		opStarts[i] = nextSlot
		nOut, ok := opOutputCount(op)
		if !ok || nOut <= 0 || int64(nextSlot)+nOut > maxBoundAliasSlots {
			return 0
		}
		opOuts[i] = uint32(nOut)
		nextSlot += uint32(nOut)
		if op.GetWhileLoop() != nil {
			continue
		}
		ins, ok := collectOpValueSlots(op, opStarts[i])
		if !ok {
			return 0
		}
		opInputs[i] = ins
		if nOut != 1 {
			continue
		}
		if isFullWeightAliasOp(op.GetOp()) && len(op.GetArgs()) > 0 {
			if src, okS := argSlot(op.GetArgs()[0]); okS {
				if base, okB := boundBase[src]; okB {
					boundBase[opStarts[i]] = base
				}
			}
		} else if isContiguousBoundWeightOp(op) && len(ins) > 0 &&
			!slices.ContainsFunc(ins, func(s uint32) bool { _, ok := boundBase[s]; return !ok }) {
			boundBase[opStarts[i]], hoistedBound[opStarts[i]] = opStarts[i], opStarts[i]
		}
	}

	count := 0
	for i, op := range ops {
		if wl := op.GetWhileLoop(); wl != nil {
			if body := wl.GetBody(); body != nil {
				nCarried := uint32(len(wl.GetCarriedSlots()))
				bodyBound := make(map[uint32]uint32)
				for j, outerSlot := range wl.GetInvariantSlots() {
					if _, ok := hoistedBound[outerSlot]; ok {
						bodySlot := nCarried + uint32(j)
						bodyBound[bodySlot] = bodySlot
					}
				}
				count += populateTPAllReducePrefetchGraph(body.GetOps(), body.GetNumInputs(), body.GetSlotMeta(), bodyBound, depth+1)
			}
			continue
		}
		if !canAttachTPPrefetch(op) {
			continue
		}
		picked := collectTPPrefetchWeights(ops, i, opStarts, opOuts, opInputs, slotMeta, boundBase)
		if len(picked) == 0 {
			continue
		}
		op.Kwargs = append(op.Kwargs, &pb.NamedOpArg{Name: "prefetch_w0", Value: opSlotArg(picked[0])})
		if len(picked) > 1 {
			op.Kwargs = append(op.Kwargs, &pb.NamedOpArg{Name: "prefetch_w1", Value: opSlotArg(picked[1])})
		}
		count++
	}
	return count
}

func collectTPPrefetchWeights(
	ops []*pb.FunctionOp, arIdx int, opStarts, opOuts []uint32, opInputs [][]uint32,
	slotMeta []*pb.SlotMeta, boundBase map[uint32]uint32,
) []uint32 {
	arStart := opStarts[arIdx]
	reachable := make(map[uint32]bool, int(opOuts[arIdx])+8)
	for k := range opOuts[arIdx] {
		reachable[arStart+k] = true
	}
	var picked []uint32
	limit := min(len(ops), arIdx+1+tpAllReducePrefetchWindow)
	for j := arIdx + 1; j < limit && len(picked) < tpAllReducePrefetchMaxWeights; j++ {
		cand := ops[j]
		if cand.GetWhileLoop() != nil || isTPCollectiveOp(cand.GetOp()) {
			break
		}
		if !slices.ContainsFunc(opInputs[j], func(s uint32) bool { return reachable[s] }) {
			continue
		}
		for k := range opOuts[j] {
			reachable[opStarts[j]+k] = true
		}
		if isIndexedOrHostWeightOp(cand.GetOp()) {
			continue
		}
		for _, s := range opInputs[j] {
			base, ok := boundBase[s]
			if !ok || base >= arStart || slices.Contains(picked, base) {
				continue
			}
			meta := slotMetaAt(slotMeta, base)
			nbytes, okB := slotMetaBytes(meta)
			dt := canonicalDtype(strings.ToLower(strings.TrimSpace(meta.GetDtype())))
			if !okB || nbytes < tpAllReducePrefetchMinBytes || dt == "" || dt == "bool" || strings.HasPrefix(dt, "complex") {
				continue
			}
			picked = append(picked, base)
			if len(picked) == tpAllReducePrefetchMaxWeights {
				break
			}
		}
	}
	return picked
}

func canAttachTPPrefetch(op *pb.FunctionOp) bool {
	if op == nil || op.GetWhileLoop() != nil {
		return false
	}
	maxPos := 0
	switch op.GetOp() {
	case TPAllReduceSumOp:
		maxPos = 1
	case tpAllReduceHCPostPreRMSNormWorkerOp:
		maxPos = 8
	default:
		return false
	}
	if len(op.GetArgs()) > maxPos {
		return false
	}
	return !slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool {
		return kw.GetName() == "prefetch_w0" || kw.GetName() == "prefetch_w1"
	})
}

func isTPCollectiveOp(name string) bool {
	return strings.HasPrefix(name, "vxpu.tp_") || strings.HasPrefix(name, "_c10d_functional.")
}

func isFullWeightAliasOp(name string) bool {
	switch name {
	case "aten._reshape_alias.default", "aten._unsafe_view.default", "aten.alias.default",
		"aten.detach.default", "aten.permute.default", "aten.reshape.default",
		"aten.t.default", "aten.transpose.int", "aten.view.default":
		return true
	default:
		return false
	}
}

func isContiguousBoundWeightOp(op *pb.FunctionOp) bool {
	switch op.GetOp() {
	case "aten.cat.default", "aten.clone.default", "aten.contiguous.default", "aten.stack.default":
		return true
	case "aten._to_copy.default", "aten.to.dtype", "aten.to.dtype_layout":
		_, ok := parsePureCast(op)
		return ok
	default:
		return false
	}
}

func isIndexedOrHostWeightOp(name string) bool {
	switch name {
	case "aten.embedding.default", "aten.index.Tensor", "aten.index_select.default",
		"aten._grouped_mm.default",
		hostEmbeddingWorkerOp, hostBF16IndexedMatvecWorkerOp, hostFP4IndexedMatvecWorkerOp,
		bf16IndexedMatvecWorkerOp, fp8BlockIndexedMatvecWorkerOp,
		fp4IndexedMatvecWorkerOp, fp4IndexedMatvecSwiGLUWorkerOp, fp4IndexedMatvecWeightedSumWorkerOp,
		fp4GroupedMMWorkerOp, fp8BlockGroupedMMWorkerOp:
		return true
	default:
		return false
	}
}
