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
	"math"
	"slices"
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

// RooflineBottleneck classifies the dominant hardware limiter for a function.
type RooflineBottleneck string

const (
	// RooflineBottleneckMemory indicates HBM bandwidth limits execution time.
	RooflineBottleneckMemory RooflineBottleneck = "memory_bound"
	// RooflineBottleneckCompute indicates matrix compute throughput limits execution time.
	RooflineBottleneckCompute RooflineBottleneck = "compute_bound"
)

// RooflineHardware describes accelerator bandwidth and peak matrix compute rates.
type RooflineHardware struct {
	// HBMGBps is the accelerator memory bandwidth in GB/s (1e9 bytes/s).
	HBMGBps float64
	// BF16TFLOPS is the peak BF16/FP16 matrix compute rate in TFLOP/s (1e12 FLOP/s).
	BF16TFLOPS float64
	// FP8TFLOPS is the peak FP8 matrix compute rate in TFLOP/s (1e12 FLOP/s).
	FP8TFLOPS float64
}

// WhileLoopRoofline records the analytical roofline for one WhileLoopOp body.
type WhileLoopRoofline struct {
	// FixedIterations is the static body iteration count, or 0 when dynamic.
	FixedIterations uint32
	// Body is the analytical roofline for a single execution of the loop body.
	Body FunctionRoofline
}

// FunctionRoofline holds the analytical roofline summary for a DefineFunctionRequest or loop body.
type FunctionRoofline struct {
	// WeightBytes is the total unique bound-input weight bytes read.
	WeightBytes int64
	// KVBytes is the total non-bound KV cache bytes read by attention ops.
	KVBytes int64
	// HBMBytes is the total modeled HBM byte traffic (WeightBytes + KVBytes).
	HBMBytes int64
	// FLOPs is the total matrix and attention floating-point operations.
	FLOPs float64
	// FP8FLOPs is the subset of FLOPs executed on FP8-precision matrix ops.
	FP8FLOPs float64
	// MemoryTimeMs is the HBM bandwidth latency lower bound in milliseconds.
	MemoryTimeMs float64
	// ComputeTimeMs is the peak matrix compute latency lower bound in milliseconds.
	ComputeTimeMs float64
	// PredictedMinMs is the roofline latency lower bound max(MemoryTimeMs, ComputeTimeMs).
	PredictedMinMs float64
	// ArithmeticIntensity is FLOPs divided by HBMBytes, or 0 when HBMBytes is 0.
	ArithmeticIntensity float64
	// Bottleneck classifies whether PredictedMinMs is memory_bound or compute_bound.
	Bottleneck RooflineBottleneck
	// HasDynamicLoop reports whether any WhileLoopOp lacked FixedIterations and counted one step.
	HasDynamicLoop bool
	// WhileLoops holds per-step roofline summaries for WhileLoopOp nodes in op order.
	WhileLoops []WhileLoopRoofline
}

type boundWeight struct {
	// id uniquely identifies a bound weight handle or derived folded weight.
	id uint64
	// bytes is the full tensor byte size of the root bound weight.
	bytes int64
	// viewBytes is the byte size of a narrower sub-view slot, or 0 for a full view.
	viewBytes int64
	// accounted reports whether this derived weight's sources were already counted in this subgraph.
	accounted bool
}

var (
	dtypeElemByteSizes = map[string]int64{
		"bool": 1, "int8": 1, "uint8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1,
		"float8_e4m3fnuz": 1, "float8_e5m2fnuz": 1, "float8_e8m0fnu": 1,
		"float16": 2, "f16": 2, "bfloat16": 2, "bf16": 2, "int16": 2, "short": 2, "uint16": 2,
		"float32": 4, "f32": 4, "int32": 4, "int": 4, "uint32": 4,
		"float64": 8, "double": 8, "f64": 8, "int64": 8, "long": 8, "uint64": 8, "complex64": 8, "complex128": 16,
	}
	gemmOpSchemas = map[string][]string{
		"aten.mm.default": {"self", "mat2"}, "aten.bmm.default": {"self", "mat2"},
		"aten.addmm.default": {"self", "mat1", "mat2", "beta", "alpha"}, "aten.linear.default": {"input", "weight", "bias"},
		"aten.matmul.default": {"self", "other"}, "aten._grouped_mm.default": {"self", "mat2", "offs", "bias", "out_dtype"},
	}
)

// RooflineHardwareFromMachine builds a RooflineHardware profile from a catalog machine.
func RooflineHardwareFromMachine(m *machines.Machine) RooflineHardware {
	if m == nil {
		return RooflineHardware{}
	}
	if m.GPU == nil {
		return RooflineHardware{HBMGBps: m.CPU.MemoryBandwidthBytesPerSec / 1e9}
	}
	hbm, _ := m.GPUMeasuredReadRateGBs()
	hw := RooflineHardware{HBMGBps: hbm}
	if pc := m.GPU.PeakComputeFLOPS; pc != nil {
		hw.BF16TFLOPS, hw.FP8TFLOPS = pc.BF16/1e12, pc.FP8/1e12
	}
	return hw
}

// EstimateFunctionRoofline computes an analytical roofline lower bound over req using its
// SlotMeta shapes and BoundInputHandles, recursing into WhileLoopOp.Body.
func EstimateFunctionRoofline(req *pb.DefineFunctionRequest, hw RooflineHardware) FunctionRoofline {
	totalInputs := int64(req.GetNumInputs()) + int64(len(req.GetBoundInputHandles()))
	if req == nil || totalInputs > math.MaxUint32 {
		return FunctionRoofline{}
	}
	bound := make(map[uint32]boundWeight)
	for slot, handle := range rootBoundInputs(req) {
		b, _ := slotMetaBytes(slotMetaAt(req.GetSlotMeta(), slot))
		bound[slot] = boundWeight{id: handle, bytes: b}
	}
	budget, nextSynth := int64(maxBoundAliasSlots), uint64(1)<<63
	return walkSubgraphRoofline(uint32(totalInputs), req.GetOps(), req.GetSlotMeta(), bound, hw, 0, &budget, &nextSynth)
}

func walkSubgraphRoofline(
	numInputs uint32, ops []*pb.FunctionOp, slotMeta []*pb.SlotMeta,
	initialBound map[uint32]boundWeight, hw RooflineHardware, depth int, budget *int64, nextSynth *uint64,
) FunctionRoofline {
	limit := int64(math.MaxUint32)
	if len(slotMeta) > 0 {
		limit = min(limit, int64(len(slotMeta)))
	}
	if depth > maxSubgraphDepth || int64(numInputs) > limit {
		return FunctionRoofline{}
	}
	bound, touched, seenView, curSlot := maps.Clone(initialBound), make(map[uint64]int64), make(map[uint32]bool), numInputs
	var out FunctionRoofline
	for _, op := range ops {
		outCount, ok := opOutputCount(op)
		if !ok || outCount > limit-int64(curSlot) || outCount > *budget {
			return FunctionRoofline{}
		}
		*budget -= outCount
		inSlots, ok := collectOpValueSlots(op, curSlot)
		if !ok {
			return FunctionRoofline{}
		}
		switch {
		case op.GetWhileLoop() != nil:
			walkWhileLoopRoofline(op.GetWhileLoop(), bound, hw, depth, budget, nextSynth, &out)
		case isRooflineViewOp(op):
			propagateBoundView(op, curSlot, uint32(outCount), slotMeta, bound)
		default:
			recordBoundReads(op, inSlots, slotMeta, bound, touched, seenView)
			if len(inSlots) > 0 && isFoldableWeightOp(op) && !slices.ContainsFunc(inSlots, func(s uint32) bool { _, ok := bound[s]; return !ok }) {
				for off := range uint32(outCount) {
					b, _ := slotMetaBytes(slotMetaAt(slotMeta, curSlot+off))
					*nextSynth++
					bound[curSlot+off] = boundWeight{id: *nextSynth, bytes: b, accounted: true}
				}
			}
			flops, isFP8, kvBytes := opRooflineCost(op, curSlot, slotMeta, bound)
			out.FLOPs += flops
			if isFP8 {
				out.FP8FLOPs += flops
			}
			out.KVBytes = satAddInt64(out.KVBytes, kvBytes)
		}
		curSlot += uint32(outCount)
	}
	for _, b := range touched {
		out.WeightBytes = satAddInt64(out.WeightBytes, b)
	}
	out.HBMBytes = satAddInt64(out.WeightBytes, out.KVBytes)
	return finalizeRoofline(out, hw)
}

func propagateBoundView(op *pb.FunctionOp, curSlot, outCount uint32, slotMeta []*pb.SlotMeta, bound map[uint32]boundWeight) {
	src, ok := selfSlotArg(op)
	bw, isBound := bound[src]
	if !ok || !isBound {
		return
	}
	prev := bw.bytes
	if bw.viewBytes > 0 {
		prev = bw.viewBytes
	}
	for off := range outCount {
		derived := bw
		if b, _ := slotMetaBytes(slotMetaAt(slotMeta, curSlot+off)); b > 0 && b < prev {
			derived.viewBytes = b
		}
		bound[curSlot+off] = derived
	}
}

func walkWhileLoopRoofline(
	wl *pb.WhileLoopOp, bound map[uint32]boundWeight, hw RooflineHardware, depth int, budget *int64, nextSynth *uint64, out *FunctionRoofline,
) {
	body := wl.GetBody()
	if body == nil {
		return
	}
	bodyBound := make(map[uint32]boundWeight)
	for j, invSlot := range wl.GetInvariantSlots() {
		if bw, ok := bound[invSlot]; ok {
			bodySlot := uint32(len(wl.GetCarriedSlots()) + j)
			b, _ := slotMetaBytes(slotMetaAt(body.GetSlotMeta(), bodySlot))
			if b == 0 {
				b = bw.viewBytes
				if b == 0 {
					b = bw.bytes
				}
			}
			// Clear accounted so loop-invariant weights count once per body iteration.
			bodyBound[bodySlot] = boundWeight{id: bw.id, bytes: b}
		}
	}
	bodyEst := walkSubgraphRoofline(body.GetNumInputs(), body.GetOps(), body.GetSlotMeta(), bodyBound, hw, depth+1, budget, nextSynth)
	out.WhileLoops = append(out.WhileLoops, WhileLoopRoofline{FixedIterations: wl.GetFixedIterations(), Body: bodyEst})
	iters := max(int64(wl.GetFixedIterations()), 1)
	out.HasDynamicLoop = out.HasDynamicLoop || wl.GetFixedIterations() == 0 || bodyEst.HasDynamicLoop
	out.WeightBytes = satAddInt64(out.WeightBytes, satMulInt64(iters, bodyEst.WeightBytes))
	out.KVBytes = satAddInt64(out.KVBytes, satMulInt64(iters, bodyEst.KVBytes))
	out.FLOPs += float64(iters) * bodyEst.FLOPs
	out.FP8FLOPs += float64(iters) * bodyEst.FP8FLOPs
}

func finalizeRoofline(r FunctionRoofline, hw RooflineHardware) FunctionRoofline {
	if hw.HBMGBps > 0 && r.HBMBytes > 0 {
		r.MemoryTimeMs = float64(r.HBMBytes) / (hw.HBMGBps * 1e6)
	}
	if bf16 := r.FLOPs - r.FP8FLOPs; hw.BF16TFLOPS > 0 && bf16 > 0 {
		r.ComputeTimeMs += bf16 / (hw.BF16TFLOPS * 1e9)
	}
	fp8Rate := hw.FP8TFLOPS
	if fp8Rate <= 0 {
		fp8Rate = hw.BF16TFLOPS
	}
	if fp8Rate > 0 && r.FP8FLOPs > 0 {
		r.ComputeTimeMs += r.FP8FLOPs / (fp8Rate * 1e9)
	}
	r.PredictedMinMs = max(r.MemoryTimeMs, r.ComputeTimeMs)
	if r.HBMBytes > 0 {
		r.ArithmeticIntensity = r.FLOPs / float64(r.HBMBytes)
	}
	if r.ComputeTimeMs > r.MemoryTimeMs {
		r.Bottleneck = RooflineBottleneckCompute
	} else if r.MemoryTimeMs > 0 {
		r.Bottleneck = RooflineBottleneckMemory
	}
	return r
}

func recordBoundReads(op *pb.FunctionOp, inSlots []uint32, slotMeta []*pb.SlotMeta, bound map[uint32]boundWeight, touched map[uint64]int64, seenView map[uint32]bool) {
	partial := indexedBoundSlices(op, slotMeta, bound)
	for _, s := range inSlots {
		bw, ok := bound[s]
		if !ok || bw.accounted {
			continue
		}
		switch {
		case partial[s] > 0:
			touched[bw.id] = min(bw.bytes, satAddInt64(touched[bw.id], partial[s]))
		case bw.viewBytes > 0:
			if !seenView[s] {
				seenView[s] = true
				touched[bw.id] = min(bw.bytes, satAddInt64(touched[bw.id], bw.viewBytes))
			}
		default:
			touched[bw.id] = bw.bytes
		}
	}
}

func indexedBoundSlices(op *pb.FunctionOp, slotMeta []*pb.SlotMeta, bound map[uint32]boundWeight) map[uint32]int64 {
	var wArgs []*pb.OpArg
	var idxArg *pb.OpArg
	switch name := op.GetOp(); name {
	case fp8BlockIndexedMatvecWorkerOp:
		if args := op.GetArgs(); len(args) >= 4 {
			wArgs, idxArg = args[1:3], args[3]
		}
	case fp4IndexedMatvecWorkerOp, hostFP4IndexedMatvecWorkerOp:
		if a, ok := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices"); ok {
			wArgs, idxArg = a[1:3], a[3]
		}
	case fp4IndexedMatvecSwiGLUWorkerOp:
		if a, ok := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices", "swiglu_limit"); ok {
			wArgs, idxArg = a[1:3], a[3]
		}
	case fp4IndexedMatvecWeightedSumWorkerOp:
		if a, ok := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices", "expert_weights", "residual"); ok {
			wArgs, idxArg = a[1:3], a[3]
		}
	case bf16IndexedMatvecWorkerOp, hostBF16IndexedMatvecWorkerOp:
		if a, ok := bindOp(op, name, 0, "x", "weight", "expert_indices"); ok {
			wArgs, idxArg = a[1:2], a[2]
		}
	case "aten.embedding.default", hostEmbeddingWorkerOp:
		if a, ok := bindOp(op, name, 0, "weight", "indices", "padding_idx", "scale_grad_by_freq", "sparse"); ok {
			wArgs, idxArg = a[:1], a[1]
		}
	case "aten.index_select.default":
		if a, ok := bindOp(op, name, 0, "self", "dim", "index"); ok {
			if dim, okD := argInt(a[1]); okD && dim == 0 {
				wArgs, idxArg = a[:1], a[2]
			}
		}
	}
	idxSlot, okI := argSlot(idxArg)
	idxMeta := slotMetaAt(slotMeta, idxSlot)
	idxElems, okP := shapeProduct(idxMeta.GetShape())
	if !okI || idxMeta == nil || idxMeta.GetDtype() == "" || !okP || idxElems <= 0 {
		return nil
	}
	partial := make(map[uint32]int64, len(wArgs))
	for _, wa := range wArgs {
		ws, okW := argSlot(wa)
		bw, okB := bound[ws]
		if sh := slotMetaAt(slotMeta, ws).GetShape(); okW && okB && bw.bytes > 0 && len(sh) > 0 && sh[0] > 0 {
			partial[ws] = satMulInt64(bw.bytes/sh[0], min(idxElems, sh[0]))
		}
	}
	return partial
}

func opRooflineCost(op *pb.FunctionOp, outSlot uint32, slotMeta []*pb.SlotMeta, bound map[uint32]boundWeight) (float64, bool, int64) {
	name := op.GetOp()
	switch name {
	case gqaAttentionWorkerOp:
		if a, ok := bindOp(op, name, 0, "query", "key", "value", "cache_position", "scale"); ok {
			return attentionCost(a[0], a[1], a[2], slotMeta, bound)
		}
		return 0, false, 0
	case "aten.scaled_dot_product_attention.default":
		if a, ok := bindOp(op, name, 0, sdpaArgNames...); ok {
			return attentionCost(a[0], a[1], a[2], slotMeta, bound)
		}
		return 0, false, 0
	}
	var aArg, bArg *pb.OpArg
	forceFP8 := false
	if params, ok := gemmOpSchemas[name]; ok {
		a, okB := bindOp(op, name, 0, params...)
		if !okB {
			return 0, false, 0
		}
		aArg, bArg = a[0], a[1]
		if name == "aten.addmm.default" {
			aArg, bArg = a[1], a[2]
		}
	} else if (name == fp8BlockLinearWorkerOp || name == fp8BlockLinearSwiGLUWorkerOp || name == fp8BlockIndexedMatvecWorkerOp || name == fp8BlockGroupedMMWorkerOp) && len(op.GetArgs()) >= 2 {
		aArg, bArg, forceFP8 = op.GetArgs()[0], op.GetArgs()[1], true
	} else if name == fp4GroupedMMWorkerOp && len(op.GetArgs()) >= 2 {
		aArg, bArg = op.GetArgs()[0], op.GetArgs()[1]
	} else if name == bf16IndexedMatvecWorkerOp || name == hostBF16IndexedMatvecWorkerOp {
		a, okB := bindOp(op, name, 0, "x", "weight", "expert_indices")
		if !okB {
			return 0, false, 0
		}
		aArg, bArg = a[0], a[1]
	} else if name == fp4IndexedMatvecWorkerOp || name == hostFP4IndexedMatvecWorkerOp {
		a, okB := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices")
		if !okB {
			return 0, false, 0
		}
		aArg, bArg = a[0], a[1]
	} else if name == fp4IndexedMatvecSwiGLUWorkerOp {
		a, okB := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices", "swiglu_limit")
		if !okB {
			return 0, false, 0
		}
		aArg, bArg = a[0], a[1]
	} else if name == fp4IndexedMatvecWeightedSumWorkerOp {
		a, okB := bindOp(op, name, 0, "x", "packed_weight", "scale", "expert_indices", "expert_weights", "residual")
		if !okB {
			return 0, false, 0
		}
		aArg, bArg = a[0], a[1]
	} else {
		return 0, false, 0
	}
	as, okA := argSlot(aArg)
	bs, okB := argSlot(bArg)
	am, bm := slotMetaAt(slotMeta, as), slotMetaAt(slotMeta, bs)
	if !okA || !okB || am == nil || bm == nil || am.GetDtype() == "" || bm.GetDtype() == "" {
		return 0, false, 0
	}
	return gemmFLOPs(name, am.GetShape(), bm.GetShape(), slotMetaAt(slotMeta, outSlot).GetShape()),
		forceFP8 || isFP8Dtype(am.GetDtype()) || isFP8Dtype(bm.GetDtype()), 0
}

func gemmFLOPs(opName string, a, b, out []int64) float64 {
	switch {
	case (opName == "aten.mm.default" || opName == "aten.addmm.default") && len(a) == 2 && len(b) == 2:
		return mulFLOPs(a[0], b[1], a[1])
	case (opName == "aten.linear.default" || opName == fp8BlockLinearWorkerOp || opName == fp8BlockLinearSwiGLUWorkerOp) && len(a) >= 1 && (len(b) == 1 || len(b) == 2):
		if m, ok := shapeProduct(a[:len(a)-1]); ok {
			n := int64(1)
			if len(b) == 2 {
				n = b[0]
			}
			return mulFLOPs(m, n, a[len(a)-1])
		}
	case opName == "aten.bmm.default" && len(a) == 3 && len(b) == 3:
		return mulFLOPs(a[0], a[1], b[2], a[2])
	case opName == "aten._grouped_mm.default" && len(a) == 2 && len(b) == 3:
		return mulFLOPs(a[0], b[2], a[1])
	case opName == fp8BlockIndexedMatvecWorkerOp && len(a) == 2 && len(b) == 3:
		return mulFLOPs(a[0], b[1], b[2])
	case (opName == bf16IndexedMatvecWorkerOp || opName == hostBF16IndexedMatvecWorkerOp) && len(b) == 3 && len(out) == 3:
		return mulFLOPs(out[0], out[1], out[2], b[2])
	case (opName == fp4IndexedMatvecWorkerOp || opName == hostFP4IndexedMatvecWorkerOp) && len(b) == 3 && len(out) == 3:
		return mulFLOPs(out[0], out[1], out[2], b[2]*2)
	case opName == fp4IndexedMatvecSwiGLUWorkerOp && len(b) == 3 && len(out) == 3:
		return mulFLOPs(out[0], out[1], b[1], b[2]*2)
	case opName == fp4IndexedMatvecWeightedSumWorkerOp && len(a) >= 2 && len(a) <= 4 && len(b) == 3 && len(out) == 2:
		return mulFLOPs(out[0], a[len(a)-2], b[1], b[2]*2)
	case (opName == fp8BlockGroupedMMWorkerOp || opName == fp4GroupedMMWorkerOp) && len(a) == 2 && len(out) == 2:
		return mulFLOPs(a[0], out[1], a[1])
	case opName == "aten.matmul.default":
		switch {
		case len(a) == 1 && len(b) == 1:
			return mulFLOPs(a[0])
		case len(a) == 2 && len(b) == 2:
			return mulFLOPs(a[0], b[1], a[1])
		case len(a) >= 2 && len(b) >= 2 && len(out) >= 2:
			if batch, ok := shapeProduct(out[:len(out)-2]); ok {
				return mulFLOPs(batch, a[len(a)-2], b[len(b)-1], a[len(a)-1])
			}
		case len(a) >= 2 && len(b) == 1:
			if m, ok := shapeProduct(a[:len(a)-1]); ok {
				return mulFLOPs(m, a[len(a)-1])
			}
		case len(a) == 1 && len(b) >= 2:
			if batch, ok := shapeProduct(b[:len(b)-2]); ok {
				return mulFLOPs(batch, b[len(b)-1], a[0])
			}
		}
	}
	return 0
}

func attentionCost(qArg, kArg, vArg *pb.OpArg, slotMeta []*pb.SlotMeta, bound map[uint32]boundWeight) (flops float64, isFP8 bool, kvBytes int64) {
	qSlot, okQ := argSlot(qArg)
	kSlot, okK := argSlot(kArg)
	vSlot, okV := argSlot(vArg)
	qm, km, vm := slotMetaAt(slotMeta, qSlot), slotMetaAt(slotMeta, kSlot), slotMetaAt(slotMeta, vSlot)
	qs, ks, vs := qm.GetShape(), km.GetShape(), vm.GetShape()
	if !okQ || !okK || !okV || len(qs) < 3 || len(ks) < 3 || len(vs) < 3 {
		return 0, false, 0
	}
	if batch, okB := shapeProduct(qs[:len(qs)-3]); okB && qs[len(qs)-1] >= 0 && vs[len(vs)-1] >= 0 {
		flops = mulFLOPs(batch, qs[len(qs)-3], qs[len(qs)-2], ks[len(ks)-2], qs[len(qs)-1]+vs[len(vs)-1])
	}
	for _, kv := range [2]uint32{kSlot, vSlot} {
		if _, isBound := bound[kv]; !isBound {
			if b, ok := slotMetaBytes(slotMetaAt(slotMeta, kv)); ok {
				kvBytes = satAddInt64(kvBytes, b)
			}
		}
	}
	return flops, isFP8Dtype(qm.GetDtype()) || isFP8Dtype(km.GetDtype()), kvBytes
}

func isRooflineViewOp(op *pb.FunctionOp) bool {
	switch op.GetOp() {
	case "aten._reshape_alias.default", "aten.expand.default":
		return true
	case "aten.cat.default", "aten.stack.default", "aten.clone.default", "aten.contiguous.default",
		"aten._to_copy.default", "aten.to.dtype", "aten.to.dtype_layout":
		return false
	}
	return isFoldableWeightOp(op)
}

func mulFLOPs(dims ...int64) float64 {
	p := 2.0
	for _, d := range dims {
		if d < 0 {
			return 0
		}
		p *= float64(d)
	}
	return p
}

func satAddInt64(a, b int64) int64 {
	if a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}

func satMulInt64(a, b int64) int64 {
	if a <= 0 || b <= 0 {
		return 0
	}
	if a > math.MaxInt64/b {
		return math.MaxInt64
	}
	return a * b
}

func slotMetaAt(meta []*pb.SlotMeta, slot uint32) *pb.SlotMeta {
	if int(slot) < len(meta) {
		return meta[slot]
	}
	return nil
}

func isFP8Dtype(dtype string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(dtype)), "float8_")
}

func shapeProduct(shape []int64) (int64, bool) {
	prod := int64(1)
	for _, d := range shape {
		if d < 0 || (d > 0 && prod > math.MaxInt64/d) {
			return 0, false
		}
		prod *= d
	}
	return prod, true
}

func slotMetaBytes(m *pb.SlotMeta) (int64, bool) {
	if m == nil || m.GetDtype() == "" {
		return 0, false
	}
	elem, ok := dtypeElemByteSizes[canonicalDtype(strings.ToLower(strings.TrimSpace(m.GetDtype())))]
	elems, okS := shapeProduct(m.GetShape())
	if !ok || !okS || (elems > 0 && elems > math.MaxInt64/elem) {
		return 0, false
	}
	return elems * elem, true
}
