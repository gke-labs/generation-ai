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
	"context"
	"math"
	"slices"
	"strings"
	"sync"

	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
	maxFusionArgDepth        = 32
)

var (
	defaultKernelCatalog  = sync.OnceValues(kernelplan.DefaultKernelCatalog)
	fusedAddRMSNormDtypes = map[string]bool{"bfloat16": true, "float16": true, "float32": true}
	rmsNormKwIndex        = map[string]int{"input": 0, "normalized_shape": 1, "weight": 2, "eps": 3}

	// pureInterveningOps allowlists pure, deterministic, non-mutating ops across
	// which RMSNorm may reorder to fuse with its producer add. Any unlisted op
	// (or any op carrying an "out" kwarg) acts as a mutation barrier.
	pureInterveningOps = map[string]bool{
		"aten._to_copy.default": true, "aten.add.Scalar": true, "aten.add.Tensor": true,
		"aten.addmm.default": true, "aten.alias.default": true, "aten.bmm.default": true,
		"aten.cat.default": true, "aten.clone.default": true, "aten.contiguous.default": true,
		"aten.detach.default": true, "aten.div.Scalar": true, "aten.div.Tensor": true,
		"aten.embedding.default": true, "aten.expand.default": true, "aten.gelu.default": true,
		"aten.layer_norm.default": true, "aten.linear.default": true, "aten.mean.dim": true,
		"aten.mm.default": true, "aten.mul.Scalar": true, "aten.mul.Tensor": true,
		"aten.neg.default": true, "aten.permute.default": true, "aten.pow.Tensor_Scalar": true,
		"aten.relu.default": true, "aten.reshape.default": true, "aten.rms_norm.default": true,
		"aten.rsqrt.default": true, "aten.silu.default": true, "aten.slice.Tensor": true,
		"aten.sqrt.default": true, "aten.squeeze.dim": true, "aten.squeeze.dims": true,
		"aten.sub.Tensor": true, "aten.to.dtype": true, "aten.transpose.int": true,
		"aten.unsqueeze.default": true, "aten.view.default": true,
		"vxpu.fused_add_rmsnorm.default": true, "vxpu.fused_qk_norm_rope.default": true,
		"vxpu.gqa_attention.default": true,
	}
)

type pendingAdd struct {
	// idx is the original op index of the candidate aten.add.Tensor op.
	idx int
	// xSlot is the original value slot of the first add operand.
	xSlot uint32
	// resSlot is the original value slot of the residual add operand.
	resSlot uint32
	// shape is the validated tensor shape of x, residual, and the add output.
	shape []int64
	// dtype is the validated floating-point dtype of x, residual, and the add output.
	dtype string
}

type fusedMatch struct {
	// normIdx is the original op index of the matched aten.rms_norm.default op.
	normIdx int
	// op is the replacement vxpu.fused_add_rmsnorm.default op using original slot indices.
	op *pb.FunctionOp
}

func (s *Server) servingTargetDevice(ctx context.Context, target servingWorkerTarget) string {
	if target.placement.IsTPU() {
		return "tpu"
	}
	if target.placement.IsAccelerator() {
		return "cuda"
	}
	s.mu.RLock()
	info, ok := s.executors[target.endpoint]
	s.mu.RUnlock()
	if !ok {
		return ""
	}
	dev, err := executorDevice(&info)
	if err != nil {
		klog.FromContext(ctx).V(2).Info("Unable to derive serving session device from executor hardware", "endpoint", target.endpoint, "err", err)
		return ""
	}
	return dev
}

func executorDevice(info *executorInfo) (string, error) {
	mk, err := executorMachineKind(info)
	if err != nil {
		return "", err
	}
	return kernelplan.DeviceForMachineKind(mk)
}

func deviceSupportsFusedAddRMSNorm(device string) bool {
	if strings.TrimSpace(device) == "" {
		return false
	}
	cat, err := defaultKernelCatalog()
	if err != nil {
		return false
	}
	target := kernelplan.NormalizeDeviceType(device)
	for _, b := range cat.GetBodies() {
		if b.GetOp() == fusedAddRMSNormCatalogOp && b.GetName() != "reference" &&
			slices.ContainsFunc(b.GetDevices(), func(d string) bool { return kernelplan.NormalizeDeviceType(d) == target }) {
			return true
		}
	}
	return false
}

// rewriteDefineFunction applies sound typed fusion rewrites when device has a
// non-reference kernel body in kernel_catalog.json, or returns (req, 0).
// DefineFunctionRequest.slot_meta is advisory and is not re-checked by
// CallFunction, so mislabeled graphs rely on validate_fused_add_rmsnorm_args
// failing closed at runtime (and hoisting across pure intervening ops may shift
// runtime error ordering).
func rewriteDefineFunction(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, int) {
	if len(req.GetOps()) < 2 || len(req.GetSlotMeta()) == 0 || !deviceSupportsFusedAddRMSNorm(device) {
		return req, 0
	}
	if !provenanceValid(req) {
		return req, 0
	}
	opStart, ok := computeSlotStarts(req)
	if !ok {
		return req, 0
	}
	removed, fusedAt := findFusedAddRMSNorms(req.GetOps(), opStart, req.GetSlotMeta())
	if len(fusedAt) == 0 {
		return req, 0
	}
	return rebuildFusedFunction(req, opStart, removed, fusedAt)
}

// provenanceValid reports whether all 1-based provenance references in req are
// within bounds and acyclic so malformed requests pass through untouched for
// TensorWorker to reject.
func provenanceValid(req *pb.DefineFunctionRequest) bool {
	prov := req.GetProvenance()
	numPaths := uint32(len(prov.GetModulePaths()))
	numTypes := uint32(len(prov.GetModuleTypes()))
	numSources := uint32(len(prov.GetSourceLocations()))
	numModules := uint32(len(prov.GetModules()))
	numEntries := uint32(len(prov.GetEntries()))
	for i, scope := range prov.GetModules() {
		scopeID := uint32(i + 1)
		if scope.GetParentId() >= scopeID || scope.GetPathId() > numPaths || scope.GetTypeId() > numTypes {
			return false
		}
	}
	for _, entry := range prov.GetEntries() {
		if entry.GetModuleId() > numModules || entry.GetSourceId() > numSources {
			return false
		}
	}
	for _, op := range req.GetOps() {
		if op.GetProvenanceId() > numEntries {
			return false
		}
	}
	return true
}

// computeSlotStarts computes each op's starting value slot while bounding all
// slot counts against len(slot_meta).
func computeSlotStarts(req *pb.DefineFunctionRequest) ([]int, bool) {
	ops, slotMeta := req.GetOps(), req.GetSlotMeta()
	totalSlots := int64(req.GetNumInputs())
	opStart := make([]int, len(ops))
	for i, op := range ops {
		if totalSlots > int64(len(slotMeta)) {
			return nil, false
		}
		opStart[i] = int(totalSlots)
		totalSlots += max(int64(op.GetUnpackOutputs()), 1)
	}
	if totalSlots != int64(len(slotMeta)) {
		return nil, false
	}
	return opStart, true
}

// findFusedAddRMSNorms discovers fusible (aten.add.Tensor, aten.rms_norm.default)
// pairs in a single O(N) pass, clearing pending adds at any mutation barrier.
func findFusedAddRMSNorms(ops []*pb.FunctionOp, opStart []int, slotMeta []*pb.SlotMeta) ([]bool, map[int]fusedMatch) {
	removed := make([]bool, len(ops))
	fusedAt := make(map[int]fusedMatch)
	pendingAdds := make(map[uint32]pendingAdd)

	for i, op := range ops {
		if inSlot, normDim, wSlot, eps, ok := parseRMSNorm(op); ok {
			if cand, found := pendingAdds[inSlot]; found &&
				normDim == cand.shape[len(cand.shape)-1] &&
				int(wSlot) < opStart[cand.idx] &&
				metaMatches(slotMeta[opStart[i]], cand.shape, cand.dtype) &&
				metaMatches(slotMeta[wSlot], []int64{normDim}, cand.dtype) {
				provID := op.GetProvenanceId()
				if provID == 0 {
					provID = ops[cand.idx].GetProvenanceId()
				}
				removed[i] = true
				fusedAt[cand.idx] = fusedMatch{normIdx: i, op: &pb.FunctionOp{
					Op: fusedAddRMSNormWorkerOp, UnpackOutputs: 2,
					Args: []*pb.OpArg{
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: cand.xSlot}},
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: cand.resSlot}},
						{Kind: &pb.OpArg_ValueSlot{ValueSlot: wSlot}},
						{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
					},
					ProvenanceId: provID,
				}}
				delete(pendingAdds, inSlot)
				continue
			}
		}

		if !isPureInterveningOp(op) {
			clear(pendingAdds)
			continue
		}

		if xSlot, resSlot, ok := matchResidualAdd(op, opStart[i]); ok {
			xShape, xDtype := slotMeta[xSlot].GetShape(), slotMeta[xSlot].GetDtype()
			addOut := uint32(opStart[i])
			if fusedAddRMSNormDtypes[xDtype] && len(xShape) > 0 && xShape[len(xShape)-1] > 0 &&
				!slices.ContainsFunc(xShape, func(d int64) bool { return d < 0 }) &&
				metaMatches(slotMeta[resSlot], xShape, xDtype) &&
				metaMatches(slotMeta[addOut], xShape, xDtype) {
				pendingAdds[addOut] = pendingAdd{
					idx: i, xSlot: xSlot, resSlot: resSlot, shape: xShape, dtype: xDtype,
				}
			}
		}
	}
	return removed, fusedAt
}

// rebuildFusedFunction emits the rewritten op list, remaps all value slots
// while enforcing each original op's slot watermark, and updates slot_meta.
func rebuildFusedFunction(req *pb.DefineFunctionRequest, opStart []int, removed []bool, fusedAt map[int]fusedMatch) (*pb.DefineFunctionRequest, int) {
	ops, slotMeta := req.GetOps(), req.GetSlotMeta()
	numInputs := int(req.GetNumInputs())
	slotMap, slotDefined := make([]uint32, len(slotMeta)), make([]bool, len(slotMeta))
	newMeta := make([]*pb.SlotMeta, 0, len(slotMeta))
	for i := range numInputs {
		slotMap[i], slotDefined[i] = uint32(i), true
		newMeta = append(newMeta, proto.CloneOf(slotMeta[i]))
	}
	newOps := make([]*pb.FunctionOp, 0, len(ops)-len(fusedAt))
	for i, op := range ops {
		if removed[i] {
			continue
		}
		src, oldSlots := op, make([]int, 0, 2)
		if m, ok := fusedAt[i]; ok {
			src, oldSlots = m.op, []int{opStart[m.normIdx], opStart[i]}
		} else {
			for off := range max(int(op.GetUnpackOutputs()), 1) {
				oldSlots = append(oldSlots, opStart[i]+off)
			}
		}
		remapped, ok := remapFunctionOp(src, slotMap, slotDefined, opStart[i])
		if !ok {
			return req, 0
		}
		newOps = append(newOps, remapped)
		for _, oldSlot := range oldSlots {
			slotMap[oldSlot], slotDefined[oldSlot] = uint32(len(newMeta)), true
			newMeta = append(newMeta, proto.CloneOf(slotMeta[oldSlot]))
		}
	}
	newOutputs := make([]uint32, len(req.GetOutputSlots()))
	for i, s := range req.GetOutputSlots() {
		if int(s) >= len(slotDefined) || !slotDefined[s] {
			return req, 0
		}
		newOutputs[i] = slotMap[s]
	}
	return &pb.DefineFunctionRequest{
		SessionId: req.GetSessionId(), Name: req.GetName(), NumInputs: req.GetNumInputs(),
		Ops: newOps, OutputSlots: newOutputs, Compile: req.GetCompile(), SlotMeta: newMeta,
		Provenance:  proto.CloneOf(req.GetProvenance()),
		CompileMode: req.GetCompileMode(),
	}, len(fusedAt)
}

func isPureInterveningOp(op *pb.FunctionOp) bool {
	return pureInterveningOps[op.GetOp()] &&
		!slices.ContainsFunc(op.GetKwargs(), func(kw *pb.NamedOpArg) bool { return kw.GetName() == "out" })
}

func metaMatches(m *pb.SlotMeta, shape []int64, dtype string) bool {
	return m != nil && m.GetDtype() == dtype && slices.Equal(m.GetShape(), shape)
}

func matchResidualAdd(op *pb.FunctionOp, opStart int) (uint32, uint32, bool) {
	if op.GetOp() != "aten.add.Tensor" || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 2 {
		return 0, 0, false
	}
	for i, kw := range op.GetKwargs() {
		iv, okI := kw.GetValue().GetKind().(*pb.OpArg_IntVal)
		fv, okF := kw.GetValue().GetKind().(*pb.OpArg_FloatVal)
		if i > 0 || kw.GetName() != "alpha" || (!(okI && iv.IntVal == 1) && !(okF && fv.FloatVal == 1.0)) {
			return 0, 0, false
		}
	}
	xArg, okX := op.GetArgs()[0].GetKind().(*pb.OpArg_ValueSlot)
	rArg, okR := op.GetArgs()[1].GetKind().(*pb.OpArg_ValueSlot)
	if !okX || !okR || int(xArg.ValueSlot) >= opStart || int(rArg.ValueSlot) >= opStart {
		return 0, 0, false
	}
	return xArg.ValueSlot, rArg.ValueSlot, true
}

func parseRMSNorm(op *pb.FunctionOp) (inSlot uint32, normDim int64, wSlot uint32, eps float64, ok bool) {
	if op.GetOp() != "aten.rms_norm.default" || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) > 4 {
		return 0, 0, 0, 0, false
	}
	var bound [4]*pb.OpArg
	var boundSet [4]bool
	for i, arg := range op.GetArgs() {
		bound[i] = arg
		boundSet[i] = true
	}
	for _, kw := range op.GetKwargs() {
		idx, known := rmsNormKwIndex[kw.GetName()]
		if !known || boundSet[idx] {
			return 0, 0, 0, 0, false
		}
		bound[idx] = kw.GetValue()
		boundSet[idx] = true
	}
	inArg, okIn := bound[0].GetKind().(*pb.OpArg_ValueSlot)
	seqArg, okSeq := bound[1].GetKind().(*pb.OpArg_SequenceVal)
	wArg, okW := bound[2].GetKind().(*pb.OpArg_ValueSlot)
	if !okIn || !okSeq || len(seqArg.SequenceVal.GetItems()) != 1 || !okW {
		return 0, 0, 0, 0, false
	}
	dimArg, okDim := seqArg.SequenceVal.GetItems()[0].GetKind().(*pb.OpArg_IntVal)
	if !okDim || dimArg.IntVal <= 0 {
		return 0, 0, 0, 0, false
	}
	switch e := bound[3].GetKind().(type) {
	case *pb.OpArg_FloatVal:
		if !math.IsNaN(e.FloatVal) && !math.IsInf(e.FloatVal, 0) && e.FloatVal >= 0 {
			return inArg.ValueSlot, dimArg.IntVal, wArg.ValueSlot, e.FloatVal, true
		}
	case *pb.OpArg_IntVal:
		if e.IntVal >= 0 && e.IntVal <= 1<<53 {
			return inArg.ValueSlot, dimArg.IntVal, wArg.ValueSlot, float64(e.IntVal), true
		}
	}
	return 0, 0, 0, 0, false
}

func remapFunctionOp(op *pb.FunctionOp, slotMap []uint32, slotDefined []bool, watermark int) (*pb.FunctionOp, bool) {
	cloned := proto.CloneOf(op)
	for _, arg := range cloned.GetArgs() {
		if !remapOpArgInPlace(arg, slotMap, slotDefined, watermark, 0) {
			return nil, false
		}
	}
	for _, kw := range cloned.GetKwargs() {
		if !remapOpArgInPlace(kw.GetValue(), slotMap, slotDefined, watermark, 0) {
			return nil, false
		}
	}
	return cloned, true
}

func remapOpArgInPlace(arg *pb.OpArg, slotMap []uint32, slotDefined []bool, watermark, depth int) bool {
	if arg == nil {
		return true
	}
	if depth > maxFusionArgDepth {
		return false
	}
	switch k := arg.GetKind().(type) {
	case *pb.OpArg_ValueSlot:
		if int(k.ValueSlot) >= watermark || int(k.ValueSlot) >= len(slotDefined) || !slotDefined[k.ValueSlot] {
			return false
		}
		k.ValueSlot = slotMap[k.ValueSlot]
	case *pb.OpArg_SequenceVal:
		for _, item := range k.SequenceVal.GetItems() {
			if !remapOpArgInPlace(item, slotMap, slotDefined, watermark, depth+1) {
				return false
			}
		}
	}
	return true
}
