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

package kernelplan

import (
	"math"
	"strings"
	"sync"

	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const (
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
)

var cachedDefaultKernelCatalog = sync.OnceValues(DefaultKernelCatalog)

type opSlotRange struct {
	start uint32
	count uint32
}

type addCandidate struct {
	opIdx   int
	xSlot   uint32
	resSlot uint32
}

type fusedAddRMSNorm struct {
	addIdx  int
	normIdx int
	xSlot   uint32
	resSlot uint32
	wSlot   uint32
	eps     float64
}

// RewriteDefineFunction applies hardware-gated op-fusion rewrites to req using
// cat for target device (such as "cuda:0" or "cpu"). When cat is nil, it uses
// the built-in kernel catalog. It returns a rewritten copy and true when at
// least one rewrite fires, or req unchanged and false otherwise.
func RewriteDefineFunction(req *pb.DefineFunctionRequest, device string, cat *planpb.KernelCatalog) (*pb.DefineFunctionRequest, bool, error) {
	if req == nil || len(req.GetOps()) < 2 {
		return req, false, nil
	}
	if cat == nil {
		var err error
		cat, err = cachedDefaultKernelCatalog()
		if err != nil {
			return req, false, err
		}
	}
	if !hasSpecializedCatalogKernel(cat, fusedAddRMSNormCatalogOp, device) {
		return req, false, nil
	}

	ops := req.GetOps()
	numInputs := req.GetNumInputs()
	ranges, totalSlots, ok := validateOpSlots(numInputs, ops, req.GetOutputSlots())
	if !ok {
		return req, false, nil
	}

	slotDefOp := make([]int, totalSlots)
	for s := uint32(0); s < numInputs; s++ {
		slotDefOp[s] = -1
	}
	for i, r := range ranges {
		for k := uint32(0); k < r.count; k++ {
			slotDefOp[r.start+k] = i
		}
	}

	addsBySlot := make(map[uint32]addCandidate)
	for i, op := range ops {
		if xSlot, resSlot, matched := matchAddOp(op); matched {
			addsBySlot[ranges[i].start] = addCandidate{opIdx: i, xSlot: xSlot, resSlot: resSlot}
		}
	}
	if len(addsBySlot) == 0 {
		return req, false, nil
	}

	emitAt := make([]*fusedAddRMSNorm, len(ops))
	skipOp := make([]bool, len(ops))
	consumed := make([]bool, len(ops))
	rewrote := false

	for j, op := range ops {
		inSlot, wSlot, eps, matched := matchRMSNormOp(op)
		if !matched {
			continue
		}
		cand, found := addsBySlot[inSlot]
		if !found || consumed[cand.opIdx] || consumed[j] {
			continue
		}
		i := cand.opIdx
		if hasInterveningMutation(ops, i, j) {
			continue
		}

		addSlot := ranges[i].start
		normSlot := ranges[j].start
		fused := &fusedAddRMSNorm{
			addIdx:  i,
			normIdx: j,
			xSlot:   cand.xSlot,
			resSlot: cand.resSlot,
			wSlot:   wSlot,
			eps:     eps,
		}

		if slotDefOp[cand.xSlot] < i && slotDefOp[cand.resSlot] < i && slotDefOp[wSlot] < i {
			emitAt[i] = fused
			skipOp[j] = true
			consumed[i], consumed[j] = true, true
			slotDefOp[normSlot] = i
			rewrote = true
			continue
		}
		if wSlot != addSlot &&
			slotDefOp[cand.xSlot] < j &&
			slotDefOp[cand.resSlot] < j &&
			slotDefOp[wSlot] < j &&
			!interveningUsesSlot(ops, emitAt, skipOp, i, j, addSlot) {
			skipOp[i] = true
			emitAt[j] = fused
			consumed[i], consumed[j] = true, true
			slotDefOp[addSlot] = j
			rewrote = true
		}
	}

	if !rewrote {
		return req, false, nil
	}
	rewritten, changed := buildRewrittenRequest(req, ranges, totalSlots, emitAt, skipOp)
	return rewritten, changed, nil
}

func hasSpecializedCatalogKernel(cat *planpb.KernelCatalog, op, device string) bool {
	if cat == nil || strings.TrimSpace(device) == "" {
		return false
	}
	target := NormalizeDeviceType(device)
	for _, body := range cat.GetBodies() {
		if body == nil || body.GetOp() != op || body.GetName() == "reference" {
			continue
		}
		for _, d := range body.GetDevices() {
			if NormalizeDeviceType(d) == target {
				return true
			}
		}
	}
	return false
}

func validateOpSlots(numInputs uint32, ops []*pb.FunctionOp, outputSlots []uint32) ([]opSlotRange, uint32, bool) {
	ranges := make([]opSlotRange, len(ops))
	cur := numInputs
	for i, op := range ops {
		if op == nil || !visitOpSlots(op, func(s *uint32) bool { return *s < cur }) {
			return nil, 0, false
		}
		count := op.GetUnpackOutputs()
		if count == 0 {
			count = 1
		}
		if cur > math.MaxUint32-count {
			return nil, 0, false
		}
		ranges[i] = opSlotRange{start: cur, count: count}
		cur += count
	}
	for _, s := range outputSlots {
		if s >= cur {
			return nil, 0, false
		}
	}
	return ranges, cur, true
}

func visitOpSlots(op *pb.FunctionOp, fn func(*uint32) bool) bool {
	for _, arg := range op.GetArgs() {
		if !visitArgSlots(arg, fn) {
			return false
		}
	}
	for _, kw := range op.GetKwargs() {
		if !visitArgSlots(kw.GetValue(), fn) {
			return false
		}
	}
	return true
}

func visitArgSlots(arg *pb.OpArg, fn func(*uint32) bool) bool {
	if arg == nil {
		return true
	}
	switch k := arg.Kind.(type) {
	case *pb.OpArg_ValueSlot:
		return fn(&k.ValueSlot)
	case *pb.OpArg_SequenceVal:
		for _, item := range k.SequenceVal.GetItems() {
			if !visitArgSlots(item, fn) {
				return false
			}
		}
	}
	return true
}

func matchAddOp(op *pb.FunctionOp) (uint32, uint32, bool) {
	if op == nil || op.GetUnpackOutputs() != 0 {
		return 0, 0, false
	}
	name := op.GetOp()
	if name != "aten.add.Tensor" && name != "aten.add" {
		return 0, 0, false
	}
	args := op.GetArgs()
	if len(args) != 2 {
		return 0, 0, false
	}
	xSlot, okX := valueSlot(args[0])
	resSlot, okRes := valueSlot(args[1])
	if !okX || !okRes {
		return 0, 0, false
	}
	seenAlpha := false
	for _, kw := range op.GetKwargs() {
		if kw.GetName() != "alpha" || seenAlpha {
			return 0, 0, false
		}
		seenAlpha = true
		alpha, ok := floatScalar(kw.GetValue())
		if !ok || alpha != 1.0 {
			return 0, 0, false
		}
	}
	return xSlot, resSlot, true
}

func matchRMSNormOp(op *pb.FunctionOp) (uint32, uint32, float64, bool) {
	if op == nil || op.GetUnpackOutputs() != 0 {
		return 0, 0, 0, false
	}
	name := op.GetOp()
	if name != "aten.rms_norm.default" && name != "aten.rms_norm" {
		return 0, 0, 0, false
	}
	args := op.GetArgs()
	if len(args) < 2 || len(args) > 4 {
		return 0, 0, 0, false
	}
	inSlot, ok := valueSlot(args[0])
	if !ok || !isSinglePositiveDim(args[1]) {
		return 0, 0, 0, false
	}
	var weightArg, epsArg *pb.OpArg
	if len(args) >= 3 {
		weightArg = args[2]
	}
	if len(args) == 4 {
		epsArg = args[3]
	}
	for _, kw := range op.GetKwargs() {
		switch kw.GetName() {
		case "weight":
			if weightArg != nil {
				return 0, 0, 0, false
			}
			weightArg = kw.GetValue()
		case "eps":
			if epsArg != nil {
				return 0, 0, 0, false
			}
			epsArg = kw.GetValue()
		default:
			return 0, 0, 0, false
		}
	}
	wSlot, okW := valueSlot(weightArg)
	eps, okEps := floatScalar(epsArg)
	if !okW || !okEps || math.IsNaN(eps) || math.IsInf(eps, 0) || eps < 0 {
		return 0, 0, 0, false
	}
	return inSlot, wSlot, eps, true
}

func isSinglePositiveDim(arg *pb.OpArg) bool {
	if arg == nil {
		return false
	}
	seq, ok := arg.Kind.(*pb.OpArg_SequenceVal)
	if !ok || len(seq.SequenceVal.GetItems()) != 1 {
		return false
	}
	dim, ok := seq.SequenceVal.GetItems()[0].Kind.(*pb.OpArg_IntVal)
	return ok && dim.IntVal > 0
}

func valueSlot(arg *pb.OpArg) (uint32, bool) {
	if arg == nil {
		return 0, false
	}
	v, ok := arg.Kind.(*pb.OpArg_ValueSlot)
	if !ok {
		return 0, false
	}
	return v.ValueSlot, true
}

func floatScalar(arg *pb.OpArg) (float64, bool) {
	if arg == nil {
		return 0, false
	}
	switch k := arg.Kind.(type) {
	case *pb.OpArg_FloatVal:
		return k.FloatVal, true
	case *pb.OpArg_IntVal:
		return float64(k.IntVal), true
	default:
		return 0, false
	}
}

func hasInterveningMutation(ops []*pb.FunctionOp, i, j int) bool {
	for k := i + 1; k < j; k++ {
		if opMayMutate(ops[k]) {
			return true
		}
	}
	return false
}

func opMayMutate(op *pb.FunctionOp) bool {
	if op == nil {
		return true
	}
	parts := strings.Split(op.GetOp(), ".")
	if len(parts) < 2 || len(parts) > 3 {
		return true
	}
	ns, base := parts[0], parts[1]
	if ns != "aten" {
		return op.GetOp() != fusedAddRMSNormWorkerOp
	}
	if strings.HasSuffix(base, "_") {
		return true
	}
	if len(parts) == 3 {
		ov := parts[2]
		if ov == "out" || strings.HasSuffix(ov, "_out") || ov == "values" || strings.HasSuffix(ov, "_max") || strings.HasSuffix(ov, "_min") {
			return true
		}
	}
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "out" {
			return true
		}
	}
	return false
}

func interveningUsesSlot(ops []*pb.FunctionOp, emitAt []*fusedAddRMSNorm, skipOp []bool, i, j int, slot uint32) bool {
	for k := i + 1; k < j; k++ {
		if skipOp[k] {
			continue
		}
		if f := emitAt[k]; f != nil {
			if f.xSlot == slot || f.resSlot == slot || f.wSlot == slot {
				return true
			}
			continue
		}
		if !visitOpSlots(ops[k], func(s *uint32) bool { return *s != slot }) {
			return true
		}
	}
	return false
}

func buildRewrittenRequest(
	req *pb.DefineFunctionRequest,
	ranges []opSlotRange,
	totalSlots uint32,
	emitAt []*fusedAddRMSNorm,
	skipOp []bool,
) (*pb.DefineFunctionRequest, bool) {
	numInputs := req.GetNumInputs()
	slotMap := make([]uint32, totalSlots)
	mapped := make([]bool, totalSlots)
	for s := uint32(0); s < numInputs; s++ {
		slotMap[s] = s
		mapped[s] = true
	}

	nextSlot := numInputs
	newOps := make([]*pb.FunctionOp, 0, len(req.GetOps()))
	for i, op := range req.GetOps() {
		if skipOp[i] {
			continue
		}
		if f := emitAt[i]; f != nil {
			if !mapped[f.xSlot] || !mapped[f.resSlot] || !mapped[f.wSlot] {
				return req, false
			}
			newOps = append(newOps, &pb.FunctionOp{
				Op: fusedAddRMSNormWorkerOp,
				Args: []*pb.OpArg{
					{Kind: &pb.OpArg_ValueSlot{ValueSlot: slotMap[f.xSlot]}},
					{Kind: &pb.OpArg_ValueSlot{ValueSlot: slotMap[f.resSlot]}},
					{Kind: &pb.OpArg_ValueSlot{ValueSlot: slotMap[f.wSlot]}},
				},
				Kwargs: []*pb.NamedOpArg{
					{Name: "eps", Value: &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: f.eps}}},
				},
				UnpackOutputs: 2,
			})
			normSlot := ranges[f.normIdx].start
			addSlot := ranges[f.addIdx].start
			slotMap[normSlot] = nextSlot
			mapped[normSlot] = true
			slotMap[addSlot] = nextSlot + 1
			mapped[addSlot] = true
			nextSlot += 2
			continue
		}

		cloned := proto.CloneOf(op)
		if !visitOpSlots(cloned, func(s *uint32) bool {
			if int(*s) >= len(mapped) || !mapped[*s] {
				return false
			}
			*s = slotMap[*s]
			return true
		}) {
			return req, false
		}
		newOps = append(newOps, cloned)
		for k := uint32(0); k < ranges[i].count; k++ {
			oldSlot := ranges[i].start + k
			slotMap[oldSlot] = nextSlot + k
			mapped[oldSlot] = true
		}
		nextSlot += ranges[i].count
	}

	newOutputs := make([]uint32, len(req.GetOutputSlots()))
	for idx, oldOut := range req.GetOutputSlots() {
		if !mapped[oldOut] {
			return req, false
		}
		newOutputs[idx] = slotMap[oldOut]
	}
	return &pb.DefineFunctionRequest{
		SessionId:   req.GetSessionId(),
		Name:        req.GetName(),
		NumInputs:   numInputs,
		Ops:         newOps,
		OutputSlots: newOutputs,
		Compile:     req.GetCompile(),
	}, true
}
