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

	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	fusedAddRMSNormRuleName  = "fused_add_rmsnorm"
	fusedAddRMSNormCatalogOp = "vxpu::fused_add_rmsnorm"
	fusedAddRMSNormWorkerOp  = "vxpu.fused_add_rmsnorm.default"
)

var (
	defaultKernelCatalog  = sync.OnceValues(kernelplan.DefaultKernelCatalog)
	fusedAddRMSNormDtypes = map[string]bool{"bfloat16": true, "float16": true, "float32": true}
	rmsNormKwIndex        = map[string]int{"input": 0, "normalized_shape": 1, "weight": 2, "eps": 3}

	defaultRewriteRules = []ssaRewriteRule{
		{
			name:      fusedAddRMSNormRuleName,
			catalogOp: fusedAddRMSNormCatalogOp,
			opNames:   []string{"aten.rms_norm.default"},
			match:     matchFusedAddRMSNorm,
		},
		{
			catalogOp: gqaAttentionCatalogOp,
			opNames:   []string{"aten.scaled_dot_product_attention.default"},
			match:     matchGQAAttentionDecode,
		},
	}
)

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

func deviceSupportsCatalogOp(device, catalogOp string) bool {
	if strings.TrimSpace(device) == "" {
		return false
	}
	cat, err := defaultKernelCatalog()
	if err != nil {
		return false
	}
	target := kernelplan.NormalizeDeviceType(device)
	for _, b := range cat.GetBodies() {
		if b.GetOp() == catalogOp && b.GetName() != "reference" &&
			slices.ContainsFunc(b.GetDevices(), func(d string) bool { return kernelplan.NormalizeDeviceType(d) == target }) {
			return true
		}
	}
	return false
}

func activeRewriteRulesForDevice(device string, rules []ssaRewriteRule) []ssaRewriteRule {
	var active []ssaRewriteRule
	for _, rule := range rules {
		if rule.catalogOp == "" || deviceSupportsCatalogOp(device, rule.catalogOp) {
			active = append(active, rule)
		}
	}
	return active
}

// rewriteDefineFunctionForDevice runs registered SSA rewrite rules gated by
// device capabilities from kernel_catalog.json and returns the rewritten
// request alongside per-rule match counts in deterministic rule order.
// DefineFunctionRequest.slot_meta is advisory and is not re-checked by
// CallFunction, so mislabeled graphs rely on kernel argument validators failing
// closed at runtime (and hoisting across pure intervening ops may shift runtime
// error ordering).
func rewriteDefineFunctionForDevice(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	active := activeRewriteRulesForDevice(device, defaultRewriteRules)
	if len(active) == 0 {
		return req, nil
	}
	return rewriteDefineFunctionWithRuleSummary(req, active)
}

func matchFusedAddRMSNorm(g *ssaGraph, norm *ssaNode) *ssaRewrite {
	inSlot, normDim, wSlot, eps, ok := parseRMSNorm(norm.op)
	if !ok {
		return nil
	}
	baseSlot, aliases := g.stripTransparent(inSlot, norm, peelAliases)
	add := g.producer(baseSlot)
	if add == nil || !g.noBarrierBetween(add, norm) || !g.definedBefore(wSlot, add) {
		return nil
	}
	xSlot, resSlot, ok := matchResidualAdd(add.op)
	if !ok {
		return nil
	}
	xMeta := g.meta(xSlot)
	xShape, xDtype := xMeta.GetShape(), xMeta.GetDtype()
	if !fusedAddRMSNormDtypes[xDtype] || len(xShape) == 0 || xShape[len(xShape)-1] != normDim ||
		slices.ContainsFunc(xShape, func(d int64) bool { return d < 0 }) {
		return nil
	}
	normOut := norm.outputs[0]
	addOut := add.outputs[0]
	if !metaMatches(g.meta(resSlot), xShape, xDtype) ||
		!metaMatches(g.meta(addOut), xShape, xDtype) ||
		!metaMatches(g.meta(normOut), xShape, xDtype) ||
		!metaMatches(g.meta(wSlot), []int64{normDim}, xDtype) {
		return nil
	}
	provID := norm.op.GetProvenanceId()
	if provID == 0 {
		provID = add.op.GetProvenanceId()
	}
	matched := append([]*ssaNode{add, norm}, aliases...)
	rw := g.newRewrite(add, matched...)
	outs := rw.emit(&pb.FunctionOp{
		Op:            fusedAddRMSNormWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			{Kind: &pb.OpArg_ValueSlot{ValueSlot: xSlot}},
			{Kind: &pb.OpArg_ValueSlot{ValueSlot: resSlot}},
			{Kind: &pb.OpArg_ValueSlot{ValueSlot: wSlot}},
			{Kind: &pb.OpArg_FloatVal{FloatVal: eps}},
		},
		ProvenanceId: provID,
	}, g.meta(normOut), g.meta(addOut))
	rw.replaceSlot(normOut, outs[0])
	rw.replaceSlot(addOut, outs[1])
	return rw
}

func metaMatches(m *pb.SlotMeta, shape []int64, dtype string) bool {
	return m != nil && m.GetDtype() == dtype && slices.Equal(m.GetShape(), shape)
}

func matchResidualAdd(op *pb.FunctionOp) (uint32, uint32, bool) {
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
	if !okX || !okR {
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
