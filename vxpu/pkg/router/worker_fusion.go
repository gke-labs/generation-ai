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
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

var (
	defaultKernelCatalog  = sync.OnceValues(kernelplan.DefaultKernelCatalog)
	fusedAddRMSNormDtypes = map[string]bool{"bfloat16": true, "float16": true, "float32": true}

	// defaultRewriteRules holds self-registered SSA rewrite rules sorted by
	// priority and then by name.
	defaultRewriteRules []ssaRewriteRule
)

func compareRewriteRules(a, b ssaRewriteRule) int {
	return cmp.Or(cmp.Compare(a.priority, b.priority), cmp.Compare(a.name, b.name))
}

// registerRewriteRuleInto validates rule, allowlists any pure ops it declares
// in pure, and returns rules with rule inserted in deterministic order by
// priority and name. It panics on invalid or duplicate registrations.
func registerRewriteRuleInto(rules []ssaRewriteRule, pure map[string]bool, rule ssaRewriteRule) []ssaRewriteRule {
	if strings.TrimSpace(rule.name) == "" {
		panic("router: rewrite rule must have a non-empty name")
	}
	if rule.match == nil && rule.matchBounded == nil {
		panic(fmt.Sprintf("router: rewrite rule %q must set either match or matchBounded", rule.name))
	}
	if rule.match != nil && rule.matchBounded != nil {
		panic(fmt.Sprintf("router: rewrite rule %q must not set both match and matchBounded", rule.name))
	}
	if rule.matchBounded != nil && strings.TrimSpace(rule.catalogOp) == "" {
		panic(fmt.Sprintf("router: rewrite rule %q with matchBounded must set catalogOp", rule.name))
	}
	if slices.ContainsFunc(rules, func(r ssaRewriteRule) bool { return r.name == rule.name }) {
		panic(fmt.Sprintf("router: duplicate rewrite rule %q", rule.name))
	}
	for _, dev := range rule.devices {
		if strings.TrimSpace(dev) == "" {
			panic(fmt.Sprintf("router: rewrite rule %q declared an empty device", rule.name))
		}
	}
	for _, op := range rule.pureOps {
		if strings.TrimSpace(op) == "" {
			panic(fmt.Sprintf("router: rewrite rule %q declared an empty pure op", rule.name))
		}
	}
	for _, op := range rule.pureOps {
		pure[op] = true
	}
	rule.devices = slices.Clone(rule.devices)
	rule.opNames = slices.Clone(rule.opNames)
	rule.pureOps = slices.Clone(rule.pureOps)
	rules = append(rules, rule)
	slices.SortFunc(rules, compareRewriteRules)
	return rules
}

// registerRewriteRule registers an SSA rewrite rule in defaultRewriteRules and
// allowlists any pure ops it produces in pureOps. Call this from a per-rule
// init function.
func registerRewriteRule(rule ssaRewriteRule) {
	defaultRewriteRules = registerRewriteRuleInto(defaultRewriteRules, pureOps, rule)
}

func (s *Server) servingTargetDevice(ctx context.Context, target servingWorkerTarget) string {
	if spec, ok := target.placement.AcceleratorSpec(); ok && spec.Device != "" {
		return spec.Device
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

func catalogOpMaxRows(device, catalogOp string) (maxRows int64, hasMaxRows, supported bool) {
	cat, err := defaultKernelCatalog()
	if err != nil {
		return 0, false, false
	}
	return catalogOpMaxRowsForCatalog(cat, device, catalogOp)
}

func catalogOpMaxRowsForCatalog(cat *planpb.KernelCatalog, device, catalogOp string) (maxRows int64, hasMaxRows, supported bool) {
	if cat == nil || strings.TrimSpace(device) == "" {
		return 0, false, false
	}
	target, unbounded := kernelplan.NormalizeDeviceType(device), false
	for _, b := range cat.GetBodies() {
		cond := b.GetCondition()
		if b.GetOp() != catalogOp || b.GetName() == "reference" ||
			(cond != nil && cond.GetRequireExternalFact() != "") ||
			!slices.ContainsFunc(b.GetDevices(), func(d string) bool { return kernelplan.NormalizeDeviceType(d) == target }) {
			continue
		}
		supported = true
		if cond == nil || (cond.MaxRows == nil && cond.ExactRows == nil) {
			unbounded = true
		} else {
			mr := int64(cond.GetMaxRows())
			if cond.ExactRows != nil && (cond.MaxRows == nil || int64(cond.GetExactRows()) < mr) {
				mr = int64(cond.GetExactRows())
			}
			if !hasMaxRows || mr > maxRows {
				maxRows, hasMaxRows = mr, true
			}
		}
	}
	return maxRows, hasMaxRows && !unbounded, supported
}

func activeRewriteRulesForDevice(device string, rules []ssaRewriteRule) []ssaRewriteRule {
	return activeRewriteRulesWithLookup(device, rules, catalogOpMaxRows)
}

func activeRewriteRulesWithLookup(device string, rules []ssaRewriteRule, lookup func(device, catalogOp string) (int64, bool, bool)) []ssaRewriteRule {
	target := ""
	if strings.TrimSpace(device) != "" {
		target = kernelplan.NormalizeDeviceType(device)
	}
	var active []ssaRewriteRule
	for _, rule := range rules {
		if len(rule.devices) > 0 {
			if target == "" || !slices.ContainsFunc(rule.devices, func(d string) bool {
				return kernelplan.NormalizeDeviceType(d) == target
			}) {
				continue
			}
		}
		if rule.catalogOp != "" {
			maxRows, hasMaxRows, ok := lookup(device, rule.catalogOp)
			if !ok {
				continue
			}
			if rule.match == nil && rule.matchBounded != nil {
				mb := rule.matchBounded
				rule.match = func(g *ssaGraph, n *ssaNode) *ssaRewrite { return mb(g, n, maxRows, hasMaxRows) }
			}
		}
		active = append(active, rule)
	}
	return active
}

// rewriteDefineFunctionForDevice runs registered SSA rewrite rules gated by
// device capabilities from the kernel catalog and returns the rewritten
// request alongside per-rule match counts in deterministic rule order.
// DefineFunctionRequest.slot_meta is advisory and is not re-checked by
// CallFunction, so mislabeled graphs rely on kernel argument validators failing
// closed at runtime (and hoisting across pure intervening ops may shift runtime
// error ordering).
func rewriteDefineFunctionForDevice(req *pb.DefineFunctionRequest, device string, memoryBudgets ...int64) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	return rewriteDefineFunctionForDeviceWithRules(req, device, activeRewriteRulesForDevice(device, defaultRewriteRules), memoryBudgets...)
}

func rewriteDefineFunctionForDeviceWithRules(req *pb.DefineFunctionRequest, device string, active []ssaRewriteRule, memoryBudgets ...int64) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	out, summary, _ := rewriteDefineFunctionWithPagedKV(req, device, active, 0, memoryBudgets...)
	return out, summary
}

// splitPostHostOffloadRules defers fp4_indexed_matvec_swiglu and
// fp4_indexed_matvec_weighted_sum until after rewriteHostOffloads so FP4
// expert banks remain eligible for host-RAM offload while resident banks still
// fuse.
func splitPostHostOffloadRules(rules []ssaRewriteRule) (pre, post []ssaRewriteRule) {
	for i, r := range rules {
		if (r.name == fp4IndexedMatvecSwiGLURuleName || r.name == fp4IndexedMatvecWeightedSumRuleName) &&
			!slices.ContainsFunc(rules[i+1:], func(next ssaRewriteRule) bool { return next.name == fp4IndexedMatvecRuleName }) {
			post = append(post, r)
		} else {
			pre = append(pre, r)
		}
	}
	return pre, post
}

func rewriteDefineFunctionWithPagedKV(req *pb.DefineFunctionRequest, device string, active []ssaRewriteRule, pagedKVPageSize int64, memoryBudgets ...int64) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo, *pagedKVFunctionPlan) {
	cur := req
	var summary []*pb.FunctionRewriteRuleInfo
	var pagedPlan *pagedKVFunctionPlan
	if coalesced, count := coalesceTPAllReduceSums(cur); count > 0 {
		cur = coalesced
		summary = append(summary, &pb.FunctionRewriteRuleInfo{
			Rule:         tpAllReduceCoalesceRuleName,
			AppliedCount: uint32(count),
		})
	}
	var hbmBudget, hostRAMBudget int64
	if len(memoryBudgets) > 0 {
		hbmBudget = memoryBudgets[0]
	}
	if len(memoryBudgets) > 1 {
		hostRAMBudget = memoryBudgets[1]
	}
	preOffload, postOffload := active, []ssaRewriteRule(nil)
	if hbmBudget > 0 {
		preOffload, postOffload = splitPostHostOffloadRules(active)
	}
	if len(preOffload) > 0 {
		if fused, fusedSummary := rewriteDefineFunctionWithRuleSummary(cur, preOffload); len(fusedSummary) > 0 {
			cur = fused
			summary = append(summary, fusedSummary...)
		}
	}
	if pagedKVPageSize > 0 {
		if paged, plan, count := rewritePagedKVForDefineFunction(cur, pagedKVPageSize); count > 0 {
			cur = paged
			pagedPlan = plan
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         pagedKVRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	if offloaded, offSummary := rewriteHostOffloads(cur, device, hbmBudget, hostRAMBudget); len(offSummary) > 0 {
		cur = offloaded
		summary = append(summary, offSummary...)
	}
	if len(postOffload) > 0 {
		if fused, fusedSummary := rewriteDefineFunctionWithRuleSummary(cur, postOffload); len(fusedSummary) > 0 {
			cur = fused
			summary = append(summary, fusedSummary...)
		}
	}
	if kernelplan.NormalizeDeviceType(device) == "cuda" {
		if overlapped, count := scheduleHCMixesSideStream(cur); count > 0 {
			cur = overlapped
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         hcMixesSideStreamRuleName,
				AppliedCount: uint32(count),
			})
		}
		if overlapped, count := scheduleSharedExpertSideStream(cur); count > 0 {
			cur = overlapped
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         sharedExpertSideStreamRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	if hasWhileLoop(cur.GetOps()) && len(cur.GetBoundInputHandles()) > 0 {
		if hoisted, count := hoistWhileLoopBoundWeights(cur); count > 0 {
			cur = hoisted
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         whileLoopLICMRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	if kernelplan.NormalizeDeviceType(device) == "cuda" && hasWhileLoop(cur.GetOps()) {
		if donated, count := donateWhileLoopBuffers(cur); count > 0 {
			cur = donated
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         whileLoopBufferDonationRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	if kernelplan.NormalizeDeviceType(device) == "cuda" {
		if prefetched, count := populateTPAllReducePrefetch(cur); count > 0 {
			cur = prefetched
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         tpAllReducePrefetchRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	if hasWhileLoop(cur.GetOps()) {
		if lowered, lowerSummary := lowerWhileLoopsForDevice(cur, device); len(lowerSummary) > 0 {
			cur = lowered
			summary = append(summary, lowerSummary...)
		}
	}
	if hasWhileLoop(cur.GetOps()) {
		if spec, count := attachSpeculativeWhileLoops(cur, device); count > 0 {
			cur = spec
			summary = append(summary, &pb.FunctionRewriteRuleInfo{
				Rule:         whileLoopSpeculationRuleName,
				AppliedCount: uint32(count),
			})
		}
	}
	return cur, summary, pagedPlan
}

func opSlotArg(s uint32) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_ValueSlot{ValueSlot: s}} }
func isNoneArg(a *pb.OpArg) bool   { _, ok := a.GetKind().(*pb.OpArg_NoneVal); return a == nil || ok }
func argSlot(a *pb.OpArg) (uint32, bool) {
	_, ok := a.GetKind().(*pb.OpArg_ValueSlot)
	return a.GetValueSlot(), ok
}
func argInt(a *pb.OpArg) (int64, bool) {
	_, ok := a.GetKind().(*pb.OpArg_IntVal)
	return a.GetIntVal(), ok
}
func argBool(a *pb.OpArg) (bool, bool) {
	_, ok := a.GetKind().(*pb.OpArg_BoolVal)
	return a.GetBoolVal(), ok
}
func isLastDim(dim int64, rank int) bool {
	if dim < 0 {
		dim += int64(rank)
	}
	return rank > 0 && dim == int64(rank-1)
}
func argNormDim(a *pb.OpArg, rank int) (int, bool) {
	d, ok := argInt(a)
	if d < 0 {
		d += int64(rank)
	}
	return int(d), ok && rank > 0 && d >= 0 && d < int64(rank)
}
func isLastDimArg(a *pb.OpArg, rank int) bool { d, ok := argInt(a); return ok && isLastDim(d, rank) }
func argSingleIntSeq(a *pb.OpArg) (int64, bool) {
	_, okSeq := a.GetKind().(*pb.OpArg_SequenceVal)
	items := a.GetSequenceVal().GetItems()
	if !okSeq || len(items) != 1 {
		return 0, false
	}
	return argInt(items[0])
}

func bindOp(op *pb.FunctionOp, name string, unpack uint32, params ...string) ([]*pb.OpArg, bool) {
	if op.GetOp() != name || op.GetUnpackOutputs() != unpack || len(op.GetArgs()) > len(params) {
		return nil, false
	}
	out := make([]*pb.OpArg, len(params))
	for i, a := range op.GetArgs() {
		if a == nil || a.GetKind() == nil {
			return nil, false
		}
		out[i] = a
	}
	for _, kw := range op.GetKwargs() {
		idx := slices.Index(params, kw.GetName())
		if idx < 0 || out[idx] != nil || kw.GetValue() == nil || kw.GetValue().GetKind() == nil {
			return nil, false
		}
		out[idx] = kw.GetValue()
	}
	return out, true
}

func canonicalDtype(name string) string {
	if name == "float" {
		return "float32"
	}
	if name == "half" {
		return "float16"
	}
	return name
}

func firstProvenance(nodes ...*ssaNode) uint32 {
	for _, n := range nodes {
		if n != nil && n.op.GetProvenanceId() != 0 {
			return n.op.GetProvenanceId()
		}
	}
	return 0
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
	x, okX := argSlot(op.GetArgs()[0])
	r, okR := argSlot(op.GetArgs()[1])
	return x, r, okX && okR
}

func matchBinaryOp(op *pb.FunctionOp, name string) (uint32, uint32, bool) {
	if op.GetOp() != name || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
		return 0, 0, false
	}
	a, okA := argSlot(op.GetArgs()[0])
	b, okB := argSlot(op.GetArgs()[1])
	return a, b, okA && okB
}

func parseRMSNorm(op *pb.FunctionOp) (inSlot uint32, normDim int64, wSlot uint32, eps float64, ok bool) {
	args, okB := bindOp(op, "aten.rms_norm.default", 0, "input", "normalized_shape", "weight", "eps")
	if !okB {
		return 0, 0, 0, 0, false
	}
	inSlot, okIn := argSlot(args[0])
	normDim, okDim := argSingleIntSeq(args[1])
	wSlot, okW := argSlot(args[2])
	if !okIn || !okDim || normDim <= 0 || !okW {
		return 0, 0, 0, 0, false
	}
	switch e := args[3].GetKind().(type) {
	case *pb.OpArg_FloatVal:
		if !math.IsNaN(e.FloatVal) && !math.IsInf(e.FloatVal, 0) && e.FloatVal >= 0 {
			return inSlot, normDim, wSlot, e.FloatVal, true
		}
	case *pb.OpArg_IntVal:
		if e.IntVal >= 0 && e.IntVal <= 1<<53 {
			return inSlot, normDim, wSlot, float64(e.IntVal), true
		}
	}
	return 0, 0, 0, 0, false
}
