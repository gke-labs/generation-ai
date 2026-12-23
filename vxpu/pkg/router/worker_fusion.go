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
	for _, op := range rule.pureOps {
		if strings.TrimSpace(op) == "" {
			panic(fmt.Sprintf("router: rewrite rule %q declared an empty pure op", rule.name))
		}
	}
	for _, op := range rule.pureOps {
		pure[op] = true
	}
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
		if cond == nil || cond.MaxRows == nil {
			unbounded = true
		} else if mr := int64(cond.GetMaxRows()); !hasMaxRows || mr > maxRows {
			maxRows, hasMaxRows = mr, true
		}
	}
	return maxRows, hasMaxRows && !unbounded, supported
}

func activeRewriteRulesForDevice(device string, rules []ssaRewriteRule) []ssaRewriteRule {
	return activeRewriteRulesWithLookup(device, rules, catalogOpMaxRows)
}

func activeRewriteRulesWithLookup(device string, rules []ssaRewriteRule, lookup func(device, catalogOp string) (int64, bool, bool)) []ssaRewriteRule {
	var active []ssaRewriteRule
	for _, rule := range rules {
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
func rewriteDefineFunctionForDevice(req *pb.DefineFunctionRequest, device string) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo) {
	active := activeRewriteRulesForDevice(device, defaultRewriteRules)
	if len(active) == 0 {
		return req, nil
	}
	return rewriteDefineFunctionWithRuleSummary(req, active)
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

func matchBinaryOp(op *pb.FunctionOp, name string) (uint32, uint32, bool) {
	if op.GetOp() != name || op.GetUnpackOutputs() != 0 || len(op.GetArgs()) != 2 || len(op.GetKwargs()) != 0 {
		return 0, 0, false
	}
	a, okA := argSlot(op.GetArgs()[0])
	b, okB := argSlot(op.GetArgs()[1])
	return a, b, okA && okB
}
