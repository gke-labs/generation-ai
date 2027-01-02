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
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
	"github.com/gke-labs/generation-ai/vxpu/pkg/fileutil"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

// OptimizationStep describes one named SSA rewrite pass in an OptimizationRecipe.
type OptimizationStep struct {
	// Rule is the registered SSA rewrite rule name.
	Rule string `json:"rule"`
	// Enabled controls whether ApplyOptimizationRecipe runs Rule.
	Enabled bool `json:"enabled"`
	// Params holds optional key-value parameters for Rule.
	Params map[string]string `json:"params,omitempty"`
}

// OptimizationRecipe records an ordered sequence of SSA rewrite passes keyed by
// structural graph fingerprint and normalized target device.
type OptimizationRecipe struct {
	// GraphFingerprint hashes the canonical pre-rewrite DefineFunctionRequest structure.
	GraphFingerprint string `json:"graph_fingerprint"`
	// Device is the normalized target device type.
	Device string `json:"device"`
	// Steps lists the ordered rewrite passes to verify and replay.
	Steps []OptimizationStep `json:"steps"`
	// TokensPerSec is the optional measured decode throughput in tokens per second.
	TokensPerSec float64 `json:"tokens_per_sec,omitempty"`
	// MicrosPerStep is the optional measured step latency in microseconds.
	MicrosPerStep float64 `json:"micros_per_step,omitempty"`
}

type optimizationRecipeKey struct {
	// graphFingerprint hashes the canonical pre-rewrite DefineFunctionRequest structure.
	graphFingerprint string
	// device is the normalized target device type.
	device string
}

// OptimizationRecipeStore is a thread-safe in-memory registry of optimization
// recipes keyed by structural graph fingerprint and normalized target device.
type OptimizationRecipeStore struct {
	// entries stores cloned recipes indexed by fingerprint and normalized device.
	entries collections.ConcurrentHashMap[optimizationRecipeKey, OptimizationRecipe]
}

// NewOptimizationRecipeStore returns an empty OptimizationRecipeStore.
func NewOptimizationRecipeStore() *OptimizationRecipeStore { return &OptimizationRecipeStore{} }

func normalizeRecipeDevice(device string) string {
	if strings.TrimSpace(device) == "" {
		return ""
	}
	return kernelplan.NormalizeDeviceType(device)
}

func isRegisteredRewriteRule(name string) bool {
	return slices.ContainsFunc(defaultRewriteRules, func(r ssaRewriteRule) bool { return r.name == name })
}

func cloneOptimizationSteps(steps []OptimizationStep) []OptimizationStep {
	cloned := slices.Clone(steps)
	for i := range cloned {
		cloned[i].Params = maps.Clone(cloned[i].Params)
	}
	return cloned
}

func cloneOptimizationRecipe(r OptimizationRecipe) OptimizationRecipe {
	r.Steps = cloneOptimizationSteps(r.Steps)
	return r
}

func normalizeStoredRecipe(r OptimizationRecipe) (optimizationRecipeKey, OptimizationRecipe, error) {
	fp, dev := strings.TrimSpace(r.GraphFingerprint), normalizeRecipeDevice(r.Device)
	if fp == "" || dev == "" {
		return optimizationRecipeKey{}, OptimizationRecipe{}, errors.New("recipe requires graph_fingerprint and device")
	}
	stored := cloneOptimizationRecipe(r)
	stored.GraphFingerprint, stored.Device = fp, dev
	return optimizationRecipeKey{graphFingerprint: fp, device: dev}, stored, nil
}

// RecordOptimizationRecipe emits an OptimizationRecipe from a pre-rewrite
// DefineFunctionRequest, target device, and rewrite summary, keeping only rules
// registered in defaultRewriteRules so every recorded recipe is replayable.
func RecordOptimizationRecipe(req *pb.DefineFunctionRequest, device string, summary []*pb.FunctionRewriteRuleInfo) OptimizationRecipe {
	steps := make([]OptimizationStep, 0, len(summary))
	for _, info := range summary {
		if rule := info.GetRule(); info != nil && info.GetAppliedCount() > 0 && isRegisteredRewriteRule(rule) {
			steps = append(steps, OptimizationStep{Rule: rule, Enabled: true})
		}
	}
	return OptimizationRecipe{GraphFingerprint: functionGraphSignature(req), Device: normalizeRecipeDevice(device), Steps: steps}
}

// ApplyOptimizationRecipe verifies recipe against req, device, and
// defaultRewriteRules, then replays enabled passes in recipe order.
// It fails closed on invalid SSA graphs, device or fingerprint mismatches,
// unknown or unsupported rules, or unsupported step parameters.
func ApplyOptimizationRecipe(req *pb.DefineFunctionRequest, device string, recipe OptimizationRecipe) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo, error) {
	ordered, err := resolveOptimizationRecipe(req, device, recipe)
	if err != nil {
		return nil, nil, err
	}
	return applyOrderedRecipeRules(req, ordered)
}

func resolveOptimizationRecipe(req *pb.DefineFunctionRequest, device string, recipe OptimizationRecipe) ([]ssaRewriteRule, error) {
	if err := validateRecipeSSA(req, 0); err != nil {
		return nil, err
	}
	normDev, recDev := normalizeRecipeDevice(device), normalizeRecipeDevice(recipe.Device)
	if normDev == "" || recDev == "" || recDev != normDev {
		return nil, fmt.Errorf("recipe device %q does not match target device %q", recDev, normDev)
	}
	if fp := strings.TrimSpace(recipe.GraphFingerprint); fp != "" && fp != functionGraphSignature(req) {
		return nil, fmt.Errorf("recipe graph fingerprint %q does not match request", fp)
	}
	active, ordered := activeRewriteRulesForDevice(normDev, defaultRewriteRules), make([]ssaRewriteRule, 0, len(recipe.Steps))
	for _, step := range recipe.Steps {
		name := strings.TrimSpace(step.Rule)
		if !isRegisteredRewriteRule(name) {
			return nil, fmt.Errorf("unknown rewrite rule %q", name)
		}
		if !step.Enabled {
			continue
		}
		if len(step.Params) > 0 {
			return nil, fmt.Errorf("rewrite rule %q does not accept parameters", name)
		}
		idx := slices.IndexFunc(active, func(r ssaRewriteRule) bool { return r.name == name })
		if idx < 0 {
			return nil, fmt.Errorf("rewrite rule %q is not supported on device %q", name, normDev)
		}
		ordered = append(ordered, active[idx])
	}
	return ordered, nil
}

func applyOrderedRecipeRules(req *pb.DefineFunctionRequest, ordered []ssaRewriteRule) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo, error) {
	cur := req
	var summary []*pb.FunctionRewriteRuleInfo
	for _, rule := range ordered {
		next, stepSummary := rewriteDefineFunctionWithRuleSummary(cur, []ssaRewriteRule{rule})
		if len(stepSummary) == 0 {
			continue
		}
		if err := validateRecipeSSA(next, 0); err != nil {
			return nil, nil, fmt.Errorf("rule %q produced invalid SSA graph: %w", rule.name, err)
		}
		cur, summary = next, append(summary, stepSummary...)
	}
	return cur, summary, nil
}

func validateRecipeSSA(req *pb.DefineFunctionRequest, depth int) error {
	if req == nil || depth > maxSubgraphDepth || slices.Contains(req.GetBoundInputHandles(), 0) || !provenanceValid(req) {
		return errors.New("malformed DefineFunctionRequest")
	}
	if len(req.GetSlotMeta()) > 0 && len(req.GetOps()) > 0 {
		if _, ok := newSSAGraph(req); !ok {
			return errors.New("invalid SSA graph")
		}
	} else if !validWithoutSlotMeta(req) || (len(req.GetSlotMeta()) > 0 && int64(req.GetNumInputs())+int64(len(req.GetBoundInputHandles())) != int64(len(req.GetSlotMeta()))) {
		return errors.New("invalid SSA slots")
	}
	for _, op := range req.GetOps() {
		if wl := op.GetWhileLoop(); wl != nil {
			for _, sub := range []*pb.FunctionSubgraph{wl.GetCond(), wl.GetBody()} {
				if err := validateRecipeSSA(&pb.DefineFunctionRequest{NumInputs: sub.GetNumInputs(), Ops: sub.GetOps(), OutputSlots: sub.GetOutputSlots(), SlotMeta: sub.GetSlotMeta(), Provenance: req.GetProvenance()}, depth+1); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// Put stores recipe under its trimmed graph fingerprint and normalized device.
func (s *OptimizationRecipeStore) Put(recipe OptimizationRecipe) error {
	key, stored, err := normalizeStoredRecipe(recipe)
	if err != nil {
		return err
	}
	s.entries.Put(key, stored)
	return nil
}

// Get retrieves the stored recipe for graphFingerprint and device.
func (s *OptimizationRecipeStore) Get(graphFingerprint, device string) (OptimizationRecipe, bool) {
	recipe, ok := s.entries.Get(optimizationRecipeKey{graphFingerprint: strings.TrimSpace(graphFingerprint), device: normalizeRecipeDevice(device)})
	if !ok {
		return OptimizationRecipe{}, false
	}
	return cloneOptimizationRecipe(recipe), true
}

// ExportJSON serializes all stored recipes as deterministically sorted JSON.
func (s *OptimizationRecipeStore) ExportJSON() ([]byte, error) {
	recipes := slices.Collect(maps.Values(s.entries.Snapshot()))
	if recipes == nil {
		recipes = []OptimizationRecipe{}
	}
	slices.SortFunc(recipes, func(a, b OptimizationRecipe) int {
		return cmp.Or(cmp.Compare(a.Device, b.Device), cmp.Compare(a.GraphFingerprint, b.GraphFingerprint))
	})
	data, err := json.MarshalIndent(recipes, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// SaveJSON writes all stored recipes to path as deterministically sorted JSON.
func (s *OptimizationRecipeStore) SaveJSON(path string) error {
	data, err := s.ExportJSON()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return fileutil.WriteAtomic(path, data, 0o644)
}

func decodeRecipesJSON(data []byte) ([]OptimizationRecipe, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var recipes []OptimizationRecipe
	if err := dec.Decode(&recipes); err != nil {
		return nil, err
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return nil, errors.New("unexpected trailing JSON data")
	}
	return recipes, nil
}

// ParseUntrustedRecipesJSON strictly decodes exported recipe JSON into
// sanitized candidate recipes without mutating any OptimizationRecipeStore.
// It rejects unknown JSON fields and trailing data, trims rule names and graph
// fingerprints, normalizes device names, and clears claimed TokensPerSec and
// MicrosPerStep metrics.
func ParseUntrustedRecipesJSON(data []byte) ([]OptimizationRecipe, error) {
	recipes, err := decodeRecipesJSON(data)
	if err != nil {
		return nil, err
	}
	out := make([]OptimizationRecipe, len(recipes))
	for i, r := range recipes {
		sanitized := cloneOptimizationRecipe(r)
		sanitized.GraphFingerprint = strings.TrimSpace(sanitized.GraphFingerprint)
		sanitized.Device = normalizeRecipeDevice(sanitized.Device)
		for j := range sanitized.Steps {
			sanitized.Steps[j].Rule = strings.TrimSpace(sanitized.Steps[j].Rule)
		}
		sanitized.TokensPerSec = 0
		sanitized.MicrosPerStep = 0
		out[i] = sanitized
	}
	return out, nil
}

// LoadJSON strictly decodes recipes from path and validates every entry before storing them.
func (s *OptimizationRecipeStore) LoadJSON(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	recipes, err := decodeRecipesJSON(data)
	if err != nil {
		return err
	}
	staged := make(map[optimizationRecipeKey]OptimizationRecipe, len(recipes))
	for i, r := range recipes {
		key, stored, err := normalizeStoredRecipe(r)
		if err != nil {
			return fmt.Errorf("recipe %d: %w", i, err)
		}
		staged[key] = stored
	}
	for k, v := range staged {
		s.entries.Put(k, v)
	}
	return nil
}

// applyStoredOptimizationRecipe replays a stored recipe matching req and device
// when store contains one. When deferPostHostOffload is true, rules that must
// run after rewriteHostOffloads are returned to the caller instead of running
// before host offload. It fails closed and returns applied=false if store is
// nil, no entry matches, or verification/replay fails.
func applyStoredOptimizationRecipe(
	ctx context.Context, store *OptimizationRecipeStore, sessionID string,
	req *pb.DefineFunctionRequest, device string, logApplied, deferPostHostOffload bool,
) (*pb.DefineFunctionRequest, []*pb.FunctionRewriteRuleInfo, []ssaRewriteRule, bool) {
	if store == nil {
		return nil, nil, nil, false
	}
	fp := functionGraphSignature(req)
	if fp == "" {
		return nil, nil, nil, false
	}
	recipe, ok := store.Get(fp, device)
	if !ok {
		return nil, nil, nil, false
	}
	ordered, err := resolveOptimizationRecipe(req, device, recipe)
	var rewritten *pb.DefineFunctionRequest
	var summary []*pb.FunctionRewriteRuleInfo
	var post []ssaRewriteRule
	if err == nil {
		pre := ordered
		if deferPostHostOffload {
			pre, post = splitPostHostOffloadRules(ordered)
		}
		rewritten, summary, err = applyOrderedRecipeRules(req, pre)
	}
	if err != nil {
		klog.FromContext(ctx).Error(
			err,
			"Optimization recipe replay failed; falling back to default DefineFunction rewrites",
			"session_id", sessionID,
			"device", device,
			"name", req.GetName(),
			"graph_fingerprint", fp,
		)
		return nil, nil, nil, false
	}
	if logApplied {
		klog.FromContext(ctx).V(1).Info(
			"Applied stored optimization recipe to DefineFunction op graph",
			"session_id", sessionID,
			"device", device,
			"name", req.GetName(),
			"graph_fingerprint", fp,
			"applied_ops", countRewrites(summary),
		)
	}
	return rewritten, summary, post, true
}
