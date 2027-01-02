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
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	planVariantRewritten          = "rewritten"
	planVariantBaseline           = "baseline"
	planFeedbackBadThreshold      = 2
	planFeedbackSpeedMargin       = 0.05
	defaultMaxPlanFeedbackEntries = 1024
)

// planFeedbackKey scopes observed rewrite health to one accelerator class and
// canonical pre-rewrite graph structure across sessions.
type planFeedbackKey struct {
	// device identifies the normalized device type and accelerator label.
	device string
	// graphSignature hashes the pre-rewrite graph independent of session IDs and bound handles.
	graphSignature string
}

type planHandleObservation struct {
	// callCount is the last observed total call count for this function handle.
	callCount uint64
	// warmCallCount is the last observed warm call count for this function handle.
	warmCallCount uint64
	// compileStatus is the last observed compilation status for this function handle.
	compileStatus pb.FunctionCompileStatus
}

type planFeedbackEntry struct {
	// rewriteSignature identifies the rewrite rule set observed for this graph.
	rewriteSignature string
	// consecutiveBadRewrites counts consecutive BADPLAN observations for the rewritten plan.
	consecutiveBadRewrites int
	// backoffActive reports whether DefineFunction currently skips rewrites and uses baseline.
	backoffActive bool
	// backoffReason records the BADPLAN reason that activated backoff.
	backoffReason string
	// rewrittenWarmMs stores the latest observed warm mean latency in ms for the rewritten plan.
	rewrittenWarmMs float64
	// rewrittenWarmCalls stores the warm call count backing rewrittenWarmMs.
	rewrittenWarmCalls uint64
	// baselineWarmMs stores the latest observed warm mean latency in ms for the baseline plan.
	baselineWarmMs float64
	// baselineWarmCalls stores the warm call count backing baselineWarmMs.
	baselineWarmCalls uint64
	// lastUpdatedSeq orders entries for bounded LRU eviction.
	lastUpdatedSeq uint64
}

// planFeedbackController closes the loop between live FunctionPlanHealth
// observations and DefineFunction rewrite selection in Go.
type planFeedbackController struct {
	// mu guards entries, handles, and seq.
	mu sync.Mutex
	// maxEntries caps retained feedback entries; zero defaults to defaultMaxPlanFeedbackEntries.
	maxEntries int
	// seq is a monotonic counter used for LRU eviction when entries reaches limit.
	seq uint64
	// entries maps each (device, graph_signature) to its observed rewrite and baseline telemetry.
	entries map[planFeedbackKey]*planFeedbackEntry
	// handles deduplicates repeated GetSessionStats polls for active function handles.
	handles map[functionPlanKey]planHandleObservation
	// calibrator updates per-hardware LatencyCostModel parameters from valid warm timings when non-nil.
	calibrator *CostModelCalibrator
	// hotness accumulates per-function execution time for background optimization when non-nil.
	hotness *functionHotnessTracker
}

func planFeedbackDeviceKey(rs resolvedWorkerSession, accel string) string {
	dev := kernelplan.NormalizeDeviceType(rs.device)
	if dev != "" && accel != "" && accel != dev {
		return dev + ":" + accel
	}
	return cmp.Or(dev, accel, "unknown")
}

func functionGraphSignature(req *pb.DefineFunctionRequest) string {
	if req == nil {
		return ""
	}
	canonical := &pb.DefineFunctionRequest{
		NumInputs: req.GetNumInputs(), Ops: req.GetOps(), OutputSlots: req.GetOutputSlots(),
		Compile: req.GetCompile(), CompileMode: req.GetCompileMode(), SlotMeta: req.GetSlotMeta(),
	}
	data, err := (proto.MarshalOptions{Deterministic: true}).Marshal(canonical)
	if err != nil {
		return ""
	}
	h := sha256.New()
	var boundLen [8]byte
	binary.LittleEndian.PutUint64(boundLen[:], uint64(len(req.GetBoundInputHandles())))
	_, _ = h.Write(boundLen[:])
	_, _ = h.Write(data)
	return hex.EncodeToString(h.Sum(nil)[:16])
}

func rewritePlanSignature(rewrites []*pb.FunctionRewriteRuleInfo) string {
	parts := make([]string, 0, len(rewrites))
	for _, rw := range rewrites {
		if rw != nil && rw.GetRule() != "" && rw.GetAppliedCount() > 0 {
			parts = append(parts, fmt.Sprintf("%s=%d", rw.GetRule(), rw.GetAppliedCount()))
		}
	}
	return strings.Join(parts, ",")
}

func rewrittenBeatsBaseline(e *planFeedbackEntry) bool {
	return e.baselineWarmCalls >= badPlanMinWarmCalls && e.baselineWarmMs > 0 &&
		e.rewrittenWarmCalls > 0 && e.rewrittenWarmMs > 0 &&
		e.baselineWarmMs > e.rewrittenWarmMs*(1+planFeedbackSpeedMargin)
}

func (c *planFeedbackController) entryLocked(key planFeedbackKey, create bool) *planFeedbackEntry {
	if e := c.entries[key]; e != nil {
		c.seq++
		e.lastUpdatedSeq = c.seq
		return e
	}
	if !create {
		return nil
	}
	if c.entries == nil {
		c.entries = make(map[planFeedbackKey]*planFeedbackEntry)
	}
	limit := cmp.Or(c.maxEntries, defaultMaxPlanFeedbackEntries)
	for len(c.entries) >= limit {
		var oldestKey planFeedbackKey
		var oldestSeq uint64
		first := true
		for k, v := range c.entries {
			if first || v.lastUpdatedSeq < oldestSeq {
				oldestKey, oldestSeq, first = k, v.lastUpdatedSeq, false
			}
		}
		delete(c.entries, oldestKey)
	}
	c.seq++
	e := &planFeedbackEntry{lastUpdatedSeq: c.seq}
	c.entries[key] = e
	return e
}

func (c *planFeedbackController) backoffState(key planFeedbackKey, touch bool) (bool, string) {
	if key.graphSignature == "" {
		return false, ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	e := c.entries[key]
	if e == nil || !e.backoffActive {
		return false, ""
	}
	if touch {
		c.seq++
		e.lastUpdatedSeq = c.seq
	}
	return true, e.backoffReason
}

func (c *planFeedbackController) shouldBackoff(key planFeedbackKey) (bool, string) {
	return c.backoffState(key, true)
}

func (c *planFeedbackController) activeBackoff(key planFeedbackKey) (bool, string) {
	return c.backoffState(key, false)
}

func (c *planFeedbackController) observe(sessionID string, plan DefinedFunctionPlan, stats *pb.FunctionStatsInfo) {
	if sessionID == "" || stats == nil || plan.FeedbackKey.graphSignature == "" {
		return
	}
	isEagerFallback := stats.GetCompileStatus() == pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK
	if stats.GetCallCount() == 0 && stats.GetWarmCallCount() == 0 && !isEagerFallback {
		return
	}
	obs := planHandleObservation{
		callCount: stats.GetCallCount(), warmCallCount: stats.GetWarmCallCount(), compileStatus: stats.GetCompileStatus(),
	}
	hKey := functionPlanKey{sessionID: sessionID, handle: stats.GetHandle()}
	warmCalls, warmMs := stats.GetWarmCallCount(), stats.GetWarmMeanMs()
	measuredUs := warmMs * 1000.0

	c.mu.Lock()
	prev, seen := c.handles[hKey]
	if seen && (prev == obs || obs.callCount < prev.callCount || obs.warmCallCount < prev.warmCallCount) {
		c.mu.Unlock()
		return
	}
	if c.handles == nil {
		c.handles = make(map[functionPlanKey]planHandleObservation)
	}
	c.handles[hKey] = obs

	calibrator := c.calibrator
	hotness := c.hotness
	shouldCalibrate := calibrator != nil &&
		!isEagerFallback &&
		!plan.Roofline.HasDynamicLoop &&
		warmCalls >= badPlanMinWarmCalls &&
		warmCalls > prev.warmCallCount &&
		isFiniteNonNeg(measuredUs) && measuredUs > 0
	hasWarmMs := warmCalls > 0 && isFiniteNonNeg(warmMs) && warmMs > 0 && (warmCalls >= badPlanMinWarmCalls || isEagerFallback)
	c.recordFeedbackLocked(plan, stats, warmCalls, warmMs, hasWarmMs)
	c.mu.Unlock()

	if hotness != nil {
		hotness.Observe(sessionID, plan.FeedbackKey, stats)
	}
	if shouldCalibrate {
		hardwareKey := cmp.Or(plan.HardwareKey, plan.FeedbackKey.device, plan.Accelerator)
		calibrator.Observe(hardwareKey, plan.Hardware, plan.CostFeatures, measuredUs)
	}
}

func (c *planFeedbackController) recordFeedbackLocked(
	plan DefinedFunctionPlan,
	stats *pb.FunctionStatsInfo,
	warmCalls uint64,
	warmMs float64,
	hasWarmMs bool,
) {
	if plan.PlanVariant == planVariantRewritten {
		e := c.entryLocked(plan.FeedbackKey, true)
		if plan.RewriteSignature != "" && e.rewriteSignature != "" && e.rewriteSignature != plan.RewriteSignature {
			e.consecutiveBadRewrites, e.backoffActive, e.backoffReason = 0, false, ""
			e.rewrittenWarmMs, e.rewrittenWarmCalls = 0, 0
		}
		if plan.RewriteSignature != "" {
			e.rewriteSignature = plan.RewriteSignature
		}
		if hasWarmMs {
			e.rewrittenWarmMs, e.rewrittenWarmCalls = warmMs, warmCalls
		}
		if health := EvaluateFunctionPlanHealth(plan, stats); health.BadPlan {
			e.consecutiveBadRewrites++
			if e.consecutiveBadRewrites >= planFeedbackBadThreshold && !rewrittenBeatsBaseline(e) {
				e.backoffActive, e.backoffReason = true, health.Reason
			}
			return
		}
		if warmCalls >= badPlanMinWarmCalls {
			e.consecutiveBadRewrites = 0
		}
		return
	}

	e := c.entryLocked(plan.FeedbackKey, false)
	if e == nil {
		return
	}
	if hasWarmMs {
		e.baselineWarmMs, e.baselineWarmCalls = warmMs, warmCalls
	}
	if e.backoffActive && rewrittenBeatsBaseline(e) {
		e.backoffActive, e.backoffReason, e.consecutiveBadRewrites = false, "", 0
	}
}

func (c *planFeedbackController) forgetFunctions(sessionID string, handles []uint64) {
	c.mu.Lock()
	hotness := c.hotness
	for _, h := range handles {
		delete(c.handles, functionPlanKey{sessionID: sessionID, handle: h})
	}
	c.mu.Unlock()
	hotness.forgetFunctions(sessionID, handles)
}

func (c *planFeedbackController) forgetSession(sessionID string) {
	if sessionID == "" {
		return
	}
	c.mu.Lock()
	hotness := c.hotness
	for k := range c.handles {
		if k.sessionID == sessionID {
			delete(c.handles, k)
		}
	}
	c.mu.Unlock()
	hotness.forgetHandlesWhere(func(k functionPlanKey) bool { return k.sessionID == sessionID })
}

func (c *planFeedbackController) forgetSessionPrefix(prefix string) {
	if prefix == "" {
		return
	}
	c.mu.Lock()
	hotness := c.hotness
	for k := range c.handles {
		if strings.HasPrefix(k.sessionID, prefix) {
			delete(c.handles, k)
		}
	}
	c.mu.Unlock()
	hotness.forgetHandlesWhere(func(k functionPlanKey) bool { return strings.HasPrefix(k.sessionID, prefix) })
}

func (s *Server) observeSessionPlanHealth(sessionID string, fns []*pb.FunctionStatsInfo) {
	for _, fn := range fns {
		if fn == nil {
			continue
		}
		if plan, ok := s.functionPlans.Get(functionPlanKey{sessionID: sessionID, handle: fn.GetHandle()}); ok {
			s.planFeedback.observe(sessionID, plan, fn)
		}
	}
}

func (s *Server) annotateFunctionPlanStats(sessionID string, fns []*pb.FunctionStatsInfo) {
	for _, fn := range fns {
		if fn == nil {
			continue
		}
		plan, ok := s.functionPlans.Get(functionPlanKey{sessionID: sessionID, handle: fn.GetHandle()})
		if !ok {
			continue
		}
		fn.PlanVariant = plan.PlanVariant
		if plan.BackoffReason != "" {
			fn.PlanBackoffReason = plan.BackoffReason
		} else if active, reason := s.planFeedback.activeBackoff(plan.FeedbackKey); active {
			fn.PlanBackoffReason = reason
		}
	}
}
