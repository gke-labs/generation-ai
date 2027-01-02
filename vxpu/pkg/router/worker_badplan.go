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
	"fmt"
	"math"
	"net/url"
	"regexp"
	"strings"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/collections"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	badPlanIssueBaseURL         = "https://github.com/gke-labs/generation-ai/issues/new"
	badPlanMinWarmCalls         = uint64(5)
	badPlanMinPredictedMs       = 0.5
	badPlanUtilizationThreshold = 0.30
	badPlanMaxNameRunes         = 64
)

var badPlanPrivateRE = regexp.MustCompile(
	`\b(?:(?:projects|clusters)/[A-Za-z0-9_.-]+|gke_[A-Za-z0-9_-]+|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:cluster\.local|internal|localdomain)|(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?)\b`,
)

// DefinedFunctionPlan caches a DefineFunction roofline, hardware profile, graph summary, and applied rewrites.
type DefinedFunctionPlan struct {
	// Name is the human-readable function label.
	Name string
	// Accelerator is the generic accelerator or device model name.
	Accelerator string
	// HardwareKey identifies the normalized accelerator profile key used for cost model calibration.
	HardwareKey string
	// Hardware is the bandwidth and compute profile used to estimate Roofline.
	Hardware RooflineHardware
	// Roofline is the analytical roofline lower bound for the forwarded op graph.
	Roofline FunctionRoofline
	// CostFeatures summarizes the execution-cost attributes extracted from the forwarded op graph.
	CostFeatures CostFeatures
	// Rewrites lists the router rewrite rules applied to this function.
	Rewrites []*pb.FunctionRewriteRuleInfo
	// ShapeSummary summarizes input shapes, bound weights, and op count.
	ShapeSummary string
	// FeedbackKey identifies the (device, graph_signature) bucket for plan feedback.
	FeedbackKey planFeedbackKey
	// RewriteSignature identifies the applied rewrite rules, or is empty for baseline plans.
	RewriteSignature string
	// PlanVariant identifies the router-selected rewrite variant ("rewritten" or "baseline").
	PlanVariant string
	// BackoffReason records why the planner selected baseline over rewritten, if active.
	BackoffReason string
}

// FunctionPlanHealth holds the BADPLAN evaluation result for a defined function.
type FunctionPlanHealth struct {
	// Handle is the function handle within its session.
	Handle uint64
	// Name is the human-readable function label.
	Name string
	// PlanVariant is the router-selected rewrite variant ("rewritten" or "baseline").
	PlanVariant string
	// BackoffReason is the active BADPLAN backoff reason, or empty when backoff is inactive.
	BackoffReason string
	// BadPlan reports whether this function triggered a BADPLAN diagnostic.
	BadPlan bool
	// Reason is "eager_fallback", "low_roofline_utilization", or empty when healthy.
	Reason string
	// PredictedMinMs is the analytical roofline latency lower bound in milliseconds.
	PredictedMinMs float64
	// ActualWarmMs is the measured warm mean latency in milliseconds.
	ActualWarmMs float64
	// Utilization is predicted_min_ms / actual_warm_ms clamped to [0, 1].
	Utilization float64
	// UtilizationPct is Utilization expressed as a percentage in [0, 100].
	UtilizationPct float64
	// IssueTitle is the pre-populated GitHub issue title when BadPlan is true.
	IssueTitle string
	// IssueBody is the privacy-safe Markdown GitHub issue body when BadPlan is true.
	IssueBody string
	// IssueURL is the URL-encoded GitHub new-issue link when BadPlan is true.
	IssueURL string
}

type functionPlanKey struct {
	sessionID string
	handle    uint64
}

type functionPlanCache struct {
	collections.ConcurrentHashMap[functionPlanKey, DefinedFunctionPlan]
}

func (c *functionPlanCache) forgetFunctions(sessionID string, handles []uint64) {
	for _, h := range handles {
		c.Delete(functionPlanKey{sessionID: sessionID, handle: h})
	}
}

func (c *functionPlanCache) forgetSession(sessionID string) {
	if sessionID != "" {
		c.DeleteFunc(func(k functionPlanKey, _ DefinedFunctionPlan) bool { return k.sessionID == sessionID })
	}
}

func (c *functionPlanCache) forgetSessionPrefix(prefix string) {
	if prefix != "" {
		c.DeleteFunc(func(k functionPlanKey, _ DefinedFunctionPlan) bool { return strings.HasPrefix(k.sessionID, prefix) })
	}
}

func (s *Server) recordDefinedFunctionPlan(
	sessionID string,
	accel string,
	hw RooflineHardware,
	fwd *pb.DefineFunctionRequest,
	rewrites []*pb.FunctionRewriteRuleInfo,
	handle uint64,
	feedbackKey planFeedbackKey,
	planVariant string,
	backoffReason string,
) {
	if sessionID == "" || handle == 0 || fwd == nil {
		return
	}
	cloned := make([]*pb.FunctionRewriteRuleInfo, 0, len(rewrites))
	for _, rw := range rewrites {
		if rw != nil {
			cloned = append(cloned, proto.CloneOf(rw))
		}
	}
	roofline := EstimateFunctionRoofline(fwd, hw)
	s.functionPlans.Put(functionPlanKey{sessionID: sessionID, handle: handle}, DefinedFunctionPlan{
		Name: fwd.GetName(), Accelerator: accel, HardwareKey: feedbackKey.device, Hardware: hw,
		Roofline: roofline, CostFeatures: extractCostFeaturesWithRoofline(fwd, roofline),
		Rewrites: cloned, ShapeSummary: summarizeFunctionGraph(fwd),
		FeedbackKey: feedbackKey, RewriteSignature: rewritePlanSignature(cloned),
		PlanVariant: planVariant, BackoffReason: backoffReason,
	})
}

func (s *Server) resolveSessionMachine(rs resolvedWorkerSession) *machines.Machine {
	var m *machines.Machine
	if rs.endpoint != "" {
		s.mu.RLock()
		info := s.executors[rs.endpoint]
		s.mu.RUnlock()
		m = cmp.Or(info.Machine, machines.Match(info.Probe))
	}
	if m == nil && rs.deviceProperties.GetName() != "" {
		gpu := strings.TrimSpace(rs.deviceProperties.GetName())
		probe := &pb.Probe{Gpu: gpu, GpuCount: 1, GpuMemoryBytes: int64(min(rs.deviceProperties.GetTotalMemoryBytes(), math.MaxInt64))}
		if strings.TrimSpace(rs.device) != "" {
			probe.Device = kernelplan.NormalizeDeviceType(rs.device)
		}
		m = machines.Match(probe)
		if m == nil && !strings.Contains(strings.ToLower(gpu), "a100") {
			probe.GpuMemoryBytes = 0
			m = machines.Match(probe)
		}
	}
	if m == nil && s.accelerator != "" && kernelplan.NormalizeDeviceType(rs.device) != "cpu" {
		accel := strings.TrimSpace(s.accelerator)
		reqDev := ""
		if strings.TrimSpace(rs.device) != "" {
			reqDev = kernelplan.NormalizeDeviceType(rs.device)
		}
		if cand, ok := machines.Find(accel); ok && (reqDev == "" || cand.AcceleratorDevice() == reqDev) {
			m = cand
		}
		if m == nil {
			probe := &pb.Probe{Gpu: accel, GpuCount: 1, Device: reqDev}
			if spec, ok := machines.ParseAccelerator(accel); ok {
				probe.Gpu = spec.Label
				if spec.Count > 0 {
					probe.GpuCount = int32(spec.Count)
				}
				if probe.Device == "" && (spec.Device == "tpu" || spec.Device == "mps") {
					probe.Device = spec.Device
				}
				if spec.MemoryGB > 0 {
					perDeviceGB := spec.MemoryGB / float64(max(spec.Count*spec.Hosts, 1))
					probe.GpuMemoryBytes = int64(perDeviceGB * float64(gib))
				}
			}
			m = machines.Match(probe)
			if m == nil && probe.GpuMemoryBytes > 0 && !strings.Contains(strings.ToLower(probe.Gpu), "a100") {
				probe.GpuMemoryBytes = 0
				m = machines.Match(probe)
			}
		}
	}
	return m
}

func (s *Server) resolveAcceleratorMemoryBytes(rs resolvedWorkerSession) int64 {
	if kernelplan.NormalizeDeviceType(rs.device) == "cpu" {
		return 0
	}
	if mem := rs.deviceProperties.GetTotalMemoryBytes(); mem > 0 {
		return int64(min(mem, math.MaxInt64))
	}
	if m := s.resolveSessionMachine(rs); m != nil && m.GPU != nil && m.GPU.MemoryBytes > 0 {
		return m.GPU.MemoryBytes
	}
	if s.accelerator != "" {
		if spec, okSpec := machines.ParseAccelerator(s.accelerator); okSpec {
			if strings.TrimSpace(rs.device) == "" || spec.Device == kernelplan.NormalizeDeviceType(rs.device) {
				if gb, ok := machines.AcceleratorMemoryGB(s.accelerator); ok && gb > 0 {
					if totalDevices := spec.Count * spec.Hosts; totalDevices > 1 {
						gb /= float64(totalDevices)
					}
					return int64(gb * float64(gib))
				}
			}
		}
	}
	return 0
}

func (s *Server) resolveHostMemoryBytes(rs resolvedWorkerSession) int64 {
	if rs.endpoint != "" {
		s.mu.RLock()
		info := s.executors[rs.endpoint]
		s.mu.RUnlock()
		if ram := executorRAMBytes(&info); ram > 0 {
			return ram
		}
	}
	if m := s.resolveSessionMachine(rs); m != nil && m.RAMBytes > 0 {
		return m.RAMBytes
	}
	return 0
}

func (s *Server) resolveRooflineHardware(rs resolvedWorkerSession) (string, RooflineHardware) {
	m := s.resolveSessionMachine(rs)
	if m == nil {
		return cmp.Or(sanitizeBadPlanText(rs.deviceProperties.GetName(), badPlanMaxNameRunes), kernelplan.NormalizeDeviceType(rs.device), "unknown"), RooflineHardware{}
	}
	if kernelplan.NormalizeDeviceType(rs.device) == "cpu" {
		return cmp.Or(m.CPU.Model, m.Name), RooflineHardware{HBMGBps: m.CPU.MemoryBandwidthBytesPerSec / 1e9}
	}
	if m.GPU != nil && m.GPU.Name != "" {
		return m.GPU.Name, RooflineHardwareFromMachine(m)
	}
	return cmp.Or(m.CPU.Model, m.Name), RooflineHardwareFromMachine(m)
}

// EvaluateFunctionPlanHealth compares a cached DefinedFunctionPlan against live
// FunctionStatsInfo and builds a privacy-safe GitHub issue report when flagged.
func EvaluateFunctionPlanHealth(plan DefinedFunctionPlan, stats *pb.FunctionStatsInfo) FunctionPlanHealth {
	predMs := plan.Roofline.PredictedMinMs
	if !isFiniteNonNeg(predMs) {
		predMs = 0
	}
	h := FunctionPlanHealth{
		Name:           plan.Name,
		PlanVariant:    plan.PlanVariant,
		BackoffReason:  plan.BackoffReason,
		PredictedMinMs: predMs,
	}
	if stats == nil {
		return h
	}
	h.Handle, h.Name = stats.GetHandle(), cmp.Or(stats.GetName(), plan.Name)
	h.PlanVariant = cmp.Or(stats.GetPlanVariant(), h.PlanVariant)
	h.BackoffReason = cmp.Or(stats.GetPlanBackoffReason(), h.BackoffReason)
	if actualMs := stats.GetWarmMeanMs(); isFiniteNonNeg(actualMs) {
		h.ActualWarmMs = actualMs
	}
	hasUtil := predMs > 0 && h.ActualWarmMs > 0 && stats.GetWarmCallCount() > 0
	if hasUtil {
		h.Utilization = min(max(predMs/h.ActualWarmMs, 0), 1)
		h.UtilizationPct = h.Utilization * 100
	}
	switch {
	case stats.GetCompileStatus() == pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK:
		h.BadPlan, h.Reason = true, "eager_fallback"
	case !plan.Roofline.HasDynamicLoop && hasUtil &&
		stats.GetWarmCallCount() >= badPlanMinWarmCalls &&
		predMs >= badPlanMinPredictedMs &&
		h.Utilization < badPlanUtilizationThreshold:
		h.BadPlan, h.Reason = true, "low_roofline_utilization"
	}
	if h.BadPlan {
		h.IssueTitle, h.IssueBody, h.IssueURL = buildBadPlanIssue(plan, stats, h)
	}
	return h
}

// EvaluateSessionPlanHealth evaluates reported functions for sessionID against cached plans and returns flagged BADPLANs.
func (s *Server) EvaluateSessionPlanHealth(sessionID string, fns []*pb.FunctionStatsInfo) []FunctionPlanHealth {
	var flagged []FunctionPlanHealth
	for _, fn := range fns {
		if fn == nil {
			continue
		}
		plan, ok := s.functionPlans.Get(functionPlanKey{sessionID: sessionID, handle: fn.GetHandle()})
		if !ok && fn.GetCompileStatus() != pb.FunctionCompileStatus_FUNCTION_COMPILE_STATUS_EAGER_FALLBACK {
			continue
		}
		if h := EvaluateFunctionPlanHealth(plan, fn); h.BadPlan {
			flagged = append(flagged, h)
		}
	}
	return flagged
}

func buildBadPlanIssue(plan DefinedFunctionPlan, stats *pb.FunctionStatsInfo, h FunctionPlanHealth) (string, string, string) {
	fnLabel := cmp.Or(sanitizeBadPlanText(h.Name, badPlanMaxNameRunes), "unnamed_function")
	accelLabel := cmp.Or(sanitizeBadPlanText(plan.Accelerator, badPlanMaxNameRunes), "unknown")
	title := fmt.Sprintf("BADPLAN: %s at %.1f%% roofline on %s (%.2f ms vs %.2f ms min)",
		fnLabel, h.UtilizationPct, accelLabel, h.ActualWarmMs, h.PredictedMinMs)
	if h.Reason == "eager_fallback" {
		title = fmt.Sprintf("BADPLAN: %s eager fallback on %s", fnLabel, accelLabel)
	}
	var b strings.Builder
	line := func(f string, args ...any) { fmt.Fprintln(&b, fmt.Sprintf(f, args...)) }
	fmt.Fprintln(&b, "## BADPLAN Diagnostic")
	fmt.Fprintln(&b)
	line("- **Reason:** `%s`", h.Reason)
	line("- **Function:** `%s`", fnLabel)
	line("- **Accelerator:** %s", formatAcceleratorProfile(accelLabel, plan.Hardware))
	statusLine := fmt.Sprintf("`%s`", strings.TrimPrefix(stats.GetCompileStatus().String(), "FUNCTION_COMPILE_STATUS_"))
	if backend := sanitizeBadPlanText(stats.GetCompileBackend(), badPlanMaxNameRunes); backend != "" {
		statusLine += fmt.Sprintf(" (backend: `%s`)", backend)
	}
	line("- **compile_status:** %s", statusLine)
	if compileErr := sanitizeBadPlanText(stats.GetCompileError(), maxCompileErrorRunes); compileErr != "" {
		line("- **compile_error:** `%s`", compileErr)
	}
	if h.PredictedMinMs > 0 {
		line("- **predicted_min_ms:** %.3f ms (`%s`, %.2f MB HBM, %.3f GFLOP)",
			h.PredictedMinMs, cmp.Or(string(plan.Roofline.Bottleneck), "unknown"),
			float64(plan.Roofline.HBMBytes)/1e6, plan.Roofline.FLOPs/1e9)
	}
	if stats.GetWarmCallCount() > 0 && h.ActualWarmMs > 0 {
		line("- **actual_warm_ms:** %.3f ms (%d warm calls)", h.ActualWarmMs, stats.GetWarmCallCount())
		if h.PredictedMinMs > 0 {
			line("- **roofline_utilization_pct:** %.1f%%", h.UtilizationPct)
		}
	}
	var rwParts []string
	for _, rw := range plan.Rewrites {
		if rw != nil && rw.GetRule() != "" {
			rwParts = append(rwParts, fmt.Sprintf("`%s` (x%d)", sanitizeBadPlanText(rw.GetRule(), badPlanMaxNameRunes), rw.GetAppliedCount()))
		}
	}
	line("- **Applied rewrites:** %s", cmp.Or(strings.Join(rwParts, ", "), "none"))
	if plan.ShapeSummary != "" {
		line("- **Shapes & ops:** `%s`", plan.ShapeSummary)
	}
	body := b.String()
	return title, body, badPlanIssueBaseURL + "?labels=BADPLAN&title=" + url.QueryEscape(title) + "&body=" + url.QueryEscape(body)
}

func formatAcceleratorProfile(accel string, hw RooflineHardware) string {
	var specs []string
	for _, s := range []struct {
		v float64
		f string
	}{{hw.HBMGBps, "%.0f GB/s HBM"}, {hw.BF16TFLOPS, "%.0f TFLOPS BF16"}, {hw.FP8TFLOPS, "%.0f TFLOPS FP8"}} {
		if s.v > 0 {
			specs = append(specs, fmt.Sprintf(s.f, s.v))
		}
	}
	if len(specs) == 0 {
		return accel
	}
	return fmt.Sprintf("%s (%s)", accel, strings.Join(specs, ", "))
}

func sanitizeBadPlanText(raw string, maxRunes int) string {
	s := badPlanPrivateRE.ReplaceAllString(raw, "<redacted>")
	return strings.ReplaceAll(truncateCompileError(s, maxRunes), "`", "'")
}

func summarizeFunctionGraph(req *pb.DefineFunctionRequest) string {
	var parts []string
	if nIn := int(req.GetNumInputs()); nIn > 0 {
		var shapes []string
		for i := range min(nIn, 4) {
			if m := slotMetaAt(req.GetSlotMeta(), uint32(i)); m != nil && m.GetDtype() != "" {
				shapes = append(shapes, strings.TrimSpace(m.GetDtype())+strings.ReplaceAll(fmt.Sprint(m.GetShape()), " ", ","))
			}
		}
		if nIn > 4 {
			shapes = append(shapes, fmt.Sprintf("+%d more", nIn-4))
		}
		if len(shapes) > 0 {
			parts = append(parts, "inputs=["+strings.Join(shapes, ", ")+"]")
		}
	}
	if n := len(req.GetBoundInputHandles()); n > 0 {
		parts = append(parts, fmt.Sprintf("bound_weights=%d", n))
	}
	if n := len(req.GetOps()); n > 0 {
		parts = append(parts, fmt.Sprintf("ops=%d", n))
	}
	return strings.Join(parts, "; ")
}
