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
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"html/template"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

//go:embed mgmtui/model.html
var mgmtModelHTML string

var mgmtModelTemplate = template.Must(template.New("mgmt-model").Funcs(template.FuncMap{
	"shortHash":        shortHash,
	"phaseClass":       phaseClass,
	"phaseLabel":       phaseLabel,
	"joinStrings":      strings.Join,
	"formatBytesGB":    formatBytesGB,
	"formatMiB":        formatMiB,
	"formatNum":        formatCompactFloat,
	"formatUSD":        formatUSD,
	"estimateDevice":   estimateDevice,
	"instanceDevice":   instanceDevice,
	"deviceBadgeLabel": deviceBadgeLabel,
	"deviceBadgeClass": deviceBadgeClass,
	"hardwareLabel":    hardwareSummaryLabel,
}).Parse(mgmtModelHTML))

// ModelSlug returns a deterministic, URL-safe, static-site-safe directory and
// route slug for a model identifier. The slug contains only lowercase ASCII
// letters, digits, and hyphens, starts with an alphanumeric character (never
// "." or "_"), and fits within maxSafeSegmentLen bytes so it is safe on GitHub
// Pages and subpath hosting.
func ModelSlug(model string) string {
	var b strings.Builder
	prevHyphen := true
	for i := 0; i < len(model); i++ {
		c := model[i]
		switch {
		case c >= 'A' && c <= 'Z':
			b.WriteByte(c + ('a' - 'A'))
			prevHyphen = false
		case (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'):
			b.WriteByte(c)
			prevHyphen = false
		default:
			if !prevHyphen {
				b.WriteByte('-')
				prevHyphen = true
			}
		}
	}
	slug := strings.Trim(b.String(), "-")
	if slug == "" {
		return "model-" + shortKeyHash(model)
	}
	if len(slug) > maxSafeSegmentLen {
		prefix := strings.TrimRight(slug[:maxSafeSegmentLen-9], "-")
		if prefix == "" {
			prefix = "model"
		}
		return prefix + "-" + shortKeyHash(model)
	}
	return slug
}

func shortKeyHash(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:4])
}

// assignModelSlugs maps each unique non-empty model name to a deterministic,
// collision-free ModelSlug. When two distinct model names normalize to the same
// base slug, each receives a stable short hash suffix derived from its raw name.
func assignModelSlugs(names []string) map[string]string {
	unique := make([]string, 0, len(names))
	seen := make(map[string]bool, len(names))
	for _, name := range names {
		if name == "" || seen[name] {
			continue
		}
		seen[name] = true
		unique = append(unique, name)
	}
	slices.Sort(unique)

	baseCounts := make(map[string]int, len(unique))
	bases := make(map[string]string, len(unique))
	for _, name := range unique {
		base := ModelSlug(name)
		bases[name] = base
		baseCounts[base]++
	}

	out := make(map[string]string, len(unique))
	for _, name := range unique {
		base := bases[name]
		if baseCounts[base] == 1 {
			out[name] = base
			continue
		}
		prefix := base
		if len(prefix) > maxSafeSegmentLen-9 {
			prefix = strings.TrimRight(prefix[:maxSafeSegmentLen-9], "-")
		}
		if prefix == "" {
			prefix = "model"
		}
		out[name] = prefix + "-" + shortKeyHash(name)
	}
	return out
}

type modelRenderOptions struct {
	// HomeHref is the link back to the Models & Active Executors home page.
	HomeHref string
	// ModelJSONHref is the relative static link to model.json in static mode.
	ModelJSONHref string
	// Static holds read-only snapshot metadata in static export mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// InstanceHref builds the link to an instance's plan or estimates page and optional JSON link.
	InstanceHref func(key, page string) (string, string)
	// PlanHref builds the link to a catalog machine's hardware-specific execution plan page.
	PlanHref func(machine string) string
}

type modelEstimateRow struct {
	// Estimate is the catalog hardware estimate row.
	Estimate *pb.HardwareEstimate
	// Measured lists measured decode observations matched to this hardware profile.
	Measured []*pb.MeasuredHardwarePoint
	// PlanHref links to this machine's hardware-specific execution plan page.
	PlanHref string
}

type modelHiddenEstimateRow struct {
	// Estimate is the hidden catalog hardware estimate row.
	Estimate *pb.HardwareEstimate
	// Family is the catalog instance family identifier for Estimate.
	Family string
	// Kind is either "infeasible" or "dominated".
	Kind string
	// DominatedBy is the dominating sibling machine name when Kind is "dominated".
	DominatedBy string
	// Reason explains why this machine is hidden by default.
	Reason string
	// PlanHref links to this machine's hardware-specific execution plan page.
	PlanHref string
}

type modelBenchmarkModeRow struct {
	// Mode is the raw benchmark mode result.
	Mode *pb.BenchmarkModeResult
	// PercentOfPredicted is this mode's throughput as a percentage of the matched catalog machine's prediction, or 0 when unavailable.
	PercentOfPredicted float64
}

type modelBenchmarkCard struct {
	// Summary is the underlying BenchmarkSummary protobuf.
	Summary *pb.BenchmarkSummary
	// ResolvedMachine is the matched catalog machine name (such as "g2-standard-8"), when known.
	ResolvedMachine string
	// PlanHref links to ResolvedMachine's hardware-specific execution plan page, when available.
	PlanHref string
	// PredictedTokPerSec is the planner's predicted throughput on ResolvedMachine, or 0 when unavailable.
	PredictedTokPerSec float64
	// PredictedMsPerToken is the planner's predicted latency on ResolvedMachine, or 0 when unavailable.
	PredictedMsPerToken float64
	// Modes lists each benchmark mode paired with its percentage of predicted throughput.
	Modes []modelBenchmarkModeRow
}

type modelPageView struct {
	// Detail is the ModelDetail protobuf payload backing this page.
	Detail *pb.ModelDetail
	// HomeHref links back to the Models & Active Executors home page.
	HomeHref string
	// ModelJSONHref links to model.json in static snapshots.
	ModelJSONHref string
	// Static holds read-only snapshot metadata in static export mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// TotalBytes is DenseBytes + ExpertBytes.
	TotalBytes int64
	// BestMeasuredTokPerSec is the highest measured decode throughput across benchmarks and live executors.
	BestMeasuredTokPerSec float64
	// BestMeasuredLabel describes the source of BestMeasuredTokPerSec.
	BestMeasuredLabel string
	// FeasibleCount is the number of catalog machines that fit the model.
	FeasibleCount int
	// Chart holds the precomputed inline SVG chart for the visible machines (with measured overlays when present).
	Chart *estimatesChart
	// EstimateRows pairs each visible catalog hardware estimate with any measured points for that machine.
	EstimateRows []modelEstimateRow
	// HiddenEstimateRows lists infeasible and intra-family dominated catalog machines behind a collapsible toggle.
	HiddenEstimateRows []modelHiddenEstimateRow
	// HiddenInfeasibleCount is the number of hidden machines that cannot fit the model.
	HiddenInfeasibleCount int
	// HiddenDominatedCount is the number of hidden machines dominated by a smaller sibling in the same family.
	HiddenDominatedCount int
	// BenchmarkCards holds benchmark summaries enriched with predicted comparison context.
	BenchmarkCards []modelBenchmarkCard
	// Instances lists the filtered active executors serving this model with resolved links.
	Instances []mgmtIndexInstance
}

func (s *Server) handleMgmtModelDetail(w http.ResponseWriter, r *http.Request) {
	slug := r.PathValue("slug")
	detail, ok := s.modelDetailBySlug(r.Context(), slug)
	if !ok {
		http.Error(w, fmt.Sprintf("model %q not found", slug), http.StatusNotFound)
		return
	}
	if acceptsJSON(r) {
		writeProtoJSON(w, r, detail)
		return
	}
	htmlBytes, err := RenderModelDetailHTML(detail)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render model detail HTML", "slug", slug)
		http.Error(w, "failed to render model detail", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write model detail response", "slug", slug, "error", err)
	}
}

func (s *Server) modelDetailBySlug(ctx context.Context, slug string) (*pb.ModelDetail, bool) {
	return s.modelDetailFromStatus(ctx, s.fleetStatus(ctx), slug)
}

func (s *Server) modelDetailFromStatus(ctx context.Context, st *pb.RouterStatus, slug string) (*pb.ModelDetail, bool) {
	var matchedModel string
	for _, m := range st.GetModels() {
		if m.GetSlug() == slug {
			matchedModel = m.GetModel()
			break
		}
	}
	if matchedModel == "" {
		return nil, false
	}

	est := s.bestLiveEstimatesForModel(ctx, matchedModel, st.GetInstances())
	return buildModelDetail(matchedModel, slug, st.GetModels(), st.GetInstances(), est, nil), true
}

func (s *Server) bestLiveEstimatesForModel(ctx context.Context, modelName string, instances []*pb.FleetInstance) *pb.InstanceEstimates {
	log := klog.FromContext(ctx)
	var fallbackKey string
	for _, inst := range instances {
		if inst.GetModel() != modelName || !inst.GetHasEstimates() {
			continue
		}
		if inst.GetPhase() == pb.InstancePhase_INSTANCE_PHASE_PASSED {
			e, _, err := s.instanceEstimates(inst.GetKey())
			if err != nil {
				log.V(2).Info("Skipping passing instance estimates for model detail", "key", inst.GetKey(), "model", modelName, "error", err)
				continue
			}
			return e
		}
		if fallbackKey == "" {
			fallbackKey = inst.GetKey()
		}
	}
	if fallbackKey == "" {
		return nil
	}
	e, _, err := s.instanceEstimates(fallbackKey)
	if err != nil {
		log.V(2).Info("Skipping fallback instance estimates for model detail", "key", fallbackKey, "model", modelName, "error", err)
		return nil
	}
	return e
}

func buildModelDetail(
	modelName, slug string,
	models []*pb.FleetModel,
	instances []*pb.FleetInstance,
	est *pb.InstanceEstimates,
	benchmarks []*pb.BenchmarkSummary,
) *pb.ModelDetail {
	detail := &pb.ModelDetail{
		Model: modelName,
		Slug:  slug,
	}
	applyModelMetadata(detail, models)
	applyModelInstances(detail, instances)
	applyModelEstimates(detail, est)
	detail.ActiveHardware = summarizeModelHardware(detail.Instances, detail.Estimates)
	markActiveHardwareEstimates(detail)
	applyModelBenchmarks(detail, benchmarks)
	detail.Measured = buildMeasuredHardwarePoints(detail)
	return detail
}

func applyModelMetadata(detail *pb.ModelDetail, models []*pb.FleetModel) {
	for _, m := range models {
		if m.GetModel() != detail.Model {
			continue
		}
		if detail.Commit == "" && m.GetCommit() != "" {
			detail.Commit = m.GetCommit()
		}
		if detail.Artifact == "" && m.GetArtifact() != "" {
			detail.Artifact = m.GetArtifact()
		}
		if detail.DenseBytes == 0 && m.GetDenseBytes() > 0 {
			detail.DenseBytes = m.GetDenseBytes()
		}
		if detail.ExpertBytes == 0 && m.GetExpertBytes() > 0 {
			detail.ExpertBytes = m.GetExpertBytes()
		}
		if detail.ActiveDecodeBytes == 0 && m.GetActiveDecodeBytes() > 0 {
			detail.ActiveDecodeBytes = m.GetActiveDecodeBytes()
		}
	}
}

func applyModelInstances(detail *pb.ModelDetail, instances []*pb.FleetInstance) {
	for _, inst := range instances {
		if inst.GetModel() != detail.Model {
			continue
		}
		cp := proto.CloneOf(inst)
		if cp.ModelSlug == "" {
			cp.ModelSlug = detail.Slug
		}
		if cp.Device == "" {
			cp.Device = instanceDevice(cp)
		}
		detail.Instances = append(detail.Instances, cp)
		if detail.Artifact == "" && cp.GetArtifact() != "" {
			detail.Artifact = cp.GetArtifact()
		}
	}
}

func applyModelEstimates(detail *pb.ModelDetail, est *pb.InstanceEstimates) {
	if est == nil {
		return
	}
	if detail.Artifact == "" && est.GetArtifact() != "" {
		detail.Artifact = est.GetArtifact()
	}
	if est.GetDenseBytes() > 0 {
		detail.DenseBytes = est.GetDenseBytes()
	}
	if est.GetExpertBytes() > 0 {
		detail.ExpertBytes = est.GetExpertBytes()
	}
	if est.GetActiveDecodeBytes() > 0 {
		detail.ActiveDecodeBytes = est.GetActiveDecodeBytes()
	}
	for _, e := range est.GetEstimates() {
		cp := proto.CloneOf(e)
		if cp.AcceleratorDevice == "" {
			cp.AcceleratorDevice = estimateDevice(cp)
		}
		detail.Estimates = append(detail.Estimates, cp)
	}
}

func markActiveHardwareEstimates(detail *pb.ModelDetail) {
	if len(detail.GetInstances()) == 0 {
		return
	}
	activeMachines := make(map[string]bool, len(detail.GetActiveHardware()))
	for _, hw := range detail.GetActiveHardware() {
		if hw.GetMachine() != "" {
			activeMachines[hw.GetMachine()] = true
		}
	}
	for _, e := range detail.GetEstimates() {
		e.IsCurrent = activeMachines[e.GetMachine()]
	}
}

func modelDetailHasActiveMachine(detail *pb.ModelDetail, machine string) bool {
	if detail == nil || machine == "" {
		return false
	}
	for _, hw := range detail.GetActiveHardware() {
		if hw.GetMachine() == machine {
			return true
		}
	}
	for _, e := range detail.GetEstimates() {
		if e.GetMachine() == machine && e.GetIsCurrent() {
			return true
		}
	}
	return false
}

// summarizeModelHardware groups active executor instances for one model by
// hardware profile (matched catalog machine or probed machine kind), preserving
// per-hardware executor counts and best live decode throughput.
func summarizeModelHardware(instances []*pb.FleetInstance, estimates []*pb.HardwareEstimate) []*pb.ModelHardwareSummary {
	if len(instances) == 0 {
		return nil
	}
	byKey := make(map[string]*pb.ModelHardwareSummary)
	for _, inst := range instances {
		if inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED {
			continue
		}
		machine := strings.TrimSpace(inst.GetMachine())
		machineKind := strings.TrimSpace(inst.GetMachineKind())
		if machine == "" && machineKind != "" && len(estimates) > 0 {
			machine = matchCatalogMachineByKind(machineKind, estimates)
		}
		accelerator := strings.TrimSpace(inst.GetAccelerator())
		device := instanceDevice(inst)
		if machine != "" {
			if m, ok := machines.Find(machine); ok {
				if accelerator == "" {
					accelerator = catalogMachineAccelerator(m)
				}
				if device == "" {
					device = m.AcceleratorDevice()
				}
			}
		}
		groupKey := hardwareSummaryGroupKey(machine, machineKind, accelerator)
		summary, ok := byKey[groupKey]
		if !ok {
			summary = &pb.ModelHardwareSummary{
				Machine:     machine,
				MachineKind: machineKind,
				Accelerator: accelerator,
				Device:      device,
			}
			byKey[groupKey] = summary
		} else {
			if summary.MachineKind == "" && machineKind != "" {
				summary.MachineKind = machineKind
			}
			if summary.Accelerator == "" && accelerator != "" {
				summary.Accelerator = accelerator
			}
			if summary.Device == "" && device != "" {
				summary.Device = device
			}
		}
		summary.ExecutorCount++
		if inst.GetMeasuredTokPerSec() > summary.BestMeasuredTokPerSec {
			summary.BestMeasuredTokPerSec = inst.GetMeasuredTokPerSec()
			summary.BestMeasuredMsPerToken = inst.GetMeasuredMsPerToken()
		}
	}

	out := make([]*pb.ModelHardwareSummary, 0, len(byKey))
	for _, summary := range byKey {
		out = append(out, summary)
	}
	slices.SortFunc(out, func(a, b *pb.ModelHardwareSummary) int {
		return cmp.Or(
			cmp.Compare(deviceSortRank(a.GetDevice()), deviceSortRank(b.GetDevice())),
			cmp.Compare(a.GetMachine(), b.GetMachine()),
			cmp.Compare(a.GetMachineKind(), b.GetMachineKind()),
			cmp.Compare(a.GetAccelerator(), b.GetAccelerator()),
		)
	})
	return out
}

func hardwareSummaryGroupKey(machine, machineKind, accelerator string) string {
	switch {
	case machine != "":
		return "machine:" + machine
	case machineKind != "":
		return "kind:" + strings.ToLower(machineKind)
	case accelerator != "":
		return "accel:" + strings.ToLower(accelerator)
	default:
		return "unknown"
	}
}

func deviceSortRank(dev string) int {
	switch strings.ToLower(strings.TrimSpace(dev)) {
	case "cuda":
		return 0
	case "tpu":
		return 1
	case "cpu":
		return 2
	default:
		return 3
	}
}

func deviceFromMachineKind(kind string) string {
	lower := strings.ToLower(strings.TrimSpace(kind))
	switch {
	case strings.HasPrefix(lower, "tpu:"):
		return "tpu"
	case strings.HasPrefix(lower, "mps:"):
		return "mps"
	case strings.HasPrefix(lower, "gpu:"):
		return "cuda"
	case strings.HasPrefix(lower, "cpu:"):
		return "cpu"
	default:
		return ""
	}
}

func estimateDevice(e *pb.HardwareEstimate) string {
	if e == nil {
		return ""
	}
	if dev := strings.ToLower(strings.TrimSpace(e.GetAcceleratorDevice())); dev != "" {
		return dev
	}
	if e.GetMachine() != "" {
		if m, ok := machines.Find(e.GetMachine()); ok {
			return m.AcceleratorDevice()
		}
	}
	if strings.Contains(strings.ToLower(e.GetAccelerator()), "tpu") {
		return "tpu"
	}
	if e.GetIsGpu() {
		return "cuda"
	}
	return "cpu"
}

func instanceDevice(inst *pb.FleetInstance) string {
	if inst == nil {
		return ""
	}
	if dev := strings.ToLower(strings.TrimSpace(inst.GetDevice())); dev != "" {
		return dev
	}
	if inst.GetMachine() != "" {
		if m, ok := machines.Find(inst.GetMachine()); ok {
			return m.AcceleratorDevice()
		}
	}
	if dev := deviceFromMachineKind(inst.GetMachineKind()); dev != "" {
		return dev
	}
	if strings.Contains(strings.ToLower(inst.GetAccelerator()), "tpu") {
		return "tpu"
	}
	return ""
}

func deviceBadgeLabel(dev string) string {
	switch strings.ToLower(strings.TrimSpace(dev)) {
	case "cuda":
		return "GPU"
	case "tpu":
		return "TPU"
	case "mps":
		return "MPS"
	case "cpu":
		return "CPU"
	default:
		return ""
	}
}

func deviceBadgeClass(dev string) string {
	switch strings.ToLower(strings.TrimSpace(dev)) {
	case "cuda", "mps":
		return "badge-gpu"
	case "tpu":
		return "badge-tpu"
	case "cpu":
		return "badge-cpu"
	default:
		return ""
	}
}

func hardwareSummaryLabel(hw *pb.ModelHardwareSummary) string {
	if hw == nil {
		return ""
	}
	if hw.GetMachine() != "" {
		return hw.GetMachine()
	}
	if hw.GetAccelerator() != "" {
		return hw.GetAccelerator()
	}
	if hw.GetMachineKind() != "" {
		return hw.GetMachineKind()
	}
	return "unknown"
}

func applyModelBenchmarks(detail *pb.ModelDetail, benchmarks []*pb.BenchmarkSummary) {
	for _, b := range benchmarks {
		if b.GetModel() != detail.Model {
			continue
		}
		cp := proto.CloneOf(b)
		if detail.ActiveDecodeBytes == 0 && cp.GetActiveBytesPerToken() > 0 {
			detail.ActiveDecodeBytes = cp.GetActiveBytesPerToken()
		}
		detail.Benchmarks = append(detail.Benchmarks, cp)
	}
}

// resolveBenchmarkMachine determines which catalog machine name (such as
// "g2-standard-8" or "ct6e-standard-1t") corresponds to a benchmark summary,
// checking explicit machine fields, active model instances, and hardware
// estimate specs in order.
func resolveBenchmarkMachine(bench *pb.BenchmarkSummary, estimates []*pb.HardwareEstimate, instances []*pb.FleetInstance) string {
	if m := strings.TrimSpace(bench.GetMachine()); m != "" {
		return m
	}
	kind := strings.TrimSpace(bench.GetMachineKind())
	var matchedMachine string
	for _, inst := range instances {
		if inst.GetMachine() == "" {
			continue
		}
		if kind == "" || strings.EqualFold(inst.GetMachineKind(), kind) {
			if matchedMachine == "" {
				matchedMachine = inst.GetMachine()
			} else if matchedMachine != inst.GetMachine() {
				return ""
			}
		}
	}
	if matchedMachine != "" {
		return matchedMachine
	}
	return matchCatalogMachineByKind(kind, estimates)
}

func matchCatalogMachineByKind(kind string, estimates []*pb.HardwareEstimate) string {
	lowerKind := strings.ToLower(strings.TrimSpace(kind))
	if lowerKind == "" {
		var current string
		for _, e := range estimates {
			if !e.GetIsCurrent() {
				continue
			}
			if current == "" {
				current = e.GetMachine()
			} else if current != e.GetMachine() {
				return ""
			}
		}
		return current
	}
	if strings.HasPrefix(lowerKind, "gpu:") {
		return matchCatalogAcceleratorMachine(strings.TrimPrefix(lowerKind, "gpu:"), "cuda", estimates)
	}
	if strings.HasPrefix(lowerKind, "tpu:") {
		return matchCatalogAcceleratorMachine(strings.TrimPrefix(lowerKind, "tpu:"), "tpu", estimates)
	}
	if strings.HasPrefix(lowerKind, "cpu:") {
		var current string
		for _, e := range estimates {
			if e.GetIsCurrent() && estimateDevice(e) == "cpu" {
				if current == "" {
					current = e.GetMachine()
				} else if current != e.GetMachine() {
					return ""
				}
			}
		}
		return current
	}
	return ""
}

func matchCatalogAcceleratorMachine(rawAccel, device string, estimates []*pb.HardwareEstimate) string {
	accelName := machines.NormalizeCardName(rawAccel)
	if accelName == "" {
		return ""
	}
	var current string
	for _, e := range estimates {
		if !e.GetIsCurrent() || estimateDevice(e) != device {
			continue
		}
		if !strings.Contains(strings.ToLower(e.GetAccelerator()), accelName) {
			continue
		}
		if current == "" {
			current = e.GetMachine()
		} else if current != e.GetMachine() {
			return ""
		}
	}
	if current != "" {
		return current
	}
	var best *pb.HardwareEstimate
	for _, e := range estimates {
		if estimateDevice(e) != device || !strings.Contains(strings.ToLower(e.GetAccelerator()), accelName) {
			continue
		}
		if best == nil || isBetterGPUFallback(e, best) {
			best = e
		}
	}
	if best != nil {
		return best.GetMachine()
	}
	return ""
}

func isBetterGPUFallback(cand, best *pb.HardwareEstimate) bool {
	if cand.GetFits() != best.GetFits() {
		return cand.GetFits()
	}
	if cand.GetGpuCount() != best.GetGpuCount() {
		return cand.GetGpuCount() < best.GetGpuCount()
	}
	return cand.GetMachine() < best.GetMachine()
}

func isSpeculativeMode(m *pb.BenchmarkModeResult) bool {
	return m.GetSpeculationDepth() > 0 || strings.Contains(strings.ToLower(m.GetName()), "speculative")
}

func selectOverlayBenchmarkModes(modes []*pb.BenchmarkModeResult) []*pb.BenchmarkModeResult {
	var selected []*pb.BenchmarkModeResult
	for _, m := range modes {
		if m.GetTokPerSec() <= 0 {
			continue
		}
		if isOptimizedBenchmarkMode(m.GetName()) || isSpeculativeMode(m) {
			selected = append(selected, m)
		}
	}
	if len(selected) > 0 {
		return selected
	}
	// Fall back to the highest-throughput mode if neither Optimized nor Speculative is present.
	var best *pb.BenchmarkModeResult
	for _, m := range modes {
		if m.GetTokPerSec() <= 0 {
			continue
		}
		if best == nil || m.GetTokPerSec() > best.GetTokPerSec() {
			best = m
		}
	}
	if best != nil {
		return []*pb.BenchmarkModeResult{best}
	}
	return nil
}

func buildMeasuredHardwarePoints(detail *pb.ModelDetail) []*pb.MeasuredHardwarePoint {
	estByMachine := make(map[string]*pb.HardwareEstimate, len(detail.GetEstimates()))
	for _, e := range detail.GetEstimates() {
		estByMachine[e.GetMachine()] = e
	}

	type machinePlanKey struct {
		machine  string
		planHash string
	}
	benchPlanHashes := make(map[machinePlanKey]bool)
	var points []*pb.MeasuredHardwarePoint
	for _, bench := range detail.GetBenchmarks() {
		machine := resolveBenchmarkMachine(bench, detail.GetEstimates(), detail.GetInstances())
		est := estByMachine[machine]
		device := measuredDevice(machine, bench.GetMachineKind(), est)
		for _, m := range bench.GetModes() {
			if m.GetPlanHash() != "" {
				benchPlanHashes[machinePlanKey{machine: machine, planHash: m.GetPlanHash()}] = true
			}
		}
		for _, m := range selectOverlayBenchmarkModes(bench.GetModes()) {
			points = append(points, &pb.MeasuredHardwarePoint{
				Label:              m.GetName(),
				Source:             "benchmark",
				Machine:            machine,
				MachineKind:        bench.GetMachineKind(),
				Device:             device,
				TokPerSec:          m.GetTokPerSec(),
				MsPerToken:         m.GetMsPerToken(),
				PercentOfPredicted: percentOfPredicted(m.GetTokPerSec(), est),
				PercentOfFloor:     m.GetPercentOfFloor(),
				IsSpeculative:      isSpeculativeMode(m),
			})
		}
	}

	for _, inst := range detail.GetInstances() {
		if inst.GetMeasuredTokPerSec() <= 0 {
			continue
		}
		machine := inst.GetMachine()
		if machine == "" {
			machine = matchCatalogMachineByKind(inst.GetMachineKind(), detail.GetEstimates())
		}
		if inst.GetPlanHash() != "" && benchPlanHashes[machinePlanKey{machine: machine, planHash: inst.GetPlanHash()}] {
			continue
		}
		est := estByMachine[machine]
		device := instanceDevice(inst)
		if device == "" {
			device = measuredDevice(machine, inst.GetMachineKind(), est)
		}
		points = append(points, &pb.MeasuredHardwarePoint{
			Label:              fmt.Sprintf("Live executor (%s)", shortHash(inst.GetKey())),
			Source:             "live",
			Machine:            machine,
			MachineKind:        inst.GetMachineKind(),
			Device:             device,
			InstanceKey:        inst.GetKey(),
			TokPerSec:          inst.GetMeasuredTokPerSec(),
			MsPerToken:         inst.GetMeasuredMsPerToken(),
			PercentOfPredicted: percentOfPredicted(inst.GetMeasuredTokPerSec(), est),
		})
	}
	return points
}

func measuredDevice(machine, machineKind string, est *pb.HardwareEstimate) string {
	if est != nil {
		if dev := estimateDevice(est); dev != "" {
			return dev
		}
	}
	if machine != "" {
		if m, ok := machines.Find(machine); ok {
			return m.AcceleratorDevice()
		}
	}
	return deviceFromMachineKind(machineKind)
}

func percentOfPredicted(tokPerSec float64, est *pb.HardwareEstimate) float64 {
	if est == nil || !est.GetFits() || est.GetTokensPerSec() <= 0 || tokPerSec <= 0 {
		return 0
	}
	return 100.0 * tokPerSec / est.GetTokensPerSec()
}

// RenderModelDetailHTML renders a ModelDetail payload as a self-contained HTML
// page with predicted hardware benchmarks, measured-vs-predicted overlays,
// benchmark summaries, and active executors for the model.
func RenderModelDetailHTML(detail *pb.ModelDetail) ([]byte, error) {
	slug := detail.GetSlug()
	return renderModelDetailHTML(detail, modelRenderOptions{
		HomeHref: "/",
		InstanceHref: func(key, page string) (string, string) {
			return "/instances/" + url.PathEscape(key) + "/" + page, ""
		},
		PlanHref: func(machine string) string {
			if slug == "" || machine == "" {
				return ""
			}
			return "/models/" + url.PathEscape(slug) + "/plans/" + url.PathEscape(machine)
		},
	})
}

func renderModelDetailHTML(detail *pb.ModelDetail, opts modelRenderOptions) ([]byte, error) {
	estByMachine := make(map[string]*pb.HardwareEstimate, len(detail.GetEstimates()))
	feasibleCount := 0
	for _, e := range detail.GetEstimates() {
		estByMachine[e.GetMachine()] = e
		if e.GetFits() {
			feasibleCount++
		}
	}

	filtered := filterHardwareEstimates(detail.GetEstimates(), detail.GetMeasured(), detail.GetInstances())
	estimateRows, hiddenRows := buildModelEstimateRows(filtered, detail.GetMeasured(), opts.PlanHref)
	cards, bestTok, bestLabel := buildModelBenchmarkCards(detail, estByMachine, opts.PlanHref)
	instances, liveBestTok, liveBestHW := buildModelInstanceRows(detail, opts)
	if liveBestTok > bestTok {
		bestTok = liveBestTok
		if liveBestHW != "" {
			bestLabel = "live executor · " + liveBestHW
		} else {
			bestLabel = "live executor"
		}
	}

	view := modelPageView{
		Detail:                detail,
		HomeHref:              opts.HomeHref,
		ModelJSONHref:         opts.ModelJSONHref,
		Static:                opts.Static,
		TotalBytes:            detail.GetDenseBytes() + detail.GetExpertBytes(),
		BestMeasuredTokPerSec: bestTok,
		BestMeasuredLabel:     bestLabel,
		FeasibleCount:         feasibleCount,
		Chart:                 buildEstimatesChartWithLinks(filtered.Visible, detail.GetMeasured(), opts.PlanHref),
		EstimateRows:          estimateRows,
		HiddenEstimateRows:    hiddenRows,
		HiddenInfeasibleCount: filtered.InfeasibleCount,
		HiddenDominatedCount:  filtered.DominatedCount,
		BenchmarkCards:        cards,
		Instances:             instances,
	}

	var buf bytes.Buffer
	if err := mgmtModelTemplate.Execute(&buf, view); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func buildModelEstimateRows(filtered filteredEstimates, measured []*pb.MeasuredHardwarePoint, planHref func(machine string) string) ([]modelEstimateRow, []modelHiddenEstimateRow) {
	measuredByMachine := groupMeasuredByMachine(measured)
	visible := make([]modelEstimateRow, 0, len(filtered.Visible))
	for _, e := range filtered.Visible {
		href := ""
		if planHref != nil {
			href = planHref(e.GetMachine())
		}
		visible = append(visible, modelEstimateRow{
			Estimate: e,
			Measured: measuredByMachine[e.GetMachine()],
			PlanHref: href,
		})
	}
	hidden := make([]modelHiddenEstimateRow, 0, len(filtered.Hidden))
	for _, h := range filtered.Hidden {
		href := ""
		if planHref != nil {
			href = planHref(h.Estimate.GetMachine())
		}
		hidden = append(hidden, modelHiddenEstimateRow{
			Estimate:    h.Estimate,
			Family:      h.Family,
			Kind:        string(h.Kind),
			DominatedBy: h.DominatedBy,
			Reason:      h.Reason,
			PlanHref:    href,
		})
	}
	return visible, hidden
}

func buildModelBenchmarkCards(detail *pb.ModelDetail, estByMachine map[string]*pb.HardwareEstimate, planHref func(machine string) string) ([]modelBenchmarkCard, float64, string) {
	cards := make([]modelBenchmarkCard, 0, len(detail.GetBenchmarks()))
	var bestTok float64
	var bestLabel string
	multiHW := len(detail.GetBenchmarks()) > 1 || len(detail.GetActiveHardware()) > 1
	for _, b := range detail.GetBenchmarks() {
		resolved := resolveBenchmarkMachine(b, detail.GetEstimates(), detail.GetInstances())
		est := estByMachine[resolved]
		card := modelBenchmarkCard{
			Summary:         b,
			ResolvedMachine: resolved,
		}
		if resolved != "" && est != nil && planHref != nil {
			card.PlanHref = planHref(resolved)
		}
		if est != nil && est.GetFits() && est.GetTokensPerSec() > 0 {
			card.PredictedTokPerSec = est.GetTokensPerSec()
			card.PredictedMsPerToken = est.GetMsPerToken()
		}
		hwLabel := resolved
		if hwLabel == "" {
			hwLabel = strings.TrimSpace(b.GetMachineKind())
		}
		for _, m := range b.GetModes() {
			card.Modes = append(card.Modes, modelBenchmarkModeRow{
				Mode:               m,
				PercentOfPredicted: percentOfPredicted(m.GetTokPerSec(), est),
			})
			if m.GetTokPerSec() > bestTok {
				bestTok = m.GetTokPerSec()
				bestLabel = m.GetName()
				if multiHW && hwLabel != "" {
					bestLabel += " · " + hwLabel
				}
			}
		}
		cards = append(cards, card)
	}
	return cards, bestTok, bestLabel
}

func buildModelInstanceRows(detail *pb.ModelDetail, opts modelRenderOptions) ([]mgmtIndexInstance, float64, string) {
	rows := make([]mgmtIndexInstance, 0, len(detail.GetInstances()))
	var liveBestTok float64
	var liveBestHW string
	for _, inst := range detail.GetInstances() {
		if inst.GetMeasuredTokPerSec() > liveBestTok {
			liveBestTok = inst.GetMeasuredTokPerSec()
			liveBestHW = inst.GetMachine()
			if liveBestHW == "" {
				liveBestHW = inst.GetMachineKind()
			}
		}
		row := mgmtIndexInstance{
			FleetInstance:     inst,
			DisplayTokPerSec:  inst.GetMeasuredTokPerSec(),
			DisplayMsPerToken: inst.GetMeasuredMsPerToken(),
			DisplayPerfSource: "live",
		}
		if row.DisplayTokPerSec <= 0 {
			if tok, ms, src := bestBenchmarkPerfForInstance(inst, detail.GetBenchmarks()); tok > 0 {
				row.DisplayTokPerSec = tok
				row.DisplayMsPerToken = ms
				row.DisplayPerfSource = src
			}
		}
		if opts.InstanceHref != nil {
			if inst.GetHasPlan() {
				row.PlanHref, row.PlanJSONHref = opts.InstanceHref(inst.GetKey(), "plan")
			}
			if inst.GetHasEstimates() {
				row.EstimatesHref, row.EstimatesJSONHref = opts.InstanceHref(inst.GetKey(), "estimates")
			}
		}
		rows = append(rows, row)
	}
	return rows, liveBestTok, liveBestHW
}

func benchmarkMatchesInstanceHardware(inst *pb.FleetInstance, b *pb.BenchmarkSummary) bool {
	if inst.GetMachine() != "" && b.GetMachine() != "" && inst.GetMachine() != b.GetMachine() {
		return false
	}
	if inst.GetMachineKind() != "" && b.GetMachineKind() != "" && !strings.EqualFold(inst.GetMachineKind(), b.GetMachineKind()) {
		return false
	}
	return true
}

// bestBenchmarkPerfForInstance finds the best matching measured benchmark mode
// for an instance when no live traffic metrics exist (such as in a static
// benchmark snapshot). It prefers an exact PlanHash match on matching hardware
// and otherwise uses the highest-throughput mode for the same model and hardware.
func bestBenchmarkPerfForInstance(inst *pb.FleetInstance, benchmarks []*pb.BenchmarkSummary) (float64, float64, string) {
	if inst.GetModel() == "" {
		return 0, 0, ""
	}
	for _, b := range benchmarks {
		if b.GetModel() != inst.GetModel() || !benchmarkMatchesInstanceHardware(inst, b) {
			continue
		}
		if inst.GetPlanHash() != "" {
			for _, m := range b.GetModes() {
				if m.GetPlanHash() == inst.GetPlanHash() && m.GetTokPerSec() > 0 {
					return m.GetTokPerSec(), m.GetMsPerToken(), "bench"
				}
			}
		}
	}
	var tokPerSec, msPerToken float64
	var source string
	for _, b := range benchmarks {
		if b.GetModel() != inst.GetModel() || !benchmarkMatchesInstanceHardware(inst, b) {
			continue
		}
		for _, m := range b.GetModes() {
			if m.GetTokPerSec() > tokPerSec {
				tokPerSec = m.GetTokPerSec()
				msPerToken = m.GetMsPerToken()
				source = "bench"
			}
		}
	}
	return tokPerSec, msPerToken, source
}
