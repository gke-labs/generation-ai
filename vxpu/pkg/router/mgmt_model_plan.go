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
	_ "embed"
	stderrors "errors"
	"fmt"
	"html/template"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"google.golang.org/protobuf/proto"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

//go:embed mgmtui/model_plan.html
var mgmtModelPlanHTML string

var mgmtModelPlanTemplate = template.Must(template.New("mgmt-model-plan").Funcs(template.FuncMap{
	"shortHash":            shortHash,
	"formatBytesGB":        formatBytesGB,
	"formatNum":            formatCompactFloat,
	"formatUSD":            formatUSD,
	"formatGoal":           kernelplan.FormatPlanGoal,
	"formatSegmentRun":     formatSegmentRunLabel,
	"segmentRunClass":      segmentRunBadgeClass,
	"formatLatency":        formatExplainLatency,
	"formatExplainBytes":   formatExplainBytes,
	"perLayerBytes":        formatPerLayerBytes,
	"bottleneckLabel":      formatBottleneckLabel,
	"bottleneckClass":      bottleneckBadgeClass,
	"bottleneckBarClass":   bottleneckBarClass,
	"derivationLabel":      formatExplainDerivationLabel,
	"attributionLabel":     attributionMethodLabel,
	"formatRatio":          formatActualRatio,
	"formatDeltaMs":        formatActualDeltaMs,
	"ratioBadgeClass":      actualRatioBadgeClass,
	"isExplainHotspot":     isExplainHotspot,
	"nodeHasActuals":       explainNodeHasActuals,
	"nodeIsUnattributed":   explainNodeIsUnattributed,
	"explainCtx":           makeExplainNodeCtx,
	"clampPct":             clampPercentWidth,
	"nodeOpCount":          countExplainLeafOps,
	"estimateDevice":       estimateDevice,
	"deviceBadgeLabel":     deviceBadgeLabel,
	"deviceBadgeClass":     deviceBadgeClass,
	"hasFunctionStats":     explainHasFunctionStats,
	"sessionTiers":         formatSessionTiersSummary,
	"shortSessionID":       shortSessionID,
	"compileStatusLabel":   functionCompileStatusLabel,
	"compileStatusClass":   functionCompileStatusClass,
	"sessionFallbackCount": sessionEagerFallbackCount,
}).Parse(mgmtModelPlanHTML))

var (
	errHardwarePlanMachineNotFound = stderrors.New("machine not found")
	errHardwarePlanUnavailable     = stderrors.New("hardware plan unavailable")
)

type modelPlanRenderOptions struct {
	// HomeHref links back to the Models & Active Executors home page.
	HomeHref string
	// ModelHref links back to the model detail page.
	ModelHref string
	// InstancePlanHref links to the backing executor instance's raw EXPLAIN page, when available.
	InstancePlanHref string
	// PlanJSONHref links to plan.json in static snapshots.
	PlanJSONHref string
	// Static holds read-only snapshot metadata in static mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// Switcher holds clickable links to every catalog hardware profile for this model.
	Switcher []hardwareSwitcherItem
}

type hardwareSwitcherItem struct {
	// Machine is the catalog machine name.
	Machine string
	// Href is the link to this machine's execution plan page.
	Href string
	// Title is the hover tooltip summarizing machine specs and throughput.
	Title string
	// TokensPerSec is the predicted single-stream decode throughput on this machine.
	TokensPerSec float64
	// Fits reports whether the model fits on this machine.
	Fits bool
	// IsGPU reports whether this machine has a GPU.
	IsGPU bool
	// IsTPU reports whether this machine has a TPU.
	IsTPU bool
	// IsCurrent reports whether an active executor for this model runs on this machine.
	IsCurrent bool
	// IsMeasured reports whether measured observations exist for this machine.
	IsMeasured bool
	// IsSelected reports whether this item is the currently displayed machine.
	IsSelected bool
}

type hardwareTimingRow struct {
	// Name identifies the decode step component.
	Name string
	// MsPerToken is the predicted latency contribution in milliseconds per token.
	MsPerToken float64
	// Percent is the share of total predicted step time (0-100).
	Percent float64
}

type hardwareKernelSummary struct {
	// Op is the canonical operator name.
	Op string
	// Body is the chosen kernel implementation body name.
	Body string
	// Count is the number of call sites using this (op, body) pair.
	Count int
}

type modelPlanPageView struct {
	// Plan is the ModelHardwarePlan protobuf payload backing this page.
	Plan *pb.ModelHardwarePlan
	// ExplainTree is the nested, collapsible EXPLAIN execution plan tree rendered on this page.
	ExplainTree *pb.ExplainTree
	// HomeHref links back to the Models & Active Executors home page.
	HomeHref string
	// ModelHref links back to the model detail page.
	ModelHref string
	// InstancePlanHref links to the backing executor's EXPLAIN page, when available.
	InstancePlanHref string
	// PlanJSONHref links to plan.json in static snapshots.
	PlanJSONHref string
	// Static holds read-only snapshot metadata in static mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// Switcher lists all catalog machines for one-click comparison.
	Switcher []hardwareSwitcherItem
	// SourceLabel is the prominent provenance badge label.
	SourceLabel string
	// SourceBadgeClass is the CSS class for the provenance badge.
	SourceBadgeClass string
	// SourceShort is the short provenance card value.
	SourceShort string
	// SourceDetail explains the provenance of the displayed plan.
	SourceDetail string
	// StrategySummary summarizes the segment run modes and call-site count.
	StrategySummary string
	// TotalBytes is DenseBytes + ExpertBytes.
	TotalBytes int64
	// TimingRows holds per-component predicted decode latency rows with percentage shares.
	TimingRows []hardwareTimingRow
	// KernelSummary aggregates chosen kernel bodies across call sites.
	KernelSummary []hardwareKernelSummary
}

func (s *Server) handleMgmtModelHardwarePlan(w http.ResponseWriter, r *http.Request) {
	slug := r.PathValue("slug")
	machineParam := r.PathValue("machine")
	st := s.fleetStatus(r.Context())
	detail, ok := s.modelDetailFromStatus(r.Context(), st, slug)
	if !ok {
		http.Error(w, fmt.Sprintf("model %q not found", slug), http.StatusNotFound)
		return
	}

	plan, err := s.modelHardwarePlan(r.Context(), st, detail, machineParam)
	if err != nil {
		if stderrors.Is(err, errHardwarePlanMachineNotFound) || stderrors.Is(err, errHardwarePlanUnavailable) {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		klog.FromContext(r.Context()).Error(err, "Failed to build hardware execution plan", "slug", slug, "machine", machineParam)
		http.Error(w, "failed to build hardware execution plan", http.StatusInternalServerError)
		return
	}

	if acceptsJSON(r) {
		writeProtoJSON(w, r, plan)
		return
	}

	opts := modelPlanRenderOptions{
		HomeHref:  "/",
		ModelHref: "/models/" + url.PathEscape(slug),
		Switcher: buildHardwareSwitcher(detail, plan.GetMachine(), func(machine string) string {
			return "/models/" + url.PathEscape(slug) + "/plans/" + url.PathEscape(machine)
		}),
	}
	if instKey := plan.GetInstanceKey(); instKey != "" && instanceHasPlan(detail.GetInstances(), instKey) {
		opts.InstancePlanHref = "/instances/" + url.PathEscape(instKey) + "/plan"
	}

	htmlBytes, err := renderModelHardwarePlanHTML(plan, opts)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render hardware execution plan HTML", "slug", slug, "machine", plan.GetMachine())
		http.Error(w, "failed to render hardware execution plan", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write hardware execution plan response", "slug", slug, "machine", plan.GetMachine(), "error", err)
	}
}

func instanceHasPlan(instances []*pb.FleetInstance, key string) bool {
	for _, inst := range instances {
		if inst.GetKey() == key {
			return inst.GetHasPlan()
		}
	}
	return false
}

// modelHardwarePlan computes or retrieves the hardware-specific execution plan
// for model detail on the requested catalog machine.
func (s *Server) modelHardwarePlan(
	ctx context.Context,
	st *pb.RouterStatus,
	detail *pb.ModelDetail,
	machineName string,
) (*pb.ModelHardwarePlan, error) {
	m, err := machines.Lookup(machineName)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", errHardwarePlanMachineNotFound, err)
	}

	refData, hasRefData := s.referenceInstancePlanData(detail.GetModel(), detail.GetInstances())
	matchingInst := matchingInstanceForMachine(m.Name, detail.GetInstances(), detail.GetEstimates())
	if matchingInst == nil {
		matchingInst = s.matchingProfiledInstanceForMachine(m.Name, detail.GetInstances(), detail.GetEstimates())
	}
	if !hasRefData && matchingInst == nil {
		return nil, fmt.Errorf("%w: no artifact metadata or executor loaded for %q", errHardwarePlanUnavailable, detail.GetModel())
	}

	machineKind, err := kernelplan.MachineKind(m)
	if err != nil {
		return nil, fmt.Errorf("deriving machine kind for %q: %w", m.Name, err)
	}

	log := klog.FromContext(ctx)
	isCurrent := modelDetailHasActiveMachine(detail, m.Name) || matchingInst != nil
	hwPlan, costModel, hasCostModel, err := evaluateHardwarePlanEstimate(ctx, detail, m, machineKind, refData, hasRefData, isCurrent, s.pricingOptionsSnapshot())
	if err != nil {
		return nil, err
	}

	var decodeProfile *pb.DecodeKernelProfile
	var profileMeasuredStepMs float64
	if matchingInst != nil {
		hwPlan.InstanceKey = matchingInst.GetKey()
		hwPlan.PlanHash = matchingInst.GetPlanHash()
		prof, profHash, profMs, profTree := s.instanceDecodeProfile(matchingInst.GetKey())
		isSpeculative := s.isInstancePlanSpeculative(matchingInst.GetKey())
		planMatchesProfile := profHash == "" || matchingInst.GetPlanHash() == "" || profHash == matchingInst.GetPlanHash()
		if prof != nil && (planMatchesProfile || isSpeculative) {
			decodeProfile = prof
			profileMeasuredStepMs = profMs
			if isSpeculative && !planMatchesProfile && profTree != nil {
				hwPlan.Tree = profTree
				if profHash != "" {
					hwPlan.PlanHash = profHash
				}
			}
		}
		if hwPlan.Tree == nil {
			tree, treeErr := s.InstanceModelTree(matchingInst.GetKey())
			if treeErr != nil {
				log.V(2).Info("Could not load observed model tree for hardware plan",
					"model", detail.GetModel(), "machine", m.Name, "instance", matchingInst.GetKey(), "error", treeErr)
			} else {
				hwPlan.Tree = tree
			}
		}
	}

	if hwPlan.Tree == nil && hwPlan.GetEstimate().GetFits() && hasRefData && len(refData.DecodeGraph) > 0 {
		treeCommit := modeledTreeCommit(refData, st, detail.GetModel())
		tree, planHash, planErr := buildModeledHardwareTree(ctx, detail.GetModel(), refData, m, machineKind, treeCommit)
		if planErr != nil {
			log.V(2).Info("Could not compute modeled kernel plan tree",
				"model", detail.GetModel(), "machine", m.Name, "error", planErr)
		} else {
			hwPlan.Tree = tree
			if hwPlan.PlanHash == "" {
				hwPlan.PlanHash = planHash
			}
		}
	}

	if hwPlan.GetEstimate().GetFits() {
		hwPlan.ExplainTree = buildExplainTree(explainTreeInput{
			Model:        detail.GetModel(),
			Machine:      m.Name,
			Estimate:     hwPlan.GetEstimate(),
			TimingParts:  hwPlan.GetTimingParts(),
			Tree:         hwPlan.GetTree(),
			ManifestJSON: refData.ManifestJSON,
			BindingJSON:  refData.BindingJSON,
			CostModel:    costModel,
			HasCostModel: hasCostModel,
		})
		if decodeProfile != nil {
			measuredMs := bestMeasuredNonSpeculativeMs(hwPlan.GetMeasured())
			if measuredMs <= 0 {
				measuredMs = profileMeasuredStepMs
			}
			applyExplainActuals(hwPlan.ExplainTree, decodeProfile, measuredMs)
		}
		if matchingInst != nil {
			fnStats := findSessionStatsForInstance(st, matchingInst.GetKey(), s.instanceSessionIDs(matchingInst.GetKey()))
			if fnStats == nil {
				fnStats = s.fetchInstanceSessionStats(ctx, matchingInst)
			}
			applyExplainFunctionStats(hwPlan.ExplainTree, fnStats)
		}
	}

	hwPlan.Source = classifyHardwarePlanSource(hwPlan.GetInstanceKey(), hwPlan.GetMeasured())
	return hwPlan, nil
}

func evaluateHardwarePlanEstimate(
	ctx context.Context,
	detail *pb.ModelDetail,
	m *machines.Machine,
	machineKind string,
	refData InstancePlanData,
	hasRefData bool,
	isCurrent bool,
	pricingOpts machines.PricingOptions,
) (*pb.ModelHardwarePlan, planner.StepCostModel, bool, error) {
	var est *pb.HardwareEstimate
	var pPlan planner.Plan
	var hasCostModel bool
	var denseBytes, expertBytes, activeBytes int64

	if hasRefData && refData.ManifestJSON != "" && refData.BindingJSON != "" {
		artifact, parseErr := planner.ReadArtifact([]byte(refData.ManifestJSON), []byte(refData.BindingJSON))
		if parseErr != nil {
			klog.FromContext(ctx).V(2).Info("Could not read artifact inventory for hardware plan",
				"model", detail.GetModel(), "machine", m.Name, "error", parseErr)
		} else {
			denseBytes, expertBytes, activeBytes = planner.ArtifactWeightSummary(artifact)
			est, pPlan = planner.EstimateMachineWithPlan(artifact, m, nil, isCurrent, pricingOpts)
			hasCostModel = est.GetFits() && pPlan.CostModel.DenseBytesPerSec > 0
		}
	}
	if est == nil {
		est = findEstimateByMachine(detail.GetEstimates(), m.Name)
		denseBytes = detail.GetDenseBytes()
		expertBytes = detail.GetExpertBytes()
		activeBytes = detail.GetActiveDecodeBytes()
	}
	if est == nil {
		return nil, planner.StepCostModel{}, false, fmt.Errorf("%w: no hardware estimate available for %q on %q", errHardwarePlanUnavailable, detail.GetModel(), m.Name)
	}
	est = proto.CloneOf(est)
	est.IsCurrent = isCurrent

	return &pb.ModelHardwarePlan{
		Model:             detail.GetModel(),
		Slug:              detail.GetSlug(),
		Machine:           m.Name,
		MachineKind:       machineKind,
		Artifact:          detail.GetArtifact(),
		Estimate:          est,
		PlacementReasons:  append([]string(nil), pPlan.Reasons...),
		TimingParts:       buildTimingParts(pPlan.Prediction.Parts),
		PagedLayers:       sortedInt32(pPlan.Paged),
		Measured:          cloneMeasuredForMachine(detail.GetMeasured(), m.Name),
		DenseBytes:        denseBytes,
		ExpertBytes:       expertBytes,
		ActiveDecodeBytes: activeBytes,
	}, pPlan.CostModel, hasCostModel, nil
}

func (s *Server) referenceInstancePlanData(modelName string, instances []*pb.FleetInstance) (InstancePlanData, bool) {
	if s.reconciler == nil {
		return InstancePlanData{}, false
	}
	var fallback InstancePlanData
	var hasFallback bool
	for _, inst := range instances {
		if inst.GetModel() != modelName {
			continue
		}
		data, ok := s.reconciler.InstancePlan(inst.GetKey())
		if !ok || data.ManifestJSON == "" {
			continue
		}
		if inst.GetPhase() == pb.InstancePhase_INSTANCE_PHASE_PASSED && len(data.DecodeGraph) > 0 {
			return data, true
		}
		if !hasFallback || (len(fallback.DecodeGraph) == 0 && len(data.DecodeGraph) > 0) {
			fallback = data
			hasFallback = true
		}
	}
	return fallback, hasFallback
}

func matchingInstanceForMachine(machine string, instances []*pb.FleetInstance, estimates []*pb.HardwareEstimate) *pb.FleetInstance {
	var best *pb.FleetInstance
	for _, inst := range instances {
		if inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED {
			continue
		}
		instMachine := inst.GetMachine()
		if instMachine == "" {
			instMachine = matchCatalogMachineByKind(inst.GetMachineKind(), estimates)
		}
		if instMachine != machine {
			continue
		}
		if best == nil || isBetterMatchingInstance(inst, best) {
			best = inst
		}
	}
	return best
}

func (s *Server) isInstancePlanSpeculative(key string) bool {
	if s == nil || s.reconciler == nil || key == "" {
		return false
	}
	data, ok := s.reconciler.InstancePlan(key)
	if !ok {
		return false
	}
	return data.Plan.GetSpeculation() != nil || len(data.VerifyGraph) > 0
}

func (s *Server) matchingProfiledInstanceForMachine(machine string, instances []*pb.FleetInstance, estimates []*pb.HardwareEstimate) *pb.FleetInstance {
	var best *pb.FleetInstance
	for _, inst := range instances {
		if inst.GetPhase() != pb.InstancePhase_INSTANCE_PHASE_PASSED {
			continue
		}
		prof, _, _, _ := s.instanceDecodeProfile(inst.GetKey())
		if prof == nil || strings.TrimSpace(prof.GetDevice()) == "" {
			continue
		}
		devKind := "gpu:" + strings.ToLower(strings.TrimSpace(prof.GetDevice()))
		if matchCatalogMachineByKind(devKind, estimates) != machine {
			continue
		}
		if best == nil || isBetterMatchingInstance(inst, best) {
			best = inst
		}
	}
	return best
}

func isBetterMatchingInstance(cand, best *pb.FleetInstance) bool {
	if cand.GetHasPlan() != best.GetHasPlan() {
		return cand.GetHasPlan()
	}
	return cand.GetKey() < best.GetKey()
}

func modeledTreeCommit(refData InstancePlanData, st *pb.RouterStatus, modelName string) string {
	if c := strings.TrimSpace(refData.Plan.GetTreeCommit()); c != "" && c != "unknown" {
		return c
	}
	for _, m := range st.GetModels() {
		if m.GetModel() == modelName {
			if c := strings.TrimSpace(m.GetCommit()); c != "" && c != "unknown" {
				return c
			}
		}
	}
	return "modeled"
}

func buildModeledHardwareTree(
	ctx context.Context,
	modelName string,
	refData InstancePlanData,
	m *machines.Machine,
	machineKind string,
	treeCommit string,
) (*planpb.ModelTree, string, error) {
	sharding, err := planner.PlanTPUShardingFromJSON([]byte(refData.ManifestJSON), []byte(refData.BindingJSON), m)
	if err != nil {
		return nil, "", err
	}
	var gpuMemoryBytes, ramBytes int64
	if m != nil {
		ramBytes = m.RAMBytes
		if m.GPU != nil {
			gpuMemoryBytes = m.GPU.MemoryBytes
		}
	}
	planFile, err := kernelplan.PlanArtifact(ctx, kernelplan.EmitOptions{
		ManifestBytes:  []byte(refData.ManifestJSON),
		BindingBytes:   []byte(refData.BindingJSON),
		DecodeGraph:    refData.DecodeGraph,
		TreeCommit:     treeCommit,
		MachineKind:    machineKind,
		Goal:           planpb.PlanGoal_PLAN_GOAL_SPEED,
		Sharding:       sharding,
		GPUMemoryBytes: gpuMemoryBytes,
		RAMBytes:       ramBytes,
	})
	if err != nil {
		return nil, "", fmt.Errorf("planning artifact for %s: %w", machineKind, err)
	}
	tree := kernelplan.BuildModelTree(modelName, kernelplan.PrimaryProgram(planFile).GetSegments())
	if err := kernelplan.AttachPlan(tree, "", planFile, nil); err != nil {
		return nil, "", fmt.Errorf("attaching modeled plan: %w", err)
	}
	return tree, planFile.GetPlanHash(), nil
}

func classifyHardwarePlanSource(instanceKey string, measured []*pb.MeasuredHardwarePoint) pb.HardwarePlanSource {
	for _, pt := range measured {
		if pt.GetSource() == "benchmark" {
			return pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED
		}
	}
	if instanceKey != "" {
		return pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED
	}
	if len(measured) > 0 {
		return pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED
	}
	return pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MODELED
}

func buildTimingParts(parts map[string]float64) []*pb.TimingPart {
	if len(parts) == 0 {
		return nil
	}
	out := make([]*pb.TimingPart, 0, len(parts))
	for name, ms := range parts {
		if ms <= 0 {
			continue
		}
		out = append(out, &pb.TimingPart{
			Name:       name,
			MsPerToken: ms,
		})
	}
	slices.SortFunc(out, func(a, b *pb.TimingPart) int {
		return cmp.Or(cmp.Compare(b.MsPerToken, a.MsPerToken), cmp.Compare(a.Name, b.Name))
	})
	return out
}

func sortedInt32(vals []int) []int32 {
	if len(vals) == 0 {
		return nil
	}
	out := make([]int32, len(vals))
	for i, v := range vals {
		out[i] = int32(v)
	}
	slices.Sort(out)
	return out
}

func findEstimateByMachine(estimates []*pb.HardwareEstimate, machine string) *pb.HardwareEstimate {
	for _, e := range estimates {
		if e.GetMachine() == machine {
			return e
		}
	}
	return nil
}

func cloneMeasuredForMachine(measured []*pb.MeasuredHardwarePoint, machine string) []*pb.MeasuredHardwarePoint {
	var out []*pb.MeasuredHardwarePoint
	for _, pt := range measured {
		if pt.GetMachine() != machine {
			continue
		}
		out = append(out, proto.CloneOf(pt))
	}
	return out
}

func buildHardwareSwitcher(detail *pb.ModelDetail, selectedMachine string, hrefFn func(machine string) string) []hardwareSwitcherItem {
	measuredMachines := make(map[string]bool)
	for _, pt := range detail.GetMeasured() {
		if pt.GetMachine() != "" {
			measuredMachines[pt.GetMachine()] = true
		}
	}
	items := make([]hardwareSwitcherItem, 0, len(detail.GetEstimates()))
	for _, e := range detail.GetEstimates() {
		title := e.GetMachine()
		if e.GetIsGpu() && e.GetAccelerator() != "" {
			title += " (" + e.GetAccelerator() + ")"
		} else if e.GetCpuThreads() > 0 {
			title += fmt.Sprintf(" (%d vCPU)", e.GetCpuThreads())
		}
		if e.GetFits() {
			title += fmt.Sprintf(" · %s tok/s", formatCompactFloat(e.GetTokensPerSec()))
		} else {
			title += " · infeasible"
		}
		dev := estimateDevice(e)
		items = append(items, hardwareSwitcherItem{
			Machine:      e.GetMachine(),
			Href:         hrefFn(e.GetMachine()),
			Title:        title,
			TokensPerSec: e.GetTokensPerSec(),
			Fits:         e.GetFits(),
			IsGPU:        dev == "cuda" || dev == "mps",
			IsTPU:        dev == "tpu",
			IsCurrent:    e.GetIsCurrent(),
			IsMeasured:   measuredMachines[e.GetMachine()],
			IsSelected:   e.GetMachine() == selectedMachine,
		})
	}
	return items
}

// RenderModelHardwarePlanHTML renders a ModelHardwarePlan payload as a
// self-contained HTML page.
func RenderModelHardwarePlanHTML(plan *pb.ModelHardwarePlan, detail *pb.ModelDetail) ([]byte, error) {
	slug := plan.GetSlug()
	opts := modelPlanRenderOptions{
		HomeHref:  "/",
		ModelHref: "/models/" + url.PathEscape(slug),
	}
	if detail != nil {
		opts.Switcher = buildHardwareSwitcher(detail, plan.GetMachine(), func(machine string) string {
			return "/models/" + url.PathEscape(slug) + "/plans/" + url.PathEscape(machine)
		})
		if plan.GetInstanceKey() != "" && instanceHasPlan(detail.GetInstances(), plan.GetInstanceKey()) {
			opts.InstancePlanHref = "/instances/" + url.PathEscape(plan.GetInstanceKey()) + "/plan"
		}
	}
	return renderModelHardwarePlanHTML(plan, opts)
}

type hardwarePlanSourceDisplay struct {
	// label is the prominent provenance badge text.
	label string
	// badgeClass is the CSS badge class for label.
	badgeClass string
	// short is the concise provenance card value.
	short string
	// detail explains the provenance of the displayed plan.
	detail string
}

func renderModelHardwarePlanHTML(plan *pb.ModelHardwarePlan, opts modelPlanRenderOptions) ([]byte, error) {
	src := describeHardwarePlanSource(plan)
	explainTree := plan.GetExplainTree()
	if explainTree == nil && plan.GetEstimate().GetFits() && plan.GetTree() != nil {
		explainTree = buildExplainTree(explainTreeInput{
			Model:       plan.GetModel(),
			Machine:     plan.GetMachine(),
			Estimate:    plan.GetEstimate(),
			TimingParts: plan.GetTimingParts(),
			Tree:        plan.GetTree(),
		})
	}
	view := modelPlanPageView{
		Plan:             plan,
		ExplainTree:      explainTree,
		HomeHref:         opts.HomeHref,
		ModelHref:        opts.ModelHref,
		InstancePlanHref: opts.InstancePlanHref,
		PlanJSONHref:     opts.PlanJSONHref,
		Static:           opts.Static,
		Switcher:         opts.Switcher,
		SourceLabel:      src.label,
		SourceBadgeClass: src.badgeClass,
		SourceShort:      src.short,
		SourceDetail:     src.detail,
		StrategySummary:  summarizeExecutionStrategy(plan),
		TotalBytes:       plan.GetDenseBytes() + plan.GetExpertBytes(),
		TimingRows:       buildHardwareTimingRows(plan.GetTimingParts()),
		KernelSummary:    summarizeChosenKernels(plan.GetTree()),
	}
	var buf bytes.Buffer
	if err := mgmtModelPlanTemplate.Execute(&buf, view); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func formatPerLayerBytes(total int64, repeat int32) string {
	if repeat <= 1 {
		return formatExplainBytes(total)
	}
	return formatExplainBytes(total / int64(repeat))
}

func clampPercentWidth(pct float64) float64 {
	if pct < 0 {
		return 0
	}
	if pct > 100 {
		return 100
	}
	return pct
}

func countExplainLeafOps(n *pb.ExplainNode) int {
	if n == nil {
		return 0
	}
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_OP {
		return 1
	}
	var total int
	for _, c := range n.GetChildren() {
		total += countExplainLeafOps(c)
	}
	return total
}

func describeHardwarePlanSource(plan *pb.ModelHardwarePlan) hardwarePlanSourceDisplay {
	hasInstance := plan.GetInstanceKey() != ""
	switch plan.GetSource() {
	case pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_MEASURED:
		if hasInstance {
			return hardwarePlanSourceDisplay{
				label:      "Observed & Measured",
				badgeClass: "badge-green",
				short:      "Observed + Benchmark",
				detail:     fmt.Sprintf("Backed by executor %s and measured benchmark runs on %s", shortHash(plan.GetInstanceKey()), plan.GetMachine()),
			}
		}
		return hardwarePlanSourceDisplay{
			label:      "Measured (benchmark)",
			badgeClass: "badge-orange",
			short:      "Benchmark Snapshot",
			detail:     fmt.Sprintf("Matched to measured benchmark observations on %s", plan.GetMachine()),
		}
	case pb.HardwarePlanSource_HARDWARE_PLAN_SOURCE_OBSERVED:
		return hardwarePlanSourceDisplay{
			label:      "Observed (live executor)",
			badgeClass: "badge-green",
			short:      "Live Executor",
			detail:     fmt.Sprintf("Backed by active executor %s on %s", shortHash(plan.GetInstanceKey()), plan.GetMachine()),
		}
	default:
		return hardwarePlanSourceDisplay{
			label:      "Modeled (catalog)",
			badgeClass: "badge-blue",
			short:      "Modeled",
			detail:     fmt.Sprintf("Computed by the planner for catalog machine %s (no live executor)", plan.GetMachine()),
		}
	}
}

func summarizeExecutionStrategy(plan *pb.ModelHardwarePlan) string {
	if plan.GetEstimate() != nil && !plan.GetEstimate().GetFits() {
		return "Infeasible"
	}
	tree := plan.GetTree()
	if tree == nil || len(tree.GetSegments()) == 0 {
		if plan.GetEstimate() != nil && plan.GetEstimate().GetIsGpu() {
			return "GPU placement"
		}
		return "CPU placement"
	}
	var captured, packaged, xla, plain int
	for _, seg := range tree.GetSegments() {
		switch seg.GetRun() {
		case planpb.SegmentRun_SEGMENT_RUN_CAPTURED:
			captured++
		case planpb.SegmentRun_SEGMENT_RUN_PACKAGE:
			packaged++
		case planpb.SegmentRun_SEGMENT_RUN_XLA:
			xla++
		case planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH:
			plain++
		}
	}
	var parts []string
	if captured > 0 {
		parts = append(parts, fmt.Sprintf("%d captured", captured))
	}
	if packaged > 0 {
		parts = append(parts, fmt.Sprintf("%d package", packaged))
	}
	if xla > 0 {
		parts = append(parts, fmt.Sprintf("%d xla", xla))
	}
	if plain > 0 {
		parts = append(parts, fmt.Sprintf("%d plain", plain))
	}
	if len(parts) == 0 {
		return fmt.Sprintf("%d segments", len(tree.GetSegments()))
	}
	return strings.Join(parts, " · ")
}

func buildHardwareTimingRows(parts []*pb.TimingPart) []hardwareTimingRow {
	if len(parts) == 0 {
		return nil
	}
	var total float64
	for _, p := range parts {
		total += p.GetMsPerToken()
	}
	rows := make([]hardwareTimingRow, 0, len(parts))
	for _, p := range parts {
		pct := 0.0
		if total > 0 {
			pct = 100.0 * p.GetMsPerToken() / total
		}
		rows = append(rows, hardwareTimingRow{
			Name:       p.GetName(),
			MsPerToken: p.GetMsPerToken(),
			Percent:    pct,
		})
	}
	return rows
}

func summarizeChosenKernels(tree *planpb.ModelTree) []hardwareKernelSummary {
	if tree == nil {
		return nil
	}
	type opBody struct{ op, body string }
	counts := make(map[opBody]int)
	for _, seg := range tree.GetSegments() {
		for _, cs := range seg.GetCallSites() {
			body := cs.GetBody()
			if body == "" {
				body = cs.GetPlanSite().GetBody()
			}
			counts[opBody{op: cs.GetOp(), body: body}]++
		}
	}
	if len(counts) == 0 {
		return nil
	}
	out := make([]hardwareKernelSummary, 0, len(counts))
	for k, n := range counts {
		out = append(out, hardwareKernelSummary{
			Op:    k.op,
			Body:  k.body,
			Count: n,
		})
	}
	slices.SortFunc(out, func(a, b hardwareKernelSummary) int {
		return cmp.Or(cmp.Compare(b.Count, a.Count), cmp.Compare(a.Op, b.Op), cmp.Compare(a.Body, b.Body))
	})
	return out
}

func formatSegmentRunLabel(r planpb.SegmentRun) string {
	switch r {
	case planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH:
		return "plain torch"
	case planpb.SegmentRun_SEGMENT_RUN_JIT:
		return "jit"
	case planpb.SegmentRun_SEGMENT_RUN_PACKAGE:
		return "package"
	case planpb.SegmentRun_SEGMENT_RUN_CAPTURED:
		return "captured"
	case planpb.SegmentRun_SEGMENT_RUN_XLA:
		return "xla"
	default:
		return ""
	}
}

func segmentRunBadgeClass(r planpb.SegmentRun) string {
	switch r {
	case planpb.SegmentRun_SEGMENT_RUN_CAPTURED, planpb.SegmentRun_SEGMENT_RUN_XLA:
		return "badge-green"
	case planpb.SegmentRun_SEGMENT_RUN_PACKAGE:
		return "badge-blue"
	case planpb.SegmentRun_SEGMENT_RUN_JIT:
		return "badge-orange"
	default:
		return "badge-muted"
	}
}

func bestMeasuredNonSpeculativeMs(measured []*pb.MeasuredHardwarePoint) float64 {
	var best float64
	for _, pt := range measured {
		if pt.GetIsSpeculative() || pt.GetMsPerToken() <= 0 {
			continue
		}
		if best == 0 || pt.GetMsPerToken() < best {
			best = pt.GetMsPerToken()
		}
	}
	return best
}

type explainNodeTemplateCtx struct {
	// Node is the current ExplainNode being rendered.
	Node *pb.ExplainNode
	// HasActuals reports whether the enclosing ExplainTree carries live EXPLAIN ANALYZE actuals.
	HasActuals bool
}

func makeExplainNodeCtx(n *pb.ExplainNode, hasActuals bool) explainNodeTemplateCtx {
	return explainNodeTemplateCtx{Node: n, HasActuals: hasActuals}
}

func explainNodeHasActuals(n *pb.ExplainNode) bool {
	return n != nil && n.ActualMs != nil
}

func explainNodeIsUnattributed(n *pb.ExplainNode) bool {
	return n != nil && n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED
}

func formatActualRatio(ratio float64) string {
	if ratio <= 0 {
		return "—"
	}
	return fmt.Sprintf("%.2f×", ratio)
}

func formatActualDeltaMs(delta float64) string {
	sign := "+"
	abs := delta
	if delta < 0 {
		sign = "−"
		abs = -delta
	}
	if abs < 0.0005 {
		return "±0 µs"
	}
	return sign + formatExplainLatency(abs)
}

func actualRatioBadgeClass(n *pb.ExplainNode) string {
	if n == nil || n.ActualMs == nil {
		return "badge-muted"
	}
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
		if n.GetActualPercentOfStep() >= 15.0 {
			return "badge-orange"
		}
		return "badge-muted"
	}
	if n.ActualPredictedRatio == nil {
		return "badge-muted"
	}
	ratio := n.GetActualPredictedRatio()
	switch {
	case ratio >= 1.5:
		return "badge-red"
	case ratio >= 1.2:
		return "badge-orange"
	default:
		return "badge-green"
	}
}

func isExplainHotspot(n *pb.ExplainNode) bool {
	if n == nil || n.ActualMs == nil {
		return false
	}
	if n.GetKind() == pb.ExplainNodeKind_EXPLAIN_NODE_KIND_UNATTRIBUTED {
		return n.GetActualPercentOfStep() >= 15.0
	}
	if n.ActualPredictedRatio == nil {
		return false
	}
	ratio := n.GetActualPredictedRatio()
	delta := n.GetActualDeltaMs()
	return (ratio >= 1.5 && delta >= 0.05) || (ratio >= 1.25 && n.GetActualPercentOfStep() >= 5.0)
}
