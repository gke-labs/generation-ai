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
)

//go:embed mgmtui/model.html
var mgmtModelHTML string

var mgmtModelTemplate = template.Must(template.New("mgmt-model").Funcs(template.FuncMap{
	"shortHash":     shortHash,
	"phaseClass":    phaseClass,
	"phaseLabel":    phaseLabel,
	"joinStrings":   strings.Join,
	"formatBytesGB": formatBytesGB,
	"formatMiB":     formatMiB,
	"formatNum":     formatCompactFloat,
	"formatUSD":     formatUSD,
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
	InstanceHref func(key, page string) (htmlHref, jsonHref string)
}

type modelEstimateRow struct {
	// Estimate is the catalog hardware estimate row.
	Estimate *pb.HardwareEstimate
	// Measured lists measured decode observations matched to this hardware profile.
	Measured []*pb.MeasuredHardwarePoint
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
	// InfeasibleCount is the number of catalog machines that cannot fit the model.
	InfeasibleCount int
	// GPUCount is the number of GPU machines in the catalog comparison.
	GPUCount int
	// CPUCount is the number of pure-CPU machines in the catalog comparison.
	CPUCount int
	// Chart holds the precomputed inline SVG chart (with measured overlays when present).
	Chart *estimatesChart
	// EstimateRows pairs each catalog hardware estimate with any measured points for that machine.
	EstimateRows []modelEstimateRow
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
	st := s.RouterStatus()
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

	log := klog.FromContext(ctx)
	var est *pb.InstanceEstimates
	// Prefer a passing instance when choosing which instance's estimates to display.
	var fallbackKey string
	for _, inst := range st.GetInstances() {
		if inst.GetModel() != matchedModel || !inst.GetHasEstimates() {
			continue
		}
		if inst.GetPhase() == pb.InstancePhase_INSTANCE_PHASE_PASSED {
			e, _, err := s.instanceEstimates(inst.GetKey())
			if err != nil {
				log.V(2).Info("Skipping passing instance estimates for model detail", "key", inst.GetKey(), "model", matchedModel, "error", err)
				continue
			}
			est = e
			break
		}
		if fallbackKey == "" {
			fallbackKey = inst.GetKey()
		}
	}
	if est == nil && fallbackKey != "" {
		e, _, err := s.instanceEstimates(fallbackKey)
		if err != nil {
			log.V(2).Info("Skipping fallback instance estimates for model detail", "key", fallbackKey, "model", matchedModel, "error", err)
		} else {
			est = e
		}
	}

	return buildModelDetail(matchedModel, slug, st.GetModels(), st.GetInstances(), est, nil), true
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

	for _, m := range models {
		if m.GetModel() != modelName {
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

	for _, inst := range instances {
		if inst.GetModel() != modelName {
			continue
		}
		cp := proto.Clone(inst).(*pb.FleetInstance)
		if cp.ModelSlug == "" {
			cp.ModelSlug = slug
		}
		detail.Instances = append(detail.Instances, cp)
		if detail.Artifact == "" && cp.GetArtifact() != "" {
			detail.Artifact = cp.GetArtifact()
		}
		if detail.CurrentMachine == "" && cp.GetMachine() != "" {
			detail.CurrentMachine = cp.GetMachine()
		}
		if detail.CurrentMachineKind == "" && cp.GetMachineKind() != "" {
			detail.CurrentMachineKind = cp.GetMachineKind()
		}
	}

	if est != nil {
		if detail.Artifact == "" && est.GetArtifact() != "" {
			detail.Artifact = est.GetArtifact()
		}
		if est.GetCurrentMachine() != "" {
			detail.CurrentMachine = est.GetCurrentMachine()
		}
		if est.GetCurrentMachineKind() != "" {
			detail.CurrentMachineKind = est.GetCurrentMachineKind()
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
			detail.Estimates = append(detail.Estimates, proto.Clone(e).(*pb.HardwareEstimate))
		}
	}

	for _, b := range benchmarks {
		if b.GetModel() != modelName {
			continue
		}
		cp := proto.Clone(b).(*pb.BenchmarkSummary)
		if detail.ActiveDecodeBytes == 0 && cp.GetActiveBytesPerToken() > 0 {
			detail.ActiveDecodeBytes = cp.GetActiveBytesPerToken()
		}
		detail.Benchmarks = append(detail.Benchmarks, cp)
	}

	detail.Measured = buildMeasuredHardwarePoints(detail)
	return detail
}

// resolveBenchmarkMachine determines which catalog machine name (such as
// "g2-standard-8") corresponds to a benchmark summary, checking explicit
// machine fields, active model instances, and hardware estimate specs in order.
func resolveBenchmarkMachine(bench *pb.BenchmarkSummary, estimates []*pb.HardwareEstimate, instances []*pb.FleetInstance) string {
	if m := strings.TrimSpace(bench.GetMachine()); m != "" {
		return m
	}
	kind := strings.TrimSpace(bench.GetMachineKind())
	for _, inst := range instances {
		if inst.GetMachine() == "" {
			continue
		}
		if kind == "" || strings.EqualFold(inst.GetMachineKind(), kind) {
			return inst.GetMachine()
		}
	}
	return matchCatalogMachineByKind(kind, estimates)
}

func matchCatalogMachineByKind(kind string, estimates []*pb.HardwareEstimate) string {
	lowerKind := strings.ToLower(strings.TrimSpace(kind))
	if lowerKind == "" {
		for _, e := range estimates {
			if e.GetIsCurrent() {
				return e.GetMachine()
			}
		}
		return ""
	}
	if strings.HasPrefix(lowerKind, "gpu:") {
		gpuName := strings.TrimSpace(strings.TrimPrefix(lowerKind, "gpu:"))
		for _, e := range estimates {
			if e.GetIsCurrent() && e.GetIsGpu() && strings.Contains(strings.ToLower(e.GetAccelerator()), gpuName) {
				return e.GetMachine()
			}
		}
		var best *pb.HardwareEstimate
		for _, e := range estimates {
			if !e.GetIsGpu() || !strings.Contains(strings.ToLower(e.GetAccelerator()), gpuName) {
				continue
			}
			if best == nil || e.GetGpuCount() < best.GetGpuCount() || (e.GetGpuCount() == best.GetGpuCount() && e.GetMachine() < best.GetMachine()) {
				best = e
			}
		}
		if best != nil {
			return best.GetMachine()
		}
		return ""
	}
	if strings.HasPrefix(lowerKind, "cpu:") {
		for _, e := range estimates {
			if e.GetIsCurrent() && !e.GetIsGpu() {
				return e.GetMachine()
			}
		}
	}
	return ""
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
		lower := strings.ToLower(m.GetName())
		if strings.Contains(lower, "optimized") || isSpeculativeMode(m) {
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

	var points []*pb.MeasuredHardwarePoint
	for _, bench := range detail.GetBenchmarks() {
		machine := resolveBenchmarkMachine(bench, detail.GetEstimates(), detail.GetInstances())
		est := estByMachine[machine]
		for _, m := range selectOverlayBenchmarkModes(bench.GetModes()) {
			var pctPred float64
			if est != nil && est.GetFits() && est.GetTokensPerSec() > 0 {
				pctPred = 100.0 * m.GetTokPerSec() / est.GetTokensPerSec()
			}
			points = append(points, &pb.MeasuredHardwarePoint{
				Label:              m.GetName(),
				Source:             "benchmark",
				Machine:            machine,
				MachineKind:        bench.GetMachineKind(),
				TokPerSec:          m.GetTokPerSec(),
				MsPerToken:         m.GetMsPerToken(),
				PercentOfPredicted: pctPred,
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
		est := estByMachine[machine]
		var pctPred float64
		if est != nil && est.GetFits() && est.GetTokensPerSec() > 0 {
			pctPred = 100.0 * inst.GetMeasuredTokPerSec() / est.GetTokensPerSec()
		}
		points = append(points, &pb.MeasuredHardwarePoint{
			Label:              fmt.Sprintf("Live executor (%s)", shortHash(inst.GetKey())),
			Source:             "live",
			Machine:            machine,
			MachineKind:        inst.GetMachineKind(),
			TokPerSec:          inst.GetMeasuredTokPerSec(),
			MsPerToken:         inst.GetMeasuredMsPerToken(),
			PercentOfPredicted: pctPred,
		})
	}
	return points
}

// RenderModelDetailHTML renders a ModelDetail payload as a self-contained HTML
// page with predicted hardware benchmarks, measured-vs-predicted overlays,
// benchmark summaries, and active executors for the model.
func RenderModelDetailHTML(detail *pb.ModelDetail) ([]byte, error) {
	return renderModelDetailHTML(detail, modelRenderOptions{
		HomeHref: "/",
		InstanceHref: func(key, page string) (string, string) {
			return "/instances/" + url.PathEscape(key) + "/" + page, ""
		},
	})
}

func renderModelDetailHTML(detail *pb.ModelDetail, opts modelRenderOptions) ([]byte, error) {
	estByMachine := make(map[string]*pb.HardwareEstimate, len(detail.GetEstimates()))
	for _, e := range detail.GetEstimates() {
		estByMachine[e.GetMachine()] = e
	}

	measuredByMachine := make(map[string][]*pb.MeasuredHardwarePoint)
	for _, pt := range detail.GetMeasured() {
		if pt.GetMachine() == "" {
			continue
		}
		measuredByMachine[pt.GetMachine()] = append(measuredByMachine[pt.GetMachine()], pt)
	}

	rows := make([]modelEstimateRow, 0, len(detail.GetEstimates()))
	view := modelPageView{
		Detail:        detail,
		HomeHref:      opts.HomeHref,
		ModelJSONHref: opts.ModelJSONHref,
		Static:        opts.Static,
		TotalBytes:    detail.GetDenseBytes() + detail.GetExpertBytes(),
		Chart:         buildEstimatesChartWithMeasured(detail.GetEstimates(), detail.GetMeasured()),
	}
	for _, e := range detail.GetEstimates() {
		if e.GetFits() {
			view.FeasibleCount++
		} else {
			view.InfeasibleCount++
		}
		if e.GetIsGpu() {
			view.GPUCount++
		} else {
			view.CPUCount++
		}
		rows = append(rows, modelEstimateRow{
			Estimate: e,
			Measured: measuredByMachine[e.GetMachine()],
		})
	}
	view.EstimateRows = rows

	for _, b := range detail.GetBenchmarks() {
		resolved := resolveBenchmarkMachine(b, detail.GetEstimates(), detail.GetInstances())
		est := estByMachine[resolved]
		card := modelBenchmarkCard{
			Summary:         b,
			ResolvedMachine: resolved,
		}
		if est != nil && est.GetFits() && est.GetTokensPerSec() > 0 {
			card.PredictedTokPerSec = est.GetTokensPerSec()
			card.PredictedMsPerToken = est.GetMsPerToken()
		}
		for _, m := range b.GetModes() {
			var pctPred float64
			if card.PredictedTokPerSec > 0 && m.GetTokPerSec() > 0 {
				pctPred = 100.0 * m.GetTokPerSec() / card.PredictedTokPerSec
			}
			card.Modes = append(card.Modes, modelBenchmarkModeRow{
				Mode:               m,
				PercentOfPredicted: pctPred,
			})
			if m.GetTokPerSec() > view.BestMeasuredTokPerSec {
				view.BestMeasuredTokPerSec = m.GetTokPerSec()
				view.BestMeasuredLabel = m.GetName()
			}
		}
		view.BenchmarkCards = append(view.BenchmarkCards, card)
	}

	for _, inst := range detail.GetInstances() {
		if inst.GetMeasuredTokPerSec() > view.BestMeasuredTokPerSec {
			view.BestMeasuredTokPerSec = inst.GetMeasuredTokPerSec()
			view.BestMeasuredLabel = "live executor"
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
		view.Instances = append(view.Instances, row)
	}

	var buf bytes.Buffer
	if err := mgmtModelTemplate.Execute(&buf, view); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// bestBenchmarkPerfForInstance finds the best matching measured benchmark mode
// for an instance when no live traffic metrics exist (such as in a static
// benchmark snapshot). It prefers an exact PlanHash match and otherwise uses
// the highest-throughput mode for the same model and machine kind.
func bestBenchmarkPerfForInstance(inst *pb.FleetInstance, benchmarks []*pb.BenchmarkSummary) (tokPerSec, msPerToken float64, source string) {
	if inst.GetModel() == "" {
		return 0, 0, ""
	}
	for _, b := range benchmarks {
		if b.GetModel() != inst.GetModel() {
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
	for _, b := range benchmarks {
		if b.GetModel() != inst.GetModel() {
			continue
		}
		if inst.GetMachineKind() != "" && b.GetMachineKind() != "" && !strings.EqualFold(inst.GetMachineKind(), b.GetMachineKind()) {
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
