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
	_ "embed"
	stderrors "errors"
	"fmt"
	"html/template"
	"math"
	"net/http"
	"net/url"
	"strings"

	"k8s.io/klog/v2"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
	"github.com/gke-labs/generation-ai/vxpu/pkg/planner"
)

//go:embed mgmtui/estimates.html
var mgmtEstimatesHTML string

const (
	chartPlotLeft   = 170
	chartPlotRight  = 700
	chartPlotTop    = 16
	chartRowHeight  = 32
	chartBarHeight  = 20
	chartBarOffset  = 6
	chartAxisOffset = 20
	chartBottomPad  = 34
)

var mgmtEstimatesTemplate = template.Must(template.New("mgmt-estimates").Funcs(template.FuncMap{
	"shortHash":     shortHash,
	"pathEscape":    url.PathEscape,
	"joinStrings":   strings.Join,
	"formatBytesGB": formatBytesGB,
	"formatNum":     formatCompactFloat,
	"formatUSD":     formatUSD,
}).Parse(mgmtEstimatesHTML))

func formatBytesGB(b int64) string {
	if b <= 0 {
		return "0 GB"
	}
	return formatCompactFloat(float64(b)/1e9) + " GB"
}

func formatCompactFloat(v float64) string {
	switch {
	case v >= 100:
		return fmt.Sprintf("%.0f", v)
	case v >= 10:
		return fmt.Sprintf("%.1f", v)
	case v >= 0.1 || v == 0:
		return fmt.Sprintf("%.2f", v)
	default:
		return fmt.Sprintf("%.3g", v)
	}
}

func formatUSD(usd float64) string {
	if usd >= 100 {
		return fmt.Sprintf("$%.0f", usd)
	}
	if usd >= 0.01 {
		return fmt.Sprintf("$%.2f", usd)
	}
	return fmt.Sprintf("$%.4f", usd)
}

type estimatesChartBar struct {
	// Machine is the catalog machine name displayed on the left axis.
	Machine string
	// Label is the formatted throughput and latency text placed beside the bar.
	Label string
	// IsGPU reports whether the bar represents a GPU machine.
	IsGPU bool
	// IsCurrent reports whether the bar represents the instance's active machine.
	IsCurrent bool
	// BarY is the SVG y coordinate of the top of the horizontal bar.
	BarY int
	// TextY is the SVG baseline y coordinate for the row's machine and value labels.
	TextY int
	// BarWidth is the horizontal bar length in SVG pixels.
	BarWidth float64
	// LabelX is the SVG x coordinate where the value label starts.
	LabelX float64
}

type estimatesChartTick struct {
	// Label is the formatted tick text rendered below the x axis.
	Label string
	// X is the SVG x coordinate of the vertical gridline and tick label.
	X float64
}

type estimatesChart struct {
	// Height is the total SVG viewBox height in pixels.
	Height int
	// PlotBottom is the SVG y coordinate of the x axis line.
	PlotBottom int
	// AxisLabelY is the SVG baseline y coordinate for x-axis tick labels.
	AxisLabelY int
	// ScaleLabel describes the throughput scale shown above the chart.
	ScaleLabel string
	// Bars lists the feasible machine bars from fastest to slowest.
	Bars []estimatesChartBar
	// Ticks lists the vertical gridlines and axis tick labels.
	Ticks []estimatesChartTick
}

type estimatesPageView struct {
	// Estimates is the protobuf payload describing the instance and catalog estimates.
	Estimates *pb.InstanceEstimates
	// HasPlan reports whether the instance also has an EXPLAIN plan page to link to.
	HasPlan bool
	// FleetHref is the live or relative static link back to the fleet overview page.
	FleetHref string
	// PlanHref is the live or relative static link to the instance EXPLAIN plan page.
	PlanHref string
	// EstimatesJSONHref is the relative static link to estimates.json in static mode.
	EstimatesJSONHref string
	// Static holds read-only snapshot metadata in static export mode, or nil in live mode.
	Static *pb.StaticSnapshotMetadata
	// FeasibleCount is the number of catalog machines that fit the model.
	FeasibleCount int
	// InfeasibleCount is the number of catalog machines that cannot fit the model.
	InfeasibleCount int
	// GPUCount is the number of GPU machines in the catalog comparison.
	GPUCount int
	// CPUCount is the number of pure-CPU machines in the catalog comparison.
	CPUCount int
	// Chart holds the precomputed inline SVG bar chart, or nil when no machine fits.
	Chart *estimatesChart
}

func (s *Server) handleMgmtInstanceEstimates(w http.ResponseWriter, r *http.Request) {
	key := r.PathValue("key")
	est, hasPlan, err := s.instanceEstimates(key)
	if err != nil {
		if stderrors.Is(err, errInstanceNotFound) || stderrors.Is(err, errEstimatesUnavailable) {
			http.Error(w, err.Error(), http.StatusNotFound)
			return
		}
		klog.FromContext(r.Context()).Error(err, "Failed to compute instance hardware estimates", "key", key)
		http.Error(w, fmt.Sprintf("failed to compute hardware estimates: %v", err), http.StatusInternalServerError)
		return
	}
	if acceptsJSON(r) {
		writeProtoJSON(w, r, est)
		return
	}
	htmlBytes, err := RenderEstimatesHTML(est, hasPlan)
	if err != nil {
		klog.FromContext(r.Context()).Error(err, "Failed to render hardware estimates HTML", "key", key)
		http.Error(w, "failed to render hardware estimates", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if _, err := w.Write(htmlBytes); err != nil {
		klog.FromContext(r.Context()).V(2).Info("Failed to write hardware estimates response", "key", key, "error", err)
	}
}

func (s *Server) instanceEstimates(key string) (*pb.InstanceEstimates, bool, error) {
	if s.reconciler == nil {
		return nil, false, errInstanceNotFound
	}
	data, ok := s.reconciler.InstancePlan(key)
	if !ok {
		return nil, false, errInstanceNotFound
	}
	if data.ManifestJSON == "" || data.BindingJSON == "" {
		return nil, false, errEstimatesUnavailable
	}
	artifact, err := planner.ReadArtifact([]byte(data.ManifestJSON), []byte(data.BindingJSON))
	if err != nil {
		return nil, false, fmt.Errorf("read artifact inventory: %w", err)
	}

	s.mu.RLock()
	ref := s.keyModel[key]
	execInfo, hasExec := s.executors[data.Endpoint]
	s.mu.RUnlock()

	modelName := data.Model
	if modelName == "" {
		modelName = ref.Model
	}
	if modelName == "" {
		modelName = key
	}

	var currentMachine, currentKind string
	if hasExec {
		currentMachine, currentKind = currentHardware(&execInfo)
	}

	denseBytes, expertBytes, activeDecodeBytes := planner.ArtifactWeightSummary(artifact)
	est := &pb.InstanceEstimates{
		Key:                key,
		Model:              modelName,
		Artifact:           ref.Artifact,
		CurrentMachine:     currentMachine,
		CurrentMachineKind: currentKind,
		DenseBytes:         denseBytes,
		ExpertBytes:        expertBytes,
		ActiveDecodeBytes:  activeDecodeBytes,
		Estimates:          planner.EstimateCatalog(artifact, currentMachine, nil),
	}
	return est, data.Plan != nil, nil
}

func currentHardware(info *executorInfo) (string, string) {
	var machineName string
	if info.Machine != nil {
		machineName = info.Machine.Name
	} else if matched := machines.Match(info.Probe); matched != nil {
		machineName = matched.Name
	}
	mk, err := executorMachineKind(info)
	if err != nil {
		return machineName, ""
	}
	return machineName, mk
}

type estimatesRenderOptions struct {
	// FleetHref is the link back to the fleet overview page.
	FleetHref string
	// PlanHref is the link to the instance EXPLAIN plan page when HasPlan is true.
	PlanHref string
	// EstimatesJSONHref is the relative link to estimates.json in static mode.
	EstimatesJSONHref string
	// Static holds read-only snapshot metadata when rendering a static site.
	Static *pb.StaticSnapshotMetadata
}

// RenderEstimatesHTML renders an InstanceEstimates payload as a self-contained
// HTML page containing an inline SVG throughput chart and a comparison table.
func RenderEstimatesHTML(est *pb.InstanceEstimates, hasPlan bool) ([]byte, error) {
	opts := estimatesRenderOptions{FleetHref: "/"}
	if hasPlan {
		opts.PlanHref = "/instances/" + url.PathEscape(est.GetKey()) + "/plan"
	}
	return renderEstimatesHTML(est, hasPlan, opts)
}

func renderEstimatesHTML(est *pb.InstanceEstimates, hasPlan bool, opts estimatesRenderOptions) ([]byte, error) {
	view := estimatesPageView{
		Estimates:         est,
		HasPlan:           hasPlan,
		FleetHref:         opts.FleetHref,
		PlanHref:          opts.PlanHref,
		EstimatesJSONHref: opts.EstimatesJSONHref,
		Static:            opts.Static,
		Chart:             buildEstimatesChart(est.GetEstimates()),
	}
	for _, e := range est.GetEstimates() {
		if e.Fits {
			view.FeasibleCount++
		} else {
			view.InfeasibleCount++
		}
		if e.IsGpu {
			view.GPUCount++
		} else {
			view.CPUCount++
		}
	}
	var buf bytes.Buffer
	if err := mgmtEstimatesTemplate.Execute(&buf, view); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func buildEstimatesChart(estimates []*pb.HardwareEstimate) *estimatesChart {
	var feasible []*pb.HardwareEstimate
	minTok, maxTok := math.Inf(1), 0.0
	for _, e := range estimates {
		if !e.Fits || e.TokensPerSec <= 0 {
			continue
		}
		feasible = append(feasible, e)
		minTok = math.Min(minTok, e.TokensPerSec)
		maxTok = math.Max(maxTok, e.TokensPerSec)
	}
	if len(feasible) == 0 {
		return nil
	}

	plotWidth := float64(chartPlotRight - chartPlotLeft)
	scaleLabel, frac, ticks := chartScale(minTok, maxTok, plotWidth)
	bars := make([]estimatesChartBar, 0, len(feasible))
	for i, e := range feasible {
		barW := math.Max(0.02, math.Min(1.0, frac(e.TokensPerSec))) * plotWidth
		barY := chartPlotTop + i*chartRowHeight + chartBarOffset
		label := fmt.Sprintf("%s tok/s (%s ms)", formatCompactFloat(e.TokensPerSec), formatCompactFloat(e.MsPerToken))
		if e.IsCurrent {
			label += " · current"
		}
		bars = append(bars, estimatesChartBar{
			Machine:   e.Machine,
			Label:     label,
			IsGPU:     e.IsGpu,
			IsCurrent: e.IsCurrent,
			BarY:      barY,
			TextY:     barY + chartBarHeight - 5,
			BarWidth:  barW,
			LabelX:    float64(chartPlotLeft) + barW + 8,
		})
	}
	plotBottom := chartPlotTop + len(feasible)*chartRowHeight
	return &estimatesChart{
		Height:     plotBottom + chartBottomPad,
		PlotBottom: plotBottom,
		AxisLabelY: plotBottom + chartAxisOffset,
		ScaleLabel: scaleLabel,
		Bars:       bars,
		Ticks:      ticks,
	}
}

func chartScale(minTok, maxTok, plotWidth float64) (string, func(float64) float64, []estimatesChartTick) {
	if minTok > 0 && maxTok/minTok > 10 {
		frac, ticks := logChartScale(minTok, maxTok, plotWidth)
		return "Estimated single-stream decode throughput (tok/s, log10 scale)", frac, ticks
	}
	frac, ticks := linearChartScale(maxTok, plotWidth)
	return "Estimated single-stream decode throughput (tok/s)", frac, ticks
}

func logChartScale(minTok, maxTok, plotWidth float64) (func(float64) float64, []estimatesChartTick) {
	minExp := math.Floor(math.Log10(minTok))
	maxExp := math.Ceil(math.Log10(maxTok))
	if maxExp <= minExp {
		maxExp = minExp + 1
	}
	frac := func(v float64) float64 {
		return (math.Log10(v) - minExp) / (maxExp - minExp)
	}
	var ticks []estimatesChartTick
	for exp := minExp; exp <= maxExp; exp++ {
		val := math.Pow(10, exp)
		ticks = append(ticks, estimatesChartTick{
			Label: formatChartTick(val),
			X:     float64(chartPlotLeft) + frac(val)*plotWidth,
		})
	}
	return frac, ticks
}

func linearChartScale(maxTok, plotWidth float64) (func(float64) float64, []estimatesChartTick) {
	ceilMax := niceCeil(maxTok)
	frac := func(v float64) float64 { return v / ceilMax }
	ticks := make([]estimatesChartTick, 0, 5)
	for i := 0; i <= 4; i++ {
		val := ceilMax * float64(i) / 4.0
		ticks = append(ticks, estimatesChartTick{
			Label: formatChartTick(val),
			X:     float64(chartPlotLeft) + frac(val)*plotWidth,
		})
	}
	return frac, ticks
}

func niceCeil(v float64) float64 {
	if v <= 0 {
		return 1
	}
	pow := math.Pow(10, math.Floor(math.Log10(v)))
	switch scaled := v / pow; {
	case scaled <= 1:
		return pow
	case scaled <= 2:
		return 2 * pow
	case scaled <= 5:
		return 5 * pow
	default:
		return 10 * pow
	}
}

func formatChartTick(v float64) string {
	switch {
	case v == 0:
		return "0"
	case v < 1:
		return fmt.Sprintf("%g", v)
	case v >= 1000:
		return fmt.Sprintf("%gk", v/1000)
	default:
		return fmt.Sprintf("%.0f", v)
	}
}
