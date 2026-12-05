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

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
	"github.com/gke-labs/generation-ai/vxpu/pkg/router"
)

const (
	maxPromptSummaryRunes = 80
	maxSummaryTokenIDs    = 8
)

var dtypeBytes = map[string]int64{
	"I8":      1,
	"U8":      1,
	"F8_E4M3": 1,
	"BF16":    2,
	"F16":     2,
	"F32":     4,
	"I32":     4,
	"I64":     8,
	"F64":     8,
}

// SpeculationTelemetry holds speculative decoding step metrics derived from raw executor counts.
type SpeculationTelemetry struct {
	// Depth is the fixed draft depth executed during speculative decode steps.
	Depth int32 `json:"depth"`
	// AcceptedDraftsAStep is the mean number of draft tokens accepted per decode step.
	AcceptedDraftsAStep float64 `json:"accepted_drafts_a_step"`
	// TokensAStreamAStep is the mean number of tokens emitted per decode step.
	TokensAStreamAStep float64 `json:"tokens_a_stream_a_step"`
	// MedianDraftMs is the median host wall time spent proposing draft tokens per speculative step in milliseconds.
	MedianDraftMs float64 `json:"median_draft_ms"`
	// MedianVerifyMs is the median host wall time spent running target verification per speculative step in milliseconds.
	MedianVerifyMs float64 `json:"median_verify_ms"`
}

// AskRun holds the timing, memory, and generated token results from one vxpu ask run.
type AskRun struct {
	// PlanHash is the plan identity confirmed by the router for this session.
	PlanHash string `json:"plan_hash,omitempty"`
	// Text is the decoded reply text when running a Chat turn.
	Text string `json:"text,omitempty"`
	// TokenIDs holds the generated token IDs from the Generate turn.
	TokenIDs []int32 `json:"token_ids,omitempty"`
	// Generated is the number of tokens produced by the turn.
	Generated int32 `json:"generated"`
	// PrefillMs is the prefill latency reported by the executor in milliseconds.
	PrefillMs float64 `json:"prefill_ms"`
	// MsPerToken is the decode latency per generated token in milliseconds.
	MsPerToken float64 `json:"ms_per_token"`
	// TokPerSec is the single-stream decode throughput in tokens per second.
	TokPerSec float64 `json:"tok_per_sec"`
	// PeakGPUBytes is the peak GPU memory allocated during the turn in bytes.
	PeakGPUBytes int64 `json:"peak_gpu_bytes"`
	// PercentOfFloor is the achieved decode throughput as a percentage of the HBM bandwidth floor.
	PercentOfFloor float64 `json:"percent_of_floor"`
	// PeakGPUMiB is the peak GPU memory allocated during the turn in MiB.
	PeakGPUMiB float64 `json:"peak_gpu_mib"`
	// SpeculationTelemetry holds speculative decoding metrics when speculation ran during the turn.
	*SpeculationTelemetry
}

// ExplainSummary summarizes the graph segments and planned call sites of the optimized plan.
type ExplainSummary struct {
	// TotalSegments is the number of graph segments in the decode program.
	TotalSegments int `json:"total_segments"`
	// SegmentRun is the execution mode of the first segment.
	SegmentRun string `json:"segment_run"`
	// TotalCallSites is the total number of custom operator call sites in the graph.
	TotalCallSites int `json:"total_call_sites"`
	// PlannedCallSites is the number of call sites with an explicit plan assignment.
	PlannedCallSites int `json:"planned_call_sites"`
}

// BenchReport is the structured benchmark summary written to bench-report.json.
type BenchReport struct {
	// Model is the model repository ID or fixture label that was benchmarked.
	Model string `json:"model"`
	// Machine is the matched catalog machine type name (such as "g2-standard-8"), when known.
	Machine string `json:"machine,omitempty"`
	// MachineKind is the target machine kind used for planning and compilation.
	MachineKind string `json:"machine_kind"`
	// Prompt is the text prompt tokenized for the benchmark, omitted when raw token IDs were supplied.
	Prompt string `json:"prompt,omitempty"`
	// PromptTokenIDs is the resolved sequence of prompt token IDs passed to every benchmark mode.
	PromptTokenIDs []int32 `json:"prompt_token_ids,omitempty"`
	// BandwidthGBs is the assumed HBM bandwidth in GB/s used to compute the latency floor.
	BandwidthGBs float64 `json:"bandwidth_gbs"`
	// ActiveBytesPerToken is the estimated weight bytes read per single-token decode step.
	ActiveBytesPerToken int64 `json:"active_bytes_per_token"`
	// FloorMsPerToken is the theoretical minimum decode latency in milliseconds per token.
	FloorMsPerToken float64 `json:"floor_ms_per_token"`
	// FloorTokPerSec is the theoretical maximum decode throughput in tokens per second.
	FloorTokPerSec float64 `json:"floor_tok_per_sec"`
	// Baseline is the benchmark run using the --plain-torch plan.
	Baseline AskRun `json:"baseline"`
	// Optimized is the benchmark run using the --goal=speed plan.
	Optimized AskRun `json:"optimized"`
	// Speedup is the baseline-to-optimized decode latency ratio.
	Speedup float64 `json:"speedup"`
	// TokensMatch reports whether every benchmark mode matched the baseline greedy token prefix.
	TokensMatch bool `json:"tokens_match"`
	// Explain summarizes the segments and planned call sites of the optimized plan.
	Explain ExplainSummary `json:"explain"`
	// TorchCompile is the optional benchmark run using the --torch-compile plan.
	TorchCompile *AskRun `json:"torch_compile,omitempty"`
	// TorchCompileSpeedup is the baseline-to-torch-compile decode latency ratio.
	TorchCompileSpeedup *float64 `json:"torch_compile_speedup,omitempty"`
	// TorchCompileTokensMatch reports whether the torch-compile run matched the baseline token prefix.
	TorchCompileTokensMatch *bool `json:"torch_compile_tokens_match,omitempty"`
	// DraftModel is the optional draft model repository ID used for speculative decoding.
	DraftModel string `json:"draft_model,omitempty"`
	// Speculative is the optional benchmark run using speculative decoding.
	Speculative *AskRun `json:"speculative,omitempty"`
	// SpeculativeSpeedup is the baseline-to-speculative decode latency ratio.
	SpeculativeSpeedup *float64 `json:"speculative_speedup,omitempty"`
	// SpeculativeTokensMatch reports whether the speculative run matched the baseline token prefix.
	SpeculativeTokensMatch *bool `json:"speculative_tokens_match,omitempty"`
}

// ReportInput collects the measured runs and metadata needed to assemble a BenchReport.
type ReportInput struct {
	// ArtifactDir is the exported model artifact directory containing manifest.json and binding.json.
	ArtifactDir string
	// Model is the model label displayed in the report.
	Model string
	// Machine is the matched catalog machine type name (such as "g2-standard-8"), when known.
	Machine string
	// MachineKind is the target machine kind recorded in the report.
	MachineKind string
	// Prompt is the optional text prompt tokenized for the benchmark.
	Prompt string
	// PromptTokenIDs is the resolved sequence of prompt token IDs passed to every benchmark mode.
	PromptTokenIDs []int32
	// BandwidthGBs is the HBM bandwidth ceiling in GB/s.
	BandwidthGBs float64
	// Baseline is the --plain-torch ask result.
	Baseline AskRun
	// TorchCompile is the optional --torch-compile ask result.
	TorchCompile *AskRun
	// Optimized is the --goal=speed ask result.
	Optimized AskRun
	// Speculative is the optional speculative ask result.
	Speculative *AskRun
	// DraftModel is the optional draft model label for speculative runs.
	DraftModel string
}

type tensorDesc struct {
	Length int64   `json:"length"`
	Shape  []int64 `json:"shape"`
	Dtype  string  `json:"dtype"`
}

type modelConfigDoc struct {
	NumExperts       int64 `json:"num_experts"`
	NumLocalExperts  int64 `json:"num_local_experts"`
	NumExpertsPerTok int64 `json:"num_experts_per_tok"`
	TopKExperts      int64 `json:"top_k_experts"`
}

type manifestDoc struct {
	Config struct {
		modelConfigDoc
		TextConfig *modelConfigDoc `json:"text_config"`
	} `json:"config"`
	Tensors map[string]tensorDesc `json:"tensors"`
}

type bindingDoc struct {
	Bound   map[string]tensorDesc `json:"bound"`
	Stacked map[string]struct {
		Parts [][]string `json:"parts"`
	} `json:"stacked"`
}

func descBytes(d tensorDesc) int64 {
	if d.Length > 0 {
		return d.Length
	}
	elems := int64(1)
	for _, dim := range d.Shape {
		elems *= dim
	}
	elemBytes, ok := dtypeBytes[d.Dtype]
	if !ok {
		elemBytes = 2
	}
	return elems * elemBytes
}

func tokensPrefixMatch(base, cand []int32) bool {
	return len(base) > 0 && len(cand) >= len(base) && slices.Equal(cand[:len(base)], base)
}

func populateRunMetrics(run *AskRun, floorMs float64) {
	if run.MsPerToken > 0 && floorMs > 0 {
		run.PercentOfFloor = floorMs / run.MsPerToken * 100.0
	} else {
		run.PercentOfFloor = 0
	}
	run.PeakGPUMiB = float64(run.PeakGPUBytes) / (1024 * 1024)
}

func scoreCandidateRun(base AskRun, cand AskRun, floorMs float64) (AskRun, float64, bool) {
	populateRunMetrics(&cand, floorMs)
	match := tokensPrefixMatch(base.TokenIDs, cand.TokenIDs)
	var speedup float64
	if base.MsPerToken > 0 && cand.MsPerToken > 0 {
		speedup = base.MsPerToken / cand.MsPerToken
	}
	return cand, speedup, match
}

func isEmbeddingLookupWeight(fqn string) bool {
	return strings.HasSuffix(fqn, "embed_tokens.weight") ||
		strings.HasSuffix(fqn, "embed_tokens_per_layer.weight") ||
		strings.Contains(fqn, ".embed.")
}

func estimateActiveDecodeBytes(manifest manifestDoc, binding bindingDoc) int64 {
	cfg := manifest.Config.modelConfigDoc
	if cfg.NumExperts == 0 && cfg.NumLocalExperts == 0 && manifest.Config.TextConfig != nil {
		cfg = *manifest.Config.TextConfig
	}
	numExperts := max(cfg.NumExperts, cfg.NumLocalExperts, 1)
	topK := max(cfg.NumExpertsPerTok, cfg.TopKExperts, 1)

	var active int64
	for fqn, ref := range binding.Bound {
		nBytes := descBytes(ref)
		switch {
		case isEmbeddingLookupWeight(fqn) && len(ref.Shape) > 0 && ref.Shape[0] > 0:
			active += nBytes / ref.Shape[0]
		case strings.Contains(fqn, ".experts.") && numExperts > 1 && len(ref.Shape) > 0 && ref.Shape[0] == numExperts:
			active += (nBytes / numExperts) * min(topK, numExperts)
		default:
			active += nBytes
		}
	}

	for _, spec := range binding.Stacked {
		if len(spec.Parts) == 0 {
			continue
		}
		var perExpert int64
		for _, t := range spec.Parts[0] {
			if desc, ok := manifest.Tensors[t]; ok {
				perExpert += descBytes(desc)
			}
		}
		rows := int64(len(spec.Parts))
		if rows == numExperts {
			rows = min(topK, rows)
		}
		active += rows * perExpert
	}
	return active
}

func buildExplainSummary(artifactDir, optPlanPath, modelLabel string) (ExplainSummary, error) {
	segments, err := kernelplan.ReadSegments(artifactDir)
	if err != nil {
		return ExplainSummary{}, fmt.Errorf("reading artifact segments: %w", err)
	}
	tree := kernelplan.BuildModelTree(modelLabel, segments)
	optPlan, err := kernelplan.ReadPlan(optPlanPath)
	if err != nil {
		return ExplainSummary{}, fmt.Errorf("reading optimized plan %s: %w", optPlanPath, err)
	}
	if err := kernelplan.AttachPlan(tree, artifactDir, optPlan, nil); err != nil {
		return ExplainSummary{}, fmt.Errorf("attaching optimized plan to model tree: %w", err)
	}
	segRun := planpb.SegmentRun_SEGMENT_RUN_UNSPECIFIED.String()
	segs := tree.GetSegments()
	if len(segs) > 0 {
		segRun = segs[0].GetRun().String()
	}
	return ExplainSummary{
		TotalSegments:    len(segs),
		SegmentRun:       segRun,
		TotalCallSites:   int(tree.GetTotalCallSites()),
		PlannedCallSites: int(tree.GetPlannedCallSites()),
	}, nil
}

func readActiveBytes(artifactDir string) (int64, error) {
	var manifest manifestDoc
	if err := readJSONFile(filepath.Join(artifactDir, "manifest.json"), &manifest); err != nil {
		return 0, err
	}
	var binding bindingDoc
	if err := readJSONFile(filepath.Join(artifactDir, "binding.json"), &binding); err != nil {
		return 0, err
	}
	return estimateActiveDecodeBytes(manifest, binding), nil
}

func readJSONFile(path string, dst any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("reading %s: %w", path, err)
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("parsing %s: %w", path, err)
	}
	return nil
}

// BuildReport assembles a BenchReport from measured runs, artifact metadata, and the EXPLAIN summary.
func BuildReport(in ReportInput, explain ExplainSummary) (*BenchReport, error) {
	active, err := readActiveBytes(in.ArtifactDir)
	if err != nil {
		return nil, err
	}
	var floorMs, floorTokSec float64
	if in.BandwidthGBs > 0 {
		floorMs = float64(active) / (in.BandwidthGBs * 1e9) * 1e3
	}
	if floorMs > 0 {
		floorTokSec = 1000.0 / floorMs
	}

	base := in.Baseline
	populateRunMetrics(&base, floorMs)
	opt, speedup, optMatch := scoreCandidateRun(base, in.Optimized, floorMs)

	report := &BenchReport{
		Model:               in.Model,
		Machine:             in.Machine,
		MachineKind:         in.MachineKind,
		Prompt:              in.Prompt,
		PromptTokenIDs:      slices.Clone(in.PromptTokenIDs),
		BandwidthGBs:        in.BandwidthGBs,
		ActiveBytesPerToken: active,
		FloorMsPerToken:     floorMs,
		FloorTokPerSec:      floorTokSec,
		Baseline:            base,
		Optimized:           opt,
		Speedup:             speedup,
		TokensMatch:         optMatch,
		Explain:             explain,
	}

	if in.TorchCompile != nil {
		tc, tcSpeedup, tcMatch := scoreCandidateRun(base, *in.TorchCompile, floorMs)
		report.TorchCompile = &tc
		report.TorchCompileSpeedup = &tcSpeedup
		report.TorchCompileTokensMatch = &tcMatch
		report.TokensMatch = report.TokensMatch && tcMatch
	}
	if in.Speculative != nil {
		spec, specSpeedup, specMatch := scoreCandidateRun(base, *in.Speculative, floorMs)
		report.DraftModel = in.DraftModel
		report.Speculative = &spec
		report.SpeculativeSpeedup = &specSpeedup
		report.SpeculativeTokensMatch = &specMatch
		report.TokensMatch = report.TokensMatch && specMatch
	}
	return report, nil
}

func formatModeRow(label string, run AskRun, speedup float64) string {
	vram := "n/a"
	if run.PeakGPUMiB > 0 {
		vram = fmt.Sprintf("%.1f", run.PeakGPUMiB)
	}
	return fmt.Sprintf(
		"| %s | %.2f | %.3f | %.2fx | %.1f%% | %s |",
		label, run.TokPerSec, run.MsPerToken, speedup, run.PercentOfFloor, vram,
	)
}

func derefFloat(p *float64) float64 {
	if p == nil {
		return 0
	}
	return *p
}

func formatTokenCount(n int) string {
	if n == 1 {
		return "1 token"
	}
	return fmt.Sprintf("%d tokens", n)
}

func formatPromptSummary(prompt string, tokenIDs []int32) string {
	if prompt != "" {
		clean := strings.Join(strings.Fields(prompt), " ")
		runes := []rune(clean)
		if len(runes) > maxPromptSummaryRunes {
			clean = string(runes[:maxPromptSummaryRunes-3]) + "..."
		}
		quoted := strconv.Quote(clean)
		if strings.Contains(quoted, "`") {
			quoted = "`` " + quoted + " ``"
		} else {
			quoted = "`" + quoted + "`"
		}
		if len(tokenIDs) > 0 {
			return fmt.Sprintf("%s (%s)", quoted, formatTokenCount(len(tokenIDs)))
		}
		return quoted
	}
	if len(tokenIDs) == 0 {
		return ""
	}
	shown := min(len(tokenIDs), maxSummaryTokenIDs)
	parts := make([]string, 0, shown+1)
	for _, id := range tokenIDs[:shown] {
		parts = append(parts, strconv.FormatInt(int64(id), 10))
	}
	if len(tokenIDs) > shown {
		parts = append(parts, "...")
	}
	return fmt.Sprintf("raw token IDs `[%s]` (%s)", strings.Join(parts, ", "), formatTokenCount(len(tokenIDs)))
}

// FormatMarkdown renders the benchmark report as a Markdown summary table.
func FormatMarkdown(r *BenchReport) string {
	identity := "FAIL"
	if r.TokensMatch {
		identity = "PASS"
	}

	lines := []string{
		fmt.Sprintf("## vXPU L4 Benchmark: `%s`", r.Model),
		"",
		fmt.Sprintf(
			"- **Machine**: `%s` (HBM floor: `%.0f GB/s` -> `%.3f ms/tok`, `%.1f tok/s` for `%.2f MiB` active/tok)",
			r.MachineKind, r.BandwidthGBs, r.FloorMsPerToken, r.FloorTokPerSec, float64(r.ActiveBytesPerToken)/(1024*1024),
		),
	}
	if promptSummary := formatPromptSummary(r.Prompt, r.PromptTokenIDs); promptSummary != "" {
		lines = append(lines, fmt.Sprintf("- **Prompt**: %s", promptSummary))
	}
	lines = append(lines,
		fmt.Sprintf("- **Greedy Token Identity**: %s", identity),
		"",
		"| Mode | tok/s | ms/tok | Speedup | % of HBM Floor | Peak GPU VRAM (MiB) |",
		"| --- | ---: | ---: | ---: | ---: | ---: |",
		formatModeRow("Baseline (`--plain-torch`)", r.Baseline, 1.0),
	)
	if r.TorchCompile != nil {
		lines = append(lines, formatModeRow("PyTorch compiled (CUDA)", *r.TorchCompile, derefFloat(r.TorchCompileSpeedup)))
	}
	lines = append(lines, formatModeRow("Optimized (`--goal=speed`)", r.Optimized, r.Speedup))
	if r.Speculative != nil {
		label := "Speculative (`--goal=speed`)"
		if r.DraftModel != "" {
			label = fmt.Sprintf("Speculative (`--goal=speed` + `%s`)", r.DraftModel)
		}
		lines = append(lines, formatModeRow(label, *r.Speculative, derefFloat(r.SpeculativeSpeedup)))
	}
	lines = append(lines,
		"",
		"### EXPLAIN Breakdown",
		"",
		fmt.Sprintf(
			"- **Segments**: %d (`%s`), **Call sites**: %d (planned: %d)",
			r.Explain.TotalSegments, r.Explain.SegmentRun, r.Explain.TotalCallSites, r.Explain.PlannedCallSites,
		),
	)
	if r.Speculative != nil && r.Speculative.SpeculationTelemetry != nil {
		st := r.Speculative.SpeculationTelemetry
		lines = append(lines,
			"",
			"### Speculative Breakdown",
			"",
			fmt.Sprintf(
				"- **Depth**: %d, **Accepted drafts/step**: %.2f, **Tokens/step**: %.2f, **Median draft**: %.3f ms, **Median verify**: %.3f ms",
				st.Depth, st.AcceptedDraftsAStep, st.TokensAStreamAStep, st.MedianDraftMs, st.MedianVerifyMs,
			),
		)
	}
	return strings.Join(lines, "\n") + "\n"
}

// WriteReport writes bench-report.json, bench-summary.md, optional step summary,
// and prints the Markdown summary to stdout without running token verification.
func WriteReport(report *BenchReport, outputDir, stepSummary string, stdout io.Writer) error {
	if err := os.MkdirAll(outputDir, 0o755); err != nil {
		return fmt.Errorf("creating output directory %s: %w", outputDir, err)
	}
	reportBytes, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return fmt.Errorf("marshaling bench report: %w", err)
	}
	reportBytes = append(reportBytes, '\n')
	if err := os.WriteFile(filepath.Join(outputDir, "bench-report.json"), reportBytes, 0o644); err != nil {
		return fmt.Errorf("writing bench-report.json: %w", err)
	}

	md := FormatMarkdown(report)
	if err := os.WriteFile(filepath.Join(outputDir, "bench-summary.md"), []byte(md), 0o644); err != nil {
		return fmt.Errorf("writing bench-summary.md: %w", err)
	}
	if stepSummary != "" {
		if err := appendStepSummary(stepSummary, md); err != nil {
			return err
		}
	}
	if _, err := io.WriteString(stdout, md); err != nil {
		return fmt.Errorf("printing markdown summary: %w", err)
	}
	return nil
}

// WriteAndVerifyReport writes bench-report.json, bench-summary.md, optional step summary,
// prints the Markdown summary to stdout, and fails if greedy token identity does not hold.
func WriteAndVerifyReport(report *BenchReport, outputDir, stepSummary string, stdout, stderr io.Writer) error {
	if err := WriteReport(report, outputDir, stepSummary, stdout); err != nil {
		return err
	}
	return verifyReportTokens(report, stderr)
}

func finalizeBenchmarkOutputs(ctx context.Context, report *BenchReport, outputDir, stepSummary, mgmtURL, mgmtSiteDir, commit, hardware string, stdout, stderr io.Writer) error {
	if err := WriteReport(report, outputDir, stepSummary, stdout); err != nil {
		return err
	}
	if err := snapshotManagementUI(ctx, mgmtURL, mgmtSiteDir, commit, hardware, report); err != nil {
		return fmt.Errorf("snapshotting management UI: %w", err)
	}
	return verifyReportTokens(report, stderr)
}

func appendStepSummary(path, md string) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("opening step summary %s: %w", path, err)
	}
	_, writeErr := f.WriteString(md + "\n")
	closeErr := f.Close()
	if err := errors.Join(writeErr, closeErr); err != nil {
		return fmt.Errorf("writing step summary %s: %w", path, err)
	}
	return nil
}

func verifyReportTokens(report *BenchReport, stderr io.Writer) error {
	if report.TokensMatch {
		return nil
	}
	baseToks := report.Baseline.TokenIDs
	prefix := func(toks []int32) []int32 {
		if len(toks) > len(baseToks) {
			return toks[:len(baseToks)]
		}
		return toks
	}
	var mismatches []string
	if !tokensPrefixMatch(baseToks, report.Optimized.TokenIDs) {
		mismatches = append(mismatches, fmt.Sprintf("ERROR: greedy token mismatch (optimized): base=%v opt=%v", baseToks, prefix(report.Optimized.TokenIDs)))
	}
	if report.TorchCompile != nil && (report.TorchCompileTokensMatch == nil || !*report.TorchCompileTokensMatch) {
		mismatches = append(mismatches, fmt.Sprintf("ERROR: greedy token mismatch (torch-compile): base=%v tc=%v", baseToks, prefix(report.TorchCompile.TokenIDs)))
	}
	if report.Speculative != nil && (report.SpeculativeTokensMatch == nil || !*report.SpeculativeTokensMatch) {
		mismatches = append(mismatches, fmt.Sprintf("ERROR: greedy token mismatch (speculative): base=%v spec=%v", baseToks, prefix(report.Speculative.TokenIDs)))
	}
	for _, msg := range mismatches {
		if _, err := fmt.Fprintln(stderr, msg); err != nil {
			return fmt.Errorf("writing mismatch error (%s): %w", msg, err)
		}
	}
	return fmt.Errorf("greedy token identity check failed")
}

func benchmarkModeProto(name string, run AskRun, speedup float64) *pb.BenchmarkModeResult {
	mode := &pb.BenchmarkModeResult{
		Name:            name,
		PlanHash:        run.PlanHash,
		GeneratedTokens: run.Generated,
		PrefillMs:       run.PrefillMs,
		MsPerToken:      run.MsPerToken,
		TokPerSec:       run.TokPerSec,
		Speedup:         speedup,
		PercentOfFloor:  run.PercentOfFloor,
		PeakGpuBytes:    run.PeakGPUBytes,
	}
	if run.SpeculationTelemetry != nil {
		mode.SpeculationDepth = run.Depth
		mode.AcceptedDraftsAStep = run.AcceptedDraftsAStep
		mode.TokensAStreamAStep = run.TokensAStreamAStep
	}
	return mode
}

// benchmarkSummaryProto builds a sanitized BenchmarkSummary protobuf from a
// BenchReport, omitting prompt text, generated text, and token IDs.
func benchmarkSummaryProto(r *BenchReport) *pb.BenchmarkSummary {
	modes := []*pb.BenchmarkModeResult{
		benchmarkModeProto("Baseline (--plain-torch)", r.Baseline, 1.0),
	}
	if r.TorchCompile != nil {
		modes = append(modes, benchmarkModeProto("PyTorch compiled (CUDA)", *r.TorchCompile, derefFloat(r.TorchCompileSpeedup)))
	}
	modes = append(modes, benchmarkModeProto("Optimized (--goal=speed)", r.Optimized, r.Speedup))
	if r.Speculative != nil {
		label := "Speculative (--goal=speed)"
		if r.DraftModel != "" {
			label = fmt.Sprintf("Speculative (--goal=speed + %s)", r.DraftModel)
		}
		modes = append(modes, benchmarkModeProto(label, *r.Speculative, derefFloat(r.SpeculativeSpeedup)))
	}
	return &pb.BenchmarkSummary{
		Model:               r.Model,
		Machine:             r.Machine,
		MachineKind:         r.MachineKind,
		BandwidthGbs:        r.BandwidthGBs,
		ActiveBytesPerToken: r.ActiveBytesPerToken,
		FloorMsPerToken:     r.FloorMsPerToken,
		FloorTokPerSec:      r.FloorTokPerSec,
		TokensMatch:         r.TokensMatch,
		Modes:               modes,
	}
}

func snapshotManagementUI(ctx context.Context, mgmtURL, outDir, commit, hardware string, report *BenchReport) error {
	if mgmtURL == "" || outDir == "" {
		return nil
	}
	var benchmarks []*pb.BenchmarkSummary
	if report != nil {
		benchmarks = []*pb.BenchmarkSummary{benchmarkSummaryProto(report)}
	}
	meta := &pb.StaticSnapshotMetadata{
		Commit:     commit,
		Source:     "vxpu-bench",
		Hardware:   hardware,
		Benchmarks: benchmarks,
	}
	if err := router.ExportStaticSiteFromURL(ctx, nil, mgmtURL, outDir, meta); err != nil {
		return err
	}
	klog.FromContext(ctx).Info("Exported read-only static management UI snapshot", "dir", outDir)
	return nil
}
