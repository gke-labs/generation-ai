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

package planner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"google.golang.org/protobuf/encoding/protojson"
	"k8s.io/klog/v2"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/kernelplan"
)

const (
	defaultEquivalenceLoadTimeout  = 5 * time.Minute
	defaultEquivalencePollInterval = 100 * time.Millisecond
	defaultEquivalenceMaxNewTokens = int32(16)
)

// EquivalencePlanOptions configures construction of a reference and optimized plan pair from an artifact.
type EquivalencePlanOptions struct {
	// ArtifactDir is the directory containing manifest.json, binding.json, prefill.pt2, and decode.pt2.
	ArtifactDir string
	// MachineKind is the target hardware identifier, such as "cpu:generic:avx2" or "gpu:nvidia l4".
	MachineKind string
	// TreeCommit is the git commit recorded in both plans.
	TreeCommit string
	// TargetOp names a single custom operator, such as "vxpu::int4_linear" or "vxpu::int4_moe", to toggle between reference and optimized bodies.
	TargetOp string
	// ReferenceBody names the kernel body for TargetOp in the reference plan, defaulting to "reference".
	ReferenceBody string
	// OptimizedBody names the kernel body for TargetOp in the optimized plan, such as "gpu_triton".
	OptimizedBody string
	// ReferencePlainTorch forces every segment in the reference plan to run as SEGMENT_RUN_PLAIN_TORCH.
	ReferencePlainTorch bool
	// OptimizedPlainTorch forces every segment in the optimized plan to run as SEGMENT_RUN_PLAIN_TORCH.
	OptimizedPlainTorch bool
	// OptimizedGoal selects the planning goal for the optimized plan when TargetOp is empty or OptimizedPlainTorch is false.
	OptimizedGoal planpb.PlanGoal
	// RowCounts overrides the decode row counts evaluated during kernel body selection, defaulting to [1].
	RowCounts []int
	// Catalog overrides the embedded kernel catalog when non-nil.
	Catalog *planpb.KernelCatalog
}

// VerifyEquivalenceOptions configures Go-driven equivalence verification across two execution plans.
type VerifyEquivalenceOptions struct {
	// ArtifactDir is the directory containing manifest.json, binding.json, prefill.pt2, and decode.pt2.
	ArtifactDir string
	// ReferencePlan is the unoptimized reference execution plan.
	ReferencePlan *planpb.PlanFile
	// OptimizedPlan is the optimized execution plan to compare against ReferencePlan.
	OptimizedPlan *planpb.PlanFile
	// ReferenceSwitches holds optional coordinator switches merged into the reference load request.
	ReferenceSwitches map[string]string
	// OptimizedSwitches holds optional coordinator switches merged into the optimized load request.
	OptimizedSwitches map[string]string
	// Prompts holds the deterministic input token sequences executed under both plans.
	Prompts [][]int32
	// MaxNewTokens is the number of greedy tokens generated for each prompt.
	MaxNewTokens int32
	// TargetOp names the custom operator toggled between the two plans, when verifying a single op replacement.
	TargetOp string
	// ReferenceBody names the expected kernel body for TargetOp in the reference plan.
	ReferenceBody string
	// OptimizedBody names the expected kernel body for TargetOp in the optimized plan.
	OptimizedBody string
	// LoadTimeout bounds how long the verifier waits for each model load to reach LOAD_STATE_READY.
	LoadTimeout time.Duration
	// PollInterval controls how often the verifier polls GetLoad while a model is loading.
	PollInterval time.Duration
}

// DecodeRunResult holds the outputs, timing, and observed operator bodies captured from one executor run.
type DecodeRunResult struct {
	// PlanHash is the plan identity reported by the executor after loading the plan.
	PlanHash string
	// PromptTokens holds the generated token sequence for each prompt in request order.
	PromptTokens [][]int32
	// MsPerToken is the mean decode latency per generated token across all prompts, in milliseconds.
	MsPerToken float64
	// PrefillMs is the mean prefill latency across all prompts, in milliseconds.
	PrefillMs float64
	// ObservedBodies maps each custom operator name to the sorted unique kernel bodies reported in telemetry.
	ObservedBodies map[string][]string
}

type opSiteChoice struct {
	site       string
	body       string
	plainTorch bool
}

// BuildEquivalencePlans builds an unoptimized reference plan and an optimized plan for an artifact.
func BuildEquivalencePlans(ctx context.Context, opts EquivalencePlanOptions) (*planpb.PlanFile, *planpb.PlanFile, error) {
	if opts.ArtifactDir == "" {
		return nil, nil, errors.New("artifact directory is required")
	}
	if opts.MachineKind == "" {
		return nil, nil, errors.New("machine kind is required")
	}
	manifestBytes, bindingBytes, _, decodeBytes, err := readArtifactFiles(opts.ArtifactDir, false)
	if err != nil {
		return nil, nil, err
	}

	refTable, optTable, err := planTablesForOptions(opts, decodeBytes, manifestBytes, bindingBytes)
	if err != nil {
		return nil, nil, err
	}

	base := kernelplan.EmitOptions{
		ManifestBytes: manifestBytes,
		BindingBytes:  bindingBytes,
		DecodeGraph:   decodeBytes,
		TreeCommit:    opts.TreeCommit,
		RowCounts:     opts.RowCounts,
		MachineKind:   opts.MachineKind,
		Catalog:       opts.Catalog,
	}
	if base.TreeCommit == "" {
		base.TreeCommit = "equivalence"
	}
	if len(base.RowCounts) == 0 {
		base.RowCounts = []int{1}
	}

	refPlan, err := buildSinglePlan(ctx, base, planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH, refTable, opts.ReferencePlainTorch)
	if err != nil {
		return nil, nil, fmt.Errorf("plan reference artifact: %w", err)
	}
	optGoal := opts.OptimizedGoal
	if optGoal == planpb.PlanGoal_PLAN_GOAL_PASS_THROUGH && opts.TargetOp == "" {
		optGoal = planpb.PlanGoal_PLAN_GOAL_SPEED
	}
	optPlan, err := buildSinglePlan(ctx, base, optGoal, optTable, opts.OptimizedPlainTorch)
	if err != nil {
		return nil, nil, fmt.Errorf("plan optimized artifact: %w", err)
	}
	return refPlan, optPlan, nil
}

func planTablesForOptions(opts EquivalencePlanOptions, decodeBytes, manifestBytes, bindingBytes []byte) (*planpb.KernelTable, *planpb.KernelTable, error) {
	if opts.TargetOp != "" {
		refBody := opts.ReferenceBody
		if refBody == "" {
			refBody = "reference"
		}
		if opts.OptimizedBody == "" {
			return nil, nil, fmt.Errorf("optimized body is required for target op %q", opts.TargetOp)
		}
		return &planpb.KernelTable{Sites: []*planpb.SiteEntry{{Op: opts.TargetOp, Impl: refBody}}},
			&planpb.KernelTable{Sites: []*planpb.SiteEntry{{Op: opts.TargetOp, Impl: opts.OptimizedBody}}},
			nil
	}
	refTable, err := referenceTableForDecodeGraph(decodeBytes, manifestBytes, bindingBytes, opts.Catalog)
	if err != nil {
		return nil, nil, err
	}
	return refTable, nil, nil
}

func referenceTableForDecodeGraph(decodeBytes, manifestBytes, bindingBytes []byte, cat *planpb.KernelCatalog) (*planpb.KernelTable, error) {
	if cat == nil {
		var err error
		cat, err = kernelplan.DefaultKernelCatalog()
		if err != nil {
			return nil, fmt.Errorf("load kernel catalog: %w", err)
		}
	}
	hasReference := make(map[string]bool)
	for _, b := range cat.GetBodies() {
		if b.GetName() == "reference" {
			hasReference[b.GetOp()] = true
		}
	}
	segs, err := kernelplan.ReadSegmentsFromBytes(decodeBytes, manifestBytes, bindingBytes)
	if err != nil {
		return nil, fmt.Errorf("read decode segments: %w", err)
	}
	seen := make(map[string]bool)
	var ops []string
	for _, seg := range segs {
		for _, cs := range seg.GetCallSites() {
			op := cs.GetOp()
			if hasReference[op] && !seen[op] {
				seen[op] = true
				ops = append(ops, op)
			}
		}
	}
	if len(ops) == 0 {
		return nil, nil
	}
	sort.Strings(ops)
	entries := make([]*planpb.SiteEntry, 0, len(ops))
	for _, op := range ops {
		entries = append(entries, &planpb.SiteEntry{Op: op, Impl: "reference"})
	}
	return &planpb.KernelTable{Sites: entries}, nil
}

func buildSinglePlan(
	ctx context.Context,
	base kernelplan.EmitOptions,
	goal planpb.PlanGoal,
	table *planpb.KernelTable,
	plainTorch bool,
) (*planpb.PlanFile, error) {
	emit := base
	emit.Goal = goal
	emit.Table = table
	pf, err := kernelplan.PlanArtifact(ctx, emit)
	if err != nil {
		return nil, err
	}
	if plainTorch {
		if err := forcePlainTorchSegments(pf); err != nil {
			return nil, fmt.Errorf("lock plan to plain torch: %w", err)
		}
	}
	return pf, nil
}

// KernelTableFromPlan derives a KernelTable from a PlanFile's primary program's chosen site bodies and knobs.
// When every call site of an operator uses the same body, it emits one operator-wide entry so
// both eager and lowered dispatch honor the choice.
func KernelTableFromPlan(plan *planpb.PlanFile) (*planpb.KernelTable, error) {
	if plan == nil {
		return nil, nil
	}
	prog := kernelplan.PrimaryProgram(plan)
	if prog == nil {
		return nil, nil
	}
	byOp := collectOpSiteChoices(plan)
	ops := make([]string, 0, len(byOp))
	for op := range byOp {
		ops = append(ops, op)
	}
	sort.Strings(ops)

	var entries []*planpb.SiteEntry
	for _, op := range ops {
		opEntries, err := siteEntriesForOp(op, byOp[op])
		if err != nil {
			return nil, err
		}
		entries = append(entries, opEntries...)
	}
	if len(entries) == 0 && prog.Knobs == nil {
		return nil, nil
	}
	return &planpb.KernelTable{Sites: entries, Knobs: prog.Knobs}, nil
}

func collectOpSiteChoices(plan *planpb.PlanFile) map[string][]opSiteChoice {
	prog := kernelplan.PrimaryProgram(plan)
	if prog == nil {
		return nil
	}
	siteBody := make(map[string]string, len(prog.Sites))
	for _, s := range prog.Sites {
		if s != nil && s.Id != "" && s.Body != "" {
			siteBody[s.Id] = s.Body
		}
	}
	byOp := make(map[string][]opSiteChoice)
	for _, seg := range prog.Segments {
		if seg == nil {
			continue
		}
		plainTorch := seg.GetRun() == planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH ||
			seg.GetRun() == planpb.SegmentRun_SEGMENT_RUN_UNSPECIFIED
		for _, cs := range seg.CallSites {
			if cs == nil || cs.Op == "" {
				continue
			}
			body := cs.Body
			if b, ok := siteBody[cs.Node]; ok && b != "" {
				body = b
			}
			byOp[cs.Op] = append(byOp[cs.Op], opSiteChoice{
				site:       cs.Site,
				body:       body,
				plainTorch: plainTorch,
			})
		}
	}
	return byOp
}

func siteEntriesForOp(op string, choices []opSiteChoice) ([]*planpb.SiteEntry, error) {
	first := choices[0].body
	uniform := true
	for _, c := range choices[1:] {
		if c.body != first {
			uniform = false
			break
		}
	}
	if uniform {
		if first == "" {
			return nil, nil
		}
		return []*planpb.SiteEntry{{Op: op, Impl: first}}, nil
	}
	seenSite := make(map[string]string, len(choices))
	for _, c := range choices {
		if c.plainTorch {
			return nil, fmt.Errorf("op %q mixes bodies across sites in a plain-torch segment, which cannot dispatch site-scoped overrides", op)
		}
		if c.site == "" {
			return nil, fmt.Errorf("op %q mixes bodies across unnamed sites", op)
		}
		if prev, ok := seenSite[c.site]; ok && prev != c.body {
			return nil, fmt.Errorf("op %q at site %q mixes bodies %q and %q", op, c.site, prev, c.body)
		}
		seenSite[c.site] = c.body
	}
	sites := make([]string, 0, len(seenSite))
	for s, body := range seenSite {
		if body != "" {
			sites = append(sites, s)
		}
	}
	sort.Strings(sites)
	entries := make([]*planpb.SiteEntry, 0, len(sites))
	for _, s := range sites {
		siteCopy := s
		entries = append(entries, &planpb.SiteEntry{Op: op, Site: &siteCopy, Impl: seenSite[s]})
	}
	return entries, nil
}

// VerifyPlanEquivalence executes both the reference plan and the optimized plan on exec using
// deterministic greedy prompts and returns a structured equivalence report computed in Go.
func VerifyPlanEquivalence(ctx context.Context, exec pb.ExecutorClient, opts VerifyEquivalenceOptions) (*planpb.PlanEquivalenceReport, error) {
	if err := validateVerifyOptions(&opts); err != nil {
		return nil, err
	}
	manifestBytes, bindingBytes, prefillBytes, decodeBytes, err := readArtifactFiles(opts.ArtifactDir, true)
	if err != nil {
		return nil, err
	}

	log := klog.FromContext(ctx)
	log.Info("verifying plan equivalence",
		"artifact", opts.ArtifactDir,
		"referencePlanHash", opts.ReferencePlan.GetPlanHash(),
		"optimizedPlanHash", opts.OptimizedPlan.GetPlanHash(),
		"targetOp", opts.TargetOp,
		"prompts", len(opts.Prompts),
		"maxNewTokens", opts.MaxNewTokens)

	refRun, err := executePlanForEquivalence(ctx, exec, manifestBytes, bindingBytes, prefillBytes, decodeBytes,
		opts.ReferencePlan, opts.ReferenceSwitches, opts.Prompts, opts.MaxNewTokens, opts.LoadTimeout, opts.PollInterval)
	if err != nil {
		return nil, fmt.Errorf("execute reference plan: %w", err)
	}
	optRun, err := executePlanForEquivalence(ctx, exec, manifestBytes, bindingBytes, prefillBytes, decodeBytes,
		opts.OptimizedPlan, opts.OptimizedSwitches, opts.Prompts, opts.MaxNewTokens, opts.LoadTimeout, opts.PollInterval)
	if err != nil {
		return nil, fmt.Errorf("execute optimized plan: %w", err)
	}

	report := CompareDecodeRuns(opts, refRun, optRun)
	log.Info("plan equivalence check finished",
		"equivalent", report.Equivalent,
		"discrepancy", report.Discrepancy,
		"referenceMsPerToken", report.GetTiming().GetReferenceMsPerToken(),
		"optimizedMsPerToken", report.GetTiming().GetOptimizedMsPerToken(),
		"speedup", report.GetTiming().GetSpeedup())
	return report, nil
}

func validateVerifyOptions(opts *VerifyEquivalenceOptions) error {
	if opts.ArtifactDir == "" {
		return errors.New("artifact directory is required")
	}
	if opts.ReferencePlan == nil || opts.OptimizedPlan == nil {
		return errors.New("both reference and optimized plans are required")
	}
	if opts.ReferencePlan.GetPlanHash() == "" {
		return errors.New("reference plan must have a non-empty plan_hash")
	}
	if opts.OptimizedPlan.GetPlanHash() == "" {
		return errors.New("optimized plan must have a non-empty plan_hash")
	}
	if opts.TargetOp != "" {
		if opts.ReferenceBody == "" {
			opts.ReferenceBody = "reference"
		}
		if opts.OptimizedBody == "" {
			return fmt.Errorf("optimized body is required for target op %q", opts.TargetOp)
		}
	}
	if len(opts.Prompts) == 0 {
		return errors.New("at least one deterministic prompt is required")
	}
	if opts.MaxNewTokens <= 0 {
		opts.MaxNewTokens = defaultEquivalenceMaxNewTokens
	}
	if opts.LoadTimeout <= 0 {
		opts.LoadTimeout = defaultEquivalenceLoadTimeout
	}
	if opts.PollInterval <= 0 {
		opts.PollInterval = defaultEquivalencePollInterval
	}
	return nil
}

// CompareDecodeRuns judges token equivalence, plan identity, observed op bodies, and latency
// speedup between two completed decode runs in Go.
func CompareDecodeRuns(opts VerifyEquivalenceOptions, ref, opt *DecodeRunResult) *planpb.PlanEquivalenceReport {
	report := &planpb.PlanEquivalenceReport{
		Equivalent:        true,
		ReferencePlanHash: opts.ReferencePlan.GetPlanHash(),
		OptimizedPlanHash: opts.OptimizedPlan.GetPlanHash(),
		TargetOp:          opts.TargetOp,
		ReferenceBody:     opts.ReferenceBody,
		OptimizedBody:     opts.OptimizedBody,
	}
	if ref == nil || opt == nil {
		report.Equivalent = false
		report.Discrepancy = "missing reference or optimized decode run result"
		return report
	}
	if report.ReferencePlanHash == "" {
		report.ReferencePlanHash = ref.PlanHash
	}
	if report.OptimizedPlanHash == "" {
		report.OptimizedPlanHash = opt.PlanHash
	}
	if opts.TargetOp != "" {
		if report.ReferenceBody == "" {
			report.ReferenceBody = "reference"
		}
		report.ReferenceObservedBodies = append([]string(nil), ref.ObservedBodies[opts.TargetOp]...)
		report.OptimizedObservedBodies = append([]string(nil), opt.ObservedBodies[opts.TargetOp]...)
	}
	report.Timing = buildDecodeTiming(ref.MsPerToken, opt.MsPerToken, ref.PrefillMs, opt.PrefillMs)

	issues := checkPlanIdentityAndBodies(opts, ref, opt, report)
	promptResults, promptIssues := compareAllPrompts(opts.Prompts, ref.PromptTokens, opt.PromptTokens)
	report.Prompts = promptResults
	issues = append(issues, promptIssues...)
	if len(issues) > 0 {
		report.Equivalent = false
		report.Discrepancy = strings.Join(issues, "; ")
	}
	return report
}

func checkPlanIdentityAndBodies(
	opts VerifyEquivalenceOptions,
	ref, opt *DecodeRunResult,
	report *planpb.PlanEquivalenceReport,
) []string {
	var issues []string
	if want := opts.ReferencePlan.GetPlanHash(); want == "" {
		issues = append(issues, "reference plan has empty plan_hash")
	} else if ref.PlanHash != want {
		issues = append(issues, fmt.Sprintf("reference plan_hash mismatch: executor reported %q, want %q", ref.PlanHash, want))
	}
	if want := opts.OptimizedPlan.GetPlanHash(); want == "" {
		issues = append(issues, "optimized plan has empty plan_hash")
	} else if opt.PlanHash != want {
		issues = append(issues, fmt.Sprintf("optimized plan_hash mismatch: executor reported %q, want %q", opt.PlanHash, want))
	}
	if opts.TargetOp != "" {
		issues = append(issues, checkTargetOpBodies(opts.TargetOp, report.ReferenceBody, opts.OptimizedBody,
			report.ReferenceObservedBodies, report.OptimizedObservedBodies)...)
		return issues
	}
	issues = append(issues, checkPlannedBodies("reference", opts.ReferencePlan, ref.ObservedBodies)...)
	issues = append(issues, checkPlannedBodies("optimized", opts.OptimizedPlan, opt.ObservedBodies)...)
	return issues
}

func checkTargetOpBodies(op, refBody, optBody string, refObserved, optObserved []string) []string {
	var issues []string
	if refBody == "" {
		refBody = "reference"
	}
	if !slices.Contains(refObserved, refBody) {
		issues = append(issues, fmt.Sprintf("reference run for %s observed bodies %v, expected %q", op, refObserved, refBody))
	}
	if optBody == "" {
		issues = append(issues, fmt.Sprintf("optimized body is required for %s", op))
	} else if !slices.Contains(optObserved, optBody) {
		issues = append(issues, fmt.Sprintf("optimized run for %s observed bodies %v, expected %q", op, optObserved, optBody))
	}
	return issues
}

func checkPlannedBodies(label string, plan *planpb.PlanFile, observed map[string][]string) []string {
	byOp := collectOpSiteChoices(plan)
	ops := make([]string, 0, len(byOp))
	for op := range byOp {
		ops = append(ops, op)
	}
	sort.Strings(ops)

	var issues []string
	for _, op := range ops {
		expectedSet := make(map[string]struct{})
		for _, c := range byOp[op] {
			if c.body != "" {
				expectedSet[c.body] = struct{}{}
			}
		}
		if len(expectedSet) == 0 {
			continue
		}
		expected := make([]string, 0, len(expectedSet))
		for b := range expectedSet {
			expected = append(expected, b)
		}
		sort.Strings(expected)
		got := observed[op]
		for _, want := range expected {
			if !slices.Contains(got, want) {
				issues = append(issues, fmt.Sprintf("%s run for %s observed bodies %v, expected %q", label, op, got, want))
			}
		}
	}
	return issues
}

func compareAllPrompts(prompts, refTokens, optTokens [][]int32) ([]*planpb.PromptEquivalence, []string) {
	var issues []string
	if len(refTokens) != len(optTokens) {
		issues = append(issues, fmt.Sprintf("prompt count mismatch: reference produced %d prompts, optimized produced %d",
			len(refTokens), len(optTokens)))
	}
	n := min(len(refTokens), len(optTokens))
	results := make([]*planpb.PromptEquivalence, 0, n)
	for i := 0; i < n; i++ {
		pe := comparePromptTokens(i, promptAt(prompts, i), refTokens[i], optTokens[i])
		results = append(results, pe)
		if !pe.Equivalent {
			if pe.ReferenceToken != nil && pe.OptimizedToken != nil {
				issues = append(issues, fmt.Sprintf("prompt %d token mismatch at position %d: reference=%d, optimized=%d",
					i, pe.GetMismatchPosition(), pe.GetReferenceToken(), pe.GetOptimizedToken()))
			} else {
				issues = append(issues, fmt.Sprintf("prompt %d length mismatch at position %d: reference=%d tokens, optimized=%d tokens",
					i, pe.GetMismatchPosition(), len(pe.ReferenceTokens), len(pe.OptimizedTokens)))
			}
		}
	}
	return results, issues
}

// MarshalEquivalenceReportJSON encodes a PlanEquivalenceReport as indented protojson.
func MarshalEquivalenceReportJSON(report *planpb.PlanEquivalenceReport) ([]byte, error) {
	if report == nil {
		return nil, errors.New("equivalence report is nil")
	}
	opts := protojson.MarshalOptions{Indent: "  ", EmitDefaultValues: true}
	return opts.Marshal(report)
}

// UnmarshalEquivalenceReportJSON decodes a PlanEquivalenceReport from protojson bytes.
func UnmarshalEquivalenceReportJSON(data []byte) (*planpb.PlanEquivalenceReport, error) {
	var report planpb.PlanEquivalenceReport
	opts := protojson.UnmarshalOptions{DiscardUnknown: false}
	if err := opts.Unmarshal(data, &report); err != nil {
		return nil, fmt.Errorf("unmarshal equivalence report: %w", err)
	}
	return &report, nil
}

func executePlanForEquivalence(
	ctx context.Context,
	exec pb.ExecutorClient,
	manifestBytes, bindingBytes, prefillBytes, decodeBytes []byte,
	plan *planpb.PlanFile,
	extraSwitches map[string]string,
	prompts [][]int32,
	maxNewTokens int32,
	loadTimeout, pollInterval time.Duration,
) (*DecodeRunResult, error) {
	if exec == nil {
		return nil, errors.New("executor client is required")
	}
	planHash, err := loadAndWaitForPlan(ctx, exec, manifestBytes, bindingBytes, prefillBytes, decodeBytes,
		plan, extraSwitches, loadTimeout, pollInterval)
	if err != nil {
		return nil, err
	}

	res := &DecodeRunResult{
		PlanHash:     planHash,
		PromptTokens: make([][]int32, 0, len(prompts)),
	}
	observedSets := make(map[string]map[string]struct{})
	var totalMsPerToken, totalPrefillMs float64
	var msCount, prefillCount int

	for i, inputIDs := range prompts {
		toks, msPerTok, prefillMs, sessHash, err := executeSinglePrompt(ctx, exec, i, inputIDs, maxNewTokens, observedSets)
		if err != nil {
			return nil, err
		}
		if res.PlanHash == "" {
			res.PlanHash = sessHash
		}
		if msPerTok > 0 {
			totalMsPerToken += msPerTok
			msCount++
		}
		if prefillMs > 0 {
			totalPrefillMs += prefillMs
			prefillCount++
		}
		res.PromptTokens = append(res.PromptTokens, toks)
	}

	if msCount > 0 {
		res.MsPerToken = totalMsPerToken / float64(msCount)
	}
	if prefillCount > 0 {
		res.PrefillMs = totalPrefillMs / float64(prefillCount)
	}
	res.ObservedBodies = sortedObservedBodies(observedSets)
	return res, nil
}

func loadAndWaitForPlan(
	ctx context.Context,
	exec pb.ExecutorClient,
	manifestBytes, bindingBytes, prefillBytes, decodeBytes []byte,
	plan *planpb.PlanFile,
	extraSwitches map[string]string,
	loadTimeout, pollInterval time.Duration,
) (string, error) {
	switches, err := buildLoadSwitches(plan, extraSwitches)
	if err != nil {
		return "", err
	}
	loadResp, err := exec.LoadModel(ctx, &pb.LoadModelRequest{
		ManifestJson: string(manifestBytes),
		BindingJson:  string(bindingBytes),
		PrefillGraph: prefillBytes,
		DecodeGraph:  decodeBytes,
		Plan:         switches,
		PlanFile:     plan,
		Goal:         plan.GetGoal(),
	})
	if err != nil {
		return "", fmt.Errorf("LoadModel RPC: %w", err)
	}
	if !loadResp.GetSuccess() {
		return "", fmt.Errorf("LoadModel rejected plan %q", plan.GetPlanHash())
	}
	return waitForExecutorReady(ctx, exec, loadTimeout, pollInterval)
}

func executeSinglePrompt(
	ctx context.Context,
	exec pb.ExecutorClient,
	idx int,
	inputIDs []int32,
	maxNewTokens int32,
	observedSets map[string]map[string]struct{},
) ([]int32, float64, float64, string, error) {
	sess, err := exec.NewSession(ctx, &pb.NewSessionRequest{})
	if err != nil {
		return nil, 0, 0, "", fmt.Errorf("prompt %d NewSession RPC: %w", idx, err)
	}
	doSample := false
	ignoreEOS := true
	maxToks := maxNewTokens
	stream, err := exec.Execute(ctx, &pb.ExecuteRequest{
		Request: &pb.GenerateRequest{
			SessionId:    sess.GetSessionId(),
			InputIds:     inputIDs,
			MaxNewTokens: &maxToks,
			DoSample:     &doSample,
			IgnoreEos:    &ignoreEOS,
		},
		Telemetry: pb.Telemetry_TELEMETRY_SUMMARY,
	})
	if err != nil {
		return nil, 0, 0, "", fmt.Errorf("prompt %d Execute RPC: %w", idx, err)
	}

	var tokens []int32
	var msPerToken, prefillMs float64
	for {
		msg, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, 0, 0, "", fmt.Errorf("prompt %d Execute stream: %w", idx, err)
		}
		resp := msg.GetResponse()
		if resp == nil {
			continue
		}
		if resp.GetDone() {
			msPerToken = float64(resp.GetMsPerToken())
			prefillMs = float64(resp.GetPrefillMs())
			if tel := msg.GetTelemetryJson(); tel != "" {
				if err := mergeTelemetryObservedBodies(tel, observedSets); err != nil {
					return nil, 0, 0, "", fmt.Errorf("prompt %d parse telemetry: %w", idx, err)
				}
			}
			break
		}
		tokens = append(tokens, resp.GetTokenIds()...)
	}
	return tokens, msPerToken, prefillMs, sess.GetPlanHash(), nil
}

func sortedObservedBodies(observedSets map[string]map[string]struct{}) map[string][]string {
	out := make(map[string][]string, len(observedSets))
	for op, set := range observedSets {
		bodies := make([]string, 0, len(set))
		for body := range set {
			bodies = append(bodies, body)
		}
		sort.Strings(bodies)
		out[op] = bodies
	}
	return out
}

func waitForExecutorReady(ctx context.Context, exec pb.ExecutorClient, timeout, pollInterval time.Duration) (string, error) {
	deadline := time.Now().Add(timeout)
	for {
		status, err := exec.GetLoad(ctx, &pb.GetLoadRequest{})
		if err != nil {
			return "", fmt.Errorf("GetLoad RPC: %w", err)
		}
		switch status.GetState() {
		case pb.LoadState_LOAD_STATE_READY:
			return status.GetPlanHash(), nil
		case pb.LoadState_LOAD_STATE_FAILED:
			return "", fmt.Errorf("executor load failed: %s", status.GetError())
		case pb.LoadState_LOAD_STATE_NONE:
			return "", errors.New("executor reports LOAD_STATE_NONE after LoadModel")
		}
		if time.Now().After(deadline) {
			return "", fmt.Errorf("timed out waiting for executor load after %s", timeout)
		}
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-time.After(pollInterval):
		}
	}
}

func buildLoadSwitches(plan *planpb.PlanFile, extra map[string]string) (map[string]string, error) {
	out := make(map[string]string, len(extra)+1)
	for k, v := range extra {
		out[k] = v
	}
	if _, alreadySet := out["VXPU_PLAN_TABLE"]; !alreadySet {
		table, err := KernelTableFromPlan(plan)
		if err != nil {
			return nil, fmt.Errorf("derive kernel table from plan: %w", err)
		}
		if table != nil {
			data, err := protojson.MarshalOptions{UseProtoNames: true}.Marshal(table)
			if err != nil {
				return nil, fmt.Errorf("marshal kernel table: %w", err)
			}
			out["VXPU_PLAN_TABLE"] = string(data)
		}
	}
	if len(out) == 0 {
		return nil, nil
	}
	return out, nil
}

func forcePlainTorchSegments(plan *planpb.PlanFile) error {
	for _, prog := range plan.GetPrograms() {
		for _, seg := range prog.GetSegments() {
			if seg == nil {
				continue
			}
			seg.Run = planpb.SegmentRun_SEGMENT_RUN_PLAIN_TORCH
			seg.PackageKey = ""
		}
	}
	plan.PlanHash = ""
	return kernelplan.EnsurePlanIdentity(plan)
}

func readArtifactFiles(artifactDir string, needPrefill bool) ([]byte, []byte, []byte, []byte, error) {
	manifestBytes, err := os.ReadFile(filepath.Join(artifactDir, "manifest.json"))
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("read manifest.json: %w", err)
	}
	bindingBytes, err := os.ReadFile(filepath.Join(artifactDir, "binding.json"))
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("read binding.json: %w", err)
	}
	decodeBytes, err := os.ReadFile(filepath.Join(artifactDir, "decode.pt2"))
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("read decode.pt2: %w", err)
	}
	if !needPrefill {
		return manifestBytes, bindingBytes, nil, decodeBytes, nil
	}
	prefillBytes, err := os.ReadFile(filepath.Join(artifactDir, "prefill.pt2"))
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("read prefill.pt2: %w", err)
	}
	return manifestBytes, bindingBytes, prefillBytes, decodeBytes, nil
}

func comparePromptTokens(index int, inputIDs, refTokens, optTokens []int32) *planpb.PromptEquivalence {
	pe := &planpb.PromptEquivalence{
		PromptIndex:     int32(index),
		InputIds:        append([]int32(nil), inputIDs...),
		ReferenceTokens: append([]int32(nil), refTokens...),
		OptimizedTokens: append([]int32(nil), optTokens...),
		Equivalent:      true,
	}
	minLen := min(len(refTokens), len(optTokens))
	for pos := 0; pos < minLen; pos++ {
		if refTokens[pos] != optTokens[pos] {
			p := int32(pos)
			r := refTokens[pos]
			o := optTokens[pos]
			pe.Equivalent = false
			pe.MismatchPosition = &p
			pe.ReferenceToken = &r
			pe.OptimizedToken = &o
			return pe
		}
	}
	if len(refTokens) != len(optTokens) {
		p := int32(minLen)
		pe.Equivalent = false
		pe.MismatchPosition = &p
	}
	return pe
}

func promptAt(prompts [][]int32, idx int) []int32 {
	if idx < 0 || idx >= len(prompts) {
		return nil
	}
	return prompts[idx]
}

func buildDecodeTiming(refMs, optMs, refPrefillMs, optPrefillMs float64) *planpb.EquivalenceTiming {
	var speedup float64
	if refMs > 0 && optMs > 0 {
		speedup = refMs / optMs
	}
	return &planpb.EquivalenceTiming{
		ReferenceMsPerToken: refMs,
		OptimizedMsPerToken: optMs,
		ReferencePrefillMs:  refPrefillMs,
		OptimizedPrefillMs:  optPrefillMs,
		Speedup:             speedup,
	}
}

type telemetryPlanDoc struct {
	Plan struct {
		Selected map[string][]string `json:"selected"`
	} `json:"plan"`
}

func mergeTelemetryObservedBodies(telemetryJSON string, out map[string]map[string]struct{}) error {
	var doc telemetryPlanDoc
	if err := json.Unmarshal([]byte(telemetryJSON), &doc); err != nil {
		return fmt.Errorf("unmarshal telemetry_json: %w", err)
	}
	for op, impls := range doc.Plan.Selected {
		for _, impl := range impls {
			if impl == "" {
				continue
			}
			set, ok := out[op]
			if !ok {
				set = make(map[string]struct{})
				out[op] = set
			}
			set[impl] = struct{}{}
		}
	}
	return nil
}
