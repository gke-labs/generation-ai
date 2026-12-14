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

package kernelplan

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
)

// defaultRequestedSpeculationDepth is the conservative fallback depth used when
// a caller explicitly requests speculation before any acceptance counts exist.
// The planner always clamps this value to the artifact's exported max depth.
const defaultRequestedSpeculationDepth int32 = 3

// ArtifactSpeculationBounds records the speculation capabilities declared by an
// exported artifact's manifest.json and binding.json.
type ArtifactSpeculationBounds struct {
	// ModelType is the model architecture identifier (for example "qwen3_moe").
	ModelType string
	// VerifyStepTokens is the exported verify.pt2 row count from binding.json.
	VerifyStepTokens int32
	// DraftBlock is the embedded drafter's block size from binding.json, or 0
	// when the artifact has no embedded drafter.
	DraftBlock int32
	// VocabSize is the model's vocabulary size from manifest.json.
	VocabSize int
	// MaxCacheLen is the artifact's maximum cache length from binding.json.
	MaxCacheLen int
}

// MaxDepth returns the largest draft depth the target artifact supports.
// When separateDraft is true, the bound is VerifyStepTokens - 1 (or 0 for model
// types such as deepseek_v41 that do not accept a separate draft artifact).
// Otherwise, the bound is the minimum of DraftBlock and VerifyStepTokens - 1.
func (b ArtifactSpeculationBounds) MaxDepth(separateDraft bool) int32 {
	if b.VerifyStepTokens <= 1 {
		return 0
	}
	verifyBound := b.VerifyStepTokens - 1
	if separateDraft {
		if b.ModelType == "deepseek_v41" {
			return 0
		}
		return verifyBound
	}
	if b.DraftBlock <= 0 {
		return 0
	}
	return min(b.DraftBlock, verifyBound)
}

// ReadSpeculationBounds parses speculation bounds from manifest.json and binding.json bytes.
func ReadSpeculationBounds(manifestBytes, bindingBytes []byte) (ArtifactSpeculationBounds, error) {
	var manifest struct {
		Config struct {
			ModelType  string `json:"model_type"`
			VocabSize  int    `json:"vocab_size"`
			TextConfig struct {
				ModelType string `json:"model_type"`
				VocabSize int    `json:"vocab_size"`
			} `json:"text_config"`
		} `json:"config"`
	}
	if len(manifestBytes) > 0 {
		if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
			return ArtifactSpeculationBounds{}, fmt.Errorf("parse manifest speculation bounds: %w", err)
		}
	}

	var binding struct {
		ModelType   string `json:"model_type"`
		StepTokens  int32  `json:"step_tokens"`
		MaxCacheLen int    `json:"max_cache_len"`
		Draft       *struct {
			Block int32 `json:"block"`
		} `json:"draft"`
	}
	if len(bindingBytes) > 0 {
		if err := json.Unmarshal(bindingBytes, &binding); err != nil {
			return ArtifactSpeculationBounds{}, fmt.Errorf("parse binding speculation bounds: %w", err)
		}
	}

	modelType := firstNonEmpty(binding.ModelType, manifest.Config.ModelType, manifest.Config.TextConfig.ModelType)
	vocabSize := firstPositive(manifest.Config.VocabSize, manifest.Config.TextConfig.VocabSize)
	var draftBlock int32
	if binding.Draft != nil {
		draftBlock = binding.Draft.Block
	}
	return ArtifactSpeculationBounds{
		ModelType:        modelType,
		VerifyStepTokens: binding.StepTokens,
		DraftBlock:       draftBlock,
		VocabSize:        vocabSize,
		MaxCacheLen:      binding.MaxCacheLen,
	}, nil
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func firstPositive(values ...int) int {
	for _, v := range values {
		if v > 0 {
			return v
		}
	}
	return 0
}

// ValidateSeparateDraftArtifact checks that a separate draft artifact matches
// the target artifact's speculation bounds.
func ValidateSeparateDraftArtifact(target ArtifactSpeculationBounds, draftManifestBytes, draftBindingBytes []byte) error {
	if target.ModelType == "deepseek_v41" {
		return errors.New("model_type deepseek_v41 does not accept a separate draft_artifact")
	}
	if target.VerifyStepTokens <= 1 {
		return fmt.Errorf("target artifact does not export multi-row verify.pt2 (step_tokens=%d)", target.VerifyStepTokens)
	}
	if target.VocabSize <= 0 {
		return fmt.Errorf("target artifact manifest must declare positive vocab_size, got %d", target.VocabSize)
	}
	draft, err := ReadSpeculationBounds(draftManifestBytes, draftBindingBytes)
	if err != nil {
		return fmt.Errorf("read draft artifact bounds: %w", err)
	}
	if draft.VocabSize <= 0 {
		return fmt.Errorf("draft artifact manifest must declare positive vocab_size, got %d", draft.VocabSize)
	}
	if target.VocabSize != draft.VocabSize {
		return fmt.Errorf("draft artifact vocab_size (%d) does not match target vocab_size (%d)", draft.VocabSize, target.VocabSize)
	}
	if draft.MaxCacheLen <= 0 {
		return fmt.Errorf("draft artifact binding must declare positive max_cache_len, got %d", draft.MaxCacheLen)
	}
	if draft.MaxCacheLen < int(target.VerifyStepTokens) {
		return fmt.Errorf("draft artifact max_cache_len (%d) is smaller than target verify step_tokens (%d)", draft.MaxCacheLen, target.VerifyStepTokens)
	}
	return nil
}

// SpeculationAcceptance holds measured or modeled draft acceptance evidence for
// choosing speculative decoding depth.
type SpeculationAcceptance struct {
	// DraftedByPosition holds raw draft proposal counts per zero-based draft position.
	DraftedByPosition []int64
	// AcceptedByPosition holds raw draft acceptance counts per zero-based draft position.
	AcceptedByPosition []int64
	// Alpha is an explicit geometric per-token acceptance probability in [0, 1]
	// used when per-position counts are empty.
	Alpha *float64
	// AcceptedDraftsPerStep is a summary fallback (average accepted drafts per
	// step at MeasuredDepth) used when per-position counts and Alpha are unset.
	AcceptedDraftsPerStep *float64
	// MeasuredDepth is the draft depth at which AcceptedDraftsPerStep was observed.
	MeasuredDepth int32
}

// SpeculationAcceptanceFromRunRecord extracts observed draft acceptance facts
// from a measured PlanFile run record. It returns false when the record carries
// no speculation measurements.
func SpeculationAcceptanceFromRunRecord(rec *planpb.PlanFile) (SpeculationAcceptance, bool) {
	if rec == nil || rec.Stats == nil {
		return SpeculationAcceptance{}, false
	}
	drafted := rec.Stats.GetDraftedByPosition()
	accepted := rec.Stats.GetAcceptedByPosition()
	if len(drafted) > 0 && len(drafted) == len(accepted) && drafted[0] > 0 {
		return SpeculationAcceptance{
			DraftedByPosition:  drafted,
			AcceptedByPosition: accepted,
		}, true
	}
	if rec.Stats.AcceptedDraftsAStep != nil && rec.GetSpeculation().GetDepth() > 0 {
		v := rec.Stats.GetAcceptedDraftsAStep()
		return SpeculationAcceptance{
			AcceptedDraftsPerStep: &v,
			MeasuredDepth:         rec.GetSpeculation().GetDepth(),
		}, true
	}
	return SpeculationAcceptance{}, false
}

// SpeculationCost describes the per-step latency components (in milliseconds or
// consistent normalized units) used to compare net ms/token across candidate
// speculative depths.
type SpeculationCost struct {
	// BaseStepMs is the latency of one undrafted single-token target decode step.
	BaseStepMs float64
	// VerifyBaseMs is the fixed latency of one target verify step. When zero or
	// negative, ChooseSpeculationDepth defaults it to BaseStepMs.
	VerifyBaseMs float64
	// VerifyPerTokenMs is the incremental target verify latency per additional
	// drafted token (for example, extra active MoE experts or attention rows).
	VerifyPerTokenMs float64
	// DraftFixedMs is the fixed draft latency per speculative step (for example,
	// a single-pass embedded drafter).
	DraftFixedMs float64
	// DraftPerTokenMs is the incremental draft latency per proposed token (for
	// example, one autoregressive decode step of a separate draft model).
	DraftPerTokenMs float64
}

// SpeculationDecision records the planner's chosen speculative depth and the
// derived acceptance and ms/token estimates that justified it.
type SpeculationDecision struct {
	// Depth is the chosen speculative draft depth, or 0 when speculation is disabled.
	Depth int32
	// Alpha is the derived geometric acceptance parameter in [0, 1] when
	// acceptance statistics were available.
	Alpha float64
	// ExpectedTokensPerStep is the expected tokens emitted per decode step at Depth.
	ExpectedTokensPerStep float64
	// BaselineMsPerToken is the undrafted ms/token at depth 0.
	BaselineMsPerToken float64
	// PredictedMsPerToken is the predicted net ms/token at Depth.
	PredictedMsPerToken float64
	// Reason summarizes why Depth was chosen.
	Reason string
}

// SpeculationOptions configures speculative decoding planning in PlanArtifact.
type SpeculationOptions struct {
	// DraftArtifact is the optional separate draft-model artifact path.
	DraftArtifact string
	// RunRecord is an optional measured PlanFile whose stats supply observed
	// per-position draft acceptance counts and step timings.
	RunRecord *planpb.PlanFile
	// Requested indicates that the caller explicitly asked to enable speculation
	// even when no acceptance statistics have been recorded yet.
	Requested bool
	// FixedDepth, when non-nil, overrides planner depth selection: 0 disables
	// speculation and a positive value pins SpeculationPlan.depth after bounds
	// validation against the artifact.
	FixedDepth *int32
}

// ChooseSpeculationDepth chooses the optimal speculative draft depth in
// [0, maxDepth] from acceptance statistics and draft/verify step costs.
func ChooseSpeculationDepth(
	maxDepth int32,
	acceptance *SpeculationAcceptance,
	cost SpeculationCost,
	requested bool,
) SpeculationDecision {
	norm := normalizeSpeculationCost(cost)
	if maxDepth <= 0 {
		return SpeculationDecision{
			ExpectedTokensPerStep: 1.0,
			BaselineMsPerToken:    norm.BaseStepMs,
			PredictedMsPerToken:   norm.BaseStepMs,
			Reason:                "artifact does not export speculative verification",
		}
	}

	var survival []float64
	var alpha float64
	var hasStats bool
	if acceptance != nil {
		survival, alpha, hasStats = survivalProbabilities(*acceptance, maxDepth)
	}
	if !hasStats {
		return missingStatsDecision(maxDepth, norm.BaseStepMs, requested)
	}
	return selectOptimalDepth(maxDepth, survival, alpha, norm)
}

func normalizeSpeculationCost(cost SpeculationCost) SpeculationCost {
	baseMs := cost.BaseStepMs
	if baseMs <= 0 {
		baseMs = 1.0
	}
	verifyBase := cost.VerifyBaseMs
	if verifyBase <= 0 {
		verifyBase = baseMs
	}
	return SpeculationCost{
		BaseStepMs:       baseMs,
		VerifyBaseMs:     verifyBase,
		VerifyPerTokenMs: max(cost.VerifyPerTokenMs, 0),
		DraftFixedMs:     max(cost.DraftFixedMs, 0),
		DraftPerTokenMs:  max(cost.DraftPerTokenMs, 0),
	}
}

func missingStatsDecision(maxDepth int32, baseMs float64, requested bool) SpeculationDecision {
	if !requested {
		return SpeculationDecision{
			ExpectedTokensPerStep: 1.0,
			BaselineMsPerToken:    baseMs,
			PredictedMsPerToken:   baseMs,
			Reason:                "no acceptance statistics recorded; speculation disabled",
		}
	}
	fallback := min(maxDepth, defaultRequestedSpeculationDepth)
	return SpeculationDecision{
		Depth:                 fallback,
		ExpectedTokensPerStep: 1.0,
		BaselineMsPerToken:    baseMs,
		PredictedMsPerToken:   baseMs,
		Reason:                fmt.Sprintf("no acceptance statistics recorded; using default depth %d (artifact max %d)", fallback, maxDepth),
	}
}

func selectOptimalDepth(maxDepth int32, survival []float64, alpha float64, cost SpeculationCost) SpeculationDecision {
	bestDepth := int32(0)
	bestMs := cost.BaseStepMs
	bestTok := 1.0

	cumExpected := 1.0
	for k := int32(1); k <= maxDepth; k++ {
		cumExpected += survival[k-1]
		stepMs := cost.DraftFixedMs + float64(k)*cost.DraftPerTokenMs + cost.VerifyBaseMs + float64(k)*cost.VerifyPerTokenMs
		netMs := stepMs / cumExpected
		if netMs+1e-9 < bestMs {
			bestDepth = k
			bestMs = netMs
			bestTok = cumExpected
		}
	}

	if bestDepth == 0 {
		return SpeculationDecision{
			Alpha:                 alpha,
			ExpectedTokensPerStep: 1.0,
			BaselineMsPerToken:    cost.BaseStepMs,
			PredictedMsPerToken:   cost.BaseStepMs,
			Reason:                fmt.Sprintf("disabled speculation (alpha=%.3f): no depth in 1..%d improves over %.3f ms/tok", alpha, maxDepth, cost.BaseStepMs),
		}
	}
	return SpeculationDecision{
		Depth:                 bestDepth,
		Alpha:                 alpha,
		ExpectedTokensPerStep: bestTok,
		BaselineMsPerToken:    cost.BaseStepMs,
		PredictedMsPerToken:   bestMs,
		Reason:                fmt.Sprintf("chose depth=%d (alpha=%.3f, expected %.2f tok/step, %.3f -> %.3f ms/tok)", bestDepth, alpha, bestTok, cost.BaseStepMs, bestMs),
	}
}

// survivalProbabilities derives per-position survival probabilities S_j = P(accept > j)
// for j in [0, maxDepth) and the fitted geometric acceptance parameter alpha.
func survivalProbabilities(acc SpeculationAcceptance, maxDepth int32) ([]float64, float64, bool) {
	if maxDepth <= 0 {
		return nil, 0, false
	}
	if survival, alpha, ok := survivalFromPositions(acc.DraftedByPosition, acc.AcceptedByPosition, maxDepth); ok {
		return survival, alpha, true
	}
	switch {
	case acc.Alpha != nil:
		alpha := clamp01(*acc.Alpha)
		return geometricSurvival(alpha, maxDepth), alpha, true
	case acc.AcceptedDraftsPerStep != nil && acc.MeasuredDepth > 0:
		alpha := invertGeometricAccepted(*acc.AcceptedDraftsPerStep, acc.MeasuredDepth)
		return geometricSurvival(alpha, maxDepth), alpha, true
	default:
		return nil, 0, false
	}
}

func survivalFromPositions(drafted, accepted []int64, maxDepth int32) ([]float64, float64, bool) {
	n := min(len(drafted), len(accepted))
	if n == 0 || drafted[0] <= 0 {
		return nil, 0, false
	}
	var totalAccepted, totalReached float64
	var prevAccepted int64
	empirical := make([]float64, 0, n)
	for i := range n {
		if drafted[i] <= 0 {
			break
		}
		reached := drafted[i]
		if i > 0 && prevAccepted < reached {
			reached = prevAccepted
		}
		acc := min(max(accepted[i], 0), reached)
		totalAccepted += float64(acc)
		totalReached += float64(reached)
		prevAccepted = acc

		surv := clamp01(float64(acc) / float64(drafted[i]))
		if i > 0 && surv > empirical[i-1] {
			surv = empirical[i-1]
		}
		empirical = append(empirical, surv)
	}
	if len(empirical) == 0 {
		return nil, 0, false
	}
	alpha := 0.0
	if totalReached > 0 {
		alpha = clamp01(totalAccepted / totalReached)
	}
	out := make([]float64, maxDepth)
	for j := range int(maxDepth) {
		if j < len(empirical) {
			out[j] = empirical[j]
		} else {
			out[j] = empirical[len(empirical)-1] * math.Pow(alpha, float64(j-(len(empirical)-1)))
		}
	}
	return out, alpha, true
}

func geometricSurvival(alpha float64, maxDepth int32) []float64 {
	out := make([]float64, maxDepth)
	pow := alpha
	for j := range int(maxDepth) {
		out[j] = pow
		pow *= alpha
	}
	return out
}

// invertGeometricAccepted solves sum_{j=1..depth} alpha^j = accepted for alpha in [0, 1].
func invertGeometricAccepted(accepted float64, depth int32) float64 {
	if depth <= 0 || accepted <= 0 {
		return 0
	}
	if accepted >= float64(depth) {
		return 1
	}
	lo, hi := 0.0, 1.0
	for range 64 {
		mid := 0.5 * (lo + hi)
		sum := 0.0
		pow := mid
		for range depth {
			sum += pow
			pow *= mid
		}
		if sum < accepted {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}

// EstimateSpeculationCost derives draft and verify step latencies from an
// optional measured run record and target/draft artifact manifests and bindings.
// Measured timings from runRec take precedence; missing components fall back to
// active weight-byte ratios read from the artifacts.
func EstimateSpeculationCost(
	targetManifest, targetBinding []byte,
	draftManifest, draftBinding []byte,
	separateDraft bool,
	runRec *planpb.PlanFile,
) SpeculationCost {
	draftRatio, verifyPerTokenRatio := estimateWeightCostRatios(
		targetManifest, targetBinding, draftManifest, draftBinding, separateDraft,
	)
	if measured, ok := costFromMeasuredTimings(runRec, separateDraft, verifyPerTokenRatio); ok {
		return measured
	}

	baseMs := 1.0
	stats := runRec.GetStats()
	if stats != nil && stats.MedianStepMs != nil && stats.GetMedianStepMs() > 0 && runRec.GetSpeculation().GetDepth() == 0 {
		baseMs = stats.GetMedianStepMs()
	}
	cost := SpeculationCost{
		BaseStepMs:       baseMs,
		VerifyBaseMs:     baseMs,
		VerifyPerTokenMs: baseMs * verifyPerTokenRatio,
	}
	if separateDraft {
		cost.DraftPerTokenMs = baseMs * draftRatio
	} else {
		cost.DraftFixedMs = baseMs * draftRatio
	}
	return cost
}

func estimateWeightCostRatios(
	targetManifest, targetBinding []byte,
	draftManifest, draftBinding []byte,
	separateDraft bool,
) (draftRatio, verifyPerTokenRatio float64) {
	targetDense, targetActiveExpert := artifactActiveWeightBytes(targetManifest, targetBinding)
	targetActive := targetDense + targetActiveExpert

	draftRatio = 0.08
	if separateDraft {
		draftRatio = 0.15
		draftDense, draftActiveExpert := artifactActiveWeightBytes(draftManifest, draftBinding)
		draftActive := draftDense + draftActiveExpert
		if targetActive > 0 && draftActive > 0 {
			draftRatio = float64(draftActive) / float64(targetActive)
		}
	}

	verifyPerTokenRatio = 0.05
	if targetActive > 0 && targetActiveExpert > 0 {
		// Each additional drafted token in an MoE model activates additional
		// unique experts, adding incremental verify weight reads.
		verifyPerTokenRatio = 0.05 + 0.15*(float64(targetActiveExpert)/float64(targetActive))
	}
	return draftRatio, verifyPerTokenRatio
}

func costFromMeasuredTimings(runRec *planpb.PlanFile, separateDraft bool, verifyPerTokenRatio float64) (SpeculationCost, bool) {
	stats := runRec.GetStats()
	if stats == nil || stats.MedianDraftMs == nil || stats.GetMedianDraftMs() <= 0 ||
		stats.MedianVerifyMs == nil || stats.GetMedianVerifyMs() <= 0 {
		return SpeculationCost{}, false
	}
	draftMs := stats.GetMedianDraftMs()
	verifyMs := stats.GetMedianVerifyMs()
	measuredDepth := runRec.GetSpeculation().GetDepth()

	cost := SpeculationCost{}
	if separateDraft && measuredDepth > 0 {
		cost.DraftPerTokenMs = draftMs / float64(measuredDepth)
	} else {
		cost.DraftFixedMs = draftMs
	}
	baseMs := verifyMs
	if measuredDepth > 0 {
		baseMs = verifyMs / (1.0 + float64(measuredDepth)*verifyPerTokenRatio)
	}
	cost.BaseStepMs = baseMs
	cost.VerifyBaseMs = baseMs
	cost.VerifyPerTokenMs = baseMs * verifyPerTokenRatio
	return cost, true
}

type expertConfigFields struct {
	NumExperts       int `json:"num_experts"`
	NumLocalExperts  int `json:"num_local_experts"`
	NumRoutedExperts int `json:"n_routed_experts"`
	NumExpertsPerTok int `json:"num_experts_per_tok"`
}

type manifestWeightInfo struct {
	Config struct {
		expertConfigFields
		TextConfig expertConfigFields `json:"text_config"`
	} `json:"config"`
	Tensors map[string]struct {
		DType  string `json:"dtype"`
		Shape  []int  `json:"shape"`
		Length int64  `json:"length"`
	} `json:"tensors"`
}

func (m *manifestWeightInfo) resolveTensorKey(fqn string) (string, bool) {
	for candidate := fqn; candidate != ""; {
		if _, ok := m.Tensors[candidate]; ok {
			return candidate, true
		}
		dot := strings.IndexByte(candidate, '.')
		if dot < 0 {
			return "", false
		}
		candidate = candidate[dot+1:]
	}
	return "", false
}

func (m *manifestWeightInfo) tensorBytes(name string) int64 {
	t, ok := m.Tensors[name]
	if !ok {
		return 0
	}
	if t.Length > 0 {
		return t.Length
	}
	if len(t.Shape) == 0 {
		return 0
	}
	elems := int64(1)
	for _, dim := range t.Shape {
		if dim <= 0 {
			return 0
		}
		elems *= int64(dim)
	}
	return elems * dtypeByteWidth(t.DType)
}

func (m *manifestWeightInfo) activeExpertBytes(totalExpertBytes int64) int64 {
	if totalExpertBytes <= 0 {
		return 0
	}
	numExperts := firstPositive(
		m.Config.NumExperts,
		m.Config.NumLocalExperts,
		m.Config.NumRoutedExperts,
		m.Config.TextConfig.NumExperts,
		m.Config.TextConfig.NumLocalExperts,
		m.Config.TextConfig.NumRoutedExperts,
	)
	topK := firstPositive(m.Config.NumExpertsPerTok, m.Config.TextConfig.NumExpertsPerTok)
	if numExperts > 0 && topK > 0 && topK < numExperts {
		return int64(math.Round(float64(totalExpertBytes) * float64(topK) / float64(numExperts)))
	}
	return totalExpertBytes
}

// artifactActiveWeightBytes estimates the dense and single-token active expert
// weight bytes read during one decode step from manifest.json and binding.json.
func artifactActiveWeightBytes(manifestBytes, bindingBytes []byte) (denseBytes, activeExpertBytes int64) {
	if len(manifestBytes) == 0 {
		return 0, 0
	}
	var manifest manifestWeightInfo
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		return 0, 0
	}
	var binding Binding
	if len(bindingBytes) > 0 {
		if err := json.Unmarshal(bindingBytes, &binding); err != nil {
			return 0, 0
		}
	}

	expertSeen := make(map[string]bool)
	totalExpertBytes := sumBindingExpertBytes(&manifest, &binding, expertSeen)
	activeExpertBytes = manifest.activeExpertBytes(totalExpertBytes)

	denseBytes = sumBindingDenseBytes(&manifest, &binding, expertSeen)
	if denseBytes == 0 {
		denseBytes = sumRemainingManifestBytes(&manifest, expertSeen)
	}
	return denseBytes, activeExpertBytes
}

func sumBindingDenseBytes(manifest *manifestWeightInfo, binding *Binding, expertSeen map[string]bool) int64 {
	seen := make(map[string]bool, len(binding.Bound))
	var total int64
	for fqn := range binding.Bound {
		key, ok := manifest.resolveTensorKey(fqn)
		if !ok || expertSeen[key] || seen[key] {
			continue
		}
		seen[key] = true
		total += manifest.tensorBytes(key)
	}
	return total
}

func sumTensorPartsBytes(manifest *manifestWeightInfo, parts TensorParts, seen map[string]bool) int64 {
	var total int64
	for _, group := range parts.Parts {
		for _, name := range group {
			key, ok := manifest.resolveTensorKey(name)
			if !ok || seen[key] {
				continue
			}
			seen[key] = true
			total += manifest.tensorBytes(key)
		}
	}
	return total
}

func sumBindingStackedBytes(manifest *manifestWeightInfo, binding *Binding, seen map[string]bool) int64 {
	var total int64
	for _, parts := range binding.Stacked {
		total += sumTensorPartsBytes(manifest, parts, seen)
	}
	return total
}

func sumBindingExpertBytes(manifest *manifestWeightInfo, binding *Binding, seen map[string]bool) int64 {
	total := sumBindingStackedBytes(manifest, binding, seen)
	for _, banks := range binding.External.Experts {
		for _, parts := range banks {
			total += sumTensorPartsBytes(manifest, parts, seen)
		}
	}
	return total
}

// artifactResidentWeightBytes sums the deduplicated byte sizes of bound and
// stacked weights from manifest.json and binding.json while keeping external
// host-resident expert tables excluded.
func artifactResidentWeightBytes(manifest *manifestWeightInfo, binding *Binding) int64 {
	seen := make(map[string]bool)
	stacked := sumBindingStackedBytes(manifest, binding, seen)
	bound := sumBindingDenseBytes(manifest, binding, seen)
	return stacked + bound
}

func sumRemainingManifestBytes(manifest *manifestWeightInfo, excluded map[string]bool) int64 {
	names := make([]string, 0, len(manifest.Tensors))
	for name := range manifest.Tensors {
		if !excluded[name] {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var total int64
	for _, name := range names {
		total += manifest.tensorBytes(name)
	}
	return total
}

func dtypeByteWidth(dtype string) int64 {
	switch dtype {
	case "F64", "I64", "INT64":
		return 8
	case "F32", "I32", "INT32", "U32":
		return 4
	case "BF16", "F16", "I16", "U16":
		return 2
	case "F8_E4M3", "F8_E5M2", "F8_E8M0", "I8", "U8", "BOOL":
		return 1
	default:
		return 2
	}
}

func readAndValidateDraftArtifact(targetBounds ArtifactSpeculationBounds, draftDir string) (manifestBytes, bindingBytes []byte, err error) {
	manifestBytes, err = os.ReadFile(filepath.Join(draftDir, "manifest.json"))
	if err != nil {
		return nil, nil, fmt.Errorf("read draft artifact manifest: %w", err)
	}
	bindingBytes, err = os.ReadFile(filepath.Join(draftDir, "binding.json"))
	if err != nil {
		return nil, nil, fmt.Errorf("read draft artifact binding: %w", err)
	}
	if err := ValidateSeparateDraftArtifact(targetBounds, manifestBytes, bindingBytes); err != nil {
		return nil, nil, err
	}
	return manifestBytes, bindingBytes, nil
}

func planFixedSpeculationDepth(depth, maxDepth int32, separateDraft bool) (*planpb.SpeculationPlan, error) {
	if depth < 0 {
		return nil, fmt.Errorf("speculation depth must be >= 0, got %d", depth)
	}
	if depth == 0 {
		return nil, nil
	}
	if maxDepth <= 0 {
		return nil, errors.New("target artifact does not support speculative decoding")
	}
	if depth > maxDepth {
		return nil, fmt.Errorf("speculation depth %d exceeds artifact max depth %d", depth, maxDepth)
	}
	draftProgram := ""
	if separateDraft {
		draftProgram = ProgramNameDraft
	}
	return &planpb.SpeculationPlan{
		Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
		Depth:         depth,
		VerifyProgram: ProgramNameVerify,
		DraftProgram:  draftProgram,
	}, nil
}

type speculationResolution struct {
	plan          *planpb.SpeculationPlan
	draftManifest []byte
	draftBinding  []byte
}

// planSpeculation resolves a PlanFile.Speculation instruction from artifact
// bounds, optional separate draft artifact metadata, measured acceptance stats,
// and explicit caller overrides.
func planSpeculation(manifestBytes, bindingBytes []byte, opts *SpeculationOptions) (speculationResolution, error) {
	if opts == nil {
		return speculationResolution{}, nil
	}
	targetBounds, err := ReadSpeculationBounds(manifestBytes, bindingBytes)
	if err != nil {
		return speculationResolution{}, err
	}

	separateDraft := opts.DraftArtifact != ""
	var draftManifestBytes, draftBindingBytes []byte
	if separateDraft {
		draftManifestBytes, draftBindingBytes, err = readAndValidateDraftArtifact(targetBounds, opts.DraftArtifact)
		if err != nil {
			return speculationResolution{}, err
		}
	}

	maxDepth := targetBounds.MaxDepth(separateDraft)
	if opts.FixedDepth != nil {
		sp, err := planFixedSpeculationDepth(*opts.FixedDepth, maxDepth, separateDraft)
		if err != nil {
			return speculationResolution{}, err
		}
		return speculationResolution{
			plan:          sp,
			draftManifest: draftManifestBytes,
			draftBinding:  draftBindingBytes,
		}, nil
	}

	requested := opts.Requested || separateDraft
	if maxDepth <= 0 {
		if requested {
			return speculationResolution{}, errors.New("target artifact does not support speculative decoding")
		}
		return speculationResolution{}, nil
	}

	var acc *SpeculationAcceptance
	if parsed, ok := SpeculationAcceptanceFromRunRecord(opts.RunRecord); ok {
		acc = &parsed
	}
	cost := EstimateSpeculationCost(
		manifestBytes, bindingBytes, draftManifestBytes, draftBindingBytes, separateDraft, opts.RunRecord,
	)
	decision := ChooseSpeculationDepth(maxDepth, acc, cost, requested)
	if decision.Depth <= 0 {
		return speculationResolution{}, nil
	}
	draftProgram := ""
	if separateDraft {
		draftProgram = ProgramNameDraft
	}
	return speculationResolution{
		plan: &planpb.SpeculationPlan{
			Policy:        planpb.SpeculationPolicy_SPECULATION_POLICY_FIXED,
			Depth:         decision.Depth,
			VerifyProgram: ProgramNameVerify,
			DraftProgram:  draftProgram,
		},
		draftManifest: draftManifestBytes,
		draftBinding:  draftBindingBytes,
	}, nil
}
