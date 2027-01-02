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
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const defaultRecipeSearchMaxTrials = 16

// OptimizationRecipeEvaluator measures a verified rewritten DefineFunctionRequest
// produced by recipe and returns latency in microseconds per step and throughput
// in tokens per second.
type OptimizationRecipeEvaluator func(rewritten *pb.DefineFunctionRequest, recipe OptimizationRecipe) (microsPerStep float64, tokensPerSec float64, err error)

// OptimizationRecipeSearchConfig configures deterministic optimization recipe search.
type OptimizationRecipeSearchConfig struct {
	// MaxTrials bounds evaluator calls, including the baseline. Values <= 0 use defaultRecipeSearchMaxTrials.
	MaxTrials int
	// Seed initializes the deterministic pseudorandom generator used for candidate exploration.
	Seed uint64
	// Store persists the winning recipe when non-nil.
	Store *OptimizationRecipeStore
	// Validator optionally checks numerical equivalence between the unoptimized
	// baseline request and each unique candidate graph before selection.
	Validator OptimizationRecipeValidator
	// OnRejected optionally receives each candidate rejected by Validator.
	OnRejected func(RejectedOptimizationCandidate)
	// CostModel ranks candidate rewritten graphs by predicted latency and calibrates online from measured timings when non-nil.
	CostModel *LatencyCostModel
	// Calibrator resolves a hardware-keyed LatencyCostModel when CostModel is nil.
	Calibrator *CostModelCalibrator
	// Hardware is the roofline hardware profile used to extract cost features and initialize a calibrator model.
	Hardware RooflineHardware
	// HardwareKey selects the model entry in Calibrator and defaults to the normalized target device when empty.
	HardwareKey string
	// SeedRecipes lists untrusted candidate recipes to verify and evaluate in the starting search pool.
	// Search skips incompatible or invalid seeds, ignores their claimed metrics, and checks every valid seed with ApplyOptimizationRecipe, Validator, and the evaluator.
	SeedRecipes []OptimizationRecipe
}

type recipeCandidate struct {
	// recipe is the candidate optimization recipe verified against the input request.
	recipe OptimizationRecipe
	// rewritten is the verified rewritten graph produced by ApplyOptimizationRecipe.
	rewritten *pb.DefineFunctionRequest
	// graphFP is the canonical structural fingerprint of rewritten.
	graphFP string
	// features summarizes the roofline and op-count cost attributes of rewritten.
	features CostFeatures
}

type recipeSearchRunner struct {
	// cfg holds the caller-provided search, validation, and callback configuration.
	cfg OptimizationRecipeSearchConfig
	// req is the validated pre-rewrite function request being optimized.
	req *pb.DefineFunctionRequest
	// fp is the canonical structural graph fingerprint of req.
	fp string
	// normDev is the normalized target device type for req.
	normDev string
	// maxTrials bounds the total number of evaluator calls.
	maxTrials int
	// costModel optionally scores candidate graphs and calibrates from measured timings.
	costModel *LatencyCostModel
	// hw is the roofline hardware profile used to extract cost features.
	hw RooflineHardware
	// eval measures a verified rewritten graph and returns step latency and throughput.
	eval OptimizationRecipeEvaluator
	// rng drives deterministic candidate sampling across search iterations.
	rng *rand.Rand
	// seenSteps deduplicates candidate recipes by enabled rule sequence.
	seenSteps map[string]struct{}
	// seenGraphs deduplicates candidate recipes by rewritten graph fingerprint.
	seenGraphs map[string]struct{}
	// best holds the best measured optimization recipe seen so far.
	best OptimizationRecipe
	// hasBest reports whether at least one valid recipe has been evaluated.
	hasBest bool
	// lastErr records the most recent candidate verification, validation, or evaluation error.
	lastErr error
	// trials counts the number of evaluator calls executed so far.
	trials int
	// rejected records candidates rejected by Validator in evaluation order.
	rejected []RejectedOptimizationCandidate
}

// SearchOptimizationRecipe deterministically explores valid SSA rewrite pass
// subsets and orderings for req on device, verifies each candidate with
// ApplyOptimizationRecipe and optional numerical validation, evaluates unique
// rewritten graphs via eval, and returns the best measured OptimizationRecipe.
// When SeedRecipes is non-empty, it verifies compatible seeds and includes
// them in the starting candidate pool while ignoring claimed metrics.
// When CostModel or Calibrator is configured, it ranks valid rewritten
// candidates by predicted latency, evaluates the lowest predicted-latency
// candidate at each step, and calls Observe after every valid measurement to
// recalibrate subsequent rankings.
func SearchOptimizationRecipe(req *pb.DefineFunctionRequest, device string, cfg OptimizationRecipeSearchConfig, eval OptimizationRecipeEvaluator) (OptimizationRecipe, error) {
	if eval == nil {
		return OptimizationRecipe{}, errors.New("recipe evaluator is required")
	}
	if err := validateRecipeSSA(req, 0); err != nil {
		return OptimizationRecipe{}, err
	}
	normDev := normalizeRecipeDevice(device)
	if normDev == "" {
		return OptimizationRecipe{}, errors.New("target device is required")
	}
	active, maxTrials := activeRewriteRulesForDevice(normDev, defaultRewriteRules), cfg.MaxTrials
	if maxTrials <= 0 {
		maxTrials = defaultRecipeSearchMaxTrials
	}
	baseSteps := make([]OptimizationStep, len(active))
	for i, r := range active {
		baseSteps[i] = OptimizationStep{Rule: r.name, Enabled: true}
	}

	costModel, hw := resolveSearchCostModel(cfg, normDev)
	runner := &recipeSearchRunner{
		cfg:        cfg,
		req:        req,
		fp:         functionGraphSignature(req),
		normDev:    normDev,
		maxTrials:  maxTrials,
		costModel:  costModel,
		hw:         hw,
		eval:       eval,
		rng:        rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9e3779b97f4a7c15)),
		seenSteps:  make(map[string]struct{}),
		seenGraphs: make(map[string]struct{}),
	}
	if costModel != nil {
		runner.runGuided(baseSteps)
	} else {
		runner.runUnguided(baseSteps)
	}
	if !runner.hasBest {
		if len(runner.rejected) > 0 {
			return OptimizationRecipe{}, &RecipeValidationError{Rejected: runner.rejected, LastErr: runner.lastErr}
		}
		return OptimizationRecipe{}, fmt.Errorf("no valid optimization recipe evaluated: %w", runner.lastErr)
	}
	if cfg.Store != nil {
		if err := cfg.Store.Put(runner.best); err != nil {
			return OptimizationRecipe{}, err
		}
	}
	return runner.best, nil
}

func (r *recipeSearchRunner) buildCandidate(steps []OptimizationStep, recordErr bool) (recipeCandidate, []*pb.FunctionRewriteRuleInfo, bool) {
	key := enabledRulesKey(steps)
	if _, dup := r.seenSteps[key]; dup {
		return recipeCandidate{}, nil, false
	}
	cand := OptimizationRecipe{GraphFingerprint: r.fp, Device: r.normDev, Steps: cloneOptimizationSteps(steps)}
	rewritten, summary, err := ApplyOptimizationRecipe(r.req, r.normDev, cand)
	if err != nil {
		if recordErr {
			r.lastErr = err
		}
		return recipeCandidate{}, nil, false
	}
	r.seenSteps[key] = struct{}{}
	graphFP := functionGraphSignature(rewritten)
	if _, dup := r.seenGraphs[graphFP]; dup {
		return recipeCandidate{}, summary, false
	}
	r.seenGraphs[graphFP] = struct{}{}
	var features CostFeatures
	if r.costModel != nil {
		features = ExtractCostFeatures(rewritten, r.hw)
	}
	return recipeCandidate{recipe: cand, rewritten: rewritten, graphFP: graphFP, features: features}, summary, true
}

func (r *recipeSearchRunner) buildSeedCandidate(seed OptimizationRecipe) (recipeCandidate, []*pb.FunctionRewriteRuleInfo, bool) {
	if seedDev := normalizeRecipeDevice(seed.Device); seedDev != "" && seedDev != r.normDev {
		return recipeCandidate{}, nil, false
	}
	if seedFP := strings.TrimSpace(seed.GraphFingerprint); seedFP != "" && seedFP != r.fp {
		return recipeCandidate{}, nil, false
	}
	steps := cloneOptimizationSteps(seed.Steps)
	for i := range steps {
		steps[i].Rule = strings.TrimSpace(steps[i].Rule)
	}
	return r.buildCandidate(steps, false)
}

func (r *recipeSearchRunner) evaluateCandidate(cand recipeCandidate) {
	if err := validateRecipeCandidate(r.cfg, r.req, cand.rewritten, cand.recipe, cand.graphFP, &r.rejected); err != nil {
		r.lastErr = err
		return
	}
	r.trials++
	micros, tps, err := r.eval(cand.rewritten, cloneOptimizationRecipe(cand.recipe))
	if err != nil {
		r.lastErr = err
		return
	}
	if !validRecipeMetrics(micros, tps) {
		r.lastErr = fmt.Errorf("invalid evaluator metrics: micros=%v tokens_per_sec=%v", micros, tps)
		return
	}
	if r.costModel != nil {
		r.costModel.Observe(cand.features, micros)
	}
	cand.recipe.MicrosPerStep, cand.recipe.TokensPerSec = micros, tps
	if !r.hasBest || betterRecipeScore(cand.recipe, r.best) {
		r.best, r.hasBest = cand.recipe, true
	}
}

func (r *recipeSearchRunner) runGuided(baseSteps []OptimizationStep) {
	var pool []recipeCandidate
	addPool := func(steps []OptimizationStep) []*pb.FunctionRewriteRuleInfo {
		cand, summary, ok := r.buildCandidate(steps, true)
		if ok {
			pool = append(pool, cand)
		}
		return summary
	}
	baseSummary := addPool(baseSteps)
	fired := firedRuleSet(baseSummary)
	for _, seed := range r.cfg.SeedRecipes {
		if cand, summary, ok := r.buildSeedCandidate(seed); ok {
			pool = append(pool, cand)
			for rule := range firedRuleSet(summary) {
				fired[rule] = struct{}{}
			}
		}
	}
	if len(baseSteps) > 0 {
		for _, steps := range structuredRecipeCandidates(baseSteps, baseSummary) {
			addPool(steps)
		}
		for attempt, maxAttempts := 0, max(r.maxTrials*4, 32); attempt < maxAttempts; attempt++ {
			if attempt%2 == 0 && len(fired) > 0 && len(pool) > 0 {
				anchor := completeAnchorSteps(pool[r.rng.IntN(len(pool))].recipe.Steps, baseSteps)
				addPool(sampleFiredSteps(r.rng, anchor, fired))
			} else {
				addPool(sampleRecipeSteps(r.rng, baseSteps, baseSteps, attempt%2 == 0))
			}
		}
	}
	for r.trials < r.maxTrials && len(pool) > 0 {
		idx := bestPredictedCandidate(pool, r.costModel)
		cand := pool[idx]
		pool = slices.Delete(pool, idx, idx+1)
		r.evaluateCandidate(cand)
	}
}

func (r *recipeSearchRunner) runUnguided(baseSteps []OptimizationStep) {
	tryCandidate := func(steps []OptimizationStep) []*pb.FunctionRewriteRuleInfo {
		if r.trials >= r.maxTrials {
			return nil
		}
		cand, summary, ok := r.buildCandidate(steps, true)
		if ok {
			r.evaluateCandidate(cand)
		}
		return summary
	}
	baseSummary := tryCandidate(baseSteps)
	for _, seed := range r.cfg.SeedRecipes {
		if r.trials >= r.maxTrials {
			break
		}
		if cand, _, ok := r.buildSeedCandidate(seed); ok {
			r.evaluateCandidate(cand)
		}
	}
	if r.trials < r.maxTrials && len(baseSteps) > 0 {
		for _, steps := range structuredRecipeCandidates(baseSteps, baseSummary) {
			tryCandidate(steps)
		}
		for attempt, maxAttempts := 0, max(r.maxTrials*4, 32); attempt < maxAttempts && r.trials < r.maxTrials; attempt++ {
			anchor := baseSteps
			if r.hasBest && attempt%2 == 0 {
				anchor = completeAnchorSteps(r.best.Steps, baseSteps)
			}
			tryCandidate(sampleRecipeSteps(r.rng, anchor, baseSteps, attempt%2 == 0))
		}
	}
}

func completeAnchorSteps(anchor, baseSteps []OptimizationStep) []OptimizationStep {
	allowed := make(map[string]struct{}, len(baseSteps))
	for _, st := range baseSteps {
		allowed[st.Rule] = struct{}{}
	}
	present := make(map[string]struct{}, len(anchor))
	out := make([]OptimizationStep, 0, max(len(anchor), len(baseSteps)))
	for _, st := range anchor {
		name := strings.TrimSpace(st.Rule)
		if _, ok := allowed[name]; !ok {
			continue
		}
		present[name] = struct{}{}
		out = append(out, OptimizationStep{Rule: name, Enabled: st.Enabled})
	}
	for _, st := range baseSteps {
		if _, ok := present[st.Rule]; !ok {
			out = append(out, OptimizationStep{Rule: st.Rule, Enabled: false})
		}
	}
	return out
}

func resolveSearchCostModel(cfg OptimizationRecipeSearchConfig, normDev string) (*LatencyCostModel, RooflineHardware) {
	model := cfg.CostModel
	if model == nil && cfg.Calibrator != nil {
		key := strings.TrimSpace(cfg.HardwareKey)
		if key == "" {
			key = normDev
		}
		model = cfg.Calibrator.ForHardware(key, cfg.Hardware)
	}
	if model == nil {
		return nil, RooflineHardware{}
	}
	hw := cfg.Hardware
	if hw == (RooflineHardware{}) {
		hw = model.hw
	}
	return model, hw
}

func bestPredictedCandidate(pool []recipeCandidate, model *LatencyCostModel) int {
	bestIdx := 0
	bestPred := model.Predict(pool[0].features)
	for i := 1; i < len(pool); i++ {
		if pred := model.Predict(pool[i].features); pred < bestPred {
			bestIdx, bestPred = i, pred
		}
	}
	return bestIdx
}

func firedRuleSet(summary []*pb.FunctionRewriteRuleInfo) map[string]struct{} {
	out := make(map[string]struct{}, len(summary))
	for _, info := range summary {
		if info != nil && info.GetAppliedCount() > 0 {
			out[info.GetRule()] = struct{}{}
		}
	}
	return out
}

func sampleFiredSteps(rng *rand.Rand, anchor []OptimizationStep, fired map[string]struct{}) []OptimizationStep {
	idx := make([]int, 0, len(fired))
	for i, st := range anchor {
		if _, ok := fired[st.Rule]; ok {
			idx = append(idx, i)
		}
	}
	return mutateStepIndices(rng, anchor, idx)
}

func mutateStepIndices(rng *rand.Rand, anchor []OptimizationStep, indices []int) []OptimizationStep {
	steps := slices.Clone(anchor)
	if len(indices) == 0 {
		return steps
	}
	mode := rng.IntN(3)
	if mode != 1 || len(indices) < 2 {
		k := indices[rng.IntN(len(indices))]
		steps[k].Enabled = !steps[k].Enabled
	}
	if mode != 0 && len(indices) > 1 {
		a, b := rng.IntN(len(indices)), rng.IntN(len(indices)-1)
		if b >= a {
			b++
		}
		steps[indices[a]], steps[indices[b]] = steps[indices[b]], steps[indices[a]]
	}
	return steps
}

func structuredRecipeCandidates(baseSteps []OptimizationStep, baseSummary []*pb.FunctionRewriteRuleInfo) [][]OptimizationStep {
	var firedIdx []int
	for i, st := range baseSteps {
		if slices.ContainsFunc(baseSummary, func(info *pb.FunctionRewriteRuleInfo) bool {
			return info.GetAppliedCount() > 0 && info.GetRule() == st.Rule
		}) {
			firedIdx = append(firedIdx, i)
		}
	}
	out := make([][]OptimizationStep, 0, len(firedIdx)*2+2)
	for _, idx := range firedIdx {
		ablate := slices.Clone(baseSteps)
		ablate[idx].Enabled = false
		out = append(out, ablate)
	}
	disabled := slices.Clone(baseSteps)
	for i := range disabled {
		disabled[i].Enabled = false
	}
	out = append(out, disabled)
	for i := 0; i+1 < len(firedIdx); i++ {
		swapped := slices.Clone(baseSteps)
		swapped[firedIdx[i]], swapped[firedIdx[i+1]] = swapped[firedIdx[i+1]], swapped[firedIdx[i]]
		out = append(out, swapped)
	}
	if len(firedIdx) > 2 {
		rev := slices.Clone(baseSteps)
		for i, j := 0, len(firedIdx)-1; i < j; i, j = i+1, j-1 {
			rev[firedIdx[i]], rev[firedIdx[j]] = rev[firedIdx[j]], rev[firedIdx[i]]
		}
		out = append(out, rev)
	}
	return out
}

func sampleRecipeSteps(rng *rand.Rand, anchor, baseSteps []OptimizationStep, mutate bool) []OptimizationStep {
	if !mutate {
		steps := slices.Clone(baseSteps)
		rng.Shuffle(len(steps), func(i, j int) { steps[i], steps[j] = steps[j], steps[i] })
		for i := range steps {
			steps[i].Enabled = rng.IntN(3) != 0
		}
		return steps
	}
	idx := make([]int, len(anchor))
	for i := range idx {
		idx[i] = i
	}
	return mutateStepIndices(rng, anchor, idx)
}

func enabledRulesKey(steps []OptimizationStep) string {
	names := make([]string, 0, len(steps))
	for _, st := range steps {
		if st.Enabled {
			names = append(names, st.Rule)
		}
	}
	return strings.Join(names, ",")
}

func validRecipeMetrics(micros, tps float64) bool {
	return !math.IsNaN(micros) && !math.IsInf(micros, 0) && micros >= 0 &&
		!math.IsNaN(tps) && !math.IsInf(tps, 0) && tps >= 0 && (micros > 0 || tps > 0)
}

func betterRecipeScore(cand, best OptimizationRecipe) bool {
	if cand.MicrosPerStep > 0 && best.MicrosPerStep > 0 && cand.MicrosPerStep != best.MicrosPerStep {
		return cand.MicrosPerStep < best.MicrosPerStep
	}
	if (cand.MicrosPerStep > 0) != (best.MicrosPerStep > 0) {
		return cand.MicrosPerStep > 0
	}
	return cand.TokensPerSec > best.TokensPerSec
}
