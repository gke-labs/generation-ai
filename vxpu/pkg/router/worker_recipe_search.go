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
}

// SearchOptimizationRecipe deterministically explores valid SSA rewrite pass
// subsets and orderings for req on device, verifies each candidate with
// ApplyOptimizationRecipe and optional numerical validation, evaluates unique
// rewritten graphs via eval, and returns the best measured OptimizationRecipe.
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
	fp, active, maxTrials := functionGraphSignature(req), activeRewriteRulesForDevice(normDev, defaultRewriteRules), cfg.MaxTrials
	if maxTrials <= 0 {
		maxTrials = defaultRecipeSearchMaxTrials
	}
	baseSteps := make([]OptimizationStep, len(active))
	for i, r := range active {
		baseSteps[i] = OptimizationStep{Rule: r.name, Enabled: true}
	}

	seenSteps, seenGraphs := make(map[string]struct{}), make(map[string]struct{})
	var (
		best     OptimizationRecipe
		hasBest  bool
		lastErr  error
		trials   int
		rejected []RejectedOptimizationCandidate
	)
	tryCandidate := func(steps []OptimizationStep) []*pb.FunctionRewriteRuleInfo {
		if trials >= maxTrials {
			return nil
		}
		key := enabledRulesKey(steps)
		if _, dup := seenSteps[key]; dup {
			return nil
		}
		seenSteps[key] = struct{}{}
		cand := OptimizationRecipe{GraphFingerprint: fp, Device: normDev, Steps: slices.Clone(steps)}
		rewritten, summary, err := ApplyOptimizationRecipe(req, normDev, cand)
		if err != nil {
			lastErr = err
			return nil
		}
		graphFP := functionGraphSignature(rewritten)
		if _, dup := seenGraphs[graphFP]; dup {
			return summary
		}
		seenGraphs[graphFP] = struct{}{}
		if cfg.Validator != nil {
			if err := cfg.Validator(req, rewritten, cloneOptimizationRecipe(cand)); err != nil {
				rej := RejectedOptimizationCandidate{
					Recipe:           cloneOptimizationRecipe(cand),
					GraphFingerprint: graphFP,
					Err:              err,
				}
				rejected = append(rejected, rej)
				lastErr = err
				if cfg.OnRejected != nil {
					cfg.OnRejected(rej)
				}
				return summary
			}
		}
		trials++
		micros, tps, err := eval(rewritten, cloneOptimizationRecipe(cand))
		if err != nil {
			lastErr = err
			return summary
		}
		if !validRecipeMetrics(micros, tps) {
			lastErr = fmt.Errorf("invalid evaluator metrics: micros=%v tokens_per_sec=%v", micros, tps)
			return summary
		}
		cand.MicrosPerStep, cand.TokensPerSec = micros, tps
		if !hasBest || betterRecipeScore(cand, best) {
			best, hasBest = cand, true
		}
		return summary
	}

	baseSummary := tryCandidate(baseSteps)
	if trials < maxTrials && len(active) > 0 {
		for _, steps := range structuredRecipeCandidates(baseSteps, baseSummary) {
			tryCandidate(steps)
		}
		rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9e3779b97f4a7c15))
		for attempt, maxAttempts := 0, max(maxTrials*4, 32); attempt < maxAttempts && trials < maxTrials; attempt++ {
			anchor := baseSteps
			if hasBest && attempt%2 == 0 {
				anchor = best.Steps
			}
			tryCandidate(sampleRecipeSteps(rng, anchor, baseSteps, attempt%2 == 0))
		}
	}
	if !hasBest {
		if len(rejected) > 0 {
			return OptimizationRecipe{}, &RecipeValidationError{Rejected: rejected, LastErr: lastErr}
		}
		return OptimizationRecipe{}, fmt.Errorf("no valid optimization recipe evaluated: %w", lastErr)
	}
	if cfg.Store != nil {
		if err := cfg.Store.Put(best); err != nil {
			return OptimizationRecipe{}, err
		}
	}
	return best, nil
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
	steps := slices.Clone(anchor)
	mode := rng.IntN(3)
	if mode != 1 || len(steps) < 2 {
		i := rng.IntN(len(steps))
		steps[i].Enabled = !steps[i].Enabled
	}
	if mode != 0 && len(steps) > 1 {
		i, j := rng.IntN(len(steps)), rng.IntN(len(steps)-1)
		if j >= i {
			j++
		}
		steps[i], steps[j] = steps[j], steps[i]
	}
	return steps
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
