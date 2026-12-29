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
	"math"
	"reflect"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestSearchOptimizationRecipe_AblationDedupDeterminismAndStore(t *testing.T) {
	req := testRecipeReq(101, 102)
	defaultRewritten, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
	scoreGraph := func(rewritten *pb.DefineFunctionRequest) (float64, float64) {
		switch hasNorm, hasHoriz := hasOp(rewritten, fusedAddRMSNormWorkerOp), hasOp(rewritten, "aten.split_with_sizes.default"); {
		case hasNorm && !hasHoriz:
			return 60, 16000
		case hasNorm && hasHoriz:
			return 120, 8000
		case !hasNorm && !hasHoriz:
			return 100, 10000
		default:
			return 140, 7000
		}
	}

	run := func(store *OptimizationRecipeStore) (OptimizationRecipe, []string) {
		var evalFPs []string
		best, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{MaxTrials: 12, Seed: 42, Store: store}, func(rewritten *pb.DefineFunctionRequest, _ OptimizationRecipe) (float64, float64, error) {
			evalFPs = append(evalFPs, functionGraphSignature(rewritten))
			m, tps := scoreGraph(rewritten)
			return m, tps, nil
		})
		if err != nil {
			t.Fatalf("SearchOptimizationRecipe: %v", err)
		}
		return best, evalFPs
	}

	store := NewOptimizationRecipeStore()
	best, evalFPs := run(store)
	best2, evalFPs2 := run(nil)
	if !reflect.DeepEqual(best, best2) || !slices.Equal(evalFPs, evalFPs2) {
		t.Fatalf("search is not deterministic: run1=(%+v, %v) run2=(%+v, %v)", best, evalFPs, best2, evalFPs2)
	}
	if len(evalFPs) != 4 || evalFPs[0] != functionGraphSignature(defaultRewritten) {
		t.Fatalf("evaluated graphs = %v, want 4 unique graphs starting with baseline", evalFPs)
	}
	if best.MicrosPerStep != 60 || best.TokensPerSec != 16000 || best.Device != "cuda" || best.GraphFingerprint != functionGraphSignature(req) {
		t.Fatalf("unexpected best recipe: %+v", best)
	}
	replayed, summary, err := ApplyOptimizationRecipe(testRecipeReq(201, 202), "cuda:1", best)
	if err != nil || !slices.Equal(ruleNames(summary), []string{fusedAddRMSNormRuleName}) || !hasOp(replayed, fusedAddRMSNormWorkerOp) || hasOp(replayed, "aten.split_with_sizes.default") {
		t.Fatalf("replayed winning recipe got err=%v summary=%v", err, ruleNames(summary))
	}
	if stored, ok := store.Get(functionGraphSignature(req), "CUDA:1"); !ok || !reflect.DeepEqual(stored, best) {
		t.Fatalf("store.Get = (%v, %+v), want (true, %+v)", ok, stored, best)
	}
}

func TestSearchOptimizationRecipe_ErrorsBudgetAndValidation(t *testing.T) {
	req := testRecipeReq(101, 102)
	calls := 0
	best, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{MaxTrials: 4, Seed: 7}, func(rewritten *pb.DefineFunctionRequest, _ OptimizationRecipe) (float64, float64, error) {
		calls++
		switch calls {
		case 1:
			return 0, 0, errors.New("baseline benchmark failed")
		case 2:
			return math.NaN(), 0, nil
		}
		if hasOp(rewritten, fusedAddRMSNormWorkerOp) && !hasOp(rewritten, "aten.split_with_sizes.default") {
			return 55, 18000, nil
		}
		return 110, 9000, nil
	})
	if err != nil || calls != 4 || best.MicrosPerStep != 55 {
		t.Fatalf("error recovery got best=%+v calls=%d err=%v", best, calls, err)
	}

	failStore := NewOptimizationRecipeStore()
	if _, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{MaxTrials: 2, Seed: 1, Store: failStore}, func(*pb.DefineFunctionRequest, OptimizationRecipe) (float64, float64, error) {
		return 0, 0, errors.New("device unavailable")
	}); err == nil {
		t.Fatal("all-failing evaluator succeeded, want error")
	}
	if _, ok := failStore.Get(functionGraphSignature(req), "cuda"); ok {
		t.Fatal("failed search persisted recipe to store")
	}

	cpuCalls := 0
	cpuBest, err := SearchOptimizationRecipe(req, "cpu", OptimizationRecipeSearchConfig{MaxTrials: 5, Seed: 3}, func(*pb.DefineFunctionRequest, OptimizationRecipe) (float64, float64, error) {
		cpuCalls++
		return 200, 5000, nil
	})
	if err != nil || cpuCalls != 1 || cpuBest.Device != "cpu" || len(cpuBest.Steps) != 0 {
		t.Fatalf("cpu search got best=%+v calls=%d err=%v", cpuBest, cpuCalls, err)
	}

	budgetCalls := 0
	if _, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{MaxTrials: 1}, func(*pb.DefineFunctionRequest, OptimizationRecipe) (float64, float64, error) {
		budgetCalls++
		return 90, 11000, nil
	}); err != nil || budgetCalls != 1 {
		t.Fatalf("MaxTrials=1 got calls=%d err=%v", budgetCalls, err)
	}

	badReq := proto.CloneOf(req)
	badReq.OutputSlots = []uint32{999}
	okEval := func(*pb.DefineFunctionRequest, OptimizationRecipe) (float64, float64, error) { return 10, 100, nil }
	for _, tc := range []struct {
		name, dev string
		req       *pb.DefineFunctionRequest
		eval      OptimizationRecipeEvaluator
	}{
		{"nil evaluator", "cuda:0", req, nil},
		{"empty device", "", req, okEval},
		{"invalid SSA", "cuda:0", badReq, okEval},
	} {
		if _, err := SearchOptimizationRecipe(tc.req, tc.dev, OptimizationRecipeSearchConfig{MaxTrials: 1}, tc.eval); err == nil {
			t.Fatalf("%s: SearchOptimizationRecipe succeeded, want error", tc.name)
		}
	}
}
