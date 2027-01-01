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
	"encoding/binary"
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

func TestSearchOptimizationRecipe_NumericalValidation(t *testing.T) {
	req := testRecipeReq(101, 102)
	eval := func(rewritten *pb.DefineFunctionRequest, _ OptimizationRecipe) (float64, float64, error) {
		switch hasNorm, hasHoriz := hasOp(rewritten, fusedAddRMSNormWorkerOp), hasOp(rewritten, "aten.split_with_sizes.default"); {
		case hasNorm && hasHoriz:
			return 10, 90000, nil
		case !hasNorm && hasHoriz:
			return 20, 50000, nil
		case hasNorm && !hasHoriz:
			return 60, 16000, nil
		default:
			return 100, 10000, nil
		}
	}

	// Without validation, the fastest (10us) all-rules candidate wins.
	unvalidated, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{MaxTrials: 12, Seed: 42}, eval)
	if err != nil || unvalidated.MicrosPerStep != 10 {
		t.Fatalf("unvalidated search got best=%+v err=%v, want 10us", unvalidated, err)
	}

	baseOut := makeBF16Tensor([]int64{2}, 0x3f80, 0xc000) // [1.0, -2.0]
	nearOut := makeBF16Tensor([]int64{2}, 0x3f81, 0xc000) // [1.0078125, -2.0] within bf16 default tolerance
	badOut := makeBF16Tensor([]int64{2}, 0x4000, 0xc000)  // [2.0, -2.0] out of tolerance
	nanOut := makeBF16Tensor([]int64{2}, 0x7fc0, 0xc000)  // [NaN, -2.0]

	// Reject faster candidates that enable horizontal_mm (bad value or NaN) and pick fused_add_rmsnorm only.
	store := NewOptimizationRecipeStore()
	var rejected []RejectedOptimizationCandidate
	best, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{
		MaxTrials: 12,
		Seed:      42,
		Store:     store,
		Validator: func(baseline, candidate *pb.DefineFunctionRequest, _ OptimizationRecipe) error {
			if functionGraphSignature(baseline) != functionGraphSignature(req) {
				t.Fatalf("validator received non-baseline request")
			}
			switch hasNorm, hasHoriz := hasOp(candidate, fusedAddRMSNormWorkerOp), hasOp(candidate, "aten.split_with_sizes.default"); {
			case hasNorm && hasHoriz:
				return CheckTensorClose(baseOut, badOut, TensorTolerance{})
			case hasHoriz:
				return CheckTensorClose(baseOut, nanOut, TensorTolerance{})
			case hasNorm:
				return CheckTensorClose(baseOut, nearOut, TensorTolerance{})
			default:
				return CheckTensorClose(baseOut, baseOut, TensorTolerance{})
			}
		},
		OnRejected: func(c RejectedOptimizationCandidate) { rejected = append(rejected, c) },
	}, eval)
	if err != nil {
		t.Fatalf("validated search: %v", err)
	}
	if best.MicrosPerStep != 60 || len(rejected) != 2 {
		t.Fatalf("validated search got best=%+v rejected=%d, want 60us and 2 rejected", best, len(rejected))
	}
	replayed, summary, err := ApplyOptimizationRecipe(req, "cuda:0", best)
	if err != nil || !slices.Equal(ruleNames(summary), []string{fusedAddRMSNormRuleName}) || !hasOp(replayed, fusedAddRMSNormWorkerOp) || hasOp(replayed, "aten.split_with_sizes.default") {
		t.Fatalf("winning validated recipe replay got err=%v summary=%v", err, ruleNames(summary))
	}
	if stored, ok := store.Get(functionGraphSignature(req), "cuda:0"); !ok || !reflect.DeepEqual(stored, best) {
		t.Fatalf("store.Get = (%v, %+v), want (true, %+v)", ok, stored, best)
	}

	// If every rewritten candidate fails validation, fall back cleanly to the unoptimized baseline.
	fallbackStore := NewOptimizationRecipeStore()
	fallback, err := SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{
		MaxTrials: 1,
		Seed:      1,
		Store:     fallbackStore,
		Validator: func(baseline, candidate *pb.DefineFunctionRequest, _ OptimizationRecipe) error {
			if functionGraphSignature(baseline) == functionGraphSignature(candidate) {
				return CheckTensorClose(baseOut, baseOut, TensorTolerance{})
			}
			return CheckTensorClose(baseOut, nanOut, TensorTolerance{})
		},
	}, eval)
	if err != nil || fallback.MicrosPerStep != 100 {
		t.Fatalf("fallback search got best=%+v err=%v, want 100us baseline", fallback, err)
	}
	if out, sum, err := ApplyOptimizationRecipe(req, "cuda:0", fallback); err != nil || len(sum) != 0 || !proto.Equal(out, req) {
		t.Fatalf("fallback replay got err=%v summary=%v equal=%v", err, ruleNames(sum), proto.Equal(out, req))
	}
	if stored, ok := fallbackStore.Get(functionGraphSignature(req), "cuda"); !ok || !reflect.DeepEqual(stored, fallback) {
		t.Fatalf("fallback store.Get = (%v, %+v), want (true, %+v)", ok, stored, fallback)
	}

	// If all candidates including baseline fail validation, return RecipeValidationError and do not persist.
	failStore := NewOptimizationRecipeStore()
	_, err = SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{
		MaxTrials: 12,
		Seed:      42,
		Store:     failStore,
		Validator: func(_, _ *pb.DefineFunctionRequest, _ OptimizationRecipe) error {
			return CheckTensorClose(nanOut, nanOut, TensorTolerance{})
		},
	}, eval)
	var valErr *RecipeValidationError
	if !errors.As(err, &valErr) || len(valErr.Rejected) != 4 || len(valErr.Unwrap()) != 4 || valErr.Error() == "" {
		t.Fatalf("all-invalid search err=%v, want RecipeValidationError with 4 rejected", err)
	}
	if _, ok := failStore.Get(functionGraphSignature(req), "cuda"); ok {
		t.Fatal("all-invalid search persisted a recipe to store")
	}

	// Uncomparable error values returned by Validator must not panic in RecipeValidationError.Unwrap.
	uncompErr := uncomparableValidationError{details: []string{"mismatch"}}
	_, err = SearchOptimizationRecipe(req, "cuda:0", OptimizationRecipeSearchConfig{
		MaxTrials: 12,
		Seed:      42,
		Validator: func(_, _ *pb.DefineFunctionRequest, _ OptimizationRecipe) error { return uncompErr },
	}, eval)
	var gotUncomp uncomparableValidationError
	if !errors.As(err, &gotUncomp) || !slices.Equal(gotUncomp.details, uncompErr.details) {
		t.Fatalf("uncomparable validation error unwrap got err=%v matched=%v", err, gotUncomp)
	}
}

type uncomparableValidationError struct {
	details []string
}

func (e uncomparableValidationError) Error() string { return "uncomparable validation error" }

func TestCheckTensorClose(t *testing.T) {
	for _, dtype := range []string{"fp32", "float32", "bf16", "bfloat16", "fp16", "float16"} {
		if tol, err := DefaultTensorTolerance(dtype); err != nil || tol.Atol <= 0 || tol.Rtol <= 0 {
			t.Fatalf("DefaultTensorTolerance(%q) = (%+v, %v), want positive tolerances", dtype, tol, err)
		}
	}
	for _, dtype := range []string{"int64", "bool"} {
		if tol, err := DefaultTensorTolerance(dtype); err != nil || tol != (TensorTolerance{}) {
			t.Fatalf("DefaultTensorTolerance(%q) = (%+v, %v), want zero tolerance", dtype, tol, err)
		}
	}
	f32 := func(shape []int64, vals ...float32) *pb.GetTensorResponse {
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "float32"}, Data: buf}
	}
	f64 := func(shape []int64, vals ...float64) *pb.GetTensorResponse {
		buf := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
		}
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "float64"}, Data: buf}
	}
	f16 := func(shape []int64, bits ...uint16) *pb.GetTensorResponse {
		buf := make([]byte, len(bits)*2)
		for i, b := range bits {
			binary.LittleEndian.PutUint16(buf[i*2:], b)
		}
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "float16"}, Data: buf}
	}
	i64 := func(shape []int64, vals ...int64) *pb.GetTensorResponse {
		buf := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
		}
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "int64"}, Data: buf}
	}
	boolT := func(shape []int64, vals ...byte) *pb.GetTensorResponse {
		return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "bool"}, Data: vals}
	}

	okCases := []struct {
		name      string
		base, got *pb.GetTensorResponse
		tol       TensorTolerance
	}{
		{"fp32 within default tol", f32([]int64{2}, 1.0, -3.5), f32([]int64{2}, 1.00005, -3.5001), TensorTolerance{}},
		{"fp32 scalar", f32(nil, 2.25), f32(nil, 2.25), TensorTolerance{}},
		{"fp32 empty", f32([]int64{0, 4}), f32([]int64{0, 4}), TensorTolerance{}},
		{"bf16 within default tol", makeBF16Tensor([]int64{2}, 0x3f80, 0xc000), makeBF16Tensor([]int64{2}, 0x3f81, 0xc000), TensorTolerance{}},
		{"fp16 normal and subnormal", f16([]int64{2}, 0x3c00, 0x0001), f16([]int64{2}, 0x3c01, 0x0002), TensorTolerance{}},
		{"int64 exact large", i64([]int64{2}, 1<<60+1, -42), i64([]int64{2}, 1<<60+1, -42), TensorTolerance{}},
		{"bool exact match", boolT([]int64{3}, 0, 1, 1), boolT([]int64{3}, 0, 1, 2), TensorTolerance{}},
		{"fp64 scaled within tol", f64([]int64{1}, 1e308), f64([]int64{1}, -1e308), TensorTolerance{Atol: 1.5e308, Rtol: 1.0}},
		{"custom tol", f32([]int64{1}, 1.0), f32([]int64{1}, 1.05), TensorTolerance{Atol: 0.1}},
	}
	for _, tc := range okCases {
		if err := CheckTensorClose(tc.base, tc.got, tc.tol); err != nil {
			t.Errorf("%s: CheckTensorClose failed: %v", tc.name, err)
		}
	}

	failCases := []struct {
		name      string
		base, got *pb.GetTensorResponse
		tol       TensorTolerance
	}{
		{"nil tensor", nil, f32([]int64{1}, 1), TensorTolerance{}},
		{"shape mismatch", f32([]int64{2}, 1, 2), f32([]int64{1, 2}, 1, 2), TensorTolerance{}},
		{"dtype mismatch", f32([]int64{1}, 1), makeBF16Tensor([]int64{1}, 0x3f80), TensorTolerance{}},
		{"byte length mismatch", f32([]int64{2}, 1, 2), &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: []int64{2}, Dtype: "float32"}, Data: make([]byte, 4)}, TensorTolerance{}},
		{"unsupported dtype", &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: []int64{1}, Dtype: "float8_e4m3fn"}, Data: []byte{0}}, &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: []int64{1}, Dtype: "float8_e4m3fn"}, Data: []byte{0}}, TensorTolerance{}},
		{"negative tol", f32([]int64{1}, 1), f32([]int64{1}, 1), TensorTolerance{Atol: -1}},
		{"fp32 out of tol", f32([]int64{1}, 1.0), f32([]int64{1}, 1.01), TensorTolerance{}},
		{"fp32 NaN candidate", f32([]int64{1}, 1.0), f32([]int64{1}, float32(math.NaN())), TensorTolerance{}},
		{"fp32 Inf both", f32([]int64{1}, float32(math.Inf(1))), f32([]int64{1}, float32(math.Inf(1))), TensorTolerance{}},
		{"fp64 overflow mismatch", f64([]int64{1}, 1e308), f64([]int64{1}, -1.7e308), TensorTolerance{Rtol: 2.0}},
		{"bf16 out of tol", makeBF16Tensor([]int64{1}, 0x3f80), makeBF16Tensor([]int64{1}, 0x4000), TensorTolerance{}},
		{"bf16 NaN", makeBF16Tensor([]int64{1}, 0x3f80), makeBF16Tensor([]int64{1}, 0x7fc0), TensorTolerance{}},
		{"bf16 Inf", makeBF16Tensor([]int64{1}, 0x3f80), makeBF16Tensor([]int64{1}, 0xff80), TensorTolerance{}},
		{"fp16 out of tol", f16([]int64{1}, 0x3c00), f16([]int64{1}, 0x3c10), TensorTolerance{}},
		{"fp16 NaN", f16([]int64{1}, 0x3c00), f16([]int64{1}, 0x7e00), TensorTolerance{}},
		{"fp16 Inf", f16([]int64{1}, 0x3c00), f16([]int64{1}, 0x7c00), TensorTolerance{}},
		{"int64 off by one large", i64([]int64{1}, 1<<60+1), i64([]int64{1}, 1<<60+2), TensorTolerance{}},
		{"bool mismatch", boolT([]int64{2}, 0, 1), boolT([]int64{2}, 1, 1), TensorTolerance{}},
	}
	for _, tc := range failCases {
		if err := CheckTensorClose(tc.base, tc.got, tc.tol); err == nil {
			t.Errorf("%s: CheckTensorClose succeeded, want error", tc.name)
		}
	}
}

func makeBF16Tensor(shape []int64, bits ...uint16) *pb.GetTensorResponse {
	buf := make([]byte, len(bits)*2)
	for i, b := range bits {
		binary.LittleEndian.PutUint16(buf[i*2:], b)
	}
	return &pb.GetTensorResponse{Tensor: &pb.TensorMeta{Shape: shape, Dtype: "bfloat16"}, Data: buf}
}
