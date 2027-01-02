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
	"fmt"
	"math"
	"slices"
	"strings"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// OptimizationRecipeValidator verifies numerical equivalence between the
// unoptimized baseline DefineFunctionRequest and a candidate rewritten graph.
type OptimizationRecipeValidator func(baseline, candidate *pb.DefineFunctionRequest, recipe OptimizationRecipe) error

// RejectedOptimizationCandidate records a candidate recipe that failed
// numerical translation validation during SearchOptimizationRecipe.
type RejectedOptimizationCandidate struct {
	// Recipe is the candidate optimization recipe that failed validation.
	Recipe OptimizationRecipe
	// GraphFingerprint is the canonical fingerprint of the rejected rewritten graph.
	GraphFingerprint string
	// Err is the error returned by OptimizationRecipeValidator.
	Err error
}

// RecipeValidationError reports that numerical validation rejected candidate
// recipes and SearchOptimizationRecipe found no valid recipe to select.
type RecipeValidationError struct {
	// Rejected lists every candidate rejected by OptimizationRecipeValidator in order.
	Rejected []RejectedOptimizationCandidate
	// LastErr is the final error observed during search.
	LastErr error
}

// Error summarizes the rejected candidates and final search error.
func (e *RecipeValidationError) Error() string {
	return fmt.Sprintf("no valid optimization recipe evaluated (%d rejected by numerical validation): %v", len(e.Rejected), e.LastErr)
}

// Unwrap exposes the underlying validation and search errors for errors.Is and errors.As.
func (e *RecipeValidationError) Unwrap() []error {
	errs := make([]error, 0, len(e.Rejected)+1)
	for _, r := range e.Rejected {
		if r.Err != nil {
			errs = append(errs, r.Err)
		}
	}
	if e.LastErr != nil && !slices.ContainsFunc(errs, func(err error) bool { return errors.Is(err, e.LastErr) }) {
		errs = append(errs, e.LastErr)
	}
	return errs
}

func validateRecipeCandidate(cfg OptimizationRecipeSearchConfig, baseline, candidate *pb.DefineFunctionRequest, recipe OptimizationRecipe, graphFP string, rejected *[]RejectedOptimizationCandidate) error {
	if cfg.Validator == nil {
		return nil
	}
	err := cfg.Validator(baseline, candidate, cloneOptimizationRecipe(recipe))
	if err == nil {
		return nil
	}
	rej := RejectedOptimizationCandidate{
		Recipe:           cloneOptimizationRecipe(recipe),
		GraphFingerprint: graphFP,
		Err:              err,
	}
	*rejected = append(*rejected, rej)
	if cfg.OnRejected != nil {
		cfg.OnRejected(rej)
	}
	return err
}

// TensorTolerance configures absolute and relative thresholds for CheckTensorClose.
// A zero TensorTolerance selects DefaultTensorTolerance for the tensor dtype.
type TensorTolerance struct {
	// Atol is the maximum allowed absolute difference between corresponding elements.
	Atol float64
	// Rtol is the maximum allowed relative difference scaled by the baseline magnitude.
	Rtol float64
}

// DefaultTensorTolerance returns default numerical tolerances for dtype.
func DefaultTensorTolerance(dtype string) (TensorTolerance, error) {
	switch normalizeValidationDtype(dtype) {
	case "float32":
		return TensorTolerance{Atol: 1e-5, Rtol: 1e-4}, nil
	case "float64":
		return TensorTolerance{Atol: 1e-8, Rtol: 1e-7}, nil
	case "bfloat16":
		return TensorTolerance{Atol: 1e-2, Rtol: 1.6e-2}, nil
	case "float16":
		return TensorTolerance{Atol: 1e-3, Rtol: 1e-3}, nil
	case "int64", "int32", "bool":
		return TensorTolerance{}, nil
	default:
		return TensorTolerance{}, fmt.Errorf("unsupported tensor dtype %q", dtype)
	}
}

// CheckTensorClose verifies that baseline and candidate share the same shape
// and dtype, carry valid contiguous byte buffers without NaN or Inf values,
// and match elementwise within tol (or DefaultTensorTolerance when tol is zero).
func CheckTensorClose(baseline, candidate *pb.GetTensorResponse, tol TensorTolerance) error {
	if baseline == nil || baseline.GetTensor() == nil || candidate == nil || candidate.GetTensor() == nil {
		return errors.New("baseline and candidate tensors are required")
	}
	baseMeta, candMeta := baseline.GetTensor(), candidate.GetTensor()
	baseDtype, candDtype := normalizeValidationDtype(baseMeta.GetDtype()), normalizeValidationDtype(candMeta.GetDtype())
	if baseDtype != candDtype {
		return fmt.Errorf("tensor dtype mismatch: baseline=%q candidate=%q", baseMeta.GetDtype(), candMeta.GetDtype())
	}
	if !slices.Equal(baseMeta.GetShape(), candMeta.GetShape()) {
		return fmt.Errorf("tensor shape mismatch: baseline=%v candidate=%v", baseMeta.GetShape(), candMeta.GetShape())
	}
	defaultTol, err := DefaultTensorTolerance(baseDtype)
	if err != nil {
		return err
	}
	if math.IsNaN(tol.Atol) || math.IsInf(tol.Atol, 0) || tol.Atol < 0 ||
		math.IsNaN(tol.Rtol) || math.IsInf(tol.Rtol, 0) || tol.Rtol < 0 {
		return fmt.Errorf("invalid tensor tolerance: atol=%v rtol=%v", tol.Atol, tol.Rtol)
	}
	if tol == (TensorTolerance{}) {
		tol = defaultTol
	}
	numElems, okShape := shapeProduct(baseMeta.GetShape())
	elemBytes := dtypeElemByteSizes[baseDtype]
	if !okShape || elemBytes <= 0 || (numElems > 0 && numElems > math.MaxInt64/elemBytes) {
		return fmt.Errorf("invalid tensor shape %v for dtype %q", baseMeta.GetShape(), baseDtype)
	}
	wantBytes := numElems * elemBytes
	baseData, candData := baseline.GetData(), candidate.GetData()
	if int64(len(baseData)) != wantBytes || int64(len(candData)) != wantBytes {
		return fmt.Errorf("tensor byte length mismatch for %s %v: want=%d baseline=%d candidate=%d", baseDtype, baseMeta.GetShape(), wantBytes, len(baseData), len(candData))
	}
	switch baseDtype {
	case "bool":
		return checkBoolTensorClose(baseData, candData, int(numElems))
	case "int64", "int32":
		return checkIntTensorClose(baseDtype, baseData, candData, int(numElems), tol)
	default:
		return checkFloatTensorClose(baseDtype, baseData, candData, int(numElems), tol)
	}
}

func checkBoolTensorClose(baseData, candData []byte, numElems int) error {
	for i := range numElems {
		b, c := baseData[i] != 0, candData[i] != 0
		if b != c {
			return fmt.Errorf("bool element mismatch at index %d: baseline=%v candidate=%v", i, b, c)
		}
	}
	return nil
}

func checkFloatTensorClose(dtype string, baseData, candData []byte, numElems int, tol TensorTolerance) error {
	for i := range numElems {
		b, c := decodeFloatElem(dtype, baseData, i), decodeFloatElem(dtype, candData, i)
		if math.IsNaN(b) || math.IsInf(b, 0) || math.IsNaN(c) || math.IsInf(c, 0) {
			return fmt.Errorf("non-finite %s element at index %d: baseline=%v candidate=%v", dtype, i, b, c)
		}
		if floatDiffExceedsLimit(b, c, tol) {
			return fmt.Errorf("%s element mismatch at index %d: baseline=%g candidate=%g diff=%g limit=%g", dtype, i, b, c, math.Abs(c-b), tol.Atol+tol.Rtol*math.Abs(b))
		}
	}
	return nil
}

func floatDiffExceedsLimit(b, c float64, tol TensorTolerance) bool {
	diff := math.Abs(c - b)
	limit := tol.Atol + tol.Rtol*math.Abs(b)
	if math.IsInf(diff, 0) || math.IsInf(limit, 0) {
		return math.Abs(c*0.5-b*0.5) > tol.Atol*0.5+tol.Rtol*math.Abs(b*0.5)
	}
	return diff > limit
}

func checkIntTensorClose(dtype string, baseData, candData []byte, numElems int, tol TensorTolerance) error {
	for i := range numElems {
		b, c := decodeIntElem(dtype, baseData, i), decodeIntElem(dtype, candData, i)
		if b == c {
			continue
		}
		if tol.Atol == 0 && tol.Rtol == 0 {
			return fmt.Errorf("%s element mismatch at index %d: baseline=%d candidate=%d", dtype, i, b, c)
		}
		diff := float64(uint64(b) - uint64(c))
		if b < c {
			diff = float64(uint64(c) - uint64(b))
		}
		if limit := tol.Atol + tol.Rtol*math.Abs(float64(b)); diff > limit {
			return fmt.Errorf("%s element mismatch at index %d: baseline=%d candidate=%d diff=%g limit=%g", dtype, i, b, c, diff, limit)
		}
	}
	return nil
}

func normalizeValidationDtype(dtype string) string {
	switch d := strings.ToLower(strings.TrimSpace(dtype)); d {
	case "float", "fp32", "float32":
		return "float32"
	case "double", "fp64", "float64":
		return "float64"
	case "bf16", "bfloat16":
		return "bfloat16"
	case "half", "fp16", "float16":
		return "float16"
	case "long", "int64":
		return "int64"
	case "int", "int32":
		return "int32"
	default:
		return d
	}
}

func decodeFloatElem(dtype string, data []byte, idx int) float64 {
	switch dtype {
	case "float32":
		return float64(math.Float32frombits(binary.LittleEndian.Uint32(data[idx*4:])))
	case "float64":
		return math.Float64frombits(binary.LittleEndian.Uint64(data[idx*8:]))
	case "bfloat16":
		return float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(data[idx*2:])) << 16))
	case "float16":
		return float16ToFloat64(binary.LittleEndian.Uint16(data[idx*2:]))
	default:
		return math.NaN()
	}
}

func float16ToFloat64(bits uint16) float64 {
	sign := uint32(bits>>15) << 31
	exp := int((bits >> 10) & 0x1f)
	frac := uint32(bits & 0x03ff)
	switch exp {
	case 0:
		if frac == 0 {
			return float64(math.Float32frombits(sign))
		}
		v := math.Ldexp(float64(frac), -24)
		if sign != 0 {
			return -v
		}
		return v
	case 0x1f:
		if frac != 0 {
			return math.NaN()
		}
		if sign != 0 {
			return math.Inf(-1)
		}
		return math.Inf(1)
	default:
		return float64(math.Float32frombits(sign | uint32(exp-15+127)<<23 | frac<<13))
	}
}

func decodeIntElem(dtype string, data []byte, idx int) int64 {
	if dtype == "int32" {
		return int64(int32(binary.LittleEndian.Uint32(data[idx*4:])))
	}
	return int64(binary.LittleEndian.Uint64(data[idx*8:]))
}
