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
	"math"
	"strings"
	"sync"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

const (
	defaultCostHBMGBps       = 500.0
	defaultCostKernelGapUs   = 4.0
	defaultCostAllReduceUs   = 12.0
	defaultCostAllGatherUs   = 15.0
	defaultCostOverlapCredit = 3.0
	defaultCostPrefetchUs    = -1.5
	minCostHBMGBps           = 10.0
	maxCostHBMGBps           = 20000.0
	minCostKernelGapUs       = 0.1
	maxCostKernelGapUs       = 200.0
	minCostCollectiveUs      = 1.0
	maxCostCollectiveUs      = 2000.0
	minCostOverlapCreditUs   = 0.0
	maxCostOverlapCreditUs   = 500.0
	minCostPrefetchUs        = -500.0
	maxCostPrefetchUs        = 500.0
	costModelLearnRate       = 0.35
	costModelMaxRelativeStep = 0.35
)

// CostFeatures summarizes the execution-cost attributes extracted from a DefineFunctionRequest.
type CostFeatures struct {
	// HBMBytes is the total modeled HBM weight and KV cache traffic in bytes.
	HBMBytes int64
	// ComputeTimeUs is the analytical peak matrix compute lower bound in microseconds.
	ComputeTimeUs float64
	// KernelCount is the number of non-view executable ops across the graph.
	KernelCount int
	// AllReduceCount is the number of tensor-parallel all-reduce ops across the graph.
	AllReduceCount int
	// AllGatherCount is the number of tensor-parallel all-gather ops across the graph.
	AllGatherCount int
	// OverlapCount is the number of side-stream overlapped compute ops across the graph.
	OverlapCount int
	// PrefetchCount is the number of tensor-parallel all-reduce ops with L2 weight prefetches.
	PrefetchCount int
	// PrefetchBytes is the total prefetched weight traffic in bytes across all L2 weight prefetches.
	PrefetchBytes int64
}

// CostModelParams holds calibrated hardware latency parameters for a LatencyCostModel.
type CostModelParams struct {
	// EffectiveHBMGBps is the calibrated effective HBM memory bandwidth in GB/s.
	EffectiveHBMGBps float64
	// KernelGapUs is the calibrated per-kernel launch and gap overhead in microseconds.
	KernelGapUs float64
	// AllReduceUs is the calibrated latency per tensor-parallel all-reduce in microseconds.
	AllReduceUs float64
	// AllGatherUs is the calibrated latency per tensor-parallel all-gather in microseconds.
	AllGatherUs float64
	// OverlapCreditUs is the calibrated latency credit per side-stream overlapped compute op in microseconds.
	OverlapCreditUs float64
	// PrefetchCostUs is the calibrated latency delta per L2-prefetching all-reduce op in microseconds.
	// Negative values model a net L2 hit speedup, and positive values model a net stall.
	PrefetchCostUs float64
}

// CostModelStats reports the calibrated parameters and running prediction error of a LatencyCostModel.
type CostModelStats struct {
	// Params holds the current calibrated hardware latency parameters.
	Params CostModelParams
	// ObservationCount is the total number of valid latency observations applied.
	ObservationCount uint64
	// MeanAbsPctError is the running mean absolute percentage error across observations.
	MeanAbsPctError float64
}

// LatencyEstimate pairs extracted CostFeatures with the predicted per-step latency.
type LatencyEstimate struct {
	// Features holds the graph cost summary extracted for this prediction.
	Features CostFeatures
	// PredictedUs is the predicted per-step execution latency in microseconds.
	PredictedUs float64
}

// LatencyCostModel predicts per-step latency for rewritten DefineFunctionRequests
// and calibrates its hardware parameters online from measured wall-clock timings.
type LatencyCostModel struct {
	// mu guards params, observationCount, and totalAbsPctError.
	mu sync.RWMutex
	// hw holds the baseline roofline hardware profile used for feature extraction.
	hw RooflineHardware
	// params holds the current bounded hardware latency parameters.
	params CostModelParams
	// observationCount counts valid observations applied via Observe.
	observationCount uint64
	// totalAbsPctError accumulates pre-update absolute percentage errors across observations.
	totalAbsPctError float64
}

// DefaultCostModelParams initializes CostModelParams from a RooflineHardware profile.
func DefaultCostModelParams(hw RooflineHardware) CostModelParams {
	hbm := hw.HBMGBps
	if !isFiniteNonNeg(hbm) || hbm <= 0 {
		hbm = defaultCostHBMGBps
	}
	return clampCostModelParams(CostModelParams{
		EffectiveHBMGBps: hbm,
		KernelGapUs:      defaultCostKernelGapUs,
		AllReduceUs:      defaultCostAllReduceUs,
		AllGatherUs:      defaultCostAllGatherUs,
		OverlapCreditUs:  defaultCostOverlapCredit,
		PrefetchCostUs:   defaultCostPrefetchUs,
	})
}

// NewLatencyCostModel builds a LatencyCostModel initialized from hw.
func NewLatencyCostModel(hw RooflineHardware) *LatencyCostModel {
	return &LatencyCostModel{hw: hw, params: DefaultCostModelParams(hw)}
}

// NewLatencyCostModelFromMachine builds a LatencyCostModel initialized from a catalog machine.
func NewLatencyCostModelFromMachine(m *machines.Machine) *LatencyCostModel {
	return NewLatencyCostModel(RooflineHardwareFromMachine(m))
}

// ExtractCostFeatures extracts a CostFeatures summary from req and its WhileLoopOp bodies.
func ExtractCostFeatures(req *pb.DefineFunctionRequest, hw RooflineHardware) CostFeatures {
	if req == nil {
		return CostFeatures{}
	}
	return extractCostFeaturesWithRoofline(req, EstimateFunctionRoofline(req, hw))
}

func extractCostFeaturesWithRoofline(req *pb.DefineFunctionRequest, r FunctionRoofline) CostFeatures {
	if req == nil {
		return CostFeatures{}
	}
	out := CostFeatures{HBMBytes: r.HBMBytes, ComputeTimeUs: r.ComputeTimeMs * 1000}
	walkCostOpCounts(req.GetOps(), req.GetSlotMeta(), 0, &out)
	return out
}

func walkCostOpCounts(ops []*pb.FunctionOp, slotMeta []*pb.SlotMeta, depth int, out *CostFeatures) {
	if depth > maxSubgraphDepth {
		return
	}
	for _, op := range ops {
		if op == nil {
			continue
		}
		if wl := op.GetWhileLoop(); wl != nil {
			if body := wl.GetBody(); body != nil {
				var sub CostFeatures
				walkCostOpCounts(body.GetOps(), body.GetSlotMeta(), depth+1, &sub)
				iters := max(int64(wl.GetFixedIterations()), 1)
				out.KernelCount = satAddCount(out.KernelCount, sub.KernelCount, iters)
				out.AllReduceCount = satAddCount(out.AllReduceCount, sub.AllReduceCount, iters)
				out.AllGatherCount = satAddCount(out.AllGatherCount, sub.AllGatherCount, iters)
				out.OverlapCount = satAddCount(out.OverlapCount, sub.OverlapCount, iters)
				out.PrefetchCount = satAddCount(out.PrefetchCount, sub.PrefetchCount, iters)
				out.PrefetchBytes = satAddInt64(out.PrefetchBytes, satMulInt64(sub.PrefetchBytes, iters))
			}
			continue
		}
		if isRooflineViewOp(op) {
			continue
		}
		out.KernelCount = satAddCount(out.KernelCount, 1, 1)
		switch op.GetOp() {
		case TPAllReduceSumOp, tpAllReduceHCPostPreRMSNormWorkerOp:
			out.AllReduceCount = satAddCount(out.AllReduceCount, 1, 1)
		case TPAllGatherOp:
			out.AllGatherCount = satAddCount(out.AllGatherCount, 1, 1)
		}
		if opHasSideStreamOverlap(op) {
			out.OverlapCount = satAddCount(out.OverlapCount, 1, 1)
		}
		if hasPrefetch, prefetchBytes := opPrefetch(op, slotMeta); hasPrefetch {
			out.PrefetchCount = satAddCount(out.PrefetchCount, 1, 1)
			out.PrefetchBytes = satAddInt64(out.PrefetchBytes, prefetchBytes)
		}
	}
}

func opHasSideStreamOverlap(op *pb.FunctionOp) bool {
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "side_stream" {
			if v, ok := argBool(kw.GetValue()); ok && v {
				return true
			}
		}
	}
	args := op.GetArgs()
	boolAt := func(i int) bool { v, ok := argBool(args[i]); return ok && v }
	switch op.GetOp() {
	case hcMixesWorkerOp, fp8BlockLinearSwiGLUWorkerOp:
		return len(args) > 7 && boolAt(7)
	case fp8BlockLinearWorkerOp:
		return len(args) > 6 && boolAt(6)
	default:
		return false
	}
}

func opPrefetch(op *pb.FunctionOp, slotMeta []*pb.SlotMeta) (bool, int64) {
	var w0, w1 *pb.OpArg
	args := op.GetArgs()
	switch op.GetOp() {
	case TPAllReduceSumOp:
		if len(args) > 1 && !isNoneArg(args[1]) {
			w0 = args[1]
		}
		if len(args) > 2 && !isNoneArg(args[2]) {
			w1 = args[2]
		}
	case tpAllReduceHCPostPreRMSNormWorkerOp:
		if len(args) > 8 && !isNoneArg(args[8]) {
			w0 = args[8]
		}
		if len(args) > 9 && !isNoneArg(args[9]) {
			w1 = args[9]
		}
	default:
		return false, 0
	}
	for _, kw := range op.GetKwargs() {
		switch kw.GetName() {
		case "prefetch_w0":
			if !isNoneArg(kw.GetValue()) {
				w0 = kw.GetValue()
			}
		case "prefetch_w1":
			if !isNoneArg(kw.GetValue()) {
				w1 = kw.GetValue()
			}
		}
	}
	if w0 == nil && w1 == nil {
		return false, 0
	}
	var total int64
	for _, arg := range [2]*pb.OpArg{w0, w1} {
		if slot, ok := argSlot(arg); ok {
			if nbytes, okB := slotMetaBytes(slotMetaAt(slotMeta, slot)); okB && nbytes > 0 {
				total = satAddInt64(total, nbytes)
			}
		}
	}
	return true, total
}

// Predict estimates per-step execution latency in microseconds for features.
func (m *LatencyCostModel) Predict(features CostFeatures) float64 {
	m.mu.RLock()
	p := m.params
	m.mu.RUnlock()
	return predictLatencyUs(features, p)
}

// Estimate extracts CostFeatures from req and predicts its per-step latency in microseconds.
func (m *LatencyCostModel) Estimate(req *pb.DefineFunctionRequest) LatencyEstimate {
	f := ExtractCostFeatures(req, m.hw)
	return LatencyEstimate{Features: f, PredictedUs: m.Predict(f)}
}

// Observe updates the model's hardware parameters from a measured per-step latency in microseconds.
func (m *LatencyCostModel) Observe(features CostFeatures, measuredUs float64) {
	if !isFiniteNonNeg(measuredUs) || measuredUs <= 0 || !isFiniteNonNeg(features.ComputeTimeUs) {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	p := m.params
	predUs := predictLatencyUs(features, p)
	m.observationCount++
	m.totalAbsPctError += math.Abs(predUs-measuredUs) / measuredUs

	var cMem float64
	if features.HBMBytes > 0 && p.EffectiveHBMGBps > 0 {
		if memUs := float64(features.HBMBytes) / (p.EffectiveHBMGBps * 1e3); memUs >= features.ComputeTimeUs {
			cMem = memUs
		}
	}
	sOverlap := max(p.OverlapCreditUs, 1.0)
	sPrefetch := max(math.Abs(p.PrefetchCostUs), p.AllReduceUs)
	cKernel := float64(max(features.KernelCount, 0)) * p.KernelGapUs
	cAR := float64(max(features.AllReduceCount, 0)) * p.AllReduceUs
	cAG := float64(max(features.AllGatherCount, 0)) * p.AllGatherUs
	cOverlap := -float64(max(features.OverlapCount, 0)) * sOverlap
	cPrefetch := float64(max(features.PrefetchCount, 0)) * sPrefetch
	if overflow, transferUs := prefetchOverflow(features, p); overflow > 0 {
		cMem += transferUs
		cAR -= float64(features.PrefetchCount) * p.AllReduceUs
	}
	denom := cMem*cMem + cKernel*cKernel + cAR*cAR + cAG*cAG + cOverlap*cOverlap + cPrefetch*cPrefetch
	if denom <= 1e-12 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return
	}
	// Precondition each parameter by its current latency contribution so features
	// with disparate scales converge together without destabilizing.
	step := costModelLearnRate * (measuredUs - predUs) / denom
	if math.IsNaN(step) || math.IsInf(step, 0) {
		return
	}
	rel := func(c float64) float64 {
		if c == 0 {
			return 0
		}
		return clampFloat(step*c, -costModelMaxRelativeStep, costModelMaxRelativeStep)
	}
	if cMem > 0 {
		p.EffectiveHBMGBps /= 1 + rel(cMem)
	}
	p.KernelGapUs += p.KernelGapUs * rel(cKernel)
	p.AllReduceUs += p.AllReduceUs * rel(cAR)
	p.AllGatherUs += p.AllGatherUs * rel(cAG)
	p.OverlapCreditUs += sOverlap * rel(cOverlap)
	p.PrefetchCostUs += sPrefetch * rel(cPrefetch)
	m.params = clampCostModelParams(p)
}

// Stats returns a snapshot of the calibrated parameters and running prediction error.
func (m *LatencyCostModel) Stats() CostModelStats {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var mape float64
	if m.observationCount > 0 {
		mape = m.totalAbsPctError / float64(m.observationCount)
	}
	return CostModelStats{Params: m.params, ObservationCount: m.observationCount, MeanAbsPctError: mape}
}

// CostModelCalibrator stores calibrated LatencyCostModel instances keyed by hardware profile.
type CostModelCalibrator struct {
	// mu guards models so concurrent callers share one model per hardware profile key.
	mu sync.Mutex
	// models maps normalized hardware profile keys to their calibrated LatencyCostModel.
	models map[string]*LatencyCostModel
}

// NewCostModelCalibrator returns an empty CostModelCalibrator registry.
func NewCostModelCalibrator() *CostModelCalibrator {
	return &CostModelCalibrator{models: make(map[string]*LatencyCostModel)}
}

// ForHardware returns the calibrated LatencyCostModel for hardwareKey, creating one from hw if absent.
func (c *CostModelCalibrator) ForHardware(hardwareKey string, hw RooflineHardware) *LatencyCostModel {
	key := normalizeCostHardwareKey(hardwareKey)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.models == nil {
		c.models = make(map[string]*LatencyCostModel)
	}
	model := c.models[key]
	if model == nil {
		model = NewLatencyCostModel(hw)
		c.models[key] = model
	}
	return model
}

// Estimate extracts CostFeatures from req and predicts latency using the model for hardwareKey.
func (c *CostModelCalibrator) Estimate(hardwareKey string, hw RooflineHardware, req *pb.DefineFunctionRequest) LatencyEstimate {
	return c.ForHardware(hardwareKey, hw).Estimate(req)
}

// Observe records a measured per-step latency in microseconds for hardwareKey.
func (c *CostModelCalibrator) Observe(hardwareKey string, hw RooflineHardware, features CostFeatures, measuredUs float64) {
	c.ForHardware(hardwareKey, hw).Observe(features, measuredUs)
}

// Stats returns the calibration snapshot for hardwareKey when a model exists for that profile.
func (c *CostModelCalibrator) Stats(hardwareKey string) (CostModelStats, bool) {
	c.mu.Lock()
	model := c.models[normalizeCostHardwareKey(hardwareKey)]
	c.mu.Unlock()
	if model == nil {
		return CostModelStats{}, false
	}
	return model.Stats(), true
}

func prefetchOverflow(f CostFeatures, p CostModelParams) (overflowUs, transferUs float64) {
	if f.PrefetchCount <= 0 || f.PrefetchBytes <= 0 || p.EffectiveHBMGBps <= 0 {
		return 0, 0
	}
	transferUs = float64(f.PrefetchBytes) / (p.EffectiveHBMGBps * 1e3)
	windowUs := float64(f.PrefetchCount) * p.AllReduceUs
	if transferUs <= windowUs {
		return 0, transferUs
	}
	return transferUs - windowUs, transferUs
}

func predictLatencyUs(f CostFeatures, p CostModelParams) float64 {
	var memUs, computeUs float64
	if f.HBMBytes > 0 && p.EffectiveHBMGBps > 0 {
		memUs = float64(f.HBMBytes) / (p.EffectiveHBMGBps * 1e3)
	}
	if isFiniteNonNeg(f.ComputeTimeUs) {
		computeUs = f.ComputeTimeUs
	}
	baseUs := max(memUs, computeUs)
	overflowUs, _ := prefetchOverflow(f, p)
	overheadUs := float64(max(f.KernelCount, 0))*p.KernelGapUs +
		float64(max(f.AllReduceCount, 0))*p.AllReduceUs +
		float64(max(f.AllGatherCount, 0))*p.AllGatherUs -
		float64(max(f.OverlapCount, 0))*p.OverlapCreditUs +
		float64(max(f.PrefetchCount, 0))*p.PrefetchCostUs +
		overflowUs
	return max(baseUs+overheadUs, baseUs*0.5, 0)
}

func clampCostModelParams(p CostModelParams) CostModelParams {
	p.EffectiveHBMGBps = clampFloat(p.EffectiveHBMGBps, minCostHBMGBps, maxCostHBMGBps)
	p.KernelGapUs = clampFloat(p.KernelGapUs, minCostKernelGapUs, maxCostKernelGapUs)
	p.AllReduceUs = clampFloat(p.AllReduceUs, minCostCollectiveUs, maxCostCollectiveUs)
	p.AllGatherUs = clampFloat(p.AllGatherUs, minCostCollectiveUs, maxCostCollectiveUs)
	p.OverlapCreditUs = clampFloat(p.OverlapCreditUs, minCostOverlapCreditUs, maxCostOverlapCreditUs)
	p.PrefetchCostUs = clampFloat(p.PrefetchCostUs, minCostPrefetchUs, maxCostPrefetchUs)
	return p
}

func clampFloat(v, lo, hi float64) float64 {
	if math.IsNaN(v) {
		return lo
	}
	return min(max(v, lo), hi)
}

func normalizeCostHardwareKey(hardwareKey string) string {
	if key := strings.TrimSpace(hardwareKey); key != "" {
		return key
	}
	return "unknown"
}

func satAddCount(base, add int, mult int64) int {
	if add <= 0 || mult <= 0 {
		return base
	}
	if sum := satAddInt64(int64(base), satMulInt64(int64(add), mult)); sum <= math.MaxInt {
		return int(sum)
	}
	return math.MaxInt
}
