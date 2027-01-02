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
	"sync"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func testCostLinearReq(fused bool) *pb.DefineFunctionRequest {
	ops := []*pb.FunctionOp{
		{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}},
		{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
		{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(3)}},
		{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(4), slotArg(3)}},
	}
	meta := []*pb.SlotMeta{
		testSlotMeta("bfloat16", 1, 4096),
		testSlotMeta("bfloat16", 4096, 4096),
		testSlotMeta("bfloat16", 4096, 4096),
		testSlotMeta("bfloat16", 1, 4096),
		testSlotMeta("bfloat16", 1, 4096),
		testSlotMeta("bfloat16", 1, 4096),
	}
	outSlot := uint32(5)
	if fused {
		ops = []*pb.FunctionOp{
			{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
		}
		meta = meta[:4]
		outSlot = 3
	}
	return &pb.DefineFunctionRequest{
		Name: "linear_block", NumInputs: 1, BoundInputHandles: []uint64{101},
		Ops: ops, OutputSlots: []uint32{outSlot}, SlotMeta: meta,
	}
}

func testCostTPAndOverlapReq(sideStream, prefetch bool, weightRows int64) *pb.DefineFunctionRequest {
	mixArgs := []*pb.OpArg{
		slotArg(0), slotArg(1), slotArg(1), slotArg(1), intArg(20), fltArg(1e-20), fltArg(1e-6), boolOpArg(sideStream),
	}
	arArgs := []*pb.OpArg{
		slotArg(0), slotArg(0), slotArg(2), slotArg(3), slotArg(4), slotArg(1), fltArg(1e-6), boolOpArg(sideStream),
	}
	var arKwargs []*pb.NamedOpArg
	if prefetch {
		arKwargs = []*pb.NamedOpArg{
			{Name: "prefetch_w0", Value: slotArg(1)},
			{Name: "prefetch_w1", Value: slotArg(1)},
		}
	}
	weightMeta := testSlotMeta("bfloat16", weightRows, 4096)
	body := &pb.FunctionSubgraph{
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: hcMixesWorkerOp, UnpackOutputs: 3, Args: mixArgs},
			{Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2, Args: arArgs, Kwargs: arKwargs},
			{Op: TPAllGatherOp, Args: []*pb.OpArg{slotArg(6), intArg(-1)}},
		},
		OutputSlots: []uint32{5},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 4096),
			weightMeta,
			testSlotMeta("bfloat16", 1, 4),
			testSlotMeta("bfloat16", 1, 4),
			testSlotMeta("bfloat16", 1, 4, 4),
			testSlotMeta("bfloat16", 1, 4096),
			testSlotMeta("bfloat16", 1, 4096),
			testSlotMeta("bfloat16", 1, 8192),
		},
	}
	return &pb.DefineFunctionRequest{
		Name: "tp_loop_block", NumInputs: 1, BoundInputHandles: []uint64{201},
		Ops: []*pb.FunctionOp{{
			UnpackOutputs: 1,
			WhileLoop: &pb.WhileLoopOp{
				CarriedSlots:    []uint32{0},
				InvariantSlots:  []uint32{1},
				FixedIterations: 2,
				Cond:            &pb.FunctionSubgraph{NumInputs: 2, OutputSlots: []uint32{0}},
				Body:            body,
			},
		}},
		OutputSlots: []uint32{2},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 4096),
			weightMeta,
			testSlotMeta("bfloat16", 1, 4096),
		},
	}
}

func TestLatencyCostModel_FeaturesAndDefaultRanking(t *testing.T) {
	m, err := machines.Lookup("g4-standard-48")
	if err != nil {
		t.Fatalf("machines.Lookup: %v", err)
	}
	model := NewLatencyCostModelFromMachine(m)
	assertNear(t, "initial EffectiveHBMGBps", model.Stats().Params.EffectiveHBMGBps, 1597, 1e-9)

	unfused := model.Estimate(testCostLinearReq(false))
	fused := model.Estimate(testCostLinearReq(true))
	if unfused.Features.KernelCount != 3 || fused.Features.KernelCount != 1 {
		t.Fatalf("kernel counts = (unfused=%d, fused=%d), want (3, 1)", unfused.Features.KernelCount, fused.Features.KernelCount)
	}
	if unfused.Features.HBMBytes != fused.Features.HBMBytes || unfused.Features.HBMBytes != 4096*4096*2 {
		t.Fatalf("HBMBytes = (unfused=%d, fused=%d), want %d", unfused.Features.HBMBytes, fused.Features.HBMBytes, 4096*4096*2)
	}
	if !(fused.PredictedUs < unfused.PredictedUs) {
		t.Fatalf("expected fused (%.3f us) < unfused (%.3f us)", fused.PredictedUs, unfused.PredictedUs)
	}

	plainSmallTP := model.Estimate(testCostTPAndOverlapReq(false, false, 512))
	sideSmallTP := model.Estimate(testCostTPAndOverlapReq(true, false, 512))
	smallPrefetchTP := model.Estimate(testCostTPAndOverlapReq(true, true, 512))
	if plainSmallTP.Features.KernelCount != 6 || plainSmallTP.Features.AllReduceCount != 2 || plainSmallTP.Features.AllGatherCount != 2 ||
		plainSmallTP.Features.OverlapCount != 0 || plainSmallTP.Features.PrefetchCount != 0 || plainSmallTP.Features.PrefetchBytes != 0 {
		t.Fatalf("plainSmallTP features = %+v, want kernels=6 ar=2 ag=2 overlap=0 prefetch=0/0B", plainSmallTP.Features)
	}
	const smallPrefetchBytes = int64(2 * 2 * 512 * 4096 * 2)
	if sideSmallTP.Features.OverlapCount != 2 || sideSmallTP.Features.PrefetchCount != 0 || sideSmallTP.Features.PrefetchBytes != 0 {
		t.Fatalf("sideSmallTP features = %+v, want overlap=2 prefetch=0/0B", sideSmallTP.Features)
	}
	if smallPrefetchTP.Features.OverlapCount != 2 || smallPrefetchTP.Features.PrefetchCount != 2 || smallPrefetchTP.Features.PrefetchBytes != smallPrefetchBytes {
		t.Fatalf("smallPrefetchTP features = %+v, want overlap=2 prefetch=2/%dB", smallPrefetchTP.Features, smallPrefetchBytes)
	}
	if !(smallPrefetchTP.PredictedUs < sideSmallTP.PredictedUs && sideSmallTP.PredictedUs < plainSmallTP.PredictedUs) {
		t.Fatalf("expected smallPrefetch (%.3f) < side (%.3f) < plain (%.3f)", smallPrefetchTP.PredictedUs, sideSmallTP.PredictedUs, plainSmallTP.PredictedUs)
	}

	sideLargeTP := model.Estimate(testCostTPAndOverlapReq(true, false, 4096))
	largePrefetchTP := model.Estimate(testCostTPAndOverlapReq(true, true, 4096))
	const largePrefetchBytes = int64(2 * 2 * 4096 * 4096 * 2)
	if largePrefetchTP.Features.OverlapCount != 2 || largePrefetchTP.Features.PrefetchCount != 2 || largePrefetchTP.Features.PrefetchBytes != largePrefetchBytes {
		t.Fatalf("largePrefetchTP features = %+v, want overlap=2 prefetch=2/%dB", largePrefetchTP.Features, largePrefetchBytes)
	}
	if !(largePrefetchTP.PredictedUs > sideLargeTP.PredictedUs) {
		t.Fatalf("expected overflowing largePrefetch (%.3f) > side (%.3f)", largePrefetchTP.PredictedUs, sideLargeTP.PredictedUs)
	}

	posPrefetch := ExtractCostFeatures(&pb.DefineFunctionRequest{
		NumInputs: 2,
		Ops: []*pb.FunctionOp{
			{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0), slotArg(1), {Kind: &pb.OpArg_NoneVal{NoneVal: true}}}},
		},
		OutputSlots: []uint32{2},
		SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 4096), testSlotMeta("bfloat16", 4096, 4096), testSlotMeta("bfloat16", 1, 4096)},
	}, model.hw)
	const wantPosBytes = int64(4096 * 4096 * 2)
	if posPrefetch.KernelCount != 1 || posPrefetch.AllReduceCount != 1 || posPrefetch.OverlapCount != 0 ||
		posPrefetch.PrefetchCount != 1 || posPrefetch.PrefetchBytes != wantPosBytes {
		t.Fatalf("posPrefetch features = %+v, want kernels=1 ar=1 overlap=0 prefetch=1/%dB", posPrefetch, wantPosBytes)
	}
}

func TestLatencyCostModel_OnlineCalibrationAndBounds(t *testing.T) {
	hw := mustRooflineHardware(t, "g4-standard-48")
	trueParams := CostModelParams{
		EffectiveHBMGBps: 650,
		KernelGapUs:      6,
		AllReduceUs:      85,
		AllGatherUs:      50,
		OverlapCreditUs:  5,
	}
	samples := []CostFeatures{
		{HBMBytes: 64_000_000, KernelCount: 4},
		{HBMBytes: 128_000_000, KernelCount: 6},
		{HBMBytes: 32_000_000, KernelCount: 8, AllReduceCount: 4},
		{HBMBytes: 32_000_000, KernelCount: 6, AllReduceCount: 2, AllGatherCount: 1, OverlapCount: 2},
	}

	model := NewLatencyCostModel(hw)
	initialErr := meanRelError(model, samples, trueParams)
	for range 12 {
		for _, f := range samples {
			model.Observe(f, predictLatencyUs(f, trueParams))
		}
	}
	calibratedErr := meanRelError(model, samples, trueParams)
	stats := model.Stats()
	if stats.ObservationCount != uint64(12*len(samples)) {
		t.Fatalf("ObservationCount = %d, want %d", stats.ObservationCount, 12*len(samples))
	}
	if !(calibratedErr < initialErr*0.15) {
		t.Fatalf("calibration did not reduce error enough: initial=%.4f calibrated=%.4f params=%+v", initialErr, calibratedErr, stats.Params)
	}
	if stats.Params.EffectiveHBMGBps >= 1000 || stats.Params.AllReduceUs <= 50 {
		t.Fatalf("calibrated params did not move toward synthetic hardware: %+v", stats.Params)
	}
	if !(stats.MeanAbsPctError > 0 && stats.MeanAbsPctError < initialErr) {
		t.Fatalf("MeanAbsPctError = %.4f, want in (0, %.4f)", stats.MeanAbsPctError, initialErr)
	}

	// Extreme outliers and invalid measurements must stay within physical bounds.
	beforeCount := model.Stats().ObservationCount
	for _, bad := range []float64{0, -5, math.NaN(), math.Inf(1)} {
		model.Observe(samples[0], bad)
	}
	if model.Stats().ObservationCount != beforeCount {
		t.Fatalf("invalid measurements mutated ObservationCount: got %d, want %d", model.Stats().ObservationCount, beforeCount)
	}
	// Non-finite ComputeTimeUs must not propagate NaN or Inf into Predict.
	basePred := model.Predict(CostFeatures{KernelCount: 2})
	for _, badCompute := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), -10} {
		got := model.Predict(CostFeatures{ComputeTimeUs: badCompute, KernelCount: 2})
		if math.IsNaN(got) || math.IsInf(got, 0) || got != basePred {
			t.Fatalf("Predict(ComputeTimeUs=%v) = %v, want %v", badCompute, got, basePred)
		}
	}
	// Overflowing step in Observe must leave absent feature parameters unchanged.
	overflowModel := NewLatencyCostModel(hw)
	beforeOverflow := overflowModel.Stats().Params
	overflowModel.Observe(CostFeatures{HBMBytes: 10}, 1e305)
	if after := overflowModel.Stats().Params; after != beforeOverflow {
		t.Fatalf("overflowing Observe mutated params: got %+v, want %+v", after, beforeOverflow)
	}
	for range 40 {
		model.Observe(samples[2], 1e9)
		model.Observe(samples[3], 1e-4)
		model.Observe(CostFeatures{HBMBytes: 32_000_000, KernelCount: 6, AllReduceCount: 2, PrefetchCount: 2, PrefetchBytes: 8 << 20}, 1e9)
		model.Observe(CostFeatures{HBMBytes: 32_000_000, KernelCount: 6, AllReduceCount: 2, PrefetchCount: 2, PrefetchBytes: 8 << 20}, 1e-4)
	}
	p := model.Stats().Params
	if p.EffectiveHBMGBps < minCostHBMGBps || p.EffectiveHBMGBps > maxCostHBMGBps ||
		p.KernelGapUs < minCostKernelGapUs || p.KernelGapUs > maxCostKernelGapUs ||
		p.AllReduceUs < minCostCollectiveUs || p.AllReduceUs > maxCostCollectiveUs ||
		p.AllGatherUs < minCostCollectiveUs || p.AllGatherUs > maxCostCollectiveUs ||
		p.OverlapCreditUs < minCostOverlapCreditUs || p.OverlapCreditUs > maxCostOverlapCreditUs ||
		p.PrefetchCostUs < minCostPrefetchUs || p.PrefetchCostUs > maxCostPrefetchUs {
		t.Fatalf("params escaped physical bounds: %+v", p)
	}
}

func TestLatencyCostModel_PrefetchStallCalibrationIndependentOfOverlap(t *testing.T) {
	hw := mustRooflineHardware(t, "g4-standard-48")

	plain := ExtractCostFeatures(testCostTPAndOverlapReq(false, false, 512), hw)
	prefetchOnly := ExtractCostFeatures(testCostTPAndOverlapReq(false, true, 512), hw)
	sideOnly := ExtractCostFeatures(testCostTPAndOverlapReq(true, false, 512), hw)
	sideWithSmallPrefetch := ExtractCostFeatures(testCostTPAndOverlapReq(true, true, 512), hw)

	// Isolated prefetch stall observations must leave OverlapCreditUs untouched.
	isolated := NewLatencyCostModel(hw)
	truth := DefaultCostModelParams(hw)
	truth.OverlapCreditUs = 5.0
	truth.PrefetchCostUs = 12.0
	for range 12 {
		isolated.Observe(plain, predictLatencyUs(plain, truth))
		isolated.Observe(prefetchOnly, predictLatencyUs(prefetchOnly, truth))
	}
	if p := isolated.Stats().Params; p.PrefetchCostUs <= 0 || p.OverlapCreditUs != defaultCostOverlapCredit {
		t.Fatalf("isolated prefetch calibration params = %+v, want PrefetchCostUs>0 and unchanged OverlapCreditUs=%.3f", p, defaultCostOverlapCredit)
	}
	if !(isolated.Predict(plain) < isolated.Predict(prefetchOnly)) {
		t.Fatalf("isolated ranking: plain=%.3f prefetchOnly=%.3f, want plain < prefetchOnly",
			isolated.Predict(plain), isolated.Predict(prefetchOnly))
	}

	// Combined side-stream overlap + small prefetch stall must learn positive PrefetchCostUs
	// and rank sideOnly faster than both plain and sideWithSmallPrefetch, deterministically.
	calibrate := func() *LatencyCostModel {
		m := NewLatencyCostModel(hw)
		if !(m.Predict(sideWithSmallPrefetch) < m.Predict(sideOnly)) {
			t.Fatalf("initial Predict: smallPrefetch=%.3f sideOnly=%.3f, want smallPrefetch < sideOnly",
				m.Predict(sideWithSmallPrefetch), m.Predict(sideOnly))
		}
		for range 15 {
			for _, f := range []CostFeatures{plain, sideOnly, sideWithSmallPrefetch} {
				m.Observe(f, predictLatencyUs(f, truth))
			}
		}
		return m
	}

	model := calibrate()
	model2 := calibrate()
	if model.Stats() != model2.Stats() {
		t.Fatalf("calibration is not deterministic: run1=%+v run2=%+v", model.Stats(), model2.Stats())
	}
	params := model.Stats().Params
	if !(params.PrefetchCostUs > 0) {
		t.Fatalf("PrefetchCostUs = %.3f, want > 0 after observing prefetch stalls", params.PrefetchCostUs)
	}
	if !(params.OverlapCreditUs > defaultCostOverlapCredit*0.8) {
		t.Fatalf("OverlapCreditUs = %.3f degraded excessively from default %.3f", params.OverlapCreditUs, defaultCostOverlapCredit)
	}
	predPlain := model.Predict(plain)
	predSide := model.Predict(sideOnly)
	predPrefetch := model.Predict(sideWithSmallPrefetch)
	if !(predSide < predPrefetch && predSide < predPlain) {
		t.Fatalf("calibrated ranking: side=%.3f plain=%.3f prefetch=%.3f, want side < plain and side < prefetch",
			predSide, predPlain, predPrefetch)
	}
}

func TestCostModelCalibrator_CrossFunctionTransferAndConcurrency(t *testing.T) {
	hw := mustRooflineHardware(t, "g4-standard-48")
	cal := NewCostModelCalibrator()
	const pcieKey = "cuda:pcie-tp4"
	const nvlinkKey = "cuda:nvlink-tp4"

	fnA := CostFeatures{HBMBytes: 16_000_000, KernelCount: 4, AllReduceCount: 2}
	fnB := CostFeatures{HBMBytes: 32_000_000, KernelCount: 6, AllReduceCount: 4}
	pcieTrue := CostModelParams{EffectiveHBMGBps: 1597, KernelGapUs: 4, AllReduceUs: 90, AllGatherUs: 15, OverlapCreditUs: 3}

	beforeErr := math.Abs(cal.ForHardware(pcieKey, hw).Predict(fnB)-predictLatencyUs(fnB, pcieTrue)) / predictLatencyUs(fnB, pcieTrue)
	for range 20 {
		cal.Observe(pcieKey, hw, fnA, predictLatencyUs(fnA, pcieTrue))
	}
	afterErr := math.Abs(cal.ForHardware(pcieKey, hw).Predict(fnB)-predictLatencyUs(fnB, pcieTrue)) / predictLatencyUs(fnB, pcieTrue)
	if !(afterErr < beforeErr*0.5) {
		t.Fatalf("cross-function error did not improve: before=%.4f after=%.4f", beforeErr, afterErr)
	}
	if _, ok := cal.Stats(nvlinkKey); ok {
		t.Fatalf("unexpected stats for unobserved hardware key %q", nvlinkKey)
	}

	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				cal.Observe(nvlinkKey, hw, fnA, 60)
				_ = cal.Estimate(nvlinkKey, hw, testCostLinearReq(true))
				_, _ = cal.Stats(nvlinkKey)
			}
		}()
	}
	wg.Wait()
	if st, ok := cal.Stats(nvlinkKey); !ok || st.ObservationCount != 160 {
		t.Fatalf("concurrent Stats(%q) = (%+v, %v), want ObservationCount=160", nvlinkKey, st, ok)
	}
}

func meanRelError(m *LatencyCostModel, samples []CostFeatures, truth CostModelParams) float64 {
	var total float64
	for _, f := range samples {
		want := predictLatencyUs(f, truth)
		total += math.Abs(m.Predict(f)-want) / want
	}
	return total / float64(len(samples))
}
