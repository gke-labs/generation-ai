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
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"github.com/gke-labs/generation-ai/vxpu/pkg/machines"
)

func mustRooflineHardware(t *testing.T, machineName string) RooflineHardware {
	t.Helper()
	m, err := machines.Lookup(machineName)
	if err != nil {
		t.Fatalf("machines.Lookup(%q): %v", machineName, err)
	}
	return RooflineHardwareFromMachine(m)
}

func assertNear(t *testing.T, name string, got, want, relTol float64) {
	t.Helper()
	if diff := math.Abs(got - want); diff > relTol*max(math.Abs(want), 1e-12) {
		t.Errorf("%s = %.9g, want %.9g", name, got, want)
	}
}

func TestEstimateFunctionRoofline_ThinMDecodeGEMMGQA(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	tpuV5e := mustRooflineHardware(t, "ct5lp-hightpu-1t")
	assertNear(t, "blackwell.HBMGBps", blackwell.HBMGBps, 1597, 1e-9)
	assertNear(t, "tpuV5e.HBMGBps", tpuV5e.HBMGBps, 819, 1e-9)

	for _, b := range []int64{1, 8} {
		req := &pb.DefineFunctionRequest{
			Name:              "decode_gemm_gqa",
			NumInputs:         4,
			BoundInputHandles: []uint64{101},
			Ops: []*pb.FunctionOp{
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(4)}},
				{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(5)}},
				{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(6), seqArg(intArg(b), intArg(32), intArg(1), intArg(128))}},
				{Op: gqaAttentionWorkerOp, Args: []*pb.OpArg{slotArg(7), slotArg(1), slotArg(2), slotArg(3), fltArg(1.0 / math.Sqrt(128))}},
			},
			OutputSlots: []uint32{8},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", b, 4096),
				testSlotMeta("bfloat16", b, 8, 2048, 128),
				testSlotMeta("bfloat16", b, 8, 2048, 128),
				testSlotMeta("int64", 1),
				testSlotMeta("bfloat16", 4096, 4096),
				testSlotMeta("bfloat16", 4096, 4096),
				testSlotMeta("bfloat16", b, 4096),
				testSlotMeta("bfloat16", b, 32, 1, 128),
				testSlotMeta("bfloat16", b, 32, 1, 128),
			},
		}
		wantW := int64(4096 * 4096 * 2)
		wantKV := 2 * b * 8 * 2048 * 128 * 2
		wantHBM := wantW + wantKV
		wantFLOPs := 2*float64(b)*4096*4096 + 4*float64(b)*32*1*2048*128

		for _, tc := range []struct {
			name string
			hw   RooflineHardware
		}{{"blackwell", blackwell}, {"tpu_v5e", tpuV5e}} {
			est := EstimateFunctionRoofline(req, tc.hw)
			if est.WeightBytes != wantW || est.KVBytes != wantKV || est.HBMBytes != wantHBM {
				t.Errorf("b=%d %s bytes = (w=%d, kv=%d, hbm=%d), want (%d, %d, %d)",
					b, tc.name, est.WeightBytes, est.KVBytes, est.HBMBytes, wantW, wantKV, wantHBM)
			}
			assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
			assertNear(t, "ArithmeticIntensity", est.ArithmeticIntensity, wantFLOPs/float64(wantHBM), 1e-12)
			assertNear(t, "PredictedMinMs", est.PredictedMinMs, float64(wantHBM)/(tc.hw.HBMGBps*1e6), 1e-12)
			if est.Bottleneck != RooflineBottleneckMemory {
				t.Errorf("b=%d %s Bottleneck = %q, want %q", b, tc.name, est.Bottleneck, RooflineBottleneckMemory)
			}
		}
	}
}

func TestEstimateFunctionRoofline_ComputeBoundPrefillGEMM(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	tpuV5e := mustRooflineHardware(t, "ct5lp-hightpu-1t")
	const m, k, n = 2048, 4096, 4096
	req := &pb.DefineFunctionRequest{
		Name:              "prefill_gemm",
		NumInputs:         1,
		BoundInputHandles: []uint64{201},
		Ops:               []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
		OutputSlots:       []uint32{2},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", m, k),
			testSlotMeta("bfloat16", k, n),
			testSlotMeta("bfloat16", m, n),
		},
	}
	wantBytes := int64(k * n * 2)
	wantFLOPs := 2 * float64(m) * float64(n) * float64(k)
	for _, tc := range []struct {
		name string
		hw   RooflineHardware
	}{{"blackwell", blackwell}, {"tpu_v5e", tpuV5e}} {
		est := EstimateFunctionRoofline(req, tc.hw)
		if est.WeightBytes != wantBytes || est.HBMBytes != wantBytes {
			t.Errorf("%s bytes = (w=%d, hbm=%d), want %d", tc.name, est.WeightBytes, est.HBMBytes, wantBytes)
		}
		assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
		wantCompMs := wantFLOPs / (tc.hw.BF16TFLOPS * 1e9)
		assertNear(t, "PredictedMinMs", est.PredictedMinMs, wantCompMs, 1e-12)
		assertNear(t, "ArithmeticIntensity", est.ArithmeticIntensity, wantFLOPs/float64(wantBytes), 1e-12)
		if est.Bottleneck != RooflineBottleneckCompute {
			t.Errorf("%s Bottleneck = %q, want %q", tc.name, est.Bottleneck, RooflineBottleneckCompute)
		}
	}
}

func TestEstimateFunctionRoofline_FP8IndexedMatvecAndOps(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	tpuV5e := mustRooflineHardware(t, "ct5lp-hightpu-1t")
	req := &pb.DefineFunctionRequest{
		Name:              "moe_fp8_mixed",
		NumInputs:         4,
		BoundInputHandles: []uint64{301, 302, 303, 304},
		Ops: []*pb.FunctionOp{
			{Op: fp8BlockIndexedMatvecWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(4), slotArg(5), slotArg(1), intArg(128), intArg(128)}},
			{Op: "aten.addmm.default", Args: []*pb.OpArg{slotArg(6), slotArg(8), slotArg(7)}},
			{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(2), slotArg(3)}},
		},
		OutputSlots: []uint32{9, 10},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 8, 2048),
			testSlotMeta("int64", 8),
			testSlotMeta("bfloat16", 4, 2, 64),
			testSlotMeta("bfloat16", 4, 64, 32),
			testSlotMeta("float8_e4m3fn", 64, 1024, 2048),
			testSlotMeta("float8_e8m0fnu", 64, 8, 16),
			testSlotMeta("bfloat16", 1024),
			testSlotMeta("bfloat16", 1024, 1024),
			testSlotMeta("bfloat16", 8, 1024),
			testSlotMeta("bfloat16", 8, 1024),
			testSlotMeta("bfloat16", 4, 2, 32),
		},
	}
	wantWeightBytes := int64(8*1024*2048*1 + 8*8*16*1 + 1024*2 + 1024*1024*2)
	wantFP8 := 2.0 * 8 * 1024 * 2048
	wantBF16 := 2.0*8*1024*1024 + 2.0*4*2*32*64

	bwEst := EstimateFunctionRoofline(req, blackwell)
	if bwEst.WeightBytes != wantWeightBytes {
		t.Fatalf("WeightBytes = %d, want %d", bwEst.WeightBytes, wantWeightBytes)
	}
	assertNear(t, "FLOPs", bwEst.FLOPs, wantFP8+wantBF16, 1e-12)
	assertNear(t, "FP8FLOPs", bwEst.FP8FLOPs, wantFP8, 1e-12)
	assertNear(t, "Blackwell ComputeTimeMs", bwEst.ComputeTimeMs, wantBF16/(blackwell.BF16TFLOPS*1e9)+wantFP8/(blackwell.FP8TFLOPS*1e9), 1e-12)

	tpuEst := EstimateFunctionRoofline(req, tpuV5e)
	assertNear(t, "TPU v5e ComputeTimeMs", tpuEst.ComputeTimeMs, (wantFP8+wantBF16)/(tpuV5e.BF16TFLOPS*1e9), 1e-12)
}

func TestEstimateFunctionRoofline_FP4GroupedMM(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	const m, e, n, k = 1024, 8, 512, 2048
	req := &pb.DefineFunctionRequest{
		Name:              "moe_fp4_grouped_mm",
		NumInputs:         2,
		BoundInputHandles: []uint64{801, 802},
		Ops: []*pb.FunctionOp{
			{Op: fp4GroupedMMWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(2), slotArg(3), slotArg(1)}},
		},
		OutputSlots: []uint32{4},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", m, k),
			testSlotMeta("int32", e),
			testSlotMeta("int8", e, n, k/2),
			testSlotMeta("float8_e8m0fnu", e, n, k/32),
			testSlotMeta("bfloat16", m, n),
		},
	}
	wantFLOPs := 2.0 * m * n * k
	wantWeightBytes := int64(e*n*(k/2) + e*n*(k/32))

	est := EstimateFunctionRoofline(req, blackwell)
	if est.WeightBytes != wantWeightBytes {
		t.Fatalf("WeightBytes = %d, want %d", est.WeightBytes, wantWeightBytes)
	}
	assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
	assertNear(t, "FP8FLOPs", est.FP8FLOPs, 0, 1e-12)
	assertNear(t, "ComputeTimeMs", est.ComputeTimeMs, wantFLOPs/(blackwell.BF16TFLOPS*1e9), 1e-12)

	// Rewriting packed FP4 dequant + aten._grouped_mm.default preserves grouped-matmul FLOPs.
	raw := parseATenGraph(t, fp4GroupedSingleProjDSL("bf16", "i8", "e8m0", 16, 8, 16, 64, 32))
	rewritten, summary := rewriteDefineFunctionForDevice(raw, "cuda:0")
	if len(summary) != 1 || summary[0].GetRule() != fp4GroupedMMRuleName {
		t.Fatalf("summary = %v, want [{%s 1}]", summary, fp4GroupedMMRuleName)
	}
	wantRewrittenFLOPs := 2.0 * 16 * 16 * 64
	assertNear(t, "pre-rewrite FLOPs", EstimateFunctionRoofline(raw, blackwell).FLOPs, wantRewrittenFLOPs, 1e-12)
	assertNear(t, "post-rewrite FLOPs", EstimateFunctionRoofline(rewritten, blackwell).FLOPs, wantRewrittenFLOPs, 1e-12)
}

func TestEstimateFunctionRoofline_FP4IndexedMatvecSwiGLU(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	const m, topK, e, n2, k = 1, 6, 384, 2304, 5120
	req := &pb.DefineFunctionRequest{
		Name:              "moe_fp4_indexed_matvec_swiglu",
		NumInputs:         2,
		BoundInputHandles: []uint64{811, 812},
		Ops: []*pb.FunctionOp{
			{Op: fp4IndexedMatvecSwiGLUWorkerOp, Args: []*pb.OpArg{
				slotArg(0), slotArg(2), slotArg(3), slotArg(1),
				{Kind: &pb.OpArg_FloatVal{FloatVal: 10.0}},
			}},
		},
		OutputSlots: []uint32{4},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", m, k),
			testSlotMeta("int64", m, topK),
			testSlotMeta("int8", e, n2, k/2),
			testSlotMeta("float8_e8m0fnu", e, n2, k/32),
			testSlotMeta("bfloat16", m, topK, n2/2),
		},
	}
	wantWeightBytes := int64(m * topK * (n2*(k/2) + n2*(k/32)))
	wantFLOPs := 2.0 * m * topK * n2 * k
	est := EstimateFunctionRoofline(req, blackwell)
	if est.WeightBytes != wantWeightBytes {
		t.Fatalf("WeightBytes = %d, want %d (active %d/%d experts)", est.WeightBytes, wantWeightBytes, m*topK, e)
	}
	assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
}

func TestEstimateFunctionRoofline_FP4IndexedMatvecWeightedSum(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	const m, topK, e, n, k = 1, 6, 384, 5120, 1152
	req := &pb.DefineFunctionRequest{
		Name:              "moe_fp4_indexed_matvec_weighted_sum",
		NumInputs:         4,
		BoundInputHandles: []uint64{821, 822},
		Ops: []*pb.FunctionOp{
			{Op: fp4IndexedMatvecWeightedSumWorkerOp, Args: []*pb.OpArg{
				slotArg(0), slotArg(4), slotArg(5), slotArg(1), slotArg(2), slotArg(3),
			}},
		},
		OutputSlots: []uint32{6},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", m, topK, k),
			testSlotMeta("int64", m, topK),
			testSlotMeta("float32", m, topK),
			testSlotMeta("bfloat16", m, n),
			testSlotMeta("int8", e, n, k/2),
			testSlotMeta("float8_e8m0fnu", e, n, k/32),
			testSlotMeta("bfloat16", m, n),
		},
	}
	wantWeightBytes := int64(m * topK * (n*(k/2) + n*(k/32)))
	wantFLOPs := 2.0 * m * topK * n * k
	est := EstimateFunctionRoofline(req, blackwell)
	if est.WeightBytes != wantWeightBytes {
		t.Fatalf("WeightBytes = %d, want %d (active %d/%d experts)", est.WeightBytes, wantWeightBytes, m*topK, e)
	}
	assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
}

func TestEstimateFunctionRoofline_FP8BlockLinearSwiGLU(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	const m, n2, k, bn, bk = 1, 1152, 5120, 32, 32
	req := parseATenGraph(t, `
%x: bf16[1, 5120]
bound %w: fp8[1152, 5120]
bound %s: f32[36, 160]
%gu: bf16[1, 1152] = vxpu.fp8_block_linear.default(%x, %w, %s, none, 32, 32)
%gate: bf16[1, 576], %up: bf16[1, 576] = aten.chunk.default(%gu, 2, -1)
%gf0: f32[1, 576] = aten.to.dtype(%gate, f32)
%uf0: f32[1, 576] = aten.to.dtype(%up, f32)
%uf: f32[1, 576] = aten.clamp.default(%uf0, -10.0, 10.0)
%gf: f32[1, 576] = aten.clamp.default(%gf0, none, 10.0)
%act: f32[1, 576] = aten.silu.default(%gf)
%sw: f32[1, 576] = aten.mul.Tensor(%act, %uf)
%out: bf16[1, 576] = aten.to.dtype(%sw, bf16)
return %out`)
	rewritten, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if len(summary) != 1 || summary[0].GetRule() != fp8BlockLinearSwiGLURuleName {
		t.Fatalf("summary = %v, want [{%s 1}]", summary, fp8BlockLinearSwiGLURuleName)
	}
	wantWeightBytes := int64(n2*k + (n2/bn)*(k/bk)*4)
	wantFLOPs := 2.0 * m * n2 * k
	est := EstimateFunctionRoofline(rewritten, blackwell)
	if est.WeightBytes != wantWeightBytes {
		t.Fatalf("WeightBytes = %d, want %d", est.WeightBytes, wantWeightBytes)
	}
	assertNear(t, "FLOPs", est.FLOPs, wantFLOPs, 1e-12)
	assertNear(t, "FP8FLOPs", est.FP8FLOPs, wantFLOPs, 1e-12)
	assertNear(t, "pre-rewrite FLOPs", EstimateFunctionRoofline(req, blackwell).FLOPs, wantFLOPs, 1e-12)
}

func TestEstimateFunctionRoofline_WhileLoopFixedAndDynamic(t *testing.T) {
	blackwell := mustRooflineHardware(t, "g4-standard-48")
	buildLoop := func(fixedIters uint32) *pb.DefineFunctionRequest {
		body := &pb.FunctionSubgraph{
			NumInputs:   2,
			Ops:         []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
			OutputSlots: []uint32{2},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("bfloat16", 4096, 4096),
				testSlotMeta("bfloat16", 1, 4096),
			},
		}
		cond := &pb.FunctionSubgraph{
			NumInputs:   2,
			Ops:         []*pb.FunctionOp{{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}},
			OutputSlots: []uint32{2},
			SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 4096), testSlotMeta("bfloat16", 4096, 4096), testSlotMeta("bool")},
		}
		return &pb.DefineFunctionRequest{
			Name:              "decode_while_loop",
			NumInputs:         1,
			BoundInputHandles: []uint64{401},
			Ops: []*pb.FunctionOp{
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}},
				{WhileLoop: &pb.WhileLoopOp{Cond: cond, Body: body, CarriedSlots: []uint32{0}, InvariantSlots: []uint32{2}, FixedIterations: fixedIters}},
			},
			OutputSlots: []uint32{3},
			SlotMeta: []*pb.SlotMeta{
				testSlotMeta("bfloat16", 1, 4096),
				testSlotMeta("bfloat16", 4096, 4096),
				testSlotMeta("bfloat16", 4096, 4096),
				testSlotMeta("bfloat16", 1, 4096),
			},
		}
	}

	stepBytes := int64(4096 * 4096 * 2)
	stepFLOPs := 2.0 * 1 * 4096 * 4096
	stepMinMs := float64(stepBytes) / (blackwell.HBMGBps * 1e6)

	dyn := EstimateFunctionRoofline(buildLoop(0), blackwell)
	if !dyn.HasDynamicLoop || len(dyn.WhileLoops) != 1 || dyn.WhileLoops[0].FixedIterations != 0 {
		t.Fatalf("dynamic loop = (HasDynamicLoop=%v, loops=%+v)", dyn.HasDynamicLoop, dyn.WhileLoops)
	}
	if dyn.WeightBytes != stepBytes || dyn.WhileLoops[0].Body.WeightBytes != stepBytes {
		t.Errorf("dynamic WeightBytes = (%d, body=%d), want %d", dyn.WeightBytes, dyn.WhileLoops[0].Body.WeightBytes, stepBytes)
	}
	assertNear(t, "dynamic FLOPs", dyn.FLOPs, stepFLOPs, 1e-12)
	assertNear(t, "dynamic PredictedMinMs", dyn.PredictedMinMs, stepMinMs, 1e-12)

	const iters = 64
	fixed := EstimateFunctionRoofline(buildLoop(iters), blackwell)
	if fixed.HasDynamicLoop || len(fixed.WhileLoops) != 1 || fixed.WhileLoops[0].FixedIterations != iters {
		t.Fatalf("fixed loop = (HasDynamicLoop=%v, loops=%+v)", fixed.HasDynamicLoop, fixed.WhileLoops)
	}
	if fixed.WeightBytes != iters*stepBytes {
		t.Errorf("fixed WeightBytes = %d, want %d", fixed.WeightBytes, iters*stepBytes)
	}
	assertNear(t, "fixed FLOPs", fixed.FLOPs, iters*stepFLOPs, 1e-12)
	assertNear(t, "fixed PredictedMinMs", fixed.PredictedMinMs, iters*stepMinMs, 1e-12)
	assertNear(t, "fixed body PredictedMinMs", fixed.WhileLoops[0].Body.PredictedMinMs, stepMinMs, 1e-12)
	if fixed.Bottleneck != RooflineBottleneckMemory {
		t.Errorf("fixed Bottleneck = %q, want %q", fixed.Bottleneck, RooflineBottleneckMemory)
	}
}

func TestEstimateFunctionRoofline_FoldableViewsMatmulAndGuards(t *testing.T) {
	hw := mustRooflineHardware(t, "g4-standard-48")

	// Chunked QKV view, selected expert slice, and concatenated bound weights must not double-count.
	req := &pb.DefineFunctionRequest{
		NumInputs:         1,
		BoundInputHandles: []uint64{501, 502, 503, 504},
		Ops: []*pb.FunctionOp{
			{Op: "aten.chunk.default", Args: []*pb.OpArg{slotArg(1), intArg(3), intArg(1)}, UnpackOutputs: 3},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(5)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(6)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(7)}},
			{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(2), intArg(0), intArg(0)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(11)}},
			{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(3), slotArg(4)), intArg(1)}},
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(13)}},
		},
		OutputSlots: []uint32{8, 9, 10, 12, 14},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 64),
			testSlotMeta("bfloat16", 64, 192),
			testSlotMeta("bfloat16", 4, 64, 64),
			testSlotMeta("bfloat16", 64, 64),
			testSlotMeta("bfloat16", 64, 64),
			testSlotMeta("bfloat16", 64, 64), testSlotMeta("bfloat16", 64, 64), testSlotMeta("bfloat16", 64, 64),
			testSlotMeta("bfloat16", 1, 64), testSlotMeta("bfloat16", 1, 64), testSlotMeta("bfloat16", 1, 64),
			testSlotMeta("bfloat16", 64, 64), testSlotMeta("bfloat16", 1, 64),
			testSlotMeta("bfloat16", 64, 128), testSlotMeta("bfloat16", 1, 128),
		},
	}
	wantBytes := int64(64*192*2 + 64*64*2 + 2*64*64*2)
	if est := EstimateFunctionRoofline(req, hw); est.WeightBytes != wantBytes {
		t.Errorf("foldable/view WeightBytes = %d, want %d", est.WeightBytes, wantBytes)
	}

	// Hoisted aten.cat passed into WhileLoopOp clears accounted so each iteration counts the concatenated weight.
	hoistedCatLoop := &pb.DefineFunctionRequest{
		NumInputs:         1,
		BoundInputHandles: []uint64{511, 512},
		Ops: []*pb.FunctionOp{
			{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(1), slotArg(2)), intArg(1)}},
			{WhileLoop: &pb.WhileLoopOp{
				Cond: &pb.FunctionSubgraph{
					NumInputs:   2,
					Ops:         []*pb.FunctionOp{{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}},
					OutputSlots: []uint32{2},
					SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 64), testSlotMeta("bfloat16", 64, 128), testSlotMeta("bool")},
				},
				Body: &pb.FunctionSubgraph{
					NumInputs:   2,
					Ops:         []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
					OutputSlots: []uint32{2},
					SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 64), testSlotMeta("bfloat16", 64, 128), testSlotMeta("bfloat16", 1, 128)},
				},
				CarriedSlots: []uint32{0}, InvariantSlots: []uint32{3}, FixedIterations: 4,
			}},
		},
		OutputSlots: []uint32{4},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 64), testSlotMeta("bfloat16", 64, 64), testSlotMeta("bfloat16", 64, 64),
			testSlotMeta("bfloat16", 64, 128), testSlotMeta("bfloat16", 1, 128),
		},
	}
	catStepBytes := int64(64 * 128 * 2)
	if est := EstimateFunctionRoofline(hoistedCatLoop, hw); est.WeightBytes != 5*catStepBytes || est.WhileLoops[0].Body.WeightBytes != catStepBytes {
		t.Errorf("hoisted cat loop WeightBytes = (%d, body=%d), want (%d, %d)",
			est.WeightBytes, est.WhileLoops[0].Body.WeightBytes, 5*catStepBytes, catStepBytes)
	}

	// Untyped index SlotMeta falls back to full embedding weight rather than 1 row.
	untypedIdxReq := &pb.DefineFunctionRequest{
		NumInputs:         1,
		BoundInputHandles: []uint64{601},
		Ops:               []*pb.FunctionOp{{Op: "aten.embedding.default", Args: []*pb.OpArg{slotArg(1), slotArg(0)}}},
		OutputSlots:       []uint32{2},
		SlotMeta:          []*pb.SlotMeta{{}, testSlotMeta("bfloat16", 1024, 64), testSlotMeta("bfloat16", 4, 64)},
	}
	if est := EstimateFunctionRoofline(untypedIdxReq, hw); est.WeightBytes != 1024*64*2 {
		t.Errorf("untyped index WeightBytes = %d, want %d", est.WeightBytes, 1024*64*2)
	}

	// 1D×ND and ND×1D aten.matmul.default FLOPs.
	mvReq := &pb.DefineFunctionRequest{
		NumInputs: 3,
		Ops: []*pb.FunctionOp{
			{Op: "aten.matmul.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.matmul.default", Args: []*pb.OpArg{slotArg(1), slotArg(2)}},
		},
		OutputSlots: []uint32{3, 4},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 2, 4, 16),
			testSlotMeta("bfloat16", 16),
			testSlotMeta("bfloat16", 3, 16, 8),
			testSlotMeta("bfloat16", 2, 4),
			testSlotMeta("bfloat16", 3, 8),
		},
	}
	assertNear(t, "1D/ND matmul FLOPs", EstimateFunctionRoofline(mvReq, hw).FLOPs, 2*2*4*16+2*3*8*16, 1e-12)

	// Huge UnpackOutputs is rejected by slot budget, and huge FixedIterations saturates without wrapping negative.
	badUnpack := &pb.DefineFunctionRequest{
		BoundInputHandles: []uint64{701},
		Ops:               []*pb.FunctionOp{{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(0)}, UnpackOutputs: 1 << 30}},
	}
	if est := EstimateFunctionRoofline(badUnpack, hw); est.WeightBytes != 0 || est.FLOPs != 0 {
		t.Errorf("malformed UnpackOutputs = %+v, want zero", est)
	}
	hugeLoop := &pb.DefineFunctionRequest{
		NumInputs:         1,
		BoundInputHandles: []uint64{702},
		Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
			Cond: &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 65536), testSlotMeta("bfloat16", 65536, 81920), testSlotMeta("bool")},
			},
			Body: &pb.FunctionSubgraph{
				NumInputs:   2,
				Ops:         []*pb.FunctionOp{{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}},
				OutputSlots: []uint32{2},
				SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 65536), testSlotMeta("bfloat16", 65536, 81920), testSlotMeta("bfloat16", 1, 81920)},
			},
			CarriedSlots: []uint32{0}, InvariantSlots: []uint32{1}, FixedIterations: 1_000_000_000,
		}}},
		OutputSlots: []uint32{2},
		SlotMeta:    []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 65536), testSlotMeta("bfloat16", 65536, 81920), testSlotMeta("bfloat16", 1, 81920)},
	}
	sat := EstimateFunctionRoofline(hugeLoop, hw)
	if sat.WeightBytes != math.MaxInt64 || sat.HBMBytes != math.MaxInt64 || sat.Bottleneck != RooflineBottleneckMemory {
		t.Errorf("huge loop saturation = (w=%d, hbm=%d, bottleneck=%q), want MaxInt64 + memory_bound", sat.WeightBytes, sat.HBMBytes, sat.Bottleneck)
	}
}
