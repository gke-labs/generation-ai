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
	"maps"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func prefetchKwargSlots(op *pb.FunctionOp) map[string]uint32 {
	out := make(map[string]uint32)
	for _, kw := range op.GetKwargs() {
		if kw.GetName() == "prefetch_w0" || kw.GetName() == "prefetch_w1" {
			if s, ok := argSlot(kw.GetValue()); ok {
				out[kw.GetName()] = s
			}
		}
	}
	return out
}

func newBoundFnGraph(name string, numDyn uint32, metas ...*pb.SlotMeta) *fnGraphBuilder {
	b := newFnGraph(name, metas...)
	b.req.NumInputs = numDyn
	b.req.BoundInputHandles = make([]uint64, len(metas)-int(numDyn))
	for i := range b.req.BoundInputHandles {
		b.req.BoundInputHandles[i] = uint64(100 + i)
	}
	return b
}

func TestPopulateTPAllReducePrefetch_CUDAAllReduceAndFusedHC(t *testing.T) {
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	bf16Act := testSlotMeta("bfloat16", 1, 1024)
	bf16Big := testSlotMeta("bfloat16", 512, 1024)   // 1 MiB
	bf16Huge := testSlotMeta("bfloat16", 1024, 1024) // 2 MiB

	t.Run("tp_all_reduce_sum_fp8_and_bf16_weights", func(t *testing.T) {
		b := newBoundFnGraph("tp_ar_sum", 1,
			bf16Act, testSlotMeta("float8_e4m3fn", 1024, 1024), testSlotMeta("float32", 8, 8), bf16Big, bf16Big,
		)
		ar := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, bf16Act)
		y0 := b.addOp(&pb.FunctionOp{Op: fp8BlockLinearWorkerOp, Args: []*pb.OpArg{slotArg(ar), slotArg(1), slotArg(2), none, intArg(128), intArg(128)}}, bf16Act)
		y1 := b.addOp(&pb.FunctionOp{Op: bf16MatvecWorkerOp, Args: []*pb.OpArg{slotArg(y0), slotArg(3), none}}, testSlotMeta("bfloat16", 1, 512))
		y2 := b.addOp(&pb.FunctionOp{Op: bf16MatvecWorkerOp, Args: []*pb.OpArg{slotArg(y0), slotArg(4), none}}, testSlotMeta("bfloat16", 1, 512))
		b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(y1), slotArg(y2)}}, testSlotMeta("bfloat16", 1, 512))}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if ruleCount(summary, tpAllReducePrefetchRuleName) != 1 || !maps.Equal(prefetchKwargSlots(got.GetOps()[0]), map[string]uint32{"prefetch_w0": 1, "prefetch_w1": 3}) {
			t.Fatalf("summary=%v kwargs=%v, want prefetch_w0=1 prefetch_w1=3", summary, prefetchKwargSlots(got.GetOps()[0]))
		}
	})

	t.Run("tp_all_reduce_hc_post_pre_rmsnorm_swiglu_and_linear", func(t *testing.T) {
		act3d := testSlotMeta("bfloat16", 1, 1, 1024)
		b := newBoundFnGraph("tp_ar_hc", 5,
			act3d, testSlotMeta("bfloat16", 1, 1, 4, 1024), testSlotMeta("float32", 1, 1, 4),
			testSlotMeta("float32", 1, 1, 4, 4), testSlotMeta("float32", 1, 1, 4),
			testSlotMeta("bfloat16", 1024), testSlotMeta("float8_e4m3fn", 2048, 1024), testSlotMeta("float32", 16, 8), bf16Huge,
		)
		ar := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, act3d)
		hc := b.addOp(&pb.FunctionOp{
			Op: hcPostPreRMSNormWorkerOp, UnpackOutputs: 2,
			Args: []*pb.OpArg{slotArg(ar), slotArg(1), slotArg(2), slotArg(3), slotArg(4), slotArg(5), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}},
		}, testSlotMeta("bfloat16", 1, 1, 4, 1024), act3d)
		sw := b.addOp(&pb.FunctionOp{
			Op:   fp8BlockLinearSwiGLUWorkerOp,
			Args: []*pb.OpArg{slotArg(hc + 1), slotArg(6), slotArg(7), none, intArg(128), intArg(128), {Kind: &pb.OpArg_FloatVal{FloatVal: 0}}},
		}, act3d)
		lin := b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(sw), slotArg(8)}}, act3d)
		b.req.OutputSlots = []uint32{hc, lin}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if ruleCount(summary, tpAllReduceHCPostPreRMSNormRuleName) != 1 || ruleCount(summary, tpAllReducePrefetchRuleName) != 1 ||
			got.GetOps()[0].GetOp() != tpAllReduceHCPostPreRMSNormWorkerOp ||
			!maps.Equal(prefetchKwargSlots(got.GetOps()[0]), map[string]uint32{"prefetch_w0": 6, "prefetch_w1": 8}) {
			t.Fatalf("op0=%q summary=%v kwargs=%v", got.GetOps()[0].GetOp(), summary, prefetchKwargSlots(got.GetOps()[0]))
		}
	})

	t.Run("transpose_alias_and_dedup", func(t *testing.T) {
		b := newBoundFnGraph("tp_ar_transpose", 1, bf16Act, bf16Huge)
		ar := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, bf16Act)
		wt := b.addOp(&pb.FunctionOp{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(1)}}, bf16Huge)
		y0 := b.addOp(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(ar), slotArg(wt)}}, bf16Act)
		b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(y0), slotArg(wt)}}, bf16Act)}

		got, count := populateTPAllReducePrefetch(b.req)
		if count != 1 || !maps.Equal(prefetchKwargSlots(got.GetOps()[0]), map[string]uint32{"prefetch_w0": 1}) {
			t.Fatalf("count=%d kwargs=%v, want only prefetch_w0=1", count, prefetchKwargSlots(got.GetOps()[0]))
		}
	})
}

func TestPopulateTPAllReducePrefetch_SkipsNonQualifying(t *testing.T) {
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	bf16Act, bf16Huge := testSlotMeta("bfloat16", 1, 1024), testSlotMeta("bfloat16", 1024, 1024)

	t.Run("cpu_target_and_malformed_tiers", func(t *testing.T) {
		b := newBoundFnGraph("tp_ar_skip", 1, bf16Act, bf16Huge)
		ar := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, bf16Act)
		b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(ar), slotArg(1)}}, bf16Act)}

		gotCPU, summary := rewriteDefineFunctionForDevice(b.req, "cpu")
		if ruleCount(summary, tpAllReducePrefetchRuleName) != 0 || len(prefetchKwargSlots(gotCPU.GetOps()[0])) != 0 {
			t.Fatalf("expected CPU target to skip prefetch, summary=%v", summary)
		}

		badTiers := proto.CloneOf(b.req)
		badTiers.BoundInputTiers = []pb.BoundWeightTier{
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
		}
		if got, count := populateTPAllReducePrefetch(badTiers); count != 0 || got != badTiers {
			t.Fatalf("expected mismatched BoundInputTiers to fail closed, count=%d", count)
		}
	})

	t.Run("skips_dynamic_small_host_indexed_grouped_and_past_collective", func(t *testing.T) {
		// Dynamic: 0=x, 1=dynW (2 MiB), 2=idx; Bound: 3=smallW (<1 MiB), 4=hostW (HOST_RAM),
		// 5=moeW (2 MiB), 6=moeS (<1 MiB), 7=afterARW (2 MiB, past next collective).
		b := newBoundFnGraph("tp_ar_filters", 3,
			bf16Act, bf16Huge, testSlotMeta("int64", 1, 2),
			testSlotMeta("bfloat16", 256, 1024), bf16Huge,
			testSlotMeta("uint8", 4, 1024, 512), testSlotMeta("bfloat16", 4, 1024, 4), bf16Huge,
		)
		b.req.BoundInputTiers = []pb.BoundWeightTier{
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
			pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
		}
		ar0 := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, bf16Act)
		y := b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(ar0), slotArg(1)}}, bf16Act)
		_ = b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(y), slotArg(3)}}, testSlotMeta("bfloat16", 1, 256))
		yHost := b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(y), slotArg(4)}}, bf16Act)
		for _, moeOp := range []string{
			"aten._grouped_mm.default",
			fp4IndexedMatvecWorkerOp, fp4IndexedMatvecSwiGLUWorkerOp, fp4IndexedMatvecWeightedSumWorkerOp,
			bf16IndexedMatvecWorkerOp, fp8BlockIndexedMatvecWorkerOp,
			fp4GroupedMMWorkerOp, fp8BlockGroupedMMWorkerOp,
		} {
			_ = b.addOp(&pb.FunctionOp{Op: moeOp, Args: []*pb.OpArg{slotArg(yHost), slotArg(5), slotArg(6), slotArg(2)}}, testSlotMeta("bfloat16", 1, 2, 1024))
		}
		ar1Idx := len(b.req.Ops)
		ar1 := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(yHost)}}, bf16Act)
		b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{Op: bf16MatvecWorkerOp, Args: []*pb.OpArg{slotArg(ar1), slotArg(7), none}}, bf16Act)}

		got, count := populateTPAllReducePrefetch(b.req)
		if count != 1 || len(prefetchKwargSlots(got.GetOps()[0])) != 0 ||
			!maps.Equal(prefetchKwargSlots(got.GetOps()[ar1Idx]), map[string]uint32{"prefetch_w0": 7}) {
			t.Fatalf("count=%d ar0=%v ar1=%v", count, prefetchKwargSlots(got.GetOps()[0]), prefetchKwargSlots(got.GetOps()[ar1Idx]))
		}
	})

	t.Run("skips_past_op_window", func(t *testing.T) {
		b := newBoundFnGraph("tp_ar_window", 1, bf16Act, bf16Huge)
		cur := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, bf16Act)
		for range tpAllReducePrefetchWindow {
			cur = b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(cur)}}, bf16Act)
		}
		b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{slotArg(cur), slotArg(1)}}, bf16Act)}
		if got, count := populateTPAllReducePrefetch(b.req); count != 0 || got != b.req {
			t.Fatalf("expected op past window to be skipped, count=%d", count)
		}
	})
}

func TestPopulateTPAllReducePrefetch_SpeculativeWhileLoop(t *testing.T) {
	req := tpFP8MoEHCWhileLoopReq(false)
	const bigRows = 16384 // 16384 * 64 * 2 bytes = 2 MiB
	req.NumInputs = 7
	req.BoundInputHandles = make([]uint64, 16)
	for i := range req.BoundInputHandles {
		req.BoundInputHandles[i] = uint64(700 + i)
	}
	body := req.GetOps()[1].GetWhileLoop().GetBody()
	req.SlotMeta[21].Shape, body.SlotMeta[19].Shape = []int64{bigRows, 64}, []int64{bigRows, 64}
	start := body.GetNumInputs()
	for _, op := range body.GetOps() {
		switch op.GetOp() {
		case bf16MatvecWorkerOp:
			if op.GetArgs()[1].GetValueSlot() == 19 {
				body.SlotMeta[start].Shape = []int64{1, 1, bigRows}
			}
		case TPAllGatherOp:
			body.SlotMeta[start].Shape = []int64{1, 1, bigRows * 4}
		case "aten.select.int":
			if slices.Equal(body.SlotMeta[start].GetShape(), []int64{1, 64}) {
				body.SlotMeta[start].Shape = []int64{1, bigRows * 4}
			}
		}
		start += max(op.GetUnpackOutputs(), 1)
	}

	out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	plan := firstSpeculativePlan(out.GetOps())
	if ruleCount(summary, tpAllReducePrefetchRuleName) != 1 || plan == nil {
		t.Fatalf("expected prefetch + speculative plan, summary=%v plan=%v", summary, plan != nil)
	}
	findAR := func(ops []*pb.FunctionOp) *pb.FunctionOp {
		for _, op := range ops {
			if op.GetOp() == TPAllReduceSumOp {
				return op
			}
		}
		return nil
	}
	if pw := prefetchKwargSlots(findAR(out.GetOps()[1].GetWhileLoop().GetBody().GetOps())); !maps.Equal(pw, map[string]uint32{"prefetch_w0": 19}) {
		t.Fatalf("body TPAllReduceSumOp prefetch kwargs = %v, want prefetch_w0=19", pw)
	}
	vb := plan.GetVerifyBody()
	vPW := prefetchKwargSlots(findAR(vb.GetOps()))
	if len(vPW) != 1 || !slices.Equal(vb.GetSlotMeta()[vPW["prefetch_w0"]].GetShape(), []int64{bigRows, 64}) {
		t.Fatalf("verify TPAllReduceSumOp prefetch kwargs = %v", vPW)
	}

	// Verify widenOpForVerify preserves invariant prefetch_w0/prefetch_w1 on fused HC all-reduce
	// and rejects dynamic prefetch slots.
	symShapes := map[uint32]symShape{
		0: {{symConst, 1}, {symM, 1}, {symConst, 64}},
		1: {{symConst, 1}, {symM, 1}, {symConst, 4}, {symConst, 64}},
		2: {{symConst, 1}, {symM, 1}, {symConst, 4}},
		3: {{symConst, 1}, {symM, 1}, {symConst, 4}, {symConst, 4}},
		4: {{symConst, 1}, {symM, 1}, {symConst, 4}},
		5: {{symConst, 64}},
		6: {{symConst, 1024}, {symConst, 1024}},
		7: {{symConst, 512}, {symConst, 1024}},
	}
	slotMap := map[uint32]uint32{0: 10, 1: 11, 2: 12, 3: 13, 4: 14, 5: 15, 6: 16, 7: 17}
	hcOp := &pb.FunctionOp{
		Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2,
		Args:   []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), slotArg(3), slotArg(4), slotArg(5), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}},
		Kwargs: []*pb.NamedOpArg{{Name: "prefetch_w0", Value: slotArg(6)}, {Name: "prefetch_w1", Value: slotArg(7)}},
	}
	remappedHC, outSyms, ok := widenOpForVerify(
		hcOp, slotMap, symShapes, nil,
		[]*pb.SlotMeta{testSlotMeta("bfloat16", 1, 1, 4, 64), testSlotMeta("bfloat16", 1, 1, 64)}, 1, 5,
	)
	if !ok || len(outSyms) != 2 || !maps.Equal(prefetchKwargSlots(remappedHC), map[string]uint32{"prefetch_w0": 16, "prefetch_w1": 17}) {
		t.Fatalf("widenOpForVerify(fused HC) ok=%v kwargs=%v", ok, prefetchKwargSlots(remappedHC))
	}
	dynAR := &pb.FunctionOp{
		Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)},
		Kwargs: []*pb.NamedOpArg{{Name: "prefetch_w0", Value: slotArg(0)}},
	}
	if _, _, ok := widenOpForVerify(dynAR, slotMap, symShapes, nil, []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 1, 64)}, 1, 5); ok {
		t.Fatalf("expected widenOpForVerify to reject dynamic prefetch_w0 slot")
	}
}
