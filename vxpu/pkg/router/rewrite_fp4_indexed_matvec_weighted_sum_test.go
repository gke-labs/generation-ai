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
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func TestRewriteFP4IndexedMatvecWeightedSum(t *testing.T) {
	t.Run("deepseek_v41_live_fx_weight_before_down_with_residual", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 64]
%w_gu: i8[8, 64, 32]
%s_gu: e8m0[8, 64, 2]
%w_dn: i8[8, 64, 16]
%s_dn: e8m0[8, 64, 1]
%idx: i64[1, 6]
%ew: f32[1, 6]
%w_shared: bf16[64, 64]
%sw: bf16[1, 6, 32] = vxpu.fp4_indexed_matvec_swiglu.default(%x, %w_gu, %s_gu, %idx, 10.0)
%sw2: bf16[6, 32] = aten.reshape.default(%sw, [6, 32])
%sw_f32: f32[6, 32] = aten._to_copy.default(%sw2, dtype=f32)
%ew_flat: f32[6, 1] = aten.reshape.default(%ew, [6, 1])
%mw: f32[6, 32] = aten.mul.Tensor(%sw_f32, %ew_flat)
%mid: bf16[6, 32] = aten._to_copy.default(%mw, dtype=bf16)
%mid3: bf16[1, 6, 32] = aten.view.default(%mid, [1, 6, 32])
%dn: bf16[1, 6, 64] = vxpu.fp4_indexed_matvec.default(%mid3, %w_dn, %s_dn, %idx)
%routed: bf16[1, 64] = aten.sum.dim_IntList(%dn, [1], false)
%shared: bf16[1, 64] = aten.mm.default(%x, %w_shared)
%out: bf16[1, 64] = aten.add.Tensor(%routed, %shared)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		wantOps := []string{fp4IndexedMatvecSwiGLUWorkerOp, "aten.mm.default", fp4IndexedMatvecWeightedSumWorkerOp}
		if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 || !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("summary=%v ops=%v, want %v", summary, opNamesOf(got), wantOps)
		}
		wsOp := got.GetOps()[2]
		if args := wsOp.GetArgs(); len(args) != 6 || args[4].GetValueSlot() != 6 || args[5].GetValueSlot() != 9 {
			t.Fatalf("weighted_sum args = %v, want expert_weights=slot(6) residual=slot(9)", args)
		}
		if meta := got.GetSlotMeta()[got.GetOutputSlots()[0]]; !slices.Equal(meta.GetShape(), []int64{1, 64}) || meta.GetDtype() != "bfloat16" {
			t.Fatalf("output meta = %v, want bf16[1, 64]", meta)
		}
	})

	t.Run("post_mul_with_residual_and_fp32_casts", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 6, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 6]
%ew: f32[2, 6]
%shared: bf16[2, 64]
%dn: bf16[2, 6, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%dn_f32: f32[2, 6, 64] = aten._to_copy.default(%dn, dtype=f32)
%ew_u: f32[2, 6, 1] = aten.unsqueeze.default(%ew, -1)
%ew_exp: f32[2, 6, 64] = aten.expand.default(%ew_u, [2, 6, 64])
%weighted: f32[2, 6, 64] = aten.mul.Tensor(%ew_exp, %dn_f32)
%routed_f32: f32[2, 64] = aten.sum.dim_IntList(%weighted, [-2], false)
%shared_f32: f32[2, 64] = aten._to_copy.default(%shared, dtype=f32)
%out_f32: f32[2, 64] = aten.add.Tensor(%shared_f32, %routed_f32)
%out: bf16[2, 64] = aten._to_copy.default(%out_f32, dtype=bf16)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 ||
			!slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecWeightedSumWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		if args := got.GetOps()[0].GetArgs(); len(args) != 6 || args[4].GetValueSlot() != 4 || args[5].GetValueSlot() != 5 {
			t.Fatalf("weighted_sum args = %v, want expert_weights=slot(4) residual=slot(5)", args)
		}
	})

	t.Run("without_residual_2d_mul_and_keepdim_squeeze", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 3, 32]
%w: u8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i32[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%dn2: bf16[6, 64] = aten.reshape.default(%dn, [6, 64])
%ew2: f32[6, 1] = aten.reshape.default(%ew, [6, 1])
%ew_bf: bf16[6, 1] = aten._to_copy.default(%ew2, dtype=bf16)
%weighted2: bf16[6, 64] = aten.mul.Tensor(%dn2, %ew_bf)
%weighted3: bf16[2, 3, 64] = aten.view.default(%weighted2, [2, 3, 64])
%sum3: bf16[2, 1, 64] = aten.sum.dim_IntList(%weighted3, [1], true)
%out: bf16[2, 64] = aten.squeeze.dim(%sum3, 1)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 ||
			!slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecWeightedSumWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		if args := got.GetOps()[0].GetArgs(); len(args) != 6 || args[4].GetValueSlot() != 4 || !isNoneArg(args[5]) {
			t.Fatalf("weighted_sum args = %v, want expert_weights=slot(4) residual=None", args)
		}
	})

	t.Run("composes_after_fp4_indexed_matvec_and_replays_recipe", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%shared: bf16[2, 64]
%xf: bf16[6, 32] = aten.reshape.default(%x, [6, 32])
%idx1d: i64[6] = aten.reshape.default(%idx, [-1])`+
			fp4UnpackDSL("d_", "%w", "%s", "%idx1d", 6, 64, 32)+`
%xu: bf16[6, 32, 1] = aten.unsqueeze.default(%xf, -1)
%bm: bf16[6, 64, 1] = aten.bmm.default(%d_wd, %xu)
%dn2: bf16[6, 64] = aten.squeeze.dim(%bm, -1)
%ew2: f32[6, 1] = aten.reshape.default(%ew, [-1, 1])
%ew_bf: bf16[6, 1] = aten.to.dtype(%ew2, bf16)
%mw: bf16[6, 64] = aten.mul.Tensor(%dn2, %ew_bf)
%mw3: bf16[2, 3, 64] = aten.view.default(%mw, [2, 3, 64])
%routed: bf16[2, 64] = aten.sum.dim_IntList(%mw3, [1], false)
%out: bf16[2, 64] = aten.add.Tensor(%routed, %shared)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 2 || summary[0].GetRule() != fp4IndexedMatvecRuleName ||
			summary[1].GetRule() != fp4IndexedMatvecWeightedSumRuleName ||
			!slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecWeightedSumWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		recipe := RecordOptimizationRecipe(req, "cuda:0", summary)
		replayed, replaySummary, err := ApplyOptimizationRecipe(req, "cuda:0", recipe)
		if err != nil || !proto.Equal(got, replayed) || len(replaySummary) != 2 {
			t.Fatalf("ApplyOptimizationRecipe err=%v equal=%v summary=%v", err, proto.Equal(got, replayed), replaySummary)
		}
		for _, dev := range []string{"", "cpu", "tpu"} {
			if gotDev, sumDev := rewriteDefineFunctionForDevice(req, dev); len(sumDev) != 0 || gotDev != req {
				t.Fatalf("device %q unexpectedly rewrote: summary=%v", dev, sumDev)
			}
		}
	})
}

func TestRewriteFP4IndexedMatvecWeightedSum_HostOffloadAndRecipeReplay(t *testing.T) {
	const giB = int64(1 << 30)
	req := parseATenGraph(t, `
%x_cold: bf16[1, 2, 4096]
%x_hot: bf16[1, 4, 4096]
%idx_cold: i64[1, 2]
%idx_hot: i64[1, 4]
%ew_cold: f32[1, 2]
%ew_hot: f32[1, 4]
bound %core: bf16[81920, 32768]
bound %w_cold: u8[256, 8192, 2048]
bound %s_cold: e8m0[256, 8192, 128]
bound %w_hot: u8[16, 8192, 2048]
bound %s_hot: e8m0[16, 8192, 128]
%c_mv: bf16[1, 2, 8192] = vxpu.fp4_indexed_matvec.default(%x_cold, %w_cold, %s_cold, %idx_cold)
%c_ewu: f32[1, 2, 1] = aten.unsqueeze.default(%ew_cold, -1)
%c_ewb: bf16[1, 2, 1] = aten._to_copy.default(%c_ewu, dtype=bf16)
%c_mul: bf16[1, 2, 8192] = aten.mul.Tensor(%c_mv, %c_ewb)
%c_out: bf16[1, 8192] = aten.sum.dim_IntList(%c_mul, [1], false)
%h_mv: bf16[1, 4, 8192] = vxpu.fp4_indexed_matvec.default(%x_hot, %w_hot, %s_hot, %idx_hot)
%h_ewu: f32[1, 4, 1] = aten.unsqueeze.default(%ew_hot, -1)
%h_ewb: bf16[1, 4, 1] = aten._to_copy.default(%h_ewu, dtype=bf16)
%h_mul: bf16[1, 4, 8192] = aten.mul.Tensor(%h_mv, %h_ewb)
%h_out: bf16[1, 8192] = aten.sum.dim_IntList(%h_mul, [1], false)
return %c_out, %h_out`)
	req.BoundInputHandles = []uint64{711, 712, 713, 714, 715}
	wantTiers := []pb.BoundWeightTier{
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
	}

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0", 10*giB, 16*giB)
	if !slices.Equal(got.GetBoundInputTiers(), wantTiers) ||
		!hasOp(got, hostFP4IndexedMatvecWorkerOp) ||
		!hasOp(got, fp4IndexedMatvecWeightedSumWorkerOp) ||
		ruleCount(summary, hostMoERuleName) != 1 ||
		ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 {
		t.Fatalf("tiers=%v summary=%v ops=%v", got.GetBoundInputTiers(), summary, opNamesOf(got))
	}

	srv, worker, client, _ := newTestPlanFeedbackRouter(t)
	worker.deviceProps = &pb.DeviceProperties{Name: "NVIDIA L4", TotalMemoryBytes: uint64(10 * giB)}
	sess, err := client.CreateSession(t.Context(), &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	store := NewOptimizationRecipeStore()
	if err := store.Put(RecordOptimizationRecipe(req, "cuda:0", summary)); err != nil {
		t.Fatalf("store.Put: %v", err)
	}
	srv.UseOptimizationRecipeStore(store)
	rpcReq := proto.CloneOf(req)
	rpcReq.SessionId = sess.GetSessionId()
	if _, err := client.DefineFunction(t.Context(), rpcReq); err != nil {
		t.Fatalf("DefineFunction(recipe): %v", err)
	}
	gotRPC := worker.definedReqs[0]
	if !hasOp(gotRPC, hostFP4IndexedMatvecWorkerOp) || !hasOp(gotRPC, fp4IndexedMatvecWeightedSumWorkerOp) ||
		!slices.Equal(gotRPC.GetBoundInputTiers(), wantTiers) {
		t.Fatalf("recipe offload+weighted_sum: ops=%v tiers=%v", opNamesOf(gotRPC), gotRPC.GetBoundInputTiers())
	}
}

func TestRewriteFP4IndexedMatvecWeightedSum_Rejects(t *testing.T) {
	t.Run("barrier_between_residual_and_matvec_skips_residual_fusion", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 6, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[1, 6]
%ew: f32[1, 6]
%res_in: bf16[1, 64]
%res_w: bf16[64, 64]
%bar_dst: bf16[1, 64]
%shared: bf16[1, 64] = aten.mm.default(%res_in, %res_w)
%bar: bf16[1, 64] = aten.copy_.default(%bar_dst, %shared)
%dn: bf16[1, 6, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[1, 6, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[1, 6, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[1, 6, 64] = aten.mul.Tensor(%dn, %ew_b)
%routed: bf16[1, 64] = aten.sum.dim_IntList(%mul, [1], false)
%out: bf16[1, 64] = aten.add.Tensor(%routed, %shared)
return %out, %bar`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 || !hasOp(got, "aten.add.Tensor") {
			t.Fatalf("expected weighted_sum without residual fusion across barrier; summary=%v ops=%v", summary, opNamesOf(got))
		}
		for _, op := range got.GetOps() {
			if op.GetOp() == fp4IndexedMatvecWeightedSumWorkerOp && !isNoneArg(op.GetArgs()[5]) {
				t.Fatalf("expected residual arg to be None across barrier, got %v", op.GetArgs()[5])
			}
		}
	})

	t.Run("barrier_between_sum_and_residual_add_skips_residual_fusion", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 6, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[1, 6]
%ew: f32[1, 6]
%shared: bf16[1, 64]
%dn: bf16[1, 6, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[1, 6, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[1, 6, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[1, 6, 64] = aten.mul.Tensor(%dn, %ew_b)
%routed: bf16[1, 64] = aten.sum.dim_IntList(%mul, [1], false)
%ar: bf16[1, 64] = vxpu.tp_all_reduce_sum.default(%routed)
%out: bf16[1, 64] = aten.add.Tensor(%ar, %shared)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 1 || !hasOp(got, "aten.add.Tensor") {
			t.Fatalf("expected weighted_sum before tp_all_reduce_sum; summary=%v ops=%v", summary, opNamesOf(got))
		}
		for _, op := range got.GetOps() {
			if op.GetOp() == fp4IndexedMatvecWeightedSumWorkerOp && !isNoneArg(op.GetArgs()[5]) {
				t.Fatalf("expected residual arg to be None before tp_all_reduce_sum, got %v", op.GetArgs()[5])
			}
		}
	})

	cases := []struct {
		name string
		dsl  string
	}{
		{
			name: "extra_consumer_on_matvec",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[2, 3, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[2, 3, 64] = aten.mul.Tensor(%dn, %ew_b)
%out: bf16[2, 64] = aten.sum.dim_IntList(%mul, [1], false)
return %out, %dn`,
		},
		{
			name: "extra_consumer_on_mul",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[2, 3, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[2, 3, 64] = aten.mul.Tensor(%dn, %ew_b)
%out: bf16[2, 64] = aten.sum.dim_IntList(%mul, [1], false)
return %out, %mul`,
		},
		{
			name: "wrong_reduction_dim_last",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[2, 3, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[2, 3, 64] = aten.mul.Tensor(%dn, %ew_b)
%out: bf16[2, 3] = aten.sum.dim_IntList(%mul, [-1], false)
return %out`,
		},
		{
			name: "wrong_reduction_dim_batch",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[2, 3, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[2, 3, 64] = aten.mul.Tensor(%dn, %ew_b)
%out: bf16[3, 64] = aten.sum.dim_IntList(%mul, [0], false)
return %out`,
		},
		{
			name: "unweighted_sum_without_expert_weights",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%out: bf16[2, 64] = aten.sum.dim_IntList(%dn, [1], false)
return %out`,
		},
		{
			name: "shared_2d_x_not_supported_by_weighted_sum",
			dsl: `
%x: bf16[2, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%ew_b: bf16[2, 3, 1] = aten._to_copy.default(%ew_u, dtype=bf16)
%mul: bf16[2, 3, 64] = aten.mul.Tensor(%dn, %ew_b)
%out: bf16[2, 64] = aten.sum.dim_IntList(%mul, [1], false)
return %out`,
		},
		{
			name: "fp32_sum_without_downcast",
			dsl: `
%x: bf16[2, 3, 32]
%w: i8[8, 64, 16]
%s: e8m0[8, 64, 1]
%idx: i64[2, 3]
%ew: f32[2, 3]
%dn: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%dn_f32: f32[2, 3, 64] = aten._to_copy.default(%dn, dtype=f32)
%ew_u: f32[2, 3, 1] = aten.unsqueeze.default(%ew, -1)
%mul: f32[2, 3, 64] = aten.mul.Tensor(%dn_f32, %ew_u)
%out: f32[2, 64] = aten.sum.dim_IntList(%mul, [1], false)
return %out`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if ruleCount(summary, fp4IndexedMatvecWeightedSumRuleName) != 0 || got != req {
				t.Fatalf("unexpected rewrite for %s: summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}

func TestWidenOpForVerify_FP4IndexedMatvecWeightedSum(t *testing.T) {
	t.Run("with_residual", func(t *testing.T) {
		op := &pb.FunctionOp{
			Op: fp4IndexedMatvecWeightedSumWorkerOp,
			Args: []*pb.OpArg{
				slotArg(0), slotArg(1), slotArg(2), slotArg(3), slotArg(4), slotArg(5),
			},
		}
		slotMap := map[uint32]uint32{0: 10, 1: 11, 2: 12, 3: 13, 4: 14, 5: 15}
		symShapes := map[uint32]symShape{
			0: {{symM, 1}, {symConst, 6}, {symConst, 1152}},
			1: {{symConst, 384}, {symConst, 5120}, {symConst, 576}},
			2: {{symConst, 384}, {symConst, 5120}, {symConst, 36}},
			3: {{symM, 1}, {symConst, 6}},
			4: {{symM, 1}, {symConst, 6}},
			5: {{symM, 1}, {symConst, 5120}},
		}
		remapped, outSyms, ok := widenOpForVerify(
			op, slotMap, symShapes,
			nil, []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 5120)}, 1, 4,
		)
		if !ok || len(outSyms) != 1 || !slices.Equal(outSyms[0], symShape{{symM, 1}, {symConst, 5120}}) {
			t.Fatalf("widenOpForVerify = (%v, %v, %v), want [M, 5120]", remapped, outSyms, ok)
		}
		if a := remapped.GetArgs(); a[0].GetValueSlot() != 10 || a[4].GetValueSlot() != 14 || a[5].GetValueSlot() != 15 {
			t.Fatalf("remapped args = %v", a)
		}
	})

	t.Run("without_residual", func(t *testing.T) {
		op := &pb.FunctionOp{
			Op: fp4IndexedMatvecWeightedSumWorkerOp,
			Args: []*pb.OpArg{
				slotArg(0), slotArg(1), slotArg(2), slotArg(3), slotArg(4),
				{Kind: &pb.OpArg_NoneVal{NoneVal: true}},
			},
		}
		slotMap := map[uint32]uint32{0: 10, 1: 11, 2: 12, 3: 13, 4: 14}
		symShapes := map[uint32]symShape{
			0: {{symBM, 1}, {symConst, 6}, {symConst, 1152}},
			1: {{symConst, 384}, {symConst, 5120}, {symConst, 576}},
			2: {{symConst, 384}, {symConst, 5120}, {symConst, 36}},
			3: {{symBM, 1}, {symConst, 6}},
			4: {{symBM, 1}, {symConst, 6}},
		}
		_, outSyms, ok := widenOpForVerify(
			op, slotMap, symShapes,
			nil, []*pb.SlotMeta{testSlotMeta("bfloat16", 2, 5120)}, 2, 4,
		)
		if !ok || len(outSyms) != 1 || !slices.Equal(outSyms[0], symShape{{symBM, 1}, {symConst, 5120}}) {
			t.Fatalf("widenOpForVerify = (%v, %v), want [B*M, 5120]", outSyms, ok)
		}
	})

	t.Run("rejects_mismatched_residual", func(t *testing.T) {
		op := &pb.FunctionOp{
			Op: fp4IndexedMatvecWeightedSumWorkerOp,
			Args: []*pb.OpArg{
				slotArg(0), slotArg(1), slotArg(2), slotArg(3), slotArg(4), slotArg(5),
			},
		}
		slotMap := map[uint32]uint32{0: 10, 1: 11, 2: 12, 3: 13, 4: 14, 5: 15}
		symShapes := map[uint32]symShape{
			0: {{symM, 1}, {symConst, 6}, {symConst, 1152}},
			1: {{symConst, 384}, {symConst, 5120}, {symConst, 576}},
			2: {{symConst, 384}, {symConst, 5120}, {symConst, 36}},
			3: {{symM, 1}, {symConst, 6}},
			4: {{symM, 1}, {symConst, 6}},
			5: {{symM, 1}, {symConst, 2560}},
		}
		if _, _, ok := widenOpForVerify(op, slotMap, symShapes, nil, []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 5120)}, 1, 4); ok {
			t.Fatalf("expected reject for mismatched residual shape")
		}
	})
}
