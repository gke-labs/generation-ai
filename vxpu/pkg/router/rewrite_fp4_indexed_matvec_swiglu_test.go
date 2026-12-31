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
	"fmt"
	"slices"
	"testing"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/protobuf/proto"
)

const fp4SwiGLUBaseHeader = `
%x: bf16[2, 64]
%w: i8[8, 64, 32]
%s: e8m0[8, 64, 2]
%idx: i64[2, 3]
%gu_mv: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%gu: bf16[6, 64] = aten.reshape.default(%gu_mv, [6, 64])`

func fp4ClampedSwiGLUDSL(gateClamp, upClamp, tail string) string {
	gLine := "%gf: f32[6, 32] = aten.to.dtype(%gate, f32)"
	if gateClamp != "" {
		gLine = "%gf0: f32[6, 32] = aten.to.dtype(%gate, f32)\n%gf: f32[6, 32] = " + gateClamp
	}
	uLine := "%uf: f32[6, 32] = aten.to.dtype(%up, f32)"
	if upClamp != "" {
		uLine = "%uf0: f32[6, 32] = aten.to.dtype(%up, f32)\n%uf: f32[6, 32] = " + upClamp
	}
	if tail == "" {
		tail = "%out: bf16[6, 32] = aten.to.dtype(%sw, bf16)\nreturn %out"
	}
	return fmt.Sprintf(`%s
%%gate: bf16[6, 32], %%up: bf16[6, 32] = aten.chunk.default(%%gu, 2, -1)
%s
%s
%%act: f32[6, 32] = aten.silu.default(%%gf)
%%sw: f32[6, 32] = aten.mul.Tensor(%%act, %%uf)
%s`, fp4SwiGLUBaseHeader, gLine, uLine, tail)
}

func TestRewriteFP4IndexedMatvecSwiGLU_ClampedAndUnclamped(t *testing.T) {
	t.Run("deepseek_v41_live_fx_clamped", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 64]
%w_gu: i8[8, 256, 32]
%s_gu: e8m0[8, 256, 2]
%idx: i64[1, 6]
%w_tok: f32[6, 1]
%w_dn: i8[8, 64, 64]
%s_dn: e8m0[8, 64, 4]
%gu_mv: bf16[1, 6, 256] = vxpu.fp4_indexed_matvec.default(%x, %w_gu, %s_gu, %idx)
%gu: bf16[6, 256] = aten.reshape.default(%gu_mv, [6, 256])
%gate: bf16[6, 128], %up: bf16[6, 128] = aten.chunk.default(%gu, 2, -1)
%gf0: f32[6, 128] = aten._to_copy.default(%gate, dtype=f32)
%gf: f32[6, 128] = aten.clamp.default(%gf0, max=10.0)
%uf0: f32[6, 128] = aten._to_copy.default(%up, dtype=f32)
%uf: f32[6, 128] = aten.clamp.default(%uf0, -10.0, 10.0)
%act: f32[6, 128] = aten.silu.default(%gf)
%sw: f32[6, 128] = aten.mul.Tensor(%act, %uf)
%sw_bf: bf16[6, 128] = aten._to_copy.default(%sw, dtype=bf16)
%sw_f32: f32[6, 128] = aten._to_copy.default(%sw_bf, dtype=f32)
%mw: f32[6, 128] = aten.mul.Tensor(%sw_f32, %w_tok)
%mid: bf16[6, 128] = aten._to_copy.default(%mw, dtype=bf16)
%mid3: bf16[1, 6, 128] = aten.reshape.default(%mid, [1, 6, 128])
%dn: bf16[1, 6, 64] = vxpu.fp4_indexed_matvec.default(%mid3, %w_dn, %s_dn, %idx)
return %dn`)
		orig := proto.CloneOf(req)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatalf("rewrite mutated caller request")
		}
		if len(summary) != 1 || summary[0].GetRule() != fp4IndexedMatvecSwiGLURuleName || summary[0].GetAppliedCount() != 1 {
			t.Fatalf("summary = %v, want [{%s 1}]", summary, fp4IndexedMatvecSwiGLURuleName)
		}
		wantOps := []string{
			fp4IndexedMatvecSwiGLUWorkerOp, "aten.reshape.default",
			"aten._to_copy.default", "aten.mul.Tensor", "aten._to_copy.default", "aten.reshape.default",
			fp4IndexedMatvecWorkerOp,
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
		a := got.GetOps()[0].GetArgs()
		if len(a) != 5 || a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 ||
			a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 3 || a[4].GetFloatVal() != 10.0 {
			t.Fatalf("fused args = %v, want (0, 1, 2, 3, 10.0)", a)
		}
		if fusedOut := got.GetSlotMeta()[got.GetNumInputs()]; !metaMatches(fusedOut, []int64{1, 6, 128}, "bfloat16") {
			t.Fatalf("fused meta = %v, want bf16[1, 6, 128]", fusedOut)
		}
	})

	for _, tc := range []struct {
		name      string
		dsl       string
		wantLimit float64
	}{
		{
			name:      "split_tensor_decomposed_clamp_commuted_mul_folds_3d_view",
			wantLimit: 7.0,
			dsl: `
%x: bf16[2, 64]
%w: u8[8, 64, 32]
%s: f32[8, 64, 2]
%idx: i32[2, 3]
%gu_mv: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%gu: bf16[6, 64] = aten.reshape.default(%gu_mv, [6, 64])
%gate: bf16[6, 32], %up: bf16[6, 32] = aten.split.Tensor(%gu, 32, -1)
%gf0: f32[6, 32] = aten.to.dtype(%gate, f32)
%gf: f32[6, 32] = aten.clamp_max.default(%gf0, 7.0)
%uf0: f32[6, 32] = aten.to.dtype(%up, f32)
%uf1: f32[6, 32] = aten.clamp_min.default(%uf0, -7.0)
%uf: f32[6, 32] = aten.clamp_max.default(%uf1, 7.0)
%act: f32[6, 32] = aten.silu.default(%gf)
%sw: f32[6, 32] = aten.mul.Tensor(%uf, %act)
%sw_bf: bf16[6, 32] = aten.to.dtype(%sw, bf16)
%out: bf16[2, 3, 32] = aten.view.default(%sw_bf, [2, 3, 32])
return %out`,
		},
		{
			name:      "unclamped_slice_direct_3d_reverse_order",
			wantLimit: 0.0,
			dsl: `
%x: bf16[2, 3, 64]
%w: i8[8, 64, 32]
%s: e8m0[8, 64, 2]
%idx: i64[2, 3]
%gu: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%up: bf16[2, 3, 32] = aten.slice.Tensor(%gu, -1, 32, 64, 1)
%gate: bf16[2, 3, 32] = aten.slice.Tensor(%gu, -1, 0, 32, 1)
%act: bf16[2, 3, 32] = aten.silu.default(%gate)
%out: bf16[2, 3, 32] = aten.mul.Tensor(%act, %up)
return %out`,
		},
		{
			name:      "unclamped_split_with_sizes_f32_cast",
			wantLimit: 0.0,
			dsl: `
%x: bf16[2, 64]
%w: i8[8, 64, 32]
%s: e8m0[8, 64, 2]
%idx: i64[2, 3]
%gu_mv: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%gu_f32: f32[2, 3, 64] = aten.to.dtype(%gu_mv, f32)
%gate: f32[2, 3, 32], %up: f32[2, 3, 32] = aten.split_with_sizes.default(%gu_f32, [32, 32], -1)
%act: f32[2, 3, 32] = aten.silu.default(%gate)
%sw: f32[2, 3, 32] = aten.mul.Tensor(%act, %up)
%out: bf16[2, 3, 32] = aten.to.dtype(%sw, bf16)
return %out`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(parseATenGraph(t, tc.dsl), "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != fp4IndexedMatvecSwiGLURuleName || summary[0].GetAppliedCount() != 1 ||
				!slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecSwiGLUWorkerOp}) ||
				got.GetOps()[0].GetArgs()[4].GetFloatVal() != tc.wantLimit {
				t.Fatalf("summary=%v ops=%v limit=%v, want limit=%v", summary, opNamesOf(got), got.GetOps()[0].GetArgs(), tc.wantLimit)
			}
		})
	}

	t.Run("composes_after_fp4_indexed_matvec_and_replays_recipe", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 64]
%w_gu: i8[8, 64, 32]
%s_gu: e8m0[8, 64, 2]
%idx: i64[2, 3]
%fx: bf16[6, 64] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[6] = aten.reshape.default(%idx, [-1])`+
			fp4UnpackDSL("g_", "%w_gu", "%s_gu", "%idx1d", 6, 64, 64)+`
%xu: bf16[6, 64, 1] = aten.unsqueeze.default(%fx, -1)
%bm1: bf16[6, 64, 1] = aten.bmm.default(%g_wd, %xu)
%gu: bf16[6, 64] = aten.squeeze.dim(%bm1, -1)
%gate: bf16[6, 32], %up: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%gf0: f32[6, 32] = aten.to.dtype(%gate, f32)
%gf: f32[6, 32] = aten.clamp.default(%gf0, None, 10.0)
%uf0: f32[6, 32] = aten.to.dtype(%up, f32)
%uf: f32[6, 32] = aten.clamp.default(%uf0, -10.0, 10.0)
%act: f32[6, 32] = aten.silu.default(%gf)
%sw: f32[6, 32] = aten.mul.Tensor(%act, %uf)
%out: bf16[6, 32] = aten.to.dtype(%sw, bf16)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 2 || summary[0].GetRule() != fp4IndexedMatvecRuleName ||
			summary[1].GetRule() != fp4IndexedMatvecSwiGLURuleName ||
			!slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecSwiGLUWorkerOp, "aten.reshape.default"}) ||
			got.GetOps()[0].GetArgs()[4].GetFloatVal() != 10.0 {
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

	t.Run("tp_sharded_rank_fuses_clamped_swiglu", func(t *testing.T) {
		plan, err := ShardDefineFunctionTP(parseATenGraph(t, testTPMoEFP4DSL), 4)
		if err != nil {
			t.Fatalf("ShardDefineFunctionTP: %v", err)
		}
		got, summary := rewriteDefineFunctionForDevice(plan.RankRequests[0], "cuda:0")
		if ruleCount(summary, fp4IndexedMatvecSwiGLURuleName) != 1 || !hasOp(got, fp4IndexedMatvecSwiGLUWorkerOp) ||
			got.GetOps()[0].GetArgs()[4].GetFloatVal() != 2.0 {
			t.Fatalf("rank 0 summary=%v ops=%v", summary, opNamesOf(got))
		}
	})
}

func TestRewriteFP4IndexedMatvecSwiGLU_HostOffloadAndRecipeReplay(t *testing.T) {
	const giB = int64(1 << 30)
	// Two FP4 gate_up SwiGLU blocks + a 5 GiB dense core:
	//   - cold block (handles 702/703): 256 experts x 8192 x 2048 u8 (4 GiB) + e8m0 scale (256 MiB), top_k=2 -> spills to HOST_RAM under 12 GiB HBM.
	//   - hot block  (handles 704/705): 16 experts x 8192 x 2048 u8 (256 MiB) + scale (16 MiB), top_k=4 -> stays resident and fuses to fp4_indexed_matvec_swiglu.
	req := parseATenGraph(t, `
%x: bf16[1, 4096]
%idx_cold: i64[1, 2]
%idx_hot: i64[1, 4]
bound %core: bf16[81920, 32768]
bound %w_cold: u8[256, 8192, 2048]
bound %s_cold: e8m0[256, 8192, 128]
bound %w_hot: u8[16, 8192, 2048]
bound %s_hot: e8m0[16, 8192, 128]
%c_mv: bf16[1, 2, 8192] = vxpu.fp4_indexed_matvec.default(%x, %w_cold, %s_cold, %idx_cold)
%c_g: bf16[1, 2, 4096], %c_u: bf16[1, 2, 4096] = aten.chunk.default(%c_mv, 2, -1)
%c_a: bf16[1, 2, 4096] = aten.silu.default(%c_g)
%c_out: bf16[1, 2, 4096] = aten.mul.Tensor(%c_a, %c_u)
%h_mv: bf16[1, 4, 8192] = vxpu.fp4_indexed_matvec.default(%x, %w_hot, %s_hot, %idx_hot)
%h_g: bf16[1, 4, 4096], %h_u: bf16[1, 4, 4096] = aten.chunk.default(%h_mv, 2, -1)
%h_a: bf16[1, 4, 4096] = aten.silu.default(%h_g)
%h_out: bf16[1, 4, 4096] = aten.mul.Tensor(%h_a, %h_u)
return %c_out, %h_out`)
	req.BoundInputHandles = []uint64{701, 702, 703, 704, 705}
	wantTiers := []pb.BoundWeightTier{
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_HOST_RAM,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
		pb.BoundWeightTier_BOUND_WEIGHT_TIER_UNSPECIFIED,
	}

	got, sum := rewriteDefineFunctionForDevice(req, "cuda:0", 10*giB, 16*giB)
	if ruleCount(sum, hostMoERuleName) != 1 || ruleCount(sum, fp4IndexedMatvecSwiGLURuleName) != 1 ||
		!hasOp(got, hostFP4IndexedMatvecWorkerOp) || !hasOp(got, fp4IndexedMatvecSwiGLUWorkerOp) ||
		!slices.Equal(got.GetBoundInputTiers(), wantTiers) {
		t.Fatalf("default offload+swiglu: sum=%v ops=%v tiers=%v", sum, opNamesOf(got), got.GetBoundInputTiers())
	}

	// Stored OptimizationRecipe replay through Router.DefineFunction under the
	// same tight HBM budget must offload the cold bank and fuse the resident one.
	srv, worker, client, _ := newTestPlanFeedbackRouter(t)
	worker.deviceProps = &pb.DeviceProperties{Name: "NVIDIA L4", TotalMemoryBytes: uint64(10 * giB)}
	sess, err := client.CreateSession(t.Context(), &pb.CreateSessionRequest{Device: "cuda:0"})
	if err != nil {
		t.Fatalf("CreateSession: %v", err)
	}
	store := NewOptimizationRecipeStore()
	if err := store.Put(RecordOptimizationRecipe(req, "cuda:0", sum)); err != nil {
		t.Fatalf("store.Put: %v", err)
	}
	srv.UseOptimizationRecipeStore(store)
	rpcReq := proto.CloneOf(req)
	rpcReq.SessionId = sess.GetSessionId()
	if _, err := client.DefineFunction(t.Context(), rpcReq); err != nil {
		t.Fatalf("DefineFunction(recipe): %v", err)
	}
	gotRPC := worker.definedReqs[0]
	if !hasOp(gotRPC, hostFP4IndexedMatvecWorkerOp) || !hasOp(gotRPC, fp4IndexedMatvecSwiGLUWorkerOp) ||
		!slices.Equal(gotRPC.GetBoundInputTiers(), wantTiers) {
		t.Fatalf("recipe offload+swiglu: ops=%v tiers=%v", opNamesOf(gotRPC), gotRPC.GetBoundInputTiers())
	}
}

func TestRewriteFP4IndexedMatvecSwiGLU_Rejects(t *testing.T) {
	cases := []struct {
		name string
		dsl  string
	}{
		{"extra_consumer_of_gate_up", fp4SwiGLUBaseHeader + `
%g: bf16[6, 32], %u: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%a: bf16[6, 32] = aten.silu.default(%g)
%o: bf16[6, 32] = aten.mul.Tensor(%a, %u)
return %o, %gu`},
		{"extra_consumer_of_gate", fp4SwiGLUBaseHeader + `
%g: bf16[6, 32], %u: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%a: bf16[6, 32] = aten.silu.default(%g)
%o: bf16[6, 32] = aten.mul.Tensor(%a, %u)
return %o, %g`},
		{"extra_consumer_of_mul_before_bf16_cast", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", "%out: bf16[6, 32] = aten.to.dtype(%sw, bf16)\nreturn %out, %sw")},
		{"swapped_up_gate_order", fp4SwiGLUBaseHeader + `
%a: bf16[6, 32], %b: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%s1: bf16[6, 32] = aten.silu.default(%b)
%o: bf16[6, 32] = aten.mul.Tensor(%s1, %a)
return %o`},
		{"interleaved_slice_step_2", fp4SwiGLUBaseHeader + `
%g: bf16[6, 32] = aten.slice.Tensor(%gu, -1, 0, 64, 2)
%u: bf16[6, 32] = aten.slice.Tensor(%gu, -1, 1, 64, 2)
%a: bf16[6, 32] = aten.silu.default(%g)
%o: bf16[6, 32] = aten.mul.Tensor(%a, %u)
return %o`},
		{"wrong_split_dim", fp4SwiGLUBaseHeader + `
%g: bf16[3, 64], %u: bf16[3, 64] = aten.chunk.default(%gu, 2, 0)
%a: bf16[3, 64] = aten.silu.default(%g)
%o: bf16[3, 64] = aten.mul.Tensor(%a, %u)
return %o`},
		{"unequal_split_sizes", fp4SwiGLUBaseHeader + `
%g: bf16[6, 20], %u: bf16[6, 44] = aten.split_with_sizes.default(%gu, [20, 44], -1)
%a: bf16[6, 20] = aten.silu.default(%g)
return %a, %u`},
		{"interleaved_reshape_last_dim_2", `
%x: bf16[2, 64]
%w: i8[8, 64, 32]
%s: e8m0[8, 64, 2]
%idx: i64[2, 3]
%mv: bf16[2, 3, 64] = vxpu.fp4_indexed_matvec.default(%x, %w, %s, %idx)
%gu: bf16[6, 32, 2] = aten.reshape.default(%mv, [6, 32, 2])
%g: bf16[6, 32, 1], %u: bf16[6, 32, 1] = aten.chunk.default(%gu, 2, -1)
%a: bf16[6, 32, 1] = aten.silu.default(%g)
%o: bf16[6, 32, 1] = aten.mul.Tensor(%a, %u)
return %o`},
		{"mismatched_clamp_limits", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "aten.clamp.default(%uf0, -7.0, 7.0)", "")},
		{"gate_clamped_up_unclamped", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "", "")},
		{"up_clamped_gate_unclamped", fp4ClampedSwiGLUDSL("", "aten.clamp.default(%uf0, -10.0, 10.0)", "")},
		{"gate_has_min_clamp", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, -10.0, 10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", "")},
		{"up_asymmetric_clamp", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "aten.clamp.default(%uf0, -8.0, 10.0)", "")},
		{"up_max_only_clamp", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "aten.clamp.default(%uf0, max=10.0)", "")},
		{"non_positive_clamp_limit", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=0.0)", "aten.clamp.default(%uf0, 0.0, 0.0)", "")},
		{"f32_mul_without_bf16_cast", fp4ClampedSwiGLUDSL("aten.clamp.default(%gf0, max=10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", "return %sw")},
		{"non_silu_activation", fp4SwiGLUBaseHeader + `
%g: bf16[6, 32], %u: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%a: bf16[6, 32] = aten.gelu.default(%g)
%o: bf16[6, 32] = aten.mul.Tensor(%a, %u)
return %o`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if ruleCount(summary, fp4IndexedMatvecSwiGLURuleName) != 0 || got != req {
				t.Fatalf("unexpected rewrite for %s: summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}
