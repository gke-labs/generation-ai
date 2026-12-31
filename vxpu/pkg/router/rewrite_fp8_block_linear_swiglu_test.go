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

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const fp8SwiGLUBaseHeader = `
%x: bf16[1, 128]
bound %w: fp8[128, 128]
bound %s: f32[4, 4]
%gu: bf16[1, 128] = vxpu.fp8_block_linear.default(%x, %w, %s, none, 32, 32)`

func fp8ClampedSwiGLUDSL(gateClamp, upClamp, tail string) string {
	gLine := "%gf: f32[1, 64] = aten.to.dtype(%gate, f32)"
	if gateClamp != "" {
		gLine = "%gf0: f32[1, 64] = aten.to.dtype(%gate, f32)\n%gf: f32[1, 64] = " + gateClamp
	}
	uLine := "%uf: f32[1, 64] = aten.to.dtype(%up, f32)"
	if upClamp != "" {
		uLine = "%uf0: f32[1, 64] = aten.to.dtype(%up, f32)\n%uf: f32[1, 64] = " + upClamp
	}
	if tail == "" {
		tail = "%out: bf16[1, 64] = aten.to.dtype(%sw, bf16)\nreturn %out"
	}
	return fmt.Sprintf(`%s
%%gate: bf16[1, 64], %%up: bf16[1, 64] = aten.chunk.default(%%gu, 2, -1)
%s
%s
%%act: f32[1, 64] = aten.silu.default(%%gf)
%%sw: f32[1, 64] = aten.mul.Tensor(%%act, %%uf)
%s`, fp8SwiGLUBaseHeader, gLine, uLine, tail)
}

func TestRewriteFP8BlockLinearSwiGLU_ClampedAndUnclamped(t *testing.T) {
	t.Run("deepseek_v41_shared_expert_live_fx_clamped_and_recipe_replay", func(t *testing.T) {
		// DeepSeekV41MLP: separate w1/w3 FP8 block-linear projections -> horizontal_fp8_block_linear -> fp8_block_linear_swiglu.
		req := parseATenGraph(t, `
%x: bf16[1, 128]
bound %w1: fp8[64, 128]
bound %s1: f32[2, 4]
bound %w3: fp8[64, 128]
bound %s3: f32[2, 4]
bound %w2: fp8[128, 64]
bound %s2: f32[4, 2]
%g_f: f32[64, 128] = aten._to_copy.default(%w1, dtype=f32)
%g_v: f32[2, 32, 4, 32] = aten.view.default(%g_f, [2, 32, 4, 32])
%g_sv: f32[2, 1, 4, 1] = aten.view.default(%s1, [2, 1, 4, 1])
%g_m: f32[2, 32, 4, 32] = aten.mul.Tensor(%g_v, %g_sv)
%g_w: f32[64, 128] = aten.view.default(%g_m, [64, 128])
%g_wb: bf16[64, 128] = aten._to_copy.default(%g_w, dtype=bf16)
%g_y: bf16[1, 64] = aten.linear.default(%x, %g_wb)
%u_f: f32[64, 128] = aten._to_copy.default(%w3, dtype=f32)
%u_v: f32[2, 32, 4, 32] = aten.view.default(%u_f, [2, 32, 4, 32])
%u_sv: f32[2, 1, 4, 1] = aten.view.default(%s3, [2, 1, 4, 1])
%u_m: f32[2, 32, 4, 32] = aten.mul.Tensor(%u_v, %u_sv)
%u_w: f32[64, 128] = aten.view.default(%u_m, [64, 128])
%u_wb: bf16[64, 128] = aten._to_copy.default(%u_w, dtype=bf16)
%u_y: bf16[1, 64] = aten.linear.default(%x, %u_wb)
%gf0: f32[1, 64] = aten._to_copy.default(%g_y, dtype=f32)
%uf0: f32[1, 64] = aten._to_copy.default(%u_y, dtype=f32)
%uf: f32[1, 64] = aten.clamp.default(%uf0, -10.0, 10.0)
%gf: f32[1, 64] = aten.clamp.default(%gf0, none, 10.0)
%act: f32[1, 64] = aten.silu.default(%gf)
%sw: f32[1, 64] = aten.mul.Tensor(%act, %uf)
%mid: bf16[1, 64] = aten._to_copy.default(%sw, dtype=bf16)
%d_f: f32[128, 64] = aten._to_copy.default(%w2, dtype=f32)
%d_v: f32[4, 32, 2, 32] = aten.view.default(%d_f, [4, 32, 2, 32])
%d_sv: f32[4, 1, 2, 1] = aten.view.default(%s2, [4, 1, 2, 1])
%d_m: f32[4, 32, 2, 32] = aten.mul.Tensor(%d_v, %d_sv)
%d_w: f32[128, 64] = aten.view.default(%d_m, [128, 64])
%d_wb: bf16[128, 64] = aten._to_copy.default(%d_w, dtype=bf16)
%out: bf16[1, 128] = aten.linear.default(%mid, %d_wb)
return %out`)
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatal("rewriteDefineFunctionForDevice mutated caller request")
		}
		wantSummary := []struct {
			rule  string
			count uint32
		}{
			{fp8BlockLinearRuleName, 3},
			{horizontalFP8RuleName, 1},
			{fp8BlockLinearSwiGLURuleName, 1},
		}
		if len(summary) != len(wantSummary) {
			t.Fatalf("summary = %v, want %v", summary, wantSummary)
		}
		for i, w := range wantSummary {
			if summary[i].GetRule() != w.rule || summary[i].GetAppliedCount() != w.count {
				t.Fatalf("summary[%d] = %v, want {%s %d}", i, summary[i], w.rule, w.count)
			}
		}
		wantOps := []string{"aten.cat.default", "aten.cat.default", fp8BlockLinearSwiGLUWorkerOp, fp8BlockLinearWorkerOp}
		if ops := opNamesOf(got); !slices.Equal(ops, wantOps) {
			t.Fatalf("ops = %v, want %v", ops, wantOps)
		}
		a := got.GetOps()[2].GetArgs()
		if len(a) != 7 || a[0].GetValueSlot() != 0 || !isNoneArg(a[3]) ||
			a[4].GetIntVal() != 32 || a[5].GetIntVal() != 32 || a[6].GetFloatVal() != 10.0 {
			t.Fatalf("fused args = %v, want (x=0, wCat, sCat, none, 32, 32, 10.0)", a)
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatal("rewritten graph failed SSA validation")
		}

		recipe := RecordOptimizationRecipe(req, "cuda:0", summary)
		replayed, replaySummary, err := ApplyOptimizationRecipe(req, "cuda:0", recipe)
		if err != nil {
			t.Fatalf("ApplyOptimizationRecipe: %v", err)
		}
		if !proto.Equal(replayed, got) || len(replaySummary) != len(summary) {
			t.Fatalf("recipe replay diverged: summary=%v want=%v", replaySummary, summary)
		}

		for _, dev := range []string{"cpu", "tpu:0"} {
			if out, sum := rewriteDefineFunctionForDevice(req, dev); out != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote graph: summary=%v", dev, sum)
			}
		}
	})

	for _, tc := range []struct {
		name      string
		dsl       string
		wantOps   []string
		wantShape []int64
		wantDtype string
		wantBN    int64
		wantBK    int64
		wantLimit float64
	}{
		{
			name:      "chunk_clamped_deepseek_pattern",
			dsl:       fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", ""),
			wantOps:   []string{fp8BlockLinearSwiGLUWorkerOp},
			wantShape: []int64{1, 64},
			wantDtype: "bfloat16",
			wantBN:    32,
			wantBK:    32,
			wantLimit: 10.0,
		},
		{
			name: "split_tensor_decomposed_clamp_commuted_mul_3d_view_fold",
			dsl: `
%x: bf16[2, 3, 128]
bound %w: fp8[128, 128]
bound %s: f32[4, 4]
%gu_lin: bf16[2, 3, 128] = vxpu.fp8_block_linear.default(%x, %w, %s, none, 32, 32)
%gu: bf16[6, 128] = aten.reshape.default(%gu_lin, [6, 128])
%gate: bf16[6, 64], %up: bf16[6, 64] = aten.split.Tensor(%gu, 64, -1)
%gf0: f32[6, 64] = aten.to.dtype(%gate, f32)
%gf: f32[6, 64] = aten.clamp_max.default(%gf0, 7.0)
%uf0: f32[6, 64] = aten.to.dtype(%up, f32)
%uf1: f32[6, 64] = aten.clamp_min.default(%uf0, -7.0)
%uf: f32[6, 64] = aten.clamp_max.default(%uf1, 7.0)
%act: f32[6, 64] = aten.silu.default(%gf)
%sw: f32[6, 64] = aten.mul.Tensor(%uf, %act)
%sw_bf: bf16[6, 64] = aten.to.dtype(%sw, bf16)
%out: bf16[2, 3, 64] = aten.view.default(%sw_bf, [2, 3, 64])
return %out`,
			wantOps:   []string{fp8BlockLinearSwiGLUWorkerOp},
			wantShape: []int64{2, 3, 64},
			wantDtype: "bfloat16",
			wantBN:    32,
			wantBK:    32,
			wantLimit: 7.0,
		},
		{
			name: "unclamped_two_slices_reverse_order_default_block_sizes_f16",
			dsl: `
%x: f16[1, 256]
bound %w: fp8[256, 256]
bound %s: f32[2, 2]
%gu: f16[1, 256] = vxpu.fp8_block_linear.default(%x, %w, %s)
%up: f16[1, 128] = aten.slice.Tensor(%gu, -1, 128, 256, 1)
%gate: f16[1, 128] = aten.slice.Tensor(%gu, -1, 0, 128, 1)
%act: f16[1, 128] = aten.silu.default(%gate)
%out: f16[1, 128] = aten.mul.Tensor(%act, %up)
return %out`,
			wantOps:   []string{fp8BlockLinearSwiGLUWorkerOp},
			wantShape: []int64{1, 128},
			wantDtype: "float16",
			wantBN:    128,
			wantBK:    128,
			wantLimit: 0.0,
		},
		{
			name: "unclamped_split_with_sizes_f32_no_trailing_cast_and_non_block_aligned_n2",
			dsl: `
%x: f32[1, 128]
bound %w: fp8[96, 128]
bound %s: f32[1, 1]
%gu: f32[1, 96] = vxpu.fp8_block_linear.default(%x, %w, %s, none, 128, 128)
%gate: f32[1, 48], %up: f32[1, 48] = aten.split_with_sizes.default(%gu, [48, 48], 1)
%act: f32[1, 48] = aten.silu.default(%gate)
%out: f32[1, 48] = aten.mul.Tensor(%act, %up)
return %out`,
			wantOps:   []string{fp8BlockLinearSwiGLUWorkerOp},
			wantShape: []int64{1, 48},
			wantDtype: "float32",
			wantBN:    128,
			wantBK:    128,
			wantLimit: 0.0,
		},
		{
			name: "unfolded_reshape_emits_trailing_reshape",
			dsl: `
%x: bf16[2, 3, 128]
bound %w: fp8[128, 128]
bound %s: f32[4, 4]
%gu_lin: bf16[2, 3, 128] = vxpu.fp8_block_linear.default(%x, %w, %s, none, 32, 32)
%gu: bf16[6, 128] = aten.reshape.default(%gu_lin, [6, 128])
%gate: bf16[6, 64], %up: bf16[6, 64] = aten.chunk.default(%gu, 2, -1)
%act: bf16[6, 64] = aten.silu.default(%gate)
%out: bf16[6, 64] = aten.mul.Tensor(%act, %up)
return %out`,
			wantOps:   []string{fp8BlockLinearSwiGLUWorkerOp, "aten.reshape.default"},
			wantShape: []int64{2, 3, 64},
			wantDtype: "bfloat16",
			wantBN:    32,
			wantBK:    32,
			wantLimit: 0.0,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(parseATenGraph(t, tc.dsl), "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != fp8BlockLinearSwiGLURuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("summary = %v, want [{%s 1}]", summary, fp8BlockLinearSwiGLURuleName)
			}
			if ops := opNamesOf(got); !slices.Equal(ops, tc.wantOps) {
				t.Fatalf("ops = %v, want %v", ops, tc.wantOps)
			}
			a := got.GetOps()[0].GetArgs()
			if len(a) != 7 || a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 ||
				!isNoneArg(a[3]) || a[4].GetIntVal() != tc.wantBN || a[5].GetIntVal() != tc.wantBK || a[6].GetFloatVal() != tc.wantLimit {
				t.Fatalf("args = %v, want (0, 1, 2, none, %d, %d, %v)", a, tc.wantBN, tc.wantBK, tc.wantLimit)
			}
			if fusedMeta := got.GetSlotMeta()[got.GetNumInputs()+uint32(len(got.GetBoundInputHandles()))]; !metaMatches(fusedMeta, tc.wantShape, tc.wantDtype) {
				t.Fatalf("fused meta = %v, want %s%v", fusedMeta, tc.wantDtype, tc.wantShape)
			}
			if _, ok := newSSAGraph(got); !ok {
				t.Fatal("rewritten graph failed SSA validation")
			}
		})
	}
}

func TestRewriteFP8BlockLinearSwiGLU_RejectCases(t *testing.T) {
	cases := []struct {
		name string
		dsl  string
	}{
		{
			name: "non_nil_bias",
			dsl: `
%x: bf16[1, 128]
bound %w: fp8[128, 128]
bound %s: f32[4, 4]
bound %b: bf16[128]
%gu: bf16[1, 128] = vxpu.fp8_block_linear.default(%x, %w, %s, %b, 32, 32)
%gate: bf16[1, 64], %up: bf16[1, 64] = aten.chunk.default(%gu, 2, -1)
%act: bf16[1, 64] = aten.silu.default(%gate)
%out: bf16[1, 64] = aten.mul.Tensor(%act, %up)
return %out`,
		},
		{
			name: "extra_consumer_on_linear_output",
			dsl: fp8SwiGLUBaseHeader + `
%gate: bf16[1, 64], %up: bf16[1, 64] = aten.chunk.default(%gu, 2, -1)
%act: bf16[1, 64] = aten.silu.default(%gate)
%out: bf16[1, 64] = aten.mul.Tensor(%act, %up)
return %out, %gu`,
		},
		{
			name: "extra_consumer_on_gate_branch",
			dsl: fp8SwiGLUBaseHeader + `
%gate: bf16[1, 64], %up: bf16[1, 64] = aten.chunk.default(%gu, 2, -1)
%act: bf16[1, 64] = aten.silu.default(%gate)
%out: bf16[1, 64] = aten.mul.Tensor(%act, %up)
return %out, %gate`,
		},
		{
			name: "swapped_up_gate_slices",
			dsl: fp8SwiGLUBaseHeader + `
%up: bf16[1, 64] = aten.slice.Tensor(%gu, -1, 0, 64, 1)
%gate: bf16[1, 64] = aten.slice.Tensor(%gu, -1, 64, 128, 1)
%act: bf16[1, 64] = aten.silu.default(%gate)
%out: bf16[1, 64] = aten.mul.Tensor(%act, %up)
return %out`,
		},
		{
			name: "barrier_between_linear_and_swiglu",
			dsl: fp8SwiGLUBaseHeader + `
%gate: bf16[1, 64], %up: bf16[1, 64] = aten.chunk.default(%gu, 2, -1)
%mut: bf16[1, 128] = aten.add_.Tensor(%x, %x)
%act: bf16[1, 64] = aten.silu.default(%gate)
%out: bf16[1, 64] = aten.mul.Tensor(%act, %up)
return %out, %mut`,
		},
		{
			name: "gate_clamped_both_min_and_max",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, -10.0, 10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", ""),
		},
		{
			name: "gate_limit_non_positive",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 0.0)", "aten.clamp.default(%uf0, 0.0, 0.0)", ""),
		},
		{
			name: "up_asymmetric_bounds",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "aten.clamp.default(%uf0, -5.0, 10.0)", ""),
		},
		{
			name: "up_missing_min_bound",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "aten.clamp_max.default(%uf0, 10.0)", ""),
		},
		{
			name: "mismatched_gate_and_up_limits",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "aten.clamp.default(%uf0, -7.0, 7.0)", ""),
		},
		{
			name: "only_gate_clamped",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "", ""),
		},
		{
			name: "only_up_clamped",
			dsl:  fp8ClampedSwiGLUDSL("", "aten.clamp.default(%uf0, -10.0, 10.0)", ""),
		},
		{
			name: "f32_widened_without_cast_back_to_bf16",
			dsl:  fp8ClampedSwiGLUDSL("aten.clamp.default(%gf0, none, 10.0)", "aten.clamp.default(%uf0, -10.0, 10.0)", "return %sw"),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			orig := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if len(summary) != 0 || got != req || !proto.Equal(got, orig) {
				t.Fatalf("expected reject, got summary=%v ops=%v", summary, opNamesOf(got))
			}
		})
	}
}

func TestWidenOpForVerify_FP8BlockLinearSwiGLU(t *testing.T) {
	op := &pb.FunctionOp{
		Op: fp8BlockLinearSwiGLUWorkerOp,
		Args: []*pb.OpArg{
			slotArg(0), slotArg(1), slotArg(2),
			{Kind: &pb.OpArg_NoneVal{NoneVal: true}},
			intArg(32), intArg(32),
			{Kind: &pb.OpArg_FloatVal{FloatVal: 10.0}},
		},
	}
	slotMap := map[uint32]uint32{0: 10, 1: 11, 2: 12}
	symShapes := map[uint32]symShape{
		0: {{symConst, 1}, {symM, 1}, {symConst, 5120}},
		1: {{symConst, 1152}, {symConst, 5120}},
		2: {{symConst, 36}, {symConst, 160}},
	}
	remapped, outSyms, ok := widenOpForVerify(
		op, slotMap, symShapes,
		nil, []*pb.SlotMeta{testSlotMeta("bfloat16", 1, 1, 576)}, 1, 4,
	)
	if !ok || len(outSyms) != 1 || !slices.Equal(outSyms[0], symShape{{symConst, 1}, {symM, 1}, {symConst, 576}}) {
		t.Fatalf("widenOpForVerify = (%v, %v, %v), want [1, M, 576]", remapped, outSyms, ok)
	}
	if a := remapped.GetArgs(); a[0].GetValueSlot() != 10 || a[1].GetValueSlot() != 11 || a[2].GetValueSlot() != 12 {
		t.Fatalf("remapped args = %v, want slots (10, 11, 12)", a)
	}
}
