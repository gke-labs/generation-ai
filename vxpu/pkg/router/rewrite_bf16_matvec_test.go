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

func TestRewriteBF16Matvec_Positive(t *testing.T) {
	t.Run("deepseek_v41_wo_a_tp4_bmm", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 1, 1024]
bound %wo_a: bf16[3072, 1024]
%w3: bf16[2, 1536, 1024] = aten.view.default(%wo_a, [2, 1536, 1024])
%wt: bf16[2, 1024, 1536] = aten.permute.default(%w3, [0, 2, 1])
%y: bf16[2, 1, 1536] = aten.bmm.default(%x, %wt)
return %y
`)
		orig := proto.CloneOf(req)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatal("rewrite mutated caller request")
		}
		if len(summary) != 1 || summary[0].GetRule() != bf16MatvecRuleName || summary[0].GetAppliedCount() != 1 {
			t.Fatalf("summary = %v, want [{%s 1}]", summary, bf16MatvecRuleName)
		}
		if ops := opNamesOf(got); !slices.Equal(ops, []string{"aten.view.default", bf16MatvecWorkerOp}) {
			t.Fatalf("ops = %v, want [aten.view.default %s]", ops, bf16MatvecWorkerOp)
		}
		mv := got.GetOps()[1]
		if mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 2 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("bf16_matvec args = %v, want (slot 0, slot 2, None)", mv.GetArgs())
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatal("rewritten graph failed SSA validation")
		}
		for _, dev := range []string{"cpu", "tpu:0"} {
			if unchanged, sum := rewriteDefineFunctionForDevice(req, dev); len(sum) != 0 || unchanged != req {
				t.Fatalf("device %q unexpectedly rewrote: %v", dev, sum)
			}
		}
	})

	t.Run("bmm_fp16_m4_transpose_contiguous", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: f16[2, 4, 128]
bound %w: f16[2, 256, 128]
%wt: f16[2, 128, 256] = aten.transpose.int(%w, -2, -1)
%wc: f16[2, 128, 256] = aten.contiguous.default(%wt)
%y: f16[2, 4, 256] = aten.bmm.default(%x, %wc)
return %y
`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 1 || !slices.Equal(opNamesOf(got), []string{bf16MatvecWorkerOp}) {
			t.Fatalf("summary=%v ops=%v, want single %s", summary, opNamesOf(got), bf16MatvecWorkerOp)
		}
		mv := got.GetOps()[0]
		if mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 1 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("args = %v, want (slot 0, slot 1, None)", mv.GetArgs())
		}
	})

	t.Run("bound_3d_wo_a_without_transpose", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 1, 1024]
bound %wo_a: bf16[2, 1024, 1536]
%y: bf16[2, 1, 1536] = aten.bmm.default(%x, %wo_a)
return %y
`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 1 || !slices.Equal(opNamesOf(got), []string{"aten.transpose.int", bf16MatvecWorkerOp}) {
			t.Fatalf("summary=%v ops=%v, want [aten.transpose.int %s]", summary, opNamesOf(got), bf16MatvecWorkerOp)
		}
		tr, mv := got.GetOps()[0], got.GetOps()[1]
		if tr.GetArgs()[0].GetValueSlot() != 1 || tr.GetArgs()[1].GetIntVal() != 1 || tr.GetArgs()[2].GetIntVal() != 2 ||
			!metaMatches(got.GetSlotMeta()[2], []int64{2, 1536, 1024}, "bfloat16") ||
			mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 2 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("unexpected transpose/matvec ops: tr=%v mv=%v meta=%v", tr, mv, got.GetSlotMeta()[2])
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatal("rewritten graph failed SSA validation")
		}
	})

	t.Run("deepseek_v41_wo_a_while_loop_invariant", func(t *testing.T) {
		req := bmmWhileLoopReq(true)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 1 || ruleCount(summary, whileLoopLICMRuleName) != 1 {
			t.Fatalf("summary = %v, want %s=1 and %s=1", summary, bf16MatvecRuleName, whileLoopLICMRuleName)
		}
		wantOuter := []string{"aten.view.default", "aten.permute.default", "aten.transpose.int", ""}
		if ops := opNamesOf(got); !slices.Equal(ops, wantOuter) {
			t.Fatalf("outer ops = %v, want %v", ops, wantOuter)
		}
		tr, wl := got.GetOps()[2], got.GetOps()[3].GetWhileLoop()
		bodyOps := opNamesOf(&pb.DefineFunctionRequest{Ops: wl.GetBody().GetOps()})
		mv := wl.GetBody().GetOps()[0]
		if tr.GetArgs()[0].GetValueSlot() != 4 || tr.GetArgs()[1].GetIntVal() != 1 || tr.GetArgs()[2].GetIntVal() != 2 ||
			!metaMatches(got.GetSlotMeta()[5], []int64{2, 1536, 1024}, "bfloat16") ||
			!slices.Equal(wl.GetInvariantSlots(), []uint32{1, 5}) ||
			!slices.Equal(bodyOps, []string{bf16MatvecWorkerOp, "aten.slice.Tensor"}) ||
			mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 2 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("unexpected while_loop rewrite: tr=%v inv=%v body=%v mv=%v", tr, wl.GetInvariantSlots(), bodyOps, mv)
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatal("rewritten while_loop graph failed SSA validation")
		}
		for _, dev := range []string{"cpu", "tpu:0"} {
			if _, sum := rewriteDefineFunctionForDevice(req, dev); ruleCount(sum, bf16MatvecRuleName) != 0 || ruleCount(sum, whileLoopLICMRuleName) != 0 {
				t.Fatalf("device %q unexpectedly rewrote bf16_matvec: %v", dev, sum)
			}
		}
	})

	t.Run("non_last_two_3d_transpose_keeps_original_transpose", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 1, 128]
bound %w: bf16[128, 2, 256]
%wt: bf16[2, 128, 256] = aten.transpose.int(%w, 0, 1)
%y: bf16[2, 1, 256] = aten.bmm.default(%x, %wt)
return %y
`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		wantOps := []string{"aten.transpose.int", "aten.transpose.int", bf16MatvecWorkerOp}
		if ruleCount(summary, bf16MatvecRuleName) != 1 || !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("summary=%v ops=%v, want %v", summary, opNamesOf(got), wantOps)
		}
		tr2, mv := got.GetOps()[1], got.GetOps()[2]
		if tr2.GetArgs()[0].GetValueSlot() != 2 || tr2.GetArgs()[1].GetIntVal() != 1 || tr2.GetArgs()[2].GetIntVal() != 2 ||
			mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 3 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("unexpected ops: tr2=%v mv=%v", tr2, mv)
		}
	})

	t.Run("mm_2d_m1_bf16", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 1024]
bound %w: bf16[1536, 1024]
%wt: bf16[1024, 1536] = aten.t.default(%w)
%y: bf16[1, 1536] = aten.mm.default(%x, %wt)
return %y
`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != bf16MatvecRuleName || !slices.Equal(opNamesOf(got), []string{bf16MatvecWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		mv := got.GetOps()[0]
		if mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 1 || !isNoneArg(mv.GetArgs()[2]) {
			t.Fatalf("args = %v, want (slot 0, slot 1, None)", mv.GetArgs())
		}
	})

	t.Run("addmm_2d_fp16_with_bias", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: f16[2, 64]
bound %w: f16[128, 64]
bound %b: f16[128]
%wt: f16[64, 128] = aten.t.default(%w)
%y: f16[2, 128] = aten.addmm.default(%b, %x, %wt)
return %y
`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 1 || !slices.Equal(opNamesOf(got), []string{bf16MatvecWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		mv := got.GetOps()[0]
		if mv.GetArgs()[0].GetValueSlot() != 0 || mv.GetArgs()[1].GetValueSlot() != 1 || mv.GetArgs()[2].GetValueSlot() != 2 {
			t.Fatalf("args = %v, want (slot 0, slot 1, slot 2)", mv.GetArgs())
		}
	})

	t.Run("linear_3d_m1_and_horizontal_mm_composition", func(t *testing.T) {
		linReq := parseATenGraph(t, `
%x: bf16[1, 1, 1024]
bound %w: bf16[1536, 1024]
%y: bf16[1, 1, 1536] = aten.linear.default(%x, %w, None)
return %y
`)
		gotLin, sumLin := rewriteDefineFunctionForDevice(linReq, "cuda:0")
		if ruleCount(sumLin, bf16MatvecRuleName) != 1 || !slices.Equal(opNamesOf(gotLin), []string{bf16MatvecWorkerOp}) {
			t.Fatalf("linear: summary=%v ops=%v", sumLin, opNamesOf(gotLin))
		}

		// Sibling M=1 projections fuse horizontally first (priority 10) and then lower to one bf16_matvec (priority 20).
		hmmReq := parseATenGraph(t, `
%x: bf16[1, 1024]
bound %w1: bf16[512, 1024]
bound %w2: bf16[512, 1024]
%w1t: bf16[1024, 512] = aten.t.default(%w1)
%w2t: bf16[1024, 512] = aten.t.default(%w2)
%y1: bf16[1, 512] = aten.mm.default(%x, %w1t)
%y2: bf16[1, 512] = aten.mm.default(%x, %w2t)
%a1: bf16[1, 512] = aten.silu.default(%y1)
%out: bf16[1, 512] = aten.mul.Tensor(%a1, %y2)
return %out
`)
		gotHMM, sumHMM := rewriteDefineFunctionForDevice(hmmReq, "cuda:0")
		if ruleCount(sumHMM, horizontalMMRuleName) != 1 || ruleCount(sumHMM, bf16MatvecRuleName) != 1 {
			t.Fatalf("horizontal+matvec summary = %v, want horizontal_mm=1 and bf16_matvec=1", sumHMM)
		}
		wantOps := []string{"aten.cat.default", bf16MatvecWorkerOp, "aten.split_with_sizes.default", "aten.silu.default", "aten.mul.Tensor"}
		if ops := opNamesOf(gotHMM); !slices.Equal(ops, wantOps) {
			t.Fatalf("horizontal+matvec ops = %v, want %v", ops, wantOps)
		}
	})

	t.Run("optimization_recipe_replay", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 1, 1024]
bound %wo_a: bf16[3072, 1024]
%w3: bf16[2, 1536, 1024] = aten.view.default(%wo_a, [2, 1536, 1024])
%wt: bf16[2, 1024, 1536] = aten.permute.default(%w3, [0, 2, 1])
%y: bf16[2, 1, 1536] = aten.bmm.default(%x, %wt)
return %y
`)
		on, sumOn, err := ApplyOptimizationRecipe(req, "cuda", OptimizationRecipe{
			GraphFingerprint: functionGraphSignature(req), Device: "cuda",
			Steps: []OptimizationStep{{Rule: bf16MatvecRuleName, Enabled: true}},
		})
		if err != nil || ruleCount(sumOn, bf16MatvecRuleName) != 1 || !hasOp(on, bf16MatvecWorkerOp) {
			t.Fatalf("recipe enabled: err=%v sum=%v ops=%v", err, sumOn, opNamesOf(on))
		}
		off, sumOff, err := ApplyOptimizationRecipe(req, "cuda", OptimizationRecipe{
			GraphFingerprint: functionGraphSignature(req), Device: "cuda",
			Steps: []OptimizationStep{{Rule: bf16MatvecRuleName, Enabled: false}},
		})
		if err != nil || len(sumOff) != 0 || hasOp(off, bf16MatvecWorkerOp) {
			t.Fatalf("recipe disabled: err=%v sum=%v ops=%v", err, sumOff, opNamesOf(off))
		}
	})
}

func TestRewriteBF16Matvec_Bailouts(t *testing.T) {
	cases := []struct {
		name string
		dsl  string
	}{
		{"fp32_bmm", `
%x: f32[2, 1, 1024]
bound %w: f32[2, 1536, 1024]
%wt: f32[2, 1024, 1536] = aten.permute.default(%w, [0, 2, 1])
%y: f32[2, 1, 1536] = aten.bmm.default(%x, %wt)
return %y`},
		{"fp32_mm", `
%x: f32[1, 1024]
bound %w: f32[1536, 1024]
%wt: f32[1024, 1536] = aten.t.default(%w)
%y: f32[1, 1536] = aten.mm.default(%x, %wt)
return %y`},
		{"bmm_m_gt_4", `
%x: bf16[2, 5, 1024]
bound %w: bf16[2, 1536, 1024]
%wt: bf16[2, 1024, 1536] = aten.permute.default(%w, [0, 2, 1])
%y: bf16[2, 5, 1536] = aten.bmm.default(%x, %wt)
return %y`},
		{"mm_m_gt_4", `
%x: bf16[5, 1024]
bound %w: bf16[1536, 1024]
%wt: bf16[1024, 1536] = aten.t.default(%w)
%y: bf16[5, 1536] = aten.mm.default(%x, %wt)
return %y`},
		{"huge_lm_head_n", `
%x: bf16[1, 1024]
bound %w: bf16[32768, 1024]
%wt: bf16[1024, 32768] = aten.t.default(%w)
%y: bf16[1, 32768] = aten.mm.default(%x, %wt)
return %y`},
		{"small_k_below_min", `
%x: bf16[1, 32]
bound %w: bf16[128, 32]
%wt: bf16[32, 128] = aten.t.default(%w)
%y: bf16[1, 128] = aten.mm.default(%x, %wt)
return %y`},
		{"non_transposed_bound_weight", `
%x: bf16[1, 1024]
bound %w: bf16[1024, 1536]
%y: bf16[1, 1536] = aten.mm.default(%x, %w)
return %y`},
		{"dynamic_activation_bmm_q_kt", `
%q: bf16[2, 1, 1024]
%kt: bf16[2, 1024, 1536]
%scores: bf16[2, 1, 1536] = aten.bmm.default(%q, %kt)
return %scores`},
		{"dynamic_non_bound_weight", `
%x: bf16[2, 1, 1024]
%w: bf16[2, 1536, 1024]
%wt: bf16[2, 1024, 1536] = aten.permute.default(%w, [0, 2, 1])
%y: bf16[2, 1, 1536] = aten.bmm.default(%x, %wt)
return %y`},
		{"addmm_non_1d_bias", `
%x: bf16[1, 128]
bound %w: bf16[256, 128]
bound %b: bf16[1, 256]
%wt: bf16[128, 256] = aten.t.default(%w)
%y: bf16[1, 256] = aten.addmm.default(%b, %x, %wt)
return %y`},
		{"addmm_non_unit_alpha", `
%x: bf16[1, 128]
bound %w: bf16[256, 128]
bound %b: bf16[256]
%wt: bf16[128, 256] = aten.t.default(%w)
%y: bf16[1, 256] = aten.addmm.default(%b, %x, %wt, beta=1, alpha=2)
return %y`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if ruleCount(summary, bf16MatvecRuleName) != 0 || hasOp(got, bf16MatvecWorkerOp) {
				t.Fatalf("unexpected bf16_matvec rewrite: summary=%v ops=%v", summary, opNamesOf(got))
			}
		})
	}

	t.Run("dynamic_m", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[1, 1024]
bound %w: bf16[1536, 1024]
%wt: bf16[1024, 1536] = aten.t.default(%w)
%y: bf16[1, 1536] = aten.mm.default(%x, %wt)
return %y`)
		req.SlotMeta[0].Shape[0] = -1
		req.SlotMeta[3].Shape[0] = -1
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 0 || hasOp(got, bf16MatvecWorkerOp) {
			t.Fatalf("unexpected bf16_matvec rewrite on dynamic M: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})

	t.Run("while_loop_dynamic_invariant_activation_bmm", func(t *testing.T) {
		req := bmmWhileLoopReq(false)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, bf16MatvecRuleName) != 0 || got != req {
			t.Fatalf("unexpected rewrite on dynamic while_loop activation bmm: summary=%v", summary)
		}
	})
}

func bmmWhileLoopReq(boundRHS bool) *pb.DefineFunctionRequest {
	xMeta, boolMeta := testSlotMeta("bfloat16", 2, 1, 1024), testSlotMeta("bool")
	rhsMeta, yMeta := testSlotMeta("bfloat16", 2, 1024, 1536), testSlotMeta("bfloat16", 2, 1, 1536)
	inMeta := []*pb.SlotMeta{xMeta, boolMeta, rhsMeta}
	wl := &pb.WhileLoopOp{
		Cond: &pb.FunctionSubgraph{NumInputs: 3, OutputSlots: []uint32{1}, SlotMeta: slices.Clone(inMeta)},
		Body: &pb.FunctionSubgraph{
			NumInputs: 3,
			Ops: []*pb.FunctionOp{
				{Op: "aten.bmm.default", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
				{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(3), intArg(2), intArg(0), intArg(1024), intArg(1)}},
			},
			OutputSlots: []uint32{4},
			SlotMeta:    append(slices.Clone(inMeta), yMeta, xMeta),
		},
		CarriedSlots: []uint32{0}, InvariantSlots: []uint32{1, 2},
	}
	if !boundRHS {
		return &pb.DefineFunctionRequest{
			SessionId: "sess-qkt-wl", Name: "qkt_while_loop", NumInputs: 3,
			Ops: []*pb.FunctionOp{{WhileLoop: wl}}, OutputSlots: []uint32{3},
			SlotMeta: append(slices.Clone(inMeta), xMeta),
		}
	}
	wl.InvariantSlots = []uint32{1, 4}
	return &pb.DefineFunctionRequest{
		SessionId: "sess-woa-wl", Name: "wo_a_while_loop", NumInputs: 2, BoundInputHandles: []uint64{101},
		Ops: []*pb.FunctionOp{
			{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(2), intSeqArg(2, 1536, 1024)}},
			{Op: "aten.permute.default", Args: []*pb.OpArg{slotArg(3), intSeqArg(0, 2, 1)}},
			{WhileLoop: wl},
		},
		OutputSlots: []uint32{5},
		SlotMeta: []*pb.SlotMeta{
			xMeta, boolMeta, testSlotMeta("bfloat16", 3072, 1024),
			testSlotMeta("bfloat16", 2, 1536, 1024), rhsMeta, xMeta,
		},
	}
}
