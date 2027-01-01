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

func TestRewriteHorizontalFP8_EqualAndUnequalPairs(t *testing.T) {
	t.Run("equal_width_w1_w3_decode_and_device_gating", func(t *testing.T) {
		req := parseATenGraph(t, `
			%x: bf16[1, 256]
			bound %w1: fp8[256, 256]
			bound %s1: f32[2, 2]
			bound %w3: fp8[256, 256]
			bound %s3: f32[2, 2]
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			%a: bf16[1, 256] = aten.silu.default(%g)
			%y: bf16[1, 256] = aten.mul.Tensor(%a, %u)
			return %y`)
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) ||
			ruleCount(summary, horizontalFP8RuleName) != 1 ||
			ruleCount(summary, fp8BlockLinearSwiGLURuleName) != 1 || len(summary) != 2 {
			t.Fatalf("summary = %v (mutated=%v), want [{%s 1}, {%s 1}]", summary, !proto.Equal(req, orig), horizontalFP8RuleName, fp8BlockLinearSwiGLURuleName)
		}
		wantOps := []string{"aten.cat.default", "aten.cat.default", fp8BlockLinearSwiGLUWorkerOp}
		if ops := opNamesOf(got); !slices.Equal(ops, wantOps) {
			t.Fatalf("ops = %v, want %v", ops, wantOps)
		}
		if wM, sM := got.GetSlotMeta()[5], got.GetSlotMeta()[6]; !slices.Equal(wM.GetShape(), []int64{512, 256}) || wM.GetDtype() != fp8WeightDtype ||
			!slices.Equal(sM.GetShape(), []int64{4, 2}) || sM.GetDtype() != fp8ScaleDtype {
			t.Fatalf("cat metadata = w:%v s:%v, want fp8[512,256] f32[4,2]", wM, sM)
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatal("rewritten request failed SSA validation")
		}
		for _, dev := range []string{"cpu", "tpu:0"} {
			if out, sum := rewriteDefineFunctionForDevice(req, dev); out != req || len(sum) != 0 {
				t.Fatalf("device %q rewrote graph: summary=%v", dev, sum)
			}
		}
	})

	t.Run("unequal_width_wqa_wkva_3d_and_multirow_contiguous", func(t *testing.T) {
		req := parseATenGraph(t, `
			%x: bf16[1, 1, 5120]
			bound %wq: fp8[1536, 5120]
			bound %sq: f32[12, 40]
			bound %wkv: fp8[128, 5120]
			bound %skv: f32[1, 40]
			%q: bf16[1, 1, 1536] = vxpu.fp8_block_linear.default(%x, %wq, %sq, none, 128, 128)
			%kv: bf16[1, 1, 128] = vxpu.fp8_block_linear.default(%x, %wkv, %skv, none, 128, 128)
			%qr: bf16[1, 1, 1536] = aten.relu.default(%q)
			%kvr: bf16[1, 1, 128] = aten.relu.default(%kv)
			return %qr, %kvr`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, horizontalFP8RuleName) != 1 {
			t.Fatalf("summary = %v, want %s=1", summary, horizontalFP8RuleName)
		}
		splitOp := got.GetOps()[3]
		sizes := splitOp.GetArgs()[1].GetSequenceVal().GetItems()
		if splitOp.GetOp() != "aten.split_with_sizes.default" || splitOp.GetArgs()[2].GetIntVal() != 2 ||
			len(sizes) != 2 || sizes[0].GetIntVal() != 1536 || sizes[1].GetIntVal() != 128 {
			t.Fatalf("unexpected split op: %v", splitOp)
		}
		if yM := got.GetSlotMeta()[7]; !slices.Equal(yM.GetShape(), []int64{1, 1, 1664}) || yM.GetDtype() != "bfloat16" {
			t.Fatalf("fused y meta = %v, want bf16[1,1,1664]", yM)
		}

		prefill := parseATenGraph(t, `
			%x: bf16[4, 256]
			bound %w1: fp8[256, 256]
			bound %s1: f32[2, 2]
			bound %w3: fp8[128, 256]
			bound %s3: f32[1, 2]
			%g: bf16[4, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[4, 128] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			return %g, %u`)
		gotP, sumP := rewriteDefineFunctionForDevice(prefill, "cuda:0")
		wantP := []string{"aten.cat.default", "aten.cat.default", fp8BlockLinearWorkerOp, "aten.split_with_sizes.default", "aten.contiguous.default", "aten.contiguous.default"}
		if ruleCount(sumP, horizontalFP8RuleName) != 1 || !slices.Equal(opNamesOf(gotP), wantP) {
			t.Fatalf("prefill summary=%v ops=%v, want %v", sumP, opNamesOf(gotP), wantP)
		}
	})
}

func TestRewriteHorizontalFP8_WhileLoopLICM(t *testing.T) {
	xM, cM := testSlotMeta("bfloat16", 1, 256), testSlotMeta("bool")
	w1M, s1M := testSlotMeta(fp8WeightDtype, 256, 256), testSlotMeta(fp8ScaleDtype, 2, 2)
	w2M, s2M := testSlotMeta(fp8WeightDtype, 128, 256), testSlotMeta(fp8ScaleDtype, 1, 2)
	y1M, y2M := testSlotMeta("bfloat16", 1, 256), testSlotMeta("bfloat16", 1, 128)
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}

	inMeta := []*pb.SlotMeta{xM, cM, w1M, s1M, w2M, s2M}
	bodyOps := []*pb.FunctionOp{
		{Op: fp8BlockLinearWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(2), slotArg(3), none, intArg(128), intArg(128)}, ProvenanceId: 1},
		{Op: fp8BlockLinearWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(4), slotArg(5), none, intArg(128), intArg(128)}, ProvenanceId: 1},
		{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(6)}, ProvenanceId: 1},
		{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(7)}, ProvenanceId: 1},
		{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(0), slotArg(8)}, ProvenanceId: 1},
	}
	req := &pb.DefineFunctionRequest{
		SessionId: "sess-hfp8-loop", Name: "hfp8_while_loop",
		NumInputs: 2, BoundInputHandles: []uint64{101, 102, 103, 104},
		Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
			Cond:           &pb.FunctionSubgraph{NumInputs: 6, OutputSlots: []uint32{1}, SlotMeta: inMeta},
			Body:           &pb.FunctionSubgraph{NumInputs: 6, Ops: bodyOps, OutputSlots: []uint32{10}, SlotMeta: append(slices.Clone(inMeta), y1M, y2M, y1M, y2M, xM)},
			CarriedSlots:   []uint32{0},
			InvariantSlots: []uint32{1, 2, 3, 4, 5},
		}}},
		OutputSlots: []uint32{6}, SlotMeta: append(slices.Clone(inMeta), xM),
		Provenance: &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}}},
	}

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if ruleCount(summary, horizontalFP8RuleName) != 1 || ruleCount(summary, whileLoopLICMRuleName) != 2 {
		t.Fatalf("summary = %v, want %s=1 %s=2", summary, horizontalFP8RuleName, whileLoopLICMRuleName)
	}
	if gotOuter := opNamesOf(got); !slices.Equal(gotOuter, []string{"aten.cat.default", "aten.cat.default", ""}) {
		t.Fatalf("outer ops = %v, want [aten.cat.default aten.cat.default \"\"]", gotOuter)
	}
	wl := got.GetOps()[2].GetWhileLoop()
	wantBody := []string{fp8BlockLinearWorkerOp, "aten.split_with_sizes.default", "aten.silu.default", "aten.relu.default", "aten.copy_.default"}
	if wl == nil || !slices.Equal(wl.GetInvariantSlots(), []uint32{1, 6, 7}) ||
		!slices.Equal(opNamesOf(&pb.DefineFunctionRequest{Ops: wl.GetBody().GetOps()}), wantBody) {
		t.Fatalf("unexpected loop rewrite: inv=%v body=%v", wl.GetInvariantSlots(), opNamesOf(&pb.DefineFunctionRequest{Ops: wl.GetBody().GetOps()}))
	}
	if _, ok := newSSAGraph(got); !ok {
		t.Fatal("rewritten WhileLoop request failed SSA validation")
	}
}

func TestRewriteHorizontalFP8_FailClosed(t *testing.T) {
	const stdInputs = `
		%x: bf16[1, 256]
		bound %w1: fp8[256, 256]
		bound %s1: f32[2, 2]
		bound %w3: fp8[256, 256]
		bound %s3: f32[2, 2]`
	const stdPair = stdInputs + `
		%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
		%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)`

	cases := []struct{ name, src string }{
		{"n_not_divisible_by_block_n", `%x: bf16[1, 256]
			bound %w1: fp8[576, 256]
			bound %s1: f32[5, 2]
			bound %w3: fp8[576, 256]
			bound %s3: f32[5, 2]
			%g: bf16[1, 576] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[1, 576] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			%y: bf16[1, 576] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"bias_present", stdInputs + `
			bound %b1: bf16[256]
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, %b1, 128, 128)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"mismatched_block_n", `%x: bf16[1, 256]
			bound %w1: fp8[256, 256]
			bound %s1: f32[2, 2]
			bound %w3: fp8[256, 256]
			bound %s3: f32[4, 2]
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 64, 128)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"mismatched_block_k", `%x: bf16[1, 256]
			bound %w1: fp8[256, 256]
			bound %s1: f32[2, 2]
			bound %w3: fp8[256, 256]
			bound %s3: f32[2, 4]
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 64)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"intervening_barrier_mutation_on_x", stdInputs + `
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%xm: bf16[1, 256] = aten.add_.Tensor(%x, %x)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"mutated_bound_scale", stdPair + `
			%sm: f32[2, 2] = aten.zero_.default(%s1)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"dynamic_non_bound_weights", `%x: bf16[1, 256]
			%w1: fp8[256, 256]
			%s1: f32[2, 2]
			%w3: fp8[256, 256]
			%s3: f32[2, 2]
			%g: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w1, %s1, none, 128, 128)
			%u: bf16[1, 256] = vxpu.fp8_block_linear.default(%x, %w3, %s3, none, 128, 128)
			%y: bf16[1, 256] = aten.mul.Tensor(%g, %u)
			return %y`},
		{"m1_output_in_place_mutation", stdPair + `
			%gm: bf16[1, 256] = aten.add_.Tensor(%g, %u)
			%y: bf16[1, 256] = aten.relu.default(%gm)
			return %y`},
		{"m1_output_escapes_via_alias", stdPair + `
			%v: bf16[1, 2, 128] = aten.view.default(%g, [1, 2, 128])
			%r: bf16[1, 256] = aten.relu.default(%u)
			return %v, %r`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.src)
			orig := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if len(summary) != 0 || got != req || !proto.Equal(got, orig) {
				t.Fatalf("expected no rewrite, got summary=%v ops=%v", summary, opNamesOf(got))
			}
		})
	}
}
