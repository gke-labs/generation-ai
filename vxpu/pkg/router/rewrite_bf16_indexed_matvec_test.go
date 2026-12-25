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

func TestRewriteBF16IndexedMatvec_MoEPatterns(t *testing.T) {
	t.Run("deepseek_v2_gate_up_and_down_proj", func(t *testing.T) {
		got := assertNamedRuleEquiv(t, bf16IndexedMatvecRuleName, `
%x: bf16[2, 8]
%w_gu: bf16[6, 12, 8]
%w_down: bf16[6, 8, 6]
%idx: i64[2, 3]
%weights: bf16[2, 3]
%flat_x: bf16[6, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[6] = aten.reshape.default(%idx, [-1])
%w_gu_sel: bf16[6, 12, 8] = aten.index.Tensor(%w_gu, [%idx1d])
%x_u: bf16[6, 8, 1] = aten.unsqueeze.default(%flat_x, -1)
%bm_gu: bf16[6, 12, 1] = aten.bmm.default(%w_gu_sel, %x_u)
%gu: bf16[6, 12] = aten.squeeze.dim(%bm_gu, -1)
%gate: bf16[6, 6], %up: bf16[6, 6] = aten.chunk.default(%gu, 2, -1)
%act: bf16[6, 6] = aten.silu.default(%gate)
%mid: bf16[6, 6] = aten.mul.Tensor(%act, %up)
%w_dn_sel: bf16[6, 8, 6] = aten.index.Tensor(%w_down, [%idx1d])
%mid_u: bf16[6, 6, 1] = aten.unsqueeze.default(%mid, -1)
%bm_dn: bf16[6, 8, 1] = aten.bmm.default(%w_dn_sel, %mid_u)
%out: bf16[6, 8] = aten.squeeze.dim(%bm_dn, -1)
%wf: bf16[6, 1] = aten.reshape.default(%weights, [-1, 1])
%weighted: bf16[6, 8] = aten.mul.Tensor(%out, %wf)
%v: bf16[2, 3, 8] = aten.view.default(%weighted, [2, 3, 8])
%res: bf16[2, 8] = aten.sum.dim_IntList(%v, [1])
return %res
`, 2)
		wantOps := []string{
			bf16IndexedMatvecWorkerOp, "aten.reshape.default",
			"aten.chunk.default", "aten.silu.default", "aten.mul.Tensor",
			"aten.reshape.default", bf16IndexedMatvecWorkerOp, "aten.reshape.default",
			"aten.reshape.default", "aten.mul.Tensor", "aten.view.default", "aten.sum.dim_IntList",
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
		// gate_up_proj lifts shared 2D x (slot 0) and 2D idx (slot 3) directly.
		if got.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 ||
			got.GetOps()[0].GetArgs()[1].GetValueSlot() != 1 ||
			got.GetOps()[0].GetArgs()[2].GetValueSlot() != 3 {
			t.Fatalf("gate_up_proj args = %v, want slots (0, 1, 3)", got.GetOps()[0].GetArgs())
		}
		// down_proj reshapes mid [6, 6] to 3D [2, 3, 6] and reuses 2D idx (slot 3).
		if got.GetOps()[6].GetArgs()[1].GetValueSlot() != 2 || got.GetOps()[6].GetArgs()[2].GetValueSlot() != 3 {
			t.Fatalf("down_proj args = %v, want weight=2 idx=3", got.GetOps()[6].GetArgs())
		}
	})

	t.Run("gemma4_index_select_int32_and_expand_broadcast", func(t *testing.T) {
		got := assertNamedRuleEquiv(t, bf16IndexedMatvecRuleName, `
%x: bf16[1, 8]
%w_gu: bf16[6, 12, 8]
%w_down: bf16[6, 8, 6]
%idx: i32[1, 4]
%x_u1: bf16[1, 1, 8] = aten.unsqueeze.default(%x, 1)
%x_exp: bf16[1, 4, 8] = aten.expand.default(%x_u1, [1, 4, 8])
%flat_x: bf16[4, 8] = aten.reshape.default(%x_exp, [4, 8])
%idx1d: i32[4] = aten.view.default(%idx, [4])
%w_gu_sel: bf16[4, 12, 8] = aten.index_select.default(%w_gu, 0, %idx1d)
%x_u: bf16[4, 8, 1] = aten.unsqueeze.default(%flat_x, -1)
%bm_gu: bf16[4, 12, 1] = aten.bmm.default(%w_gu_sel, %x_u)
%gu: bf16[4, 12] = aten.squeeze.dim(%bm_gu, -1)
%gate: bf16[4, 6], %up: bf16[4, 6] = aten.chunk.default(%gu, 2, -1)
%act: bf16[4, 6] = aten.gelu.default(%gate)
%mid: bf16[4, 6] = aten.mul.Tensor(%act, %up)
%w_dn_sel: bf16[4, 8, 6] = aten.index_select.default(%w_down, 0, %idx1d)
%mid_u: bf16[4, 6, 1] = aten.unsqueeze.default(%mid, -1)
%bm_dn: bf16[4, 8, 1] = aten.bmm.default(%w_dn_sel, %mid_u)
%out2d: bf16[4, 8] = aten.squeeze.dim(%bm_dn, -1)
%out3d: bf16[1, 4, 8] = aten.view.default(%out2d, [1, 4, 8])
return %out3d
`, 2)
		wantOps := []string{
			bf16IndexedMatvecWorkerOp, "aten.reshape.default",
			"aten.chunk.default", "aten.gelu.default", "aten.mul.Tensor",
			"aten.reshape.default", bf16IndexedMatvecWorkerOp,
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
		if got.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 || got.GetOps()[0].GetArgs()[2].GetValueSlot() != 3 {
			t.Fatalf("gate_up_proj args = %v, want x=0 idx=3", got.GetOps()[0].GetArgs())
		}
	})

	t.Run("transposed_weight_and_direct_3d_input_and_unsqueezed_output", func(t *testing.T) {
		got := assertNamedRuleEquiv(t, bf16IndexedMatvecRuleName, `
%x3: bf16[2, 3, 8]
%w: bf16[6, 10, 8]
%idx: i64[2, 3]
%idx1d: i64[6] = aten.flatten.using_ints(%idx, 0, -1)
%w_sel: bf16[6, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%w_t: bf16[6, 8, 10] = aten.transpose.int(%w_sel, 1, 2)
%x_flat: bf16[6, 8] = aten.reshape.default(%x3, [6, 8])
%x_u1: bf16[6, 1, 8] = aten.unsqueeze.default(%x_flat, 1)
%bm: bf16[6, 1, 10] = aten.bmm.default(%x_u1, %w_t)
return %bm
`, 1)
		wantOps := []string{bf16IndexedMatvecWorkerOp, "aten.reshape.default"}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) ||
			got.GetOps()[0].GetArgs()[0].GetValueSlot() != 0 ||
			got.GetOps()[0].GetArgs()[1].GetValueSlot() != 1 ||
			got.GetOps()[0].GetArgs()[2].GetValueSlot() != 2 {
			t.Fatalf("ops = %v args = %v, want %v with slots (0, 1, 2)", opNamesOf(got), got.GetOps()[0].GetArgs(), wantOps)
		}
	})

	t.Run("squeezed_graph_output_uses_isolated_fresh_reshape", func(t *testing.T) {
		got := assertNamedRuleEquiv(t, bf16IndexedMatvecRuleName, `
%x: bf16[1, 8]
%w: bf16[6, 10, 8]
%idx: i64[1, 3]
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: bf16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[3, 10] = aten.squeeze.dim(%bm, -1)
return %out
`, 1)
		wantOps := []string{bf16IndexedMatvecWorkerOp, "aten.reshape.default"}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
	})
}

func TestRewriteBF16IndexedMatvec_DeviceGatingAndNegatives(t *testing.T) {
	valid := parseATenGraph(t, `
%x: bf16[1, 8]
%w: bf16[6, 10, 8]
%idx: i64[1, 3]
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: bf16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[3, 10] = aten.squeeze.dim(%bm, -1)
return %out
`)
	if got, summary := rewriteDefineFunctionForDevice(valid, "cuda:0"); len(summary) != 1 ||
		summary[0].GetRule() != bf16IndexedMatvecRuleName || summary[0].GetAppliedCount() != 1 ||
		got.GetOps()[0].GetOp() != bf16IndexedMatvecWorkerOp {
		t.Fatalf("cuda:0 summary=%v ops=%v", summary, opNamesOf(got))
	}
	for _, dev := range []string{"cpu", "tpu", "xla:0", ""} {
		if got, n := rewriteDefineFunction(valid, dev); n != 0 || got != valid {
			t.Fatalf("device %q rewrites=%d, want 0", dev, n)
		}
	}

	negatives := []struct {
		name string
		src  string
	}{
		{"fp16_dtype", `
%x: f16[1, 8]
%w: f16[6, 10, 8]
%idx: i64[1, 3]
%fx: f16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: f16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: f16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: f16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: f16[3, 10] = aten.squeeze.dim(%bm, -1)
return %out`},
		{"fp32_dtype", `
%x: f32[1, 8]
%w: f32[6, 10, 8]
%idx: i64[1, 3]
%fx: f32[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: f32[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: f32[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: f32[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: f32[3, 10] = aten.squeeze.dim(%bm, -1)
return %out`},
		{"mismatched_m_and_top_k", `
%x: bf16[2, 8]
%w: bf16[6, 10, 8]
%idx: i64[3, 2]
%fx: bf16[6, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[6] = aten.reshape.default(%idx, [6])
%ws: bf16[6, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[6, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[6, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[6, 10] = aten.squeeze.dim(%bm, -1)
return %out`},
		{"wrong_index_dtype", `
%x: bf16[1, 8]
%w: bf16[6, 10, 8]
%idx: bool[1, 3]
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: bool[3] = aten.reshape.default(%idx, [3])
%ws: bf16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[3, 10] = aten.squeeze.dim(%bm, -1)
return %out`},
		{"backward_untransposed_rhs", `
%x: bf16[4, 10]
%w: bf16[6, 10, 8]
%idx: i64[4]
%ws: bf16[4, 10, 8] = aten.index.Tensor(%w, [%idx])
%xu: bf16[4, 1, 10] = aten.unsqueeze.default(%x, 1)
%bm: bf16[4, 1, 8] = aten.bmm.default(%xu, %ws)
%out: bf16[4, 8] = aten.squeeze.dim(%bm, 1)
return %out`},
		{"aliased_weight_mutated", `
%x: bf16[1, 8]
%w: bf16[6, 10, 8]
%idx: i64[1, 3]
%wa: bf16[6, 10, 8] = aten.alias.default(%w)
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: bf16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[3, 10] = aten.squeeze.dim(%bm, -1)
%_m: bf16[6, 10, 8] = aten.add_.Tensor(%wa, %w)
return %out`},
		{"barrier_between_gather_and_bmm", `
%x: bf16[1, 8]
%w: bf16[6, 10, 8]
%idx: i64[1, 3]
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [3])
%ws: bf16[3, 10, 8] = aten.index.Tensor(%w, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%_m: bf16[1, 8] = aten.add_.Tensor(%x, %x)
%bm: bf16[3, 10, 1] = aten.bmm.default(%ws, %xu)
%out: bf16[3, 10] = aten.squeeze.dim(%bm, -1)
return %out`},
	}
	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.src)
			if got, n := rewriteDefineFunction(req, "cuda:0"); n != 0 || got != req {
				t.Fatalf("case %s unexpectedly matched: rewrites=%d ops=%v", tc.name, n, opNamesOf(got))
			}
		})
	}

	t.Run("does_not_steal_fp8_dequant_before_gather", func(t *testing.T) {
		b := newFP8Graph(testSlotMeta("bfloat16", 4, 256), testSlotMeta("float8_e4m3fn", 8, 128, 256), testSlotMeta("float32", 8, 1, 2), testSlotMeta("int64", 4))
		wAll := b.dequantDivisible(1, 2, []int64{8}, 128, 256, 128, 128, "bfloat16")
		wSel := b.emit("aten.index.Tensor", []*pb.OpArg{slotArg(wAll), seqArg(slotArg(3))}, nil, testSlotMeta("bfloat16", 4, 128, 256), 0)
		x3 := b.emit("aten.unsqueeze.default", []*pb.OpArg{slotArg(0), intArg(-1)}, nil, testSlotMeta("bfloat16", 4, 256, 1), 0)
		bm := b.emit("aten.bmm.default", []*pb.OpArg{slotArg(wSel), slotArg(x3)}, nil, testSlotMeta("bfloat16", 4, 128, 1), 1)
		out := b.emit("aten.squeeze.dim", []*pb.OpArg{slotArg(bm), intArg(-1)}, nil, testSlotMeta("bfloat16", 4, 128), 0)

		got, summary := rewriteDefineFunctionForDevice(b.build(out), "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fp8BlockIndexedMatvecRuleName ||
			len(got.GetOps()) != 1 || got.GetOps()[0].GetOp() != fp8BlockIndexedMatvecWorkerOp {
			t.Fatalf("FP8 graph stolen: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})
}

func TestRewriteBF16IndexedMatvec_WhileLoop(t *testing.T) {
	bodyReq := parseATenGraph(t, `
%step: i64[1]
%x: bf16[1, 8]
%limit: i64[1]
%idx: i64[1, 3]
%w_gu: bf16[6, 12, 8]
%w_dn: bf16[6, 8, 6]
%next_step: i64[1] = aten.add.Scalar(%step, 1)
%fx: bf16[3, 8] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[3] = aten.reshape.default(%idx, [-1])
%w_gu_sel: bf16[3, 12, 8] = aten.index.Tensor(%w_gu, [%idx1d])
%xu: bf16[3, 8, 1] = aten.unsqueeze.default(%fx, -1)
%bm_gu: bf16[3, 12, 1] = aten.bmm.default(%w_gu_sel, %xu)
%gu: bf16[3, 12] = aten.squeeze.dim(%bm_gu, -1)
%gate: bf16[3, 6], %up: bf16[3, 6] = aten.chunk.default(%gu, 2, -1)
%act: bf16[3, 6] = aten.silu.default(%gate)
%mid: bf16[3, 6] = aten.mul.Tensor(%act, %up)
%w_dn_sel: bf16[3, 8, 6] = aten.index.Tensor(%w_dn, [%idx1d])
%mid_u: bf16[3, 6, 1] = aten.unsqueeze.default(%mid, -1)
%bm_dn: bf16[3, 8, 1] = aten.bmm.default(%w_dn_sel, %mid_u)
%out: bf16[3, 8] = aten.squeeze.dim(%bm_dn, -1)
%v: bf16[1, 3, 8] = aten.view.default(%out, [1, 3, 8])
%next_x: bf16[1, 8] = aten.sum.dim_IntList(%v, [1])
return %next_step, %next_x
`)
	condSub := &pb.FunctionSubgraph{
		NumInputs: 6,
		Ops: []*pb.FunctionOp{
			{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
			{Op: "aten.squeeze.dim", Args: []*pb.OpArg{slotArg(6), intArg(0)}},
		},
		OutputSlots: []uint32{7},
		SlotMeta:    append(slices.Clone(bodyReq.GetSlotMeta()[:6]), testSlotMeta("bool", 1), testSlotMeta("bool")),
	}
	bodySub := &pb.FunctionSubgraph{
		NumInputs:   6,
		Ops:         bodyReq.GetOps(),
		OutputSlots: bodyReq.GetOutputSlots(),
		SlotMeta:    bodyReq.GetSlotMeta(),
	}
	outerMeta := append(slices.Clone(bodyReq.GetSlotMeta()[:6]), bodyReq.GetSlotMeta()[0], bodyReq.GetSlotMeta()[1])
	req := &pb.DefineFunctionRequest{
		SessionId:         "sess-bf16-while",
		Name:              "bf16_moe_while",
		NumInputs:         4,
		BoundInputHandles: []uint64{201, 202},
		Ops: []*pb.FunctionOp{
			{
				WhileLoop: &pb.WhileLoopOp{
					Cond:           condSub,
					Body:           bodySub,
					CarriedSlots:   []uint32{0, 1},
					InvariantSlots: []uint32{2, 3, 4, 5},
					MaxIterations:  32,
				},
			},
		},
		OutputSlots: []uint32{6, 7},
		SlotMeta:    outerMeta,
	}
	orig := proto.CloneOf(req)

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if !proto.Equal(req, orig) {
		t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
	}
	if len(summary) != 1 || summary[0].GetRule() != bf16IndexedMatvecRuleName || summary[0].GetAppliedCount() != 2 {
		t.Fatalf("summary = %v, want [{%s 2}]", summary, bf16IndexedMatvecRuleName)
	}
	gotBody := got.GetOps()[0].GetWhileLoop().GetBody()
	wantBodyOps := []string{
		"aten.add.Scalar",
		bf16IndexedMatvecWorkerOp, "aten.reshape.default",
		"aten.chunk.default", "aten.silu.default", "aten.mul.Tensor",
		"aten.reshape.default", bf16IndexedMatvecWorkerOp,
		"aten.sum.dim_IntList",
	}
	bodyOps := make([]string, len(gotBody.GetOps()))
	for i, op := range gotBody.GetOps() {
		bodyOps[i] = op.GetOp()
	}
	if !slices.Equal(bodyOps, wantBodyOps) {
		t.Fatalf("rewritten body ops = %v, want %v", bodyOps, wantBodyOps)
	}
	if unchanged, n := rewriteDefineFunction(req, "cpu"); n != 0 || unchanged != req {
		t.Fatalf("cpu while_loop rewrites = %d, want 0", n)
	}
	tpuGot, tpuSummary := rewriteDefineFunctionForDevice(req, "tpu")
	if slices.ContainsFunc(tpuSummary, func(r *pb.FunctionRewriteRuleInfo) bool { return r.GetRule() == bf16IndexedMatvecRuleName }) {
		t.Fatalf("tpu summary unexpectedly applied %s: %v", bf16IndexedMatvecRuleName, tpuSummary)
	}
	if wl := tpuGot.GetOps()[0].GetWhileLoop(); wl != nil &&
		slices.ContainsFunc(wl.GetBody().GetOps(), func(op *pb.FunctionOp) bool { return op.GetOp() == bf16IndexedMatvecWorkerOp }) {
		t.Fatalf("tpu while_loop body unexpectedly contains %s", bf16IndexedMatvecWorkerOp)
	}
}
