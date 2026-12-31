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
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const fp4LUTLiteral = "[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]"

func fp4UnpackDSL(p, w, s, idx1d string, rows, n, k int) string {
	kHalf, nBlk := k/2, k/32
	return fmt.Sprintf(`
%%%[1]sws: i8[%[5]d, %[6]d, %[8]d] = aten.index.Tensor(%[2]s, [%[4]s])
%%%[1]sss: e8m0[%[5]d, %[6]d, %[9]d] = aten.index.Tensor(%[3]s, [%[4]s])
%%%[1]sb: u8[%[5]d, %[6]d, %[8]d] = aten.view.dtype(%%%[1]sws, u8)
%%%[1]slut: bf16[16] = aten.tensor.default(%[10]s, dtype=bf16)
%%%[1]slm: u8[%[5]d, %[6]d, %[8]d] = aten.bitwise_and.Scalar(%%%[1]sb, 15)
%%%[1]sli: i64[%[5]d, %[6]d, %[8]d] = aten.to.dtype(%%%[1]slm, i64)
%%%[1]slo: bf16[%[5]d, %[6]d, %[8]d] = aten.index.Tensor(%%%[1]slut, [%%%[1]sli])
%%%[1]shs: u8[%[5]d, %[6]d, %[8]d] = aten.bitwise_right_shift.Scalar(%%%[1]sb, 4)
%%%[1]shm: u8[%[5]d, %[6]d, %[8]d] = aten.bitwise_and.Scalar(%%%[1]shs, 15)
%%%[1]shi: i64[%[5]d, %[6]d, %[8]d] = aten.to.dtype(%%%[1]shm, i64)
%%%[1]sh: bf16[%[5]d, %[6]d, %[8]d] = aten.index.Tensor(%%%[1]slut, [%%%[1]shi])
%%%[1]sstk: bf16[%[5]d, %[6]d, %[8]d, 2] = aten.stack.default([%%%[1]slo, %%%[1]sh], -1)
%%%[1]svals: bf16[%[5]d, %[6]d, %[7]d] = aten.flatten.using_ints(%%%[1]sstk, -2)
%%%[1]sv4: bf16[%[5]d, %[6]d, %[9]d, 32] = aten.reshape.default(%%%[1]svals, [%[5]d, %[6]d, %[9]d, 32])
%%%[1]ssc: bf16[%[5]d, %[6]d, %[9]d] = aten.to.dtype(%%%[1]sss, bf16)
%%%[1]ss4: bf16[%[5]d, %[6]d, %[9]d, 1] = aten.unsqueeze.default(%%%[1]ssc, -1)
%%%[1]smul: bf16[%[5]d, %[6]d, %[9]d, 32] = aten.mul.Tensor(%%%[1]sv4, %%%[1]ss4)
%%%[1]swd: bf16[%[5]d, %[6]d, %[7]d] = aten.flatten.using_ints(%%%[1]smul, -2)`,
		p, w, s, idx1d, rows, n, k, kHalf, nBlk, fp4LUTLiteral)
}

func fp4SingleProjDSL(replacements ...string) string {
	src := `
%x: bf16[2, 64]
%w: i8[8, 16, 32]
%s: e8m0[8, 16, 2]
%idx: i64[2, 3]
%fx: bf16[6, 64] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[6] = aten.reshape.default(%idx, [-1])` +
		fp4UnpackDSL("p_", "%w", "%s", "%idx1d", 6, 16, 64) + `
%xu: bf16[6, 64, 1] = aten.unsqueeze.default(%fx, -1)
%bm: bf16[6, 16, 1] = aten.bmm.default(%p_wd, %xu)
%out: bf16[6, 16] = aten.squeeze.dim(%bm, -1)
return %out
`
	for i := 0; i+1 < len(replacements); i += 2 {
		src = strings.ReplaceAll(src, replacements[i], replacements[i+1])
	}
	return src
}

func TestRewriteFP4IndexedMatvec_DeepSeekV41Patterns(t *testing.T) {
	t.Run("2d_gate_up_and_3d_down_proj_int8_e8m0", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[2, 64]
%w_gu: i8[8, 64, 32]
%s_gu: e8m0[8, 64, 2]
%w_dn: i8[8, 64, 16]
%s_dn: e8m0[8, 64, 1]
%idx: i64[2, 3]
%fx: bf16[6, 64] = aten.repeat_interleave.self_int(%x, 3, 0)
%idx1d: i64[6] = aten.reshape.default(%idx, [-1])`+
			fp4UnpackDSL("g_", "%w_gu", "%s_gu", "%idx1d", 6, 64, 64)+`
%xu: bf16[6, 64, 1] = aten.unsqueeze.default(%fx, -1)
%bm1: bf16[6, 64, 1] = aten.bmm.default(%g_wd, %xu)
%gu: bf16[6, 64] = aten.squeeze.dim(%bm1, -1)
%gate: bf16[6, 32], %up: bf16[6, 32] = aten.chunk.default(%gu, 2, -1)
%act: bf16[6, 32] = aten.silu.default(%gate)
%mid: bf16[6, 32] = aten.mul.Tensor(%act, %up)
%mid3: bf16[2, 3, 32] = aten.view.default(%mid, [2, 3, 32])
%midf: bf16[6, 32] = aten.reshape.default(%mid3, [6, 32])`+
			fp4UnpackDSL("d_", "%w_dn", "%s_dn", "%idx1d", 6, 64, 32)+`
%mu: bf16[6, 32, 1] = aten.unsqueeze.default(%midf, -1)
%bm2: bf16[6, 64, 1] = aten.bmm.default(%d_wd, %mu)
%out2: bf16[6, 64] = aten.squeeze.dim(%bm2, -1)
%out3: bf16[2, 3, 64] = aten.view.default(%out2, [2, 3, 64])
return %out3`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 2 ||
			summary[0].GetRule() != fp4IndexedMatvecRuleName || summary[0].GetAppliedCount() != 2 ||
			summary[1].GetRule() != fp4IndexedMatvecSwiGLURuleName || summary[1].GetAppliedCount() != 1 {
			t.Fatalf("summary = %v, want [{%s 2}, {%s 1}]", summary, fp4IndexedMatvecRuleName, fp4IndexedMatvecSwiGLURuleName)
		}
		wantOps := []string{
			fp4IndexedMatvecSwiGLUWorkerOp,
			fp4IndexedMatvecWorkerOp,
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
		if a := got.GetOps()[0].GetArgs(); len(a) != 5 || a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 5 || a[4].GetFloatVal() != 0.0 {
			t.Fatalf("gate_up args = %v, want slots (0, 1, 2, 5, 0.0)", a)
		}
		if a := got.GetOps()[1].GetArgs(); len(a) != 4 || a[1].GetValueSlot() != 3 || a[2].GetValueSlot() != 4 || a[3].GetValueSlot() != 5 {
			t.Fatalf("down_proj args = %v, want w=3 s=4 idx=5", a)
		}
	})

	t.Run("uint8_f32_scale_transposed_and_dequant_before_gather", func(t *testing.T) {
		req := parseATenGraph(t, `
%x3: bf16[2, 3, 64]
%w: u8[8, 16, 32]
%s: f32[8, 16, 2]
%idx: i32[2, 3]
%idx1d: i32[6] = aten.flatten.using_ints(%idx, 0, -1)
%lut: f32[16] = aten.new_tensor.default(%w, `+fp4LUTLiteral+`, dtype=f32)
%lm: u8[8, 16, 32] = aten.bitwise_and.Scalar(%w, 15)
%li: i64[8, 16, 32] = aten.to.dtype(%lm, i64)
%lo: f32[8, 16, 32] = aten.index.Tensor(%lut, [%li])
%hs: u8[8, 16, 32] = aten.bitwise_right_shift.Scalar(%w, 4)
%hi: i64[8, 16, 32] = aten.to.dtype(%hs, i64)
%h: f32[8, 16, 32] = aten.index.Tensor(%lut, [%hi])
%stk: f32[8, 16, 32, 2] = aten.stack.default([%lo, %h], -1)
%v4: f32[8, 16, 2, 32] = aten.reshape.default(%stk, [8, 16, 2, 32])
%s4: f32[8, 16, 2, 1] = aten.unsqueeze.default(%s, -1)
%se: f32[8, 16, 2, 32] = aten.expand.default(%s4, [8, 16, 2, 32])
%mul: f32[8, 16, 2, 32] = aten.mul.Tensor(%se, %v4)
%w32: f32[8, 16, 64] = aten.flatten.using_ints(%mul, -2)
%wbf: bf16[8, 16, 64] = aten.to.dtype(%w32, bf16)
%ws: bf16[6, 16, 64] = aten.index_select.default(%wbf, 0, %idx1d)
%wt: bf16[6, 64, 16] = aten.transpose.int(%ws, 1, 2)
%xf: bf16[6, 64] = aten.reshape.default(%x3, [6, 64])
%xu: bf16[6, 1, 64] = aten.unsqueeze.default(%xf, 1)
%bm: bf16[6, 1, 16] = aten.bmm.default(%xu, %wt)
return %bm`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fp4IndexedMatvecRuleName || !slices.Equal(opNamesOf(got), []string{fp4IndexedMatvecWorkerOp, "aten.reshape.default"}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		if a := got.GetOps()[0].GetArgs(); a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 3 {
			t.Fatalf("args = %v, want slots (0, 1, 2, 3)", a)
		}
	})
}

func TestRewriteFP4IndexedMatvec_DeviceGatingWhileLoopAndNegatives(t *testing.T) {
	valid := parseATenGraph(t, fp4SingleProjDSL())
	if got, summary := rewriteDefineFunctionForDevice(valid, "cuda:0"); len(summary) != 1 ||
		summary[0].GetRule() != fp4IndexedMatvecRuleName || got.GetOps()[0].GetOp() != fp4IndexedMatvecWorkerOp {
		t.Fatalf("cuda:0 summary=%v ops=%v", summary, opNamesOf(got))
	}
	for _, dev := range []string{"cpu", "tpu", "xla:0", "mps", ""} {
		if got, n := rewriteDefineFunction(valid, dev); n != 0 || got != valid {
			t.Fatalf("device %q rewrites=%d, want 0", dev, n)
		}
	}

	loopReq := &pb.DefineFunctionRequest{
		NumInputs: 4,
		SlotMeta:  append(slices.Clone(valid.GetSlotMeta()[:4]), testSlotMeta("bfloat16", 6, 16)),
		Ops: []*pb.FunctionOp{{
			UnpackOutputs: 1,
			WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{0}, InvariantSlots: []uint32{1, 2, 3},
				Cond: &pb.FunctionSubgraph{
					NumInputs: 4, SlotMeta: append(slices.Clone(valid.GetSlotMeta()[:4]), testSlotMeta("bool")),
					Ops: []*pb.FunctionOp{{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg(nil), boolArg(true)}}}, OutputSlots: []uint32{4},
				},
				Body: &pb.FunctionSubgraph{
					NumInputs: valid.GetNumInputs(), SlotMeta: valid.GetSlotMeta(),
					Ops: valid.GetOps(), OutputSlots: valid.GetOutputSlots(),
				},
			},
		}},
		OutputSlots: []uint32{4},
	}
	origLoop := proto.CloneOf(loopReq)
	gotLoop, summary := rewriteDefineFunctionForDevice(loopReq, "cuda:0")
	if !proto.Equal(loopReq, origLoop) {
		t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
	}
	hasFP4 := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == fp4IndexedMatvecWorkerOp })
	}
	if len(summary) != 1 || summary[0].GetRule() != fp4IndexedMatvecRuleName || !hasFP4(gotLoop.GetOps()[0].GetWhileLoop().GetBody().GetOps()) {
		t.Fatalf("cuda while_loop summary=%v", summary)
	}
	for _, dev := range []string{"cpu", "tpu", "mps"} {
		if gotNo, devSummary := rewriteDefineFunctionForDevice(loopReq, dev); hasFP4(gotNo.GetOps()[0].GetWhileLoop().GetBody().GetOps()) ||
			slices.ContainsFunc(devSummary, func(r *pb.FunctionRewriteRuleInfo) bool { return r.GetRule() == fp4IndexedMatvecRuleName }) {
			t.Fatalf("%s while_loop unexpectedly applied %s", dev, fp4IndexedMatvecRuleName)
		}
	}

	negatives := []struct{ name, src string }{
		{"wrong_lut_entry", fp4SingleProjDSL("6.0,", "5.0,")},
		{"opaque_lut_input", strings.Replace("%p_lut: bf16[16]\n"+fp4SingleProjDSL(), "%p_lut: bf16[16] = aten.tensor.default("+fp4LUTLiteral+", dtype=bf16)\n", "", 1)},
		{"swapped_nibble_order", fp4SingleProjDSL("[%p_lo, %p_h]", "[%p_h, %p_lo]")},
		{"wrong_shift_amount", fp4SingleProjDSL("aten.bitwise_right_shift.Scalar(%p_b, 4)", "aten.bitwise_right_shift.Scalar(%p_b, 3)")},
		{"wrong_nibble_mask", fp4SingleProjDSL("aten.bitwise_and.Scalar(%p_b, 15)", "aten.bitwise_and.Scalar(%p_b, 7)")},
		{"fp16_activation", fp4SingleProjDSL("bf16", "f16")},
		{"fp16_scale", fp4SingleProjDSL("e8m0", "f16")},
		{"fp8_scale", fp4SingleProjDSL("e8m0", "fp8")},
		{"mutated_weight_bank", strings.Replace(fp4SingleProjDSL(), "return %out", "%mut: i8[8, 16, 32] = aten.copy_.default(%w, %w)\nreturn %out", 1)},
		{"mutated_scale_bank", strings.Replace(fp4SingleProjDSL(), "return %out", "%mut: e8m0[8, 16, 2] = aten.copy_.default(%s, %s)\nreturn %out", 1)},
		{"mismatched_gather_indices", strings.Replace(fp4SingleProjDSL(), "%p_ss: e8m0[6, 16, 2] = aten.index.Tensor(%s, [%idx1d])", "%idx2: i64[6] = aten.add.Scalar(%idx1d, 0)\n%p_ss: e8m0[6, 16, 2] = aten.index.Tensor(%s, [%idx2])", 1)},
	}
	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			if got, summary := rewriteDefineFunctionForDevice(parseATenGraph(t, tc.src), "cuda:0"); len(summary) != 0 || hasFP4(got.GetOps()) {
				t.Fatalf("%s unexpectedly rewrote: summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}
