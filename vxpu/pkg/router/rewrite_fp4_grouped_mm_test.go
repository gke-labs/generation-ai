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

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func fp4GroupedDequantDSL(p, w, s, wDtype, sDtype, xDtype string, e, n, k, blockSize int) string {
	kHalf, nBlk := k/2, k/blockSize
	workDtype := "f32"
	if xDtype == "bf16" && sDtype == "e8m0" {
		workDtype = "bf16"
	}
	var b strings.Builder
	bSlot := w
	if wDtype == "i8" {
		fmt.Fprintf(&b, "%%%sb: u8[%d, %d, %d] = aten.view.dtype(%s, u8)\n", p, e, n, kHalf, w)
		bSlot = "%" + p + "b"
	}
	fmt.Fprintf(&b, `%%%[1]slut: %[2]s[16] = aten.tensor.default(%[9]s, dtype=%[2]s)
%%%[1]slm: u8[%[4]d, %[5]d, %[7]d] = aten.bitwise_and.Scalar(%[3]s, 15)
%%%[1]sli: i64[%[4]d, %[5]d, %[7]d] = aten.to.dtype(%%%[1]slm, i64)
%%%[1]slo: %[2]s[%[4]d, %[5]d, %[7]d] = aten.index.Tensor(%%%[1]slut, [%%%[1]sli])
%%%[1]shs: u8[%[4]d, %[5]d, %[7]d] = aten.bitwise_right_shift.Scalar(%[3]s, 4)
%%%[1]shm: u8[%[4]d, %[5]d, %[7]d] = aten.bitwise_and.Scalar(%%%[1]shs, 15)
%%%[1]shi: i64[%[4]d, %[5]d, %[7]d] = aten.to.dtype(%%%[1]shm, i64)
%%%[1]sh: %[2]s[%[4]d, %[5]d, %[7]d] = aten.index.Tensor(%%%[1]slut, [%%%[1]shi])
%%%[1]sstk: %[2]s[%[4]d, %[5]d, %[7]d, 2] = aten.stack.default([%%%[1]slo, %%%[1]sh], -1)
%%%[1]svals: %[2]s[%[4]d, %[5]d, %[6]d] = aten.flatten.using_ints(%%%[1]sstk, -2)
%%%[1]sv4: %[2]s[%[4]d, %[5]d, %[8]d, %[10]d] = aten.reshape.default(%%%[1]svals, [%[4]d, %[5]d, %[8]d, %[10]d])
`, p, workDtype, bSlot, e, n, k, kHalf, nBlk, fp4LUTLiteral, blockSize)
	sSlot := s
	if sDtype != workDtype {
		fmt.Fprintf(&b, "%%%ssc: %s[%d, %d, %d] = aten.to.dtype(%s, %s)\n", p, workDtype, e, n, nBlk, s, workDtype)
		sSlot = "%" + p + "sc"
	}
	fmt.Fprintf(&b, `%%%[1]ss4: %[2]s[%[4]d, %[5]d, %[7]d, 1] = aten.unsqueeze.default(%[3]s, -1)
%%%[1]smul: %[2]s[%[4]d, %[5]d, %[7]d, %[8]d] = aten.mul.Tensor(%%%[1]sv4, %%%[1]ss4)
%%%[1]swd_work: %[2]s[%[4]d, %[5]d, %[6]d] = aten.flatten.using_ints(%%%[1]smul, -2)
`, p, workDtype, sSlot, e, n, k, nBlk, blockSize)
	if workDtype != xDtype {
		fmt.Fprintf(&b, "%%%swd: %s[%d, %d, %d] = aten.to.dtype(%%%swd_work, %s)\n", p, xDtype, e, n, k, p, xDtype)
	} else {
		fmt.Fprintf(&b, "%%%swd: %s[%d, %d, %d] = aten.alias.default(%%%swd_work)\n", p, xDtype, e, n, k, p)
	}
	return b.String()
}

func fp4GroupedSingleProjDSL(xDtype, wDtype, sDtype string, m, e, n, k, blockSize int, replacements ...string) string {
	src := fmt.Sprintf(`
%%x: %[1]s[%[4]d, %[7]d]
%%w: %[2]s[%[5]d, %[6]d, %[8]d]
%%s: %[3]s[%[5]d, %[6]d, %[9]d]
%%offs: i32[%[5]d]
`, xDtype, wDtype, sDtype, m, e, n, k, k/2, k/blockSize) +
		fp4GroupedDequantDSL("p_", "%w", "%s", wDtype, sDtype, xDtype, e, n, k, blockSize) +
		fmt.Sprintf(`%%wt: %[1]s[%[2]d, %[4]d, %[3]d] = aten.transpose.int(%%p_wd, 1, 2)
%%out: %[1]s[%[5]d, %[3]d] = aten._grouped_mm.default(%%x, %%wt, offs=%%offs)
return %%out
`, xDtype, e, n, k, m)
	for i := 0; i+1 < len(replacements); i += 2 {
		src = strings.ReplaceAll(src, replacements[i], replacements[i+1])
	}
	return src
}

func TestRewriteFP4GroupedMM_PositiveAndDCE(t *testing.T) {
	dtypeMatrix := []struct {
		name      string
		xDtype    string
		wDtype    string
		sDtype    string
		m         int
		blockSize int
	}{
		{"bf16_i8_e8m0", "bf16", "i8", "e8m0", 16, 32},
		{"bf16_u8_e8m0", "bf16", "u8", "e8m0", 16, 32},
		{"bf16_u8_f32", "bf16", "u8", "f32", 16, 32},
		{"bf16_i8_f32", "bf16", "i8", "f32", 16, 16},
		{"bf16_u8_bf16", "bf16", "u8", "bf16", 16, 32},
		{"bf16_i8_bf16", "bf16", "i8", "bf16", 16, 32},
		{"f16_u8_e8m0", "f16", "u8", "e8m0", 16, 32},
		{"f16_i8_e8m0", "f16", "i8", "e8m0", 16, 32},
		{"f16_u8_f32", "f16", "u8", "f32", 16, 32},
		{"f16_i8_bf16", "f16", "i8", "bf16", 16, 32},
		{"bf16_u8_e8m0_zero_tokens", "bf16", "u8", "e8m0", 0, 32},
	}
	for _, tc := range dtypeMatrix {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, fp4GroupedSingleProjDSL(tc.xDtype, tc.wDtype, tc.sDtype, tc.m, 8, 16, 64, tc.blockSize))
			orig := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if !proto.Equal(req, orig) {
				t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
			}
			if len(summary) != 1 || summary[0].GetRule() != fp4GroupedMMRuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("summary = %v, want [{%s 1}]", summary, fp4GroupedMMRuleName)
			}
			// Every dequant op, LUT constant, cast, and transpose must be dead-code eliminated.
			if gotOps := opNamesOf(got); !slices.Equal(gotOps, []string{fp4GroupedMMWorkerOp}) {
				t.Fatalf("ops = %v, want [%s]", gotOps, fp4GroupedMMWorkerOp)
			}
			if a := got.GetOps()[0].GetArgs(); len(a) != 4 ||
				a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 3 {
				t.Fatalf("args = %v, want slots (0, 1, 2, 3)", a)
			}
		})
	}

	t.Run("permute_positional_offs_out_dtype_expand_and_lift_fresh", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: f16[12, 64]
%w: u8[4, 16, 32]
%s: f32[4, 16, 2]
%offs: i32[4]
%lut_raw: f32[16] = aten.new_tensor.default(%w, `+fp4LUTLiteral+`, dtype=f32)
%lut: f32[16] = aten.lift_fresh_copy.default(%lut_raw)
%lm: u8[4, 16, 32] = aten.bitwise_and.Scalar(%w, 15)
%li: i64[4, 16, 32] = aten._to_copy.default(%lm, dtype=i64)
%lo: f32[4, 16, 32] = aten.index.Tensor(%lut, [%li])
%hs: u8[4, 16, 32] = aten.__rshift__.Scalar(%w, 4)
%hi: i64[4, 16, 32] = aten._to_copy.default(%hs, dtype=i64)
%h: f32[4, 16, 32] = aten.index.Tensor(%lut, [%hi])
%stk: f32[4, 16, 32, 2] = aten.stack.default([%lo, %h], -1)
%v4: f32[4, 16, 2, 32] = aten.reshape.default(%stk, [4, 16, 2, 32])
%s4: f32[4, 16, 2, 1] = aten.unsqueeze.default(%s, -1)
%se: f32[4, 16, 2, 32] = aten.expand.default(%s4, [4, 16, 2, 32])
%mul: f32[4, 16, 2, 32] = aten.mul.Tensor(%se, %v4)
%w32: f32[4, 16, 64] = aten.flatten.using_ints(%mul, -2)
%wt32: f32[4, 64, 16] = aten.permute.default(%w32, [0, 2, 1])
%wt: f16[4, 64, 16] = aten._to_copy.default(%wt32, dtype=f16)
%out: f16[12, 16] = aten._grouped_mm.default(%x, %wt, %offs, none, f16)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fp4GroupedMMRuleName || !slices.Equal(opNamesOf(got), []string{fp4GroupedMMWorkerOp}) {
			t.Fatalf("summary=%v ops=%v", summary, opNamesOf(got))
		}
		if a := got.GetOps()[0].GetArgs(); len(a) != 4 ||
			a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 3 {
			t.Fatalf("args = %v, want slots (0, 1, 2, 3)", a)
		}
	})

	t.Run("moe_prefill_gate_up_and_down_proj", func(t *testing.T) {
		req := parseATenGraph(t, `
%x: bf16[24, 64]
%w_gu: i8[8, 64, 32]
%s_gu: e8m0[8, 64, 2]
%w_dn: i8[8, 64, 16]
%s_dn: e8m0[8, 64, 1]
%offs: i32[8]
`+fp4GroupedDequantDSL("g_", "%w_gu", "%s_gu", "i8", "e8m0", "bf16", 8, 64, 64, 32)+`
%wt_gu: bf16[8, 64, 64] = aten.transpose.int(%g_wd, 1, 2)
%gu: bf16[24, 64] = aten._grouped_mm.default(%x, %wt_gu, offs=%offs)
%gate: bf16[24, 32], %up: bf16[24, 32] = aten.chunk.default(%gu, 2, -1)
%act: bf16[24, 32] = aten.silu.default(%gate)
%mid: bf16[24, 32] = aten.mul.Tensor(%act, %up)
%mid_c: bf16[24, 32] = aten.contiguous.default(%mid)
`+fp4GroupedDequantDSL("d_", "%w_dn", "%s_dn", "i8", "e8m0", "bf16", 8, 64, 32, 32)+`
%wt_dn: bf16[8, 32, 64] = aten.transpose.int(%d_wd, 1, 2)
%out: bf16[24, 64] = aten._grouped_mm.default(%mid_c, %wt_dn, offs=%offs)
return %out`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fp4GroupedMMRuleName || summary[0].GetAppliedCount() != 2 {
			t.Fatalf("summary = %v, want [{%s 2}]", summary, fp4GroupedMMRuleName)
		}
		wantOps := []string{
			fp4GroupedMMWorkerOp,
			"aten.chunk.default", "aten.silu.default", "aten.mul.Tensor", "aten.contiguous.default",
			fp4GroupedMMWorkerOp,
		}
		if gotOps := opNamesOf(got); !slices.Equal(gotOps, wantOps) {
			t.Fatalf("ops = %v, want %v", gotOps, wantOps)
		}
		if a := got.GetOps()[0].GetArgs(); len(a) != 4 || a[0].GetValueSlot() != 0 || a[1].GetValueSlot() != 1 || a[2].GetValueSlot() != 2 || a[3].GetValueSlot() != 5 {
			t.Fatalf("gate_up args = %v, want slots (0, 1, 2, 5)", a)
		}
		if a := got.GetOps()[5].GetArgs(); len(a) != 4 || a[1].GetValueSlot() != 3 || a[2].GetValueSlot() != 4 || a[3].GetValueSlot() != 5 {
			t.Fatalf("down_proj args = %v, want w=3 s=4 offs=5", a)
		}
	})
}

func TestRewriteFP4GroupedMM_DeviceCatalogGatingAndWhileLoop(t *testing.T) {
	valid := parseATenGraph(t, fp4GroupedSingleProjDSL("bf16", "i8", "e8m0", 16, 8, 16, 64, 32))
	hasFP4Grouped := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == fp4GroupedMMWorkerOp })
	}

	if got, summary := rewriteDefineFunctionForDevice(valid, "cuda:0"); len(summary) != 1 ||
		summary[0].GetRule() != fp4GroupedMMRuleName || !hasFP4Grouped(got.GetOps()) {
		t.Fatalf("cuda:0 summary=%v ops=%v", summary, opNamesOf(got))
	}
	for _, dev := range []string{"cpu", "tpu", "xla:0", "mps", ""} {
		if got, n := rewriteDefineFunction(valid, dev); n != 0 || got != valid {
			t.Fatalf("device %q rewrites=%d, want 0", dev, n)
		}
	}

	// Catalog op absent on CUDA must prevent fusion.
	otherCatalog := &planpb.KernelCatalog{
		Bodies: []*planpb.KernelBody{{
			Op:      fp8BlockGroupedMMCatalogOp,
			Name:    "gpu_triton",
			Devices: []string{"cuda"},
		}},
	}
	if got, n := rewriteDefineFunctionWithCatalog(valid, "cuda:0", otherCatalog); n != 0 || got != valid {
		t.Fatalf("missing catalog op unexpectedly rewrote: n=%d ops=%v", n, opNamesOf(got))
	}

	loopReq := &pb.DefineFunctionRequest{
		NumInputs: 4,
		SlotMeta:  append(slices.Clone(valid.GetSlotMeta()[:4]), testSlotMeta("bfloat16", 16, 16)),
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
		t.Fatalf("rewriteDefineFunctionForDevice mutated caller while_loop request")
	}
	if len(summary) != 1 || summary[0].GetRule() != fp4GroupedMMRuleName || !hasFP4Grouped(gotLoop.GetOps()[0].GetWhileLoop().GetBody().GetOps()) {
		t.Fatalf("cuda while_loop summary=%v", summary)
	}
	for _, dev := range []string{"cpu", "tpu", "mps"} {
		if gotNo, devSummary := rewriteDefineFunctionForDevice(loopReq, dev); hasFP4Grouped(gotNo.GetOps()[0].GetWhileLoop().GetBody().GetOps()) ||
			slices.ContainsFunc(devSummary, func(r *pb.FunctionRewriteRuleInfo) bool { return r.GetRule() == fp4GroupedMMRuleName }) {
			t.Fatalf("%s while_loop unexpectedly applied %s", dev, fp4GroupedMMRuleName)
		}
	}
}

func TestRewriteFP4GroupedMM_NegativeGuards(t *testing.T) {
	base := func(replacements ...string) string {
		return fp4GroupedSingleProjDSL("bf16", "i8", "e8m0", 16, 8, 16, 64, 32, replacements...)
	}
	hasFP4Grouped := func(ops []*pb.FunctionOp) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == fp4GroupedMMWorkerOp })
	}

	negatives := []struct{ name, src string }{
		{"wrong_lut_entry", base("6.0,", "5.0,")},
		{"opaque_lut_input", strings.Replace("%p_lut: bf16[16]\n"+base(), "%p_lut: bf16[16] = aten.tensor.default("+fp4LUTLiteral+", dtype=bf16)\n", "", 1)},
		{"swapped_nibble_order", base("[%p_lo, %p_h]", "[%p_h, %p_lo]")},
		{"wrong_shift_amount", base("aten.bitwise_right_shift.Scalar(%p_b, 4)", "aten.bitwise_right_shift.Scalar(%p_b, 3)")},
		{"wrong_nibble_mask", base("aten.bitwise_and.Scalar(%p_b, 15)", "aten.bitwise_and.Scalar(%p_b, 7)")},
		{"untransposed_backward_weights", `
%x: bf16[16, 64]
%w: u8[8, 64, 8]
%s: e8m0[8, 64, 1]
%offs: i32[8]
` + fp4GroupedDequantDSL("p_", "%w", "%s", "u8", "e8m0", "bf16", 8, 64, 16, 16) + `
%out: bf16[16, 16] = aten._grouped_mm.default(%x, %p_wd, offs=%offs)
return %out`},
		{"wrong_transpose_dims", base("aten.transpose.int(%p_wd, 1, 2)", "aten.transpose.int(%p_wd, 0, 1)")},
		{"float32_activation", fp4GroupedSingleProjDSL("f32", "u8", "f32", 16, 8, 16, 64, 32)},
		{"int64_offs", base("%offs: i32[8]", "%offs: i64[8]")},
		{"offs_length_mismatch", base("%offs: i32[8]", "%offs: i32[7]")},
		{"non_none_bias", "%bias: bf16[8, 16]\n" + base("aten._grouped_mm.default(%x, %wt, offs=%offs)", "aten._grouped_mm.default(%x, %wt, %offs, %bias)")},
		{"mismatched_out_dtype", base("aten._grouped_mm.default(%x, %wt, offs=%offs)", "aten._grouped_mm.default(%x, %wt, offs=%offs, out_dtype=f32)")},
		{"non_matching_k_shape", base("%x: bf16[16, 64]", "%x: bf16[16, 32]")},
		{"non_matching_out_shape", base("%out: bf16[16, 16]", "%out: bf16[16, 32]")},
		{"mutated_weight_bank", strings.Replace(base(), "return %out", "%mut: i8[8, 16, 32] = aten.copy_.default(%w, %w)\nreturn %out", 1)},
		{"mutated_scale_bank", strings.Replace(base(), "return %out", "%mut: e8m0[8, 16, 2] = aten.copy_.default(%s, %s)\nreturn %out", 1)},
		{"barrier_between_dequant_and_grouped_mm", "%other: bf16[4]\n" + strings.Replace(base(), "%out: bf16[16, 16] =", "%bar: bf16[4] = aten.copy_.default(%other, %other)\n%out: bf16[16, 16] =", 1)},
	}
	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			if got, summary := rewriteDefineFunctionForDevice(parseATenGraph(t, tc.src), "cuda:0"); len(summary) != 0 || hasFP4Grouped(got.GetOps()) {
				t.Fatalf("%s unexpectedly rewrote: summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}

func TestRewriteFP4GroupedMM_WhileLoopInvariants(t *testing.T) {
	hasOp := func(ops []*pb.FunctionOp, name string) bool {
		return slices.ContainsFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == name })
	}

	t.Run("prefill_fuses_and_shards_tp_with_decode_while_loop", func(t *testing.T) {
		prefill := parseATenGraph(t, `%step: i64[]
%x_pre: bf16[8, 64]
%offs: i32[4]
%x_dec: bf16[1, 64]
%idx: i64[1, 2]
bound %w_gu: i8[4, 256, 32]
bound %s_gu: e8m0[4, 256, 2]
bound %w_dn: i8[4, 64, 64]
bound %s_dn: e8m0[4, 64, 4]
`+fp4GroupedDequantDSL("g_", "%w_gu", "%s_gu", "i8", "e8m0", "bf16", 4, 256, 64, 32)+`
%wt_gu: bf16[4, 64, 256] = aten.transpose.int(%g_wd, 1, 2)
%gu: bf16[8, 256] = aten._grouped_mm.default(%x_pre, %wt_gu, offs=%offs)
%gate: bf16[8, 128], %up: bf16[8, 128] = aten.chunk.default(%gu, 2, -1)
%act: bf16[8, 128] = aten.silu.default(%gate)
%mid: bf16[8, 128] = aten.mul.Tensor(%act, %up)
%mid_c: bf16[8, 128] = aten.contiguous.default(%mid)
`+fp4GroupedDequantDSL("d_", "%w_dn", "%s_dn", "i8", "e8m0", "bf16", 4, 64, 128, 32)+`
%wt_dn: bf16[4, 128, 64] = aten.transpose.int(%d_wd, 1, 2)
%out: bf16[8, 64] = aten._grouped_mm.default(%mid_c, %wt_dn, offs=%offs)
return %out`)
		decode := parseATenGraph(t, `%step: i64[]
%x_dec: bf16[1, 64]
%idx: i64[1, 2]
%w_gu: i8[4, 256, 32]
%s_gu: e8m0[4, 256, 2]
%w_dn: i8[4, 64, 64]
%s_dn: e8m0[4, 64, 4]
%step_next: i64[] = aten.add.Scalar(%step, 1)
%fx: bf16[2, 64] = aten.repeat_interleave.self_int(%x_dec, 2, 0)
%idx1d: i64[2] = aten.reshape.default(%idx, [-1])`+
			fp4UnpackDSL("g_", "%w_gu", "%s_gu", "%idx1d", 2, 256, 64)+`
%xu: bf16[2, 64, 1] = aten.unsqueeze.default(%fx, -1)
%bm1: bf16[2, 256, 1] = aten.bmm.default(%g_wd, %xu)
%gu: bf16[2, 256] = aten.squeeze.dim(%bm1, -1)
%gate: bf16[2, 128], %up: bf16[2, 128] = aten.chunk.default(%gu, 2, -1)
%act: bf16[2, 128] = aten.silu.default(%gate)
%mid: bf16[2, 128] = aten.mul.Tensor(%act, %up)
%mid3: bf16[1, 2, 128] = aten.view.default(%mid, [1, 2, 128])
%midf: bf16[2, 128] = aten.reshape.default(%mid3, [2, 128])`+
			fp4UnpackDSL("d_", "%w_dn", "%s_dn", "%idx1d", 2, 64, 128)+`
%mu: bf16[2, 128, 1] = aten.unsqueeze.default(%midf, -1)
%bm2: bf16[2, 64, 1] = aten.bmm.default(%d_wd, %mu)
%dn2: bf16[2, 64] = aten.squeeze.dim(%bm2, -1)
%dn3: bf16[1, 2, 64] = aten.view.default(%dn2, [1, 2, 64])
%dec_out: bf16[1, 64] = aten.sum.dim_IntList(%dn3, [1])
return %step_next, %dec_out`)

		wlOut := uint32(len(prefill.GetSlotMeta()))
		req := proto.CloneOf(prefill)
		req.Ops = append(req.Ops, &pb.FunctionOp{UnpackOutputs: 2, WhileLoop: &pb.WhileLoopOp{
			CarriedSlots: []uint32{0, 3}, InvariantSlots: []uint32{4, 5, 6, 7, 8},
			Cond: &pb.FunctionSubgraph{
				NumInputs: 7, SlotMeta: append(slices.Clone(decode.GetSlotMeta()[:7]), testSlotMeta("bool")),
				Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(2)}}}, OutputSlots: []uint32{7},
			},
			Body: &pb.FunctionSubgraph{NumInputs: 7, SlotMeta: decode.GetSlotMeta(), Ops: decode.GetOps(), OutputSlots: decode.GetOutputSlots()},
		}})
		req.SlotMeta = append(req.SlotMeta, proto.CloneOf(req.GetSlotMeta()[0]), proto.CloneOf(req.GetSlotMeta()[3]))
		req.OutputSlots = []uint32{prefill.GetOutputSlots()[0], wlOut + 1}

		got, summary := rewriteDefineFunctionWithRuleSummary(req, preTPFusionRules("cuda:0"))
		if ruleCount(summary, fp4GroupedMMRuleName) != 2 || ruleCount(summary, fp4IndexedMatvecRuleName) != 2 {
			t.Fatalf("summary = %v, want %s=2 and %s=2", summary, fp4GroupedMMRuleName, fp4IndexedMatvecRuleName)
		}
		plan, err := ShardDefineFunctionTP(got, 4)
		if err != nil {
			t.Fatalf("ShardDefineFunctionTP failed: %v", err)
		}
		rank0Ops := plan.RankRequests[0].GetOps()
		rank0Body := rank0Ops[len(rank0Ops)-1].GetWhileLoop().GetBody().GetOps()
		if plan.ShardedBlocks != 2 || !hasOp(rank0Ops, fp4GroupedMMWorkerOp) || !hasOp(rank0Ops, TPAllReduceSumOp) ||
			!hasOp(rank0Body, fp4IndexedMatvecWorkerOp) || !hasOp(rank0Body, TPAllReduceSumOp) {
			t.Fatalf("unexpected TP plan: blocks=%d outerOps=%v", plan.ShardedBlocks, opNamesOf(plan.RankRequests[0]))
		}
		wantShapes := [][]int64{{4, 64, 32}, {4, 64, 2}, {4, 64, 16}, {4, 64, 1}}
		for i, shape := range wantShapes {
			if ws := plan.WeightShards[i]; !ws.Sharded || !slices.Equal(ws.RankShapes[0], shape) {
				t.Fatalf("weight[%d] = %+v, want sharded shape %v", i, ws, shape)
			}
		}
	})

	t.Run("fail_closed_mutations_and_invalid_loops", func(t *testing.T) {
		makeStepLoop := func(inMeta []*pb.SlotMeta, carried, inv []uint32) *pb.WhileLoopOp {
			return &pb.WhileLoopOp{
				CarriedSlots: carried, InvariantSlots: inv,
				Cond: &pb.FunctionSubgraph{
					NumInputs: 4, SlotMeta: append(slices.Clone(inMeta), testSlotMeta("bool")),
					Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(2)}}}, OutputSlots: []uint32{4},
				},
				Body: &pb.FunctionSubgraph{
					NumInputs: 4, SlotMeta: append(slices.Clone(inMeta), testSlotMeta("int64")),
					Ops: []*pb.FunctionOp{{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}}, OutputSlots: []uint32{4},
				},
			}
		}
		buildLoopReq := func(mutate func(*pb.DefineFunctionRequest, *pb.WhileLoopOp)) *pb.DefineFunctionRequest {
			base := parseATenGraph(t, `%step: i64[]
%x: bf16[16, 64]
%w: i8[8, 16, 32]
%s: e8m0[8, 16, 2]
%offs: i32[8]
%idx: i64[1]
`+fp4GroupedDequantDSL("p_", "%w", "%s", "i8", "e8m0", "bf16", 8, 16, 64, 32)+`
%wt: bf16[8, 64, 16] = aten.transpose.int(%p_wd, 1, 2)
%out: bf16[16, 16] = aten._grouped_mm.default(%x, %wt, offs=%offs)
return %out`)
			inMeta := []*pb.SlotMeta{base.GetSlotMeta()[0], base.GetSlotMeta()[2], base.GetSlotMeta()[3], base.GetSlotMeta()[5]}
			wl := makeStepLoop(inMeta, []uint32{0}, []uint32{2, 3, 5})
			wlOut := uint32(len(base.GetSlotMeta()))
			base.Ops = append(base.Ops, &pb.FunctionOp{UnpackOutputs: 1, WhileLoop: wl})
			base.SlotMeta = append(base.SlotMeta, testSlotMeta("int64"))
			base.OutputSlots = []uint32{base.GetOutputSlots()[0], wlOut}
			if mutate != nil {
				mutate(base, wl)
			}
			return base
		}
		if got, sum := rewriteDefineFunctionForDevice(buildLoopReq(nil), "cuda:0"); ruleCount(sum, fp4GroupedMMRuleName) != 1 || !hasOp(got.GetOps(), fp4GroupedMMWorkerOp) {
			t.Fatalf("baseline read-only loop failed to fuse: summary=%v", sum)
		}
		cases := []struct {
			name   string
			mutate func(*pb.DefineFunctionRequest, *pb.WhileLoopOp)
		}{
			{"body_index_copy_mutates_weight", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{Op: "aten.index_copy_.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(0), opSlotArg(3), opSlotArg(1)}})
				wl.Body.SlotMeta = append(wl.Body.SlotMeta, proto.CloneOf(wl.Body.SlotMeta[1]))
			}},
			{"body_scatter_add_mutates_scale", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{Op: "aten.scatter_add_.default", Args: []*pb.OpArg{opSlotArg(2), intOpArg(0), opSlotArg(3), opSlotArg(2)}})
				wl.Body.SlotMeta = append(wl.Body.SlotMeta, proto.CloneOf(wl.Body.SlotMeta[2]))
			}},
			{"weight_as_carried_slot", func(req *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				wl.CarriedSlots, wl.InvariantSlots, wl.Body.OutputSlots = []uint32{0, 2}, []uint32{3, 5}, []uint32{4, 1}
				req.Ops[len(req.Ops)-1].UnpackOutputs = 2
				req.SlotMeta = append(req.SlotMeta, proto.CloneOf(req.SlotMeta[2]))
			}},
			{"cond_mutates_weight", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				wl.Cond.Ops = append(wl.Cond.Ops, &pb.FunctionOp{Op: "aten.zero_.default", Args: []*pb.OpArg{opSlotArg(1)}})
				wl.Cond.SlotMeta = append(wl.Cond.SlotMeta, proto.CloneOf(wl.Cond.SlotMeta[1]))
			}},
			{"body_returns_invariant_alias", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{opSlotArg(1)}})
				wl.Body.SlotMeta = append(wl.Body.SlotMeta, proto.CloneOf(wl.Body.SlotMeta[1]))
				wl.Body.OutputSlots = []uint32{5}
			}},
			{"invalid_body_missing_slot_meta", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) { wl.Body.SlotMeta = nil }},
			{"nested_depth_exceeds_limit", func(_ *pb.DefineFunctionRequest, wl *pb.WhileLoopOp) {
				for cur, i := wl, 0; i < maxSubgraphDepth; i++ {
					next := makeStepLoop(cur.Body.SlotMeta[:4], []uint32{0}, []uint32{1, 2, 3})
					cur.Body.Ops, cur = []*pb.FunctionOp{{UnpackOutputs: 1, WhileLoop: next}}, next
				}
			}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if got, sum := rewriteDefineFunctionForDevice(buildLoopReq(tc.mutate), "cuda:0"); ruleCount(sum, fp4GroupedMMRuleName) != 0 || hasOp(got.GetOps(), fp4GroupedMMWorkerOp) {
					t.Fatalf("%s unexpectedly fused %s: summary=%v", tc.name, fp4GroupedMMRuleName, sum)
				}
			})
		}
	})
}
