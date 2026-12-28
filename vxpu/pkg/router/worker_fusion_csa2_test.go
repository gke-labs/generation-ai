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
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

const csa2DecomposedCoreOps = `
	%rows_f: f32[{B}, {S}, {T}, {D}] = aten._to_copy.default(%rows, dtype=f32)
	%q_f: f32[{B}, {S}, {H}, {D}] = aten._to_copy.default(%q, dtype=f32)
	%q_u: f32[{B}, {S}, {H}, 1, {D}] = aten.unsqueeze.default(%q_f, 3)
	%q_p: f32[{B}, {S}, {H}, {D}, 1] = aten.permute.default(%q_u, [0, 1, 2, 4, 3])
	%q_3d: f32[{BS}, {H}, {D}] = aten.view.default(%q_p, [{BS}, {H}, {D}])
	%rk_u: f32[{B}, {S}, 1, {T}, {D}] = aten.unsqueeze.default(%rows_f, 2)
	%rk_p: f32[{B}, {S}, {D}, {T}, 1] = aten.permute.default(%rk_u, [0, 1, 4, 3, 2])
	%rk_c: f32[{B}, {S}, {D}, {T}, 1] = aten.clone.default(%rk_p, memory_format="contiguous_format")
	%rk_3d: f32[{BS}, {D}, {T}] = aten._unsafe_view.default(%rk_c, [{BS}, {D}, {T}])
	%sc_3d: f32[{BS}, {H}, {T}] = aten.bmm.default(%q_3d, %rk_3d)
	%sc_raw: f32[{B}, {S}, {H}, {T}] = aten.view.default(%sc_3d, [{B}, {S}, {H}, {T}])
	%sc_scaled: f32[{B}, {S}, {H}, {T}] = {MUL}(%sc_raw, {SC})
	%valid_u: bool[{B}, {S}, 1, {T}] = aten.unsqueeze.default(%valid, 2)
	%inv_mask: bool[{B}, {S}, 1, {T}] = {NOT}(%valid_u)
	%scores: f32[{B}, {S}, {H}, {T}] = aten.masked_fill.Scalar(%sc_scaled, %inv_mask, {FILL})
	%sink_f: f32[{H}] = aten._to_copy.default(%attn_sink, dtype=f32)
	%sink: f32[1, 1, {H}, 1] = aten.view.default(%sink_f, [1, 1, {H}, 1])
	%s_amax: f32[{B}, {S}, {H}, 1] = aten.amax.default(%scores, [-1], true)
	%smax: f32[{B}, {S}, {H}, 1] = aten.maximum.default(%s_amax, %sink)
	%s_shift: f32[{B}, {S}, {H}, {T}] = aten.sub.Tensor(%scores, %smax)
	%p: f32[{B}, {S}, {H}, {T}] = aten.exp.default(%s_shift)
	%p_sum: f32[{B}, {S}, {H}, 1] = aten.sum.dim_IntList(%p, [-1], true)
	%sink_shift: f32[{B}, {S}, {H}, 1] = aten.sub.Tensor(%sink, %smax)
	%sink_exp: f32[{B}, {S}, {H}, 1] = aten.exp.default(%sink_shift)
	%denom: f32[{B}, {S}, {H}, 1] = aten.add.Tensor(%p_sum, %sink_exp)
	%p_u: f32[{B}, {S}, {H}, 1, {T}] = aten.unsqueeze.default(%p, 3)
	%p_p: f32[{B}, {S}, {H}, {T}, 1] = aten.permute.default(%p_u, [0, 1, 2, 4, 3])
	%p_3d: f32[{BS}, {H}, {T}] = aten.view.default(%p_p, [{BS}, {H}, {T}])
	%rv_p1: f32[{B}, {S}, {D}, {T}] = aten.permute.default(%rows_f, [0, 1, 3, 2])
	%rv_u: f32[{B}, {S}, 1, {D}, {T}] = aten.unsqueeze.default(%rv_p1, 2)
	%rv_p2: f32[{B}, {S}, {T}, {D}, 1] = aten.permute.default(%rv_u, [0, 1, 4, 3, 2])
	%rv_3d: f32[{BS}, {T}, {D}] = aten.view.default(%rv_p2, [{BS}, {T}, {D}])
	%pv_3d: f32[{BS}, {H}, {D}] = aten.bmm.default(%p_3d, %rv_3d)
	%pv: f32[{B}, {S}, {H}, {D}] = aten.view.default(%pv_3d, [{B}, {S}, {H}, {D}])
	%o_f: f32[{B}, {S}, {H}, {D}] = aten.div.Tensor(%pv, %denom)
	%o: {OD}[{B}, {S}, {H}, {D}] = aten._to_copy.default(%o_f, dtype={OD})`

func formatCSA2Core(bsz, seq, heads, headDim, kvLen int, qDtype, rowsDtype, outDtype, mulOp, notOp, fillVal, scaleStr, header, tail string) string {
	i := strconv.Itoa
	if scaleStr == "" {
		scaleStr = fmt.Sprintf("%g", 1.0/math.Sqrt(float64(headDim)))
	}
	w := kvLen / 2
	return strings.NewReplacer(
		"{B}", i(bsz), "{S}", i(seq), "{BS}", i(bsz*seq), "{H}", i(heads),
		"{D}", i(headDim), "{T}", i(kvLen), "{W}", i(w), "{C}", i(kvLen-w),
		"{QD}", qDtype, "{RD}", rowsDtype, "{OD}", outDtype,
		"{MUL}", mulOp, "{NOT}", notOp, "{FILL}", fillVal, "{SC}", scaleStr,
	).Replace(header + csa2DecomposedCoreOps + "\n" + tail)
}

func TestRewriteCSA2Attention_WindowCompressedEinsumAndWhileLoop(t *testing.T) {
	stdHeader := `
		%q: {QD}[{B}, {S}, {H}, {D}]
		%rows: {RD}[{B}, {S}, {T}, {D}]
		%valid: bool[{B}, {S}, {T}]
		bound %attn_sink: f32[{H}]`

	t.Run("window_only_bf16_cuda_only", func(t *testing.T) {
		req := parseATenGraph(t, formatCSA2Core(1, 1, 16, 128, 64, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o"))
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != csa2AttentionRuleName || summary[0].GetAppliedCount() != 1 || !slices.Equal(opNamesOf(got), []string{csa2AttentionWorkerOp}) {
			t.Fatalf("cuda rewrite mismatch: summary=%v ops=%v", summary, opNamesOf(got))
		}
		fused := got.GetOps()[0]
		if len(fused.GetArgs()) != 5 || fused.GetArgs()[0].GetValueSlot() != 0 || fused.GetArgs()[1].GetValueSlot() != 1 ||
			fused.GetArgs()[2].GetValueSlot() != 2 || fused.GetArgs()[3].GetValueSlot() != 3 ||
			math.Abs(fused.GetArgs()[4].GetFloatVal()-1.0/math.Sqrt(128)) > 1e-6 ||
			!metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[0]], []int64{1, 1, 16, 128}, "bfloat16") {
			t.Fatalf("unexpected fused op %v meta %v", fused, got.GetSlotMeta()[got.GetOutputSlots()[0]])
		}
		for _, dev := range []string{"cpu", "tpu:0"} {
			if out, sum := rewriteDefineFunctionForDevice(req, dev); out != req || len(sum) != 0 {
				t.Fatalf("device %s unexpectedly rewrote CSA2: %v", dev, sum)
			}
		}
	})

	t.Run("compressed_fp16_mul_tensor_logical_not", func(t *testing.T) {
		compHeader := `
			%q: {QD}[{B}, {S}, {H}, {D}]
			%win_rows: {RD}[{B}, {S}, {W}, {D}]
			%comp_rows: {RD}[{B}, {S}, {C}, {D}]
			%win_valid: bool[{B}, {S}, {W}]
			%comp_valid: bool[{B}, {S}, {C}]
			bound %attn_sink: f32[{H}]
			%rows: {RD}[{B}, {S}, {T}, {D}] = aten.cat.default([%win_rows, %comp_rows], 2)
			%valid: bool[{B}, {S}, {T}] = aten.cat.default([%win_valid, %comp_valid], 2)`
		req := parseATenGraph(t, formatCSA2Core(2, 3, 8, 64, 128, "fp16", "fp16", "fp16", "aten.mul.Tensor", "aten.logical_not.default", "-inf", "", compHeader, "return %o"))
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		wantOps := []string{"aten.cat.default", "aten.cat.default", csa2AttentionWorkerOp}
		if len(summary) != 1 || summary[0].GetRule() != csa2AttentionRuleName || !slices.Equal(opNamesOf(got), wantOps) ||
			!metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[0]], []int64{2, 3, 8, 64}, "float16") {
			t.Fatalf("compressed rewrite mismatch: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})

	t.Run("direct_einsum_f32_no_trailing_cast", func(t *testing.T) {
		req := parseATenGraph(t, `
			%q: f32[1, 2, 4, 16]
			%rows: f32[1, 2, 8, 16]
			%valid: bool[1, 2, 8]
			bound %attn_sink: f32[4]
			%sc_raw: f32[1, 2, 4, 8] = aten.einsum.default("bmhd,bmtd->bmht", [%q, %rows])
			%sc_sc: f32[1, 2, 4, 8] = aten.mul.Tensor(%sc_raw, 0.25)
			%vu: bool[1, 2, 1, 8] = aten.unsqueeze.default(%valid, -2)
			%inv: bool[1, 2, 1, 8] = aten.logical_not.default(%vu)
			%scores: f32[1, 2, 4, 8] = aten.masked_fill.Scalar(%sc_sc, %inv, -inf)
			%sink: f32[1, 1, 4, 1] = aten.view.default(%attn_sink, [1, 1, 4, 1])
			%amax: f32[1, 2, 4, 1] = aten.amax.default(%scores, [-1], true)
			%smax: f32[1, 2, 4, 1] = aten.maximum.default(%sink, %amax)
			%s_shift: f32[1, 2, 4, 8] = aten.sub.Tensor(%scores, %smax)
			%p: f32[1, 2, 4, 8] = aten.exp.default(%s_shift)
			%p_sum: f32[1, 2, 4, 1] = aten.sum.dim_IntList(%p, [3], true)
			%sk_sh: f32[1, 2, 4, 1] = aten.sub.Tensor(%sink, %smax)
			%sk_ex: f32[1, 2, 4, 1] = aten.exp.default(%sk_sh)
			%denom: f32[1, 2, 4, 1] = aten.add.Tensor(%sk_ex, %p_sum)
			%pv: f32[1, 2, 4, 16] = aten.einsum.default("bmht,bmtd->bmhd", [%p, %rows])
			%o: f32[1, 2, 4, 16] = aten.div.Tensor(%pv, %denom)
			return %o`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != csa2AttentionRuleName || !slices.Equal(opNamesOf(got), []string{csa2AttentionWorkerOp}) {
			t.Fatalf("einsum rewrite failed: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})

	t.Run("while_loop_body_subgraph", func(t *testing.T) {
		bodyReq := parseATenGraph(t, formatCSA2Core(1, 1, 8, 32, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o"))
		loopReq := &pb.DefineFunctionRequest{
			NumInputs:         3,
			BoundInputHandles: []uint64{101},
			Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
				CarriedSlots:   []uint32{0},
				InvariantSlots: []uint32{1, 2, 3},
				Cond: &pb.FunctionSubgraph{
					NumInputs:   4,
					Ops:         []*pb.FunctionOp{{Op: "aten.gt.Scalar", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}},
					OutputSlots: []uint32{4},
					SlotMeta:    append(slices.Clone(bodyReq.GetSlotMeta()[:4]), &pb.SlotMeta{Dtype: "bool"}),
				},
				Body: &pb.FunctionSubgraph{
					NumInputs: 4, Ops: bodyReq.GetOps(), OutputSlots: bodyReq.GetOutputSlots(), SlotMeta: bodyReq.GetSlotMeta(),
				},
			}}},
			OutputSlots: []uint32{4},
			SlotMeta:    append(slices.Clone(bodyReq.GetSlotMeta()[:4]), proto.CloneOf(bodyReq.GetSlotMeta()[0])),
		}
		got, summary := rewriteDefineFunctionForDevice(loopReq, "cuda:0")
		bodyOps := got.GetOps()[0].GetWhileLoop().GetBody().GetOps()
		if len(summary) != 1 || summary[0].GetRule() != csa2AttentionRuleName || len(bodyOps) != 1 || bodyOps[0].GetOp() != csa2AttentionWorkerOp {
			t.Fatalf("while_loop cuda rewrite failed: summary=%v bodyOps=%v", summary, bodyOps)
		}
		if _, cpuSum := rewriteDefineFunctionForDevice(loopReq, "cpu"); slices.ContainsFunc(cpuSum, func(info *pb.FunctionRewriteRuleInfo) bool { return info.GetRule() == csa2AttentionRuleName }) {
			t.Fatalf("cpu while_loop unexpectedly applied %s: %v", csa2AttentionRuleName, cpuSum)
		}
	})
}

func TestTPSessionGroup_CSA2ShardAndFuse(t *testing.T) {
	header := `
		%qr: bf16[{BS}, 8]
		%rows: bf16[{B}, {S}, {T}, {D}]
		%valid: bool[{B}, {S}, {T}]
		bound %wq_b: bf16[256, 8]
		bound %attn_sink: f32[{H}]
		bound %wo_a: bf16[16, 64]
		bound %wo_b: bf16[8, 16]
		%wqb_t: bf16[8, 256] = aten.t.default(%wq_b)
		%q2: bf16[{BS}, 256] = aten.mm.default(%qr, %wqb_t)
		%q: bf16[{B}, {S}, {H}, {D}] = aten.reshape.default(%q2, [{B}, {S}, {H}, {D}])`
	tail := `
		%og: bf16[{B}, {S}, 4, 64] = aten.reshape.default(%o, [{B}, {S}, 4, 64])
		%woa3: bf16[4, 4, 64] = aten.view.default(%wo_a, [4, 4, 64])
		%proj: bf16[{B}, {S}, 4, 4] = aten.einsum.default("bsgd,grd->bsgr", [%og, %woa3])
		%flat: bf16[{BS}, 16] = aten.reshape.default(%proj, [{BS}, 16])
		%wob_t: bf16[16, 8] = aten.t.default(%wo_b)
		%out: bf16[{BS}, 8] = aten.mm.default(%flat, %wob_t)
		return %out`
	dsl := formatCSA2Core(1, 2, 16, 16, 32, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", header, tail)

	ctx := t.Context()
	for _, ws := range []int{2, 4} {
		t.Run(fmt.Sprintf("tp%d", ws), func(t *testing.T) {
			mocks, sessions := make([]*mockTPRank, ws), make([]TPRankSession, ws)
			for r := range ws {
				mocks[r] = newMockTPRank(fmt.Sprintf("csa2-%d-%d", ws, r), uint64((r+1)*100))
				sessions[r] = TPRankSession{Client: mocks[r], SessionID: mocks[r].sid}
			}
			group, err := NewTPSessionGroup(fmt.Sprintf("tp-csa2-%d", ws), sessions, "cuda:0", true)
			if err != nil {
				t.Fatalf("NewTPSessionGroup: %v", err)
			}
			put := func(dtype string, shape ...int64) uint64 {
				resp, err := group.PutTensor(ctx, &pb.PutTensorRequest{Shape: shape, Dtype: dtype})
				if err != nil {
					t.Fatalf("PutTensor(%v): %v", shape, err)
				}
				return resp.GetTensor().GetHandle()
			}
			req := parseATenGraph(t, dsl)
			req.Name = "csa2_tp"
			req.BoundInputHandles = []uint64{put("bfloat16", 256, 8), put("float32", 16), put("bfloat16", 16, 64), put("bfloat16", 8, 16)}
			defResp, err := group.DefineFunction(ctx, req)
			if err != nil {
				t.Fatalf("DefineFunction(tp=%d): %v", ws, err)
			}
			localH := int64(16 / ws)
			for r, m := range mocks {
				defined := m.funcs[group.functions[defResp.GetHandle()].rankHandles[r]]
				ops := opNamesOf(defined)
				fusedIdx, arIdx := slices.Index(ops, csa2AttentionWorkerOp), slices.Index(ops, TPAllReduceSumOp)
				if fusedIdx < 0 || arIdx < 0 || fusedIdx >= arIdx || slices.Contains(ops, "aten.bmm.default") {
					t.Fatalf("rank %d: unexpected ops=%v", r, ops)
				}
				fusedOp := defined.GetOps()[fusedIdx]
				if !metaMatches(defined.GetSlotMeta()[fusedOp.GetArgs()[0].GetValueSlot()], []int64{1, 2, localH, 16}, "bfloat16") ||
					!metaMatches(defined.GetSlotMeta()[fusedOp.GetArgs()[3].GetValueSlot()], []int64{localH}, "float32") {
					t.Fatalf("rank %d: unexpected fused metas for localH=%d", r, localH)
				}
			}
		})
	}
}

func TestRewriteCSA2Attention_NegativeGuards(t *testing.T) {
	stdHeader := `
		%q: {QD}[{B}, {S}, {H}, {D}]
		%rows: {RD}[{B}, {S}, {T}, {D}]
		%valid: bool[{B}, {S}, {T}]
		bound %attn_sink: f32[{H}]`
	base := formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o")

	cases := []struct {
		name string
		dsl  string
	}{
		{"non_neg_inf_fill", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-1e9", "", stdHeader, "return %o")},
		{"pos_inf_fill", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "inf", "", stdHeader, "return %o")},
		{"non_positive_scale", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "0.0", stdHeader, "return %o")},
		{"mismatched_q_rows_dtype", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "fp16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o")},
		{"head_dim_over_limit", formatCSA2Core(1, 1, 4, 320, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o")},
		{"external_use_scores", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o, %scores")},
		{"external_use_smax", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o, %smax")},
		{"external_use_div", formatCSA2Core(1, 1, 8, 16, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", stdHeader, "return %o, %o_f")},
		{"missing_mask_not", strings.Replace(base, "%inv_mask: bool[1, 1, 1, 16] = aten.bitwise_not.default(%valid_u)\n\t%scores: f32[1, 1, 8, 16] = aten.masked_fill.Scalar(%sc_scaled, %inv_mask, -inf)", "%scores: f32[1, 1, 8, 16] = aten.masked_fill.Scalar(%sc_scaled, %valid_u, -inf)", 1)},
		{"per_head_mask_shape", strings.Replace(strings.Replace(base, "%valid: bool[1, 1, 16]", "%valid: bool[1, 1, 8, 16]", 1), "%valid_u: bool[1, 1, 1, 16] = aten.unsqueeze.default(%valid, 2)\n\t%inv_mask: bool[1, 1, 1, 16] = aten.bitwise_not.default(%valid_u)", "%inv_mask: bool[1, 1, 8, 16] = aten.bitwise_not.default(%valid)", 1)},
		{"wrong_transpose_square_td", strings.Replace(base, "aten.permute.default(%rv_u, [0, 1, 4, 3, 2])", "aten.permute.default(%rv_u, [0, 1, 3, 4, 2])", 1)},
		{"reshape_alias_transposed_stride", strings.Replace(base,
			"%q_u: f32[1, 1, 8, 1, 16] = aten.unsqueeze.default(%q_f, 3)\n\t%q_p: f32[1, 1, 8, 16, 1] = aten.permute.default(%q_u, [0, 1, 2, 4, 3])\n\t%q_3d: f32[1, 8, 16] = aten.view.default(%q_p, [1, 8, 16])",
			"%q_3d: f32[1, 8, 16] = aten._reshape_alias.default(%q_f, [1, 8, 16], [128, 1, 8])", 1)},
		{"scalar_tensor_int64_dtype", strings.Replace(base,
			"%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Scalar(%sc_raw, 0.25)",
			"%sc_t: i64[] = aten.scalar_tensor.default(0.5, dtype=i64)\n\t%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Tensor(%sc_raw, %sc_t)", 1)},
		{"scalar_tensor_bool_dtype", strings.Replace(base,
			"%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Scalar(%sc_raw, 0.25)",
			"%sc_t: bool[] = aten.scalar_tensor.default(0.5, dtype=bool)\n\t%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Tensor(%sc_raw, %sc_t)", 1)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); got != req || len(sum) != 0 {
				t.Fatalf("%s unexpectedly rewrote: summary=%v ops=%v", tc.name, sum, opNamesOf(got))
			}
		})
	}

	t.Run("scalar_tensor_float32_vs_nil_meta", func(t *testing.T) {
		dsl := strings.Replace(base,
			"%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Scalar(%sc_raw, 0.25)",
			"%sc_t: f32[] = aten.scalar_tensor.default(0.25, dtype=f32)\n\t%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Tensor(%sc_raw, %sc_t)", 1)
		req := parseATenGraph(t, dsl)
		if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); len(sum) != 1 || !slices.Equal(opNamesOf(got), []string{csa2AttentionWorkerOp}) {
			t.Fatalf("float32 scalar_tensor failed to fuse: summary=%v ops=%v", sum, opNamesOf(got))
		}
		nilMetaReq := proto.CloneOf(req)
		stIdx := slices.IndexFunc(nilMetaReq.GetOps(), func(op *pb.FunctionOp) bool { return op.GetOp() == "aten.scalar_tensor.default" })
		scaleSlot := nilMetaReq.GetNumInputs() + uint32(len(nilMetaReq.GetBoundInputHandles())) + uint32(stIdx)
		nilMetaReq.SlotMeta[scaleSlot] = nil
		if got, sum := rewriteDefineFunctionForDevice(nilMetaReq, "cuda:0"); got != nilMetaReq || len(sum) != 0 {
			t.Fatalf("nil-meta scalar_tensor unexpectedly rewrote: summary=%v ops=%v", sum, opNamesOf(got))
		}
	})
}

func TestRewriteCSA2Attention_EinsumDecodeViewPermuteView(t *testing.T) {
	// Exact PyTorch b=1, s=1 torch.einsum lowering from DeepSeekV41Attention.
	decodeDSL := `
		%q: bf16[1, 1, 8, 64]
		%rows: bf16[1, 1, 16, 64]
		%valid: bool[1, 1, 16]
		bound %attn_sink: f32[8]
		%rows_f: f32[1, 1, 16, 64] = aten._to_copy.default(%rows, dtype=f32)
		%q_f: f32[1, 1, 8, 64] = aten._to_copy.default(%q, dtype=f32)
		%q_u: f32[1, 1, 8, 64, 1] = aten.unsqueeze.default(%q_f, 4)
		%q_p1: f32[1, 1, 8, 1, 64] = aten.permute.default(%q_u, [0, 1, 2, 4, 3])
		%q_p2: f32[8, 64, 1, 1, 1] = aten.permute.default(%q_p1, [2, 4, 0, 1, 3])
		%q_3d: f32[1, 8, 64] = aten.view.default(%q_p2, [1, 8, 64])
		%rk_u: f32[1, 1, 1, 16, 64] = aten.unsqueeze.default(%rows_f, 2)
		%rk_p: f32[64, 16, 1, 1, 1] = aten.permute.default(%rk_u, [4, 3, 0, 1, 2])
		%rk_c: f32[64, 16, 1, 1, 1] = aten.clone.default(%rk_p, memory_format="contiguous_format")
		%rk_3d: f32[1, 64, 16] = aten._unsafe_view.default(%rk_c, [1, 64, 16])
		%sc_3d: f32[1, 8, 16] = aten.bmm.default(%q_3d, %rk_3d)
		%sc_v1: f32[8, 1, 1, 1, 16] = aten.view.default(%sc_3d, [8, 1, 1, 1, 16])
		%sc_p: f32[1, 1, 8, 16, 1] = aten.permute.default(%sc_v1, [2, 3, 0, 4, 1])
		%sc_raw: f32[1, 1, 8, 16] = aten.view.default(%sc_p, [1, 1, 8, 16])
		%sc_scaled: f32[1, 1, 8, 16] = aten.mul.Scalar(%sc_raw, 0.125)
		%valid_u: bool[1, 1, 1, 16] = aten.unsqueeze.default(%valid, 2)
		%inv_mask: bool[1, 1, 1, 16] = aten.bitwise_not.default(%valid_u)
		%scores: f32[1, 1, 8, 16] = aten.masked_fill.Scalar(%sc_scaled, %inv_mask, -inf)
		%sink_f: f32[8] = aten._to_copy.default(%attn_sink, dtype=f32)
		%sink: f32[1, 1, 8, 1] = aten.view.default(%sink_f, [1, 1, 8, 1])
		%s_amax: f32[1, 1, 8, 1] = aten.amax.default(%scores, [-1], true)
		%smax: f32[1, 1, 8, 1] = aten.maximum.default(%s_amax, %sink)
		%s_shift: f32[1, 1, 8, 16] = aten.sub.Tensor(%scores, %smax)
		%p: f32[1, 1, 8, 16] = aten.exp.default(%s_shift)
		%p_sum: f32[1, 1, 8, 1] = aten.sum.dim_IntList(%p, [-1], true)
		%sink_shift: f32[1, 1, 8, 1] = aten.sub.Tensor(%sink, %smax)
		%sink_exp: f32[1, 1, 8, 1] = aten.exp.default(%sink_shift)
		%denom: f32[1, 1, 8, 1] = aten.add.Tensor(%p_sum, %sink_exp)
		%p_u: f32[1, 1, 8, 16, 1] = aten.unsqueeze.default(%p, 4)
		%p_p1: f32[1, 1, 8, 1, 16] = aten.permute.default(%p_u, [0, 1, 2, 4, 3])
		%p_p2: f32[8, 16, 1, 1, 1] = aten.permute.default(%p_p1, [2, 4, 0, 1, 3])
		%p_3d: f32[1, 8, 16] = aten.view.default(%p_p2, [1, 8, 16])
		%rv_u: f32[1, 1, 1, 16, 64] = aten.unsqueeze.default(%rows_f, 2)
		%rv_p: f32[16, 64, 1, 1, 1] = aten.permute.default(%rv_u, [3, 4, 0, 1, 2])
		%rv_3d: f32[1, 16, 64] = aten.view.default(%rv_p, [1, 16, 64])
		%pv_3d: f32[1, 8, 64] = aten.bmm.default(%p_3d, %rv_3d)
		%pv_v1: f32[8, 1, 1, 1, 64] = aten.view.default(%pv_3d, [8, 1, 1, 1, 64])
		%pv_p: f32[1, 1, 8, 64, 1] = aten.permute.default(%pv_v1, [2, 3, 0, 4, 1])
		%pv: f32[1, 1, 8, 64] = aten.view.default(%pv_p, [1, 1, 8, 64])
		%o_f: f32[1, 1, 8, 64] = aten.div.Tensor(%pv, %denom)
		%o: bf16[1, 1, 8, 64] = aten._to_copy.default(%o_f, dtype=bf16)
		return %o`

	t.Run("fuses_b1_s1_einsum_lowering", func(t *testing.T) {
		req := parseATenGraph(t, decodeDSL)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != csa2AttentionRuleName || summary[0].GetAppliedCount() != 1 ||
			!slices.Equal(opNamesOf(got), []string{csa2AttentionWorkerOp}) ||
			!metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[0]], []int64{1, 1, 8, 64}, "bfloat16") {
			t.Fatalf("b=1 s=1 decode rewrite mismatch: summary=%v ops=%v", summary, opNamesOf(got))
		}
	})

	b2Header := "%q: {QD}[{B}, {S}, {H}, {D}]\n%rows: {RD}[{B}, {S}, {T}, {D}]\n%valid: bool[{B}, {S}, {T}]\nbound %attn_sink: f32[{H}]\n"
	b2Base := formatCSA2Core(2, 1, 8, 64, 16, "bf16", "bf16", "bf16", "aten.mul.Scalar", "aten.bitwise_not.default", "-inf", "", b2Header, "return %o")
	unitSeqMoved := strings.Replace(b2Base,
		"%q_p: f32[2, 1, 8, 64, 1] = aten.permute.default(%q_u, [0, 1, 2, 4, 3])",
		"%q_p: f32[2, 8, 64, 1, 1] = aten.permute.default(%q_u, [0, 2, 4, 1, 3])", 1)
	if got, sum := rewriteDefineFunctionForDevice(parseATenGraph(t, unitSeqMoved), "cuda:0"); len(sum) != 1 || !slices.Equal(opNamesOf(got), []string{csa2AttentionWorkerOp}) {
		t.Fatalf("moving size-1 seq axis failed to fuse: summary=%v ops=%v", sum, opNamesOf(got))
	}

	negCases := []struct{ name, dsl string }{
		{"post_bmm_transpose", strings.Replace(decodeDSL,
			"%sc_p: f32[1, 1, 8, 16, 1] = aten.permute.default(%sc_v1, [2, 3, 0, 4, 1])",
			"%sc_p: f32[1, 1, 16, 8, 1] = aten.permute.default(%sc_v1, [2, 3, 4, 0, 1])", 1)},
		{"pre_bmm_transpose", strings.Replace(decodeDSL,
			"%q_p2: f32[8, 64, 1, 1, 1] = aten.permute.default(%q_p1, [2, 4, 0, 1, 3])",
			"%q_p2: f32[64, 8, 1, 1, 1] = aten.permute.default(%q_p1, [4, 2, 0, 1, 3])", 1)},
		{"non_unit_batch_reorder", strings.Replace(b2Base,
			"%q_p: f32[2, 1, 8, 64, 1] = aten.permute.default(%q_u, [0, 1, 2, 4, 3])",
			"%q_p: f32[8, 64, 2, 1, 1] = aten.permute.default(%q_u, [2, 4, 0, 1, 3])", 1)},
	}
	for _, tc := range negCases {
		t.Run("rejects_"+tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); got != req || len(sum) != 0 {
				t.Fatalf("%s unexpectedly fused: summary=%v ops=%v", tc.name, sum, opNamesOf(got))
			}
		})
	}
}
