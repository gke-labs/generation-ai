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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func moeRouterGateDSL(rows, h, e, k int64, scoring string, temp float64, norm bool, scale float64, extraRet string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%%x: bf16[%d, %d]\nbound %%w: bf16[%d, %d]\nbound %%bias: f32[%d]\n", rows, h, e, h, e)
	fmt.Fprintf(&b, "%%xf: f32[%d, %d] = aten._to_copy.default(%%x, dtype=f32)\n", rows, h)
	fmt.Fprintf(&b, "%%wf: f32[%d, %d] = aten._to_copy.default(%%w, dtype=f32)\n", e, h)
	fmt.Fprintf(&b, "%%wt: f32[%d, %d] = aten.t.default(%%wf)\n", h, e)
	fmt.Fprintf(&b, "%%logits: f32[%d, %d] = aten.mm.default(%%xf, %%wt)\n", rows, e)
	scaled := "%logits"
	if temp != 0 {
		fmt.Fprintf(&b, "%%scaled: f32[%d, %d] = aten.div.Scalar(%%logits, %g)\n", rows, e, temp)
		scaled = "%scaled"
	}
	switch scoring {
	case "sqrtsoftplus":
		fmt.Fprintf(&b, "%%sp: f32[%d, %d] = aten.softplus.default(%s)\n%%scores: f32[%d, %d] = aten.sqrt.default(%%sp)\n", rows, e, scaled, rows, e)
	case "sigmoid":
		fmt.Fprintf(&b, "%%scores: f32[%d, %d] = aten.sigmoid.default(%s)\n", rows, e, scaled)
	case "softmax":
		fmt.Fprintf(&b, "%%scores: f32[%d, %d] = aten._softmax.default(%s, -1, false)\n", rows, e, scaled)
	}
	fmt.Fprintf(&b, "%%biased: f32[%d, %d] = aten.add.Tensor(%%scores, %%bias)\n", rows, e)
	fmt.Fprintf(&b, "(%%tvals: f32[%d, %d], %%tidx: i64[%d, %d]) = aten.topk.default(%%biased, %d, -1)\n", rows, k, rows, k, k)
	fmt.Fprintf(&b, "%%gw: f32[%d, %d] = aten.gather.default(%%scores, 1, %%tidx)\n", rows, k)
	wSlot := "%gw"
	if norm {
		fmt.Fprintf(&b, "%%wsum: f32[%d, 1] = aten.sum.dim_IntList(%%gw, [-1], true)\n", rows)
		fmt.Fprintf(&b, "%%wden: f32[%d, 1] = aten.add.Scalar(%%wsum, 1e-20)\n", rows)
		fmt.Fprintf(&b, "%%wnorm: f32[%d, %d] = aten.div.Tensor(%%gw, %%wden)\n", rows, k)
		wSlot = "%wnorm"
	}
	if scale != 0 {
		fmt.Fprintf(&b, "%%wout: f32[%d, %d] = aten.mul.Scalar(%s, %g)\n", rows, k, wSlot, scale)
		wSlot = "%wout"
	}
	fmt.Fprintf(&b, "return %%tidx, %s%s\n", wSlot, extraRet)
	return b.String()
}

func TestRewriteDefineFunction_MoERouterTopK(t *testing.T) {
	cases := []struct {
		name      string
		dsl       string
		wantTopK  int64
		wantFunc  string
		wantTemp  float64
		wantNorm  bool
		wantScale float64
	}{
		{"sqrtsoftplus_norm_scale", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ""), 6, "sqrtsoftplus", 1.0, true, 1.5},
		{"sigmoid_temp_no_norm", moeRouterGateDSL(1, 64, 32, 4, "sigmoid", 2.0, false, 2.5, ""), 4, "sigmoid", 2.0, false, 2.5},
		{"softmax_no_temp_no_scale", moeRouterGateDSL(1, 64, 16, 6, "softmax", 0, true, 0, ""), 6, "softmax", 1.0, true, 1.0},
		{"linear_softmax_int_topk1_bf16_bias", `
			%x: bf16[1, 32]
			bound %w: bf16[8, 32]
			bound %bias: bf16[8]
			%xf: f32[1, 32] = aten._to_copy.default(%x, dtype=f32)
			%wf: f32[8, 32] = aten._to_copy.default(%w, dtype=f32)
			%logits: f32[1, 8] = aten.linear.default(%xf, %wf, none)
			%scores: f32[1, 8] = aten.softmax.int(%logits, -1, none)
			%bf: f32[8] = aten._to_copy.default(%bias, dtype=f32)
			%biased: f32[1, 8] = aten.add.Tensor(%bf, %scores)
			(%tv: f32[1, 1], %ti: i64[1, 1]) = aten.topk.default(%biased, 1, 1, true, true)
			%gw: f32[1, 1] = aten.gather.default(%scores, -1, %ti)
			%wout: f32[1, 1] = aten.mul.Scalar(%gw, 1.25)
			return %ti, %wout
		`, 1, "softmax", 1.0, false, 1.25},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != moeRouterTopKRuleName || !slices.Equal(opNamesOf(got), []string{moeRouterTopKWorkerOp}) {
				t.Fatalf("got summary=%v ops=%v, want %s", summary, opNamesOf(got), moeRouterTopKWorkerOp)
			}
			op := got.GetOps()[0]
			xSlot, _ := argSlot(op.GetArgs()[0])
			wSlot, _ := argSlot(op.GetArgs()[1])
			bSlot, _ := argSlot(op.GetArgs()[2])
			k, _ := argInt(op.GetArgs()[3])
			gt, _ := argFiniteFloat(op.GetArgs()[5])
			np, _ := argBool(op.GetArgs()[6])
			rs, _ := argFiniteFloat(op.GetArgs()[7])
			if op.GetUnpackOutputs() != 2 || xSlot != 0 || wSlot != 1 || bSlot != 2 || k != tc.wantTopK ||
				op.GetArgs()[4].GetStringVal() != tc.wantFunc || gt != tc.wantTemp || np != tc.wantNorm || rs != tc.wantScale {
				t.Fatalf("unexpected fused op: %v", op)
			}
			wantShape := []int64{1, tc.wantTopK}
			if !metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[0]], wantShape, "int64") ||
				!metaMatches(got.GetSlotMeta()[got.GetOutputSlots()[1]], wantShape, "float32") {
				t.Fatalf("unexpected output metas: %v, %v", got.GetSlotMeta()[got.GetOutputSlots()[0]], got.GetSlotMeta()[got.GetOutputSlots()[1]])
			}
		})
	}

	t.Run("recipe_replay", func(t *testing.T) {
		req := parseATenGraph(t, moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ""))
		_, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		recipe := RecordOptimizationRecipe(req, "cuda:0", summary)
		if out, sum, err := ApplyOptimizationRecipe(req, "cuda:0", recipe); err != nil || len(sum) != 1 || !hasOp(out, moeRouterTopKWorkerOp) {
			t.Fatalf("enabled replay: err=%v summary=%v ops=%v", err, sum, opNamesOf(out))
		}
		disabled := cloneOptimizationRecipe(recipe)
		disabled.Steps[0].Enabled = false
		if out, sum, err := ApplyOptimizationRecipe(req, "cuda:0", disabled); err != nil || len(sum) != 0 || hasOp(out, moeRouterTopKWorkerOp) {
			t.Fatalf("disabled replay: err=%v summary=%v ops=%v", err, sum, opNamesOf(out))
		}
	})
}

func TestRewriteDefineFunction_MoERouterTopK_Rejects(t *testing.T) {
	base := moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, "")

	for _, dev := range []string{"cpu", "tpu:0"} {
		req := parseATenGraph(t, base)
		if got, sum := rewriteDefineFunctionForDevice(req, dev); ruleCount(sum, moeRouterTopKRuleName) != 0 || hasOp(got, moeRouterTopKWorkerOp) {
			t.Fatalf("device %s unexpectedly applied %s: summary=%v ops=%v", dev, moeRouterTopKRuleName, sum, opNamesOf(got))
		}
	}

	rejectCases := []struct {
		name string
		dsl  string
	}{
		{"rows_gt_max", moeRouterGateDSL(5, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, "")},
		{"experts_over_max", moeRouterGateDSL(1, 64, 513, 6, "sqrtsoftplus", 1.0, true, 1.5, "")},
		{"topk_over_max", moeRouterGateDSL(1, 64, 32, 17, "sqrtsoftplus", 1.0, true, 1.5, "")},
		{"non_positive_temp", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", -1.0, true, 1.5, "")},
		{"external_logits", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %logits")},
		{"external_scores", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %scores")},
		{"external_biased", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %biased")},
		{"external_topk_values", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %tvals")},
		{"malformed_topk_kwarg", strings.Replace(base, "aten.topk.default(%biased, 6, -1)", "aten.topk.default(%biased, 6, -1, bogus=true)", 1)},
		{"wrong_softplus_beta", strings.Replace(base, "aten.softplus.default(%scaled)", "aten.softplus.default(%scaled, 2, 20)", 1)},
		{"topk_smallest", strings.Replace(base, "aten.topk.default(%biased, 6, -1)", "aten.topk.default(%biased, 6, -1, false, true)", 1)},
		{"gather_sparse_grad", strings.Replace(base, "aten.gather.default(%scores, 1, %tidx)", "aten.gather.default(%scores, 1, %tidx, sparse_grad=true)", 1)},
		{"gather_wrong_dim", strings.Replace(base, "aten.gather.default(%scores, 1, %tidx)", "aten.gather.default(%scores, 0, %tidx)", 1)},
		{"non_1d_bias", strings.Replace(base, "bound %bias: f32[16]", "bound %bias: f32[1, 16]", 1)},
		{"fp16_scores", strings.ReplaceAll(base, ": f32[", ": fp16[")},
		{"int32_index", strings.Replace(base, "%tidx: i64[1, 6]", "%tidx: i32[1, 6]", 1)},
		{"self_added_1d_scores", `
			%x: f32[32]
			bound %w: f32[8, 32]
			%logits: f32[8] = aten.linear.default(%x, %w, none)
			%scores: f32[8] = aten.sigmoid.default(%logits)
			%biased: f32[8] = aten.add.Tensor(%scores, %scores)
			(%tv: f32[4], %ti: i64[4]) = aten.topk.default(%biased, 4, -1)
			%gw: f32[4] = aten.gather.default(%scores, 0, %ti)
			return %ti, %gw
		`},
		{"barrier_between_topk_and_gather", strings.Replace(base,
			"%gw: f32[1, 6] = aten.gather.default(%scores, 1, %tidx)",
			"%b: bf16[1, 64] = aten.copy_.default(%x, %x)\n%gw: f32[1, 6] = aten.gather.default(%scores, 1, %tidx)", 1)},
	}
	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			req := parseATenGraph(t, tc.dsl)
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); ruleCount(sum, moeRouterTopKRuleName) != 0 || hasOp(got, moeRouterTopKWorkerOp) {
				t.Fatalf("%s unexpectedly applied %s: summary=%v ops=%v", tc.name, moeRouterTopKRuleName, sum, opNamesOf(got))
			}
		})
	}

	for _, tc := range []struct{ name, dsl string }{
		{"wrong_norm_eps", strings.Replace(base, "1e-20", "1e-6", 1)},
		{"fp16_scalar_tensor_eps", strings.Replace(base,
			"%wden: f32[1, 1] = aten.add.Scalar(%wsum, 1e-20)",
			"%eps: fp16[] = aten.scalar_tensor.default(1e-20, dtype=fp16)\n%wden: f32[1, 1] = aten.add.Tensor(%wsum, %eps)", 1)},
		{"escaped_norm_sum", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %wsum")},
		{"escaped_gather_out", moeRouterGateDSL(1, 64, 16, 6, "sqrtsoftplus", 1.0, true, 1.5, ", %gw")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, sum := rewriteDefineFunctionForDevice(parseATenGraph(t, tc.dsl), "cuda:0")
			var fused *pb.FunctionOp
			for _, op := range got.GetOps() {
				if op.GetOp() == moeRouterTopKWorkerOp {
					fused = op
				}
			}
			if len(sum) != 1 || fused == nil {
				t.Fatalf("expected base router fusion: summary=%v ops=%v", sum, opNamesOf(got))
			}
			np, _ := argBool(fused.GetArgs()[6])
			rs, _ := argFiniteFloat(fused.GetArgs()[7])
			if np || rs != 1.0 || !hasOp(got, "aten.div.Tensor") || !hasOp(got, "aten.mul.Scalar") {
				t.Fatalf("expected norm/scale outside fused op: args=%v ops=%v", fused.GetArgs(), opNamesOf(got))
			}
		})
	}
}
