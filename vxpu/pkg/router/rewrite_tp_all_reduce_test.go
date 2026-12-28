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
	"math"
	"slices"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func parseTPDSL(t *testing.T, dsl string) *pb.DefineFunctionRequest {
	t.Helper()
	return parseATenGraph(t, strings.ReplaceAll(dsl, "; ", "\n"))
}

func assertCoalesceTPEquiv(t *testing.T, orig, got *pb.DefineFunctionRequest, stepZero bool) {
	t.Helper()
	rankIn := make([][]testTensor, 2)
	for r := range 2 {
		rankIn[r] = make([]testTensor, orig.GetNumInputs())
		for i := range int(orig.GetNumInputs()) {
			m, n := orig.GetSlotMeta()[i], int64(1)
			for _, d := range m.GetShape() {
				n *= d
			}
			data := make([]float64, n)
			for j := range data {
				data[j] = float64((r+1)*(i+2)+(j%5)) * 0.25
			}
			rankIn[r][i] = testTensor{shape: slices.Clone(m.GetShape()), data: data}
		}
		if stepZero {
			rankIn[r][0] = testTensor{data: []float64{0}}
		}
	}
	want := evalTPMultiRank(t, []*pb.DefineFunctionRequest{orig, orig}, rankIn)
	actual := evalTPMultiRank(t, []*pb.DefineFunctionRequest{got, got}, rankIn)
	for r := range want {
		for o := range want[r] {
			if !slices.Equal(actual[r][o].shape, want[r][o].shape) {
				t.Fatalf("rank %d out %d shape = %v, want %v", r, o, actual[r][o].shape, want[r][o].shape)
			}
			for j, w := range want[r][o].data {
				if math.Abs(actual[r][o].data[j]-w) > 1e-5 {
					t.Fatalf("rank %d out %d [%d] = %g, want %g", r, o, j, actual[r][o].data[j], w)
				}
			}
		}
	}
}

func TestCoalesceTPAllReduceSums(t *testing.T) {
	for _, tc := range []struct {
		name      string
		devices   []string
		dsl       string
		wantOps   []string
		wantCount uint32
	}{
		{
			"direct_add_all_devices", []string{"cuda:0", "tpu:0", "cpu"},
			"%a: bf16[2, 6]; %b: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum",
			[]string{"aten.add.Tensor", TPAllReduceSumOp}, 1,
		},
		{
			"moe_view_sum_shared_add", []string{"cuda:0"},
			"%r: bf16[4, 6]; %s: bf16[2, 6]; %ar_r: bf16[4, 6] = vxpu.tp_all_reduce_sum.default(%r); %r3: bf16[2, 2, 6] = aten.view.default(%ar_r, [2, 2, 6]); %routed: bf16[2, 6] = aten.sum.dim_IntList(%r3, [1], false); %ar_s: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%s); %out: bf16[2, 6] = aten.add.Tensor(%routed, %ar_s); return %out",
			[]string{"aten.view.default", "aten.sum.dim_IntList", "aten.add.Tensor", TPAllReduceSumOp}, 1,
		},
		{
			"widening_cast_and_chained_add", []string{"cpu"},
			"%a: bf16[2, 6]; %b: f32[2, 6]; %c: f32[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar1f: f32[2, 6] = aten.to.dtype(%ar1, f32); %ar2: f32[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %s12: f32[2, 6] = aten.add.Tensor(%ar1f, %ar2); %ar3: f32[2, 6] = vxpu.tp_all_reduce_sum.default(%c); %out: f32[2, 6] = aten.add.Tensor(%s12, %ar3); return %out",
			[]string{"aten.to.dtype", "aten.add.Tensor", "aten.add.Tensor", TPAllReduceSumOp}, 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := parseTPDSL(t, tc.dsl)
			orig := proto.CloneOf(req)
			for _, dev := range tc.devices {
				got, summary := rewriteDefineFunctionForDevice(req, dev)
				if !proto.Equal(req, orig) || !slices.Equal(opNamesOf(got), tc.wantOps) ||
					len(summary) != 1 || summary[0].GetRule() != tpAllReduceCoalesceRuleName || summary[0].GetAppliedCount() != tc.wantCount {
					t.Fatalf("%s: ops=%v want=%v summary=%v", dev, opNamesOf(got), tc.wantOps, summary)
				}
				assertCoalesceTPEquiv(t, orig, got, false)
			}
		})
	}

	t.Run("while_loop_body_moe", func(t *testing.T) {
		body := parseTPDSL(t, "%x: bf16[2, 6]; %r: bf16[2, 3, 6]; %ar_r: bf16[2, 3, 6] = vxpu.tp_all_reduce_sum.default(%r); %routed: bf16[2, 6] = aten.sum.dim_IntList(%ar_r, [1]); %ar_s: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%x); %out: bf16[2, 6] = aten.add.Tensor(%ar_s, %routed); return %out")
		loopReq := wrapTPWhileLoop(body, 2, false)
		orig := proto.CloneOf(loopReq)
		got, summary := rewriteDefineFunctionForDevice(loopReq, "cpu")
		var bodyOps []string
		for _, op := range got.GetOps()[0].GetWhileLoop().GetBody().GetOps() {
			bodyOps = append(bodyOps, op.GetOp())
		}
		wantBody := []string{"aten.add.Scalar", "aten.sum.dim_IntList", "aten.add.Tensor", TPAllReduceSumOp}
		if len(summary) != 1 || summary[0].GetRule() != tpAllReduceCoalesceRuleName || summary[0].GetAppliedCount() != 1 || !slices.Equal(bodyOps, wantBody) {
			t.Fatalf("summary=%v bodyOps=%v want=%v", summary, bodyOps, wantBody)
		}
		assertCoalesceTPEquiv(t, orig, got, true)
	})

	for _, tc := range []struct{ name, dsl string }{
		{"multi_use_ar_output", "%a: bf16[2, 6]; %b: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum, %ar1"},
		{"multi_use_ar_two_ops", "%a: bf16[2, 6]; %b: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); %other: bf16[2, 6] = aten.silu.default(%ar1); return %sum, %other"},
		{"multi_use_intermediate", "%r: bf16[2, 2, 6]; %s: bf16[2, 6]; %ar1: bf16[2, 2, 6] = vxpu.tp_all_reduce_sum.default(%r); %routed: bf16[2, 6] = aten.sum.dim_IntList(%ar1, [1]); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%s); %sum: bf16[2, 6] = aten.add.Tensor(%routed, %ar2); return %sum, %routed"},
		{"non_unit_alpha", "%a: bf16[2, 6]; %b: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2, alpha=2); return %sum"},
		{"shape_mismatch", "%a: bf16[2, 6]; %b: bf16[1, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: bf16[1, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum"},
		{"dtype_mismatch", "%a: bf16[2, 6]; %b: f32[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar2: f32[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: f32[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum"},
		{"narrowing_cast_f32_to_f16", "%a: f32[2, 6]; %b: f16[2, 6]; %ar1: f32[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %c1: f16[2, 6] = aten.to.dtype(%ar1, f16); %ar2: f16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: f16[2, 6] = aten.add.Tensor(%c1, %ar2); return %sum"},
		{"narrowing_cast_f32_to_bf16", "%a: f32[2, 6]; %b: bf16[2, 6]; %ar1: f32[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %c1: bf16[2, 6] = aten.to.dtype(%ar1, bf16); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%c1, %ar2); return %sum"},
		{"cross_16bit_cast", "%a: f16[2, 6]; %b: bf16[2, 6]; %ar1: f16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %c1: bf16[2, 6] = aten.to.dtype(%ar1, bf16); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%c1, %ar2); return %sum"},
		{"narrowing_sum_dtype", "%r: f32[2, 2, 6]; %s: f16[2, 6]; %ar1: f32[2, 2, 6] = vxpu.tp_all_reduce_sum.default(%r); %routed: f16[2, 6] = aten.sum.dim_IntList(%ar1, [1], false, dtype=f16); %ar2: f16[2, 6] = vxpu.tp_all_reduce_sum.default(%s); %sum: f16[2, 6] = aten.add.Tensor(%routed, %ar2); return %sum"},
		{"impure_barrier", "%a: bf16[2, 6]; %b: bf16[2, 6]; %buf: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %mut: bf16[2, 6] = aten.copy_.default(%buf, %b); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum, %mut"},
		{"intervening_collective", "%a: bf16[2, 6]; %b: bf16[2, 6]; %c: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %ar3: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%c); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar2); return %sum, %ar3"},
		{"same_ar_added_to_itself", "%a: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %sum: bf16[2, 6] = aten.add.Tensor(%ar1, %ar1); return %sum"},
		{"nonlinear_op_on_branch", "%a: bf16[2, 6]; %b: bf16[2, 6]; %ar1: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%a); %act: bf16[2, 6] = aten.silu.default(%ar1); %ar2: bf16[2, 6] = vxpu.tp_all_reduce_sum.default(%b); %sum: bf16[2, 6] = aten.add.Tensor(%act, %ar2); return %sum"},
	} {
		t.Run("fail_closed/"+tc.name, func(t *testing.T) {
			req := parseTPDSL(t, tc.dsl)
			if got, summary := rewriteDefineFunctionForDevice(req, "cpu"); got != req || len(summary) != 0 {
				t.Fatalf("%s: expected fail-closed no-op, got summary=%v ops=%v", tc.name, summary, opNamesOf(got))
			}
		})
	}
}
