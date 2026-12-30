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

type hcPostResidualOpts struct {
	lead                                   []int64
	hc, hidden                             int64
	yDtype, resDtype, postDtype, combDtype string
	arithDtype, outDtype                   string
	sumDim                                 int64
	sumKeepdim                             bool
	postUnsqDim, yUnsqDim                  int64
	combUnsqDim, resUnsqDim                int64
	combCols                               int64
	useToDtype, useExpand, useViewUnsq     bool
	commuteAdd, commuteMuls, fp32SameCast  bool
	skipOutCast, barrier, shareResF32      bool
	externalUse                            string
}

func defaultHCPostResidualOpts(lead []int64, hc, hidden int64) hcPostResidualOpts {
	return hcPostResidualOpts{
		lead: lead, hc: hc, hidden: hidden,
		yDtype: "bfloat16", resDtype: "bfloat16", postDtype: "float32", combDtype: "float32",
		arithDtype: "float32", outDtype: "bfloat16",
		sumDim: int64(len(lead)), postUnsqDim: -1, yUnsqDim: -2, combUnsqDim: -1, resUnsqDim: -2,
		combCols: hc,
	}
}

func appendHCPostResidualOps(b *fnGraphBuilder, ySlot, resSlot, postSlot, combSlot uint32, o hcPostResidualOpts) (outSlot uint32, extraOut uint32) {
	resShape := append(slices.Clone(o.lead), o.hc, o.hidden)
	yShape := append(slices.Clone(o.lead), o.hidden)
	postShape := append(slices.Clone(o.lead), o.hc)
	combShape := append(slices.Clone(o.lead), o.hc, o.combCols)
	combMulShape := append(slices.Clone(o.lead), o.hc, o.combCols, o.hidden)
	dt := o.arithDtype

	unsqShape := func(base []int64, dim int64) []int64 {
		d := normDim(dim, len(base)+1)
		out := make([]int64, 0, len(base)+1)
		out = append(out, base[:d]...)
		out = append(out, 1)
		return append(out, base[d:]...)
	}
	unsq := func(slot uint32, base []int64, dim int64, dtype string) (uint32, []int64) {
		sh := unsqShape(base, dim)
		if o.useViewUnsq {
			return b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(slot), intSeqOpArg(sh)}}, testSlotMeta(dtype, sh...)), sh
		}
		return b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(slot), intArg(dim)}}, testSlotMeta(dtype, sh...)), sh
	}

	postIn := postSlot
	if o.postDtype != dt {
		postIn = hcTestCast(b, postIn, dt, postShape, o.useToDtype)
	}
	postU, _ := unsq(postIn, postShape, o.postUnsqDim, dt)

	yIn := ySlot
	if o.yDtype != dt {
		yIn = hcTestCast(b, yIn, dt, yShape, o.useToDtype)
	}
	yU, _ := unsq(yIn, yShape, o.yUnsqDim, dt)
	if o.useExpand {
		postU = b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(postU), intSeqOpArg(resShape)}}, testSlotMeta(dt, resShape...))
		yU = b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(yU), intSeqOpArg(resShape)}}, testSlotMeta(dt, resShape...))
	}
	postMulArgs := []*pb.OpArg{slotArg(postU), slotArg(yU)}
	if o.commuteMuls {
		postMulArgs = []*pb.OpArg{slotArg(yU), slotArg(postU)}
	}
	mulPost := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: postMulArgs}, testSlotMeta(dt, resShape...))

	combIn := combSlot
	if o.combDtype != dt {
		combIn = hcTestCast(b, combIn, dt, combShape, o.useToDtype)
	}
	combU, _ := unsq(combIn, combShape, o.combUnsqDim, dt)

	resIn := resSlot
	if o.resDtype != dt {
		resIn = hcTestCast(b, resIn, dt, resShape, o.useToDtype)
	}
	resU, _ := unsq(resIn, resShape, o.resUnsqDim, dt)
	if o.useExpand {
		combU = b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(combU), intSeqOpArg(combMulShape)}}, testSlotMeta(dt, combMulShape...))
		resU = b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(resU), intSeqOpArg(combMulShape)}}, testSlotMeta(dt, combMulShape...))
	}
	combMulArgs := []*pb.OpArg{slotArg(combU), slotArg(resU)}
	if o.commuteMuls {
		combMulArgs = []*pb.OpArg{slotArg(resU), slotArg(combU)}
	}
	mulComb := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: combMulArgs}, testSlotMeta(dt, combMulShape...))

	sumShape := resShape
	if o.sumKeepdim {
		sumShape = append(slices.Clone(o.lead), 1, o.combCols, o.hidden)
	}
	sumArgs := []*pb.OpArg{slotArg(mulComb), seqArg(intArg(o.sumDim))}
	if o.sumKeepdim {
		sumArgs = append(sumArgs, boolArg(true))
	}
	sumComb := b.addOp(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: sumArgs}, testSlotMeta(dt, sumShape...))
	if o.barrier {
		sumComb = b.addOp(&pb.FunctionOp{Op: "aten.add_.Scalar", Args: []*pb.OpArg{slotArg(sumComb), fltArg(0.0)}}, testSlotMeta(dt, sumShape...))
	}

	addArgs := []*pb.OpArg{slotArg(mulPost), slotArg(sumComb)}
	if o.commuteAdd {
		addArgs = []*pb.OpArg{slotArg(sumComb), slotArg(mulPost)}
	}
	add := b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: addArgs, ProvenanceId: 2}, testSlotMeta(dt, resShape...))

	out := add
	if !o.skipOutCast && (o.outDtype != dt || o.fp32SameCast) {
		out = hcTestCast(b, add, o.outDtype, resShape, o.useToDtype)
	}

	switch o.externalUse {
	case "mul_post":
		extraOut = mulPost
	case "mul_comb":
		extraOut = mulComb
	case "sum_comb":
		extraOut = sumComb
	case "add":
		extraOut = add
	}
	if o.shareResF32 {
		extraOut = resIn
	}
	return out, extraOut
}

func buildHCPostResidualReq(o hcPostResidualOpts) *pb.DefineFunctionRequest {
	yShape := append(slices.Clone(o.lead), o.hidden)
	resShape := append(slices.Clone(o.lead), o.hc, o.hidden)
	postShape := append(slices.Clone(o.lead), o.hc)
	combShape := append(slices.Clone(o.lead), o.hc, o.combCols)
	b := newFnGraph("hc_post_residual_test",
		testSlotMeta(o.yDtype, yShape...),
		testSlotMeta(o.resDtype, resShape...),
		testSlotMeta(o.postDtype, postShape...),
		testSlotMeta(o.combDtype, combShape...),
	)
	out, extra := appendHCPostResidualOps(b, 0, 1, 2, 3, o)
	b.req.OutputSlots = []uint32{out}
	if o.externalUse != "" || o.shareResF32 {
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}
	return b.req
}

func TestRewriteDefineFunction_HCPostResidual(t *testing.T) {
	cases := []struct {
		name string
		opts hcPostResidualOpts
	}{
		{"deepseek_v41_bf16_hc4", defaultHCPostResidualOpts([]int64{1, 1}, 4, 5120)},
		{"fp16_commuted_expand_view_neg_dim", func() hcPostResidualOpts {
			o := defaultHCPostResidualOpts([]int64{2, 3}, 4, 256)
			o.yDtype, o.resDtype, o.postDtype, o.combDtype, o.outDtype = "float16", "float16", "float16", "float16", "float16"
			o.sumDim = -3
			o.useToDtype, o.useExpand, o.useViewUnsq, o.commuteAdd, o.commuteMuls = true, true, true, true, true
			return o
		}()},
		{"fp32_no_cast", func() hcPostResidualOpts {
			o := defaultHCPostResidualOpts([]int64{2, 4}, 4, 128)
			o.yDtype, o.resDtype, o.outDtype = "float32", "float32", "float32"
			return o
		}()},
		{"fp32_same_dtype_cast", func() hcPostResidualOpts {
			o := defaultHCPostResidualOpts([]int64{3}, 8, 64)
			o.yDtype, o.resDtype, o.outDtype, o.fp32SameCast, o.useToDtype = "float32", "float32", "float32", true, true
			return o
		}()},
		{"rank2_max_hc16", defaultHCPostResidualOpts(nil, 16, 64)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCPostResidualReq(tc.opts)
			snapshot := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if !proto.Equal(req, snapshot) {
				t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
			}
			if len(summary) != 1 || summary[0].GetRule() != hcPostResidualRuleName || summary[0].GetAppliedCount() != 1 || len(got.GetOps()) != 1 {
				t.Fatalf("summary=%v ops=%v, want [%s:1] and 1 op", summary, opNamesOf(got), hcPostResidualRuleName)
			}
			op := got.GetOps()[0]
			if op.GetOp() != hcPostResidualWorkerOp || len(op.GetArgs()) != 4 ||
				op.GetArgs()[0].GetValueSlot() != 0 || op.GetArgs()[1].GetValueSlot() != 1 ||
				op.GetArgs()[2].GetValueSlot() != 2 || op.GetArgs()[3].GetValueSlot() != 3 {
				t.Fatalf("emitted op = %v, want %s(0, 1, 2, 3)", op, hcPostResidualWorkerOp)
			}
			wantShape := append(slices.Clone(tc.opts.lead), tc.opts.hc, tc.opts.hidden)
			if gotMeta := got.GetSlotMeta()[got.GetOutputSlots()[0]]; !metaMatches(gotMeta, wantShape, tc.opts.outDtype) {
				t.Fatalf("output meta = %v, want shape=%v dtype=%s", gotMeta, wantShape, tc.opts.outDtype)
			}
		})
	}

	t.Run("shared_residual_f32_cast_preserved_for_other_consumer", func(t *testing.T) {
		o := defaultHCPostResidualOpts([]int64{1, 2}, 4, 64)
		o.shareResF32 = true
		req := buildHCPostResidualReq(o)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != hcPostResidualRuleName || !hasOp(got, hcPostResidualWorkerOp) || len(got.GetOps()) != 2 {
			t.Fatalf("summary=%v ops=%v, want hc_post_residual plus preserved residual cast", summary, opNamesOf(got))
		}
	})

	t.Run("catalog_gates_non_cuda", func(t *testing.T) {
		req := buildHCPostResidualReq(defaultHCPostResidualOpts([]int64{1, 1}, 4, 64))
		for _, dev := range []string{"cpu", "tpu"} {
			if got, summary := rewriteDefineFunctionForDevice(req, dev); len(summary) != 0 || got != req {
				t.Fatalf("device %s unexpectedly rewrote: summary=%v", dev, summary)
			}
		}
	})
}

func TestRewriteDefineFunction_HCPostResidual_Bailouts(t *testing.T) {
	mut := func(fn func(*hcPostResidualOpts)) hcPostResidualOpts {
		o := defaultHCPostResidualOpts([]int64{1, 2}, 4, 64)
		fn(&o)
		return o
	}
	cases := []struct {
		name string
		opts hcPostResidualOpts
	}{
		{"wrong_sum_dim", mut(func(o *hcPostResidualOpts) { o.sumDim = -2 })},
		{"sum_keepdim_true", mut(func(o *hcPostResidualOpts) { o.sumKeepdim = true })},
		{"wrong_residual_unsqueeze_axis", mut(func(o *hcPostResidualOpts) { o.resUnsqDim = -3 })},
		{"wrong_comb_unsqueeze_axis", mut(func(o *hcPostResidualOpts) { o.combUnsqDim = -2 })},
		{"wrong_y_unsqueeze_axis", mut(func(o *hcPostResidualOpts) { o.yUnsqDim = -1 })},
		{"wrong_post_unsqueeze_axis", mut(func(o *hcPostResidualOpts) { o.postUnsqDim = -2 })},
		{"hc_exceeds_max", mut(func(o *hcPostResidualOpts) { o.hc, o.combCols = 17, 17 })},
		{"non_square_comb", mut(func(o *hcPostResidualOpts) { o.combCols = 2 })},
		{"bf16_arithmetic", mut(func(o *hcPostResidualOpts) { o.arithDtype = "bfloat16" })},
		{"missing_output_cast", mut(func(o *hcPostResidualOpts) { o.skipOutCast = true })},
		{"output_dtype_mismatch", mut(func(o *hcPostResidualOpts) { o.outDtype = "float16" })},
		{"mutation_barrier", mut(func(o *hcPostResidualOpts) { o.barrier = true })},
		{"external_use_mul_post", mut(func(o *hcPostResidualOpts) { o.externalUse = "mul_post" })},
		{"external_use_mul_comb", mut(func(o *hcPostResidualOpts) { o.externalUse = "mul_comb" })},
		{"external_use_sum_comb", mut(func(o *hcPostResidualOpts) { o.externalUse = "sum_comb" })},
		{"external_use_add", mut(func(o *hcPostResidualOpts) { o.externalUse = "add" })},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCPostResidualReq(tc.opts)
			if _, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); len(summary) != 0 {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, summary)
			}
		})
	}
}
