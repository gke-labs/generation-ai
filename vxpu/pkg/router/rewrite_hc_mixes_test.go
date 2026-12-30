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

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
	"google.golang.org/protobuf/proto"
)

type hcMixesOpts struct {
	lead                                 []int64
	hc, hidden                           int64
	iters                                int
	normEps                              float64
	xDtype, fnDtype, scaleDtype          string
	linMode, transOp, extTarget          string
	altStyle, castFirst                  bool
	linearBias, narrowMix, badPow, guard bool
}

func defaultHCMixesOpts() hcMixesOpts {
	return hcMixesOpts{
		lead: []int64{1, 1}, hc: 4, hidden: 16, iters: 3, normEps: 1e-20,
		xDtype: "bfloat16", fnDtype: "bfloat16", scaleDtype: "float32",
		linMode: "mm", transOp: "aten.t.default",
	}
}

func appendHCMixesOps(b *fnGraphBuilder, xSlot, fnSlot, scaleSlot, baseSlot uint32, o hcMixesOpts) (uint32, uint32, uint32, uint32) {
	hc, mixW, hcDim := o.hc, (2+o.hc)*o.hc, o.hc*o.hidden
	xSh := append(slices.Clone(o.lead), hc, o.hidden)
	xfSh, varSh, mixSh := append(slices.Clone(o.lead), hcDim), append(slices.Clone(o.lead), 1), append(slices.Clone(o.lead), mixW)
	rows, _ := shapeNumel(o.lead)
	op := func(name string, dt string, sh []int64, args ...*pb.OpArg) uint32 {
		return b.addOp(&pb.FunctionOp{Op: name, Args: args}, testSlotMeta(dt, sh...))
	}
	cast := func(s uint32, dt string, sh []int64) uint32 {
		if b.req.SlotMeta[s].GetDtype() == dt {
			return s
		}
		return b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(s)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg(dt)}}}, testSlotMeta(dt, sh...))
	}

	flatSrc, flatDt := xSlot, o.xDtype
	if o.castFirst {
		flatSrc, flatDt = cast(xSlot, "float32", xSh), "float32"
	}
	var flatSlot uint32
	if o.altStyle {
		flatSlot = op("aten.view.default", flatDt, xfSh, slotArg(flatSrc), intSeqArg(xfSh...))
	} else {
		flatSlot = op("aten.flatten.using_ints", flatDt, xfSh, slotArg(flatSrc), intArg(int64(len(o.lead))))
	}
	xfSlot := cast(flatSlot, "float32", xfSh)

	var sqSlot uint32
	if o.altStyle {
		sqSlot = op("aten.mul.Tensor", "float32", xfSh, slotArg(xfSlot), slotArg(xfSlot))
	} else {
		sqSlot = op("aten.pow.Tensor_Scalar", "float32", xfSh, slotArg(xfSlot), fltArg(map[bool]float64{false: 2, true: 3}[o.badPow]))
	}
	meanSlot := op("aten.mean.dim", "float32", varSh, slotArg(sqSlot), intSeqArg(-1), boolArg(true))
	varEps := op(map[bool]string{false: "aten.add.Tensor", true: "aten.add.Scalar"}[o.altStyle], "float32", varSh, slotArg(meanSlot), fltArg(o.normEps))
	rsqrtSlot := op("aten.rsqrt.default", "float32", varSh, slotArg(varEps))
	rsqrtUse := rsqrtSlot
	if o.altStyle {
		rsqrtUse = op("aten.expand.default", "float32", mixSh, slotArg(rsqrtSlot), intSeqArg(mixSh...))
	}

	linSlot := appendHCLinearOps(xfSlot, fnSlot, baseSlot, o, mixSh, mixW, hcDim, rows, op, cast)

	lhs, rhs := slotArg(linSlot), slotArg(rsqrtUse)
	if o.altStyle {
		lhs, rhs = rhs, lhs
	}
	mixesSlot := op("aten.mul.Tensor", "float32", mixSh, lhs, rhs)
	if o.guard {
		op("aten.add_.Tensor", o.xDtype, xSh, slotArg(xSlot), slotArg(xSlot))
	}

	sk := defaultHCSinkhornOpts(o.lead, hc, o.iters)
	sk.roundTripMix = o.narrowMix
	pre, post, comb := appendHCSinkhornOps(b, mixesSlot, cast(scaleSlot, "float32", []int64{3}), cast(baseSlot, "float32", []int64{mixW}), sk)
	ext := map[string]uint32{"mixes": mixesSlot, "lin": linSlot, "rsqrt": rsqrtSlot, "xf": xfSlot, "flat": flatSlot}[o.extTarget]
	if o.extTarget == "pre_sig" {
		for i, fnOp := range b.req.Ops {
			if fnOp.GetOp() == "aten.sigmoid.default" {
				ext = b.req.NumInputs + uint32(i)
				break
			}
		}
	}
	return pre, post, comb, ext
}

func appendHCLinearOps(
	xfSlot, fnSlot, baseSlot uint32, o hcMixesOpts, mixSh []int64, mixW, hcDim, rows int64,
	op func(string, string, []int64, ...*pb.OpArg) uint32, cast func(uint32, string, []int64) uint32,
) uint32 {
	if o.linMode == "linear" {
		bias := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
		if o.linearBias {
			bias = slotArg(baseSlot)
		}
		return op("aten.linear.default", "float32", mixSh, slotArg(xfSlot), slotArg(cast(fnSlot, "float32", []int64{mixW, hcDim})), bias)
	}
	w, dt := fnSlot, o.fnDtype
	if !o.castFirst {
		w, dt = cast(w, "float32", []int64{mixW, hcDim}), "float32"
	}
	switch o.transOp {
	case "aten.transpose.int":
		w = op(o.transOp, dt, []int64{hcDim, mixW}, slotArg(w), intArg(0), intArg(1))
	case "aten.permute.default":
		w = op(o.transOp, dt, []int64{hcDim, mixW}, slotArg(w), intSeqArg(1, 0))
	case "aten.t.default":
		w = op(o.transOp, dt, []int64{hcDim, mixW}, slotArg(w))
	}
	w = cast(w, "float32", []int64{hcDim, mixW})
	if o.linMode == "matmul" {
		return op("aten.matmul.default", "float32", mixSh, slotArg(xfSlot), slotArg(w))
	}
	switch len(o.lead) {
	case 1:
		return op("aten.mm.default", "float32", mixSh, slotArg(xfSlot), slotArg(w))
	case 0:
		x2d := op("aten.unsqueeze.default", "float32", []int64{1, hcDim}, slotArg(xfSlot), intArg(0))
		mm := op("aten.mm.default", "float32", []int64{1, mixW}, slotArg(x2d), slotArg(w))
		return op("aten.squeeze.dim", "float32", mixSh, slotArg(mm), intArg(0))
	default:
		x2d := op("aten.view.default", "float32", []int64{rows, hcDim}, slotArg(xfSlot), intSeqArg(rows, hcDim))
		mm := op("aten.mm.default", "float32", []int64{rows, mixW}, slotArg(x2d), slotArg(w))
		return op("aten.view.default", "float32", mixSh, slotArg(mm), intSeqArg(mixSh...))
	}
}

func makeHCMixesReq(o hcMixesOpts) *pb.DefineFunctionRequest {
	mixW, hcDim := (2+o.hc)*o.hc, o.hc*o.hidden
	fnSh := []int64{mixW, hcDim}
	if o.transOp == "none" {
		fnSh = []int64{hcDim, mixW}
	}
	b := newFnGraph("hc_mixes",
		testSlotMeta(o.xDtype, append(slices.Clone(o.lead), o.hc, o.hidden)...),
		testSlotMeta(o.fnDtype, fnSh...), testSlotMeta(o.scaleDtype, 3), testSlotMeta(o.scaleDtype, mixW),
	)
	pre, post, comb, extra := appendHCMixesOps(b, 0, 1, 2, 3, o)
	b.req.OutputSlots = []uint32{pre, post, comb}
	if o.extTarget != "" {
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}
	return b.req
}

func TestRewriteDefineFunction_HCMixes(t *testing.T) {
	t.Run("default_4d_bf16_mm_wins_over_hc_sinkhorn_and_device_gates", func(t *testing.T) {
		o := defaultHCMixesOpts()
		o.iters = 20
		req := makeHCMixesReq(o)
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatal("rewriteDefineFunctionForDevice mutated caller request")
		}
		if len(summary) != 1 || summary[0].GetRule() != hcMixesRuleName || !slices.Equal(opNamesOf(got), []string{hcMixesWorkerOp}) {
			t.Fatalf("summary=%v ops=%v, want single %s", summary, opNamesOf(got), hcMixesWorkerOp)
		}
		op := got.GetOps()[0]
		if op.GetUnpackOutputs() != 3 || len(op.GetArgs()) != 7 ||
			op.GetArgs()[0].GetValueSlot() != 0 || op.GetArgs()[1].GetValueSlot() != 1 ||
			op.GetArgs()[2].GetValueSlot() != 2 || op.GetArgs()[3].GetValueSlot() != 3 ||
			op.GetArgs()[4].GetIntVal() != 20 || op.GetArgs()[5].GetFloatVal() != 1e-20 || op.GetArgs()[6].GetFloatVal() != 1e-6 {
			t.Fatalf("unexpected hc_mixes op: %+v", op)
		}
		for _, dev := range []string{"cpu", "tpu"} {
			if out, sum := rewriteDefineFunctionForDevice(req, dev); out != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote hc_mixes: summary=%v", dev, sum)
			}
		}
	})

	variants := []struct {
		name string
		mut  func(*hcMixesOpts)
	}{
		{"linear_fp16_hc3_alt_style", func(o *hcMixesOpts) {
			o.hc, o.xDtype, o.fnDtype, o.scaleDtype, o.linMode, o.altStyle = 3, "float16", "float16", "bfloat16", "linear", true
		}},
		{"matmul_transpose_and_cast_first", func(o *hcMixesOpts) {
			o.lead, o.linMode, o.transOp, o.castFirst = []int64{2, 3}, "matmul", "aten.transpose.int", true
		}},
		{"3d_direct_mm_permute_fp32", func(o *hcMixesOpts) {
			o.lead, o.xDtype, o.fnDtype, o.transOp = []int64{5}, "float32", "float32", "aten.permute.default"
		}},
		{"2d_unsqueeze_mm_squeeze", func(o *hcMixesOpts) { o.lead = nil }},
	}
	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			o := defaultHCMixesOpts()
			tc.mut(&o)
			got, summary := rewriteDefineFunctionForDevice(makeHCMixesReq(o), "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != hcMixesRuleName || !slices.Equal(opNamesOf(got), []string{hcMixesWorkerOp}) {
				t.Fatalf("summary=%v ops=%v, want single %s", summary, opNamesOf(got), hcMixesWorkerOp)
			}
		})
	}
}

func TestRewriteDefineFunction_HCMixes_FailClosed(t *testing.T) {
	cases := []struct {
		name string
		mut  func(*hcMixesOpts)
	}{
		{"hc_gt_16", func(o *hcMixesOpts) { o.hc = 32 }},
		{"narrowed_mixes", func(o *hcMixesOpts) { o.narrowMix = true }},
		{"linear_with_bias", func(o *hcMixesOpts) { o.linMode, o.linearBias = "linear", true }},
		{"untransposed_mm_weight", func(o *hcMixesOpts) { o.transOp = "none" }},
		{"negative_norm_eps", func(o *hcMixesOpts) { o.normEps = -1e-6 }},
		{"non_square_pow", func(o *hcMixesOpts) { o.badPow = true }},
		{"non_fp_x_dtype", func(o *hcMixesOpts) { o.xDtype = "int32" }},
		{"external_mixes", func(o *hcMixesOpts) { o.extTarget = "mixes" }},
		{"external_lin", func(o *hcMixesOpts) { o.extTarget = "lin" }},
		{"external_rsqrt", func(o *hcMixesOpts) { o.extTarget = "rsqrt" }},
		{"external_xf", func(o *hcMixesOpts) { o.extTarget = "xf" }},
		{"external_flat", func(o *hcMixesOpts) { o.extTarget = "flat" }},
		{"external_pre_sig", func(o *hcMixesOpts) { o.extTarget = "pre_sig" }},
		{"barrier_before_sinkhorn", func(o *hcMixesOpts) { o.guard = true }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := defaultHCMixesOpts()
			tc.mut(&o)
			got, summary := rewriteDefineFunctionForDevice(makeHCMixesReq(o), "cuda:0")
			if ruleCount(summary, hcMixesRuleName) != 0 || hasOp(got, hcMixesWorkerOp) || ruleCount(summary, hcSinkhornRuleName) != 1 {
				t.Fatalf("summary=%v ops=%v, want hc_sinkhorn fallback without hc_mixes", summary, opNamesOf(got))
			}
		})
	}
}

func TestRewriteDefineFunction_HCMixes_RecipeAndFallback(t *testing.T) {
	o := defaultHCMixesOpts()
	hc, h, mixW, hcDim := o.hc, o.hidden, (2+o.hc)*o.hc, o.hc*o.hidden
	b := newFnGraph("mhc_layer",
		testSlotMeta("bfloat16", 1, 1, hc, h), testSlotMeta("bfloat16", mixW, hcDim),
		testSlotMeta("float32", 3), testSlotMeta("float32", mixW),
		testSlotMeta("bfloat16", h), testSlotMeta("bfloat16", 1, 1, h),
	)
	pre, post, comb, _ := appendHCMixesOps(b, 0, 1, 2, 3, o)
	preOpts := defaultHCPreRMSNormOpts([]int64{1, 1}, hc, h)
	preOpts.xDtype, preOpts.wDtype, preOpts.preDtype = "bfloat16", "bfloat16", "float32"
	normed, _ := appendHCPreRMSNormOps(b, 0, pre, 4, preOpts)
	postOpts := defaultHCPostResidualOpts([]int64{1, 1}, hc, h)
	postOpts.yDtype, postOpts.resDtype = "bfloat16", "bfloat16"
	xNext, _ := appendHCPostResidualOps(b, 5, 0, post, comb, postOpts)
	b.req.OutputSlots = []uint32{normed, xNext}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}

	got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
	wantOps := []string{hcMixesWorkerOp, hcPreRMSNormWorkerOp, hcPostResidualWorkerOp}
	if ruleCount(summary, hcMixesRuleName) != 1 || ruleCount(summary, hcSinkhornRuleName) != 0 || !slices.Equal(opNamesOf(got), wantOps) {
		t.Fatalf("summary=%v ops=%v, want %v", summary, opNamesOf(got), wantOps)
	}

	recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
	replayed, replaySummary, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe)
	if err != nil || !proto.Equal(got, replayed) || ruleCount(replaySummary, hcMixesRuleName) != 1 {
		t.Fatalf("recipe replay mismatch: err=%v summary=%v ops=%v", err, replaySummary, opNamesOf(replayed))
	}

	fallback := OptimizationRecipe{
		GraphFingerprint: recipe.GraphFingerprint,
		Device:           "cuda",
		Steps: []OptimizationStep{
			{Rule: hcMixesRuleName, Enabled: false},
			{Rule: hcSinkhornRuleName, Enabled: true},
			{Rule: hcPreRMSNormRuleName, Enabled: true},
			{Rule: hcPostResidualRuleName, Enabled: true},
		},
	}
	fbOut, fbSummary, err := ApplyOptimizationRecipe(b.req, "cuda:0", fallback)
	if err != nil || hasOp(fbOut, hcMixesWorkerOp) || !hasOp(fbOut, hcSinkhornWorkerOp) || ruleCount(fbSummary, hcSinkhornRuleName) != 1 {
		t.Fatalf("fallback recipe failed: err=%v summary=%v ops=%v", err, fbSummary, opNamesOf(fbOut))
	}
}
