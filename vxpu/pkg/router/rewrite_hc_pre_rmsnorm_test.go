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

type hcPreRMSNormOpts struct {
	lead                               []int64
	hc, hidden                         int64
	xDtype, preDtype, wDtype, outDtype string
	eps                                float64
	sumDim, meanDim                    int64
	sumKeepdim, meanKeepdim            bool
	powExp                             float64
	useMulSquare, useFusedRMSNorm      bool
	useToDtype, useExpand, commuteMuls bool
	useTensorAdd, fp32SameCast         bool
	skipReducedCast, extraReducedBF16  bool
	skipOutCast, barrier, selfWeight   bool
	externalUse                        string
}

func defaultHCPreRMSNormOpts(lead []int64, hc, hidden int64) hcPreRMSNormOpts {
	return hcPreRMSNormOpts{
		lead: lead, hc: hc, hidden: hidden,
		xDtype: "bfloat16", preDtype: "float32", wDtype: "bfloat16", outDtype: "bfloat16",
		eps: 1e-20, sumDim: int64(len(lead)), meanDim: -1, meanKeepdim: true, powExp: 2.0,
	}
}

func hcTestCast(b *fnGraphBuilder, slot uint32, dtype string, shape []int64, useToDtype bool) uint32 {
	if useToDtype {
		return b.addOp(&pb.FunctionOp{
			Op:   "aten.to.dtype",
			Args: []*pb.OpArg{slotArg(slot), dtypeArg(dtype)},
		}, testSlotMeta(dtype, shape...))
	}
	return b.addOp(&pb.FunctionOp{
		Op:     "aten._to_copy.default",
		Args:   []*pb.OpArg{slotArg(slot)},
		Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg(dtype)}},
	}, testSlotMeta(dtype, shape...))
}

func appendHCPreRMSNormOps(b *fnGraphBuilder, xSlot, preSlot, wSlot uint32, o hcPreRMSNormOpts) (outSlot uint32, extraOut uint32) {
	xShape := append(slices.Clone(o.lead), o.hc, o.hidden)
	preShape := append(slices.Clone(o.lead), o.hc)
	preUnsqShape := append(slices.Clone(preShape), 1)
	outShape := append(slices.Clone(o.lead), o.hidden)
	varShape := append(slices.Clone(o.lead), 1)

	preUnsq := b.addOp(&pb.FunctionOp{
		Op:   "aten.unsqueeze.default",
		Args: []*pb.OpArg{slotArg(preSlot), intArg(-1)},
	}, testSlotMeta(o.preDtype, preUnsqShape...))
	if o.preDtype != "float32" {
		preUnsq = hcTestCast(b, preUnsq, "float32", preUnsqShape, o.useToDtype)
	}
	if o.useExpand {
		preUnsq = b.addOp(&pb.FunctionOp{
			Op:   "aten.expand.default",
			Args: []*pb.OpArg{slotArg(preUnsq), intSeqOpArg(xShape)},
		}, testSlotMeta("float32", xShape...))
	}

	xF32 := xSlot
	if o.xDtype != "float32" {
		xF32 = hcTestCast(b, xSlot, "float32", xShape, o.useToDtype)
	}

	mulArgs := []*pb.OpArg{slotArg(preUnsq), slotArg(xF32)}
	if o.commuteMuls {
		mulArgs = []*pb.OpArg{slotArg(xF32), slotArg(preUnsq)}
	}
	mulPre := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: mulArgs}, testSlotMeta("float32", xShape...))

	sumOutShape := outShape
	if o.sumKeepdim {
		sumOutShape = append(slices.Clone(o.lead), 1, o.hidden)
	} else if normDim(o.sumDim, len(xShape)) == len(xShape)-1 {
		sumOutShape = preShape
	}
	sumArgs := []*pb.OpArg{slotArg(mulPre), seqArg(intArg(o.sumDim))}
	if o.sumKeepdim {
		sumArgs = append(sumArgs, boolArg(true))
	}
	sumPre := b.addOp(&pb.FunctionOp{
		Op:           "aten.sum.dim_IntList",
		Args:         sumArgs,
		ProvenanceId: 1,
	}, testSlotMeta("float32", sumOutShape...))

	reduced := sumPre
	if o.xDtype != "float32" && !o.skipReducedCast {
		reduced = hcTestCast(b, sumPre, o.xDtype, sumOutShape, o.useToDtype)
	} else if o.extraReducedBF16 {
		reduced = hcTestCast(b, sumPre, "bfloat16", sumOutShape, o.useToDtype)
	} else if o.fp32SameCast {
		reduced = hcTestCast(b, sumPre, "float32", sumOutShape, o.useToDtype)
	}

	if o.useFusedRMSNorm {
		fusedW := wSlot
		if o.selfWeight {
			fusedW = reduced
		}
		out := b.addOp(&pb.FunctionOp{
			Op: "aten.rms_norm.default",
			Args: []*pb.OpArg{
				slotArg(reduced), seqArg(intArg(o.hidden)), slotArg(fusedW), fltArg(o.eps),
			},
			ProvenanceId: 2,
		}, testSlotMeta(o.outDtype, sumOutShape...))
		switch o.externalUse {
		case "mul_pre":
			extraOut = mulPre
		case "sum_pre":
			extraOut = sumPre
		case "reduced":
			extraOut = reduced
		}
		return out, extraOut
	}

	h := reduced
	if o.xDtype != "float32" && !o.skipReducedCast {
		h = hcTestCast(b, reduced, "float32", sumOutShape, o.useToDtype)
	} else if o.extraReducedBF16 {
		h = hcTestCast(b, reduced, "float32", sumOutShape, o.useToDtype)
	} else if o.fp32SameCast {
		h = hcTestCast(b, reduced, "float32", sumOutShape, o.useToDtype)
	}

	var sq uint32
	if o.useMulSquare {
		sq = b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(h), slotArg(h)}}, testSlotMeta("float32", sumOutShape...))
	} else {
		sq = b.addOp(&pb.FunctionOp{Op: "aten.pow.Tensor_Scalar", Args: []*pb.OpArg{slotArg(h), fltArg(o.powExp)}}, testSlotMeta("float32", sumOutShape...))
	}
	meanOutShape := varShape
	if !o.meanKeepdim {
		meanOutShape = slices.Clone(o.lead)
	}
	meanSq := b.addOp(&pb.FunctionOp{
		Op:   "aten.mean.dim",
		Args: []*pb.OpArg{slotArg(sq), seqArg(intArg(o.meanDim)), boolArg(o.meanKeepdim)},
	}, testSlotMeta("float32", meanOutShape...))

	addOpName := "aten.add.Scalar"
	if o.useTensorAdd {
		addOpName = "aten.add.Tensor"
	}
	varEps := b.addOp(&pb.FunctionOp{Op: addOpName, Args: []*pb.OpArg{slotArg(meanSq), fltArg(o.eps)}}, testSlotMeta("float32", meanOutShape...))
	rsqrt := b.addOp(&pb.FunctionOp{Op: "aten.rsqrt.default", Args: []*pb.OpArg{slotArg(varEps)}, ProvenanceId: 2}, testSlotMeta("float32", meanOutShape...))
	if o.barrier {
		rsqrt = b.addOp(&pb.FunctionOp{Op: "aten.add_.Scalar", Args: []*pb.OpArg{slotArg(rsqrt), fltArg(0.0)}}, testSlotMeta("float32", meanOutShape...))
	}

	normArgs := []*pb.OpArg{slotArg(h), slotArg(rsqrt)}
	if o.commuteMuls {
		normArgs = []*pb.OpArg{slotArg(rsqrt), slotArg(h)}
	}
	hNorm := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: normArgs}, testSlotMeta("float32", sumOutShape...))

	wF32 := wSlot
	if o.selfWeight {
		wF32 = hNorm
	} else if o.wDtype != "float32" {
		wF32 = hcTestCast(b, wSlot, "float32", []int64{o.hidden}, o.useToDtype)
	}
	scaleArgs := []*pb.OpArg{slotArg(hNorm), slotArg(wF32)}
	if o.commuteMuls {
		scaleArgs = []*pb.OpArg{slotArg(wF32), slotArg(hNorm)}
	}
	outF32 := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: scaleArgs}, testSlotMeta("float32", sumOutShape...))

	out := outF32
	if !o.skipOutCast && (o.outDtype != "float32" || o.fp32SameCast) {
		out = hcTestCast(b, outF32, o.outDtype, sumOutShape, o.useToDtype)
	}

	switch o.externalUse {
	case "mul_pre":
		extraOut = mulPre
	case "sum_pre":
		extraOut = sumPre
	case "reduced":
		extraOut = reduced
	case "h":
		extraOut = h
	case "rsqrt":
		extraOut = rsqrt
	case "h_norm":
		extraOut = hNorm
	case "out_f32":
		extraOut = outF32
	}
	return out, extraOut
}

func buildHCPreRMSNormReq(o hcPreRMSNormOpts) *pb.DefineFunctionRequest {
	xShape := append(slices.Clone(o.lead), o.hc, o.hidden)
	preShape := append(slices.Clone(o.lead), o.hc)
	b := newFnGraph("hc_pre_rmsnorm_test",
		testSlotMeta(o.xDtype, xShape...),
		testSlotMeta(o.preDtype, preShape...),
		testSlotMeta(o.wDtype, o.hidden),
	)
	out, extra := appendHCPreRMSNormOps(b, 0, 1, 2, o)
	b.req.OutputSlots = []uint32{out}
	if o.externalUse != "" {
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}
	return b.req
}

func TestRewriteDefineFunction_HCPreRMSNorm(t *testing.T) {
	cases := []struct {
		name string
		opts hcPreRMSNormOpts
	}{
		{"deepseek_v41_bf16_hc4", defaultHCPreRMSNormOpts([]int64{1, 1}, 4, 5120)},
		{"fp16_mul_square_commuted_expand", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts([]int64{2, 3}, 4, 256)
			o.xDtype, o.preDtype, o.wDtype, o.outDtype = "float16", "float16", "float16", "float16"
			o.sumDim, o.eps = -2, 1e-6
			o.useMulSquare, o.useToDtype, o.useExpand, o.commuteMuls, o.useTensorAdd = true, true, true, true, true
			return o
		}()},
		{"fp32_no_casts", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts([]int64{2, 4}, 4, 128)
			o.xDtype, o.preDtype, o.wDtype, o.outDtype = "float32", "float32", "float32", "float32"
			return o
		}()},
		{"fp32_same_dtype_casts", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts([]int64{3}, 8, 64)
			o.xDtype, o.preDtype, o.wDtype, o.outDtype = "float32", "float32", "float32", "float32"
			o.fp32SameCast, o.useToDtype = true, true
			return o
		}()},
		{"rank2_max_hc16_fp32_weight", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts(nil, 16, 64)
			o.wDtype = "float32"
			return o
		}()},
		{"fused_aten_rmsnorm_bf16", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts([]int64{1, 2}, 4, 128)
			o.useFusedRMSNorm = true
			return o
		}()},
		{"fused_aten_rmsnorm_fp32", func() hcPreRMSNormOpts {
			o := defaultHCPreRMSNormOpts([]int64{1, 2}, 4, 128)
			o.xDtype, o.wDtype, o.outDtype, o.useFusedRMSNorm = "float32", "float32", "float32", true
			return o
		}()},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCPreRMSNormReq(tc.opts)
			snapshot := proto.CloneOf(req)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if !proto.Equal(req, snapshot) {
				t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
			}
			if len(summary) != 1 || summary[0].GetRule() != hcPreRMSNormRuleName || summary[0].GetAppliedCount() != 1 || len(got.GetOps()) != 1 {
				t.Fatalf("summary=%v ops=%v, want [%s:1] and 1 op", summary, opNamesOf(got), hcPreRMSNormRuleName)
			}
			op := got.GetOps()[0]
			if op.GetOp() != hcPreRMSNormWorkerOp || len(op.GetArgs()) != 4 ||
				op.GetArgs()[0].GetValueSlot() != 0 || op.GetArgs()[1].GetValueSlot() != 1 || op.GetArgs()[2].GetValueSlot() != 2 ||
				op.GetArgs()[3].GetFloatVal() != tc.opts.eps {
				t.Fatalf("emitted op = %v, want %s(0, 1, 2, %g)", op, hcPreRMSNormWorkerOp, tc.opts.eps)
			}
			wantOutShape := append(slices.Clone(tc.opts.lead), tc.opts.hidden)
			if gotMeta := got.GetSlotMeta()[got.GetOutputSlots()[0]]; !metaMatches(gotMeta, wantOutShape, tc.opts.outDtype) {
				t.Fatalf("output meta = %v, want shape=%v dtype=%s", gotMeta, wantOutShape, tc.opts.outDtype)
			}
		})
	}

	t.Run("catalog_gates_non_cuda", func(t *testing.T) {
		req := buildHCPreRMSNormReq(defaultHCPreRMSNormOpts([]int64{1, 1}, 4, 64))
		for _, dev := range []string{"cpu", "tpu"} {
			if got, summary := rewriteDefineFunctionForDevice(req, dev); len(summary) != 0 || got != req {
				t.Fatalf("device %s unexpectedly rewrote: summary=%v", dev, summary)
			}
		}
	})
}

func TestRewriteDefineFunction_HCPreRMSNorm_Bailouts(t *testing.T) {
	mut := func(fn func(*hcPreRMSNormOpts)) hcPreRMSNormOpts {
		o := defaultHCPreRMSNormOpts([]int64{1, 2}, 4, 64)
		fn(&o)
		return o
	}
	cases := []struct {
		name string
		opts hcPreRMSNormOpts
	}{
		{"wrong_sum_dim", mut(func(o *hcPreRMSNormOpts) { o.sumDim = 3 })},
		{"sum_keepdim_true", mut(func(o *hcPreRMSNormOpts) { o.sumKeepdim = true })},
		{"wrong_mean_dim", mut(func(o *hcPreRMSNormOpts) { o.meanDim = -2 })},
		{"mean_keepdim_false", mut(func(o *hcPreRMSNormOpts) { o.meanKeepdim = false })},
		{"wrong_pow_exp", mut(func(o *hcPreRMSNormOpts) { o.powExp = 3.0 })},
		{"negative_eps", mut(func(o *hcPreRMSNormOpts) { o.eps = -1e-6 })},
		{"hc_exceeds_max", mut(func(o *hcPreRMSNormOpts) { o.hc = 17 })},
		{"missing_bf16_reduced_cast", mut(func(o *hcPreRMSNormOpts) { o.skipReducedCast = true })},
		{"extra_bf16_roundtrip_on_fp32", mut(func(o *hcPreRMSNormOpts) {
			o.xDtype, o.outDtype, o.extraReducedBF16 = "float32", "float32", true
		})},
		{"output_dtype_mismatch", mut(func(o *hcPreRMSNormOpts) { o.outDtype = "float16" })},
		{"missing_output_cast", mut(func(o *hcPreRMSNormOpts) { o.skipOutCast = true })},
		{"mutation_barrier", mut(func(o *hcPreRMSNormOpts) { o.barrier = true })},
		{"external_use_mul_pre", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "mul_pre" })},
		{"external_use_sum_pre", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "sum_pre" })},
		{"external_use_reduced", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "reduced" })},
		{"external_use_h", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "h" })},
		{"external_use_rsqrt", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "rsqrt" })},
		{"external_use_h_norm", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "h_norm" })},
		{"external_use_out_f32", mut(func(o *hcPreRMSNormOpts) { o.externalUse = "out_f32" })},
		{"external_use_fused_reduced", mut(func(o *hcPreRMSNormOpts) { o.useFusedRMSNorm, o.externalUse = true, "reduced" })},
		{"rank1_self_mul_weight", mut(func(o *hcPreRMSNormOpts) { o.lead, o.sumDim, o.selfWeight = nil, 0, true })},
		{"rank1_fused_self_weight_bf16", mut(func(o *hcPreRMSNormOpts) { o.lead, o.sumDim, o.useFusedRMSNorm, o.selfWeight = nil, 0, true, true })},
		{"rank1_fused_self_weight_fp32", mut(func(o *hcPreRMSNormOpts) {
			o.lead, o.sumDim, o.xDtype, o.wDtype, o.outDtype, o.useFusedRMSNorm, o.selfWeight = nil, 0, "float32", "float32", "float32", true, true
		})},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCPreRMSNormReq(tc.opts)
			if _, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); len(summary) != 0 {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, summary)
			}
		})
	}
}

func TestRewriteDefineFunction_DeepSeekV41MHCLayerAndRecipeReplay(t *testing.T) {
	lead, hc, hidden := []int64{1, 1}, int64(4), int64(64)
	mixW := (2 + hc) * hc
	xShape := append(slices.Clone(lead), hc, hidden)
	preShape := append(slices.Clone(lead), hc)
	mixShape := append(slices.Clone(lead), mixW)

	// Model one DeepSeek-V4.1 mHC attention + FFN layer pair:
	// sinkhorn(attn) -> hc_pre+rmsnorm -> dummy attn op -> hc_post_residual ->
	// sinkhorn(ffn)  -> hc_pre+rmsnorm -> dummy mlp op  -> hc_post_residual.
	b := newFnGraph("deepseek_v41_mhc_layer",
		testSlotMeta("bfloat16", xShape...),  // 0: hidden_states
		testSlotMeta("float32", preShape...), // 1: pre_mix
		testSlotMeta("bfloat16", hidden),     // 2: attn_norm.weight
		testSlotMeta("bfloat16", hidden),     // 3: ffn_norm.weight
		testSlotMeta("float32", mixShape...), // 4: attn_mixes
		testSlotMeta("float32", 3),           // 5: hc_attn_scale
		testSlotMeta("float32", mixW),        // 6: hc_attn_base
		testSlotMeta("float32", mixShape...), // 7: ffn_mixes
		testSlotMeta("float32", 3),           // 8: hc_ffn_scale
		testSlotMeta("float32", mixW),        // 9: hc_ffn_base
	)
	sinkOpts := defaultHCSinkhornOpts(lead, hc, 4)
	sinkOpts.useOpenSlices = true
	preOpts := defaultHCPreRMSNormOpts(lead, hc, hidden)
	postOpts := defaultHCPostResidualOpts(lead, hc, hidden)

	attnPre, attnPost, attnComb := appendHCSinkhornOps(b, 4, 5, 6, sinkOpts)
	attnIn, _ := appendHCPreRMSNormOps(b, 0, 1, 2, preOpts)
	attnOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(attnIn)}}, testSlotMeta("bfloat16", append(slices.Clone(lead), hidden)...))
	afterAttn, _ := appendHCPostResidualOps(b, attnOut, 0, attnPost, attnComb, postOpts)

	ffnPre, ffnPost, ffnComb := appendHCSinkhornOps(b, 7, 8, 9, sinkOpts)
	ffnIn, _ := appendHCPreRMSNormOps(b, afterAttn, attnPre, 3, preOpts)
	ffnOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(ffnIn)}}, testSlotMeta("bfloat16", append(slices.Clone(lead), hidden)...))
	layerOut, _ := appendHCPostResidualOps(b, ffnOut, afterAttn, ffnPost, ffnComb, postOpts)

	b.req.OutputSlots = []uint32{layerOut, ffnPre}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}

	rewritten, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
	wantCounts := map[string]uint32{
		hcSinkhornRuleName:       2,
		hcPreRMSNormRuleName:     2,
		hcPostResidualRuleName:   2,
		hcPostPreRMSNormRuleName: 1,
	}
	if len(summary) != len(wantCounts) {
		t.Fatalf("summary = %v, want %v", summary, wantCounts)
	}
	for _, info := range summary {
		if wantCounts[info.GetRule()] != info.GetAppliedCount() {
			t.Fatalf("rule %q applied %d times, want %d", info.GetRule(), info.GetAppliedCount(), wantCounts[info.GetRule()])
		}
	}
	// Expected ops: 2 sinkhorn + 1 pre_rmsnorm + 2 silu + 1 post_pre_rmsnorm + 1 post_residual = 7 ops.
	if len(rewritten.GetOps()) != 7 {
		t.Fatalf("rewritten ops = %v (len %d), want 7 ops", opNamesOf(rewritten), len(rewritten.GetOps()))
	}

	// Verify OptimizationRecipe record and replay reproduces the exact rewritten graph.
	recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
	replayed, replaySummary, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe)
	if err != nil {
		t.Fatalf("ApplyOptimizationRecipe: %v", err)
	}
	if len(replaySummary) != len(wantCounts) || !proto.Equal(replayed, rewritten) {
		t.Fatalf("replayed graph mismatch: replaySummary=%v ops=%v", replaySummary, opNamesOf(replayed))
	}

	// Disabling hc_post_residual in a recipe leaves only sinkhorn + hc_pre_rmsnorm active.
	partial := cloneOptimizationRecipe(recipe)
	for i := range partial.Steps {
		if partial.Steps[i].Rule == hcPostResidualRuleName {
			partial.Steps[i].Enabled = false
		}
	}
	partOut, partSummary, err := ApplyOptimizationRecipe(b.req, "cuda:0", partial)
	if err != nil {
		t.Fatalf("partial ApplyOptimizationRecipe: %v", err)
	}
	if hasOp(partOut, hcPostResidualWorkerOp) || !hasOp(partOut, hcPreRMSNormWorkerOp) || !hasOp(partOut, hcSinkhornWorkerOp) || len(partSummary) != 2 {
		t.Fatalf("partial replay unexpected: summary=%v ops=%v", partSummary, opNamesOf(partOut))
	}
}
