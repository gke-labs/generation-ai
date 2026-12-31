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
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

type hcPostPreOpts struct {
	lead                                   []int64
	hc, hidden                             int64
	dtype, postOutDtype, preOutDtype, wDt  string
	yHidden, preHC, combCols, weightHidden int64
	eps                                    float64
	omitEps, noneEps                       bool
	aliasX, castX, barrier                 bool
	preMixAfterPost, weightAfterPost       bool
	withExternalUses                       bool
}

func defaultHCPostPreOpts(lead []int64, hc, hidden int64) hcPostPreOpts {
	return hcPostPreOpts{
		lead: lead, hc: hc, hidden: hidden,
		dtype: "bfloat16", postOutDtype: "bfloat16", preOutDtype: "bfloat16", wDt: "bfloat16",
		yHidden: hidden, preHC: hc, combCols: hc, weightHidden: hidden, eps: 1e-20,
	}
}

func buildHCPostPreReq(o hcPostPreOpts) *pb.DefineFunctionRequest {
	resSh := append(slices.Clone(o.lead), o.hc, o.hidden)
	ySh, outYSh := append(slices.Clone(o.lead), o.yHidden), append(slices.Clone(o.lead), o.hidden)
	postSh, preSh := append(slices.Clone(o.lead), o.hc), append(slices.Clone(o.lead), o.preHC)
	combSh := append(slices.Clone(o.lead), o.hc, o.combCols)
	mixW, hcDim := (2+o.hc)*o.hc, o.hc*o.hidden
	b := newFnGraph("hc_post_pre_rmsnorm_test",
		testSlotMeta(o.dtype, ySh...), testSlotMeta(o.dtype, resSh...),
		testSlotMeta("float32", postSh...), testSlotMeta("float32", combSh...),
		testSlotMeta("float32", preSh...), testSlotMeta(o.wDt, o.weightHidden),
		testSlotMeta(o.dtype, mixW, hcDim), testSlotMeta("float32", 3), testSlotMeta("float32", mixW),
	)
	xNext := b.addOp(&pb.FunctionOp{
		Op: hcPostResidualWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(1), slotArg(2), slotArg(3)}, ProvenanceId: 1,
	}, testSlotMeta(o.postOutDtype, resSh...))

	preMix, weight := uint32(4), uint32(5)
	var nextPost, nextComb uint32
	if o.withExternalUses || o.preMixAfterPost {
		mixOut := b.addOp(&pb.FunctionOp{
			Op: hcMixesWorkerOp, UnpackOutputs: 3,
			Args: []*pb.OpArg{slotArg(xNext), slotArg(6), slotArg(7), slotArg(8), intArg(4), fltArg(1e-20), fltArg(1e-12)},
		}, testSlotMeta("float32", postSh...), testSlotMeta("float32", postSh...), testSlotMeta("float32", combSh...))
		nextPost, nextComb = mixOut+1, mixOut+2
		if o.preMixAfterPost {
			preMix = mixOut
		}
	}
	if o.weightAfterPost {
		weight = b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(5)}}, testSlotMeta(o.wDt, o.weightHidden))
	}
	if o.barrier {
		b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(1), slotArg(1)}}, testSlotMeta(o.dtype, resSh...))
	}

	xForPre := xNext
	if o.aliasX {
		xForPre = b.addOp(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(xNext)}}, testSlotMeta(o.postOutDtype, resSh...))
	}
	if o.castX {
		castDt := "float32"
		if o.postOutDtype == "float32" {
			castDt = "bfloat16"
		}
		xForPre = b.addOp(&pb.FunctionOp{
			Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(xForPre)},
			Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg(castDt)}},
		}, testSlotMeta(castDt, resSh...))
	}

	preArgs := []*pb.OpArg{slotArg(xForPre), slotArg(preMix), slotArg(weight)}
	if o.noneEps {
		preArgs = append(preArgs, noneArg())
	} else if !o.omitEps {
		preArgs = append(preArgs, fltArg(o.eps))
	}
	xNormed := b.addOp(&pb.FunctionOp{Op: hcPreRMSNormWorkerOp, Args: preArgs}, testSlotMeta(o.preOutDtype, outYSh...))

	if o.withExternalUses {
		mlpOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(xNormed)}}, testSlotMeta(o.preOutDtype, outYSh...))
		layerOut := b.addOp(&pb.FunctionOp{
			Op: hcPostResidualWorkerOp, Args: []*pb.OpArg{slotArg(mlpOut), slotArg(xNext), slotArg(nextPost), slotArg(nextComb)},
		}, testSlotMeta(o.dtype, resSh...))
		b.req.OutputSlots = []uint32{layerOut, xNext}
	} else {
		b.req.OutputSlots = []uint32{xNext, xNormed}
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}
	return b.req
}

func TestRewriteDefineFunction_HCPostPreRMSNorm(t *testing.T) {
	mk := func(lead []int64, hc, hidden int64, fn func(*hcPostPreOpts)) hcPostPreOpts {
		o := defaultHCPostPreOpts(lead, hc, hidden)
		fn(&o)
		return o
	}
	cases := []struct {
		name    string
		opts    hcPostPreOpts
		wantOps []string
		wantEps float64
	}{
		{
			name:    "deepseek_v41_bf16_external_mixes_and_residual",
			opts:    mk([]int64{1, 1}, 4, 5120, func(o *hcPostPreOpts) { o.withExternalUses = true }),
			wantOps: []string{hcPostPreRMSNormWorkerOp, hcMixesWorkerOp, "aten.silu.default", hcPostResidualWorkerOp},
			wantEps: 1e-20,
		},
		{
			name: "fp16_alias_and_default_eps",
			opts: mk([]int64{2, 3}, 4, 256, func(o *hcPostPreOpts) {
				o.dtype, o.postOutDtype, o.preOutDtype, o.wDt = "float16", "float16", "float16", "float16"
				o.aliasX, o.omitEps = true, true
			}),
			wantOps: []string{hcPostPreRMSNormWorkerOp},
			wantEps: hcPostPreRMSNormDefaultEps,
		},
		{
			name: "fp32_rank2_max_hc16_zero_eps",
			opts: mk(nil, 16, 64, func(o *hcPostPreOpts) {
				o.dtype, o.postOutDtype, o.preOutDtype, o.wDt = "float32", "float32", "float32", "float32"
				o.eps = 0
			}),
			wantOps: []string{hcPostPreRMSNormWorkerOp},
			wantEps: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(buildHCPostPreReq(tc.opts), "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != hcPostPreRMSNormRuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("summary = %v, want [%s:1]", summary, hcPostPreRMSNormRuleName)
			}
			if !slices.Equal(opNamesOf(got), tc.wantOps) {
				t.Fatalf("ops = %v, want %v", opNamesOf(got), tc.wantOps)
			}
			fused := got.GetOps()[0]
			if fused.GetUnpackOutputs() != 2 || len(fused.GetArgs()) != 7 ||
				fused.GetArgs()[0].GetValueSlot() != 0 || fused.GetArgs()[1].GetValueSlot() != 1 ||
				fused.GetArgs()[2].GetValueSlot() != 2 || fused.GetArgs()[3].GetValueSlot() != 3 ||
				fused.GetArgs()[4].GetValueSlot() != 4 || fused.GetArgs()[5].GetValueSlot() != 5 ||
				fused.GetArgs()[6].GetFloatVal() != tc.wantEps || fused.GetProvenanceId() != 1 {
				t.Fatalf("unexpected fused op: %+v", fused)
			}
			if tc.opts.withExternalUses && (got.GetOps()[1].GetArgs()[0].GetValueSlot() != 9 ||
				got.GetOps()[2].GetArgs()[0].GetValueSlot() != 10 || got.GetOps()[3].GetArgs()[1].GetValueSlot() != 9) {
				t.Fatalf("downstream ops not rewired to fused (x_next=9, x_normed=10): %v", got.GetOps())
			}
		})
	}

	t.Run("non_cuda_devices_do_not_rewrite", func(t *testing.T) {
		req := buildHCPostPreReq(defaultHCPostPreOpts([]int64{1, 1}, 4, 64))
		for _, dev := range []string{"cpu", "tpu:0", ""} {
			if got, sum := rewriteDefineFunctionForDevice(req, dev); got != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote with summary=%v", dev, sum)
			}
		}
	})

	t.Run("deepseek_v41_raw_aten_chain_and_recipe_replay", func(t *testing.T) {
		lead, hc, hidden := []int64{1, 1}, int64(4), int64(16)
		mixW, hcDim := (2+hc)*hc, hc*hidden
		b := newFnGraph("deepseek_v41_post_pre_chain",
			testSlotMeta("bfloat16", 1, 1, hc, hidden), testSlotMeta("float32", 1, 1, hc),
			testSlotMeta("bfloat16", hidden), testSlotMeta("bfloat16", hidden), testSlotMeta("bfloat16", hidden),
			testSlotMeta("bfloat16", mixW, hcDim), testSlotMeta("float32", 3), testSlotMeta("float32", mixW),
			testSlotMeta("bfloat16", mixW, hcDim), testSlotMeta("float32", 3), testSlotMeta("float32", mixW),
		)
		mixO, preO, postO := defaultHCMixesOpts(), defaultHCPreRMSNormOpts(lead, hc, hidden), defaultHCPostResidualOpts(lead, hc, hidden)
		attnPre, attnPost, attnComb, _ := appendHCMixesOps(b, 0, 5, 6, 7, mixO)
		attnIn, _ := appendHCPreRMSNormOps(b, 0, 1, 2, preO)
		attnOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(attnIn)}}, testSlotMeta("bfloat16", 1, 1, hidden))
		afterAttn, _ := appendHCPostResidualOps(b, attnOut, 0, attnPost, attnComb, postO)

		ffnPre, ffnPost, ffnComb, _ := appendHCMixesOps(b, afterAttn, 8, 9, 10, mixO)
		ffnIn, _ := appendHCPreRMSNormOps(b, afterAttn, attnPre, 3, preO)
		ffnOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(ffnIn)}}, testSlotMeta("bfloat16", 1, 1, hidden))
		afterFFN, _ := appendHCPostResidualOps(b, ffnOut, afterAttn, ffnPost, ffnComb, postO)

		finalOut, _ := appendHCPreRMSNormOps(b, afterFFN, ffnPre, 4, preO)
		b.req.OutputSlots = []uint32{finalOut}
		b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		wantOps := []string{
			hcMixesWorkerOp, hcPreRMSNormWorkerOp, "aten.silu.default",
			hcPostPreRMSNormWorkerOp, hcMixesWorkerOp, "aten.silu.default", hcPostPreRMSNormWorkerOp,
		}
		if !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("ops = %v, want %v (summary=%v)", opNamesOf(got), wantOps, summary)
		}
		recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
		if replayed, _, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe); err != nil || !proto.Equal(replayed, got) {
			t.Fatalf("ApplyOptimizationRecipe err=%v ops=%v want=%v", err, opNamesOf(replayed), wantOps)
		}
		disabled := cloneOptimizationRecipe(recipe)
		for i := range disabled.Steps {
			if disabled.Steps[i].Rule == hcPostPreRMSNormRuleName {
				disabled.Steps[i].Enabled = false
			}
		}
		if unfused, _, err := ApplyOptimizationRecipe(b.req, "cuda:0", disabled); err != nil ||
			hasOp(unfused, hcPostPreRMSNormWorkerOp) || !hasOp(unfused, hcPostResidualWorkerOp) {
			t.Fatalf("disabled replay err=%v ops=%v", err, opNamesOf(unfused))
		}
	})
}

func TestRewriteDefineFunction_HCPostPreRMSNorm_Bailouts(t *testing.T) {
	mut := func(fn func(*hcPostPreOpts)) hcPostPreOpts {
		o := defaultHCPostPreOpts([]int64{1, 2}, 4, 64)
		fn(&o)
		return o
	}
	cases := []struct {
		name string
		opts hcPostPreOpts
	}{
		{"pre_mix_depends_on_x_next", mut(func(o *hcPostPreOpts) { o.preMixAfterPost = true })},
		{"weight_after_post", mut(func(o *hcPostPreOpts) { o.weightAfterPost = true })},
		{"mutation_barrier", mut(func(o *hcPostPreOpts) { o.barrier = true })},
		{"cast_between_post_and_pre", mut(func(o *hcPostPreOpts) { o.castX = true })},
		{"hc_exceeds_max", mut(func(o *hcPostPreOpts) { o.hc, o.preHC, o.combCols = 17, 17, 17 })},
		{"mismatched_pre_mix_shape", mut(func(o *hcPostPreOpts) { o.preHC = 2 })},
		{"mismatched_y_shape", mut(func(o *hcPostPreOpts) { o.yHidden = 32 })},
		{"mismatched_comb_shape", mut(func(o *hcPostPreOpts) { o.combCols = 2 })},
		{"mismatched_weight_shape", mut(func(o *hcPostPreOpts) { o.weightHidden = 32 })},
		{"mismatched_post_output_dtype", mut(func(o *hcPostPreOpts) { o.postOutDtype = "float16" })},
		{"mismatched_pre_output_dtype", mut(func(o *hcPostPreOpts) { o.preOutDtype = "float32" })},
		{"unsupported_dtype_float64", mut(func(o *hcPostPreOpts) { o.dtype, o.postOutDtype, o.preOutDtype = "float64", "float64", "float64" })},
		{"unsupported_weight_dtype_int64", mut(func(o *hcPostPreOpts) { o.wDt = "int64" })},
		{"negative_eps", mut(func(o *hcPostPreOpts) { o.eps = -1e-6 })},
		{"nan_eps", mut(func(o *hcPostPreOpts) { o.eps = math.NaN() })},
		{"none_eps", mut(func(o *hcPostPreOpts) { o.noneEps = true })},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, summary := rewriteDefineFunctionForDevice(buildHCPostPreReq(tc.opts), "cuda:0"); len(summary) != 0 {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, summary)
			}
		})
	}
}
