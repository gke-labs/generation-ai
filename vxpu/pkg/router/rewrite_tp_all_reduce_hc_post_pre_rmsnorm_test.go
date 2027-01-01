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

type tpARHCPostPreOpts struct {
	lead                                []int64
	hc, hidden                          int64
	dtype                               string
	eps                                 float64
	omitEps, noneEps                    bool
	aliasY, flatViewY, castY, siluY     bool
	extraARUse, exportAR, extraAliasUse bool
	yAsWeight                           bool
	mutBarrier, collectiveBarrier       bool
	withExternalUses, boundWeight       bool
}

func defaultTPARHCPostPreOpts(lead []int64, hc, hidden int64) tpARHCPostPreOpts {
	return tpARHCPostPreOpts{
		lead: lead, hc: hc, hidden: hidden,
		dtype: "bfloat16", eps: 1e-20,
	}
}

func buildTPARHCPostPreReq(o tpARHCPostPreOpts) *pb.DefineFunctionRequest {
	resSh := append(slices.Clone(o.lead), o.hc, o.hidden)
	ySh := append(slices.Clone(o.lead), o.hidden)
	arSh := slices.Clone(ySh)
	if o.flatViewY {
		rows, _ := shapeProduct(o.lead)
		arSh = []int64{rows, o.hidden}
	}
	hcSh := append(slices.Clone(o.lead), o.hc)
	combSh := append(slices.Clone(o.lead), o.hc, o.hc)
	b := newFnGraph("tp_ar_hc_post_pre_rmsnorm_test",
		testSlotMeta(o.dtype, arSh...),
		testSlotMeta(o.dtype, resSh...),
		testSlotMeta("float32", hcSh...),
		testSlotMeta("float32", combSh...),
		testSlotMeta("float32", hcSh...),
		testSlotMeta(o.dtype, o.hidden),
	)
	if o.boundWeight {
		b.req.NumInputs = 5
		b.req.BoundInputHandles = []uint64{901}
	}
	arOut := b.addOp(&pb.FunctionOp{
		Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}, ProvenanceId: 1,
	}, testSlotMeta(o.dtype, arSh...))

	if o.mutBarrier {
		b.addOp(&pb.FunctionOp{
			Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(1), slotArg(1)},
		}, testSlotMeta(o.dtype, resSh...))
	}
	if o.collectiveBarrier {
		other := b.addOp(&pb.FunctionOp{
			Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(5)},
		}, testSlotMeta(o.dtype, o.hidden))
		b.req.OutputSlots = append(b.req.OutputSlots, other)
	}

	yForHC := arOut
	if o.flatViewY {
		yForHC = b.addOp(&pb.FunctionOp{
			Op: "aten.view.default", Args: []*pb.OpArg{slotArg(yForHC), intSeqOpArg(ySh)},
		}, testSlotMeta(o.dtype, ySh...))
	}
	if o.aliasY {
		yForHC = b.addOp(&pb.FunctionOp{
			Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(yForHC)},
		}, testSlotMeta(o.dtype, ySh...))
	}
	if o.castY {
		castDt := "float32"
		if o.dtype == "float32" {
			castDt = "bfloat16"
		}
		yForHC = b.addOp(&pb.FunctionOp{
			Op:     "aten._to_copy.default",
			Args:   []*pb.OpArg{slotArg(yForHC)},
			Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: dtypeArg(castDt)}},
		}, testSlotMeta(castDt, ySh...))
	}
	if o.siluY {
		yForHC = b.addOp(&pb.FunctionOp{
			Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(yForHC)},
		}, testSlotMeta(o.dtype, ySh...))
	}

	wSlot := uint32(5)
	if o.yAsWeight {
		wSlot = yForHC
	}
	hcArgs := []*pb.OpArg{
		slotArg(yForHC), slotArg(1), slotArg(2), slotArg(3), slotArg(4), slotArg(wSlot),
	}
	if o.noneEps {
		hcArgs = append(hcArgs, noneArg())
	} else if !o.omitEps {
		hcArgs = append(hcArgs, fltArg(o.eps))
	}
	hcOut := b.addOp(&pb.FunctionOp{
		Op: hcPostPreRMSNormWorkerOp, UnpackOutputs: 2, Args: hcArgs, ProvenanceId: 2,
	}, testSlotMeta(o.dtype, resSh...), testSlotMeta(o.dtype, ySh...))
	xNext, xNormed := hcOut, hcOut+1

	if o.extraARUse {
		extra := b.addOp(&pb.FunctionOp{
			Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(arOut)},
		}, testSlotMeta(o.dtype, arSh...))
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}
	if o.exportAR {
		b.req.OutputSlots = append(b.req.OutputSlots, arOut)
	}
	if o.extraAliasUse {
		extra := b.addOp(&pb.FunctionOp{
			Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(yForHC)},
		}, testSlotMeta(o.dtype, ySh...))
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}

	if o.withExternalUses {
		mlpOut := b.addOp(&pb.FunctionOp{
			Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(xNormed)},
		}, testSlotMeta(o.dtype, ySh...))
		b.req.OutputSlots = append(b.req.OutputSlots, xNext, mlpOut)
	} else {
		b.req.OutputSlots = append(b.req.OutputSlots, xNext, xNormed)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}, {}}}
	return b.req
}

func TestRewriteDefineFunction_TPAllReduceHCPostPreRMSNorm(t *testing.T) {
	mk := func(lead []int64, hc, hidden int64, fn func(*tpARHCPostPreOpts)) tpARHCPostPreOpts {
		o := defaultTPARHCPostPreOpts(lead, hc, hidden)
		fn(&o)
		return o
	}
	cases := []struct {
		name    string
		opts    tpARHCPostPreOpts
		wantOps []string
		wantEps float64
	}{
		{
			name:    "direct_deepseek_v41_bf16_with_external_uses",
			opts:    mk([]int64{1, 1}, 4, 5120, func(o *tpARHCPostPreOpts) { o.withExternalUses = true; o.boundWeight = true }),
			wantOps: []string{tpAllReduceHCPostPreRMSNormWorkerOp, "aten.silu.default"},
			wantEps: 1e-20,
		},
		{
			name: "same_shape_alias_and_default_eps",
			opts: mk([]int64{2, 3}, 4, 256, func(o *tpARHCPostPreOpts) {
				o.dtype, o.aliasY, o.omitEps = "float16", true, true
			}),
			wantOps: []string{tpAllReduceHCPostPreRMSNormWorkerOp},
			wantEps: hcPostPreRMSNormDefaultEps,
		},
		{
			name: "moe_2d_view_to_3d_before_hc",
			opts: mk([]int64{1, 1}, 4, 5120, func(o *tpARHCPostPreOpts) {
				o.flatViewY, o.aliasY = true, true
			}),
			wantOps: []string{"aten.reshape.default", tpAllReduceHCPostPreRMSNormWorkerOp},
			wantEps: 1e-20,
		},
		{
			name: "fp32_rank2_zero_eps",
			opts: mk(nil, 16, 64, func(o *tpARHCPostPreOpts) {
				o.dtype, o.eps = "float32", 0
			}),
			wantOps: []string{tpAllReduceHCPostPreRMSNormWorkerOp},
			wantEps: 0,
		},
	}

	blackwell := mustRooflineHardware(t, "g4-standard-48")
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildTPARHCPostPreReq(tc.opts)
			got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
			if len(summary) != 1 || summary[0].GetRule() != tpAllReduceHCPostPreRMSNormRuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("summary = %v, want [%s:1]", summary, tpAllReduceHCPostPreRMSNormRuleName)
			}
			if !slices.Equal(opNamesOf(got), tc.wantOps) {
				t.Fatalf("ops = %v, want %v", opNamesOf(got), tc.wantOps)
			}
			fusedIdx := slices.Index(opNamesOf(got), tpAllReduceHCPostPreRMSNormWorkerOp)
			fused := got.GetOps()[fusedIdx]
			wantYSlot := uint32(0)
			if tc.opts.flatViewY {
				wantYSlot = 6
			}
			if fused.GetUnpackOutputs() != 2 || len(fused.GetArgs()) != 7 ||
				fused.GetArgs()[0].GetValueSlot() != wantYSlot || fused.GetArgs()[1].GetValueSlot() != 1 ||
				fused.GetArgs()[2].GetValueSlot() != 2 || fused.GetArgs()[3].GetValueSlot() != 3 ||
				fused.GetArgs()[4].GetValueSlot() != 4 || fused.GetArgs()[5].GetValueSlot() != 5 ||
				fused.GetArgs()[6].GetFloatVal() != tc.wantEps || fused.GetProvenanceId() != 2 {
				t.Fatalf("unexpected fused op: %+v", fused)
			}
			// Roofline estimation must stay identical before and after fusing.
			beforeRoof := EstimateFunctionRoofline(req, blackwell)
			afterRoof := EstimateFunctionRoofline(got, blackwell)
			if beforeRoof.WeightBytes != afterRoof.WeightBytes || beforeRoof.FLOPs != afterRoof.FLOPs {
				t.Fatalf("roofline mismatch: before=%+v after=%+v", beforeRoof, afterRoof)
			}
			if tc.opts.boundWeight && afterRoof.WeightBytes != tc.opts.hidden*2 {
				t.Fatalf("WeightBytes = %d, want %d", afterRoof.WeightBytes, tc.opts.hidden*2)
			}
		})
	}

	t.Run("non_cuda_devices_do_not_rewrite", func(t *testing.T) {
		req := buildTPARHCPostPreReq(defaultTPARHCPostPreOpts([]int64{1, 1}, 4, 64))
		for _, dev := range []string{"cpu", "tpu:0", ""} {
			if got, sum := rewriteDefineFunctionForDevice(req, dev); got != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote with summary=%v", dev, sum)
			}
		}
	})

	t.Run("composes_from_raw_aten_and_replays_via_recipe", func(t *testing.T) {
		lead, hc, hidden := []int64{1, 1}, int64(4), int64(16)
		b := newFnGraph("tp_ar_hc_compose_test",
			testSlotMeta("bfloat16", 1, 1, hidden),
			testSlotMeta("bfloat16", 1, 1, hc, hidden),
			testSlotMeta("float32", 1, 1, hc),
			testSlotMeta("float32", 1, 1, hc, hc),
			testSlotMeta("float32", 1, 1, hc),
			testSlotMeta("bfloat16", hidden),
		)
		arOut := b.addOp(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(0)}}, testSlotMeta("bfloat16", 1, 1, hidden))
		afterPost, _ := appendHCPostResidualOps(b, arOut, 1, 2, 3, defaultHCPostResidualOpts(lead, hc, hidden))
		normed, _ := appendHCPreRMSNormOps(b, afterPost, 4, 5, defaultHCPreRMSNormOpts(lead, hc, hidden))
		b.req.OutputSlots = []uint32{afterPost, normed}
		b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}}}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		wantOps := []string{tpAllReduceHCPostPreRMSNormWorkerOp}
		if !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("ops = %v, want %v (summary=%v)", opNamesOf(got), wantOps, summary)
		}
		if ruleCount(summary, tpAllReduceHCPostPreRMSNormRuleName) != 1 || ruleCount(summary, hcPostPreRMSNormRuleName) != 1 {
			t.Fatalf("unexpected summary = %v", summary)
		}

		recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
		if replayed, _, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe); err != nil || !proto.Equal(replayed, got) {
			t.Fatalf("ApplyOptimizationRecipe err=%v ops=%v want=%v", err, opNamesOf(replayed), wantOps)
		}
		disabled := cloneOptimizationRecipe(recipe)
		for i := range disabled.Steps {
			if disabled.Steps[i].Rule == tpAllReduceHCPostPreRMSNormRuleName {
				disabled.Steps[i].Enabled = false
			}
		}
		unfused, _, err := ApplyOptimizationRecipe(b.req, "cuda:0", disabled)
		if err != nil || !slices.Equal(opNamesOf(unfused), []string{TPAllReduceSumOp, hcPostPreRMSNormWorkerOp}) {
			t.Fatalf("disabled replay err=%v ops=%v", err, opNamesOf(unfused))
		}
	})
}

func TestRewriteDefineFunction_TPAllReduceHCPostPreRMSNorm_Bailouts(t *testing.T) {
	mut := func(fn func(*tpARHCPostPreOpts)) tpARHCPostPreOpts {
		o := defaultTPARHCPostPreOpts([]int64{1, 2}, 4, 64)
		fn(&o)
		return o
	}
	cases := []struct {
		name string
		opts tpARHCPostPreOpts
	}{
		{"multi_consumer_op", mut(func(o *tpARHCPostPreOpts) { o.extraARUse = true })},
		{"exported_all_reduce_output", mut(func(o *tpARHCPostPreOpts) { o.exportAR = true })},
		{"multi_consumer_alias", mut(func(o *tpARHCPostPreOpts) { o.aliasY, o.extraAliasUse = true, true })},
		{"y_reused_as_weight", func() tpARHCPostPreOpts {
			o := defaultTPARHCPostPreOpts(nil, 4, 64)
			o.yAsWeight = true
			return o
		}()},
		{"mutation_barrier", mut(func(o *tpARHCPostPreOpts) { o.mutBarrier = true })},
		{"collective_barrier", mut(func(o *tpARHCPostPreOpts) { o.collectiveBarrier = true })},
		{"dtype_cast_between_ar_and_hc", mut(func(o *tpARHCPostPreOpts) { o.castY = true })},
		{"nonlinear_op_between_ar_and_hc", mut(func(o *tpARHCPostPreOpts) { o.siluY = true })},
		{"none_eps", mut(func(o *tpARHCPostPreOpts) { o.noneEps = true })},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, summary := rewriteDefineFunctionForDevice(buildTPARHCPostPreReq(tc.opts), "cuda:0"); len(summary) != 0 {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, summary)
			}
		})
	}
}
