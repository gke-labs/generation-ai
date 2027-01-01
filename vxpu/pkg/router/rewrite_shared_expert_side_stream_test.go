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

type sharedExpertTestOpts struct {
	sharedBeforeRouted  bool
	singleOp            string // "", fp8BlockLinearWorkerOp, or fp8BlockLinearSwiGLUWorkerOp
	withBias            bool
	omitDefaults        bool
	noneResidual        bool
	noRoutedOps         bool
	dependOnRoutedAct   bool
	dependOnRouterIdx   bool
	escapeShOut         bool
	escapeShMid         bool
	rawFP8SwiGLUUnfused bool
	alreadySide         bool
	alreadyWait         bool
	priorClosedSideSpan bool
	enclosingSideSpan   bool
	interveningOp       string // "", "copy_", "alias_copy_", "add_", "hc_post_pre_wait"
}

func newSharedExpertBaseGraph() *fnGraphBuilder {
	const (
		M, H, shI, rI, E, topK int64 = 1, 64, 32, 32, 4, 2
	)
	// Slots: 0:h_in 1:gate_w 2:gate_b 3:r_gu_w 4:r_gu_s 5:r_dn_w 6:r_dn_s
	//        7:sh_gu_w 8:sh_gu_s 9:sh_dn_w 10:sh_dn_s 11:sh_bias 12:other_buf
	//        13:pre_act 14:pre_idx 15:pre_wt 16:x_hc 17:hc_fn 18:hc_sc 19:hc_base 20:norm_w
	b := newFnGraph("shared_expert_moe",
		testSlotMeta("bfloat16", M, H), testSlotMeta("bfloat16", E, H), testSlotMeta("float32", E),
		testSlotMeta("uint8", E, 2*rI, H/2), testSlotMeta("float32", E, 2*rI, H/32),
		testSlotMeta("uint8", E, H, rI/2), testSlotMeta("float32", E, H, rI/32),
		testSlotMeta("float8_e4m3fn", 2*shI, H), testSlotMeta("float32", 1, 1),
		testSlotMeta("float8_e4m3fn", H, shI), testSlotMeta("float32", 1, 1),
		testSlotMeta("bfloat16", H), testSlotMeta("bfloat16", M, H),
		testSlotMeta("bfloat16", M, topK, rI), testSlotMeta("int64", M, topK), testSlotMeta("float32", M, topK),
		testSlotMeta("bfloat16", 1, 1, 4, H), testSlotMeta("float32", 24, 4*H),
		testSlotMeta("float32", 3), testSlotMeta("float32", 24), testSlotMeta("bfloat16", H),
	)
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}}}
	return b
}

func emitTestHCMixes(b *fnGraphBuilder, sideStream bool) uint32 {
	return b.addOp(&pb.FunctionOp{
		Op: hcMixesWorkerOp, UnpackOutputs: 3,
		Args: []*pb.OpArg{
			slotArg(16), slotArg(17), slotArg(18), slotArg(19),
			intOpArg(4), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-20}},
			{Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}, boolOpArg(sideStream),
		},
	}, testSlotMeta("float32", 1, 1, 4), testSlotMeta("float32", 1, 1, 4), testSlotMeta("float32", 1, 1, 4, 4))
}

func emitTestHCPostPre(b *fnGraphBuilder, ySlot, mixSlot uint32, waitSideStream bool) uint32 {
	return b.addOp(&pb.FunctionOp{
		Op: hcPostPreRMSNormWorkerOp, UnpackOutputs: 2,
		Args: []*pb.OpArg{
			slotArg(ySlot), slotArg(16), slotArg(mixSlot + 1), slotArg(mixSlot + 2),
			slotArg(mixSlot), slotArg(20), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}, boolOpArg(waitSideStream),
		},
	}, testSlotMeta("bfloat16", 1, 1, 4, 64), testSlotMeta("bfloat16", 1, 1, 64))
}

func emitTestSharedBranch(b *fnGraphBuilder, h, routedAct, topIdx uint32, o sharedExpertTestOpts) (shMid, shOut uint32) {
	const M, H, shI, topK int64 = 1, 64, 32, 2
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	shIn := h
	if o.dependOnRoutedAct {
		shIn = b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(routedAct), intSeqOpArg([]int64{M, H})}}, testSlotMeta("bfloat16", M, H))
	} else if o.dependOnRouterIdx {
		idxF := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(topIdx)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}}}}, testSlotMeta("bfloat16", M, topK))
		idxSum := b.addOp(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{slotArg(idxF), intSeqOpArg([]int64{-1}), boolOpArg(true)}}, testSlotMeta("bfloat16", M, 1))
		shIn = b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(h), slotArg(idxSum)}}, testSlotMeta("bfloat16", M, H))
	}
	biasArg := none
	if o.withBias {
		biasArg = slotArg(11)
	}
	fp8Args := func(x, w, s uint32, swiglu bool, bias *pb.OpArg) []*pb.OpArg {
		args := []*pb.OpArg{slotArg(x), slotArg(w), slotArg(s)}
		if o.omitDefaults {
			return args
		}
		args = append(args, bias, intOpArg(64), intOpArg(64))
		if swiglu {
			args = append(args, &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}})
		}
		if o.alreadySide {
			args = append(args, boolOpArg(true))
		}
		return args
	}
	switch o.singleOp {
	case fp8BlockLinearWorkerOp:
		return 0, b.addOp(&pb.FunctionOp{Op: fp8BlockLinearWorkerOp, Args: fp8Args(shIn, 9, 10, false, biasArg), ProvenanceId: 1}, testSlotMeta("bfloat16", M, H))
	case fp8BlockLinearSwiGLUWorkerOp:
		return 0, b.addOp(&pb.FunctionOp{Op: fp8BlockLinearSwiGLUWorkerOp, Args: fp8Args(shIn, 7, 8, true, none), ProvenanceId: 1}, testSlotMeta("bfloat16", M, shI))
	}
	if o.rawFP8SwiGLUUnfused {
		gu := b.addOp(&pb.FunctionOp{Op: fp8BlockLinearWorkerOp, Args: fp8Args(shIn, 7, 8, false, none), ProvenanceId: 1}, testSlotMeta("bfloat16", M, 2*shI))
		gate := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(gu), intOpArg(1), intOpArg(0), intOpArg(shI)}}, testSlotMeta("bfloat16", M, shI))
		up := b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(gu), intOpArg(1), intOpArg(shI), intOpArg(2 * shI)}}, testSlotMeta("bfloat16", M, shI))
		act := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(gate)}}, testSlotMeta("bfloat16", M, shI))
		shMid = b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(act), slotArg(up)}}, testSlotMeta("bfloat16", M, shI))
	} else {
		shMid = b.addOp(&pb.FunctionOp{Op: fp8BlockLinearSwiGLUWorkerOp, Args: fp8Args(shIn, 7, 8, true, none), ProvenanceId: 1}, testSlotMeta("bfloat16", M, shI))
	}
	shOut = b.addOp(&pb.FunctionOp{Op: fp8BlockLinearWorkerOp, Args: fp8Args(shMid, 9, 10, false, biasArg), ProvenanceId: 1}, testSlotMeta("bfloat16", M, H))
	return shMid, shOut
}

func emitSharedExpertLayer(b *fnGraphBuilder, hIn uint32, o sharedExpertTestOpts) (out, shMid, shOut uint32) {
	const M, H, rI, topK int64 = 1, 64, 32, 2
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	h := b.addOp(&pb.FunctionOp{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(hIn), intSeqOpArg([]int64{M, H})}}, testSlotMeta("bfloat16", M, H))

	var topIdx, topW, routedAct uint32
	emitRouted := func() {
		if o.noRoutedOps {
			topIdx, topW, routedAct = 14, 15, 13
			return
		}
		rOut := b.addOp(&pb.FunctionOp{
			Op: moeRouterTopKWorkerOp, UnpackOutputs: 2, ProvenanceId: 1,
			Args: []*pb.OpArg{
				slotArg(h), slotArg(1), slotArg(2), intOpArg(topK),
				{Kind: &pb.OpArg_StringVal{StringVal: "sqrtsoftplus"}}, {Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
				boolOpArg(true), {Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
			},
		}, testSlotMeta("int64", M, topK), testSlotMeta("float32", M, topK))
		topIdx, topW = rOut, rOut+1
		routedAct = b.addOp(&pb.FunctionOp{
			Op: fp4IndexedMatvecSwiGLUWorkerOp, ProvenanceId: 1,
			Args: []*pb.OpArg{slotArg(h), slotArg(3), slotArg(4), slotArg(topIdx), {Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}}},
		}, testSlotMeta("bfloat16", M, topK, rI))
	}
	emitIntervening := func() {
		switch o.interveningOp {
		case "copy_":
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(12), slotArg(0)}}, testSlotMeta("bfloat16", M, H))
		case "alias_copy_":
			al := b.addOp(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(0)}}, testSlotMeta("bfloat16", M, H))
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(al), slotArg(12)}}, testSlotMeta("bfloat16", M, H))
		case "add_":
			b.addOp(&pb.FunctionOp{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(12), slotArg(0)}}, testSlotMeta("bfloat16", M, H))
		case "hc_post_pre_wait":
			mix := emitTestHCMixes(b, false)
			y3d := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(12), intSeqOpArg([]int64{1, 1, H})}}, testSlotMeta("bfloat16", 1, 1, H))
			emitTestHCPostPre(b, y3d, mix, true)
		}
	}

	if o.sharedBeforeRouted {
		shMid, shOut = emitTestSharedBranch(b, h, routedAct, topIdx, o)
		emitIntervening()
		emitRouted()
	} else {
		emitRouted()
		emitIntervening()
		shMid, shOut = emitTestSharedBranch(b, h, routedAct, topIdx, o)
	}
	resArg := slotArg(shOut)
	if o.noneResidual {
		resArg = none
	}
	joinArgs := []*pb.OpArg{slotArg(routedAct), slotArg(5), slotArg(6), slotArg(topIdx), slotArg(topW), resArg}
	if o.alreadyWait {
		joinArgs = append(joinArgs, boolOpArg(true))
	}
	out = b.addOp(&pb.FunctionOp{Op: fp4IndexedMatvecWeightedSumWorkerOp, Args: joinArgs, ProvenanceId: 1}, testSlotMeta("bfloat16", M, H))
	return out, shMid, shOut
}

func buildSharedExpertReq(o sharedExpertTestOpts) *pb.DefineFunctionRequest {
	b := newSharedExpertBaseGraph()
	var encMix uint32
	if o.priorClosedSideSpan {
		mix := emitTestHCMixes(b, true)
		y3d := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(0), intSeqOpArg([]int64{1, 1, 64})}}, testSlotMeta("bfloat16", 1, 1, 64))
		emitTestHCPostPre(b, y3d, mix, true)
	}
	if o.enclosingSideSpan {
		encMix = emitTestHCMixes(b, true)
	}
	out, shMid, shOut := emitSharedExpertLayer(b, 0, o)
	if o.enclosingSideSpan {
		y3d := b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(out), intSeqOpArg([]int64{1, 1, 64})}}, testSlotMeta("bfloat16", 1, 1, 64))
		out = emitTestHCPostPre(b, y3d, encMix, true) + 1
	}
	b.req.OutputSlots = []uint32{out}
	if o.escapeShOut {
		b.req.OutputSlots = append(b.req.OutputSlots, shOut)
	}
	if o.escapeShMid {
		b.req.OutputSlots = append(b.req.OutputSlots, shMid)
	}
	return b.req
}

func TestScheduleSharedExpertSideStream_Positive(t *testing.T) {
	t.Run("deepseek_order_hoists_and_rewrites", func(t *testing.T) {
		req := buildSharedExpertReq(sharedExpertTestOpts{withBias: true})
		orig := proto.CloneOf(req)

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if !proto.Equal(req, orig) {
			t.Fatal("rewriteDefineFunctionForDevice mutated caller request")
		}
		if ruleCount(summary, sharedExpertSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want %s applied once", summary, sharedExpertSideStreamRuleName)
		}
		wantOrder := []string{
			"aten.reshape.default", fp8BlockLinearSwiGLUWorkerOp, fp8BlockLinearWorkerOp,
			moeRouterTopKWorkerOp, fp4IndexedMatvecSwiGLUWorkerOp, fp4IndexedMatvecWeightedSumWorkerOp,
		}
		ops := got.GetOps()
		if len(ops) != len(wantOrder) {
			t.Fatalf("len(ops) = %d, want %d", len(ops), len(wantOrder))
		}
		for i, want := range wantOrder {
			if ops[i].GetOp() != want {
				t.Fatalf("ops[%d] = %s, want %s", i, ops[i].GetOp(), want)
			}
		}
		if !ops[1].GetArgs()[7].GetBoolVal() || !ops[2].GetArgs()[6].GetBoolVal() || ops[2].GetArgs()[3].GetValueSlot() != 11 || !ops[5].GetArgs()[6].GetBoolVal() {
			t.Fatalf("side_stream/wait_side_stream/bias mismatch: swi=%+v lin=%+v join=%+v", ops[1], ops[2], ops[5])
		}
		if _, sum2 := rewriteDefineFunctionForDevice(got, "cuda:0"); ruleCount(sum2, sharedExpertSideStreamRuleName) != 0 {
			t.Fatalf("second pass unexpectedly rewrote again: summary=%v", sum2)
		}
	})

	for _, tc := range []struct {
		name string
		opts sharedExpertTestOpts
	}{
		{"shared_already_before_routed", sharedExpertTestOpts{sharedBeforeRouted: true}},
		{"single_linear_omitted_defaults", sharedExpertTestOpts{singleOp: fp8BlockLinearWorkerOp, omitDefaults: true}},
		{"single_swiglu", sharedExpertTestOpts{singleOp: fp8BlockLinearSwiGLUWorkerOp}},
		{"two_op_omitted_defaults", sharedExpertTestOpts{omitDefaults: true}},
		{"prior_closed_side_stream_span", sharedExpertTestOpts{priorClosedSideSpan: true}},
		{"composes_after_fp8_swiglu_fusion", sharedExpertTestOpts{rawFP8SwiGLUUnfused: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, sum := rewriteDefineFunctionForDevice(buildSharedExpertReq(tc.opts), "cuda:0")
			if ruleCount(sum, sharedExpertSideStreamRuleName) != 1 {
				t.Fatalf("summary = %v, want 1", sum)
			}
			last := got.GetOps()[len(got.GetOps())-1]
			if last.GetOp() != fp4IndexedMatvecWeightedSumWorkerOp || !last.GetArgs()[6].GetBoolVal() {
				t.Fatalf("join op missing wait_side_stream=true: %+v", last)
			}
		})
	}

	t.Run("two_consecutive_moe_layers", func(t *testing.T) {
		b := newSharedExpertBaseGraph()
		out0, _, _ := emitSharedExpertLayer(b, 0, sharedExpertTestOpts{})
		out1, _, _ := emitSharedExpertLayer(b, out0, sharedExpertTestOpts{})
		b.req.OutputSlots = []uint32{out1}
		if _, sum := rewriteDefineFunctionForDevice(b.req, "cuda:0"); ruleCount(sum, sharedExpertSideStreamRuleName) != 2 {
			t.Fatalf("summary = %v, want 2 consecutive layers matched", sum)
		}
	})
}

func TestScheduleSharedExpertSideStream_FailClosed(t *testing.T) {
	t.Run("non_cuda_targets", func(t *testing.T) {
		req := buildSharedExpertReq(sharedExpertTestOpts{})
		for _, dev := range []string{"cpu", "tpu:0"} {
			if got, sum := rewriteDefineFunctionForDevice(req, dev); ruleCount(sum, sharedExpertSideStreamRuleName) != 0 || got != req {
				t.Fatalf("device %s unexpectedly rewrote: summary=%v", dev, sum)
			}
		}
	})

	for _, tc := range []struct {
		name string
		opts sharedExpertTestOpts
	}{
		{"none_residual", sharedExpertTestOpts{noneResidual: true}},
		{"no_routed_ops", sharedExpertTestOpts{noRoutedOps: true}},
		{"depend_on_routed_act", sharedExpertTestOpts{dependOnRoutedAct: true}},
		{"depend_on_router_idx", sharedExpertTestOpts{dependOnRouterIdx: true}},
		{"escape_sh_out", sharedExpertTestOpts{escapeShOut: true}},
		{"escape_sh_mid_deepseek_order", sharedExpertTestOpts{escapeShMid: true}},
		{"impure_copy_in_span", sharedExpertTestOpts{interveningOp: "copy_"}},
		{"impure_alias_copy_in_span", sharedExpertTestOpts{interveningOp: "alias_copy_"}},
		{"unknown_impure_barrier", sharedExpertTestOpts{interveningOp: "add_"}},
		{"intervening_hc_post_pre_wait", sharedExpertTestOpts{interveningOp: "hc_post_pre_wait"}},
		{"enclosing_side_stream_span", sharedExpertTestOpts{enclosingSideSpan: true}},
		{"already_side_stream", sharedExpertTestOpts{alreadySide: true}},
		{"already_wait_side_stream", sharedExpertTestOpts{alreadyWait: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, sum := rewriteDefineFunctionForDevice(buildSharedExpertReq(tc.opts), "cuda:0"); ruleCount(sum, sharedExpertSideStreamRuleName) != 0 {
				t.Fatalf("case %s unexpectedly matched: summary=%v", tc.name, sum)
			}
		})
	}

	t.Run("escaped_sh_mid_before_routed_keeps_sh_mid_on_main_stream", func(t *testing.T) {
		got, sum := rewriteDefineFunctionForDevice(buildSharedExpertReq(sharedExpertTestOpts{sharedBeforeRouted: true, escapeShMid: true}), "cuda:0")
		if ruleCount(sum, sharedExpertSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want 1 (only sh_out on side stream)", sum)
		}
		for _, op := range got.GetOps() {
			forks, _ := opSideStreamFlags(op)
			if op.GetOp() == fp8BlockLinearSwiGLUWorkerOp && forks {
				t.Fatalf("escaped sh_mid must remain on main stream, got %+v", op)
			}
		}
	})
}

func TestScheduleSharedExpertSideStream_SpeculativeWhileLoopWidening(t *testing.T) {
	req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1})
	wlIdx := slices.IndexFunc(req.GetOps(), func(op *pb.FunctionOp) bool { return op.GetWhileLoop() != nil })
	if wlIdx < 0 {
		t.Fatal("fixture missing WhileLoopOp")
	}

	// Body inputs 9 ([64,64] fp8) and 10 ([1,1] fp32) provide valid 2*shI x H weights for SwiGLU (shI=32);
	// append only the down-projection weight [64,32] fp8 and scale [1,1] fp32 as invariants.
	const H, shI int64 = 64, 32
	req = appendWhileLoopInvariants(req, wlIdx, testSlotMeta("float8_e4m3fn", H, shI), testSlotMeta("float32", 1, 1))
	body := req.GetOps()[wlIdx].GetWhileLoop().GetBody()
	shDNW, shDNS := body.GetNumInputs()-2, body.GetNumInputs()-1

	var hMoEFlatSlot, topIdxSlot, topWSlot, actFP4Slot, downWSlot, downSSlot, moeSumSlot uint32
	downIdx, moeSumIdx := -1, -1
	slot := body.GetNumInputs()
	for i, op := range body.GetOps() {
		switch op.GetOp() {
		case moeRouterTopKWorkerOp:
			hMoEFlatSlot, topIdxSlot, topWSlot = op.GetArgs()[0].GetValueSlot(), slot, slot+1
		case fp4IndexedMatvecSwiGLUWorkerOp:
			actFP4Slot = slot
		case fp4IndexedMatvecWorkerOp:
			downIdx, downWSlot, downSSlot = i, op.GetArgs()[1].GetValueSlot(), op.GetArgs()[2].GetValueSlot()
		case TPAllReduceSumOp:
			if downIdx >= 0 && moeSumIdx < 0 {
				moeSumIdx, moeSumSlot = i-1, op.GetArgs()[0].GetValueSlot()
			}
		}
		slot += uint32(max(int(op.GetUnpackOutputs()), 1))
	}

	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}
	replaceBodyOpRange(body, downIdx, moeSumIdx+1, moeSumSlot, []*pb.FunctionOp{
		{Op: fp8BlockLinearSwiGLUWorkerOp, Args: []*pb.OpArg{slotArg(hMoEFlatSlot), slotArg(9), slotArg(10), none, intOpArg(64), intOpArg(64), {Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}}}},
		{Op: fp8BlockLinearWorkerOp, Args: []*pb.OpArg{slotArg(0), slotArg(shDNW), slotArg(shDNS), none, intOpArg(64), intOpArg(64)}},
		{Op: fp4IndexedMatvecWeightedSumWorkerOp, Args: []*pb.OpArg{slotArg(actFP4Slot), slotArg(downWSlot), slotArg(downSSlot), slotArg(topIdxSlot), slotArg(topWSlot), slotArg(0)}},
	}, []*pb.SlotMeta{testSlotMeta("bfloat16", 1, shI), testSlotMeta("bfloat16", 1, H), testSlotMeta("bfloat16", 1, H)})

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if ruleCount(summary, sharedExpertSideStreamRuleName) != 1 || ruleCount(summary, whileLoopSpeculationRuleName) != 1 {
		t.Fatalf("summary = %v, want %s and %s applied once", summary, sharedExpertSideStreamRuleName, whileLoopSpeculationRuleName)
	}
	vb := firstSpeculativePlan(got.GetOps()).GetVerifyBody()
	if vb == nil {
		t.Fatal("expected attached speculative verify body")
	}
	vOps := vb.GetOps()
	swiIdx := slices.IndexFunc(vOps, func(op *pb.FunctionOp) bool { return op.GetOp() == fp8BlockLinearSwiGLUWorkerOp })
	linIdx := slices.IndexFunc(vOps, func(op *pb.FunctionOp) bool {
		f, _ := opSideStreamFlags(op)
		return op.GetOp() == fp8BlockLinearWorkerOp && f
	})
	routerIdx := slices.IndexFunc(vOps, func(op *pb.FunctionOp) bool { return op.GetOp() == moeRouterTopKWorkerOp })
	joinIdx := slices.IndexFunc(vOps, func(op *pb.FunctionOp) bool { return op.GetOp() == fp4IndexedMatvecWeightedSumWorkerOp })
	if swiIdx < 0 || linIdx != swiIdx+1 || routerIdx <= linIdx || joinIdx <= routerIdx ||
		!vOps[swiIdx].GetArgs()[7].GetBoolVal() || !vOps[linIdx].GetArgs()[6].GetBoolVal() || !vOps[joinIdx].GetArgs()[6].GetBoolVal() {
		t.Fatalf("verify body order/flags mismatch: swi=%d lin=%d router=%d join=%d", swiIdx, linIdx, routerIdx, joinIdx)
	}
	vSlot := vb.GetNumInputs()
	for i, op := range vOps {
		if want := map[int][]int64{swiIdx: {5, shI}, linIdx: {5, H}, joinIdx: {5, H}}[i]; want != nil {
			if sh := vb.GetSlotMeta()[vSlot].GetShape(); !slices.Equal(sh, want) {
				t.Fatalf("widened op %d (%s) shape = %v, want %v", i, op.GetOp(), sh, want)
			}
		}
		vSlot += uint32(max(int(op.GetUnpackOutputs()), 1))
	}
}

func appendWhileLoopInvariants(req *pb.DefineFunctionRequest, wlIdx int, metas ...*pb.SlotMeta) *pb.DefineFunctionRequest {
	out := proto.CloneOf(req)
	n := uint32(len(metas))
	shiftSlots := func(ops []*pb.FunctionOp, outs []uint32, from uint32) {
		for _, op := range ops {
			visitOpValueSlots(op, func(s *uint32) bool {
				if *s >= from {
					*s += n
				}
				return true
			})
		}
		for i := range outs {
			if outs[i] >= from {
				outs[i] += n
			}
		}
	}
	origIn := out.GetNumInputs()
	out.NumInputs += n
	out.SlotMeta = slices.Insert(out.SlotMeta, int(origIn), metas...)
	shiftSlots(out.Ops, out.OutputSlots, origIn)
	wl := out.Ops[wlIdx].WhileLoop
	for k := range n {
		wl.InvariantSlots = append(wl.InvariantSlots, origIn+k)
	}
	for _, sub := range []*pb.FunctionSubgraph{wl.Cond, wl.Body} {
		origSubIn := sub.GetNumInputs()
		sub.NumInputs += n
		sub.SlotMeta = slices.Insert(sub.SlotMeta, int(origSubIn), metas...)
		shiftSlots(sub.Ops, sub.OutputSlots, origSubIn)
	}
	return out
}

func replaceBodyOpRange(body *pb.FunctionSubgraph, startIdx, endIdx int, oldOutSlot uint32, newOps []*pb.FunctionOp, newMetas []*pb.SlotMeta) {
	cur := body.GetNumInputs()
	var oldStart, oldEnd uint32
	for i, op := range body.Ops {
		if i == startIdx {
			oldStart = cur
		}
		cur += uint32(max(int(op.GetUnpackOutputs()), 1))
		if i+1 == endIdx {
			oldEnd = cur
		}
	}
	newOps[1].Args[0], newOps[2].Args[5] = slotArg(oldStart), slotArg(oldStart+1)
	delta := len(newMetas) - int(oldEnd-oldStart)
	remap := func(s *uint32) bool {
		if *s == oldOutSlot {
			*s = oldStart + 2
		} else if *s >= oldEnd {
			*s = uint32(int(*s) + delta)
		}
		return true
	}
	for i := endIdx; i < len(body.Ops); i++ {
		visitOpValueSlots(body.Ops[i], remap)
	}
	for i := range body.OutputSlots {
		remap(&body.OutputSlots[i])
	}
	body.Ops = slices.Replace(body.Ops, startIdx, endIdx, newOps...)
	body.SlotMeta = slices.Replace(body.SlotMeta, int(oldStart), int(oldEnd), newMetas...)
}
