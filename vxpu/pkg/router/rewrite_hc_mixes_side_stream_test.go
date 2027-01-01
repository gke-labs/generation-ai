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

type hcMixesSideStreamTestOpts struct {
	withCSA2Attn   bool
	withMoELayer   bool
	alreadyAdj     bool
	omitDefaults   bool
	dependOnY      bool
	dependOnYAlias bool
	sharedPreUse   bool
	exportPost     bool
	mutateXDirect  bool
	mutateXAlias   bool
	unknownImpure  bool
	alreadySide    bool
	alreadyWait    bool
}

func buildHCMixesSideStreamReq(o hcMixesSideStreamTestOpts) *pb.DefineFunctionRequest {
	const (
		B        int64 = 1
		S        int64 = 1
		hc       int64 = 4
		H        int64 = 64
		nHeads   int64 = 2
		headDim  int64 = 32
		halfRope int64 = 8
		sMax     int64 = 16
		mixW           = (2 + hc) * hc
		hcDim          = hc * H
	)
	resSh := []int64{B, S, hc, H}
	ySh := []int64{B, S, H}
	hcSh := []int64{B, S, hc}
	combSh := []int64{B, S, hc, hc}

	// Inputs:
	//   0: x [B, S, hc, H] bf16
	//   1: y_in [B, S, H] bf16
	//   2: hc_fn [mixW, hcDim] fp32
	//   3: hc_scale [3] fp32
	//   4: hc_base [mixW] fp32
	//   5: norm_w [H] bf16
	//   6: kv_cache [B, sMax, headDim] bf16
	//   7: q [B, S, nHeads, headDim] bf16
	//   8: k [B, S, headDim] bf16
	//   9: kv_norm_w [headDim] bf16
	//  10: cos [B, S, halfRope] fp32
	//  11: sin [B, S, halfRope] fp32
	//  12: cache_pos [1] int64
	//  13: attn_sink [nHeads] fp32
	b := newFnGraph("hc_mixes_side_stream_test",
		testSlotMeta("bfloat16", resSh...),
		testSlotMeta("bfloat16", ySh...),
		testSlotMeta("float32", mixW, hcDim),
		testSlotMeta("float32", 3),
		testSlotMeta("float32", mixW),
		testSlotMeta("bfloat16", H),
		testSlotMeta("bfloat16", B, sMax, headDim),
		testSlotMeta("bfloat16", B, S, nHeads, headDim),
		testSlotMeta("bfloat16", B, S, headDim),
		testSlotMeta("bfloat16", headDim),
		testSlotMeta("float32", B, S, halfRope),
		testSlotMeta("float32", B, S, halfRope),
		testSlotMeta("int64", 1),
		testSlotMeta("float32", nHeads),
	)

	addMix := func(xSlot uint32, prov uint32) (uint32, uint32, uint32) {
		args := []*pb.OpArg{slotArg(xSlot), slotArg(2), slotArg(3), slotArg(4)}
		if !o.omitDefaults {
			args = append(args, intArg(4), fltArg(1e-20), fltArg(1e-12))
			if o.alreadySide {
				args = append(args, boolOpArg(true))
			}
		}
		out := b.addOp(&pb.FunctionOp{
			Op: hcMixesWorkerOp, UnpackOutputs: 3, Args: args, ProvenanceId: prov,
		}, testSlotMeta("float32", hcSh...), testSlotMeta("float32", hcSh...), testSlotMeta("float32", combSh...))
		return out, out + 1, out + 2
	}

	addAR := func(ySlot, resSlot, postSlot, combSlot, preSlot uint32, prov uint32) (uint32, uint32) {
		args := []*pb.OpArg{slotArg(ySlot), slotArg(resSlot), slotArg(postSlot), slotArg(combSlot), slotArg(preSlot), slotArg(5)}
		if !o.omitDefaults {
			args = append(args, fltArg(1e-20))
			if o.alreadyWait {
				args = append(args, boolOpArg(true))
			}
		}
		out := b.addOp(&pb.FunctionOp{
			Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2, Args: args, ProvenanceId: prov,
		}, testSlotMeta("bfloat16", resSh...), testSlotMeta("bfloat16", ySh...))
		return out, out + 1
	}

	var pre, post, comb uint32
	ySlot := uint32(1)
	if o.dependOnY || o.dependOnYAlias {
		yBase := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", ySh...))
		ySlot = yBase
		if o.dependOnYAlias {
			ySlot = b.addOp(&pb.FunctionOp{
				Op: "aten.view.default", Args: []*pb.OpArg{slotArg(yBase), intSeqOpArg(ySh)},
			}, testSlotMeta("bfloat16", ySh...))
		}
		yU := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(yBase), intArg(2)}}, testSlotMeta("bfloat16", B, S, 1, H))
		yExp := b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(yU), intSeqOpArg(resSh)}}, testSlotMeta("bfloat16", resSh...))
		pre, post, comb = addMix(yExp, 1)
	} else {
		if !o.alreadyAdj {
			pre, post, comb = addMix(0, 1)
		}
		if o.withCSA2Attn {
			attnOut := b.addOp(&pb.FunctionOp{
				Op: csa2DecodeAttentionWorkerOp,
				Args: []*pb.OpArg{
					slotArg(7), slotArg(8), slotArg(9), slotArg(10), slotArg(11),
					slotArg(6), slotArg(12), slotArg(13),
					fltArg(0.17677669529663687), intArg(16), fltArg(1e-6),
				},
			}, testSlotMeta("bfloat16", B, S, nHeads, headDim))
			ySlot = b.addOp(&pb.FunctionOp{
				Op: "aten.view.default", Args: []*pb.OpArg{slotArg(attnOut), intSeqOpArg(ySh)},
			}, testSlotMeta("bfloat16", ySh...))
		} else if !o.alreadyAdj {
			ySlot = b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", ySh...))
		}
		if o.mutateXDirect {
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
		}
		if o.mutateXAlias {
			xAl := b.addOp(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(xAl), slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
		}
		if o.unknownImpure {
			b.addOp(&pb.FunctionOp{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(6), slotArg(6)}}, testSlotMeta("bfloat16", B, sMax, headDim))
		}
		if o.alreadyAdj {
			pre, post, comb = addMix(0, 1)
		}
	}

	xMid, hMoE := addAR(ySlot, 0, post, comb, pre, 2)
	if o.sharedPreUse {
		extra := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(pre)}}, testSlotMeta("float32", hcSh...))
		b.req.OutputSlots = append(b.req.OutputSlots, extra)
	}
	if o.exportPost {
		b.req.OutputSlots = append(b.req.OutputSlots, post)
	}

	if o.withMoELayer {
		pre2, post2, comb2 := addMix(xMid, 3)
		moeOut := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(hMoE)}}, testSlotMeta("bfloat16", ySh...))
		xNext, hNext := addAR(moeOut, xMid, post2, comb2, pre2, 4)
		b.req.OutputSlots = append(b.req.OutputSlots, xNext, hNext)
	} else {
		b.req.OutputSlots = append(b.req.OutputSlots, xMid, hMoE)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}, {}, {}, {}}}
	return b.req
}

func assertHCMixesSideStreamPair(t *testing.T, ops []*pb.FunctionOp, mixIdx, arIdx int, wantMixProv, wantARProv uint32, wantIters int64, wantNormEps, wantHCEps, wantEps float64) {
	t.Helper()
	if arIdx != mixIdx+1 {
		t.Fatalf("expected hc_mixes (%d) immediately before tp_all_reduce_hc_post_pre_rmsnorm (%d), ops=%v", mixIdx, arIdx, ops)
	}
	mix, ar := ops[mixIdx], ops[arIdx]
	if mix.GetOp() != hcMixesWorkerOp || mix.GetUnpackOutputs() != 3 || len(mix.GetArgs()) != 8 ||
		!mix.GetArgs()[7].GetBoolVal() || mix.GetArgs()[4].GetIntVal() != wantIters ||
		mix.GetArgs()[5].GetFloatVal() != wantNormEps || mix.GetArgs()[6].GetFloatVal() != wantHCEps ||
		mix.GetProvenanceId() != wantMixProv {
		t.Fatalf("unexpected hc_mixes op at %d: %+v", mixIdx, mix)
	}
	if ar.GetOp() != tpAllReduceHCPostPreRMSNormWorkerOp || ar.GetUnpackOutputs() != 2 || len(ar.GetArgs()) != 8 ||
		!ar.GetArgs()[7].GetBoolVal() || ar.GetArgs()[6].GetFloatVal() != wantEps ||
		ar.GetProvenanceId() != wantARProv {
		t.Fatalf("unexpected tp_all_reduce_hc_post_pre_rmsnorm op at %d: %+v", arIdx, ar)
	}
}

func TestRewriteDefineFunction_HCMixesSideStream(t *testing.T) {
	t.Run("attention_to_moe_and_moe_to_next_layer", func(t *testing.T) {
		req := buildHCMixesSideStreamReq(hcMixesSideStreamTestOpts{withCSA2Attn: true, withMoELayer: true})
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, hcMixesSideStreamRuleName) != 2 {
			t.Fatalf("summary = %v, want %s:2", summary, hcMixesSideStreamRuleName)
		}
		wantOps := []string{
			csa2DecodeAttentionWorkerOp,
			"aten.view.default",
			hcMixesWorkerOp,
			tpAllReduceHCPostPreRMSNormWorkerOp,
			"aten.silu.default",
			hcMixesWorkerOp,
			tpAllReduceHCPostPreRMSNormWorkerOp,
		}
		if !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("ops = %v, want %v", opNamesOf(got), wantOps)
		}
		assertHCMixesSideStreamPair(t, got.GetOps(), 2, 3, 1, 2, 4, 1e-20, 1e-12, 1e-20)
		assertHCMixesSideStreamPair(t, got.GetOps(), 5, 6, 3, 4, 4, 1e-20, 1e-12, 1e-20)
		// Pass must be idempotent once side_stream/wait_side_stream are set.
		if again, n := scheduleHCMixesSideStream(got); n != 0 || again != got {
			t.Fatalf("second scheduleHCMixesSideStream changed graph: count=%d", n)
		}
	})

	t.Run("already_adjacent_with_omitted_defaults", func(t *testing.T) {
		req := buildHCMixesSideStreamReq(hcMixesSideStreamTestOpts{alreadyAdj: true, omitDefaults: true})
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, hcMixesSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want %s:1", summary, hcMixesSideStreamRuleName)
		}
		assertHCMixesSideStreamPair(t, got.GetOps(), 0, 1, 1, 2, hcMixesDefaultIters, hcMixesDefaultNormEps, hcMixesDefaultHCEps, hcPostPreRMSNormDefaultEps)
	})

	t.Run("composes_after_tp_all_reduce_hc_post_pre_rmsnorm_fusion", func(t *testing.T) {
		req := buildHCMixesSideStreamReq(hcMixesSideStreamTestOpts{withCSA2Attn: true})
		// Replace fused tp_all_reduce_hc_post_pre_rmsnorm with unfused tp_all_reduce_sum + hc_post_pre_rmsnorm.
		orig := proto.CloneOf(req)
		arOp := orig.Ops[len(orig.Ops)-1]
		ySlot := arOp.Args[0].GetValueSlot()
		unfused := proto.CloneOf(orig)
		unfused.Ops = unfused.Ops[:len(unfused.Ops)-1]
		unfused.SlotMeta = unfused.SlotMeta[:len(unfused.SlotMeta)-2]
		arSumSlot := uint32(len(unfused.SlotMeta))
		unfused.Ops = append(unfused.Ops,
			&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(ySlot)}, ProvenanceId: 2},
			&pb.FunctionOp{
				Op: hcPostPreRMSNormWorkerOp, UnpackOutputs: 2, ProvenanceId: 2,
				Args: []*pb.OpArg{slotArg(arSumSlot), arOp.Args[1], arOp.Args[2], arOp.Args[3], arOp.Args[4], arOp.Args[5], arOp.Args[6]},
			},
		)
		unfused.SlotMeta = append(unfused.SlotMeta,
			proto.CloneOf(orig.SlotMeta[ySlot]),
			proto.CloneOf(orig.SlotMeta[len(orig.SlotMeta)-2]),
			proto.CloneOf(orig.SlotMeta[len(orig.SlotMeta)-1]),
		)
		unfused.OutputSlots = []uint32{arSumSlot + 1, arSumSlot + 2}

		got, summary := rewriteDefineFunctionForDevice(unfused, "cuda:0")
		if ruleCount(summary, tpAllReduceHCPostPreRMSNormRuleName) != 1 || ruleCount(summary, hcMixesSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want both %s and %s", summary, tpAllReduceHCPostPreRMSNormRuleName, hcMixesSideStreamRuleName)
		}
		assertHCMixesSideStreamPair(t, got.GetOps(), 2, 3, 1, 2, 4, 1e-20, 1e-12, 1e-20)
	})

	t.Run("non_cuda_devices_do_not_rewrite", func(t *testing.T) {
		req := buildHCMixesSideStreamReq(hcMixesSideStreamTestOpts{withCSA2Attn: true})
		for _, dev := range []string{"cpu", "tpu:0", ""} {
			if got, sum := rewriteDefineFunctionForDevice(req, dev); got != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote with summary=%v", dev, sum)
			}
		}
	})
}

func TestRewriteDefineFunction_HCMixesSideStream_Bailouts(t *testing.T) {
	cases := []struct {
		name string
		opts hcMixesSideStreamTestOpts
	}{
		{"data_dependency_on_y", hcMixesSideStreamTestOpts{dependOnY: true}},
		{"data_dependency_on_y_alias", hcMixesSideStreamTestOpts{dependOnYAlias: true}},
		{"shared_hc_mixes_output", hcMixesSideStreamTestOpts{sharedPreUse: true}},
		{"escaped_hc_mixes_output", hcMixesSideStreamTestOpts{exportPost: true}},
		{"direct_mutation_of_x", hcMixesSideStreamTestOpts{mutateXDirect: true}},
		{"aliased_mutation_of_x", hcMixesSideStreamTestOpts{mutateXAlias: true}},
		{"unknown_impure_op_between", hcMixesSideStreamTestOpts{unknownImpure: true}},
		{"already_side_stream", hcMixesSideStreamTestOpts{alreadySide: true}},
		{"already_wait_side_stream", hcMixesSideStreamTestOpts{alreadyWait: true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCMixesSideStreamReq(tc.opts)
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); ruleCount(sum, hcMixesSideStreamRuleName) != 0 || got != req {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, sum)
			}
		})
	}

	t.Run("while_loop_aliased_input_mutation_bails_out", func(t *testing.T) {
		// Outer WhileLoop passes the same outer slot as both x (body input 1) and kv_cache (body input 2).
		inner := buildHCMixesSideStreamReq(hcMixesSideStreamTestOpts{withCSA2Attn: true})
		// Replace body's kv_cache shape with x's shape by using a copy_ mutator on body input 6,
		// and wire outer slot 0 to both body inputs 0 and 6.
		b := newFnGraph("aliased_loop_outer", inner.SlotMeta[:14]...)
		cond := &pb.FunctionSubgraph{
			NumInputs:   14,
			Ops:         []*pb.FunctionOp{{Op: "aten.gt.Scalar", Args: []*pb.OpArg{slotArg(12), intArg(0)}}},
			OutputSlots: []uint32{14},
			SlotMeta:    append(slices.Clone(inner.SlotMeta[:14]), testSlotMeta("bool")),
		}
		body := &pb.FunctionSubgraph{
			NumInputs:   14,
			Ops:         []*pb.FunctionOp{inner.Ops[0], {Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(6), slotArg(0)}}, inner.Ops[3]},
			OutputSlots: []uint32{18},
			SlotMeta: append(slices.Clone(inner.SlotMeta[:14]),
				proto.CloneOf(inner.SlotMeta[14]), proto.CloneOf(inner.SlotMeta[15]), proto.CloneOf(inner.SlotMeta[16]),
				proto.CloneOf(inner.SlotMeta[0]),
				proto.CloneOf(inner.SlotMeta[0]), proto.CloneOf(inner.SlotMeta[1]),
			),
		}
		// Fix arOp in body to read y=slot 1, res=slot 0, post=15, comb=16, pre=14, weight=5.
		ar := proto.CloneOf(inner.Ops[3])
		ar.Args[0] = slotArg(1)
		body.Ops[2] = ar
		body.SlotMeta[6] = proto.CloneOf(inner.SlotMeta[0])
		inv := []uint32{1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 12, 13} // body slot 6 aliases carried slot 0!
		wlOut := b.addOp(&pb.FunctionOp{
			WhileLoop: &pb.WhileLoopOp{CarriedSlots: []uint32{0}, InvariantSlots: inv, Cond: cond, Body: body},
		}, proto.CloneOf(inner.SlotMeta[0]))
		b.req.OutputSlots = []uint32{wlOut}
		b.req.Provenance = inner.Provenance

		if _, sum := rewriteDefineFunctionForDevice(b.req, "cuda:0"); ruleCount(sum, hcMixesSideStreamRuleName) != 0 {
			t.Fatalf("aliased WhileLoop input unexpectedly rewrote: summary=%v", sum)
		}
	})
}

func TestRewriteDefineFunction_HCMixesSideStream_SpeculativeWhileLoop(t *testing.T) {
	// Start from the DeepSeek-V4.1 TP=4 CSA2 WhileLoop fixture and add a separate
	// hc_mixes op for the initial pre_mix / final MoE post_residual so the layer's
	// attention hc_mixes outputs are consumed solely by tp_all_reduce_hc_post_pre_rmsnorm.
	req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1})
	wlIdx := slices.IndexFunc(req.GetOps(), func(op *pb.FunctionOp) bool { return op.GetWhileLoop() != nil })
	if wlIdx < 0 {
		t.Fatal("fixture missing WhileLoopOp")
	}
	wl := req.GetOps()[wlIdx].GetWhileLoop()
	body := wl.GetBody()

	mixOpIdx, preNormIdx, postResIdx := -1, -1, -1
	mixOutStart := uint32(0)
	slot := body.GetNumInputs()
	for i, op := range body.GetOps() {
		switch op.GetOp() {
		case hcMixesWorkerOp:
			mixOpIdx = i
			mixOutStart = slot
		case hcPreRMSNormWorkerOp:
			preNormIdx = i
		case hcPostResidualWorkerOp:
			postResIdx = i
		}
		slot += uint32(max(int(op.GetUnpackOutputs()), 1))
	}
	if mixOpIdx < 0 || preNormIdx < 0 || postResIdx < 0 {
		t.Fatalf("fixture missing expected HC ops: mix=%d pre=%d post=%d", mixOpIdx, preNormIdx, postResIdx)
	}

	// Insert a cloned hc_mixes op immediately before mixOpIdx, shifting slots >= mixOutStart by 3.
	extraMix := proto.CloneOf(body.Ops[mixOpIdx])
	extraMetas := []*pb.SlotMeta{
		proto.CloneOf(body.SlotMeta[mixOutStart]),
		proto.CloneOf(body.SlotMeta[mixOutStart+1]),
		proto.CloneOf(body.SlotMeta[mixOutStart+2]),
	}
	for _, bop := range body.Ops {
		visitOpValueSlots(bop, func(s *uint32) bool {
			if *s >= mixOutStart {
				*s += 3
			}
			return true
		})
	}
	for j := range body.OutputSlots {
		if body.OutputSlots[j] >= mixOutStart {
			body.OutputSlots[j] += 3
		}
	}
	body.Ops = slices.Insert(body.Ops, mixOpIdx, extraMix)
	body.SlotMeta = slices.Insert(body.SlotMeta, int(mixOutStart), extraMetas...)
	// Route hc_pre_rmsnorm and the MoE hc_post_residual to extraMix outputs;
	// the original hc_mixes (now at mixOpIdx+1) feeds only tp_all_reduce_hc_post_pre_rmsnorm.
	body.Ops[preNormIdx+1].Args[1] = slotArg(mixOutStart)
	body.Ops[postResIdx+1].Args[2] = slotArg(mixOutStart + 1)
	body.Ops[postResIdx+1].Args[3] = slotArg(mixOutStart + 2)

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if ruleCount(summary, tpAllReduceHCPostPreRMSNormRuleName) != 1 ||
		ruleCount(summary, hcMixesSideStreamRuleName) != 1 ||
		ruleCount(summary, whileLoopSpeculationRuleName) != 1 {
		t.Fatalf("summary = %v, want tp_all_reduce_hc_post_pre_rmsnorm, hc_mixes_side_stream, and while_loop_speculation", summary)
	}

	gotWL := got.GetOps()[wlIdx].GetWhileLoop()
	gotBodyOps := gotWL.GetBody().GetOps()
	arIdx := slices.IndexFunc(gotBodyOps, func(op *pb.FunctionOp) bool { return op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp })
	mixIdx := arIdx - 1
	if arIdx <= 0 || gotBodyOps[mixIdx].GetOp() != hcMixesWorkerOp {
		t.Fatalf("body ops ordering mismatch: mixIdx=%d arIdx=%d ops=%v", mixIdx, arIdx, opNamesOfSub(gotBodyOps))
	}
	if len(gotBodyOps[mixIdx].GetArgs()) != 8 || !gotBodyOps[mixIdx].GetArgs()[7].GetBoolVal() ||
		len(gotBodyOps[arIdx].GetArgs()) != 8 || !gotBodyOps[arIdx].GetArgs()[7].GetBoolVal() {
		t.Fatalf("body side_stream/wait_side_stream flags not set: mix=%+v ar=%+v", gotBodyOps[mixIdx], gotBodyOps[arIdx])
	}

	plan := firstSpeculativePlan(got.GetOps())
	if plan == nil || plan.GetVerifyBody() == nil {
		t.Fatalf("expected attached speculative verify body, got %+v", plan)
	}
	vb := plan.GetVerifyBody()
	vOps := vb.GetOps()
	vARIdx := slices.IndexFunc(vOps, func(op *pb.FunctionOp) bool { return op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp })
	vMixIdx := vARIdx - 1
	if vARIdx <= 0 || vOps[vMixIdx].GetOp() != hcMixesWorkerOp {
		t.Fatalf("verify graph ordering mismatch: vMixIdx=%d vARIdx=%d", vMixIdx, vARIdx)
	}
	if len(vOps[vMixIdx].GetArgs()) != 8 || !vOps[vMixIdx].GetArgs()[7].GetBoolVal() ||
		len(vOps[vARIdx].GetArgs()) != 8 || !vOps[vARIdx].GetArgs()[7].GetBoolVal() {
		t.Fatalf("verify graph lost side_stream flags: mix=%+v ar=%+v", vOps[vMixIdx], vOps[vARIdx])
	}
	// Confirm widened verify-body shapes for both side-stream ops.
	vSlot := vb.GetNumInputs()
	for i, op := range vOps {
		if i == vMixIdx {
			for j, want := range [][]int64{{1, 5, 4}, {1, 5, 4}, {1, 5, 4, 4}} {
				if sh := vb.GetSlotMeta()[vSlot+uint32(j)].GetShape(); !slices.Equal(sh, want) {
					t.Fatalf("widened hc_mixes output %d shape = %v, want %v", j, sh, want)
				}
			}
		}
		if i == vARIdx {
			for j, want := range [][]int64{{1, 5, 4, 64}, {1, 5, 64}} {
				if sh := vb.GetSlotMeta()[vSlot+uint32(j)].GetShape(); !slices.Equal(sh, want) {
					t.Fatalf("widened tp_all_reduce_hc_post_pre_rmsnorm output %d shape = %v, want %v", j, sh, want)
				}
			}
		}
		vSlot += uint32(max(int(op.GetUnpackOutputs()), 1))
	}
}

func opNamesOfSub(ops []*pb.FunctionOp) []string {
	out := make([]string, len(ops))
	for i, op := range ops {
		out[i] = op.GetOp()
	}
	return out
}
