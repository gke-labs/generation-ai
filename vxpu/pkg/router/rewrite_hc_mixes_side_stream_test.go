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

type hcSideStreamOpts struct {
	withCSA2, withMoE, alreadyAdj, omitDefaults, depY, depYAlias bool
	sharedPre, exportPost, mutX, mutXAlias, badImpure            bool
	alreadySide, alreadyWait                                     bool
}

func buildHCSideStreamReq(o hcSideStreamOpts) *pb.DefineFunctionRequest {
	resSh, ySh, hcSh, combSh := []int64{1, 1, 4, 64}, []int64{1, 1, 64}, []int64{1, 1, 4}, []int64{1, 1, 4, 4}
	// 0:x 1:y 2:hc_fn 3:hc_scale 4:hc_base 5:norm_w 6:kv 7:q 8:k 9:kv_w 10:cos 11:sin 12:pos 13:sink
	b := newFnGraph("hc_side_stream",
		testSlotMeta("bfloat16", resSh...), testSlotMeta("bfloat16", ySh...),
		testSlotMeta("float32", 24, 256), testSlotMeta("float32", 3), testSlotMeta("float32", 24),
		testSlotMeta("bfloat16", 64), testSlotMeta("bfloat16", 1, 16, 32),
		testSlotMeta("bfloat16", 1, 1, 2, 32), testSlotMeta("bfloat16", 1, 1, 32), testSlotMeta("bfloat16", 32),
		testSlotMeta("float32", 1, 1, 8), testSlotMeta("float32", 1, 1, 8), testSlotMeta("int64", 1), testSlotMeta("float32", 2),
	)
	addMix := func(x, prov uint32) (uint32, uint32, uint32) {
		args := []*pb.OpArg{slotArg(x), slotArg(2), slotArg(3), slotArg(4)}
		if !o.omitDefaults {
			args = append(args, intArg(4), fltArg(1e-20), fltArg(1e-12))
			if o.alreadySide {
				args = append(args, boolOpArg(true))
			}
		}
		out := b.addOp(&pb.FunctionOp{Op: hcMixesWorkerOp, UnpackOutputs: 3, Args: args, ProvenanceId: prov},
			testSlotMeta("float32", hcSh...), testSlotMeta("float32", hcSh...), testSlotMeta("float32", combSh...))
		return out, out + 1, out + 2
	}
	addAR := func(y, res, post, comb, pre, prov uint32) (uint32, uint32) {
		args := []*pb.OpArg{slotArg(y), slotArg(res), slotArg(post), slotArg(comb), slotArg(pre), slotArg(5)}
		if !o.omitDefaults {
			args = append(args, fltArg(1e-20))
			if o.alreadyWait {
				args = append(args, boolOpArg(true))
			}
		}
		out := b.addOp(&pb.FunctionOp{Op: tpAllReduceHCPostPreRMSNormWorkerOp, UnpackOutputs: 2, Args: args, ProvenanceId: prov},
			testSlotMeta("bfloat16", resSh...), testSlotMeta("bfloat16", ySh...))
		return out, out + 1
	}

	var pre, post, comb uint32
	ySlot := uint32(1)
	if o.depY || o.depYAlias {
		yBase := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", ySh...))
		ySlot = yBase
		if o.depYAlias {
			ySlot = b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(yBase), intSeqOpArg(ySh)}}, testSlotMeta("bfloat16", ySh...))
		}
		u := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(yBase), intArg(2)}}, testSlotMeta("bfloat16", 1, 1, 1, 64))
		pre, post, comb = addMix(b.addOp(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(u), intSeqOpArg(resSh)}}, testSlotMeta("bfloat16", resSh...)), 1)
	} else {
		if !o.alreadyAdj {
			pre, post, comb = addMix(0, 1)
		}
		if o.withCSA2 {
			attn := b.addOp(&pb.FunctionOp{Op: csa2DecodeAttentionWorkerOp, Args: []*pb.OpArg{
				slotArg(7), slotArg(8), slotArg(9), slotArg(10), slotArg(11), slotArg(6), slotArg(12), slotArg(13),
				fltArg(0.17677669529663687), intArg(16), fltArg(1e-6),
			}}, testSlotMeta("bfloat16", 1, 1, 2, 32))
			ySlot = b.addOp(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(attn), intSeqOpArg(ySh)}}, testSlotMeta("bfloat16", ySh...))
		} else if !o.alreadyAdj {
			ySlot = b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", ySh...))
		}
		if o.mutX {
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
		}
		if o.mutXAlias {
			al := b.addOp(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
			b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(al), slotArg(0)}}, testSlotMeta("bfloat16", resSh...))
		}
		if o.badImpure {
			b.addOp(&pb.FunctionOp{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(6), slotArg(6)}}, testSlotMeta("bfloat16", 1, 16, 32))
		}
		if o.alreadyAdj {
			pre, post, comb = addMix(0, 1)
		}
	}
	xMid, hMoE := addAR(ySlot, 0, post, comb, pre, 2)
	if o.sharedPre {
		b.req.OutputSlots = append(b.req.OutputSlots, b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(pre)}}, testSlotMeta("float32", hcSh...)))
	}
	if o.exportPost {
		b.req.OutputSlots = append(b.req.OutputSlots, post)
	}
	if o.withMoE {
		pre2, post2, comb2 := addMix(xMid, 3)
		moe := b.addOp(&pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(hMoE)}}, testSlotMeta("bfloat16", ySh...))
		xNext, hNext := addAR(moe, xMid, post2, comb2, pre2, 4)
		b.req.OutputSlots = append(b.req.OutputSlots, xNext, hNext)
	} else {
		b.req.OutputSlots = append(b.req.OutputSlots, xMid, hMoE)
	}
	b.req.Provenance = &pb.FunctionProvenance{Entries: []*pb.OpProvenance{{}, {}, {}, {}, {}}}
	return b.req
}

func assertHCSideStreamPair(t *testing.T, ops []*pb.FunctionOp, mixIdx int, mixProv, arProv uint32, iters int64, normEps, hcEps, eps float64) {
	t.Helper()
	mix, ar := ops[mixIdx], ops[mixIdx+1]
	if mix.GetOp() != hcMixesWorkerOp || len(mix.GetArgs()) != 8 || !mix.GetArgs()[7].GetBoolVal() ||
		mix.GetArgs()[4].GetIntVal() != iters || mix.GetArgs()[5].GetFloatVal() != normEps ||
		mix.GetArgs()[6].GetFloatVal() != hcEps || mix.GetProvenanceId() != mixProv {
		t.Fatalf("unexpected hc_mixes at %d: %+v", mixIdx, mix)
	}
	if ar.GetOp() != tpAllReduceHCPostPreRMSNormWorkerOp || len(ar.GetArgs()) != 8 ||
		!ar.GetArgs()[7].GetBoolVal() || ar.GetArgs()[6].GetFloatVal() != eps || ar.GetProvenanceId() != arProv {
		t.Fatalf("unexpected tp_all_reduce_hc_post_pre_rmsnorm at %d: %+v", mixIdx+1, ar)
	}
}

func TestRewriteDefineFunction_HCMixesSideStream(t *testing.T) {
	t.Run("attention_to_moe_and_moe_to_next_layer", func(t *testing.T) {
		got, sum := rewriteDefineFunctionForDevice(buildHCSideStreamReq(hcSideStreamOpts{withCSA2: true, withMoE: true}), "cuda:0")
		wantOps := []string{
			csa2DecodeAttentionWorkerOp, "aten.view.default", hcMixesWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp,
			"aten.silu.default", hcMixesWorkerOp, tpAllReduceHCPostPreRMSNormWorkerOp,
		}
		if ruleCount(sum, hcMixesSideStreamRuleName) != 2 || !slices.Equal(opNamesOf(got), wantOps) {
			t.Fatalf("summary=%v ops=%v, want %s:2 and %v", sum, opNamesOf(got), hcMixesSideStreamRuleName, wantOps)
		}
		assertHCSideStreamPair(t, got.GetOps(), 2, 1, 2, 4, 1e-20, 1e-12, 1e-20)
		assertHCSideStreamPair(t, got.GetOps(), 5, 3, 4, 4, 1e-20, 1e-12, 1e-20)
		if again, n := scheduleHCMixesSideStream(got); n != 0 || again != got {
			t.Fatalf("pass not idempotent: count=%d", n)
		}
	})

	t.Run("already_adjacent_with_omitted_defaults", func(t *testing.T) {
		got, sum := rewriteDefineFunctionForDevice(buildHCSideStreamReq(hcSideStreamOpts{alreadyAdj: true, omitDefaults: true}), "cuda:0")
		if ruleCount(sum, hcMixesSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want %s:1", sum, hcMixesSideStreamRuleName)
		}
		assertHCSideStreamPair(t, got.GetOps(), 0, 1, 2, hcMixesDefaultIters, hcMixesDefaultNormEps, hcMixesDefaultHCEps, hcPostPreRMSNormDefaultEps)
	})

	t.Run("composes_after_tp_all_reduce_hc_post_pre_rmsnorm_fusion", func(t *testing.T) {
		orig := buildHCSideStreamReq(hcSideStreamOpts{withCSA2: true})
		arOp := orig.Ops[len(orig.Ops)-1]
		ySlot := arOp.Args[0].GetValueSlot()
		unfused := proto.CloneOf(orig)
		unfused.Ops, unfused.SlotMeta = unfused.Ops[:len(unfused.Ops)-1], unfused.SlotMeta[:len(unfused.SlotMeta)-2]
		arSum := uint32(len(unfused.SlotMeta))
		unfused.Ops = append(unfused.Ops,
			&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{slotArg(ySlot)}, ProvenanceId: 2},
			&pb.FunctionOp{Op: hcPostPreRMSNormWorkerOp, UnpackOutputs: 2, ProvenanceId: 2, Args: append([]*pb.OpArg{slotArg(arSum)}, arOp.Args[1:7]...)},
		)
		unfused.SlotMeta = append(unfused.SlotMeta, proto.CloneOf(orig.SlotMeta[ySlot]), proto.CloneOf(orig.SlotMeta[len(orig.SlotMeta)-2]), proto.CloneOf(orig.SlotMeta[len(orig.SlotMeta)-1]))
		unfused.OutputSlots = []uint32{arSum + 1, arSum + 2}
		got, sum := rewriteDefineFunctionForDevice(unfused, "cuda:0")
		if ruleCount(sum, tpAllReduceHCPostPreRMSNormRuleName) != 1 || ruleCount(sum, hcMixesSideStreamRuleName) != 1 {
			t.Fatalf("summary = %v, want both %s and %s", sum, tpAllReduceHCPostPreRMSNormRuleName, hcMixesSideStreamRuleName)
		}
		assertHCSideStreamPair(t, got.GetOps(), 2, 1, 2, 4, 1e-20, 1e-12, 1e-20)
	})

	t.Run("non_cuda_devices_do_not_rewrite", func(t *testing.T) {
		req := buildHCSideStreamReq(hcSideStreamOpts{withCSA2: true})
		for _, dev := range []string{"cpu", "tpu:0", ""} {
			if got, sum := rewriteDefineFunctionForDevice(req, dev); got != req || len(sum) != 0 {
				t.Fatalf("device %q unexpectedly rewrote with summary=%v", dev, sum)
			}
		}
	})
}

func TestRewriteDefineFunction_HCMixesSideStream_Bailouts(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts hcSideStreamOpts
	}{
		{"data_dependency_on_y", hcSideStreamOpts{depY: true}},
		{"data_dependency_on_y_alias", hcSideStreamOpts{depYAlias: true}},
		{"shared_hc_mixes_output", hcSideStreamOpts{sharedPre: true}},
		{"escaped_hc_mixes_output", hcSideStreamOpts{exportPost: true}},
		{"direct_mutation_of_x", hcSideStreamOpts{mutX: true}},
		{"aliased_mutation_of_x", hcSideStreamOpts{mutXAlias: true}},
		{"unknown_impure_op_between", hcSideStreamOpts{badImpure: true}},
		{"already_side_stream", hcSideStreamOpts{alreadySide: true}},
		{"already_wait_side_stream", hcSideStreamOpts{alreadyWait: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := buildHCSideStreamReq(tc.opts)
			if got, sum := rewriteDefineFunctionForDevice(req, "cuda:0"); ruleCount(sum, hcMixesSideStreamRuleName) != 0 || got != req {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", tc.name, sum)
			}
		})
	}

	for _, mode := range []string{"carried_slot_tainted", "aliased_invariants", "non_fresh_outer_copy_alias", "outer_without_slot_meta"} {
		t.Run("while_loop_"+mode, func(t *testing.T) {
			inner := buildHCSideStreamReq(hcSideStreamOpts{withCSA2: true})
			resM := proto.CloneOf(inner.SlotMeta[0])
			// Outer/body inputs: 0:step, 1:x, 2:y, 3:hc_fn, 4:hc_scale, 5:hc_base, 6:norm_w, 7:mut_target.
			inMeta := []*pb.SlotMeta{testSlotMeta("int64", 1), resM, inner.SlotMeta[1], inner.SlotMeta[2], inner.SlotMeta[3], inner.SlotMeta[4], inner.SlotMeta[5], proto.CloneOf(resM)}
			b := newFnGraph("wl_"+mode, inMeta...)
			mutIn := uint32(7)
			if mode == "aliased_invariants" {
				mutIn = 1
			} else if mode == "non_fresh_outer_copy_alias" {
				mutIn = b.addOp(&pb.FunctionOp{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(1), slotArg(7)}}, proto.CloneOf(resM))
			}
			mix, ar := proto.CloneOf(inner.Ops[0]), proto.CloneOf(inner.Ops[3])
			mix.Args[0], mix.Args[1], mix.Args[2], mix.Args[3] = slotArg(1), slotArg(3), slotArg(4), slotArg(5)
			ar.Args[0], ar.Args[1], ar.Args[2], ar.Args[3], ar.Args[4], ar.Args[5] = slotArg(2), slotArg(1), slotArg(9), slotArg(10), slotArg(8), slotArg(6)
			carried, inv, bodyOuts, wlMetas := []uint32{0}, []uint32{1, 2, 3, 4, 5, 6, mutIn}, []uint32{0}, []*pb.SlotMeta{testSlotMeta("int64", 1)}
			if mode == "carried_slot_tainted" {
				// Feed invariant mut_target (slot 7) back into carried slot 1 so iteration 1 aliases x with mut_target.
				carried, inv, bodyOuts, wlMetas = []uint32{0, 1}, []uint32{2, 3, 4, 5, 6, mutIn}, []uint32{0, 7}, append(wlMetas, proto.CloneOf(resM))
			}
			cond := &pb.FunctionSubgraph{NumInputs: 8, Ops: []*pb.FunctionOp{{Op: "aten.gt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(0)}}}, OutputSlots: []uint32{8}, SlotMeta: append(slices.Clone(inMeta), testSlotMeta("bool"))}
			body := &pb.FunctionSubgraph{
				NumInputs: 8, Ops: []*pb.FunctionOp{mix, {Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(7), slotArg(1)}}, ar}, OutputSlots: bodyOuts,
				SlotMeta: append(slices.Clone(inMeta), inner.SlotMeta[14], inner.SlotMeta[15], inner.SlotMeta[16], proto.CloneOf(resM), proto.CloneOf(resM), inner.SlotMeta[1]),
			}
			b.req.OutputSlots = []uint32{b.addOp(&pb.FunctionOp{UnpackOutputs: uint32(len(carried)), WhileLoop: &pb.WhileLoopOp{CarriedSlots: carried, InvariantSlots: inv, Cond: cond, Body: body}}, wlMetas...)}
			b.req.Provenance = inner.Provenance
			if mode == "outer_without_slot_meta" {
				b.req.SlotMeta = nil
			}
			if _, sum := rewriteDefineFunctionForDevice(b.req, "cuda:0"); ruleCount(sum, hcMixesSideStreamRuleName) != 0 {
				t.Fatalf("%s: unexpectedly rewrote with summary=%v", mode, sum)
			}
		})
	}
}

func TestRewriteDefineFunction_HCMixesSideStream_SpeculativeWhileLoop(t *testing.T) {
	req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1})
	wlIdx := slices.IndexFunc(req.GetOps(), func(op *pb.FunctionOp) bool { return op.GetWhileLoop() != nil })
	body := req.GetOps()[wlIdx].GetWhileLoop().GetBody()
	// Split hc_pre_rmsnorm / final hc_post_residual onto a separate hc_mixes so
	// the attention hc_mixes feeds only tp_all_reduce_hc_post_pre_rmsnorm.
	mixIdx, preIdx, postIdx, mixStart, slot := -1, -1, -1, uint32(0), body.GetNumInputs()
	for i, op := range body.GetOps() {
		switch op.GetOp() {
		case hcMixesWorkerOp:
			mixIdx, mixStart = i, slot
		case hcPreRMSNormWorkerOp:
			preIdx = i
		case hcPostResidualWorkerOp:
			postIdx = i
		}
		slot += uint32(max(int(op.GetUnpackOutputs()), 1))
	}
	extra := proto.CloneOf(body.Ops[mixIdx])
	for _, op := range body.Ops {
		visitOpValueSlots(op, func(s *uint32) bool {
			if *s >= mixStart {
				*s += 3
			}
			return true
		})
	}
	for j := range body.OutputSlots {
		if body.OutputSlots[j] >= mixStart {
			body.OutputSlots[j] += 3
		}
	}
	body.Ops = slices.Insert(body.Ops, mixIdx, extra)
	body.SlotMeta = slices.Insert(body.SlotMeta, int(mixStart), proto.CloneOf(body.SlotMeta[mixStart]), proto.CloneOf(body.SlotMeta[mixStart+1]), proto.CloneOf(body.SlotMeta[mixStart+2]))
	body.Ops[preIdx+1].Args[1], body.Ops[postIdx+1].Args[2], body.Ops[postIdx+1].Args[3] = slotArg(mixStart), slotArg(mixStart+1), slotArg(mixStart+2)

	got, sum := rewriteDefineFunctionForDevice(req, "cuda:0")
	if ruleCount(sum, tpAllReduceHCPostPreRMSNormRuleName) != 1 || ruleCount(sum, hcMixesSideStreamRuleName) != 1 || ruleCount(sum, whileLoopSpeculationRuleName) != 1 {
		t.Fatalf("summary = %v, want tp_all_reduce_hc_post_pre_rmsnorm, hc_mixes_side_stream, and while_loop_speculation", sum)
	}
	checkSub := func(name string, sub *pb.FunctionSubgraph, wantW int64) {
		ops := sub.GetOps()
		arIdx := slices.IndexFunc(ops, func(op *pb.FunctionOp) bool { return op.GetOp() == tpAllReduceHCPostPreRMSNormWorkerOp })
		if arIdx <= 0 || ops[arIdx-1].GetOp() != hcMixesWorkerOp || !ops[arIdx-1].GetArgs()[7].GetBoolVal() || !ops[arIdx].GetArgs()[7].GetBoolVal() {
			t.Fatalf("%s: expected adjacent side_stream hc_mixes + tp_all_reduce_hc_post_pre_rmsnorm", name)
		}
		s := sub.GetNumInputs()
		for i, op := range ops {
			if i == arIdx-1 && !slices.Equal(sub.GetSlotMeta()[s].GetShape(), []int64{1, wantW, 4}) {
				t.Fatalf("%s: hc_mixes shape = %v, want [1 %d 4]", name, sub.GetSlotMeta()[s].GetShape(), wantW)
			}
			if i == arIdx && !slices.Equal(sub.GetSlotMeta()[s+1].GetShape(), []int64{1, wantW, 64}) {
				t.Fatalf("%s: tp_all_reduce_hc normed shape = %v, want [1 %d 64]", name, sub.GetSlotMeta()[s+1].GetShape(), wantW)
			}
			s += uint32(max(int(op.GetUnpackOutputs()), 1))
		}
	}
	checkSub("body", got.GetOps()[wlIdx].GetWhileLoop().GetBody(), 1)
	checkSub("verify_body", firstSpeculativePlan(got.GetOps()).GetVerifyBody(), 5)
}
