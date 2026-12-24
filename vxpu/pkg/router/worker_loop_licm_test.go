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

func makeLICMReq(
	preOps, bodyOps []*pb.FunctionOp, bodyOuts, carried, inv []uint32, bodyOutMeta []*pb.SlotMeta,
) *pb.DefineFunctionRequest {
	boolMeta, wMeta := testSlotMeta("bool"), testSlotMeta("bfloat16", 4, 4)
	nInputs := uint32(len(carried) + len(inv))
	inMeta := []*pb.SlotMeta{wMeta, boolMeta, wMeta}
	condMeta := slices.Clone(inMeta[:nInputs])
	bodyMeta := append(slices.Clone(condMeta), bodyOutMeta...)
	outerOps := append(slices.Clone(preOps), &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
		Cond:           &pb.FunctionSubgraph{NumInputs: nInputs, OutputSlots: []uint32{1}, SlotMeta: condMeta},
		Body:           &pb.FunctionSubgraph{NumInputs: nInputs, Ops: bodyOps, OutputSlots: bodyOuts, SlotMeta: bodyMeta},
		CarriedSlots:   carried,
		InvariantSlots: inv,
	}})
	outerMeta := slices.Clone(inMeta)
	for range len(preOps) + len(carried) {
		outerMeta = append(outerMeta, wMeta)
	}
	return &pb.DefineFunctionRequest{
		SessionId: "sess-licm", Name: "licm_test", NumInputs: 2, BoundInputHandles: []uint64{101},
		Ops: outerOps, OutputSlots: []uint32{uint32(3 + len(preOps))}, SlotMeta: outerMeta,
	}
}

func TestHoistWhileLoopBoundWeights(t *testing.T) {
	t.Run("hoists_horizontal_mm_packing_and_remaps_post_loop_ops", func(t *testing.T) {
		req := makeWhileLoopHMMReq(1, false)
		req.Ops = append(req.Ops, &pb.FunctionOp{Op: "aten.silu.default", Args: []*pb.OpArg{slotArg(6)}})
		req.SlotMeta = append(req.SlotMeta, testSlotMeta("bfloat16", 1, 5))
		req.OutputSlots = []uint32{5, 7}

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, horizontalMMRuleName) != 1 || ruleCount(summary, whileLoopLICMRuleName) != 2 {
			t.Fatalf("summary = %v, want %s=1 %s=2", summary, horizontalMMRuleName, whileLoopLICMRuleName)
		}
		wantOuter := []string{"aten.cat.default", "aten.t.default", "", "aten.silu.default"}
		if gotOuter := opNamesOf(got); !slices.Equal(gotOuter, wantOuter) {
			t.Fatalf("outer ops = %v, want %v", gotOuter, wantOuter)
		}
		catArgs := got.GetOps()[0].GetArgs()[0].GetSequenceVal().GetItems()
		wl := got.GetOps()[2].GetWhileLoop()
		if catArgs[0].GetValueSlot() != 3 || catArgs[1].GetValueSlot() != 4 || got.GetOps()[1].GetArgs()[0].GetValueSlot() != 5 ||
			!slices.Equal(wl.GetCarriedSlots(), []uint32{0, 1}) || !slices.Equal(wl.GetInvariantSlots(), []uint32{2, 6}) ||
			got.GetOps()[3].GetArgs()[0].GetValueSlot() != 8 || !slices.Equal(got.GetOutputSlots(), []uint32{7, 9}) {
			t.Fatalf("unexpected remapped slots: ops=%v outputs=%v", got.GetOps(), got.GetOutputSlots())
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten request failed SSA validation")
		}
	})

	t.Run("hoists_across_unrelated_impure_op_and_keeps_live_invariant", func(t *testing.T) {
		wMeta := testSlotMeta("bfloat16", 4, 4)
		req := makeLICMReq(nil, []*pb.FunctionOp{
			{Op: "aten.copy_.default", Args: []*pb.OpArg{slotArg(0), slotArg(0)}}, // 3 (impure, unrelated)
			{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(2)}},                 // 4 (hoistable)
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(3), slotArg(4)}},    // 5
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(2), slotArg(2)}},    // 6 (keeps bound slot 2 live)
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(5), slotArg(6)}},    // 7
		}, []uint32{3}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{wMeta, wMeta, wMeta, wMeta, wMeta})

		got, count := hoistWhileLoopBoundWeights(req)
		if count != 1 || !slices.Equal(opNamesOf(got), []string{"aten.t.default", ""}) {
			t.Fatalf("count=%d outer ops=%v, want 1 [aten.t.default \"\"]", count, opNamesOf(got))
		}
		wl := got.GetOps()[1].GetWhileLoop()
		if !slices.Equal(wl.GetInvariantSlots(), []uint32{1, 2, 3}) ||
			slices.Contains(opNamesOf(&pb.DefineFunctionRequest{Ops: wl.GetBody().GetOps()}), "aten.t.default") {
			t.Fatalf("invariant_slots=%v body=%v", wl.GetInvariantSlots(), opNamesOf(&pb.DefineFunctionRequest{Ops: wl.GetBody().GetOps()}))
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten request failed SSA validation")
		}
	})

	t.Run("preserves_intermediate_boundary_for_dead_foldable_op", func(t *testing.T) {
		wMeta := testSlotMeta("bfloat16", 4, 4)
		req := makeLICMReq(nil, []*pb.FunctionOp{
			{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(2)}},                                  // 3 (hoisted intermediate)
			{Op: "aten.view.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4), intArg(4))}}, // 4 (dead foldable)
			{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(3)}},                                  // 5 (hoisted live)
			{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(5)}},                     // 6 (live consumer)
		}, []uint32{6}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{wMeta, wMeta, wMeta, wMeta})

		got, count := hoistWhileLoopBoundWeights(req)
		if count != 2 || !slices.Equal(opNamesOf(got), []string{"aten.t.default", "aten.t.default", ""}) {
			t.Fatalf("count=%d outer ops=%v, want 2 [aten.t.default aten.t.default \"\"]", count, opNamesOf(got))
		}
		wl := got.GetOps()[2].GetWhileLoop()
		// Both intermediate slot 3 (for dead aten.view left in body) and slot 4 (for aten.mm) must be passed.
		if !slices.Equal(wl.GetInvariantSlots(), []uint32{1, 3, 4}) {
			t.Fatalf("invariant_slots=%v, want [1 3 4]", wl.GetInvariantSlots())
		}
		if _, ok := newSSAGraph(got); !ok {
			t.Fatalf("rewritten request failed SSA validation")
		}
	})

	t.Run("does_not_hoist_carried_dynamic_mutated_or_escaping_ops", func(t *testing.T) {
		wMeta := testSlotMeta("bfloat16", 4, 4)
		cases := []struct {
			name string
			req  *pb.DefineFunctionRequest
		}{
			{"carried_slot_transpose", makeLICMReq(nil, []*pb.FunctionOp{
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(0)}},
				{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
			}, []uint32{3}, []uint32{2}, []uint32{1}, []*pb.SlotMeta{wMeta, wMeta})},
			{"mixed_dynamic_and_bound_cat", makeLICMReq(nil, []*pb.FunctionOp{
				{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(0), slotArg(2)), intArg(0)}},
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(3)}},
			}, []uint32{0}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{testSlotMeta("bfloat16", 8, 4), testSlotMeta("bfloat16", 4, 8)})},
			{"mutated_clone_of_bound_weight", makeLICMReq(nil, []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(2)}},
				{Op: "aten.zero_.default", Args: []*pb.OpArg{slotArg(3)}},
			}, []uint32{0}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{wMeta, wMeta})},
			{"escaping_clone_returned_in_body_outputs", makeLICMReq(nil, []*pb.FunctionOp{
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(2)}},
			}, []uint32{3}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{wMeta})},
			{"outer_mutates_bound_weight", makeLICMReq([]*pb.FunctionOp{
				{Op: "aten.zero_.default", Args: []*pb.OpArg{slotArg(2)}},
			}, []*pb.FunctionOp{
				{Op: "aten.t.default", Args: []*pb.OpArg{slotArg(2)}},
				{Op: "aten.mm.default", Args: []*pb.OpArg{slotArg(0), slotArg(3)}},
			}, []uint32{4}, []uint32{0}, []uint32{1, 2}, []*pb.SlotMeta{wMeta, wMeta})},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				orig := proto.CloneOf(tc.req)
				if got, count := hoistWhileLoopBoundWeights(tc.req); count != 0 || got != tc.req || !proto.Equal(got, orig) {
					t.Fatalf("expected no hoisting, got count=%d ops=%v", count, opNamesOf(got))
				}
			})
		}
	})
}
