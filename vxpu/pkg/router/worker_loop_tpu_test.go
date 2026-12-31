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
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func dtypeKw(dt string) *pb.NamedOpArg { return &pb.NamedOpArg{Name: "dtype", Value: dtypeArg(dt)} }

func scalarFactoryOp(name string, dt string, args ...*pb.OpArg) *pb.FunctionOp {
	op := &pb.FunctionOp{Op: name, Args: args}
	if dt != "" {
		op.Kwargs = []*pb.NamedOpArg{dtypeKw(dt)}
	}
	return op
}

func ruleCount(rewrites []*pb.FunctionRewriteRuleInfo, name string) uint32 {
	for _, r := range rewrites {
		if r.GetRule() == name {
			return r.GetAppliedCount()
		}
	}
	return 0
}

// whileLoopGeneratorReq builds a WhileLoopOp matching WhileLoopGenerator with
// step = ones((), int64) and cond = (step < maxNewTokens) [& (~done.all())].
func whileLoopGeneratorReq(maxNewTokens int64, withEOS bool) *pb.DefineFunctionRequest {
	condOps := []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(maxNewTokens)}}}
	condOut := uint32(5)
	if withEOS {
		condOps = append(condOps,
			&pb.FunctionOp{Op: "aten.all.default", Args: []*pb.OpArg{slotArg(3)}},
			&pb.FunctionOp{Op: "aten.logical_not.default", Args: []*pb.OpArg{slotArg(6)}},
			&pb.FunctionOp{Op: "aten.logical_and.default", Args: []*pb.OpArg{slotArg(5), slotArg(7)}},
		)
		condOut = 8
	}
	return &pb.DefineFunctionRequest{
		SessionId: "s1", Name: "while_loop_gen", NumInputs: 4, Compile: true,
		Ops: []*pb.FunctionOp{
			scalarFactoryOp("aten.ones.default", "int64", seqArg()),
			{WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{4, 0, 1, 2}, InvariantSlots: []uint32{3},
				Cond: &pb.FunctionSubgraph{NumInputs: 5, Ops: condOps, OutputSlots: []uint32{condOut}},
				Body: &pb.FunctionSubgraph{
					NumInputs: 5,
					Ops: []*pb.FunctionOp{
						{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(0), intArg(0)}},
						{Op: "aten.index_copy_.default", Args: []*pb.OpArg{slotArg(4), intArg(2), slotArg(5), slotArg(1)}},
						{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(2), intArg(1), slotArg(5), slotArg(1)}},
						{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
					},
					OutputSlots: []uint32{8, 1, 7, 3},
				},
			}},
		},
		OutputSlots: []uint32{7},
	}
}

func simpleCounterLoopReq(initOp, condOp, incOp *pb.FunctionOp, maxIters uint32, invOps ...*pb.FunctionOp) *pb.DefineFunctionRequest {
	ops := []*pb.FunctionOp{initOp}
	invSlots := make([]uint32, 0, len(invOps))
	for i, op := range invOps {
		ops = append(ops, op)
		invSlots = append(invSlots, uint32(2+i))
	}
	n := uint32(2 + len(invOps))
	ops = append(ops, &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
		CarriedSlots: []uint32{1, 0}, InvariantSlots: invSlots, MaxIterations: maxIters,
		Cond: &pb.FunctionSubgraph{NumInputs: n, Ops: []*pb.FunctionOp{condOp}, OutputSlots: []uint32{n}},
		Body: &pb.FunctionSubgraph{NumInputs: n, Ops: []*pb.FunctionOp{incOp}, OutputSlots: []uint32{n, 1}},
	}})
	return &pb.DefineFunctionRequest{SessionId: "s1", Name: "counter_loop", NumInputs: 1, Compile: true, Ops: ops, OutputSlots: []uint32{uint32(len(ops) + 1)}}
}

func TestTPUWhileLoop_FixedScan(t *testing.T) {
	t.Run("while_loop_generator_no_eos", func(t *testing.T) {
		req := whileLoopGeneratorReq(8, false)
		orig := proto.CloneOf(req)
		for _, dev := range []string{"tpu", "tpu:0", "xla", "xla:0"} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			wl := got.GetOps()[1].GetWhileLoop()
			if !proto.Equal(req, orig) || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN ||
				wl.GetFixedIterations() != 7 || len(summary) != 1 || summary[0].GetRule() != whileLoopFixedScanRuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("dev=%s got lowering=%v fixed=%d summary=%v, want SCAN 7 [{%s 1}]", dev, wl.GetLowering(), wl.GetFixedIterations(), summary, whileLoopFixedScanRuleName)
			}
		}
	})

	lt := func(n int64) *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(n)}}
	}
	add1 := func() *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}}
	}
	cases := []struct {
		name      string
		req       *pb.DefineFunctionRequest
		wantIters uint32
	}{
		{"zeros_int64_lt_scalar", simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "int64", seqArg()), lt(5), add1(), 0), 5},
		{"full_default_int64_le_scalar", simpleCounterLoopReq(scalarFactoryOp("aten.full.default", "", seqArg(), intArg(2)), &pb.FunctionOp{Op: "aten.le.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(6)}}, add1(), 0), 5},
		{"scalar_tensor_invariants_lt_and_add_tensor", simpleCounterLoopReq(
			scalarFactoryOp("aten.scalar_tensor.default", "int64", intArg(1)),
			&pb.FunctionOp{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(2)}},
			&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(3)}}, 0,
			scalarFactoryOp("aten.scalar_tensor.default", "int64", intArg(6)),
			scalarFactoryOp("aten.ones.default", "int64", seqArg())), 5},
		{"max_iterations_caps_and_overrides_stale_unspecified_fixed_iterations", func() *pb.DefineFunctionRequest {
			req := simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "int64", seqArg()), lt(10), add1(), 4)
			req.Ops[1].WhileLoop.FixedIterations = 99
			return req
		}(), 4},
		{"trivially_true_cond_with_max_iterations", simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "int64", seqArg()), scalarFactoryOp("aten.full.default", "bool", seqArg(), boolArg(true)), add1(), 6), 6},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(tc.req, "tpu:0")
			wl := got.GetOps()[len(got.GetOps())-1].GetWhileLoop()
			if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN || wl.GetFixedIterations() != tc.wantIters || ruleCount(summary, whileLoopFixedScanRuleName) != 1 {
				t.Fatalf("got lowering=%v fixed=%d summary=%v, want SCAN %d", wl.GetLowering(), wl.GetFixedIterations(), summary, tc.wantIters)
			}
		})
	}
}

func TestTPUWhileLoop_EarlyExitAndRejectionsLowerToSubgraphs(t *testing.T) {
	z64 := func() *pb.FunctionOp { return scalarFactoryOp("aten.zeros.default", "int64", seqArg()) }
	lt := func(n int64) *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(n)}}
	}
	add := func(n int64) *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(n)}}
	}

	cases := []struct {
		name string
		req  *pb.DefineFunctionRequest
	}{
		{"while_loop_generator_with_eos", whileLoopGeneratorReq(8, true)},
		{"unspecified_stale_fixed_iterations_cleared_on_subgraphs", func() *pb.DefineFunctionRequest {
			req := whileLoopGeneratorReq(8, true)
			req.Ops[1].WhileLoop.FixedIterations = 10
			return req
		}()},
		{"zero_trip_limit_eq_start", simpleCounterLoopReq(scalarFactoryOp("aten.full.default", "", seqArg(), intArg(4)), lt(4), add(1), 0)},
		{"negative_limit", simpleCounterLoopReq(z64(), lt(-1), add(1), 0)},
		{"negative_start", simpleCounterLoopReq(scalarFactoryOp("aten.full.default", "", seqArg(), intArg(-2)), lt(5), add(1), 0)},
		{"float_default_zeros_counter", simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "", seqArg()), lt(5), add(1), 0)},
		{"int8_counter_overflow", simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "int8", seqArg()), lt(128), add(1), 0)},
		{"non_unit_increment", simpleCounterLoopReq(z64(), lt(5), add(2), 0)},
		{"add_tensor_widening_dtype_mismatch", simpleCounterLoopReq(
			scalarFactoryOp("aten.zeros.default", "int32", seqArg()), lt(5),
			&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(2)}}, 0,
			scalarFactoryOp("aten.ones.default", "int64", seqArg()))},
		{"pre_loop_cloned_alias_mutation", func() *pb.DefineFunctionRequest {
			req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
			req.Ops = []*pb.FunctionOp{
				z64(), {Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(1)}},
				{Op: "aten.add_.Scalar", Args: []*pb.OpArg{slotArg(1), intArg(5)}},
				{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(2)}}, req.Ops[1],
			}
			req.Ops[4].WhileLoop.CarriedSlots, req.OutputSlots = []uint32{4, 0}, []uint32{6}
			return req
		}()},
		{"body_alias_post_mutation", func() *pb.DefineFunctionRequest {
			req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
			body := req.Ops[1].WhileLoop.Body
			body.Ops = append(body.Ops, &pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(2)}}, &pb.FunctionOp{Op: "aten.add_.Scalar", Args: []*pb.OpArg{slotArg(2), intArg(5)}})
			body.OutputSlots = []uint32{3, 1}
			return req
		}()},
		{"body_output_aliases_counter_into_other_carried_slot", func() *pb.DefineFunctionRequest {
			req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
			body := req.Ops[1].WhileLoop.Body
			body.Ops = append(body.Ops, &pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(2)}})
			body.OutputSlots = []uint32{2, 3}
			return req
		}()},
		{"body_output_aliases_invariant_bound_into_carried_slot", func() *pb.DefineFunctionRequest {
			req := simpleCounterLoopReq(z64(), &pb.FunctionOp{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(2)}}, add(1), 0,
				scalarFactoryOp("aten.scalar_tensor.default", "int64", intArg(5)))
			body := req.Ops[2].WhileLoop.Body
			body.Ops = append(body.Ops, &pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(2)}})
			body.OutputSlots = []uint32{3, 4}
			return req
		}()},
		{"dynamic_input_counter", &pb.DefineFunctionRequest{
			SessionId: "s1", Name: "dyn_counter", NumInputs: 1, Compile: true,
			Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{0},
				Cond:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{lt(5)}, OutputSlots: []uint32{1}},
				Body:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{add(1)}, OutputSlots: []uint32{1}},
			}}}, OutputSlots: []uint32{1},
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(tc.req, "tpu:0")
			wl := got.GetOps()[len(got.GetOps())-1].GetWhileLoop()
			if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wl.GetFixedIterations() != 0 ||
				ruleCount(summary, whileLoopSubgraphsRuleName) != 1 || ruleCount(summary, whileLoopFixedScanRuleName) != 0 {
				t.Fatalf("got lowering=%v fixed=%d summary=%v, want SUBGRAPHS 0", wl.GetLowering(), wl.GetFixedIterations(), summary)
			}
		})
	}

	t.Run("nested_subgraphs_demotes_fixed_outer_loop", func(t *testing.T) {
		req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
		inner := &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
			CarriedSlots: []uint32{1},
			Cond:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
			Body:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
		}}
		body := req.Ops[1].WhileLoop.Body
		body.Ops, body.OutputSlots = []*pb.FunctionOp{inner, body.Ops[0]}, []uint32{3, 2}
		got, summary := rewriteDefineFunctionForDevice(req, "tpu:0")
		outerWL, innerWL := got.GetOps()[1].GetWhileLoop(), got.GetOps()[1].GetWhileLoop().GetBody().GetOps()[0].GetWhileLoop()
		if outerWL.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || outerWL.GetFixedIterations() != 0 ||
			innerWL.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || ruleCount(summary, whileLoopSubgraphsRuleName) != 2 {
			t.Fatalf("got outer=(%v,%d) inner=%v summary=%v, want both SUBGRAPHS 0", outerWL.GetLowering(), outerWL.GetFixedIterations(), innerWL.GetLowering(), summary)
		}
	})
}

func TestTPUWhileLoop_ExplicitLoweringAndNonTPUDevices(t *testing.T) {
	t.Run("preserves_explicit_native_and_leaves_nested_dynamic_unspecified", func(t *testing.T) {
		req := whileLoopGeneratorReq(8, false)
		req.Ops[1].WhileLoop.Lowering = pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE
		body := req.Ops[1].WhileLoop.Body
		body.Ops = append(body.Ops, &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
			CarriedSlots: []uint32{3},
			Cond:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
			Body:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
		}})
		body.OutputSlots[3] = 9
		if got, summary := rewriteDefineFunctionForDevice(req, "tpu:0"); got != req || len(summary) != 0 {
			t.Fatalf("expected explicit NATIVE outer with dynamic inner untouched, got same=%v summary=%v", got == req, summary)
		}
	})

	t.Run("noop_on_cpu_mps_and_empty_device", func(t *testing.T) {
		req := whileLoopGeneratorReq(8, false)
		for _, dev := range []string{"cpu", "mps", ""} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			wl := got.GetOps()[1].GetWhileLoop()
			if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || wl.GetFixedIterations() != 0 ||
				ruleCount(summary, whileLoopFixedScanRuleName) != 0 || ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 0 || ruleCount(summary, whileLoopSubgraphsRuleName) != 0 {
				t.Fatalf("dev=%q unexpectedly modified lowering=%v fixed=%d summary=%v", dev, wl.GetLowering(), wl.GetFixedIterations(), summary)
			}
		}
	})
}

func TestCUDAWhileLoop_FixedSubgraphs(t *testing.T) {
	z64 := func() *pb.FunctionOp { return scalarFactoryOp("aten.zeros.default", "int64", seqArg()) }
	lt := func(n int64) *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(n)}}
	}
	add := func(n int64) *pb.FunctionOp {
		return &pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(n)}}
	}

	t.Run("while_loop_generator_no_eos", func(t *testing.T) {
		req := whileLoopGeneratorReq(8, false)
		orig := proto.CloneOf(req)
		for _, dev := range []string{"cuda", "cuda:0"} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			wl := got.GetOps()[1].GetWhileLoop()
			if !proto.Equal(req, orig) || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS ||
				wl.GetFixedIterations() != 7 || len(summary) != 1 || summary[0].GetRule() != whileLoopFixedSubgraphsRuleName || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("dev=%s got lowering=%v fixed=%d summary=%v, want SUBGRAPHS 7 [{%s 1}]", dev, wl.GetLowering(), wl.GetFixedIterations(), summary, whileLoopFixedSubgraphsRuleName)
			}
		}
	})

	t.Run("fixed_trip_variants", func(t *testing.T) {
		cases := []struct {
			name      string
			req       *pb.DefineFunctionRequest
			wantIters uint32
		}{
			{"zeros_int64_lt_scalar", simpleCounterLoopReq(z64(), lt(5), add(1), 0), 5},
			{"full_default_int64_le_scalar", simpleCounterLoopReq(scalarFactoryOp("aten.full.default", "", seqArg(), intArg(2)), &pb.FunctionOp{Op: "aten.le.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(6)}}, add(1), 0), 5},
			{"max_iterations_caps_and_overrides_stale_fixed_iterations", func() *pb.DefineFunctionRequest {
				req := simpleCounterLoopReq(z64(), lt(10), add(1), 4)
				req.Ops[1].WhileLoop.FixedIterations = 99
				return req
			}(), 4},
			{"trivially_true_cond_with_max_iterations", simpleCounterLoopReq(z64(), scalarFactoryOp("aten.full.default", "bool", seqArg(), boolArg(true)), add(1), 6), 6},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, summary := rewriteDefineFunctionForDevice(tc.req, "cuda:0")
				wl := got.GetOps()[len(got.GetOps())-1].GetWhileLoop()
				if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wl.GetFixedIterations() != tc.wantIters ||
					ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 1 || ruleCount(summary, whileLoopFixedScanRuleName) != 0 || ruleCount(summary, whileLoopSubgraphsRuleName) != 0 {
					t.Fatalf("got lowering=%v fixed=%d summary=%v, want SUBGRAPHS %d", wl.GetLowering(), wl.GetFixedIterations(), summary, tc.wantIters)
				}
			})
		}
	})

	t.Run("dynamic_and_eos_loops_untouched", func(t *testing.T) {
		cases := []struct {
			name string
			req  *pb.DefineFunctionRequest
		}{
			{"while_loop_generator_with_eos", whileLoopGeneratorReq(8, true)},
			{"zero_trip_limit_eq_start", simpleCounterLoopReq(scalarFactoryOp("aten.full.default", "", seqArg(), intArg(4)), lt(4), add(1), 0)},
			{"non_unit_increment", simpleCounterLoopReq(z64(), lt(5), add(2), 0)},
			{"dynamic_input_counter", &pb.DefineFunctionRequest{
				SessionId: "s1", Name: "dyn_counter", NumInputs: 1, Compile: true,
				Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
					CarriedSlots: []uint32{0},
					Cond:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{lt(5)}, OutputSlots: []uint32{1}},
					Body:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{add(1)}, OutputSlots: []uint32{1}},
				}}}, OutputSlots: []uint32{1},
			}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				for _, dev := range []string{"cuda", "cuda:0"} {
					got, summary := rewriteDefineFunctionForDevice(tc.req, dev)
					wl := got.GetOps()[len(got.GetOps())-1].GetWhileLoop()
					if got != tc.req || len(summary) != 0 || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || wl.GetFixedIterations() != 0 {
						t.Fatalf("dev=%s unexpectedly modified lowering=%v fixed=%d summary=%v", dev, wl.GetLowering(), wl.GetFixedIterations(), summary)
					}
				}
			})
		}
	})

	t.Run("explicit_lowerings_and_whole_graph_inner_loops_preserved", func(t *testing.T) {
		for _, outerLowering := range []pb.WhileLoopLowering{
			pb.WhileLoopLowering_WHILE_LOOP_LOWERING_NATIVE,
			pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN,
		} {
			req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
			outer := req.Ops[1].WhileLoop
			outer.Lowering = outerLowering
			if outerLowering == pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN {
				outer.FixedIterations = 5
			}
			// Add a fixed-iteration inner loop that must not be lowered to SUBGRAPHS inside a whole-graph outer loop.
			innerInit := z64()
			innerLoop := &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{2},
				Cond:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{lt(3)}, OutputSlots: []uint32{1}},
				Body:         &pb.FunctionSubgraph{NumInputs: 1, Ops: []*pb.FunctionOp{add(1)}, OutputSlots: []uint32{1}},
			}}
			outer.Body.Ops = []*pb.FunctionOp{innerInit, innerLoop, outer.Body.Ops[0]}
			outer.Body.OutputSlots = []uint32{4, 1}
			if got, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); got != req || len(summary) != 0 {
				t.Fatalf("outer=%v unexpectedly modified same=%v summary=%v", outerLowering, got == req, summary)
			}
		}

		// Explicit SUBGRAPHS with FixedIterations=0 is preserved untouched.
		req := whileLoopGeneratorReq(8, false)
		req.Ops[1].WhileLoop.Lowering = pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS
		if got, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); got != req || len(summary) != 0 {
			t.Fatalf("explicit SUBGRAPHS unexpectedly modified same=%v summary=%v", got == req, summary)
		}
	})

	t.Run("nested_fixed_outer_with_dynamic_inner", func(t *testing.T) {
		req := simpleCounterLoopReq(z64(), lt(5), add(1), 0)
		inner := &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
			CarriedSlots: []uint32{1},
			Cond:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
			Body:         &pb.FunctionSubgraph{NumInputs: 1, OutputSlots: []uint32{0}},
		}}
		body := req.Ops[1].WhileLoop.Body
		body.Ops, body.OutputSlots = []*pb.FunctionOp{inner, body.Ops[0]}, []uint32{3, 2}
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		outerWL, innerWL := got.GetOps()[1].GetWhileLoop(), got.GetOps()[1].GetWhileLoop().GetBody().GetOps()[0].GetWhileLoop()
		if outerWL.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || outerWL.GetFixedIterations() != 5 ||
			innerWL.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || innerWL.GetFixedIterations() != 0 ||
			ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 1 {
			t.Fatalf("got outer=(%v,%d) inner=(%v,%d) summary=%v, want outer=(SUBGRAPHS,5) inner=(UNSPECIFIED,0)",
				outerWL.GetLowering(), outerWL.GetFixedIterations(), innerWL.GetLowering(), innerWL.GetFixedIterations(), summary)
		}
	})

	t.Run("composes_with_buffer_donation_and_speculative_decoding", func(t *testing.T) {
		makeAutoregressive := func(withEOS bool) *pb.DefineFunctionRequest {
			req := autoregressiveWhileLoopReq(2, 8, 24, withEOS, false, true)
			// Match the int64 counter initialization from torch.ones. The helper
			// already emits aten.add.Tensor with an integer scalar 1.
			req.Ops[1] = scalarFactoryOp("aten.ones.default", "int64", seqArg())
			return req
		}

		// Without EOS: buffer donation, fixed-iteration SUBGRAPHS, and speculative decoding all compose.
		gotFixed, sumFixed := rewriteDefineFunctionForDevice(makeAutoregressive(false), "cuda:0")
		wlFixed := gotFixed.GetOps()[5].GetWhileLoop()
		if wlFixed.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wlFixed.GetFixedIterations() != 7 ||
			ruleCount(sumFixed, whileLoopBufferDonationRuleName) != 1 ||
			ruleCount(sumFixed, whileLoopFixedSubgraphsRuleName) != 1 ||
			ruleCount(sumFixed, whileLoopSpeculationRuleName) != 1 ||
			wlFixed.GetSpeculation() == nil || wlFixed.GetSpeculation().GetHasEos() || !wlFixed.GetSpeculation().GetOutputTokensInplace() {
			t.Fatalf("no-EOS CUDA composition failed: lowering=%v fixed=%d spec=%v summary=%v",
				wlFixed.GetLowering(), wlFixed.GetFixedIterations(), wlFixed.GetSpeculation() != nil, sumFixed)
		}

		// With EOS: loop stays UNSPECIFIED with FixedIterations=0 while donation and speculation still attach.
		gotEOS, sumEOS := rewriteDefineFunctionForDevice(makeAutoregressive(true), "cuda:0")
		wlEOS := gotEOS.GetOps()[5].GetWhileLoop()
		if wlEOS.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || wlEOS.GetFixedIterations() != 0 ||
			ruleCount(sumEOS, whileLoopBufferDonationRuleName) != 1 ||
			ruleCount(sumEOS, whileLoopFixedSubgraphsRuleName) != 0 ||
			ruleCount(sumEOS, whileLoopSpeculationRuleName) != 1 ||
			wlEOS.GetSpeculation() == nil || !wlEOS.GetSpeculation().GetHasEos() {
			t.Fatalf("with-EOS CUDA composition failed: lowering=%v fixed=%d spec=%v summary=%v",
				wlEOS.GetLowering(), wlEOS.GetFixedIterations(), wlEOS.GetSpeculation() != nil, sumEOS)
		}
	})
}

// liveWhileLoopGeneratorReq builds a WhileLoopOp matching the live FX graph
// emitted by WhileLoopGenerator. It uses aten.ones.default with device and
// pin_memory kwargs, aten.add.Tensor with an integer scalar 1, and either
// aten.clone.default for done or bitwise EOS ops when withEOS is true.
func liveWhileLoopGeneratorReq(maxNewTokens int64, withEOS bool) *pb.DefineFunctionRequest {
	factoryKw := func(dt string) []*pb.NamedOpArg {
		return []*pb.NamedOpArg{
			dtypeKw(dt),
			{Name: "device", Value: &pb.OpArg{Kind: &pb.OpArg_DeviceVal{DeviceVal: ""}}},
			{Name: "pin_memory", Value: boolArg(false)},
		}
	}
	condOps := []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(maxNewTokens)}}}
	condOut := uint32(5)
	if withEOS {
		condOps = append(condOps,
			&pb.FunctionOp{Op: "aten.all.default", Args: []*pb.OpArg{slotArg(3)}},
			&pb.FunctionOp{Op: "aten.bitwise_not.default", Args: []*pb.OpArg{slotArg(6)}},
			&pb.FunctionOp{Op: "aten.bitwise_and.Tensor", Args: []*pb.OpArg{slotArg(5), slotArg(7)}},
		)
		condOut = 8
	}
	bodyOps := []*pb.FunctionOp{
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(3)}},
		{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(3)}},
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
		{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(0), intArg(0)}},
		{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(1), intArg(1)}},
		{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(2), intArg(1), slotArg(8), slotArg(9)}},
	}
	bodyOut := []uint32{7, 1, 10, 6}
	bodyMeta := []*pb.SlotMeta{
		{Dtype: "int64"}, {Dtype: "int64", Shape: []int64{1}}, {Dtype: "int64", Shape: []int64{1, maxNewTokens}},
		{Dtype: "bool", Shape: []int64{1}}, {Dtype: "int64", Shape: []int64{1}},
		{Dtype: "int64"}, {Dtype: "bool", Shape: []int64{1}}, {Dtype: "int64"},
		{Dtype: "int64", Shape: []int64{1}}, {Dtype: "int64", Shape: []int64{1, 1}}, {Dtype: "int64", Shape: []int64{1, maxNewTokens}},
	}
	if withEOS {
		bodyOps[1] = &pb.FunctionOp{Op: "aten.eq.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(4)}}
		bodyOps = append(bodyOps, &pb.FunctionOp{Op: "aten.bitwise_or.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(6)}})
		bodyOut[3] = 11
		bodyMeta = append(bodyMeta, &pb.SlotMeta{Dtype: "bool", Shape: []int64{1}})
	}
	return &pb.DefineFunctionRequest{
		SessionId: "s1", Name: "live_while_loop_gen", NumInputs: 2, Compile: true,
		Ops: []*pb.FunctionOp{
			{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(intArg(1), intArg(maxNewTokens)), intArg(0)}, Kwargs: factoryKw("int64")},
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(1))}, Kwargs: factoryKw("bool")},
			{Op: "aten.ones.default", Args: []*pb.OpArg{seqArg()}, Kwargs: factoryKw("int64")},
			{WhileLoop: &pb.WhileLoopOp{
				CarriedSlots: []uint32{4, 0, 2, 3}, InvariantSlots: []uint32{1},
				Cond: &pb.FunctionSubgraph{NumInputs: 5, Ops: condOps, OutputSlots: []uint32{condOut}},
				Body: &pb.FunctionSubgraph{NumInputs: 5, Ops: bodyOps, OutputSlots: bodyOut, SlotMeta: bodyMeta},
			}},
		},
		SlotMeta: []*pb.SlotMeta{
			{Dtype: "int64", Shape: []int64{1}}, {Dtype: "int64", Shape: []int64{1}},
			{Dtype: "int64", Shape: []int64{1, maxNewTokens}}, {Dtype: "bool", Shape: []int64{1}}, {Dtype: "int64"},
			{Dtype: "int64"}, {Dtype: "int64", Shape: []int64{1}}, {Dtype: "int64", Shape: []int64{1, maxNewTokens}}, {Dtype: "bool", Shape: []int64{1}},
		},
		OutputSlots: []uint32{7},
	}
}

func TestCUDAWhileLoop_LiveFXWhileLoopGenerator(t *testing.T) {
	t.Run("no_eos", func(t *testing.T) {
		req := liveWhileLoopGeneratorReq(8, false)
		for _, dev := range []string{"cuda", "cuda:0"} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			wl := got.GetOps()[3].GetWhileLoop()
			if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wl.GetFixedIterations() != 7 ||
				ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 1 || ruleCount(summary, whileLoopBufferDonationRuleName) != 1 {
				t.Fatalf("dev=%s got lowering=%v fixed=%d summary=%v, want SUBGRAPHS 7", dev, wl.GetLowering(), wl.GetFixedIterations(), summary)
			}
		}
		gotTPU, sumTPU := rewriteDefineFunctionForDevice(req, "tpu:0")
		wlTPU := gotTPU.GetOps()[3].GetWhileLoop()
		if wlTPU.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SCAN || wlTPU.GetFixedIterations() != 7 ||
			ruleCount(sumTPU, whileLoopFixedScanRuleName) != 1 {
			t.Fatalf("tpu:0 got lowering=%v fixed=%d summary=%v, want SCAN 7", wlTPU.GetLowering(), wlTPU.GetFixedIterations(), sumTPU)
		}
	})

	t.Run("with_eos_rejected", func(t *testing.T) {
		req := liveWhileLoopGeneratorReq(8, true)
		for _, dev := range []string{"cuda", "cuda:0"} {
			got, summary := rewriteDefineFunctionForDevice(req, dev)
			wl := got.GetOps()[3].GetWhileLoop()
			if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || wl.GetFixedIterations() != 0 ||
				ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 0 {
				t.Fatalf("dev=%s got lowering=%v fixed=%d summary=%v, want UNSPECIFIED 0", dev, wl.GetLowering(), wl.GetFixedIterations(), summary)
			}
		}
		gotTPU, sumTPU := rewriteDefineFunctionForDevice(req, "tpu:0")
		wlTPU := gotTPU.GetOps()[3].GetWhileLoop()
		if wlTPU.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wlTPU.GetFixedIterations() != 0 ||
			ruleCount(sumTPU, whileLoopFixedScanRuleName) != 0 {
			t.Fatalf("tpu:0 got lowering=%v fixed=%d summary=%v, want SUBGRAPHS 0", wlTPU.GetLowering(), wlTPU.GetFixedIterations(), sumTPU)
		}
	})

	ones64 := func() *pb.FunctionOp { return scalarFactoryOp("aten.ones.default", "int64", seqArg()) }
	floatArg := func(v float64) *pb.OpArg { return &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: v}} }
	addTensor1 := &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(1)}}

	t.Run("scalar_in_tensor_variants", func(t *testing.T) {
		cases := []struct {
			name   string
			condOp *pb.FunctionOp
			incOp  *pb.FunctionOp
		}{
			{"reversed_add_tensor_int1", &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(8)}}, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{intArg(1), slotArg(0)}}},
			{"add_tensor_int1_alpha1", &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(8)}}, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(1)}, Kwargs: []*pb.NamedOpArg{{Name: "alpha", Value: intArg(1)}}}},
			{"lt_tensor_scalar", &pb.FunctionOp{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(8)}}, addTensor1},
			{"le_tensor_scalar", &pb.FunctionOp{Op: "aten.le.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(7)}}, addTensor1},
			{"gt_tensor_scalar", &pb.FunctionOp{Op: "aten.gt.Tensor", Args: []*pb.OpArg{intArg(8), slotArg(0)}}, addTensor1},
			{"ge_tensor_scalar", &pb.FunctionOp{Op: "aten.ge.Tensor", Args: []*pb.OpArg{intArg(7), slotArg(0)}}, addTensor1},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				req := simpleCounterLoopReq(ones64(), tc.condOp, tc.incOp, 0)
				got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
				wl := got.GetOps()[1].GetWhileLoop()
				if wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_SUBGRAPHS || wl.GetFixedIterations() != 7 ||
					ruleCount(summary, whileLoopFixedSubgraphsRuleName) != 1 {
					t.Fatalf("got lowering=%v fixed=%d summary=%v, want SUBGRAPHS 7", wl.GetLowering(), wl.GetFixedIterations(), summary)
				}
			})
		}
	})

	t.Run("scalar_in_tensor_rejections", func(t *testing.T) {
		lt8 := &pb.FunctionOp{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(8)}}
		cases := []struct {
			name string
			req  *pb.DefineFunctionRequest
		}{
			{"add_tensor_step_2", simpleCounterLoopReq(ones64(), lt8, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(2)}}, 0)},
			{"add_tensor_alpha_2", simpleCounterLoopReq(ones64(), lt8, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(1)}, Kwargs: []*pb.NamedOpArg{{Name: "alpha", Value: intArg(2)}}}, 0)},
			{"add_tensor_float_1", simpleCounterLoopReq(ones64(), lt8, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), floatArg(1.0)}}, 0)},
			{"lt_tensor_float_limit", simpleCounterLoopReq(ones64(), &pb.FunctionOp{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), floatArg(8.0)}}, addTensor1, 0)},
			{"int8_overflow_with_tensor_ops", simpleCounterLoopReq(scalarFactoryOp("aten.zeros.default", "int8", seqArg()), &pb.FunctionOp{Op: "aten.lt.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(128)}}, addTensor1, 0)},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, summary := rewriteDefineFunctionForDevice(tc.req, "cuda:0")
				wl := got.GetOps()[1].GetWhileLoop()
				if got != tc.req || len(summary) != 0 || wl.GetLowering() != pb.WhileLoopLowering_WHILE_LOOP_LOWERING_UNSPECIFIED || wl.GetFixedIterations() != 0 {
					t.Fatalf("unexpectedly modified lowering=%v fixed=%d summary=%v", wl.GetLowering(), wl.GetFixedIterations(), summary)
				}
			})
		}
	})
}
