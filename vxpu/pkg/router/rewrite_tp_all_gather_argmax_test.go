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

func assertOnlyScalarAllGathers(t *testing.T, numInputs uint32, ops []*pb.FunctionOp, slotMeta []*pb.SlotMeta, worldSize int64) {
	t.Helper()
	agCount, curSlot := 0, numInputs
	for _, op := range ops {
		outCount := uint32(max(int(op.GetUnpackOutputs()), 1))
		if op.GetOp() == TPAllGatherOp {
			agCount++
			src := op.GetArgs()[0].GetValueSlot()
			inShape, outShape := slotMeta[src].GetShape(), slotMeta[curSlot].GetShape()
			if got := inShape[len(inShape)-1]; got != 1 {
				t.Fatalf("%s gathered last dim %d, want 1 (scalar per rank)", TPAllGatherOp, got)
			}
			if got := outShape[len(outShape)-1]; got != worldSize {
				t.Fatalf("%s output last dim %d, want worldSize=%d", TPAllGatherOp, got, worldSize)
			}
		}
		curSlot += outCount
	}
	if agCount != 2 {
		t.Fatalf("got %d %s ops, want 2 (values and indices) for worldSize=%d", agCount, TPAllGatherOp, worldSize)
	}
}

func assertArgmaxMultiRankEquiv(t *testing.T, orig, got *pb.DefineFunctionRequest, rankInputs [][]testTensor, want []float64, wantShape []int64) {
	t.Helper()
	ws := len(rankInputs)
	origReqs, gotReqs := make([]*pb.DefineFunctionRequest, ws), make([]*pb.DefineFunctionRequest, ws)
	for r := range ws {
		origReqs[r], gotReqs[r] = orig, got
	}
	origOut := evalTPMultiRank(t, origReqs, rankInputs)
	gotOut := evalTPMultiRank(t, gotReqs, rankInputs)
	for r := range ws {
		if !slices.Equal(gotOut[r][0].shape, origOut[r][0].shape) || !slices.Equal(gotOut[r][0].shape, wantShape) {
			t.Fatalf("rank %d shape = %v, orig = %v, want = %v", r, gotOut[r][0].shape, origOut[r][0].shape, wantShape)
		}
		if !slices.Equal(gotOut[r][0].data, origOut[r][0].data) || !slices.Equal(gotOut[r][0].data, want) {
			t.Fatalf("rank %d data = %v, orig = %v, want = %v", r, gotOut[r][0].data, origOut[r][0].data, want)
		}
	}
}

func TestRewriteTPAllGatherArgmax_PositiveAndTieBreaking(t *testing.T) {
	// 4 ranks x shardSize=4 (vocab=16), 5 batch rows covering:
	// row 0: unique max on rank 2, local idx 3 -> global 11
	// row 1: intra-shard tie on rank 1 (local idx 1 and 3) -> lowest local idx: 4+1 = 5
	// row 2: cross-shard tie on rank 1 (local idx 2) and rank 3 (local idx 0) -> lowest rank: 4+2 = 6
	// row 3: all-equal values across all shards -> global 0
	// row 4: all-negative values with max at last rank, last slot -> global 15
	rowShards := [4][]float64{
		// rank 0
		{
			1, 2, 3, 4,
			0, 1, 2, 3,
			1, 1, 1, 1,
			5, 5, 5, 5,
			-9, -8, -7, -6,
		},
		// rank 1
		{
			0, 1, 2, 3,
			2, 9, 4, 9,
			2, 3, 7, 1,
			5, 5, 5, 5,
			-5, -4, -3, -4,
		},
		// rank 2
		{
			0, 5, 6, 8,
			1, 2, 3, 4,
			0, 0, 0, 0,
			5, 5, 5, 5,
			-3, -2, -3, -4,
		},
		// rank 3
		{
			7, 6, 5, 4,
			8, 8, 8, 8,
			7, 7, 7, 7,
			5, 5, 5, 5,
			-2, -2, -2, -1,
		},
	}
	wantIdx := []float64{11, 5, 6, 0, 15}
	rankInputs2D := make([][]testTensor, 4)
	for r := range 4 {
		rankInputs2D[r] = []testTensor{{shape: []int64{5, 4}, data: rowShards[r]}}
	}

	t.Run("2d_keepdim_false_and_true", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			dsl       string
			wantShape []int64
		}{
			{
				name: "keepdim_false",
				dsl: `%local: bf16[5, 4]
					%full: bf16[5, 16] = vxpu.tp_all_gather.default(%local, -1)
					%idx: i64[5] = aten.argmax.default(%full, -1)
					return %idx`,
				wantShape: []int64{5},
			},
			{
				name: "keepdim_true_positive_dim",
				dsl: `%local: f32[5, 4]
					%full: f32[5, 16] = vxpu.tp_all_gather.default(%local, 1)
					%idx: i64[5, 1] = aten.argmax.default(%full, 1, true)
					return %idx`,
				wantShape: []int64{5, 1},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := parseATenGraph(t, tc.dsl)
				orig := proto.CloneOf(req)
				got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
				if !proto.Equal(req, orig) {
					t.Fatalf("rewriteDefineFunctionForDevice mutated caller request")
				}
				if ruleCount(summary, tpAllGatherArgmaxRuleName) != 1 {
					t.Fatalf("summary = %v, want %s=1", summary, tpAllGatherArgmaxRuleName)
				}
				assertOnlyScalarAllGathers(t, got.GetNumInputs(), got.GetOps(), got.GetSlotMeta(), 4)
				assertArgmaxMultiRankEquiv(t, orig, got, rankInputs2D, wantIdx, tc.wantShape)
				// Second pass must be a no-op (1-pass convergence on scalar gathers).
				if got2, summary2 := rewriteDefineFunctionForDevice(got, "cuda:0"); ruleCount(summary2, tpAllGatherArgmaxRuleName) != 0 || got2 != got {
					t.Fatalf("second pass re-triggered rewrite: summary=%v", summary2)
				}
			})
		}
	})

	t.Run("1d_keepdim_false_and_true", func(t *testing.T) {
		rankIn := [][]testTensor{
			{{shape: []int64{3}, data: []float64{-3, -1, -2}}},
			{{shape: []int64{3}, data: []float64{-1, 4, 4}}},
		}
		for _, tc := range []struct {
			name      string
			keepdim   bool
			wantShape []int64
		}{
			{"keepdim_false", false, nil},
			{"keepdim_true", true, []int64{1}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				outShape := []int64{}
				if tc.keepdim {
					outShape = []int64{1}
				}
				req := &pb.DefineFunctionRequest{
					NumInputs: 1, OutputSlots: []uint32{2},
					Ops: []*pb.FunctionOp{
						{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0)}},
						{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(-1), boolOpArg(tc.keepdim)}},
					},
					SlotMeta: []*pb.SlotMeta{
						testSlotMeta("bfloat16", 3), testSlotMeta("bfloat16", 6), testSlotMeta("int64", outShape...),
					},
				}
				got, summary := rewriteDefineFunctionForDevice(req, "tpu")
				if ruleCount(summary, tpAllGatherArgmaxRuleName) != 1 {
					t.Fatalf("summary = %v, want %s=1", summary, tpAllGatherArgmaxRuleName)
				}
				assertOnlyScalarAllGathers(t, got.GetNumInputs(), got.GetOps(), got.GetSlotMeta(), 2)
				assertArgmaxMultiRankEquiv(t, req, got, rankIn, []float64{4}, tc.wantShape)
			})
		}
	})

	t.Run("decode_view_select_cast_and_recipe_replay", func(t *testing.T) {
		req := parseATenGraph(t, `%local: bf16[5, 4]
			%full: bf16[5, 16] = vxpu.tp_all_gather.default(%local, -1)
			%v3d: bf16[5, 1, 16] = aten.view.default(%full, [5, 1, 16])
			%last: bf16[5, 16] = aten.select.int(%v3d, 1, -1)
			%f32: f32[5, 16] = aten.to.dtype(%last, float32)
			%idx: i64[5] = aten.argmax.default(%f32, -1)
			return %idx`)
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, tpAllGatherArgmaxRuleName) != 1 {
			t.Fatalf("summary = %v, want %s=1", summary, tpAllGatherArgmaxRuleName)
		}
		assertOnlyScalarAllGathers(t, got.GetNumInputs(), got.GetOps(), got.GetSlotMeta(), 4)
		assertArgmaxMultiRankEquiv(t, req, got, rankInputs2D, wantIdx, []int64{5})

		// Verify OptimizationRecipe record and replay support.
		recipe := RecordOptimizationRecipe(req, "cuda:0", summary)
		replayed, replaySummary, err := ApplyOptimizationRecipe(req, "cuda:0", recipe)
		if err != nil || ruleCount(replaySummary, tpAllGatherArgmaxRuleName) != 1 || !proto.Equal(replayed, got) {
			t.Fatalf("ApplyOptimizationRecipe err=%v summary=%v equal=%v", err, replaySummary, proto.Equal(replayed, got))
		}
	})

	t.Run("while_loop_decode_body", func(t *testing.T) {
		stepReq := parseATenGraph(t, `%tok: i64[2]
			bound %w_emb: f32[4096, 4]
			bound %w_lm: f32[4096, 4]
			%emb: f32[2, 4] = aten.embedding.default(%w_emb, %tok)
			%wt: f32[4, 4096] = aten.t.default(%w_lm)
			%mm: f32[2, 4096] = aten.mm.default(%emb, %wt)
			%logits: f32[2, 1, 4096] = aten.view.default(%mm, [2, 1, 4096])
			%last: f32[2, 4096] = aten.select.int(%logits, 1, -1)
			%f32: f32[2, 4096] = aten.to.dtype(%last, float32)
			%next: i64[2] = aten.argmax.default(%f32, -1)
			return %next`)
		loopReq := wrapTPWhileLoop(stepReq, 2, true)
		plan, err := ShardDefineFunctionTP(loopReq, 4)
		if err != nil {
			t.Fatalf("ShardDefineFunctionTP: %v", err)
		}
		rewrittenRanks := make([]*pb.DefineFunctionRequest, 4)
		for r := range 4 {
			got, summary := rewriteDefineFunctionForDevice(plan.RankRequests[r], "cuda:0")
			if ruleCount(summary, tpAllGatherArgmaxRuleName) != 2 {
				t.Fatalf("rank %d summary = %v, want %s=2 (prefill + while_loop body)", r, summary, tpAllGatherArgmaxRuleName)
			}
			assertOnlyScalarAllGathers(t, got.GetNumInputs()+uint32(len(got.GetBoundInputHandles())), got.GetOps(), got.GetSlotMeta(), 4)
			ops := got.GetOps()
			body := ops[len(ops)-1].GetWhileLoop().GetBody()
			assertOnlyScalarAllGathers(t, body.GetNumInputs(), body.GetOps(), body.GetSlotMeta(), 4)
			rewrittenRanks[r] = got
		}
		// Numerical equivalence across all 4 ranks through prefill and WhileLoop decode.
		fullIn := makeWhileLoopInputs(loopReq)
		fullIn[1] = testTensor{shape: []int64{2}, data: []float64{3, 7}}
		rankIn := make([][]testTensor, 4)
		for r := range 4 {
			rankIn[r] = slices.Clone(fullIn)
			for bi, spec := range plan.WeightShards {
				if spec.Sharded {
					rankIn[r][int(loopReq.GetNumInputs())+bi] = sliceTensorSpec(fullIn[int(loopReq.GetNumInputs())+bi], spec, r, 4)
				}
			}
		}
		want := evalTPMultiRank(t, []*pb.DefineFunctionRequest{loopReq}, [][]testTensor{fullIn})[0]
		gotOut := evalTPMultiRank(t, rewrittenRanks, rankIn)
		for r := range 4 {
			if len(gotOut[r]) != len(want) {
				t.Fatalf("rank %d output count = %d, want %d", r, len(gotOut[r]), len(want))
			}
			for o := range want {
				if !slices.Equal(gotOut[r][o].shape, want[o].shape) || !slices.Equal(gotOut[r][o].data, want[o].data) {
					t.Fatalf("rank %d out %d = (%v, %v), want (%v, %v)", r, o, gotOut[r][o].shape, gotOut[r][o].data, want[o].shape, want[o].data)
				}
			}
		}
	})
}

func TestRewriteTPAllGatherArgmax_NegativeBailouts(t *testing.T) {
	cases := []struct {
		name string
		req  *pb.DefineFunctionRequest
	}{
		{
			name: "gathered_logits_also_returned",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[2] = aten.argmax.default(%full, -1)
				return %idx, %full`),
		},
		{
			name: "gathered_logits_multiple_consumers",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[2] = aten.argmax.default(%full, -1)
				%other: bf16[2, 16] = aten.neg.default(%full)
				return %idx, %other`),
		},
		{
			name: "intermediate_multiple_consumers",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%v: bf16[2, 1, 16] = aten.view.default(%full, [2, 1, 16])
				%last: bf16[2, 16] = aten.select.int(%v, 1, -1)
				%idx: i64[2] = aten.argmax.default(%last, -1)
				return %idx, %last`),
		},
		{
			name: "argmax_mismatched_dim",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[16] = aten.argmax.default(%full, 0)
				return %idx`),
		},
		{
			name: "argmax_none_dim",
			req: &pb.DefineFunctionRequest{
				NumInputs: 1, OutputSlots: []uint32{2},
				Ops: []*pb.FunctionOp{
					{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0), intOpArg(-1)}},
					{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(1)}},
				},
				SlotMeta: []*pb.SlotMeta{testSlotMeta("bfloat16", 2, 4), testSlotMeta("bfloat16", 2, 16), testSlotMeta("int64")},
			},
		},
		{
			name: "all_gather_non_last_dim",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[8, 4] = vxpu.tp_all_gather.default(%local, 0)
				%idx: i64[8] = aten.argmax.default(%full, -1)
				return %idx`),
		},
		{
			name: "narrowing_fp_cast_between_gather_and_argmax",
			req: parseATenGraph(t, `%local: f32[2, 4]
				%full: f32[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%narrow: bf16[2, 16] = aten.to.dtype(%full, bfloat16)
				%idx: i64[2] = aten.argmax.default(%narrow, -1)
				return %idx`),
		},
		{
			name: "non_monotone_op_between_gather_and_argmax",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 16] = vxpu.tp_all_gather.default(%local, -1)
				%neg: bf16[2, 16] = aten.neg.default(%full)
				%idx: i64[2] = aten.argmax.default(%neg, -1)
				return %idx`),
		},
		{
			name: "unknown_slot_meta",
			req: &pb.DefineFunctionRequest{
				NumInputs: 1, OutputSlots: []uint32{2},
				Ops: []*pb.FunctionOp{
					{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0), intOpArg(-1)}},
					{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(-1)}},
				},
			},
		},
		{
			name: "dynamic_unknown_shape_dim",
			req: &pb.DefineFunctionRequest{
				NumInputs: 1, OutputSlots: []uint32{2},
				Ops: []*pb.FunctionOp{
					{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0), intOpArg(-1)}},
					{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(-1)}},
				},
				SlotMeta: []*pb.SlotMeta{testSlotMeta("bfloat16", 2, -1), testSlotMeta("bfloat16", 2, -1), testSlotMeta("int64", 2)},
			},
		},
		{
			name: "non_divisible_full_size",
			req: parseATenGraph(t, `%local: bf16[2, 3]
				%full: bf16[2, 10] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[2] = aten.argmax.default(%full, -1)
				return %idx`),
		},
		{
			name: "world_size_one",
			req: parseATenGraph(t, `%local: bf16[2, 4]
				%full: bf16[2, 4] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[2] = aten.argmax.default(%full, -1)
				return %idx`),
		},
		{
			name: "shard_size_one",
			req: parseATenGraph(t, `%local: bf16[2, 1]
				%full: bf16[2, 4] = vxpu.tp_all_gather.default(%local, -1)
				%idx: i64[2] = aten.argmax.default(%full, -1)
				return %idx`),
		},
		{
			name: "mutation_barrier_between_gather_and_argmax",
			req: &pb.DefineFunctionRequest{
				NumInputs: 2, OutputSlots: []uint32{4},
				Ops: []*pb.FunctionOp{
					{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0), intOpArg(-1)}},
					{Op: "aten.add_.Tensor", Args: []*pb.OpArg{opSlotArg(1), opSlotArg(1)}},
					{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(2), intOpArg(-1)}},
				},
				SlotMeta: []*pb.SlotMeta{
					testSlotMeta("bfloat16", 2, 4), testSlotMeta("bfloat16", 2, 4),
					testSlotMeta("bfloat16", 2, 16), testSlotMeta("bfloat16", 2, 4), testSlotMeta("int64", 2),
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			orig := proto.CloneOf(tc.req)
			got, summary := rewriteDefineFunctionForDevice(tc.req, "cuda:0")
			if ruleCount(summary, tpAllGatherArgmaxRuleName) != 0 || !proto.Equal(got, orig) {
				t.Fatalf("expected bailout for %s, got summary=%v", tc.name, summary)
			}
		})
	}
}
