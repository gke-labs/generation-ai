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
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// kvDecodeWhileLoopReq builds a functional while_loop decode graph with K/V
// caches and an output token buffer allocated inside the function and updated
// via aten.index_copy.default, followed by SDPA.
func kvDecodeWhileLoopReq() *pb.DefineFunctionRequest {
	cond := &pb.FunctionSubgraph{
		NumInputs:   9,
		Ops:         []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(4)}}},
		OutputSlots: []uint32{9},
	}
	body := &pb.FunctionSubgraph{
		NumInputs: 9, // 0 step, 1 k_cache, 2 v_cache, 3 out_tokens, 4..8 invariants
		Ops: []*pb.FunctionOp{
			{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(0), intArg(0)}},                                           // 9: pos
			{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(1), intArg(2), slotArg(9), slotArg(6)}, ProvenanceId: 1}, // 10: k_next
			{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(2), intArg(2), slotArg(9), slotArg(7)}, ProvenanceId: 1}, // 11: v_next
			{Op: "aten.scaled_dot_product_attention.default", Args: []*pb.OpArg{slotArg(5), slotArg(10), slotArg(11), slotArg(8)}, // 12: attn
				Kwargs: []*pb.NamedOpArg{{Name: "enable_gqa", Value: boolArg(true)}}},
			{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(0)}},                                            // 13: tok_1d
			{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(3), intArg(0), slotArg(9), slotArg(13)}, ProvenanceId: 1}, // 14: toks_next
			{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},                                                   // 15: step_next
		},
		OutputSlots: []uint32{15, 10, 11, 14},
	}
	return &pb.DefineFunctionRequest{
		SessionId: "sess-1", Name: "kv_decode_loop", NumInputs: 5, Compile: true, CompileMode: "reduce-overhead",
		Provenance: &pb.FunctionProvenance{
			ModulePaths: []string{"decode"}, ModuleTypes: []string{"Decoder"}, SourceLocations: []string{"decode.py:42"},
			Modules: []*pb.ModuleScope{{PathId: 1, TypeId: 1}}, Entries: []*pb.OpProvenance{{ModuleId: 1, SourceId: 1}},
		},
		Ops: []*pb.FunctionOp{
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg()}},
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(1), intArg(2), intArg(8), intArg(8))}},
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(1), intArg(2), intArg(8), intArg(8))}},
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(8))}},
			{WhileLoop: &pb.WhileLoopOp{
				Cond: cond, Body: body, CarriedSlots: []uint32{5, 6, 7, 8}, InvariantSlots: []uint32{0, 1, 2, 3, 4}, MaxIterations: 8,
			}},
		},
		OutputSlots: []uint32{9, 10, 11, 12},
	}
}

func baseSingleBufLoop() *pb.DefineFunctionRequest {
	return &pb.DefineFunctionRequest{
		NumInputs: 2, // 0: pos, 1: src
		Ops: []*pb.FunctionOp{
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(8))}}, // 2: buf
			{WhileLoop: &pb.WhileLoopOp{
				Cond:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(1), intArg(4)}}}, OutputSlots: []uint32{3}},
				Body:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}}}, OutputSlots: []uint32{3}},
				CarriedSlots: []uint32{2}, InvariantSlots: []uint32{0, 1},
			}},
		},
		OutputSlots: []uint32{3},
	}
}

func baseTwoBufLoop(bodyOps []*pb.FunctionOp, bodyOutputs []uint32) *pb.DefineFunctionRequest {
	return &pb.DefineFunctionRequest{
		NumInputs: 2, // 0: pos, 1: src
		Ops: []*pb.FunctionOp{
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(8))}}, // 2: a
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(8))}}, // 3: b
			{WhileLoop: &pb.WhileLoopOp{
				Cond:         &pb.FunctionSubgraph{NumInputs: 4, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(2), intArg(4)}}}, OutputSlots: []uint32{4}},
				Body:         &pb.FunctionSubgraph{NumInputs: 4, Ops: bodyOps, OutputSlots: bodyOutputs},
				CarriedSlots: []uint32{2, 3}, InvariantSlots: []uint32{0, 1},
			}},
		},
		OutputSlots: []uint32{4, 5},
	}
}

func readLoopTraceArtifact(t *testing.T, traceDir string) *pb.FunctionTraceArtifact {
	t.Helper()
	entries, err := os.ReadDir(traceDir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", traceDir, err)
	}
	for _, ent := range entries {
		raw, err := os.ReadFile(filepath.Join(traceDir, ent.Name()))
		if err != nil {
			t.Fatalf("ReadFile(%s): %v", ent.Name(), err)
		}
		var art pb.FunctionTraceArtifact
		if err := protojson.Unmarshal(raw, &art); err != nil {
			t.Fatalf("protojson.Unmarshal(%s): %v", ent.Name(), err)
		}
		if hasWhileLoop(art.GetPreRewrite().GetOps()) {
			return &art
		}
	}
	t.Fatalf("expected a FunctionTraceArtifact containing while_loop in %d files", len(entries))
	return nil
}

func countBodyOps(req *pb.DefineFunctionRequest, opName string) int {
	n := 0
	for _, op := range req.GetOps() {
		if wl := op.GetWhileLoop(); wl != nil {
			for _, bop := range wl.GetBody().GetOps() {
				if bop.GetOp() == opName {
					n++
				}
			}
		}
	}
	return n
}

func TestWhileLoopBufferDonation_KVAndOutputTokensOnCUDA(t *testing.T) {
	req := kvDecodeWhileLoopReq()
	orig := proto.CloneOf(req)

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if !proto.Equal(req, orig) {
		t.Fatal("rewriteDefineFunctionForDevice mutated caller request")
	}
	if len(summary) != 1 || summary[0].GetRule() != whileLoopBufferDonationRuleName || summary[0].GetAppliedCount() != 3 {
		t.Fatalf("summary = %v, want [{%s 3}]", summary, whileLoopBufferDonationRuleName)
	}
	bodyOps := got.GetOps()[4].GetWhileLoop().GetBody().GetOps()
	for _, idx := range []int{1, 2, 5} {
		if bodyOps[idx].GetOp() != "aten.index_copy_.default" || bodyOps[idx].GetProvenanceId() != 1 {
			t.Fatalf("body op %d = (%q, prov=%d), want (aten.index_copy_.default, 1)", idx, bodyOps[idx].GetOp(), bodyOps[idx].GetProvenanceId())
		}
	}
	if !proto.Equal(got.GetOps()[4].GetWhileLoop().GetCond(), orig.GetOps()[4].GetWhileLoop().GetCond()) {
		t.Fatal("cond subgraph was modified")
	}
	if got.GetCompileMode() != "reduce-overhead" || !got.GetCompile() {
		t.Fatalf("compile settings changed: compile=%v mode=%q", got.GetCompile(), got.GetCompileMode())
	}
}

func TestWhileLoopBufferDonation_NoOpOnNonCUDA(t *testing.T) {
	req := kvDecodeWhileLoopReq()
	for _, device := range []string{"cpu", ""} {
		t.Run("device_"+device, func(t *testing.T) {
			if got, summary := rewriteDefineFunctionForDevice(req, device); got != req || len(summary) != 0 {
				t.Fatalf("device %q: got same=%v summary=%v, want untouched no-op", device, got == req, summary)
			}
		})
	}
	for _, device := range []string{"tpu", "tpu:0", "xla", "xla:0"} {
		t.Run("device_"+device, func(t *testing.T) {
			got, summary := rewriteDefineFunctionForDevice(req, device)
			if ruleCount(summary, whileLoopBufferDonationRuleName) != 0 || countBodyOps(got, "aten.index_copy.default") != 3 {
				t.Fatalf("device %q: summary=%v functional_index_copy=%d, want no buffer donation", device, summary, countBodyOps(got, "aten.index_copy.default"))
			}
		})
	}
}

func TestWhileLoopBufferDonation_EquivalentOpsAndFreshProducers(t *testing.T) {
	cases := []struct {
		name        string
		outerAlloc  *pb.FunctionOp
		bodyUpdate  *pb.FunctionOp
		wantInplace string
	}{
		{
			name:        "empty_memory_format_with_index_copy_kwargs",
			outerAlloc:  &pb.FunctionOp{Op: "aten.empty.memory_format", Args: []*pb.OpArg{seqArg(intArg(8))}},
			bodyUpdate:  &pb.FunctionOp{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0)}, Kwargs: []*pb.NamedOpArg{{Name: "index", Value: slotArg(1)}, {Name: "source", Value: slotArg(2)}}},
			wantInplace: "aten.index_copy_.default",
		},
		{
			name:        "clone_with_index_put",
			outerAlloc:  &pb.FunctionOp{Op: "aten.clone.default", Args: []*pb.OpArg{slotArg(0)}},
			bodyUpdate:  &pb.FunctionOp{Op: "aten.index_put.default", Args: []*pb.OpArg{slotArg(0), seqArg(noneArg(), slotArg(1)), slotArg(2), boolArg(false)}},
			wantInplace: "aten.index_put_.default",
		},
		{
			name:        "full_with_scatter_src",
			outerAlloc:  &pb.FunctionOp{Op: "aten.full.default", Args: []*pb.OpArg{seqArg(intArg(8)), intArg(0)}},
			bodyUpdate:  &pb.FunctionOp{Op: "aten.scatter.src", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}},
			wantInplace: "aten.scatter_.src",
		},
		{
			name:        "prefill_index_copy_with_scatter_value",
			outerAlloc:  &pb.FunctionOp{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}},
			bodyUpdate:  &pb.FunctionOp{Op: "aten.scatter.value", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), intArg(7)}},
			wantInplace: "aten.scatter_.value",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := &pb.DefineFunctionRequest{
				NumInputs: 3, // 0: init, 1: idx, 2: val
				Ops: []*pb.FunctionOp{
					tc.outerAlloc, // 3: fresh buffer
					{WhileLoop: &pb.WhileLoopOp{
						Cond:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(1), intArg(4)}}}, OutputSlots: []uint32{3}},
						Body:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{tc.bodyUpdate}, OutputSlots: []uint32{3}},
						CarriedSlots: []uint32{3}, InvariantSlots: []uint32{1, 2},
					}},
				},
				OutputSlots: []uint32{4},
			}
			got, summary := rewriteDefineFunctionForDevice(req, "cuda")
			if len(summary) != 1 || summary[0].GetAppliedCount() != 1 {
				t.Fatalf("summary = %v, want 1 donation", summary)
			}
			if op := got.GetOps()[1].GetWhileLoop().GetBody().GetOps()[0].GetOp(); op != tc.wantInplace {
				t.Fatalf("rewritten op = %q, want %q", op, tc.wantInplace)
			}
		})
	}
}

func TestWhileLoopBufferDonation_PreUpdatePureReadAllowed(t *testing.T) {
	req := baseSingleBufLoop()
	body := req.Ops[1].WhileLoop.Body
	body.Ops = []*pb.FunctionOp{
		{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(0), intArg(0), intArg(1)}},
		{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(2)}},
		{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(4)}},
	}
	body.OutputSlots = []uint32{5}

	got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
	if len(summary) != 1 || summary[0].GetAppliedCount() != 1 {
		t.Fatalf("summary = %v, want 1 donation", summary)
	}
	if op := got.GetOps()[1].GetWhileLoop().GetBody().GetOps()[2].GetOp(); op != "aten.index_copy_.default" {
		t.Fatalf("op = %q, want aten.index_copy_.default", op)
	}
}

func TestWhileLoopBufferDonation_SoundRejections(t *testing.T) {
	modSingle := func(fn func(*pb.DefineFunctionRequest)) func() *pb.DefineFunctionRequest {
		return func() *pb.DefineFunctionRequest {
			req := baseSingleBufLoop()
			fn(req)
			return req
		}
	}
	indexCopyBody := []*pb.FunctionOp{
		{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(2), slotArg(3)}},
	}
	toDtypeCase := func(castDtype string) func() *pb.DefineFunctionRequest {
		return modSingle(func(req *pb.DefineFunctionRequest) {
			body := req.Ops[1].WhileLoop.Body
			body.Ops = []*pb.FunctionOp{
				{Op: "aten.to.dtype", Args: []*pb.OpArg{slotArg(0), intArg(15)}},
				{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}},
				{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(3), intArg(1)}},
			}
			body.OutputSlots = []uint32{4}
			body.SlotMeta = []*pb.SlotMeta{
				testSlotMeta("bfloat16", 8), testSlotMeta("int64", 1), testSlotMeta("bfloat16", 1),
				testSlotMeta(castDtype, 8), testSlotMeta("bfloat16", 8), testSlotMeta(castDtype, 8),
			}
		})
	}

	cases := []struct {
		name  string
		build func() *pb.DefineFunctionRequest
	}{
		{"body_reads_pre_update_after_index_copy", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[1].WhileLoop.Body.Ops = append(req.Ops[1].WhileLoop.Body.Ops, &pb.FunctionOp{Op: "aten.sub.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(0)}})
		})},
		{"body_reads_view_of_pre_update_after_index_copy", modSingle(func(req *pb.DefineFunctionRequest) {
			b := req.Ops[1].WhileLoop.Body
			b.Ops = []*pb.FunctionOp{
				{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(0), intArg(0), intArg(4)}},
				{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}},
				{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(3), intArg(1)}},
			}
			b.OutputSlots = []uint32{4}
		})},
		{"body_to_dtype_alias_with_bf16_slot_meta", toDtypeCase("bf16")},
		{"body_to_dtype_alias_with_mislabeled_float32_slot_meta", toDtypeCase("float32")},
		{"body_self_overlapping_source", modSingle(func(req *pb.DefineFunctionRequest) {
			b := req.Ops[1].WhileLoop.Body
			b.Ops = []*pb.FunctionOp{
				{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(0), intArg(0), intArg(0), intArg(1)}},
				{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(3)}},
			}
			b.OutputSlots = []uint32{4}
		})},
		{"body_self_overlapping_index_put_indices", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[1].WhileLoop.Body.Ops = []*pb.FunctionOp{{Op: "aten.index_put.default", Args: []*pb.OpArg{slotArg(0), seqArg(slotArg(0)), slotArg(2)}}}
		})},
		{"body_swapped_carried_outputs", func() *pb.DefineFunctionRequest { return baseTwoBufLoop(indexCopyBody, []uint32{1, 4}) }},
		{"body_post_update_aliases_second_carried_output", func() *pb.DefineFunctionRequest {
			return baseTwoBufLoop(append(append([]*pb.FunctionOp(nil), indexCopyBody...), &pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{slotArg(4)}}), []uint32{4, 5})
		}},
		{"body_pre_update_escapes_to_other_carried_output", func() *pb.DefineFunctionRequest { return baseTwoBufLoop(indexCopyBody, []uint32{4, 0}) }},
		{"body_impure_consumer_of_post_update", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[1].WhileLoop.Body.Ops = append(req.Ops[1].WhileLoop.Body.Ops, &pb.FunctionOp{Op: "custom.unknown_op.default", Args: []*pb.OpArg{slotArg(3)}})
		})},
		{"outer_carried_is_caller_input", modSingle(func(req *pb.DefineFunctionRequest) { req.Ops[1].WhileLoop.CarriedSlots = []uint32{0} })},
		{"outer_carried_is_expanded_view", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[0] = &pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{slotArg(0), seqArg(intArg(8))}}
		})},
		{"outer_carried_duplicated_in_carried_slots", func() *pb.DefineFunctionRequest {
			req := baseTwoBufLoop(indexCopyBody, []uint32{4, 1})
			req.Ops[2].WhileLoop.CarriedSlots = []uint32{2, 2}
			return req
		}},
		{"outer_carried_also_in_invariant_slots", modSingle(func(req *pb.DefineFunctionRequest) {
			wl := req.Ops[1].WhileLoop
			wl.InvariantSlots = []uint32{0, 1, 2}
			wl.Cond.NumInputs, wl.Cond.OutputSlots, wl.Body.NumInputs, wl.Body.OutputSlots = 4, []uint32{4}, 4, []uint32{4}
		})},
		{"outer_view_of_carried_in_invariant_slots", modSingle(func(req *pb.DefineFunctionRequest) {
			wl := req.Ops[1].WhileLoop
			wl.InvariantSlots = []uint32{0, 1, 3}
			wl.Cond.NumInputs, wl.Cond.OutputSlots, wl.Body.NumInputs, wl.Body.OutputSlots = 4, []uint32{4}, 4, []uint32{4}
			req.Ops = []*pb.FunctionOp{req.Ops[0], {Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(2), intArg(0), intArg(0), intArg(4)}}, req.Ops[1]}
			req.OutputSlots = []uint32{4}
		})},
		{"outer_pre_loop_buffer_returned_as_graph_output", modSingle(func(req *pb.DefineFunctionRequest) { req.OutputSlots = []uint32{3, 2} })},
		{"outer_pre_loop_buffer_read_after_while_loop", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops = append(req.Ops, &pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(3), slotArg(2)}})
			req.OutputSlots = []uint32{4}
		})},
		{"outer_impure_op_uses_buffer_before_loop", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops = []*pb.FunctionOp{req.Ops[0], {Op: "custom.escape.default", Args: []*pb.OpArg{slotArg(2)}}, req.Ops[1]}
			req.OutputSlots = []uint32{4}
		})},
		{"malformed_slot_meta_fails_closed", func() *pb.DefineFunctionRequest {
			req := kvDecodeWhileLoopReq()
			req.SlotMeta = []*pb.SlotMeta{testSlotMeta("int64"), testSlotMeta("int64")}
			return req
		}},
		{"malformed_provenance_id_in_body_fails_closed", func() *pb.DefineFunctionRequest {
			req := kvDecodeWhileLoopReq()
			req.Ops[4].WhileLoop.Body.Ops[1].ProvenanceId = 99
			return req
		}},
		{"index_copy_with_out_kwarg_fails_closed", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[1].WhileLoop.Body.Ops[0].Kwargs = []*pb.NamedOpArg{{Name: "out", Value: slotArg(2)}}
		})},
		{"oversized_num_inputs_fails_closed", modSingle(func(req *pb.DefineFunctionRequest) {
			req.NumInputs = math.MaxUint32 - 10
		})},
		{"oversized_unpack_outputs_fails_closed", modSingle(func(req *pb.DefineFunctionRequest) {
			req.Ops[1].WhileLoop.Body.Ops = append(req.Ops[1].WhileLoop.Body.Ops, &pb.FunctionOp{
				Op: "aten.topk.default", Args: []*pb.OpArg{slotArg(0)}, UnpackOutputs: math.MaxUint32 - 10,
			})
		})},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			if got, summary := rewriteDefineFunctionForDevice(req, "cuda:0"); got != req || len(summary) != 0 {
				t.Fatalf("case %s: got same=%v summary=%v, want untouched no-op", tc.name, got == req, summary)
			}
			if !proto.Equal(req, orig) {
				t.Fatalf("case %s mutated caller request", tc.name)
			}
		})
	}
}

func TestWhileLoopBufferDonation_ComposesWithSSAFusion(t *testing.T) {
	// Body has fused_add_rmsnorm (add + rms_norm) feeding a donatable index_copy
	// on a freshly allocated carried buffer.
	// Outer slots: 0 x [1,4], 1 res [1,4], 2 w [4], 3 pos [1], 4 buf [4,4] (zeros), 5 loop_out.
	// Body slots:  0 buf [4,4], 1 x [1,4], 2 res [1,4], 3 w [4], 4 pos [1],
	//              5 add [1,4], 6 norm [1,4], 7 next_buf [4,4].
	req := &pb.DefineFunctionRequest{
		NumInputs: 4,
		Ops: []*pb.FunctionOp{
			{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(4), intArg(4))}},
			{WhileLoop: &pb.WhileLoopOp{
				Cond: &pb.FunctionSubgraph{
					NumInputs:   5,
					Ops:         []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(4), intArg(4)}}},
					OutputSlots: []uint32{5},
					SlotMeta: []*pb.SlotMeta{
						testSlotMeta("bfloat16", 4, 4), testSlotMeta("bfloat16", 1, 4),
						testSlotMeta("bfloat16", 1, 4), testSlotMeta("bfloat16", 4),
						testSlotMeta("int64", 1), testSlotMeta("bool", 1),
					},
				},
				Body: &pb.FunctionSubgraph{
					NumInputs: 5,
					Ops: []*pb.FunctionOp{
						{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(1), slotArg(2)}},
						{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(5), seqArg(intArg(4)), slotArg(3), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}}},
						{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(4), slotArg(6)}},
					},
					OutputSlots: []uint32{7},
					SlotMeta: []*pb.SlotMeta{
						testSlotMeta("bfloat16", 4, 4), testSlotMeta("bfloat16", 1, 4),
						testSlotMeta("bfloat16", 1, 4), testSlotMeta("bfloat16", 4),
						testSlotMeta("int64", 1), testSlotMeta("bfloat16", 1, 4),
						testSlotMeta("bfloat16", 1, 4), testSlotMeta("bfloat16", 4, 4),
					},
				},
				CarriedSlots: []uint32{4}, InvariantSlots: []uint32{0, 1, 2, 3},
			}},
		},
		OutputSlots: []uint32{5},
		SlotMeta: []*pb.SlotMeta{
			testSlotMeta("bfloat16", 1, 4), testSlotMeta("bfloat16", 1, 4),
			testSlotMeta("bfloat16", 4), testSlotMeta("int64", 1),
			testSlotMeta("bfloat16", 4, 4), testSlotMeta("bfloat16", 4, 4),
		},
	}

	gotCUDA, sumCUDA := rewriteDefineFunctionForDevice(req, "cuda:0")
	if len(sumCUDA) != 2 ||
		sumCUDA[0].GetRule() != fusedAddRMSNormRuleName || sumCUDA[0].GetAppliedCount() != 1 ||
		sumCUDA[1].GetRule() != whileLoopBufferDonationRuleName || sumCUDA[1].GetAppliedCount() != 1 {
		t.Fatalf("CUDA summary = %v, want [%s:1 %s:1]", sumCUDA, fusedAddRMSNormRuleName, whileLoopBufferDonationRuleName)
	}
	if countBodyOps(gotCUDA, fusedAddRMSNormWorkerOp) != 1 || countBodyOps(gotCUDA, "aten.index_copy_.default") != 1 {
		t.Fatalf("CUDA body ops = %v, want fused_add_rmsnorm + index_copy_", gotCUDA.GetOps()[1].GetWhileLoop().GetBody().GetOps())
	}

	// Non-CUDA device with an active SSA fusion rule still fuses inside while_loop
	// without running buffer donation.
	activeCUDA := activeRewriteRulesForDevice("cuda:0", defaultRewriteRules)
	gotTPU, sumTPU := rewriteDefineFunctionForDeviceWithRules(req, "tpu:0", activeCUDA)
	if ruleCount(sumTPU, fusedAddRMSNormRuleName) != 1 || ruleCount(sumTPU, whileLoopBufferDonationRuleName) != 0 || ruleCount(sumTPU, whileLoopSubgraphsRuleName) != 1 {
		t.Fatalf("TPU summary = %v, want [%s:1 %s:1] without %s", sumTPU, fusedAddRMSNormRuleName, whileLoopSubgraphsRuleName, whileLoopBufferDonationRuleName)
	}
	if countBodyOps(gotTPU, fusedAddRMSNormWorkerOp) != 1 || countBodyOps(gotTPU, "aten.index_copy.default") != 1 {
		t.Fatalf("TPU body ops = %v, want fused_add_rmsnorm + functional index_copy", gotTPU.GetOps()[1].GetWhileLoop().GetBody().GetOps())
	}

	// CUDA still runs buffer donation even when no catalog SSA fusion rules are active.
	gotDonateOnly, sumDonateOnly := rewriteDefineFunctionForDeviceWithRules(req, "cuda:0", nil)
	if len(sumDonateOnly) != 1 || sumDonateOnly[0].GetRule() != whileLoopBufferDonationRuleName || sumDonateOnly[0].GetAppliedCount() != 1 {
		t.Fatalf("CUDA no-fusion summary = %v, want [%s:1]", sumDonateOnly, whileLoopBufferDonationRuleName)
	}
	if countBodyOps(gotDonateOnly, "aten.index_copy_.default") != 1 {
		t.Fatalf("CUDA no-fusion body ops = %v, want index_copy_", gotDonateOnly.GetOps()[1].GetWhileLoop().GetBody().GetOps())
	}
}

func TestWhileLoopBufferDonation_PartialAndNested(t *testing.T) {
	t.Run("partial_donation_when_only_one_buffer_safe", func(t *testing.T) {
		req := kvDecodeWhileLoopReq()
		body := req.Ops[4].WhileLoop.Body
		body.Ops = append(body.Ops, &pb.FunctionOp{Op: "aten.sub.Tensor", Args: []*pb.OpArg{slotArg(11), slotArg(2)}})

		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetAppliedCount() != 2 {
			t.Fatalf("summary = %v, want 2 donations (k_cache + out_tokens)", summary)
		}
		bodyOps := got.GetOps()[4].GetWhileLoop().GetBody().GetOps()
		if bodyOps[1].GetOp() != "aten.index_copy_.default" || bodyOps[2].GetOp() != "aten.index_copy.default" || bodyOps[5].GetOp() != "aten.index_copy_.default" {
			t.Fatalf("ops = (%q, %q, %q), want (index_copy_, index_copy, index_copy_)", bodyOps[1].GetOp(), bodyOps[2].GetOp(), bodyOps[5].GetOp())
		}
	})

	t.Run("nested_while_loop_inner_buffer_donated", func(t *testing.T) {
		inner := &pb.FunctionOp{WhileLoop: &pb.WhileLoopOp{
			Cond:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(1), intArg(2)}}}, OutputSlots: []uint32{3}},
			Body:         &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.index_copy.default", Args: []*pb.OpArg{slotArg(0), intArg(0), slotArg(1), slotArg(2)}}}, OutputSlots: []uint32{3}},
			CarriedSlots: []uint32{3}, InvariantSlots: []uint32{1, 2},
		}}
		req := &pb.DefineFunctionRequest{
			NumInputs: 3, // 0: step, 1: pos, 2: val
			Ops: []*pb.FunctionOp{{WhileLoop: &pb.WhileLoopOp{
				Cond: &pb.FunctionSubgraph{NumInputs: 3, Ops: []*pb.FunctionOp{{Op: "aten.lt.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(2)}}}, OutputSlots: []uint32{3}},
				Body: &pb.FunctionSubgraph{
					NumInputs: 3,
					Ops: []*pb.FunctionOp{
						{Op: "aten.zeros.default", Args: []*pb.OpArg{seqArg(intArg(4))}},
						inner,
						{Op: "aten.add.Scalar", Args: []*pb.OpArg{slotArg(0), intArg(1)}},
					},
					OutputSlots: []uint32{5},
				},
				CarriedSlots: []uint32{0}, InvariantSlots: []uint32{1, 2},
			}}},
			OutputSlots: []uint32{3},
		}
		got, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if len(summary) != 1 || summary[0].GetAppliedCount() != 1 {
			t.Fatalf("summary = %v, want 1 nested donation", summary)
		}
		if op := got.GetOps()[0].GetWhileLoop().GetBody().GetOps()[1].GetWhileLoop().GetBody().GetOps()[0].GetOp(); op != "aten.index_copy_.default" {
			t.Fatalf("inner op = %q, want aten.index_copy_.default", op)
		}
	})
}

func TestServerDefineFunction_WhileLoopBufferDonationByDevice(t *testing.T) {
	for _, tc := range []struct {
		name, device, wantOp string
		wantRule             bool
	}{
		{"cuda", "cuda:0", "aten.index_copy_.default", true},
		{"tpu", "tpu:0", "aten.index_copy.default", false},
		{"cpu", "cpu", "aten.index_copy.default", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			worker := newFakeTensorWorker()
			agentAddr := startAgent(t, &fakeAgent{endpoint: startFakeWorkerServer(t, worker)})
			traceDir := t.TempDir()
			srv := NewServer(nil, "", "", "")
			srv.UseLocalAgent(agentAddr)
			srv.UseFunctionTraceDir(traceDir)
			client := startRouterGRPC(t, srv)

			sessResp, err := client.CreateSession(ctx, &pb.CreateSessionRequest{Device: tc.device})
			if err != nil {
				t.Fatalf("CreateSession(%s): %v", tc.device, err)
			}
			req := kvDecodeWhileLoopReq()
			req.SessionId = sessResp.GetSessionId()
			if _, err := client.DefineFunction(ctx, req); err != nil {
				t.Fatalf("DefineFunction(%s): %v", tc.device, err)
			}
			worker.mu.Lock()
			forwarded := append([]*pb.DefineFunctionRequest(nil), worker.definedReqs...)
			worker.mu.Unlock()
			if len(forwarded) != 1 || countBodyOps(forwarded[0], tc.wantOp) != 3 {
				t.Fatalf("%s forwarded=%d wantOp=%s count=%d", tc.device, len(forwarded), tc.wantOp, countBodyOps(forwarded[0], tc.wantOp))
			}
			artifact := readLoopTraceArtifact(t, traceDir)
			hasRule := len(artifact.GetRewrites()) == 1 &&
				artifact.GetRewrites()[0].GetRule() == whileLoopBufferDonationRuleName &&
				artifact.GetRewrites()[0].GetAppliedCount() == 3
			if hasRule != tc.wantRule {
				t.Fatalf("%s trace rewrites = %v, wantRule=%v", tc.device, artifact.GetRewrites(), tc.wantRule)
			}
		})
	}
}

func TestTensorWorker_WhileLoopBufferDonation(t *testing.T) {
	traceDir := t.TempDir()
	pyBin, pyPath, routerAddr := startRouterWithRealWorkerAndTrace(t, "import vxpu.remote, vxpu.remote_compile", traceDir)
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")

	const decodeScript = `
import sys, torch
from torch import nn
from torch._higher_order_ops.while_loop import while_loop
import vxpu.remote, vxpu.remote_compile

router_addr, req_device = sys.argv[1], sys.argv[2]
assert not torch.cuda.is_available(), "remote client must have no local CUDA visible"

class FunctionalKVDecoder(nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8, num_heads: int = 2, max_steps: int = 6, eos_token: int = 11):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, hidden // num_heads
        self.max_steps, self.eos_token = max_steps, eos_token
        self.embed = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, start_token: torch.Tensor, init_done: torch.Tensor):
        dev, dtype = start_token.device, self.embed.weight.dtype
        step = torch.zeros((), dtype=torch.int64, device=dev)
        k_cache = torch.zeros((1, self.num_heads, self.max_steps, self.head_dim), dtype=dtype, device=dev)
        v_cache = torch.zeros((1, self.num_heads, self.max_steps, self.head_dim), dtype=dtype, device=dev)
        out_tokens = torch.zeros((self.max_steps,), dtype=torch.int64, device=dev)

        def cond_fn(cur_step, cur_tok, kc, vc, toks, is_done):
            return (cur_step < self.max_steps) & (~is_done)

        def body_fn(cur_step, cur_tok, kc, vc, toks, is_done):
            x = self.embed(cur_tok.unsqueeze(0))
            q = self.q_proj(x).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            pos = cur_step.unsqueeze(0)
            kc_next, vc_next = kc.index_copy(2, pos, k), vc.index_copy(2, pos, v)
            attn = torch.nn.functional.scaled_dot_product_attention(q, kc_next, vc_next)
            next_tok = torch.argmax(self.lm_head(attn.transpose(1, 2).reshape(1, -1)).squeeze(0), dim=-1)
            toks_next = toks.index_copy(0, pos, next_tok.unsqueeze(0))
            return cur_step + 1, next_tok, kc_next, vc_next, toks_next, is_done | (next_tok == self.eos_token)

        return while_loop(cond_fn, body_fn, (step, start_token, k_cache, v_cache, out_tokens, init_done))

torch.manual_seed(7)
ref_mod = FunctionalKVDecoder().eval()
state = {k: v.detach().cpu().clone() for k, v in ref_mod.state_dict().items()}
start_tok = torch.tensor(3, dtype=torch.int64)
not_done, already_done = torch.tensor(False, dtype=torch.bool), torch.tensor(True, dtype=torch.bool)
with torch.no_grad():
    ref_multi, ref_zero = ref_mod(start_tok, not_done), ref_mod(start_tok, already_done)

target_device = req_device if req_device else "cpu"
with vxpu.remote.enable(router=router_addr, device=target_device) as sess:
    rem_mod = FunctionalKVDecoder().eval()
    rem_mod.load_state_dict(state)
    rem_mod.to(sess.device)
    compiled = torch.compile(rem_mod, mode="reduce-overhead" if sess.remote_device.startswith("cuda") else "default")
    with torch.no_grad():
        got_multi = compiled(start_tok.to(sess.device), not_done.to(sess.device))
        got_zero = compiled(start_tok.to(sess.device), already_done.to(sess.device))
    for label, got, ref in (("multi-step", got_multi, ref_multi), ("zero-step", got_zero, ref_zero)):
        for idx, (g, r) in enumerate(zip(got, ref, strict=True)):
            torch.testing.assert_close(g.cpu(), r, atol=1e-4, rtol=1e-4, msg=f"{label} output {idx}")
print(f"WHILE_LOOP_DONATION_OK device={target_device}")
`

	cmd := exec.CommandContext(t.Context(), pyBin, "-c", decodeScript, routerAddr, reqDevice)
	cmd.Env = append(envWithoutCUDA(os.Environ()), "PYTHONPATH="+pyPath, "PYTHONDONTWRITEBYTECODE=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python while_loop decode through router failed: %v\n%s", err, string(out))
	}
	t.Logf("%s", strings.TrimSpace(string(out)))

	loopArtifact := readLoopTraceArtifact(t, traceDir)
	if gotOrig := countBodyOps(loopArtifact.GetPreRewrite(), "aten.index_copy.default"); gotOrig != 3 {
		t.Fatalf("original while_loop body has %d aten.index_copy.default ops, want 3", gotOrig)
	}
	if reqDevice == "cuda" {
		if gotRewritten := countBodyOps(loopArtifact.GetPostRewrite(), "aten.index_copy_.default"); gotRewritten != 3 {
			t.Fatalf("CUDA rewritten while_loop body has %d aten.index_copy_.default ops, want 3", gotRewritten)
		}
		if ruleCount(loopArtifact.GetRewrites(), whileLoopBufferDonationRuleName) != 3 ||
			ruleCount(loopArtifact.GetRewrites(), horizontalMMRuleName) != 1 {
			t.Fatalf("CUDA trace rewrites = %v, want %s=3 and %s=1",
				loopArtifact.GetRewrites(), whileLoopBufferDonationRuleName, horizontalMMRuleName)
		}
		return
	}
	if gotRewritten := countBodyOps(loopArtifact.GetPostRewrite(), "aten.index_copy.default"); gotRewritten != 3 {
		t.Fatalf("CPU rewritten while_loop body has %d aten.index_copy.default ops, want 3 (no-op)", gotRewritten)
	}
	cudaRewritten, cudaSummary := rewriteDefineFunctionForDevice(loopArtifact.GetPreRewrite(), "cuda:0")
	if gotCUDA := countBodyOps(cudaRewritten, "aten.index_copy_.default"); gotCUDA != 3 {
		t.Fatalf("real remote_compile request rewritten for cuda:0 has %d aten.index_copy_.default ops, want 3", gotCUDA)
	}
	if ruleCount(cudaSummary, whileLoopBufferDonationRuleName) != 3 ||
		ruleCount(cudaSummary, horizontalMMRuleName) != 1 {
		t.Fatalf("cuda:0 rewrite summary = %v, want %s=3 and %s=1",
			cudaSummary, whileLoopBufferDonationRuleName, horizontalMMRuleName)
	}
}
