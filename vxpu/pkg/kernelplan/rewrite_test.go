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

package kernelplan

import (
	"math"
	"slices"
	"testing"

	"google.golang.org/protobuf/proto"

	planpb "github.com/gke-labs/generation-ai/vxpu/pkg/api/plan/v1alpha1"
	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

func slotArg(s uint32) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_ValueSlot{ValueSlot: s}}
}

func intArg(v int64) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_IntVal{IntVal: v}}
}

func floatArg(v float64) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_FloatVal{FloatVal: v}}
}

func seqArg(items ...*pb.OpArg) *pb.OpArg {
	return &pb.OpArg{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: items}}}
}

func TestRewriteDefineFunction_FusedAddRMSNormAndSlotRemap(t *testing.T) {
	// inputs: 0=x, 1=residual, 2=weight
	// op 0: aten.add.Tensor(0, 1) -> slot 3 (hidden)
	// op 1: aten.rms_norm.default(3, [4], 2, 1e-5) -> slot 4 (normed)
	// op 2: aten.cat.default([4, 3], 0) -> slot 5
	// outputs: [5, 3]
	req := &pb.DefineFunctionRequest{
		SessionId: "s1",
		Name:      "block",
		NumInputs: 3,
		Ops: []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(1e-5)}},
			{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(4), slotArg(3)), intArg(0)}},
		},
		OutputSlots: []uint32{5, 3},
		Compile:     true,
	}
	orig := proto.CloneOf(req)

	got, changed, err := RewriteDefineFunction(req, "cuda:0", nil)
	if err != nil {
		t.Fatalf("RewriteDefineFunction: %v", err)
	}
	if !changed {
		t.Fatal("expected rewrite to fire on cuda:0")
	}
	if !proto.Equal(req, orig) {
		t.Fatal("RewriteDefineFunction mutated input request")
	}
	if len(got.GetOps()) != 2 {
		t.Fatalf("len(ops) = %d, want 2", len(got.GetOps()))
	}
	fused := got.GetOps()[0]
	if fused.GetOp() != fusedAddRMSNormWorkerOp || fused.GetUnpackOutputs() != 2 {
		t.Fatalf("op[0] = (%q, unpack=%d), want (%q, unpack=2)", fused.GetOp(), fused.GetUnpackOutputs(), fusedAddRMSNormWorkerOp)
	}
	if len(fused.GetArgs()) != 3 ||
		fused.GetArgs()[0].GetValueSlot() != 0 ||
		fused.GetArgs()[1].GetValueSlot() != 1 ||
		fused.GetArgs()[2].GetValueSlot() != 2 {
		t.Fatalf("unexpected fused args: %v", fused.GetArgs())
	}
	if len(fused.GetKwargs()) != 1 || fused.GetKwargs()[0].GetName() != "eps" || fused.GetKwargs()[0].GetValue().GetFloatVal() != 1e-5 {
		t.Fatalf("unexpected fused kwargs: %v", fused.GetKwargs())
	}
	// Slot 3 is normed (was 4), slot 4 is hidden (was 3).
	catItems := got.GetOps()[1].GetArgs()[0].GetSequenceVal().GetItems()
	if catItems[0].GetValueSlot() != 3 || catItems[1].GetValueSlot() != 4 {
		t.Fatalf("cat sequence slots = [%d, %d], want [3, 4]", catItems[0].GetValueSlot(), catItems[1].GetValueSlot())
	}
	if !slices.Equal(got.GetOutputSlots(), []uint32{5, 4}) {
		t.Fatalf("output_slots = %v, want [5 4]", got.GetOutputSlots())
	}
	if !got.GetCompile() || got.GetName() != "block" || got.GetSessionId() != "s1" {
		t.Fatalf("metadata not preserved: %+v", got)
	}
}

func TestRewriteDefineFunction_NonAdjacentAndChainedLayers(t *testing.T) {
	t.Run("place_at_add_with_intervening_reader", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 3,
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}}, // 3 (hidden)
				{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(3)}},           // 4
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(8))}, Kwargs: []*pb.NamedOpArg{ // 5 (normed)
					{Name: "weight", Value: slotArg(2)},
					{Name: "eps", Value: floatArg(1e-6)},
				}},
				{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(5), slotArg(4)}}, // 6
			},
			OutputSlots: []uint32{6, 3},
		}
		got, changed, err := RewriteDefineFunction(req, "cuda", nil)
		if err != nil {
			t.Fatalf("RewriteDefineFunction: %v", err)
		}
		if !changed {
			t.Fatal("expected rewrite to fire")
		}
		if len(got.GetOps()) != 3 || got.GetOps()[0].GetOp() != fusedAddRMSNormWorkerOp {
			t.Fatalf("unexpected ops: %v", got.GetOps())
		}
		// op0 -> 3 (normed), 4 (hidden); op1 relu(4) -> 5; op2 mul(3, 5) -> 6
		if got.GetOps()[1].GetArgs()[0].GetValueSlot() != 4 {
			t.Fatalf("relu arg slot = %d, want 4", got.GetOps()[1].GetArgs()[0].GetValueSlot())
		}
		if got.GetOps()[2].GetArgs()[0].GetValueSlot() != 3 || got.GetOps()[2].GetArgs()[1].GetValueSlot() != 5 {
			t.Fatalf("mul arg slots = [%d, %d], want [3, 5]", got.GetOps()[2].GetArgs()[0].GetValueSlot(), got.GetOps()[2].GetArgs()[1].GetValueSlot())
		}
		if !slices.Equal(got.GetOutputSlots(), []uint32{6, 4}) {
			t.Fatalf("output_slots = %v, want [6 4]", got.GetOutputSlots())
		}
	})

	t.Run("place_at_norm_when_weight_defined_between", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 3,
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},                                          // 3 (hidden)
				{Op: "aten.mul.Scalar", Args: []*pb.OpArg{slotArg(2), floatArg(1.0)}},                                       // 4 (weight)
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(8)), slotArg(4), floatArg(1e-6)}}, // 5 (normed)
			},
			OutputSlots: []uint32{5, 3},
		}
		got, changed, err := RewriteDefineFunction(req, "cuda:0", nil)
		if err != nil {
			t.Fatalf("RewriteDefineFunction: %v", err)
		}
		if !changed {
			t.Fatal("expected rewrite to fire")
		}
		if len(got.GetOps()) != 2 || got.GetOps()[0].GetOp() != "aten.mul.Scalar" || got.GetOps()[1].GetOp() != fusedAddRMSNormWorkerOp {
			t.Fatalf("unexpected ops: %v", got.GetOps())
		}
		// op0 mul -> 3; op1 fused(0, 1, 3) -> 4 (normed), 5 (hidden)
		if got.GetOps()[1].GetArgs()[2].GetValueSlot() != 3 {
			t.Fatalf("fused weight slot = %d, want 3", got.GetOps()[1].GetArgs()[2].GetValueSlot())
		}
		if !slices.Equal(got.GetOutputSlots(), []uint32{4, 5}) {
			t.Fatalf("output_slots = %v, want [4 5]", got.GetOutputSlots())
		}
	})

	t.Run("chained_two_layers", func(t *testing.T) {
		req := &pb.DefineFunctionRequest{
			NumInputs: 4, // 0=x, 1=res, 2=w1, 3=w2
			Ops: []*pb.FunctionOp{
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}, Kwargs: []*pb.NamedOpArg{{Name: "alpha", Value: intArg(1)}}}, // 4
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(4), seqArg(intArg(4)), slotArg(2), floatArg(1e-6)}},                     // 5
				{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(5), slotArg(4)}},                                                              // 6
				{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(6), seqArg(intArg(4)), slotArg(3), floatArg(1e-5)}},                     // 7
			},
			OutputSlots: []uint32{7, 6},
		}
		got, changed, err := RewriteDefineFunction(req, "cuda:0", nil)
		if err != nil {
			t.Fatalf("RewriteDefineFunction: %v", err)
		}
		if !changed {
			t.Fatal("expected chained rewrite to fire")
		}
		if len(got.GetOps()) != 2 {
			t.Fatalf("len(ops) = %d, want 2", len(got.GetOps()))
		}
		// op0 -> 4 (n1), 5 (h1); op1 fused(4, 5, 3) -> 6 (n2), 7 (h2)
		op1 := got.GetOps()[1]
		if op1.GetOp() != fusedAddRMSNormWorkerOp ||
			op1.GetArgs()[0].GetValueSlot() != 4 ||
			op1.GetArgs()[1].GetValueSlot() != 5 ||
			op1.GetArgs()[2].GetValueSlot() != 3 {
			t.Fatalf("unexpected second fused op: %v", op1)
		}
		if !slices.Equal(got.GetOutputSlots(), []uint32{6, 7}) {
			t.Fatalf("output_slots = %v, want [6 7]", got.GetOutputSlots())
		}
	})
}

func TestRewriteDefineFunction_SkippedCases(t *testing.T) {
	validReq := &pb.DefineFunctionRequest{
		NumInputs: 3,
		Ops: []*pb.FunctionOp{
			{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
			{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(1e-6)}},
		},
		OutputSlots: []uint32{4, 3},
	}

	cases := []struct {
		name   string
		device string
		cat    *planpb.KernelCatalog
		req    *pb.DefineFunctionRequest
	}{
		{name: "cpu_reference_only", device: "cpu", req: validReq},
		{name: "tpu_reference_only", device: "xla:0", req: validReq},
		{name: "empty_device", device: "", req: validReq},
		{name: "empty_catalog", device: "cuda:0", cat: &planpb.KernelCatalog{}, req: validReq},
		{
			name:   "add_alpha_not_one",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}, Kwargs: []*pb.NamedOpArg{{Name: "alpha", Value: floatArg(2.0)}}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(1e-6)}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "inplace_add_not_matched",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add_.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(1e-6)}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "missing_weight",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), {Kind: &pb.OpArg_NoneVal{NoneVal: true}}, floatArg(1e-6)}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "missing_eps",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2)}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "nan_or_negative_eps",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(math.NaN())}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "multidim_normalized_shape",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(2), intArg(4)), slotArg(2), floatArg(1e-6)}},
				},
				OutputSlots: []uint32{4},
			},
		},
		{
			name:   "intervening_mutation",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.mul_.Scalar", Args: []*pb.OpArg{slotArg(3), floatArg(2.0)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(2), floatArg(1e-6)}},
				},
				OutputSlots: []uint32{5},
			},
		},
		{
			name:   "malformed_slot_reference",
			device: "cuda:0",
			req: &pb.DefineFunctionRequest{
				NumInputs: 3,
				Ops: []*pb.FunctionOp{
					{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(0), slotArg(1)}},
					{Op: "aten.rms_norm.default", Args: []*pb.OpArg{slotArg(3), seqArg(intArg(4)), slotArg(99), floatArg(1e-6)}},
				},
				OutputSlots: []uint32{4},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, changed, err := RewriteDefineFunction(tc.req, tc.device, tc.cat)
			if err != nil {
				t.Fatalf("RewriteDefineFunction(%s): %v", tc.name, err)
			}
			if changed || got != tc.req {
				t.Fatalf("expected request unchanged for %s, got changed=%v", tc.name, changed)
			}
		})
	}
}
