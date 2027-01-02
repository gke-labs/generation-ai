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
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	pb "github.com/gke-labs/generation-ai/vxpu/pkg/api/v1alpha1"
)

// autoregressiveWhileLoopReq builds a realistic DefineFunctionRequest matching
// WhileLoopDecoder + single-layer transformer decode with explicit KV cache
// index_copy_ and causal SDPA, parameterized by batch size, EOS, and sampling guard.
func autoregressiveWhileLoopReq(batchSize, maxSteps, maxCacheLen int64, withEOS, withSampleGuard, functionalKV bool) *pb.DefineFunctionRequest {
	return buildAutoregressiveWhileLoopReq(batchSize, maxSteps, maxCacheLen, withEOS, withSampleGuard, functionalKV, 0)
}

func maskedCausalWhileLoopReq(batchSize, maxSteps, maskLen, maxCacheLen int64) *pb.DefineFunctionRequest {
	return buildAutoregressiveWhileLoopReq(batchSize, maxSteps, maxCacheLen, true, true, false, maskLen)
}

func buildAutoregressiveWhileLoopReq(batchSize, maxSteps, maxCacheLen int64, withEOS, withSampleGuard, functionalKV bool, maskLen int64) *pb.DefineFunctionRequest {
	// Outer inputs (dynamic):
	//   0: prompt_ids [B, 4] int64
	//   1: do_sample [] bool
	//   2: temperature [] float32
	// Bound inputs:
	//   3: embed_w [32, 16] float32
	//   4: qkv_w [16, 16] float32
	//   5: lm_w [32, 16] float32
	//   6: k_cache [B, 2, S_max, 8] float32
	//   7: v_cache [B, 2, S_max, 8] float32
	//   8: eos_ids [1] int64
	// Pre-loop ops:
	//   9:  prompt_emb = embedding(%3, %0) -> [B, 4, 16]
	//   10: step0 = scalar_tensor(1) -> [] int64
	//   11: first_tok = full([B], 3) -> [B] int64
	//   12: out_tokens = full([B, maxSteps], 2) -> [B, maxSteps] int64
	//   13: done0 = full([B], false) -> [B] bool
	//   14 (optional when maskLen > 0): decode_mask = full([B, maskLen], true) -> [B, maskLen] bool
	outerMeta := []*pb.SlotMeta{
		{Shape: []int64{batchSize, 4}, Dtype: "int64"},
		{Shape: nil, Dtype: "bool"},
		{Shape: nil, Dtype: "float32"},
		{Shape: []int64{32, 16}, Dtype: "float32"},
		{Shape: []int64{16, 16}, Dtype: "float32"},
		{Shape: []int64{32, 16}, Dtype: "float32"},
		{Shape: []int64{batchSize, 2, maxCacheLen, 8}, Dtype: "float32"},
		{Shape: []int64{batchSize, 2, maxCacheLen, 8}, Dtype: "float32"},
		{Shape: []int64{1}, Dtype: "int64"},
		{Shape: []int64{batchSize, 4, 16}, Dtype: "float32"},
		{Shape: nil, Dtype: "int64"},
		{Shape: []int64{batchSize}, Dtype: "int64"},
		{Shape: []int64{batchSize, maxSteps}, Dtype: "int64"},
		{Shape: []int64{batchSize}, Dtype: "bool"},
	}
	preOps := []*pb.FunctionOp{
		{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(3), opSlotArg(0)}},
		{Op: "aten.scalar_tensor.default", Args: []*pb.OpArg{{Kind: &pb.OpArg_IntVal{IntVal: 1}}}},
		{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg([]int64{batchSize}), {Kind: &pb.OpArg_IntVal{IntVal: 3}}}},
		{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg([]int64{batchSize, maxSteps}), {Kind: &pb.OpArg_IntVal{IntVal: 2}}}},
		{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg([]int64{batchSize}), {Kind: &pb.OpArg_BoolVal{BoolVal: false}}}},
	}
	if maskLen > 0 {
		preOps = append(preOps, &pb.FunctionOp{
			Op:   "aten.full.default",
			Args: []*pb.OpArg{intSeqOpArg([]int64{batchSize, maskLen}), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}},
		})
		outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{batchSize, maskLen}, Dtype: "bool"})
	}

	carried := []uint32{10, 11, 12, 13}
	invariants := []uint32{1, 2, 3, 4, 5, 8}
	if functionalKV {
		carried = append(carried, 6, 7)
	} else {
		invariants = append(invariants, 6, 7)
	}
	var invDecodeMask uint32
	if maskLen > 0 {
		invDecodeMask = uint32(len(carried) + len(invariants))
		invariants = append(invariants, 14)
	}
	numCarried := uint32(len(carried))
	numInputs := numCarried + uint32(len(invariants))

	invDoSample := numCarried + 0
	invTemp := numCarried + 1
	invEmbedW := numCarried + 2
	invQKVW := numCarried + 3
	invLMW := numCarried + 4
	invEOS := numCarried + 5
	var kCacheSlot, vCacheSlot uint32
	if functionalKV {
		kCacheSlot = 4
		vCacheSlot = 5
	} else {
		kCacheSlot = numCarried + 6
		vCacheSlot = numCarried + 7
	}

	subInMeta := make([]*pb.SlotMeta, 0, numInputs)
	for _, s := range carried {
		subInMeta = append(subInMeta, proto.CloneOf(outerMeta[s]))
	}
	for _, s := range invariants {
		subInMeta = append(subInMeta, proto.CloneOf(outerMeta[s]))
	}

	// Build cond subgraph.
	condMeta := append([]*pb.SlotMeta(nil), subInMeta...)
	condOps := []*pb.FunctionOp{
		{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: maxSteps}}}},
	}
	condMeta = append(condMeta, &pb.SlotMeta{Dtype: "bool"})
	condOut := numInputs
	if withEOS {
		condOps = append(condOps,
			&pb.FunctionOp{Op: "aten.all.default", Args: []*pb.OpArg{opSlotArg(3)}},
			&pb.FunctionOp{Op: "aten.bitwise_not.default", Args: []*pb.OpArg{opSlotArg(numInputs + 1)}},
			&pb.FunctionOp{Op: "aten.bitwise_and.Tensor", Args: []*pb.OpArg{opSlotArg(numInputs), opSlotArg(numInputs + 2)}},
		)
		condMeta = append(condMeta, &pb.SlotMeta{Dtype: "bool"}, &pb.SlotMeta{Dtype: "bool"}, &pb.SlotMeta{Dtype: "bool"})
		condOut = numInputs + 3
	}

	// Build body subgraph.
	bodyMeta := append([]*pb.SlotMeta(nil), subInMeta...)
	var bodyOps []*pb.FunctionOp
	emit := func(op *pb.FunctionOp, shape []int64, dtype string) uint32 {
		s := numInputs + uint32(len(bodyOps))
		bodyOps = append(bodyOps, op)
		bodyMeta = append(bodyMeta, &pb.SlotMeta{Shape: shape, Dtype: dtype})
		return s
	}

	pos := emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 3}}}}, nil, "int64")
	inputIds := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(1), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{batchSize, 1}, "int64")
	pos1d := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(pos), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}, []int64{1}, "int64")
	emb := emit(&pb.FunctionOp{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(invEmbedW), opSlotArg(inputIds)}}, []int64{batchSize, 1, 16}, "float32")
	arangeS := emit(&pb.FunctionOp{Op: "aten.arange.default", Args: []*pb.OpArg{{Kind: &pb.OpArg_IntVal{IntVal: maxCacheLen}}}}, []int64{maxCacheLen}, "int64")
	arangeRow := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(arangeS), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}, []int64{1, maxCacheLen}, "int64")
	posCol := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(pos1d), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{1, 1}, "int64")
	leMask := emit(&pb.FunctionOp{Op: "aten.le.Tensor", Args: []*pb.OpArg{opSlotArg(arangeRow), opSlotArg(posCol)}}, []int64{1, maxCacheLen}, "bool")
	m3 := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(leMask), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}, []int64{1, 1, maxCacheLen}, "bool")
	attnMask := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(m3), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{1, 1, 1, maxCacheLen}, "bool")
	var hasValid uint32
	if maskLen > 0 {
		var fullMask uint32
		if maskLen < maxCacheLen {
			fullMask = emit(&pb.FunctionOp{Op: "aten.constant_pad_nd.default", Args: []*pb.OpArg{opSlotArg(invDecodeMask), intSeqOpArg([]int64{0, maxCacheLen - maskLen}), {Kind: &pb.OpArg_FloatVal{FloatVal: 0}}}}, []int64{batchSize, maxCacheLen}, "bool")
		} else {
			fullMask = emit(&pb.FunctionOp{Op: "aten.alias.default", Args: []*pb.OpArg{opSlotArg(invDecodeMask)}}, []int64{batchSize, maxCacheLen}, "bool")
		}
		fm3 := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(fullMask), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{batchSize, 1, maxCacheLen}, "bool")
		fm4 := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(fm3), {Kind: &pb.OpArg_IntVal{IntVal: 2}}}}, []int64{batchSize, 1, 1, maxCacheLen}, "bool")
		rawMask := emit(&pb.FunctionOp{Op: "aten.bitwise_and.Tensor", Args: []*pb.OpArg{opSlotArg(attnMask), opSlotArg(fm4)}}, []int64{batchSize, 1, 1, maxCacheLen}, "bool")
		hasValid = emit(&pb.FunctionOp{Op: "aten.any.dim", Args: []*pb.OpArg{opSlotArg(rawMask), {Kind: &pb.OpArg_IntVal{IntVal: -1}}, {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}, []int64{batchSize, 1, 1, 1}, "bool")
		notHV := emit(&pb.FunctionOp{Op: "aten.bitwise_not.default", Args: []*pb.OpArg{opSlotArg(hasValid)}}, []int64{batchSize, 1, 1, 1}, "bool")
		attnMask = emit(&pb.FunctionOp{Op: "aten.bitwise_or.Tensor", Args: []*pb.OpArg{opSlotArg(rawMask), opSlotArg(notHV)}}, []int64{batchSize, 1, 1, maxCacheLen}, "bool")
		fmLong := emit(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(fullMask)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "int64"}}}}}, []int64{batchSize, maxCacheLen}, "int64")
		cs := emit(&pb.FunctionOp{Op: "aten.cumsum.default", Args: []*pb.OpArg{opSlotArg(fmLong), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize, maxCacheLen}, "int64")
		sub := emit(&pb.FunctionOp{Op: "aten.sub.Tensor", Args: []*pb.OpArg{opSlotArg(cs), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{batchSize, maxCacheLen}, "int64")
		clamped := emit(&pb.FunctionOp{Op: "aten.clamp.default", Args: []*pb.OpArg{opSlotArg(sub), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}, []int64{batchSize, maxCacheLen}, "int64")
		curPos := emit(&pb.FunctionOp{Op: "aten.index.Tensor", Args: []*pb.OpArg{opSlotArg(clamped), {Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: []*pb.OpArg{{Kind: &pb.OpArg_NoneVal{NoneVal: true}}, opSlotArg(pos1d)}}}}}}, []int64{batchSize, 1}, "int64")
		curPosF := emit(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(curPos)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "float32"}}}}}, []int64{batchSize, 1}, "float32")
		curPos3d := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(curPosF), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize, 1, 1}, "float32")
		emb = emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(emb), opSlotArg(curPos3d)}}, []int64{batchSize, 1, 16}, "float32")
	}

	flat := emit(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(emb), intSeqOpArg([]int64{batchSize, 16})}}, []int64{batchSize, 16}, "float32")
	proj2d := emit(&pb.FunctionOp{Op: "aten.mm.default", Args: []*pb.OpArg{opSlotArg(flat), opSlotArg(invQKVW)}}, []int64{batchSize, 16}, "float32")
	proj3d := emit(&pb.FunctionOp{Op: "aten._unsafe_view.default", Args: []*pb.OpArg{opSlotArg(proj2d), intSeqOpArg([]int64{batchSize, 1, 16})}}, []int64{batchSize, 1, 16}, "float32")
	heads4d := emit(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(proj3d), intSeqOpArg([]int64{batchSize, 1, 2, 8})}}, []int64{batchSize, 1, 2, 8}, "float32")
	qkv := emit(&pb.FunctionOp{Op: "aten.transpose.int", Args: []*pb.OpArg{opSlotArg(heads4d), {Kind: &pb.OpArg_IntVal{IntVal: 1}}, {Kind: &pb.OpArg_IntVal{IntVal: 2}}}}, []int64{batchSize, 2, 1, 8}, "float32")

	kvOpName := "aten.index_copy_.default"
	if functionalKV {
		kvOpName = "aten.index_copy.default"
	}
	kNext := emit(&pb.FunctionOp{Op: kvOpName, Args: []*pb.OpArg{opSlotArg(kCacheSlot), {Kind: &pb.OpArg_IntVal{IntVal: 2}}, opSlotArg(pos1d), opSlotArg(qkv)}}, []int64{batchSize, 2, maxCacheLen, 8}, "float32")
	vNext := emit(&pb.FunctionOp{Op: kvOpName, Args: []*pb.OpArg{opSlotArg(vCacheSlot), {Kind: &pb.OpArg_IntVal{IntVal: 2}}, opSlotArg(pos1d), opSlotArg(qkv)}}, []int64{batchSize, 2, maxCacheLen, 8}, "float32")
	attn := emit(&pb.FunctionOp{
		Op:   "aten.scaled_dot_product_attention.default",
		Args: []*pb.OpArg{opSlotArg(qkv), opSlotArg(kNext), opSlotArg(vNext)},
		Kwargs: []*pb.NamedOpArg{
			{Name: "attn_mask", Value: opSlotArg(attnMask)},
		},
	}, []int64{batchSize, 2, 1, 8}, "float32")
	if maskLen > 0 {
		zeros := emit(&pb.FunctionOp{Op: "aten.zeros_like.default", Args: []*pb.OpArg{opSlotArg(attn)}}, []int64{batchSize, 2, 1, 8}, "float32")
		attn = emit(&pb.FunctionOp{Op: "aten.where.self", Args: []*pb.OpArg{opSlotArg(hasValid), opSlotArg(attn), opSlotArg(zeros)}}, []int64{batchSize, 2, 1, 8}, "float32")
	}
	attnT := emit(&pb.FunctionOp{Op: "aten.transpose.int", Args: []*pb.OpArg{opSlotArg(attn), {Kind: &pb.OpArg_IntVal{IntVal: 1}}, {Kind: &pb.OpArg_IntVal{IntVal: 2}}}}, []int64{batchSize, 1, 2, 8}, "float32")
	attnM := emit(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(attnT), intSeqOpArg([]int64{batchSize, 1, 16})}}, []int64{batchSize, 1, 16}, "float32")
	logits3d := emit(&pb.FunctionOp{Op: "aten.linear.default", Args: []*pb.OpArg{opSlotArg(attnM), opSlotArg(invLMW)}}, []int64{batchSize, 1, 32}, "float32")
	logits2d := emit(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{opSlotArg(logits3d), {Kind: &pb.OpArg_IntVal{IntVal: 1}}, {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize, 32}, "float32")
	greedy := emit(&pb.FunctionOp{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(logits2d), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize}, "int64")

	rawNextTok := greedy
	if withSampleGuard {
		gtZero := emit(&pb.FunctionOp{Op: "aten.gt.Scalar", Args: []*pb.OpArg{opSlotArg(invTemp), {Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}}}}, nil, "bool")
		sampleCond := emit(&pb.FunctionOp{Op: "aten.bitwise_and.Tensor", Args: []*pb.OpArg{opSlotArg(invDoSample), opSlotArg(gtZero)}}, nil, "bool")
		noise := emit(&pb.FunctionOp{Op: "aten.rand_like.default", Args: []*pb.OpArg{opSlotArg(logits2d)}}, []int64{batchSize, 32}, "float32")
		noisy := emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(logits2d), opSlotArg(noise)}}, []int64{batchSize, 32}, "float32")
		sampled := emit(&pb.FunctionOp{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(noisy), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize}, "int64")
		rawNextTok = emit(&pb.FunctionOp{Op: "aten.where.self", Args: []*pb.OpArg{opSlotArg(sampleCond), opSlotArg(sampled), opSlotArg(greedy)}}, []int64{batchSize}, "int64")
	}

	nextTok := rawNextTok
	var doneNext uint32
	if withEOS {
		pad := emit(&pb.FunctionOp{Op: "aten.full_like.default", Args: []*pb.OpArg{opSlotArg(1), {Kind: &pb.OpArg_IntVal{IntVal: 2}}}}, []int64{batchSize}, "int64")
		nextTok = emit(&pb.FunctionOp{Op: "aten.where.self", Args: []*pb.OpArg{opSlotArg(3), opSlotArg(pad), opSlotArg(rawNextTok)}}, []int64{batchSize}, "int64")
		unsqTok := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(nextTok), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize, 1}, "int64")
		eqEOS := emit(&pb.FunctionOp{Op: "aten.eq.Tensor", Args: []*pb.OpArg{opSlotArg(unsqTok), opSlotArg(invEOS)}}, []int64{batchSize, 1}, "bool")
		anyEOS := emit(&pb.FunctionOp{Op: "aten.any.dim", Args: []*pb.OpArg{opSlotArg(eqEOS), {Kind: &pb.OpArg_IntVal{IntVal: -1}}}}, []int64{batchSize}, "bool")
		doneNext = emit(&pb.FunctionOp{Op: "aten.bitwise_or.Tensor", Args: []*pb.OpArg{opSlotArg(3), opSlotArg(anyEOS)}}, []int64{batchSize}, "bool")
	} else {
		doneNext = emit(&pb.FunctionOp{Op: "aten.clone.default", Args: []*pb.OpArg{opSlotArg(3)}}, []int64{batchSize}, "bool")
	}

	stepNext := emit(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, nil, "int64")
	step1d := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 0}}}}, []int64{1}, "int64")
	tok2d := emit(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(nextTok), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}, []int64{batchSize, 1}, "int64")
	outNext := emit(&pb.FunctionOp{Op: "aten.index_copy.default", Args: []*pb.OpArg{opSlotArg(2), {Kind: &pb.OpArg_IntVal{IntVal: 1}}, opSlotArg(step1d), opSlotArg(tok2d)}}, []int64{batchSize, maxSteps}, "int64")

	bodyOutputs := []uint32{stepNext, nextTok, outNext, doneNext}
	if functionalKV {
		bodyOutputs = append(bodyOutputs, kNext, vNext)
	}

	outTokensResultSlot := uint32(len(outerMeta)) + 2
	for _, s := range carried {
		outerMeta = append(outerMeta, proto.CloneOf(outerMeta[s]))
	}
	ops := append(preOps, &pb.FunctionOp{
		UnpackOutputs: numCarried,
		WhileLoop: &pb.WhileLoopOp{
			CarriedSlots:   carried,
			InvariantSlots: invariants,
			Cond: &pb.FunctionSubgraph{
				NumInputs:   numInputs,
				Ops:         condOps,
				OutputSlots: []uint32{condOut},
				SlotMeta:    condMeta,
			},
			Body: &pb.FunctionSubgraph{
				NumInputs:   numInputs,
				Ops:         bodyOps,
				OutputSlots: bodyOutputs,
				SlotMeta:    bodyMeta,
			},
		},
	})
	return &pb.DefineFunctionRequest{
		Name:              "test_autoregressive_while_loop",
		NumInputs:         3,
		BoundInputHandles: []uint64{101, 102, 103, 104, 105, 106},
		Ops:               ops,
		OutputSlots:       []uint32{outTokensResultSlot},
		SlotMeta:          outerMeta,
	}
}

func TestSpeculativeWhileLoop_RecognizesAndSynthesizesVerifyBody(t *testing.T) {
	t.Run("batch1_with_eos_and_sample_guard_cpu", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, true, true, false)
		out, summary := rewriteDefineFunctionForDevice(req, "cpu")
		if out == req {
			t.Fatalf("expected speculative rewrite to attach plan, got unchanged request")
		}
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected WhileLoopSpeculationPlan, summary=%v", summary)
		}
		if plan.GetMaxDraftDepth() != 3 || plan.GetInitialDraftDepth() != 3 {
			t.Fatalf("depths = (%d, %d), want (3, 3)", plan.GetMaxDraftDepth(), plan.GetInitialDraftDepth())
		}
		if !plan.GetHasPromptSlot() || plan.GetPromptOuterSlot() != 0 {
			t.Fatalf("prompt slot = (%v, %d), want (true, 0)", plan.GetHasPromptSlot(), plan.GetPromptOuterSlot())
		}
		if !plan.GetHasEos() || plan.GetPadTokenId() != 2 || plan.GetPositionOffset() != 3 || plan.GetMaxSteps() != 10 || plan.GetMaxCacheLen() != 32 {
			t.Fatalf("unexpected plan metadata: eos=%v pad=%d posOff=%d maxSteps=%d maxCache=%d",
				plan.GetHasEos(), plan.GetPadTokenId(), plan.GetPositionOffset(), plan.GetMaxSteps(), plan.GetMaxCacheLen())
		}
		if plan.GetSampleGuard() == nil || len(plan.GetSampleGuard().GetOps()) != 2 {
			t.Fatalf("expected 2-op sample_guard subgraph, got %v", plan.GetSampleGuard())
		}
		vb := plan.GetVerifyBody()
		if vb == nil || len(vb.GetOutputSlots()) != 1 {
			t.Fatalf("unexpected verify_body outputs: %v", vb.GetOutputSlots())
		}
		// Verify input 0 is [1, 4], input 1 is [4], and output 0 is [1, 4] int64.
		if got := vb.GetSlotMeta()[0].GetShape(); len(got) != 2 || got[0] != 1 || got[1] != 4 {
			t.Fatalf("verify input 0 shape = %v, want [1 4]", got)
		}
		if got := vb.GetSlotMeta()[1].GetShape(); len(got) != 1 || got[0] != 4 {
			t.Fatalf("verify input 1 shape = %v, want [4]", got)
		}
		outMeta := vb.GetSlotMeta()[vb.GetOutputSlots()[0]]
		if got := outMeta.GetShape(); len(got) != 2 || got[0] != 1 || got[1] != 4 || outMeta.GetDtype() != "int64" {
			t.Fatalf("verify output 0 meta = %v, want [1 4] int64", outMeta)
		}
	})

	t.Run("batch2_functional_kv_composes_with_cuda_donation", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(2, 8, 24, false, false, true)
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan on CUDA, summary=%v", summary)
		}
		if plan.GetHasEos() || !plan.GetHasDoneCarried() {
			t.Fatalf("expected has_eos=false has_done_carried=true, got (%v, %v)", plan.GetHasEos(), plan.GetHasDoneCarried())
		}
		if !plan.GetOutputTokensInplace() {
			t.Fatalf("expected output_tokens_inplace=true after CUDA buffer donation")
		}
		if len(plan.GetVerifyCarriedIndices()) != 2 {
			t.Fatalf("verify_carried_indices = %v, want 2 carried KV slots", plan.GetVerifyCarriedIndices())
		}
		if plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("batch2 max_draft_depth = %d, want 3 (W=4)", plan.GetMaxDraftDepth())
		}
	})

	t.Run("view_with_kwarg_size_widens_without_panic", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, false, false, false)
		wl := req.Ops[5].WhileLoop
		for _, op := range wl.Body.Ops {
			if op.GetOp() == "aten.view.default" && len(op.GetArgs()) == 2 {
				op.Kwargs = append(op.Kwargs, &pb.NamedOpArg{Name: "size", Value: op.Args[1]})
				op.Args = op.Args[:1]
				break
			}
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) == nil {
			t.Fatalf("expected view with kwarg size to widen cleanly")
		}
	})

	t.Run("left_padded_attention_mask_attaches_and_widens_mask", func(t *testing.T) {
		cases := []struct {
			name        string
			device      string
			batchSize   int64
			maskLen     int64
			maxCacheLen int64
			wantWidth   int64
		}{
			{"batch1_constant_pad_nd_cuda", "cuda:0", 1, 11, 32, 4},
			{"batch2_alias_exact_len_cpu", "cpu", 2, 11, 11, 4},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				req := maskedCausalWhileLoopReq(tc.batchSize, 8, tc.maskLen, tc.maxCacheLen)
				out, summary := rewriteDefineFunctionForDevice(req, tc.device)
				plan := firstSpeculativePlan(out.GetOps())
				if plan == nil {
					t.Fatalf("expected speculative plan for masked causal loop, summary=%v", summary)
				}
				vb := plan.GetVerifyBody()
				var sawSDPAMask, sawCurPos bool
				cur := vb.GetNumInputs()
				for _, op := range vb.GetOps() {
					switch op.GetOp() {
					case "aten.scaled_dot_product_attention.default":
						maskSlot := op.GetKwargs()[0].GetValue().GetValueSlot()
						wantMask := []int64{tc.batchSize, 1, tc.wantWidth, tc.maxCacheLen}
						if got := vb.GetSlotMeta()[maskSlot].GetShape(); !slices.Equal(got, wantMask) {
							t.Fatalf("widened SDPA attn_mask shape = %v, want %v", got, wantMask)
						}
						sawSDPAMask = true
					case "aten.index.Tensor":
						wantPos := []int64{tc.batchSize, tc.wantWidth}
						if got := vb.GetSlotMeta()[cur].GetShape(); !slices.Equal(got, wantPos) {
							t.Fatalf("widened cur_pos shape = %v, want %v", got, wantPos)
						}
						sawCurPos = true
					}
					cur += max(op.GetUnpackOutputs(), 1)
				}
				if !sawSDPAMask || !sawCurPos {
					t.Fatalf("expected widened SDPA mask and cur_pos in verify_body, got sdpa=%v curPos=%v", sawSDPAMask, sawCurPos)
				}
			})
		}
	})
}

func TestSpeculativeWhileLoop_FailsClosed(t *testing.T) {
	t.Run("high_batch_skips_speculation", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(8, 10, 32, true, true, false)
		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected batch=8 to skip speculation")
		}
	})

	t.Run("tpu_device_skips_speculation", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, true, true, false)
		out, _ := rewriteDefineFunctionForDevice(req, "tpu:0")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected TPU device to skip host-driven speculation")
		}
	})

	t.Run("non_kv_inplace_mutation_fails_closed", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, false, false, false)
		wl := req.Ops[5].WhileLoop
		// Add an in-place scalar counter mutation (like _ScriptedLM.decode_steps.add_(1) or recurrent conv state).
		wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{
			Op:   "aten.add_.Tensor",
			Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 1}}},
		})
		wl.Body.SlotMeta = append(wl.Body.SlotMeta, &pb.SlotMeta{Dtype: "int64"})
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected non-KV in-place mutation to fail closed")
		}
	})

	t.Run("is_causal_true_over_static_kv_fails_closed", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, false, false, false)
		wl := req.Ops[5].WhileLoop
		for _, op := range wl.Body.Ops {
			if op.GetOp() == "aten.scaled_dot_product_attention.default" {
				op.Kwargs = []*pb.NamedOpArg{{Name: "is_causal", Value: &pb.OpArg{Kind: &pb.OpArg_BoolVal{BoolVal: true}}}}
			}
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected is_causal=True over static KV cache to fail closed")
		}
	})

	t.Run("bitwise_or_non_causal_mask_fails_closed", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, false, false, false)
		wl := req.Ops[5].WhileLoop
		// Insert an unguarded causal_mask | ones_mask before SDPA.
		var sdpaIdx int
		var oldMask uint32
		for i, op := range wl.Body.Ops {
			if op.GetOp() == "aten.scaled_dot_product_attention.default" {
				sdpaIdx = i
				oldMask = op.Kwargs[0].Value.GetValueSlot()
				break
			}
		}
		insertAt := sdpaIdx
		newOps := make([]*pb.FunctionOp, 0, len(wl.Body.Ops)+2)
		newOps = append(newOps, wl.Body.Ops[:insertAt]...)
		allTrueSlot := wl.Body.NumInputs + uint32(insertAt)
		orSlot := allTrueSlot + 1
		newOps = append(newOps,
			&pb.FunctionOp{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg([]int64{1, 1, 1, 32}), {Kind: &pb.OpArg_BoolVal{BoolVal: true}}}},
			&pb.FunctionOp{Op: "aten.bitwise_or.Tensor", Args: []*pb.OpArg{opSlotArg(oldMask), opSlotArg(allTrueSlot)}},
		)
		// Shift value slots >= allTrueSlot by +2 in remaining ops and outputs.
		shiftMap := make(map[uint32]uint32)
		for s := uint32(0); s < uint32(len(wl.Body.SlotMeta)); s++ {
			if s < allTrueSlot {
				shiftMap[s] = s
			} else {
				shiftMap[s] = s + 2
			}
		}
		for _, op := range wl.Body.Ops[insertAt:] {
			shifted, ok := remapFunctionOp(op, shiftMap)
			if !ok {
				t.Fatalf("failed to shift op %s", op.GetOp())
			}
			if shifted.GetOp() == "aten.scaled_dot_product_attention.default" {
				shifted.Kwargs[0].Value = opSlotArg(orSlot)
			}
			newOps = append(newOps, shifted)
		}
		newMeta := make([]*pb.SlotMeta, 0, len(wl.Body.SlotMeta)+2)
		newMeta = append(newMeta, wl.Body.SlotMeta[:allTrueSlot]...)
		newMeta = append(newMeta,
			&pb.SlotMeta{Shape: []int64{1, 1, 1, 32}, Dtype: "bool"},
			&pb.SlotMeta{Shape: []int64{1, 1, 1, 32}, Dtype: "bool"},
		)
		newMeta = append(newMeta, wl.Body.SlotMeta[allTrueSlot:]...)
		for i, outS := range wl.Body.OutputSlots {
			wl.Body.OutputSlots[i] = shiftMap[outS]
		}
		wl.Body.Ops = newOps
		wl.Body.SlotMeta = newMeta

		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected arbitrary bitwise_or attention mask to fail closed")
		}
	})

	t.Run("argmax_with_dim_none_fails_closed", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(2, 10, 32, true, true, false)
		wl := req.Ops[5].WhileLoop
		for i, op := range wl.Body.Ops {
			if op.GetOp() == "aten.argmax.default" {
				op.Args = op.Args[:1]
				wl.Body.SlotMeta[wl.Body.NumInputs+uint32(i)] = &pb.SlotMeta{Dtype: "int64"}
				break
			}
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected argmax with dim=None to fail closed")
		}
	})

	t.Run("forward_reading_carried_done_fails_closed", func(t *testing.T) {
		req := autoregressiveWhileLoopReq(1, 10, 32, true, false, false)
		wl := req.Ops[5].WhileLoop
		// Make aten.linear.default's input depend on carried done (slot 3) via add.
		for i, op := range wl.Body.Ops {
			if op.GetOp() == "aten.linear.default" {
				// Replace logits3d consumer input with a dummy op reading slot 3 (done).
				op.Args = append(op.Args, opSlotArg(3))
				_ = i
				break
			}
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected forward slice reading carried done slot to fail closed")
		}
	})

	t.Run("empty_reduction_dim_fails_closed", func(t *testing.T) {
		op := &pb.FunctionOp{
			Op:   "aten.amax.default",
			Args: []*pb.OpArg{opSlotArg(0), intSeqOpArg(nil)},
		}
		symShapes := map[uint32]symShape{
			0: {{symConst, 1}, {symM, 1}, {symConst, 16}},
		}
		if _, _, ok := widenReductionOp(op, op, symShapes); ok {
			t.Fatalf("expected widenReductionOp with empty dim=[] to fail closed")
		}
	})

	t.Run("remap_op_arg_rejects_unmapped_slot", func(t *testing.T) {
		if _, ok := remapOpArg(opSlotArg(99), map[uint32]uint32{0: 0}); ok {
			t.Fatalf("expected remapOpArg to reject unmapped ValueSlot")
		}
	})

	t.Run("masked_nan_guard_without_where_fails_closed", func(t *testing.T) {
		req := maskedCausalWhileLoopReq(1, 8, 11, 32)
		wl := req.Ops[6].WhileLoop
		var sdpaSlot, whereSlot uint32
		cur := wl.Body.NumInputs
		for _, op := range wl.Body.Ops {
			switch op.GetOp() {
			case "aten.scaled_dot_product_attention.default":
				sdpaSlot = cur
			case "aten.where.self":
				if len(op.Args) == 3 && op.Args[1].GetValueSlot() == sdpaSlot {
					whereSlot = cur
				}
			case "aten.transpose.int":
				if len(op.Args) > 0 && op.Args[0].GetValueSlot() == whereSlot {
					op.Args[0] = opSlotArg(sdpaSlot)
				}
			}
			cur += max(op.GetUnpackOutputs(), 1)
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected masked NaN guard with unguarded SDPA consumer to fail closed")
		}
	})

	t.Run("non_causal_padding_mask_with_nan_guard_fails_closed", func(t *testing.T) {
		req := maskedCausalWhileLoopReq(1, 8, 11, 32)
		wl := req.Ops[6].WhileLoop
		for _, op := range wl.Body.Ops {
			if op.GetOp() == "aten.bitwise_and.Tensor" && len(op.Args) == 2 {
				// Replace causal_mask & full_mask_4d with full_mask_4d & full_mask_4d (non-causal).
				op.Args[0] = proto.CloneOf(op.Args[1])
				break
			}
		}
		out, _ := rewriteDefineFunctionForDevice(req, "cpu")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected non-causal padding mask with NaN guard to fail closed")
		}
	})

	t.Run("cumsum_pad_and_bool_index_on_dynamic_dims_fail_closed", func(t *testing.T) {
		dynSym := map[uint32]symShape{
			0: {{symConst, 1}, {symM, 1}, {symConst, 8}},
			1: {{symConst, 1}, {symConst, 32}},
			2: {{symM, 1}},
		}
		cumsumOp := &pb.FunctionOp{Op: "aten.cumsum.default", Args: []*pb.OpArg{opSlotArg(0), {Kind: &pb.OpArg_IntVal{IntVal: 1}}}}
		if _, _, ok := widenCumsumOp(cumsumOp, cumsumOp, dynSym); ok {
			t.Fatalf("expected cumsum along dynamic symM dim to fail closed")
		}
		padOp := &pb.FunctionOp{Op: "aten.constant_pad_nd.default", Args: []*pb.OpArg{opSlotArg(0), intSeqOpArg([]int64{0, 0, 0, 2})}}
		if _, _, ok := widenConstantPadNdOp(padOp, padOp, dynSym, &pb.SlotMeta{Shape: []int64{1, 3, 8}}); ok {
			t.Fatalf("expected constant_pad_nd on dynamic symM dim to fail closed")
		}
		boolIdxOp := &pb.FunctionOp{
			Op: "aten.index.Tensor",
			Args: []*pb.OpArg{
				opSlotArg(1),
				{Kind: &pb.OpArg_SequenceVal{SequenceVal: &pb.OpArgList{Items: []*pb.OpArg{{Kind: &pb.OpArg_NoneVal{NoneVal: true}}, opSlotArg(2)}}}},
			},
		}
		origMeta := []*pb.SlotMeta{
			{Shape: []int64{1, 1, 8}, Dtype: "float32"},
			{Shape: []int64{1, 32}, Dtype: "int64"},
			{Shape: []int64{1}, Dtype: "bool"},
		}
		if _, _, ok := widenIndexOp(boolIdxOp, boolIdxOp, dynSym, origMeta, &pb.SlotMeta{Shape: []int64{1, 1}}, 1); ok {
			t.Fatalf("expected aten.index.Tensor with bool index tensor to fail closed")
		}
		agDynOp := &pb.FunctionOp{Op: TPAllGatherOp, Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}
		if _, _, ok := widenTPAllGatherOp(agDynOp, agDynOp, dynSym, &pb.SlotMeta{Shape: []int64{1, 4, 8}}); ok {
			t.Fatalf("expected tp_all_gather along dynamic symM dim to fail closed")
		}
	})

	t.Run("csa2_decode_attention_invalid_fails_closed", func(t *testing.T) {
		// Malformed op with missing args fails closed.
		req := autoregressiveWhileLoopReq(1, 10, 32, false, false, false)
		wl := req.Ops[5].WhileLoop
		wl.Body.Ops = append(wl.Body.Ops, &pb.FunctionOp{
			Op:   csa2DecodeAttentionWorkerOp,
			Args: []*pb.OpArg{opSlotArg(6)},
		})
		wl.Body.SlotMeta = append(wl.Body.SlotMeta, &pb.SlotMeta{Shape: []int64{1, 1, 2, 8}, Dtype: "bfloat16"})
		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected malformed csa2_decode_attention to fail closed")
		}

		// Two csa2_decode_attention layers sharing the same kv_cache fail closed.
		shared := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 2, shareKVCache: true})
		if out, _ := rewriteDefineFunctionForDevice(shared, "cuda:0"); firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected shared csa2 kv_cache across layers to fail closed")
		}

		// Rank-1 cos/sin fails closed because multi-token verify requires cos_table_len >= S_q.
		rank1Cos := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, rank1CosSin: true})
		if out, _ := rewriteDefineFunctionForDevice(rank1Cos, "cuda:0"); firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected rank-1 cos/sin on csa2_decode_attention to fail closed")
		}

		// Untraced invariant cache_pos fails closed.
		badPos := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, untracedPos: true})
		if out, _ := rewriteDefineFunctionForDevice(badPos, "cuda:0"); firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected untraced cache_pos on csa2_decode_attention to fail closed")
		}

		// Static RoPE table of length 2 cannot stay strictly longer than verifyWidth >= 2.
		shortTbl := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, ropeTableLen: 2})
		if out, _ := rewriteDefineFunctionForDevice(shortTbl, "cuda:0"); firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected length-2 static RoPE table on csa2_decode_attention to fail closed")
		}

		// Static length-1 cos/sin not derived from pos1d fails closed during verify widening.
		staticLen1 := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, ropeTableLen: 1})
		if out, _ := rewriteDefineFunctionForDevice(staticLen1, "cuda:0"); firstSpeculativePlan(out.GetOps()) != nil {
			t.Fatalf("expected static length-1 cos/sin on csa2_decode_attention to fail closed")
		}
	})
}

// tpFP8MoEHCWhileLoopReq builds a TP=4 decode WhileLoop exercising HC ops,
// FP8 block linear, MoE router topk, FP4 indexed matvec/SwiGLU, BF16 matvec,
// tp_all_reduce_sum, and tp_all_gather over sharded lm_head logits.
func tpFP8MoEHCWhileLoopReq(withSampleGuard bool) *pb.DefineFunctionRequest {
	const (
		B       int64 = 1
		maxStep int64 = 10
		sMax    int64 = 32
		H       int64 = 64
		hc      int64 = 4
		mixHC   int64 = (2 + hc) * hc
		E       int64 = 8
		topK    int64 = 2
		dFF     int64 = 32
		vLocal  int64 = 16
		tpSize  int64 = 4
		vocab   int64 = vLocal * tpSize
	)
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}

	// Outer inputs (0..22):
	//   0: prompt_ids [1, 3] i64
	//   1: out_tokens [1, 10] i64
	//   2: emb_w [64, 64] bf16
	//   3: hc_fn [24, 256] bf16, 4: hc_scale [3] f32, 5: hc_base [24] f32, 6: norm_w [64] bf16
	//   7: fp8_w [64, 64] fp8, 8: fp8_sc [1, 1] f32
	//   9: k_cache [1, 2, 32, 32] bf16, 10: v_cache [1, 2, 32, 32] bf16
	//  11: gate_w [8, 64] bf16, 12: gate_bias [8] f32
	//  13: w13 [8, 64, 32] uint8, 14: sc13 [8, 64, 2] float8_e8m0fnu
	//  15: w2 [8, 64, 16] uint8, 16: sc2 [8, 64, 1] float8_e8m0fnu
	//  17: lm_w_shard [16, 64] bf16
	//  18: batch_w [2, 32, 32] bf16 (3D batched bf16_matvec weight)
	//  19: do_sample [] bool, 20: step0 [] i64, 21: tok0 [1] i64, 22: done0 [1] bool
	outerMeta := []*pb.SlotMeta{
		{Shape: []int64{B, 3}, Dtype: "int64"},
		{Shape: []int64{B, maxStep}, Dtype: "int64"},
		{Shape: []int64{vocab, H}, Dtype: "bfloat16"},
		{Shape: []int64{mixHC, hc * H}, Dtype: "bfloat16"},
		{Shape: []int64{3}, Dtype: "float32"},
		{Shape: []int64{mixHC}, Dtype: "float32"},
		{Shape: []int64{H}, Dtype: "bfloat16"},
		{Shape: []int64{H, H}, Dtype: "float8_e4m3fn"},
		{Shape: []int64{1, 1}, Dtype: "float32"},
		{Shape: []int64{B, 2, sMax, 32}, Dtype: "bfloat16"},
		{Shape: []int64{B, 2, sMax, 32}, Dtype: "bfloat16"},
		{Shape: []int64{E, H}, Dtype: "bfloat16"},
		{Shape: []int64{E}, Dtype: "float32"},
		{Shape: []int64{E, 2 * dFF, H / 2}, Dtype: "uint8"},
		{Shape: []int64{E, 2 * dFF, H / 32}, Dtype: "float8_e8m0fnu"},
		{Shape: []int64{E, H, dFF / 2}, Dtype: "uint8"},
		{Shape: []int64{E, H, dFF / 32}, Dtype: "float8_e8m0fnu"},
		{Shape: []int64{vLocal, H}, Dtype: "bfloat16"},
		{Shape: []int64{2, 32, 32}, Dtype: "bfloat16"},
		{Dtype: "bool"},
		{Dtype: "int64"},
		{Shape: []int64{B}, Dtype: "int64"},
		{Shape: []int64{B}, Dtype: "bool"},
	}

	carried := []uint32{20, 21, 22, 1}
	invariants := []uint32{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
	// Body input slots:
	//   carried: 0=step, 1=tok, 2=done, 3=out_tokens
	//   inv: 4=emb_w, 5=hc_fn, 6=hc_scale, 7=hc_base, 8=norm_w, 9=fp8_w, 10=fp8_sc,
	//        11=k_cache, 12=v_cache, 13=gate_w, 14=gate_bias, 15=w13, 16=sc13,
	//        17=w2, 18=sc2, 19=lm_w_shard, 20=batch_w, 21=do_sample
	bodyInMeta := make([]*pb.SlotMeta, 0, len(carried)+len(invariants))
	for _, s := range carried {
		bodyInMeta = append(bodyInMeta, proto.CloneOf(outerMeta[s]))
	}
	for _, s := range invariants {
		bodyInMeta = append(bodyInMeta, proto.CloneOf(outerMeta[s]))
	}

	condMeta := append(slices.Clone(bodyInMeta), &pb.SlotMeta{Dtype: "bool"})
	cond := &pb.FunctionSubgraph{
		NumInputs: uint32(len(bodyInMeta)),
		Ops: []*pb.FunctionOp{
			{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(maxStep)}},
		},
		OutputSlots: []uint32{uint32(len(bodyInMeta))},
		SlotMeta:    condMeta,
	}

	bodyOps := []*pb.FunctionOp{}
	bodyMeta := slices.Clone(bodyInMeta)
	add := func(op *pb.FunctionOp, metas ...*pb.SlotMeta) uint32 {
		start := uint32(len(bodyMeta))
		bodyOps = append(bodyOps, op)
		bodyMeta = append(bodyMeta, metas...)
		return start
	}

	inIds := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(1)}}, &pb.SlotMeta{Shape: []int64{B, 1}, Dtype: "int64"})
	posPlus := add(&pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(3)}}, &pb.SlotMeta{Dtype: "int64"})
	pos1d := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(posPlus), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1}, Dtype: "int64"})

	emb := add(&pb.FunctionOp{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(4), opSlotArg(inIds)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	embU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(emb), intOpArg(2)}}, &pb.SlotMeta{Shape: []int64{B, 1, 1, H}, Dtype: "bfloat16"})
	xHC := add(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{opSlotArg(embU), intSeqOpArg([]int64{B, 1, hc, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"})

	// HC mixes + pre RMSNorm.
	mix1 := add(&pb.FunctionOp{
		Op:            hcMixesWorkerOp,
		UnpackOutputs: 3,
		Args: []*pb.OpArg{
			opSlotArg(xHC), opSlotArg(5), opSlotArg(6), opSlotArg(7),
			intOpArg(4), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-20}}, {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
		},
	},
		&pb.SlotMeta{Shape: []int64{B, 1, hc}, Dtype: "float32"},
		&pb.SlotMeta{Shape: []int64{B, 1, hc}, Dtype: "float32"},
		&pb.SlotMeta{Shape: []int64{B, 1, hc, hc}, Dtype: "float32"},
	)
	pre1, post1, comb1 := mix1, mix1+1, mix1+2
	h1 := add(&pb.FunctionOp{
		Op:   hcPreRMSNormWorkerOp,
		Args: []*pb.OpArg{opSlotArg(xHC), opSlotArg(pre1), opSlotArg(8), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}},
	}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})

	// FP8 block linear QKV + KV cache update + causal SDPA + 3D batched bf16_matvec + FP8 O-proj + tp_all_reduce_sum.
	qkv := add(&pb.FunctionOp{
		Op:   fp8BlockLinearWorkerOp,
		Args: []*pb.OpArg{opSlotArg(h1), opSlotArg(9), opSlotArg(10), none, intOpArg(64), intOpArg(64)},
	}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	q4 := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(qkv), intSeqOpArg([]int64{B, 1, 2, 32})}}, &pb.SlotMeta{Shape: []int64{B, 1, 2, 32}, Dtype: "bfloat16"})
	qT := add(&pb.FunctionOp{Op: "aten.transpose.int", Args: []*pb.OpArg{opSlotArg(q4), intOpArg(1), intOpArg(2)}}, &pb.SlotMeta{Shape: []int64{B, 2, 1, 32}, Dtype: "bfloat16"})
	// 3D batched bf16_matvec over [2, M, 32] x [2, 32, 32] -> [2, M, 32].
	qSq := add(&pb.FunctionOp{Op: "aten.squeeze.dim", Args: []*pb.OpArg{opSlotArg(qT), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{2, 1, 32}, Dtype: "bfloat16"})
	qBatched := add(&pb.FunctionOp{Op: bf16MatvecWorkerOp, Args: []*pb.OpArg{opSlotArg(qSq), opSlotArg(20), none}}, &pb.SlotMeta{Shape: []int64{2, 1, 32}, Dtype: "bfloat16"})
	qT2 := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(qBatched), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{B, 2, 1, 32}, Dtype: "bfloat16"})

	_ = add(&pb.FunctionOp{Op: "aten.index_copy_.default", Args: []*pb.OpArg{opSlotArg(11), intOpArg(2), opSlotArg(pos1d), opSlotArg(qT2)}}, &pb.SlotMeta{Shape: []int64{B, 2, sMax, 32}, Dtype: "bfloat16"})
	_ = add(&pb.FunctionOp{Op: "aten.index_copy_.default", Args: []*pb.OpArg{opSlotArg(12), intOpArg(2), opSlotArg(pos1d), opSlotArg(qT2)}}, &pb.SlotMeta{Shape: []int64{B, 2, sMax, 32}, Dtype: "bfloat16"})

	kPos := add(&pb.FunctionOp{Op: "aten.arange.default", Args: []*pb.OpArg{intOpArg(sMax)}}, &pb.SlotMeta{Shape: []int64{sMax}, Dtype: "int64"})
	qPos := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(pos1d), intOpArg(1)}}, &pb.SlotMeta{Shape: []int64{1, 1}, Dtype: "int64"})
	kPosU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(kPos), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1, sMax}, Dtype: "int64"})
	mask2d := add(&pb.FunctionOp{Op: "aten.le.Tensor", Args: []*pb.OpArg{opSlotArg(kPosU), opSlotArg(qPos)}}, &pb.SlotMeta{Shape: []int64{1, sMax}, Dtype: "bool"})
	attn := add(&pb.FunctionOp{
		Op:     "aten.scaled_dot_product_attention.default",
		Args:   []*pb.OpArg{opSlotArg(qT2), opSlotArg(11), opSlotArg(12)},
		Kwargs: []*pb.NamedOpArg{{Name: "attn_mask", Value: opSlotArg(mask2d)}},
	}, &pb.SlotMeta{Shape: []int64{B, 2, 1, 32}, Dtype: "bfloat16"})
	attnT := add(&pb.FunctionOp{Op: "aten.transpose.int", Args: []*pb.OpArg{opSlotArg(attn), intOpArg(1), intOpArg(2)}}, &pb.SlotMeta{Shape: []int64{B, 1, 2, 32}, Dtype: "bfloat16"})
	attnFlat := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(attnT), intSeqOpArg([]int64{B, 1, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	attnProj := add(&pb.FunctionOp{
		Op:   fp8BlockLinearWorkerOp,
		Args: []*pb.OpArg{opSlotArg(attnFlat), opSlotArg(9), opSlotArg(10), none, intOpArg(64), intOpArg(64)},
	}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	attnReduced := add(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(attnProj)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})

	// Fused HC post + pre RMSNorm before MoE FFN.
	hcPostPre := add(&pb.FunctionOp{
		Op:            hcPostPreRMSNormWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(attnReduced), opSlotArg(xHC), opSlotArg(post1), opSlotArg(comb1),
			opSlotArg(pre1), opSlotArg(8), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
		},
	},
		&pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"},
		&pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"},
	)
	xHC2, h2 := hcPostPre, hcPostPre+1

	// MoE router topk + FP4 indexed matvec SwiGLU + FP4 indexed matvec + tp_all_reduce_sum.
	h2Flat := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(h2), intSeqOpArg([]int64{B, H})}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
	routerOut := add(&pb.FunctionOp{
		Op:            moeRouterTopKWorkerOp,
		UnpackOutputs: 2,
		Args: []*pb.OpArg{
			opSlotArg(h2Flat), opSlotArg(13), opSlotArg(14), intOpArg(topK),
			{Kind: &pb.OpArg_StringVal{StringVal: "sqrtsoftplus"}},
			{Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
			boolOpArg(true),
			{Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
		},
	},
		&pb.SlotMeta{Shape: []int64{B, topK}, Dtype: "int64"},
		&pb.SlotMeta{Shape: []int64{B, topK}, Dtype: "float32"},
	)
	topIdx, topW := routerOut, routerOut+1
	actFP4 := add(&pb.FunctionOp{
		Op: fp4IndexedMatvecSwiGLUWorkerOp,
		Args: []*pb.OpArg{
			opSlotArg(h2Flat), opSlotArg(15), opSlotArg(16), opSlotArg(topIdx),
			{Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}},
		},
	}, &pb.SlotMeta{Shape: []int64{B, topK, dFF}, Dtype: "bfloat16"})
	downFP4 := add(&pb.FunctionOp{
		Op:   fp4IndexedMatvecWorkerOp,
		Args: []*pb.OpArg{opSlotArg(actFP4), opSlotArg(17), opSlotArg(18), opSlotArg(topIdx)},
	}, &pb.SlotMeta{Shape: []int64{B, topK, H}, Dtype: "bfloat16"})
	topWU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(topW), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B, topK, 1}, Dtype: "float32"})
	topWBF16 := add(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(topWU)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}}}}, &pb.SlotMeta{Shape: []int64{B, topK, 1}, Dtype: "bfloat16"})
	weighted := add(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{opSlotArg(downFP4), opSlotArg(topWBF16)}}, &pb.SlotMeta{Shape: []int64{B, topK, H}, Dtype: "bfloat16"})
	moeSum := add(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{opSlotArg(weighted), intSeqOpArg([]int64{1}), boolOpArg(false)}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
	moeReduced := add(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(moeSum)}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
	moe3d := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(moeReduced), intSeqOpArg([]int64{B, 1, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})

	// HC post residual + reduce across streams + 2D bf16_matvec sharded lm_head + tp_all_gather.
	xHCOut := add(&pb.FunctionOp{
		Op:   hcPostResidualWorkerOp,
		Args: []*pb.OpArg{opSlotArg(moe3d), opSlotArg(xHC2), opSlotArg(post1), opSlotArg(comb1)},
	}, &pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"})
	hFinal := add(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{opSlotArg(xHCOut), intSeqOpArg([]int64{2}), boolOpArg(false)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	localLogits3d := add(&pb.FunctionOp{
		Op:   bf16MatvecWorkerOp,
		Args: []*pb.OpArg{opSlotArg(hFinal), opSlotArg(19), none},
	}, &pb.SlotMeta{Shape: []int64{B, 1, vLocal}, Dtype: "bfloat16"})
	fullLogits3d := add(&pb.FunctionOp{
		Op:   TPAllGatherOp,
		Args: []*pb.OpArg{opSlotArg(localLogits3d), intOpArg(-1)},
	}, &pb.SlotMeta{Shape: []int64{B, 1, vocab}, Dtype: "bfloat16"})
	logits2d := add(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{opSlotArg(fullLogits3d), intOpArg(1), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B, vocab}, Dtype: "bfloat16"})
	greedy := add(&pb.FunctionOp{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(logits2d), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B}, Dtype: "int64"})

	nextTok := greedy
	if withSampleGuard {
		noise := add(&pb.FunctionOp{Op: "aten.rand_like.default", Args: []*pb.OpArg{opSlotArg(logits2d)}}, &pb.SlotMeta{Shape: []int64{B, vocab}, Dtype: "bfloat16"})
		noisy := add(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(logits2d), opSlotArg(noise)}}, &pb.SlotMeta{Shape: []int64{B, vocab}, Dtype: "bfloat16"})
		sampled := add(&pb.FunctionOp{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(noisy), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B}, Dtype: "int64"})
		nextTok = add(&pb.FunctionOp{Op: "aten.where.self", Args: []*pb.OpArg{opSlotArg(21), opSlotArg(sampled), opSlotArg(greedy)}}, &pb.SlotMeta{Shape: []int64{B}, Dtype: "int64"})
	}

	stepUnsq := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(0), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1}, Dtype: "int64"})
	tokCol := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(nextTok), intOpArg(1)}}, &pb.SlotMeta{Shape: []int64{B, 1}, Dtype: "int64"})
	outUpdated := add(&pb.FunctionOp{Op: "aten.index_copy_.default", Args: []*pb.OpArg{opSlotArg(3), intOpArg(1), opSlotArg(stepUnsq), opSlotArg(tokCol)}}, &pb.SlotMeta{Shape: []int64{B, maxStep}, Dtype: "int64"})
	nextStep := add(&pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}, &pb.SlotMeta{Dtype: "int64"})

	wl := &pb.WhileLoopOp{
		Cond: cond,
		Body: &pb.FunctionSubgraph{
			NumInputs:   uint32(len(bodyInMeta)),
			Ops:         bodyOps,
			OutputSlots: []uint32{nextStep, nextTok, 2, outUpdated},
			SlotMeta:    bodyMeta,
		},
		CarriedSlots:   carried,
		InvariantSlots: invariants,
	}

	outerOps := []*pb.FunctionOp{
		{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(2), opSlotArg(0)}},
		{WhileLoop: wl, UnpackOutputs: uint32(len(carried))},
	}
	outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{B, 3, H}, Dtype: "bfloat16"})
	for _, s := range carried {
		outerMeta = append(outerMeta, proto.CloneOf(outerMeta[s]))
	}
	return &pb.DefineFunctionRequest{
		SessionId:   "sess-tp-fp8-moe-hc",
		Name:        "tp_fp8_moe_hc_decode",
		NumInputs:   23,
		Ops:         outerOps,
		OutputSlots: []uint32{uint32(len(outerMeta) - 1)},
		SlotMeta:    outerMeta,
	}
}

func TestSpeculativeWhileLoop_TPFP8MoEHC(t *testing.T) {
	verifyOpShapes := func(t *testing.T, vb *pb.FunctionSubgraph, wantShapes map[string][][]int64) {
		t.Helper()
		gotShapes := make(map[string][][]int64)
		cur := vb.GetNumInputs()
		for _, op := range vb.GetOps() {
			cnt := max(op.GetUnpackOutputs(), 1)
			for k := range cnt {
				gotShapes[op.GetOp()] = append(gotShapes[op.GetOp()], vb.GetSlotMeta()[cur+k].GetShape())
			}
			cur += cnt
		}
		for opName, wantList := range wantShapes {
			gotList := gotShapes[opName]
			if len(gotList) != len(wantList) {
				t.Fatalf("op %s output count = %d (%v), want %d (%v)", opName, len(gotList), gotList, len(wantList), wantList)
			}
			for i, want := range wantList {
				if !slices.Equal(gotList[i], want) {
					t.Fatalf("op %s output[%d] shape = %v, want %v", opName, i, gotList[i], want)
				}
			}
		}
	}

	t.Run("cuda_distributed_tp_argmax", func(t *testing.T) {
		req := tpFP8MoEHCWhileLoopReq(false)
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan for TP=4 FP8/MoE/HC graph with distributed argmax, summary=%v", summary)
		}
		if plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("max_draft_depth = %d, want 3", plan.GetMaxDraftDepth())
		}
		vb := plan.GetVerifyBody()
		outMeta := vb.GetSlotMeta()[vb.GetOutputSlots()[0]]
		if !slices.Equal(outMeta.GetShape(), []int64{1, 4}) || outMeta.GetDtype() != "int64" {
			t.Fatalf("verify output 0 meta = %v, want [1 4] int64", outMeta)
		}
		verifyOpShapes(t, vb, map[string][][]int64{
			hcMixesWorkerOp:                     {{1, 4, 4}, {1, 4, 4}, {1, 4, 4, 4}},
			hcPreRMSNormWorkerOp:                {{1, 4, 64}},
			fp8BlockLinearWorkerOp:              {{1, 4, 64}, {1, 4, 64}},
			bf16MatvecWorkerOp:                  {{2, 4, 32}, {1, 4, 16}},
			tpAllReduceHCPostPreRMSNormWorkerOp: {{1, 4, 4, 64}, {1, 4, 64}},
			TPAllReduceSumOp:                    {{4, 64}},
			moeRouterTopKWorkerOp:               {{4, 2}, {4, 2}},
			fp4IndexedMatvecSwiGLUWorkerOp:      {{4, 2, 32}},
			fp4IndexedMatvecWeightedSumWorkerOp: {{4, 64}},
			hcPostResidualWorkerOp:              {{1, 4, 4, 64}},
			// Distributed TP argmax gathers [1, 4, 4] max values and indices across 4 ranks instead of [1, 4, 64].
			"aten.max.dim":        {{1, 4, 1}, {1, 4, 1}},
			TPAllGatherOp:         {{1, 4, 4}, {1, 4, 4}},
			"aten.argmax.default": {{1, 4, 1}},
			"aten.gather.default": {{1, 4, 1}},
		})
		var sawRankMul bool
		for _, op := range vb.GetOps() {
			if op.GetOp() == "aten.mul.Scalar" {
				if v, ok := argInt(op.GetArgs()[1]); ok && v == 16 {
					sawRankMul = true
				}
			}
		}
		if !sawRankMul {
			t.Fatalf("expected distributed TP argmax to scale winning rank by shardSize=16")
		}
	})

	t.Run("cuda_sample_guard_full_all_gather", func(t *testing.T) {
		req := tpFP8MoEHCWhileLoopReq(true)
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan for TP=4 FP8/MoE/HC graph with sample guard, summary=%v", summary)
		}
		if plan.GetSampleGuard() == nil {
			t.Fatalf("expected sample_guard subgraph")
		}
		vb := plan.GetVerifyBody()
		outMeta := vb.GetSlotMeta()[vb.GetOutputSlots()[0]]
		if !slices.Equal(outMeta.GetShape(), []int64{1, 4}) || outMeta.GetDtype() != "int64" {
			t.Fatalf("verify output 0 meta = %v, want [1 4] int64", outMeta)
		}
		verifyOpShapes(t, vb, map[string][][]int64{
			tpAllReduceHCPostPreRMSNormWorkerOp: {{1, 4, 4, 64}, {1, 4, 64}},
			TPAllReduceSumOp:                    {{4, 64}},
			TPAllGatherOp:                       {{1, 4, 64}},
			"aten.argmax.default":               {{1, 4}},
		})
	})
}

type deepSeekV41CSA2TestOpts struct {
	numLayers           int
	sMax                int64
	ropeTableLen        int64
	preSliced           bool
	pos2D               bool
	shareKVCache        bool
	rank1CosSin         bool
	untracedPos         bool
	fusedOps            bool
	noWeightedRes       bool
	condLtTensor        bool
	groupedWoA          bool
	moe2DWeightedSum    bool
	functionalOutTokens bool
}

// deepSeekV41CSA2TP4WhileLoopReq builds a DeepSeek-V4.1-Flash-style TP=4 decode
// WhileLoop containing csa2_decode_attention, fp8_block_linear,
// fp4_indexed_matvec_swiglu, hc_post_pre_rmsnorm, moe_router_topk,
// tp_all_reduce_sum, and sharded lm_head tp_all_gather.
func deepSeekV41CSA2TP4WhileLoopReq(opts deepSeekV41CSA2TestOpts) *pb.DefineFunctionRequest {
	const (
		B        int64 = 1
		maxStep  int64 = 10
		H        int64 = 64
		nHeads   int64 = 2
		headDim  int64 = 32
		halfRope int64 = 8
		winSize  int64 = 16
		hc       int64 = 4
		mixHC    int64 = (2 + hc) * hc
		E        int64 = 8
		topK     int64 = 2
		dFF      int64 = 32
		vLocal   int64 = 16
		tpSize   int64 = 4
		vocab    int64 = vLocal * tpSize
	)
	numLayers := opts.numLayers
	if numLayers <= 0 {
		numLayers = 1
	}
	sMax := opts.sMax
	if sMax <= 0 {
		sMax = 32
	}
	ropeLen := opts.ropeTableLen
	if ropeLen <= 0 {
		ropeLen = sMax
	}
	none := &pb.OpArg{Kind: &pb.OpArg_NoneVal{NoneVal: true}}

	// Outer inputs:
	//   0: prompt [B, 3]
	//   1: out_tokens [B, maxStep]
	//   2: emb_w [vocab, H]
	//   3..5: hc_fn, hc_scale, hc_base
	//   6: norm_w [H]
	//   7..8: fp8_w [H, H], fp8_sc [1, 1]
	//   9..10: fp8_k_w [headDim, H], fp8_k_sc [1, 1]
	//   11: kv_norm_w [headDim]
	//   12: attn_sink [nHeads]
	//   13..14: cos, sin
	//   15..16: gate_w [E, H], gate_bias [E]
	//   17..20: w13, sc13, w2, sc2
	//   21: lm_w_shard [vLocal, H]
	//   22: bad_pos [1] (used only when opts.untracedPos)
	//   23..25: step0, tok0, done0
	//   26..26+numLayers-1: per-layer kv_cache [B, sMax, headDim]
	cosShape := []int64{ropeLen, halfRope}
	if opts.rank1CosSin {
		cosShape = []int64{halfRope}
	}
	outerMeta := []*pb.SlotMeta{
		{Shape: []int64{B, 3}, Dtype: "int64"},
		{Shape: []int64{B, maxStep}, Dtype: "int64"},
		{Shape: []int64{vocab, H}, Dtype: "bfloat16"},
		{Shape: []int64{mixHC, hc * H}, Dtype: "float32"},
		{Shape: []int64{3}, Dtype: "float32"},
		{Shape: []int64{mixHC}, Dtype: "float32"},
		{Shape: []int64{H}, Dtype: "bfloat16"},
		{Shape: []int64{H, H}, Dtype: "float8_e4m3fn"},
		{Shape: []int64{1, 1}, Dtype: "float32"},
		{Shape: []int64{headDim, H}, Dtype: "float8_e4m3fn"},
		{Shape: []int64{1, 1}, Dtype: "float32"},
		{Shape: []int64{headDim}, Dtype: "bfloat16"},
		{Shape: []int64{nHeads}, Dtype: "float32"},
		{Shape: cosShape, Dtype: "float32"},
		{Shape: slices.Clone(cosShape), Dtype: "float32"},
		{Shape: []int64{E, H}, Dtype: "bfloat16"},
		{Shape: []int64{E}, Dtype: "float32"},
		{Shape: []int64{E, 2 * dFF, H / 2}, Dtype: "uint8"},
		{Shape: []int64{E, 2 * dFF, H / 32}, Dtype: "float8_e8m0fnu"},
		{Shape: []int64{E, H, dFF / 2}, Dtype: "uint8"},
		{Shape: []int64{E, H, dFF / 32}, Dtype: "float8_e8m0fnu"},
		{Shape: []int64{vLocal, H}, Dtype: "bfloat16"},
		{Shape: []int64{1}, Dtype: "int64"},
		{Dtype: "int64"},
		{Shape: []int64{B}, Dtype: "int64"},
		{Shape: []int64{B}, Dtype: "bool"},
	}
	kvOuterSlots := make([]uint32, numLayers)
	for i := range numLayers {
		kvOuterSlots[i] = uint32(len(outerMeta))
		outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{B, sMax, headDim}, Dtype: "bfloat16"})
	}
	var sharedDownOuterSlot uint32
	if opts.fusedOps {
		sharedDownOuterSlot = uint32(len(outerMeta))
		outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{H, dFF}, Dtype: "float8_e4m3fn"})
	}
	var woAOuterSlot uint32
	if opts.groupedWoA {
		woAOuterSlot = uint32(len(outerMeta))
		outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{nHeads, headDim, headDim}, Dtype: "bfloat16"})
	}
	numOuterInputs := uint32(len(outerMeta))

	outTokensOuterSlot := uint32(1)
	var outerOps []*pb.FunctionOp
	outerOps = append(outerOps, &pb.FunctionOp{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(2), opSlotArg(0)}})
	outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{B, 3, H}, Dtype: "bfloat16"})
	if opts.functionalOutTokens {
		outTokensOuterSlot = uint32(len(outerMeta))
		outerOps = append(outerOps, &pb.FunctionOp{
			Op:   "aten.full.default",
			Args: []*pb.OpArg{intSeqOpArg([]int64{B, maxStep}), intOpArg(0)},
		})
		outerMeta = append(outerMeta, &pb.SlotMeta{Shape: []int64{B, maxStep}, Dtype: "int64"})
	}

	carried := []uint32{23, 24, 25, outTokensOuterSlot}
	invariants := make([]uint32, 0, 23+numLayers)
	for s := uint32(2); s <= 22; s++ {
		invariants = append(invariants, s)
	}
	kvBodyBase := uint32(len(carried) + len(invariants))
	invariants = append(invariants, kvOuterSlots...)
	var sharedDownBodySlot uint32
	if opts.fusedOps {
		sharedDownBodySlot = uint32(len(carried) + len(invariants))
		invariants = append(invariants, sharedDownOuterSlot)
	}
	var woABodySlot uint32
	if opts.groupedWoA {
		woABodySlot = uint32(len(carried) + len(invariants))
		invariants = append(invariants, woAOuterSlot)
	}

	// Body input slots:
	//   carried: 0=step, 1=tok, 2=done, 3=out_tokens
	//   inv: 4=emb_w, 5=hc_fn, 6=hc_scale, 7=hc_base, 8=norm_w, 9=fp8_w, 10=fp8_sc,
	//        11=fp8_k_w, 12=fp8_k_sc, 13=kv_norm_w, 14=attn_sink, 15=cos, 16=sin,
	//        17=gate_w, 18=gate_bias, 19=w13, 20=sc13, 21=w2, 22=sc2, 23=lm_w_shard,
	//        24=bad_pos, kvBodyBase+l=kv_cache[l]
	bodyInMeta := make([]*pb.SlotMeta, 0, len(carried)+len(invariants))
	for _, s := range carried {
		bodyInMeta = append(bodyInMeta, proto.CloneOf(outerMeta[s]))
	}
	for _, s := range invariants {
		bodyInMeta = append(bodyInMeta, proto.CloneOf(outerMeta[s]))
	}

	cond := &pb.FunctionSubgraph{
		NumInputs: uint32(len(bodyInMeta)),
		Ops: []*pb.FunctionOp{
			{Op: "aten.lt.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(maxStep)}},
		},
		OutputSlots: []uint32{uint32(len(bodyInMeta))},
		SlotMeta:    append(slices.Clone(bodyInMeta), &pb.SlotMeta{Dtype: "bool"}),
	}
	if opts.condLtTensor {
		limSlot := uint32(len(bodyInMeta))
		cond = &pb.FunctionSubgraph{
			NumInputs: uint32(len(bodyInMeta)),
			Ops: []*pb.FunctionOp{
				{
					Op:   "aten.scalar_tensor.default",
					Args: []*pb.OpArg{intOpArg(maxStep)},
					Kwargs: []*pb.NamedOpArg{
						{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "int64"}}},
					},
				},
				{Op: "aten.lt.Tensor", Args: []*pb.OpArg{opSlotArg(0), opSlotArg(limSlot)}},
			},
			OutputSlots: []uint32{limSlot + 1},
			SlotMeta:    append(slices.Clone(bodyInMeta), &pb.SlotMeta{Dtype: "int64"}, &pb.SlotMeta{Dtype: "bool"}),
		}
	}

	bodyOps := []*pb.FunctionOp{}
	bodyMeta := slices.Clone(bodyInMeta)
	add := func(op *pb.FunctionOp, metas ...*pb.SlotMeta) uint32 {
		start := uint32(len(bodyMeta))
		bodyOps = append(bodyOps, op)
		bodyMeta = append(bodyMeta, metas...)
		return start
	}

	inIds := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(1), intOpArg(1)}}, &pb.SlotMeta{Shape: []int64{B, 1}, Dtype: "int64"})
	posPlus := add(&pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(3)}}, &pb.SlotMeta{Dtype: "int64"})
	pos1d := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(posPlus), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1}, Dtype: "int64"})

	cachePos := pos1d
	if opts.pos2D {
		cachePos = add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(pos1d), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1, 1}, Dtype: "int64"})
	}
	if opts.untracedPos {
		cachePos = 24
	}

	cosSlot, sinSlot := uint32(15), uint32(16)
	if opts.preSliced {
		cosIdx := add(&pb.FunctionOp{Op: "aten.index_select.default", Args: []*pb.OpArg{opSlotArg(15), intOpArg(0), opSlotArg(pos1d)}}, &pb.SlotMeta{Shape: []int64{1, halfRope}, Dtype: "float32"})
		sinIdx := add(&pb.FunctionOp{Op: "aten.index_select.default", Args: []*pb.OpArg{opSlotArg(16), intOpArg(0), opSlotArg(pos1d)}}, &pb.SlotMeta{Shape: []int64{1, halfRope}, Dtype: "float32"})
		cosSlot = add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(cosIdx), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1, 1, halfRope}, Dtype: "float32"})
		sinSlot = add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(sinIdx), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1, 1, halfRope}, Dtype: "float32"})
	}

	emb := add(&pb.FunctionOp{Op: "aten.embedding.default", Args: []*pb.OpArg{opSlotArg(4), opSlotArg(inIds)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	embU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(emb), intOpArg(2)}}, &pb.SlotMeta{Shape: []int64{B, 1, 1, H}, Dtype: "bfloat16"})
	xHC := add(&pb.FunctionOp{Op: "aten.expand.default", Args: []*pb.OpArg{opSlotArg(embU), intSeqOpArg([]int64{B, 1, hc, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"})
	initPreMix := uint32(0)
	if opts.groupedWoA {
		idsU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(inIds), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B, 1, 1}, Dtype: "int64"})
		idsF := add(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(idsU)}}, &pb.SlotMeta{Shape: []int64{B, 1, 1}, Dtype: "float32"})
		idsZ := add(&pb.FunctionOp{Op: "aten.mul.Scalar", Args: []*pb.OpArg{opSlotArg(idsF), {Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}}}}, &pb.SlotMeta{Shape: []int64{B, 1, 1}, Dtype: "float32"})
		ar := add(&pb.FunctionOp{Op: "aten.arange.default", Args: []*pb.OpArg{intOpArg(hc)}}, &pb.SlotMeta{Shape: []int64{hc}, Dtype: "int64"})
		eq0 := add(&pb.FunctionOp{Op: "aten.eq.Scalar", Args: []*pb.OpArg{opSlotArg(ar), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{hc}, Dtype: "bool"})
		eq0F := add(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(eq0)}}, &pb.SlotMeta{Shape: []int64{hc}, Dtype: "float32"})
		initPreMix = add(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{opSlotArg(idsZ), opSlotArg(eq0F)}}, &pb.SlotMeta{Shape: []int64{B, 1, hc}, Dtype: "float32"})
	}

	for layer := range numLayers {
		mix := add(&pb.FunctionOp{
			Op:            hcMixesWorkerOp,
			UnpackOutputs: 3,
			Args: []*pb.OpArg{
				opSlotArg(xHC), opSlotArg(5), opSlotArg(6), opSlotArg(7),
				intOpArg(4), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-20}}, {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
			},
		},
			&pb.SlotMeta{Shape: []int64{B, 1, hc}, Dtype: "float32"},
			&pb.SlotMeta{Shape: []int64{B, 1, hc}, Dtype: "float32"},
			&pb.SlotMeta{Shape: []int64{B, 1, hc, hc}, Dtype: "float32"},
		)
		pre, post, comb := mix, mix+1, mix+2
		preForAttn := pre
		if opts.groupedWoA && layer == 0 {
			preForAttn = initPreMix
		}
		hAttn := add(&pb.FunctionOp{
			Op:   hcPreRMSNormWorkerOp,
			Args: []*pb.OpArg{opSlotArg(xHC), opSlotArg(preForAttn), opSlotArg(8), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}}},
		}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})

		qProj := add(&pb.FunctionOp{
			Op:   fp8BlockLinearWorkerOp,
			Args: []*pb.OpArg{opSlotArg(hAttn), opSlotArg(9), opSlotArg(10), none, intOpArg(64), intOpArg(64)},
		}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
		q4 := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(qProj), intSeqOpArg([]int64{B, 1, nHeads, headDim})}}, &pb.SlotMeta{Shape: []int64{B, 1, nHeads, headDim}, Dtype: "bfloat16"})
		kProj := add(&pb.FunctionOp{
			Op:   fp8BlockLinearWorkerOp,
			Args: []*pb.OpArg{opSlotArg(hAttn), opSlotArg(11), opSlotArg(12), none, intOpArg(32), intOpArg(64)},
		}, &pb.SlotMeta{Shape: []int64{B, 1, headDim}, Dtype: "bfloat16"})

		kvSlot := kvBodyBase + uint32(layer)
		if opts.shareKVCache {
			kvSlot = kvBodyBase
		}
		attnOut := add(&pb.FunctionOp{
			Op: csa2DecodeAttentionWorkerOp,
			Args: []*pb.OpArg{
				opSlotArg(q4), opSlotArg(kProj), opSlotArg(13), opSlotArg(cosSlot), opSlotArg(sinSlot),
				opSlotArg(kvSlot), opSlotArg(cachePos), opSlotArg(14),
				{Kind: &pb.OpArg_FloatVal{FloatVal: 0.17677669529663687}},
				intOpArg(winSize),
				{Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
			},
		}, &pb.SlotMeta{Shape: []int64{B, 1, nHeads, headDim}, Dtype: "bfloat16"})
		var attnFlat uint32
		if opts.groupedWoA {
			oPerm := add(&pb.FunctionOp{Op: "aten.permute.default", Args: []*pb.OpArg{opSlotArg(attnOut), intSeqOpArg([]int64{2, 0, 1, 3})}}, &pb.SlotMeta{Shape: []int64{nHeads, B, 1, headDim}, Dtype: "bfloat16"})
			oCont := add(&pb.FunctionOp{Op: "aten.clone.default", Args: []*pb.OpArg{opSlotArg(oPerm)}}, &pb.SlotMeta{Shape: []int64{nHeads, B, 1, headDim}, Dtype: "bfloat16"})
			oFlat := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(oCont), intSeqOpArg([]int64{nHeads, B, headDim})}}, &pb.SlotMeta{Shape: []int64{nHeads, B, headDim}, Dtype: "bfloat16"})
			woOut := add(&pb.FunctionOp{Op: bf16MatvecWorkerOp, Args: []*pb.OpArg{opSlotArg(oFlat), opSlotArg(woABodySlot), none}}, &pb.SlotMeta{Shape: []int64{nHeads, B, headDim}, Dtype: "bfloat16"})
			woUnflat := add(&pb.FunctionOp{Op: "aten._unsafe_view.default", Args: []*pb.OpArg{opSlotArg(woOut), intSeqOpArg([]int64{nHeads, B, 1, headDim})}}, &pb.SlotMeta{Shape: []int64{nHeads, B, 1, headDim}, Dtype: "bfloat16"})
			woPerm := add(&pb.FunctionOp{Op: "aten.permute.default", Args: []*pb.OpArg{opSlotArg(woUnflat), intSeqOpArg([]int64{1, 2, 0, 3})}}, &pb.SlotMeta{Shape: []int64{B, 1, nHeads, headDim}, Dtype: "bfloat16"})
			woCont := add(&pb.FunctionOp{Op: "aten.clone.default", Args: []*pb.OpArg{opSlotArg(woPerm)}}, &pb.SlotMeta{Shape: []int64{B, 1, nHeads, headDim}, Dtype: "bfloat16"})
			attnFlat = add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(woCont), intSeqOpArg([]int64{B, 1, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
		} else {
			attnFlat = add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(attnOut), intSeqOpArg([]int64{B, 1, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
		}
		oProj := add(&pb.FunctionOp{
			Op:   fp8BlockLinearWorkerOp,
			Args: []*pb.OpArg{opSlotArg(attnFlat), opSlotArg(9), opSlotArg(10), none, intOpArg(64), intOpArg(64)},
		}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})

		var xHC2, hMoE uint32
		if opts.fusedOps {
			hcPostPre := add(&pb.FunctionOp{
				Op:            tpAllReduceHCPostPreRMSNormWorkerOp,
				UnpackOutputs: 2,
				Args: []*pb.OpArg{
					opSlotArg(oProj), opSlotArg(xHC), opSlotArg(post), opSlotArg(comb),
					opSlotArg(pre), opSlotArg(8), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
				},
			},
				&pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"},
				&pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"},
			)
			xHC2, hMoE = hcPostPre, hcPostPre+1
		} else {
			attnReduced := add(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(oProj)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
			hcPostPre := add(&pb.FunctionOp{
				Op:            hcPostPreRMSNormWorkerOp,
				UnpackOutputs: 2,
				Args: []*pb.OpArg{
					opSlotArg(attnReduced), opSlotArg(xHC), opSlotArg(post), opSlotArg(comb),
					opSlotArg(pre), opSlotArg(8), {Kind: &pb.OpArg_FloatVal{FloatVal: 1e-6}},
				},
			},
				&pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"},
				&pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"},
			)
			xHC2, hMoE = hcPostPre, hcPostPre+1
		}

		hMoEFlat := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(hMoE), intSeqOpArg([]int64{B, H})}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
		routerOut := add(&pb.FunctionOp{
			Op:            moeRouterTopKWorkerOp,
			UnpackOutputs: 2,
			Args: []*pb.OpArg{
				opSlotArg(hMoEFlat), opSlotArg(17), opSlotArg(18), intOpArg(topK),
				{Kind: &pb.OpArg_StringVal{StringVal: "sqrtsoftplus"}},
				{Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
				boolOpArg(true),
				{Kind: &pb.OpArg_FloatVal{FloatVal: 1.0}},
			},
		},
			&pb.SlotMeta{Shape: []int64{B, topK}, Dtype: "int64"},
			&pb.SlotMeta{Shape: []int64{B, topK}, Dtype: "float32"},
		)
		topIdx, topW := routerOut, routerOut+1
		actFP4 := add(&pb.FunctionOp{
			Op: fp4IndexedMatvecSwiGLUWorkerOp,
			Args: []*pb.OpArg{
				opSlotArg(hMoEFlat), opSlotArg(19), opSlotArg(20), opSlotArg(topIdx),
				{Kind: &pb.OpArg_FloatVal{FloatVal: 0.0}},
			},
		}, &pb.SlotMeta{Shape: []int64{B, topK, dFF}, Dtype: "bfloat16"})
		var moeSum uint32
		if opts.fusedOps {
			sharedGateUp := add(&pb.FunctionOp{
				Op: fp8BlockLinearSwiGLUWorkerOp,
				Args: []*pb.OpArg{
					opSlotArg(hMoEFlat), opSlotArg(9), opSlotArg(10), none,
					intOpArg(64), intOpArg(64), {Kind: &pb.OpArg_FloatVal{FloatVal: 7.0}},
				},
			}, &pb.SlotMeta{Shape: []int64{B, dFF}, Dtype: "bfloat16"})
			sharedOut := add(&pb.FunctionOp{
				Op: fp8BlockLinearWorkerOp,
				Args: []*pb.OpArg{
					opSlotArg(sharedGateUp), opSlotArg(sharedDownBodySlot), opSlotArg(10), none,
					intOpArg(64), intOpArg(32),
				},
			}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
			wsArgs := []*pb.OpArg{
				opSlotArg(actFP4), opSlotArg(21), opSlotArg(22), opSlotArg(topIdx), opSlotArg(topW),
			}
			if !opts.noWeightedRes {
				wsArgs = append(wsArgs, opSlotArg(sharedOut))
			}
			moeSum = add(&pb.FunctionOp{
				Op:   fp4IndexedMatvecWeightedSumWorkerOp,
				Args: wsArgs,
			}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
		} else if opts.moe2DWeightedSum {
			act2D := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(actFP4), intSeqOpArg([]int64{B * topK, dFF})}}, &pb.SlotMeta{Shape: []int64{B * topK, dFF}, Dtype: "bfloat16"})
			moeSum = add(&pb.FunctionOp{
				Op: fp4IndexedMatvecWeightedSumWorkerOp,
				Args: []*pb.OpArg{
					opSlotArg(act2D), opSlotArg(21), opSlotArg(22), opSlotArg(topIdx), opSlotArg(topW), none,
				},
			}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
		} else {
			downFP4 := add(&pb.FunctionOp{
				Op:   fp4IndexedMatvecWorkerOp,
				Args: []*pb.OpArg{opSlotArg(actFP4), opSlotArg(21), opSlotArg(22), opSlotArg(topIdx)},
			}, &pb.SlotMeta{Shape: []int64{B, topK, H}, Dtype: "bfloat16"})
			topWU := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(topW), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B, topK, 1}, Dtype: "float32"})
			topWBF16 := add(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{opSlotArg(topWU)}, Kwargs: []*pb.NamedOpArg{{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: "bfloat16"}}}}}, &pb.SlotMeta{Shape: []int64{B, topK, 1}, Dtype: "bfloat16"})
			weighted := add(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{opSlotArg(downFP4), opSlotArg(topWBF16)}}, &pb.SlotMeta{Shape: []int64{B, topK, H}, Dtype: "bfloat16"})
			moeSum = add(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{opSlotArg(weighted), intSeqOpArg([]int64{1}), boolOpArg(false)}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
		}
		moeReduced := add(&pb.FunctionOp{Op: TPAllReduceSumOp, Args: []*pb.OpArg{opSlotArg(moeSum)}}, &pb.SlotMeta{Shape: []int64{B, H}, Dtype: "bfloat16"})
		moe3d := add(&pb.FunctionOp{Op: "aten.view.default", Args: []*pb.OpArg{opSlotArg(moeReduced), intSeqOpArg([]int64{B, 1, H})}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
		xHC = add(&pb.FunctionOp{
			Op:   hcPostResidualWorkerOp,
			Args: []*pb.OpArg{opSlotArg(moe3d), opSlotArg(xHC2), opSlotArg(post), opSlotArg(comb)},
		}, &pb.SlotMeta{Shape: []int64{B, 1, hc, H}, Dtype: "bfloat16"})
	}

	hFinal := add(&pb.FunctionOp{Op: "aten.sum.dim_IntList", Args: []*pb.OpArg{opSlotArg(xHC), intSeqOpArg([]int64{2}), boolOpArg(false)}}, &pb.SlotMeta{Shape: []int64{B, 1, H}, Dtype: "bfloat16"})
	localLogits3d := add(&pb.FunctionOp{
		Op:   bf16MatvecWorkerOp,
		Args: []*pb.OpArg{opSlotArg(hFinal), opSlotArg(23), none},
	}, &pb.SlotMeta{Shape: []int64{B, 1, vLocal}, Dtype: "bfloat16"})
	fullLogits3d := add(&pb.FunctionOp{
		Op:   TPAllGatherOp,
		Args: []*pb.OpArg{opSlotArg(localLogits3d), intOpArg(-1)},
	}, &pb.SlotMeta{Shape: []int64{B, 1, vocab}, Dtype: "bfloat16"})
	logits2d := add(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{opSlotArg(fullLogits3d), intOpArg(1), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B, vocab}, Dtype: "bfloat16"})
	nextTok := add(&pb.FunctionOp{Op: "aten.argmax.default", Args: []*pb.OpArg{opSlotArg(logits2d), intOpArg(-1)}}, &pb.SlotMeta{Shape: []int64{B}, Dtype: "int64"})

	stepUnsq := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(0), intOpArg(0)}}, &pb.SlotMeta{Shape: []int64{1}, Dtype: "int64"})
	tokCol := add(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{opSlotArg(nextTok), intOpArg(1)}}, &pb.SlotMeta{Shape: []int64{B, 1}, Dtype: "int64"})
	outCopyOp := "aten.index_copy_.default"
	if opts.functionalOutTokens {
		outCopyOp = "aten.index_copy.default"
	}
	outUpdated := add(&pb.FunctionOp{Op: outCopyOp, Args: []*pb.OpArg{opSlotArg(3), intOpArg(1), opSlotArg(stepUnsq), opSlotArg(tokCol)}}, &pb.SlotMeta{Shape: []int64{B, maxStep}, Dtype: "int64"})
	nextStep := add(&pb.FunctionOp{Op: "aten.add.Scalar", Args: []*pb.OpArg{opSlotArg(0), intOpArg(1)}}, &pb.SlotMeta{Dtype: "int64"})

	wl := &pb.WhileLoopOp{
		Cond: cond,
		Body: &pb.FunctionSubgraph{
			NumInputs:   uint32(len(bodyInMeta)),
			Ops:         bodyOps,
			OutputSlots: []uint32{nextStep, nextTok, 2, outUpdated},
			SlotMeta:    bodyMeta,
		},
		CarriedSlots:   carried,
		InvariantSlots: invariants,
	}

	outerOps = append(outerOps, &pb.FunctionOp{WhileLoop: wl, UnpackOutputs: uint32(len(carried))})
	for _, s := range carried {
		outerMeta = append(outerMeta, proto.CloneOf(outerMeta[s]))
	}
	return &pb.DefineFunctionRequest{
		SessionId:   "sess-deepseek-v41-csa2-tp4",
		Name:        "deepseek_v41_csa2_tp4_decode",
		NumInputs:   numOuterInputs,
		Ops:         outerOps,
		OutputSlots: []uint32{uint32(len(outerMeta) - 1)},
		SlotMeta:    outerMeta,
	}
}

func TestSpeculativeWhileLoop_DeepSeekV41CSA2TP4(t *testing.T) {
	inspectCSA2Verify := func(t *testing.T, vb *pb.FunctionSubgraph, wantLayers int, wantOut, wantCos, wantPos []int64) {
		t.Helper()
		var sliceCount, csa2Count int
		var sharedPosSlot uint32
		cur := vb.GetNumInputs()
		for _, op := range vb.GetOps() {
			cnt := max(op.GetUnpackOutputs(), 1)
			switch op.GetOp() {
			case "aten.slice.Tensor":
				sliceCount++
				if got := vb.GetSlotMeta()[cur].GetShape(); !slices.Equal(got, wantPos) {
					t.Fatalf("pos slice shape = %v, want %v", got, wantPos)
				}
				sharedPosSlot = cur
			case csa2DecodeAttentionWorkerOp:
				csa2Count++
				if got := vb.GetSlotMeta()[cur].GetShape(); !slices.Equal(got, wantOut) {
					t.Fatalf("csa2 output shape = %v, want %v", got, wantOut)
				}
				qSlot := op.GetArgs()[0].GetValueSlot()
				kSlot := op.GetArgs()[1].GetValueSlot()
				cosSlot := op.GetArgs()[3].GetValueSlot()
				sinSlot := op.GetArgs()[4].GetValueSlot()
				posSlot := op.GetArgs()[6].GetValueSlot()
				if got := vb.GetSlotMeta()[qSlot].GetShape(); !slices.Equal(got, wantOut) {
					t.Fatalf("csa2 q shape = %v, want %v", got, wantOut)
				}
				if got := vb.GetSlotMeta()[kSlot].GetShape(); !slices.Equal(got, []int64{wantOut[0], wantOut[1], wantOut[3]}) {
					t.Fatalf("csa2 k shape = %v, want [%d %d %d]", got, wantOut[0], wantOut[1], wantOut[3])
				}
				if got := vb.GetSlotMeta()[cosSlot].GetShape(); !slices.Equal(got, wantCos) {
					t.Fatalf("csa2 cos shape = %v, want %v", got, wantCos)
				}
				if got := vb.GetSlotMeta()[sinSlot].GetShape(); !slices.Equal(got, wantCos) {
					t.Fatalf("csa2 sin shape = %v, want %v", got, wantCos)
				}
				if posSlot != sharedPosSlot {
					t.Fatalf("csa2 cache_pos slot = %d, want shared start-pos slice slot %d", posSlot, sharedPosSlot)
				}
				if got := vb.GetSlotMeta()[posSlot].GetShape(); !slices.Equal(got, wantPos) {
					t.Fatalf("csa2 cache_pos shape = %v, want %v", got, wantPos)
				}
			}
			cur += cnt
		}
		if sliceCount != 1 {
			t.Fatalf("expected 1 shared start-pos aten.slice.Tensor, got %d", sliceCount)
		}
		if csa2Count != wantLayers {
			t.Fatalf("csa2_decode_attention count = %d, want %d", csa2Count, wantLayers)
		}
	}

	t.Run("cuda_table_indexed_rope_2_layers", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 2, sMax: 32})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan for DeepSeek-V4.1 TP=4 CSA2 loop, summary=%v", summary)
		}
		if plan.GetMaxDraftDepth() != 3 || plan.GetMaxCacheLen() != 32 {
			t.Fatalf("plan depth=%d cache_len=%d, want 3, 32", plan.GetMaxDraftDepth(), plan.GetMaxCacheLen())
		}
		if len(plan.GetVerifyCarriedIndices()) != 0 {
			t.Fatalf("expected no carried KV caches for invariant CSA2 buffers, got %v", plan.GetVerifyCarriedIndices())
		}
		vb := plan.GetVerifyBody()
		if outMeta := vb.GetSlotMeta()[vb.GetOutputSlots()[0]]; !slices.Equal(outMeta.GetShape(), []int64{1, 4}) || outMeta.GetDtype() != "int64" {
			t.Fatalf("verify output 0 meta = %v, want [1 4] int64", outMeta)
		}
		inspectCSA2Verify(t, vb, 2, []int64{1, 4, 2, 32}, []int64{32, 8}, []int64{1})

		// Verify all DeepSeek-V4.1 FP8/MoE/HC/TP ops widened cleanly to M=4.
		gotCounts := make(map[string]int)
		cur := vb.GetNumInputs()
		for _, op := range vb.GetOps() {
			gotCounts[op.GetOp()]++
			cur += max(op.GetUnpackOutputs(), 1)
		}
		for opName, wantCount := range map[string]int{
			csa2DecodeAttentionWorkerOp:         2,
			fp8BlockLinearWorkerOp:              6,
			fp4IndexedMatvecSwiGLUWorkerOp:      2,
			fp4IndexedMatvecWeightedSumWorkerOp: 2,
			tpAllReduceHCPostPreRMSNormWorkerOp: 2,
			moeRouterTopKWorkerOp:               2,
			TPAllReduceSumOp:                    2,
			TPAllGatherOp:                       2,
		} {
			if gotCounts[opName] != wantCount {
				t.Fatalf("verify_body %s count = %d, want %d", opName, gotCounts[opName], wantCount)
			}
		}
	})

	t.Run("cuda_presliced_rope_and_2d_pos", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 2, sMax: 32, preSliced: true, pos2D: true})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan with pre-sliced RoPE and 2D cache_pos, summary=%v", summary)
		}
		inspectCSA2Verify(t, plan.GetVerifyBody(), 2, []int64{1, 4, 2, 32}, []int64{1, 4, 8}, []int64{1, 1})
	})

	t.Run("cuda_short_rope_table_caps_draft_depth", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, sMax: 4, ropeTableLen: 4})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan with capped draft depth for length-4 RoPE table, summary=%v", summary)
		}
		// Table length 4 caps verifyWidth to 3 (max_draft_depth = 2) so cos.shape[-2] > S_q.
		if plan.GetMaxDraftDepth() != 2 {
			t.Fatalf("max_draft_depth = %d, want 2", plan.GetMaxDraftDepth())
		}
		inspectCSA2Verify(t, plan.GetVerifyBody(), 1, []int64{1, 3, 2, 32}, []int64{4, 8}, []int64{1})
	})

	t.Run("cpu_table_indexed_rope", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{numLayers: 1, sMax: 32})
		out, summary := rewriteDefineFunctionForDevice(req, "cpu")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected CPU speculative plan for CSA2 decode loop, summary=%v", summary)
		}
		if plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("max_draft_depth = %d, want 3", plan.GetMaxDraftDepth())
		}
		inspectCSA2Verify(t, plan.GetVerifyBody(), 1, []int64{1, 4, 2, 32}, []int64{32, 8}, []int64{1})
	})

	t.Run("cuda_newly_fused_ops_and_lt_tensor_cond", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{
			numLayers:    2,
			sMax:         32,
			fusedOps:     true,
			condLtTensor: true,
		})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan for TP=4 DeepSeek-V4.1 with newly fused ops and aten.lt.Tensor cond, summary=%v", summary)
		}
		if plan.GetMaxDraftDepth() != 3 || plan.GetMaxCacheLen() != 32 {
			t.Fatalf("plan depth=%d cache_len=%d, want 3, 32", plan.GetMaxDraftDepth(), plan.GetMaxCacheLen())
		}
		vb := plan.GetVerifyBody()
		inspectCSA2Verify(t, vb, 2, []int64{1, 4, 2, 32}, []int64{32, 8}, []int64{1})

		gotShapes := make(map[string][][]int64)
		cur := vb.GetNumInputs()
		for _, op := range vb.GetOps() {
			cnt := max(op.GetUnpackOutputs(), 1)
			for k := range cnt {
				gotShapes[op.GetOp()] = append(gotShapes[op.GetOp()], slices.Clone(vb.GetSlotMeta()[cur+k].GetShape()))
			}
			cur += cnt
		}
		for opName, want := range map[string][][]int64{
			tpAllReduceHCPostPreRMSNormWorkerOp: {{1, 4, 4, 64}, {1, 4, 64}, {1, 4, 4, 64}, {1, 4, 64}},
			fp8BlockLinearSwiGLUWorkerOp:        {{4, 32}, {4, 32}},
			fp4IndexedMatvecWeightedSumOp:       {{4, 64}, {4, 64}},
		} {
			if !slices.EqualFunc(gotShapes[opName], want, slices.Equal) {
				t.Fatalf("verify_body %s shapes = %v, want %v", opName, gotShapes[opName], want)
			}
		}
	})

	t.Run("cuda_weighted_sum_without_residual", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{
			numLayers:     1,
			sMax:          32,
			fusedOps:      true,
			noWeightedRes: true,
			condLtTensor:  true,
		})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil {
			t.Fatalf("expected speculative plan for fp4_indexed_matvec_weighted_sum without residual, summary=%v", summary)
		}
		inspectCSA2Verify(t, plan.GetVerifyBody(), 1, []int64{1, 4, 2, 32}, []int64{32, 8}, []int64{1})
	})

	t.Run("cuda_wo_a_bmm_moe_weighted_sum_and_buffer_donation", func(t *testing.T) {
		req := deepSeekV41CSA2TP4WhileLoopReq(deepSeekV41CSA2TestOpts{
			numLayers:           1,
			sMax:                32,
			groupedWoA:          true,
			moe2DWeightedSum:    true,
			functionalOutTokens: true,
		})
		out, summary := rewriteDefineFunctionForDevice(req, "cuda:0")
		if ruleCount(summary, whileLoopBufferDonationRuleName) != 1 || ruleCount(summary, whileLoopSpeculationRuleName) != 1 {
			t.Fatalf("expected both buffer donation and speculative decode on CUDA, summary=%v", summary)
		}
		plan := firstSpeculativePlan(out.GetOps())
		if plan == nil || !plan.GetOutputTokensInplace() {
			t.Fatalf("expected speculative plan with output_tokens_inplace=true, got %+v", plan)
		}
		vb := plan.GetVerifyBody()
		var sawWoAMatvec, sawWeightedSum, sawAdaptedView bool
		var reshapeCount, unsafeViewCount int
		cur := vb.GetNumInputs()
		for _, op := range vb.GetOps() {
			cnt := max(op.GetUnpackOutputs(), 1)
			switch op.GetOp() {
			case "aten.reshape.default":
				reshapeCount++
			case "aten._unsafe_view.default":
				unsafeViewCount++
			case bf16MatvecWorkerOp:
				if slices.Equal(vb.GetSlotMeta()[cur].GetShape(), []int64{2, 4, 32}) {
					sawWoAMatvec = true
				}
			case fp4IndexedMatvecWeightedSumWorkerOp:
				sawWeightedSum = true
				xSlot := op.GetArgs()[0].GetValueSlot()
				if got := vb.GetSlotMeta()[xSlot].GetShape(); !slices.Equal(got, []int64{4, 2, 32}) {
					t.Fatalf("weighted_sum x shape = %v, want [4 2 32]", got)
				}
				if got := vb.GetSlotMeta()[cur].GetShape(); !slices.Equal(got, []int64{4, 64}) {
					t.Fatalf("weighted_sum out shape = %v, want [4 64]", got)
				}
			case "aten.view.default":
				if slices.Equal(vb.GetSlotMeta()[cur].GetShape(), []int64{4, 2, 32}) {
					sawAdaptedView = true
				}
			}
			cur += cnt
		}
		if unsafeViewCount != 0 || reshapeCount < 6 {
			t.Fatalf("expected dynamic views rewritten to aten.reshape.default, got reshape=%d _unsafe_view=%d", reshapeCount, unsafeViewCount)
		}
		if !sawWoAMatvec || !sawWeightedSum || !sawAdaptedView {
			t.Fatalf("missing widened ops: woA=%v weightedSum=%v adaptedView=%v", sawWoAMatvec, sawWeightedSum, sawAdaptedView)
		}
	})
}

func TestSpeculativeWhileLoop_CondLtTensor(t *testing.T) {
	dtypeKW := func(dt string) *pb.NamedOpArg {
		return &pb.NamedOpArg{Name: "dtype", Value: &pb.OpArg{Kind: &pb.OpArg_DtypeVal{DtypeVal: dt}}}
	}
	baseCond := func(withEOS bool) (*pb.DefineFunctionRequest, *pb.WhileLoopOp) {
		req := autoregressiveWhileLoopReq(1, 10, 16, withEOS, false, false)
		return req, req.Ops[len(req.Ops)-1].GetWhileLoop()
	}

	t.Run("inline_int_with_eos", func(t *testing.T) {
		req, wl := baseCond(true)
		wl.Cond.Ops[0].Op = "aten.lt.Tensor"
		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if plan := firstSpeculativePlan(out.GetOps()); plan == nil || plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("expected speculative plan for inline-int aten.lt.Tensor cond, got %v", plan)
		}
	})

	t.Run("cond_scalar_tensor_const_with_eos", func(t *testing.T) {
		req, wl := baseCond(true)
		base := wl.Cond.GetNumInputs()
		// Replace op 0 (aten.lt.Scalar) with scalar_tensor + alias + lt.Tensor, shifting subsequent slot indices by +2.
		oldOps := wl.Cond.GetOps()
		limSlot := base
		aliasSlot := base + 1
		ltSlot := base + 2
		newOps := []*pb.FunctionOp{
			{Op: "aten.scalar_tensor.default", Args: []*pb.OpArg{intOpArg(10)}, Kwargs: []*pb.NamedOpArg{dtypeKW("int64")}},
			{Op: "aten.alias.default", Args: []*pb.OpArg{opSlotArg(limSlot)}},
			{Op: "aten.lt.Tensor", Args: []*pb.OpArg{opSlotArg(0), opSlotArg(aliasSlot)}},
			oldOps[1], // aten.all.default(done)
			{Op: "aten.bitwise_not.default", Args: []*pb.OpArg{opSlotArg(ltSlot + 1)}},
			{Op: "aten.bitwise_and.Tensor", Args: []*pb.OpArg{opSlotArg(ltSlot), opSlotArg(ltSlot + 2)}},
		}
		meta := append(slices.Clone(wl.Cond.SlotMeta[:base]),
			&pb.SlotMeta{Dtype: "int64"}, &pb.SlotMeta{Dtype: "int64"},
			&pb.SlotMeta{Dtype: "bool"}, &pb.SlotMeta{Dtype: "bool"},
			&pb.SlotMeta{Dtype: "bool"}, &pb.SlotMeta{Dtype: "bool"},
		)
		wl.Cond.Ops = newOps
		wl.Cond.OutputSlots = []uint32{ltSlot + 3}
		wl.Cond.SlotMeta = meta

		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if plan := firstSpeculativePlan(out.GetOps()); plan == nil || plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("expected speculative plan for scalar_tensor aten.lt.Tensor cond, got %v", plan)
		}
	})

	t.Run("outer_invariant_scalar_tensor_const", func(t *testing.T) {
		req, wl := baseCond(false)
		// Insert scalar_tensor constant op in outer right before WhileLoopOp.
		loopIdx := len(req.Ops) - 1
		constOuterSlot := req.GetNumInputs() + uint32(len(req.GetBoundInputHandles())) + uint32(loopIdx)
		constOp := &pb.FunctionOp{
			Op:     "aten.scalar_tensor.default",
			Args:   []*pb.OpArg{intOpArg(10)},
			Kwargs: []*pb.NamedOpArg{dtypeKW("int64")},
		}
		req.Ops = slices.Insert(req.Ops, loopIdx, constOp)
		req.SlotMeta = slices.Insert(req.SlotMeta, int(constOuterSlot), &pb.SlotMeta{Dtype: "int64"})
		for i := range req.OutputSlots {
			if req.OutputSlots[i] >= constOuterSlot {
				req.OutputSlots[i]++
			}
		}
		invBodySlot := wl.Cond.GetNumInputs()
		wl.InvariantSlots = append(wl.InvariantSlots, constOuterSlot)
		wl.Cond.NumInputs++
		wl.Cond.Ops = []*pb.FunctionOp{{Op: "aten.lt.Tensor", Args: []*pb.OpArg{opSlotArg(0), opSlotArg(invBodySlot)}}}
		wl.Cond.OutputSlots = []uint32{invBodySlot + 1}
		wl.Cond.SlotMeta = append(slices.Clone(wl.Cond.SlotMeta[:invBodySlot]), &pb.SlotMeta{Dtype: "int64"}, &pb.SlotMeta{Dtype: "bool"})
		// Append the extra invariant slot to body inputs and shift body op slot references >= invBodySlot by +1.
		shiftSlot := func(s uint32) uint32 {
			if s >= invBodySlot {
				return s + 1
			}
			return s
		}
		for _, op := range wl.Body.Ops {
			for _, a := range op.Args {
				if v, ok := a.GetKind().(*pb.OpArg_ValueSlot); ok {
					v.ValueSlot = shiftSlot(v.ValueSlot)
				}
			}
			for _, kw := range op.Kwargs {
				if v, ok := kw.Value.GetKind().(*pb.OpArg_ValueSlot); ok {
					v.ValueSlot = shiftSlot(v.ValueSlot)
				}
			}
		}
		for i, s := range wl.Body.OutputSlots {
			wl.Body.OutputSlots[i] = shiftSlot(s)
		}
		wl.Body.NumInputs++
		wl.Body.SlotMeta = slices.Insert(wl.Body.SlotMeta, int(invBodySlot), &pb.SlotMeta{Dtype: "int64"})

		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if plan := firstSpeculativePlan(out.GetOps()); plan == nil || plan.GetMaxDraftDepth() != 3 {
			t.Fatalf("expected speculative plan for outer invariant scalar_tensor aten.lt.Tensor cond, got %v", plan)
		}
	})

	t.Run("rejects_non_const_and_non_scalar_int_limits", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			op   *pb.FunctionOp
			meta *pb.SlotMeta
		}{
			{
				name: "1d_tensor",
				op:   &pb.FunctionOp{Op: "aten.full.default", Args: []*pb.OpArg{intSeqOpArg([]int64{1}), intOpArg(10)}, Kwargs: []*pb.NamedOpArg{dtypeKW("int64")}},
				meta: &pb.SlotMeta{Shape: []int64{1}, Dtype: "int64"},
			},
			{
				name: "float_scalar_tensor",
				op:   &pb.FunctionOp{Op: "aten.scalar_tensor.default", Args: []*pb.OpArg{{Kind: &pb.OpArg_FloatVal{FloatVal: 10.0}}}, Kwargs: []*pb.NamedOpArg{dtypeKW("float32")}},
				meta: &pb.SlotMeta{Dtype: "float32"},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req, wl := baseCond(false)
				limSlot := wl.Cond.GetNumInputs()
				wl.Cond.Ops = []*pb.FunctionOp{
					tc.op,
					{Op: "aten.lt.Tensor", Args: []*pb.OpArg{opSlotArg(0), opSlotArg(limSlot)}},
				}
				wl.Cond.OutputSlots = []uint32{limSlot + 1}
				wl.Cond.SlotMeta = append(slices.Clone(wl.Cond.SlotMeta[:limSlot]), tc.meta, &pb.SlotMeta{Dtype: "bool"})
				out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
				if plan := firstSpeculativePlan(out.GetOps()); plan != nil {
					t.Fatalf("expected %s limit to fail closed, got %v", tc.name, plan)
				}
			})
		}

		// Runtime (non-constant) invariant scalar slot must fail closed.
		req, wl := baseCond(false)
		// Slot 0 in cond is carried step (not a constant), so comparing against a non-constant carried slot must fail closed.
		wl.Cond.Ops = []*pb.FunctionOp{{Op: "aten.lt.Tensor", Args: []*pb.OpArg{opSlotArg(0), opSlotArg(0)}}}
		out, _ := rewriteDefineFunctionForDevice(req, "cuda:0")
		if plan := firstSpeculativePlan(out.GetOps()); plan != nil {
			t.Fatalf("expected non-constant tensor slot limit to fail closed, got %v", plan)
		}
	})
}

func TestSpeculativeWhileLoop_ViewWideningRules(t *testing.T) {
	cases := []struct {
		name        string
		inSym       symShape
		outConcrete []int64
		batchSize   int64
		width       int64
		wantSym     symShape
		wantShape   []int64
	}{
		{
			name:        "grouped_wo_a_flatten_b1",
			inSym:       symShape{{symConst, 4}, {symConst, 1}, {symM, 1}, {symConst, 64}},
			outConcrete: []int64{4, 1, 64},
			batchSize:   1,
			width:       5,
			wantSym:     symShape{{symConst, 4}, {symBM, 1}, {symConst, 64}},
			wantShape:   []int64{4, 5, 64},
		},
		{
			name:        "grouped_wo_a_unflatten_g_eq_b",
			inSym:       symShape{{symConst, 2}, {symBM, 2}, {symConst, 16}},
			outConcrete: []int64{2, 2, 1, 16},
			batchSize:   2,
			width:       4,
			wantSym:     symShape{{symConst, 2}, {symConst, 2}, {symM, 1}, {symConst, 16}},
			wantShape:   []int64{2, 2, 4, 16},
		},
		{
			name:        "standard_b_m_not_intercepted_by_group_rule",
			inSym:       symShape{{symConst, 2}, {symM, 1}, {symConst, 4}, {symConst, 8}},
			outConcrete: []int64{2, 1, 32},
			batchSize:   2,
			width:       4,
			wantSym:     symShape{{symConst, 2}, {symM, 1}, {symConst, 32}},
			wantShape:   []int64{2, 4, 32},
		},
		{
			name:        "moe_flatten_3d_to_2d",
			inSym:       symShape{{symBM, 2}, {symConst, 6}, {symConst, 1152}},
			outConcrete: []int64{12, 1152},
			batchSize:   2,
			width:       4,
			wantSym:     symShape{{symBM, 12}, {symConst, 1152}},
			wantShape:   []int64{48, 1152},
		},
		{
			name:        "moe_unflatten_2d_to_3d_k_gt_1",
			inSym:       symShape{{symBM, 12}, {symConst, 1152}},
			outConcrete: []int64{2, 6, 1152},
			batchSize:   2,
			width:       4,
			wantSym:     symShape{{symBM, 2}, {symConst, 6}, {symConst, 1152}},
			wantShape:   []int64{8, 6, 1152},
		},
		{
			name:        "standard_unflatten_k_eq_1_stays_b_m_d",
			inSym:       symShape{{symBM, 2}, {symConst, 1152}},
			outConcrete: []int64{2, 1, 1152},
			batchSize:   2,
			width:       4,
			wantSym:     symShape{{symConst, 2}, {symM, 1}, {symConst, 1152}},
			wantShape:   []int64{2, 4, 1152},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := inferWidenedViewShape(tc.inSym, tc.outConcrete, tc.batchSize)
			if !slices.Equal(got, tc.wantSym) {
				t.Fatalf("inferWidenedViewShape = %v, want %v", got, tc.wantSym)
			}
			if gotShape := got.concrete(tc.batchSize, tc.width); !slices.Equal(gotShape, tc.wantShape) {
				t.Fatalf("concrete = %v, want %v", gotShape, tc.wantShape)
			}
		})
	}
}

func TestSpeculativeLoopController_AdaptiveDepthAndBackoff(t *testing.T) {
	var ctrl speculativeLoopController
	ctrl.register("s1", 42, 4, 3)

	if d, drafter, ok := ctrl.choose("s1", 42); !ok || d != 3 || drafter != pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM {
		t.Fatalf("initial choose = (%d, %v, %v), want (3, NGRAM, true)", d, drafter, ok)
	}

	// High acceptance keeps full depth (upgrades from 3 -> 4) and stays on NGRAM.
	dec, ok := ctrl.observe("s1", 42, &pb.SpeculationRunStats{
		DecodeSteps:        10,
		DraftedByPosition:  []int64{10, 10, 10, 10},
		AcceptedByPosition: []int64{10, 10, 10, 10},
		VerifyStepCount:    10,
		VerifyStepTotalMs:  10.5,
		DraftStepTotalMs:   0.1,
		ActiveDepth:        3,
		ActiveDrafter:      pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM,
	})
	if !ok || dec.Depth != 4 {
		t.Fatalf("high acceptance observe = (%+v, %v), want depth 4", dec, ok)
	}
	if d, drafter, ok := ctrl.choose("s1", 42); !ok || d != 4 || drafter != pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM {
		t.Fatalf("choose after high acceptance = (%d, %v, %v), want (4, NGRAM, true)", d, drafter, ok)
	}

	// Zero acceptance on NGRAM probes MARKOV first, then backs off to depth 0 when MARKOV also fails.
	ctrl.register("s1", 43, 3, 3)
	zeroStats := &pb.SpeculationRunStats{
		DecodeSteps:        12,
		DraftedByPosition:  []int64{12, 12, 12},
		AcceptedByPosition: []int64{0, 0, 0},
		BaseStepCount:      2,
		BaseStepTotalMs:    2.0,
		VerifyStepCount:    10,
		VerifyStepTotalMs:  12.0,
		DraftStepTotalMs:   0.2,
		ActiveDepth:        3,
	}
	decProbe, ok := ctrl.observe("s1", 43, zeroStats)
	if !ok || decProbe.Depth != 3 {
		t.Fatalf("zero acceptance NGRAM observe = (%+v, %v), want MARKOV probe at depth 3", decProbe, ok)
	}
	if d, drafter, ok := ctrl.choose("s1", 43); !ok || d != 3 || drafter != pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV {
		t.Fatalf("choose during MARKOV probe = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
	}
	dec0, ok := ctrl.observe("s1", 43, zeroStats)
	if !ok || dec0.Depth != 0 {
		t.Fatalf("zero acceptance MARKOV observe = (%+v, %v), want depth 0", dec0, ok)
	}
	if d, _, ok := ctrl.choose("s1", 43); !ok || d != 0 {
		t.Fatalf("choose after both drafters fail = (%d, %v), want (0, true)", d, ok)
	}

	// Depth-0 calls stay disabled until speculativeProbeInterval, then re-probe starting from NGRAM.
	for range speculativeProbeInterval {
		ctrl.observe("s1", 43, &pb.SpeculationRunStats{ActiveDepth: 0})
	}
	if d, drafter, ok := ctrl.choose("s1", 43); !ok || d != 3 || drafter != pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM {
		t.Fatalf("choose after probe interval = (%d, %v, %v), want (3, NGRAM, true)", d, drafter, ok)
	}

	// Cleanup via forgetFunctions, forgetSession, and forgetSessionPrefix.
	ctrl.forgetFunctions("s1", []uint64{42})
	if _, _, ok := ctrl.choose("s1", 42); ok {
		t.Fatalf("expected handle 42 forgotten")
	}
	ctrl.forgetSession("s1")
	if _, _, ok := ctrl.choose("s1", 43); ok {
		t.Fatalf("expected session s1 forgotten")
	}
	ctrl.register("modelA:sess1", 1, 3, 3)
	ctrl.register("modelA:sess2", 2, 3, 3)
	ctrl.register("modelB:sess1", 3, 3, 3)
	ctrl.forgetSessionPrefix("modelA:")
	if _, _, ok := ctrl.choose("modelA:sess1", 1); ok {
		t.Fatalf("expected modelA:sess1 forgotten by prefix")
	}
	if _, _, ok := ctrl.choose("modelA:sess2", 2); ok {
		t.Fatalf("expected modelA:sess2 forgotten by prefix")
	}
	if _, _, ok := ctrl.choose("modelB:sess1", 3); !ok {
		t.Fatalf("expected modelB:sess1 preserved")
	}

	// Server-level eviction/reset paths release speculativeLoops entries.
	srv := &Server{instanceMetrics: make(map[string]instanceLiveMetrics)}
	srv.speculativeLoops.register("modelX:s1", 7, 3, 3)
	srv.speculativeLoops.register("modelX:s2", 8, 3, 3)
	srv.removeInstanceSession("modelX", "s1")
	if _, _, ok := srv.speculativeLoops.choose("modelX:s1", 7); ok {
		t.Fatalf("expected removeInstanceSession to release modelX:s1")
	}
	srv.resetInstanceMetrics("modelX")
	if _, _, ok := srv.speculativeLoops.choose("modelX:s2", 8); ok {
		t.Fatalf("expected resetInstanceMetrics to release modelX:s2")
	}
}

func TestSpeculativeLoopController_AdaptiveDrafterSelection(t *testing.T) {
	const (
		ngram  = pb.SpeculationDrafter_SPECULATION_DRAFTER_NGRAM
		markov = pb.SpeculationDrafter_SPECULATION_DRAFTER_MARKOV
	)
	specStats := func(drafter pb.SpeculationDrafter, drafted, accepted []int64, baseCount, verifyCount int64, verifyMs, draftMs float64) *pb.SpeculationRunStats {
		return &pb.SpeculationRunStats{
			DecodeSteps:        max(baseCount+verifyCount, 6),
			DraftedByPosition:  drafted,
			AcceptedByPosition: accepted,
			BaseStepCount:      baseCount,
			BaseStepTotalMs:    float64(baseCount),
			VerifyStepCount:    verifyCount,
			VerifyStepTotalMs:  verifyMs,
			DraftStepTotalMs:   draftMs,
			ActiveDepth:        3,
			ActiveDrafter:      drafter,
		}
	}

	t.Run("high_acceptance_ngram_stays_without_probing", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 1, 4, 3)
		s := specStats(ngram, []int64{10, 10, 10, 10}, []int64{9, 8, 7, 6}, 1, 10, 10.8, 0.1)
		for range 5 {
			if dec, ok := ctrl.observe("s1", 1, s); !ok || dec.Depth <= 0 {
				t.Fatalf("high acceptance NGRAM observe = (%+v, %v), want positive depth", dec, ok)
			}
			if d, drafter, ok := ctrl.choose("s1", 1); !ok || d == 0 || drafter != ngram {
				t.Fatalf("choose = (%d, %v, %v), want positive depth on NGRAM", d, drafter, ok)
			}
		}
	})

	t.Run("low_ngram_probes_markov_and_sticks_when_markov_strong", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 2, 4, 3)

		// Low acceptance on NGRAM triggers MARKOV probe instead of immediate K=0 backoff.
		if _, ok := ctrl.observe("s1", 2, specStats(ngram, []int64{12, 12, 12, 0}, []int64{0, 0, 0, 0}, 2, 10, 12.0, 0.2)); !ok {
			t.Fatalf("expected NGRAM observation to trigger MARKOV probe")
		}
		if d, drafter, ok := ctrl.choose("s1", 2); !ok || d != 3 || drafter != markov {
			t.Fatalf("choose during probe = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
		}

		// Stale pipelined NGRAM stats during the MARKOV probe must not abort probing.
		if _, updated := ctrl.observe("s1", 2, specStats(ngram, []int64{6, 6, 6, 0}, []int64{0, 0, 0, 0}, 0, 0, 0, 0)); updated {
			t.Fatalf("expected stale NGRAM stats during MARKOV probe to be ignored")
		}

		// Strong MARKOV acceptance wins and sticks across subsequent calls.
		dec, ok := ctrl.observe("s1", 2, specStats(markov, []int64{10, 10, 10, 10}, []int64{9, 8, 7, 6}, 1, 10, 11.0, 0.2))
		if !ok || dec.Depth != 4 {
			t.Fatalf("strong MARKOV observe = (%+v, %v), want depth 4", dec, ok)
		}
		if d, drafter, ok := ctrl.choose("s1", 2); !ok || d != 4 || drafter != markov {
			t.Fatalf("choose after MARKOV win = (%d, %v, %v), want (4, MARKOV, true)", d, drafter, ok)
		}
	})

	t.Run("zero_draft_ngram_warms_and_selects_markov", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 3, 3, 3)

		// Call 1 (NGRAM): disjoint prompt yields zero drafts -> probes MARKOV.
		if _, ok := ctrl.observe("s1", 3, specStats(ngram, []int64{0, 0, 0}, []int64{0, 0, 0}, 6, 0, 0, 0)); !ok {
			t.Fatalf("expected zero-draft NGRAM call to trigger MARKOV probe")
		}
		// Call 2 (MARKOV probe 1): empty table warms up with zero drafts, stays on MARKOV.
		if _, ok := ctrl.observe("s1", 3, specStats(markov, []int64{0, 0, 0}, []int64{0, 0, 0}, 6, 0, 0, 0)); !ok {
			t.Fatalf("expected warming MARKOV probe call to keep probing")
		}
		if d, drafter, ok := ctrl.choose("s1", 3); !ok || d != 3 || drafter != markov {
			t.Fatalf("choose after warming MARKOV call = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
		}
		// Call 3 (MARKOV probe 2): warm table drafts and accepts -> sticks with MARKOV.
		dec, ok := ctrl.observe("s1", 3, specStats(markov, []int64{6, 6, 6}, []int64{6, 5, 4}, 0, 6, 6.4, 0.1))
		if !ok || dec.Depth != 3 {
			t.Fatalf("warm MARKOV probe observe = (%+v, %v), want depth 3", dec, ok)
		}
		if d, drafter, ok := ctrl.choose("s1", 3); !ok || d != 3 || drafter != markov {
			t.Fatalf("choose after warm MARKOV win = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
		}
	})

	t.Run("marginal_ngram_keeps_ngram_when_markov_worse", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 4, 3, 3)

		// Marginal NGRAM (20% acceptance -> Depth=1, Alpha<0.25) triggers one MARKOV probe.
		if _, ok := ctrl.observe("s1", 4, specStats(ngram, []int64{10, 10, 10}, []int64{2, 0, 0}, 10, 10, 10.8, 0.1)); !ok {
			t.Fatalf("expected marginal NGRAM to trigger MARKOV probe")
		}
		// Worse MARKOV (0% acceptance) reverts to NGRAM at its measured depth 1.
		dec, ok := ctrl.observe("s1", 4, specStats(markov, []int64{10, 10, 10}, []int64{0, 0, 0}, 10, 10, 10.8, 0.1))
		if !ok || dec.Depth != 1 {
			t.Fatalf("worse MARKOV observe = (%+v, %v), want fallback to NGRAM depth 1", dec, ok)
		}
		if d, drafter, ok := ctrl.choose("s1", 4); !ok || d != 1 || drafter != ngram {
			t.Fatalf("choose after worse MARKOV = (%d, %v, %v), want (1, NGRAM, true)", d, drafter, ok)
		}
	})

	t.Run("recomputes_ngram_with_measured_base_cost", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 6, 3, 3)

		// NGRAM has no timed base step yet, so its initial decision uses optimistic fallback costs
		// despite 1.75ms/verify-step latency.
		if _, ok := ctrl.observe("s1", 6, specStats(ngram, []int64{10, 10, 10}, []int64{2, 0, 0}, 0, 10, 17.5, 0.2)); !ok {
			t.Fatalf("expected marginal NGRAM to trigger MARKOV probe")
		}
		// MARKOV records a warm 1.0ms base step with the same 1.75ms/verify-step latency and 40% acceptance.
		// Re-scoring NGRAM against the measured base step drops NGRAM to K=0 so MARKOV wins.
		dec, ok := ctrl.observe("s1", 6, specStats(markov, []int64{10, 10, 10}, []int64{4, 0, 0}, 2, 10, 17.5, 0.2))
		if !ok || dec.Depth != 1 {
			t.Fatalf("MARKOV observe = (%+v, %v), want depth 1", dec, ok)
		}
		if d, drafter, ok := ctrl.choose("s1", 6); !ok || d != 1 || drafter != markov {
			t.Fatalf("choose after measured-cost comparison = (%d, %v, %v), want (1, MARKOV, true)", d, drafter, ok)
		}
	})

	t.Run("both_poor_back_off_to_zero", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 5, 3, 3)

		// NGRAM poor -> probes MARKOV; MARKOV poor -> parks cleanly at K=0.
		ctrl.observe("s1", 5, specStats(ngram, []int64{12, 12, 12}, []int64{0, 0, 0}, 2, 10, 12.0, 0.2))
		if d, drafter, ok := ctrl.choose("s1", 5); !ok || d != 3 || drafter != markov {
			t.Fatalf("choose after poor NGRAM = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
		}
		dec, ok := ctrl.observe("s1", 5, specStats(markov, []int64{12, 12, 12}, []int64{0, 0, 0}, 2, 10, 12.0, 0.2))
		if !ok || dec.Depth != 0 {
			t.Fatalf("poor MARKOV observe = (%+v, %v), want depth 0", dec, ok)
		}
		if d, _, ok := ctrl.choose("s1", 5); !ok || d != 0 {
			t.Fatalf("choose after both poor = (%d, %v), want (0, true)", d, ok)
		}
	})

	t.Run("sparse_zero_draft_verify_steps_probe_markov_and_back_off", func(t *testing.T) {
		var ctrl speculativeLoopController
		ctrl.register("s1", 7, 3, 3)

		// 48 zero-draft verify steps + 2 drafted steps with 1 accepted token each yields ~1.04
		// tok/verify-step rather than 2.0, so NGRAM must probe MARKOV instead of sticking.
		sparseNgram := specStats(ngram, []int64{2, 2, 2}, []int64{2, 0, 0}, 0, 50, 55.0, 0.1)
		if _, ok := ctrl.observe("s1", 7, sparseNgram); !ok {
			t.Fatalf("expected sparse-match NGRAM to trigger MARKOV probe")
		}
		if d, drafter, ok := ctrl.choose("s1", 7); !ok || d != 3 || drafter != markov {
			t.Fatalf("choose after sparse NGRAM = (%d, %v, %v), want (3, MARKOV, true)", d, drafter, ok)
		}

		// When MARKOV is equally sparse (48 zero-draft + 2 drafted), the controller backs off to K=0.
		sparseMarkov := specStats(markov, []int64{2, 2, 2}, []int64{2, 0, 0}, 0, 50, 55.0, 0.1)
		dec, ok := ctrl.observe("s1", 7, sparseMarkov)
		if !ok || dec.Depth != 0 {
			t.Fatalf("sparse MARKOV observe = (%+v, %v), want depth 0 backoff", dec, ok)
		}
		if d, _, ok := ctrl.choose("s1", 7); !ok || d != 0 {
			t.Fatalf("choose after sparse MARKOV = (%d, %v), want (0, true)", d, ok)
		}

		// Exponential decay must also trigger on verifyStepCount when draftedByPos[0] stays small.
		var decayCtrl speculativeLoopController
		decayCtrl.register("s1", 8, 3, 3)
		const decayIters, verifyPerCall = 20, 60
		for range decayIters {
			decayCtrl.observe("s1", 8, specStats(ngram, []int64{1, 1, 1}, []int64{0, 0, 0}, 0, verifyPerCall, 60.0, 0.1))
		}
		st := decayCtrl.fns[speculativeFnKey{sessionID: "s1", handle: 8}]
		got := st.drafters[ngram].verifyStepCount
		if got <= 0 || got >= decayIters*verifyPerCall || got > speculativeStatsDecayWindow {
			t.Fatalf("verifyStepCount = %d after %d zero-draft-heavy verify steps, want decayed count in (0, %d] and < %d", got, decayIters*verifyPerCall, speculativeStatsDecayWindow, decayIters*verifyPerCall)
		}
	})
}

func TestTensorWorker_WhileLoopSpeculativeDecode(t *testing.T) {
	traceDir := t.TempDir()
	pyBin, pyPath, routerAddr := startRouterWithRealWorkerAndTrace(t, "import torch_vxpu, vxpu.remote_compile, vxpu.models.generate, vxpu.models.qwen2_5", traceDir)
	reqDevice := os.Getenv("VXPU_TEST_DEVICE")

	const decodeScript = `
import sys, torch, torch_vxpu
from vxpu import remote_compile, worker_pb2
from vxpu.models import generate, qwen2_5

router_addr, req_device = sys.argv[1], sys.argv[2]
target_device = req_device if req_device else "cpu"

def get_stats(sess):
    return sess._stub.GetSessionStats(worker_pb2.GetSessionStatsRequest(session_id=sess.session_id))

def build_transition_qwen(transitions: dict[int, int], vocab_size: int = 32) -> qwen2_5.Qwen2_5ForCausalLM:
    """Real Qwen2_5ForCausalLM whose residual stream encodes exact deterministic token transitions."""
    cfg = qwen2_5.Qwen2_5Config(
        vocab_size=vocab_size, hidden_size=vocab_size, intermediate_size=vocab_size,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        tie_word_embeddings=False, dtype=torch.float32,
    )
    m = qwen2_5.Qwen2_5ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.model.embed_tokens.weight.copy_(torch.eye(vocab_size, dtype=torch.float32))
        m.model.norm.weight.fill_(1.0)
        for src, dst in transitions.items():
            m.lm_head.weight[dst, src] = 10.0
    return m

def build_random_qwen(seed: int = 13, vocab_size: int = 32) -> qwen2_5.Qwen2_5ForCausalLM:
    torch.manual_seed(seed)
    cfg = qwen2_5.Qwen2_5Config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        tie_word_embeddings=False, dtype=torch.float32,
    )
    return qwen2_5.Qwen2_5ForCausalLM(cfg).eval()

def run_local(model, prompt, max_new_tokens, eos_ids, do_sample=False, attn_mask=None):
    cache = model.allocate_cache(prompt.shape[0], 32)
    dec = generate.WhileLoopDecoder(model, cache, max_new_tokens=max_new_tokens, eos_token_ids=eos_ids)
    with torch.no_grad():
        return dec(prompt, torch.tensor(do_sample), torch.tensor(1.0), attn_mask)

compile_backend = remote_compile.make_backend(compile=False)
with torch_vxpu.connect(router_addr, device=target_device) as sess:
    # 1. High-acceptance repeating cycle + early EOS inside a draft batch.
    # Cycle: 3->4->5->6->7->8->2(EOS). Prompt [3, 4, 5, 6, 7, 8, 2, 9, 3] seeds exact continuation.
    trans_eos = {3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 2, 2: 2, 9: 3}
    ref_m1 = build_transition_qwen(trans_eos)
    prompt1 = torch.tensor([[3, 4, 5, 6, 7, 8, 2, 9, 3]], dtype=torch.long)
    want1 = run_local(ref_m1, prompt1, max_new_tokens=10, eos_ids=(2,))

    rem_m1 = build_transition_qwen(trans_eos).to("vxpu")
    cache1 = rem_m1.allocate_cache(1, 32)
    dec1 = generate.WhileLoopDecoder(rem_m1, cache1, max_new_tokens=10, eos_token_ids=(2,))
    comp1 = torch.compile(dec1, backend=compile_backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        got1 = comp1(prompt1.to("vxpu"), torch.tensor(False, device="vxpu"), torch.tensor(1.0, device="vxpu")).cpu()
    assert torch.equal(got1, want1), f"EOS cycle parity mismatch: got={got1.tolist()} want={want1.tolist()}"
    st1 = get_stats(sess)
    spec_fns1 = [f for f in st1.functions if f.HasField("speculation") and f.speculation.verify_step_count > 0]
    assert spec_fns1, f"expected speculative verify steps on high-acceptance cycle, stats={st1.functions}"
    assert spec_fns1[-1].speculation.accepted_by_position[0] > 0, f"expected accepted drafts, got {spec_fns1[-1].speculation}"
    assert spec_fns1[-1].speculation.decode_steps < 6, f"expected fewer decode steps than 6 tokens, got {spec_fns1[-1].speculation}"

    # 2. Runtime sampling fail-closed (do_sample=True must fall back cleanly to un-speculated loop).
    prev_verify = spec_fns1[-1].speculation.verify_step_count
    with torch.no_grad():
        got_sample = comp1(prompt1.to("vxpu"), torch.tensor(True, device="vxpu"), torch.tensor(0.8, device="vxpu")).cpu()
    assert got_sample.shape == want1.shape
    st_after_sample = get_stats(sess)
    fn_after_sample = [f for f in st_after_sample.functions if f.handle == spec_fns1[-1].handle][0]
    assert fn_after_sample.speculation.verify_step_count == prev_verify, "do_sample=True must not run verify_body"

    # 3. Full non-zero-attention Qwen2_5ForCausalLM parity with rejection/rewind & B=2 left-padded.
    ref_rand = build_random_qwen(seed=19)
    prompt_b2 = torch.tensor([[0, 5, 6, 7, 5, 6], [3, 4, 5, 6, 3, 4]], dtype=torch.long)
    mask_b2 = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    want_b2 = run_local(ref_rand, prompt_b2, max_new_tokens=8, eos_ids=(), attn_mask=mask_b2)
    rem_rand = build_random_qwen(seed=19).to("vxpu")
    cache_b2 = rem_rand.allocate_cache(2, 32)
    dec_b2 = generate.WhileLoopDecoder(rem_rand, cache_b2, max_new_tokens=8, eos_token_ids=())
    comp_b2 = torch.compile(dec_b2, backend=compile_backend, fullgraph=True, dynamic=False)
    prev_spec_handles = {f.handle for f in st_after_sample.functions if f.HasField("speculation")}
    with torch.no_grad():
        got_b2 = comp_b2(
            prompt_b2.to("vxpu"),
            torch.tensor(False, device="vxpu"),
            torch.tensor(1.0, device="vxpu"),
            mask_b2.to("vxpu"),
        ).cpu()
    assert torch.equal(got_b2, want_b2), f"B=2 random Qwen2.5 parity mismatch: got={got_b2.tolist()} want={want_b2.tolist()}"
    st_b2 = get_stats(sess)
    spec_fns_b2 = [f for f in st_b2.functions if f.HasField("speculation") and f.handle not in prev_spec_handles]
    assert spec_fns_b2, f"expected left-padded B=2 Qwen2.5 loop to attach speculation, stats={st_b2.functions}"

    # 3b. Left-padded B=1 bucketed prompt on repeating cycle must accept speculative drafts.
    prompt_pad1 = torch.tensor([[0, 0, 3, 4, 5, 6, 7, 8, 2, 9, 3]], dtype=torch.long)
    mask_pad1 = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    want_pad1 = run_local(ref_m1, prompt_pad1, max_new_tokens=10, eos_ids=(2,), attn_mask=mask_pad1)
    rem_pad1 = build_transition_qwen(trans_eos).to("vxpu")
    cache_pad1 = rem_pad1.allocate_cache(1, 32)
    dec_pad1 = generate.WhileLoopDecoder(rem_pad1, cache_pad1, max_new_tokens=10, eos_token_ids=(2,))
    comp_pad1 = torch.compile(dec_pad1, backend=compile_backend, fullgraph=True, dynamic=False)
    prev_spec_handles = {f.handle for f in st_b2.functions if f.HasField("speculation")}
    with torch.no_grad():
        got_pad1 = comp_pad1(
            prompt_pad1.to("vxpu"),
            torch.tensor(False, device="vxpu"),
            torch.tensor(1.0, device="vxpu"),
            mask_pad1.to("vxpu"),
        ).cpu()
    assert torch.equal(got_pad1, want_pad1), f"left-padded B=1 parity mismatch: got={got_pad1.tolist()} want={want_pad1.tolist()}"
    st_pad1 = get_stats(sess)
    spec_fns_pad1 = [f for f in st_pad1.functions if f.HasField("speculation") and f.handle not in prev_spec_handles]
    assert spec_fns_pad1 and spec_fns_pad1[-1].speculation.verify_step_count > 0, f"expected verify steps on left-padded B=1, stats={st_pad1.functions}"
    assert spec_fns_pad1[-1].speculation.accepted_by_position[0] > 0, f"expected accepted drafts on left-padded B=1, got {spec_fns_pad1[-1].speculation}"

    # 4. Zero-acceptance workload triggers dynamic Go backoff to K=0 on Call 2.
    # Model cycles 10->11->12->13->14->15->16->17->18->19, while prompt repeats each token
    # followed by a WRONG continuation (10->25, 11->25, ...), forcing n-gram drafts that always reject!
    trans_zero = {i: i + 1 for i in range(10, 22)}
    ref_zero = build_transition_qwen(trans_zero)
    prompt_zero = torch.tensor([[10, 25, 11, 25, 12, 25, 13, 25, 14, 25, 15, 25, 10]], dtype=torch.long)
    want_zero = run_local(ref_zero, prompt_zero, max_new_tokens=7, eos_ids=())
    rem_zero = build_transition_qwen(trans_zero).to("vxpu")
    cache_zero = rem_zero.allocate_cache(1, 32)
    dec_zero = generate.WhileLoopDecoder(rem_zero, cache_zero, max_new_tokens=7, eos_token_ids=())
    comp_zero = torch.compile(dec_zero, backend=compile_backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        got_z1 = comp_zero(prompt_zero.to("vxpu"), torch.tensor(False, device="vxpu"), torch.tensor(1.0, device="vxpu")).cpu()
    assert torch.equal(got_z1, want_zero), f"zero-accept call1 mismatch: got={got_z1.tolist()} want={want_zero.tolist()}"
    st_z1 = get_stats(sess)
    z_fn1 = [f for f in st_z1.functions if f.HasField("speculation")][-1]
    assert z_fn1.speculation.verify_step_count > 0, f"call1 should probe verify_body, got {z_fn1.speculation}"
    assert sum(z_fn1.speculation.accepted_by_position) == 0, f"expected 0 accepted drafts on adversarial prompt, got {z_fn1.speculation}"
    assert z_fn1.speculation.active_drafter == worker_pb2.SPECULATION_DRAFTER_NGRAM, f"expected call1 NGRAM, got {z_fn1.speculation}"

    # Call 2: Go router probes MARKOV before parking at K=0; adversarial prompt still rejects.
    with torch.no_grad():
        got_z2 = comp_zero(prompt_zero.to("vxpu"), torch.tensor(False, device="vxpu"), torch.tensor(1.0, device="vxpu")).cpu()
    assert torch.equal(got_z2, want_zero), f"zero-accept call2 mismatch: got={got_z2.tolist()} want={want_zero.tolist()}"
    st_z2 = get_stats(sess)
    z_fn2 = [f for f in st_z2.functions if f.handle == z_fn1.handle][0]
    assert z_fn2.speculation.active_drafter == worker_pb2.SPECULATION_DRAFTER_MARKOV, (
        f"expected Go router to probe MARKOV on call2, got {z_fn2.speculation}"
    )
    v_after_c2 = z_fn2.speculation.verify_step_count

    # Call 3: Both NGRAM and MARKOV failed, so Go router sends speculation_depth=0 -> ZERO additional verify steps!
    with torch.no_grad():
        got_z3 = comp_zero(prompt_zero.to("vxpu"), torch.tensor(False, device="vxpu"), torch.tensor(1.0, device="vxpu")).cpu()
    assert torch.equal(got_z3, want_zero), f"zero-accept call3 mismatch: got={got_z3.tolist()} want={want_zero.tolist()}"
    st_z3 = get_stats(sess)
    z_fn3 = [f for f in st_z3.functions if f.handle == z_fn1.handle][0]
    assert z_fn3.speculation.active_depth == 0, f"expected Go backoff to active_depth=0 on call3, got {z_fn3.speculation}"
    assert z_fn3.speculation.verify_step_count == v_after_c2, (
        f"expected zero additional verify steps after backoff, got {z_fn3.speculation.verify_step_count} vs {v_after_c2}"
    )

print(f"SPECULATIVE_WHILE_LOOP_OK device={target_device}")
`

	cmd := exec.CommandContext(t.Context(), pyBin, "-c", decodeScript, routerAddr, reqDevice)
	cmd.Env = append(envWithoutCUDA(os.Environ()), "PYTHONPATH="+pyPath, "PYTHONDONTWRITEBYTECODE=1")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python speculative while_loop integration test failed: %v\n%s", err, string(out))
	}
	t.Logf("%s", strings.TrimSpace(string(out)))

	loopArtifact := readLoopTraceArtifact(t, traceDir)
	foundSpecRule := false
	for _, r := range loopArtifact.GetRewrites() {
		if r.GetRule() == whileLoopSpeculationRuleName && r.GetAppliedCount() == 1 {
			foundSpecRule = true
		}
	}
	if !foundSpecRule {
		t.Fatalf("router trace rewrites = %v, want %s=1", loopArtifact.GetRewrites(), whileLoopSpeculationRuleName)
	}
	if firstSpeculativePlan(loopArtifact.GetPostRewrite().GetOps()) == nil {
		t.Fatalf("expected post-rewrite trace artifact to carry WhileLoopSpeculationPlan")
	}
}
