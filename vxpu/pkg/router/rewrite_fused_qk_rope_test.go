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

func addRotateHalfRope(b *fnGraphBuilder, x, cos, sin uint32, dt, cosDt string, shape []int64, r int64, useChunk bool) (rotMid, out uint32) {
	d := shape[len(shape)-1]
	xRope, xNope := x, uint32(0)
	rotShape := append(slices.Clone(shape[:len(shape)-1]), r)
	if r < d {
		nopeShape := append(slices.Clone(shape[:len(shape)-1]), d-r)
		if useChunk {
			xRope = b.addOp(&pb.FunctionOp{Op: "aten.split_with_sizes.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(x), seqArg(intArg(r), intArg(d-r)), intArg(-1)}}, testSlotMeta(dt, rotShape...), testSlotMeta(dt, nopeShape...))
			xNope = xRope + 1
		} else {
			xRope = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(0), intArg(r), intArg(1)}}, testSlotMeta(dt, rotShape...))
			xNope = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(r), intArg(d), intArg(1)}}, testSlotMeta(dt, nopeShape...))
		}
	}
	arithDt, xArith := dt, xRope
	if cosDt == "float32" && dt != "float32" {
		arithDt = "float32"
		xArith = b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(xRope)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg("float32"))}}, testSlotMeta("float32", rotShape...))
	}
	halfShape := append(slices.Clone(shape[:len(shape)-1]), r/2)
	var x1, x2 uint32
	if useChunk {
		x1 = b.addOp(&pb.FunctionOp{Op: "aten.chunk.default", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(xArith), intArg(2), intArg(-1)}}, testSlotMeta(arithDt, halfShape...), testSlotMeta(arithDt, halfShape...))
		x2 = x1 + 1
	} else {
		x1 = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(xArith), intArg(-1), intArg(0), intArg(r / 2), intArg(1)}}, testSlotMeta(arithDt, halfShape...))
		x2 = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(xArith), intArg(-1), intArg(r / 2), intArg(r), intArg(1)}}, testSlotMeta(arithDt, halfShape...))
	}
	negX2 := b.addOp(&pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(x2)}}, testSlotMeta(arithDt, halfShape...))
	rotMid = b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(negX2), slotArg(x1)), intArg(-1)}}, testSlotMeta(arithDt, rotShape...))
	mc := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(xArith), slotArg(cos)}}, testSlotMeta(arithDt, rotShape...))
	ms := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(rotMid), slotArg(sin)}}, testSlotMeta(arithDt, rotShape...))
	out = b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(mc), slotArg(ms)}}, testSlotMeta(arithDt, rotShape...))
	if arithDt != dt {
		out = b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(out)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg(dt))}}, testSlotMeta(dt, rotShape...))
	}
	if r < d {
		out = b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(out), slotArg(xNope)), intArg(-1)}}, testSlotMeta(dt, shape...))
	}
	return rotMid, out
}

func addTailRope(b *fnGraphBuilder, x, cos, sin uint32, dt string, shape []int64, r int64, useSelect bool) uint32 {
	rank, d := len(shape), shape[len(shape)-1]
	lead := shape[:rank-1]
	rotShape := append(slices.Clone(lead), r)
	pairShape := append(slices.Clone(lead), r/2)
	pair2Shape := append(slices.Clone(pairShape), 2)
	xRope, xHead := x, uint32(0)
	if r < d {
		xHead = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(0), intArg(-r), intArg(1)}}, testSlotMeta(dt, append(slices.Clone(lead), d-r)...))
		xRope = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(-r), intArg(d), intArg(1)}}, testSlotMeta(dt, rotShape...))
	}
	xf := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(xRope)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg("float32"))}}, testSlotMeta("float32", rotShape...))
	pairDims := make([]*pb.OpArg, len(pair2Shape))
	for i, dim := range pair2Shape {
		pairDims[i] = intArg(dim)
	}
	pair := b.addOp(&pb.FunctionOp{Op: "aten.reshape.default", Args: []*pb.OpArg{slotArg(xf), seqArg(pairDims...)}}, testSlotMeta("float32", pair2Shape...))
	var x0, x1 uint32
	if useSelect {
		x0 = b.addOp(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(pair), intArg(-1), intArg(0)}}, testSlotMeta("float32", pairShape...))
		x1 = b.addOp(&pb.FunctionOp{Op: "aten.select.int", Args: []*pb.OpArg{slotArg(pair), intArg(-1), intArg(1)}}, testSlotMeta("float32", pairShape...))
	} else {
		x0 = b.addOp(&pb.FunctionOp{Op: "aten.unbind.int", UnpackOutputs: 2, Args: []*pb.OpArg{slotArg(pair), intArg(-1)}}, testSlotMeta("float32", pairShape...), testSlotMeta("float32", pairShape...))
		x1 = x0 + 1
	}
	c0 := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(x0), slotArg(cos)}}, testSlotMeta("float32", pairShape...))
	s1 := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(x1), slotArg(sin)}}, testSlotMeta("float32", pairShape...))
	r0 := b.addOp(&pb.FunctionOp{Op: "aten.sub.Tensor", Args: []*pb.OpArg{slotArg(c0), slotArg(s1)}}, testSlotMeta("float32", pairShape...))
	s0 := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(x0), slotArg(sin)}}, testSlotMeta("float32", pairShape...))
	c1 := b.addOp(&pb.FunctionOp{Op: "aten.mul.Tensor", Args: []*pb.OpArg{slotArg(x1), slotArg(cos)}}, testSlotMeta("float32", pairShape...))
	r1 := b.addOp(&pb.FunctionOp{Op: "aten.add.Tensor", Args: []*pb.OpArg{slotArg(s0), slotArg(c1)}}, testSlotMeta("float32", pairShape...))
	stk := b.addOp(&pb.FunctionOp{Op: "aten.stack.default", Args: []*pb.OpArg{seqArg(slotArg(r0), slotArg(r1)), intArg(-1)}}, testSlotMeta("float32", pair2Shape...))
	flt := b.addOp(&pb.FunctionOp{Op: "aten.flatten.using_ints", Args: []*pb.OpArg{slotArg(stk), intArg(-2)}}, testSlotMeta("float32", rotShape...))
	out := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(flt)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg(dt))}}, testSlotMeta(dt, rotShape...))
	if r < d {
		out = b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(xHead), slotArg(out)), intArg(-1)}}, testSlotMeta(dt, shape...))
	}
	return out
}

func assertFusedQKRopeOp(t *testing.T, op *pb.FunctionOp, wantUnsq int64, wantInterleaved, wantTail bool) {
	t.Helper()
	if op.GetOp() != fusedQKRopeWorkerOp || op.GetUnpackOutputs() != 2 || len(op.GetArgs()) != 7 {
		t.Fatalf("op=%v, want %s(unpack=2, 7 args)", op, fusedQKRopeWorkerOp)
	}
	if op.GetArgs()[4].GetIntVal() != wantUnsq || op.GetArgs()[5].GetBoolVal() != wantInterleaved || op.GetArgs()[6].GetBoolVal() != wantTail {
		t.Fatalf("args=(%d,%v,%v), want (%d,%v,%v)",
			op.GetArgs()[4].GetIntVal(), op.GetArgs()[5].GetBoolVal(), op.GetArgs()[6].GetBoolVal(),
			wantUnsq, wantInterleaved, wantTail)
	}
}

func TestRewriteDefineFunction_FusedQKRope(t *testing.T) {
	t.Run("standard_bhsd_full_and_recipe", func(t *testing.T) {
		b := newFnGraph("bhsd", testSlotMeta("bfloat16", 2, 8, 4, 64), testSlotMeta("bfloat16", 2, 2, 4, 64), testSlotMeta("bfloat16", 2, 4, 64), testSlotMeta("bfloat16", 2, 4, 64))
		cq := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 2, 1, 4, 64))
		sq := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 2, 1, 4, 64))
		_, qOut := addRotateHalfRope(b, 0, cq, sq, "bfloat16", "bfloat16", []int64{2, 8, 4, 64}, 64, false)
		ck := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 2, 1, 4, 64))
		sk := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 2, 1, 4, 64))
		_, kOut := addRotateHalfRope(b, 1, ck, sk, "bfloat16", "bfloat16", []int64{2, 2, 4, 64}, 64, true)
		b.req.OutputSlots = []uint32{qOut, kOut}

		orig := proto.CloneOf(b.req)
		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || len(got.GetOps()) != 1 || !proto.Equal(b.req, orig) {
			t.Fatalf("summary=%v ops=%d mutated=%v", summary, len(got.GetOps()), !proto.Equal(b.req, orig))
		}
		assertFusedQKRopeOp(t, got.GetOps()[0], 1, false, false)

		recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
		replayed, repSum, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe)
		if err != nil || !proto.Equal(replayed, got) || len(repSum) != 1 {
			t.Fatalf("recipe replay err=%v summary=%v", err, repSum)
		}
		disabled := OptimizationRecipe{GraphFingerprint: recipe.GraphFingerprint, Device: "cuda", Steps: []OptimizationStep{{Rule: fusedQKRopeRuleName, Enabled: false}}}
		if noOp, disSum, err := ApplyOptimizationRecipe(b.req, "cuda:0", disabled); err != nil || len(disSum) != 0 || !proto.Equal(noOp, b.req) {
			t.Fatalf("disabled recipe err=%v summary=%v", err, disSum)
		}
	})

	t.Run("standard_partial_leading_bshd_2d_fp32_cos", func(t *testing.T) {
		b := newFnGraph("partial_bshd", testSlotMeta("bfloat16", 1, 4, 8, 128), testSlotMeta("bfloat16", 1, 4, 2, 128), testSlotMeta("float32", 4, 64), testSlotMeta("float32", 4, 64))
		c0 := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(0)}}, testSlotMeta("float32", 1, 4, 64))
		cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(c0), intArg(2)}}, testSlotMeta("float32", 1, 4, 1, 64))
		s0 := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(0)}}, testSlotMeta("float32", 1, 4, 64))
		su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(s0), intArg(2)}}, testSlotMeta("float32", 1, 4, 1, 64))
		_, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "float32", []int64{1, 4, 8, 128}, 64, false)
		_, kOut := addRotateHalfRope(b, 1, cu, su, "bfloat16", "float32", []int64{1, 4, 2, 128}, 64, true)
		b.req.OutputSlots = []uint32{qOut, kOut}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || len(got.GetOps()) != 1 {
			t.Fatalf("summary=%v ops=%v", summary, got.GetOps())
		}
		assertFusedQKRopeOp(t, got.GetOps()[0], 2, false, false)
	})

	t.Run("deepseek_v41_partial_tail_4d_q_3d_kv", func(t *testing.T) {
		b := newFnGraph("ds_tail", testSlotMeta("bfloat16", 1, 1, 16, 512), testSlotMeta("bfloat16", 1, 1, 512), testSlotMeta("float32", 1, 1, 32), testSlotMeta("float32", 1, 1, 32))
		cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(-2)}}, testSlotMeta("float32", 1, 1, 1, 32))
		su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(-2)}}, testSlotMeta("float32", 1, 1, 1, 32))
		qOut := addTailRope(b, 0, cu, su, "bfloat16", []int64{1, 1, 16, 512}, 64, false)
		kOut := addTailRope(b, 1, 2, 3, "bfloat16", []int64{1, 1, 512}, 64, true)
		b.req.OutputSlots = []uint32{qOut, kOut}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || len(got.GetOps()) != 3 ||
			got.GetOps()[0].GetOp() != "aten.unsqueeze.default" || got.GetOps()[2].GetOp() != "aten.squeeze.dim" {
			t.Fatalf("summary=%v ops=%v", summary, got.GetOps())
		}
		assertFusedQKRopeOp(t, got.GetOps()[1], 2, true, true)
		if !slices.Equal(got.GetSlotMeta()[got.GetOutputSlots()[0]].GetShape(), []int64{1, 1, 16, 512}) ||
			!slices.Equal(got.GetSlotMeta()[got.GetOutputSlots()[1]].GetShape(), []int64{1, 1, 512}) {
			t.Fatalf("unexpected output shapes")
		}
	})

	t.Run("deepseek_v41_full_4d_bf16_cos_and_two_layers", func(t *testing.T) {
		b := newFnGraph("ds_full_2l",
			testSlotMeta("bfloat16", 2, 4, 16, 64), testSlotMeta("bfloat16", 2, 4, 1, 64),
			testSlotMeta("bfloat16", 2, 4, 16, 64), testSlotMeta("bfloat16", 2, 4, 1, 64),
			testSlotMeta("bfloat16", 2, 4, 32), testSlotMeta("bfloat16", 2, 4, 32))
		cf := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(4)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg("float32"))}}, testSlotMeta("float32", 2, 4, 32))
		sf := b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(5)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg("float32"))}}, testSlotMeta("float32", 2, 4, 32))
		cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(cf), intArg(-2)}}, testSlotMeta("float32", 2, 4, 1, 32))
		su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(sf), intArg(-2)}}, testSlotMeta("float32", 2, 4, 1, 32))
		q0 := addTailRope(b, 0, cu, su, "bfloat16", []int64{2, 4, 16, 64}, 64, false)
		k0 := addTailRope(b, 1, cu, su, "bfloat16", []int64{2, 4, 1, 64}, 64, false)
		q1 := addTailRope(b, 2, cu, su, "bfloat16", []int64{2, 4, 16, 64}, 64, false)
		k1 := addTailRope(b, 3, cu, su, "bfloat16", []int64{2, 4, 1, 64}, 64, false)
		b.req.OutputSlots = []uint32{q0, k0, q1, k1}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || summary[0].GetAppliedCount() != 2 || len(got.GetOps()) != 2 {
			t.Fatalf("summary=%v ops=%d", summary, len(got.GetOps()))
		}
		assertFusedQKRopeOp(t, got.GetOps()[0], 2, true, false)
		assertFusedQKRopeOp(t, got.GetOps()[1], 2, true, false)
	})
}

func TestRewriteDefineFunction_FusedQKRopeRejections(t *testing.T) {
	makeBase := func() *pb.DefineFunctionRequest {
		b := newFnGraph("base", testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 2, 4, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
		cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
		su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
		_, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "bfloat16", []int64{1, 4, 4, 16}, 16, true)
		_, kOut := addRotateHalfRope(b, 1, cu, su, "bfloat16", "bfloat16", []int64{1, 2, 4, 16}, 16, true)
		b.req.OutputSlots = []uint32{qOut, kOut}
		return b.req
	}
	for _, dev := range []string{"cpu", "tpu", "mps", ""} {
		req := makeBase()
		if got, fused := rewriteDefineFunction(req, dev); fused != 0 || got != req {
			t.Fatalf("device %q fused=%d, want 0", dev, fused)
		}
	}

	cases := []struct {
		name  string
		build func() *pb.DefineFunctionRequest
	}{
		{"mismatched_sin", func() *pb.DefineFunctionRequest {
			b := newFnGraph("ms", testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 2, 4, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			s1 := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			s2 := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(4), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			_, qOut := addRotateHalfRope(b, 0, cu, s1, "bfloat16", "bfloat16", []int64{1, 4, 4, 16}, 16, true)
			_, kOut := addRotateHalfRope(b, 1, cu, s2, "bfloat16", "bfloat16", []int64{1, 2, 4, 16}, 16, true)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
		{"inverse_tail_rope_neg_sin", func() *pb.DefineFunctionRequest {
			b := newFnGraph("inv", testSlotMeta("bfloat16", 1, 1, 4, 16), testSlotMeta("bfloat16", 1, 1, 4, 16), testSlotMeta("float32", 1, 1, 8), testSlotMeta("float32", 1, 1, 8))
			cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(-2)}}, testSlotMeta("float32", 1, 1, 1, 8))
			su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(-2)}}, testSlotMeta("float32", 1, 1, 1, 8))
			nsin := b.addOp(&pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(3)}}, testSlotMeta("float32", 1, 1, 8))
			nsu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(nsin), intArg(-2)}}, testSlotMeta("float32", 1, 1, 1, 8))
			qOut := addTailRope(b, 0, cu, su, "bfloat16", []int64{1, 1, 4, 16}, 16, false)
			oOut := addTailRope(b, 1, cu, nsu, "bfloat16", []int64{1, 1, 4, 16}, 16, false)
			b.req.OutputSlots = []uint32{qOut, oOut}
			return b.req
		}},
		{"mismatched_qk_dtype", func() *pb.DefineFunctionRequest {
			b := newFnGraph("dt", testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("float16", 1, 2, 4, 16), testSlotMeta("float32", 1, 4, 16), testSlotMeta("float32", 1, 4, 16))
			cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("float32", 1, 1, 4, 16))
			su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("float32", 1, 1, 4, 16))
			_, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "float32", []int64{1, 4, 4, 16}, 16, true)
			_, kOut := addRotateHalfRope(b, 1, cu, su, "float16", "float32", []int64{1, 2, 4, 16}, 16, true)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
		{"mismatched_head_dim", func() *pb.DefineFunctionRequest {
			b := newFnGraph("hd", testSlotMeta("bfloat16", 1, 4, 4, 32), testSlotMeta("bfloat16", 1, 2, 4, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			_, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "bfloat16", []int64{1, 4, 4, 32}, 16, false)
			_, kOut := addRotateHalfRope(b, 1, cu, su, "bfloat16", "bfloat16", []int64{1, 2, 4, 16}, 16, true)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
		{"external_use_of_intermediate", func() *pb.DefineFunctionRequest {
			b := newFnGraph("ext", testSlotMeta("bfloat16", 1, 4, 4, 16), testSlotMeta("bfloat16", 1, 2, 4, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cu := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			su := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			qRot, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "bfloat16", []int64{1, 4, 4, 16}, 16, true)
			_, kOut := addRotateHalfRope(b, 1, cu, su, "bfloat16", "bfloat16", []int64{1, 2, 4, 16}, 16, true)
			b.req.OutputSlots = []uint32{qOut, kOut, qRot}
			return b.req
		}},
		{"mismatched_layout_bhsd_vs_bshd", func() *pb.DefineFunctionRequest {
			b := newFnGraph("lay", testSlotMeta("bfloat16", 1, 8, 4, 16), testSlotMeta("bfloat16", 1, 4, 2, 16), testSlotMeta("bfloat16", 1, 4, 16), testSlotMeta("bfloat16", 1, 4, 16))
			cq := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			sq := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(1)}}, testSlotMeta("bfloat16", 1, 1, 4, 16))
			_, qOut := addRotateHalfRope(b, 0, cq, sq, "bfloat16", "bfloat16", []int64{1, 8, 4, 16}, 16, true)
			ck := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(2), intArg(2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			sk := b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(3), intArg(2)}}, testSlotMeta("bfloat16", 1, 4, 1, 16))
			_, kOut := addRotateHalfRope(b, 1, ck, sk, "bfloat16", "bfloat16", []int64{1, 4, 2, 16}, 16, true)
			b.req.OutputSlots = []uint32{qOut, kOut}
			return b.req
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := tc.build()
			orig := proto.CloneOf(req)
			if got, fused := rewriteDefineFunction(req, "cuda:0"); fused != 0 || got != req || !proto.Equal(req, orig) {
				t.Fatalf("fused=%d samePtr=%v, want 0 and untouched", fused, got == req)
			}
		})
	}
}
