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

func addUnsq(b *fnGraphBuilder, x uint32, dim int64, dt string, shape ...int64) uint32 {
	return b.addOp(&pb.FunctionOp{Op: "aten.unsqueeze.default", Args: []*pb.OpArg{slotArg(x), intArg(dim)}}, testSlotMeta(dt, shape...))
}

func addCast(b *fnGraphBuilder, x uint32, dt string, shape ...int64) uint32 {
	return b.addOp(&pb.FunctionOp{Op: "aten._to_copy.default", Args: []*pb.OpArg{slotArg(x)}, Kwargs: []*pb.NamedOpArg{kwArg("dtype", dtypeArg(dt))}}, testSlotMeta(dt, shape...))
}

func addRotateHalfRope(b *fnGraphBuilder, x, cos, sin uint32, dt, cosDt string, shape []int64, r int64, useChunk bool) (rotMid, out uint32) {
	lead, d := shape[:len(shape)-1], shape[len(shape)-1]
	rotShape, halfShape := append(slices.Clone(lead), r), append(slices.Clone(lead), r/2)
	xRope, xNope := x, uint32(0)
	if r < d {
		nopeShape := append(slices.Clone(lead), d-r)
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
		arithDt, xArith = "float32", addCast(b, xRope, "float32", rotShape...)
	}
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
		out = addCast(b, out, dt, rotShape...)
	}
	if r < d {
		out = b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(out), slotArg(xNope)), intArg(-1)}}, testSlotMeta(dt, shape...))
	}
	return rotMid, out
}

func addTailRope(b *fnGraphBuilder, x, cos, sin uint32, dt string, shape []int64, r int64, useSelect bool) uint32 {
	lead, d := shape[:len(shape)-1], shape[len(shape)-1]
	rotShape, pairShape := append(slices.Clone(lead), r), append(slices.Clone(lead), r/2)
	pair2Shape := append(slices.Clone(pairShape), 2)
	xRope, xHead := x, uint32(0)
	if r < d {
		xHead = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(0), intArg(-r), intArg(1)}}, testSlotMeta(dt, append(slices.Clone(lead), d-r)...))
		xRope = b.addOp(&pb.FunctionOp{Op: "aten.slice.Tensor", Args: []*pb.OpArg{slotArg(x), intArg(-1), intArg(-r), intArg(d), intArg(1)}}, testSlotMeta(dt, rotShape...))
	}
	xf := addCast(b, xRope, "float32", rotShape...)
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
	out := addCast(b, flt, dt, rotShape...)
	if r < d {
		out = b.addOp(&pb.FunctionOp{Op: "aten.cat.default", Args: []*pb.OpArg{seqArg(slotArg(xHead), slotArg(out)), intArg(-1)}}, testSlotMeta(dt, shape...))
	}
	return out
}

func assertFusedQKRopeOp(t *testing.T, op *pb.FunctionOp, wantUnsq int64, wantInterleaved, wantTail bool) {
	t.Helper()
	if op.GetOp() != fusedQKRopeWorkerOp || op.GetUnpackOutputs() != 2 || len(op.GetArgs()) != 7 ||
		op.GetArgs()[4].GetIntVal() != wantUnsq || op.GetArgs()[5].GetBoolVal() != wantInterleaved || op.GetArgs()[6].GetBoolVal() != wantTail {
		t.Fatalf("op=%v, want %s(%d,%v,%v)", op, fusedQKRopeWorkerOp, wantUnsq, wantInterleaved, wantTail)
	}
}

func TestRewriteDefineFunction_FusedQKRope(t *testing.T) {
	t.Run("standard_bhsd_full_and_recipe", func(t *testing.T) {
		b := newFnGraph("bhsd", testSlotMeta("bfloat16", 2, 8, 4, 64), testSlotMeta("bfloat16", 2, 2, 4, 64), testSlotMeta("bfloat16", 2, 4, 64), testSlotMeta("bfloat16", 2, 4, 64))
		_, qOut := addRotateHalfRope(b, 0, addUnsq(b, 2, 1, "bfloat16", 2, 1, 4, 64), addUnsq(b, 3, 1, "bfloat16", 2, 1, 4, 64), "bfloat16", "bfloat16", []int64{2, 8, 4, 64}, 64, false)
		_, kOut := addRotateHalfRope(b, 1, addUnsq(b, 2, 1, "bfloat16", 2, 1, 4, 64), addUnsq(b, 3, 1, "bfloat16", 2, 1, 4, 64), "bfloat16", "bfloat16", []int64{2, 2, 4, 64}, 64, true)
		b.req.OutputSlots = []uint32{qOut, kOut}

		orig := proto.CloneOf(b.req)
		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || len(got.GetOps()) != 1 || !proto.Equal(b.req, orig) {
			t.Fatalf("summary=%v ops=%d mutated=%v", summary, len(got.GetOps()), !proto.Equal(b.req, orig))
		}
		assertFusedQKRopeOp(t, got.GetOps()[0], 1, false, false)

		recipe := RecordOptimizationRecipe(b.req, "cuda:0", summary)
		if replayed, repSum, err := ApplyOptimizationRecipe(b.req, "cuda:0", recipe); err != nil || !proto.Equal(replayed, got) || len(repSum) != 1 {
			t.Fatalf("recipe replay err=%v summary=%v", err, repSum)
		}
		disabled := OptimizationRecipe{GraphFingerprint: recipe.GraphFingerprint, Device: "cuda", Steps: []OptimizationStep{{Rule: fusedQKRopeRuleName, Enabled: false}}}
		if noOp, disSum, err := ApplyOptimizationRecipe(b.req, "cuda:0", disabled); err != nil || len(disSum) != 0 || !proto.Equal(noOp, b.req) {
			t.Fatalf("disabled recipe err=%v summary=%v", err, disSum)
		}
	})

	t.Run("partial_leading_bshd_and_skipped_failed_candidate", func(t *testing.T) {
		b := newFnGraph("partial", testSlotMeta("bfloat16", 1, 4, 8, 128), testSlotMeta("bfloat16", 1, 4, 2, 128), testSlotMeta("bfloat16", 1, 4, 2, 128), testSlotMeta("float32", 4, 64), testSlotMeta("float32", 4, 64))
		cu := addUnsq(b, addUnsq(b, 3, 0, "float32", 1, 4, 64), 2, "float32", 1, 4, 1, 64)
		su := addUnsq(b, addUnsq(b, 4, 0, "float32", 1, 4, 64), 2, "float32", 1, 4, 1, 64)
		_, qOut := addRotateHalfRope(b, 0, cu, su, "bfloat16", "float32", []int64{1, 4, 8, 128}, 64, false)
		// First candidate has an anchor conflict after aligning cos/sin; verify q still pairs with the second.
		qUse := b.addOp(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(qOut)}}, testSlotMeta("bfloat16", 1, 4, 8, 128))
		kLate := b.addOp(&pb.FunctionOp{Op: "aten.relu.default", Args: []*pb.OpArg{slotArg(1)}}, testSlotMeta("bfloat16", 1, 4, 2, 128))
		_, k1Out := addRotateHalfRope(b, kLate, cu, su, "bfloat16", "float32", []int64{1, 4, 2, 128}, 64, true)
		_, k2Out := addRotateHalfRope(b, 2, cu, su, "bfloat16", "float32", []int64{1, 4, 2, 128}, 64, true)
		b.req.OutputSlots = []uint32{qUse, k1Out, k2Out}

		got, summary := rewriteDefineFunctionForDevice(b.req, "cuda:0")
		if len(summary) != 1 || summary[0].GetRule() != fusedQKRopeRuleName || !hasOp(got, fusedQKRopeWorkerOp) {
			t.Fatalf("summary=%v hasOp=%v", summary, hasOp(got, fusedQKRopeWorkerOp))
		}
		for _, op := range got.GetOps() {
			if op.GetOp() == fusedQKRopeWorkerOp {
				assertFusedQKRopeOp(t, op, 2, false, false)
			}
		}
	})

	t.Run("deepseek_v41_partial_tail_4d_q_3d_kv_asymmetric_2d_cos", func(t *testing.T) {
		b := newFnGraph("ds_tail", testSlotMeta("bfloat16", 1, 1, 16, 512), testSlotMeta("bfloat16", 1, 1, 512), testSlotMeta("float32", 1, 32), testSlotMeta("float32", 1, 32))
		cu := addUnsq(b, addUnsq(b, 2, 0, "float32", 1, 1, 32), -2, "float32", 1, 1, 1, 32)
		su := addUnsq(b, addUnsq(b, 3, 0, "float32", 1, 1, 32), -2, "float32", 1, 1, 1, 32)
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
		b := newFnGraph("ds_2l",
			testSlotMeta("bfloat16", 2, 4, 16, 64), testSlotMeta("bfloat16", 2, 4, 1, 64),
			testSlotMeta("bfloat16", 2, 4, 16, 64), testSlotMeta("bfloat16", 2, 4, 1, 64),
			testSlotMeta("bfloat16", 2, 4, 32), testSlotMeta("bfloat16", 2, 4, 32))
		cu := addUnsq(b, addCast(b, 4, "float32", 2, 4, 32), -2, "float32", 2, 4, 1, 32)
		su := addUnsq(b, addCast(b, 5, "float32", 2, 4, 32), -2, "float32", 2, 4, 1, 32)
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
	makeBHSD := func(qDt, kDt, cDt string, qD, kD, r int64, diffSin, extMid, kBSHD bool) *pb.DefineFunctionRequest {
		metas := []*pb.SlotMeta{testSlotMeta(qDt, 1, 4, 4, qD), testSlotMeta(kDt, 1, 2, 4, kD), testSlotMeta(cDt, 1, 4, r), testSlotMeta(cDt, 1, 4, r)}
		if kBSHD {
			metas[1] = testSlotMeta(kDt, 1, 4, 2, kD)
		}
		if diffSin {
			metas = append(metas, testSlotMeta(cDt, 1, 4, r))
		}
		b := newFnGraph("rej", metas...)
		cu, su := addUnsq(b, 2, 1, cDt, 1, 1, 4, r), addUnsq(b, 3, 1, cDt, 1, 1, 4, r)
		qRot, qOut := addRotateHalfRope(b, 0, cu, su, qDt, cDt, metas[0].Shape, r, true)
		kCos, kSin := cu, su
		if diffSin {
			kSin = addUnsq(b, 4, 1, cDt, 1, 1, 4, r)
		}
		if kBSHD {
			kCos, kSin = addUnsq(b, 2, 2, cDt, 1, 4, 1, r), addUnsq(b, 3, 2, cDt, 1, 4, 1, r)
		}
		_, kOut := addRotateHalfRope(b, 1, kCos, kSin, kDt, cDt, metas[1].Shape, r, true)
		b.req.OutputSlots = []uint32{qOut, kOut}
		if extMid {
			b.req.OutputSlots = append(b.req.OutputSlots, qRot)
		}
		return b.req
	}

	for _, dev := range []string{"cpu", "tpu", "mps", ""} {
		req := makeBHSD("bfloat16", "bfloat16", "bfloat16", 16, 16, 16, false, false, false)
		if got, fused := rewriteDefineFunction(req, dev); fused != 0 || got != req {
			t.Fatalf("device %q fused=%d, want 0", dev, fused)
		}
	}

	cases := []struct {
		name string
		req  *pb.DefineFunctionRequest
	}{
		{"mismatched_sin", makeBHSD("bfloat16", "bfloat16", "bfloat16", 16, 16, 16, true, false, false)},
		{"mismatched_qk_dtype", makeBHSD("bfloat16", "float16", "float32", 16, 16, 16, false, false, false)},
		{"mismatched_head_dim", makeBHSD("bfloat16", "bfloat16", "bfloat16", 32, 16, 16, false, false, false)},
		{"external_use_of_intermediate", makeBHSD("bfloat16", "bfloat16", "bfloat16", 16, 16, 16, false, true, false)},
		{"mismatched_layout_bhsd_vs_bshd", makeBHSD("bfloat16", "bfloat16", "bfloat16", 16, 16, 16, false, false, true)},
		{"inverse_tail_rope_neg_sin", func() *pb.DefineFunctionRequest {
			b := newFnGraph("inv", testSlotMeta("bfloat16", 1, 1, 4, 16), testSlotMeta("bfloat16", 1, 1, 4, 16), testSlotMeta("float32", 1, 1, 8), testSlotMeta("float32", 1, 1, 8))
			cu, su := addUnsq(b, 2, -2, "float32", 1, 1, 1, 8), addUnsq(b, 3, -2, "float32", 1, 1, 1, 8)
			nsin := b.addOp(&pb.FunctionOp{Op: "aten.neg.default", Args: []*pb.OpArg{slotArg(3)}}, testSlotMeta("float32", 1, 1, 8))
			qOut := addTailRope(b, 0, cu, su, "bfloat16", []int64{1, 1, 4, 16}, 16, false)
			oOut := addTailRope(b, 1, cu, addUnsq(b, nsin, -2, "float32", 1, 1, 1, 8), "bfloat16", []int64{1, 1, 4, 16}, 16, false)
			b.req.OutputSlots = []uint32{qOut, oOut}
			return b.req
		}()},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			orig := proto.CloneOf(tc.req)
			if got, fused := rewriteDefineFunction(tc.req, "cuda:0"); fused != 0 || got != tc.req || !proto.Equal(tc.req, orig) {
				t.Fatalf("fused=%d samePtr=%v, want 0 and untouched", fused, got == tc.req)
			}
		})
	}
}
